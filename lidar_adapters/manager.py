"""实时激光雷达流管理器。

为 Web / 应用层提供线程安全的单一入口，负责：
- 厂商目录与型号元信息查询
- 适配器实例的连接、断开、启停推流与热配置
- 缓存最新一帧 `PointFrame` 与实时帧率 (FPS) 统计
- 将最新帧采样并序列化为前端 3D 预览 payload
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import asdict
from typing import Any

import numpy as np

from .base import LidarAdapter
from .exceptions import NotConnectedError
from .registry import create_adapter, get_adapter_class, list_vendors
from .types import LidarState, PointFrame

VENDOR_CATALOG: dict[str, dict[str, Any]] = {
    "hesai": {
        "label": "禾赛 Hesai",
        "models": ["Pandar40P", "Pandar64", "Pandar128", "PandarXT-32", "PandarQT", "AT128"],
        "default_model": "Pandar64",
        "default_host": "192.168.1.201",
        "default_port": 2368,
        "builtin_sensor_map": {
            "Pandar40P": "hesai-pandar40",
            "Pandar64": "hesai-pandar64",
            "Pandar128": "hesai-ot128",
            "PandarXT-32": "hesai-xt32",
            "PandarQT": "hesai-xt32",
            "AT128": "hesai-at128",
        },
    },
    "robosense": {
        "label": "速腾聚创 RoboSense",
        "models": [
            "RS-LiDAR-EMX",
            "RS-LiDAR-16",
            "RS-Helios-16P",
            "RS-Helios-32",
            "RS-Ruby-128",
            "RS-Bpearl",
        ],
        "default_model": "RS-LiDAR-EMX",
        "default_host": "192.168.1.200",
        "default_port": 6699,
        "default_difop_port": 7788,
        "default_difop2_port": 7766,
        "builtin_sensor_map": {
            "RS-LiDAR-EMX": "rs-emx",
            "RS-LiDAR-16": "rs-16",
            "RS-Helios-16P": "rs-helios",
            "RS-Helios-32": "rs-helios",
            "RS-Ruby-128": "rs-32",
            "RS-Bpearl": "rs-32",
        },
    },
    "huawei": {
        "label": "华为 Huawei MDC",
        "models": ["MDC-96", "MDC-128", "MDC-192"],
        "default_model": "MDC-192",
        "default_host": "192.168.1.202",
        "default_port": 2370,
        "builtin_sensor_map": {
            "MDC-96": "huawei-mdc",
            "MDC-128": "huawei-mdc",
            "MDC-192": "huawei-mdc",
        },
    },
    "apple_iphone": {
        "label": "Apple iPhone Pro LiDAR",
        "models": [
            "iPhone 18 Pro",
            "iPhone 18 Pro Max",
            "iPhone 17 Pro",
            "iPhone 17 Pro Max",
            "iPhone 16 Pro",
            "iPhone 15 Pro",
            "iPhone 14 Pro",
            "iPhone 13 Pro",
            "iPhone 12 Pro",
            "iPad Pro",
        ],
        "default_model": "iPhone 18 Pro",
        "default_host": "0.0.0.0",
        "default_port": 5000,
        "builtin_sensor_map": {
            "iPhone 18 Pro": "apple-iphone-pro",
            "iPhone 18 Pro Max": "apple-iphone-pro",
            "iPhone 17 Pro": "apple-iphone-pro",
            "iPhone 17 Pro Max": "apple-iphone-pro",
            "iPhone 16 Pro": "apple-iphone-pro",
            "iPhone 15 Pro": "apple-iphone-pro",
            "iPhone 14 Pro": "apple-iphone-pro",
            "iPhone 13 Pro": "apple-iphone-pro",
            "iPhone 12 Pro": "apple-iphone-pro",
            "iPad Pro": "apple-iphone-pro",
        },
    },
}


class LidarStreamManager:
    """Thread-safe controller bridging `LidarAdapter` to web/API consumers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._adapter: LidarAdapter | None = None
        self._vendor_key: str | None = None
        self._latest_frame: PointFrame | None = None
        self._frame_times: deque[float] = deque(maxlen=30)
        self._total_frames: int = 0
        self._config: dict[str, Any] = {}

    def list_vendor_catalog(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for key in list_vendors():
            cls = get_adapter_class(key)
            meta = VENDOR_CATALOG.get(key, {})
            sample = cls()
            info = sample.get_device_info()
            result.append({
                "key": key,
                "label": meta.get("label", info.vendor or key),
                "models": meta.get("models", [info.model] if info.model else []),
                "default_model": meta.get("default_model", cls.default_model),
                "default_host": meta.get("default_host", info.extra.get("host", "192.168.1.200")),
                "default_port": meta.get(
                    "default_port",
                    info.extra.get("port", info.extra.get("msop_port", 2368)),
                ),
                "capabilities": [cap.value for cap in info.capabilities],
                "builtin_sensor_map": meta.get("builtin_sensor_map", {}),
            })
        return result

    def connect(
        self,
        vendor: str,
        *,
        model: str | None = None,
        auto_stream: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.disconnect()

        adapter = create_adapter(vendor, model=model, **kwargs)
        adapter.connect()

        with self._lock:
            self._adapter = adapter
            self._vendor_key = vendor.strip().lower()
            self._latest_frame = None
            self._frame_times.clear()
            self._total_frames = 0
            self._config = dict(kwargs)

        if auto_stream:
            self.start_stream()

        return self.get_status()

    def disconnect(self) -> None:
        with self._lock:
            adapter = self._adapter
            self._adapter = None
            self._vendor_key = None
            self._latest_frame = None
            self._frame_times.clear()
            self._total_frames = 0
            self._config.clear()
        if adapter is not None:
            adapter.disconnect()

    def start_stream(self) -> dict[str, Any]:
        with self._lock:
            adapter = self._adapter
            if adapter is None:
                raise NotConnectedError("No LiDAR adapter connected")
        adapter.start_stream(self._on_frame)
        return self.get_status()

    def stop_stream(self) -> dict[str, Any]:
        with self._lock:
            adapter = self._adapter
            if adapter is None:
                raise NotConnectedError("No LiDAR adapter connected")
        adapter.stop_stream()
        return self.get_status()

    def set_config(self, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            adapter = self._adapter
            if adapter is None:
                raise NotConnectedError("No LiDAR adapter connected")
        applied = adapter.set_config(**kwargs)
        with self._lock:
            self._config.update(applied)
        return {"applied": applied, "status": self.get_status()}

    def _on_frame(self, frame: PointFrame) -> None:
        now = time.monotonic()
        with self._lock:
            self._latest_frame = frame
            self._frame_times.append(now)
            self._total_frames += 1

    def _compute_fps_unlocked(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        dt = self._frame_times[-1] - self._frame_times[0]
        if dt <= 0:
            return 0.0
        return round((len(self._frame_times) - 1) / dt, 1)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            adapter = self._adapter
            if adapter is None:
                return {
                    "connected": False,
                    "streaming": False,
                    "state": LidarState.DISCONNECTED.value,
                    "vendor_key": None,
                    "device": None,
                    "fps": 0.0,
                    "total_frames": 0,
                    "latest_frame_id": 0,
                    "config": {},
                }
            info = adapter.get_device_info()
            device_dict = asdict(info)
            device_dict["capabilities"] = [cap.value for cap in info.capabilities]
            return {
                "connected": adapter.is_connected(),
                "streaming": adapter.is_streaming(),
                "state": adapter.state.value,
                "vendor_key": self._vendor_key,
                "device": device_dict,
                "fps": self._compute_fps_unlocked(),
                "total_frames": self._total_frames,
                "latest_frame_id": self._latest_frame.frame_id if self._latest_frame else 0,
                "config": dict(self._config),
            }

    def get_active_adapter(self) -> LidarAdapter | None:
        with self._lock:
            return self._adapter

    def get_latest_frame(self) -> PointFrame | None:
        with self._lock:
            return self._latest_frame

    def get_latest_frame_payload(
        self,
        *,
        max_points: int = 30000,
        since_frame_id: int = 0,
    ) -> dict[str, Any]:
        with self._lock:
            frame = self._latest_frame
            fps = self._compute_fps_unlocked()
            total_frames = self._total_frames
            streaming = bool(self._adapter and self._adapter.is_streaming())
            connected = bool(self._adapter and self._adapter.is_connected())

        if frame is None:
            return {
                "has_frame": False,
                "connected": connected,
                "streaming": streaming,
                "fps": fps,
                "total_frames": total_frames,
            }

        if since_frame_id > 0 and frame.frame_id <= since_frame_id:
            return {
                "has_frame": False,
                "unchanged": True,
                "frame_id": frame.frame_id,
                "connected": connected,
                "streaming": streaming,
                "fps": fps,
                "total_frames": total_frames,
            }

        pts = frame.points
        cols = frame.colors
        ints = frame.intensities
        rings = frame.ring_ids
        total_pts = int(pts.shape[0])

        if max_points > 0 and total_pts > max_points:
            idx = np.linspace(0, total_pts - 1, num=max_points, dtype=np.int32)
            sampled_pts = pts[idx]
            sampled_cols = cols[idx] if cols is not None else None
            sampled_ints = ints[idx] if ints is not None else None
            sampled_rings = rings[idx] if rings is not None else None
        else:
            sampled_pts = pts
            sampled_cols = cols
            sampled_ints = ints
            sampled_rings = rings

        bounds_min = pts.min(axis=0)
        bounds_max = pts.max(axis=0)
        center = ((bounds_min + bounds_max) / 2.0).tolist()
        extent = (bounds_max - bounds_min).tolist()

        return {
            "has_frame": True,
            "connected": connected,
            "streaming": streaming,
            "fps": fps,
            "total_frames": total_frames,
            "frame_id": frame.frame_id,
            "timestamp": round(frame.timestamp, 4),
            "filename": f"{frame.vendor}-{frame.model} (实时流)",
            "format": f"live/{frame.vendor}",
            "vendor": frame.vendor,
            "model": frame.model,
            "point_count": total_pts,
            "preview_count": int(sampled_pts.shape[0]),
            "has_color": sampled_cols is not None,
            "has_intensity": sampled_ints is not None,
            "has_ring": sampled_rings is not None,
            "bounds": {
                "min": bounds_min.round(4).tolist(),
                "max": bounds_max.round(4).tolist(),
                "center": [round(v, 4) for v in center],
                "extent": [round(v, 4) for v in extent],
            },
            "points": sampled_pts.round(4).tolist(),
            "colors": sampled_cols.round(4).tolist() if sampled_cols is not None else None,
            "intensities": sampled_ints.round(4).tolist() if sampled_ints is not None else None,
            "ring_ids": sampled_rings.tolist() if sampled_rings is not None else None,
        }
