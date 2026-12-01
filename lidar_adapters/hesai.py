"""禾赛 (Hesai) 适配器。

真实接入时需要：
- 使用 HesaiLidar_SDK 或 HesaiLidar_General_SDK
- `_open` 中构造 `HesaiLidarSdk` 并完成参数配置
- `_start_stream` 中调用 `Start()` 并通过 `RegRecvCallback` 把
  `LidarDecodedFrame` 中的 XYZ + intensity + timestamps 转为 `PointFrame`

此处同样使用 `FrameSpinner` 模拟，结构清晰地展示如何把单点时间戳
和 PTP 同步等禾赛特性反映到统一接口的 `capabilities` 中。
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ._sim import FrameSpinner, FrameCallback
from .base import LidarAdapter
from .exceptions import UnsupportedConfigError
from .registry import register_adapter
from .types import DeviceInfo, LidarCapability, PointFrame

_DEFAULTS = {
    "host": "192.168.1.201",
    "port": 2368,
    "frame_rate": 10.0,
    "points_per_frame": 32000,
}

_MODEL_CHANNELS = {
    "Pandar40P": 40,
    "Pandar64": 64,
    "Pandar128": 128,
    "PandarXT-32": 32,
    "PandarQT": 64,
    "AT128": 128,
}


@register_adapter("hesai")
class HesaiAdapter(LidarAdapter):
    vendor = "hesai"
    default_model = "Pandar64"

    def __init__(self, *, model: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._model = model or self.default_model
        self._host: str = kwargs.get("host", _DEFAULTS["host"])
        self._port: int = int(kwargs.get("port", _DEFAULTS["port"]))
        self._frame_rate: float = float(kwargs.get("frame_rate", _DEFAULTS["frame_rate"]))
        self._points_per_frame: int = max(
            1, int(kwargs.get("points_per_frame", _DEFAULTS["points_per_frame"]))
        )
        self._ptp_enabled: bool = bool(kwargs.get("ptp_enabled", False))
        self._fov: tuple[float, float] = tuple(kwargs.get("fov", (0.0, 360.0)))  # type: ignore[assignment]
        self._spinner: FrameSpinner | None = None

    def get_device_info(self) -> DeviceInfo:
        caps = [
            LidarCapability.INTENSITY,
            LidarCapability.RING_ID,
            LidarCapability.TIMESTAMP_PER_POINT,
            LidarCapability.CONFIG_FRAME_RATE,
            LidarCapability.CONFIG_FOV,
        ]
        if self._ptp_enabled:
            caps.append(LidarCapability.PTP_SYNC)
        return DeviceInfo(
            vendor="Hesai",
            model=self._model,
            channels=_MODEL_CHANNELS.get(self._model, 64),
            firmware="HesaiLidar_SDK/2.0 (sim)",
            capabilities=tuple(caps),
            extra={
                "host": self._host,
                "port": self._port,
                "ptp_enabled": self._ptp_enabled,
                "fov": self._fov,
            },
        )

    # ---- 会话管理 ------------------------------------------------------

    def _open(self) -> None:
        info = self.get_device_info()
        self._spinner = FrameSpinner(
            vendor=info.vendor,
            model=info.model,
            channels=info.channels,
            points_per_frame=self._points_per_frame,
            frame_rate=self._frame_rate,
            with_intensity=True,
            with_ring=True,
            seed=hash(("hesai", self._model)) & 0xFFFF,
        )

    def _close(self) -> None:
        self._spinner = None

    def _start_stream(self, callback: FrameCallback) -> None:
        # 禾赛 SDK 提供单点时间戳；包装一层把 timestamps 字段补齐
        assert self._spinner is not None

        def _wrap(frame: PointFrame) -> None:
            if frame.timestamps is None:
                n = frame.point_count
                # 模拟一帧内点的时间戳沿扫描方向递增 (10ms 范围内)
                base = time.time()
                offsets = np.linspace(0.0, 0.01, n, dtype=np.float64)
                frame.timestamps = base + offsets
            callback(frame)

        self._spinner.start(_wrap)

    def _stop_stream(self) -> None:
        if self._spinner is not None:
            self._spinner.stop()

    # ---- 配置 ----------------------------------------------------------

    _ALLOWED_KEYS = {"frame_rate", "port", "ptp_enabled", "fov"}

    def set_config(self, **kwargs: Any) -> dict[str, Any]:
        unknown = set(kwargs) - self._ALLOWED_KEYS
        if unknown:
            raise UnsupportedConfigError(
                f"Hesai unsupported config: {sorted(unknown)}"
            )
        applied: dict[str, Any] = {}
        if "frame_rate" in kwargs:
            self._frame_rate = max(5.0, min(20.0, float(kwargs["frame_rate"])))
            if self._spinner is not None:
                self._spinner.frame_rate = self._frame_rate
            applied["frame_rate"] = self._frame_rate
        if "port" in kwargs:
            port = int(kwargs["port"])
            if not (1 <= port <= 65535):
                raise ValueError(f"port must be in 1..65535; got {port}")
            self._port = port
            applied["port"] = self._port
        if "ptp_enabled" in kwargs:
            self._ptp_enabled = bool(kwargs["ptp_enabled"])
            applied["ptp_enabled"] = self._ptp_enabled
        if "fov" in kwargs:
            fov = kwargs["fov"]
            if not isinstance(fov, (tuple, list)) or len(fov) != 2:
                raise ValueError("fov must be a 2-tuple (start_deg, end_deg)")
            start_deg, end_deg = float(fov[0]), float(fov[1])
            if not (0.0 <= start_deg < end_deg <= 360.0):
                raise ValueError("fov angles must satisfy 0 <= start < end <= 360")
            self._fov = (start_deg, end_deg)
            applied["fov"] = self._fov
        return applied
