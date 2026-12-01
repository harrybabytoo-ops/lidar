"""华为 (Huawei MDC) 激光雷达适配器。

真实接入时需要：
- 接入华为 MDC 平台 ARA::COM / DDS 点云 Topic 或官方 SDK
- 在 `_open` 中初始化会话并订阅对应通道
- 在 `_start_stream` 中把华为点云帧（含双回波/反射率/线束/时间戳）映射为 `PointFrame`

当前使用 `FrameSpinner` 生成仿真点云流，便于无硬件环境下完整联调。
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ._sim import FrameCallback, FrameSpinner
from .base import LidarAdapter
from .exceptions import UnsupportedConfigError
from .registry import register_adapter
from .types import DeviceInfo, LidarCapability, PointFrame

_DEFAULTS = {
    "host": "192.168.1.202",
    "port": 2370,
    "frame_rate": 10.0,
    "points_per_frame": 36000,
}

_MODEL_CHANNELS = {
    "MDC-96": 96,
    "MDC-128": 128,
    "MDC-192": 192,
}


@register_adapter("huawei")
class HuaweiAdapter(LidarAdapter):
    vendor = "huawei"
    default_model = "MDC-192"

    def __init__(self, *, model: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._model = model or self.default_model
        self._host: str = kwargs.get("host", _DEFAULTS["host"])
        self._port: int = int(kwargs.get("port", _DEFAULTS["port"]))
        self._frame_rate: float = float(kwargs.get("frame_rate", _DEFAULTS["frame_rate"]))
        self._points_per_frame: int = max(
            1, int(kwargs.get("points_per_frame", _DEFAULTS["points_per_frame"]))
        )
        self._dual_return: bool = bool(kwargs.get("dual_return", True))
        self._ptp_enabled: bool = bool(kwargs.get("ptp_enabled", True))
        self._fov: tuple[float, float] = tuple(kwargs.get("fov", (0.0, 120.0)))  # type: ignore[assignment]
        self._spinner: FrameSpinner | None = None

    def get_device_info(self) -> DeviceInfo:
        caps = [
            LidarCapability.INTENSITY,
            LidarCapability.RING_ID,
            LidarCapability.TIMESTAMP_PER_POINT,
            LidarCapability.CONFIG_FRAME_RATE,
            LidarCapability.CONFIG_FOV,
        ]
        if self._dual_return:
            caps.append(LidarCapability.DUAL_RETURN)
        if self._ptp_enabled:
            caps.append(LidarCapability.PTP_SYNC)
        return DeviceInfo(
            vendor="Huawei",
            model=self._model,
            channels=_MODEL_CHANNELS.get(self._model, 192),
            firmware="Huawei-MDC-LiDAR/3.0 (sim)",
            capabilities=tuple(caps),
            extra={
                "host": self._host,
                "port": self._port,
                "dual_return": self._dual_return,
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
            seed=hash(("huawei", self._model)) & 0xFFFF,
        )

    def _close(self) -> None:
        self._spinner = None

    def _start_stream(self, callback: FrameCallback) -> None:
        assert self._spinner is not None

        def _wrap(frame: PointFrame) -> None:
            if frame.timestamps is None:
                n = frame.point_count
                base = time.time()
                frame.timestamps = base + np.linspace(0.0, 0.01, n, dtype=np.float64)
            callback(frame)

        self._spinner.start(_wrap)

    def _stop_stream(self) -> None:
        if self._spinner is not None:
            self._spinner.stop()

    # ---- 配置 ----------------------------------------------------------

    _ALLOWED_KEYS = {"frame_rate", "port", "dual_return", "ptp_enabled", "fov"}

    def set_config(self, **kwargs: Any) -> dict[str, Any]:
        unknown = set(kwargs) - self._ALLOWED_KEYS
        if unknown:
            raise UnsupportedConfigError(
                f"Huawei unsupported config: {sorted(unknown)}"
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
        if "dual_return" in kwargs:
            self._dual_return = bool(kwargs["dual_return"])
            applied["dual_return"] = self._dual_return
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
