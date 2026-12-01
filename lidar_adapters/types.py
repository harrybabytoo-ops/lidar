from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np


class LidarState(str, Enum):
    DISCONNECTED = "disconnected"
    CONNECTED = "connected"
    STREAMING = "streaming"
    ERROR = "error"


class LidarCapability(str, Enum):
    """适配器能力声明。应用层据此动态启用/隐藏功能。"""

    DUAL_RETURN = "dual_return"          # 双回波
    INTENSITY = "intensity"              # 反射强度
    RING_ID = "ring_id"                  # 线束/通道编号
    TIMESTAMP_PER_POINT = "ts_per_point"  # 单点时间戳
    PTP_SYNC = "ptp_sync"                # PTP 时间同步
    CONFIG_FRAME_RATE = "cfg_frame_rate"
    CONFIG_FOV = "cfg_fov"
    PLAYBACK_PCAP = "pcap_playback"      # 离线回放
    RGB_COLOR = "rgb_color"              # 同步彩色 RGB
    CONFIDENCE = "confidence"            # 深度置信度
    DEPTH_MAP = "depth_map"              # 原始深度图输入


@dataclass(frozen=True)
class DeviceInfo:
    vendor: str
    model: str
    serial: str = ""
    firmware: str = ""
    channels: int = 0  # 线束数，例如 16 / 32 / 128
    capabilities: tuple[LidarCapability, ...] = field(default_factory=tuple)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PointFrame:
    """统一点云帧。

    points: (N, 3) float32，单位为米，坐标系为 LiDAR 本体坐标系
        (x 前 / y 左 / z 上)。各厂家适配器需在内部完成坐标系转换。
    intensities: 可选 (N,) float32，归一化到 [0, 1]
    colors:      可选 (N, 3) float32，归一化到 [0, 1] 的 RGB
    ring_ids:    可选 (N,) int16，通道编号
    timestamps:  可选 (N,) float64，单点时间戳，单位秒（unix epoch）
    """

    frame_id: int
    timestamp: float  # 帧时间戳，秒
    points: np.ndarray
    intensities: Optional[np.ndarray] = None
    colors: Optional[np.ndarray] = None
    ring_ids: Optional[np.ndarray] = None
    timestamps: Optional[np.ndarray] = None
    vendor: str = ""
    model: str = ""

    @property
    def point_count(self) -> int:
        return int(self.points.shape[0])

    def __post_init__(self) -> None:
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise ValueError(
                f"points must be of shape (N, 3); got {self.points.shape}"
            )
        n = self.points.shape[0]
        if self.colors is not None and self.colors.shape != (n, 3):
            raise ValueError(
                f"colors shape {self.colors.shape} does not match ({n}, 3)"
            )
        for name in ("intensities", "ring_ids", "timestamps"):
            arr = getattr(self, name)
            if arr is not None and arr.shape != (n,):
                raise ValueError(
                    f"{name} shape {arr.shape} does not match point count {n}"
                )
