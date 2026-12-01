"""共享的仿真点云生成 helper。

真实厂家 SDK 接入时，应在子类的 `_start_stream` 中替换为
SDK 的回调注册（如速腾 `rs_driver::regPointCloudCallback` /
禾赛 `HesaiLidarSdk::regRecvCallback`）。
"""

from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

from .types import PointFrame

FrameCallback = Callable[[PointFrame], None]


class FrameSpinner:
    """以固定帧率在后台线程生成 PointFrame 并回调。"""

    def __init__(
        self,
        *,
        vendor: str,
        model: str,
        channels: int,
        points_per_frame: int,
        frame_rate: float,
        with_intensity: bool,
        with_ring: bool,
        seed: int = 0,
    ) -> None:
        self.vendor = vendor
        self.model = model
        self.channels = channels
        self.points_per_frame = points_per_frame
        self.frame_rate = frame_rate
        self.with_intensity = with_intensity
        self.with_ring = with_ring
        self._rng = np.random.default_rng(seed)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._frame_id = 0

    def start(self, callback: FrameCallback) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, args=(callback,), daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def generate_frame(self) -> PointFrame:
        n = self.points_per_frame
        # 用极坐标圆环模拟旋转扫描：每帧一个完整 360° 扫描
        az = self._rng.uniform(-np.pi, np.pi, size=n).astype(np.float32)
        # 按通道分配仰角
        ring_ids = self._rng.integers(0, self.channels, size=n, dtype=np.int16)
        elev = np.deg2rad(
            np.linspace(-15.0, 15.0, self.channels)
        ).astype(np.float32)[ring_ids]
        r = self._rng.uniform(0.5, 80.0, size=n).astype(np.float32)
        x = r * np.cos(elev) * np.cos(az)
        y = r * np.cos(elev) * np.sin(az)
        z = r * np.sin(elev)
        points = np.column_stack([x, y, z]).astype(np.float32)

        intensities = None
        if self.with_intensity:
            intensities = self._rng.random(size=n, dtype=np.float32)

        self._frame_id += 1
        return PointFrame(
            frame_id=self._frame_id,
            timestamp=time.time(),
            points=points,
            intensities=intensities,
            ring_ids=ring_ids if self.with_ring else None,
            vendor=self.vendor,
            model=self.model,
        )

    def _run(self, callback: FrameCallback) -> None:
        while not self._stop.is_set():
            period = 1.0 / max(self.frame_rate, 0.1)
            frame = self.generate_frame()
            try:
                callback(frame)
            except Exception:
                # 不让用户回调里的异常打断采集线程
                pass
            self._stop.wait(period)
