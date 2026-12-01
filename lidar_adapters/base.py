from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, ClassVar

from .exceptions import (
    AlreadyConnectedError,
    NotConnectedError,
    UnsupportedConfigError,
)
from .types import DeviceInfo, LidarCapability, LidarState, PointFrame

FrameCallback = Callable[[PointFrame], None]


class LidarAdapter(ABC):
    """统一激光雷达设备接入接口。

    所有厂家 SDK 适配器都应继承此类，并由子类负责把厂家 SDK 的
    回调 / 数据帧 / 配置项映射为统一的 `PointFrame` 与 `DeviceInfo`。

    生命周期::

        DISCONNECTED -> connect() -> CONNECTED
        CONNECTED    -> start_stream(cb) -> STREAMING
        STREAMING    -> stop_stream()    -> CONNECTED
        *            -> disconnect()    -> DISCONNECTED

    线程模型：子类实现可以在内部使用线程/协程接收 SDK 回调，但
    必须保证 `start_stream` / `stop_stream` 调用本身是阻塞且幂等的。
    """

    #: 子类必须覆盖。注册中心据此作为 vendor key 的默认值。
    vendor: ClassVar[str] = ""

    #: 子类应覆盖，用作默认型号；运行时可被 connect kwargs 覆写。
    default_model: ClassVar[str] = ""

    def __init__(self, **kwargs: Any) -> None:
        self._state: LidarState = LidarState.DISCONNECTED
        self._callback: FrameCallback | None = None
        self._connect_kwargs: dict[str, Any] = dict(kwargs)

    # ------------------------------------------------------------------ #
    # 公共状态访问                                                          #
    # ------------------------------------------------------------------ #

    @property
    def state(self) -> LidarState:
        return self._state

    def is_connected(self) -> bool:
        return self._state in (LidarState.CONNECTED, LidarState.STREAMING)

    def is_streaming(self) -> bool:
        return self._state == LidarState.STREAMING

    # ------------------------------------------------------------------ #
    # 子类必须实现                                                          #
    # ------------------------------------------------------------------ #

    @abstractmethod
    def get_device_info(self) -> DeviceInfo:
        """返回设备静态描述。可在未连接时返回最佳估计。"""

    @abstractmethod
    def _open(self) -> None:
        """建立到设备的会话；失败时应抛异常。"""

    @abstractmethod
    def _close(self) -> None:
        """释放设备会话；不应抛异常。"""

    @abstractmethod
    def _start_stream(self, callback: FrameCallback) -> None:
        """开启点云数据流，子类需在收到 SDK 帧后调用 `callback`。"""

    @abstractmethod
    def _stop_stream(self) -> None:
        """停止点云数据流。"""

    # ------------------------------------------------------------------ #
    # 模板方法 — 统一状态机                                                 #
    # ------------------------------------------------------------------ #

    def connect(self) -> None:
        if self.is_connected():
            raise AlreadyConnectedError(f"{self.vendor}: already connected")
        self._open()
        self._state = LidarState.CONNECTED

    def disconnect(self) -> None:
        if self._state == LidarState.STREAMING:
            try:
                self._stop_stream()
            finally:
                self._callback = None
        if self._state != LidarState.DISCONNECTED:
            self._close()
        self._state = LidarState.DISCONNECTED

    def start_stream(self, callback: FrameCallback) -> None:
        if not self.is_connected():
            raise NotConnectedError(f"{self.vendor}: connect() first")
        if self._state == LidarState.STREAMING:
            return  # 幂等
        self._callback = callback
        self._start_stream(callback)
        self._state = LidarState.STREAMING

    def stop_stream(self) -> None:
        if self._state != LidarState.STREAMING:
            return
        try:
            self._stop_stream()
        finally:
            self._callback = None
            self._state = LidarState.CONNECTED

    # ------------------------------------------------------------------ #
    # 配置与能力查询                                                        #
    # ------------------------------------------------------------------ #

    def has_capability(self, cap: LidarCapability) -> bool:
        return cap in self.get_device_info().capabilities

    def set_config(self, **kwargs: Any) -> dict[str, Any]:
        """更新设备配置。子类应覆盖以支持厂家特定项。

        默认实现拒绝所有未知键。返回值为本次实际生效的配置项。
        """
        if kwargs:
            raise UnsupportedConfigError(
                f"{self.vendor} does not support config keys: {sorted(kwargs)}"
            )
        return {}

    def get_status(self) -> dict[str, Any]:
        """返回当前运行状态，可被应用层用于状态展示。"""
        info = self.get_device_info()
        return {
            "vendor": info.vendor,
            "model": info.model,
            "state": self._state.value,
            "streaming": self.is_streaming(),
        }

    # ------------------------------------------------------------------ #
    # Context manager 糖                                                   #
    # ------------------------------------------------------------------ #

    def __enter__(self) -> "LidarAdapter":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.disconnect()
