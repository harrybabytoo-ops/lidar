"""多厂家激光雷达接入适配层。

通过统一的 `LidarAdapter` 抽象封装不同厂家 SDK 的差异，
应用层只依赖此包提供的接口、数据结构与工厂方法。

典型用法::

    from lidar_adapters import create_adapter, list_vendors

    adapter = create_adapter("robosense", host="192.168.1.200", port=6699)
    adapter.connect()
    adapter.start_stream(lambda frame: print(frame.point_count))
    ...
    adapter.stop_stream()
    adapter.disconnect()

新增厂家：实现 `LidarAdapter` 子类并使用 `@register_adapter("vendor_key")`
装饰，或者调用 `register_adapter("vendor_key")(MyAdapter)`。
"""

from .base import LidarAdapter
from .manager import LidarStreamManager
from .registry import (
    create_adapter,
    get_adapter_class,
    list_vendors,
    register_adapter,
)
from .types import DeviceInfo, LidarCapability, LidarState, PointFrame

# 触发内置厂家适配器的注册
from . import apple_iphone as _apple_iphone  # noqa: F401
from . import hesai as _hesai  # noqa: F401
from . import huawei as _huawei  # noqa: F401
from . import robosense as _robosense  # noqa: F401

__all__ = [
    "DeviceInfo",
    "LidarAdapter",
    "LidarCapability",
    "LidarState",
    "LidarStreamManager",
    "PointFrame",
    "create_adapter",
    "get_adapter_class",
    "list_vendors",
    "register_adapter",
]
