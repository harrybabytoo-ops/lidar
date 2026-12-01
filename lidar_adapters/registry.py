from __future__ import annotations

from typing import Any, Callable

from .base import LidarAdapter
from .exceptions import VendorNotFoundError

_REGISTRY: dict[str, type[LidarAdapter]] = {}


def register_adapter(vendor: str) -> Callable[[type[LidarAdapter]], type[LidarAdapter]]:
    """适配器注册装饰器。

    `vendor` 作为大小写不敏感的唯一键。重复注册同一 key 时后注册的覆盖前者，
    便于在测试中替换为 Mock。
    """

    key = vendor.strip().lower()
    if not key:
        raise ValueError("vendor key must be non-empty")

    def _wrap(cls: type[LidarAdapter]) -> type[LidarAdapter]:
        if not issubclass(cls, LidarAdapter):
            raise TypeError(f"{cls!r} must subclass LidarAdapter")
        # 默认把 vendor key 写回类属性，便于子类不显式重复
        if not cls.vendor:
            cls.vendor = key
        _REGISTRY[key] = cls
        return cls

    return _wrap


def get_adapter_class(vendor: str) -> type[LidarAdapter]:
    key = vendor.strip().lower()
    try:
        return _REGISTRY[key]
    except KeyError as exc:
        raise VendorNotFoundError(
            f"unknown vendor {vendor!r}; registered: {sorted(_REGISTRY)}"
        ) from exc


def create_adapter(vendor: str, **kwargs: Any) -> LidarAdapter:
    """工厂函数：根据厂家 key 创建适配器实例。"""
    cls = get_adapter_class(vendor)
    return cls(**kwargs)


def list_vendors() -> list[str]:
    return sorted(_REGISTRY)
