class LidarAdapterError(Exception):
    """适配层基础异常。"""


class VendorNotFoundError(LidarAdapterError):
    """请求的厂家未注册。"""


class NotConnectedError(LidarAdapterError):
    """在未连接状态下执行了需要连接的操作。"""


class AlreadyConnectedError(LidarAdapterError):
    """对已连接的设备再次发起连接。"""


class UnsupportedConfigError(LidarAdapterError):
    """设备不支持指定的配置项。"""
