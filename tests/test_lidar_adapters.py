import threading
import time
import unittest

from lidar_adapters import (
    DeviceInfo,
    LidarAdapter,
    LidarCapability,
    LidarState,
    PointFrame,
    create_adapter,
    list_vendors,
    register_adapter,
)
from lidar_adapters.exceptions import (
    AlreadyConnectedError,
    NotConnectedError,
    UnsupportedConfigError,
    VendorNotFoundError,
)


def _wait_for_frame(received: list, timeout: float = 2.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if received:
            return True
        time.sleep(0.05)
    return False


class RegistryTests(unittest.TestCase):
    def test_builtin_vendors_registered(self):
        vendors = list_vendors()
        self.assertIn("robosense", vendors)
        self.assertIn("hesai", vendors)
        self.assertIn("huawei", vendors)

    def test_unknown_vendor_raises(self):
        with self.assertRaises(VendorNotFoundError):
            create_adapter("not-a-vendor")

    def test_custom_adapter_can_register(self):
        @register_adapter("__test_vendor__")
        class _Dummy(LidarAdapter):
            default_model = "X"

            def get_device_info(self) -> DeviceInfo:
                return DeviceInfo(vendor="X", model="X")

            def _open(self): pass
            def _close(self): pass
            def _start_stream(self, cb): pass
            def _stop_stream(self): pass

        self.assertIn("__test_vendor__", list_vendors())
        adapter = create_adapter("__test_vendor__")
        self.assertIsInstance(adapter, _Dummy)


class LifecycleTests(unittest.TestCase):
    """三个内置厂家适配器都应遵守同一份生命周期契约。"""

    VENDORS = ("robosense", "hesai", "huawei")

    def test_connect_disconnect_state_machine(self):
        for vendor in self.VENDORS:
            with self.subTest(vendor=vendor):
                adapter = create_adapter(vendor)
                self.assertEqual(adapter.state, LidarState.DISCONNECTED)
                self.assertFalse(adapter.is_connected())

                adapter.connect()
                self.assertEqual(adapter.state, LidarState.CONNECTED)
                self.assertTrue(adapter.is_connected())

                with self.assertRaises(AlreadyConnectedError):
                    adapter.connect()

                adapter.disconnect()
                self.assertEqual(adapter.state, LidarState.DISCONNECTED)

    def test_streaming_requires_connection(self):
        for vendor in self.VENDORS:
            with self.subTest(vendor=vendor):
                adapter = create_adapter(vendor)
                with self.assertRaises(NotConnectedError):
                    adapter.start_stream(lambda f: None)

    def test_context_manager_cleans_up(self):
        for vendor in self.VENDORS:
            with self.subTest(vendor=vendor):
                adapter = create_adapter(vendor)
                with adapter as a:
                    self.assertTrue(a.is_connected())
                self.assertEqual(adapter.state, LidarState.DISCONNECTED)


class FrameDeliveryTests(unittest.TestCase):
    VENDORS = ("robosense", "hesai", "huawei")

    def test_frames_are_emitted(self):
        for vendor in self.VENDORS:
            with self.subTest(vendor=vendor):
                # 提高帧率，缩短测试等待
                adapter = create_adapter(vendor, frame_rate=20.0)
                received: list[PointFrame] = []
                lock = threading.Lock()

                def cb(frame: PointFrame, _bucket=received, _lock=lock):
                    with _lock:
                        _bucket.append(frame)

                adapter.connect()
                try:
                    adapter.start_stream(cb)
                    self.assertTrue(_wait_for_frame(received))
                    self.assertTrue(adapter.is_streaming())
                finally:
                    adapter.disconnect()

                frame = received[0]
                self.assertEqual(frame.points.shape[1], 3)
                self.assertGreater(frame.point_count, 0)
                self.assertEqual(frame.vendor.lower(), vendor)

    def test_hesai_provides_per_point_timestamps(self):
        adapter = create_adapter("hesai", frame_rate=20.0)
        info = adapter.get_device_info()
        self.assertIn(LidarCapability.TIMESTAMP_PER_POINT, info.capabilities)

        received: list[PointFrame] = []
        adapter.connect()
        try:
            adapter.start_stream(lambda f: received.append(f))
            self.assertTrue(_wait_for_frame(received))
        finally:
            adapter.disconnect()
        self.assertIsNotNone(received[0].timestamps)
        self.assertEqual(received[0].timestamps.shape, (received[0].point_count,))


class ConfigTests(unittest.TestCase):
    def test_robosense_accepts_frame_rate(self):
        adapter = create_adapter("robosense")
        applied = adapter.set_config(frame_rate=15.0)
        self.assertEqual(applied, {"frame_rate": 15.0})

    def test_robosense_rejects_unknown_key(self):
        adapter = create_adapter("robosense")
        with self.assertRaises(UnsupportedConfigError):
            adapter.set_config(ptp_enabled=True)

    def test_hesai_ptp_capability_toggle(self):
        adapter = create_adapter("hesai")
        self.assertNotIn(
            LidarCapability.PTP_SYNC, adapter.get_device_info().capabilities
        )
        adapter.set_config(ptp_enabled=True)
        self.assertIn(
            LidarCapability.PTP_SYNC, adapter.get_device_info().capabilities
        )

    def test_points_per_frame_kwarg_is_respected(self):
        for vendor in ("hesai", "robosense", "huawei"):
            with self.subTest(vendor=vendor):
                adapter = create_adapter(vendor, points_per_frame=256, frame_rate=20.0)
                received: list[PointFrame] = []
                adapter.connect()
                try:
                    adapter.start_stream(lambda f: received.append(f))
                    self.assertTrue(_wait_for_frame(received))
                finally:
                    adapter.disconnect()
                self.assertEqual(received[0].point_count, 256)

    def test_huawei_dual_return_and_fov_config(self):
        adapter = create_adapter("huawei", model="MDC-192")
        info = adapter.get_device_info()
        self.assertEqual(info.channels, 192)
        self.assertIn(LidarCapability.DUAL_RETURN, info.capabilities)
        self.assertIn(LidarCapability.PTP_SYNC, info.capabilities)
        applied = adapter.set_config(dual_return=False, fov=(10.0, 130.0))
        self.assertEqual(applied["dual_return"], False)
        self.assertEqual(applied["fov"], (10.0, 130.0))
        self.assertNotIn(LidarCapability.DUAL_RETURN, adapter.get_device_info().capabilities)

    def test_hesai_fov_and_port_validation(self):
        adapter = create_adapter("hesai")
        applied = adapter.set_config(fov=(30.0, 150.0), port=2369)
        self.assertEqual(applied["fov"], (30.0, 150.0))
        self.assertEqual(applied["port"], 2369)
        with self.assertRaises(ValueError):
            adapter.set_config(port=70000)
        with self.assertRaises(ValueError):
            adapter.set_config(fov=(180.0, 90.0))

    def test_dynamic_frame_rate_update_takes_effect_while_streaming(self):
        adapter = create_adapter("robosense", frame_rate=2.0, points_per_frame=16)
        received: list[PointFrame] = []
        adapter.connect()
        try:
            adapter.start_stream(lambda f: received.append(f))
            self.assertTrue(_wait_for_frame(received))
            adapter.set_config(frame_rate=20.0)
            time.sleep(0.75)
            # With dynamic update, we should receive many frames after the first 0.5s wait
            self.assertGreaterEqual(len(received), 4)
        finally:
            adapter.disconnect()


if __name__ == "__main__":
    unittest.main()
