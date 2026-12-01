import socket
import struct
import time
import unittest

import app as app_module
import viewer
from lidar_adapters import create_adapter
from lidar_adapters.robosense import (
    EMX_DIFOP2_1060_LEN,
    EMX_DIFOP2_1060_PITCH_OFFSET,
    EMX_DIFOP2_MAGIC,
    EMX_DIFOP_256_LEN,
    EMX_DIFOP_256_TEMP_OFFSET,
    EMX_DIFOP_MAGIC,
    EMX_MSOP_LEN,
    EMX_MSOP_LEN_240,
    EMX_MSOP_MAGIC,
    EMX_PIXELS_240,
    EMX_PIXELS_PER_COLUMN,
    EMXPacketDecoder,
)


def _build_emx_msop_packet(
    *,
    pkt_seq: int = 1,
    yaw_deg: float = 0.0,
    dist_m: float = 10.0,
    intensity: int = 200,
    return_mode: int = 1,
    temp_c: float = 40.0,
) -> bytes:
    """Build a valid 812-byte RoboSense EMX MSOP packet matching rs_driver layout."""
    buf = bytearray(EMX_MSOP_LEN)
    buf[0:4] = EMX_MSOP_MAGIC
    struct.pack_into(">HhBB", buf, 4, pkt_seq, 0, return_mode, 0)
    buf[21] = 10  # frame_rate = 10 Hz
    yaw_raw = int(round(yaw_deg * 512.0))
    temp_raw = int(round((temp_c + 273.15) * 65536.0 / 503.975))
    struct.pack_into(">hBBH", buf, 24, yaw_raw, 0, 0, temp_raw)

    dist_raw = int(round(dist_m / 0.005))
    for ch in range(EMX_PIXELS_PER_COLUMN):
        struct.pack_into(">HBB", buf, 32 + ch * 4, dist_raw, intensity, 0)
    return bytes(buf)


def _build_emx_msop_1004_packet(
    *,
    pkt_seq: int = 1,
    yaw_deg: float = 0.0,
    dist_m: float = 2.0,
    intensity: int = 160,
    return_mode: int = 1,
) -> bytes:
    """Build a valid 1004-byte (240-ch) live RoboSense EMX MSOP packet."""
    buf = bytearray(EMX_MSOP_LEN_240)
    buf[0:4] = EMX_MSOP_MAGIC
    struct.pack_into(">HhBB", buf, 4, pkt_seq, 0, return_mode, 0)
    buf[21] = 10
    yaw_raw = int(round(yaw_deg * 512.0))
    struct.pack_into(">hBBH", buf, 24, yaw_raw, 0, 0, 0x2003)
    dist_raw = int(round(dist_m / 0.005))
    for ch in range(EMX_PIXELS_240):
        struct.pack_into(">HBB", buf, 32 + ch * 4, dist_raw, intensity, 0x40)
    return bytes(buf)


def _build_emx_difop_256_packet(temp_c: float = 49.8) -> bytes:
    """Build a 256-byte live EMX DIFOP packet carrying XADC temperature."""
    buf = bytearray(EMX_DIFOP_256_LEN)
    buf[0:4] = EMX_DIFOP_MAGIC
    temp_raw = int(round((temp_c + 273.15) * 65536.0 / 503.975))
    struct.pack_into(">H", buf, EMX_DIFOP_256_TEMP_OFFSET, temp_raw)
    return bytes(buf)


def _build_emx_difop2_1060_packet(pitch_deg_value: float = 0.0) -> bytes:
    """Build a 1060-byte live EMX DIFOP2 packet carrying 240 pitch angles."""
    buf = bytearray(EMX_DIFOP2_1060_LEN)
    buf[0:4] = EMX_DIFOP2_MAGIC
    raw_angle = int(round(pitch_deg_value / 0.005))
    for ch in range(EMX_PIXELS_240):
        struct.pack_into(">h", buf, EMX_DIFOP2_1060_PITCH_OFFSET + ch * 2, raw_angle)
    return bytes(buf)


def _build_emx_difop_2_1_packet(pitch_deg_value: float = 0.0) -> bytes:
    """Build a 654-byte RSEMXDifop2_1Pkt setting all 192 pitch angles."""
    buf = bytearray(654)
    buf[0:8] = bytes([0xA5, 0xFF, 0x00, 0x5A, 0x11, 0x11, 0x55, 0x55])
    raw_angle = int(round(pitch_deg_value / 0.005))
    for ch in range(EMX_PIXELS_PER_COLUMN):
        struct.pack_into(">h", buf, 140 + ch * 2, raw_angle)
    return bytes(buf)


class RoboSenseEMXDecoderTests(unittest.TestCase):
    def test_emx_default_model_and_192_channels(self):
        adapter = create_adapter("robosense")
        info = adapter.get_device_info()
        self.assertEqual(info.model, "RS-LiDAR-EMX")
        self.assertEqual(info.channels, 192)

    def test_decode_msop_and_frame_splitting(self):
        dec = EMXPacketDecoder()
        p1 = _build_emx_msop_packet(pkt_seq=1, yaw_deg=0.0, dist_m=10.0, intensity=255, temp_c=42.0)
        p2 = _build_emx_msop_packet(pkt_seq=2, yaw_deg=10.0, dist_m=20.0, intensity=128, temp_c=42.0)
        p_next = _build_emx_msop_packet(pkt_seq=1, yaw_deg=0.0, dist_m=10.0, temp_c=42.0)

        self.assertIsNone(dec.feed_msop(p1))
        self.assertIsNone(dec.feed_msop(p2))
        frame = dec.feed_msop(p_next)

        self.assertIsNotNone(frame)
        self.assertEqual(frame.point_count, 2 * EMX_PIXELS_PER_COLUMN)
        self.assertEqual(frame.model, "RS-LiDAR-EMX")
        self.assertAlmostEqual(dec.temperature_c, 42.0, delta=0.2)
        self.assertIsNotNone(frame.ring_ids)
        self.assertEqual(int(frame.ring_ids.max()), 191)

    def test_decode_difop_updates_pitch_angles(self):
        dec = EMXPacketDecoder()
        self.assertFalse(dec.angles_from_difop)
        difop = _build_emx_difop_2_1_packet(pitch_deg_value=0.0)
        self.assertTrue(dec.decode_difop(difop))
        self.assertTrue(dec.angles_from_difop)

        pkt = _build_emx_msop_packet(pkt_seq=1, yaw_deg=0.0, dist_m=15.0)
        decoded = dec.decode_msop_points(pkt)
        self.assertIsNotNone(decoded)
        pts, _ints, _rings, _seq = decoded
        # With pitch=0 and yaw=0, all points lie at (15.0, 0.0, 0.0)
        self.assertAlmostEqual(float(pts[0, 0]), 15.0, places=3)
        self.assertAlmostEqual(float(pts[0, 1]), 0.0, places=3)
        self.assertAlmostEqual(float(pts[0, 2]), 0.0, places=3)

    def test_pcap_decoder_supports_emx_812b_packets(self):
        pkt = _build_emx_msop_packet(pkt_seq=1, yaw_deg=0.0, dist_m=12.0, intensity=180)
        pts, ints = viewer._decode_robosense(pkt)
        self.assertEqual(len(pts), EMX_PIXELS_PER_COLUMN)
        self.assertEqual(len(ints), EMX_PIXELS_PER_COLUMN)

    def test_decode_live_1004b_msop_256b_difop_and_1060b_difop2(self):
        dec = EMXPacketDecoder()
        self.assertTrue(dec.decode_difop(_build_emx_difop_256_packet(temp_c=49.8)))
        self.assertAlmostEqual(dec.temperature_c, 49.8, delta=0.2)
        self.assertFalse(dec.angles_from_difop)

        self.assertTrue(dec.decode_difop(_build_emx_difop2_1060_packet(pitch_deg_value=0.0)))
        self.assertTrue(dec.angles_from_difop)
        self.assertEqual(dec.active_channels, EMX_PIXELS_240)

        p1 = _build_emx_msop_1004_packet(pkt_seq=1, yaw_deg=0.0, dist_m=3.0)
        p2 = _build_emx_msop_1004_packet(pkt_seq=2, yaw_deg=0.0, dist_m=3.0)
        p_next = _build_emx_msop_1004_packet(pkt_seq=1, yaw_deg=0.0, dist_m=3.0)

        self.assertIsNone(dec.feed_msop(p1))
        self.assertIsNone(dec.feed_msop(p2))
        frame = dec.feed_msop(p_next)
        self.assertIsNotNone(frame)
        self.assertEqual(frame.point_count, 2 * EMX_PIXELS_240)
        self.assertAlmostEqual(float(frame.points[0, 0]), 3.0, places=3)
        self.assertAlmostEqual(float(frame.points[0, 2]), 0.0, places=3)
        # 1004B MSOP must not clobber valid DIFOP temperature with bogus XADC value
        self.assertAlmostEqual(dec.temperature_c, 49.8, delta=0.2)

        pts, ints = viewer._decode_robosense(p1)
        self.assertEqual(len(pts), EMX_PIXELS_240)
        self.assertEqual(len(ints), EMX_PIXELS_240)

    def test_live_udp_mode_receives_real_socket_packets(self):
        # Allocate two ephemeral free UDP ports for loopback test
        s1 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s1.bind(("127.0.0.1", 0))
        msop_port = s1.getsockname()[1]
        s1.close()

        s2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s2.bind(("127.0.0.1", 0))
        difop_port = s2.getsockname()[1]
        s2.close()

        adapter = create_adapter(
            "robosense",
            model="RS-LiDAR-EMX",
            mode="udp",
            bind_ip="127.0.0.1",
            msop_port=msop_port,
            difop_port=difop_port,
        )
        received = []
        adapter.connect()
        try:
            adapter.start_stream(lambda f: received.append(f))
            time.sleep(0.1)
            sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                try:
                    sender.sendto(_build_emx_difop_2_1_packet(0.0), ("127.0.0.1", difop_port))
                except PermissionError:
                    self.skipTest("UDP sendto restricted in sandbox environment")
                sender.sendto(_build_emx_msop_packet(pkt_seq=1, dist_m=8.0), ("127.0.0.1", msop_port))
                sender.sendto(_build_emx_msop_packet(pkt_seq=2, dist_m=8.0), ("127.0.0.1", msop_port))
                # Wrap pkt_seq back to 1 to trigger frame split
                sender.sendto(_build_emx_msop_packet(pkt_seq=1, dist_m=8.0), ("127.0.0.1", msop_port))
            finally:
                sender.close()

            deadline = time.time() + 2.0
            while time.time() < deadline and not received:
                time.sleep(0.05)

            info = adapter.get_device_info()
            self.assertGreaterEqual(info.extra["msop_packets"], 3)
            self.assertGreaterEqual(info.extra["difop_packets"], 1)
            self.assertTrue(info.extra["angles_calibrated"])
        finally:
            adapter.disconnect()

        self.assertTrue(received)
        self.assertEqual(received[0].point_count, 2 * EMX_PIXELS_PER_COLUMN)


class RoboSenseEMXApiTests(unittest.TestCase):
    def setUp(self):
        app_module._lidar.disconnect()
        self.client = app_module.app.test_client()

    def tearDown(self):
        app_module._lidar.disconnect()

    def test_network_endpoint_and_emx_sim_connect(self):
        net_resp = self.client.get("/api/lidar/network")
        self.assertEqual(net_resp.status_code, 200)
        net_data = net_resp.get_json()
        self.assertEqual(net_data["default_msop_port"], 6699)
        self.assertEqual(net_data["default_difop_port"], 7788)

        conn_resp = self.client.post(
            "/api/lidar/connect",
            json={
                "vendor": "robosense",
                "model": "RS-LiDAR-EMX",
                "mode": "sim",
                "msop_port": 6699,
                "difop_port": 7788,
                "frame_rate": 20,
                "points_per_frame": 1200,
            },
        )
        self.assertEqual(conn_resp.status_code, 200)
        body = conn_resp.get_json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["status"]["device"]["model"], "RS-LiDAR-EMX")
        self.assertEqual(body["status"]["device"]["channels"], 192)


if __name__ == "__main__":
    unittest.main()
