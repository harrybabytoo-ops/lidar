import io
import struct
import time
import unittest

import numpy as np

import app as app_module
from lidar_adapters import LidarCapability, create_adapter, list_vendors
from lidar_adapters.apple_iphone import unproject_arkit_depth


class IPhoneLidarAdapterTests(unittest.TestCase):
    def test_apple_iphone_registered(self):
        self.assertIn("apple_iphone", list_vendors())
        adapter = create_adapter("apple_iphone")
        info = adapter.get_device_info()
        self.assertEqual(info.vendor, "Apple")
        self.assertEqual(info.model, "iPhone 18 Pro")
        self.assertEqual(info.channels, 320)
        self.assertIn(LidarCapability.RGB_COLOR, info.capabilities)
        self.assertIn(LidarCapability.DEPTH_MAP, info.capabilities)
        self.assertIn(LidarCapability.CONFIDENCE, info.capabilities)

        max_adapter = create_adapter("apple_iphone", model="iPhone 18 Pro Max")
        self.assertEqual(max_adapter.get_device_info().model, "iPhone 18 Pro Max")

    def test_unproject_arkit_depth_and_confidence_filter(self):
        # 2x2 depth map (meters), one pixel outside max_depth, one low confidence
        depth = np.array([[1.0, 2.0], [6.0, 1.5]], dtype=np.float32)
        conf = np.array([[2, 0], [2, 1]], dtype=np.uint8)
        rgb = np.array(
            [[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 0]]],
            dtype=np.uint8,
        )
        # intrinsics: fx=100, fy=100, cx=0, cy=0
        pts, cols, ints = unproject_arkit_depth(
            depth,
            [100.0, 100.0, 0.0, 0.0],
            confidence_map=conf,
            rgb_image=rgb,
            min_depth=0.2,
            max_depth=5.0,
            min_confidence=1,
        )
        # Only (0,0) [d=1.0, conf=2] and (1,1) [d=1.5, conf=1] survive
        self.assertEqual(pts.shape, (2, 3))
        self.assertEqual(cols.shape, (2, 3))
        self.assertEqual(ints.shape, (2,))
        # (0,0) with u=0,v=0,z=1 -> forward X = 1.0, Y = 0, Z = 0
        self.assertAlmostEqual(float(pts[0, 0]), 1.0, places=4)
        self.assertAlmostEqual(float(cols[0, 0]), 1.0, places=4)
        self.assertAlmostEqual(float(ints[0]), 1.0, places=4)
        self.assertAlmostEqual(float(ints[1]), 0.5, places=4)

    def test_sim_mode_emits_rgb_frames(self):
        adapter = create_adapter(
            "apple_iphone",
            model="iPhone 15 Pro",
            mode="sim",
            frame_rate=20.0,
            points_per_frame=300,
        )
        received = []
        adapter.connect()
        try:
            adapter.start_stream(lambda f: received.append(f))
            deadline = time.time() + 2.0
            while time.time() < deadline and not received:
                time.sleep(0.05)
        finally:
            adapter.disconnect()

        self.assertTrue(received)
        frame = received[0]
        self.assertEqual(frame.point_count, 300)
        self.assertIsNotNone(frame.colors)
        self.assertIsNotNone(frame.intensities)
        self.assertEqual(frame.colors.shape, (300, 3))


class IPhoneLidarApiTests(unittest.TestCase):
    def setUp(self):
        app_module._lidar.disconnect()
        self.client = app_module.app.test_client()

    def tearDown(self):
        app_module._lidar.disconnect()

    def test_iphone_info_endpoint(self):
        resp = self.client.get("/api/lidar/iphone/info")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("/api/lidar/iphone/push", data["push_url"])
        self.assertGreaterEqual(len(data["protocols"]), 3)

    def test_push_json_points_and_export_colored_ply(self):
        resp = self.client.post(
            "/api/lidar/iphone/push",
            json={
                "device_model": "iPhone 18 Pro",
                "points": [[1.0, 0.0, 0.5], [2.0, 0.2, -0.1], [3.0, 0.0, 0.0]],
                "colors": [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                "confidences": [2, 1, 0],
                "min_confidence": 1,
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["point_count"], 2)
        self.assertTrue(body["has_color"])

        # Frame endpoint returns RGB colors
        f_resp = self.client.get("/api/lidar/frame")
        self.assertEqual(f_resp.status_code, 200)
        frame_data = f_resp.get_json()
        self.assertTrue(frame_data["has_frame"])
        self.assertTrue(frame_data["has_color"])
        self.assertEqual(len(frame_data["colors"]), 2)
        self.assertEqual(frame_data["vendor"], "Apple")

        # Export PLY preserves red/green/blue properties
        e_resp = self.client.get("/api/lidar/export?format=ply")
        self.assertEqual(e_resp.status_code, 200)
        self.assertIn(b"property uchar red", e_resp.data)
        self.assertIn(b"element vertex 2", e_resp.data)
        e_resp.close()

    def test_push_arkit_depth_map_json(self):
        resp = self.client.post(
            "/api/lidar/iphone/push",
            json={
                "device_model": "iPhone 15 Pro",
                "width": 2,
                "height": 2,
                "depth": [1.0, 1.5, 2.0, 0.0],
                "intrinsics": [120.0, 120.0, 1.0, 1.0],
                "confidence": [2, 2, 1, 0],
                "min_confidence": 1,
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["point_count"], 3)

    def test_push_binary_xyzrgb_stream(self):
        # 2 points of (x, y, z, r, g, b) float32 little-endian
        raw = struct.pack(
            "<12f",
            1.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            2.0, 1.0, 0.5, 0.0, 1.0, 0.0,
        )
        resp = self.client.post(
            "/api/lidar/iphone/push?format=xyzrgb&model=iPhone%2016%20Pro",
            data=raw,
            content_type="application/octet-stream",
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["point_count"], 2)
        self.assertTrue(body["has_color"])

    def test_invalid_push_returns_400(self):
        self.assertEqual(
            self.client.post("/api/lidar/iphone/push", json={"foo": "bar"}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/api/lidar/iphone/push?format=xyz",
                data=b"12345",
                content_type="application/octet-stream",
            ).status_code,
            400,
        )

    def test_mobile_page_and_upload_scan_push(self):
        page = self.client.get("/mobile")
        self.assertEqual(page.status_code, 200)
        self.assertIn("iPhone 18 Pro".encode("utf-8"), page.data)

        resp = self.client.post(
            "/api/lidar/iphone/upload-scan",
            data={
                "device_model": "iPhone 18 Pro",
                "file": (io.BytesIO(b"0 0 0 255 0 0\n1 2 3 0 255 0\n"), "客厅扫描.xyz"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["point_count"], 2)
        self.assertTrue(body["has_color"])
        self.assertEqual(body["device_model"], "iPhone 18 Pro")

        frame = self.client.get("/api/lidar/frame").get_json()
        self.assertTrue(frame["has_frame"])
        self.assertEqual(frame["model"], "iPhone 18 Pro")
        self.assertTrue(frame["has_color"])


if __name__ == "__main__":
    unittest.main()
