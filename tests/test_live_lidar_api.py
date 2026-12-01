import time
import unittest

import app as app_module


class LiveLidarApiTests(unittest.TestCase):
    def setUp(self):
        app_module._lidar.disconnect()
        self.client = app_module.app.test_client()

    def tearDown(self):
        app_module._lidar.disconnect()

    def test_vendor_catalog_lists_all_three_vendors(self):
        resp = self.client.get("/api/lidar/vendors")
        self.assertEqual(resp.status_code, 200)
        vendors = resp.get_json()["vendors"]
        keys = {v["key"] for v in vendors}
        self.assertTrue({"hesai", "robosense", "huawei"}.issubset(keys))

    def test_live_stream_lifecycle_frame_config_and_export(self):
        # Connect & auto-start stream
        r_conn = self.client.post(
            "/api/lidar/connect",
            json={
                "vendor": "huawei",
                "model": "MDC-128",
                "frame_rate": 20,
                "points_per_frame": 2000,
                "auto_stream": True,
            },
        )
        self.assertEqual(r_conn.status_code, 200)
        body = r_conn.get_json()
        self.assertTrue(body["ok"])
        self.assertTrue(body["status"]["connected"])
        self.assertTrue(body["status"]["streaming"])
        self.assertEqual(body["status"]["device"]["model"], "MDC-128")

        # Wait for first frame
        frame_payload = None
        deadline = time.time() + 2.0
        while time.time() < deadline:
            r_frame = self.client.get("/api/lidar/frame?max_points=1000")
            self.assertEqual(r_frame.status_code, 200)
            data = r_frame.get_json()
            if data.get("has_frame"):
                frame_payload = data
                break
            time.sleep(0.05)

        self.assertIsNotNone(frame_payload)
        self.assertEqual(frame_payload["point_count"], 2000)
        self.assertEqual(frame_payload["preview_count"], 1000)
        self.assertTrue(frame_payload["has_intensity"])
        self.assertTrue(frame_payload["has_ring"])
        self.assertEqual(len(frame_payload["ring_ids"]), 1000)

        # Request with same since_frame_id should report unchanged if no newer frame
        fid = frame_payload["frame_id"]
        r_same = self.client.get(f"/api/lidar/frame?since_frame_id={fid + 100}")
        self.assertEqual(r_same.status_code, 200)
        self.assertTrue(r_same.get_json().get("unchanged"))

        # Update config dynamically
        r_cfg = self.client.post("/api/lidar/config", json={"frame_rate": 15})
        self.assertEqual(r_cfg.status_code, 200)
        self.assertEqual(r_cfg.get_json()["applied"]["frame_rate"], 15.0)

        # Export current live frame as PLY & XYZ
        r_ply = self.client.get("/api/lidar/export?format=ply")
        self.assertEqual(r_ply.status_code, 200)
        self.assertIn(b"element vertex 2000", r_ply.data)
        r_ply.close()

        r_xyz = self.client.get("/api/lidar/export?format=xyz")
        self.assertEqual(r_xyz.status_code, 200)
        self.assertEqual(len(r_xyz.data.decode("utf-8").strip().splitlines()), 2000)
        r_xyz.close()

        # Pause & resume stream
        r_stop = self.client.post("/api/lidar/stream/stop")
        self.assertEqual(r_stop.status_code, 200)
        self.assertFalse(r_stop.get_json()["status"]["streaming"])

        r_start = self.client.post("/api/lidar/stream/start")
        self.assertEqual(r_start.status_code, 200)
        self.assertTrue(r_start.get_json()["status"]["streaming"])

        # Disconnect
        r_disc = self.client.post("/api/lidar/disconnect")
        self.assertEqual(r_disc.status_code, 200)
        self.assertFalse(r_disc.get_json()["status"]["connected"])

    def test_invalid_requests_return_400(self):
        self.assertEqual(
            self.client.post("/api/lidar/connect", json={"vendor": "unknown"}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/api/lidar/connect", json={"vendor": "hesai", "port": 99999}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/api/lidar/stream/start").status_code,
            400,
        )
        self.assertEqual(
            self.client.get("/api/lidar/export").status_code,
            400,
        )


if __name__ == "__main__":
    unittest.main()
