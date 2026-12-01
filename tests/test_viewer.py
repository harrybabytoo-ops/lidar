import struct
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np

import app as app_module
import viewer
from app import app
from viewer import load_point_cloud


class ViewerParsingTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def tearDown(self):
        app_module._cleanup_stored_models()

    def test_loads_xyzrgb_text_rows(self):
        content = "\n".join(
            [
                "0 0 0 255 0 0",
                "1 2 3 0 255 0",
                "4 5 6 0 0 255",
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sample.xyz"
            path.write_text(content, encoding="utf-8")

            cloud = load_point_cloud(str(path))

        self.assertEqual(cloud.point_count, 3)
        self.assertIsNotNone(cloud.colors)
        self.assertAlmostEqual(float(cloud.colors[0][0]), 1.0)
        self.assertAlmostEqual(float(cloud.colors[2][2]), 1.0)

    def test_skips_pts_header_and_intensity_column(self):
        content = "\n".join(
            [
                "3",
                "0 0 0 42 255 120 0",
                "1 0 0 84 120 255 0",
                "2 0 0 21 0 120 255",
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sample.pts"
            path.write_text(content, encoding="utf-8")

            cloud = load_point_cloud(str(path))
            payload = cloud.to_preview_payload(max_points=2)

        self.assertEqual(cloud.point_count, 3)
        self.assertEqual(payload["preview_count"], 2)
        self.assertEqual(payload["bounds"]["max"], [2.0, 0.0, 0.0])

    def test_rejects_unsupported_extension(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sample.obj"
            path.write_text("0 0 0", encoding="utf-8")

            with self.assertRaises(ValueError):
                load_point_cloud(str(path))

    def test_preview_api_returns_payload(self):
        response = self.client.post(
            "/api/preview",
            data={
                "max_points": "10000",
                "file": (BytesIO(b"0,0,0\n1,1,1\n2,2,2\n"), "sample.csv"),
            },
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["format"], ".csv")
        self.assertEqual(payload["point_count"], 3)
        self.assertEqual(payload["preview_count"], 3)

    def test_preview_api_supports_chinese_filename(self):
        response = self.client.post(
            "/api/preview",
            data={
                "file": (BytesIO(b"0 0 0\n1 2 3\n"), "测试点云.xyz"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["filename"], "测试点云.xyz")
        self.assertEqual(payload["point_count"], 2)

    def test_upload_model_supports_chinese_filename_and_rejects_3ds(self):
        ok_resp = self.client.post(
            "/api/upload-model",
            data={"model": (BytesIO(b"solid a\nendsolid a\n"), "激光雷达模型.stl")},
            content_type="multipart/form-data",
        )
        self.assertEqual(ok_resp.status_code, 200)
        data = ok_resp.get_json()
        self.assertEqual(data["filename"], "激光雷达模型.stl")
        self.assertTrue(data["url"].endswith(".stl"))

        fetch_resp = self.client.get(data["url"])
        self.assertEqual(fetch_resp.status_code, 200)
        fetch_resp.close()

        bad_resp = self.client.post(
            "/api/upload-model",
            data={"model": (BytesIO(b"dummy"), "legacy.3ds")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_resp.status_code, 400)

    def test_filters_non_finite_points(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nan.xyz"
            path.write_text("0 0 0\nnan 1 2\n1 2 inf\n3 4 5\n", encoding="utf-8")
            cloud = load_point_cloud(str(path))
            payload = cloud.to_preview_payload()

        self.assertEqual(cloud.point_count, 2)
        self.assertEqual(payload["bounds"]["min"], [0.0, 0.0, 0.0])
        self.assertEqual(payload["bounds"]["max"], [3.0, 4.0, 5.0])

    def test_normalizes_16bit_las_colors(self):
        colors_16 = np.array([[65535, 32768, 0], [0, 16384, 65535]], dtype=np.float32)
        norm = viewer._normalize_colors(colors_16)
        self.assertAlmostEqual(float(norm[0, 0]), 1.0, places=4)
        self.assertAlmostEqual(float(norm[0, 1]), 32768.0 / 65535.0, places=4)
        self.assertAlmostEqual(float(norm[1, 1]), 16384.0 / 65535.0, places=4)

    def test_hesai_pandar64_decoder_handles_all_64_channels(self):
        self.assertEqual(len(viewer._HESAI_ELEV[64]), 64)
        blocks = bytearray()
        for b in range(6):
            blocks += struct.pack("<HH", 0xEEFF, b * 100)
            for _ in range(64):
                blocks += struct.pack("<HB", 1000, 128)
        pts, ints = viewer._decode_hesai_pandar(bytes(blocks))
        self.assertEqual(len(pts), 6 * 64)
        self.assertEqual(len(ints), 6 * 64)

    def test_text_cloud_extracts_intensity_channel(self):
        content = "\n".join([
            "0 0 0 10",
            "1 0 0 60",
            "2 0 0 110",
        ])
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "intensity.txt"
            path.write_text(content, encoding="utf-8")
            cloud = load_point_cloud(str(path))
            payload = cloud.to_preview_payload()

        self.assertTrue(payload["has_intensity"])
        self.assertIsNotNone(cloud.intensities)
        self.assertAlmostEqual(float(cloud.intensities[0]), 0.0, places=4)
        self.assertAlmostEqual(float(cloud.intensities[1]), 0.5, places=4)
        self.assertAlmostEqual(float(cloud.intensities[2]), 1.0, places=4)

    def test_export_point_cloud_ply_and_xyz(self):
        pts = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], dtype=np.float32)
        ints = np.array([0.25, 0.75], dtype=np.float32)

        ply_bytes = viewer.export_point_cloud_bytes(pts, fmt="ply", intensities=ints)
        ply_text = ply_bytes.decode("utf-8")
        self.assertIn("element vertex 2", ply_text)
        self.assertIn("property float intensity", ply_text)
        self.assertIn("end_header", ply_text)

        xyz_bytes = viewer.export_point_cloud_bytes(pts, fmt="xyz", intensities=ints)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "exported.xyz"
            out_path.write_bytes(xyz_bytes)
            reloaded = load_point_cloud(str(out_path))
        self.assertEqual(reloaded.point_count, 2)
        self.assertIsNotNone(reloaded.intensities)

    def test_sample_playlist_and_preview_api(self):
        resp = self.client.get("/api/samples")
        self.assertEqual(resp.status_code, 200)
        samples = resp.get_json()["samples"]
        self.assertGreaterEqual(len(samples), 1)

        first_id = samples[0]["id"]
        preview = self.client.get(f"/api/samples/{first_id}?max_points=5000")
        self.assertEqual(preview.status_code, 200)
        data = preview.get_json()
        self.assertTrue(data["is_sample"])
        self.assertEqual(data["sample_id"], first_id)
        self.assertGreater(data["point_count"], 0)
        self.assertLessEqual(data["preview_count"], 5000)

        # Path traversal should be rejected
        bad = self.client.get("/api/samples/..%2Fapp.py")
        self.assertIn(bad.status_code, (400, 404))


if __name__ == "__main__":
    unittest.main()
