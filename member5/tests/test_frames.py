from __future__ import annotations

import base64
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from capture_service.app import create_app
from tests.helpers import frame_payload, make_image_bytes, make_settings, stub_http


class FrameTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data_dir = Path(tmp.name)

    def make_client(self, **overrides) -> TestClient:
        app = create_app(make_settings(self.data_dir, **overrides))
        return self.enterContext(TestClient(app))

    def test_quality_only_when_member1_not_configured(self):
        client = self.make_client()
        image = make_image_bytes(64, 48, noise=True, fmt="PNG")
        response = client.post("/api/capture/frames", json=frame_payload(image))
        self.assertEqual(response.status_code, 202, response.text)
        body = response.json()
        self.assertTrue(body["accepted"])
        self.assertFalse(body["forwarded"])
        self.assertEqual(body["reason"], "not_configured")
        quality = body["quality"]
        self.assertGreater(quality["brightness"], 100.0)
        self.assertGreater(quality["sharpness"], 30.0)
        self.assertEqual(quality["warnings"], [])
        self.assertEqual(quality["client_fps"], 2.0)
        self.assertIsNone(quality["face_present"])
        # 原始帧不落盘：没有生成任何数据文件
        self.assertEqual(list(self.data_dir.glob("*")), [])

    def test_forward_to_member1(self):
        with stub_http() as (url, calls, _):
            client = self.make_client(perception_url=url)
            image = make_image_bytes(80, 60, noise=True, fmt="PNG")
            payload = frame_payload(
                image, width=80, height=60, mime="image/png", seq=7,
                session_id="sess-forward", face_present=True, client_fps=2.5,
            )
            response = client.post("/api/capture/frames", json=payload)
            self.assertEqual(response.status_code, 200, response.text)
            body = response.json()
            self.assertTrue(body["forwarded"])
            self.assertEqual(body["status_code"], 200)
            self.assertEqual(body["quality"]["face_present"], True)

            self.assertEqual(len(calls), 1)
            sent = calls[0]["payload"]
            self.assertEqual(sent["source"], "member5")
            self.assertEqual(sent["session_id"], "sess-forward")
            self.assertEqual(sent["seq"], 7)
            self.assertEqual(sent["width"], 80)
            self.assertEqual(sent["height"], 60)
            self.assertEqual(sent["mime"], "image/png")
            self.assertEqual(base64.b64decode(sent["image_base64"]), image)
            self.assertEqual(sent["quality"]["brightness"], body["quality"]["brightness"])
            self.assertEqual(sent["quality"]["sharpness"], body["quality"]["sharpness"])
            self.assertEqual(sent["quality"]["face_present"], True)
            self.assertEqual(sent["quality"]["client_fps"], 2.5)
            self.assertEqual(sent["quality"]["warnings"], [])

    def test_upstream_error_status_and_unreachable(self):
        with stub_http(codes=[503]) as (url, calls, _):
            client = self.make_client(perception_url=url)
            image = make_image_bytes(64, 48, color=128, fmt="PNG")
            response = client.post("/api/capture/frames", json=frame_payload(image))
            self.assertEqual(response.status_code, 502)
            body = response.json()
            self.assertTrue(body["accepted"])
            self.assertFalse(body["forwarded"])
            self.assertEqual(body["reason"], "upstream_status")
            self.assertEqual(body["status_code"], 503)
            self.assertEqual(len(calls), 1)

        client = self.make_client(perception_url="http://127.0.0.1:1/sink", perception_timeout=0.5)
        response = client.post("/api/capture/frames", json=frame_payload(image))
        self.assertEqual(response.status_code, 502)
        body = response.json()
        self.assertFalse(body["forwarded"])
        self.assertIn(body["reason"], ("upstream_unreachable", "upstream_status"))

    def test_frame_validation(self):
        client = self.make_client()
        image = make_image_bytes(64, 48, color=128, fmt="PNG")

        wrong_size = frame_payload(image, width=65, height=48)
        self.assertEqual(client.post("/api/capture/frames", json=wrong_size).status_code, 422)

        bad_base64 = frame_payload(image)
        bad_base64["image_base64"] = "***not-base64***"
        self.assertEqual(client.post("/api/capture/frames", json=bad_base64).status_code, 422)

        junk = frame_payload(image)
        junk["image_base64"] = base64.b64encode(b"not an image").decode()
        self.assertEqual(client.post("/api/capture/frames", json=junk).status_code, 422)

        wrong_mime = frame_payload(image, mime="image/jpeg")
        self.assertEqual(client.post("/api/capture/frames", json=wrong_mime).status_code, 422)

        gif = frame_payload(image, mime="image/gif")
        self.assertEqual(client.post("/api/capture/frames", json=gif).status_code, 422)

        bad_session = frame_payload(image, session_id="bad id!")
        self.assertEqual(client.post("/api/capture/frames", json=bad_session).status_code, 422)

        extra = frame_payload(image, unexpected=True)
        self.assertEqual(client.post("/api/capture/frames", json=extra).status_code, 422)

        missing_time = frame_payload(image)
        missing_time.pop("captured_at")
        self.assertEqual(client.post("/api/capture/frames", json=missing_time).status_code, 422)

        too_bright = make_image_bytes(64, 48, color=250, fmt="PNG")
        response = client.post("/api/capture/frames", json=frame_payload(too_bright))
        self.assertIn("too_bright", response.json()["quality"]["warnings"])

    def test_frame_size_limit(self):
        client = self.make_client(frame_max_bytes=4096)
        big = make_image_bytes(160, 120, noise=True, fmt="PNG")
        self.assertGreater(len(big), 4096)
        response = client.post("/api/capture/frames", json=frame_payload(big, width=160, height=120))
        self.assertEqual(response.status_code, 413)
        self.assertEqual(list(self.data_dir.glob("*")), [])


if __name__ == "__main__":
    unittest.main()
