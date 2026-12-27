from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from capture_service import APP_ID, SCHEMA_VERSION, __version__
from capture_service.app import create_app
from capture_service.config import Settings
from tests.helpers import make_settings, notice_payload, stub_http


class PageAndStatusTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data_dir = Path(tmp.name)
        app = create_app(make_settings(self.data_dir, frame_interval_ms=750, resume_delay_ms=1234))
        self.client = self.enterContext(TestClient(app))

    def test_pages_and_static_assets(self):
        capture = self.client.get("/")
        self.assertEqual(capture.status_code, 200)
        self.assertIn("采集控制台", capture.text)
        self.assertIn("/static/capture.js", capture.text)
        self.assertIn("voiceDevice", capture.text)
        self.assertIn("audioLocalFrames", capture.text)
        self.assertIn("turnAudio", capture.text)
        self.assertIn("levelFill", capture.text)
        self.assertEqual(self.client.get("/capture").status_code, 200)

        family = self.client.get("/family")
        self.assertEqual(family.status_code, 200)
        self.assertIn("家属告知", family.text)
        self.assertIn("/static/family.js", family.text)

        script = self.client.get("/static/capture.js")
        self.assertEqual(script.status_code, 200)
        self.assertIn("/ws/capture", script.text)
        family_script = self.client.get("/static/family.js")
        self.assertEqual(family_script.status_code, 200)
        self.assertIn("/family-notices", family_script.text)
        self.assertEqual(self.client.get("/static/style.css").status_code, 200)

    def test_live_page_and_speech_proxy(self):
        self.assertIn('href="/live"', self.client.get("/capture").text)
        self.assertIn('id="avatarCard"', self.client.get("/live").text)
        self.assertEqual(self.client.post("/speak", json={"text": " "}).status_code, 422)
        self.assertEqual(self.client.post("/speak", content=b"x" * 4097).status_code, 413)
        with stub_http([422, 503, 200]) as (url, calls, _):
            voice = url.replace("http://", "ws://").removesuffix("/sink") + "/ws/voice?slow=1"
            settings = make_settings(self.data_dir, voice_ws_url=voice)
            with TestClient(create_app(settings)) as client:
                for expected in (422, 503, 502):  # 最后一次返回 JSON，不能伪装成 WAV
                    result = client.post("/speak", json={"text": "测试回复"})
                    self.assertEqual(result.status_code, expected)
            self.assertEqual([c["path"] for c in calls], ["/speak"] * 3)
            self.assertEqual(calls[0]["payload"], {"text": "测试回复"})

    def test_config_and_health(self):
        config = self.client.get("/api/config").json()
        self.assertEqual(config["app"], APP_ID)
        self.assertEqual(config["version"], __version__)
        self.assertTrue(config["voice_relay_enabled"])
        self.assertFalse(config["perception_configured"])
        self.assertFalse(config["perception_ws_configured"])
        self.assertFalse(config["callback_configured"])
        self.assertEqual(config["schema_version"], SCHEMA_VERSION)
        self.assertEqual(config["frame_interval_ms"], 750)
        self.assertEqual(config["resume_delay_ms"], 1234)
        self.assertIn("thresholds", config)

        health = self.client.get("/health").json()
        self.assertEqual(health["app"], APP_ID)
        self.assertEqual(health["schema_version"], SCHEMA_VERSION)
        self.assertTrue(health["ready"])
        self.assertIn("dependencies", health)
        self.assertFalse(health["perception_ws_configured"])
        self.assertFalse(health["perception_ws_connected"])
        self.assertEqual(health["notices"], 0)
        self.assertEqual(health["feedback"], 0)
        self.assertEqual(health["pending_callbacks"], 0)
        self.assertEqual(health["failed_callbacks"], 0)

    def test_health_reflects_data(self):
        created = self.client.post("/family-notices", json=notice_payload("n-health"))
        self.assertEqual(created.status_code, 201)
        feedback = self.client.post("/family-notices/n-health/feedback", json={"action": "helpful"})
        self.assertEqual(feedback.status_code, 201)
        health = self.client.get("/health").json()
        self.assertEqual(health["notices"], 1)
        self.assertEqual(health["feedback"], 1)
        self.assertEqual(health["pending_callbacks"], 0)

    def test_default_integration_urls(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings.from_env()
        self.assertEqual(settings.perception_url, "http://127.0.0.1:8780/perception/frames")
        self.assertEqual(settings.perception_ws_url, "ws://127.0.0.1:8780/ws/perception")
        self.assertEqual(settings.callback_url, "http://127.0.0.1:8781/api/family-feedback")


if __name__ == "__main__":
    unittest.main()
