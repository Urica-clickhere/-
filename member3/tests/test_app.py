"""FastAPI 应用端到端测试（不改动他人文件，使用临时数据目录）。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from intervention_service.app import create_app
from intervention_service.config import Settings


class AppTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.settings = Settings(
            data_dir=Path(self.tmp.name) / "state",
            voice_url="http://127.0.0.1:59999",
            notice_url="http://127.0.0.1:59998/family-notices",
            http_timeout=0.2,
        )
        self.client = TestClient(create_app(self.settings))

    def tearDown(self):
        self.client.close()
        self.tmp.cleanup()

    def test_health_and_config(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        config = self.client.get("/api/config").json()
        self.assertEqual(config["app"], "a22-member3")
        self.assertTrue(config["notice_configured"])

    def test_assess_endpoint(self):
        response = self.client.post("/api/loneliness/assess", json={
            "text": "想孩子，一个人在家，没人说话。",
            "voice": {"speech_rate_wpm": 100, "pause_ratio": 0.5},
            "vision": {"face_present": True, "face_mood": "sad", "posture": "head_down"},
        })
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["level"], "high")
        self.assertGreaterEqual(body["score"], 0.7)

    def test_drive_endpoint_without_tts(self):
        response = self.client.post("/api/avatar/drive", json={"text": "我在呢，别担心。", "use_tts": False})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertFalse(body["tts_used"])
        self.assertGreater(body["drive"]["duration_ms"], 0)
        self.assertGreater(len(body["drive"]["visemes"]), 0)

    def test_intervene_full_loop(self):
        # 告知与 TTS 都不可达，但仍应产出结构完整的决策与驱动脚本。
        response = self.client.post("/api/intervene", json={
            "elder_id": "elder-a",
            "text": "想孩子，孤单，没人来看我。",
            "voice": {"speech_rate_wpm": 90, "pause_ratio": 0.6, "energy": 0.1},
            "vision": {"face_present": True, "face_mood": "sad", "posture": "head_down"},
        })
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["assessment"]["level"], "high")
        self.assertTrue(body["decision"]["notify_family"])
        self.assertIsNotNone(body["notice"])
        self.assertFalse(body["notice"]["delivered"])
        self.assertIsNotNone(body["drive"])
        self.assertGreater(len(body["drive"]["visemes"]), 0)

    def test_feedback_closure(self):
        first = self.client.post("/api/family-feedback", json={
            "feedback_id": "fb-1",
            "notice_id": "m3-x",
            "elder_id": "elder-a",
            "action": "helpful",
            "note": "已经打电话",
        })
        self.assertEqual(first.status_code, 201)
        second = self.client.post("/api/family-feedback", json={
            "feedback_id": "fb-1",
            "notice_id": "m3-x",
            "action": "helpful",
        })
        self.assertEqual(second.status_code, 200)
        self.assertFalse(second.json()["created"])
        stats = self.client.get("/api/evaluation/stats").json()
        self.assertEqual(stats["feedback"]["helpful"], 1)

    def test_validation(self):
        response = self.client.post("/api/loneliness/assess", json={"unknown": 1})
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
