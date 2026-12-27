"""新版本联调契约测试：成员一状态输出、成员四 Live2D 驱动、成员二 risk 列表。"""
from __future__ import annotations

import io
import re
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from intervention_service.app import create_app
from intervention_service.avatar import (
    EMOTION_RULES,
    INTENT_EXPRESSION,
    _speakable,
    build_drive_script,
)
from intervention_service.config import Settings
from intervention_service.decision import decide
from intervention_service.lipsync import wav_mouth_envelope
from intervention_service.loneliness import assess_loneliness


def _loud_wav() -> bytes:
    """前静音、后高振幅的 PCM16 WAV，用于验证音量包络归一化。"""
    rate = 8000
    frames = bytearray()
    for i in range(rate):
        amp = 0 if i < rate // 2 else 16000
        frames.extend(struct.pack("<h", amp))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(bytes(frames))
    return buf.getvalue()


class Member1ContractTest(unittest.TestCase):
    def test_perception_contract_raises_score_and_conflict(self):
        base = assess_loneliness("我很好，没事的。")
        result = assess_loneliness(
            "我很好，没事的。",
            perception={
                "state": {"valence": -0.7, "arousal": -0.5, "expr": {"Sad": 0.8, "Happy": 0.05}},
                "conflict": {"score": 0.85, "evidence": ["au06_low_au12_high"]},
                "willingness": {"score": 0.72, "level": "先短句试探"},
                "decision": "可主动搭话",
            },
        )
        self.assertGreater(result["score"], base["score"])
        self.assertGreater(result["perception_score"], 0.0)
        self.assertTrue(result["contradiction"])
        self.assertEqual(result["willingness_level"], "先短句试探")
        self.assertEqual(result["member1_decision"], "可主动搭话")
        self.assertIn("成员一", "".join(result["evidence"]))

    def test_perception_fields_independent(self):
        result = assess_loneliness(
            "",
            state={"valence": -0.8, "arousal": 0.0, "expr": {"Sad": 0.9}},
            conflict=0.6,
            willingness={"score": 0.5, "level": "只做安全确认"},
        )
        self.assertGreater(result["perception_score"], 0.5)
        self.assertTrue(result["contradiction"])
        self.assertEqual(result["level"], "high")

    def test_willingness_level_suppresses_proactive(self):
        assessment = {"score": 0.9, "kind": "low_mood", "contradiction": False}
        self.assertFalse(decide(assessment, willingness_level="只做安全确认").proactive_speak)
        mid = decide(assessment, willingness_level="先短句试探")
        self.assertFalse(mid.proactive_speak)
        self.assertIn("先短句试探", mid.reason)
        self.assertTrue(decide(assessment, willingness_level="可主动搭话").proactive_speak)


class Member4ContractTest(unittest.TestCase):
    def test_live2d_expression_by_intent(self):
        script = build_drive_script(
            "我在呢，想聊聊的时候叫我。", 2000, {"level": "high"}, "comfort",
            intent="family", risk=[], source="rule",
        )
        self.assertEqual(script["live2d_expression"], "Sad.exp3.json")
        self.assertTrue(script["speakable"])
        self.assertEqual(script["intent"], "family")
        self.assertEqual(script["source"], "rule")

    def test_live2d_expression_by_keywords_and_level(self):
        self.assertEqual(
            build_drive_script("今天有件高兴事", 2000)["live2d_expression"],
            "Smile.exp3.json",
        )
        self.assertEqual(
            build_drive_script("我在呢。", 2000, {"level": "high"})["live2d_expression"],
            "Sad.exp3.json",
        )
        self.assertEqual(
            build_drive_script("我在呢。", 2000)["live2d_expression"],
            "Normal.exp3.json",
        )

    def test_speakable_gate_matches_receiver(self):
        self.assertFalse(build_drive_script("先别操作", 1000, intent="privacy", risk=[])["speakable"])
        self.assertFalse(build_drive_script("好，慢慢想", 1000, intent="wait")["speakable"])
        self.assertFalse(build_drive_script("我会转告", 1000, risk=["payment", "credential"])["speakable"])
        self.assertTrue(build_drive_script("我在呢", 1000, intent="listen", risk=[])["speakable"])

    def test_mouth_open_envelope(self):
        envelope = wav_mouth_envelope(_loud_wav(), buckets=8)
        self.assertEqual(len(envelope), 8)
        self.assertAlmostEqual(max(envelope), 1.0, places=3)
        self.assertLess(envelope[0], envelope[-1])


class Member4TruthSourceTest(unittest.TestCase):
    """协议 4.9 / 8.1 T9：成员四 config.js 与 receiver.js:canSpeak 是唯一真相源。"""

    @classmethod
    def setUpClass(cls):
        cls.repo = Path(__file__).resolve().parents[2]
        cls.config_js = (cls.repo / "task4-digital-human/receiver/config.js").read_text(encoding="utf-8")
        cls.receiver_js = (cls.repo / "task4-digital-human/receiver/receiver.js").read_text(encoding="utf-8")

    def test_emotion_rules_match_config_js(self):
        start = self.config_js.index("EMOTION_RULES:")
        end = self.config_js.index("INTENT_EXPRESSION:")
        block = self.config_js[start:end]
        expected = [
            (m.group(1), re.findall(r'"([^"]+)"', m.group(2)))
            for m in re.finditer(
                r'\{\s*expression:\s*"([^"]+)",\s*keywords:\s*\[(.*?)\]\s*\}',
                block,
                re.S,
            )
        ]
        self.assertEqual([(name, list(words)) for name, words in EMOTION_RULES], expected)

    def test_intent_expression_match_config_js(self):
        start = self.config_js.index("INTENT_EXPRESSION:")
        block = self.config_js[start:]
        expected = dict(re.findall(r'(\w+):\s*"([^"]+)"', block))
        self.assertEqual(INTENT_EXPRESSION, expected)
        self.assertNotIn("normal", INTENT_EXPRESSION)

    def test_speakable_matches_receiver_can_speak(self):
        for needle in ('data.intent === "privacy"', 'data.intent === "wait"', "data.risk.length > 0"):
            self.assertIn(needle, self.receiver_js)
        for intent in (None, "listen", "family", "joy", "wait", "privacy"):
            for risk in ([], ["payment"], None):
                guarded = intent == "privacy" or not isinstance(risk, list) or len(risk) > 0
                wait = intent == "wait"
                self.assertEqual(_speakable(intent, risk), not (guarded or wait))


class IntegratedAppTest(unittest.TestCase):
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

    def test_intervene_with_member1_contract_and_member4_drive(self):
        response = self.client.post("/api/intervene", json={
            "elder_id": "elder-p1",
            "text": "我很好，没事的。",
            "perception": {
                "state": {"valence": -0.7, "arousal": -0.5, "expr": {"Sad": 0.8}},
                "conflict": {"score": 0.85},
                "willingness": {"score": 0.72, "level": "先短句试探"},
                "decision": "可主动搭话",
            },
            "intent": "family",
            "risk": [],
            "source": "rule",
            "send_notice": False,
        })
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["assessment"]["contradiction"])
        self.assertEqual(body["assessment"]["willingness_level"], "先短句试探")
        self.assertFalse(body["decision"]["proactive_speak"])
        self.assertEqual(body["drive"]["live2d_expression"], "Sad.exp3.json")
        self.assertTrue(body["drive"]["speakable"])
        self.assertEqual(body["drive"]["intent"], "family")

    def test_risk_list_and_privacy_gate(self):
        response = self.client.post("/api/intervene", json={
            "elder_id": "elder-p2",
            "text": "想孩子，孤单，没人说话。",
            "risk": ["payment", "credential"],
            "intent": "privacy",
            "send_notice": False,
        })
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertFalse(body["decision"]["proactive_speak"])
        self.assertFalse(body["decision"]["notify_family"])
        self.assertEqual(body["drive"]["live2d_expression"], "Normal.exp3.json")
        self.assertFalse(body["drive"]["speakable"])
        self.assertEqual(body["drive"]["risk"], ["payment", "credential"])

    def test_drive_endpoint_accepts_member1_contract(self):
        response = self.client.post("/api/avatar/drive", json={
            "text": "我在呢，慢慢说。",
            "state": {"valence": -0.6, "arousal": -0.4, "expr": {"Sad": 0.7}},
            "conflict": {"score": 0.6},
            "intent": "listen",
        })
        self.assertEqual(response.status_code, 200)
        drive = response.json()["drive"]
        self.assertEqual(drive["live2d_expression"], "Normal.exp3.json")
        self.assertTrue(drive["speakable"])

    def test_feedback_records_source(self):
        response = self.client.post("/api/family-feedback", json={
            "event": "family_feedback",
            "source": "member5",
            "feedback_id": "fb-src-1",
            "notice_id": "m3-x",
            "action": "not_helpful",
        })
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["feedback"]["source"], "member5")


if __name__ == "__main__":
    unittest.main()
