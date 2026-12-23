"""孤独感知：文本/语音/视频线索与三模态矛盾检测。"""
from __future__ import annotations

import unittest

from intervention_service.loneliness import LonelinessThresholds, assess_loneliness


class LonelinessTest(unittest.TestCase):
    def test_neutral_low(self):
        result = assess_loneliness("今天天气不错，谢谢。")
        self.assertEqual(result["level"], "low")
        self.assertFalse(result["contradiction"])
        self.assertEqual(result["kind"], "other")

    def test_missing_family_text(self):
        result = assess_loneliness("孩子很久没回来，我一个人在家，想孩子。")
        self.assertEqual(result["kind"], "missing_family")
        self.assertGreater(result["score"], 0.2)

    def test_behavior_only(self):
        result = assess_loneliness(
            "",
            voice={"speech_rate_wpm": 100, "pause_ratio": 0.5, "energy": 0.2},
            vision={"face_present": True, "face_mood": "sad", "posture": "head_down"},
        )
        self.assertGreater(result["behavior_score"], 0.3)
        self.assertIn("low_mood", result["kind"])

    def test_contradiction(self):
        result = assess_loneliness(
            "我很好，没事的。",
            voice={"speech_rate_wpm": 100, "pause_ratio": 0.5},
            vision={"face_present": True, "face_mood": "sad", "posture": "head_down"},
            thresholds=LonelinessThresholds(contradiction_gap=0.1),
        )
        self.assertTrue(result["contradiction"])
        self.assertTrue(result["positive_words"])
        self.assertIn("三模态矛盾", "".join(result["evidence"]))

    def test_high_level(self):
        result = assess_loneliness(
            "想孩子，一个人在家，孤单，没人说话。",
            voice={"speech_rate_wpm": 95, "pause_ratio": 0.6, "energy": 0.15},
            vision={"face_present": True, "face_mood": "sad", "posture": "head_down"},
        )
        self.assertEqual(result["level"], "high")
        self.assertLessEqual(result["score"], 1.0)

    def test_bad_inputs_ignored(self):
        result = assess_loneliness(None, voice="bad", vision=None)
        self.assertEqual(result["score"], 0.0)


if __name__ == "__main__":
    unittest.main()
