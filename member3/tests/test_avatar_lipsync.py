"""数字人驱动脚本与 TTS 音画同步。"""
from __future__ import annotations

import unittest

from intervention_service.avatar import build_drive_script, build_visemes, syllables
from intervention_service.lipsync import InvalidWav, estimate_duration_ms, wav_duration_ms
from tests.helpers import make_wav


class AvatarLipSyncTest(unittest.TestCase):
    def test_syllables_and_visemes(self):
        chars = syllables("你好，世界！")
        self.assertEqual(len(chars), 4)
        visemes = build_visemes("你好，世界！", 2000)
        self.assertEqual(len(visemes), 4)
        self.assertEqual(visemes[0]["t_ms"], 0)
        self.assertEqual(visemes[-1]["end_ms"], 2000)

    def test_drive_script(self):
        script = build_drive_script("我在呢，想聊聊的时候叫我。", 3000, None, "comfort")
        self.assertIn(script["expression"], ("neutral", "caring", "concerned", "smiling"))
        self.assertEqual(script["gesture"], "nod")
        self.assertEqual(script["duration_ms"], 3000)
        self.assertGreater(len(script["visemes"]), 0)

    def test_drive_script_with_dict_assessment(self):
        # HTTP 入口传入的 assessment 是 dict，驱动脚本必须正确读取而非回退默认值。
        script = build_drive_script(
            "我在呢。", 2000, {"level": "high", "contradiction": True}, "check_in"
        )
        self.assertEqual(script["expression"], "concerned")
        self.assertEqual(script["gesture"], "lean_in")
        script2 = build_drive_script("我在呢。", 2000, {"level": "medium"}, "comfort")
        self.assertEqual(script2["expression"], "caring")

    def test_wav_duration(self):
        self.assertEqual(wav_duration_ms(make_wav(1000)), 1000)
        self.assertEqual(wav_duration_ms(make_wav(2500)), 2500)

    def test_invalid_wav(self):
        with self.assertRaises(InvalidWav):
            wav_duration_ms(b"not a wav")

    def test_estimate(self):
        self.assertEqual(estimate_duration_ms("你好"), 560)


if __name__ == "__main__":
    unittest.main()
