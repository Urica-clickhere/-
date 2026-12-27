"""Synthetic audio only. Exercise the shipped ensemble, not a fixed classifier."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np

from voice_security.api import create_app
from voice_security.endpoint import Endpoint
from voice_security.turn_gru import TurnPolicy, TurnWindow, features


def probe():
    t = np.arange(146 * 320) / 16000
    voice = 1600 * np.sin(300*np.pi*t + 4*np.sin(17*t)) * (.55 + .45*np.cos(4*np.pi*t))
    samples = np.r_[voice, np.zeros(15*320)] + np.random.default_rng(123).normal(0, 5, 161*320)
    return samples.astype("<i2").tobytes()


SAMPLE = probe()
QUIET = bytes(640)


class ASR:
    def transcribe(self, pcm):
        return "今天想去公园"


@patch.dict("os.environ", {"A22_M1_DIALOGUE_URL": "", "A22_M3_DIALOGUE_URL": ""})
class TestTurnGRU(unittest.TestCase):
    def test_frozen_ensemble_and_guard(self):
        policy = TurnPolicy()
        self.assertEqual(policy.mode, "gru")
        x = features(SAMPLE)
        self.assertEqual(x.shape, (80, 34))
        np.testing.assert_array_equal(x, features(SAMPLE[:-640] + QUIET))
        self.assertAlmostEqual(policy.model.score(x), .87454, delta=.003)
        self.assertTrue(policy.predict(SAMPLE))
        self.assertFalse(policy.predict(QUIET * 161))
        self.assertEqual(policy.stats(), dict(mode="gru", calls=2, positive=1))

    def test_short_history_and_reset(self):
        w = TurnWindow()
        for _ in range(159):
            self.assertIsNone(w.push(QUIET, 0))
        self.assertIsNone(w.push(QUIET, 15))
        self.assertIsNone(w.push(QUIET, 15))
        w.push(QUIET, 0)
        self.assertEqual(w.push(QUIET, 15), QUIET*161)
        w.clear()
        self.assertIsNone(w.push(QUIET, 15))

    def test_untrusted_or_missing_weights(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"test.npz"
            for missing in (True, False):
                if not missing:
                    p.write_bytes(b"not the released weights")
                policy = TurnPolicy(path=p)
                self.assertEqual(policy.mode, "fallback")
                self.assertFalse(policy.predict(SAMPLE))

    def test_numeric_or_runtime_error_falls_back(self):
        for kwargs in (dict(return_value=float("nan")), dict(side_effect=RuntimeError)):
            policy = TurnPolicy()
            with patch.object(policy.model, "score", **kwargs):
                self.assertFalse(policy.predict(SAMPLE))
            self.assertEqual(policy.mode, "fallback")
            self.assertIsNone(policy.model)

    def test_hold_does_not_stack(self):
        for slow, base in ((False, 65), (True, 90)):
            d = Endpoint(slow)
            for offset in range(0, len(SAMPLE), 640):
                d.feed(SAMPLE[offset:offset+640])
            self.assertEqual(d.pause, 15)
            d.protect_gap()
            d.protect_gap()
            self.assertEqual(d.wait_frames, base+15)
            for _ in range(base-15):
                self.assertIsNone(d.feed(QUIET))
            d.defer()
            d.protect_gap()
            self.assertEqual(d.wait_frames, base+30)
            d.take()
            self.assertEqual(d.wait_frames, base)
            d.longest_pause = 120
            d.audio.extend(SAMPLE)
            d.pause = 15
            d.protect_gap()
            self.assertEqual(d.wait_frames, 120)

    @patch("voice_security.api.tts.available", return_value=False)
    def test_real_websocket_extends_and_cancels(self, _tts):
        for slow, pause in ((0, 70), (1, 95)):
            for enabled in (False, True):
                policy = TurnPolicy(enabled=enabled)
                with TestClient(create_app(ASR(), model="", turn_policy=policy)) as client:
                    with client.websocket_connect(f"/ws/voice?events=1&slow={slow}") as ws:
                        for i in range(0, len(SAMPLE), 640):
                            ws.send_bytes(SAMPLE[i:i+640])
                        for _ in range(pause - 15):
                            ws.send_bytes(QUIET)
                        self.assertEqual(ws.receive_json()["event"], "pending")
                        if enabled:
                            for i in range(0, 640*4, 640):
                                ws.send_bytes(SAMPLE[i:i+640])
                            self.assertEqual(ws.receive_json()["event"], "resumed")
                            ws.send_text("finish")
                        self.assertEqual(ws.receive_json()["event"], "endpoint")
                        self.assertEqual(ws.receive_json()["event"], "reply")
                        self.assertEqual(client.get("/health").json()["turn_model"],
                                         dict(mode="gru" if enabled else "rules",
                                              calls=int(enabled), positive=int(enabled)))

    def test_failed_inference_still_returns_reply_and_next_turn(self):
        policy = TurnPolicy()
        with patch.object(policy.model, "score", side_effect=RuntimeError):
            with TestClient(create_app(ASR(), model="", turn_policy=policy)) as client:
                with client.websocket_connect("/ws/voice") as ws:
                    for _ in range(2):
                        for i in range(0, len(SAMPLE), 640):
                            ws.send_bytes(SAMPLE[i:i+640])
                        for _ in range(50):
                            ws.send_bytes(QUIET)
                        self.assertEqual(ws.receive_json()["event"], "endpoint")
                        self.assertEqual(ws.receive_json()["event"], "reply")
                    self.assertEqual(policy.mode, "fallback")
