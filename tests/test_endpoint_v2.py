"""Synthetic waveform tests for timing and amplitude, not ASR accuracy."""
import unittest

import numpy as np

from voice_security.endpoint import Endpoint, FRAME_BYTES, MAX_FRAMES


SILENCE = bytes(FRAME_BYTES)


def tone(amplitude):
    phase = 2 * np.pi * 250 * np.arange(320) / 16000
    return np.rint(amplitude * np.sin(phase)).astype("<i2").tobytes()


VOICE = tone(1600)


class EndpointV2Tests(unittest.TestCase):
    def feed_open(self, detector, frames):
        for frame in frames:
            self.assertIsNone(detector.feed(frame))

    def test_first_pause_and_pending_boundaries(self):
        for slow, wait in ((False, 65), (True, 90)):
            with self.subTest(slow=slow):
                d = Endpoint(slow=slow)
                self.assertEqual(d.wait_frames, wait)
                self.feed_open(d, [VOICE] * 6 + [SILENCE] * (wait - 21))
                self.assertFalse(d.pending)
                self.feed_open(d, [SILENCE])
                self.assertTrue(d.pending)
                self.feed_open(d, [SILENCE] * 19)
                self.assertTrue(d.pending)
                self.assertEqual(d.feed(SILENCE), VOICE * 6 + SILENCE * wait)
                self.assertFalse(d.pending)
                self.assertEqual(d.take(), b"")

    def test_slow_mode_resumes_after_1500_ms_and_extends_wait(self):
        d = Endpoint(slow=True)
        self.feed_open(d, [VOICE] * 5 + [SILENCE] * 75)
        self.assertTrue(d.pending)
        self.feed_open(d, [VOICE] * 2)
        self.assertFalse(d.pending)
        self.assertEqual(d.wait_frames, 105)
        self.feed_open(d, [SILENCE] * 103 + [VOICE] * 3)
        self.assertEqual(d.wait_frames, 120)
        self.assertTrue(d.take())
        self.assertEqual(d.wait_frames, 90)
        self.assertFalse(d.pending)

    def test_weak_onset_half_amplitude_and_preroll_leave_pcm_unchanged(self):
        for amp in (128, 64):
            with self.subTest(amp=amp):
                d = Endpoint()
                quiet_speech = tone(amp)
                self.feed_open(d, [SILENCE] * 50 + [quiet_speech] * 20)
                self.assertEqual(d.take(), SILENCE * 7 + quiet_speech * 20)
                self.assertFalse(d.pending)

    def test_noise_and_spikes_do_not_open_or_cancel(self):
        rng = np.random.default_rng(58)
        d = Endpoint()
        for rms in (3, 80, 320):
            noise = rng.normal(0, rms, (100, 320)).astype("<i2")
            self.feed_open(d, (frame.tobytes() for frame in noise))
            self.assertFalse(d.take())
        self.feed_open(d, [SILENCE] * 100 + [tone(32000)] + [SILENCE] * 2)
        self.assertFalse(d.take())
        self.feed_open(d, [VOICE] * 5 + [SILENCE] * 55 + [tone(32000)])
        self.assertTrue(d.pending)
        self.feed_open(d, [SILENCE] * 8)
        self.assertTrue(d.feed(SILENCE))

    def test_learned_background_suppresses_weaker_cross_talk(self):
        d = Endpoint()
        rng = np.random.default_rng(81)
        room = rng.normal(0, 80, (120, 320)).astype("<i2")
        self.feed_open(d, (frame.tobytes() for frame in room))
        self.feed_open(d, [tone(170)] * 10)
        self.assertFalse(d.take())
        self.feed_open(d, [VOICE] * 8)
        self.assertEqual(d.take(), VOICE * 8)

    def test_45_second_limit_resets_state(self):
        d = Endpoint()
        self.feed_open(d, [VOICE] * (MAX_FRAMES - 1))
        with self.assertRaisesRegex(ValueError, "45 seconds"):
            d.feed(VOICE)
        self.assertFalse(d.pending)
        self.assertEqual(d.take(), b"")
        self.feed_open(d, [VOICE] * 3)
        self.assertEqual(d.take(), VOICE * 3)
        with self.assertRaises(ValueError):
            d.feed(b"x")


if __name__ == "__main__":
    unittest.main()
