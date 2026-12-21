from __future__ import annotations

import math
import unittest

import numpy as np

from capture_service.quality import (
    AUDIO_FRAME_BYTES,
    AUDIO_SAMPLES,
    AudioQualityMonitor,
    FrameError,
    QualityThresholds,
    audio_frame_metrics,
    video_frame_quality,
)
from tests.helpers import make_image_bytes


def make_pcm(amplitude: float = 0.0, frequency: float = 440.0) -> bytes:
    if amplitude == 0.0:
        samples = np.zeros(AUDIO_SAMPLES, dtype=np.int16)
    else:
        t = np.arange(AUDIO_SAMPLES) / 16000.0
        wave = amplitude * np.sin(2 * math.pi * frequency * t)
        samples = np.clip(np.round(wave * 32767), -32768, 32767).astype(np.int16)
    return samples.astype("<i2").tobytes()


class AudioMetricsTests(unittest.TestCase):
    def test_silent_frame(self):
        frame = make_pcm(0.0)
        self.assertEqual(len(frame), AUDIO_FRAME_BYTES)
        metrics = audio_frame_metrics(frame)
        self.assertEqual(metrics["peak"], 0.0)
        self.assertEqual(metrics["clipping_ratio"], 0.0)
        self.assertTrue(metrics["silent"])
        self.assertLessEqual(metrics["rms_dbfs"], -100.0)

    def test_sine_frame(self):
        frame = make_pcm(0.5)
        metrics = audio_frame_metrics(frame)
        self.assertAlmostEqual(metrics["peak"], 0.5, places=2)
        self.assertGreater(metrics["rms_dbfs"], -12.0)
        self.assertLess(metrics["rms_dbfs"], -6.0)
        self.assertFalse(metrics["silent"])
        self.assertEqual(metrics["clipping_ratio"], 0.0)

    def test_frame_length_is_enforced(self):
        with self.assertRaises(FrameError):
            audio_frame_metrics(b"\x00" * 10)
        with self.assertRaises(FrameError):
            audio_frame_metrics(b"x" * 641)

    def test_monitor_warns_on_clipping_and_counts_frames(self):
        loud = np.full(AUDIO_SAMPLES, 32767, dtype="<i2").tobytes()
        monitor = AudioQualityMonitor(QualityThresholds(), report_every=1)
        report = monitor.note_sent(loud)
        self.assertIsNotNone(report)
        self.assertEqual(report["frames_sent"], 1)
        self.assertEqual(report["invalid_frames"], 0)
        self.assertGreater(report["clipping_ratio"], 0.9)
        self.assertIn("clipping", report["warnings"])

    def test_monitor_warns_on_quiet_signal_and_invalid_frames(self):
        monitor = AudioQualityMonitor(QualityThresholds(), report_every=2)
        self.assertIsNone(monitor.note_sent(make_pcm(0.0)))
        report = monitor.note_sent(make_pcm(0.0))
        self.assertIsNotNone(report)
        self.assertEqual(report["window_frames"], 2)
        self.assertEqual(report["silent_ratio"], 1.0)
        self.assertIn("too_quiet", report["warnings"])
        self.assertEqual(report["frames_sent"], 2)
        monitor.note_invalid()
        monitor.note_invalid()
        self.assertEqual(monitor.invalid_frames, 2)
        flushed = monitor.flush()
        self.assertEqual(flushed["window_frames"], 0)
        self.assertEqual(flushed["invalid_frames"], 2)


class VideoQualityTests(unittest.TestCase):
    def test_flat_mid_gray_is_blurry_but_not_dark_or_bright(self):
        image = make_image_bytes(64, 48, color=128, fmt="PNG")
        result = video_frame_quality(image, "image/png")
        self.assertEqual((result["width"], result["height"]), (64, 48))
        self.assertAlmostEqual(result["brightness"], 128.0, delta=0.5)
        self.assertLess(result["sharpness"], 1.0)
        self.assertIn("blur", result["warnings"])
        self.assertNotIn("too_dark", result["warnings"])
        self.assertNotIn("too_bright", result["warnings"])
        self.assertNotIn("no_face", result["warnings"])
        self.assertIsNone(result["face_present"])

    def test_noise_image_is_sharp(self):
        image = make_image_bytes(160, 120, noise=True, fmt="PNG")
        result = video_frame_quality(image, "image/png")
        self.assertGreater(result["sharpness"], 30.0)
        self.assertNotIn("blur", result["warnings"])

    def test_dark_and_bright_warnings(self):
        dark = video_frame_quality(make_image_bytes(color=10, fmt="PNG"), "image/png")
        self.assertIn("too_dark", dark["warnings"])
        bright = video_frame_quality(make_image_bytes(color=250, fmt="PNG"), "image/png")
        self.assertIn("too_bright", bright["warnings"])

    def test_face_flag_and_jpeg(self):
        image = make_image_bytes(64, 48, color=128, fmt="JPEG")
        result = video_frame_quality(image, "image/jpeg", face_present=False, client_fps=2.0)
        self.assertIn("no_face", result["warnings"])
        self.assertIs(result["face_present"], False)
        self.assertEqual(result["client_fps"], 2.0)
        no_face = video_frame_quality(image, "image/jpeg", face_present=True)
        self.assertNotIn("no_face", no_face["warnings"])

    def test_invalid_inputs(self):
        png = make_image_bytes(fmt="PNG")
        with self.assertRaises(FrameError):
            video_frame_quality(png, "image/jpeg")
        with self.assertRaises(FrameError):
            video_frame_quality(b"not an image", "image/png")
        with self.assertRaises(FrameError):
            video_frame_quality(png, "image/gif")
        with self.assertRaises(FrameError):
            video_frame_quality(b"", "image/png")
        with self.assertRaises(FrameError):
            video_frame_quality(make_image_bytes(4100, 2, fmt="PNG"), "image/png")

    def test_custom_thresholds(self):
        image = make_image_bytes(64, 48, color=128, fmt="PNG")
        result = video_frame_quality(
            image, "image/png", thresholds=QualityThresholds(min_brightness=200.0)
        )
        self.assertIn("too_dark", result["warnings"])


if __name__ == "__main__":
    import unittest

    unittest.main()
