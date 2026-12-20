"""音频与视频质量计算。纯 Python/NumPy/Pillow，可独立单测。

注意：这里的阈值是工程默认值，用于提示采集质量，不是赛题官方指标。
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import math
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

AUDIO_FRAME_BYTES = 640
AUDIO_SAMPLE_RATE = 16000
AUDIO_FRAME_MS = 20
AUDIO_SAMPLES = 320

IMAGE_FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
MAX_IMAGE_SIDE = 4096

_DB_FLOOR = -120.0
_SILENCE_RMS = 10.0 ** (-50.0 / 20.0)
_CLIP_LEVEL = math.ceil(32768 * 0.99)


class FrameError(ValueError):
    """输入帧不满足约定。"""


@dataclass(frozen=True)
class QualityThresholds:
    min_brightness: float = 45.0
    max_brightness: float = 210.0
    min_sharpness: float = 30.0
    max_clipping_ratio: float = 0.01
    min_peak: float = 0.02


def audio_frame_metrics(frame: bytes) -> dict[str, Any]:
    """计算一帧 20 ms、16 kHz、PCM16 小端的音频指标。"""
    if not isinstance(frame, (bytes, bytearray)) or len(frame) != AUDIO_FRAME_BYTES:
        raise FrameError("音频帧必须恰好为 640 字节")
    samples = np.frombuffer(frame, dtype="<i2")
    x = samples.astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(np.square(x))))
    peak = float(np.max(np.abs(x)))
    rms_dbfs = 20.0 * math.log10(rms) if rms > 0 else _DB_FLOOR
    clipped = int(np.count_nonzero(np.abs(samples.astype(np.int32)) >= _CLIP_LEVEL))
    return {
        "rms_dbfs": max(_DB_FLOOR, rms_dbfs),
        "peak": peak,
        "clipping_ratio": clipped / AUDIO_SAMPLES,
        "silent": rms < _SILENCE_RMS,
        "sum_squares": float(np.sum(np.square(x))),
    }


class AudioQualityMonitor:
    """累计已转发音频帧，并按固定帧数输出窗口质量报告。"""

    def __init__(self, thresholds: QualityThresholds | None = None, report_every: int = 50) -> None:
        if report_every < 1:
            raise ValueError("report_every 必须 >= 1")
        self.thresholds = thresholds or QualityThresholds()
        self.report_every = report_every
        self.frames_sent = 0
        self.invalid_frames = 0
        self._reset_window()

    def _reset_window(self) -> None:
        self._window_frames = 0
        self._window_sum_sq = 0.0
        self._window_peak = 0.0
        self._window_clipped = 0
        self._window_silent = 0

    def note_invalid(self) -> None:
        self.invalid_frames += 1

    def flush(self) -> dict[str, Any]:
        """返回当前窗口报告并开启新窗口；空窗口返回零值报告。"""
        frames = self._window_frames
        samples = frames * AUDIO_SAMPLES
        if samples:
            rms = math.sqrt(self._window_sum_sq / samples)
            rms_dbfs = max(_DB_FLOOR, 20.0 * math.log10(rms)) if rms > 0 else _DB_FLOOR
            clipping_ratio = self._window_clipped / samples
            silent_ratio = self._window_silent / frames
        else:
            rms_dbfs, clipping_ratio, silent_ratio = _DB_FLOOR, 0.0, 0.0
        peak = self._window_peak
        warnings: list[str] = []
        if clipping_ratio > self.thresholds.max_clipping_ratio:
            warnings.append("clipping")
        if peak < self.thresholds.min_peak:
            warnings.append("too_quiet")
        report = {
            "window_frames": frames,
            "rms_dbfs": round(rms_dbfs, 2),
            "peak": round(peak, 4),
            "clipping_ratio": round(clipping_ratio, 4),
            "silent_ratio": round(silent_ratio, 3),
            "warnings": warnings,
            "frames_sent": self.frames_sent,
            "invalid_frames": self.invalid_frames,
        }
        self._reset_window()
        return report

    def note_sent(self, frame: bytes) -> dict[str, Any] | None:
        """记录一帧已转发的音频；累计到 report_every 时返回质量报告。"""
        metrics = audio_frame_metrics(frame)
        self.frames_sent += 1
        self._window_frames += 1
        self._window_sum_sq += metrics["sum_squares"]
        self._window_peak = max(self._window_peak, metrics["peak"])
        self._window_clipped += int(round(metrics["clipping_ratio"] * AUDIO_SAMPLES))
        if metrics["silent"]:
            self._window_silent += 1
        if self._window_frames >= self.report_every:
            return self.flush()
        return None


def video_frame_quality(
    image_bytes: bytes,
    mime: str,
    *,
    face_present: bool | None = None,
    client_fps: float | None = None,
    thresholds: QualityThresholds | None = None,
) -> dict[str, Any]:
    """校验压缩图像并计算亮度、清晰度与质量告警。"""
    thresholds = thresholds or QualityThresholds()
    expected = IMAGE_FORMATS.get(mime)
    if expected is None:
        raise FrameError("不支持的图像类型")
    if not image_bytes:
        raise FrameError("图像为空")
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            if img.format != expected:
                raise FrameError("图像内容与声明的类型不一致")
            width, height = img.size
            if width > MAX_IMAGE_SIDE or height > MAX_IMAGE_SIDE:
                raise FrameError("图像尺寸超出上限")
            gray = img.convert("L")
            gray.load()
    except FrameError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise FrameError("无法解码图像") from exc

    full = np.asarray(gray, dtype=np.float32)
    brightness = float(full.mean())

    scale = min(1.0, 160.0 / max(width, height))
    if scale < 1.0:
        small = gray.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.Resampling.BILINEAR,
        )
    else:
        small = gray
    arr = np.asarray(small, dtype=np.float32)
    if arr.shape[0] >= 3 and arr.shape[1] >= 3:
        lap = (
            4.0 * arr[1:-1, 1:-1]
            - arr[:-2, 1:-1]
            - arr[2:, 1:-1]
            - arr[1:-1, :-2]
            - arr[1:-1, 2:]
        )
        sharpness = float(lap.var())
    else:
        sharpness = 0.0

    warnings: list[str] = []
    if brightness < thresholds.min_brightness:
        warnings.append("too_dark")
    if brightness > thresholds.max_brightness:
        warnings.append("too_bright")
    if sharpness < thresholds.min_sharpness:
        warnings.append("blur")
    if face_present is False:
        warnings.append("no_face")

    return {
        "width": width,
        "height": height,
        "brightness": round(brightness, 2),
        "sharpness": round(sharpness, 2),
        "face_present": face_present,
        "client_fps": client_fps,
        "warnings": warnings,
    }
