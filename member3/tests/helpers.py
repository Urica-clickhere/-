"""测试辅助：生成合法 WAV（单声道 PCM16），用于音画同步测试。"""
from __future__ import annotations

import io
import struct
import wave


def make_wav(duration_ms: int, rate: int = 16000) -> bytes:
    frames = int(rate * duration_ms / 1000)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * frames)
    return buf.getvalue()


def wav_should_be(duration_ms: int, rate: int = 16000) -> bytes:
    data = make_wav(duration_ms, rate)
    return data
