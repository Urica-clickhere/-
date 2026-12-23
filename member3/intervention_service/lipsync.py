"""TTS 音画同步：解析 WAV 时长 + 生成口型时间轴。

流程（对应 PPT 第 8 页「关键：实时驱动 + 音画同步」）：
1. 从成员二 /speak 拿到 WAV（后备合成只接受成员二刚生成的回复）；
2. 解析 WAV 头得到精确时长（毫秒）；
3. 用 avatar.build_visemes 生成同长度的口型时间轴；
4. 若成员二不可用，使用估算时长（按字数 × 每字毫秒）生成静默脚本，
   保证界面在只有文字回复时也有可用的驱动指令。
"""
from __future__ import annotations

import io
import struct
import wave
from typing import Any


class InvalidWav(ValueError):
    """WAV 数据无法解析或不是单声道 PCM。"""


def wav_duration_ms(data: bytes) -> int:
    """解析 WAV 返回时长（毫秒）。仅接受 PCM（format tag = 1）。"""
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            if wav.getcomptype() != "NONE":
                raise InvalidWav("仅支持未压缩 PCM")
            frames = wav.getnframes()
            rate = wav.getframerate()
            if rate <= 0:
                raise InvalidWav("采样率无效")
            return int(round(frames * 1000 / rate))
    except (EOFError, wave.Error, struct.error):
        raise InvalidWav("无法解析 WAV") from None


def estimate_duration_ms(text: str, per_char_ms: int = 280) -> int:
    """按字数估算朗读时长（工程默认值，非精确 TTS 时长）。"""
    chinese = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return max(1, chinese) * per_char_ms
