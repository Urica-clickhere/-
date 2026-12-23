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


def wav_mouth_envelope(data: bytes, buckets: int = 20) -> list[float]:
    """从 PCM WAV 提取归一化音量包络，供成员四 ParamMouthOpenY 驱动口型。

    成员四接收端在播放 WAV 时按音量驱动 ParamMouthOpenY；本函数提供等价的
    离线包络（0-1，最大桶归一化为 1.0），便于不支持实时音量分析的前端直接使用。
    """
    if buckets <= 0:
        raise ValueError("buckets 必须为正整数")
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            width = wav.getsampwidth()
            channels = wav.getnchannels()
            frames = wav.readframes(wav.getnframes())
    except (EOFError, wave.Error, struct.error):
        raise InvalidWav("无法解析 WAV") from None
    if width not in (1, 2, 3, 4) or channels <= 0:
        raise InvalidWav("不支持的 PCM 格式")
    stride = width * channels
    total = len(frames) // stride
    if total == 0:
        return []
    sums: list[float] = []
    slots = min(buckets, total)
    for i in range(slots):
        start = i * total // slots
        end = max(start + 1, (i + 1) * total // slots)
        squares = 0.0
        count = 0
        for offset in range(start * stride, min(end * stride, len(frames)), stride):
            chunk = frames[offset:offset + width]
            sample = int.from_bytes(chunk, "little", signed=width > 1)
            norm = abs(sample) / float(1 << (8 * width - 1))
            squares += norm * norm
            count += 1
        sums.append((squares / max(count, 1)) ** 0.5)
    scale = max(max(sums), 1e-9)
    return [round(value / scale, 4) for value in sums]
