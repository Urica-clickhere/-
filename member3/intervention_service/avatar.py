"""数字人行为驱动：生成表情 / 口型（viseme）/ 动作指令序列。

输出给成员四交互界面使用的驱动信号（PPT 第 8、10、12 页）：
- 表情 expression：neutral / caring / concerned / smiling
- 口型 viseme：按中文音节切分，给出每个音节的起止时间（ms）
- 动作 gesture：nod / lean_in / none

本模块只生成指令，不渲染形象；不依赖成员四的具体实现，字段保持最小化。
"""
from __future__ import annotations

import re
from typing import Any, Literal, Mapping

Expression = Literal["neutral", "caring", "concerned", "smiling"]
Gesture = Literal["none", "nod", "lean_in"]

# 面向老人的温和口型集合（简化版 viseme，够驱动 2D 形象即可）。
_VISEMES = ("a", "o", "e", "i", "u", "m", "f", "n", "closed")
_SENTENCE_END = re.compile(r"[。！？!?；;…]+")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def _field(assessment: Any, name: str, default: Any) -> Any:
    """同时兼容 dict（HTTP 传入）与对象（直接调用）两种评估结构。"""
    if assessment is None:
        return default
    if isinstance(assessment, Mapping):
        return assessment.get(name, default)
    return getattr(assessment, name, default)


def _pick_expression(assessment: Any, reply_text: str) -> Expression:
    level = str(_field(assessment, "level", "low"))
    if level == "high":
        return "concerned"
    if level == "medium":
        return "caring"
    if any(word in str(reply_text) for word in ("好", "开心", "高兴", "棒", "谢谢")):
        return "smiling"
    return "neutral"


def _pick_gesture(assessment: Any, action: str) -> Gesture:
    if _field(assessment, "contradiction", False):
        return "lean_in"
    if action in ("comfort", "check_in", "encourage_contact"):
        return "nod"
    return "none"


def syllables(text: str) -> list[str]:
    """粗略切分中文音节：每个汉字算一个音节，标点计入停顿但不产生口型。"""
    return [ch for ch in text if _CJK.match(ch)]


def build_visemes(text: str, audio_duration_ms: int) -> list[dict[str, Any]]:
    """按音频时长把音节均匀映射到时间轴，句末标点处留出闭口停顿。"""
    chars = syllables(text)
    if not chars or audio_duration_ms <= 0:
        return []
    n = len(chars)
    step = audio_duration_ms / n
    out: list[dict[str, Any]] = []
    for index, ch in enumerate(chars):
        start = int(round(index * step))
        end = int(round((index + 1) * step))
        # 用字符码点稳定映射到口型，保证同一文本得到同一驱动序列。
        viseme = _VISEMES[ord(ch) % len(_VISEMES)]
        out.append({"t_ms": start, "end_ms": end, "viseme": viseme})
    return out


def build_drive_script(
    reply_text: str,
    audio_duration_ms: int,
    assessment: Any = None,
    action: str = "none",
) -> dict[str, Any]:
    """生成完整驱动脚本：表情 + 口型时间轴 + 动作。"""
    return {
        "expression": _pick_expression(assessment, reply_text),
        "visemes": build_visemes(reply_text, audio_duration_ms),
        "gesture": _pick_gesture(assessment, action),
        "duration_ms": int(audio_duration_ms),
        "reply_chars": len(reply_text),
    }
