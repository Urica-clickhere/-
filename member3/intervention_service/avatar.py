"""数字人行为驱动：生成表情 / 口型（viseme）/ 动作指令序列。

输出给成员四交互界面（task4-digital-human/receiver）使用的驱动信号：
- 抽象表情 expression：neutral / caring / concerned / smiling（成员三内部语义）
- Live2D 表情 live2d_expression：Normal / Smile / Sad / Surprised / Blushing .exp3.json
  （与成员四 config.js 的 INTENT_EXPRESSION、EMOTION_RULES 对齐，可直接消费）
- 口型 viseme：按中文音节切分，给出每个音节的起止时间（ms）；
  成员四另按播放 WAV 音量驱动 ParamMouthOpenY，可选附带 mouth_open_envelope
- 动作 gesture：nod / lean_in / none
- 朗读门禁 speakable：与成员四 receiver.js 的 canSpeak 一致

本模块只生成指令，不渲染形象；保留原抽象字段以向后兼容。
"""
from __future__ import annotations

import re
from typing import Any, Literal, Mapping

Expression = Literal["neutral", "caring", "concerned", "smiling"]
Gesture = Literal["none", "nod", "lean_in"]

# 与成员四 task4-digital-human/receiver/config.js 对齐
LIVE2D_NORMAL = "Normal.exp3.json"
INTENT_EXPRESSION: dict[str, str] = {
    "family": "Sad.exp3.json",
    "joy": "Smile.exp3.json",
    "listen": LIVE2D_NORMAL,
    "wait": LIVE2D_NORMAL,
    "privacy": LIVE2D_NORMAL,
}
EMOTION_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Smile.exp3.json", ("高兴", "开心", "好消息", "快乐", "不错")),
    ("Sad.exp3.json", ("难过", "孤单", "孤独", "想家人", "惦记", "牵挂", "想念", "孩子")),
    ("Surprised.exp3.json", ("惊讶", "没想到", "突然", "居然")),
    ("Blushing.exp3.json", ("谢谢", "害羞", "不好意思")),
)
EXPRESSION_TO_LIVE2D: dict[str, str] = {
    "neutral": LIVE2D_NORMAL,
    "caring": "Sad.exp3.json",
    "concerned": "Sad.exp3.json",
    "smiling": "Smile.exp3.json",
}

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


def _pick_live2d_expression(
    assessment: Any,
    reply_text: str,
    intent: str | None,
    expression: Expression,
) -> str:
    """按成员四的优先级选 Live2D 表情文件名：intent → 关键词 → 抽象表情映射。"""
    if intent and intent in INTENT_EXPRESSION:
        return INTENT_EXPRESSION[intent]
    text = str(reply_text)
    for filename, keywords in EMOTION_RULES:
        if any(word in text for word in keywords):
            return filename
    # 评估等级为 high 时优先关切表情，避免"我在呢"等中性措辞掩盖状态
    if str(_field(assessment, "level", "low")) in ("medium", "high"):
        return EXPRESSION_TO_LIVE2D["concerned"]
    return EXPRESSION_TO_LIVE2D.get(expression, LIVE2D_NORMAL)


def _speakable(intent: str | None, risk: Any) -> bool:
    """与成员四 receiver.js canSpeak 一致：risk 必须是数组，隐私/等待/有风险不朗读。"""
    guarded = (
        intent in ("privacy", "wait")
        or not isinstance(risk, (list, tuple))
        or bool(risk)
    )
    return not guarded


def build_drive_script(
    reply_text: str,
    audio_duration_ms: int,
    assessment: Any = None,
    action: str = "none",
    *,
    intent: str | None = None,
    risk: str | list[str] | None = None,
    source: str | None = None,
    mouth_open_envelope: list[float] | None = None,
) -> dict[str, Any]:
    """生成完整驱动脚本：抽象表情 + Live2D 表情文件 + 口型时间轴 + 动作 + 朗读门禁。"""
    expression = _pick_expression(assessment, reply_text)
    normalized_risk = list(risk) if isinstance(risk, (list, tuple)) else ([risk] if risk else [])
    script: dict[str, Any] = {
        "expression": expression,
        "live2d_expression": _pick_live2d_expression(assessment, reply_text, intent, expression),
        "visemes": build_visemes(reply_text, audio_duration_ms),
        "gesture": _pick_gesture(assessment, action),
        "duration_ms": int(audio_duration_ms),
        "reply_chars": len(reply_text),
        "speakable": _speakable(intent, normalized_risk),
        "intent": intent,
        "risk": normalized_risk,
        "source": source,
    }
    if mouth_open_envelope is not None:
        script["mouth_open_envelope"] = mouth_open_envelope
    return script
