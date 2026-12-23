"""孤独感知（创新点④的前半段）：把文本 / 语音 / 视频线索转成孤独类型与程度。

设计原则：
- 纯规则、可解释、可单测。分数与证据都对外可见，便于答辩说明「不是黑箱」。
- 支持三模态矛盾检测：当文本说「我很好」而语音 / 视频线索偏负面时，标记 contradiction，
  避免被口头表述误导（对应 PPT 第 5、11 页「我很好背后的真实状态」）。
- 规则是工程启发式，不是心理诊断；输出只用于触发关怀与家属告知，不作医疗判断。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

Level = Literal["low", "medium", "high"]
Kind = Literal["missing_family", "social_withdrawal", "low_mood", "other"]


@dataclass(frozen=True)
class LonelinessThresholds:
    """孤独判定的工程阈值（可用环境变量思想覆盖，非官方指标）。"""

    medium: float = 0.40
    high: float = 0.70
    contradiction_gap: float = 0.18   # 文本与行为分数差超过此值视为矛盾
    evidence_max: int = 8


# 文本线索：关键词 -> 归属类型。命中即作为证据。
_TEXT_CUES: dict[str, tuple[str, ...]] = {
    "missing_family": (
        "想孩子", "想女儿", "想儿子", "想家", "没人来看", "孩子不在", "一个人在家",
        "老伴走了", "没人说话", "很久没联系", "多久没回来",
    ),
    "social_withdrawal": (
        "不想出门", "懒得动", "不想见人", "没劲", "不出门", "一个人在家",
    ),
    "low_mood": (
        "不高兴", "难受", "心里空", "没意思", "提不起劲", "睡不着", "闷", "孤独", "孤单",
    ),
}

# 正面表述词：用于矛盾检测（用户口头说「我很好」）。
_POSITIVE_CUES: tuple[str, ...] = (
    "我很好", "挺好的", "没事", "挺好的呢", "我没事", "都好", "不错",
)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _text_score(text: str) -> tuple[float, dict[str, float], list[str], bool]:
    """文本线索打分。返回 (总分 0-1, 各类型得分, 证据列表)。"""
    scores: dict[str, float] = {k: 0.0 for k in ("missing_family", "social_withdrawal", "low_mood")}
    evidence: list[str] = []
    if not isinstance(text, str):
        text = ""
    low = text.lower()
    for kind, cues in _TEXT_CUES.items():
        for cue in cues:
            if cue in low:
                scores[kind] = _clamp(scores[kind] + 0.28)
                evidence.append(f"文本命中[{kind}]:{cue}")
    positive = any(cue in low for cue in _POSITIVE_CUES)
    return _clamp(sum(scores.values())), scores, evidence, positive


def _voice_score(signals: Mapping[str, Any]) -> tuple[float, list[str]]:
    """语音线索：语速偏慢、停顿偏长、能量偏低。"""
    score = 0.0
    evidence: list[str] = []
    wpm = signals.get("speech_rate_wpm")
    if isinstance(wpm, (int, float)) and wpm > 0:
        if wpm < 120:
            score += 0.30
            evidence.append(f"语速偏慢:{wpm:.0f}字/分")
        elif wpm < 160:
            score += 0.12
            evidence.append(f"语速略慢:{wpm:.0f}字/分")
    pause = signals.get("pause_ratio")
    if isinstance(pause, (int, float)) and pause > 0.35:
        score += 0.28
        evidence.append(f"停顿占比高:{pause:.2f}")
    energy = signals.get("energy")
    if isinstance(energy, (int, float)) and energy < 0.25:
        score += 0.22
        evidence.append(f"声音能量偏低:{energy:.2f}")
    return _clamp(score), evidence


def _vision_score(signals: Mapping[str, Any]) -> tuple[float, list[str]]:
    """视频线索：脸色低落、无人脸、低头姿态。"""
    score = 0.0
    evidence: list[str] = []
    face = signals.get("face_present")
    if face is False:
        score += 0.15
        evidence.append("未检测到人脸")
    mood = signals.get("face_mood")
    if isinstance(mood, str) and mood in ("sad", "low", "flat", "neutral_low"):
        score += 0.28
        evidence.append(f"脸色线索:{mood}")
    posture = signals.get("posture")
    if isinstance(posture, str) and posture in ("head_down", "slumped", "averted"):
        score += 0.24
        evidence.append(f"姿态线索:{posture}")
    return _clamp(score), evidence


def assess_loneliness(
    text: str = "",
    voice: Mapping[str, Any] | None = None,
    vision: Mapping[str, Any] | None = None,
    *,
    thresholds: LonelinessThresholds | None = None,
) -> dict[str, Any]:
    """评估孤独程度。

    参数：
        text: 用户本轮话语（可为空）。
        voice: 语音特征，如 {"speech_rate_wpm": 110, "pause_ratio": 0.4, "energy": 0.2}。
        vision: 视频特征，如 {"face_present": True, "face_mood": "sad", "posture": "head_down"}。
        thresholds: 阈值覆盖。

    返回：
        {
          "score": 0-1, "level": low/medium/high, "kind": 类型,
          "text_score": ..., "behavior_score": ..., "contradiction": bool,
          "evidence": [...], "positive_words": bool,
        }
    """
    th = thresholds or LonelinessThresholds()
    voice = _as_mapping(voice)
    vision = _as_mapping(vision)

    text_total, text_kind_scores, text_evidence, positive_words = _text_score(text)
    v_score, voice_evidence = _voice_score(voice)
    vis_score, vision_evidence = _vision_score(vision)

    behavior_score = _clamp(0.6 * v_score + 0.4 * vis_score)
    # 文本与行为互补：行为信号更不易伪装，权重略高；矛盾时以行为为准抬升。
    score = _clamp(0.45 * text_total + 0.55 * behavior_score)
    contradiction = bool(positive_words and behavior_score - text_total >= th.contradiction_gap)
    if contradiction:
        score = _clamp(max(score, behavior_score))

    # 类型：取文本得分最高的类别；若无文本线索，依据行为强度归为 low_mood 或 other。
    if any(value > 0 for value in text_kind_scores.values()):
        kind: Kind = max(text_kind_scores, key=lambda k: text_kind_scores[k])  # type: ignore[assignment]
    elif behavior_score >= th.medium:
        kind = "low_mood"
    else:
        kind = "other"

    if score >= th.high:
        level: Level = "high"
    elif score >= th.medium:
        level = "medium"
    else:
        level = "low"

    evidence = (text_evidence + voice_evidence + vision_evidence)[: th.evidence_max]
    if contradiction:
        evidence.append("三模态矛盾：口头正面但行为线索偏负面")

    return {
        "score": round(score, 4),
        "level": level,
        "kind": kind,
        "text_score": round(text_total, 4),
        "behavior_score": round(behavior_score, 4),
        "contradiction": contradiction,
        "positive_words": positive_words,
        "evidence": evidence,
    }
