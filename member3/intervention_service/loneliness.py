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


_NEGATIVE_EXPR = ("Sad", "Fear", "Disgust", "Anger", "Contempt")


def _perception_score(
    state: Mapping[str, Any] | None,
    conflict: Mapping[str, Any] | float | None,
    willingness: Mapping[str, Any] | None,
) -> tuple[float, float, list[str], bool]:
    """解析成员一状态输出契约（state / conflict / willingness）。

    成员一输出的 JSON 契约见 member1/状态输出.py：
    state.valence / state.arousal ∈ [-1,1]，state.expr 为 8 类表情概率，
    conflict.score ∈ [0,1]（JSD + 假笑物理证据），willingness.score ∈ [0,1]。
    返回 (负面强度 0-1, 成员一矛盾分 0-1, 证据, 是否提供了成员一契约)。
    """
    evidence: list[str] = []
    parts: list[float] = []
    if state:
        valence = state.get("valence")
        if isinstance(valence, (int, float)):
            neg = _clamp(-float(valence))
            if neg > 0.05:
                parts.append(neg)
                evidence.append(f"成员一效价偏低:{valence:.3f}")
        arousal = state.get("arousal")
        if isinstance(arousal, (int, float)) and float(arousal) < -0.2:
            low = _clamp((-float(arousal) - 0.2) / 0.8) * 0.5
            parts.append(low)
            evidence.append(f"成员一唤醒偏低:{arousal:.3f}")
        expr = _as_mapping(state.get("expr"))
        neg_expr = sum(
            float(v) for k, v in expr.items()
            if k in _NEGATIVE_EXPR and isinstance(v, (int, float))
        )
        if neg_expr > 0.05:
            parts.append(_clamp(neg_expr))
            evidence.append(f"成员一负性表情概率:{neg_expr:.3f}")

    if isinstance(willingness, Mapping):
        w_score = willingness.get("score")
        if isinstance(w_score, (int, float)):
            low_w = _clamp(1.0 - float(w_score)) * 0.5
            parts.append(low_w)
            evidence.append(f"成员一搭话意愿偏低:{w_score:.3f}")

    conflict_score = 0.0
    if isinstance(conflict, Mapping):
        raw = conflict.get("score")
        if isinstance(raw, (int, float)):
            conflict_score = _clamp(float(raw))
    elif isinstance(conflict, (int, float)):
        conflict_score = _clamp(float(conflict))
    if conflict_score > 0.05:
        evidence.append(f"成员一三模态矛盾分:{conflict_score:.3f}")

    has_contract = bool(state or willingness or conflict)
    if parts:
        score = _clamp(0.5 * max(parts) + 0.5 * (sum(parts) / len(parts)))
    else:
        score = 0.0
    if conflict_score >= 0.5:
        score = _clamp(max(score, 0.55 + 0.45 * conflict_score))
    return score, conflict_score, evidence, has_contract


def assess_loneliness(
    text: str = "",
    voice: Mapping[str, Any] | None = None,
    vision: Mapping[str, Any] | None = None,
    *,
    perception: Mapping[str, Any] | None = None,
    state: Mapping[str, Any] | None = None,
    conflict: Mapping[str, Any] | float | None = None,
    willingness: Mapping[str, Any] | None = None,
    decision: str | None = None,
    thresholds: LonelinessThresholds | None = None,
) -> dict[str, Any]:
    """评估孤独程度，兼容两类输入：

    1. 简化线索：text / voice / vision（看板与单测使用）；
    2. 成员一实时状态契约（member1/状态输出.py 的 JSON）：可整包传 perception，
       也可分别传 state / conflict / willingness / decision。

    返回：
        {
          "score": 0-1, "level": low/medium/high, "kind": 类型,
          "text_score": ..., "behavior_score": ..., "perception_score": ...,
          "contradiction": bool, "evidence": [...], "positive_words": bool,
          "willingness_level": ..., "member1_decision": ...,
        }
    """
    th = thresholds or LonelinessThresholds()
    voice = _as_mapping(voice)
    vision = _as_mapping(vision)
    perception = _as_mapping(perception)
    state = state if state is not None else _as_mapping(perception.get("state")) or None
    conflict = conflict if conflict is not None else perception.get("conflict")
    willingness = willingness if willingness is not None else _as_mapping(perception.get("willingness")) or None
    decision = decision if decision is not None else perception.get("decision")

    text_total, text_kind_scores, text_evidence, positive_words = _text_score(text)
    v_score, voice_evidence = _voice_score(voice)
    vis_score, vision_evidence = _vision_score(vision)
    p_score, p_conflict, p_evidence, has_p = _perception_score(state, conflict, willingness)

    behavior_base = _clamp(0.6 * v_score + 0.4 * vis_score)
    # 有成员一契约时，把模型预测的行为状态与规则线索融合（取强信号与均值的折中，避免稀释）；
    # 模型不可用时退回规则线索。
    if has_p:
        behavior_score = _clamp(
            0.6 * max(behavior_base, p_score) + 0.2 * (behavior_base + p_score)
        )
    else:
        behavior_score = behavior_base
    # 文本与行为互补：行为信号更不易伪装，权重略高；无文本时行为分直接作为总分。
    score = _clamp(0.45 * text_total + 0.55 * behavior_score) if text_total > 0 else behavior_score
    contradiction = bool(
        (positive_words and behavior_base - text_total >= th.contradiction_gap)
        or p_conflict >= 0.5
    )
    if contradiction:
        # 成员一矛盾分是「口是心非」的强证据，不应被文本正面表述拉低。
        lift = max(p_score, 0.55 + 0.45 * p_conflict) if p_conflict >= 0.5 else 0.0
        score = _clamp(max(score, behavior_score, p_conflict, lift))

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

    evidence = (text_evidence + voice_evidence + vision_evidence + p_evidence)[: th.evidence_max]
    if contradiction:
        evidence.append("三模态矛盾：口头正面但行为线索偏负面")

    return {
        "score": round(score, 4),
        "level": level,
        "kind": kind,
        "text_score": round(text_total, 4),
        "behavior_score": round(behavior_score, 4),
        "perception_score": round(p_score, 4),
        "perception_conflict": round(p_conflict, 4),
        "willingness_level": str(willingness.get("level")) if isinstance(willingness, Mapping) and willingness.get("level") else None,
        "member1_decision": str(decision) if decision else None,
        "contradiction": contradiction,
        "positive_words": positive_words,
        "evidence": evidence,
    }
