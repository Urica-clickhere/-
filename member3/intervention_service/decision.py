"""干预决策：把孤独评估转成「主动开口 / 家属告知」的动作建议。

关键设计：
- 冷却期：同一老人两次家属告知之间至少间隔 cooldown_seconds，避免反复打扰。
- 主动开口：文本矛盾或高分孤独 → 建议主动搭话；risk 非空（成员二的隐私/等待）时抑制。
- 只给建议，不替用户决策；所有动作都带 reason 便于人工核查。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment


@dataclass(frozen=True)
class Decision:
    proactive_speak: bool
    notify_family: bool
    reason: str
    action: str  # comfort / check_in / encourage_contact / none


def decide(
    assessment: Mapping[str, Any],
    *,
    last_notice_at: str | None = None,
    now: datetime | None = None,
    proactive_speak_threshold: float = 0.55,
    notice_threshold: float = 0.68,
    cooldown_seconds: int = 1800,
    risk: str | list[str] | None = None,
    intent: str | None = None,
    willingness_level: str | None = None,
) -> Decision:
    """根据孤独评估生成干预决策。

    risk / intent 来自成员二 /dialogue 的返回（risk 是列表，如 ["payment"]）：
    有风险、隐私提醒或等待时不做主动动作。
    willingness_level 来自成员一意愿判断的三档：只做安全确认 / 先短句试探 / 可主动搭话。
    """
    now = now or datetime.now(timezone.utc)
    score = float(assessment.get("score", 0.0))
    kind = assessment.get("kind", "other")
    contradiction = bool(assessment.get("contradiction"))

    if risk:
        return Decision(False, False, "成员二标记风险，抑制主动动作", "none")
    if intent == "wait":
        return Decision(False, False, "用户请求等待，不打断", "none")
    if intent == "privacy":
        return Decision(False, False, "成员二隐私提醒，抑制主动动作", "none")
    if willingness_level == "只做安全确认":
        return Decision(False, False, "成员一意愿低（只做安全确认），不主动打扰", "none")

    proactive = score >= proactive_speak_threshold or contradiction
    if proactive and willingness_level == "先短句试探":
        proactive = False
    if proactive:
        if kind == "missing_family":
            action = "encourage_contact"
        elif contradiction:
            action = "check_in"
        else:
            action = "comfort"
        reason = f"孤独分数 {score:.2f}" + ("，且存在三模态矛盾" if contradiction else "")
    else:
        action = "none"
        if willingness_level == "先短句试探" and (score >= proactive_speak_threshold or contradiction):
            reason = f"孤独分数 {score:.2f} 已达主动开口阈值，但按成员一意愿中档先短句试探、不主动开口"
        else:
            reason = f"孤独分数 {score:.2f} 未达主动开口阈值 {proactive_speak_threshold:.2f}"

    notify = score >= notice_threshold
    notice_reason = ""
    if notify:
        last = _parse_iso(last_notice_at)
        if last is not None:
            elapsed = (now - last).total_seconds()
            if elapsed < cooldown_seconds:
                notify = False
                notice_reason = f"；告知冷却中（距上次 {elapsed:.0f}s < {cooldown_seconds}s）"
    if notify:
        reason += "；建议生成家属告知"

    return Decision(proactive, notify, reason + notice_reason, action)
