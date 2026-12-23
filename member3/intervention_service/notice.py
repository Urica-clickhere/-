"""家属告知生成（创新点④的后半段）：把状态变成「一句给子女的提示」。

PPT 第 11 页要求：识别孤独的类型与程度，生成一句给子女的提示，而不是一张报表。
因此 message 强制为简短自然语言，并给出可执行的 suggested_action。

生成的 payload 严格对齐成员五 capture_service 的 NoticeIn 契约（见其实现方案 3.4 节）：
notice_id / elder_id / kind / level / title / message / suggested_action / created_at / expires_at / source。
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from hashlib import sha1
from typing import Any, Mapping

_LEVEL_BY_SCORE = ((0.70, "high"), (0.40, "medium"))
_KIND_MESSAGE: dict[str, tuple[str, str]] = {
    "missing_family": (
        "最近几次聊天里，老人多次提到想念孩子。",
        "今晚给老人打个电话，聊聊近况。",
    ),
    "social_withdrawal": (
        "老人最近不太愿意出门，也说没什么人可聊。",
        "这周找时间陪老人出去走走。",
    ),
    "low_mood": (
        "从语气和表情看，老人这两天情绪偏低落。",
        "多问候几句，留意老人的睡眠和胃口。",
    ),
    "other": (
        "系统观察到老人近期互动偏少，建议多关心。",
        "有空时和老人聊聊天。",
    ),
}
_LEVEL_TITLE = {
    "high": "建议尽快联系老人",
    "medium": "建议近期关心老人",
    "low": "老人状态小提示",
}


def _level(score: float) -> str:
    for threshold, level in _LEVEL_BY_SCORE:
        if score >= threshold:
            return level
    return "low"


def make_notice_id(elder_id: str, kind: str, created_at: str) -> str:
    """稳定的告知 ID：同一老人、同一类型、同一小时窗口内只生成一条（幂等）。"""
    bucket = created_at[:13]  # YYYY-MM-DDTHH
    digest = sha1(f"{elder_id}|{kind}|{bucket}".encode("utf-8")).hexdigest()[:12]
    return f"m3-{digest}"


def build_notice(
    assessment: Mapping[str, Any],
    *,
    elder_id: str,
    now: datetime | None = None,
    ttl_hours: int = 72,
    source: str = "member3",
) -> dict[str, Any]:
    """构造一条家属告知 payload。

    elder_id 必须是匿名标识，不得传入姓名、手机号等直接身份信息。
    """
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    created_at = now.isoformat()
    score = float(assessment.get("score", 0.0))
    kind = str(assessment.get("kind", "other"))
    if kind not in _KIND_MESSAGE:
        kind = "other"
    level = _level(score)

    message, suggested_action = _KIND_MESSAGE[kind]
    if assessment.get("contradiction"):
        message += "嘴上说没事，但语气和表情并不轻松。"
    title = _LEVEL_TITLE[level]
    notice_id = make_notice_id(elder_id, kind, created_at)

    return {
        "notice_id": notice_id,
        "elder_id": elder_id,
        "kind": kind,
        "level": level,
        "title": title,
        "message": message,
        "suggested_action": suggested_action,
        "created_at": created_at,
        "expires_at": (now + timedelta(hours=ttl_hours)).isoformat(),
        "source": source,
    }
