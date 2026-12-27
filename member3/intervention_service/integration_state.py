"""v1.1 事件汇合层：DialogueEvent 与 PerceptionState 双路接收、两层去重与告知触发。

依据《A22 五人通用对接协议 v1.1》第 2.6、4.5、4.6、5.3、6.3 节：
- 传输层去重：event_id / window_id 只防重复投递，重复返回 {"ok": true, "duplicate": true}；
- 业务触发键：(session_id, turn_id, 最新 text 版本, 最新 perception 版本)，任一输入到达即取
  「最新状态 + 当前文本」重算，同一触发键 1 秒内只评估一次（去抖）；
- 字段映射固定：voice = state.voice；vision = {face_present, face_mood, posture}；
  text = dialogue.text if privacy_level == "normal" else ""；
- ready=false 立即清除该会话缓存状态且不评估，不得沿用旧窗口触发告知；
- 缓存状态受有效期与轮次/到达时间窗约束，过期或错轮状态不得参与评估；
- protected 轮次不得把原文入评估或告知；
- 达到既有 notice_threshold 且冷却结束才生成告知，沿用 make_notice_id 幂等与重试 3 次。
"""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import time
from typing import Any, Callable, Mapping

from .decision import decide
from .forward import Forwarder
from .loneliness import LonelinessThresholds, assess_loneliness
from .notice import build_notice
from .store import StateStore

_SCHEMA_VERSION = "1.0"
_SOURCE = "member1"
_MAX_SEEN = 4096


@dataclass(frozen=True)
class IntegrationSettings:
    """v1.1 事件汇合参数（时延参数可在测试中调小）。"""

    notice_threshold: float = 0.68
    cooldown_seconds: int = 1800
    proactive_speak_threshold: float = 0.55
    debounce_seconds: float = 1.0
    state_ttl_seconds: float = 8.0
    state_match_window_seconds: float = 8.0
    notice_retries: int = 3
    notice_retry_delay: float = 1.0


class _BoundedIds:
    """有界去重集合，避免长会话无限增长。"""

    def __init__(self, maxlen: int = _MAX_SEEN) -> None:
        self._order: deque[str] = deque(maxlen=maxlen)
        self._set: set[str] = set()

    def add(self, key: str) -> None:
        if key in self._set:
            return
        if len(self._order) == self._order.maxlen:
            oldest = self._order.popleft()
            self._set.discard(oldest)
        self._order.append(key)
        self._set.add(key)

    def __contains__(self, key: str) -> bool:
        return key in self._set


class IntegrationState:
    """内存态的双路汇合与评估触发器；所有公开方法由 asyncio.Lock 串行化。"""

    def __init__(
        self,
        store: StateStore,
        forwarder: Forwarder,
        *,
        thresholds: LonelinessThresholds | None = None,
        options: IntegrationSettings | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.store = store
        self.forwarder = forwarder
        self.thresholds = thresholds or LonelinessThresholds()
        self.options = options or IntegrationSettings()
        self.clock = clock

        self._lock = asyncio.Lock()
        self._seen_dialogue = _BoundedIds()
        self._seen_perception = _BoundedIds()
        self._seen_windows = _BoundedIds()
        self._attempted_notices: set[str] = set()
        self._latest_text: dict[tuple[str, str], dict[str, Any]] = {}
        self._dialogue_received_at: dict[tuple[str, str], float] = {}
        # session_id -> (received_at, state)；超过 state_ttl_seconds 或 ready=false 即清除。
        self._latest_state: dict[str, tuple[float, dict[str, Any]]] = {}
        self._last_eval_key: tuple[str, str, str, str] | None = None
        self._last_eval_at: float = float("-inf")
        self._counters: dict[str, int] = {
            "dialogue_events": 0,
            "perception_states": 0,
            "evaluations": 0,
            "debounced": 0,
            "notices_triggered": 0,
        }

    def stats(self) -> dict[str, Any]:
        """只读计数，供 /health 与排查使用；不含任何用户原文或感知帧。"""
        return {
            "dialogue_events": self._counters["dialogue_events"],
            "perception_states": self._counters["perception_states"],
            "evaluations": self._counters["evaluations"],
            "debounced": self._counters["debounced"],
            "notices_triggered": self._counters["notices_triggered"],
        }

    async def accept_dialogue_event(self, event: Mapping[str, Any]) -> tuple[bool, dict[str, Any] | None]:
        """接收成员二 DialogueEvent，返回 (duplicate, evaluation)。"""
        async with self._lock:
            event_id = str(event["event_id"])
            if event_id in self._seen_dialogue:
                return True, None
            self._seen_dialogue.add(event_id)
            session_id = str(event["session_id"])
            turn_id = str(event["turn_id"])
            now = self.clock()
            self._purge_expired_states_locked(now)
            self._latest_text[(session_id, turn_id)] = dict(event)
            self._dialogue_received_at[(session_id, turn_id)] = now
            # 每个会话最多保留最近 8 轮文本，避免长会话无限增长。
            turns = [key for key in self._latest_text if key[0] == session_id]
            for stale in turns[:-8]:
                self._latest_text.pop(stale, None)
                self._dialogue_received_at.pop(stale, None)
            self._counters["dialogue_events"] += 1
            return False, await self._evaluate_locked(session_id, turn_id)

    async def accept_perception_state(self, state: Mapping[str, Any]) -> tuple[bool, dict[str, Any] | None]:
        """接收成员一 PerceptionState，返回 (duplicate, evaluation)。"""
        async with self._lock:
            event_id = str(state["event_id"])
            window_id = str(state["window_id"])
            if event_id in self._seen_perception or window_id in self._seen_windows:
                return True, None
            self._seen_perception.add(event_id)
            self._seen_windows.add(window_id)
            self._counters["perception_states"] += 1

            now = self.clock()
            self._purge_expired_states_locked(now)
            session_id = str(state["session_id"])
            if not state.get("ready"):
                # 感知失效：立即清除该会话旧状态且不评估，杜绝沿用旧窗口打分与告知。
                self._latest_state.pop(session_id, None)
                self._last_eval_key = None
                return False, None
            # 只保留同一 session_id 最新状态；即使 turn_id 为 null 也要缓存，
            # 以便后续 DialogueEvent 到达时取到「最新状态 + 当前文本」重算。
            self._latest_state[session_id] = (now, dict(state))
            state_turn = state.get("turn_id")
            latest_turn = self._latest_turn_id(session_id)
            if state_turn and latest_turn and str(state_turn) != str(latest_turn):
                # 状态属于其他轮次：只缓存，不得与当前轮文本配对或单独触发告知。
                return False, None
            turn_id = str(state_turn or latest_turn or "")
            if not turn_id:
                return False, None
            return False, await self._evaluate_locked(session_id, turn_id)

    def _purge_expired_states_locked(self, now: float) -> None:
        """清除超过有效期的缓存状态，避免旧窗口被后续轮次复用。"""
        ttl = self.options.state_ttl_seconds
        for session_id in list(self._latest_state):
            received_at, _ = self._latest_state[session_id]
            if now - received_at > ttl:
                del self._latest_state[session_id]

    def _latest_turn_id(self, session_id: str) -> str | None:
        turns = [turn for (sid, turn) in self._latest_text if sid == session_id]
        if turns:
            return turns[-1]
        cached = self._latest_state.get(session_id)
        if cached and cached[1].get("turn_id"):
            return str(cached[1]["turn_id"])
        return None

    async def _evaluate_locked(self, session_id: str, turn_id: str) -> dict[str, Any] | None:
        """按 2.6 业务触发键重算；命中去抖、状态失效或双输入皆无时返回 None。"""
        now = self.clock()
        self._purge_expired_states_locked(now)
        dialogue = self._latest_text.get((session_id, turn_id))
        cached = self._latest_state.get(session_id)
        state = cached[1] if cached else None
        if state is not None:
            # 轮次与时间窗匹配：状态自带 turn_id 时只能用于同轮；
            # 与对话事件的到达时间差超过窗口时不得复用该状态。
            state_turn = state.get("turn_id")
            if state_turn and str(state_turn) != turn_id:
                state = None
            elif dialogue is not None:
                dialogue_at = self._dialogue_received_at.get((session_id, turn_id))
                if (
                    dialogue_at is not None
                    and abs(cached[0] - dialogue_at) > self.options.state_match_window_seconds
                ):
                    state = None
        if dialogue is None and state is None:
            return None

        text_version = str(dialogue["event_id"]) if dialogue else ""
        perception_version = str(state["window_id"]) if state else ""
        trigger_key = (session_id, turn_id, text_version, perception_version)
        if (
            trigger_key == self._last_eval_key
            and now - self._last_eval_at < self.options.debounce_seconds
        ):
            self._counters["debounced"] += 1
            return {"evaluated": False, "debounced": True, "trigger_key": list(trigger_key)}
        self._last_eval_key = trigger_key
        self._last_eval_at = now

        # 协议 4.6 / 6.3 固定字段映射，隐私轮原文不进入评估或告知。
        protected = bool(dialogue and dialogue.get("privacy_level") == "protected")
        voice = (state.get("voice") or {}) if state else {}
        vision = (
            {
                "face_present": state.get("face_present"),
                "face_mood": state.get("face_mood"),
                "posture": state.get("posture"),
            }
            if state
            else {}
        )
        text = "" if protected or dialogue is None else str(dialogue.get("text") or "")
        # 协议 4.6 固定消费方式：仅以 text/voice/vision 评估；state/conflict/willingness/decision
        # 不参与本路径打分，也不覆盖成员三自己的决策（既有 /api/intervene 仍保留模型融合）。
        assessment = assess_loneliness(
            text,
            voice=voice,
            vision=vision,
            thresholds=self.thresholds,
        )

        risk = list(dialogue.get("risk") or []) if dialogue else []
        intent = dialogue.get("intent") if dialogue else None
        if protected:
            risk = ["privacy"]
        elder_id = session_id  # 匿名标识（session_id 为随机值，符合 NoticeIn 约束）
        last_notice_at = await self.store.last_notice_at(elder_id)
        decision = decide(
            assessment,
            last_notice_at=last_notice_at,
            proactive_speak_threshold=self.options.proactive_speak_threshold,
            notice_threshold=self.options.notice_threshold,
            cooldown_seconds=self.options.cooldown_seconds,
            risk=risk,
            intent=intent,
        )
        self._counters["evaluations"] += 1

        notice_result: dict[str, Any] | None = None
        if decision.notify_family:
            notice = build_notice(assessment, elder_id=elder_id)
            notice_id = notice["notice_id"]
            if notice_id in self._attempted_notices:
                notice_result = {"delivered": False, "error": None, "duplicate": True, "notice_id": notice_id}
            else:
                self._attempted_notices.add(notice_id)
                delivered, error = await self._deliver_notice_with_retry(notice)
                record = await self.store.record_notice(notice, delivered=delivered, error=error)
                self._counters["notices_triggered"] += 1
                notice_result = {"delivered": delivered, "error": error, "notice": record}

        return {
            "evaluated": True,
            "debounced": False,
            "session_id": session_id,
            "turn_id": turn_id,
            "trigger_key": list(trigger_key),
            "assessment": assessment,
            "decision": {
                "proactive_speak": decision.proactive_speak,
                "notify_family": decision.notify_family,
                "reason": decision.reason,
                "action": decision.action,
            },
            "notice": notice_result,
        }

    async def _deliver_notice_with_retry(self, notice: dict[str, Any]) -> tuple[bool, str | None]:
        """沿用同一 notice_id 重试 3 次（间隔可调），失败不影响主链路。"""
        delivered = False
        error: str | None = None
        attempts = max(1, self.options.notice_retries)
        for index in range(attempts):
            delivered, error = await self.forwarder.send_notice(notice)
            if delivered:
                return True, None
            if index + 1 < attempts and self.options.notice_retry_delay > 0:
                await asyncio.sleep(self.options.notice_retry_delay)
        return False, error
