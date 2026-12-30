"""主动陪护事件的内存队列与按 session 分发（成员三/二 -> 成员五 -> /live）。

契约见 task4-digital-human/CONTRACT.md 第 6 节：
成员三产生 proactive{reply, drive, audio_wav_base64}
  -> 成员二 POST /api/proactive 转发
  -> 成员五按 session 入队
  -> /ws/capture 推送 {"event": "proactive", ...}
  -> 成员四 presentReply(data, signal) 播放

只保存在进程内存中，不写磁盘、不记录回复原文；未连接时按 session
保留有限时间，供同一 session 的页面重新连接后取走。
"""
from __future__ import annotations

import asyncio
from collections import deque
import time
from typing import Any, Callable

DEFAULT_TTL_SECONDS = 60.0
DEFAULT_MAX_PER_SESSION = 8
DEFAULT_MAX_SESSIONS = 32


class ProactiveBroker:
    """按 session_id 维护主动陪护事件的内存队列。"""

    def __init__(
        self,
        *,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        max_per_session: int = DEFAULT_MAX_PER_SESSION,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = max(0.1, float(ttl_seconds))
        self._max_per_session = max(1, int(max_per_session))
        self._max_sessions = max(1, int(max_sessions))
        self._clock = clock
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}
        self._pending: dict[str, deque[tuple[float, dict[str, Any]]]] = {}

    def subscribe(self, session_id: str) -> asyncio.Queue[dict[str, Any]]:
        """注册一个采集连接；同一 session 的待发事件优先转移给新连接。"""
        now = self._clock()
        self._purge(now)
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers.setdefault(session_id, []).append(queue)
        pending = self._pending.pop(session_id, None)
        if pending:
            for deadline, payload in pending:
                if deadline > now:
                    queue.put_nowait(payload)
        return queue

    def unsubscribe(self, session_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        queues = self._subscribers.get(session_id)
        if not queues:
            return
        try:
            queues.remove(queue)
        except ValueError:
            return
        if not queues:
            self._subscribers.pop(session_id, None)

    def publish(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """投递事件；有活跃连接则广播，否则按 session 入队等待连接。"""
        now = self._clock()
        self._purge(now)
        queues = self._subscribers.get(session_id) or []
        if queues:
            delivered = 0
            for queue in list(queues):
                try:
                    queue.put_nowait(payload)
                    delivered += 1
                except Exception:
                    pass
            return {
                "delivered": delivered > 0,
                "queued": delivered == 0,
                "subscribers": len(queues),
                "pending": self._pending_session_count(session_id),
            }

        pending = self._pending.get(session_id)
        if pending is None:
            pending = deque()
            self._pending[session_id] = pending
        while pending and pending[0][0] <= now:
            pending.popleft()
        while len(pending) >= self._max_per_session:
            pending.popleft()
        pending.append((now + self._ttl, payload))

        if len(self._pending) > self._max_sessions:
            # 淘汰最早过期（队尾时间最早）的一个 session，避免内存无限增长。
            oldest = min(
                self._pending,
                key=lambda sid: self._pending[sid][-1][0] if self._pending[sid] else float("-inf"),
            )
            self._pending.pop(oldest, None)
        return {
            "delivered": False,
            "queued": True,
            "subscribers": 0,
            "pending": len(pending),
        }

    def pending_count(self) -> int:
        now = self._clock()
        self._purge(now)
        return sum(len(queue) for queue in self._pending.values())

    def subscriber_count(self, session_id: str | None = None) -> int:
        if session_id is not None:
            return len(self._subscribers.get(session_id) or [])
        return sum(len(queues) for queues in self._subscribers.values())

    def _pending_session_count(self, session_id: str) -> int:
        pending = self._pending.get(session_id)
        return len(pending) if pending else 0

    def _purge(self, now: float) -> None:
        for session_id in list(self._pending):
            pending = self._pending[session_id]
            while pending and pending[0][0] <= now:
                pending.popleft()
            if not pending:
                self._pending.pop(session_id, None)
