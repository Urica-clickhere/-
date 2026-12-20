"""告知与反馈的本地持久化。只保存文本记录，不保存任何音频或视频数据。"""
from __future__ import annotations

import asyncio
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4


class StoreError(RuntimeError):
    """本地数据文件不可用或结构异常。"""


class Conflict(ValueError):
    """notice_id 相同但内容不一致。"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _same_notice(existing: dict[str, Any], incoming: dict[str, Any]) -> bool:
    """幂等比较：忽略 created_at（未提供时由接收时间生成），其余业务字段必须一致。"""
    keys = ("elder_id", "kind", "level", "title", "message", "suggested_action", "expires_at", "source")
    return all(existing.get(k) == incoming.get(k) for k in keys)


class StateStore:
    """单进程 JSON 状态存储。所有变更在事件循环内用 asyncio.Lock 串行化。"""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.path = self.data_dir / "state.json"
        self._lock = asyncio.Lock()
        self._state: dict[str, Any] = {"notices": {}, "feedback": {}}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = self.path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, ValueError) as exc:
            raise StoreError(f"无法读取本地数据文件 {self.path}: {exc}") from exc
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("notices"), dict)
            or not isinstance(data.get("feedback"), dict)
        ):
            raise StoreError(f"本地数据文件结构不正确: {self.path}")
        self._state = data

    def _write(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(
            json.dumps(self._state, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)

    async def create_notice(self, payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        async with self._lock:
            existing = self._state["notices"].get(payload["notice_id"])
            if existing is not None:
                if _same_notice(existing, payload):
                    return copy.deepcopy(existing), False
                raise Conflict("notice_id 已存在且内容不一致")
            now = _now()
            record = {
                "notice_id": payload["notice_id"],
                "elder_id": payload["elder_id"],
                "kind": payload["kind"],
                "level": payload["level"],
                "title": payload["title"],
                "message": payload["message"],
                "suggested_action": payload.get("suggested_action"),
                "created_at": payload.get("created_at") or now,
                "expires_at": payload.get("expires_at"),
                "source": payload.get("source"),
                "received_at": now,
                "status": "unread",
                "read_at": None,
                "feedback_count": 0,
                "last_feedback_at": None,
            }
            self._state["notices"][payload["notice_id"]] = record
            self._write()
            return copy.deepcopy(record), True

    async def list_notices(
        self, elder_id: str | None = None, status: str | None = None
    ) -> list[dict[str, Any]]:
        async with self._lock:
            items = []
            for notice in self._state["notices"].values():
                if elder_id is not None and notice.get("elder_id") != elder_id:
                    continue
                if status is not None and notice.get("status") != status:
                    continue
                items.append(copy.deepcopy(notice))
        items.sort(key=lambda item: item.get("received_at") or "", reverse=True)
        return items

    async def get_notice(self, notice_id: str) -> dict[str, Any] | None:
        async with self._lock:
            notice = self._state["notices"].get(notice_id)
            return copy.deepcopy(notice) if notice is not None else None

    async def mark_read(self, notice_id: str) -> dict[str, Any] | None:
        async with self._lock:
            notice = self._state["notices"].get(notice_id)
            if notice is None:
                return None
            if notice.get("status") != "read":
                notice["status"] = "read"
                notice["read_at"] = _now()
                self._write()
            return copy.deepcopy(notice)

    async def add_feedback(
        self,
        notice_id: str,
        action: str,
        note: str | None,
        *,
        callback_enabled: bool,
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        async with self._lock:
            notice = self._state["notices"].get(notice_id)
            if notice is None:
                return None
            now = _now()
            feedback_id = "fb_" + uuid4().hex
            feedback = {
                "feedback_id": feedback_id,
                "notice_id": notice_id,
                "elder_id": notice["elder_id"],
                "action": action,
                "note": note,
                "created_at": now,
                "callback": {
                    "status": "pending" if callback_enabled else "not_configured",
                    "attempts": 0,
                    "last_attempt_at": None,
                    "last_error": None,
                },
            }
            self._state["feedback"][feedback_id] = feedback
            notice["feedback_count"] = int(notice.get("feedback_count", 0)) + 1
            notice["last_feedback_at"] = now
            if notice.get("status") != "read":
                notice["status"] = "read"
                notice["read_at"] = now
            self._write()
            return copy.deepcopy(feedback), copy.deepcopy(notice)

    async def list_feedback(self, notice_id: str | None = None) -> list[dict[str, Any]]:
        async with self._lock:
            items = [
                copy.deepcopy(item)
                for item in self._state["feedback"].values()
                if notice_id is None or item.get("notice_id") == notice_id
            ]
        items.sort(key=lambda item: item.get("created_at") or "")
        return items

    async def get_feedback(self, feedback_id: str) -> dict[str, Any] | None:
        async with self._lock:
            item = self._state["feedback"].get(feedback_id)
            return copy.deepcopy(item) if item is not None else None

    async def begin_callback_attempt(
        self, feedback_id: str, max_attempts: int
    ) -> dict[str, Any] | None:
        """占用一次尝试次数并持久化，然后返回可发送的反馈记录。"""
        async with self._lock:
            item = self._state["feedback"].get(feedback_id)
            if item is None:
                return None
            callback = item["callback"]
            if callback.get("status") != "pending":
                return None
            attempts = int(callback.get("attempts", 0))
            if attempts >= max_attempts:
                return None
            callback["attempts"] = attempts + 1
            callback["last_attempt_at"] = _now()
            self._write()
            return copy.deepcopy(item)

    async def finish_callback_attempt(
        self, feedback_id: str, *, ok: bool, error: str | None, max_attempts: int
    ) -> dict[str, Any] | None:
        async with self._lock:
            item = self._state["feedback"].get(feedback_id)
            if item is None:
                return None
            callback = item["callback"]
            if callback.get("status") not in ("pending", "failed"):
                return copy.deepcopy(item)
            if ok:
                callback["status"] = "sent"
                callback["last_error"] = None
            else:
                attempts = int(callback.get("attempts", 0))
                callback["status"] = "failed" if attempts >= max_attempts else "pending"
                callback["last_error"] = (error or "unknown error")[:300]
            self._write()
            return copy.deepcopy(item)

    async def reset_callback(self, feedback_id: str) -> dict[str, Any] | None:
        """把未成功送达的回调重置为待回传（手动重试）。已验证送达的记录保持不变。"""
        async with self._lock:
            item = self._state["feedback"].get(feedback_id)
            if item is None:
                return None
            callback = item["callback"]
            if callback.get("status") == "sent":
                return copy.deepcopy(item)
            callback["status"] = "pending"
            callback["attempts"] = 0
            callback["last_error"] = None
            self._write()
            return copy.deepcopy(item)

    async def pending_callback_ids(self, max_attempts: int) -> list[str]:
        async with self._lock:
            ids = []
            for feedback_id, item in self._state["feedback"].items():
                callback = item["callback"]
                if callback.get("status") == "pending" and int(callback.get("attempts", 0)) < max_attempts:
                    ids.append(feedback_id)
            return ids

    async def stats(self) -> dict[str, Any]:
        async with self._lock:
            notices = list(self._state["notices"].values())
            feedback = list(self._state["feedback"].values())
        callbacks = {"not_configured": 0, "pending": 0, "sent": 0, "failed": 0}
        for item in feedback:
            status = item["callback"].get("status")
            if status in callbacks:
                callbacks[status] += 1
        return {
            "notices": {
                "total": len(notices),
                "unread": sum(1 for n in notices if n.get("status") != "read"),
                "read": sum(1 for n in notices if n.get("status") == "read"),
            },
            "feedback": {
                "total": len(feedback),
                "helpful": sum(1 for f in feedback if f.get("action") == "helpful"),
                "not_helpful": sum(1 for f in feedback if f.get("action") == "not_helpful"),
            },
            "callbacks": callbacks,
        }
