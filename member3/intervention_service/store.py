"""本地持久化：告知记录、家属反馈、评估闭环。只保存文本，不保存音视频。"""
from __future__ import annotations

import asyncio
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any


class StoreError(RuntimeError):
    """本地数据文件不可用或结构异常。"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StateStore:
    """单进程 JSON 状态存储；变更用 asyncio.Lock 串行化，原子写入。"""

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
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise StoreError(f"无法读取本地数据 {self.path}: {exc}") from exc
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("notices"), dict)
            or not isinstance(data.get("feedback"), dict)
        ):
            raise StoreError(f"本地数据结构不正确: {self.path}")
        self._state = data

    def _write(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(
            json.dumps(self._state, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)

    async def record_notice(self, notice: dict[str, Any], *, delivered: bool, error: str | None) -> dict[str, Any]:
        async with self._lock:
            notice_id = notice["notice_id"]
            record = copy.deepcopy(notice)
            record.update(
                {
                    "delivered": delivered,
                    "delivery_error": error,
                    "created_at": notice.get("created_at") or _now(),
                    "last_notice_at": _now(),
                }
            )
            self._state["notices"][notice_id] = record
            self._write()
            return copy.deepcopy(record)

    async def last_notice_at(self, elder_id: str) -> str | None:
        async with self._lock:
            latest = None
            for item in self._state["notices"].values():
                if item.get("elder_id") == elder_id and item.get("delivered"):
                    stamp = item.get("created_at") or ""
                    if latest is None or stamp > latest:
                        latest = stamp
            return latest

    async def add_feedback(self, payload: dict[str, Any]) -> dict[str, Any]:
        """接收成员五反馈回调，幂等：同一 feedback_id 只记一次。"""
        async with self._lock:
            fid = payload["feedback_id"]
            existing = self._state["feedback"].get(fid)
            if existing is not None:
                return copy.deepcopy(existing), False
            record = {
                "feedback_id": fid,
                "event": payload.get("event", "family_feedback"),
                "source": payload.get("source"),
                "notice_id": payload.get("notice_id"),
                "elder_id": payload.get("elder_id"),
                "action": payload.get("action"),
                "note": payload.get("note"),
                "created_at": payload.get("created_at") or _now(),
                "received_at": _now(),
            }
            self._state["feedback"][fid] = record
            self._write()
            return copy.deepcopy(record), True

    async def notices(self) -> list[dict[str, Any]]:
        async with self._lock:
            items = [copy.deepcopy(item) for item in self._state["notices"].values()]
        items.sort(key=lambda item: item.get("created_at") or "", reverse=True)
        return items

    async def feedback(self) -> list[dict[str, Any]]:
        async with self._lock:
            items = [copy.deepcopy(item) for item in self._state["feedback"].values()]
        items.sort(key=lambda item: item.get("created_at") or "")
        return items

    async def stats(self) -> dict[str, Any]:
        notices = await self.notices()
        feedback = await self.feedback()
        delivered = sum(1 for item in notices if item.get("delivered"))
        return {
            "notices": {
                "total": len(notices),
                "delivered": delivered,
                "failed": len(notices) - delivered,
            },
            "feedback": {
                "total": len(feedback),
                "helpful": sum(1 for item in feedback if item.get("action") == "helpful"),
                "not_helpful": sum(1 for item in feedback if item.get("action") == "not_helpful"),
            },
            "loop_closed": bool(delivered and feedback),
        }
