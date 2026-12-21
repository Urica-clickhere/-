"""成员一帧转发与成员三反馈回调。"""
from __future__ import annotations

from typing import Any

import httpx


class Forwarder:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        perception_url: str = "",
        callback_url: str = "",
        perception_timeout: float = 5.0,
        callback_timeout: float = 5.0,
    ) -> None:
        self.client = client
        self.perception_url = perception_url
        self.callback_url = callback_url
        self.perception_timeout = perception_timeout
        self.callback_timeout = callback_timeout

    @property
    def perception_configured(self) -> bool:
        return bool(self.perception_url)

    @property
    def callback_configured(self) -> bool:
        return bool(self.callback_url)

    async def forward_frame(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.perception_url:
            return {"forwarded": False, "reason": "not_configured"}
        try:
            response = await self.client.post(
                self.perception_url, json=payload, timeout=self.perception_timeout
            )
        except Exception as exc:  # httpx 超时/连接失败等
            return {
                "forwarded": False,
                "reason": "upstream_unreachable",
                "error": type(exc).__name__,
            }
        if 200 <= response.status_code < 300:
            return {"forwarded": True, "status_code": response.status_code}
        return {
            "forwarded": False,
            "reason": "upstream_status",
            "status_code": response.status_code,
        }

    async def send_callback(self, payload: dict[str, Any]) -> tuple[bool, str | None]:
        if not self.callback_url:
            return False, "not_configured"
        try:
            response = await self.client.post(
                self.callback_url, json=payload, timeout=self.callback_timeout
            )
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"[:300]
        if 200 <= response.status_code < 300:
            return True, None
        return False, f"HTTP {response.status_code}"
