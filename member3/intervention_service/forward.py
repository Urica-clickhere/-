"""对外转发：成员二 /dialogue 与 /speak、成员五 /family-notices。"""
from __future__ import annotations

from typing import Any

import httpx


class Forwarder:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        voice_url: str = "http://127.0.0.1:8765",
        notice_url: str = "http://127.0.0.1:8770/family-notices",
        timeout: float = 5.0,
    ) -> None:
        self.client = client
        self.voice_url = voice_url.rstrip("/")
        self.notice_url = notice_url
        self.timeout = timeout
        self.last_notice_ok = False
        self.last_voice_ok = False

    async def send_notice(self, payload: dict[str, Any]) -> tuple[bool, str | None]:
        """把家属告知 POST 给成员五（其契约：成功 201，幂等 200）。"""
        try:
            response = await self.client.post(self.notice_url, json=payload, timeout=self.timeout)
        except Exception as exc:
            self.last_notice_ok = False
            return False, f"{type(exc).__name__}: {exc}"[:300]
        if 200 <= response.status_code < 300:
            self.last_notice_ok = True
            return True, None
        self.last_notice_ok = False
        return False, f"HTTP {response.status_code}"

    async def speak(self, text: str) -> tuple[bytes | None, str | None]:
        """调用成员二后备合成 /speak，仅接受本服务刚生成的回复文本。"""
        try:
            response = await self.client.post(
                f"{self.voice_url}/speak",
                json={"text": text},
                timeout=self.timeout,
            )
        except Exception as exc:
            self.last_voice_ok = False
            return None, f"{type(exc).__name__}: {exc}"[:300]
        if response.status_code == 200 and response.content.startswith(b"RIFF"):
            self.last_voice_ok = True
            return response.content, None
        self.last_voice_ok = False
        return None, f"HTTP {response.status_code} 或非 WAV 响应"
