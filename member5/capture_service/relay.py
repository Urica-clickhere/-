"""成员五语音中继：浏览器 PCM 帧 -> 成员二 /ws/voice，并承接事件状态机。"""
from __future__ import annotations

import asyncio
from contextlib import suppress
import json
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from fastapi import WebSocket, WebSocketDisconnect
from websockets.asyncio.client import connect as ws_connect

from .config import Settings
from .perception import PerceptionFanout
from .quality import AUDIO_FRAME_BYTES, AudioQualityMonitor

SESSION_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def build_voice_url(base: str, session_id: str, slow: bool) -> str:
    parts = urlsplit(base)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query["slow"] = "1" if slow else "0"
    query["events"] = "1"
    query["session_id"] = session_id
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


async def run_capture_relay(
    ws: WebSocket,
    *,
    session_id: str,
    slow: bool,
    settings: Settings,
    client_playback: bool = False,
    fanout: PerceptionFanout | None = None,
    proactive_queue: asyncio.Queue[dict] | None = None,
) -> None:
    """ws 已完成 accept。连接配置的成员二 WS 并双向转发。

    状态机（与仓库 README 的成员二契约一致）：
    - 未收到 endpoint 前逐帧转发；
    - 收到 endpoint 后停止向成员二转发，直到 reply / no_speech 后恢复；
    - 数字人模式等浏览器播完发送 resume，普通采集页仍可延迟自动恢复；
    - error 不自动恢复。
    - 同一音频帧在主链路转发成功后，非阻塞旁路给成员一感知网关。
    """
    voice_url = build_voice_url(settings.voice_ws_url, session_id, slow)
    try:
        upstream = await ws_connect(
            voice_url,
            open_timeout=5.0,
            close_timeout=2.0,
            max_size=2 ** 20,
        )
    except Exception:
        with suppress(Exception):
            await ws.send_json({"event": "error", "code": "voice_unavailable"})
            await ws.close(1011, "voice upstream unavailable")
        return

    monitor = AudioQualityMonitor(settings.thresholds, report_every=settings.audio_report_frames)
    forwarding = asyncio.Event()
    forwarding.set()
    reply_ready = asyncio.Event()
    send_lock = asyncio.Lock()
    timer: dict[str, asyncio.Task | None] = {"task": None}

    async def to_browser(payload: dict) -> None:
        async with send_lock:
            try:
                await ws.send_json(payload)
            except Exception:
                pass

    async def proactive_loop() -> None:
        """把按 session 入队的主动陪护事件推给页面；不改变语音状态机。"""
        assert proactive_queue is not None
        while True:
            payload = await proactive_queue.get()
            if payload is None:
                return
            await to_browser(payload)

    def cancel_timer() -> None:
        task = timer["task"]
        if task is not None and not task.done():
            task.cancel()
        timer["task"] = None

    async def auto_resume() -> None:
        await asyncio.sleep(settings.resume_delay_ms / 1000.0)
        if not forwarding.is_set():
            forwarding.set()
            await to_browser({"event": "capture_resumed", "reason": "auto"})

    def schedule_resume() -> None:
        cancel_timer()
        timer["task"] = asyncio.create_task(auto_resume())

    async def browser_loop() -> None:
        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
                payload = message.get("bytes")
                if payload is not None:
                    if len(payload) != AUDIO_FRAME_BYTES:
                        monitor.note_invalid()
                        continue
                    if not forwarding.is_set():
                        continue
                    try:
                        report = monitor.note_sent(payload)
                        await upstream.send(payload)
                    except Exception:
                        return
                    if fanout is not None:
                        with suppress(Exception):
                            fanout.send_frame(payload)
                    if report is not None:
                        await to_browser({"event": "quality", "audio": report})
                    continue
                text = message.get("text")
                if text == "finish":
                    if forwarding.is_set():
                        try:
                            await upstream.send("finish")
                        except Exception:
                            return
                elif text == "resume":
                    # 播放模式在 endpoint 到 reply 之间、重复确认时都不能提前开麦。
                    if client_playback and not reply_ready.is_set():
                        continue
                    reply_ready.clear()
                    forwarding.set()
                    cancel_timer()
                    await to_browser({"event": "capture_resumed", "reason": "client"})
                else:
                    with suppress(Exception):
                        await ws.close(1003, "send PCM frames or finish/resume")
                    return
        except WebSocketDisconnect:
            return
        except Exception:
            return

    async def voice_loop() -> None:
        try:
            async for raw in upstream:
                if isinstance(raw, (bytes, bytearray)):
                    continue
                try:
                    data = json.loads(raw)
                except (ValueError, TypeError):
                    data = {"event": "error", "code": "voice_bad_message"}
                if not isinstance(data, dict):
                    data = {"event": "error", "code": "voice_bad_message"}
                event = data.get("event")
                if event in ("endpoint", "reply", "no_speech", "error"):
                    forwarding.clear()
                    reply_ready.clear()
                    cancel_timer()
                if event in ("reply", "no_speech"):
                    reply_ready.set()
                    if not client_playback:
                        schedule_resume()
                # 成员二后续版本会带 session_id/turn_id；原样透传，缺失时补 session_id。
                if "session_id" not in data:
                    data["session_id"] = session_id
                await to_browser(data)
        except Exception:
            return

    browser_task = asyncio.create_task(browser_loop())
    voice_task = asyncio.create_task(voice_loop())
    proactive_task = (
        asyncio.create_task(proactive_loop()) if proactive_queue is not None else None
    )
    try:
        done, pending = await asyncio.wait(
            {browser_task, voice_task}, return_when=asyncio.FIRST_COMPLETED
        )
        if voice_task in done and not browser_task.done():
            with suppress(Exception):
                await ws.close(1011, "voice upstream closed")
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    finally:
        cancel_timer()
        tasks = [browser_task, voice_task]
        if proactive_task is not None:
            tasks.append(proactive_task)
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        with suppress(Exception):
            await upstream.close()
