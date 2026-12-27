"""成员五 -> 成员一 音频感知旁路（协议 v1.1 4.3.2）。

只在音频帧已成功转发给成员二、且处于采集状态时，把同一帧非阻塞地旁路到
成员一的 ``/ws/perception``。旁路连接失败、断开或重连都不能影响浏览器与
成员二的语音主链路。
"""
from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import datetime, timezone
import json
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from websockets.asyncio.client import connect as ws_connect

from . import SCHEMA_VERSION

SAMPLE_RATE = 16000
CHANNELS = 1
FORMAT = "pcm_s16le"
FRAME_MS = 20
SEND_QUEUE_MAX = 100
RETRY_SECONDS = 1.0


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def build_perception_url(base: str, session_id: str) -> str:
    parts = urlsplit(base)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query["session_id"] = session_id
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


class PerceptionFanout:
    """单会话的成员一音频旁路客户端。

    - ``start()`` 只创建后台任务，连接与重连都在后台进行，不阻塞主链路；
    - ``send_frame()`` 非阻塞入队，队列满时丢弃最旧帧；
    - 连接失败/断开只更新 ``connected`` 状态并重连，不向调用方抛异常；
    - ``close()`` 唤醒后台任务，发送 ``stop`` 并关闭连接。
    """

    def __init__(
        self,
        url: str,
        session_id: str,
        *,
        queue_max: int = SEND_QUEUE_MAX,
        retry_seconds: float = RETRY_SECONDS,
        started_at: str | None = None,
    ) -> None:
        self.url = build_perception_url(url, session_id)
        self.session_id = session_id
        self.started_at = started_at or utc_now_iso()
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=max(1, queue_max))
        self._retry_seconds = max(0.05, retry_seconds)
        self._task: asyncio.Task[None] | None = None
        self._closed = False
        self._connected = False
        self._ws = None
        self._dropped = 0
        self._frames_sent = 0
        self._last_error: str | None = None

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def dropped(self) -> int:
        return self._dropped

    @property
    def frames_sent(self) -> int:
        return self._frames_sent

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def start(self) -> None:
        if self._task is None and not self._closed:
            self._task = asyncio.create_task(self._run())

    def send_frame(self, frame: bytes) -> None:
        if self._closed or not frame:
            return
        try:
            self._queue.put_nowait(frame)
        except asyncio.QueueFull:
            # 不阻塞主链路：丢弃最旧的一帧，给新帧让位。
            with suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()
            self._dropped += 1
            with suppress(asyncio.QueueFull):
                self._queue.put_nowait(frame)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        task = self._task
        if task is None:
            return
        # 唤醒等待队列的后台任务，让它发送 stop 并关闭连接。
        try:
            self._queue.put_nowait(None)
        except asyncio.QueueFull:
            with suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()
            with suppress(asyncio.QueueFull):
                self._queue.put_nowait(None)
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=3.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            task.cancel()
            with suppress(BaseException):
                await task
        finally:
            self._task = None

    async def _read(self, ws) -> None:
        """读取成员一返回的 ack/error；只保留错误码，不记录音频内容。"""
        try:
            async for raw in ws:
                if isinstance(raw, (bytes, bytearray)):
                    continue
                try:
                    data = json.loads(raw)
                except (ValueError, TypeError):
                    continue
                if isinstance(data, dict) and data.get("type") == "error":
                    self._last_error = str(data.get("code") or "error")[:64]
        except Exception:
            return

    async def _run(self) -> None:
        while not self._closed:
            reader: asyncio.Task[None] | None = None
            try:
                async with ws_connect(
                    self.url,
                    open_timeout=2.0,
                    close_timeout=1.0,
                    max_size=2 ** 20,
                ) as ws:
                    self._ws = ws
                    self._connected = True
                    await ws.send(
                        json.dumps(
                            {
                                "type": "start",
                                "schema_version": SCHEMA_VERSION,
                                "session_id": self.session_id,
                                "sample_rate": SAMPLE_RATE,
                                "channels": CHANNELS,
                                "format": FORMAT,
                                "frame_ms": FRAME_MS,
                                "started_at": self.started_at,
                            }
                        )
                    )
                    reader = asyncio.create_task(self._read(ws))
                    while not self._closed:
                        frame = await self._queue.get()
                        if frame is None:
                            break
                        await ws.send(frame)
                        self._frames_sent += 1
                    if self._closed:
                        with suppress(Exception):
                            # 成员一当前网关只接受 "stop" 或紧凑的 {"type":"stop"}；
                            # 带 reason 的协议样例会被它判为 invalid_schema，因此这里
                            # 发送兼容当前网关的紧凑 JSON。
                            await ws.send(json.dumps({"type": "stop"}, separators=(",", ":")))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # 连接/发送失败只记录错误类型；主链路继续工作。
                self._last_error = type(exc).__name__[:64]
            finally:
                self._connected = False
                self._ws = None
                if reader is not None:
                    reader.cancel()
                    with suppress(Exception):
                        await reader
            if not self._closed:
                # 重连不补发断线期间积压的旧音频，避免延迟回放。
                while not self._queue.empty():
                    with suppress(asyncio.QueueEmpty):
                        self._queue.get_nowait()
                await asyncio.sleep(self._retry_seconds)
