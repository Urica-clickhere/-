from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from urllib.parse import parse_qs, urlsplit

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.asyncio.server import serve

from capture_service.app import create_app
from tests.helpers import make_settings

SILENT_FRAME = b"\x00" * 640
FRAME_A = b"\x01\x00" * 320
FRAME_B = b"\x02\x00" * 320
FRAME_C = b"\x03\x00" * 320


@contextmanager
def voice_stub(scripted: bool = False):
    """模拟成员二 /ws/voice 的本地桩服务。

    scripted=False：只记录收到的帧和文本；收到 finish 回复 no_speech。
    scripted=True：收到第一帧后依次发送 pending、endpoint、reply。
    """
    state = {"connections": 0, "paths": [], "frames": [], "texts": []}
    holder: dict[str, object] = {}
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()

    async def handler(ws):
        state["connections"] += 1
        try:
            state["paths"].append(ws.request.path)
            sid = parse_qs(urlsplit(ws.request.path).query).get("session_id", [""])[0]
        except Exception:
            sid = ""
        base = {"session_id": sid, "turn_id": "turn-1"}
        count = 0
        async for message in ws:
            if isinstance(message, (bytes, bytearray)):
                state["frames"].append(bytes(message))
                count += 1
                if scripted and count == 1:
                    await ws.send(json.dumps({**base, "event": "pending"}))
                    await ws.send(json.dumps({**base, "event": "endpoint"}))
                    await ws.send(
                        json.dumps(
                            {
                                **base,
                                "event": "reply",
                                "reply": "好的",
                                "intent": "chat",
                                "risk": None,
                                "source": "rules",
                            }
                        )
                    )
            else:
                state["texts"].append(message)
                if message == "finish":
                    await ws.send(json.dumps({**base, "event": "no_speech"}))

    async def start():
        server = await serve(handler, "127.0.0.1", 0)
        holder["server"] = server
        holder["port"] = server.sockets[0].getsockname()[1]

    asyncio.run_coroutine_threadsafe(start(), loop).result(timeout=10)
    try:
        yield f"ws://127.0.0.1:{holder['port']}/ws/voice", state
    finally:
        server = holder.get("server")
        if server is not None:

            async def close():
                server.close()
                await server.wait_closed()

            try:
                asyncio.run_coroutine_threadsafe(close(), loop).result(timeout=5)
            except Exception:
                pass
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=3)
        loop.close()


class RelayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data_dir = Path(tmp.name)

    def make_client(self, **overrides) -> TestClient:
        app = create_app(make_settings(self.data_dir, **overrides))
        return self.enterContext(TestClient(app))

    def wait_for(self, predicate, timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.02)
        return predicate()

    def test_forwards_pcm_and_reports_quality(self):
        with voice_stub(scripted=False) as (voice_url, state):
            client = self.make_client(
                voice_ws_url=voice_url, audio_report_frames=2, resume_delay_ms=1000
            )
            with client.websocket_connect("/ws/capture?session_id=relay-sess&slow=1") as ws:
                ws.send_bytes(b"short")  # 非法帧：应被丢弃并计入 invalid_frames
                ws.send_bytes(SILENT_FRAME)
                ws.send_bytes(SILENT_FRAME)
                quality = ws.receive_json()
                self.assertEqual(quality["event"], "quality")
                audio = quality["audio"]
                self.assertEqual(audio["window_frames"], 2)
                self.assertEqual(audio["frames_sent"], 2)
                self.assertEqual(audio["invalid_frames"], 1)
                self.assertIn("too_quiet", audio["warnings"])
                self.assertTrue(self.wait_for(lambda: len(state["frames"]) == 2))
                self.assertTrue(all(len(frame) == 640 for frame in state["frames"]))

                self.assertEqual(len(state["paths"]), 1)
                query = parse_qs(urlsplit(state["paths"][0]).query)
                self.assertEqual(query["session_id"], ["relay-sess"])
                self.assertEqual(query["slow"], ["1"])
                self.assertEqual(query["events"], ["1"])

                ws.send_text("finish")
                event = ws.receive_json()
                self.assertEqual(event["event"], "no_speech")
                self.assertTrue(self.wait_for(lambda: "finish" in state["texts"]))

    def test_pause_after_endpoint_and_manual_resume(self):
        with voice_stub(scripted=True) as (voice_url, state):
            client = self.make_client(voice_ws_url=voice_url, resume_delay_ms=60000)
            with client.websocket_connect("/ws/capture?session_id=relay-pause&slow=1") as ws:
                ws.send_bytes(FRAME_A)
                self.assertEqual(ws.receive_json()["event"], "pending")
                self.assertEqual(ws.receive_json()["event"], "endpoint")
                reply = ws.receive_json()
                self.assertEqual(reply["event"], "reply")
                self.assertEqual(reply["reply"], "好的")
                # 成员二事件里的 session_id/turn_id 原样透传给浏览器。
                self.assertEqual(reply["session_id"], "relay-pause")
                self.assertEqual(reply["turn_id"], "turn-1")

                # endpoint 之后处于暂停状态：这些帧不应转发给成员二
                ws.send_bytes(FRAME_B)
                ws.send_bytes(FRAME_C)
                time.sleep(0.25)
                self.assertEqual(len(state["frames"]), 1)

                ws.send_text("resume")
                resumed = ws.receive_json()
                self.assertEqual(resumed["event"], "capture_resumed")
                self.assertEqual(resumed["reason"], "client")

                ws.send_bytes(FRAME_B)
                self.assertTrue(self.wait_for(lambda: len(state["frames"]) == 2))
                self.assertEqual(state["frames"][1], FRAME_B)

    def test_auto_resume_after_delay(self):
        with voice_stub(scripted=True) as (voice_url, state):
            client = self.make_client(voice_ws_url=voice_url, resume_delay_ms=150)
            with client.websocket_connect("/ws/capture?session_id=relay-auto&slow=1") as ws:
                ws.send_bytes(FRAME_A)
                events = [ws.receive_json() for _ in range(3)]
                self.assertEqual([item["event"] for item in events], ["pending", "endpoint", "reply"])
                resumed = ws.receive_json()
                self.assertEqual(resumed["event"], "capture_resumed")
                self.assertEqual(resumed["reason"], "auto")
                ws.send_bytes(FRAME_B)
                self.assertTrue(self.wait_for(lambda: len(state["frames"]) == 2))

    def test_client_playback_waits_for_ack_past_legacy_delay(self):
        with voice_stub(scripted=True) as (voice_url, state):
            client = self.make_client(voice_ws_url=voice_url, resume_delay_ms=50)
            with client.websocket_connect("/ws/capture?playback=client&slow=1") as ws:
                ws.send_bytes(FRAME_A)
                events = [ws.receive_json()["event"] for _ in range(3)]
                self.assertEqual(events, ["pending", "endpoint", "reply"])
                time.sleep(0.2)
                ws.send_bytes(FRAME_B)
                ws.send_text("finish")
                ws.send_text("resume")
                self.assertEqual(ws.receive_json(), {"event": "capture_resumed", "reason": "client"})
                ws.send_text("resume")  # 重复确认不得影响下一轮
                ws.send_bytes(FRAME_C)
                ws.send_text("finish")
                self.assertEqual(ws.receive_json()["event"], "no_speech")
                self.assertEqual(state["frames"], [FRAME_A, FRAME_C])
                self.assertEqual(state["texts"], ["finish"])
                ws.send_text("resume")
                self.assertEqual(ws.receive_json()["reason"], "client")

    def test_upstream_unavailable(self):
        client = self.make_client(voice_ws_url="ws://127.0.0.1:1/ws/voice")
        with client.websocket_connect("/ws/capture?session_id=relay-down&slow=1") as ws:
            data = ws.receive_json()
            self.assertEqual(data, {"event": "error", "code": "voice_unavailable"})
            with self.assertRaises(WebSocketDisconnect):
                ws.receive_json()

    def test_invalid_session_id_is_rejected(self):
        client = self.make_client()
        with client.websocket_connect("/ws/capture?session_id=bad%20id&slow=1") as ws:
            with self.assertRaises(WebSocketDisconnect):
                ws.receive_json()


if __name__ == "__main__":
    unittest.main()
