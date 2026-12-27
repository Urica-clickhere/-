from __future__ import annotations

import asyncio
from contextlib import contextmanager, suppress
from datetime import datetime
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib.parse import parse_qs, urlsplit

from fastapi.testclient import TestClient
from websockets.asyncio.server import serve

from capture_service import SCHEMA_VERSION
from capture_service.app import create_app
from capture_service.perception import PerceptionFanout, build_perception_url
from tests.helpers import make_settings
from tests.test_relay import FRAME_A, FRAME_B, voice_stub


@contextmanager
def perception_stub():
    """模拟成员一感知网关 /ws/perception。"""
    state = {
        "connections": 0,
        "paths": [],
        "starts": [],
        "frames": [],
        "texts": [],
        "stops": [],
    }
    holder: dict[str, object] = {}
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()

    async def handler(ws):
        state["connections"] += 1
        try:
            state["paths"].append(ws.request.path)
        except Exception:
            pass
        try:
            first = await ws.recv()
        except Exception:
            return
        if isinstance(first, str):
            state["texts"].append(first)
            try:
                obj = json.loads(first)
            except (ValueError, TypeError):
                obj = None
            if isinstance(obj, dict) and obj.get("type") == "start":
                state["starts"].append(obj)
        async for message in ws:
            if isinstance(message, (bytes, bytearray)):
                state["frames"].append(bytes(message))
                await ws.send(
                    json.dumps(
                        {
                            "type": "ack",
                            "seq": len(state["frames"]) - 1,
                            "accepted": True,
                            "reason": None,
                        }
                    )
                )
            else:
                state["texts"].append(message)
                try:
                    obj = json.loads(message)
                except (ValueError, TypeError):
                    continue
                if isinstance(obj, dict) and obj.get("type") == "stop":
                    state["stops"].append(obj)
                    with suppress(Exception):
                        await ws.send(json.dumps({"type": "stop", "reason": "session_closed"}))

    async def start():
        server = await serve(handler, "127.0.0.1", 0)
        holder["server"] = server
        holder["port"] = server.sockets[0].getsockname()[1]

    asyncio.run_coroutine_threadsafe(start(), loop).result(timeout=10)
    try:
        yield f"ws://127.0.0.1:{holder['port']}/ws/perception", state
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


class PerceptionFanoutTests(unittest.TestCase):
    def test_build_url_preserves_query_and_sets_session(self):
        self.assertEqual(
            build_perception_url("ws://127.0.0.1:8780/ws/perception?x=1", "sess-1"),
            "ws://127.0.0.1:8780/ws/perception?x=1&session_id=sess-1",
        )

    def test_start_handshake_frames_and_stop(self):
        with perception_stub() as (url, state):

            async def scenario():
                fanout = PerceptionFanout(url, "sess-p", retry_seconds=0.05)
                fanout.start()
                for _ in range(100):
                    if fanout.connected:
                        break
                    await asyncio.sleep(0.02)
                self.assertTrue(fanout.connected)
                frame = b"\x01\x00" * 320
                fanout.send_frame(frame)
                for _ in range(100):
                    if state["frames"]:
                        break
                    await asyncio.sleep(0.02)
                await fanout.close()
                self.assertFalse(fanout.connected)

            asyncio.run(scenario())

            self.assertEqual(len(state["starts"]), 1)
            start = state["starts"][0]
            self.assertEqual(start["type"], "start")
            self.assertEqual(start["schema_version"], SCHEMA_VERSION)
            self.assertEqual(start["session_id"], "sess-p")
            self.assertEqual(start["sample_rate"], 16000)
            self.assertEqual(start["channels"], 1)
            self.assertEqual(start["format"], "pcm_s16le")
            self.assertEqual(start["frame_ms"], 20)
            datetime.fromisoformat(start["started_at"].replace("Z", "+00:00"))
            query = parse_qs(urlsplit(state["paths"][0]).query)
            self.assertEqual(query["session_id"], ["sess-p"])
            self.assertEqual(state["frames"], [b"\x01\x00" * 320])
            self.assertEqual(state["stops"], [{"type": "stop"}])

    def test_unreachable_does_not_raise(self):
        async def scenario():
            fanout = PerceptionFanout(
                "ws://127.0.0.1:1/ws/perception", "sess-down", retry_seconds=0.05
            )
            fanout.start()
            for _ in range(5):
                fanout.send_frame(b"\x00" * 640)
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.15)
            self.assertFalse(fanout.connected)
            await fanout.close()

        asyncio.run(scenario())

    def test_queue_drops_oldest_when_full(self):
        fanout = PerceptionFanout(
            "ws://127.0.0.1:8780/ws/perception", "sess-q", queue_max=2
        )
        for index in range(3):
            fanout.send_frame(bytes([index]) * 640)
        self.assertEqual(fanout.dropped, 1)
        self.assertEqual(fanout._queue.qsize(), 2)


class PerceptionRelayIntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data_dir = Path(tmp.name)

    def wait_for(self, predicate, timeout: float = 4.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.02)
        return predicate()

    def test_relay_fanout_pause_resume_and_health(self):
        with voice_stub(scripted=True) as (voice_url, voice_state), perception_stub() as (
            perception_url,
            perception_state,
        ):
            settings = make_settings(
                self.data_dir,
                voice_ws_url=voice_url,
                perception_ws_url=perception_url,
                resume_delay_ms=60000,
            )
            with TestClient(create_app(settings)) as client:
                with client.websocket_connect("/ws/capture?session_id=fanout-sess&slow=1") as ws:
                    ws.send_bytes(FRAME_A)
                    events = [ws.receive_json() for _ in range(3)]
                    self.assertEqual(
                        [item["event"] for item in events], ["pending", "endpoint", "reply"]
                    )
                    self.assertEqual(events[2]["session_id"], "fanout-sess")
                    self.assertEqual(events[2]["turn_id"], "turn-1")
                    self.assertTrue(self.wait_for(lambda: perception_state["frames"] == [FRAME_A]))
                    self.assertEqual(perception_state["starts"][0]["session_id"], "fanout-sess")
                    health = client.get("/health").json()
                    self.assertEqual(health["schema_version"], SCHEMA_VERSION)
                    self.assertTrue(health["ready"])
                    self.assertTrue(health["perception_ws_configured"])
                    self.assertTrue(health["perception_ws_connected"])
                    self.assertTrue(health["dependencies"]["member1"]["configured"])

                    # endpoint 后主链路与旁路都应暂停
                    ws.send_bytes(FRAME_B)
                    time.sleep(0.25)
                    self.assertEqual(voice_state["frames"], [FRAME_A])
                    self.assertEqual(perception_state["frames"], [FRAME_A])

                    ws.send_text("resume")
                    self.assertEqual(ws.receive_json()["event"], "capture_resumed")
                    ws.send_bytes(FRAME_B)
                    self.assertTrue(
                        self.wait_for(
                            lambda: voice_state["frames"] == [FRAME_A, FRAME_B]
                            and perception_state["frames"] == [FRAME_A, FRAME_B]
                        )
                    )
                self.assertTrue(
                    self.wait_for(lambda: perception_state["stops"] == [{"type": "stop"}])
                )
                health = client.get("/health").json()
                self.assertFalse(health["perception_ws_connected"])

    def test_fanout_unreachable_does_not_break_voice_relay(self):
        with voice_stub(scripted=False) as (voice_url, voice_state):
            settings = make_settings(
                self.data_dir,
                voice_ws_url=voice_url,
                perception_ws_url="ws://127.0.0.1:1/ws/perception",
            )
            with TestClient(create_app(settings)) as client:
                with client.websocket_connect("/ws/capture?session_id=fanout-down&slow=1") as ws:
                    ws.send_bytes(FRAME_A)
                    self.assertTrue(self.wait_for(lambda: voice_state["frames"] == [FRAME_A]))
                    health = client.get("/health").json()
                    self.assertTrue(health["perception_ws_configured"])
                    self.assertFalse(health["perception_ws_connected"])
                    ws.send_text("finish")
                    self.assertEqual(ws.receive_json()["event"], "no_speech")


if __name__ == "__main__":
    unittest.main()
