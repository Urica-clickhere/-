"""Protocol v1.1 tests. Never contact local services or a real elder."""
import asyncio
import json
import os
import struct
import threading
import unittest
from contextlib import contextmanager
from datetime import datetime
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from voice_security.api import create_app
from voice_security.asr import Unavailable
from voice_security.integration_events import EventPublisher, build_dialogue_event, emit_dialogue_event

VOICE = struct.pack("<h", 1600) * 320


class Speech:
    def __init__(self, text):
        self.text = text

    def transcribe(self, pcm):
        if isinstance(self.text, Exception):
            raise self.text
        return self.text


def finish(ws):
    for _ in range(6):
        ws.send_bytes(VOICE)
    ws.send_text("finish")
    return ws.receive_json(), ws.receive_json()


class IntegrationTests(unittest.TestCase):
    @contextmanager
    def service(self, text="", handler=None, **config):
        self.sent = {"m1": [], "m3": []}
        settings = {"A22_M1_DIALOGUE_URL": "http://m1/api/dialogue-text",
                    "A22_M3_DIALOGUE_URL": "http://m3/api/dialogue-events",
                    "A22_EVENT_RETRIES": "2", "A22_EVENT_TIMEOUT": "2", **config}

        async def post(client, url, *, headers, content):
            name = httpx.URL(url).host
            self.sent[name].append(content)
            if handler:
                return await handler(name)
            return httpx.Response(200, json={"ok": True, "duplicate": False})

        with patch.dict(os.environ, settings), patch.object(httpx.AsyncClient, "post", post):
            with TestClient(create_app(Speech(text), model="")) as client:
                yield client

    def test_text_and_voice_share_session_and_send_one_final_event_each(self):
        with self.service("我想女儿了") as client:
            first = client.post("/dialogue", json={"text": "我今天好开心"}).json()
            sid = first["session_id"]
            self.assertRegex(sid, "^[0-9a-f]{32}$")
            with client.websocket_connect("/ws/voice?session_id=" + sid) as ws:
                endpoint, reply = finish(ws)
                self.assertEqual(endpoint, {"event": "endpoint", "session_id": sid,
                                            "turn_id": reply["turn_id"]})
                self.assertEqual(reply["event"], "reply")
                self.assertEqual(reply["session_id"], sid)
        self.assertEqual(self.sent["m1"], self.sent["m3"])
        typed, spoken = map(json.loads, self.sent["m1"])
        self.assertEqual([typed["intent"], spoken["intent"]], ["joy", "family"])
        self.assertEqual(spoken["text"], "我想女儿了")
        self.assertIsNone(typed["start_ms"])
        self.assertEqual((spoken["start_ms"], spoken["end_ms"]), (0, 120))
        self.assertNotEqual(typed["event_id"], spoken["event_id"])
        self.assertNotEqual(typed["turn_id"], spoken["turn_id"])
        for event, result in [(typed, first), (spoken, reply)]:
            self.assertEqual(event["schema_version"], "1.0")
            self.assertEqual(event["session_id"], sid)
            self.assertEqual(event["turn_id"], result["turn_id"])
            self.assertEqual(event["reply"], result["reply"])
            self.assertTrue(event["is_final"])
            self.assertEqual(event["privacy_level"], "normal")
            self.assertIsNotNone(datetime.fromisoformat(event["timestamp"]).tzinfo)

    def test_private_voice_and_year_even_with_listen_intent(self):
        with self.service("验证码是654321") as client:
            year = client.post("/dialogue", json={"session_id": "demo", "text": "我想起了1998年"}).json()
            self.assertEqual(year["intent"], "listen")
            with client.websocket_connect("/ws/voice?session_id=demo") as ws:
                _, reply = finish(ws)
                self.assertIn("credential", reply["risk"])
        self.assertEqual(self.sent["m1"], self.sent["m3"])
        self.assertEqual(len(self.sent["m1"]), 2)
        for body in self.sent["m1"]:
            event = json.loads(body)
            self.assertEqual(event["privacy_level"], "protected")
            self.assertTrue(event["risk"])
            for key in ("text", "text_valence", "text_intensity", "reply"):
                self.assertIsNone(event[key])
            self.assertEqual(event["words"], [])
            for secret in (b"654321", b"1998", b"private_ref", b"source", b"pcm"):
                self.assertNotIn(secret, body)

    def test_silence_and_errors_never_emit(self):
        for transcript, expected in [("  ", "no_speech"), (Unavailable("private"), "error")]:
            with self.subTest(expected=expected), self.service(transcript) as client:
                with client.websocket_connect("/ws/voice?session_id=s") as ws:
                    ws.send_text("finish")
                    self.assertEqual(ws.receive_json(), {"event": "no_speech", "session_id": "s",
                                                         "turn_id": None})
                    endpoint, result = finish(ws)
                    self.assertEqual(result["event"], expected)
                    self.assertEqual(result["turn_id"], endpoint["turn_id"])
                    self.assertEqual(result["session_id"], "s")
                    self.assertNotIn("private", str(result))
            self.assertEqual(self.sent, {"m1": [], "m3": []})

    def test_one_receiver_blocked_does_not_block_reply_or_other_receiver(self):
        arrived, release = threading.Event(), threading.Event()

        async def handler(name):
            if name == "m1":
                while not release.is_set():
                    await asyncio.sleep(0.005)
            else:
                arrived.set()
            return httpx.Response(200, json={"ok": True})

        with self.service("你好", handler) as client:
            try:
                with client.websocket_connect("/ws/voice?session_id=test") as ws:
                    _, reply = finish(ws)
                    self.assertEqual(reply["event"], "reply")
                    self.assertTrue(arrived.wait(1))
                    # The Windows TTS hardware probe can take longer than the HTTP
                    # timeout. Isolate it so this checks only receiver independence.
                    with patch("voice_security.api.tts.available", return_value=True):
                        health = client.get("/health").json()
                    self.assertTrue(health["ready"])
                    self.assertEqual(health["schema_version"], "1.0")
                    self.assertIsNone(health["dependencies"]["member1"]["reachable"])
                    self.assertTrue(health["dependencies"]["member3"]["reachable"])
                    self.assertNotIn("你好", str(health))
            finally:
                release.set()

    def test_timeout_server_failure_and_duplicate_reuse_bytes(self):
        async def handler(name):
            if name == "m3":
                return httpx.Response(422)
            if len(self.sent[name]) == 1:
                raise httpx.ReadTimeout("lost acknowledgement")
            if len(self.sent[name]) == 2:
                return httpx.Response(503)
            return httpx.Response(200, json={"ok": True, "duplicate": True})

        with self.service(handler=handler) as client:
            self.assertEqual(client.post("/dialogue", json={"text": "你好"}).status_code, 200)
        self.assertEqual(len(self.sent["m3"]), 1)
        self.assertEqual(self.sent["m1"], self.sent["m3"] * 3)

    def test_disabled_peer_and_timeout_override(self):
        async def handler(name):
            await asyncio.sleep(3)

        with self.service(handler=handler, A22_M1_DIALOGUE_URL="", A22_EVENT_RETRIES="1",
                          A22_EVENT_TIMEOUT="0.02") as client:
            client.post("/dialogue", json={"text": "你好"})
        self.assertFalse(self.sent["m1"])
        self.assertEqual(len(self.sent["m3"]), 2)

    def test_duplicate_ack_is_success_and_422_is_not_retried(self):
        async def handler(name):
            if name == "m3":
                return httpx.Response(422)
            return httpx.Response(200, json={"ok": True, "duplicate": True})

        with self.service(handler=handler) as client:
            client.post("/dialogue", json={"text": "等一下"})
            with patch("voice_security.api.tts.available", return_value=True):
                stats = client.get("/health").json()["event_delivery"]
            self.assertEqual(stats["member1"]["delivered"], 1)
            self.assertEqual(stats["member3"]["failed"], 1)
            self.assertEqual(stats["member3"]["retries"], 0)
        self.assertEqual(len(self.sent["m1"]), 1)
        self.assertEqual(len(self.sent["m3"]), 1)

    def test_long_text_risk_is_checked_before_truncation(self):
        with self.service() as client:
            for suffix in ("", "银行卡号"):
                client.post("/dialogue", json={"text": "好" * 2001 + suffix})
        normal, protected = map(json.loads, self.sent["m3"])
        self.assertEqual(len(normal["text"]), 2000)
        self.assertIsNone(protected["text"])

    def test_queue_bound_and_unknown_internal_intent(self):
        with patch.dict(os.environ, {"A22_M1_DIALOGUE_URL": "http://m1", "A22_M3_DIALOGUE_URL": ""}):
            publisher = EventPublisher()
        event = build_dialogue_event("生活有点难", {"intent": "concern", "risk": [], "reply": "我在听"},
                                     session_id="test", turn_id="1")
        self.assertEqual(event["intent"], "listen")
        for _ in range(33):
            emit_dialogue_event(publisher, event)
        self.assertEqual(publisher.queues["member1"].qsize(), 32)
        self.assertEqual(publisher.stats["member1"]["dropped"], 1)
        self.assertEqual(publisher.queues["member3"].qsize(), 0)
