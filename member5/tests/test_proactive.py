from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest

from fastapi.testclient import TestClient

from capture_service.app import create_app
from capture_service.proactive import ProactiveBroker
from tests.helpers import make_settings
from tests.test_relay import FRAME_A, voice_stub


def proactive_payload(session_id: str = "proactive-sess") -> dict:
    return {
        "event": "proactive",
        "session_id": session_id,
        "turn_id": "turn-proactive",
        "reply": "我在这儿呢。今天有没有哪会儿，特别想找人说说话？",
        "intent": "listen",
        "risk": [],
        "source": "member3",
        "drive": {
            "live2d_expression": "Sad.exp3.json",
            "speakable": True,
            "duration_ms": 3000,
            "mouth_open_envelope": [0.2, 0.8, 0.4],
        },
        "audio_wav_base64": "UklGRg==",
        "custom_field": "kept",
    }


class ProactiveApiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data_dir = Path(tmp.name)

    def make_client(self, voice_url: str) -> TestClient:
        settings = make_settings(self.data_dir, voice_ws_url=voice_url)
        return self.enterContext(TestClient(create_app(settings)))

    def wait_for(self, predicate, timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.02)
        return predicate()

    def test_active_session_receives_proactive_without_breaking_voice(self):
        with voice_stub() as (voice_url, voice_state):
            client = self.make_client(voice_url)
            with client.websocket_connect(
                "/ws/capture?session_id=pro-active&playback=client"
            ) as ws:
                response = client.post(
                    "/api/proactive", json=proactive_payload("pro-active")
                )
                self.assertEqual(response.status_code, 200, response.text)
                body = response.json()
                self.assertTrue(body["ok"])
                self.assertTrue(body["delivered"])
                self.assertFalse(body["queued"])
                self.assertEqual(body["subscribers"], 1)
                self.assertEqual(body["session_id"], "pro-active")

                event = ws.receive_json()
                self.assertEqual(event["event"], "proactive")
                self.assertEqual(event["session_id"], "pro-active")
                self.assertEqual(event["turn_id"], "turn-proactive")
                self.assertIn("今天有没有", event["reply"])
                self.assertEqual(event["drive"]["live2d_expression"], "Sad.exp3.json")
                self.assertEqual(event["audio_wav_base64"], "UklGRg==")
                self.assertEqual(event["custom_field"], "kept")

                # 主动事件不影响原有语音帧转发。
                ws.send_bytes(FRAME_A)
                self.assertTrue(self.wait_for(lambda: voice_state["frames"] == [FRAME_A]))
                health = client.get("/health").json()
                self.assertEqual(health["proactive_pending"], 0)

    def test_event_queues_until_matching_session_connects(self):
        with voice_stub() as (voice_url, _):
            client = self.make_client(voice_url)
            response = client.post(
                "/api/proactive", json=proactive_payload("pro-queued")
            )
            self.assertEqual(response.status_code, 202, response.text)
            body = response.json()
            self.assertTrue(body["queued"])
            self.assertFalse(body["delivered"])
            self.assertEqual(body["pending"], 1)
            self.assertEqual(client.get("/health").json()["proactive_pending"], 1)

            with client.websocket_connect(
                "/ws/capture?session_id=pro-queued&playback=client"
            ) as ws:
                event = ws.receive_json()
                self.assertEqual(event["event"], "proactive")
                self.assertEqual(event["session_id"], "pro-queued")
                self.assertIn("今天有没有", event["reply"])
                self.assertEqual(
                    client.get("/health").json()["proactive_pending"], 0
                )

    def test_minimal_payload_gets_safe_defaults(self):
        with voice_stub() as (voice_url, _):
            client = self.make_client(voice_url)
            with client.websocket_connect(
                "/ws/capture?session_id=pro-defaults&playback=client"
            ) as ws:
                payload = {
                    "session_id": "pro-defaults",
                    "reply": "我在呢，想聊聊的时候随时叫我。",
                }
                response = client.post("/api/proactive", json=payload)
                self.assertEqual(response.status_code, 200, response.text)
                event = ws.receive_json()
                self.assertEqual(event["event"], "proactive")
                self.assertEqual(event["intent"], "listen")
                self.assertEqual(event["risk"], [])
                self.assertEqual(event["source"], "member3")

    def test_invalid_proactive_payloads_are_rejected(self):
        with voice_stub() as (voice_url, _):
            client = self.make_client(voice_url)
            base = proactive_payload("pro-invalid")
            cases = []
            missing_session = dict(base)
            missing_session.pop("session_id")
            cases.append(missing_session)
            missing_reply = dict(base)
            missing_reply.pop("reply")
            cases.append(missing_reply)
            wrong_event = dict(base, event="reply")
            cases.append(wrong_event)
            bad_session = dict(base, session_id="bad id")
            cases.append(bad_session)
            for payload in cases:
                response = client.post("/api/proactive", json=payload)
                self.assertEqual(response.status_code, 422, (payload, response.text))

    def test_oversized_proactive_body_rejected(self):
        with voice_stub() as (voice_url, _):
            client = self.make_client(voice_url)
            payload = proactive_payload("pro-large")
            payload["audio_wav_base64"] = "A" * (8 * 1024 * 1024 + 1)
            response = client.post("/api/proactive", json=payload)
            self.assertEqual(response.status_code, 413, response.text)


class ProactiveBrokerTests(unittest.TestCase):
    def test_ttl_drops_expired_events(self):
        now = [0.0]
        broker = ProactiveBroker(ttl_seconds=5, clock=lambda: now[0])
        broker.publish("sess-a", {"event": "proactive", "reply": "old"})
        self.assertEqual(broker.pending_count(), 1)
        now[0] = 6.0
        self.assertEqual(broker.pending_count(), 0)
        queue = broker.subscribe("sess-a")
        self.assertTrue(queue.empty())
        broker.unsubscribe("sess-a", queue)

    def test_per_session_queue_is_bounded(self):
        broker = ProactiveBroker(max_per_session=2, clock=lambda: 0.0)
        for index in range(3):
            broker.publish("sess-a", {"event": "proactive", "reply": str(index)})
        queue = broker.subscribe("sess-a")
        self.assertEqual(queue.get_nowait()["reply"], "1")
        self.assertEqual(queue.get_nowait()["reply"], "2")
        self.assertTrue(queue.empty())
        broker.unsubscribe("sess-a", queue)


if __name__ == "__main__":
    unittest.main()
