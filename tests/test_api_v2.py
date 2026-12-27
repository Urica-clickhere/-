"""Regression checks for streaming turn taking and the local conversation boundary."""
import struct
import threading
import time
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient

from voice_security.api import Sessions, create_app, needs_more
from voice_security.endpoint import Endpoint

VOICE = struct.pack("<h", 1600) * 320
PAUSE = bytes(640)


class MockSpeech:
    def __init__(self):
        self.called = threading.Event()
        self.n = 0

    def transcribe(self, data):
        self.n += 1
        self.called.set()
        return "因为" if self.n == 1 else "我今天不高兴"


@patch.dict("os.environ", {"A22_M1_DIALOGUE_URL": "", "A22_M3_DIALOGUE_URL": ""})
class ServiceTests(unittest.TestCase):
    @patch("voice_security.conversation._ollama", return_value="我在听。")
    def test_clear_during_asr_discards_previous_turn(self, generate):
        ready, release = threading.Event(), threading.Event()

        class DelayedASR:
            def transcribe(self, data):
                ready.set()
                release.wait(3)
                return "我想养一盆花"

        with TestClient(create_app(DelayedASR(), model="local")) as c:
            with c.websocket_connect("/ws/voice?session_id=clear-test") as ws:
                for _ in range(6):
                    ws.send_bytes(VOICE)
                ws.send_text("finish")
                self.assertEqual(ws.receive_json()["event"], "endpoint")
                try:
                    self.assertTrue(ready.wait(2))
                    self.assertEqual(c.delete("/dialogue/clear-test").status_code, 204)
                finally:
                    release.set()
                self.assertEqual(ws.receive_json()["event"], "no_speech")
                generate.assert_not_called()
                c.post("/dialogue", json={"session_id":"clear-test", "text":"重新开始"})
                self.assertEqual(len(generate.call_args.args[1]), 2)

    @patch("voice_security.conversation._ollama", return_value="我们来聊聊花。")
    def test_spoken_payment_and_resumption(self, generate):
        with TestClient(create_app(model="local")) as c:
            for phrase in ("我想给女儿转点钱", "帮我给孙女汇点钱", "给她打五百块", "帮我转给女儿一笔钱"):
                r=c.post("/dialogue",json={"text":phrase}).json()
                self.assertIn("payment",r["risk"])
            generate.assert_not_called()
            phrase="等一下，好了，我想好了，我要聊养花"
            self.assertFalse(needs_more(phrase))
            r=c.post("/dialogue",json={"text":phrase}).json()
            self.assertEqual(r["source"],"ollama")
            r=c.post("/dialogue",json={"text":"我想好了，不过请再等一下"}).json()
            self.assertEqual(r["intent"],"wait")
            generate.assert_called_once()

    def test_slow_resume_and_finish(self):
        with TestClient(create_app(MockSpeech(), model="")) as c:
            with c.websocket_connect("/ws/voice?events=1&slow=1") as ws:
                for x in [VOICE]*5 + [PAUSE]*75:
                    ws.send_bytes(x)
                pending = ws.receive_json()
                sid = pending["session_id"]
                self.assertTrue(sid)
                self.assertEqual(pending, {"event": "pending", "session_id": sid, "turn_id": None})
                for _ in range(4):
                    ws.send_bytes(VOICE)
                self.assertEqual(ws.receive_json(), {"event": "resumed", "session_id": sid, "turn_id": None})
                ws.send_text("finish")
                endpoint = ws.receive_json()
                self.assertEqual(endpoint["event"], "endpoint")
                self.assertTrue(endpoint["turn_id"])
                self.assertEqual(endpoint["session_id"], sid)
                reply = ws.receive_json()
                self.assertEqual(reply["turn_id"], endpoint["turn_id"])
                self.assertEqual(reply["session_id"], endpoint["session_id"])
                self.assertEqual(reply["event"], "reply")

    def test_incomplete_fragment_hold(self):
        self.assertTrue(needs_more("我想说，因为……"))
        self.assertFalse(needs_more("因为今天很高兴。"))
        d=Endpoint()
        for frame in [VOICE]*5+[PAUSE]*45:
            d.feed(frame)
        d.defer()
        self.assertEqual(d.wait_frames,95)
        for frame in [PAUSE]*22+[VOICE]*3:
            self.assertIsNone(d.feed(frame))
        self.assertFalse(d.pending)
        d.take()
        self.assertEqual(d.wait_frames,65)

    def test_websocket_preview_extends_first_gap(self):
        stub=MockSpeech()
        with TestClient(create_app(stub,model="")) as c:
            with c.websocket_connect("/ws/voice?events=1") as ws:
                for x in [VOICE]*6 + [PAUSE]*45:
                    ws.send_bytes(x)
                self.assertEqual(ws.receive_json()["event"], "pending")
                self.assertTrue(stub.called.wait(1))
                time.sleep(.04)
                for x in [PAUSE]*30 + [VOICE]*3:
                    ws.send_bytes(x)
                self.assertEqual(ws.receive_json()["event"], "resumed")
                ws.send_text("finish")
                self.assertEqual(ws.receive_json()["event"], "endpoint")
                self.assertEqual(ws.receive_json()["intent"], "listen")

    @patch("voice_security.conversation._ollama",return_value="我在听。")
    def test_shared_session_privacy_and_reset(self, generate):
        with TestClient(create_app(MockSpeech(),model="local")) as c:
            def say(text):
                return c.post("/dialogue",json={"text":text,"session_id":"demo"}).json()
            self.assertEqual(say("今天我想家了")["source"],"ollama")
            self.assertEqual(say("我是1956年出生的")["risk"],["year"])
            with c.websocket_connect("/ws/voice?session_id=demo") as ws:
                for _ in range(5):
                    ws.send_bytes(VOICE)
                ws.send_text("finish")
                self.assertEqual(ws.receive_json()["event"],"endpoint")
                self.assertEqual(ws.receive_json()["source"],"ollama")
            messages=generate.call_args.args[1]
            self.assertEqual(len(messages),4)
            self.assertNotIn("1956",str(messages))
            self.assertEqual(c.delete("/dialogue/demo").status_code,204)
            say("现在从头聊吧")
            self.assertEqual(len(generate.call_args.args[1]),2)

    def test_retention_and_expiration(self):
        s=Sessions("",limit=1)
        old=s.get("1")
        old.reply("验证码")
        self.assertTrue(old.vault.entries)
        s.get("2")
        self.assertFalse(old.vault.entries)
        self.assertNotIn("1",s.items)
        s.ttl=0
        s.expire()
        self.assertFalse(s.items)

    @patch("voice_security.api.tts.synthesize",return_value=b"RIFF")
    def test_product_speech_only(self, speak):
        with TestClient(create_app(MockSpeech(),model="")) as c:
            self.assertIn("小禾",c.get("/").text)
            self.assertEqual(c.post("/dialogue",json={"text":"你好","session_id":[]}).status_code,422)
            for text in ["帮我转账","让我想想","我今天不高兴"]:
                data=c.post("/dialogue",json={"text":text}).json()
                res=c.post("/speak",json={"text":data["reply"]})
                self.assertEqual(res.status_code,200 if data["intent"]=="listen" else 422)
            speak.assert_called_once()
