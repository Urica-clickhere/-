import json
import shutil
import struct
import subprocess
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from voice_security.api import create_app
from voice_security.asr import Unavailable
from voice_security.dialogue import PrivateTurns, respond
from voice_security.endpoint import Endpoint

VOICE = struct.pack("<h", 1600) * 320
QUIET = bytes(640)


class StubASR:
    def transcribe(self, pcm):
        assert pcm and len(pcm) % 2 == 0
        return "驗證碼是１２３４５６"


@patch.dict("os.environ", {"A22_M1_DIALOGUE_URL": "", "A22_M3_DIALOGUE_URL": ""})
class VoiceTests(unittest.TestCase):
    def test_pause_extension(self):
        detector = Endpoint()
        for frame in [VOICE]*8 + [QUIET]*55 + [VOICE]*8 + [QUIET]*84:
            self.assertIsNone(detector.feed(frame))
        self.assertIsInstance(detector.feed(QUIET), bytes)
        self.assertIsNone(detector.feed(QUIET))

    def test_silence_and_click(self):
        detector = Endpoint()
        for frame in [QUIET]*100 + [VOICE] + [QUIET]*100:
            self.assertIsNone(detector.feed(frame))
        self.assertFalse(detector.take())

    def test_privacy_vault(self):
        vault = PrivateTurns(limit=1)
        first = respond("请帮我转账", vault)
        value = "一，二，三，四，五，六"
        result = respond(value, vault)
        self.assertNotIn(first["private_ref"], vault.entries)
        token = vault.entries[result["private_ref"]][1]
        self.assertNotIn(value.encode(), token)
        self.assertEqual(vault.cipher.decrypt(token).decode(), value)
        self.assertNotIn(value, str(result))
        expired = PrivateTurns(ttl=0)
        respond("密码", expired)
        expired.expire()
        self.assertFalse(expired.entries)

    def test_dialogue_and_invalid_input(self):
        with TestClient(create_app()) as client:
            self.assertEqual(client.post("/dialogue", json={"text": "我想女儿了"}).json()["intent"], "family")
            secret = "不应回显的测试内容"
            for payload in ({"text": [secret]}, {"text": " "}, {"text": secret*1024}):
                result = client.post("/dialogue", json=payload)
                self.assertGreaterEqual(result.status_code, 400)
                self.assertNotIn(secret, result.text)
            self.assertEqual(client.post("/asr", content=b"not mp3").status_code, 400)

    def test_microphone_events(self):
        with TestClient(create_app(StubASR())) as client:
            with client.websocket_connect("/ws/voice") as ws:
                ws.send_text("finish")
                self.assertEqual(ws.receive_json()["event"], "no_speech")
                for frame in [VOICE]*5 + [QUIET]*65:
                    ws.send_bytes(frame)
                endpoint = ws.receive_json()
                self.assertEqual(endpoint["event"], "endpoint")
                self.assertTrue(endpoint["turn_id"])
                self.assertTrue(endpoint["session_id"])
                reply = ws.receive_json()
                self.assertEqual(reply["turn_id"], endpoint["turn_id"])
                self.assertEqual(reply["session_id"], endpoint["session_id"])
                self.assertEqual(reply["intent"], "privacy")
                self.assertNotIn("１２３４５６", json.dumps(reply, ensure_ascii=False))
                ws.send_bytes(b"x")
                self.assertEqual(ws.receive()["code"], 1008)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_mp3_contract_and_unavailable(self):
        mp3 = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-f", "lavfi",
                                      "-i", "sine=frequency=280:duration=0.2", "-f", "mp3", "-"])
        with TestClient(create_app(StubASR())) as client:
            response = client.post("/asr", content=mp3, headers={"Content-Type":"audio/mpeg"})
            self.assertEqual(response.json(), {"result": "驗證碼是１２３４５６"})
        class Missing:
            def transcribe(self, pcm):
                raise Unavailable("missing local model")
        with TestClient(create_app(Missing())) as client:
            self.assertEqual(client.post("/asr", content=mp3).status_code, 503)


if __name__ == "__main__":
    unittest.main()
