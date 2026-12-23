"""Windows loopback integration smoke test. Synthetic inputs, transient stores, no camera."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / n) for n in (".", "member1", "member3", "member5")]
os.environ["no_proxy"] = os.environ["NO_PROXY"] = "127.0.0.1,localhost"
import httpx
import numpy as np
import uvicorn
from websockets.sync.client import connect
from voice_security import tts
from voice_security.api import create_app as voice_app, model_present
from voice_security.asr import LocalASR, ffmpeg_path
from voice_security.turn_gru import TurnPolicy
from capture_service.app import create_app as capture_app
from capture_service.config import Settings as Capture
from 意愿判断 import kaikou
from 状态输出 import zhuangtai


@contextmanager
def serve(app, sock):
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", log_level="error",
                                           access_log=False, timeout_graceful_shutdown=3))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic()+15
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("loopback startup failed")
            time.sleep(.05)
        yield
    finally:
        server.should_exit = True
        thread.join(5)


def bind(sock):
    sock.bind(("127.0.0.1", 0))
    return "127.0.0.1:%d" % sock.getsockname()[1]


def test_audio(target, turns):
    wav = tts.synthesize("今天我有点想女儿了。")
    raw = subprocess.check_output([ffmpeg_path(), "-loglevel", "error", "-i", "pipe:0",
                                   "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"], input=wav)
    raw = bytes(32000*3) + raw + bytes(32000*4)
    with connect(f"ws://{target}/ws/capture?playback=client&slow=1&session_id=demo",
                 proxy=None, close_timeout=2) as ws:
        events = []
        for i in range(0, len(raw)-639, 640):
            ws.send(raw[i:i+640])
            try:
                event = json.loads(ws.recv(timeout=.012))["event"]
            except TimeoutError:
                continue
            if event != "quality":
                events.append(event)
            if event == "endpoint":
                break
        assert "pending" in events and events[-1] == "endpoint", events
        reply = json.loads(ws.recv(timeout=60))
        assert reply["event"] == "reply" and reply["intent"] == "family" and not reply["risk"]
        assert turns.calls and turns.mode == "gru"
        print("capture -> voice", turns.stats(), reply["intent"], reply["source"])
        # Browser playback is tested separately. Here the harness acknowledges directly.
        ws.send("resume")
        assert json.loads(ws.recv(timeout=5))["event"] == "capture_resumed"
        return reply


def test_routes(v, i, c, reply):
    # A synthetic willingness signal tests the member1 schema, not the camera or TCN.
    levels, _ = kaikou(np.array([.5, .78, .9]))
    assert len(set(levels)) == 3
    state = zhuangtai(0, np.zeros(25), .9, .9, str(levels[2]), clip="demo")
    assert state["decision"] == "可主动搭话"
    with httpx.Client(trust_env=False, timeout=24) as http:
        v, i, c = ("http://" + h for h in (v, i, c))
        assert http.get(c+"/live").is_success and http.get(c+"/avatar/receiver.js").is_success
        assert http.get(v+"/health").json()["turn_model"]["calls"] > 0
        # Only this test passes synthetic cues. Do not forward user transcripts or private_ref.
        for text, expected in (("等一下让我想想", "wait"), ("有人问我要验证码", "privacy")):
            safe = http.post(v+"/dialogue", json={"text": text}).raise_for_status().json()
            assert safe["intent"] == expected
            assert http.post(c+"/speak", json={"text": safe["reply"]}).status_code == 422
            payload = dict(elder_id="demo", intent=expected, risk=safe["risk"], source=safe["source"],
                           perception=state)
            data = http.post(i+"/api/intervene", json=payload).raise_for_status().json()
            assert data["notice"] is None and not data["decision"]["proactive_speak"]
            assert not data["drive"]["speakable"] and data["drive"]["risk"] == safe["risk"]
        # Deliberately high synthetic cues exercise the actual local notice and callback APIs.
        payload = dict(elder_id="demo", intent=reply["intent"], reply_text=reply["reply"], use_tts=True,
                       send_notice=True, risk=reply["risk"], source=reply["source"], perception=state,
                       text="我一个人在家，想孩子，想女儿，没人说话。",
                       voice=dict(pause_ratio=.5, speech_rate_wpm=95, energy=.1),
                       vision=dict(face_mood="sad", posture="head_down"))
        low = zhuangtai(0, np.zeros(25), .9, .5, str(levels[0]), clip="demo")
        suppressed = http.post(i+"/api/intervene", json={**payload, "perception": low, "use_tts": False})
        muted = suppressed.raise_for_status().json()
        assert not muted["decision"]["proactive_speak"] and muted["notice"] is None
        data = http.post(i+"/api/intervene", json=payload).raise_for_status().json()
        assert data["assessment"]["willingness_level"] == state["decision"]
        drive = data["drive"]
        assert drive["speakable"] and drive["live2d_expression"] == "Sad.exp3.json"
        assert max(drive["mouth_open_envelope"]) > 0
        assert drive.get("audio_wav_base64") and drive["duration_ms"] > 0 and drive["visemes"]
        assert data["notice"]["delivered"]
        notices = http.get(c+"/family-notices").json()["notices"]
        assert len(notices) == 1
        notice_id = notices[0]["notice_id"]
        result = http.post(c+"/family-notices/"+notice_id+"/feedback", json={"action": "helpful"})
        assert result.raise_for_status().json()["feedback"]["callback"]["status"] == "sent"
        stats = http.get(i+"/api/evaluation/stats").json()
        assert stats["loop_closed"] and stats["feedback"]["total"] == 1
        assert http.get(i+"/api/feedback").json()["feedback"][0]["notice_id"] == notice_id
        print("state schema, suppression, drive, notice, feedback OK", drive["duration_ms"], stats)


def main(directory):
    os.environ["A22_MEMBER3_DATA_DIR"] = str(directory/"m3")
    from intervention_service.app import create_app as intervene_app
    from intervention_service.config import Settings as Intervention
    turns = TurnPolicy()
    asr = LocalASR()
    asr.load()
    model = "gemma3:4b" if "--gemma" in sys.argv and model_present("gemma3:4b") else ""
    with socket.socket() as a, socket.socket() as b, socket.socket() as d:
        v, i, c = map(bind, (a, b, d))
        intervention = Intervention(data_dir=directory/"m3", voice_url=f"http://{v}",
                                    notice_url=f"http://{c}/family-notices", http_timeout=20)
        capture = Capture(data_dir=directory/"m5", voice_ws_url=f"ws://{v}/ws/voice",
                          callback_url=f"http://{i}/api/family-feedback")
        with (serve(voice_app(asr, model=model, turn_policy=turns), a),
              serve(intervene_app(intervention), b), serve(capture_app(capture), d)):
            test_routes(v, i, c, test_audio(c, turns))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
