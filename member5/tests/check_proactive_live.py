"""可选浏览器回归：/live 自动启动音视频 + POST /api/proactive -> 成员四播放。

进入 member5 目录执行：
    python -m tests.check_proactive_live
可用环境变量 A22_PLAYWRIGHT_CHANNEL 指定 chrome 或 msedge（默认 chrome）。
"""
from __future__ import annotations

import base64
import io
import math
import os
import socket
import struct
import tempfile
import threading
import time
import wave
from contextlib import contextmanager
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from playwright.sync_api import sync_playwright

from capture_service.app import create_app
from capture_service.config import Settings


@contextmanager
def serve(app):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", timeout_graceful_shutdown=2))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("服务启动失败")
                time.sleep(0.02)
            yield f"127.0.0.1:{sock.getsockname()[1]}"
        finally:
            server.should_exit = True
            thread.join(5)


def make_wav_base64() -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        samples = [int(8000 * math.sin(2 * math.pi * 220 * i / 16000)) for i in range(16000)]
        wav.writeframes(b"".join(struct.pack("<h", sample) for sample in samples))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run() -> None:
    voice = FastAPI()

    @voice.websocket("/ws/voice")
    async def dialogue(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
        except WebSocketDisconnect:
            pass

    with tempfile.TemporaryDirectory() as temp, serve(voice) as upstream, serve(
        create_app(
            Settings(
                voice_ws_url=f"ws://{upstream}/ws/voice",
                data_dir=Path(temp),
                perception_url="",
                perception_ws_url="",
                callback_url="",
            )
        )
    ) as host, sync_playwright() as p:
        browser = p.chromium.launch(
            channel=os.getenv("A22_PLAYWRIGHT_CHANNEL", "chrome"),
            headless=True,
            args=[
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
            ],
        )
        errors: list[str] = []
        try:
            page = browser.new_page()
            page.set_default_timeout(15000)
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(f"http://{host}/live")
            page.wait_for_function(
                "Number(document.querySelector('#audioFrames').textContent) > 0"
            )
            page.wait_for_function(
                "() => { const t = document.querySelector('#videoCount').textContent || '0 / 0'; "
                "return Number(t.split('/')[0].trim()) > 0; }"
            )
            assert page.eval_on_selector("#voiceStart", "b => b.disabled"), "语音未自动启动"
            assert page.eval_on_selector("#cameraStart", "b => b.disabled"), "摄像头未自动启动"
            session_id = page.inner_text("#sessionId")

            page.evaluate(
                """() => {
                  window.__proactive = [];
                  const receiver = window.A22Receiver;
                  const original = receiver.presentReply.bind(receiver);
                  receiver.presentReply = (data, signal) => {
                    window.__proactive.push(data);
                    return original(data, signal);
                  };
                }"""
            )
            reply = "我在这儿呢。今天有没有哪会儿，特别想找人说说话？"
            payload = {
                "event": "proactive",
                "session_id": session_id,
                "turn_id": "turn-proactive",
                "reply": reply,
                "intent": "listen",
                "risk": [],
                "source": "member3",
                "drive": {
                    "live2d_expression": "Sad.exp3.json",
                    "speakable": True,
                    "duration_ms": 1000,
                    "mouth_open_envelope": [0.0, 0.5, 1.0, 0.5, 0.0],
                },
                "audio_wav_base64": make_wav_base64(),
            }
            response = httpx.post(
                f"http://{host}/api/proactive", json=payload, timeout=10, trust_env=False
            )
            assert response.status_code == 200, response.text
            page.wait_for_function(
                "s => document.querySelector('#reply-text').textContent === s", arg=reply
            )
            page.wait_for_function("window.__proactive.length > 0")
            forwarded = page.evaluate("window.__proactive[0]")
            assert forwarded["event"] == "proactive"
            assert forwarded["drive"]["live2d_expression"] == "Sad.exp3.json"
            page.wait_for_function("document.querySelector('#audio').currentTime > 0")

            normal = browser.new_page()
            normal.set_default_timeout(10000)
            normal.goto(f"http://{host}/capture")
            normal.wait_for_timeout(800)
            assert not normal.eval_on_selector("#voiceStart", "b => b.disabled")
            assert not normal.eval_on_selector("#cameraStart", "b => b.disabled")
            assert normal.inner_text("#audioFrames") == "0"
            normal.close()
            assert not errors, errors
            print("通过：/live 自动启动音视频，proactive 送达成员四并播放，/capture 保持手动")
        finally:
            browser.close()


if __name__ == "__main__":
    run()
