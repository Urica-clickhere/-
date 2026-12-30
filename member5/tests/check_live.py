"""可选浏览器回归。进入 member5 目录执行 python -m tests.check_live。

使用 Chrome 的模拟麦克风、本地 WebSocket 桩和 3 秒静音 WAV。
真实运行采集服务、前端接收器、播放器与同源朗读代理，无需语音权重。
"""
import io
import os
import socket
import tempfile
import threading
import time
import wave
from contextlib import contextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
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


def run():
    voice = FastAPI()
    requested = []
    turns = iter(["normal", "stop", "wait", "privacy", "risk", "unavailable", "error", "reset"])
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(32000 * 3))

    @voice.websocket("/ws/voice")
    async def dialogue(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                # 使用明确的 finish 确定轮次，避免依赖模拟麦克风的信号。
                while True:
                    message = await ws.receive()
                    if message["type"] == "websocket.disconnect":
                        return
                    if message.get("text") == "finish":
                        break
                name = next(turns)
                await ws.send_json({"event": "endpoint"})
                await ws.send_json({"event": "reply", "reply": name, "intent": name,
                                    "risk": ["credential"] if name == "risk" else []})
        except WebSocketDisconnect:
            pass

    @voice.post("/speak")
    async def speak(item: dict):
        requested.append(item["text"])
        if item["text"] == "unavailable":
            return Response(status_code=503)
        data = b"bad audio" if item["text"] == "error" else audio.getvalue()
        return Response(data, media_type="audio/wav")

    with tempfile.TemporaryDirectory() as temp, serve(voice) as upstream, sync_playwright() as p:
        settings = Settings(
            voice_ws_url=f"ws://{upstream}/ws/voice",
            data_dir=Path(temp),
            perception_url="",
            perception_ws_url="",
            callback_url="",
        )
        with serve(create_app(settings)) as host:
            browser = p.chromium.launch(
                channel=os.getenv("A22_PLAYWRIGHT_CHANNEL", "chrome"),
                args=[
                    "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                ],
            )
            try:
                page = browser.new_page()
                page.set_default_timeout(12000)
                errors, sockets, sent = [], [], []

                def monitor(ws):
                    sockets.append(ws.url)
                    ws.on("framesent", lambda x: sent.append(x if isinstance(x, str) else "pcm"))

                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.on("websocket", monitor)
                page.goto(f"http://{host}/live")
                # /live 现在进入页面即自动申请音视频；若浏览器拦截自动播放，
                # 先模拟页面点击解锁 AudioContext，再等待；最后才回退到手动按钮。
                try:
                    page.wait_for_function(
                        "Number(document.querySelector('#audioFrames').textContent) > 0",
                        timeout=6000,
                    )
                except Exception:
                    page.mouse.click(20, 20)
                    try:
                        page.wait_for_function(
                            "Number(document.querySelector('#audioFrames').textContent) > 0",
                            timeout=6000,
                        )
                    except Exception:
                        page.click("#voiceStart")
                        page.wait_for_function(
                            "Number(document.querySelector('#audioFrames').textContent) > 0",
                            timeout=12000,
                        )
                for i, name in enumerate(("normal", "stop", "wait", "privacy", "risk",
                                          "unavailable", "error", "reset")):
                    page.click("#voiceFinish")
                    page.wait_for_function("s => document.querySelector('#reply-text').textContent === s", arg=name)
                    if name in ("normal", "stop", "reset"):
                        page.wait_for_function("document.querySelector('#audio').currentTime > 0")
                        if name == "normal":
                            size = len(sent)
                            page.wait_for_timeout(2150)
                            assert len(sent) == size, "播放超过 2 秒时提前恢复收音"
                        elif name == "stop":
                            page.click("#stop")
                        else:
                            page.click("#newSession")
                            page.wait_for_timeout(250)
                            assert sent.count("resume") == i
                            break
                    page.wait_for_function("document.querySelector('#voiceStatus').textContent.includes('采集已恢复')")
                    page.wait_for_timeout(150)
                    assert sent.count("resume") == i + 1 and sent[-1] == "pcm", (name, sent[-5:])
                    assert not page.eval_on_selector("#audio", "a => a.src")
                assert len(sockets) == 1 and "playback=client" in sockets[0], sockets
                assert requested == ["normal", "stop", "unavailable", "error", "reset"], requested
                assert not errors, errors
                print("通过 8 个场景，单一采集连接，旧会话未误恢复")
            finally:
                browser.close()


if __name__ == "__main__":
    run()
