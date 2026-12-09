import asyncio
import json
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .asr import InvalidAudio, LocalASR, Unavailable, decode_mp3
from .dialogue import PrivateTurns, respond
from .endpoint import Endpoint


async def read_limited(request, limit):
    buf = bytearray()
    async for chunk in request.stream():
        if len(buf) + len(chunk) > limit:
            raise HTTPException(413, "input too large")
        buf.extend(chunk)
    return bytes(buf)


def create_app(recognizer=None):
    asr = recognizer if recognizer is not None else LocalASR()
    vault = PrivateTurns()

    async def cleanup():
        while True:
            await asyncio.sleep(5)
            vault.expire()

    @asynccontextmanager
    async def lifespan(_):
        task = asyncio.create_task(cleanup())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="A22 语音交互与安全", lifespan=lifespan)

    @app.post("/dialogue")
    async def dialogue(request: Request):
        data = await read_limited(request, 32_768)
        try:
            item = json.loads(data)
        except (ValueError, RecursionError):
            raise HTTPException(400, "invalid JSON") from None
        text = item.get("text") if isinstance(item, dict) else None
        if not isinstance(text, str) or not text.strip() or len(text) > 4096:
            raise HTTPException(422, "expected 1 to 4096 characters")
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise HTTPException(422, "invalid Unicode") from None
        return JSONResponse(respond(text.strip(), vault), headers={"Cache-Control": "no-store"})

    @app.post("/asr")
    async def transcription(request: Request):
        data = await read_limited(request, 8 * 1024 * 1024)
        try:
            pcm = await run_in_threadpool(decode_mp3, data)
            result = await run_in_threadpool(asr.transcribe, pcm)
        except InvalidAudio as exc:
            raise HTTPException(400, str(exc)) from None
        except Unavailable as exc:
            raise HTTPException(503, str(exc)) from None
        return JSONResponse({"result": result}, headers={"Cache-Control": "no-store"})

    @app.websocket("/ws/voice")
    async def voice(ws: WebSocket):
        await ws.accept()
        detector = Endpoint()
        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
                if message.get("bytes") is not None:
                    try:
                        pcm = detector.feed(message["bytes"])
                    except ValueError as exc:
                        await ws.close(1008, str(exc))
                        return
                elif message.get("text") == "finish":
                    pcm = detector.take()
                    if not pcm:
                        await ws.send_json({"event": "no_speech"})
                else:
                    await ws.close(1003, "send PCM frames or finish")
                    return
                if pcm:
                    await ws.send_json({"event": "endpoint"})
                    try:
                        transcript = await run_in_threadpool(asr.transcribe, pcm)
                    except Unavailable:
                        await ws.send_json({"event": "error", "code": "asr_unavailable"})
                        await ws.close(1011, "ASR unavailable")
                        return
                    if transcript.strip():
                        await ws.send_json({"event": "reply", **respond(transcript, vault)})
                    else:
                        await ws.send_json({"event": "no_speech"})
        except WebSocketDisconnect:
            pass
    return app


app = create_app()
