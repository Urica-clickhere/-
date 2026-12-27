"""Local A22 service. Assessment transcripts and product dialogue are separate."""
import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager, suppress
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import time
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from . import tts
from .asr import InvalidAudio, LocalASR, Unavailable, decode_mp3, ffmpeg_path
from .conversation import Conversation
from .dialogue import PrivateTurns, waiting
from .endpoint import Endpoint, FRAME_MS
from .integration_events import SCHEMA, EventPublisher, build_dialogue_event, emit_dialogue_event
from .turn_gru import TurnWindow, TurnPolicy

NO_STORE = {"Cache-Control": "no-store"}
SESSION = re.compile(r"[a-zA-Z0-9_-]{1,64}")
ENDING = re.compile(r"(?:然后|因为|我想说|还有就是|所以我|要是|但是|可是|我想请|我觉得|我还想|就是说|那个|我想要)$")


def needs_more(text):
    stripped = re.sub(r"[，。！？、…,.!?\s]+$", "", text.strip())
    return bool(waiting(stripped) or ENDING.search(stripped))


def model_present(model):
    if not model or "cloud" in model.lower():
        return False
    client = http.client.HTTPConnection("127.0.0.1", 11434, timeout=2)
    try:
        client.request("GET", "/api/tags")
        res = client.getresponse()
        return res.status == 200 and any(
            item.get("name") == model and not item.get("remote_host")
            for item in json.loads(res.read(1048576))["models"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, http.client.HTTPException):
        return False
    finally:
        client.close()


class Sessions:
    """All registry access runs on the event loop. Each conversation has its own vault."""
    def __init__(self, model, limit=32, ttl=900):
        self.model, self.limit, self.ttl = model, limit, ttl
        self.items = OrderedDict()

    def remove(self, key):
        old = self.items.pop(key, None)
        if old:
            chat = old[1]
            chat.clear()
            with chat.vault.lock:
                chat.vault.entries.clear()

    def expire(self):
        now = time.monotonic()
        for key, (last, chat) in list(self.items.items()):
            if now - last >= self.ttl:
                self.remove(key)
            else:
                chat.vault.expire()

    def current(self, key, chat):
        return key is None or (key in self.items and self.items[key][1] is chat)

    def get(self, key):
        if key is None:
            return Conversation(PrivateTurns(limit=8), self.model)
        self.expire()
        item = self.items.pop(key, None)
        if len(self.items) >= self.limit:
            self.remove(next(iter(self.items)))
        chat = item[1] if item else Conversation(PrivateTurns(limit=8), self.model)
        self.items[key] = (time.monotonic(), chat)
        return chat


async def read_limited(request, limit):
    buf = bytearray()
    async for chunk in request.stream():
        if len(buf) + len(chunk) > limit:
            raise HTTPException(413, "input too large")
        buf.extend(chunk)
    return bytes(buf)


async def read_text(request, limit=4096):
    data = await read_limited(request, 32768)
    try:
        item = json.loads(data)
    except (ValueError, RecursionError):
        raise HTTPException(400, "invalid JSON") from None
    text = item.get("text") if isinstance(item, dict) else None
    if not isinstance(text, str) or not text.strip() or len(text) > limit:
        raise HTTPException(422, "invalid text")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise HTTPException(422, "invalid Unicode") from None
    key = item.get("session_id")
    if key is not None and (not isinstance(key, str) or not SESSION.fullmatch(key)):
        raise HTTPException(422, "invalid session_id")
    return text.strip(), key


def create_app(recognizer=None, model=None, *, turn_policy=None):
    turns = TurnPolicy() if turn_policy is None else turn_policy
    asr = recognizer if recognizer is not None else LocalASR()
    sessions = Sessions(os.getenv("A22_MODEL", "") if model is None else model)
    # The TTS fallback can vocalize only replies recently produced here.
    spoken = OrderedDict()
    publisher = EventPublisher()

    def prune():
        sessions.expire()
        while spoken and next(iter(spoken.values())) < time.monotonic():
            spoken.popitem(last=False)

    async def cleanup():
        while True:
            await asyncio.sleep(5)
            prune()

    async def answer(text, key, chat=None):
        if chat is None:
            chat = sessions.get(key)
        if not sessions.current(key, chat):
            return None
        response = await run_in_threadpool(chat.reply, text)
        if not sessions.current(key, chat):
            return None
        if response["intent"] != "wait" and not response["risk"]:
            digest = hashlib.sha256(response["reply"].encode()).digest()
            spoken[digest] = time.monotonic() + 900
            spoken.move_to_end(digest)
            if len(spoken) > 256:
                spoken.popitem(last=False)
        return response

    def complete_turn(text, response, key, turn_id, start_ms=None, end_ms=None):
        response.update(session_id=key, turn_id=turn_id)
        event = build_dialogue_event(text, response, session_id=key, turn_id=turn_id,
                                     start_ms=start_ms, end_ms=end_ms)
        emit_dialogue_event(publisher, event)

    @asynccontextmanager
    async def lifespan(_):
        task = asyncio.create_task(cleanup())
        try:
            async with publisher:
                yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            for key in list(sessions.items):
                sessions.remove(key)
            spoken.clear()

    app = FastAPI(title="A22 语音交互与安全", lifespan=lifespan, version="0.5.0")

    @app.get("/", include_in_schema=False)
    async def home():
        return FileResponse(Path(__file__).with_name("static") / "index.html", headers=NO_STORE)

    @app.get("/health")
    async def health():
        def check_asr():
            try:
                if isinstance(asr, LocalASR):
                    asr.load()
                return True
            except Unavailable:
                return False
        ready, chat_ready, voice_ready = await asyncio.gather(
            run_in_threadpool(check_asr), run_in_threadpool(model_present, sessions.model),
            run_in_threadpool(tts.available))
        return JSONResponse({"app": "a22-voice-v2", "version": app.version,
                             "schema_version": SCHEMA, "ready": ready, **publisher.status(),
                             "asr_ready": ready, "backend": getattr(asr, "backend", "custom"),
                             "mp3_ready": bool(ready and ffmpeg_path()), "model": sessions.model,
                             "dialogue_ready": chat_ready, "tts_ready": voice_ready,
                             "turn_model": turns.stats()}, headers=NO_STORE)

    @app.post("/dialogue")
    async def dialogue(request: Request):
        text, key = await read_text(request)
        response = await answer(text, key)
        if response is None:
            raise HTTPException(409, "session cleared")
        # An anonymous text request remains stateless in the local conversation store.
        complete_turn(text, response, key or uuid4().hex, uuid4().hex)
        return JSONResponse(response, headers=NO_STORE)

    @app.delete("/dialogue/{session_id}")
    async def delete_session(session_id: str):
        sessions.remove(session_id)
        return Response(status_code=204, headers=NO_STORE)

    @app.post("/speak")
    async def speak(request: Request):
        text, _ = await read_text(request, 400)
        if spoken.get(hashlib.sha256(text.encode()).digest(), 0) <= time.monotonic():
            raise HTTPException(422, "expected a recent assistant reply")
        try:
            audio = await run_in_threadpool(tts.synthesize, text)
        except tts.Unavailable:
            raise HTTPException(503, "local voice unavailable") from None
        return Response(audio, media_type="audio/wav", headers=NO_STORE)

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
        key = ws.query_params.get("session_id")
        temporary = key is None
        if temporary:
            key = uuid4().hex
        elif not SESSION.fullmatch(key):
            await ws.close(1008, "invalid session_id")
            return
        detector = Endpoint(slow=ws.query_params.get("slow") == "1")
        history = TurnWindow()
        events = ws.query_params.get("events") == "1"
        partial = None
        active_chat = None
        audio_ms = 0

        async def preview(audio):
            try:
                fragment = await run_in_threadpool(asr.transcribe, audio)
                return needs_more(fragment)
            except (InvalidAudio, Unavailable):
                return False

        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
                if message.get("bytes") is not None:
                    before = detector.pending
                    if partial is not None and partial.done():
                        if before and partial.result():
                            detector.defer()
                        partial = None
                    try:
                        pcm = detector.feed(message["bytes"])
                        audio_ms += FRAME_MS
                    except ValueError as exc:
                        await ws.close(1008, str(exc))
                        return
                    if turns.model is not None:
                        sample = history.push(message["bytes"], detector.pause)
                        if sample is not None and await run_in_threadpool(turns.predict, sample):
                            detector.protect_gap()
                        sample = None
                    if detector.audio and active_chat is None:
                        active_chat = sessions.get(key)
                    if events and detector.pending and not before:
                        await ws.send_json({"event": "pending", "session_id": key, "turn_id": None})
                        if len(detector.audio) <= 12 * 32000:
                            partial = asyncio.create_task(preview(bytes(detector.audio)))
                    if events and before and not detector.pending and not pcm:
                        if partial is not None:
                            partial.cancel()
                            partial = None
                        await ws.send_json({"event": "resumed", "session_id": key, "turn_id": None})
                elif message.get("text") == "finish":
                    history.clear()
                    pcm = detector.take()
                    if not pcm:
                        await ws.send_json({"event": "no_speech", "session_id": key, "turn_id": None})
                else:
                    await ws.close(1003, "send PCM frames or finish")
                    return
                if pcm:
                    history.clear()
                    chat, active_chat = active_chat, None
                    if partial is not None:
                        partial.cancel()
                        partial = None
                    ids = {"session_id": key, "turn_id": uuid4().hex}
                    await ws.send_json({"event": "endpoint", **ids})
                    if chat is None or not sessions.current(key, chat):
                        await ws.send_json({"event": "no_speech", **ids})
                        continue
                    try:
                        transcript = await run_in_threadpool(asr.transcribe, pcm)
                    except Exception:
                        await ws.send_json({"event": "error", **ids, "code": "asr_unavailable",
                                            "message": "ASR unavailable"})
                        await ws.close(1011, "ASR unavailable")
                        return
                    try:
                        result = None
                        if transcript.strip():
                            result = await answer(transcript, key, chat)
                        if result is not None:
                            # 16 kHz mono PCM16 = 32 bytes per ms. Count input frames,
                            # not wall time spent waiting for ASR or local generation.
                            complete_turn(transcript, result, key, ids["turn_id"],
                                          audio_ms - len(pcm) // 32, audio_ms)
                    except Exception:
                        await ws.send_json({"event": "error", **ids, "code": "dialogue_unavailable",
                                            "message": "Dialogue unavailable"})
                        await ws.close(1011, "Dialogue unavailable")
                        return
                    finally:
                        del pcm, transcript
                    if result is not None:
                        await ws.send_json({"event": "reply", **result})
                    else:
                        await ws.send_json({"event": "no_speech", **ids})
        except WebSocketDisconnect:
            pass
        finally:
            if partial is not None:
                partial.cancel()
            if temporary:
                sessions.remove(key)
    return app


app = create_app()
