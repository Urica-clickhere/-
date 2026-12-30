"""成员五 FastAPI 服务：采集中继、视频帧质量与转发、家属告知与反馈闭环。"""
from __future__ import annotations

import asyncio
import base64
import binascii
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from . import APP_ID, SCHEMA_VERSION, __version__
from .config import Settings
from .forward import Forwarder
from .perception import PerceptionFanout
from .proactive import ProactiveBroker
from .quality import FrameError, video_frame_quality
from .relay import SESSION_RE, run_capture_relay
from .store import Conflict, StateStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
AVATAR_DIR = Path(__file__).resolve().parents[2] / "task4-digital-human"
NO_STORE = {"Cache-Control": "no-store"}
NOTICE_BODY_LIMIT = 16 * 1024
FEEDBACK_BODY_LIMIT = 4 * 1024
PROACTIVE_BODY_LIMIT = 8 * 1024 * 1024


class NoticeIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    notice_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$")
    elder_id: str = Field(min_length=1, max_length=64)
    kind: str = Field(min_length=1, max_length=32)
    level: Literal["low", "medium", "high"] = "medium"
    title: str = Field(min_length=1, max_length=80)
    message: str = Field(min_length=1, max_length=500)
    suggested_action: str | None = Field(default=None, max_length=200)
    created_at: datetime | None = None
    expires_at: datetime | None = None
    source: str | None = Field(default=None, max_length=64)


class FeedbackIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    action: Literal["helpful", "not_helpful"]
    note: str | None = Field(default=None, max_length=200)

    @field_validator("note")
    @classmethod
    def _empty_to_none(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            return None
        return value


class SpeakIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=400)


class FrameIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    seq: int = Field(ge=0)
    captured_at: datetime
    width: int = Field(ge=1, le=4096)
    height: int = Field(ge=1, le=4096)
    mime: Literal["image/jpeg", "image/png", "image/webp"]
    image_base64: str = Field(min_length=1)
    client_fps: float | None = Field(default=None, ge=0, le=240)
    face_present: bool | None = None

    @field_validator("captured_at")
    @classmethod
    def _captured_tz(cls, value: datetime) -> datetime:
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


class ProactiveIn(BaseModel):
    """成员三/二主动陪护转发：保留 drive、audio_wav_base64 等扩展字段。"""

    model_config = ConfigDict(extra="allow", str_strip_whitespace=True)

    event: Literal["proactive"] = "proactive"
    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    turn_id: str | None = Field(default=None, max_length=80)
    reply: str = Field(min_length=1, max_length=2000)
    intent: str | None = Field(default=None, max_length=64)
    risk: list[str] | None = None
    source: str | None = Field(default=None, max_length=64)
    drive: dict[str, Any] | None = None
    audio_wav_base64: str | None = None


def _utc_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _expired(value: str | None) -> bool:
    if not value:
        return False
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return False
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment <= datetime.now(timezone.utc)


def _notice_view(notice: dict[str, Any]) -> dict[str, Any]:
    view = dict(notice)
    view["expired"] = _expired(notice.get("expires_at"))
    return view


async def _read_limited(request: Request, limit: int) -> bytes:
    buf = bytearray()
    async for chunk in request.stream():
        if len(buf) + len(chunk) > limit:
            raise HTTPException(413, "input too large")
        buf.extend(chunk)
    return bytes(buf)


def _parse_model(model_cls: type[BaseModel], data: bytes) -> Any:
    try:
        return model_cls.model_validate_json(data)
    except ValidationError as exc:
        details = [
            {
                "loc": [str(part) for part in item.get("loc", ())],
                "msg": item.get("msg", ""),
                "type": item.get("type", ""),
            }
            for item in exc.errors()
        ]
        raise HTTPException(422, details) from None


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings.from_env()
    store = StateStore(settings.data_dir)
    # 本地转发/回调直连 127.0.0.1，不读取环境变量中的 HTTP(S)_PROXY。
    client = httpx.AsyncClient(trust_env=False, follow_redirects=False)
    forwarder = Forwarder(
        client,
        perception_url=settings.perception_url,
        callback_url=settings.callback_url,
        perception_timeout=settings.perception_timeout,
        callback_timeout=settings.callback_timeout,
    )
    inflight: set[str] = set()
    active_perception: set[PerceptionFanout] = set()
    proactive_broker = ProactiveBroker()

    async def deliver_callback(feedback_id: str) -> dict[str, Any] | None:
        if feedback_id in inflight:
            return await store.get_feedback(feedback_id)
        inflight.add(feedback_id)
        try:
            feedback = await store.begin_callback_attempt(
                feedback_id, settings.callback_max_attempts
            )
            if feedback is None:
                return await store.get_feedback(feedback_id)
            payload = {
                "event": "family_feedback",
                "source": "member5",
                "notice_id": feedback["notice_id"],
                "feedback_id": feedback["feedback_id"],
                "elder_id": feedback.get("elder_id"),
                "action": feedback["action"],
                "note": feedback.get("note"),
                "created_at": feedback["created_at"],
            }
            ok, error = await forwarder.send_callback(payload)
            return await store.finish_callback_attempt(
                feedback_id,
                ok=ok,
                error=error,
                max_attempts=settings.callback_max_attempts,
            )
        finally:
            inflight.discard(feedback_id)

    async def retry_pending_callbacks() -> None:
        if not forwarder.callback_configured:
            return
        ids = await store.pending_callback_ids(settings.callback_max_attempts)
        for feedback_id in ids:
            if feedback_id in inflight:
                continue
            await deliver_callback(feedback_id)

    async def callback_retry_loop() -> None:
        while True:
            await asyncio.sleep(settings.callback_retry_seconds)
            try:
                await retry_pending_callbacks()
            except asyncio.CancelledError:
                raise
            except Exception:
                pass

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        task = asyncio.create_task(callback_retry_loop())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            await client.aclose()

    app = FastAPI(title="A22 成员五：多模态采集与服务触达", lifespan=lifespan, version=__version__)

    @app.get("/", include_in_schema=False)
    @app.get("/live", include_in_schema=False)
    @app.get("/capture", include_in_schema=False)
    async def capture_page():
        return FileResponse(STATIC_DIR / "capture.html", headers=NO_STORE)

    @app.post("/speak")
    async def speak(request: Request):
        # 只向配置好的语音服务请求朗读，回复原文白名单仍由成员二校验。
        item = _parse_model(SpeakIn, await _read_limited(request, 4096))
        voice = urlsplit(settings.voice_ws_url)
        scheme = {"ws": "http", "wss": "https"}.get(voice.scheme)
        if not scheme or not voice.netloc:
            raise HTTPException(503, "voice not configured")
        path = voice.path.removesuffix("/ws/voice").rstrip("/") + "/speak"
        url = urlunsplit((scheme, voice.netloc, path, "", ""))
        try:
            result = await client.post(url, json={"text": item.text}, timeout=18.0)
        except httpx.HTTPError:
            raise HTTPException(502, "speech unavailable") from None
        if result.status_code in (422, 503):
            raise HTTPException(result.status_code, "speech unavailable")
        mime = result.headers.get("content-type", "").partition(";")[0].strip().lower()
        if result.status_code != 200 or mime != "audio/wav" or not result.content:
            raise HTTPException(502, "invalid speech response")
        return Response(result.content, media_type="audio/wav", headers=NO_STORE)

    @app.get("/family", include_in_schema=False)
    async def family_page():
        return FileResponse(STATIC_DIR / "family.html", headers=NO_STORE)

    @app.get("/api/config")
    async def config():
        return JSONResponse(
            {
                "app": APP_ID,
                "version": __version__,
                "schema_version": SCHEMA_VERSION,
                "voice_relay_enabled": bool(settings.voice_ws_url),
                "perception_configured": forwarder.perception_configured,
                "perception_ws_configured": bool(settings.perception_ws_url),
                "callback_configured": forwarder.callback_configured,
                "frame_interval_ms": settings.frame_interval_ms,
                "resume_delay_ms": settings.resume_delay_ms,
                "max_frame_bytes": settings.frame_max_bytes,
                "thresholds": asdict(settings.thresholds),
            },
            headers=NO_STORE,
        )

    @app.post("/api/proactive")
    async def create_proactive(request: Request):
        """接收成员三经成员二转发的主动陪护，并按 session 推送到 /live。"""
        data = await _read_limited(request, PROACTIVE_BODY_LIMIT)
        item = _parse_model(ProactiveIn, data)
        payload = item.model_dump()
        payload["event"] = "proactive"
        payload["session_id"] = item.session_id
        drive = payload.get("drive") if isinstance(payload.get("drive"), dict) else {}
        if payload.get("intent") is None:
            payload["intent"] = drive.get("intent") or "listen"
        if payload.get("risk") is None:
            risk = drive.get("risk")
            payload["risk"] = risk if isinstance(risk, list) else []
        if payload.get("source") is None:
            payload["source"] = "member3"
        result = proactive_broker.publish(item.session_id, payload)
        status = 200 if result["delivered"] else 202
        return JSONResponse(
            {"ok": True, **result, "session_id": item.session_id},
            status_code=status,
            headers=NO_STORE,
        )

    @app.get("/health")
    async def health():
        stats = await store.stats()
        perception_ws_configured = bool(settings.perception_ws_url)
        perception_ws_connected = any(item.connected for item in active_perception)
        return JSONResponse(
            {
                "app": APP_ID,
                "version": __version__,
                "schema_version": SCHEMA_VERSION,
                "ready": True,
                "voice_relay_enabled": bool(settings.voice_ws_url),
                "perception_configured": forwarder.perception_configured,
                "perception_ws_configured": perception_ws_configured,
                "perception_ws_connected": perception_ws_connected,
                "callback_configured": forwarder.callback_configured,
                "notices": stats["notices"]["total"],
                "feedback": stats["feedback"]["total"],
                "pending_callbacks": stats["callbacks"]["pending"],
                "failed_callbacks": stats["callbacks"]["failed"],
                "proactive_pending": proactive_broker.pending_count(),
                "dependencies": {
                    "member1": {
                        "configured": bool(forwarder.perception_configured) or perception_ws_configured,
                        "video_configured": forwarder.perception_configured,
                        "perception_ws_configured": perception_ws_configured,
                        "perception_ws_connected": perception_ws_connected,
                    },
                    "member2": {"configured": bool(settings.voice_ws_url)},
                    "member3": {"configured": forwarder.callback_configured},
                },
            },
            headers=NO_STORE,
        )

    @app.post("/family-notices")
    async def create_notice(request: Request):
        data = await _read_limited(request, NOTICE_BODY_LIMIT)
        item = _parse_model(NoticeIn, data)
        payload = {
            "notice_id": item.notice_id,
            "elder_id": item.elder_id,
            "kind": item.kind,
            "level": item.level,
            "title": item.title,
            "message": item.message,
            "suggested_action": item.suggested_action,
            "created_at": _utc_iso(item.created_at),
            "expires_at": _utc_iso(item.expires_at),
            "source": item.source,
        }
        try:
            notice, created = await store.create_notice(payload)
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from None
        return JSONResponse(
            _notice_view(notice),
            status_code=201 if created else 200,
            headers=NO_STORE,
        )

    @app.get("/family-notices")
    async def list_notices(elder_id: str | None = None, status: str | None = None):
        if status is not None and status not in ("unread", "read"):
            raise HTTPException(422, "invalid status")
        notices = await store.list_notices(elder_id=elder_id, status=status)
        all_feedback = await store.list_feedback()
        by_notice: dict[str, list[dict[str, Any]]] = {}
        for feedback in all_feedback:
            by_notice.setdefault(feedback["notice_id"], []).append(feedback)
        items = []
        for notice in notices:
            view = _notice_view(notice)
            view["feedback"] = by_notice.get(notice["notice_id"], [])
            items.append(view)
        return JSONResponse({"notices": items, "count": len(items)}, headers=NO_STORE)

    @app.get("/family-notices/{notice_id}")
    async def get_notice(notice_id: str):
        notice = await store.get_notice(notice_id)
        if notice is None:
            raise HTTPException(404, "notice not found")
        return JSONResponse(
            {"notice": _notice_view(notice), "feedback": await store.list_feedback(notice_id)},
            headers=NO_STORE,
        )

    @app.post("/family-notices/{notice_id}/read")
    async def mark_read(notice_id: str):
        notice = await store.mark_read(notice_id)
        if notice is None:
            raise HTTPException(404, "notice not found")
        return JSONResponse(_notice_view(notice), headers=NO_STORE)

    @app.post("/family-notices/{notice_id}/feedback")
    async def add_feedback(notice_id: str, request: Request):
        data = await _read_limited(request, FEEDBACK_BODY_LIMIT)
        item = _parse_model(FeedbackIn, data)
        result = await store.add_feedback(
            notice_id,
            item.action,
            item.note,
            callback_enabled=forwarder.callback_configured,
        )
        if result is None:
            raise HTTPException(404, "notice not found")
        feedback, notice = result
        if forwarder.callback_configured and feedback["callback"]["status"] == "pending":
            updated = await deliver_callback(feedback["feedback_id"])
            if updated is not None:
                feedback = updated
        return JSONResponse(
            {"notice": _notice_view(notice), "feedback": feedback},
            status_code=201,
            headers=NO_STORE,
        )

    @app.post("/api/feedback/{feedback_id}/callback/retry")
    async def retry_callback(feedback_id: str):
        feedback = await store.get_feedback(feedback_id)
        if feedback is None:
            raise HTTPException(404, "feedback not found")
        if not forwarder.callback_configured:
            raise HTTPException(409, "callback not configured")
        if feedback["callback"].get("status") == "sent":
            return JSONResponse({"feedback": feedback, "retried": False}, headers=NO_STORE)
        await store.reset_callback(feedback_id)
        updated = await deliver_callback(feedback_id)
        return JSONResponse(
            {"feedback": updated or feedback, "retried": True}, headers=NO_STORE
        )

    @app.get("/api/feedback/stats")
    async def feedback_stats():
        stats = await store.stats()
        stats["voice_relay_enabled"] = bool(settings.voice_ws_url)
        stats["perception_configured"] = forwarder.perception_configured
        stats["callback_configured"] = forwarder.callback_configured
        return JSONResponse(stats, headers=NO_STORE)

    @app.post("/api/capture/frames")
    async def capture_frame(request: Request):
        body_limit = ((settings.frame_max_bytes + 2) // 3) * 4 + 16 * 1024
        data = await _read_limited(request, body_limit)
        item = _parse_model(FrameIn, data)
        try:
            raw = base64.b64decode(item.image_base64, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(422, "invalid base64") from None
        if not raw:
            raise HTTPException(422, "empty image")
        if len(raw) > settings.frame_max_bytes:
            raise HTTPException(413, "frame too large")
        try:
            quality = await asyncio.to_thread(
                video_frame_quality,
                raw,
                item.mime,
                face_present=item.face_present,
                client_fps=item.client_fps,
                thresholds=settings.thresholds,
            )
        except FrameError as exc:
            raise HTTPException(422, str(exc)) from None
        if quality["width"] != item.width or quality["height"] != item.height:
            raise HTTPException(422, "image size does not match declared width/height")
        quality_payload = {
            key: quality[key]
            for key in ("brightness", "sharpness", "face_present", "client_fps", "warnings")
        }
        payload = {
            "source": "member5",
            "session_id": item.session_id,
            "seq": item.seq,
            "captured_at": _utc_iso(item.captured_at),
            "width": quality["width"],
            "height": quality["height"],
            "mime": item.mime,
            "image_base64": base64.b64encode(raw).decode("ascii"),
            "quality": quality_payload,
        }
        result = await forwarder.forward_frame(payload)
        body = {"accepted": True, "quality": quality_payload, **result}
        if result.get("forwarded"):
            code = 200
        elif result.get("reason") == "not_configured":
            code = 202
        else:
            code = 502
        return JSONResponse(body, status_code=code, headers=NO_STORE)

    @app.websocket("/ws/capture")
    async def ws_capture(ws: WebSocket):
        await ws.accept()
        session_id = ws.query_params.get("session_id")
        if session_id is None:
            session_id = uuid4().hex
        elif not SESSION_RE.fullmatch(session_id):
            await ws.close(1008, "invalid session_id")
            return
        slow = ws.query_params.get("slow") == "1"
        if not settings.voice_ws_url:
            with suppress(Exception):
                await ws.send_json({"event": "error", "code": "voice_not_configured"})
                await ws.close(1011, "voice not configured")
            return
        fanout: PerceptionFanout | None = None
        if settings.perception_ws_url:
            fanout = PerceptionFanout(settings.perception_ws_url, session_id)
            active_perception.add(fanout)
            fanout.start()
        proactive_queue = proactive_broker.subscribe(session_id)
        try:
            await run_capture_relay(
                ws, session_id=session_id, slow=slow, settings=settings,
                client_playback=ws.query_params.get("playback") == "client",
                fanout=fanout,
                proactive_queue=proactive_queue,
            )
        finally:
            proactive_broker.unsubscribe(session_id, proactive_queue)
            if fanout is not None:
                active_perception.discard(fanout)
                await fanout.close()

    # 独立部署成员五时不要求存在成员四的代码或模型。
    if (AVATAR_DIR / "receiver").is_dir():
        app.mount("/avatar", StaticFiles(directory=AVATAR_DIR / "receiver"), name="avatar")
    runtime = AVATAR_DIR / "runtime"
    if (runtime / "izumi_illust.model3.json").is_file():
        app.mount("/runtime", StaticFiles(directory=runtime), name="avatar-runtime")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app
