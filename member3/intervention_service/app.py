"""成员三 FastAPI 服务：孤独感知、干预决策、家属告知、数字人驱动与评估闭环。"""
from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from . import APP_ID, __version__
from .avatar import build_drive_script
from .config import Settings
from .decision import decide
from .forward import Forwarder
from .integration_state import IntegrationSettings, IntegrationState
from .lipsync import InvalidWav, estimate_duration_ms, wav_duration_ms, wav_mouth_envelope
from .loneliness import assess_loneliness
from .notice import build_notice
from .store import StateStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
NO_STORE = {"Cache-Control": "no-store"}
BODY_LIMIT = 32 * 1024
SCHEMA_VERSION = "1.0"

_ID_PATTERN = r"^[A-Za-z0-9_-]+$"
_INTENT_VALUES = Literal["listen", "family", "joy", "wait", "privacy"]
_RISK_VALUES = Literal["credential", "identity", "payment", "number", "year"]
_FACE_MOOD_VALUES = Literal["sad", "low", "flat", "neutral_low", "neutral", "happy", "unknown"]
_POSTURE_VALUES = Literal["head_down", "slumped", "averted", "upright", "unknown"]


class PerceptionIn(BaseModel):
    """成员一状态输出契约（member1/状态输出.py），整包或分字段传入均可。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    perception: dict[str, Any] | None = None
    state: dict[str, Any] | None = None
    conflict: dict[str, Any] | float | None = None
    willingness: dict[str, Any] | None = None
    decision: str | None = Field(default=None, max_length=64)


class AssessIn(PerceptionIn):
    text: str = Field(default="", max_length=2000)
    voice: dict[str, Any] = Field(default_factory=dict)
    vision: dict[str, Any] = Field(default_factory=dict)


class DriveIn(PerceptionIn):
    text: str = Field(min_length=1, max_length=500)
    use_tts: bool = False
    assessment: dict[str, Any] | None = None
    action: str = "none"
    intent: str | None = Field(default=None, max_length=64)
    risk: str | list[str] | None = None
    source: str | None = Field(default=None, max_length=64)


class InterveneIn(AssessIn):
    elder_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$")
    risk: str | list[str] | None = None
    intent: str | None = Field(default=None, max_length=64)
    source: str | None = Field(default=None, max_length=64)
    send_notice: bool = True
    use_tts: bool = False
    reply_text: str | None = Field(default=None, max_length=500)


class FeedbackIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    event: Literal["family_feedback"] = "family_feedback"
    source: str | None = Field(default=None, max_length=64)
    notice_id: str | None = Field(default=None, max_length=64)
    feedback_id: str = Field(min_length=1, max_length=64)
    elder_id: str | None = Field(default=None, max_length=64)
    action: Literal["helpful", "not_helpful"]
    note: str | None = Field(default=None, max_length=200)
    created_at: datetime | None = None

    @field_validator("created_at")
    @classmethod
    def _to_iso(cls, value: datetime | None) -> str | None:
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()


class DialogueEventIn(BaseModel):
    """v1.1 新增：成员二 → 成员三 DialogueEvent（协议 4.5，独立于 PerceptionIn）。"""

    model_config = ConfigDict(extra="allow", str_strip_whitespace=True)

    schema_version: Literal["1.0"]
    event_id: str = Field(min_length=1, max_length=96)
    session_id: str = Field(min_length=1, max_length=64, pattern=_ID_PATTERN)
    turn_id: str = Field(min_length=1, max_length=80)
    text: str | None = Field(default=None, max_length=2000)
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)
    words: list[dict[str, Any]] = Field(default_factory=list)
    text_valence: float | None = Field(default=None, ge=-1.0, le=1.0)
    text_intensity: float | None = Field(default=None, ge=0.0, le=1.0)
    intent: _INTENT_VALUES
    risk: list[_RISK_VALUES] = Field(default_factory=list)
    privacy_level: Literal["normal", "protected"]
    reply: str | None = Field(default=None, max_length=2000)
    is_final: bool = True
    timestamp: str

    @field_validator("timestamp")
    @classmethod
    def _timestamp_utc(cls, value: str) -> str:
        try:
            moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError("invalid ISO8601 timestamp") from None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc).isoformat()


class PerceptionVoiceIn(BaseModel):
    model_config = ConfigDict(extra="allow")

    speech_rate_wpm: float | None = Field(default=None, ge=0.0, le=1000.0)
    pause_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    energy: float | None = Field(default=None, ge=0.0, le=1.0)


class PerceptionInnerStateIn(BaseModel):
    model_config = ConfigDict(extra="allow")

    au: dict[str, float] = Field(default_factory=dict)
    valence: float = Field(ge=-1.0, le=1.0)
    arousal: float = Field(ge=-1.0, le=1.0)
    expr: dict[str, float] = Field(default_factory=dict)


class PerceptionConflictIn(BaseModel):
    model_config = ConfigDict(extra="allow")

    score: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)


class PerceptionWillingnessIn(BaseModel):
    model_config = ConfigDict(extra="allow")

    score: float = Field(ge=0.0, le=1.0)
    level: Literal["low", "medium", "high"]


class PerceptionStateIn(BaseModel):
    """v1.1 新增：成员一 → 成员三 PerceptionState（协议 4.6，与 PerceptionIn 并存）。"""

    model_config = ConfigDict(extra="allow", str_strip_whitespace=True)

    schema_version: Literal["1.0"]
    source: Literal["member1"]
    event_id: str = Field(min_length=1, max_length=96)
    session_id: str = Field(min_length=1, max_length=64, pattern=_ID_PATTERN)
    turn_id: str | None = Field(default=None, min_length=1, max_length=80)
    window_id: str = Field(min_length=1, max_length=96)
    ready: bool
    t_ms: int = Field(ge=0)
    face_present: bool | None
    face_mood: _FACE_MOOD_VALUES
    posture: _POSTURE_VALUES
    voice: PerceptionVoiceIn
    state: PerceptionInnerStateIn
    conflict: PerceptionConflictIn
    willingness: PerceptionWillingnessIn
    decision: str = Field(max_length=64)
    confidence: float = Field(ge=0.0, le=1.0)
    timestamp: str

    @field_validator("timestamp")
    @classmethod
    def _timestamp_utc(cls, value: str) -> str:
        try:
            moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError("invalid ISO8601 timestamp") from None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc).isoformat()


class _InternalError(Exception):
    """v1.1 新增内部接口的统一错误（协议 2.3 附录 B）。"""

    def __init__(self, status: int, code: str, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retryable = retryable


def _internal_error_response(exc: _InternalError) -> JSONResponse:
    return JSONResponse(
        {"ok": False, "error": {"code": exc.code, "message": exc.message, "retryable": exc.retryable}},
        status_code=exc.status,
        headers=NO_STORE,
    )


async def _read_internal_json(request: Request, model: type[BaseModel]) -> BaseModel:
    """v1.1 新增内部接口的严格读取：400/413/422 均返回统一错误结构，不含用户原文。"""
    buf = bytearray()
    async for chunk in request.stream():
        if len(buf) + len(chunk) > BODY_LIMIT:
            raise _InternalError(413, "payload_too_large", "request body too large")
        buf.extend(chunk)
    try:
        raw = json.loads(bytes(buf))
    except (ValueError, UnicodeDecodeError):
        raise _InternalError(400, "bad_request", "invalid JSON") from None
    if not isinstance(raw, dict):
        raise _InternalError(422, "invalid_schema", "body must be a JSON object")
    if raw.get("schema_version") not in (None, SCHEMA_VERSION):
        raise _InternalError(422, "unsupported_schema_version", "schema_version must be '1.0'")
    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(part) for part in first.get("loc", ()))
        raise _InternalError(422, "invalid_schema", f"field '{loc}': {first.get('msg', 'invalid')}") from None


async def _read_json(request: Request, model: type[BaseModel]) -> BaseModel:
    buf = bytearray()
    async for chunk in request.stream():
        if len(buf) + len(chunk) > BODY_LIMIT:
            raise HTTPException(413, "input too large")
        buf.extend(chunk)
    try:
        return model.model_validate_json(bytes(buf))
    except ValidationError as exc:
        details = [
            {"loc": [str(p) for p in item.get("loc", ())], "msg": item.get("msg", "")}
            for item in exc.errors()
        ]
        raise HTTPException(422, details) from None


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings.from_env()
    store = StateStore(settings.data_dir)
    client = httpx.AsyncClient(trust_env=False, follow_redirects=False)
    forwarder = Forwarder(
        client,
        voice_url=settings.voice_url,
        notice_url=settings.notice_url,
        timeout=settings.http_timeout,
    )
    integration = IntegrationState(
        store,
        forwarder,
        thresholds=settings.thresholds,
        options=IntegrationSettings(
            notice_threshold=settings.notice_threshold,
            cooldown_seconds=settings.cooldown_seconds,
            proactive_speak_threshold=settings.proactive_speak_threshold,
        ),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            await client.aclose()

    app = FastAPI(
        title="A22 成员三：干预决策与数字人驱动",
        lifespan=lifespan,
        version=__version__,
    )

    @app.get("/", include_in_schema=False)
    async def home():
        return FileResponse(STATIC_DIR / "index.html", headers=NO_STORE)

    @app.get("/api/config")
    async def config():
        return JSONResponse(
            {
                "app": APP_ID,
                "version": __version__,
                "voice_url": settings.voice_url,
                "notice_configured": bool(settings.notice_url),
                "proactive_speak_threshold": settings.proactive_speak_threshold,
                "notice_threshold": settings.notice_threshold,
                "cooldown_seconds": settings.cooldown_seconds,
                "schema_version": SCHEMA_VERSION,
                "perception_contract": "member1/状态输出.py",
                "v11_contract": "A22五人通用对接协议-v1.1",
                "avatar_contract": "task4-digital-human/receiver/config.js",
                "thresholds": asdict(settings.thresholds),
            },
            headers=NO_STORE,
        )

    @app.get("/health")
    async def health():
        stats = await store.stats()
        return JSONResponse(
            {
                "app": APP_ID,
                "version": __version__,
                "schema_version": SCHEMA_VERSION,
                "ready": True,
                "notices": stats["notices"]["total"],
                "feedback": stats["feedback"]["total"],
                "loop_closed": stats["loop_closed"],
                "dependencies": {
                    "member2": {"reachable": forwarder.last_voice_ok},
                    "member5": {"reachable": forwarder.last_notice_ok},
                },
                "integration": integration.stats(),
            },
            headers=NO_STORE,
        )

    async def _build_drive(
        reply_text: str,
        *,
        use_tts: bool,
        assessment: dict[str, Any] | None,
        action: str,
        intent: str | None = None,
        risk: str | list[str] | None = None,
        source: str | None = None,
    ) -> tuple[dict[str, Any], bool, str | None]:
        """统一生成成员四可消费的驱动脚本，并附带 WAV 音量包络。"""
        duration_ms = 0
        wav_base64 = None
        tts_error = None
        envelope = None
        if use_tts:
            wav, tts_error = await forwarder.speak(reply_text)
            if wav is not None:
                try:
                    duration_ms = wav_duration_ms(wav)
                    envelope = wav_mouth_envelope(wav)
                except InvalidWav as exc:
                    tts_error = str(exc)
                wav_base64 = base64.b64encode(wav).decode("ascii")
        if duration_ms <= 0:
            duration_ms = estimate_duration_ms(reply_text)
        script = build_drive_script(
            reply_text,
            duration_ms,
            assessment,
            action,
            intent=intent,
            risk=risk,
            source=source,
            mouth_open_envelope=envelope,
        )
        if wav_base64 is not None:
            script["audio_wav_base64"] = wav_base64
        if tts_error:
            script["tts_error"] = tts_error
        return script, wav_base64 is not None, tts_error

    @app.post("/api/loneliness/assess")
    async def api_assess(request: Request):
        item = await _read_json(request, AssessIn)
        result = assess_loneliness(
            item.text,
            voice=item.voice,
            vision=item.vision,
            perception=item.perception,
            state=item.state,
            conflict=item.conflict,
            willingness=item.willingness,
            decision=item.decision,
            thresholds=settings.thresholds,
        )
        return JSONResponse(result, headers=NO_STORE)

    @app.post("/api/avatar/drive")
    async def api_drive(request: Request):
        item = await _read_json(request, DriveIn)
        assessment = item.assessment
        if assessment is None:
            assessment = assess_loneliness(
                item.text,
                perception=item.perception,
                state=item.state,
                conflict=item.conflict,
                willingness=item.willingness,
                decision=item.decision,
            )
        script, tts_used, tts_error = await _build_drive(
            item.text,
            use_tts=item.use_tts,
            assessment=assessment,
            action=item.action,
            intent=item.intent,
            risk=item.risk,
            source=item.source,
        )
        wav_base64 = script.pop("audio_wav_base64", None)
        body = {"drive": script, "tts_used": tts_used, "tts_error": tts_error}
        if wav_base64 is not None:
            body["audio_wav_base64"] = wav_base64
        return JSONResponse(body, headers=NO_STORE)

    @app.post("/api/intervene")
    async def api_intervene(request: Request):
        """主闭环入口：评估（含成员一契约）→ 决策 → 告知 → 成员四驱动脚本。"""
        item = await _read_json(request, InterveneIn)
        assessment = assess_loneliness(
            item.text,
            voice=item.voice,
            vision=item.vision,
            perception=item.perception,
            state=item.state,
            conflict=item.conflict,
            willingness=item.willingness,
            decision=item.decision,
            thresholds=settings.thresholds,
        )
        last_notice_at = await store.last_notice_at(item.elder_id)
        decision = decide(
            assessment,
            last_notice_at=last_notice_at,
            proactive_speak_threshold=settings.proactive_speak_threshold,
            notice_threshold=settings.notice_threshold,
            cooldown_seconds=settings.cooldown_seconds,
            risk=item.risk,
            intent=item.intent,
            willingness_level=assessment.get("willingness_level"),
        )

        notice_result = None
        if decision.notify_family and item.send_notice:
            notice = build_notice(assessment, elder_id=item.elder_id)
            delivered, error = await forwarder.send_notice(notice)
            record = await store.record_notice(notice, delivered=delivered, error=error)
            notice_result = {"delivered": delivered, "error": error, "notice": record}

        # 回复文本：优先用成员二刚生成的回复（/speak 只接受该来源），否则用提示语。
        reply_text = item.reply_text or (
            "我在呢，想聊聊的时候随时叫我。" if decision.proactive_speak else ""
        )
        # 命中隐私/等待等门禁时也要输出驱动脚本（speakable=False，成员四只显示文字与表情）。
        drive = None
        if reply_text or item.intent or item.risk:
            drive, _, _ = await _build_drive(
                reply_text,
                use_tts=item.use_tts,
                assessment=assessment,
                action=decision.action,
                intent=item.intent,
                risk=item.risk,
                source=item.source,
            )

        return JSONResponse(
            {
                "assessment": assessment,
                "decision": asdict(decision),
                "notice": notice_result,
                "drive": drive,
            },
            headers=NO_STORE,
        )

    @app.post("/api/family-feedback")
    async def api_feedback(request: Request):
        """接收成员五反馈回调（见成员五方案 3.5 节），写入评估闭环。"""
        item = await _read_json(request, FeedbackIn)
        payload = item.model_dump()
        record, created = await store.add_feedback(payload)
        return JSONResponse(
            {"feedback": record, "created": created},
            status_code=201 if created else 200,
            headers=NO_STORE,
        )

    @app.post("/api/dialogue-events")
    async def api_dialogue_events(request: Request):
        """v1.1 新增：接收成员二 DialogueEvent（协议 4.5，独立模型与幂等）。"""
        try:
            item = await _read_internal_json(request, DialogueEventIn)
        except _InternalError as exc:
            return _internal_error_response(exc)
        duplicate, evaluation = await integration.accept_dialogue_event(item.model_dump())
        body: dict[str, Any] = {"ok": True, "duplicate": duplicate}
        if not duplicate and evaluation is not None:
            body["evaluation"] = evaluation
        return JSONResponse(body, headers=NO_STORE)

    @app.post("/api/perception/state")
    async def api_perception_state(request: Request):
        """v1.1 新增：接收成员一 PerceptionState（协议 4.6，独立模型与双层去重）。"""
        try:
            item = await _read_internal_json(request, PerceptionStateIn)
        except _InternalError as exc:
            return _internal_error_response(exc)
        duplicate, evaluation = await integration.accept_perception_state(item.model_dump())
        body: dict[str, Any] = {"ok": True, "duplicate": duplicate}
        if not duplicate and evaluation is not None:
            body["evaluation"] = evaluation
        return JSONResponse(body, headers=NO_STORE)

    @app.get("/api/notices")
    async def api_notices():
        return JSONResponse({"notices": await store.notices()}, headers=NO_STORE)

    @app.get("/api/feedback")
    async def api_feedback_list():
        return JSONResponse({"feedback": await store.feedback()}, headers=NO_STORE)

    @app.get("/api/evaluation/stats")
    async def api_stats():
        return JSONResponse(await store.stats(), headers=NO_STORE)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app


app = create_app()
