"""成员三 FastAPI 服务：孤独感知、干预决策、家属告知、数字人驱动与评估闭环。"""
from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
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
from .lipsync import InvalidWav, estimate_duration_ms, wav_duration_ms, wav_mouth_envelope
from .loneliness import assess_loneliness
from .notice import build_notice
from .store import StateStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
NO_STORE = {"Cache-Control": "no-store"}
BODY_LIMIT = 32 * 1024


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
    client = httpx.AsyncClient(follow_redirects=False)
    forwarder = Forwarder(
        client,
        voice_url=settings.voice_url,
        notice_url=settings.notice_url,
        timeout=settings.http_timeout,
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
                "perception_contract": "member1/状态输出.py",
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
                "notices": stats["notices"]["total"],
                "feedback": stats["feedback"]["total"],
                "loop_closed": stats["loop_closed"],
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
