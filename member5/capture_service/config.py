"""成员五运行配置。所有外部地址与阈值都可通过环境变量覆盖。"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

from .quality import QualityThresholds


def default_data_dir() -> Path:
    """默认数据目录：仓库根目录下的 data/member5（本包位于仓库根目录时）。"""
    return Path(__file__).resolve().parent.parent / "data" / "member5"


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是整数") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"环境变量 {name} 超出范围 [{minimum}, {maximum}]")
    return value


def _env_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是数字") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"环境变量 {name} 超出范围 [{minimum}, {maximum}]")
    return value


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8770
    voice_ws_url: str = "ws://127.0.0.1:8765/ws/voice"
    perception_url: str = "http://127.0.0.1:8780/perception/frames"
    perception_ws_url: str = "ws://127.0.0.1:8780/ws/perception"
    callback_url: str = "http://127.0.0.1:8781/api/family-feedback"
    data_dir: Path = field(default_factory=default_data_dir)
    resume_delay_ms: int = 2000
    frame_interval_ms: int = 500
    frame_max_bytes: int = 1024 * 1024
    perception_timeout: float = 5.0
    callback_timeout: float = 5.0
    callback_max_attempts: int = 3
    callback_retry_seconds: float = 30.0
    audio_report_frames: int = 50
    thresholds: QualityThresholds = field(default_factory=QualityThresholds)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            host=(os.getenv("A22_CAPTURE_HOST", "127.0.0.1").strip() or "127.0.0.1"),
            port=_env_int("A22_CAPTURE_PORT", 8770, 1, 65535),
            voice_ws_url=os.getenv("A22_VOICE_WS_URL", "ws://127.0.0.1:8765/ws/voice").strip(),
            perception_url=os.getenv("A22_PERCEPTION_URL", "http://127.0.0.1:8780/perception/frames").strip(),
            perception_ws_url=os.getenv("A22_PERCEPTION_WS_URL", "ws://127.0.0.1:8780/ws/perception").strip(),
            callback_url=os.getenv("A22_FEEDBACK_CALLBACK_URL", "http://127.0.0.1:8781/api/family-feedback").strip(),
            data_dir=Path(os.getenv("A22_CAPTURE_DATA_DIR", str(default_data_dir()))).expanduser(),
            resume_delay_ms=_env_int("A22_CAPTURE_RESUME_DELAY_MS", 2000, 0, 60000),
            frame_interval_ms=_env_int("A22_CAPTURE_FRAME_INTERVAL_MS", 500, 100, 10000),
            frame_max_bytes=_env_int("A22_CAPTURE_FRAME_MAX_BYTES", 1024 * 1024, 4096, 8 * 1024 * 1024),
            perception_timeout=_env_float("A22_PERCEPTION_TIMEOUT", 5.0, 0.1, 60.0),
            callback_timeout=_env_float("A22_CALLBACK_TIMEOUT", 5.0, 0.1, 60.0),
            callback_max_attempts=_env_int("A22_CALLBACK_MAX_ATTEMPTS", 3, 1, 10),
            callback_retry_seconds=_env_float("A22_CALLBACK_RETRY_SECONDS", 30.0, 0.05, 3600.0),
            audio_report_frames=_env_int("A22_AUDIO_REPORT_FRAMES", 50, 1, 500),
        )
