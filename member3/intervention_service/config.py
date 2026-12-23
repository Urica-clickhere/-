"""成员三运行配置。外部地址、阈值都可通过环境变量覆盖。"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

from .loneliness import LonelinessThresholds


def default_data_dir() -> Path:
    """默认数据目录：member3/data/member3（本包位于 member3/ 目录下时）。"""
    return Path(__file__).resolve().parent.parent / "data" / "member3"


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
    port: int = 8781

    # 对接地址（成员二 / 成员五）
    voice_url: str = "http://127.0.0.1:8765"
    notice_url: str = "http://127.0.0.1:8770/family-notices"

    # 本地持久化
    data_dir: Path = field(default_factory=default_data_dir)

    # 决策参数
    proactive_speak_threshold: float = 0.55   # 孤独分数超过此值才考虑主动开口
    notice_threshold: float = 0.68            # 孤独分数超过此值才生成家属告知
    cooldown_seconds: int = 1800              # 同一老人两次告知最小间隔（秒）
    chronicle_window: int = 20                # 保留最近 N 轮对话状态用于趋势判断

    http_timeout: float = 5.0
    thresholds: LonelinessThresholds = field(default_factory=LonelinessThresholds)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            host=(os.getenv("A22_MEMBER3_HOST", "127.0.0.1").strip() or "127.0.0.1"),
            port=_env_int("A22_MEMBER3_PORT", 8781, 1, 65535),
            voice_url=os.getenv("A22_VOICE_URL", "http://127.0.0.1:8765").strip(),
            notice_url=os.getenv("A22_NOTICE_URL", "http://127.0.0.1:8770/family-notices").strip(),
            data_dir=Path(os.getenv("A22_MEMBER3_DATA_DIR", str(default_data_dir()))).expanduser(),
            proactive_speak_threshold=_env_float("A22_PROACTIVE_SPEAK_THRESHOLD", 0.55, 0.0, 1.0),
            notice_threshold=_env_float("A22_NOTICE_THRESHOLD", 0.68, 0.0, 1.0),
            cooldown_seconds=_env_int("A22_NOTICE_COOLDOWN_SECONDS", 1800, 0, 86400),
            chronicle_window=_env_int("A22_CHRONICLE_WINDOW", 20, 1, 200),
            http_timeout=_env_float("A22_MEMBER3_HTTP_TIMEOUT", 5.0, 0.1, 60.0),
        )
