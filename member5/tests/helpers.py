"""测试公共工具：合成图像、本地 HTTP 桩、默认配置。"""
from __future__ import annotations

import base64
import io
import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image

from capture_service.config import Settings


def make_settings(data_dir: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "data_dir": data_dir,
        "callback_retry_seconds": 0.05,
        "callback_timeout": 1.0,
        "perception_timeout": 1.0,
        "callback_max_attempts": 3,
        "resume_delay_ms": 100,
        "audio_report_frames": 50,
        "frame_max_bytes": 1024 * 1024,
        # 单元测试默认关闭外部服务，需要时由具体用例显式传入；避免依赖本机 8780/8781 是否启动。
        "perception_url": "",
        "perception_ws_url": "",
        "callback_url": "",
    }
    values.update(overrides)
    return Settings(**values)


def make_image_bytes(
    width: int = 64,
    height: int = 48,
    *,
    color: int = 128,
    noise: bool = False,
    fmt: str = "PNG",
    quality: int = 85,
) -> bytes:
    if noise:
        rng = np.random.default_rng(42)
        array = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        image = Image.fromarray(array, mode="RGB")
    else:
        image = Image.new("RGB", (width, height), (color, color, color))
    buffer = io.BytesIO()
    save_kwargs: dict[str, Any] = {}
    if fmt.upper() == "JPEG":
        save_kwargs["quality"] = quality
    image.save(buffer, format=fmt.upper(), **save_kwargs)
    return buffer.getvalue()


def frame_payload(
    image: bytes = b"",
    *,
    width: int = 64,
    height: int = 48,
    mime: str = "image/png",
    session_id: str = "sess-test",
    seq: int = 0,
    face_present: bool | None = None,
    client_fps: float | None = 2.0,
    **extra: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "session_id": session_id,
        "seq": seq,
        "captured_at": "2026-12-19T10:00:00+00:00",
        "width": width,
        "height": height,
        "mime": mime,
        "image_base64": base64.b64encode(image).decode("ascii"),
        "client_fps": client_fps,
        "face_present": face_present,
    }
    payload.update(extra)
    return payload


def notice_payload(notice_id: str = "n-001", **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "notice_id": notice_id,
        "elder_id": "e-001",
        "kind": "loneliness",
        "level": "medium",
        "title": "建议给老人打个电话",
        "message": "最近几次对话里，老人多次提到孩子，情绪偏低落。",
        "suggested_action": "今天方便时给老人打个电话。",
        "source": "member3",
    }
    payload.update(extra)
    return payload


@contextmanager
def stub_http(codes: list[int] | None = None, delay: float = 0.0) -> Iterator[tuple[str, list[dict[str, Any]], list[int]]]:
    """本地 HTTP POST 桩。

    codes 列表按请求顺序弹出，最后一项重复使用；返回 (url, calls, codes)。
    calls 中每项含 path、payload、headers、status。
    """
    codes_box = codes if codes is not None else [200]
    calls: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw) if raw else None
            except ValueError:
                payload = None
            if delay:
                time.sleep(delay)
            code = codes_box.pop(0) if len(codes_box) > 1 else codes_box[0]
            calls.append(
                {
                    "path": self.path,
                    "payload": payload,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "status": code,
                }
            )
            body = b"{}"
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/sink", calls, codes_box
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
