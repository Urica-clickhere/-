"""成员五独立启动入口：python run_capture.py"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
import threading
import time
import webbrowser

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def main() -> None:
    import uvicorn

    from capture_service.app import create_app
    from capture_service.config import Settings

    settings = Settings.from_env()
    cli = argparse.ArgumentParser(description="小禾｜A22 成员五：多模态采集与服务触达")
    cli.add_argument("--host", default=settings.host)
    cli.add_argument("--port", type=int, default=settings.port)
    cli.add_argument("--no-browser", action="store_true")
    cli.add_argument("--voice-ws-url", default=settings.voice_ws_url)
    cli.add_argument("--perception-url", default=settings.perception_url)
    cli.add_argument("--perception-ws-url", default=settings.perception_ws_url)
    cli.add_argument("--callback-url", default=settings.callback_url)
    cli.add_argument("--data-dir", default=str(settings.data_dir))
    args = cli.parse_args()
    if not 1 <= args.port <= 65535:
        cli.error("端口超出范围")
    settings = replace(
        settings,
        host=args.host,
        port=args.port,
        voice_ws_url=args.voice_ws_url,
        perception_url=args.perception_url,
        perception_ws_url=args.perception_ws_url,
        callback_url=args.callback_url,
        data_dir=Path(args.data_dir),
    )
    try:
        app = create_app(settings)
    except Exception as exc:  # 本地数据文件损坏等启动期错误
        print(f"启动失败：{exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    display_host = "127.0.0.1" if settings.host == "0.0.0.0" else settings.host
    base = f"http://{display_host}:{settings.port}"
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=settings.host,
            port=settings.port,
            log_level="warning",
            access_log=False,
            ws_max_size=65536,
        )
    )

    def on_start() -> None:
        for _ in range(300):
            if server.started:
                print(
                    f"成员五服务已启动\n  采集控制台：{base}/capture\n  家属端：{base}/family\n"
                    "使用时请保持窗口打开，按 Ctrl+C 停止。",
                    flush=True,
                )
                if not args.no_browser:
                    webbrowser.open(f"{base}/capture")
                return
            time.sleep(0.1)

    threading.Thread(target=on_start, daemon=True).start()
    server.run()


if __name__ == "__main__":
    main()
