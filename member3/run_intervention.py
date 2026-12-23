"""成员三独立启动入口：uvicorn 127.0.0.1:8781。"""
from __future__ import annotations

import argparse
import os
import webbrowser

import uvicorn

from intervention_service import __version__


def main() -> None:
    parser = argparse.ArgumentParser(description="A22 成员三：干预决策与数字人驱动")
    parser.add_argument("--host", default=None, help="监听地址（默认 A22_MEMBER3_HOST 或 127.0.0.1）")
    parser.add_argument("--port", type=int, default=None, help="端口（默认 A22_MEMBER3_PORT 或 8781）")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()

    host = args.host or os.getenv("A22_MEMBER3_HOST", "127.0.0.1")
    port = args.port if args.port is not None else int(os.getenv("A22_MEMBER3_PORT", "8781"))
    if not args.no_browser:
        webbrowser.open(f"http://{host}:{port}/")
    print(f"A22 成员三 v{__version__} 启动：http://{host}:{port}/")
    uvicorn.run("intervention_service.app:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
