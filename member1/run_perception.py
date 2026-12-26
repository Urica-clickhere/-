# -*- coding: utf-8 -*-
"""成员一 感知网关启动入口（协议 v1.1 第 1.3 / 6.1 节）

    python run_perception.py --no-browser        # 默认 127.0.0.1:8780

环境变量（协议 2.5）：
    A22_PERCEPTION_HOST / A22_PERCEPTION_PORT    监听地址，默认 127.0.0.1 / 8780
    A22_M3_PERCEPTION_URL   状态推成员三，默认 http://127.0.0.1:8781/api/perception/state
    A22_M2_PERCEPTION_URL   可选推成员二，默认空（关闭）
    A22_PERCEPTION_EMIT_MS  推送间隔，默认 500
命令行参数优先于环境变量。
"""
import argparse
import os


def main():
    ap = argparse.ArgumentParser(description="成员一 感知网关（协议 v1.1）")
    ap.add_argument("--host", default=os.environ.get("A22_PERCEPTION_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("A22_PERCEPTION_PORT", "8780")))
    ap.add_argument("--no-browser", action="store_true",
                    help="协议统一启动参数；本服务无浏览器界面，接受但不做事")
    ap.add_argument("--m3-url", default=os.environ.get(
        "A22_M3_PERCEPTION_URL", "http://127.0.0.1:8781/api/perception/state"))
    ap.add_argument("--m2-url", default=os.environ.get("A22_M2_PERCEPTION_URL", ""))
    ap.add_argument("--emit-ms", type=int,
                    default=int(os.environ.get("A22_PERCEPTION_EMIT_MS", "500")))
    ap.add_argument("--idle-timeout", type=float, default=120.0)
    ap.add_argument("--max-sessions", type=int, default=8)
    ap.add_argument("--window", type=int, default=200, help="滑窗帧数（25fps）")
    ap.add_argument("--min-frames", type=int, default=50, help="预热帧数，不足 ready=false")
    a = ap.parse_args()

    import uvicorn
    from perception_gateway import jian_app
    app = jian_app({
        "host": a.host, "port": a.port, "m3_url": a.m3_url, "m2_url": a.m2_url,
        "emit_ms": a.emit_ms, "idle_s": a.idle_timeout,
        "max_sessions": a.max_sessions, "chuang": a.window, "zuishao": a.min_frames,
    })
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()