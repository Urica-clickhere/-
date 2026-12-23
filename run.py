"""Local launcher. Does not download software or change machine settings."""
import argparse
import http.client
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
import webbrowser

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
if sys.version_info[:2] == (3, 13) and os.name == "nt":
    sys.path.insert(0, str(ROOT / "runtime"))
if (ROOT / "bin").is_dir():
    os.environ["PATH"] = str(ROOT/"bin") + os.pathsep + os.environ["PATH"]


def warm(model):
    client = http.client.HTTPConnection("127.0.0.1", 11434, timeout=90)
    try:
        payload = {"model": model, "stream": False, "keep_alive":"10m",
                   "messages":[{"role":"user","content":"只回复好。"}],
                   "options":{"num_ctx":8192, "num_predict":4}}
        client.request("POST", "/api/chat", json.dumps(payload).encode(),
                       {"Content-Type":"application/json"})
        res = client.getresponse()
        return res.status == 200 and json.loads(res.read(65537)).get("done") is True
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        return False
    finally:
        client.close()


def main():
    import uvicorn
    from voice_security.api import create_app, model_present
    from voice_security.asr import LocalASR, Unavailable, ffmpeg_path
    from voice_security.turn_gru import TurnPolicy

    cli = argparse.ArgumentParser(description="小禾｜A22 本机语音交互与安全")
    cli.add_argument("--port", type=int, default=8765)
    cli.add_argument("--no-browser", action="store_true")
    cli.add_argument("--rules", action="store_true", help="跳过大模型，仅用规则")
    cli.add_argument("--no-gru", action="store_true", help="停用 GRU，仅使用原有端点判断")
    cli.add_argument("--model", default=os.getenv("A22_MODEL", "gemma3:4b"))
    args = cli.parse_args()
    if not 1 <= args.port <= 65535:
        cli.error("端口超出范围")
    host = "127.0.0.1"
    url = f"http://{host}:{args.port}/"
    with socket.socket() as sock:
        sock.settimeout(1)
        if sock.connect_ex((host, args.port)) == 0:
            client = http.client.HTTPConnection(host,args.port,timeout=3)
            try:
                client.request('GET','/health')
                status = json.loads(client.getresponse().read(65536))
                if status.get("app")=="a22-voice-v2":
                    if status.get("turn_model", {}).get("mode") != ("rules" if args.no_gru else "gru"):
                        cli.error("现有服务的端点模式不匹配，请先关闭旧窗口或另选端口。")
                    print("小禾已经在运行。",url)
                    if not args.no_browser:
                        webbrowser.open(url)
                    return
            except (OSError,ValueError,AttributeError,http.client.HTTPException):
                pass
            finally:
                client.close()
            cli.error(f"本机端口 {args.port} 已被占用，可改用 --port 8766。")
    turns = TurnPolicy(enabled=not args.no_gru)
    print("端点检测模式", turns.mode, flush=True)
    print("正在检查本地语音识别模型…",flush=True)
    asr = LocalASR()
    try:
        asr.load()
        print("语音识别已就绪", asr.backend,flush=True)
    except Unavailable:
        print("语音模型未就绪，可先使用打字。请检查 models 和运行依赖。",flush=True)
    if not ffmpeg_path():
        print("没有找到 FFmpeg，MP3 评测暂不可用。")
    model = "" if args.rules else args.model
    if model and model_present(model):
        print("正在预热本机模型", model, "。首次载入可能需要约一分钟…",flush=True)
        if not warm(model):
            print("模型预热未完成，当前改用基础回复。重启后可重试。",flush=True)
            model = ""
    else:
        model = ""
        print("使用基础回复。需要多轮对话时请先启动 Ollama 并确认已装本地模型。",flush=True)
    server = uvicorn.Server(uvicorn.Config(create_app(asr, model=model, turn_policy=turns), host=host,
        port=args.port, log_level="warning", access_log=False, ws_max_size=65536))
    def on_start():
        for _ in range(300):
            if server.started:
                print(f"小禾已启动  {url}\n使用时请保持窗口打开。按 Ctrl+C 停止。",flush=True)
                if not args.no_browser:
                    webbrowser.open(url)
                return
            time.sleep(.1)
    threading.Thread(target=on_start,daemon=True).start()
    server.run()


if __name__ == "__main__":
    main()
