# -*- coding: utf-8 -*-
"""
A22 任务四 · 模拟队友服务（Mock Teammate）

用途：在不依赖队友真实服务的情况下，模拟模块 2（语音交互与安全）的输出，
      让任务四的数字人接收端可以先独立联调。

严格复刻 GitHub 仓库 main 分支的真实契约（见 A22仓库真实流程与接口扫描.md）：
  - GET  /health              → 服务状态
  - POST /dialogue            → {reply, intent, risk, source[, private_ref]}
  - POST /speak               → audio/wav（带白名单校验：只认本服务最近生成的 reply）
  - WS   /ws/voice            → 事件流 pending / endpoint / reply / proactive / no_speech / error
  - GET  /mock/scenarios      → 列出可切换的模拟场景
  - POST /mock/scenario       → 切换当前场景（{"scenario": "joy"}）
  - GET  /                    → 数字人接收端演示页面（托管 receiver/）

启动：
  pip install fastapi uvicorn
  python mock_teammate.py
  浏览器打开 http://127.0.0.1:8765/

真实联调请使用成员五的 /live 页面。模拟服务不参与真实语音链路。
"""
import array
import base64
import hashlib
import json
import math
import sys
import time
import wave
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
AUDIO_DIR = ROOT / "audio"
RECEIVER_DIR = ROOT / "receiver"
# Live2D 模型目录：按你的实际结构，runtime 在 a22-mock-lab 的上一级（izumi/runtime）。
RUNTIME_DIR = ROOT / "runtime"
if not RUNTIME_DIR.is_dir() and (ROOT.parent / "runtime" / "izumi_illust.model3.json").is_file():
    RUNTIME_DIR = ROOT.parent / "runtime"
NO_STORE = {"Cache-Control": "no-store"}

# 场景定义：reply 文本来自队友 dialogue.py 的真实回复；音频为对应预生成 WAV。
SCENARIOS = {
    "listen": {
        "reply": "我在听。您可以慢慢说，今天哪件事最让您挂心？",
        "intent": "listen", "risk": [], "source": "rule", "audio": "listen.wav",
        "desc": "倾诉 / 默认倾听"
    },
    "family": {
        "reply": "听起来您有些想家人了。愿意和我说说，今天是什么让您想起了他们吗？",
        "intent": "family", "risk": [], "source": "rule", "audio": "family.wav",
        "desc": "想念家人"
    },
    "joy": {
        "reply": "听起来今天有件高兴事，愿意讲给我听听吗？",
        "intent": "joy", "risk": [], "source": "rule", "audio": "joy.wav",
        "desc": "开心的事"
    },
    "wait": {
        "reply": "好，您慢慢想。",
        "intent": "wait", "risk": [], "source": "rule", "audio": "wait.wav",
        "desc": "等待（不朗读）"
    },
    "privacy": {
        "reply": "先别急着操作。请您自己打开官方应用核实，验证码和密码不要告诉别人。",
        "intent": "privacy", "risk": ["payment", "credential"], "source": "rule",
        "audio": "privacy.wav", "desc": "隐私提醒（不朗读）"
    },
    "ollama": {
        "reply": "嗯，今天天气不错。我们聊聊您最近遇到的小事吧。",
        "intent": "listen", "risk": [], "source": "ollama", "audio": "fallback.wav",
        "desc": "本地大模型回复"
    },
}
DEFAULT_SCENARIO = "listen"

# 主动陪护模拟（真实链路由成员三产出 drive、成员五经 /ws/capture 推 event=proactive）。
# 这里按成员三 avatar.build_drive_script 的同结构造 drive，便于独立验证 /live 消费。
PROACTIVE = {
    "reply": "我在这儿呢。今天有没有哪会儿，特别想找人说说话？",
    "intent": "listen",
    "risk": [],
    "source": "member3",
    "audio": "family.wav",
}
LIBRARY_SOURCE = "family"  # /speak 白名单命中后按该场景取 WAV，与 PROACTIVE["audio"] 一致

app = FastAPI(title="A22 Mock Teammate", version="1.0.0")

# 当前选中的场景；spoken 白名单复刻真实服务的 900 秒有效期行为。
state = {"scenario": DEFAULT_SCENARIO}
spoken = {}  # sha256(reply) -> (过期时间, 场景名)


def prune():
    now = time.monotonic()
    for digest in [k for k, (exp, _) in spoken.items() if exp <= now]:
        spoken.pop(digest, None)


async def read_json(request: Request, limit=32768):
    data = await request.body()
    if len(data) > limit:
        raise JSONResponse({"error": "too large"}, 413)
    try:
        return json.loads(data or b"{}")
    except (ValueError, RecursionError):
        return None


def make_result(scenario_name):
    """按真实 answer() 的返回结构生成一个 reply 结果。"""
    s = SCENARIOS[scenario_name]
    result = {
        "intent": s["intent"],
        "risk": list(s["risk"]),
        "source": s["source"],
        "reply": s["reply"],
    }
    # 命中隐私时带临时随机引用（真实服务行为）
    if s["intent"] == "privacy":
        result["private_ref"] = hashlib.sha256(
            (scenario_name + str(time.time_ns())).encode()
        ).hexdigest()[:16]
    # 只有 intent != wait 且 risk 为空，才进入可朗读白名单（复刻 api.py:139）
    if s["intent"] != "wait" and not s["risk"]:
        digest = hashlib.sha256(s["reply"].encode()).digest()
        spoken[digest] = (time.monotonic() + 900, scenario_name)
    return result


@app.get("/health")
async def health():
    return JSONResponse({
        "app": "a22-mock-teammate",
        "asr_ready": True,
        "backend": "mock",
        "mp3_ready": True,
        "model": "gemma3:4b (mock)",
        "dialogue_ready": True,
        "tts_ready": True,
    }, headers=NO_STORE)


def _wav_duration_ms(path: Path) -> int:
    try:
        with wave.open(str(path), "rb") as wav:
            rate = wav.getframerate()
            if rate <= 0:
                return 0
            return int(round(wav.getnframes() * 1000 / rate))
    except (OSError, wave.Error, EOFError):
        return 0


def _wav_envelope(path: Path, buckets: int = 20) -> list[float]:
    """按成员三 lipsync.wav_mouth_envelope 语义取 0-1 音量包络；失败返回空列表。"""
    try:
        with wave.open(str(path), "rb") as wav:
            if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
                return []
            frames = wav.readframes(wav.getnframes())
    except (OSError, wave.Error, EOFError):
        return []
    if len(frames) % 2:
        frames = frames[:-1]
    samples = array.array("h")
    samples.frombytes(frames)
    total = len(samples)
    if total == 0:
        return []
    slots = min(buckets, total)
    values = []
    for index in range(slots):
        start = index * total // slots
        end = max(start + 1, (index + 1) * total // slots)
        chunk = samples[start:end]
        values.append((sum(int(value) * int(value) for value in chunk) / max(1, len(chunk))) ** 0.5)
    peak = max(values) or 1.0
    return [round(value / peak, 4) for value in values]


def build_proactive_payload() -> dict:
    """模拟成员三主动陪护：event=proactive + drive（表情/门禁/口型包络）+ 可选 WAV。"""
    scenario = PROACTIVE
    wav_path = AUDIO_DIR / scenario["audio"]
    duration_ms = _wav_duration_ms(wav_path) or 3000
    envelope = _wav_envelope(wav_path, 20)
    if not envelope:
        envelope = [round(abs(math.sin(index * math.pi / 19)), 4) for index in range(20)]
    drive = {
        "expression": "caring",
        "live2d_expression": "Sad.exp3.json",
        "visemes": [],
        "gesture": "nod",
        "duration_ms": duration_ms,
        "reply_chars": len(scenario["reply"]),
        "speakable": True,
        "intent": scenario["intent"],
        "risk": [],
        "source": "member3",
        "mouth_open_envelope": envelope,
    }
    payload = {
        "event": "proactive",
        "session_id": "mock-session",
        "turn_id": None,
        "reply": scenario["reply"],
        "intent": scenario["intent"],
        "risk": [],
        "source": scenario["source"],
        "drive": drive,
    }
    if wav_path.exists():
        # 与真实链路一致：主动陪护 WAV 随事件带 base64；同时登记 /speak 白名单兜底。
        digest = hashlib.sha256(scenario["reply"].encode()).digest()
        spoken[digest] = (time.monotonic() + 900, LIBRARY_SOURCE)
        payload["audio_wav_base64"] = base64.b64encode(wav_path.read_bytes()).decode("ascii")
    return payload


@app.get("/mock/scenarios")
async def list_scenarios():
    return JSONResponse({
        name: {k: v for k, v in s.items() if k != "audio"}
        for name, s in SCENARIOS.items()
    }, headers=NO_STORE)


@app.post("/mock/scenario")
async def set_scenario(request: Request):
    body = await read_json(request)
    name = body.get("scenario") if isinstance(body, dict) else None
    if name not in SCENARIOS:
        return JSONResponse({"error": "unknown scenario", "available": list(SCENARIOS)}, 422)
    state["scenario"] = name
    return JSONResponse({"scenario": name, "desc": SCENARIOS[name]["desc"]}, headers=NO_STORE)


@app.post("/dialogue")
async def dialogue(request: Request):
    body = await read_json(request)
    if not isinstance(body, dict) or not isinstance(body.get("text"), str) or not body["text"].strip():
        return JSONResponse({"error": "invalid text"}, 422)
    # 若 body 指定了 scenario，用它；否则用当前选中场景。
    name = body.get("scenario", state["scenario"])
    if name not in SCENARIOS:
        name = state["scenario"]
    result = make_result(name)
    return JSONResponse(result, headers=NO_STORE)


@app.post("/speak")
async def speak(request: Request):
    prune()
    body = await read_json(request)
    text = body.get("text") if isinstance(body, dict) else None
    if not isinstance(text, str) or not text.strip():
        return JSONResponse({"error": "invalid text"}, 422)
    digest = hashlib.sha256(text.encode()).digest()
    hit = spoken.get(digest)
    if hit is None:
        # 复刻真实服务的 422：只朗读本服务最近生成的 reply
        return JSONResponse({"error": "expected a recent assistant reply"}, 422)
    scenario_name = hit[1]
    wav_path = AUDIO_DIR / SCENARIOS[scenario_name]["audio"]
    if not wav_path.exists():
        return JSONResponse({"error": "audio missing"}, 503)
    return Response(wav_path.read_bytes(), media_type="audio/wav", headers=NO_STORE)


@app.websocket("/ws/voice")
async def voice(ws: WebSocket):
    """模拟 WS 事件流。客户端发文本触发：
       - "trigger"       → 推送 endpoint → reply（一步到位）
       - "trigger:pending" → 推送 pending → endpoint → reply（演示慢速等待）
       - "proactive"     → 推送 event=proactive + 成员三结构 drive（主动陪护）
       - "finish"        → 同 trigger
       - 场景名（如 "joy"）→ 先切换场景再推送
    """
    await ws.accept()
    try:
        while True:
            raw = await ws.receive_text()
            cmd = raw.strip()
            name = state["scenario"]
            if cmd in SCENARIOS:
                name = cmd
            elif cmd.startswith("scenario:"):
                candidate = cmd.split(":", 1)[1]
                if candidate in SCENARIOS:
                    name = candidate
                    state["scenario"] = candidate  # 切场景后，后续 trigger 用新场景
            elif cmd == "proactive":
                # 成员三主动陪护事件（带 drive），复刻成员五 /ws/capture 的推送。
                await ws.send_json(build_proactive_payload())
                continue
            elif cmd not in ("trigger", "trigger:pending", "finish"):
                await ws.send_json({"event": "error", "code": "bad_command"})
                continue

            if cmd == "trigger:pending":
                await ws.send_json({"event": "pending"})
                time.sleep(0.4)

            await ws.send_json({"event": "endpoint"})
            result = make_result(name)
            await ws.send_json({"event": "reply", **result})
    except WebSocketDisconnect:
        pass


# 把 Live2D 模型目录挂到 /runtime：页面里 MODEL_URL="../runtime/..." 从网页地址
# http://127.0.0.1:8765/ 解析后正是 /runtime/...，必须显式挂出才能访问到模型文件。
if RUNTIME_DIR.exists():
    app.mount("/runtime", StaticFiles(directory=str(RUNTIME_DIR)), name="runtime")
    print(f"[模型] 已挂载 {RUNTIME_DIR} → /runtime/")
else:
    print(f"[模型] 警告：未找到 {RUNTIME_DIR}，页面会显示“模型加载失败”。")

# 把示例音频目录挂到 /audio，供 M1 原功能的示例语音下拉框播放。
if AUDIO_DIR.is_dir():
    app.mount("/audio", StaticFiles(directory=str(AUDIO_DIR)), name="audio")

# 把 receiver 目录挂到根路径：index.html 里的 config.js、receiver.js、app.js 等
# 相对路径都能按真实部署方式解析。注意：API 路由和 /runtime 在其之前定义，优先匹配。
app.mount("/", StaticFiles(directory=str(RECEIVER_DIR), html=True), name="receiver")


if __name__ == "__main__":
    import uvicorn
    port = 8765
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            pass
    print("=" * 60)
    print("A22 Mock 队友服务已启动（模拟模块 2 输出）")
    print("数字人接收端：http://127.0.0.1:%d/" % port)
    print("切换场景：POST /mock/scenario  {\"scenario\": \"joy\"}")
    print("可用场景：", ", ".join(SCENARIOS))
    print("主动陪护：页面按钮「推主动陪护（成员三 drive）」，或 WS 发送 proactive")
    print("按 Ctrl+C 停止")
    print("=" * 60)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
