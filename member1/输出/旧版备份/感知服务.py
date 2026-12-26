# -*- coding: utf-8 -*-
"""成员一 感知服务（联调入口）：接成员五的感知旁路，出状态给成员三

    成员五 ──WS /ws/perceive──▶ 本服务 ──WS /ws/state 或 POST sink──▶ 成员三
    成员二 ──POST /text────────▶ 本服务（只给文本，用于矛盾分的文本路）

接口一览
    GET  /healthz                 探活：模型是否就绪、会话数、推送统计
    GET  /sessions                各会话简报
    GET  /state?session_id=xxx    拉最近一帧契约（没就绪时 ready=false）
    POST /perceive                单帧/批量喂数据（无 WS 时用）
    POST /text                    成员二识别文本 {session_id, text, t0_ms, t1_ms}
    POST /control                 {session_id, event: endpoint|resume|reset|error}
    WS   /ws/perceive             {type: audio|video|text|control, ...}
    WS   /ws/state[?session_id=]  订阅推送（5 Hz + 档位变化触发）

音频口径：16 kHz / PCM16 / 单声道 / 20 ms / 640 B，base64 放在 audio_b64。
视频口径：JPEG 字节 base64 放在 video_b64，建议 ≤640×480、10~25 fps。
内部会拼成 40 ms 帧并重采样到 44.1 kHz，与训练完全一致。

用法（本目录下，Python312）：
    python 感知服务.py                                   # 127.0.0.1:8100
    python 感知服务.py --port 8100 --sink http://127.0.0.1:8300/state
    python 感知自测.py                                   # 另开终端，端到端自测
"""
import argparse
import asyncio
import base64
import json
import os
import queue
import threading
import time
import urllib.request
from contextlib import asynccontextmanager

from 路径常量 import SHUCHU
from 流式感知 import Huihua, SHANGYOU_SR

APP_KAISHI = time.time()
HUIHUA = {}                      # session_id -> Huihua
HUIHUA_SUO = threading.Lock()
DINGYUE = set()                  # {(websocket, session_id or None)}
LOOP = None
SINK_Q = queue.Queue(maxsize=400)
TONGJI = {"push": 0, "sink_ok": 0, "sink_fail": 0, "frames_in": 0, "video_in": 0}
PEIZHI = {"sink": "", "sr": SHANGYOU_SR, "idle": 120.0, "max_sessions": 8,
          "chuang": 200, "zuishao": 50, "hz": 5.0}
CS = None                        # 共享 TCN 权重（只加载一次）
JZ = None                        # 共享代理校准


# ======================================================================
# 推送
# ======================================================================
def _guangbo(obj):
    """把契约推给所有 /ws/state 订阅者（线程安全地丢回事件循环）"""
    if LOOP is None or not DINGYUE:
        return
    async def _fa():
        si = obj.get("session_id")
        dead = []
        for ws, filt in list(DINGYUE):
            if filt and filt != si:
                continue
            try:
                await ws.send_json(obj)
            except Exception:
                dead.append((ws, filt))
        for d in dead:
            DINGYUE.discard(d)
    try:
        asyncio.run_coroutine_threadsafe(_fa(), LOOP)
    except Exception:
        pass


def on_state(obj):
    """会话线程回调：广播 + 入 sink 队列（不阻塞帧钟）"""
    TONGJI["push"] += 1
    _guangbo(obj)
    if PEIZHI["sink"]:
        try:
            SINK_Q.put_nowait(obj)
        except queue.Full:
            TONGJI["sink_fail"] += 1


def _sink_xiancheng():
    """独立线程 POST 给成员三，失败只计数不影响感知"""
    while True:
        obj = SINK_Q.get()
        if obj is None:
            return
        url = PEIZHI["sink"]
        if not url:
            continue
        try:
            req = urllib.request.Request(
                url, data=json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=1.5) as r:
                r.read()
            TONGJI["sink_ok"] += 1
        except Exception:
            TONGJI["sink_fail"] += 1


# ======================================================================
# 会话管理
# ======================================================================
def na_huihua(sid):
    sid = str(sid or "default")
    with HUIHUA_SUO:
        h = HUIHUA.get(sid)
        if h is not None and not h.ended:
            return h
        if len(HUIHUA) >= PEIZHI["max_sessions"]:
            lao = min(HUIHUA.values(), key=lambda x: x.gengxin_shi)
            lao.tingzhi()
            HUIHUA.pop(lao.sid, None)
        h = Huihua(sid, sr_in=PEIZHI["sr"], cb=on_state,
                   chuang=PEIZHI["chuang"], zuishao=PEIZHI["zuishao"],
                   tuichu_hz=PEIZHI["hz"], cs=CS, jz=JZ).qidong()
        HUIHUA[sid] = h
        return h


def _qingli_xiancheng():
    while True:
        time.sleep(5)
        with HUIHUA_SUO:
            for sid, h in list(HUIHUA.items()):
                if time.time() - h.gengxin_shi > PEIZHI["idle"]:
                    h.tingzhi()
                    HUIHUA.pop(sid, None)


def _chuli(msg):
    """统一处理一条消息（WS 与 HTTP 共用）"""
    typ = str(msg.get("type") or "").lower()
    sid = msg.get("session_id") or "default"
    h = na_huihua(sid)
    if typ == "audio":
        b = base64.b64decode(msg.get("audio_b64") or "")
        n = h.wei_yinpin(b, sr=msg.get("sr"), ts_ms=msg.get("ts_ms"))
        TONGJI["frames_in"] += n
        return {"ok": True, "frames": n, "session_id": h.sid}
    if typ == "video":
        b = base64.b64decode(msg.get("video_b64") or "")
        if b:
            h.wei_shipin(b, ts_ms=msg.get("ts_ms"))
            TONGJI["video_in"] += 1
        return {"ok": True, "session_id": h.sid}
    if typ == "text":
        h.wei_wenben(msg.get("text"), t0_ms=msg.get("t0_ms"),
                     t1_ms=msg.get("t1_ms"), val=msg.get("valence"))
        return {"ok": True, "session_id": h.sid}
    if typ == "control":
        return {"ok": True, **h.kongzhi(msg.get("event"))}
    return {"ok": False, "error": "unknown type: %s" % typ}


# ======================================================================
# HTTP / WS
# ======================================================================
def jian_app():
    from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import JSONResponse

    @asynccontextmanager
    async def lifespan(_app):
        global LOOP, CS, JZ
        LOOP = asyncio.get_running_loop()
        import 状态预测模型 as yc
        from 实时演示 import jiazai_jiaozhun
        CS = yc.jiazai()
        JZ = jiazai_jiaozhun()
        threading.Thread(target=_sink_xiancheng, daemon=True).start()
        threading.Thread(target=_qingli_xiancheng, daemon=True).start()
        print("感知服务就绪：TCN + 代理校准已加载，音频口径 %d Hz" % PEIZHI["sr"])
        yield
        with HUIHUA_SUO:
            for h in HUIHUA.values():
                h.tingzhi()
            HUIHUA.clear()
        SINK_Q.put(None)

    app = FastAPI(title="成员一 感知服务", version="1.0", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz():
        return {"ok": True, "model_loaded": CS is not None and JZ is not None,
                "uptime_s": round(time.time() - APP_KAISHI, 1),
                "sessions": len(HUIHUA), "subscribers": len(DINGYUE),
                "audio_sr_in": PEIZHI["sr"], "sink": PEIZHI["sink"] or None,
                "stats": dict(TONGJI)}

    @app.get("/sessions")
    async def sessions():
        return {"sessions": [h.zhuangtai_jianbao() for h in list(HUIHUA.values())]}

    @app.get("/state")
    async def state(session_id: str = ""):
        with HUIHUA_SUO:
            hs = list(HUIHUA.values())
        h = HUIHUA.get(session_id) if session_id else (
            max(hs, key=lambda x: x.gengxin_shi) if hs else None)
        if h is None:
            return JSONResponse({"ready": False, "error": "no session"}, status_code=404)
        if h.dangqian is None:
            return {"ready": False, "session_id": h.sid, "frames": h.zhen,
                    "need_frames": PEIZHI["zuishao"], "paused": h.paused}
        return h.dangqian

    @app.post("/perceive")
    async def perceive(req: Request):
        body = await req.json()
        items = body if isinstance(body, list) else [body]
        out = [_chuli(m) for m in items]
        return {"ok": True, "results": out}

    @app.post("/text")
    async def text(req: Request):
        m = await req.json()
        m["type"] = "text"
        return _chuli(m)

    @app.post("/control")
    async def control(req: Request):
        m = await req.json()
        m["type"] = "control"
        return _chuli(m)

    @app.websocket("/ws/perceive")
    async def ws_perceive(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except Exception:
                    await ws.send_json({"ok": False, "error": "bad json"})
                    continue
                if isinstance(msg, list):
                    for m in msg:
                        _chuli(m)
                else:
                    r = _chuli(msg)
                    if str(msg.get("type")) == "control":
                        await ws.send_json(r)
        except WebSocketDisconnect:
            pass
        except Exception:
            pass

    @app.websocket("/ws/state")
    async def ws_state(ws: WebSocket):
        await ws.accept()
        filt = ws.query_params.get("session_id") or None
        item = (ws, filt)
        DINGYUE.add(item)
        try:
            await ws.send_json({"ok": True, "subscribed": filt or "all"})
            while True:
                await ws.receive_text()          # 心跳/忽略
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            DINGYUE.discard(item)

    return app


def main():
    ap = argparse.ArgumentParser(description="成员一 感知服务")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--sink", default="", help="成员三接收地址，如 http://127.0.0.1:8300/state")
    ap.add_argument("--sr", type=int, default=SHANGYOU_SR, help="上游音频采样率，默认 16000")
    ap.add_argument("--idle_timeout", type=float, default=120.0)
    ap.add_argument("--max_sessions", type=int, default=8)
    ap.add_argument("--hz", type=float, default=5.0, help="推送频率，默认 5 Hz")
    ap.add_argument("--chuang", type=int, default=200, help="滑窗帧数")
    ap.add_argument("--zuishao", type=int, default=50, help="预热帧数")
    a = ap.parse_args()
    PEIZHI.update({"sink": a.sink, "sr": a.sr, "idle": a.idle_timeout,
                   "max_sessions": a.max_sessions, "hz": a.hz,
                   "chuang": a.chuang, "zuishao": a.zuishao})
    os.makedirs(SHUCHU, exist_ok=True)
    import uvicorn
    print("监听 http://%s:%d  （/healthz 探活，/ws/perceive 收帧，/ws/state 推送）"
          % (a.host, a.port))
    if a.sink:
        print("推送目标（成员三）：%s" % a.sink)
    uvicorn.run(jian_app(), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()