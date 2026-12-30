# -*- coding: utf-8 -*-
"""成员一 感知网关 —— 按《A22 五人通用对接协议 v1.1》实现（只新增本目录适配层）

    成员五 ──POST /perception/frames──▶ 视频帧（JPEG base64，≤1MiB）
    成员五 ──WS   /ws/perception──────▶ 音频帧（start JSON + 640B PCM16LE/20ms）
    成员二 ──POST /api/dialogue-text──▶ DialogueEvent（文本/意图/风险，幂等）
    本网关 ──POST A22_M3_PERCEPTION_URL─▶ 成员三 PerceptionState（每 500ms 一条）

协议要点（v1.1）：
  * 端口 8780（A22_PERCEPTION_HOST / A22_PERCEPTION_PORT）；
  * 不开麦克风/摄像头，只消费成员五送来的帧；原始音视频/用户原文不落盘、不写日志；
  * 新增内部接口统一错误结构 {"ok":false,"error":{"code","message","retryable"}}；
  * DialogueEvent 按 event_id 传输层幂等，重复返回 200 + duplicate:true；
  * PerceptionState 每 A22_PERCEPTION_EMIT_MS=500ms 发一条（状态不变也发），
    失败重试 1 次、只记计数，不阻塞感知；模型未就绪发 ready=false 安全默认值；
  * /health 带 app/version/schema_version/ready，dependencies 与 *_configured 分列。

核心推理复用（不修改）：状态预测模型 / 代理校准 / 状态输出 / 矛盾检测 / 意愿判断 / 实时演示；
帧适配复用本目录 流式感知.py（16k/20ms -> 44.1k/40ms，25fps 帧钟，断流走静音帧）。

启动：python run_perception.py --no-browser   （默认 127.0.0.1:8780）
"""
import base64
import json
import os
import queue
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import numpy as np

from 路径常量 import AU_MINGZI, BIAOQING_MINGZI, FPS
from 流式感知 import Huihua, SHANGYOU_SR

VERSION = "1.1.0"
SCHEMA = "1.0"
APP_NAME = "member1-perception-gateway"

# ---------------------------------------------------------------- 配置
def _env_int(name, moren):
    try:
        return int(os.environ.get(name, "") or moren)
    except ValueError:
        return moren


PEIZHI = {
    "host": os.environ.get("A22_PERCEPTION_HOST", "127.0.0.1"),
    "port": _env_int("A22_PERCEPTION_PORT", 8780),
    "m3_url": os.environ.get("A22_M3_PERCEPTION_URL",
                           "http://127.0.0.1:8781/api/perception/state"),
    "m2_url": os.environ.get("A22_M2_PERCEPTION_URL", ""),       # 可选，默认关
    "emit_ms": _env_int("A22_PERCEPTION_EMIT_MS", 500),
    "sr_in": SHANGYOU_SR,          # v1.1 基线 16kHz；start 消息可协商 44100
    "frame_ms": 20,
    "chuang": 200,                 # 滑窗帧数（8 秒）
    "zuishao": 50,                 # 预热帧数（2 秒），不足 ready=false
    "idle_s": 120.0,
    "max_sessions": 8,
    "max_img_bytes": 1024 * 1024,          # 解码后图片 ≤1MiB
    "max_body_bytes": 2 * 1024 * 1024,     # 请求体护栏（base64 膨胀后）
    "max_side": 640,                       # 视频最长边 ≤640（协议 2.2）
    "http_timeout": 2.0,
    "m3_retries": 1,                       # 协议 6.1：重试 1 次
}

SID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
TURN_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
INTENTS = {"listen", "family", "joy", "wait", "privacy"}      # 闭集，无 normal
RISKS = {"credential", "identity", "payment", "number", "year"}
MOODS = {"sad", "low", "flat", "neutral_low", "neutral", "happy", "unknown"}
POSTURES = {"head_down", "slumped", "averted", "upright", "unknown"}
DANG_LEVEL = {"只做安全确认": "low", "先短句试探": "medium", "可主动搭话": "high"}

HUIHUA = {}                     # session_id -> HuihuaXin
HUIHUA_SUO = threading.Lock()
SINK_Q = queue.Queue(maxsize=128)
STOP = threading.Event()
CS = None                       # 共享 TCN 权重
JZ = None                       # 共享代理校准
APP_KAISHI = time.time()
TONGJI = {"audio_frames": 0, "invalid_frames": 0, "video_frames": 0,
          "dialogue_events": 0, "duplicate_events": 0, "emit": 0,
          "m3_ok": 0, "m3_fail": 0, "m2_ok": 0, "m2_fail": 0, "drop": 0,
          "last_m3_ok": None}


# ---------------------------------------------------------------- 小工具
def utc_iso(ms=None):
    t = datetime.fromtimestamp((ms if ms is not None else time.time() * 1000) / 1000.0,
                               tz=timezone.utc)
    return t.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def iso_ms(s):
    """ISO8601（Z 或 +00:00）-> epoch 毫秒；解析失败抛 ValueError"""
    return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp() * 1000.0


def cuowu(code, message, retryable=False, status=422):
    from fastapi.responses import JSONResponse
    return JSONResponse({"ok": False,
                         "error": {"code": code, "message": message,
                                   "retryable": retryable}}, status_code=status)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# ---------------------------------------------------------------- 会话
class HuihuaXin:
    """协议会话包装：核心 Huihua + 协议要求的元数据（不存用户原文）"""

    def __init__(self, sid, started_ms=None):
        self.sid = sid
        self.h = Huihua(sid, sr_in=PEIZHI["sr_in"], cb=None,
                        chuang=PEIZHI["chuang"], zuishao=PEIZHI["zuishao"],
                        cs=CS, jz=JZ).qidong()
        self.started_ms = float(started_ms if started_ms is not None else time.time() * 1000)
        self.sr_in = PEIZHI["sr_in"]
        self.turn_id = None
        self.text_chars = 0          # 只存字数，不存原文（隐私 2.7）
        self.text_dur_ms = None
        self.seen = OrderedDict()    # event_id 幂等（最近 1024 条）
        self.win_n = 0
        self.last_state = None
        self.rms = deque(maxlen=250)
        self.audio_n = 0
        self.video_n = 0
        self.invalid_n = 0
        self.gengxin = time.time()

    def jian_event(self, event_id):
        if event_id in self.seen:
            return True
        self.seen[event_id] = None
        while len(self.seen) > 1024:
            self.seen.popitem(last=False)
        return False

    def jianbao(self):
        return {"session_id": self.sid, "frames": self.h.zhen,
                "ready": self.h.dangqian is not None, "turn_id": self.turn_id,
                "audio_frames": self.audio_n, "video_frames": self.video_n,
                "invalid_frames": self.invalid_n, "sr_in": self.sr_in,
                "idle_s": round(time.time() - self.gengxin, 1)}


def na_huihua(sid, started_ms=None):
    with HUIHUA_SUO:
        hx = HUIHUA.get(sid)
        if hx is not None and not hx.h.ended:
            return hx
        if len(HUIHUA) >= PEIZHI["max_sessions"]:
            lao = min(HUIHUA.values(), key=lambda x: x.gengxin)
            lao.h.tingzhi()
            HUIHUA.pop(lao.sid, None)
        hx = HuihuaXin(sid, started_ms)
        HUIHUA[sid] = hx
        return hx


# ---------------------------------------------------------------- 字段映射
def moods_map(state, face_present):
    """25 维状态 -> 协议 face_mood 枚举（启发式规则，书面固定，便于队友复核）"""
    if not face_present:
        return "unknown"
    ex = state.get("expr") or {}
    v = float(state.get("valence", 0.0))
    a = float(state.get("arousal", 0.0))
    if ex.get("Happy", 0) >= 0.45 and v > 0.10:
        return "happy"
    if ex.get("Sad", 0) >= 0.40 or v <= -0.35:
        return "sad"
    if a <= -0.25 and v < 0:
        return "low"
    if max(ex.values(), default=0.0) < 0.35:
        return "flat"
    if v < -0.05:
        return "neutral_low"
    return "neutral"


def posture_map(f58, face_present):
    """58 维代理的后 6 维头姿 -> 协议 posture 枚举。
    pitch>=15° 低头；|yaw|>=25° 或 |roll|>=20° 侧转；否则端正。
    slumped（驼背）无法从人脸框判出，本 gateway 不输出该值。"""
    if not face_present:
        return "unknown"
    pitch, yaw, roll = float(f58[52]), float(f58[53]), float(f58[54])
    if pitch >= 15.0:
        return "head_down"
    if abs(yaw) >= 25.0 or abs(roll) >= 20.0:
        return "averted"
    return "upright"


def build_state(hx):
    """按协议 4.6 打包 PerceptionState（必填字段齐全；未就绪给安全默认值）"""
    now_ms = time.time() * 1000
    hx.win_n += 1
    dq = hx.h.dangqian
    ready = bool(CS is not None and JZ is not None and dq is not None)
    obj = {
        "schema_version": SCHEMA,
        "source": "member1",
        "event_id": uuid.uuid4().hex,
        "session_id": hx.sid,
        "turn_id": hx.turn_id,
        "window_id": "%s:w-%05d" % (hx.sid, hx.win_n),
        "ready": ready,
        "t_ms": max(0, int(now_ms - hx.started_ms)),
        "timestamp": utc_iso(),
    }
    if ready:
        with hx.h.suo:
            f58 = hx.h.f58.copy()
        face_present = bool(dq["face_ok"]) if hx.video_n > 0 else None
        b_yin = list(hx.h.yuce.b_yin_ok)[-250:]
        pause_ratio = round(1.0 - float(np.mean(b_yin)), 3) if b_yin else None
        rms = list(hx.rms)[-250:]
        energy = round(min(1.0, float(np.mean(rms)) / 0.25), 3) if rms else None
        # words 恒空（协议 4.5）：按文本字数 / 本轮音频时长估算，中文按字计
        wpm = None
        if hx.text_chars > 0 and hx.text_dur_ms and hx.text_dur_ms > 0:
            wpm = round(hx.text_chars * 60000.0 / hx.text_dur_ms, 1)
        obj.update({
            "face_present": face_present,
            "face_mood": moods_map(dq["state"], face_present),
            "posture": posture_map(f58, face_present),
            "voice": {"speech_rate_wpm": wpm, "pause_ratio": pause_ratio,
                      "energy": energy},
            "state": dq["state"],
            "conflict": dq["conflict"],
            "willingness": {"score": dq["willingness"]["score"],
                            "level": DANG_LEVEL.get(dq["decision"], "medium")},
            "decision": dq["decision"],
            "confidence": dq["confidence"],
        })
    else:
        obj.update({
            "face_present": None,
            "face_mood": "unknown",
            "posture": "unknown",
            "voice": {"speech_rate_wpm": None, "pause_ratio": None, "energy": None},
            "state": {"au": {}, "valence": 0.0, "arousal": 0.0,
                      "expr": {k: 0.0 for k in BIAOQING_MINGZI}},
            "conflict": {"score": None, "evidence": []},
            "willingness": {"score": 0.0, "level": "medium"},
            "decision": "只做安全确认",
            "confidence": 0.0,
        })
    return obj


# ---------------------------------------------------------------- 推送成员三
def _post(url, obj, timeout):
    req = urllib.request.Request(
        url, data=json.dumps(obj, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        r.read()
        return r.status


def _sink_xiancheng():
    """独立线程 POST；失败只计数，绝不阻塞感知（协议 4.6 / 6.1）"""
    while not STOP.is_set():
        try:
            obj = SINK_Q.get(timeout=0.5)
        except queue.Empty:
            continue
        if obj is None:
            return
        m3 = PEIZHI["m3_url"]
        if m3:
            ok = False
            for i in range(1 + PEIZHI["m3_retries"]):
                try:
                    _post(m3, obj, PEIZHI["http_timeout"])
                    ok = True
                    break
                except urllib.error.HTTPError as e:
                    if e.code in (409, 422):      # 内容/校验问题重试无意义
                        break
                except Exception:
                    pass
            TONGJI["m3_ok" if ok else "m3_fail"] += 1
            TONGJI["last_m3_ok"] = ok
        m2 = PEIZHI["m2_url"]
        if m2:
            try:
                _post(m2, obj, PEIZHI["http_timeout"])
                TONGJI["m2_ok"] += 1
            except urllib.error.HTTPError as e:
                if e.code in (404, 503):          # 成员二未实现：忽略（附录 C.1）
                    TONGJI["m2_ok"] += 1
                else:
                    TONGJI["m2_fail"] += 1
            except Exception:
                TONGJI["m2_fail"] += 1


def _emit_xiancheng():
    """每 emit_ms 给每个会话发一条（状态不变也发，协议 4.6）"""
    mei = max(0.05, PEIZHI["emit_ms"] / 1000.0)
    next_t = time.perf_counter()
    while not STOP.is_set():
        with HUIHUA_SUO:
            hs = list(HUIHUA.values())
        for hx in hs:
            try:
                obj = build_state(hx)
                hx.last_state = obj
                TONGJI["emit"] += 1
                try:
                    SINK_Q.put_nowait(obj)
                except queue.Full:
                    try:
                        SINK_Q.get_nowait()       # 丢最旧，保最新
                        TONGJI["drop"] += 1
                        SINK_Q.put_nowait(obj)
                    except queue.Empty:
                        pass
            except Exception:
                pass                              # 打包异常不拖垮其它会话
        next_t += mei
        nap = next_t - time.perf_counter()
        if nap > 0:
            time.sleep(nap)
        else:
            next_t = time.perf_counter()


def _qingli_xiancheng():
    while not STOP.is_set():
        time.sleep(5)
        with HUIHUA_SUO:
            for sid, hx in list(HUIHUA.items()):
                if time.time() - hx.gengxin > PEIZHI["idle_s"]:
                    hx.h.tingzhi()
                    HUIHUA.pop(sid, None)


# ---------------------------------------------------------------- 校验
def jian_dialogue(m):
    """DialogueEvent 必填校验（协议 4.5）。返回 (错误码, 消息) 或 (None, None)"""
    if m.get("schema_version") != SCHEMA:
        return "unsupported_schema_version", "schema_version must be '1.0'"
    eid = m.get("event_id")
    if not isinstance(eid, str) or not (1 <= len(eid) <= 96):
        return "invalid_schema", "field 'event_id' is required (1-96 chars)"
    sid = m.get("session_id")
    if not isinstance(sid, str) or not SID_RE.match(sid):
        return "invalid_session_id", "field 'session_id' is invalid"
    tid = m.get("turn_id")
    if not isinstance(tid, str) or not TURN_RE.match(tid):
        return "invalid_turn_id", "field 'turn_id' is required (1-80 chars)"
    priv = m.get("privacy_level")
    if priv not in ("normal", "protected"):
        return "invalid_schema", "field 'privacy_level' must be normal|protected"
    text = m.get("text")
    if text is not None and not isinstance(text, str):
        return "invalid_schema", "field 'text' must be string or null"
    if priv == "protected" and text is not None:
        return "invalid_schema", "protected turn must have text=null"
    if m.get("intent") not in INTENTS:
        return "invalid_schema", "field 'intent' not in closed set"
    risk = m.get("risk")
    if not isinstance(risk, list) or any(r not in RISKS for r in risk):
        return "invalid_schema", "field 'risk' must be array of known codes"
    if m.get("is_final") is not True:
        return "invalid_schema", "field 'is_final' must be true in v1.1"
    ts = m.get("timestamp")
    try:
        iso_ms(ts)
    except Exception:
        return "invalid_schema", "field 'timestamp' must be UTC ISO8601"
    for k in ("start_ms", "end_ms"):
        v = m.get(k)
        if v is not None and not isinstance(v, int):
            return "invalid_schema", "field '%s' must be int or null" % k
    w = m.get("words")
    if w is not None and not isinstance(w, list):
        return "invalid_schema", "field 'words' must be array"
    v = m.get("text_valence")
    if v is not None and (not _is_num(v) or not (-1 <= v <= 1)):
        return "invalid_schema", "field 'text_valence' out of range"
    v = m.get("text_intensity")
    if v is not None and (not _is_num(v) or not (0 <= v <= 1)):
        return "invalid_schema", "field 'text_intensity' out of range"
    r = m.get("reply")
    if r is not None and not isinstance(r, str):
        return "invalid_schema", "field 'reply' must be string or null"
    return None, None


# ---------------------------------------------------------------- App
def jian_app(peizhi=None):
    if peizhi:
        PEIZHI.update(peizhi)
    from fastapi import FastAPI, Request, WebSocket
    from fastapi.responses import JSONResponse

    @asynccontextmanager
    async def lifespan(_app):
        global CS, JZ
        import 状态预测模型 as yc
        from 实时演示 import jiazai_jiaozhun
        CS = yc.jiazai()
        JZ = jiazai_jiaozhun()
        STOP.clear()
        for target in (_sink_xiancheng, _emit_xiancheng, _qingli_xiancheng):
            threading.Thread(target=target, daemon=True).start()
        print("感知网关就绪：%s v%s 监听 %s:%d，状态每 %dms 推 %s"
              % (APP_NAME, VERSION, PEIZHI["host"], PEIZHI["port"],
                 PEIZHI["emit_ms"], PEIZHI["m3_url"] or "(未配置)"))
        yield
        STOP.set()
        with HUIHUA_SUO:
            for hx in HUIHUA.values():
                hx.h.tingzhi()
            HUIHUA.clear()
        try:
            SINK_Q.put_nowait(None)
        except queue.Full:
            pass

    app = FastAPI(title=APP_NAME, version=VERSION, lifespan=lifespan)

    # ---------------- 健康 / 配置 / 调试 ----------------
    @app.get("/health")
    async def health():
        return {
            "app": APP_NAME, "version": VERSION, "schema_version": SCHEMA,
            "ready": CS is not None and JZ is not None,
            "uptime_s": round(time.time() - APP_KAISHI, 1),
            "sessions": len(HUIHUA),
            "m3_perception_configured": bool(PEIZHI["m3_url"]),
            "m2_perception_configured": bool(PEIZHI["m2_url"]),
            "dependencies": {"member3": {"reachable": TONGJI["last_m3_ok"]}},
            "stats": dict(TONGJI),
        }

    @app.get("/api/config")
    async def config():
        return {k: PEIZHI[k] for k in
                ("host", "port", "m3_url", "m2_url", "emit_ms", "sr_in",
                 "frame_ms", "chuang", "zuishao", "idle_s", "max_sessions",
                 "max_img_bytes", "max_side")}

    @app.get("/api/state")
    async def state(session_id: str = ""):
        with HUIHUA_SUO:
            hx = HUIHUA.get(session_id) if session_id else (
                max(HUIHUA.values(), key=lambda x: x.gengxin) if HUIHUA else None)
        if hx is None:
            return JSONResponse({"ok": False, "error": {
                "code": "session_cleared", "message": "no such session",
                "retryable": False}}, status_code=409)
        if hx.last_state is None:
            return {"ready": False, "session_id": hx.sid, "frames": hx.h.zhen,
                    "need_frames": PEIZHI["zuishao"]}
        return hx.last_state

    @app.get("/api/sessions")
    async def sessions():
        with HUIHUA_SUO:
            return {"sessions": [hx.jianbao() for hx in HUIHUA.values()]}

    # ---------------- 视频帧（成员五 -> 成员一，协议 4.3） ----------------
    @app.post("/perception/frames")
    async def frames(req: Request):
        raw = await req.body()
        if len(raw) > PEIZHI["max_body_bytes"]:
            return cuowu("payload_too_large", "request body too large", status=413)
        try:
            m = json.loads(raw)
        except Exception:
            return cuowu("bad_request", "body is not valid JSON", status=400)
        if not isinstance(m, dict):
            return cuowu("invalid_schema", "body must be a JSON object")
        sid = m.get("session_id")
        if not isinstance(sid, str) or not SID_RE.match(sid):
            return cuowu("invalid_session_id", "field 'session_id' is invalid")
        seq = m.get("seq")
        if not isinstance(seq, int) or isinstance(seq, bool) or seq < 0:
            return cuowu("invalid_schema", "field 'seq' must be int >= 0")
        for k in ("source", "captured_at", "mime", "image_base64"):
            if not isinstance(m.get(k), str) or not m.get(k):
                return cuowu("invalid_schema", "field '%s' is required" % k)
        w, h = m.get("width"), m.get("height")
        if not (isinstance(w, int) and isinstance(h, int)
                and not isinstance(w, bool) and not isinstance(h, bool)
                and w > 0 and h > 0):
            return cuowu("invalid_schema", "field 'width'/'height' must be positive int")
        if m["mime"] != "image/jpeg":
            return cuowu("invalid_schema", "field 'mime' must be image/jpeg")
        try:
            cap_ms = iso_ms(m["captured_at"])
        except Exception:
            return cuowu("invalid_schema", "field 'captured_at' must be UTC ISO8601")
        try:
            img = base64.b64decode(m["image_base64"], validate=True)
        except Exception:
            return cuowu("invalid_schema", "field 'image_base64' is not valid base64")
        if len(img) > PEIZHI["max_img_bytes"]:
            return cuowu("payload_too_large", "decoded image exceeds 1 MiB", status=413)

        import cv2
        loop = __import__("asyncio").get_running_loop()

        def _jiegma():
            arr = np.frombuffer(img, np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)

        pic = await loop.run_in_executor(None, _jiegma)
        if pic is None:
            return cuowu("invalid_schema", "image is not decodable JPEG")
        hh, ww = pic.shape[:2]
        if (ww, hh) != (w, h):
            return cuowu("invalid_schema", "width/height mismatch with decoded image")
        if max(ww, hh) > PEIZHI["max_side"]:
            return cuowu("invalid_schema", "image longest side exceeds 640")
        hx = na_huihua(sid)
        hx.gengxin = time.time()
        hx.video_n += 1
        TONGJI["video_frames"] += 1
        # 与音频帧使用同一「服务端到达时刻」时钟：浏览器 captured_at 与
        # 音频 WS started_at 的时钟/启动顺序偏差会让正常帧被误判过期。
        hx.h.wei_shipin(img, ts_ms=max(0.0, time.time() * 1000 - hx.started_ms))
        return {"ok": True, "accepted": True, "seq": seq}

    # ---------------- 文本事件（成员二 -> 成员一，协议 4.5） ----------------
    @app.post("/api/dialogue-text")
    async def dialogue_text(req: Request):
        try:
            m = await req.json()
        except Exception:
            return cuowu("bad_request", "body is not valid JSON", status=400)
        if not isinstance(m, dict):
            return cuowu("invalid_schema", "body must be a JSON object")
        code, msg = jian_dialogue(m)
        if code:
            return cuowu(code, msg)
        hx = na_huihua(m["session_id"])
        hx.gengxin = time.time()
        if hx.jian_event(m["event_id"]):
            TONGJI["duplicate_events"] += 1
            return {"ok": True, "duplicate": True}
        TONGJI["dialogue_events"] += 1
        hx.turn_id = m["turn_id"]
        text = m.get("text")
        if m["privacy_level"] == "normal" and text:
            s = text.strip()
            hx.text_chars = len(s)                # 只留字数，原文即用即弃
            t0, t1 = m.get("start_ms"), m.get("end_ms")
            hx.text_dur_ms = (t1 - t0) if (t0 is not None and t1 is not None
                                           and t1 > t0) else None
            hx.h.wei_wenben(s, t0_ms=t0, t1_ms=t1, val=m.get("text_valence"))
        return {"ok": True, "duplicate": False}

    # ---------------- 音频 WS（成员五 -> 成员一，协议 4.4） ----------------
    @app.websocket("/ws/perception")
    async def ws_perception(ws: WebSocket):
        sid = ws.query_params.get("session_id") or ""
        if not SID_RE.match(sid):
            await ws.accept()
            await ws.close(code=1008)
            return
        await ws.accept()
        hx = None
        seq = 0
        frame_bytes = PEIZHI["frame_ms"] * PEIZHI["sr_in"] // 1000 * 2
        try:
            # 第一条必须是 start JSON
            first = await ws.receive()
            if first["type"] == "websocket.disconnect":
                return
            raw = first.get("text")
            try:
                st = json.loads(raw) if raw else None
            except Exception:
                st = None
            if not isinstance(st, dict) or st.get("type") != "start":
                await ws.send_json({"type": "error", "code": "invalid_schema",
                                    "message": "first message must be start"})
                await ws.close(code=1003)
                return
            if st.get("schema_version") != SCHEMA:
                await ws.send_json({"type": "error", "code": "unsupported_schema_version",
                                    "message": "schema_version must be '1.0'"})
                await ws.close(code=1003)
                return
            if st.get("session_id") != sid:
                await ws.send_json({"type": "error", "code": "invalid_session_id",
                                    "message": "session_id mismatch"})
                await ws.close(code=1008)
                return
            sr = st.get("sample_rate")
            if sr not in (16000, 44100) or st.get("channels") != 1 \
                    or st.get("format") != "pcm_s16le" or st.get("frame_ms") != 20:
                await ws.send_json({"type": "error", "code": "invalid_schema",
                                    "message": "unsupported audio format"})
                await ws.close(code=1003)
                return
            try:
                started = iso_ms(st.get("started_at"))
            except Exception:
                await ws.send_json({"type": "error", "code": "invalid_schema",
                                    "message": "started_at must be UTC ISO8601"})
                await ws.close(code=1003)
                return
            hx = na_huihua(sid, started_ms=started)
            hx.started_ms = started
            hx.sr_in = int(sr)
            frame_bytes = 20 * hx.sr_in // 1000 * 2
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if "bytes" in msg and msg["bytes"] is not None:
                    b = msg["bytes"]
                    hx.gengxin = time.time()
                    if len(b) != frame_bytes:
                        hx.invalid_n += 1
                        TONGJI["invalid_frames"] += 1
                        await ws.send_json({"type": "ack", "seq": seq,
                                            "accepted": False,
                                            "reason": "invalid_frame_length"})
                        seq += 1
                        continue
                    try:
                        ts = time.time() * 1000 - hx.started_ms
                        hx.h.wei_yinpin(b, sr=hx.sr_in, ts_ms=max(0.0, ts))
                        x = np.frombuffer(b, dtype="<i2").astype(np.float32) / 32768.0
                        hx.rms.append(float(np.sqrt((x ** 2).mean())))
                        hx.audio_n += 1
                        TONGJI["audio_frames"] += 1
                        await ws.send_json({"type": "ack", "seq": seq,
                                            "accepted": True, "reason": None})
                        seq += 1
                    except Exception as e:
                        await ws.send_json({"type": "error", "code": "decode_error",
                                            "message": type(e).__name__})
                else:
                    txt = (msg.get("text") or "").strip()
                    if txt == "stop" or txt == '{"type":"stop"}':
                        await ws.send_json({"type": "stop", "reason": "session_closed"})
                        break
                    await ws.send_json({"type": "error", "code": "invalid_schema",
                                        "message": "unknown text message"})
                    await ws.close(code=1003)
                    break
        except Exception:
            pass                                  # 断开不影响主链路（协议 4.4）

    return app


def main():
    import argparse
    ap = argparse.ArgumentParser(description="成员一 感知网关（协议 v1.1）")
    ap.add_argument("--host", default=PEIZHI["host"])
    ap.add_argument("--port", type=int, default=PEIZHI["port"])
    ap.add_argument("--no-browser", action="store_true", help="兼容协议启动命令，无浏览器可开")
    a = ap.parse_args()
    import uvicorn
    uvicorn.run(jian_app({"host": a.host, "port": a.port}),
                host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()