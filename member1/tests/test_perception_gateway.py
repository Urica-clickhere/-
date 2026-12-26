# -*- coding: utf-8 -*-
"""成员一 感知网关单测（协议 v1.1 第 6.1 / 8 节）

覆盖：/health 字段、DialogueEvent schema 422、event_id 幂等、视频帧校验/413、
WS start/ack/非法会话 1008/非法文本 1003、成员三不可达降级、隐私原文不外泄、
PerceptionState 必填字段与 500ms 推送节奏。

运行（本目录下，Python312）：
    python -m unittest discover -s tests -v
"""
import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

GEN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GATEWAY_PORT = 8797
M3_PORT = 8798
BASE = "http://127.0.0.1:%d" % GATEWAY_PORT
M3_URL = "http://127.0.0.1:%d/api/perception/state" % M3_PORT
LOG_LU = os.path.join(GEN, "输出", "网关测试日志.txt")

M3_SHOU = []            # 成员三 stub 收到的 PerceptionState
M3_SUO = threading.Lock()


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class M3Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            obj = json.loads(self.rfile.read(n))
            with M3_SUO:
                M3_SHOU.append(obj)
        except Exception:
            pass
        body = b'{"ok":true,"duplicate":false}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class M3Stub:
    def __init__(self):
        self.srv = None
        self.th = None

    def start(self):
        ThreadingHTTPServer.allow_reuse_address = True
        self.srv = ThreadingHTTPServer(("127.0.0.1", M3_PORT), M3Handler)
        self.th = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.th.start()

    def stop(self):
        if self.srv:
            self.srv.shutdown()
            self.srv.server_close()
            self.srv = None


def http_post(path, obj):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(obj, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def http_get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return r.status, json.loads(r.read())


def duan_event(sid, eid, tid, **kw):
    m = {"schema_version": "1.0", "event_id": eid, "session_id": sid,
         "turn_id": tid, "text": "我最近总是一个人在家", "start_ms": 0,
         "end_ms": 1800, "words": [], "text_valence": -0.28,
         "text_intensity": 0.62, "intent": "listen", "risk": [],
         "privacy_level": "normal", "reply": "听您这么说，心里一定有些空落落的。",
         "is_final": True, "timestamp": utc_now()}
    m.update(kw)
    return m


def zaoyin_zhen(n=300, sr=16000):
    """n 个 640B PCM16 帧：半秒 440Hz 语音状正弦 + 半秒静音交替"""
    out = []
    t = np.arange(sr // 2, dtype=np.float32) / sr
    bo = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    jing = np.zeros(sr // 2, np.float32)
    mei = sr * 20 // 1000                       # 每帧 320 点
    for i in range(n):
        seg = bo if (i // 25) % 2 == 0 else jing
        k = (i * mei) % len(seg)
        x = seg[k:k + mei] if k + mei <= len(seg) else np.concatenate(
            [seg[k:], seg[:k + mei - len(seg)]])
        out.append((x * 32767).astype("<i2").tobytes())
    return out


def zaoyin_jpeg(w=640, h=480):
    import cv2
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :, 0] = np.linspace(40, 200, w, dtype=np.uint8)[None, :]
    img[:, :, 1] = np.linspace(30, 160, h, dtype=np.uint8)[:, None]
    cv2.rectangle(img, (w // 3, h // 4), (2 * w // 3, 3 * h // 4), (200, 180, 160), -1)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return buf.tobytes(), w, h


def frame_body(sid, seq, img, w, h):
    import base64
    return {"source": "member5", "session_id": sid, "seq": seq,
            "captured_at": utc_now(), "width": w, "height": h,
            "mime": "image/jpeg", "image_base64": base64.b64encode(img).decode(),
            "quality": {"brightness": 95.0, "sharpness": 179.1,
                        "face_present": False, "client_fps": 2.0, "warnings": []}}


class GatewayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stub = M3Stub()
        cls.stub.start()
        os.makedirs(os.path.join(GEN, "输出"), exist_ok=True)
        cls.logf = open(LOG_LU, "w", encoding="utf-8")
        cls.proc = subprocess.Popen(
            [sys.executable, os.path.join(GEN, "run_perception.py"),
             "--port", str(GATEWAY_PORT), "--m3-url", M3_URL,
             "--emit-ms", "500", "--no-browser"],
            cwd=GEN, stdout=cls.logf, stderr=subprocess.STDOUT)
        deadline = time.time() + 40
        cls.ready = False
        while time.time() < deadline:
            try:
                _, h = http_get("/health")
                if h.get("ready"):
                    cls.ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if not cls.ready:
            raise RuntimeError("网关 40 秒内未就绪，见 %s" % LOG_LU)

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=10)
        except Exception:
            cls.proc.kill()
        cls.logf.close()
        cls.stub.stop()

    # ---------------- 健康 / 配置 ----------------
    def test_health(self):
        s, h = http_get("/health")
        self.assertEqual(s, 200)
        self.assertEqual(h["schema_version"], "1.0")
        self.assertTrue(h["ready"])
        self.assertIn("app", h)
        self.assertIn("version", h)
        self.assertTrue(h["m3_perception_configured"])
        self.assertIn("dependencies", h)
        self.assertIn("member3", h["dependencies"])

    def test_config(self):
        s, c = http_get("/api/config")
        self.assertEqual(s, 200)
        self.assertEqual(c["port"], GATEWAY_PORT)
        self.assertEqual(c["emit_ms"], 500)
        self.assertEqual(c["sr_in"], 16000)

    # ---------------- DialogueEvent ----------------
    def test_dialogue_ok_duplicate(self):
        sid = "dlg-ok"
        m = duan_event(sid, "evt-dup-0001", "turn-0001")
        s, r = http_post("/api/dialogue-text", m)
        self.assertEqual(s, 200)
        self.assertTrue(r["ok"])
        self.assertFalse(r["duplicate"])
        s, r = http_post("/api/dialogue-text", m)      # 同 event_id 重试
        self.assertEqual(s, 200)
        self.assertTrue(r["duplicate"])

    def test_dialogue_422(self):
        anli = [
            (duan_event("dlg-bad", "e1", None), "invalid_turn_id"),
            (duan_event("dlg-bad", "e2", "t1", schema_version="2.0"),
             "unsupported_schema_version"),
            (duan_event("dlg-bad", "e3", "t1", intent="normal"), "invalid_schema"),
            (duan_event("dlg-bad", "e4", "t1", privacy_level="protected"),
             "invalid_schema"),                        # protected 必须 text=null
            (duan_event("dlg-bad", None, "t1"), "invalid_schema"),
            (duan_event("bad sid!", "e6", "t1"), "invalid_session_id"),
            (duan_event("dlg-bad", "e7", "t1", is_final=False), "invalid_schema"),
            (duan_event("dlg-bad", "e8", "t1", risk=["unknown"]), "invalid_schema"),
        ]
        for m, code in anli:
            s, r = http_post("/api/dialogue-text", m)
            self.assertEqual(s, 422, m)
            self.assertFalse(r["ok"])
            self.assertEqual(r["error"]["code"], code, m)
            self.assertIn("retryable", r["error"])

    def test_dialogue_protected_ok(self):
        sid = "dlg-priv"
        m = duan_event(sid, "evt-priv-01", "turn-p1", privacy_level="protected",
                       text=None, text_valence=None, text_intensity=None, words=[])
        s, r = http_post("/api/dialogue-text", m)
        self.assertEqual(s, 200)
        self.assertFalse(r["duplicate"])

    # ---------------- 视频帧 ----------------
    def test_video_ok(self):
        img, w, h = zaoyin_jpeg()
        s, r = http_post("/perception/frames", frame_body("vid-ok", 1, img, w, h))
        self.assertEqual(s, 200)
        self.assertTrue(r["ok"])
        self.assertTrue(r["accepted"])
        self.assertEqual(r["seq"], 1)

    def test_video_422(self):
        img, w, h = zaoyin_jpeg()
        b = frame_body("vid-bad", 1, img, w, h)
        s, r = http_post("/perception/frames", {**b, "width": w + 1})
        self.assertEqual(s, 422)
        self.assertEqual(r["error"]["code"], "invalid_schema")
        s, r = http_post("/perception/frames", {**b, "mime": "image/png"})
        self.assertEqual(s, 422)
        s, r = http_post("/perception/frames", {**b, "image_base64": "!!!not-b64"})
        self.assertEqual(s, 422)

    def test_video_413(self):
        da = os.urandom(1024 * 1024 + 1)
        import base64
        b = frame_body("vid-big", 1, da, 640, 480)
        b["image_base64"] = base64.b64encode(da).decode()
        s, r = http_post("/perception/frames", b)
        self.assertEqual(s, 413)
        self.assertEqual(r["error"]["code"], "payload_too_large")

    # ---------------- 音频 WS ----------------
    def test_ws_ack(self):
        from websockets.sync.client import connect
        uri = "ws://127.0.0.1:%d/ws/perception?session_id=ws-ack" % GATEWAY_PORT
        with connect(uri, open_timeout=10) as ws:
            ws.send(json.dumps({"type": "start", "schema_version": "1.0",
                                "session_id": "ws-ack", "sample_rate": 16000,
                                "channels": 1, "format": "pcm_s16le",
                                "frame_ms": 20, "started_at": utc_now()}))
            ws.send(os.urandom(640))
            a = json.loads(ws.recv(timeout=10))
            self.assertEqual(a["type"], "ack")
            self.assertEqual(a["seq"], 0)
            self.assertTrue(a["accepted"])
            ws.send(os.urandom(320))               # 非法帧长
            a = json.loads(ws.recv(timeout=10))
            self.assertFalse(a["accepted"])
            self.assertEqual(a["reason"], "invalid_frame_length")
            ws.send("stop")
            a = json.loads(ws.recv(timeout=10))
            self.assertEqual(a["type"], "stop")

    def test_ws_1008(self):
        from websockets.sync.client import connect
        from websockets.exceptions import ConnectionClosed
        uri = "ws://127.0.0.1:%d/ws/perception?session_id=bad%%20sid" % GATEWAY_PORT
        with connect(uri, open_timeout=10) as ws:
            with self.assertRaises(ConnectionClosed) as cx:
                ws.recv(timeout=10)
            self.assertEqual(cx.exception.rcvd.code, 1008)

    def test_ws_1003(self):
        from websockets.sync.client import connect
        from websockets.exceptions import ConnectionClosed
        uri = "ws://127.0.0.1:%d/ws/perception?session_id=ws-badtext" % GATEWAY_PORT
        with connect(uri, open_timeout=10) as ws:
            ws.send("hello not start")
            code = None
            try:
                while True:
                    ws.recv(timeout=10)
            except ConnectionClosed as e:
                code = e.rcvd.code if e.rcvd else None
            self.assertEqual(code, 1003)

    # ---------------- 推送成员三 ----------------
    def test_push_and_fields(self):
        from websockets.sync.client import connect
        sid = "push-sess"
        uri = "ws://127.0.0.1:%d/ws/perception?session_id=%s" % (GATEWAY_PORT, sid)
        img, w, h = zaoyin_jpeg()
        with connect(uri, open_timeout=10) as ws:
            ws.send(json.dumps({"type": "start", "schema_version": "1.0",
                                "session_id": sid, "sample_rate": 16000,
                                "channels": 1, "format": "pcm_s16le",
                                "frame_ms": 20, "started_at": utc_now()}))
            for b in zaoyin_zhen(300):             # 6 秒音频，突发喂入
                ws.send(b)
            for i in range(3):
                s, r = http_post("/perception/frames", frame_body(sid, i, img, w, h))
                self.assertEqual(s, 200)
            s, r = http_post("/api/dialogue-text",
                             duan_event(sid, "evt-push-01", "turn-push-1"))
            self.assertEqual(s, 200)
            # 等预热完成（50 帧 = 2 秒）后收到 ready=true
            deadline = time.time() + 25
            zhuang = []
            while time.time() < deadline:
                with M3_SUO:
                    zhuang = [x for x in M3_SHOU if x.get("session_id") == sid]
                if any(x.get("ready") for x in zhuang) and len(zhuang) >= 5:
                    break
                time.sleep(0.5)
        self.assertTrue(any(x.get("ready") for x in zhuang), "未收到 ready=true 状态")
        self.assertGreaterEqual(len(zhuang), 5)
        bitian = {"schema_version", "source", "event_id", "session_id", "window_id",
                  "ready", "t_ms", "face_present", "face_mood", "posture", "voice",
                  "state", "conflict", "willingness", "decision", "confidence",
                  "timestamp"}
        wids = set()
        for x in zhuang:
            self.assertTrue(bitian.issubset(x.keys()), x.keys())
            self.assertEqual(x["schema_version"], "1.0")
            self.assertEqual(x["source"], "member1")
            self.assertTrue(x["window_id"].startswith(sid + ":w-"))
            self.assertNotIn(x["window_id"], wids)
            wids.add(x["window_id"])
            self.assertIn(x["face_mood"],
                          {"sad", "low", "flat", "neutral_low", "neutral",
                           "happy", "unknown"})
            self.assertIn(x["posture"],
                          {"head_down", "slumped", "averted", "upright", "unknown"})
            self.assertIn(x["willingness"]["level"], {"low", "medium", "high"})
            self.assertGreaterEqual(x["t_ms"], 0)
            self.assertTrue(x["timestamp"].endswith("Z"))
            self.assertEqual(set(x["voice"]),
                             {"speech_rate_wpm", "pause_ratio", "energy"})
            self.assertIn("score", x["conflict"])
            self.assertIn("evidence", x["conflict"])
        # 推送节奏：相邻间隔中位数 ≈ 0.5s
        ts = [datetime.fromisoformat(x["timestamp"].replace("Z", "+00:00")).timestamp()
              for x in zhuang]
        jian = np.diff(sorted(ts))
        self.assertGreater(float(np.median(jian)), 0.3)
        self.assertLess(float(np.median(jian)), 0.8)
        # turn_id 透传
        self.assertTrue(any(x.get("turn_id") == "turn-push-1" for x in zhuang))

    def test_m3_down_degrade(self):
        from websockets.sync.client import connect
        self.stub.stop()
        try:
            _, h0 = http_get("/health")
            fail0 = h0["stats"]["m3_fail"]
            uri = "ws://127.0.0.1:%d/ws/perception?session_id=m3-down" % GATEWAY_PORT
            with connect(uri, open_timeout=10) as ws:
                ws.send(json.dumps({"type": "start", "schema_version": "1.0",
                                    "session_id": "m3-down", "sample_rate": 16000,
                                    "channels": 1, "format": "pcm_s16le",
                                    "frame_ms": 20, "started_at": utc_now()}))
                for b in zaoyin_zhen(40):
                    ws.send(b)
            time.sleep(2.0)
            s, h = http_get("/health")
            self.assertEqual(s, 200)
            self.assertTrue(h["ready"])            # 本模块仍能处理请求
            self.assertGreater(h["stats"]["m3_fail"], fail0)
            self.assertFalse(h["dependencies"]["member3"]["reachable"])
        finally:
            self.stub.start()

    def test_privacy_no_leak(self):
        sid = "priv-leak"
        biaoji = "隐私测试原文甲乙丙丁"
        s, r = http_post("/api/dialogue-text",
                         duan_event(sid, "evt-leak-01", "turn-leak-1", text=biaoji))
        self.assertEqual(s, 200)
        time.sleep(1.2)                            # 等一轮推送
        s, zt = http_get("/api/state?session_id=" + sid)
        self.assertNotIn(biaoji, json.dumps(zt, ensure_ascii=False))
        with open(LOG_LU, "r", encoding="utf-8", errors="ignore") as f:
            self.assertNotIn(biaoji, f.read())


if __name__ == "__main__":
    unittest.main(verbosity=2)