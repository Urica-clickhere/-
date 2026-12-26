# -*- coding: utf-8 -*-
"""成员一 感知服务 端到端自测（不需要其他成员在场）

模拟成员五：按 16 kHz / PCM16 / 20 ms / 640 B 发音频帧 + 官方 val 视频帧（JPEG）；
模拟成员二：中途 POST /text 给一句识别文本；
模拟成员三：订阅 /ws/state 收推送，检查契约字段、预热、推送频率、暂停/恢复。

用法（本目录下，Python312）：
    python 感知服务.py                # 终端 A
    python 感知自测.py                # 终端 B
    python 感知自测.py --spawn        # 或者一条命令：自测脚本自己拉起服务
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np

from 路径常量 import SHUCHU, VAL
from 流式感知 import SHANGYOU_SR

SR = SHANGYOU_SR
KUAI = SR * 20 // 1000            # 320 点 = 20 ms = 640 B


def _http(url, obj=None):
    if obj is None:
        with urllib.request.urlopen(url, timeout=3) as r:
            return json.loads(r.read().decode("utf-8"))
    req = urllib.request.Request(url, data=json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=3) as r:
        return json.loads(r.read().decode("utf-8"))


def _zhao_shipin():
    import glob
    cand = glob.glob(os.path.join(VAL, "Video_files", "NoXI", "*", "Expert_video", "1.mp4"))
    return cand[0] if cand else None


def _yinpin_kuai(i, shuohua):
    """造一段 20 ms PCM16：说话时是带包络的多音+噪声，静音时是极低底噪"""
    t = np.arange(KUAI, dtype=np.float32) / SR
    if shuohua:
        x = (0.18 * np.sin(2 * np.pi * 160 * t) + 0.09 * np.sin(2 * np.pi * 320 * t)
             + 0.03 * np.random.randn(KUAI))
        x *= 0.6 + 0.4 * np.sin(2 * np.pi * 3 * i * 0.02)
    else:
        x = 0.002 * np.random.randn(KUAI)
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--spawn", action="store_true", help="自己拉起服务进程")
    ap.add_argument("--video", default="", help="用作视频源的 mp4，默认取官方 val 第一段")
    ap.add_argument("--out", default=os.path.join(SHUCHU, "联调自测.json"))
    ap.add_argument("--sink_port", type=int, default=8399, help="模拟成员三的接收端口（--spawn 时启用）")
    a = ap.parse_args()
    base = "http://%s:%d" % (a.host, a.port)
    ws_base = "ws://%s:%d" % (a.host, a.port)

    # 模拟成员三：起一个只计数的 HTTP 接收端，验证 POST 推送这条路
    sink_shou = []
    sink_fuwu = None
    if a.spawn:
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class _Jieshou(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    sink_shou.append(json.loads(self.rfile.read(n).decode("utf-8")))
                except Exception:
                    pass
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args):
                pass

        sink_fuwu = HTTPServer((a.host, a.sink_port), _Jieshou)
        threading.Thread(target=sink_fuwu.serve_forever, daemon=True).start()

    fuwu = None
    if a.spawn:
        cmd = [sys.executable, "感知服务.py", "--port", str(a.port)]
        if sink_fuwu is not None:
            cmd += ["--sink", "http://%s:%d/state" % (a.host, a.sink_port)]
        fuwu = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                h = _http(base + "/healthz")
                if h.get("model_loaded"):
                    break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            print("服务没起来：请先在另一个终端运行 python 感知服务.py")
            return 1
        print("服务就绪:", json.dumps(h, ensure_ascii=False))

        from websockets.sync.client import connect
        shou = []
        stop = threading.Event()

        def _dingyue():
            try:
                with connect(ws_base + "/ws/state?session_id=zice") as ws:
                    ws.recv()
                    while not stop.is_set():
                        try:
                            shou.append(json.loads(ws.recv(timeout=0.5)))
                        except TimeoutError:
                            continue
            except Exception as e:
                print("订阅结束:", type(e).__name__)

        th = threading.Thread(target=_dingyue, daemon=True)
        th.start()
        time.sleep(0.4)

        vp = a.video or _zhao_shipin()
        cap = None
        if vp:
            import cv2
            cap = cv2.VideoCapture(vp)
            print("视频源:", vp)
        else:
            print("没找到 val 视频，仅测音频链路（face_ok 会是 false）")

        sid = "zice"
        t0 = time.time()
        n_yin = n_shi = 0
        wen_fa = False
        with connect(ws_base + "/ws/perceive") as ws:
            i = 0
            while time.time() - t0 < a.seconds:
                el = time.time() - t0
                ts = int(el * 1000)
                shuohua = el < 3.0 or (5.5 < el < 6.5)
                ws.send(json.dumps({"type": "audio", "session_id": sid, "ts_ms": ts,
                                    "sr": SR, "audio_b64": base64.b64encode(_yinpin_kuai(i, shuohua)).decode()}))
                n_yin += 1
                if cap is not None and i % 2 == 0:
                    ok, frame = cap.read()
                    if ok:
                        import cv2
                        frame = cv2.resize(frame, (640, 480))
                        ok2, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                        if ok2:
                            ws.send(json.dumps({"type": "video", "session_id": sid, "ts_ms": ts,
                                                "video_b64": base64.b64encode(buf.tobytes()).decode()}))
                            n_shi += 1
                if el > 2.4 and not wen_fa:
                    wen_fa = True
                    r = _http(base + "/text", {"session_id": sid, "text": "我最近睡不好，有点难受",
                                               "t0_ms": ts - 1500, "t1_ms": ts})
                    print("已注入识别文本:", r)
                if 4.0 < el < 4.05:
                    ws.send(json.dumps({"type": "control", "session_id": sid, "event": "endpoint"}))
                    time.sleep(0.05)
                if 5.0 < el < 5.05:
                    ws.send(json.dumps({"type": "control", "session_id": sid, "event": "resume"}))
                    time.sleep(0.05)
                i += 1
                time.sleep(0.02)
        if cap is not None:
            cap.release()
        time.sleep(0.6)
        stop.set()
        time.sleep(0.3)

        zuihou = _http(base + "/state?session_id=" + sid)
        jianbao = _http(base + "/sessions")
        # ---------- 断言 ----------
        ok_items = {}
        ok_items["收到推送"] = len(shou) > 0
        ok_items["预热后才推"] = (shou[0]["frames"] >= 50) if shou else False
        bei = {"clip", "t", "state", "conflict", "willingness", "decision",
               "session_id", "ts_ms", "confidence", "paused", "face_ok"}
        ok_items["契约字段齐全"] = all(bei.issubset(o.keys()) for o in shou) if shou else False
        ok_items["state 25 维"] = (len(shou[0]["state"]["au"]) == 15 and len(shou[0]["state"]["expr"]) == 8
                                and "valence" in shou[0]["state"] and "arousal" in shou[0]["state"]) if shou else False
        ok_items["暂停期有帧"] = any(o["paused"] for o in shou)
        ok_items["恢复后有帧"] = any(not o["paused"] for o in shou if o["ts_ms"] > 5000)
        ok_items["文本后有矛盾分"] = any(o["conflict"]["score"] is not None for o in shou)
        ok_items["有人脸帧"] = any(o["face_ok"] for o in shou)
        ok_items["意愿三档合法"] = all(o["decision"] in ("只做安全确认", "先短句试探", "可主动搭话") for o in shou) if shou else False
        dt = (shou[-1]["ts_ms"] - shou[0]["ts_ms"]) / 1000.0 if len(shou) > 1 else 0
        hz = (len(shou) - 1) / dt if dt > 0 else 0
        ok_items["推送频率约 5Hz"] = 3.0 <= hz <= 9.0
        if sink_fuwu is not None:
            ok_items["POST 推给成员三"] = len(sink_shou) > 0
            ok_items["两条路内容一致"] = (len(sink_shou) > 0 and len(shou) > 0
                                     and sink_shou[-1]["t"] >= shou[-1]["t"] - 25)

        jiegou = {
            "服务": base, "音频帧发出": n_yin, "视频帧发出": n_shi,
            "收到推送": len(shou), "实测推送Hz": round(hz, 2),
            "成员三POST收到": len(sink_shou),
            "最后一帧": zuihou, "会话简报": jianbao,
            "检查": ok_items, "全部通过": all(ok_items.values()),
        }
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(jiegou, f, ensure_ascii=False, indent=2)
        print("\n===== 自测结果 =====")
        for k, v in ok_items.items():
            print(("  [OK] " if v else "  [!!] ") + k)
        print("推送 %d 条，实测 %.2f Hz；结果写入 %s" % (len(shou), hz, a.out))
        if shou:
            o = shou[-1]
            print("样例：t=%d 意愿=%.3f 档位=%s 矛盾=%s 置信=%.3f face=%s"
                  % (o["t"], o["willingness"]["score"], o["decision"],
                     o["conflict"]["score"], o["confidence"], o["face_ok"]))
        return 0 if jiegou["全部通过"] else 2
    finally:
        if fuwu is not None:
            fuwu.terminate()
            try:
                fuwu.wait(timeout=5)
            except Exception:
                fuwu.kill()
        if sink_fuwu is not None:
            sink_fuwu.shutdown()


if __name__ == "__main__":
    sys.exit(main())