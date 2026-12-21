# -*- coding: utf-8 -*-
"""成员一 ASR 子任务：POST /asr 接口（二进制音频 -> JSON）

按 A22 答疑补充说明：
    POST /asr，Body 为 Binary 音频（官方用 mp3），返回 {"result": "识别文本"}，仅评测中文。

用法：
    python 语音识别服务.py --host 127.0.0.1 --port 8000 --model auto
测试：
    curl -X POST --data-binary @test.mp3 http://127.0.0.1:8000/asr
"""
import argparse
import io
import json
import os
import sys
import tempfile
import threading
import time
import wave

from 路径常量 import CACHE, YILAI

_MODEL = None
_MOXING_MING = None
_SUO = threading.Lock()


def _zhunbei_syspath():
    if YILAI not in sys.path:
        sys.path.insert(0, YILAI)
    # faster-whisper 的音频解码依赖 av（PyAV），本机已装则直接用；
    # 没装时给个占位，避免 import faster_whisper 直接失败（此时只支持 16k 单声道 wav）
    if "av" not in sys.modules:
        try:
            import av  # noqa: F401
        except Exception:
            import types
            sys.modules["av"] = types.ModuleType("av")


def _moxing_lujing(model="auto"):
    """auto: 有 whisper_small（更准）用 small，否则退回 whisper_tiny"""
    if model and model != "auto":
        if os.path.isdir(model):
            return model
        p = os.path.join(CACHE, model)
        if os.path.isdir(p):
            return p
        return model
    for name in ("whisper_small", "whisper_tiny"):
        p = os.path.join(CACHE, name)
        if os.path.isfile(os.path.join(p, "model.bin")):
            return p
    return "small"


def jiazai_moxing(model="auto"):
    """加载/复用 faster-whisper 模型（int8 CPU）"""
    global _MODEL, _MOXING_MING
    with _SUO:
        if _MODEL is None:
            _zhunbei_syspath()
            from faster_whisper import WhisperModel
            lu = _moxing_lujing(model)
            _MOXING_MING = lu
            _MODEL = WhisperModel(lu, device="cpu", compute_type="int8")
        return _MODEL


import numpy as np


def _jiedu_pcm(audio_bytes, sr_mubiao=16000):
    """把 mp3/wav 二进制解成 16k 单声道 float32（自己用 PyAV/wave，不依赖 faster-whisper 内部解码）"""
    if audio_bytes[:4] == b"RIFF":
        with wave.open(io.BytesIO(audio_bytes), "rb") as w:
            sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
            x = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
        x = x.reshape(-1, ch).mean(1)
        if sr != sr_mubiao:
            from scipy.signal import resample_poly
            g = int(np.gcd(sr, sr_mubiao))
            x = resample_poly(x, sr_mubiao // g, sr // g).astype(np.float32)
        return np.ascontiguousarray(x, np.float32)
    import av
    buf = io.BytesIO(audio_bytes)
    with av.open(buf) as c:
        rs = av.AudioResampler(format="s16", layout="mono", rate=sr_mubiao)
        zs = []
        for fr in c.decode(audio=0):
            for f2 in rs.resample(fr):
                zs.append(f2.to_ndarray().reshape(-1))
        for f2 in rs.resample(None):
            zs.append(f2.to_ndarray().reshape(-1))
    if not zs:
        raise ValueError("音频解码为空")
    return (np.concatenate(zs).astype(np.float32) / 32768.0)


def _wenben(segs):
    return "".join(s.text.strip() for s in segs).strip()


def shibie_pcm(x16, model="auto", language="zh"):
    """识别 16k 单声道 float32 numpy -> 文本"""
    m = jiazai_moxing(model)
    # 提示词固定为简体中文，避免 Whisper 输出繁体字（如「們/裡」）影响字错误率
    segs, info = m.transcribe(x16, language=language, task="transcribe",
                              beam_size=5, vad_filter=True,
                              initial_prompt="以下是普通话的对话句子，请使用简体中文转写。",
                              condition_on_previous_text=False)
    return _wenben(segs)


def shibie_wenjian(audio_lu, model="auto", language="zh"):
    """识别一个音频文件（mp3/wav 均可）-> 文本"""
    with open(audio_lu, "rb") as f:
        data = f.read()
    return shibie_pcm(_jiedu_pcm(data), model=model, language=language)


def shibie_zijie(audio_bytes, model="auto", language="zh", houzhui=".mp3"):
    """识别内存里的二进制音频（POST body）-> 文本"""
    if not audio_bytes:
        raise ValueError("空音频")
    return shibie_pcm(_jiedu_pcm(audio_bytes), model=model, language=language)


def _huifu(handler, code, obj):
    body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def qidong_fuwu(host="127.0.0.1", port=8000, model="auto"):
    """启动 ASR HTTP 服务：POST /asr，GET /healthz"""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _du(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = b""
            if n > 0:
                body = self.rfile.read(n)
            return body

        def do_GET(self):
            if self.path.rstrip("/") == "/healthz":
                _huifu(self, 200, {"status": "ok", "model": os.path.basename(str(_MOXING_MING)) if _MOXING_MING else "unloaded"})
            else:
                _huifu(self, 404, {"error": "not found"})

        def do_POST(self):
            t0 = time.time()
            if self.path.rstrip("/") != "/asr":
                _huifu(self, 404, {"error": "not found"})
                return
            try:
                body = self._du()
                text = shibie_zijie(body, model=model)
                self.log_message("POST /asr %d bytes -> %d chars %.2fs", len(body), len(text), time.time() - t0)
                _huifu(self, 200, {"result": text})
            except Exception as e:
                self.log_message("POST /asr error: %r", e)
                _huifu(self, 400, {"result": "", "error": str(e)})

        def log_message(self, fmt, *args):
            sys.stderr.write("[asr] " + (fmt % args) + "\n")

    jiazai_moxing(model)
    print("[asr] 模型已加载：%s" % _MOXING_MING, flush=True)
    srv = ThreadingHTTPServer((host, port), Handler)
    print("[asr] listening on http://%s:%d  POST /asr" % (host, port), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="auto", help="auto / whisper_tiny / whisper_small / 目录路径")
    a = ap.parse_args()
    qidong_fuwu(a.host, a.port, a.model)
