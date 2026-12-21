# -*- coding: utf-8 -*-
"""成员一 数据读取组：dulian / duyinpin / dubiaoqian / zhuanwenben"""
import os
import sys
import wave
import numpy as np

from 路径常量 import (T, FPS, SR, SPF, TRAIN, VAL, YILAI, CACHE,
                      juese_zhuan_person, lingyige_juese)

_WHISPER = None


def real_names(path):
    """列目录，过滤 macOS 的 ._ 影子文件和 .DS_Store"""
    return [x for x in sorted(os.listdir(path))
            if not x.startswith("._") and x != ".DS_Store"]


# ---------------- 目录遍历 ----------------
def liechu_sessions(root, ds="NoXI"):
    """列出某数据集下的全部 session 名"""
    p = os.path.join(root, "Emotion", ds)
    if not os.path.isdir(p):
        return []
    return [x for x in real_names(p) if os.path.isdir(os.path.join(p, x))]


def liechu_clips(root, ds, sess, role):
    """列出该 session 该角色的全部段号（以 3D_FV 为准，去掉 _full）"""
    p = os.path.join(root, "3D_FV_files", ds, sess, role)
    if not os.path.isdir(p):
        return []
    segs = [f[:-4] for f in real_names(p)
            if f.endswith(".npy") and not f.endswith("_full.npy")]
    return sorted(segs, key=lambda s: int(s) if s.isdigit() else 0)


def p_lian(root, ds, sess, role, seg):
    return os.path.join(root, "3D_FV_files", ds, sess, role, "%s.npy" % seg)


def p_yin(root, ds, sess, role, seg):
    return os.path.join(root, "Audio_files", ds, sess, role, "%s.wav" % seg)


def p_biaoqian(root, ds, sess, person, seg):
    return os.path.join(root, "Emotion", ds, sess, person, "%s.csv" % seg)


# ---------------- 读取 ----------------
def dulian(path, t=T):
    """读取 3DMM 脸部参数 -> (750, 58) float32；多出的第 751 帧截掉"""
    a = np.load(path).astype(np.float32)
    return a.reshape(a.shape[0], -1)[:t]


def duyinpin(path, t=T):
    """读取 wav 并切成逐帧 -> ((750, 1764, 2) float32, sr)"""
    with wave.open(path, "rb") as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    x = x.reshape(-1, ch)
    spf = int(round(sr / float(FPS)))
    need = t * spf
    if x.shape[0] < need:
        x = np.pad(x, ((0, need - x.shape[0]), (0, 0)))
    return x[:need].reshape(t, spf, ch), sr


def dubiaoqian(path, t=T):
    """读取 25 维逐帧表情标签 -> (750, 25) float32；第 1 行是表头，跳过"""
    y = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2).astype(np.float32)
    return y[:t]


# ---------------- 文本转写（需 faster-whisper） ----------------
def _du16k(wav_path):
    """读 wav 并重采样成 16kHz 单声道 float32（faster-whisper 直接吃 numpy）"""
    with wave.open(wav_path, "rb") as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    x = x.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        g = np.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def _qu_whisper(model_size="tiny"):
    global _WHISPER
    if _WHISPER is None:
        if YILAI not in sys.path:
            sys.path.insert(0, YILAI)
        # 转写直接喂 numpy，不经过 PyAV 解码；av 没装时给个占位模块让 import 通过
        if "av" not in sys.modules:
            try:
                import av  # noqa: F401
            except Exception:
                import types
                sys.modules["av"] = types.ModuleType("av")
        from faster_whisper import WhisperModel
        local = os.path.join(CACHE, "whisper_tiny")
        m = local if os.path.isfile(os.path.join(local, "model.bin")) else model_size
        _WHISPER = WhisperModel(m, device="cpu", compute_type="int8")
    return _WHISPER


def zhuanwenben(wav_path, model_size="tiny"):
    """用现成的 faster-whisper 模型转写 wav -> [(t0, t1, 词)]，失败返回 None"""
    try:
        m = _qu_whisper(model_size)
    except Exception as e:  # 模型没装/没下载，不阻断主流程
        print("  [zhuanwenben] faster-whisper 不可用:", repr(e))
        return None
    try:
        x16 = _du16k(wav_path)
        segs, info = m.transcribe(x16, word_timestamps=True, vad_filter=False)
        ci = []
        for s in segs:
            for w in (s.words or []):
                ci.append((round(float(w.start), 3), round(float(w.end), 3), w.word.strip()))
        return ci
    except Exception as e:
        print("  [zhuanwenben] 转写失败:", repr(e))
        return None
