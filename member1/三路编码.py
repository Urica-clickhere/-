# -*- coding: utf-8 -*-
"""成员一 编码组：lianbianma / yinbianma / wenbianma"""
import numpy as np

from 路径常量 import T, SR
from 特征对齐 import ciduiqi

# 小词典：只够把“好词/坏词”粗分出来（法语/德语/英语常见词）。
# 正式版应换情感分类模型；这里只作为文本路的最小可运行版本。
HAOCI = {
    "bon", "bonne", "bien", "merci", "oui", "super", "content", "contente",
    "heureux", "heureuse", "génial", "genial", "parfait", "d'accord", "daccord",
    "gut", "danke", "ja", "toll", "schön", "schoen", "glücklich", "froh", "super",
    "good", "great", "thanks", "thank", "yes", "fine", "happy", "nice", "ok", "okay",
}
HUAIci = {
    "non", "pas", "jamais", "triste", "mal", "peur", "problème", "probleme",
    "difficile", "pire", "fâché", "fache", "désolé", "desole", "navré",
    "nein", "nicht", "kein", "schlecht", "traurig", "angst", "schwierig", "falsch",
    "no", "not", "never", "sad", "bad", "afraid", "problem", "difficult", "worst",
    "sorry", "angry", "pain",
}


def _qingci(w):
    return w.strip(".,!?;:\"'()[]{}<>…«»-–—_/\\").lower()


# 中文小词典（现场演示 / 联调用；训练缓存未使用文本路，加入不影响已有特征与指标）
# 判定顺序：先坏词后好词，避免“不好/睡不好”被“好”命中。
HUAICI_ZH = (
    "不舒服", "不好", "睡不好", "吃不下", "没意思", "没人", "住院", "摔倒",
    "难受", "疼", "痛", "烦", "累", "孤单", "孤独", "害怕", "担心", "焦虑",
    "失眠", "难过", "伤心", "生气", "糟", "差", "病", "药", "哭", "愁",
)
HAOCI_ZH = (
    "挺好", "很好", "好多了", "好转", "不错", "开心", "高兴", "舒服", "喜欢",
    "谢谢", "满意", "放心", "顺利", "健康", "快乐", "棒", "安心", "温暖", "好",
)


def cidian_xiaojia(w):
    """一个词/一句话 -> 词典效价 {-1, 0, +1}（中外文都支持，中文按子串匹配）"""
    s = _qingci(str(w))
    if not s:
        return 0.0
    if s in HUAIci or any(k in s for k in HUAICI_ZH):
        return -1.0
    if s in HAOCI or any(k in s for k in HAOCI_ZH):
        return 1.0
    return 0.0


def lianbianma(lian, mu=None, sd=None):
    """脸部 58 维标准化：给 mu/sd 就用全局参数，不给就用本段自身统计"""
    lian = np.asarray(lian, np.float32)
    if mu is None:
        mu = lian.mean(axis=0)
        sd = lian.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return ((lian - mu) / sd).astype(np.float32)


def yinbianma(yin, sr=SR):
    """逐帧声学特征 (750,4)：[RMS能量, 过零率, F0, 谱质心]

    输入 (750,1764,2) 或 (750,样本数)；只用 numpy 的 FFT 与自相关。
    F0 是 80~450Hz 范围内的自相关峰，无人声帧给 0。
    """
    x = yin.mean(axis=-1) if yin.ndim == 3 else yin
    x = np.asarray(x, np.float32)
    n, L = x.shape
    rms = np.sqrt((x ** 2).mean(axis=1))
    zcr = (np.abs(np.diff(np.sign(x), axis=1)) > 0).mean(axis=1)

    N = 1
    while N < 2 * L:
        N <<= 1
    X = np.fft.rfft(x, n=N, axis=1)
    P = X.real ** 2 + X.imag ** 2
    ac = np.fft.irfft(P, n=N, axis=1)[:, :L]

    lag0 = int(sr / 450.0)
    lag1 = min(int(sr / 80.0), L - 1)
    seg = ac[:, lag0:lag1 + 1]
    idx = seg.argmax(axis=1)
    peak = seg[np.arange(n), idx]
    f0 = (sr / (lag0 + idx)).astype(np.float32)
    f0 = np.where((peak > 0.3 * ac[:, 0]) & (rms > 0.01), f0, 0.0).astype(np.float32)

    freqs = np.fft.rfftfreq(N, 1.0 / sr).astype(np.float32)
    mag = np.abs(X)
    cen = (mag * freqs).sum(axis=1) / (mag.sum(axis=1) + 1e-9)
    return np.stack([rms, zcr, f0, cen], axis=1).astype(np.float32)


def wenbianma(words, t=T):
    """文本路逐帧特征 (750,3)：[有词活跃, 词典效价(-1~1), 强度|效价|]

    words: [(t0, t1, 词)]，zhuanwenben 的输出；没有文本时返回全 0。
    """
    feats = np.zeros((t, 3), np.float32)
    if not words:
        return feats
    m = ciduiqi(words, t)                      # (t, 词数)
    val = np.zeros(len(words), np.float32)
    for j, (_a, _b, w) in enumerate(words):
        val[j] = cidian_xiaojia(w)
    cnt = m.sum(axis=1)
    acc = m @ val
    v = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), 0.0)   # 沉默帧 = 0
    feats[:, 0] = (cnt > 0).astype(np.float32)
    feats[:, 1] = np.clip(v, -1, 1)
    feats[:, 2] = np.abs(feats[:, 1])
    return feats.astype(np.float32)
