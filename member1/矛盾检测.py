# -*- coding: utf-8 -*-
"""成员一 出口②：maodunfen —— 三模态“口是心非”矛盾分（创新点③）"""
import numpy as np


def _sanlei_gailv(v, sigma=0.5):
    """一维效价 -> 负/中/正 三类概率 (T,3)，用高斯归属（v 离哪类近就归哪类）"""
    v = np.nan_to_num(np.asarray(v, np.float32), nan=0.0)
    center = np.array([-1.0, 0.0, 1.0], np.float32)
    z = -((v[:, None] - center[None, :]) ** 2) / (2.0 * sigma * sigma)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def _jsd_fenshang(ps):
    """多路概率间的 JS 散度，归一化到 [0,1]"""
    M = ps.mean(axis=0)
    kl = (ps * np.log((ps + 1e-12) / (M[None] + 1e-12))).sum(axis=2)  # (3路, T)
    return np.clip(kl.mean(axis=0) / np.log(3.0), 0.0, 1.0)


def maodunfen(face25, yin_feat, wen_feat):
    """三路效价 -> 每帧矛盾分 (750,)（NaN=沉默/无文本帧不参与）

    face25 : (750,25) 说话方 25 维面部行为（col15=valence；AU6=col3，AU12=col7）
    yin_feat: (750,4) 语音特征 [RMS, ZCR, F0, 质心]
    wen_feat: (750,3) 文本特征 [活跃, 效价, 强度]
    返回 (score, xijie)
    """
    T = face25.shape[0]
    face_v = np.clip(face25[:, 15], -1.0, 1.0)

    # 语音“效价”代理：F0 与能量相对本段基线的偏移（正式版应换情感模型）
    rms = yin_feat[:, 0].astype(np.float32)
    f0 = yin_feat[:, 2].astype(np.float32)
    rm = float(np.median(rms)) + 1e-6
    fu = f0 > 0
    if fu.any():
        fm = float(np.median(f0[fu]))
        fs = float(f0[fu].std()) + 1e-6
    else:
        fm, fs = 100.0, 1.0
    voice_v = np.tanh(0.5 * (rms / rm - 1.0) + 0.5 * np.where(fu, (f0 - fm) / fs, 0.0))
    voice_v = np.clip(voice_v, -1, 1).astype(np.float32)

    text_v = np.clip(wen_feat[:, 1].astype(np.float32), -1, 1)
    active = wen_feat[:, 0] > 0

    # 物理证据：社交性假笑（AU6 低 + AU12 高，Duchenne 判据）
    au6 = face25[:, 3]
    au12 = face25[:, 7]
    evidence = ((au6 < 0.5) & (au12 > 0.5)).astype(np.float32)

    ps = np.stack([_sanlei_gailv(face_v), _sanlei_gailv(voice_v), _sanlei_gailv(text_v)], axis=0)
    jsd = _jsd_fenshang(ps)                     # (T,)
    score = np.clip(0.7 * jsd + 0.3 * evidence, 0.0, 1.0).astype(np.float32)
    score[~active] = np.nan                    # 沉默/无文本帧不计

    xijie = {"face_v": face_v, "voice_v": voice_v, "text_v": text_v,
             "jsd": jsd.astype(np.float32), "evidence": evidence,
             "active": active}
    return score, xijie
