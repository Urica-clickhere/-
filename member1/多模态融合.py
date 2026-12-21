# -*- coding: utf-8 -*-
"""成员一 融合组：ronghe —— 三路特征拼接 + 逐维标准化"""
import numpy as np


def ronghe(*feats, canshu=None, fuzhi=5.0):
    """把同一时间轴上的多路特征拼成 (750, D) 并逐维 z-score

    feats: lian_b (750,58), yin_b (750,4), wen_b (750,3) ...
    canshu: (mu, sd) 训练集统计量；不给就按本段自身统计（演示用）
    """
    if len(feats) == 1 and isinstance(feats[0], (list, tuple)):
        feats = tuple(feats[0])
    xs = [np.asarray(f, np.float32) for f in feats]
    assert len({x.shape[0] for x in xs}) == 1, "各路帧数不一致，先对齐"
    cat = np.concatenate(xs, axis=1)
    if canshu is None:
        mu = cat.mean(axis=0)
        sd = cat.std(axis=0)
    else:
        mu, sd = canshu
    sd = np.where(sd < 1e-6, 1.0, sd)
    out = (cat - mu) / sd
    return np.clip(out, -fuzhi, fuzhi).astype(np.float32)
