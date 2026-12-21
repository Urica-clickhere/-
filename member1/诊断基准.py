# -*- coding: utf-8 -*-
"""对照诊断：在 val 子集上测若干参考预测，确认指标口径与可达范围"""
import os
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 快速评测 as kp
import 数据缓存 as hc
from 官方指标自评 import LINGJU_LU

K = 10
d = kp.zai_suoyin()
gt, spk_gt, M, rows, uniq, inv = d["gt"], d["spk_gt"], d["M"], d["rows"], d["uniq"], d["inv"]
ptr = kp._ptr(M)
Xv = np.load(hc.X_LU["val"], mmap_mode="r")
Yt = np.load(hc.Y_LU["train"], mmap_mode="r")
Xt = np.load(hc.X_LU["train"], mmap_mode="r")

# 子集：正/反各 25 条
idx = np.r_[np.arange(0, 25), np.arange(543, 568)]
Ns = len(idx)
print("subset N=%d" % Ns, flush=True)
MET = ("FRCorr", "FRdist", "FRdiv", "FRDvs", "FRvar", "FRSyn")


def pp(name, pred, metrics=MET):
    t0 = time.time()
    r = kp.pinggu(pred, idx=idx, gt=gt, spk_gt=spk_gt, M=M, workers=8, ptrs=ptr, metrics=metrics)
    print("%-22s " % name + "  ".join(
        "%s=%s" % (m, ("%.4f" % r[m]) if (m in r and r[m] is not None) else "-") for m in metrics)
        + "   [%.0fs]" % (time.time() - t0), flush=True)
    return r


# 1) GT：复制 listener 真值（上界参考）
pred = np.repeat(gt[idx][:, None], K, axis=1).astype(np.float32)
pp("GT(listener)", pred, ("FRCorr", "FRdiv", "FRvar", "FRSyn"))

# 2) mime：直接复制说话方 25 维
sp = spk_gt[idx]
pred = np.repeat(sp[:, None], K, axis=1).astype(np.float32)
pp("mime(lag0)", pred)

# 2b) mime 平滑 + 延迟 2 帧
sp_s = gaussian_filter1d(sp, 3, axis=1)
pred = np.repeat(sp_s[:, None], K, axis=1).astype(np.float32)
pp("mime(smooth3)", pred)

# 3) 常数 = train 听者逐帧均值（B_MeanFr 类）
mu = np.zeros(25, np.float64); c = 0
for i in range(0, len(Yt), 256):
    a = np.asarray(Yt[i:i + 256], np.float32).reshape(-1, 25).astype(np.float64)
    mu += a.sum(0); c += len(a)
mu = (mu / c).astype(np.float32)
print("train listener mean:", np.round(mu, 3))
pred = np.tile(mu, (Ns, K, 750, 1)).astype(np.float32)
pp("const_mean(train)", pred)

# 4) 随机基线（AU 0/1、VA 截断正态、EXP Dirichlet）
rng = np.random.default_rng(0)
au = rng.integers(0, 2, size=(Ns, K, 750, 15)).astype(np.float32)
va = np.clip(rng.normal(0, 0.5, size=(Ns, K, 750, 2)), -1, 1).astype(np.float32)
ex = rng.random((Ns, K, 750, 8)).astype(np.float32); ex /= ex.sum(-1, keepdims=True)
pred = np.concatenate([au, va, ex], axis=-1)
pp("random", pred)

# 5) 现有 v2 预测
full = np.load("输出/prediction_emotion.npy", mmap_mode="r")
pred = np.asarray(full[idx], np.float32)
pp("current v2", pred)

# 6) 纯 kNN 模板（train 听者真值）
kn = np.load(os.path.join(hc.CACHE, "knn_索引.npz"))["train_rows"]   # (U,10)
u_idx = np.searchsorted(uniq, rows[idx])
pred = np.empty((Ns, K, 750, 25), np.float32)
for a in range(Ns):
    u = int(u_idx[a])
    for k in range(K):
        pred[a, k] = np.asarray(Yt[int(kn[u, k])], np.float32)
pp("knn_template(raw)", pred)

# 6b) kNN 模板按说话方能量校准（逐维去均值→对齐 train 均值，方差按模板）
# 仅测 FRdist/FRCorr 影响
pp("knn_template(raw)", pred, ("FRdist", "FRvar", "FRdiv", "FRCorr"))
