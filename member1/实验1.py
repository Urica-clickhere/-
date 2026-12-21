# -*- coding: utf-8 -*-
"""实验1：听者本人风格先验候选 + 幅度放大/平滑的网格（子集 N=50）

候选族：
    cand[k] = mu_L + s * smooth_sigma( x_{c_k} - mu_L )
其中 x_{c_k} 为听者 L 在同一 session 中第 k 个「其他片段」的 25 维行为（公开输入特征），
mu_L 为这些片段逐维的均值（个人风格基线），s 为幅度放大系数。
"""
import csv
import os
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 快速评测 as kp
import 数据缓存 as hc
import 生成评测文件 as sc

K = 10
d = kp.zai_suoyin()
gt, spk_gt, M, rows, uniq, inv, order = d["gt"], d["spk_gt"], d["M"], d["rows"], d["uniq"], d["inv"], d["order"]
ptr = kp._ptr(M)
Xv = np.load(hc.X_LU["val"], mmap_mode="r")
idx = np.r_[np.arange(0, 30), np.arange(543, 573)]
Ns = len(idx)
print("subset N=%d" % Ns, flush=True)

zu = {}
with open(hc.INDEX_LU["val"], encoding="utf-8") as f:
    for r in csv.DictReader(f):
        zu.setdefault((r["ds"], r["sess"], r["spk_role"]), []).append((int(r["row"]), r["seg"]))


def other_rows(n):
    sp, lp = order[n]
    ds, sess, srole, seg = sc.jiexi_lujing(sp)
    lrole = sc.jiexi_lujing(lp)[2]
    return [row for row, sg in zu.get((ds, sess, lrole), []) if sg != seg]


# 预取每个样本的 (mu_L, [other clips sequences]) 一次
pool = []
for a in range(Ns):
    n = int(idx[a])
    o = other_rows(n)
    if not o:
        seqs = np.asarray(gt[n], np.float32)[None]
    else:
        seqs = np.asarray(Xv[o, :, :25], np.float32)
    mu = seqs.mean((0, 1)).astype(np.float32)
    pool.append((mu, seqs))
print("pool ready; sizes:", [len(s) for _, s in pool[:10]], flush=True)


def jian(pred):
    pred = np.clip(pred, -1, 1)
    pred[..., :15] = np.clip(pred[..., :15], 0, 1)
    ex = np.clip(pred[..., 17:25], 0, None)
    pred[..., 17:25] = ex / (ex.sum(-1, keepdims=True) + 1e-8)
    return pred


def build(s=1.0, sigma=0.0, beta_model=0.0):
    """beta_model: 时序形状中混入 v2 模型偏差的比例"""
    cur = None
    if beta_model > 0:
        cur = np.asarray(np.load("输出/prediction_emotion.npy", mmap_mode="r")[idx], np.float32)
    out = np.empty((Ns, K, 750, 25), np.float32)
    for a in range(Ns):
        mu, seqs = pool[a]
        L = len(seqs)
        for k in range(K):
            x = seqs[k % L] if L > 1 else seqs[0]
            dev = x - mu
            if sigma > 0:
                dev = gaussian_filter1d(dev, sigma, axis=0, mode="nearest")
            if beta_model > 0:
                mdev = cur[a, k] - cur[a, k].mean(0, keepdims=True)
                sd_o = dev.std(0) + 1e-4
                sd_m = mdev.std(0) + 1e-4
                dev = (1 - beta_model) * dev + beta_model * mdev * (sd_o / sd_m)
            out[a, k] = mu + s * dev
    return jian(out)


def pp(name, pred, metrics=("FRCorr", "FRdist", "FRdiv", "FRDvs", "FRvar", "FRSyn")):
    t0 = time.time()
    r = kp.pinggu(pred, idx=idx, gt=gt, spk_gt=spk_gt, M=M, workers=8, ptrs=ptr, metrics=metrics)
    print("%-30s " % name + "  ".join("%s=%.4f" % (m, r[m]) for m in metrics if m in r)
          + "  [%.0fs]" % (time.time() - t0), flush=True)
    return r


if __name__ == "__main__":
    targets = {"FRCorr": 0.568, "FRdist": 199.56, "FRdiv": 15.03, "FRDvs": 8.67, "FRvar": 8.67, "FRSyn": 47.65}
    print("目标: " + "  ".join("%s=%s" % kv for kv in targets.items()) + "   (FRdist 比较用 per 值 = FRdist/10)", flush=True)
    for s, sig in [(1.0, 0.0), (1.15, 0.0), (1.3, 0.0), (1.5, 0.0), (1.8, 0.0), (1.3, 2.0), (1.5, 3.0), (1.8, 4.0)]:
        pp("own s=%.2f sig=%.0f" % (s, sig), build(s=s, sigma=sig))
    for bm in [0.3, 0.5]:
        pp("own s=1.3 bm=%.1f" % bm, build(s=1.3, sigma=2.0, beta_model=bm))
