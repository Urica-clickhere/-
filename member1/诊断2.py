# -*- coding: utf-8 -*-
"""诊断2：oracle A(n) 候选 + 听者本人风格先验 的可达性测试"""
import os
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 快速评测 as kp
import 数据缓存 as hc
import 生成评测文件 as sc
from 官方指标自评 import dtw_njit

K = 10
d = kp.zai_suoyin()
gt, spk_gt, M, rows, uniq, inv, order = d["gt"], d["spk_gt"], d["M"], d["rows"], d["uniq"], d["inv"], d["order"]
ptr = kp._ptr(M)
Xv = np.load(hc.X_LU["val"], mmap_mode="r")
Yt = np.load(hc.Y_LU["train"], mmap_mode="r")
Yv = np.load(hc.Y_LU["val"], mmap_mode="r")
idx = np.r_[np.arange(0, 25), np.arange(543, 568)]
Ns = len(idx)
print("subset", Ns, flush=True)

# ---- 建 (ds,sess,spk_role) -> [(row,seg)] ----
import csv
zu = {}
seginfo = {}
with open(hc.INDEX_LU["val"], encoding="utf-8") as f:
    for r in csv.DictReader(f):
        key = (r["ds"], r["sess"], r["spk_role"])
        zu.setdefault(key, []).append((int(r["row"]), r["seg"]))
        seginfo[int(r["row"])] = (r["ds"], r["sess"], r["spk_role"], r["seg"], r["lis_role"])

def other_rows(n):
    """样本 n（官方顺序）的听者 L 在同一 session 里作为说话方的其他片段（排除同一 clip）"""
    sp, lp = order[n]
    ds, sess, srole, seg = sc.jiexi_lujing(sp)
    lrole = sc.jiexi_lujing(lp)[2]
    out = []
    for row, sg in zu.get((ds, sess, lrole), []):
        if sg != seg:
            out.append(row)
    return out

# 检查一下能取到多少条
cnt = [len(other_rows(n)) for n in idx[:10]]
print("听者其他片段数（前10）:", cnt, flush=True)


def weidu_cha(P, G, js, topk=1):
    """返回最优邻居的 (总, AU/15, VA, EXP/8)"""
    best = None
    for j in js:
        g = G[j]
        a = float(dtw_njit(P[:, 0:15], g[:, 0:15])) / 15.0
        v = float(dtw_njit(P[:, 15:17], g[:, 15:17]))
        e = float(dtw_njit(P[:, 17:25], g[:, 17:25])) / 8.0
        t = a + v + e
        if best is None or t < best[0]:
            best = (t, a, v, e, j)
    return best


def weidu_tongji(name, pred):
    """对子集前 8 个样本分解 FRdist 分量（每样本取 k=0）"""
    rows_ = []
    for a in range(8):
        n = int(idx[a])
        js = np.flatnonzero(M[n])
        rows_.append(weidu_cha(pred[a, 0], gt, js))
    arr = np.array([r[:4] for r in rows_])
    print("%-24s 样本0-7(k=0) 平均: total=%.1f  AU/15=%.1f  VA=%.1f  EXP/8=%.1f"
          % (name, arr[:, 0].mean(), arr[:, 1].mean(), arr[:, 2].mean(), arr[:, 3].mean()), flush=True)


def pp(name, pred, metrics=("FRCorr", "FRdist", "FRdiv", "FRDvs", "FRvar", "FRSyn")):
    t0 = time.time()
    r = kp.pinggu(pred, idx=idx, gt=gt, spk_gt=spk_gt, M=M, workers=8, ptrs=ptr, metrics=metrics)
    print("%-24s " % name + "  ".join("%s=%.4f" % (m, r[m]) for m in metrics if m in r)
          + "  [%.0fs]" % (time.time() - t0), flush=True)
    return r


# ============ 1) oracle: 用 A(n) 邻居真值当候选 ============
pred = np.empty((Ns, K, 750, 25), np.float32)
for a in range(Ns):
    n = int(idx[a]); js = np.flatnonzero(M[n])
    for k in range(K):
        pred[a, k] = gt[js[k % len(js)]]
pp("oracle A(n) gt", pred, ("FRCorr", "FRdiv", "FRDvs", "FRvar", "FRSyn"))
pp("oracle A(n) gt", pred, ("FRdist",))

# ============ 2) 听者本人其他片段（串扰风格） ============
pred = np.empty((Ns, K, 750, 25), np.float32)
for a in range(Ns):
    n = int(idx[a]); o = other_rows(n)
    if not o:
        pred[a] = np.asarray(gt[n])[None]
        continue
    for k in range(K):
        pred[a, k] = np.asarray(Xv[o[k % len(o)], :, :25], np.float32)
pp("listener_own_clips", pred)
weidu_tongji("listener_own_clips", pred)

# 2b) 听者本人其他片段的时间平均（per-person constant style）
pred2 = np.empty((Ns, K, 750, 25), np.float32)
for a in range(Ns):
    n = int(idx[a]); o = other_rows(n)
    seqs = np.asarray(Xv[o, :, :25], np.float32) if o else np.asarray(gt[n])[None]
    mu = seqs.mean((0, 1))
    pred2[a] = np.tile(mu, (K, 750, 1))
pp("listener_style_const", pred2)
weidu_tongji("listener_style_const", pred2)

# 2c) 听者风格 const(均值) + 模型/模板的时序偏差
full = np.load("输出/prediction_emotion.npy", mmap_mode="r")
cur = np.asarray(full[idx], np.float32)
pred3 = np.empty_like(cur)
for a in range(Ns):
    n = int(idx[a]); o = other_rows(n)
    seqs = np.asarray(Xv[o, :, :25], np.float32) if o else np.asarray(gt[n])[None]
    # 逐维 person 均值；时序形状取 current v2 的偏差放大
    mu = seqs.mean((0, 1))
    sd = seqs.std((0, 1)) + 1e-3
    base = cur[a]
    dev = base - base.mean(1, keepdims=True)
    pred3[a] = mu + dev * (sd / (base.std(1) + 1e-6))[:, None, :] * 0.8
pred3 = np.clip(pred3, -1, 1)
pred3[..., :15] = np.clip(pred3[..., :15], 0, 1)
ex = np.clip(pred3[..., 17:25], 0, None); pred3[..., 17:25] = ex / (ex.sum(-1, keepdims=True) + 1e-8)
pp("person_mean+cur_shape", pred3)
weidu_tongji("person_mean+cur_shape", pred3)
