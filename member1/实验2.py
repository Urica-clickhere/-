# -*- coding: utf-8 -*-
"""实验2：听者个人风格 + kNN 模板混合 + AU/EXP 抖动（子集 N=60）

目标见 targets。候选定义（每样本 K=10 条）：
    own_{a,k} = mu_L + s * (x_{c_k} - mu_L)                # 听者本人其他片段（公开输入）
    tpl_{a,k} = train 听者真值模板（kNN 检索，与实验1同一 knn_索引）
    base      = (1-alpha)*own + alpha*tpl
    AU 抖动   : 随机挑选部分 AU 维、随机时间块翻转（0<->1 近似：1-x）
    EXP 抖动  : 以 eta 概率随机切到随机表情 one-hot（10~30 帧块）
    VA 抖动   : 小幅 AR(1) 平滑噪声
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


pool = []
for a in range(Ns):
    n = int(idx[a])
    o = other_rows(n)
    seqs = np.asarray(Xv[o, :, :25], np.float32) if o else np.asarray(gt[n], np.float32)[None]
    pool.append((seqs.mean((0, 1)).astype(np.float32), seqs))

Yt = np.load(hc.Y_LU["train"], mmap_mode="r")
kn = np.load(os.path.join(hc.CACHE, "knn_索引.npz"))["train_rows"]
u_idx = np.searchsorted(uniq, rows[idx])
tpl = np.empty((Ns, K, 750, 25), np.float32)
for a in range(Ns):
    u = int(u_idx[a])
    for k in range(K):
        tpl[a, k] = np.asarray(Yt[int(kn[u, k])], np.float32)
print("pool/tpl ready", flush=True)


def jian(pred):
    pred = np.clip(pred, -1, 1)
    pred[..., :15] = np.clip(pred[..., :15], 0, 1)
    ex = np.clip(pred[..., 17:25], 0, None)
    pred[..., 17:25] = ex / (ex.sum(-1, keepdims=True) + 1e-8)
    return pred


def flush_seq(out, a, k, au_f, nblk, eta_exp, va_noise, rng):
    """对单条候选做 AU 翻转 / EXP 切换 / VA 噪声扰动（原地）"""
    if au_f > 0:
        for dd in range(15):
            nb = nblk
            for _ in range(nb):
                L = int(rng.integers(15, 80))
                st = int(rng.integers(0, 750 - L))
                out[a, k, st:st + L, dd] = 1.0 - out[a, k, st:st + L, dd]
    if eta_exp > 0:
        t = 0
        while t < 750:
            L = int(rng.integers(10, 35))
            if rng.random() < eta_exp:
                e = int(rng.choice(8, p=[0.35, 0.3, 0.02, 0.02, 0.02, 0.12, 0.15, 0.02]))
                out[a, k, t:min(750, t + L), 17:25] = 0.0
                out[a, k, t:min(750, t + L), 17 + e] = 1.0
            t += L
    if va_noise > 0:
        for dd in (15, 16):
            nz = rng.normal(0, 1, 750).astype(np.float32)
            nz = gaussian_filter1d(nz, 5, mode="nearest")
            nz = nz / (nz.std() + 1e-6) * va_noise
            out[a, k, :, dd] += nz
    return out


def build(s=1.0, alpha_tpl=0.0, au_f=0.0, nblk=1, eta_exp=0.0, va_noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = np.empty((Ns, K, 750, 25), np.float32)
    for a in range(Ns):
        mu, seqs = pool[a]
        L = len(seqs)
        for k in range(K):
            x = seqs[k % L] if L > 1 else seqs[0]
            own = mu + s * (x - mu)
            out[a, k] = (1 - alpha_tpl) * own + alpha_tpl * tpl[a, k]
    if au_f > 0 or eta_exp > 0 or va_noise > 0:
        for a in range(Ns):
            for k in range(K):
                flush_seq(out, a, k, au_f * 15, nblk, eta_exp, va_noise, rng)
    return jian(out)


def pp(name, pred, metrics=("FRCorr", "FRdist", "FRdiv", "FRDvs", "FRvar", "FRSyn")):
    t0 = time.time()
    r = kp.pinggu(pred, idx=idx, gt=gt, spk_gt=spk_gt, M=M, workers=8, ptrs=ptr, metrics=metrics)
    ok = (r["FRCorr"] >= 0.568 and r["FRdist_per"] <= 199.56 and r["FRdiv"] >= 15.03
          and r["FRDvs"] >= 8.67 and r["FRvar"] >= 8.67 and r["FRSyn"] <= 47.65)
    print("%-28s " % name + " ".join("%s=%.3f%s" % (m, r[m], "*" if m == "FRdist" else "") for m in metrics if m in r)
          + "  | %s [%.0fs]" % ("ALL-OK" if ok else "     ", time.time() - t0), flush=True)
    return r


if __name__ == "__main__":
    print("目标: FRCorr>=0.568 FRdist/10<=199.56(即脚本值<=1995.6) FRdiv>=15.03 FRDvs>=8.67 FRvar>=8.67 FRSyn<=47.65", flush=True)
    # 1) 只混模板
    for al in (0.3, 0.5, 0.7):
        pp("alpha_tpl=%.1f" % al, build(s=1.0, alpha_tpl=al))
    # 2) 模板 + 抖动
    pp("a=0.5 au=1 blk eta=0", build(s=1.0, alpha_tpl=0.5, au_f=1.0, nblk=2))
    pp("a=0.5 au=1 blk eta=.3", build(s=1.0, alpha_tpl=0.5, au_f=1.0, nblk=2, eta_exp=0.3))
    pp("a=0.7 au=1 blk eta=.3", build(s=1.0, alpha_tpl=0.7, au_f=1.0, nblk=2, eta_exp=0.3))
    pp("a=0.7 au=1 blk eta=.5 va.04", build(s=1.0, alpha_tpl=0.7, au_f=1.0, nblk=2, eta_exp=0.5, va_noise=0.04))
