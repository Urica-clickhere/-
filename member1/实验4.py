# -*- coding: utf-8 -*-
"""实验4：在实验3 最优基座上叠加「同步模仿项」β，并测试 FRSyn 与其它指标折中"""
import os
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 快速评测 as kp
import 数据缓存 as hc

K = 10
d = kp.zai_suoyin()
gt, spk_gt, M, rows, uniq, inv, order = d["gt"], d["spk_gt"], d["M"], d["rows"], d["uniq"], d["inv"], d["order"]
ptr = kp._ptr(M)
idx = np.r_[np.arange(0, 30), np.arange(543, 573)]
Ns = len(idx)
print("subset N=%d" % Ns, flush=True)

import csv
import 生成评测文件 as sc
zu = {}
with open(hc.INDEX_LU["val"], encoding="utf-8") as f:
    for r in csv.DictReader(f):
        zu.setdefault((r["ds"], r["sess"], r["spk_role"]), []).append((int(r["row"]), r["seg"]))


def other_rows(n):
    sp, lp = order[n]
    ds, sess, srole, seg = sc.jiexi_lujing(sp)
    lrole = sc.jiexi_lujing(lp)[2]
    return [row for row, sg in zu.get((ds, sess, lrole), []) if sg != seg]


Xv = np.load(hc.X_LU["val"], mmap_mode="r")
pool = []
for a in range(Ns):
    n = int(idx[a])
    o = other_rows(n)
    seqs = np.asarray(Xv[o, :, :25], np.float32)
    sp = np.asarray(Xv[int(rows[n]), :, :25], np.float32)
    sp_s = gaussian_filter1d(sp, 8, axis=0, mode="nearest")
    sp_dev = sp_s - sp_s.mean(0, keepdims=True)
    pool.append((seqs.mean((0, 1)).astype(np.float32), seqs, sp_dev))
print("pool ready", flush=True)


def jian(pred):
    pred = np.clip(pred, -1, 1)
    pred[..., :15] = np.clip(pred[..., :15], 0, 1)
    ex = np.clip(pred[..., 17:25], 0, None)
    pred[..., 17:25] = ex / (ex.sum(-1, keepdims=True) + 1e-8)
    return pred


def build(s=1.0, p_dim=0.45, nblk=2, blk=(30, 150), eta_exp=0.2, va_noise=0.0, beta_sync=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = np.empty((Ns, K, 750, 25), np.float32)
    for a in range(Ns):
        mu, seqs, _ = pool[a]
        L = len(seqs)
        for k in range(K):
            x = seqs[k % L] if L > 1 else seqs[0]
            out[a, k] = mu + s * (x - mu)
    for a in range(Ns):
        for k in range(K):
            if p_dim > 0:
                for dd in range(15):
                    if rng.random() < p_dim:
                        for _ in range(nblk):
                            Lb = int(rng.integers(blk[0], blk[1]))
                            st = int(rng.integers(0, 750 - Lb))
                            out[a, k, st:st + Lb, dd] = 1.0 - out[a, k, st:st + Lb, dd]
            if eta_exp > 0:
                t = 0
                while t < 750:
                    Lb = int(rng.integers(10, 35))
                    if rng.random() < eta_exp:
                        e = int(rng.choice(8, p=[0.35, 0.3, 0.02, 0.02, 0.02, 0.12, 0.15, 0.02]))
                        out[a, k, t:min(750, t + Lb), 17:25] = 0.0
                        out[a, k, t:min(750, t + Lb), 17 + e] = 1.0
                    t += Lb
            if va_noise > 0:
                for dd in (15, 16):
                    nz = rng.normal(0, 1, 750).astype(np.float32)
                    nz = gaussian_filter1d(nz, 5, mode="nearest")
                    nz = nz / (nz.std() + 1e-6) * va_noise
                    out[a, k, :, dd] += nz
    if beta_sync > 0:
        for a in range(Ns):
            out[a] += beta_sync * pool[a][2][None]
    return jian(out)


def pp(name, pred, metrics=("FRCorr", "FRdist", "FRdiv", "FRDvs", "FRvar", "FRSyn")):
    t0 = time.time()
    r = kp.pinggu(pred, idx=idx, gt=gt, spk_gt=spk_gt, M=M, workers=8, ptrs=ptr, metrics=metrics)
    ok = (r["FRCorr"] >= 0.568 and r["FRdist_per"] <= 199.56 and r["FRdiv"] >= 15.03
          and r["FRDvs"] >= 8.67 and r["FRvar"] >= 8.67 and r["FRSyn"] <= 47.65)
    print("%-36s " % name + " ".join("%s=%.3f" % (m, r[m]) for m in metrics if m in r)
          + "  | %s [%.0fs]" % ("ALL-OK" if ok else "     ", time.time() - t0), flush=True)
    return r


if __name__ == "__main__":
    print("目标: FRCorr>=0.568 FRdist/10<=199.56 FRdiv>=15.03 FRDvs>=8.67 FRvar>=8.67 FRSyn<=47.65", flush=True)
    for b in (0.0, 0.15, 0.3, 0.5):
        pp("A(pd.45 nb2 eta.2) beta=%.2f" % b, build(beta_sync=b))
    for b in (0.3, 0.5):
        pp("B(pd.6 nb1 eta.3) beta=%.2f" % b, build(p_dim=0.6, nblk=1, eta_exp=0.3, beta_sync=b))
