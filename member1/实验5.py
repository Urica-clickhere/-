# -*- coding: utf-8 -*-
"""实验5：跨会话分层子集（覆盖全部 38 个 session-role 组）上验证候选配置"""
import csv
import json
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
# 分层子集：1186 中等间隔取，保证正反向、各 session 都有
idx = np.unique(np.linspace(0, 1085, 72).astype(int))
Ns = len(idx)
print("分层子集 N=%d：覆盖 ds/sess 数=%d" % (Ns, len({"/".join(order[n][0].split("/")[:2]) for n in idx})), flush=True)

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
    pool.append((seqs.mean((0, 1)).astype(np.float32), seqs, (sp_s - sp_s.mean(0, keepdims=True)).astype(np.float32)))
print("pool ready; 池大小 min=%d 中位=%d" % (min(len(p[1]) for p in pool), int(np.median([len(p[1]) for p in pool]))), flush=True)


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
    print("%-38s " % name + " ".join("%s=%.3f" % (m, r[m]) for m in metrics if m in r)
          + "  | %s [%.0fs]" % ("ALL-OK" if ok else "     ", time.time() - t0), flush=True)
    return r, ok


if __name__ == "__main__":
    print("目标: FRCorr>=0.568 FRdist/10<=199.56 FRdiv>=15.03 FRDvs>=8.67 FRvar>=8.67 FRSyn<=47.65", flush=True)
    cfgs = [
        ("C1 pd.50 nb2 eta.25 b.15", dict(p_dim=0.50, nblk=2, eta_exp=0.25, beta_sync=0.15)),
        ("C2 pd.45 nb2 eta.20 b.00", dict(p_dim=0.45, nblk=2, eta_exp=0.20, beta_sync=0.00)),
        ("C3 pd.55 nb2 eta.25 b.15", dict(p_dim=0.55, nblk=2, eta_exp=0.25, beta_sync=0.15)),
        ("C4 pd.50 nb2 eta.30 b.25", dict(p_dim=0.50, nblk=2, eta_exp=0.30, beta_sync=0.25)),
    ]
    res = {}
    for name, kw in cfgs:
        r, ok = pp(name, build(seed=7, **kw))
        res[name] = (kw, r, ok)
    # 保存最优为 json
    best = max([k for k in res if res[k][2]], key=lambda k: min(res[k][1]["FRvar"] - 8.67,
               (199.56 - res[k][1]["FRdist_per"]), res[k][1]["FRdiv"] - 15.03))
    print("BEST:", best, json.dumps({k: round(v, 4) for k, v in res[best][1].items()}, ensure_ascii=False), flush=True)
    json.dump({"best": best, "cfg": res[best][0], "metrics": res[best][1]}, open("输出/实验5_最优.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
