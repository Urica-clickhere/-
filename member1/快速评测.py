# -*- coding: utf-8 -*-
"""快速评测：在 val 子集上按官方口径算 6 个指标（供调参迭代用）

对外主要接口：
    zai_suoyin()                      -> dict(rows, lis, spk, gt, spk_gt, M, uniq, inv)
    pinggu(pred_sub, idx, ...)        -> dict(FRCorr, FRdist, FRdiv, FRDvs, FRvar, FRSyn)
        pred_sub: (Ns, K, T, 25) float32/float64；idx: 在官方 1086 中的下标数组
注意：
    FRCorr / FRdist 与官方脚本一致，对 K 条候选求和（不除 K）；
    同时返回 *_per 表示除以 K 的单条平均，便于与论文表对照。
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from 官方指标自评 import (du_zhenzhi, LINGJU_LU, dtw_njit,  # noqa: E402
                          frsyn_fast)
import 生成评测文件 as sc  # noqa: E402
import 数据缓存 as hc  # noqa: E402

try:
    from numba import njit, prange, set_num_threads
    _NB = True
except Exception:  # pragma: no cover
    _NB = False


def zai_suoyin():
    """把官方 1086 个样本对到 val 缓存行；返回所需数组"""
    spk_gt, lis_gt = du_zhenzhi()                    # (1086,750,25)
    M = np.load(LINGJU_LU)
    order = sc.liechu_yangben()
    suoyin = sc.du_val_suoyin()
    rows = []
    for n, (sp, lp) in enumerate(order):
        ds, sess, role, seg = sc.jiexi_lujing(sp)
        rows.append(suoyin[(ds, sess, role, seg)][0])
    rows = np.asarray(rows)
    uniq, inv = np.unique(rows, return_inverse=True)
    return dict(order=order, rows=rows, uniq=uniq, inv=inv, gt=lis_gt, spk_gt=spk_gt, M=M)


def _wait_for(need):
    while time.time() < need:
        time.sleep(0.05)


def frcorr_sub(pred, gt, M, idx, verbose=False):
    """FRCorr：对每个 (n,k) 取 A(n) 内 max CCC 后对 k 求和，再对 n 平均"""
    Ns, K, T, D = pred.shape
    total = 0.0
    for a in range(Ns):
        n = idx[a]
        js = np.flatnonzero(M[n])
        p = np.asarray(pred[a], np.float32)
        g = np.asarray(gt[js], np.float32)
        mp = p.mean(1)
        mg = g.mean(1)
        ap = p - mp[:, None, :]
        ag = g - mg[:, None, :]
        vp = (ap * ap).mean(1)
        vg = (ag * ag).mean(1)
        cov = np.empty((K, len(js), D), np.float32)
        for d in range(D):
            cov[:, :, d] = (ap[:, :, d] @ ag[:, :, d].T) / T
        den = vp[:, None, :] + vg[None, :, :] + (mp[:, None, :] - mg[None, :, :]) ** 2 + 1e-8
        ccc = (2.0 * cov / den).mean(axis=2)
        total += float(ccc.max(axis=1).sum())
    return total / Ns


def frsyn_sub(pred, spk_gt, M, idx, K_all=None, fps=25):
    """FRSyn：按官方多候选平均（K_all=pred.shape[1]）"""
    Ns, K, T, D = pred.shape
    max_lag = int(2 * fps - 1)
    lags = list(range(-max_lag, max_lag + 1))
    total = 0.0
    for a in range(Ns):
        spk = np.asarray(spk_gt[idx[a]], np.float32)
        p = np.asarray(pred[a], np.float32)
        best_score = np.full(K, -np.inf, np.float64)
        best_lag = np.zeros(K, np.float64)
        for lag in lags:
            if lag > 0:
                x, y = spk[lag:], p[:, :-lag]
            elif lag < 0:
                x, y = spk[:lag], p[:, -lag:]
            else:
                x, y = spk, p
            xm = x.mean(0)
            ym = y.mean(1)
            xc = x - xm
            yc = y - ym[:, None, :]
            cov = (xc[None, :, :] * yc).mean(1)
            vx = (xc * xc).mean(0)
            vy = (yc * yc).mean(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                corr = cov / np.sqrt(vx[None, :] * vy)
            ok = ~np.isnan(corr)
            cnt = ok.sum(1)
            score = np.where(cnt > 0, np.nansum(np.where(ok, corr, 0.0), 1) / np.maximum(cnt, 1), np.nan)
            score = np.nan_to_num(score, nan=0.0)
            upd = score > best_score
            best_score[upd] = score[upd]
            best_lag[upd] = lag
        total += float(np.abs(best_lag).sum())
    return total / (Ns * K)


if _NB:
    @njit(fastmath=True)
    def _wdtw(P, G):
        return (dtw_njit(P[:, 0:15], G[:, 0:15]) / 15.0
                + dtw_njit(P[:, 15:17], G[:, 15:17])
                + dtw_njit(P[:, 17:25], G[:, 17:25]) / 8.0)

    @njit(parallel=True, fastmath=True)
    def _frdist_one(pred, gt, nbr_idx, ptr, idx):
        Ns = pred.shape[0]
        K = pred.shape[1]
        out = np.zeros(Ns, np.float32)
        for a in prange(Ns):
            n = idx[a]
            s = 0.0
            for k in range(K):
                best = np.inf
                for q in range(ptr[n], ptr[n + 1]):
                    d = _wdtw(pred[a, k], gt[nbr_idx[q]])
                    if d < best:
                        best = d
                s += best
            out[a] = s
        return out


def _ptr(M):
    nbr_idx, ptr = [], [0]
    for n in range(M.shape[0]):
        js = np.flatnonzero(M[n]).astype(np.int64)
        nbr_idx.extend(js.tolist())
        ptr.append(len(nbr_idx))
    return np.asarray(nbr_idx, np.int64), np.asarray(ptr, np.int64)


def frdist_sub(pred, gt, M, idx, workers=8, ptrs=None):
    """FRdist：每 (n,k) 取 A(n) 内 min 加权 DTW 后对 k 求和，再对 n 平均"""
    if ptrs is None:
        ptrs = _ptr(M)
    nbr_idx, ptr = ptrs
    set_num_threads(int(workers))
    out = _frdist_one(np.ascontiguousarray(pred, np.float32), np.ascontiguousarray(gt, np.float32),
                      nbr_idx, ptr, np.asarray(idx, np.int64))
    return float(out.sum() / pred.shape[0])


def pinggu(pred_sub, idx=None, gt=None, spk_gt=None, M=None, workers=8,
           metrics=("FRCorr", "FRdist", "FRdiv", "FRDvs", "FRvar", "FRSyn"), ptrs=None):
    """返回 dict；未算的指标为 None"""
    if gt is None:
        d = zai_suoyin()
        gt, spk_gt, M = d["gt"], d["spk_gt"], d["M"]
    if idx is None:
        idx = np.arange(pred_sub.shape[0])
    idx = np.asarray(idx)
    pred_sub = np.asarray(pred_sub, np.float32)
    Ns, K = pred_sub.shape[:2]
    res = {"N": int(Ns), "K": int(K)}
    if "FRCorr" in metrics:
        v = frcorr_sub(pred_sub, gt, M, idx)
        res["FRCorr"] = v
        res["FRCorr_per"] = v / K
    if "FRdist" in metrics:
        v = frdist_sub(pred_sub, gt, M, idx, workers=workers, ptrs=ptrs)
        res["FRdist"] = v
        res["FRdist_per"] = v / K
    if "FRdiv" in metrics:
        res["FRdiv"] = float(sc_frdiv(pred_sub) * 100)
    if "FRDvs" in metrics:
        res["FRDvs"] = float(sc_frdvs(pred_sub) * 100)
    if "FRvar" in metrics:
        res["FRvar"] = float(np.mean(np.var(pred_sub, axis=2, ddof=1)) * 100)
    if "FRSyn" in metrics:
        res["FRSyn"] = frsyn_sub(pred_sub, spk_gt, M, idx)
    return res


def sc_frdiv(pred):
    n, k, t, d = pred.shape
    flat = pred.reshape(n, k, t * d)
    # sum_{a,b} ||z_a - z_b||^2 / (K(K-1)D')
    sq = 2 * k * (flat * flat).sum((1, 2)) - 2 * (flat.sum(1) ** 2).sum(1)
    return float(np.mean(sq / (k * (k - 1) * t * d)))


def sc_frdvs(pred):
    n, k, t, d = pred.shape
    flat = pred.reshape(n, k, t * d)
    total = 0.0
    for c in range(k):
        f = flat[:, c]
        total += float(2 * n * (f * f).sum() - 2 * (f.sum(0) ** 2).sum())
    return total / (n * (n - 1) * k * t * d)


def zishidu(full, idx, pred_lo):
    """从 val 缓存取 idx 对应的输入/真值，便于造参考预测"""
    X = np.load(hc.X_LU["val"], mmap_mode="r")
    Y = np.load(hc.Y_LU["val"], mmap_mode="r")
    return np.asarray(X[idx], np.float32), np.asarray(Y[idx], np.float32)


if __name__ == "__main__":
    d = zai_suoyin()
    print("N=%d 唯一 val 段=%d" % (len(d["rows"]), len(d["uniq"])))
    # 校验 val_Y 缓存与官方 listener GT 一致
    Y = np.load(hc.Y_LU["val"], mmap_mode="r")
    for n in [0, 5, 543, 700]:
        u = d["rows"][n]
        diff = float(np.abs(np.asarray(Y[u], np.float32) - d["gt"][n]).max())
        print("  n=%d row=%d maxdiff(val_Y vs 官方GT)=%.6f" % (n, u, diff))
