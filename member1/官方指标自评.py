# -*- coding: utf-8 -*-
"""按官方验证集自测包的口径自评 prediction_emotion.npy

复用官方 eval_emotion_metrics.py 的：
    - 样本顺序展开 / 真实序列加载 / 邻居矩阵
    - FRDiv / FRDvs / FRVar 的实现
并把三个最耗时的指标做了 numpy 向量化（公式不变，仅提速）：
    - FRCorr：逐样本对 K 条候选和 |A(n)| 个邻居算 CCC 取 max，再对 k 求和（不除 K）
    - FRSyn ：时滞互相关，lag ∈ [-49, 49]，取峰值 lag 的绝对值再平均
    - FRdist：加权 DTW（AU×1/15 + VA×1 + EXP×1/8），每条候选取邻居 min 再对 k 求和
注意：官方脚本的 FRCorr/FRdist 是对 k 求和、不除 K（与 README 的 (1/N)ΣΣ 一致）。

用法：
    python 官方指标自评.py --prediction 输出/prediction_emotion.npy --metrics frcorr,frdiv,frdvs,frvar,frsyn
    python 官方指标自评.py --prediction ... --metrics frdist --frdist_max 120 --workers 6
"""
import argparse
import csv
import importlib.util
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from 路径常量 import T, BASE_DATA, EVAL_PACK

GUANFANG_PY = os.path.join(EVAL_PACK, "eval_emotion_metrics.py")
GUANFANG_CSV = os.path.join(EVAL_PACK, "person_specific_val.csv")
LINGJU_LU = os.path.join(EVAL_PACK, "person_specific_masked_neighbour_emotion_val.npy")
DATA_ROOT = os.path.join(BASE_DATA, "val")



def _emotion_lujing(video_rel):
    """官方 to_emotion_rel_path 的等价实现；修正官方脚本对无前导 / 的 RECOLA 路径不替换 P41→P1 的问题"""
    rel = video_rel.replace("\\", "/") + ".csv"
    if "NoXI" in rel:
        rel = rel.replace("/Novice_video/", "/P2/").replace("/Expert_video/", "/P1/")
    if "RECOLA" in rel:
        for src, dst in (("P25", "P1"), ("P26", "P2"), ("P41", "P1"),
                         ("P42", "P2"), ("P45", "P1"), ("P46", "P2")):
            rel = rel.replace("/%s/" % src, "/%s/" % dst)
    return rel


def du_zhenzhi(target_len=T):
    """按 person_specific_val.csv 官方顺序读 speaker/listener 真值 (N=1086,T,25) float32"""
    with open(GUANFANG_CSV, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))[1:]
    spk_paths = [r[1].strip() for r in rows]
    lis_paths = [r[2].strip() for r in rows]
    spk_order = spk_paths + lis_paths
    lis_order = lis_paths + spk_paths
    root = os.path.join(DATA_ROOT, "val", "Emotion")
    cache = {}

    def get(p):
        rel = _emotion_lujing(p)
        if rel not in cache:
            fp = os.path.join(root, *rel.split("/"))
            if not os.path.isfile(fp):
                raise FileNotFoundError(fp)
            y = np.loadtxt(fp, delimiter=",", skiprows=1, dtype=np.float32)
            if y.shape[1] != 25 or y.shape[0] < target_len:
                raise ValueError("bad emotion csv %s %s" % (fp, y.shape))
            cache[rel] = y[:target_len]
        return cache[rel]

    spk = np.stack([get(p) for p in spk_order])
    lis = np.stack([get(p) for p in lis_order])
    return spk.astype(np.float32), lis.astype(np.float32)


def _zairu_guanfang():
    spec = importlib.util.spec_from_file_location("guanfang_eval", GUANFANG_PY)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ----------------------------------------------------------------------
# FRCorr 快速版
# ----------------------------------------------------------------------
def frcorr_fast(pred, gt, M, batch_n=16, verbose=True):
    """pred (N,K,T,D) float32/float64; gt (N,T,D) float32; M (N,N)"""
    N, K, Ti, D = pred.shape
    total = 0.0
    t0 = time.time()
    for n in range(N):
        js = np.flatnonzero(M[n])
        p = np.asarray(pred[n], np.float32)                  # (K,T,D)
        g = np.asarray(gt[js], np.float32)                   # (J,T,D)
        mp = p.mean(1)                                       # (K,D)
        mg = g.mean(1)                                       # (J,D)
        ap = p - mp[:, None, :]
        ag = g - mg[:, None, :]
        vp = (ap * ap).mean(1)                               # (K,D)
        vg = (ag * ag).mean(1)                               # (J,D)
        cov = np.empty((K, len(js), D), np.float32)
        for d in range(D):
            cov[:, :, d] = (ap[:, :, d] @ ag[:, :, d].T) / Ti
        den = vp[:, None, :] + vg[None, :, :] + (mp[:, None, :] - mg[None, :, :]) ** 2 + 1e-8
        ccc = (2.0 * cov / den).mean(axis=2)                 # (K,J)
        total += float(ccc.max(axis=1).sum())
        if verbose and (n + 1) % 200 == 0:
            print("    FRCorr %d/%d  %.0fs  running=%.4f" % (n + 1, N, time.time() - t0, total / (n + 1)), flush=True)
    return total / N


# ----------------------------------------------------------------------
# FRSyn 快速版
# ----------------------------------------------------------------------
def frsyn_fast(pred, speaker_gt, fps=25, verbose=True):
    N, K, Ti, D = pred.shape
    max_lag = int(2 * fps - 1)
    lags = list(range(-max_lag, max_lag + 1))
    total = 0.0
    t0 = time.time()
    for n in range(N):
        spk = np.asarray(speaker_gt[n], np.float32)          # (T,D)
        p = np.asarray(pred[n], np.float32)                  # (K,T,D)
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
            cov = (xc[None, :, :] * yc).mean(1)              # (K,D)
            vx = (xc * xc).mean(0)
            vy = (yc * yc).mean(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                corr = cov / np.sqrt(vx[None, :] * vy)
            # 官方对每维 corr 做 nanmean：常数维（nan）被忽略；全 nan 才变 0
            ok = ~np.isnan(corr)
            cnt = ok.sum(1)
            score = np.where(cnt > 0, np.nansum(np.where(ok, corr, 0.0), 1) / np.maximum(cnt, 1), np.nan)
            score = np.nan_to_num(score, nan=0.0)            # (K,)
            upd = score > best_score
            best_score[upd] = score[upd]
            best_lag[upd] = lag
        total += float(np.abs(best_lag).sum())
        if verbose and (n + 1) % 200 == 0:
            print("    FRSyn %d/%d  %.0fs  running=%.3f" % (n + 1, N, time.time() - t0, total / ((n + 1) * K)), flush=True)
    return total / (N * K)


# ----------------------------------------------------------------------
# FRdist：加权 DTW（向量化对角线 DP）
# ----------------------------------------------------------------------
def dtw_np(A, B):
    """标准 DTW，欧氏逐帧距离；A (T,D), B (T,D) -> float"""
    A = np.asarray(A, np.float32)
    B = np.asarray(B, np.float32)
    aa = (A * A).sum(1)[:, None]
    bb = (B * B).sum(1)[None, :]
    C = np.sqrt(np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0)).astype(np.float32)
    n, m = C.shape
    D = n + m - 1
    prev = None
    # 逐条反对角线推进：dp[i,j] 只依赖 (i-1,j-1),(i-1,j),(i,j-1)
    dp = np.full((n, m), np.inf, np.float32)
    for s in range(D):
        i0 = max(0, s - (m - 1))
        i1 = min(n - 1, s)
        ii = np.arange(i0, i1 + 1)
        jj = s - ii
        up = np.where(ii > 0, dp[ii - 1, jj], np.inf)
        left = np.where(jj > 0, dp[ii, jj - 1], np.inf)
        diag = np.where((ii > 0) & (jj > 0), dp[ii - 1, jj - 1], np.inf)
        if s == 0:
            b = np.zeros(1, np.float32)
        else:
            b = np.minimum(np.minimum(up, left), diag)
        dp[ii, jj] = C[ii, jj] + b
    return float(dp[n - 1, m - 1])


def weighted_dtw(pred_seq, gt_seq):
    total = 0.0
    for a, b, w in ((0, 15, 1.0 / 15.0), (15, 17, 1.0), (17, 25, 1.0 / 8.0)):
        total += w * dtw_np(pred_seq[:, a:b], gt_seq[:, a:b])
    return total


_FR_G = {}


def _fr_init(gt_path, pred_path, M_path):
    _FR_G["gt"] = np.load(gt_path)          # (N,T,D) float32
    _FR_G["pred"] = np.load(pred_path, mmap_mode="r")
    _FR_G["M"] = np.load(M_path)
    _FR_G["gt_list"] = np.load(gt_path)


def _fr_one(n):
    js = np.flatnonzero(_FR_G["M"][n])
    gt = _FR_G["gt_list"]
    p = np.asarray(_FR_G["pred"][n], np.float32)
    s = 0.0
    for k in range(p.shape[0]):
        s += min(weighted_dtw(p[k], gt[j]) for j in js)
    return s


def frdist_parallel(pred, gt, M, max_n=None, workers=6, verbose=True):
    N, K, Ti, D = pred.shape
    n_use = N if max_n in (None, 0) else min(max_n, N)
    t0 = time.time()
    total = 0.0
    if workers <= 1:
        for n in range(n_use):
            js = np.flatnonzero(M[n])
            p = np.asarray(pred[n], np.float32)
            s = 0.0
            for k in range(K):
                s += min(weighted_dtw(p[k], gt[j]) for j in js)
            total += s
            if verbose and (n + 1) % 10 == 0:
                print("    FRdist %d/%d  %.0fs  running=%.2f" % (n + 1, n_use, time.time() - t0, total / (n + 1)), flush=True)
    else:
        # 用全局变量传递大数据（pred 是 mmap，可被多进程继承/打开）
        global _FR_G
        _FR_G = {"gt": gt, "pred": None, "M": M}
        # 为避免把 814MB 的 pred 经 pickle 传给子进程，保存到临时 npy 路径
        tmp = os.path.join(os.environ.get("TEMP", "."), "_wb_frdist_pred_tmp.npy")
        np.save(tmp, pred)
        # 子进程用 pred 文件；gt 走共享内存更省事：保存临时文件
        tmp_gt = os.path.join(os.environ.get("TEMP", "."), "_wb_frdist_gt_tmp.npy")
        np.save(tmp_gt, gt.astype(np.float32))
        with ProcessPoolExecutor(max_workers=workers, initializer=_fr_init,
                                 initargs=(tmp_gt, tmp, LINGJU_LU)) as ex:
            for i, s in enumerate(ex.map(_fr_one, range(n_use), chunksize=4)):
                total += s
                if verbose and (i + 1) % 20 == 0:
                    print("    FRdist %d/%d  %.0fs  running=%.2f" % (i + 1, n_use, time.time() - t0, total / (i + 1)), flush=True)
        try:
            os.remove(tmp)
            os.remove(tmp_gt)
        except OSError:
            pass
    return total / n_use



# ----------------------------------------------------------------------
# FRdist 的 numba 加速版（与官方加权 DTW 同式）
# ----------------------------------------------------------------------
try:
    from numba import njit, prange, set_num_threads as _nb_threads
    _YOU_NUMBA = True
except Exception:
    _YOU_NUMBA = False


if _YOU_NUMBA:
    @njit(fastmath=True)
    def dtw_njit(A, B):
        n = A.shape[0]
        m = B.shape[0]
        d = A.shape[1]
        prev = np.full(m + 1, np.inf, np.float32)
        cur = np.full(m + 1, np.inf, np.float32)
        prev[0] = 0.0
        for i in range(1, n + 1):
            cur[0] = np.inf
            for j in range(1, m + 1):
                s = 0.0
                for q in range(d):
                    t = A[i - 1, q] - B[j - 1, q]
                    s += t * t
                a = prev[j]
                b = cur[j - 1]
                c = prev[j - 1]
                mn = a if a < b else b
                if c < mn:
                    mn = c
                cur[j] = np.float32(np.sqrt(s)) + mn
            for j in range(m + 1):
                prev[j] = cur[j]
        return prev[m]

    @njit(fastmath=True)
    def weighted_dtw_njit(P, G):
        return (dtw_njit(P[:, 0:15], G[:, 0:15]) / 15.0
                + dtw_njit(P[:, 15:17], G[:, 15:17])
                + dtw_njit(P[:, 17:25], G[:, 17:25]) / 8.0)

    @njit(parallel=True, fastmath=True)
    def _frdist_numba(pred, gt, nbr_idx, nbr_ptr, n_use):
        N, K, T, D = pred.shape
        out = np.zeros(N, np.float32)
        for n in prange(n_use):
            s = 0.0
            a = nbr_ptr[n]
            b = nbr_ptr[n + 1]
            for k in range(K):
                best = np.inf
                for q in range(a, b):
                    j = nbr_idx[q]
                    d = weighted_dtw_njit(pred[n, k], gt[j])
                    if d < best:
                        best = d
                s += best
            out[n] = s
        return out


def frdist_numba(pred, gt, M, max_n=0, threads=16, verbose=True):
    """pred (N,K,T,D) float32/可 memmap；gt (N,T,D) float32；返回 (1/n_use)Σ_nΣ_k min_j d"""
    if not _YOU_NUMBA:
        raise RuntimeError("numba 不可用")
    N = pred.shape[0]
    n_use = N if max_n in (None, 0) else min(max_n, N)
    nbr_idx, ptr = [], [0]
    for n in range(N):
        js = np.flatnonzero(M[n]).astype(np.int64)
        nbr_idx.extend(js.tolist())
        ptr.append(len(nbr_idx))
    nbr_idx = np.asarray(nbr_idx, np.int64)
    ptr = np.asarray(ptr, np.int64)
    _nb_threads(int(threads))
    t0 = time.time()
    pred = np.ascontiguousarray(pred) if not isinstance(pred, np.memmap) else pred
    out = _frdist_numba(pred, gt, nbr_idx, ptr, n_use)
    if verbose:
        print("    FRdist(numba) %d 样本 %.0fs  mean=%.3f" % (n_use, time.time() - t0, float(out[:n_use].sum()) / n_use), flush=True)
    return float(out[:n_use].sum()) / n_use


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prediction", required=True)
    ap.add_argument("--metrics", default="frcorr,frdiv,frdvs,frvar,frsyn")
    ap.add_argument("--frdist_max", type=int, default=0, help="FRdist 只算前 n 个样本（0=全量）")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--output_json", default=None)
    ap.add_argument("--max_n", type=int, default=0, help="其它指标也只算前 n 个（调试用，0=全量）")
    a = ap.parse_args()
    metrics = [s.strip().lower() for s in a.metrics.split(",") if s.strip()]
    off = _zairu_guanfang()

    t0 = time.time()
    pred = np.load(a.prediction, mmap_mode="r")
    print("[自评] prediction:", pred.shape, pred.dtype, "%.1f MB" % (os.path.getsize(a.prediction) / 1e6))
    M = np.load(LINGJU_LU)
    speaker_gt, listener_gt = du_zhenzhi()
    n_use = pred.shape[0] if a.max_n in (None, 0) else min(a.max_n, pred.shape[0])
    print("[自评] 载入真值 %d 条，用 %d 条；%.0fs" % (len(speaker_gt), n_use, time.time() - t0), flush=True)
    pred_u = pred[:n_use]
    res = {}

    if "frcorr" in metrics or "frcorr*" in metrics:
        v = frcorr_fast(pred_u, listener_gt, M)
        res["FRCorr"] = v
        res["FRCorr*"] = v
        res["FRCorr/K"] = v / pred.shape[1]
        print("[自评] FRCorr = %.4f (单条平均 %.4f)" % (v, v / pred.shape[1]), flush=True)
    if "frdiv" in metrics:
        v = off.compute_frdiv(pred_u)
        res["FRDiv"] = v
        res["FRDiv(table)"] = v * 100
        print("[自评] FRDiv = %.4f (表内 ×100 = %.2f)" % (v, v * 100), flush=True)
    if "frdvs" in metrics:
        v = off.compute_frdvs(pred_u)
        res["FRDvs"] = v
        res["FRDvs(table)"] = v * 100
        print("[自评] FRDvs = %.4f (表内 ×100 = %.2f)" % (v, v * 100), flush=True)
    if "frvar" in metrics:
        v = off.compute_frvar(pred_u)
        res["FRVar"] = v
        res["FRVar(table)"] = v * 100
        print("[自评] FRVar = %.4f (表内 ×100 = %.2f)" % (v, v * 100), flush=True)
    if "frsyn" in metrics:
        v = frsyn_fast(pred_u, speaker_gt)
        res["FRSyn"] = v
        print("[自评] FRSyn = %.3f" % v, flush=True)
    if "frdist" in metrics:
        if _YOU_NUMBA:
            v = frdist_numba(pred, listener_gt, M, max_n=a.frdist_max, threads=max(1, a.workers * 2))
        else:
            v = frdist_parallel(pred, listener_gt, M, max_n=a.frdist_max, workers=a.workers)
        res["FRdist"] = v
        if a.frdist_max not in (None, 0) and a.frdist_max < pred.shape[0]:
            res["FRdist_subset_n"] = a.frdist_max
        print("[自评] FRdist = %.3f" % v, flush=True)

    res["n_eval"] = int(n_use)
    res["seconds"] = round(time.time() - t0, 1)
    print("[自评] 结果:", json.dumps(res, ensure_ascii=False))
    out = a.output_json or os.path.splitext(a.prediction)[0] + "_metrics.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("[自评] 已写", out)


if __name__ == "__main__":
    main()
