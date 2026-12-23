# -*- coding: utf-8 -*-
"""候选后处理与多样性调参（在 val 子集上评估官方指标）"""
import numpy as np, time
import 官方指标自评 as gp
import 数据缓存 as hc

M = np.load(gp.LINGJU_LU)
S_GT, L_GT = gp.du_zhenzhi()
B = np.load('输出/预测_条件均值.npy', mmap_mode='r')


def _stats():
    # train listener Y 统计（不碰 val 真值，避免泄漏）
    Yt = np.load(hc.Y_LU['train'], mmap_mode='r')
    n = len(Yt)
    s = np.zeros(25); ss = np.zeros(25); cnt = 0
    for i in range(0, n, 256):
        a = np.asarray(Yt[i:i+256], np.float32).reshape(-1, 25)
        s += a.sum(0); ss += (a*a).sum(0); cnt += len(a)
    mu = s / cnt
    sd = np.sqrt(np.maximum(ss / cnt - mu*mu, 1e-9))
    return mu.astype(np.float32), sd.astype(np.float32)


MU_G, SD_G = _stats()

# base 的统计（同一批 train 上的模型输出？这里用 base 自身在 val 上的统计做映射会把预测方差放大，先看）
MU_P = np.zeros(25, np.float32); SD_P = np.ones(25, np.float32)
_a = np.asarray(B, np.float32).reshape(-1, 25)
MU_P = _a.mean(0); SD_P = _a.std(0) + 1e-6


def yueshu(y):
    y = np.asarray(y, np.float32).copy()
    y[..., :15] = np.clip(y[..., :15], 0, 1)
    y[..., 15:17] = np.clip(y[..., 15:17], -1, 1)
    ex = np.clip(y[..., 17:25], 0, 1)
    y[..., 17:25] = ex / (ex.sum(-1, keepdims=True) + 1e-8)
    return y


def ccc_vec(pred, g):
    mp = pred.mean(1); mg = g.mean(1)
    ap = pred - mp[:, None, :]; ag = g - mg[:, None, :]
    vp = (ap * ap).mean(1); vg = (ag * ag).mean(1)
    cov = np.empty((pred.shape[0], g.shape[0], 25), np.float32)
    for d in range(25):
        cov[:, :, d] = (ap[:, :, d] @ ag[:, :, d].T) / 750.0
    den = vp[:, None, :] + vg[None, :, :] + (mp[:, None, :] - mg[None, :, :]) ** 2 + 1e-8
    return (2 * cov / den).mean(2)


def frcorr_sub(cand, N):
    """cand (N,K,750,25)"""
    tot = 0.0
    for n in range(N):
        js = np.flatnonzero(M[n])
        c = ccc_vec(np.asarray(cand[n], np.float32), L_GT[js])
        tot += float(c.max(1).sum())
    return tot / N


def frdist_sub(cand, N, threads=16):
    pred = np.ascontiguousarray(np.asarray(cand, np.float32))
    return gp.frdist_numba(pred[:N], L_GT, M, max_n=N, threads=threads, verbose=False)


def frdiv_sub(cand, N):
    z = np.asarray(cand[:N], np.float32).reshape(N, cand.shape[1], -1)
    # mean over n of sum_{a!=b}||za-zb||^2 /(K(K-1)D)
    K = z.shape[1]; D = z.shape[2]
    m = z.mean(1, keepdims=True)
    return float(2 * ((z - m) ** 2).sum() / (K * (K - 1) * D) / N * N / N)


def frvar_sub(cand, N):
    return float(np.var(np.asarray(cand[:N], np.float32), axis=2, ddof=1).mean())


def ev1(base_cal, N, tag):
    t0 = time.time()
    cand = yueshu(base_cal)[:, None]
    fc = frcorr_sub(cand, N)
    fd = frdist_sub(cand, N)
    print('%-34s 单候 FRCorr=%.3f (×10=%.3f)  FRdist=%.1f  (%.0fs)'
          % (tag, fc, fc * 10, fd * 10, time.time() - t0), flush=True)


if __name__ == '__main__':
    N = int(__import__('os').environ.get('N', 48))
    b = np.asarray(B[:N], np.float32)
    ev1(b, N, 'T0 raw')
    # T1 全局逐维 affine（用 base 全局统计对齐 train GT 统计）
    t1 = (b - MU_P) / SD_P * SD_G + MU_G
    ev1(t1, N, 'T1 affine global')
    # T2 逐样本去均值 + 放大 + 全局均值
    for a in (1.0, 1.5, 2.0):
        m = b.mean(1, keepdims=True)
        t2 = MU_G + a * (b - m) + 0.0 * m
        ev1(t2, N, 'T2 dev*a + muG a=%.1f' % a)
        t2b = MU_G + a * (b - m) + (m - MU_P)  # 保留样本均值偏差
        ev1(t2b, N, 'T2b a=%.1f keep mean' % a)
    # T3 逐维 affine + 放大
    for a in (1.0, 1.5, 2.0):
        m = b.mean(1, keepdims=True)
        t3 = MU_G + a * (b - m) / SD_P * SD_G
        ev1(t3, N, 'T3 scaled-dev a=%.1f' % a)
