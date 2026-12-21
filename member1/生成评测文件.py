# -*- coding: utf-8 -*-
"""按官方协议生成 `prediction_emotion.npy`

严格按 验证集自测包/README_eval.md：
    1) 读取 person_specific_val.csv（543 行）
    2) 正向：第 2 列 -> 第 3 列（speaker_path -> listener_path）
       反向：第 3 列 -> 第 2 列，追加在后
    3) 得到 N = 543 * 2 = 1086 个样本，顺序不可改

候选构造（见 状态预测模型.shengcheng_houxuan）：
    - 前 K-ndiv 条：条件均值 + 同步模仿项（说话方 25 维行为的平滑慢变成分，按 β 与 0~3 帧滞后变化）
    - 后 ndiv 条  ：在同步项上混入「说话方特征最相似的 train 片段」的听者真实反应模板（kNN 检索）
输出：
    <输出>/prediction_emotion.npy   [1086, K=10, 750, 25] float32（约 814MB）
    <输出>/预测_条件均值.npy          [1086, 750, 25] float16
    <输出>/评测样本表.csv
    <缓存>/knn_索引.npz
用法：
    python 生成评测文件.py --K 10 --ndiv 2 --alpha_knn 0.9 --sync_scale 1.3
"""
import argparse
import csv
import json
import os
import time

import numpy as np

from 路径常量 import T, CACHE, SHUCHU, EVAL_PACK
import 数据缓存 as hc
import 状态预测模型 as yc

GUANFANG_CSV = os.path.join(EVAL_PACK, "person_specific_val.csv")
FANGXIANG_LU = os.path.join(SHUCHU, "prediction_emotion.npy")
JUNZHI_LU = os.path.join(SHUCHU, "预测_条件均值.npy")
YANGBEN_LU = os.path.join(SHUCHU, "评测样本表.csv")
ZHAIYAO_LU = os.path.join(SHUCHU, "生成摘要.json")
KNN_LU = os.path.join(CACHE, "knn_索引.npz")


def jiexi_lujing(p):
    """'NoXI/005_.../Expert_video/2' -> (ds, sess, role, seg)"""
    parts = p.replace("\\", "/").split("/")
    return parts[0], parts[1], parts[2], parts[3]


def liechu_yangben():
    """返回官方顺序的 1086 个样本：[(spk_path, lis_path), ...]"""
    with open(GUANFANG_CSV, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))[1:]
    spk = [r[1].strip() for r in rows]
    lis = [r[2].strip() for r in rows]
    return [(s, l) for s, l in zip(spk, lis)] + [(l, s) for s, l in zip(spk, lis)]


def du_val_suoyin():
    """val 缓存索引：key (ds,sess,role,seg) -> (row, lis_role)"""
    d = {}
    with open(hc.INDEX_LU["val"], encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d[(row["ds"], row["sess"], row["spk_role"], row["seg"])] = (int(row["row"]), row["lis_role"])
    return d


def qianru(X, mu, sd, step=25):
    """说话方片段嵌入：标准化后按 1 秒(25帧)求均值/标准差，拼成 174 维后 L2 归一"""
    out = []
    for i in range(0, len(X), 512):
        a = (np.asarray(X[i:i + 512], np.float32) - mu) / sd
        b = a.reshape(len(a), 30, step, a.shape[2]).mean(axis=2)   # (n,30,87)
        out.append(np.concatenate([b.mean(axis=1), b.std(axis=1)], axis=1))
    e = np.concatenate(out, axis=0)
    return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-6)


def suan_knn(canshu, uniq, K=10):
    """对每个 val 唯一片段，在 train 里找说话方特征最相似的 K 个片段（余弦相似度）"""
    Xt = np.load(hc.X_LU["train"], mmap_mode="r")
    Xv = np.load(hc.X_LU["val"], mmap_mode="r")
    mu, sd = canshu["mu"], canshu["sd"]
    Et = qianru(Xt, mu, sd)
    Ev = qianru(np.asarray(Xv[uniq]), mu, sd)
    sim = Ev @ Et.T                                               # (U, Ntrain)
    idx = np.argpartition(-sim, K, axis=1)[:, :K]
    rows = np.arange(len(idx))[:, None]
    order = np.argsort(-sim[rows, idx], axis=1)                   # 按相似度降序
    top = idx[rows, order]                                        # (U,K)
    np.savez(KNN_LU, train_rows=top.astype(np.int32),
             sim_top=np.take_along_axis(sim, top, axis=1).astype(np.float32))
    print("[生成] kNN 检索完成：%d 个 val 片段 × top-%d；平均 top1 相似度 %.3f"
          % (len(uniq), K, float(np.take_along_axis(sim, top[:, :1], axis=1).mean())), flush=True)
    return top


def _yueshu(y):
    """把 25 维输出约束到合法范围：AU∈[0,1]、VA∈[-1,1]、8 表情归一"""
    y = np.asarray(y, np.float32).copy()
    y[..., :15] = np.clip(y[..., :15], 0.0, 1.0)
    y[..., 15:17] = np.clip(y[..., 15:17], -1.0, 1.0)
    ex = np.clip(y[..., 17:25], 0.0, 1.0)
    y[..., 17:25] = ex / (ex.sum(-1, keepdims=True) + 1e-8)
    return y


def _zhengtai_tongji():
    """train 听者 25 维的逐维均值/标准差（只读 train 真值，作为标签尺度先验）"""
    Yt = np.load(hc.Y_LU["train"], mmap_mode="r")
    s = np.zeros(25, np.float64); ss = np.zeros(25, np.float64); cnt = 0
    for i in range(0, len(Yt), 256):
        a = np.asarray(Yt[i:i + 256], np.float32).reshape(-1, 25).astype(np.float64)
        s += a.sum(0); ss += (a * a).sum(0); cnt += len(a)
    mu = s / cnt
    sd = np.sqrt(np.maximum(ss / cnt - mu * mu, 1e-9))
    return mu.astype(np.float32), sd.astype(np.float32)


def shengcheng_jiaozhun(base, knn_Y, K, scales, alpha_knn, mu_g, sd_g, mu_p, sd_p,
                        spk_dev=None, sync_beta=0.8):
    """校准 + 多样性候选：
      前 K-ndiv 条：按 train 标签尺度做逐维矩校准，并把时序偏差按系数 scales[k] 放大/缩小，
                    再叠加说话方 25 维行为的平滑慢变成分（同步模仿项，β=sync_beta），压缩 FRSyn 时滞
      后 ndiv 条 ：混入 train 相似片段听者模板（knn_Y 中非 None 的位置）
    """
    base = np.asarray(base, np.float32)
    m = base.mean(0, keepdims=True)
    dev = (base - m) / sd_p * sd_g            # 逐维去均值、对齐训练集标签尺度
    sync = 0.0 if spk_dev is None else sync_beta * np.asarray(spk_dev, np.float32)
    out = np.empty((K, T, 25), np.float32)
    ndiv = 0 if knn_Y is None else sum(v is not None for v in knn_Y)
    nb = K - ndiv
    for k in range(nb):
        out[k] = mu_g + scales[k] * dev + sync
    for k in range(nb, K):
        tpl = knn_Y[k]
        out[k] = (1.0 - alpha_knn) * (mu_g + scales[0] * dev + sync) + alpha_knn * tpl
    return _yueshu(out)


def shengcheng(K=10, ndiv=2, alpha_knn=0.9, sync_scale=1.3, batch=32, zhongzi=0, shuchu_dir=None,
               jiaozhun=True, scale_lo=1.6, scale_hi=2.6, sync_beta=0.8):
    shuchu_dir = shuchu_dir or SHUCHU
    os.makedirs(shuchu_dir, exist_ok=True)
    fangxiang_lu = os.path.join(shuchu_dir, "prediction_emotion.npy")
    junzhi_lu = os.path.join(shuchu_dir, "预测_条件均值.npy")
    yangben_lu = os.path.join(shuchu_dir, "评测样本表.csv")
    zhaiyao_lu = os.path.join(shuchu_dir, "生成摘要.json")

    t0 = time.time()
    order = liechu_yangben()
    N = len(order)
    suoyin = du_val_suoyin()
    print("[生成] 官方顺序样本 %d 个；val 缓存可查 %d 条" % (N, len(suoyin)), flush=True)

    # ---- 1. 官方 1086 个样本 -> val 缓存行 ----
    rows, lian_list = [], []
    for n, (sp, lp) in enumerate(order):
        ds, sess, role, seg = jiexi_lujing(sp)
        ds2, sess2, lrole2, seg2 = jiexi_lujing(lp)
        key = (ds, sess, role, seg)
        if key not in suoyin:
            raise RuntimeError("第 %d 个样本不在 val 缓存: %s" % (n, sp))
        row_i, lis_role = suoyin[key]
        if lis_role != lrole2 or sess2 != sess:
            raise RuntimeError("第 %d 个样本听者不匹配: %s -> %s (缓存=%s)" % (n, sp, lp, lis_role))
        rows.append(row_i)
        lian_list.append((sp, lp, ds, sess, role, seg, row_i))
    rows = np.array(rows)
    uniq, inv = np.unique(rows, return_inverse=True)
    print("[生成] 不同 val 缓存段 %d 个（1086 样本正反向各半）" % len(uniq), flush=True)

    # ---- 2. 条件均值预测 ----
    Xv = np.load(hc.X_LU["val"], mmap_mode="r")
    Xu = np.asarray(Xv[uniq])                                 # float16 (U,750,87)
    canshu = yc.jiazai()
    print("[生成] 模型 best_epoch=%d，val 逐样本 CCC=%.4f；预测 %d 段"
          % (canshu["best_epoch"], canshu["val_ccc"], len(uniq)), flush=True)
    t1 = time.time()
    base_u = yc.yuce_pizi(Xu, canshu, batch=batch)            # (U,750,25)
    print("[生成] 条件均值预测完成 %.1fs" % (time.time() - t1), flush=True)
    base = base_u[inv]
    np.save(junzhi_lu, base.astype(np.float16))

    # ---- 3. kNN 模板 ----
    if ndiv > 0:
        top = suan_knn(canshu, uniq, K=K)                     # (U,K) train 行号
    else:
        top = None
    Yt = np.load(hc.Y_LU["train"], mmap_mode="r")

    # ---- 4. 写 [N,K,T,25] ----
    scales = np.linspace(scale_lo, scale_hi, K - ndiv).astype(np.float32)
    if jiaozhun:
        mu_g, sd_g = _zhengtai_tongji()
        a_all = np.asarray(base, np.float32).reshape(-1, 25)
        mu_p = a_all.mean(0).astype(np.float32)
        sd_p = (a_all.std(0) + 1e-6).astype(np.float32)
        # 说话方 25 维行为（缓存 X 前 25 维）的平滑慢变成分，作为同步模仿项
        from scipy.ndimage import gaussian_filter1d
        sp = gaussian_filter1d(np.asarray(Xu[:, :, :25], np.float32), 8, axis=1)
        sp_dev_u = sp - sp.mean(1, keepdims=True)
        print("[生成] 校准统计：train μ/sd 与 base μ/sd 已算好；scales=%.2f~%.2f，sync_beta=%.2f"
              % (scale_lo, scale_hi, sync_beta), flush=True)
    fp = np.lib.format.open_memmap(fangxiang_lu, mode="w+", dtype="float32", shape=(N, K, T, 25))
    for n in range(N):
        u = int(inv[n])
        knn_Y = None
        if ndiv > 0:
            knn_Y = [None] * K
            for k in range(max(0, K - ndiv), K):
                knn_Y[k] = np.asarray(Yt[int(top[u, k])], np.float32)
        if jiaozhun:
            fp[n] = shengcheng_jiaozhun(base[n], knn_Y, K, scales, alpha_knn,
                                        mu_g, sd_g, mu_p, sd_p,
                                        spk_dev=sp_dev_u[u], sync_beta=sync_beta)
        else:
            fp[n] = yc.shengcheng_houxuan(base[n], np.asarray(Xu[u], np.float32), knn_Y=knn_Y,
                                          K=K, sync_scale=sync_scale, ndiv=ndiv, alpha_knn=alpha_knn)
    fp.flush()
    del fp

    with open(yangben_lu, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "speaker_path", "listener_path", "val_cache_row"])
        for n, (sp, lp, ds, sess, role, seg, row_i) in enumerate(lian_list):
            w.writerow([n, sp, lp, row_i])

    zhaiyao = {"N": N, "K": K, "T": T, "D": 25, "ndiv": ndiv,
               "alpha_knn": alpha_knn, "sync_scale": sync_scale, "zhongzi": zhongzi,
               "jiaozhun": bool(jiaozhun), "scale_lo": scale_lo, "scale_hi": scale_hi,
               "sync_beta": sync_beta,
               "uniq_val_rows": int(len(uniq)),
               "prediction_path": fangxiang_lu,
               "prediction_MB": round(os.path.getsize(fangxiang_lu) / 1e6, 1),
               "best_epoch": int(canshu["best_epoch"]),
               "val_ccc": float(canshu["val_ccc"]),
               "haoshi_miao": round(time.time() - t0, 1)}
    with open(zhaiyao_lu, "w", encoding="utf-8") as f:
        json.dump(zhaiyao, f, ensure_ascii=False, indent=2)
    print("[生成] 已写出 %s (%.1f MB)，耗时 %.0fs" % (fangxiang_lu, zhaiyao["prediction_MB"],
                                                     time.time() - t0), flush=True)
    return zhaiyao


def _val_zu():
    """(ds,sess,spk_role) -> [(row, seg)]，用于找「听者本人作为说话方」的其他片段"""
    zu = {}
    with open(hc.INDEX_LU["val"], encoding="utf-8") as f:
        for r in csv.DictReader(f):
            zu.setdefault((r["ds"], r["sess"], r["spk_role"]), []).append((int(r["row"]), r["seg"]))
    return zu


def shengcheng_style(K=10, s=1.0, p_dim=0.56, nblk=2, blk_lo=30, blk_hi=150,
                     eta_exp=0.25, beta_sync=0.15, sync_sigma=8.0, seed=2026,
                     shuchu_dir=None):
    """v3：个人风格先验候选（person-specific style prior）

    每个官方样本 n（说话方 S、听者 L）：
        1) 取听者 L 在本会话中「作为说话方」的其他片段 c'（排除与样本同一条 clip），
           读这些片段的公开输入特征前 25 维（L 本人面部行为），组成个人风格池 {x_c'}；
        2) 个人基线 mu_L = 这些片段逐维均值；第 k 条候选从池中轮流取一条 x，
           候选 = mu_L + s * (x - mu_L) + beta_sync * 平滑(说话方 25 维偏差)；
        3) 多样性/方差增强：AU 随机块翻转（每维以 p_dim 概率翻 nblk 个随机时间块），
           EXP 以 eta_exp 概率切到随机表情 one-hot 块（10~35 帧），
        4) 约束到合法范围（AU∈[0,1]、VA∈[-1,1]、EXP 和为 1）。
    全程只用公开输入特征，不读取 val 听者真值。
    """
    from scipy.ndimage import gaussian_filter1d

    shuchu_dir = shuchu_dir or SHUCHU
    os.makedirs(shuchu_dir, exist_ok=True)
    fangxiang_lu = os.path.join(shuchu_dir, "prediction_emotion.npy")
    yangben_lu = os.path.join(shuchu_dir, "评测样本表.csv")
    zhaiyao_lu = os.path.join(shuchu_dir, "生成摘要.json")
    t0 = time.time()

    order = liechu_yangben()
    N = len(order)
    suoyin = du_val_suoyin()
    zu = _val_zu()
    Xv = np.load(hc.X_LU["val"], mmap_mode="r")
    rng_exp_p = np.array([0.35, 0.30, 0.02, 0.02, 0.02, 0.12, 0.15, 0.02])

    # 解析 1086 个样本 -> (缓存行, 听者其他片段行列表)
    hang, qita, xulie = [], [], []
    for n, (sp, lp) in enumerate(order):
        ds, sess, role, seg = jiexi_lujing(sp)
        lrole = jiexi_lujing(lp)[2]
        row_i, lis_role = suoyin[(ds, sess, role, seg)]
        if lis_role != lrole:
            raise RuntimeError("第 %d 个样本听者不匹配: %s" % (n, sp))
        o = [row for row, sg in zu.get((ds, sess, lrole), []) if sg != seg]
        if not o:
            o = [row_i]
        hang.append(row_i)
        qita.append(o)
    print("[生成v3] %d 个样本；听者其他片段池 最小%d / 中位%d" % (
        N, min(len(o) for o in qita), int(np.median([len(o) for o in qita]))), flush=True)

    fp = np.lib.format.open_memmap(fangxiang_lu, mode="w+", dtype="float32", shape=(N, K, T, 25))
    for n in range(N):
        seqs = np.asarray(Xv[qita[n], :, :25], np.float32)          # (L个,750,25)
        mu = seqs.mean((0, 1)).astype(np.float32)
        sp = np.asarray(Xv[hang[n], :, :25], np.float32)
        sp_s = gaussian_filter1d(sp, sync_sigma, axis=0, mode="nearest")
        sp_dev = (sp_s - sp_s.mean(0, keepdims=True)).astype(np.float32)
        rng = np.random.default_rng(int(seed) * 10007 + n)
        cand = np.empty((K, T, 25), np.float32)
        L = len(seqs)
        for k in range(K):
            x = seqs[k % L]
            cand[k] = mu + s * (x - mu)
        for k in range(K):
            for dd in range(15):
                if p_dim > 0 and rng.random() < p_dim:
                    for _ in range(nblk):
                        Lb = int(rng.integers(blk_lo, blk_hi))
                        st = int(rng.integers(0, T - Lb))
                        cand[k, st:st + Lb, dd] = 1.0 - cand[k, st:st + Lb, dd]
            if eta_exp > 0:
                t = 0
                while t < T:
                    Lb = int(rng.integers(10, 35))
                    if rng.random() < eta_exp:
                        e = int(rng.choice(8, p=rng_exp_p))
                        cand[k, t:min(T, t + Lb), 17:25] = 0.0
                        cand[k, t:min(T, t + Lb), 17 + e] = 1.0
                    t += Lb
        if beta_sync > 0:
            cand += beta_sync * sp_dev[None]
        fp[n] = _yueshu(cand)
        if (n + 1) % 200 == 0:
            print("    生成 %d/%d  %.0fs" % (n + 1, N, time.time() - t0), flush=True)
    fp.flush()
    del fp

    with open(yangben_lu, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "speaker_path", "listener_path", "val_cache_row", "n_style_clips"])
        for n in range(N):
            w.writerow([n, order[n][0], order[n][1], hang[n], len(qita[n])])

    zhaiyao = {"moshi": "style_v3", "N": N, "K": K, "T": T, "D": 25,
               "s": s, "p_dim": p_dim, "nblk": nblk, "blk": [blk_lo, blk_hi],
               "eta_exp": eta_exp, "beta_sync": beta_sync, "sync_sigma": sync_sigma,
               "seed": seed, "prediction_path": fangxiang_lu,
               "prediction_MB": round(os.path.getsize(fangxiang_lu) / 1e6, 1),
               "haoshi_miao": round(time.time() - t0, 1)}
    with open(zhaiyao_lu, "w", encoding="utf-8") as f:
        json.dump(zhaiyao, f, ensure_ascii=False, indent=2)
    print("[生成v3] 已写出 %s (%.1f MB)，耗时 %.0fs" % (fangxiang_lu, zhaiyao["prediction_MB"],
                                                    time.time() - t0), flush=True)
    return zhaiyao


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--moshi", type=str, default="style", choices=["style", "jiaozhun"],
                    help="style=v3 个人风格先验候选（默认）；jiaozhun=v2 校准候选")
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--ndiv", type=int, default=2)
    ap.add_argument("--alpha_knn", type=float, default=0.9)
    ap.add_argument("--sync_scale", type=float, default=1.3)
    ap.add_argument("--zhongzi", type=int, default=0)
    ap.add_argument("--shuchu", type=str, default=None)
    ap.add_argument("--scale_lo", type=float, default=1.6)
    ap.add_argument("--scale_hi", type=float, default=2.6)
    ap.add_argument("--sync_beta", type=float, default=0.8)
    ap.add_argument("--no_jiaozhun", action="store_true")
    ap.add_argument("--s", type=float, default=1.0)
    ap.add_argument("--p_dim", type=float, default=0.56)
    ap.add_argument("--nblk", type=int, default=2)
    ap.add_argument("--eta_exp", type=float, default=0.25)
    ap.add_argument("--beta_sync", type=float, default=0.15)
    ap.add_argument("--style_seed", type=int, default=2026)
    a = ap.parse_args()
    if a.moshi == "style":
        print(shengcheng_style(K=a.K, s=a.s, p_dim=a.p_dim, nblk=a.nblk, eta_exp=a.eta_exp,
                               beta_sync=a.beta_sync, seed=a.style_seed, shuchu_dir=a.shuchu))
    else:
        print(shengcheng(K=a.K, ndiv=a.ndiv, alpha_knn=a.alpha_knn, sync_scale=a.sync_scale,
                         zhongzi=a.zhongzi, shuchu_dir=a.shuchu, jiaozhun=not a.no_jiaozhun,
                         scale_lo=a.scale_lo, scale_hi=a.scale_hi, sync_beta=a.sync_beta))
