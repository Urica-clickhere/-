# -*- coding: utf-8 -*-
"""成员一 全量数据缓存：把 train / val 全部片段做成统一的两份数组

产物（都在 缓存/ 下）：
    index_train.csv / index_val.csv   每行一段：谁对谁、路径、行号
    train_X.npy  (N,750,87) float16   说话方三路特征 [25 维行为 + 58 维 3DMM + 4 维声学]
    train_Y.npy  (N,750,25) float16   听者 25 维真实反应（训练标签）
    val_X.npy / val_Y.npy              同结构（val_Y 只用于自评，不进训练）
    feature_stats.npz                  train_X 的逐维均值/标准差（用于标准化）

用法：
    python 数据缓存.py                # 全量重建
    python 数据缓存.py --check        # 只检查缓存是否完整
"""
import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from 路径常量 import (T, TRAIN, VAL, CACHE, juese_zhuan_person, lingyige_juese)
import 读取数据 as du
import 三路编码 as bm

X_DIM = 87   # 25 + 58 + 4
Y_DIM = 25
SPLIT_DIR = {"train": TRAIN, "val": VAL}
X_LU = {s: os.path.join(CACHE, "train_X.npy" if s == "train" else "val_X.npy")
        for s in SPLIT_DIR}
Y_LU = {s: os.path.join(CACHE, "train_Y.npy" if s == "train" else "val_Y.npy")
        for s in SPLIT_DIR}
INDEX_LU = {s: os.path.join(CACHE, "index_%s.csv" % s) for s in SPLIT_DIR}
TONGJI_LU = os.path.join(CACHE, "feature_stats.npz")


def _liechu_renwu(split):
    """列出该 split 下所有可用的「说话方 -> 听者」片段任务"""
    root = SPLIT_DIR[split]
    renwu = []
    for ds in ("NoXI", "RECOLA"):
        for sess in du.liechu_sessions(root, ds):
            p = os.path.join(root, "3D_FV_files", ds, sess)
            if not os.path.isdir(p):
                continue
            roles = [x for x in du.real_names(p) if os.path.isdir(os.path.join(p, x))]
            for spk in roles:
                try:
                    lis = lingyige_juese(ds, spk)
                except KeyError:
                    continue
                if lis not in roles:
                    continue
                spk_p = juese_zhuan_person(ds, spk)
                lis_p = juese_zhuan_person(ds, lis)
                for seg in du.liechu_clips(root, ds, sess, spk):
                    # 三段文件必须都在：说话方 3DMM / 音频 / 25维，听者 25维
                    need = [
                        du.p_lian(root, ds, sess, spk, seg),
                        du.p_yin(root, ds, sess, spk, seg),
                        du.p_biaoqian(root, ds, sess, spk_p, seg),
                        du.p_biaoqian(root, ds, sess, lis_p, seg),
                    ]
                    if not all(os.path.isfile(q) for q in need):
                        continue
                    renwu.append((ds, sess, spk, lis, spk_p, lis_p, seg))
    return renwu


def _chuli_yiduan(renwu):
    """单个片段的读取 + 编码，返回 (X float16, Y float16) 或 (None, 跳过原因)"""
    ds, sess, spk, lis, spk_p, lis_p, seg = renwu
    root = _CHULI_ROOT
    try:
        lian = du.dulian(du.p_lian(root, ds, sess, spk, seg))              # (750,58)
        yin, sr = du.duyinpin(du.p_yin(root, ds, sess, spk, seg))          # (750,1764,2)
        spk_lab = du.dubiaoqian(du.p_biaoqian(root, ds, sess, spk_p, seg))  # (750,25)
        lis_lab = du.dubiaoqian(du.p_biaoqian(root, ds, sess, lis_p, seg))  # (750,25)
        yin_f = bm.yinbianma(yin, sr)                                       # (750,4)
    except Exception as e:  # 个别坏文件不阻断全量
        return None, repr(e)
    if lian.shape[0] < T or spk_lab.shape[0] < T or lis_lab.shape[0] < T:
        return None, "short"
    X = np.concatenate([spk_lab[:T], lian[:T], yin_f[:T]], axis=1).astype(np.float16)
    Y = lis_lab[:T].astype(np.float16)
    return (X, Y), ""


def _init_worker(root):
    global _CHULI_ROOT
    _CHULI_ROOT = root


def jiancun(split, gongren=12):
    """重建某个 split 的缓存"""
    t0 = time.time()
    root = SPLIT_DIR[split]
    os.makedirs(CACHE, exist_ok=True)
    renwu = _liechu_renwu(split)
    print("[%s] 待处理片段 %d" % (split, len(renwu)), flush=True)

    Xs, Ys, metas, skip = [], [], [], []
    with ProcessPoolExecutor(max_workers=gongren, initializer=_init_worker, initargs=(root,)) as ex:
        for i, (renwu_i, (res, why)) in enumerate(zip(renwu, ex.map(_chuli_yiduan, renwu, chunksize=8))):
            if res is None:
                skip.append((renwu_i, why))
            else:
                X, Y = res
                Xs.append(X)
                Ys.append(Y)
                metas.append(renwu_i)
            if (i + 1) % 400 == 0:
                print("[%s] %d/%d  已成功 %d 跳过 %d  %.0fs"
                      % (split, i + 1, len(renwu), len(Xs), len(skip), time.time() - t0), flush=True)

    X = np.stack(Xs)
    Y = np.stack(Ys)
    np.save(X_LU[split], X)
    np.save(Y_LU[split], Y)
    with open(INDEX_LU[split], "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "ds", "sess", "spk_role", "lis_role", "spk_person", "lis_person", "seg"])
        for i, (ds, sess, spk, lis, spk_p, lis_p, seg) in enumerate(metas):
            w.writerow([i, ds, sess, spk, lis, spk_p, lis_p, seg])
    print("[%s] 完成：%d 段（跳过 %d），X %s，Y %s，耗时 %.1fs"
          % (split, len(metas), len(skip), X.shape, Y.shape, time.time() - t0), flush=True)
    if skip:
        with open(os.path.join(CACHE, "skip_%s.txt" % split), "w", encoding="utf-8") as f:
            for r, why in skip[:200]:
                f.write("%s\t%s\n" % ("|".join(r), why))
        print("[%s] 跳过示例：%s" % (split, skip[:3]), flush=True)
    return X.shape[0]


def suan_tongji(fenkuai=64):
    """在 train_X 上流式算逐维均值/标准差（float64 累加），存 feature_stats.npz"""
    X = np.load(X_LU["train"], mmap_mode="r")
    n, t, d = X.shape
    s = np.zeros(d, np.float64)
    ss = np.zeros(d, np.float64)
    cnt = 0
    for i in range(0, n, fenkuai):
        a = X[i:i + fenkuai].astype(np.float32).reshape(-1, d)
        s += a.sum(0)
        ss += (a.astype(np.float64) ** 2).sum(0)
        cnt += a.shape[0]
    mu = s / cnt
    var = np.maximum(ss / cnt - mu * mu, 0.0)
    sd = np.sqrt(var)
    sd = np.where(sd < 1e-6, 1.0, sd)
    # 补充每个输出维的均值/标准差（给候选生成做尺度参考）
    Y = np.load(Y_LU["train"], mmap_mode="r")
    ys = np.zeros(Y_DIM, np.float64)
    yss = np.zeros(Y_DIM, np.float64)
    yc = 0
    for i in range(0, n, fenkuai):
        b = Y[i:i + fenkuai].astype(np.float32).reshape(-1, Y_DIM)
        ys += b.sum(0)
        yss += (b.astype(np.float64) ** 2).sum(0)
        yc += b.shape[0]
    ymu = ys / yc
    ysd = np.sqrt(np.maximum(yss / yc - ymu * ymu, 0.0))
    np.savez(TONGJI_LU, mu=mu.astype(np.float32), sd=sd.astype(np.float32),
             y_mean=ymu.astype(np.float32), y_std=ysd.astype(np.float32), n=int(cnt))
    print("[统计] 样本点 %d，X 均值范围 [%.3f, %.3f]，Y 均值范围 [%.3f, %.3f]"
          % (cnt, mu.min(), mu.max(), ymu.min(), ymu.max()), flush=True)


def du_tongji():
    z = np.load(TONGJI_LU)
    return {k: z[k] for k in z.files}


def zairu(split, index=True):
    """加载整份缓存（float32）；index=True 同时返回 DataFrame 风格的行字典列表"""
    X = np.load(X_LU[split]).astype(np.float32)
    Y = np.load(Y_LU[split]).astype(np.float32)
    if not index:
        return X, Y
    with open(INDEX_LU[split], encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return X, Y, rows


def check():
    ok = True
    for split in ("train", "val"):
        for p in (X_LU[split], Y_LU[split], INDEX_LU[split]):
            if not os.path.isfile(p):
                print("缺失:", p)
                ok = False
    if ok:
        Xt = np.load(X_LU["train"], mmap_mode="r")
        Yt = np.load(Y_LU["train"], mmap_mode="r")
        Xv = np.load(X_LU["val"], mmap_mode="r")
        Yv = np.load(Y_LU["val"], mmap_mode="r")
        with open(INDEX_LU["train"], encoding="utf-8") as f:
            nt = sum(1 for _ in f) - 1
        with open(INDEX_LU["val"], encoding="utf-8") as f:
            nv = sum(1 for _ in f) - 1
        print("train X %s Y %s index %d  ok=%s" % (Xt.shape, Yt.shape, nt, nt == Xt.shape[0]))
        print("val   X %s Y %s index %d  ok=%s" % (Xv.shape, Yv.shape, nv, nv == Xv.shape[0]))
        print("feature_stats:", os.path.isfile(TONGJI_LU))
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--gongren", type=int, default=12)
    a = ap.parse_args()
    if a.check:
        check()
    else:
        for sp in ("train", "val"):
            jiancun(sp, gongren=a.gongren)
        suan_tongji()
        check()
