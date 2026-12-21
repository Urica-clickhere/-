# -*- coding: utf-8 -*-
"""摄像头/麦克风实时演示的「前端代理校准」：MediaPipe 人脸特征 -> 官方 83 维特征

背景：
    官方输入 87 维 = 说话方 25 维行为 + 58 维 3DMM + 4 维声学，
    其中 25 维与 58 维是官方用私有管线预提取的，现场用摄像头拿不到。
    本脚本在 train 集视频上，用 MediaPipe FaceLandmarker 提取 58 维代理特征
    （52 blendshapes + 3 姿态角 + 3 平移），再用岭回归线性映射到官方
    25 维行为空间与 58 维 3DMM 空间，保存为 缓存/代理校准.npz。
    实时演示时：摄像头帧 -> MediaPipe 58 维 -> 岭回归 -> 25+58 维；
    音频 4 维由 三路编码.yinbianma 直接算，与训练完全一致。

用法（在本目录下，Python312）：
    python 代理校准.py                 # 默认取 40 段 train 视频拟合，8 段 val 评估
    python 代理校准.py --n_train 24 --n_val 6
"""
import argparse
import csv
import os
import shutil
import sys
import tempfile
import time

import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from 路径常量 import T, BASE_DATA, CACHE, TRAIN, VAL
import 读取数据 as du

MODEL_SRC = os.path.join(CACHE, "mediapipe", "face_landmarker.task")
JIAOZHUN_LU = os.path.join(CACHE, "代理校准.npz")

D_VIS = 58          # 52 blendshapes + 3 姿态角(度) + 3 平移
D_SPK = 25
D_3DMM = 58


# ======================================================================
# MediaPipe 人脸特征
# ======================================================================
def _task_lujing():
    """MediaPipe 的 C++ 层打不开中文路径，复制到纯英文临时路径再用"""
    src = os.path.abspath(MODEL_SRC)
    if not os.path.exists(src):
        raise FileNotFoundError("缺少模型文件: %s（请先下载 face_landmarker.task）" % src)
    dst = os.path.join(tempfile.gettempdir(), "face_landmarker.task")
    if (not os.path.exists(dst)) or os.path.getsize(dst) != os.path.getsize(src):
        shutil.copy(src, dst)
    return dst


def chuangjian_tiquqi():
    """创建 FaceLandmarker（IMAGE 模式，逐帧调用）"""
    import mediapipe as mp  # noqa: F401
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    opt = vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=_task_lujing()),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
        running_mode=vision.RunningMode.IMAGE,
    )
    return vision.FaceLandmarker.create_from_options(opt)


def tiqu_zhen(lm, frame_bgr):
    """一帧 BGR -> (58 维代理特征, 是否检测到人脸)"""
    import cv2
    import mediapipe as mp

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    r = lm.detect(img)
    if not r.face_blendshapes:
        return None, False
    bs = np.array([c.score for c in r.face_blendshapes[0]], np.float32)
    if bs.size != 52:
        bs = np.resize(bs, 52).astype(np.float32)
    m = r.facial_transformation_matrixes
    if m:
        M = np.asarray(m[0], np.float32)[:3, :4]
        R = np.clip(np.asarray(M[:3, :3], np.float32), -1.0, 1.0)
        ang = np.array([np.arctan2(R[2, 1], R[2, 2]),
                        np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)),
                        np.arctan2(R[1, 0], R[0, 0])], np.float32) * (180.0 / np.pi)
        Txyz = M[:3, 3]
        pose = np.array([ang[0], ang[1], ang[2], Txyz[0], Txyz[1], Txyz[2]], np.float32)
    else:
        pose = np.zeros(6, np.float32)
    return np.concatenate([bs, pose]).astype(np.float32), True


def tiqu_video(lm, video_lu, t=T):
    """视频 -> (750,58) 特征 + (750,) 有效掩码；帧不够补 0 并标无效"""
    import cv2

    cap = cv2.VideoCapture(video_lu)
    feats = np.zeros((t, D_VIS), np.float32)
    okm = np.zeros(t, bool)
    i = 0
    while i < t:
        ok, f = cap.read()
        if not ok:
            break
        v, ok_face = tiqu_zhen(lm, f)
        if ok_face:
            feats[i] = v
            okm[i] = True
        i += 1
    cap.release()
    return feats, okm


def bucha(shuzhi, okm):
    """无效帧按时间线性插值（两端用最近有效值兜底）"""
    x = np.asarray(shuzhi, np.float32)
    ok = np.asarray(okm, bool)
    if ok.all() or not ok.any():
        return np.nan_to_num(x, nan=0.0)
    idx = np.arange(len(x))
    for d in range(x.shape[1]):
        x[~ok, d] = np.interp(idx[~ok], idx[ok], x[ok, d])
    return x


# ======================================================================
# 取样本片段
# ======================================================================
def _liebiao(lu):
    return sorted(f for f in os.listdir(lu) if f.endswith(".mp4") and not f.startswith("."))


def tiaochu_pianduan(split_root, index_csv, n, dongtai_zhongzi=0, yixuan=None):
    """从索引里挑 n 个片段：每个 (ds,sess,spk_role) 组取第一段，均匀抽样"""
    zu = {}
    with open(index_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            zu.setdefault((r["ds"], r["sess"], r["spk_role"]), []).append(r)
    keys = sorted(zu.keys())
    if n >= len(keys):
        keys_sel = keys
    else:
        pos = np.linspace(0, len(keys) - 1, n).round().astype(int)
        keys_sel = [keys[i] for i in sorted(set(pos.tolist()))]
    out = []
    for k in keys_sel:
        for r in zu[k]:
            vp = os.path.join(split_root, "Video_files", r["ds"], r["sess"], r["spk_role"], r["seg"] + ".mp4")
            if os.path.exists(vp):
                out.append((r, vp))
                break
    return out


# ======================================================================
# 岭回归
# ======================================================================
def _biaozhun(x):
    mu = x.mean(0, keepdims=True)
    sd = x.std(0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu, sd


def nihe_zheng(x, y, alpha=10.0):
    """标准化后的岭回归：返回 (W, b, mu, sd)，预测 = ((x-mu)/sd) @ W + b"""
    mu, sd = _biaozhun(x)
    xs = (x - mu) / sd
    n, d = xs.shape
    A = xs.T @ xs + alpha * np.eye(d, dtype=np.float32)
    B = xs.T @ (y - y.mean(0, keepdims=True))
    W = np.linalg.solve(A, B).astype(np.float32)
    b = y.mean(0, keepdims=True).astype(np.float32)
    return W, b, mu.astype(np.float32), sd.astype(np.float32)


def shiyong(x, W, b, mu, sd):
    return ((np.asarray(x, np.float32) - mu) / sd) @ W + b


# ======================================================================
# 主流程
# ======================================================================
def caiji_pianduan(lm, liebiao, split_root):
    """采集一批片段：返回 特征 X 列表、25 维目标、58 维目标（逐片段）"""
    out = []
    for r, vp in liebiao:
        t0 = time.time()
        feats, okm = tiqu_video(lm, vp)
        if okm.mean() < 0.2:
            print("  跳过（人脸帧不足 %.0f%%）: %s" % (okm.mean() * 100, vp))
            continue
        f = bucha(feats, okm)
        y25 = du.dubiaoqian(du.p_biaoqian(split_root, r["ds"], r["sess"], r["spk_person"], r["seg"]))
        y58 = np.load(du.p_lian(split_root, r["ds"], r["sess"], r["spk_role"], r["seg"]))[:T]
        y58 = np.asarray(y58, np.float32).reshape(T, -1)
        out.append({"r": r, "vp": vp, "x": f, "ok": okm, "y25": y25, "y58": y58})
        print("  采完 %s|%s|%s|%s  人脸帧 %.0f%%  %.1fs" % (
            r["ds"], r["sess"], r["spk_role"], r["seg"], okm.mean() * 100, time.time() - t0))
    return out


def zhu():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=40)
    ap.add_argument("--n_val", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--shuchu", type=str, default=JIAOZHUN_LU)
    a = ap.parse_args()

    lm = chuangjian_tiquqi()
    print("== 采样 train 片段 ==")
    tr_list = tiaochu_pianduan(TRAIN, os.path.join(CACHE, "index_train.csv"), a.n_train)
    tr = caiji_pianduan(lm, tr_list, TRAIN)
    print("== 采样 val 片段（仅评估，不参与拟合） ==")
    va_list = tiaochu_pianduan(VAL, os.path.join(CACHE, "index_val.csv"), a.n_val)
    va = caiji_pianduan(lm, va_list, VAL)
    if not tr or not va:
        print("样本不足，退出")
        return

    # 拼样本（只用有效帧拟合；两套目标分别标准化）
    Xtr = np.concatenate([d["x"][d["ok"]] for d in tr], 0)
    Y25 = np.concatenate([d["y25"][d["ok"]] for d in tr], 0)
    Y58 = np.concatenate([d["y58"][d["ok"]] for d in tr], 0)
    print("训练帧数 %d  特征 %d  目标 25+58" % (len(Xtr), Xtr.shape[1]))

    mu25, sd25 = Y25.mean(0), Y25.std(0) + 1e-6
    mu58, sd58 = Y58.mean(0), Y58.std(0) + 1e-6
    W25, b25, fx_mu, fx_sd = nihe_zheng(Xtr, Y25, a.alpha)
    W58, b58, _, _ = nihe_zheng(Xtr, Y58, a.alpha)

    # 评估：val 片段上，映射后与官方特征的逐维相关（有效帧）
    def _ping(va_list2, W, b, key, mu_t, sd_t):
        """每个维度在 val 各片段上算 Pearson r，再对片段取均值"""
        per_dim = {}
        for d in va_list2:
            ok = d["ok"]
            if ok.sum() < 10:
                continue
            p = shiyong(d["x"], W, b, fx_mu, fx_sd)
            p = (p - mu_t[None, :]) / sd_t[None, :]
            y = (d[key] - mu_t[None, :]) / sd_t[None, :]
            for j in range(y.shape[1]):
                if p[ok, j].std() > 1e-6 and y[ok, j].std() > 1e-6:
                    per_dim.setdefault(j, []).append(float(np.corrcoef(p[ok, j], y[ok, j])[0, 1]))
        return np.array([np.mean(per_dim.get(j, [0.0])) for j in range(mu_t.shape[0])], np.float32)

    c25 = _ping(va, W25, b25, "y25", mu25, sd25)
    c58 = _ping(va, W58, b58, "y58", mu58, sd58)
    print("\n== val 代理特征与官方特征逐维相关 ==")
    print("25 维行为: 均值 %.3f   AU %.3f / VA %.3f / EXP %.3f" % (
        c25.mean(), c25[:15].mean(), c25[15:17].mean(), c25[17:25].mean()))
    print("58 维 3DMM: 均值 %.3f   表情52 %.3f / 姿态6 %.3f" % (
        c58.mean(), c58[:52].mean(), c58[52:58].mean()))

    # 下游检验：官方 X vs 代理 X 送 TCN，比较预测 VA 的逐帧相关
    import 状态预测模型 as yc
    cs = yc.jiazai()
    xs_off, xs_pro = [], []
    for d in va:
        r = d["r"]
        pv = du.p_yin(VAL, r["ds"], r["sess"], r["spk_role"], r["seg"])
        yin, sr = du.duyinpin(pv)
        import 三路编码 as bm
        y4 = bm.yinbianma(yin, sr)
        p25 = shiyong(d["x"], W25, b25, fx_mu, fx_sd)
        p58 = shiyong(d["x"], W58, b58, fx_mu, fx_sd)
        prox = np.concatenate([np.clip(p25, 0, 1)[:, :15], np.clip(p25[:, 15:17], -1, 1),
                               p25[:, 17:25], p58, y4], 1).astype(np.float32)
        off = np.load(du.p_lian(VAL, r["ds"], r["sess"], r["spk_role"], r["seg"]))
        off = np.asarray(off[:T], np.float32).reshape(T, -1)
        y25 = d["y25"]
        # 官方 87 维：说话方 25 维用真值（与缓存一致）
        x_off = np.concatenate([y25, off, y4], 1).astype(np.float32)
        xs_off.append(x_off)
        xs_pro.append(prox)
    if xs_off:
        po = yc.yuce_pizi(np.stack(xs_off), cs)
        pp = yc.yuce_pizi(np.stack(xs_pro), cs)
        cv_va = np.corrcoef(po[..., 15:17].ravel(), pp[..., 15:17].ravel())[0, 1]
        print("\n== 下游检验（%d 段 val）==" % len(xs_off))
        print("代理输入 vs 官方输入  -> TCN 输出：VA 相关 %.3f  VA 均值 官方 %.3f / 代理 %.3f" % (
            cv_va, po[..., 15:17].mean(), pp[..., 15:17].mean()))

    np.savez(a.shuchu,
             W25=W25, b25=b25, W58=W58, b58=b58,
             fx_mu=fx_mu, fx_sd=fx_sd,
             mu25=mu25, sd25=sd25, mu58=mu58, sd58=sd58,
             alpha=a.alpha, n_train=len(tr), n_val=len(va),
             corr25_mean=c25.mean(), corr58_mean=c58.mean())
    print("\n已保存:", a.shuchu)


if __name__ == "__main__":
    zhu()
