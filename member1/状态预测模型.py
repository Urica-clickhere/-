# -*- coding: utf-8 -*-
"""成员一 出口①：听者 25 维面部反应预测（PyTorch 时序卷积网络）

对照官方评测协议：
    输入 = 说话方整段行为（30 秒 / 750 帧）：
           [说话方 25 维行为(15AU+VA+8EXP) + 58 维 3DMM + 4 维声学] = 87 维
    输出 = 听者 25 维行为序列 (750,25)：15 AU(sigmoid) + VA(tanh) + 8 EXP(softmax)
    可生成 K=10 条候选（在条件均值上叠加由训练残差尺度控制的时间平滑扰动）

与上一版「1 秒降采样 + 岭回归」的区别：
    - 不再降到 30 步，直接 750 帧逐帧预测；
    - 6 层空洞残差卷积（dilation=1,2,4,8,16,32，感受野约 5 秒），能建模反应延迟与上下文；
    - 损失 = BCE(AU) + 3·MSE(VA) + CE(EXP) + CCC 损失，直接对准官方的 CCC / FRdist(VA 主导)；
    - 训练读全量 train 缓存（约 3188 段），val 缓存只做选模与自评。

兼容旧接口：xunlian / jiazai / yuce_yangben / yuce_duo / pinggu / ccc
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from 路径常量 import T, CACHE

try:
    import 数据缓存 as hc
except Exception:  # 允许单独 import 本模块做小测试
    hc = None

MOXING_LU = os.path.join(CACHE, "状态预测模型.pt")
CANSHU_LU = os.path.join(CACHE, "状态预测模型参数.npz")
ZIDONG = os.path.join(CACHE, "训练曲线.json")
X_DIM = 87
Y_DIM = 25


# ======================================================================
# 网络：空洞残差时序卷积（TCN）
# ======================================================================
class CanchaKuai(nn.Module):
    def __init__(self, c, d, p=0.1):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 3, padding=d, dilation=d)
        self.g1 = nn.GroupNorm(8, c)
        self.c2 = nn.Conv1d(c, c, 1)
        self.g2 = nn.GroupNorm(8, c)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        h = self.g1(self.c1(x))
        h = F.gelu(h)
        h = self.drop(h)
        h = self.g2(self.c2(h))
        return F.gelu(x + h)


class TingzheYuce(nn.Module):
    """输入 (B,87,750) 已标准化 -> 输出 (B,750,25) 已约束到合法范围"""

    def __init__(self, in_dim=X_DIM, c=128, dilations=(1, 2, 4, 8, 16, 32), p=0.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_dim, c, 3, padding=1), nn.GroupNorm(8, c), nn.GELU())
        self.blocks = nn.ModuleList([CanchaKuai(c, d, p) for d in dilations])
        self.head = nn.Sequential(nn.Conv1d(c, c, 1), nn.GELU(), nn.Conv1d(c, Y_DIM, 1))

    def forward(self, x):
        h = self.stem(x)
        for b in self.blocks:
            h = b(h)
        y = self.head(h).transpose(1, 2)        # (B,750,25)
        au = torch.sigmoid(y[..., :15]) * 0.999 + 0.0005
        va = torch.tanh(y[..., 15:17])
        ex = F.softmax(y[..., 17:25], dim=-1)
        return torch.cat([au, va, ex], dim=-1)

    @torch.no_grad()
    def predict_raw(self, x):
        """给约束前的 25 维（用于候选扰动时保持合理尺度）"""
        h = self.stem(x)
        for b in self.blocks:
            h = b(h)
        y = self.head(h).transpose(1, 2)
        au = torch.sigmoid(y[..., :15]) * 0.999 + 0.0005
        va = torch.tanh(y[..., 15:17])
        ex = F.softmax(y[..., 17:25], dim=-1)
        return torch.cat([au, va, ex], dim=-1)


# ======================================================================
# 损失与指标
# ======================================================================
def ccc_torch(pred, true, eps=1e-6):
    """pred/true: (B,T,D) -> 逐维 CCC 的均值（全 batch/time 汇总）"""
    mp = pred.mean(dim=(0, 1))
    mt = true.mean(dim=(0, 1))
    vp = ((pred - mp) ** 2).mean(dim=(0, 1))
    vt = ((true - mt) ** 2).mean(dim=(0, 1))
    cov = ((pred - mp) * (true - mt)).mean(dim=(0, 1))
    return 2 * cov / (vp + vt + (mp - mt) ** 2 + eps)


def sunshi(pred, true):
    """pred/true: (B,T,25)，pred 已过激活。返回总损失与分项"""
    au_p, au_t = pred[..., :15], true[..., :15]
    va_p, va_t = pred[..., 15:17], true[..., 15:17]
    ex_p, ex_t = pred[..., 17:25], true[..., 17:25]

    l_au = F.binary_cross_entropy(au_p.clamp(1e-4, 1 - 1e-4), au_t.clamp(0, 1))
    l_va = F.mse_loss(va_p, va_t)
    l_ex = -(ex_t * torch.log(ex_p.clamp(1e-8, 1.0))).sum(dim=-1).mean()
    l_ccc = (1.0 - ccc_torch(pred, true)).mean()
    total = 1.0 * l_au + 3.0 * l_va + 1.0 * l_ex + 1.0 * l_ccc
    return total, {"au": float(l_au), "va": float(l_va), "exp": float(l_ex), "ccc": float(l_ccc)}


def ccc(y_true, y_pred):
    """逐维 CCC，返回 (25,)；与官方 eval 的 concordance_correlation_coefficient 同式"""
    a = np.asarray(y_true, np.float64)
    b = np.asarray(y_pred, np.float64)
    am, bm = a.mean(0), b.mean(0)
    va, vb = a.var(0), b.var(0)
    cov = ((a - am) * (b - bm)).mean(0)
    return 2 * cov / (va + vb + (am - bm) ** 2 + 1e-8)


def pinggu(y_true, y_pred):
    c = ccc(y_true, y_pred)
    mse = float(((np.asarray(y_true) - np.asarray(y_pred)) ** 2).mean())
    va_mse = float(((np.asarray(y_true)[:, 15:17] - np.asarray(y_pred)[:, 15:17]) ** 2).mean())
    return {"ccc_25wei": float(np.mean(c)),
            "ccc_AU15": float(np.mean(c[:15])),
            "ccc_VA2": float(np.mean(c[15:17])),
            "ccc_EXP8": float(np.mean(c[17:25])),
            "mse": mse, "mse_VA2": va_mse}


# ======================================================================
# 训练
# ======================================================================
def _zhunbei_shuju():
    """读 train/val 缓存（float16 memmap）与训练集标准化统计"""
    Xt = np.load(hc.X_LU["train"], mmap_mode="r")
    Yt = np.load(hc.Y_LU["train"], mmap_mode="r")
    Xv = np.load(hc.X_LU["val"], mmap_mode="r")
    Yv = np.load(hc.Y_LU["val"], mmap_mode="r")
    tj = hc.du_tongji()
    mu = tj["mu"].astype(np.float32)
    sd = tj["sd"].astype(np.float32)
    return Xt, Yt, Xv, Yv, mu, sd


@torch.no_grad()
def _pinggu_moxing(model, X, Y, mu, sd, batch=32, max_n=None):
    """在 val 缓存上算平均逐样本 25 维 CCC（选模用）+ 汇总落盘用"""
    model.eval()
    n = X.shape[0] if max_n is None else min(max_n, X.shape[0])
    cc_lie, ys, ps = [], [], []
    for i in range(0, n, batch):
        xb = (np.asarray(X[i:i + batch], np.float32) - mu) / sd     # (b,750,87)
        yb = np.asarray(Y[i:i + batch], np.float32)
        with torch.no_grad():
            pb = model(torch.from_numpy(xb.transpose(0, 2, 1))).numpy()
        for j in range(pb.shape[0]):
            cc_lie.append(float(np.mean(ccc(yb[j], pb[j]))))
        ys.append(yb)
        ps.append(pb)
    return float(np.mean(cc_lie)), np.concatenate(ys), np.concatenate(ps)


def xunlian(epochs=26, batch=32, lr=1.5e-3, c=128, zhongzi=0, canyin=None,
            max_train=None, pinggu_jiange=2, shuchu_moxing=None, jixu=False, xierizhi=True):
    """在 train 缓存上训练；val 缓存只用于选模，不参与梯度。"""
    torch.manual_seed(zhongzi)
    np.random.seed(zhongzi)
    torch.set_num_threads(min(16, os.cpu_count() or 8))

    Xt, Yt, Xv, Yv, mu, sd = _zhunbei_shuju()
    n = Xt.shape[0] if max_train is None else min(max_train, Xt.shape[0])
    print("[状态预测模型] train %d 段，val %d 段；网络参数 %.2fM"
          % (n, Xv.shape[0], sum(p.numel() for p in TingzheYuce(c=c).parameters()) / 1e6), flush=True)

    model = TingzheYuce(c=c)
    if jixu and os.path.isfile(MOXING_LU):
        ck = torch.load(MOXING_LU, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        print("[状态预测模型] 继续训练：已加载 %s" % MOXING_LU, flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    rng = np.random.RandomState(zhongzi)
    best = {"ccc": -9.0, "epoch": 0}
    lishi = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        idx = rng.permutation(n)
        tongji = {"loss": 0.0, "au": 0.0, "va": 0.0, "exp": 0.0, "ccc": 0.0, "nb": 0}
        for i in range(0, n, batch):
            ii = idx[i:i + batch]
            xb = (np.asarray(Xt[ii], np.float32) - mu) / sd        # (b,750,87)
            yb = np.asarray(Yt[ii], np.float32)                     # (b,750,25)
            x = torch.from_numpy(xb.transpose(0, 2, 1))
            y = torch.from_numpy(yb)
            pred = model(x)
            loss, part = sunshi(pred, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            for k in ("au", "va", "exp", "ccc"):
                tongji[k] += part[k]
            tongji["loss"] += float(loss)
            tongji["nb"] += 1
        sched.step()
        msg = "[ep %02d] loss %.4f (au %.3f va %.4f exp %.3f ccc %.3f) lr %.1e  %.0fs" % (
            ep, tongji["loss"] / tongji["nb"], tongji["au"] / tongji["nb"],
            tongji["va"] / tongji["nb"], tongji["exp"] / tongji["nb"],
            tongji["ccc"] / tongji["nb"], opt.param_groups[0]["lr"], time.time() - t0)
        # val 选模
        val_ccc = None
        if ep % pinggu_jiange == 0 or ep == epochs:
            val_ccc, *_ = _pinggu_moxing(model, Xv, Yv, mu, sd, batch=batch)
            msg += " | val逐样本CCC %.4f" % val_ccc
            if val_ccc > best["ccc"]:
                best = {"ccc": val_ccc, "epoch": ep}
                torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd,
                            "c": c, "epoch": ep, "val_ccc": val_ccc,
                            "classes": "CanchaKuai/ TingzheYuce"}, shuchu_moxing or MOXING_LU)
        print(msg, flush=True)
        lishi.append({"epoch": ep, "loss": tongji["loss"] / tongji["nb"], "val_ccc": val_ccc})
        if xierizhi:
            import json
            with open(ZIDONG, "w", encoding="utf-8") as f:
                json.dump({"lishi": lishi, "best": best}, f, ensure_ascii=False, indent=1)

    # 重新载入最好权重，并在 val 全量上算一次总指标
    ck = torch.load(shuchu_moxing or MOXING_LU, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"])
    val_ccc, yv_all, pv_all = _pinggu_moxing(model, Xv, Yv, mu, sd, batch=batch)
    yuji = pinggu(yv_all.reshape(-1, 25), pv_all.reshape(-1, 25))

    # 残差尺度（逐维 std，供 K=10 候选扰动）
    model.eval()
    with torch.no_grad():
        sub = min(256, n)
        ii = np.linspace(0, n - 1, sub).astype(int)
        xb = (np.asarray(Xt[ii], np.float32) - mu) / sd
        pb = model(torch.from_numpy(xb.transpose(0, 2, 1))).numpy()
        rb = (np.asarray(Yt[ii], np.float32) - pb).reshape(-1, 25)
    cancha_std = rb.std(0).astype(np.float32)
    np.savez(CANSHU_LU, mu=mu, sd=sd, cancha_std=cancha_std,
             val_ccc=np.float32(val_ccc), best_epoch=np.int32(best["epoch"]))
    info = {"n_duan": int(n), "epochs": epochs, "best_epoch": int(best["epoch"]),
            "val_ccc": float(val_ccc), "val_pinggu": yuji,
            "haoshi_miao": round(time.time() - t0, 1), "cankao": c}
    print("[状态预测模型] 完成：best ep %d，val 逐样本 CCC %.4f（A U %.4f / VA %.4f / EXP %.4f），耗时 %.0fs"
          % (best["epoch"], val_ccc, yuji["ccc_AU15"], yuji["ccc_VA2"], yuji["ccc_EXP8"],
             time.time() - t0), flush=True)
    return info


# ======================================================================
# 推理
# ======================================================================
_CACHE_MOXING = {}


def jiazai(moxing=None):
    """加载训练好的权重与统计参数；返回可直接调用的字典（带缓存）"""
    import 数据缓存 as _hc
    lu = moxing or MOXING_LU
    key = ("ck", lu)
    if key in _CACHE_MOXING:
        return _CACHE_MOXING[key]
    ck = torch.load(lu, map_location="cpu", weights_only=False)
    model = TingzheYuce(c=ck.get("c", 128))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    cs = np.load(CANSHU_LU)
    d = {"model": model, "mu": np.asarray(ck["mu"], np.float32),
         "sd": np.asarray(ck["sd"], np.float32),
         "cancha_std": np.asarray(cs["cancha_std"], np.float32),
         "val_ccc": float(cs["val_ccc"]), "best_epoch": int(cs["best_epoch"])}
    _CACHE_MOXING[key] = d
    return d


def yuce_pizi(X87, canshu=None, batch=64):
    """缓存形式：X87 (N,750,87) float16/float32 -> 预测 (N,750,25) float32"""
    if canshu is None:
        canshu = jiazai()
    model, mu, sd = canshu["model"], canshu["mu"], canshu["sd"]
    out = []
    with torch.no_grad():
        for i in range(0, X87.shape[0], batch):
            xb = (np.asarray(X87[i:i + batch], np.float32) - mu) / sd
            pb = model(torch.from_numpy(xb.transpose(0, 2, 1))).numpy()
            out.append(pb.astype(np.float32))
    return np.concatenate(out, axis=0)


def yuce_yangben(X, canshu=None):
    """单段：输入 (750,87) 说话方特征 -> (750,25) 听者预测（约束到合法范围）"""
    if canshu is None:
        canshu = jiazai()
    model, mu, sd = canshu["model"], canshu["mu"], canshu["sd"]
    xb = ((np.asarray(X, np.float32) - mu) / sd).T[None]          # (1,87,750)
    with torch.no_grad():
        p = model(torch.from_numpy(xb))[0].numpy()
    return p.astype(np.float32)


def _pinghua_zaosheng(Ti, D, rng, sigma_t=12.0):
    """时间平滑的高斯噪声，逐维归一到 std=1：(Ti,D)"""
    z = rng.standard_normal((Ti, D)).astype(np.float32)
    r = int(4 * sigma_t)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_t) ** 2).astype(np.float32)
    k /= k.sum()
    if z.shape[0] > r:
        z = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 0, z)
    s = z.std(axis=0, keepdims=True)
    s[s < 1e-6] = 1.0
    return z / s


def _yueshu(y):
    y = np.asarray(y, np.float32).copy()
    y[..., :15] = np.clip(y[..., :15], 0.0, 1.0)
    y[..., 15:17] = np.clip(y[..., 15:17], -1.0, 1.0)
    ex = np.clip(y[..., 17:25], 0.0, 1.0)
    ex = ex / (ex.sum(axis=-1, keepdims=True) + 1e-8)
    y[..., 17:25] = ex
    return y


def yuce_duo(y750, K=10, canshu=None, zhongzi=0, alpha=0.35, pinghua_t=12.0):
    """由条件均值生成 K 条候选：
       第 0 条 = 原预测；其余在时间平滑噪声方向上按 cancha_std*alpha 扰动，
       再约束回合法范围。alpha 越大候选越分散（FRDiv/FRDvs 越大，FRdist 可能变差）。
    """
    if canshu is None:
        canshu = jiazai()
    y750 = np.asarray(y750, np.float32)
    cancha_std = canshu["cancha_std"]
    rng = np.random.RandomState(zhongzi)
    out = np.empty((K, T, 25), np.float32)
    out[0] = _yueshu(y750)
    for k in range(1, K):
        nz = _pinghua_zaosheng(T, 25, rng, sigma_t=pinghua_t)
        yk = y750 + alpha * cancha_std[None, :] * nz
        out[k] = _yueshu(yk)
    return out


# ---------------- 候选生成：同步成分 + 相似说话人检索模板 ----------------
BETA_LIE = [0.9, 1.3, 1.7, 2.1, 2.5, 1.1, 1.5, 1.9, 2.3, 2.7]
LAG_LIE = [0, 0, 1, 2, 0, 1, 2, 3, 0, 2]


def pinghua_jihuang(x, sigma_t=8.0):
    """时间方向高斯平滑 (T,D)（边缘用同一核归一），用于说话方行为的慢变成分"""
    x = np.asarray(x, np.float32)
    r = int(3 * sigma_t)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_t) ** 2).astype(np.float32)
    k /= k.sum()
    Tn, D = x.shape
    out = np.empty_like(x)
    for j in range(D):
        v = np.convolve(x[:, j], k, mode="same")
        # 边界补偿：用边缘值补 r 帧再卷积（等价于 edge padding）
        vp = np.concatenate([np.full(r, x[0, j], np.float32), x[:, j], np.full(r, x[-1, j], np.float32)])
        vv = np.convolve(vp, k, mode="same")[r:r + Tn]
        out[:, j] = vv
    return out


def shihou_yidong(x, lag):
    """整段后移 lag 帧（前 lag 帧用首帧填），模拟听者反应比说话方慢一点"""
    if lag == 0:
        return np.asarray(x, np.float32)
    y = np.empty_like(x, np.float32)
    y[:lag] = x[0]
    y[lag:] = x[:-lag]
    return y


def shengcheng_houxuan(base, X87, knn_Y=None, K=10, betas=None, lags=None,
                       sync_scale=1.3, ndiv=2, alpha_knn=0.9):
    """生成 K 条候选（成员一 最终版候选构造）

    每条候选 = 条件均值 base + 同步模仿项 sync_scale·β·(平滑后的说话方 25 维行为 − 段均值)
               + （后 ndiv 条）与说话方特征最相似的 train 片段的听者真实反应模板混入

    base  : (750,25)  时序卷积网络的条件均值预测
    X87   : (750,87)  说话方原始特征（前 25 列即说话方 25 维行为）
    knn_Y : (K,750,25) 每个槽位检索到的 top-K 相似说话人片段的听者真实反应；None 则不做模板混入
    """
    base = np.asarray(base, np.float32)
    X87 = np.asarray(X87, np.float32)
    spk = X87[:, :25]
    spk_s = pinghua_jihuang(spk, 8.0)
    spk_dev = spk_s - spk_s.mean(axis=0, keepdims=True)      # (750,25)

    betas = list(betas) if betas is not None else list(BETA_LIE)
    lags = list(lags) if lags is not None else list(LAG_LIE)
    betas = (betas + BETA_LIE * K)[:K]
    lags = (lags + LAG_LIE * K)[:K]

    out = np.empty((K, T, 25), np.float32)
    for k in range(K):
        d = shihou_yidong(spk_dev, lags[k])
        c = base + sync_scale * betas[k] * d
        if knn_Y is not None and k >= K - ndiv:
            c = (1.0 - alpha_knn) * c + alpha_knn * np.asarray(knn_Y[k], np.float32)
        out[k] = _yueshu(c)
    return out


def yuce_clip(ds, sess, role, seg, canshu=None):
    """便捷接口：从原始数据读取一段，返回 (预测(750,25), 真值(750,25))"""
    import csv
    import 读取数据 as du
    from 路径常量 import TRAIN, VAL, juese_zhuan_person, lingyige_juese
    from 路径常量 import BASE_DATA
    # 在 train / val 缓存索引里查行号
    for split, root in (("train", TRAIN), ("val", VAL)):
        with open(os.path.join(CACHE, "index_%s.csv" % split), encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if (row["ds"], row["sess"], row["spk_role"], row["seg"]) == (ds, sess, role, str(seg)):
                    i = int(row["row"])
                    X = np.load(os.path.join(CACHE, "%s_X.npy" % split), mmap_mode="r")[i]
                    Y = np.load(os.path.join(CACHE, "%s_Y.npy" % split), mmap_mode="r")[i]
                    return yuce_yangben(np.asarray(X, np.float32), canshu), np.asarray(Y, np.float32)
    raise KeyError("%s %s %s %s 不在缓存索引中" % (ds, sess, role, seg))


if __name__ == "__main__":
    info = xunlian(max_train=64, epochs=1, pinggu_jiange=1)
    print(info)
