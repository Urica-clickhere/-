# -*- coding: utf-8 -*-
"""成员一「感知与状态理解」总入口：从读数据一路跑到三出口

用法（在本目录下）：
    python 运行全部.py
流程：
    0. zijian 对齐自检
    1. 训练出口① 的轻量状态预测模型（只读 train）
    2. 在 val 演示子集上：三路读取 → 掩码 → 编码 → 融合 → 矛盾分③ → 意愿分⑤/开口 → 25 维预测 → 契约 JSON
"""
import glob
import json
import os
import sys
import time

import numpy as np

from 路径常量 import (T, TRAIN, VAL, CACHE, SHUCHU, AU_MINGZI,
                      juese_zhuan_person, lingyige_juese)
import 读取数据 as du
import 特征对齐 as dq
import 三路编码 as bm
import 多模态融合 as rh
import 矛盾检测 as md
import 意愿判断 as yy
import 状态输出 as zt
import 状态预测模型 as yc

YANSHI_SESSION = "001_2016-03-17_Paris"
YANSHI_TIAOSHU = 3


def chuli_yiduan(root, ds, sess, speaker_role, seg, canshu, yong_wen=True):
    """一段 30 秒样本走完整条链，返回摘要与中间量"""
    listener_role = lingyige_juese(ds, speaker_role)
    p_spk = juese_zhuan_person(ds, speaker_role)
    p_lis = juese_zhuan_person(ds, listener_role)
    clip_id = "%s|%s|%s" % (ds, sess, seg)

    # ---- 读数据 ----
    lian = du.dulian(du.p_lian(root, ds, sess, speaker_role, seg))          # (750,58)
    yin, sr = du.duyinpin(du.p_yin(root, ds, sess, speaker_role, seg))      # (750,1764,2)
    spk = du.dubiaoqian(du.p_biaoqian(root, ds, sess, p_spk, seg))          # 说话方 25 维
    lis = du.dubiaoqian(du.p_biaoqian(root, ds, sess, p_lis, seg))          # 听者真值 25 维（仅自评）

    # ---- 对齐掩码 ----
    ok_l = dq.lianyouxiao(lian)             # (750,) bool
    ok_y = dq.yinyouxiao(yin)               # (750,) bool

    # ---- 三路编码 ----
    lb = bm.lianbianma(lian)                # (750,58)
    yb = bm.yinbianma(yin, sr)              # (750,4)

    words = None
    if yong_wen:
        words = du.zhuanwenben(du.p_yin(root, ds, sess, speaker_role, seg))
    wf = bm.wenbianma(words)                # (750,3)，无文本时全 0

    # ---- 融合 ----
    rong = rh.ronghe(lb, yb, wf)            # (750,65)

    # ---- 出口②：矛盾分（③ 口是心非） ----
    mf, mx = md.maodunfen(spk, yb, wf)
    youxiao = np.isfinite(mf)
    n_youxiao = int(youxiao.sum())
    if n_youxiao > 0:
        mf_mean = float(np.nanmean(mf))
        mf_max = float(np.nanmax(mf))
        mf_p95 = float(np.nanpercentile(mf[youxiao], 95))
    else:
        mf_mean = mf_max = mf_p95 = None

    # ---- 出口③：意愿分 + 开口判断（⑤ 意愿感知式主动开口） ----
    wy, wx = yy.yiyuanfen(lian, ok_l, ok_y)
    dj, zhengti = yy.kaikou(wy)
    wy_mean = float(np.mean(wy))
    wy_med = float(np.median(wy))

    # ---- 出口①：25 维状态预测（说话方特征 -> 听者 25 维） ----
    X = np.concatenate([spk, lian, yb], axis=1).astype(np.float32)  # (750,87)
    y750 = yc.yuce_yangben(X, canshu)
    yuji = yc.pinggu(lis, y750)
    duohou = yc.shengcheng_houxuan(y750, X, knn_Y=None, K=10,
                                   sync_scale=1.3, ndiv=0)           # (10,750,25)

    # ---- 选一帧组装契约 JSON ----
    if n_youxiao > 0:
        t_star = int(np.nanargmax(mf))
    else:
        t_star = T // 2
    ev = []
    if mx["evidence"][t_star] > 0.5:
        ev.append("au06_low_au12_high")
    qiyue = zt.zhuangtai(t_star, y750[t_star], mf[t_star], wy[t_star], dj[t_star],
                         evidence=ev, clip=clip_id)

    anquan = "%s_%s_%s" % (ds, sess, seg)
    zt.cunzhuangtai(qiyue, os.path.join(SHUCHU, "状态示例_%s.json" % anquan))
    np.savez(os.path.join(SHUCHU, "状态时间线_%s.npz" % anquan),
             conflict=mf.astype(np.float32), willingness=wy.astype(np.float32),
             decision=np.array([{"只做安全确认": 0, "先短句试探": 1, "可主动搭话": 2}[d]
                                for d in dj], np.int8))
    np.save(os.path.join(SHUCHU, "预测候选_%s.npy" % anquan), duohou.astype(np.float32))

    zhaiyao = {
        "clip": clip_id, "seg": seg,
        "lian_ok_ratio": round(float(ok_l.mean()), 3),
        "yin_ok_ratio": round(float(ok_y.mean()), 3),
        "ronghe_shape": list(rong.shape),
        "words": (len(words) if words else 0),
        "maodun": {"youxiao_zhen": n_youxiao, "mean": None if mf_mean is None else round(mf_mean, 4),
                   "p95": None if mf_p95 is None else round(mf_p95, 4),
                   "max": None if mf_max is None else round(mf_max, 4)},
        "yiyuan": {"mean": round(wy_mean, 3), "median": round(wy_med, 3),
                   "zhengti_juece": zhengti,
                   "dang_counts": {k: int((dj == k).sum()) for k in ["只做安全确认", "先短句试探", "可主动搭话"]}},
        "yuce25": {k: round(v, 4) for k, v in yuji.items()},
        "example_t": t_star,
        "example_conflict": None if np.isnan(mf[t_star]) else round(float(mf[t_star]), 4),
        "example_willing": round(float(wy[t_star]), 3),
        "example_decision": str(dj[t_star]),
    }
    return zhaiyao, qiyue


def main():
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(SHUCHU, exist_ok=True)

    print("=" * 70)
    print("成员一「感知与状态理解」总运行")
    print("=" * 70)

    print("\n[0] 对齐自检 zijian")
    dq.zijian()

    print("\n[1] 出口① 状态预测模型（全量 train 缓存 + 时序卷积网络）")
    if not os.path.isfile(os.path.join(CACHE, "状态预测模型.pt")):
        info = yc.xunlian(epochs=26, batch=32, c=128)
        print("    训练完成：%d 段，best ep %d，val CCC %.4f，耗时 %.0fs"
              % (info["n_duan"], info["best_epoch"], info["val_ccc"], info["haoshi_miao"]))
        info = {"n_duan": int(info.get("n_duan", 0)), "best_epoch": int(info.get("best_epoch", 0)),
                "val_ccc": float(info.get("val_ccc", 0.0))}
    else:
        print("    已存在训练好的权重，直接加载（如需重训见 状态预测模型.xunlian）")
        canshu = yc.jiazai()
        info = {"n_duan": None, "best_epoch": int(canshu["best_epoch"]),
                "val_ccc": float(canshu["val_ccc"])}
    canshu = yc.jiazai()
    print("    best ep %d，val 逐样本 25 维 CCC = %.4f" % (canshu["best_epoch"], canshu["val_ccc"]))

    print("\n[2] 在 val 演示子集上跑完整链：%s 前 %d 段" % (YANSHI_SESSION, YANSHI_TIAOSHU))
    segs = du.liechu_clips(VAL, "NoXI", YANSHI_SESSION, "Expert_video")[:YANSHI_TIAOSHU]
    zhaiyaos = []
    for seg in segs:
        t0 = time.time()
        zy, qiyue = chuli_yiduan(VAL, "NoXI", YANSHI_SESSION, "Expert_video", seg,
                                 canshu, yong_wen=True)
        zy["haoshi_miao"] = round(time.time() - t0, 2)
        zhaiyaos.append(zy)
        print("  段 %s：融合%s 词数%d | 矛盾有效帧%d 均值%s 最大%s | 意愿均值%.3f 整体=%s | 25维CCC %.3f (VA %.3f)"
              % (seg, tuple(zy["ronghe_shape"]), zy["words"],
                 zy["maodun"]["youxiao_zhen"], zy["maodun"]["mean"], zy["maodun"]["max"],
                 zy["yiyuan"]["mean"], zy["yiyuan"]["zhengti_juece"],
                 zy["yuce25"]["ccc_25wei"], zy["yuce25"]["ccc_VA2"]))
        print("      示例帧 t=%d 决策=%s 矛盾=%s 意愿=%.3f 耗时 %.2fs"
              % (zy["example_t"], zy["example_decision"], zy["example_conflict"],
                 zy["example_willing"], zy["haoshi_miao"]))
        print("      契约 JSON 示例（节选）:", json.dumps(
            {"t": qiyue["t"], "conflict": qiyue["conflict"], "willingness": qiyue["willingness"],
             "decision": qiyue["decision"]}, ensure_ascii=False))

    zhaiyao_lu = os.path.join(SHUCHU, "运行摘要.json")
    with open(zhaiyao_lu, "w", encoding="utf-8") as f:
        json.dump({"xunlian": info, "yanshi": zhaiyaos}, f, ensure_ascii=False, indent=2)
    print("\n[3] 已写出：")
    for p in sorted(glob.glob(os.path.join(SHUCHU, "*"))):
        print("    ", os.path.basename(p), "%.1f KB" % (os.path.getsize(p) / 1024))
    print("摘要:", zhaiyao_lu)
    print("=" * 70)


if __name__ == "__main__":
    main()
