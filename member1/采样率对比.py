# -*- coding: utf-8 -*-
"""步骤 0.5（协议 v1.1 第 7 节）：16 kHz 重采样支路 vs 44.1 kHz 原样 精度对比

同一段 10 秒官方 val 音频：
    A 路：44.1 kHz 原样 -> 40ms 帧（训练口径）
    B 路：44.1 kHz -> 16 kHz（成员五口径）-> 适配器重采样回 44.1 kHz -> 40ms 帧
两路喂完全相同的视频 58 维特征与同一套模型权重，对比：
    声学 4 维（RMS/ZCR/F0/谱质心）、25 维状态（AU/VA/表情）、意愿分、三档、矛盾分。
结论写入 输出/采样率对比.json（只存指标，不存原始音视频）。

运行（本目录下）：
    set A22_DATA_DIR=<官方数据根目录>   # 或 --data-dir
    python 采样率对比.py
"""
import argparse
import glob
import json
import os
import time


def main():
    ap = argparse.ArgumentParser(description="步骤0.5 采样率对比")
    ap.add_argument("--data-dir", default=os.environ.get("A22_DATA_DIR", ""),
                    help="官方数据根目录（含 val/val）；缺省用环境变量或自动探测")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--max-clips", type=int, default=6)
    a = ap.parse_args()
    if a.data_dir:
        os.environ["A22_DATA_DIR"] = os.path.abspath(a.data_dir)

    import numpy as np
    from scipy.signal import resample_poly
    from 路径常量 import VAL, SR, FPS, SHUCHU
    import 三路编码 as bm
    from 流式感知 import YinpinShipei, MaodunChuang
    from 代理校准 import chuangjian_tiquqi, tiqu_video, bucha
    from 实时演示 import ShishiYuce, jiazai_jiaozhun, du_audio_renyi
    import 状态预测模型 as yc

    n_zhen = int(round(a.seconds * FPS))
    cand = sorted(glob.glob(os.path.join(
        VAL, "Video_files", "NoXI", "*", "Expert_video", "1.mp4")))[:a.max_clips]
    if not cand:
        raise SystemExit("找不到 val 视频：%s（用 --data-dir 指定数据根目录）" % VAL)

    cs = yc.jiazai()
    jz = jiazai_jiaozhun()
    lm = chuangjian_tiquqi()
    jieguo = None
    for vp in cand:
        # NoXI 的音轨是独立 wav：Audio_files/.../1.wav 对应 Video_files/.../1.mp4
        wav = vp.replace("Video_files", "Audio_files")
        wav = os.path.splitext(wav)[0] + ".wav"
        yin_lu = wav if os.path.exists(wav) else vp
        yin44 = du_audio_renyi(yin_lu, sr_mubiao=SR)[:int(SR * a.seconds)]
        if len(yin44) < int(SR * a.seconds * 0.9):
            continue
        if float(np.sqrt((yin44 ** 2).mean())) < 0.005:
            continue                              # 静音段没有对比意义
        feats, ok = tiqu_video(lm, vp, t=n_zhen)
        if ok.mean() < 0.2:
            continue
        feats = bucha(feats, ok)
        jieguo = (vp, yin44, feats, ok)
        break
    lm.close()
    if jieguo is None:
        raise SystemExit("前 %d 段里没有「有声+有脸」的片段" % a.max_clips)
    vp, yin44, feats, ok = jieguo

    # ---- 两路帧 ----
    yin16 = resample_poly(yin44, 160, 441).astype(np.float32)
    zhenA = YinpinShipei(44100).wei(yin44)          # 原样
    zhenB = YinpinShipei(16000).wei(yin16)          # 16k 支路（含重采样）
    n = min(len(zhenA), len(zhenB), n_zhen)
    zhenA, zhenB = zhenA[:n], zhenB[:n]

    def pao(zhen):
        yuce = ShishiYuce(chuang=n_zhen, zuishao=50, cs=cs, jz=jz)
        md = MaodunChuang(n_zhen)
        y4s = []
        last = None
        for i in range(n):
            y4 = bm.yinbianma(zhen[i][None, :], sr=SR)[0]
            y4s.append(y4)
            res = yuce.tui(feats[i], y4, bool(ok[i]), bool(y4[0] > 0.02))
            if res is not None:
                md.tui(res["p25"], y4, np.zeros(3, np.float32))
                last = res
        cf, ev = md.zuijin()
        return np.stack(y4s, 0), last, cf

    t0 = time.time()
    y4A, lastA, cfA = pao(zhenA)
    y4B, lastB, cfB = pao(zhenB)
    sA, sB = lastA["state"], lastB["state"]

    def cha(x, y):
        d = np.abs(np.asarray(x) - np.asarray(y))
        return {"mae": round(float(d.mean()), 4), "max": round(float(d.max()), 4)}

    zhibiao = {
        "片段": os.path.relpath(vp, VAL),
        "时长秒": round(n / FPS, 2),
        "人脸有效帧占比": round(float(ok[:n].mean()), 3),
        "声学4维": {k: cha(y4A[:, i], y4B[:, i]) for i, k in
                   enumerate(["RMS", "ZCR", "F0", "谱质心"])},
        "AU15": cha(sA[:15], sB[:15]),
        "valence": {"差": round(float(sB[15] - sA[15]), 4),
                    "A": round(float(sA[15]), 4), "B": round(float(sB[15]), 4)},
        "arousal": {"差": round(float(sB[16] - sA[16]), 4),
                    "A": round(float(sA[16]), 4), "B": round(float(sB[16]), 4)},
        "表情8维": cha(sA[17:25], sB[17:25]),
        "意愿分": {"差": round(float(lastB["willing"] - lastA["willing"]), 4),
                  "A": round(float(lastA["willing"]), 4),
                  "B": round(float(lastB["willing"]), 4)},
        "三档一致": bool(lastA["decision"] == lastB["decision"]),
        "三档": {"A": lastA["decision"], "B": lastB["decision"]},
        "矛盾分": {"A": cfA, "B": cfB,
                  "差": (None if cfA is None or cfB is None
                        else round(abs(cfB - cfA), 4))},
        "耗时秒": round(time.time() - t0, 1),
    }
    dv = abs(zhibiao["valence"]["差"])
    da = abs(zhibiao["arousal"]["差"])
    hege = dv <= 0.05 and da <= 0.05 and zhibiao["三档一致"]
    zhibiao["结论"] = (
        "16kHz 经适配器重采样后，valence/arousal 差 %.3f/%.3f（阈值0.05），三档%s：精度可接受，"
        "v1.1 默认 16kHz 旁路可行，无需启用 44.1kHz 支路。"
        % (dv, da, "一致" if zhibiao["三档一致"] else "不一致")
        if hege else
        "16kHz 支路与原样差异超阈值（valence %.3f / arousal %.3f / 三档%s），"
        "建议启用 44.1kHz 可选支路或复核适配器。"
        % (dv, da, "一致" if zhibiao["三档一致"] else "不一致"))
    zhibiao["合格"] = bool(hege)

    os.makedirs(SHUCHU, exist_ok=True)
    lu = os.path.join(SHUCHU, "采样率对比.json")
    with open(lu, "w", encoding="utf-8") as f:
        json.dump(zhibiao, f, ensure_ascii=False, indent=2)
    print(json.dumps(zhibiao, ensure_ascii=False, indent=2))
    print("已写入:", lu)


if __name__ == "__main__":
    main()