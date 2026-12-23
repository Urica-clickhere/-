# -*- coding: utf-8 -*-
"""成员一 出口③：yiyuanfen / kaikou —— 意愿分与开口三档（创新点⑤）"""
import numpy as np

from 路径常量 import T, FPS
from 特征对齐 import chenmo_shizhang

DANG_WEI = np.array(["只做安全确认", "先短句试探", "可主动搭话"])
# 阈值在 val 1124 段 NoXI 上按「每段中位意愿分」的 33% / 67% 分位校准（0.766 / 0.794）：
# 老人场景（长时间沉默、表情平坦）分数会整体更低，正式部署时应换成目标人群量表重新标定。
YUZHI_DI = 0.766      # 低于它 → 只做安全确认
YUZHI_GAO = 0.794     # 高于它 → 可主动搭话


def yiyuanfen(lian, lian_ok, yin_ok):
    """意愿分 (750,)∈[0,1]，越高越接受搭话；同时返回分项原因

    信号：头姿偏离（3DMM 后 6 维）、表情平坦度（前 52 维 10 秒窗方差）、沉默时长。
    """
    lian = np.asarray(lian, np.float32)
    Tn = lian.shape[0]

    # 1) 头姿偏离：后 6 维偏离本段中位数的 z 幅度
    pose = lian[:, 52:58]
    psd = pose.std(axis=0)
    psd = np.where(psd < 1e-6, 1.0, psd)
    pz = np.abs((pose - np.median(pose, axis=0)) / psd).mean(axis=1)
    head_dev = np.clip(pz / 2.0, 0.0, 1.0).astype(np.float32)

    # 2) 表情平坦度：前 52 维逐帧幅度，10 秒窗（250 帧）滑动方差
    expr = lian[:, :52]
    amp = np.sqrt((expr ** 2).mean(axis=1)).astype(np.float32)
    W = 250
    k = np.ones(W, np.float32) / W
    m1 = np.convolve(amp, k, mode="same")[:Tn]
    m2 = np.convolve(amp * amp, k, mode="same")[:Tn]
    var = np.maximum(m2 - m1 * m1, 0.0)
    med = float(np.median(var))
    p10 = float(np.percentile(var, 10))
    flat = np.clip((med - var) / max(med - p10, 1e-6), 0.0, 1.0).astype(np.float32)

    # 3) 沉默时长：从上一个有人声帧开始的秒数（老人正常停顿 2~3 秒）
    silence = chenmo_shizhang(yin_ok)
    silence_norm = np.clip((silence - 3.0) / 12.0, 0.0, 1.0).astype(np.float32)

    buexiang = 0.4 * head_dev + 0.3 * flat + 0.3 * silence_norm
    willing = (1.0 - np.clip(buexiang, 0.0, 1.0)).astype(np.float32)
    willing[~np.asarray(lian_ok, bool)] = 0.5      # 没脸可判时给中性 0.5

    xijie = {"head_dev": head_dev, "flat": flat, "silence": silence,
             "silence_norm": silence_norm}
    return willing.astype(np.float32), xijie


def kaikou(yiyuan, lianxu_wuhuiying=0):
    """意愿分 -> 每帧三档 + 整段建议

    三档：≥YUZHI_GAO 可主动搭话；YUZHI_DI~YUZHI_GAO 先短句试探；<YUZHI_DI 只做安全确认。
    连续 2 次无回应 → 整段降一档（打扰成本控制）。
    """
    y = np.asarray(yiyuan, np.float32)
    dj = np.ones(y.shape, np.int8)            # 默认中档
    dj = np.where(y >= YUZHI_GAO, 2, dj)
    dj = np.where(y < YUZHI_DI, 0, dj)
    dj = np.where(np.isnan(y), 1, dj)
    if lianxu_wuhuiying >= 2:
        dj = np.maximum(dj - 1, 0).astype(np.int8)

    med = float(np.nanmedian(y))
    zhengti = 2 if med >= YUZHI_GAO else (1 if med >= YUZHI_DI else 0)
    if lianxu_wuhuiying >= 2:
        zhengti = max(zhengti - 1, 0)

    return DANG_WEI[dj], str(DANG_WEI[zhengti])
