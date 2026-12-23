# -*- coding: utf-8 -*-
"""成员一 对齐组：ciduiqi / lianyouxiao / yinyouxiao / zijian"""
import numpy as np

from 路径常量 import T, FPS


def ciduiqi(words, t=T):
    """词级时间戳 -> (t, 词数) 的 0/1 矩阵：这个词占哪几帧就填哪几帧"""
    if not words:
        return np.zeros((t, 0), np.float32)
    m = np.zeros((t, len(words)), np.float32)
    for j, (a, b, _w) in enumerate(words):
        i0 = int(np.floor(a * FPS))
        i1 = int(np.ceil(b * FPS))
        if i1 <= i0:
            i1 = i0 + 1
        i0 = max(0, min(t - 1, i0))
        i1 = max(i0 + 1, min(t, i1))
        m[i0:i1, j] = 1.0
    return m


def lianyouxiao(lian, tol=1e-6):
    """脸部有效掩码 (750,) bool：58 维全 0 = 这一帧没检测到脸"""
    return (np.abs(lian).sum(axis=1) > tol)


def yinyouxiao(yin, ratio=0.05):
    """音频有效掩码 (750,) bool：每帧 RMS 能量大于阈值算有人声"""
    x = yin.mean(axis=-1) if yin.ndim == 3 else yin
    rms = np.sqrt((x ** 2).mean(axis=1))
    th = max(1e-4, ratio * float(np.percentile(rms, 95)))
    return (rms > th)


def chenmo_shizhang(yin_ok):
    """沉默时长（秒）：从上一个有人声帧到当前帧经过了多少秒"""
    out = np.zeros(len(yin_ok), np.float32)
    run = 0.0
    for i in range(len(yin_ok)):
        if yin_ok[i]:
            run = 0.0
        else:
            run += 1.0 / FPS
        out[i] = run
    return out


def zijian():
    """对齐自检：造已知位置的脉冲，检查三路是否都落在同一帧"""
    # 1) 第 3.0 秒 = 第 75 帧（25fps）
    assert int(3.0 * FPS) == 75
    words = [(2.96, 3.04, "哈")]          # 覆盖第 74~76 帧
    m = ciduiqi(words)
    assert m.shape == (T, 1), m.shape
    assert m[75, 0] == 1.0, "第 75 帧没有被词覆盖"
    assert m[:70, 0].sum() == 0.0, "词覆盖到了错误的帧"
    assert m[80:, 0].sum() == 0.0

    # 2) 脸部掩码：把第 100 帧整行置零应被标成无效
    lian = np.ones((T, 58), np.float32)
    lian[100] = 0.0
    ok = lianyouxiao(lian)
    assert ok.dtype == bool and ok.shape == (T,)
    assert ok[100] == False and ok[99] == True and ok[101] == True

    # 3) 音频掩码：只在第 200~209 帧放能量脉冲
    yin = np.zeros((T, 1764, 2), np.float32)
    yin[200:210] = 0.5
    yin_ok = yinyouxiao(yin)
    assert yin_ok[200:210].all() and (not yin_ok[:150].any()) and (not yin_ok[250:].any())
    assert abs(chenmo_shizhang(yin_ok)[210] - 1.0 / FPS) < 1e-6

    print("[zijian] 对齐自检通过：脉冲在 3.0s -> 第 75 帧；两个掩码与沉默时长正常")
    return True


if __name__ == "__main__":
    zijian()
