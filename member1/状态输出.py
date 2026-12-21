# -*- coding: utf-8 -*-
"""成员一 状态输出：zhuangtai / cunzhuangtai —— 给成员二、三的 JSON 契约"""
import json
import os

import numpy as np

from 路径常量 import AU_MINGZI, BIAOQING_MINGZI


def zhuangtai(t, z25, conflict, willing, juece, evidence=None, clip=None):
    """汇总某一帧的契约字典

    z25      : 该帧 25 维（15 AU + valence + arousal + 8 表情概率）
    conflict : 该帧矛盾分（float 或 nan）
    willing  : 该帧意愿分
    juece    : 该帧三档结论（字符串）
    evidence : 证据列表，如 ["au06_low_au12_high"]
    """
    z = np.asarray(z25, np.float32).ravel()
    assert z.size == 25, z.shape
    ex = z[17:25]
    ex = ex / (ex.sum() + 1e-9)
    conflict = float(conflict)
    conflict_out = None if np.isnan(conflict) else round(float(conflict), 4)
    return {
        "clip": clip,
        "t": int(t),
        "state": {
            "au": {k: round(float(v), 3) for k, v in zip(AU_MINGZI, z[:15])},
            "valence": round(float(z[15]), 3),
            "arousal": round(float(z[16]), 3),
            "expr": {k: round(float(v), 3) for k, v in zip(BIAOQING_MINGZI, ex)},
        },
        "conflict": {"score": conflict_out, "evidence": list(evidence or [])},
        "willingness": {"score": round(float(willing), 3), "level": str(juece)},
        "decision": str(juece),
    }


def cunzhuangtai(obj, path):
    """把契约字典写入 json 文件（UTF-8，不转义中文）"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return path
