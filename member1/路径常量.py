# -*- coding: utf-8 -*-
"""成员一：感知与状态理解 —— 全局常量与路径"""
import os

# 本模块所在目录
GEN = os.path.dirname(os.path.abspath(__file__))


def _moren_shuju():
    """数据根目录：优先环境变量 A22_DATA_DIR；否则自动找 ../data、../../data、./data"""
    huan = os.environ.get("A22_DATA_DIR")
    if huan:
        return os.path.abspath(huan)
    for rel in ("../data", "../../data", "data"):
        p = os.path.abspath(os.path.join(GEN, rel))
        if os.path.isdir(p):
            return p
    return os.path.abspath(os.path.join(GEN, "..", "data"))


# 数据根目录（官方 train / val）
BASE_DATA = _moren_shuju()
TRAIN = os.path.join(BASE_DATA, "train", "train")
VAL = os.path.join(BASE_DATA, "val", "val")

def _zhaopinggu_pack():
    """官方验证集自测包 perfrdiff_eval_pack：优先环境变量 A22_EVAL_PACK，否则找本机相邻目录"""
    huan = os.environ.get("A22_EVAL_PACK")
    if huan:
        return os.path.abspath(huan)
    for rel in ("../20260407101708_834/perfrdiff_eval_pack",
                "../../20260407101708_834/perfrdiff_eval_pack",
                "../perfrdiff_eval_pack", "perfrdiff_eval_pack",
                "评测包/perfrdiff_eval_pack"):
        p = os.path.abspath(os.path.join(GEN, rel))
        if os.path.isdir(p):
            return p
    return os.path.abspath(os.path.join(GEN, "..", "perfrdiff_eval_pack"))


EVAL_PACK = _zhaopinggu_pack()

# 本模块目录下的缓存 / 输出 / 后装第三方包
CACHE = os.path.join(GEN, "缓存")
SHUCHU = os.path.join(GEN, "输出")
YILAI = os.path.join(GEN, "依赖")          # 后装的第三方包（faster-whisper 等）

# 时间与帧
FPS = 25
T = 750                 # 30 秒 × 25 帧
RAW_LEN = 751           # 3D_FV 的 npy 多 1 帧，要截到 750
SR = 44100
SPF = SR // FPS         # 1764 采样点/帧

# 25 维标签的顺序
AU_MINGZI = ["AU1", "AU2", "AU4", "AU6", "AU7", "AU9", "AU10", "AU12", "AU14",
             "AU15", "AU17", "AU23", "AU24", "AU25", "AU26"]
BIAOQING_MINGZI = ["Neutral", "Happy", "Sad", "Surprise", "Fear",
                   "Disgust", "Anger", "Contempt"]

# RECOLA 的人员编号 → Emotion 的 P1/P2（与官方 eval_emotion_metrics.py 一致）
RECOLA_ROLE_MAP = {"P25": "P1", "P26": "P2", "P41": "P1", "P42": "P2",
                   "P45": "P1", "P46": "P2"}


def juese_zhuan_person(ds, role):
    """3D_FV/Audio/Video 的角色目录名 → Emotion 的 P1/P2"""
    if role == "Expert_video":
        return "P1"
    if role == "Novice_video":
        return "P2"
    return RECOLA_ROLE_MAP[role]


def lingyige_juese(ds, role):
    """给一个说话角色，返回同会话的另一个角色（听者）"""
    if ds == "NoXI":
        return "Novice_video" if role == "Expert_video" else "Expert_video"
    # RECOLA 实际会话里的两人目录：group-1 是 P25/P26，val group-2 是 P41/P42，其余可能 P45/P46
    dui = {"P25": "P26", "P26": "P25", "P41": "P42", "P42": "P41",
           "P45": "P46", "P46": "P45"}
    if role in dui:
        return dui[role]
    raise KeyError(role)
