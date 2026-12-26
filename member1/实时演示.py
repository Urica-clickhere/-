# -*- coding: utf-8 -*-
"""成员一 现场演示：摄像头 + 麦克风 -> 听者 25 维状态 + 意愿分/建议（实时）

与官方评测模式的区别：
    官方数据已有 25 维+58 维 3DMM，直接进 TCN；
    现场只有摄像头和麦克风：
      视频帧 -> MediaPipe(52 blendshapes + 姿态/平移 6) -> 岭回归(代理校准.npz) -> 25 维 + 58 维
      麦克风 -> 三路编码.yinbianma -> 4 维声学（与训练完全一致）
      拼成 87 维 -> 滑动窗口 -> 状态预测模型 TCN -> 25 维听者状态
      -> 意愿判断.yiyuanfen/kaikou -> 意愿分 + 三档建议
    无听者历史片段，因此使用 TCN 条件均值输出（不是 v3 风格基座候选）。

用法（在本目录下，Python312）：
    python 实时演示.py                       # live 模式默认开启实时语音识别（--no_asr 关闭）
    python 实时演示.py --no_asr              # 只感知表情+声学，不识别语义（省 CPU）
    python 实时演示.py --mode file --video 某段视频.mp4 --audio 某段音频.wav --no_show
    python 实时演示.py --max_seconds 15 --save 输出/实时记录/实况
按 q / ESC 退出。
"""
import argparse
import json
import os
import sys
import threading
import time
from collections import deque

import numpy as np

from 路径常量 import T, FPS, SR, SPF, CACHE, SHUCHU, AU_MINGZI, BIAOQING_MINGZI
import 特征对齐 as dq
import 三路编码 as bm
import 矛盾检测 as md
import 意愿判断 as yy
import 状态预测模型 as yc
from 话术引擎 import Huashu, huifu
from 代理校准 import (JIAOZHUN_LU, D_VIS, chuangjian_tiquqi, tiqu_zhen, bucha,
                      shiyong, _task_lujing)
from 流式感知 import MaodunChuang, wenben_shichang


# ======================================================================
# MediaPipe 52 维 blendshape（摄像头直接读到的您的表情）-> 面板展示
# 顺序与 face_landmarker.task 输出一致（已实测 52 个类别）：
#   0 _neutral / 1-2 browDown / 3 browInnerUp / 4-5 browOuterUp / 6 cheekPuff
#   7-8 cheekSquint / 9-10 eyeBlink / 11-18 eyeLook* / 19-20 eyeSquint
#   21-22 eyeWide / 23-26 jaw* / 27 mouthClose / 28-29 mouthDimple
#   30-31 mouthFrown / 32 mouthFunnel / 33 mouthLeft / 34-35 mouthLowerDown
#   36-37 mouthPress / 38 mouthPucker / 39 mouthRight / 40-41 mouthRoll*
#   42-43 mouthShrug* / 44-45 mouthSmile / 46-47 mouthStretch
#   48-49 mouthUpperUp / 50-51 noseSneer
# 展示时把左右成对通道取均值合并成直观的中文表情名。
BS_ZU = [
    ("微笑", (44, 45)),
    ("张嘴", (25,)),
    ("皱眉", (1, 2)),
    ("抬眉", (3, 4, 5)),
    ("眯眼", (19, 20, 7, 8)),
    ("眨眼", (9, 10)),
    ("睁大眼", (21, 22)),
    ("皱鼻", (50, 51)),
    ("撇嘴", (30, 31)),
    ("撅嘴", (38, 32)),
    ("抿嘴", (27, 36, 37)),
    ("鼓腮", (6,)),
    ("下唇下拉", (34, 35)),
    ("咧嘴", (46, 47)),
    ("抬上唇", (48, 49)),
    ("视线偏", (11, 12, 13, 14, 15, 16, 17, 18)),
]


def zhaiyao_biaoqing(bs52, top=3, men=0.08):
    """52 维 blendshape -> [(中文表情名, 强度)] 前 top 个（低于 men 的不显示）"""
    bs = np.asarray(bs52, np.float32).reshape(-1)
    if bs.size < 52:
        return []
    out = []
    for ming, idx in BS_ZU:
        v = float(np.mean(bs[list(idx)]))
        if v >= men:
            out.append((ming, v))
    out.sort(key=lambda z: -z[1])
    return out[:top]


# ======================================================================
# 代理校准参数
# ======================================================================
def jiazai_jiaozhun(lu=None):
    lu = lu or JIAOZHUN_LU
    if not os.path.exists(lu):
        raise FileNotFoundError("缺少代理校准参数：%s\n请先运行：python 代理校准.py" % lu)
    d = np.load(lu)
    return {k: np.asarray(d[k], np.float32) for k in
            ("W25", "b25", "W58", "b58", "fx_mu", "fx_sd")}


def _ruanmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / (e.sum(axis=-1, keepdims=True) + 1e-9)


def proxy_to_87(feat58, y4, jz):
    """(L,58) MediaPipe 代理 + (L,4) 声学 -> (L,87) 训练同构特征"""
    f = np.asarray(feat58, np.float32)
    p25 = shiyong(f, jz["W25"], jz["b25"], jz["fx_mu"], jz["fx_sd"])
    p58 = shiyong(f, jz["W58"], jz["b58"], jz["fx_mu"], jz["fx_sd"])
    p25 = p25.copy()
    p25[:, :15] = np.clip(p25[:, :15], 0.0, 1.0)
    p25[:, 15:17] = np.clip(p25[:, 15:17], -1.0, 1.0)
    p25[:, 17:25] = _ruanmax(p25[:, 17:25] * 4.0)
    y4 = np.asarray(y4, np.float32)
    return np.concatenate([p25, p58, y4], axis=1).astype(np.float32), p25, p58


# ======================================================================
# 音频工具
# ======================================================================
def du_audio_renyi(lu, sr_mubiao=SR):
    """任意音频/视频文件 -> 44.1kHz 单声道 float32（PyAV 解码）"""
    import av
    buf = []
    with av.open(lu) as c:
        if not c.streams.audio:
            return np.zeros(0, np.float32)
        st = c.streams.audio[0]
        rs = av.AudioResampler(format="flt", layout="mono", rate=sr_mubiao)
        for fr in c.decode(st):
            for o in rs.resample(fr):
                buf.append(o.to_ndarray().reshape(-1))
        for o in rs.resample(None):
            buf.append(o.to_ndarray().reshape(-1))
    return np.concatenate(buf).astype(np.float32) if buf else np.zeros(0, np.float32)


class Maikefeng:
    """后台线程：44.1k 单声道 float32 分块入队"""

    def __init__(self, sr=SR, block=SPF, device=None):
        import sounddevice as sd
        self.sr, self.block = sr, block
        self.kuai = deque(maxlen=400)          # ~16 秒
        self.suo = threading.Lock()
        self.stream = sd.InputStream(samplerate=sr, channels=1, dtype="float32",
                                     blocksize=block, device=device, callback=self._cb)

    def _cb(self, indata, frames, t, status):
        with self.suo:
            self.kuai.append(indata[:, 0].copy())

    def start(self):
        self.stream.start()

    def stop(self):
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass

    def zuijin(self, n):
        """最近 n 个采样点（不足补 0）"""
        with self.suo:
            if not self.kuai:
                return np.zeros(n, np.float32)
            x = np.concatenate(list(self.kuai))
        if len(x) >= n:
            return x[-n:].astype(np.float32)
        out = np.zeros(n, np.float32)
        out[-len(x):] = x
        return out


# ======================================================================
# 实时语音识别（可选，--asr）
# ======================================================================
class AsrHoutai:
    """后台线程：用 faster-whisper 识别最近几秒麦克风音频，给字幕提供"听到了什么"""

    def __init__(self, model="auto"):
        import queue
        self.q = queue.Queue(maxsize=2)
        self.suo = threading.Lock()
        self.heard = None
        self.ts = threading.Thread(target=self._xunhuan, args=(model,), daemon=True)
        self.ts.start()

    def tou(self, x44):
        """投递一段 44.1k 单声道波形（队列满时丢最旧）"""
        try:
            self.q.put_nowait(x44)
        except Exception:
            try:
                self.q.get_nowait()
                self.q.put_nowait(x44)
            except Exception:
                pass

    def qu(self):
        with self.suo:
            t = self.heard
            self.heard = None
        return t

    def _xunhuan(self, model):
        try:
            import 语音识别服务 as asr
            from scipy.signal import resample_poly
            m = asr.jiazai_moxing(model)
            print("实时语音识别已就绪（%s），说话后约 1 秒会按您说的内容回应"
                  % os.path.basename(asr._moxing_lujing(model)))
        except Exception as e:
            print("实时语音识别启动失败（%s），字幕将不引用您说的话" % e)
            return
        while True:
            x = self.q.get()
            if x is None:
                break
            try:
                x16 = resample_poly(x, 160, 441).astype(np.float32)      # 44.1k -> 16k
                segs, _ = m.transcribe(
                    x16, language="zh", beam_size=1, vad_filter=True,
                    initial_prompt="以下是普通话的对话句子，请使用简体中文转写。")
                txt = "".join(sg.text for sg in segs).strip()
                if txt:
                    with self.suo:
                        self.heard = txt
            except Exception as e:
                print("实时识别出错:", e)


# ======================================================================
# 画面叠加（PIL 支持中文）
# ======================================================================
def _ziti(size=16):
    from PIL import ImageFont
    for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
              r"C:\Windows\Fonts\simsun.ttc"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _tiaoxing(dr, x, y, w, v, lo, hi, color):
    """PIL 画一条小横条"""
    from PIL import ImageDraw  # noqa: F401
    dr.rectangle([x, y, x + w, y + 8], outline=(120, 120, 120), fill=(40, 40, 40))
    t = (float(v) - lo) / (hi - lo + 1e-9)
    t = min(max(t, 0.0), 1.0)
    dr.rectangle([x, y, x + int(w * t), y + 8], fill=color)


def _zhehang(text, font, max_w):
    """按像素宽度折行（PIL）"""
    from PIL import Image, ImageDraw
    tmp = Image.new("RGB", (10, 10))
    d = ImageDraw.Draw(tmp)
    out, cur = [], ""
    for ch in str(text):
        if ch == "\n":
            out.append(cur); cur = ""; continue
        if d.textlength(cur + ch, font=font) <= max_w:
            cur += ch
        else:
            out.append(cur); cur = ch
    if cur:
        out.append(cur)
    return out


def huizhi_panel2(frame_bgr, lines, bars=None, kuan=380, zimu=None):
    """lines: [(text, rgb)]；bars: [(label, value, lo, hi, rgb)]；zimu: 底部字幕（数字人说的话，已截断到当前打字进度）"""
    import cv2
    from PIL import Image, ImageDraw
    H, W = frame_bgr.shape[:2]
    xuyao = 6 + 20 * len(lines) + (4 + 24 * len(bars) if bars else 0) + 10
    if xuyao > H:                                    # 内容放不下时往下加黑边
        extra = xuyao - H
        frame_bgr = cv2.copyMakeBorder(frame_bgr, 0, extra, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        H, W = frame_bgr.shape[:2]
    panel = np.full((H, kuan, 3), 24, np.uint8)
    canvas = np.hstack([frame_bgr, panel])
    img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(img)
    f = _ziti(15)
    y = 6
    for text, color in lines:
        dr.text((W + 8, y), str(text), font=f, fill=color)
        y += 20
    if bars:
        y += 4
        for lab, v, lo, hi, col in bars:
            dr.text((W + 8, y), "%s %+.2f" % (lab, v), font=f, fill=(230, 230, 230))
            _tiaoxing(dr, W + 150, y + 5, 200, v, lo, hi, col)
            y += 24
    if zimu:
        # 底部字幕条：黑底 + 琥珀色字，折行最多 2 行
        fz = _ziti(20)
        strip_h = 78
        Wt = img.width
        newimg = Image.new("RGB", (Wt, img.height + strip_h), (14, 14, 14))
        newimg.paste(img, (0, 0))
        drz = ImageDraw.Draw(newimg)
        drz.rectangle([0, img.height, Wt, img.height + 2], fill=(90, 90, 90))
        zl = _zhehang("数字人：" + str(zimu), fz, Wt - 28)[:2]
        yy0 = img.height + 10
        for ln in zl:
            drz.text((14, yy0), ln, font=fz, fill=(255, 236, 170))
            yy0 += 30
        img = newimg
    out = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return out


# ======================================================================
# 主流程
# ======================================================================
class ShishiYuce:
    """滑动窗口推理器：喂一帧 87 维，吐最新 25 维状态/意愿"""

    def __init__(self, chuang=200, zuishao=50, cs=None, jz=None, ping=0.35):
        self.chuang, self.zuishao = chuang, zuishao
        self.cs = cs or yc.jiazai()
        self.jz = jz or jiazai_jiaozhun()
        self.ping = ping                              # EMA 平滑系数（新值权重）
        self.b87 = deque(maxlen=chuang)
        self.b58 = deque(maxlen=chuang)
        self.b_lian_ok = deque(maxlen=chuang)
        self.b_yin_ok = deque(maxlen=chuang)
        self.ema = None

    def tui(self, feat58, y4, lian_ok, yin_ok):
        """返回 dict：state(25,), willing, decision, med, detail；不足时返回 None"""
        x = np.asarray(feat58, np.float32)[None, :]
        y4 = np.asarray(y4, np.float32).reshape(1, 4)
        row87, p25, p58 = proxy_to_87(x, y4, self.jz)
        self.b87.append(row87[0])
        self.b58.append(p58[0] if lian_ok else (self.b58[-1] if self.b58 else p58[0]))
        self.b_lian_ok.append(bool(lian_ok))
        self.b_yin_ok.append(bool(yin_ok))
        if len(self.b87) < self.zuishao:
            return None

        X = np.stack(self.b87, 0)[None]                        # (1,L,87)
        P = yc.yuce_pizi(X, self.cs)[0]                        # (L,25)
        s = P[-min(6, len(P)):].mean(0)                        # 末 6 帧均值
        if self.ema is None:
            self.ema = s.copy()
        else:
            self.ema = (1 - self.ping) * self.ema + self.ping * s
        state = self.ema.astype(np.float32)
        # 合法约束
        ex = state[17:25]
        ex = np.maximum(ex, 0)
        state[17:25] = ex / (ex.sum() + 1e-9)

        lian = np.stack(self.b58, 0)
        ok_l = np.array(self.b_lian_ok, bool)
        ok_y = np.array(self.b_yin_ok, bool)
        wil, xijie = yy.yiyuanfen(lian, ok_l, ok_y)
        _, zhengti = yy.kaikou(wil)
        med = float(np.nanmedian(wil))
        return {"state": state, "willing": med, "decision": zhengti,
                "willing_frames": wil, "detail": xijie, "L": len(self.b87),
                "p25": p25[0], "y4": y4[0]}


def _yanse_zhuangtai(state):
    """25 维 -> 面板文字与 VA 条"""
    au = state[:15]
    va = state[15:17]
    ex = state[17:25]
    top = np.argsort(-ex)[:2]
    lines = []
    lines.append(("TCN 预测·数字人状态  AU 前 5:", (180, 220, 255)))
    for i in np.argsort(-au)[:5]:
        lines.append(("  %s %.2f" % (AU_MINGZI[i], float(au[i])), (220, 220, 220)))
    lines.append(("TCN 预测·表情: %s %.2f / %s %.2f" % (
        BIAOQING_MINGZI[top[0]], float(ex[top[0]]),
        BIAOQING_MINGZI[top[1]], float(ex[top[1]])), (220, 220, 220)))
    bars = [("Valence", float(va[0]), -1, 1, (255, 180, 60)),
            ("Arousal", float(va[1]), -1, 1, (90, 200, 255))]
    return lines, bars


def zhu():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["live", "file"], default="live")
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--audio", type=str, default=None, help="file 模式可选音频；缺省取视频内音轨")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--mic", type=int, default=None, help="麦克风设备号；缺省用系统默认")
    ap.add_argument("--window", type=int, default=200, help="滑动窗口帧数（默认 200=8 秒）")
    ap.add_argument("--min_frames", type=int, default=50)
    ap.add_argument("--max_seconds", type=float, default=-1,
                    help="-1=live 默认 120 秒自动停；0=一直跑到按键/关窗口；>0=指定秒数")
    ap.add_argument("--no_show", action="store_true", help="不开窗口（无界面/测试用）")
    ap.add_argument("--save", type=str, default=None, help="保存前缀（npz+json）；不给则不落盘")
    ap.add_argument("--preview", type=str, default=None, help="保存一张叠加面板截图（png）")
    ap.add_argument("--jiaozhun", type=str, default=JIAOZHUN_LU)
    ap.add_argument("--asr", dest="asr", action="store_true", default=True,
                    help="开启实时语音识别（faster-whisper，live 模式默认开启；模型加载失败自动降级为只听声学）")
    ap.add_argument("--no_asr", dest="asr", action="store_false",
                    help="关闭实时语音识别（省 CPU；只保留表情+声学感知，不看语义）")
    ap.add_argument("--asr_model", type=str, default="auto")
    ap.add_argument("--llm", action="store_true",
                    help="启用本地台词模型改写台词（有 缓存/qwen2.5-1.5b 时默认启用；本机只有 0.5B 时需加此开关试用）")
    ap.add_argument("--no_llm", action="store_true", help="强制不用台词模型，只用规则话术")
    ap.add_argument("--llm_model", type=str, default=None, help="台词模型目录（显式指定即启用）")
    ap.add_argument("--llm_threads", type=int, default=12, help="台词模型 CPU 线程数")
    ap.add_argument("--huashu_lunhuan", type=float, default=9.0, help="同一句停留多少秒后换下一句")
    ap.add_argument("--huashu_huati", type=float, default=24.0, help="隔多少秒主动开一个新话题")
    a = ap.parse_args()
    if a.max_seconds < 0:
        a.max_seconds = 120.0 if a.mode == "live" else 0.0

    cs = yc.jiazai()
    jz = jiazai_jiaozhun(a.jiaozhun)
    yuce = ShishiYuce(chuang=a.window, zuishao=a.min_frames, cs=cs, jz=jz)
    lm = chuangjian_tiquqi()
    print("已加载：TCN 权重 + 代理校准 + MediaPipe FaceLandmarker")
    taici = None
    you_big = os.path.isfile(os.path.join(CACHE, "qwen2.5-1.5b", "config.json"))
    yong_llm = (not a.no_llm) and (a.llm or bool(a.llm_model) or you_big)
    if yong_llm:
        try:
            from 台词模型 import TaiciHoutai
            print("正在加载台词模型（本地语言模型，首次约 3~15 秒）...")
            taici = TaiciHoutai(a.llm_model, threads=a.llm_threads)
            print("台词模型已就绪：%s（加载 %.1fs）—— TCN 状态决定说什么，模型负责把话改写自然；"
                  "校验不通过/超时时用原句兜底" % (taici.mingzi, taici.moxing.jiazai_miao))
        except Exception as e:
            print("台词模型不可用（%s），退回规则话术" % e)
            taici = None
    elif not a.no_llm:
        print("未发现 缓存/qwen2.5-1.5b，台词用规则话术（本机仅有 0.5B 小模型，质量不稳；"
              "想试用模型改写加 --llm）")

    cap = None
    mike = None
    audio = None
    if a.mode == "file":
        import cv2
        if not a.video:
            raise SystemExit("file 模式需要 --video")
        cap = cv2.VideoCapture(a.video)
        if not cap.isOpened():
            raise SystemExit("打不开视频: %s" % a.video)
        if a.audio:
            audio = du_audio_renyi(a.audio)
        else:
            audio = du_audio_renyi(a.video)
        print("视频已打开 %s  音频 %.1f 秒" % (a.video, len(audio) / SR))
    else:
        import cv2
        cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(a.camera)
        if not cap.isOpened():
            raise SystemExit(
                "打不开摄像头 %d。请检查：\n"
                "  1) Windows 设置 → 隐私和安全性 → 相机 → 允许桌面应用访问相机\n"
                "  2) 关闭占用摄像头的程序（Zoom/Teams/浏览器等）\n"
                "  3) 若本机没有可用摄像头，改用录好的文件：\n"
                "     实时演示.py --mode file --video 某段.mp4 --audio 某段.wav --no_show --save 输出/实时记录/样例"
                % a.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        mike = Maikefeng(device=a.mic)
        mike.start()
        try:
            import sounddevice as sd
            md = sd.query_devices(kind="input")
            print("麦克风设备: %s（默认采样率 %d）" % (md["name"], int(md["default_samplerate"])))
        except Exception:
            pass
        print("摄像头 %d + 麦克风已启动。关闭窗口 / 按 q 或 ESC 退出；"
              "最多运行 %.0f 秒后自动结束（--max_seconds 0 可一直运行）"
              % (a.camera, a.max_seconds))
    if a.asr and a.mode != "live":
        if "--asr" in sys.argv:
            print("提示：--asr 只在 live 模式生效（file 模式没有麦克风），已忽略")
        a.asr = False
    asr = AsrHoutai(a.asr_model) if a.asr else None
    if a.mode == "live":
        print("实时语音识别：%s" % ("已开启（后台加载模型，加载失败会自动降级；--no_asr 可关闭）"
                                if a.asr else "已关闭（--no_asr）"))

    # 录制缓冲
    rec = {"feat87": [], "proxy58": [], "state25": [], "willing": [],
           "face_ok": [], "yin_ok": [], "time": [], "conflict": []}
    lines_last = None
    bars_last = None
    i_frame = 0
    t_start = time.time()
    last_valid58 = None
    bs_zui = None               # 最近一次检测到人脸时 MediaPipe 的 52 维 blendshape（直接读到的您的表情）
    jieguo = None
    mdc = MaodunChuang(200)     # 矛盾分滚动窗口（创新点③），文本路来自 ASR
    wen_dao = -1                # 文本活跃到第几帧
    wen_v = 0.0                 # 该句词典效价
    md_now = (None, [])         # (矛盾分 or None, 证据)
    preview_vis = None
    zimu = {"key": None, "text": "", "t0": 0.0}
    zimu_str = "（正在听您说话…）"
    hs = Huashu(lunhuan=a.huashu_lunhuan, huati=a.huashu_huati)
    heard_new = None
    heard_show = ("", 0.0)
    utt_start = None
    utt_end = 0.0
    asr_last = 0.0
    zaosheng = 0.01          # 自适应底噪（慢跟）
    loud_cnt = 0
    llm_pend = None          # 正在等模型生成的那一句 {hao,key,fallback,t}
    jinqi = []               # 最近说过的句子（避免重复）
    WIN = "Member1 Live Demo"   # 窗口标题用 ASCII，OpenCV 在 Windows 上不支持中文标题（会乱码）
    try:
        if not a.no_show:
            import cv2
            cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        dushibai = 0
        while True:
            if a.max_seconds > 0 and (time.time() - t_start) > a.max_seconds:
                break
            if a.mode == "live" or (a.mode == "file" and not a.no_show):
                # 对齐 25fps：按墙钟节拍处理
                t_now = time.time()
                if i_frame > 0:
                    wait = t_start + i_frame / float(FPS) - t_now
                    if wait > 0:
                        time.sleep(wait)
            if a.mode == "live":
                ok, frame = cap.read()
                if not ok:
                    dushibai += 1
                    if dushibai > 100:
                        print("\n摄像头连续 100 次读不到画面，已退出（检查相机隐私开关或是否被其他程序占用）")
                        break
                    time.sleep(0.01)
                    continue
                dushibai = 0
                feat, ok_face = tiqu_zhen(lm, frame)
                wave = mike.zuijin(SPF)
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                feat, ok_face = tiqu_zhen(lm, frame)
                wave = audio[i_frame * SPF:(i_frame + 1) * SPF]
                if len(wave) < SPF:
                    wave = np.pad(wave, (0, SPF - len(wave)))
            i_frame += 1

            y4 = bm.yinbianma(wave.reshape(1, SPF))[0]          # (4,)
            rms = float(y4[0])
            yin_ok = bool(rms > 0.005)
            # 说话检测（仅 live）：自适应底噪 + 连续 4 帧超阈值才算开口，停 0.45 秒算说完
            speaking = False
            if a.mode == "live":
                now_t = time.time()
                if rms < zaosheng:
                    zaosheng = 0.92 * zaosheng + 0.08 * rms
                else:
                    zaosheng = 0.999 * zaosheng + 0.001 * rms
                yuzhi = max(0.055, zaosheng * 2.5 + 0.010)
                if rms > yuzhi:
                    loud_cnt += 1
                else:
                    loud_cnt = 0
                if loud_cnt >= 5:
                    if utt_start is None:
                        utt_start = now_t
                    utt_end = now_t
                if utt_start is not None:
                    speaking = (now_t - utt_end) < 0.5
                    if not speaking:
                        dur = utt_end - utt_start
                        if asr is not None and dur >= 0.8 and now_t - asr_last >= 1.5:
                            asr.tou(mike.zuijin(int(min(4.0, dur + 0.6) * SR)))
                            asr_last = now_t
                        utt_start = None
                    else:
                        # 说话拖得很长时，最多留最近 4 秒重新起算
                        if now_t - utt_start > 6.0:
                            utt_start = now_t - 2.0
            if asr is not None:
                h = asr.qu()
                if h:
                    heard_new = h
                    heard_show = (h, time.time())
                    wen_dao = i_frame + wenben_shichang(h)     # 这句话覆盖的帧范围
                    wen_v = float(bm.cidian_xiaojia(h))
            if ok_face and feat is not None:
                last_valid58 = feat
                bs_zui = np.asarray(feat[:52], np.float32).copy()   # 面板展示"读到你的表情"用
            elif last_valid58 is not None:
                feat = last_valid58.copy()
            else:
                feat = np.zeros(D_VIS, np.float32)

            out = yuce.tui(feat, y4, ok_face, yin_ok)
            rec["face_ok"].append(bool(ok_face))
            if a.mode == "live" and i_frame == 100 and not any(rec["face_ok"]):
                print("提示：前 100 帧未检测到任何人脸。若摄像头画面是灰色带锁的占位图，"
                      "说明被系统隐私开关/物理防窥滑块拦截，不是脚本问题。")
            rec["yin_ok"].append(yin_ok)
            rec["time"].append(round(time.time() - t_start, 3) if a.mode == "live" else i_frame / float(FPS))
            if out is not None:
                jieguo = out
                st = out["state"]
                rec["state25"].append(st.astype(np.float32))
                rec["willing"].append(float(out["willing"]))
                rec["feat87"].append(yuce.b87[-1].astype(np.float32))
                rec["proxy58"].append(yuce.b58[-1].astype(np.float32))
                # 矛盾分（创新点③）：说话方 25 维 + 声学 + ASR 文本效价
                w3 = (np.array([1.0, wen_v, abs(wen_v)], np.float32)
                      if i_frame <= wen_dao else np.zeros(3, np.float32))
                mdc.tui(out["p25"], out["y4"], w3)
                md_now = mdc.zuijin()
                rec["conflict"].append(np.nan if md_now[0] is None else float(md_now[0]))

            # ---- 底部字幕：TCN 状态/ASR 文本 ->（本地模型生成台词；失败/未启用时用话术引擎兜底）----
            now = time.time()
            if jieguo is not None or a.mode == "live":
                st_c = None if jieguo is None else jieguo["state"]
                dec_c = None if jieguo is None else jieguo["decision"]
                wil_c = None if jieguo is None else jieguo["willing"]

                # 1) 收模型结果
                if taici is not None:
                    r = taici.qu()
                    if r:
                        hao, txt = r
                        if llm_pend and hao >= llm_pend["hao"]:
                            pd = llm_pend
                            llm_pend = None
                            # 用户又开始说话了 → 丢弃这句，让位给倾听短句
                            if speaking and hs.key == "listen":
                                ok = None
                            else:
                                # 状态句要求引擎仍停在这个类别；回应句（reply）随时可上
                                ok = bool(txt) and (pd["key"] == "reply" or hs.key == pd["key"])
                            if ok is not None:
                                show = txt if ok else pd["fallback"]
                                zimu.update(key=pd["key"], text=show, t0=now)
                                hs.wenben, hs.t0 = show, now
                                print("数字人%s：%s" % ("（模型改写）" if ok else "（原句兜底）", show))
                                if ok:
                                    jinqi.append(show)
                                    del jinqi[:-4]
                    if llm_pend and now - llm_pend["t"] > 9.0:
                        pd = llm_pend
                        llm_pend = None
                        zimu.update(key=pd["key"], text=pd["fallback"], t0=now)
                        hs.wenben, hs.t0 = pd["fallback"], now
                        print("数字人（兜底超时）：%s" % pd["fallback"])

                # 2) 说话时取消尚未回来的状态请求（让位给倾听句）
                if speaking and llm_pend is not None and llm_pend["key"] != "reply":
                    llm_pend = None

                # 3) 引擎排期：说话->倾听，停顿->承接，否则按状态换句
                xin = hs.step(now, st_c, dec_c, speaking=speaking,
                              heard=(None if taici is not None else heard_new))

                # 4) ASR 听到的话：交给模型接话（未启用模型时由话术引擎处理）
                if heard_new and taici is not None and jieguo is not None and llm_pend is None:
                    jichu = huifu(heard_new) or "嗯，您说的我都记下了，接着跟我说说吧。"
                    hao = taici.qingqiu(jichu, st_c, dec_c, wil_c, heard=heard_new, jinqi=jinqi)
                    llm_pend = {"hao": hao, "key": "reply", "fallback": jichu, "t": now}
                    print("听到：%s  （模型正在把回应改写成自然口语…）" % heard_new)
                    heard_new = None
                elif heard_new and taici is None:
                    print("听到：%s" % heard_new)
                    heard_new = None

                # 5) 新的一句：状态/话题类交给模型；倾听/承接短句立即显示
                if xin is not None:
                    key, text = xin[0], xin[1]
                    if taici is not None and key not in ("listen", "reply") and llm_pend is None and st_c is not None:
                        hao = taici.qingqiu(text, st_c, dec_c, wil_c, heard=None, jinqi=jinqi)
                        llm_pend = {"hao": hao, "key": key, "fallback": text, "t": now}
                    else:
                        zimu.update(key=key, text=text, t0=now)
                        print("数字人：%s" % text)

                if zimu["text"]:
                    shown = min(len(zimu["text"]), int((now - zimu["t0"]) * 14) + 1)
                    zimu_str = zimu["text"][:shown] + ("▌" if shown < len(zimu["text"]) else "")
                else:
                    zimu_str = "（正在听您说话…）"
            else:
                zimu_str = "（正在听您说话…）"

            # ---- 画面 ----
            if not a.no_show or a.preview:
                st = jieguo["state"] if jieguo else np.zeros(25, np.float32)
                st = st.copy()
                st[17:25] = np.maximum(st[17:25], 0)
                st[17:25] /= (st[17:25].sum() + 1e-9)
                l2, bars = _yanse_zhuangtai(st)
                head = [("成员一 · 现场感知（摄像头+麦克风）", (255, 255, 255)),
                        ("模式: %s   帧: %d   窗: %d   人脸: %s" % (
                            "实时" if a.mode == "live" else "文件", i_frame,
                            jieguo["L"] if jieguo else 0, "有" if ok_face else "无"),
                         (150, 220, 150) if ok_face else (255, 120, 120))]
                if a.mode == "live":
                    head.append(("麦克风: %s  RMS %.3f" % ("有声" if yin_ok else "静音", rms),
                                 (150, 220, 150) if yin_ok else (255, 120, 120)))
                # 摄像头直接读到的您的表情（MediaPipe blendshape，和 TCN 预测分开显示）
                if ok_face and bs_zui is not None:
                    zy = zhaiyao_biaoqing(bs_zui)
                    if zy:
                        head.append(("读到你的表情: " + " · ".join("%s %.2f" % (n, v) for n, v in zy),
                                     (140, 235, 200)))
                    else:
                        head.append(("读到你的表情: 平静（无明显动作）", (140, 235, 200)))
                else:
                    head.append(("读到你的表情: （未检测到人脸）", (255, 160, 120)))
                if asr is not None and heard_show[0] and time.time() - heard_show[1] < 12.0:
                    hh = heard_show[0]
                    head.append(("听到: " + (hh[:16] + "…" if len(hh) > 16 else hh), (200, 220, 255)))
                if a.mode == "live" and i_frame >= 40 and not any(rec["face_ok"]):
                    head.append(("未检测到人脸（检查隐私开关/镜头）", (255, 160, 120)))
                if jieguo:
                    d = jieguo["decision"]
                    col = {"只做安全确认": (255, 120, 120), "先短句试探": (255, 210, 90),
                           "可主动搭话": (130, 230, 130)}.get(d, (220, 220, 220))
                    ms, mev = md_now
                    if ms is None:
                        mtxt, mcol = "矛盾分 —（本帧无文本）", (170, 170, 170)
                    else:
                        mtxt = "矛盾分 %.2f" % ms + (" · 假笑证据" if mev else "")
                        mcol = (255, 170, 110) if ms >= 0.4 else (200, 220, 200)
                    tail = [("", (0, 0, 0)),
                            (mtxt, mcol),
                            ("意愿分 %.3f" % jieguo["willing"], (255, 255, 255)),
                            ("建议: %s" % d, col),
                            (("（台词: %s 生成）" % taici.mingzi) if taici is not None
                             else "（TCN 条件均值，无听者历史）", (150, 150, 150))]
                else:
                    tail = [("", (0, 0, 0)), ("采集中… %d/%d 帧" % (len(yuce.b87), a.min_frames),
                                             (200, 200, 200))]
                lines = head + [("", (0, 0, 0))] + l2 + tail
                vis = huizhi_panel2(frame, lines, bars, zimu=zimu_str)
                if a.preview and jieguo and (i_frame % 100 == 0 or preview_vis is None):
                    preview_vis = vis.copy()
                if not a.no_show:
                    import cv2
                    cv2.imshow(WIN, vis)
                    if i_frame == 1:
                        try:
                            cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
                        except Exception:
                            pass
                    k = cv2.waitKey(1) & 0xFF
                    if k in (ord("q"), 27):
                        break
                    try:
                        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                            break   # 点了窗口右上角 X
                    except Exception:
                        pass
        # 文件模式：若 no_show，不建窗；这里结束主循环
    except KeyboardInterrupt:
        print("\n已手动中断（Ctrl+C）")
    finally:
        if mike is not None:
            mike.stop()
        if cap is not None:
            cap.release()
        if not a.no_show:
            try:
                import cv2
                cv2.destroyAllWindows()
            except Exception:
                pass

    # ---- 汇总 ----
    if a.preview and preview_vis is not None:
        import cv2
        os.makedirs(os.path.dirname(os.path.abspath(a.preview)), exist_ok=True)
        # cv2.imwrite 在 Windows 中文路径下会静默失败，用 imencode+tofile
        ok_p, buf = cv2.imencode(".png", preview_vis)
        if ok_p:
            buf.tofile(a.preview)
            print("已保存面板截图:", a.preview)
    print("\n处理帧数 %d，已输出状态帧数 %d" % (i_frame, len(rec["state25"])))
    if jieguo:
        st = jieguo["state"]
        print("最新状态: Valence %.3f  Arousal %.3f" % (st[15], st[16]))
        top = np.argsort(-st[17:25])[:2]
        print("  表情: %s %.2f, %s %.2f" % (BIAOQING_MINGZI[top[0]], st[17 + top[0]],
                                          BIAOQING_MINGZI[top[1]], st[17 + top[1]]))
        print("  意愿分 %.3f -> %s" % (jieguo["willing"], jieguo["decision"]))
    else:
        print("不足 %d 帧，未产生状态输出" % a.min_frames)

    if a.save and rec["state25"]:
        os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
        npz_lu = a.save + ".npz"
        np.savez_compressed(
            npz_lu,
            state25=np.stack(rec["state25"]).astype(np.float32),
            willing=np.asarray(rec["willing"], np.float32),
            conflict=np.asarray(rec["conflict"], np.float32),
            feat87=np.stack(rec["feat87"]).astype(np.float32),
            proxy58=np.stack(rec["proxy58"]).astype(np.float32),
            face_ok=np.asarray(rec["face_ok"], bool),
            yin_ok=np.asarray(rec["yin_ok"], bool),
            time=np.asarray(rec["time"], np.float32),
        )
        # 契约 JSON：每秒一帧（按 25fps 抽），用状态输出.zhuangtai 同结构
        import 状态输出 as zt
        zhen = []
        S = np.stack(rec["state25"])
        for t_idx in range(0, len(S), FPS):
            seg = S[max(0, t_idx - FPS // 2):t_idx + FPS // 2 + 1]
            m = seg.mean(0)
            wil = float(np.median(rec["willing"][max(0, t_idx - FPS // 2):t_idx + FPS // 2 + 1]))
            dj = str(yy.DANG_WEI[2 if wil >= yy.YUZHI_GAO else (1 if wil >= yy.YUZHI_DI else 0)])
            cw = np.asarray(rec["conflict"][max(0, t_idx - FPS // 2):t_idx + FPS // 2 + 1], np.float32)
            cf = float(np.nanmedian(cw)) if np.isfinite(cw).any() else float("nan")
            zhen.append(zt.zhuangtai(i_frame if a.mode == "file" else t_idx, m, cf, wil, dj,
                                     evidence=[], clip=(a.video or "live")))
        zt.cunzhuangtai({"source": a.mode, "video": a.video, "n_frames": i_frame,
                         "fps": FPS, "states": zhen},
                        a.save + ".json")
        print("已保存:", npz_lu, "和", a.save + ".json")


if __name__ == "__main__":
    zhu()
