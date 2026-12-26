# -*- coding: utf-8 -*-
"""成员一 流式感知核心（联调用，不含任何 Web 依赖）

上游（成员五）给的是 16 kHz / PCM16 / 20 ms / 640 B 音频帧 + 浏览器视频帧；
本模块把它们对齐成训练口径（44.1 kHz / 40 ms / 1764 点 / 25 fps），再走
    代理校准 -> 87 维 -> 滑窗 TCN -> 25 维听者状态
    + 矛盾分（创新点③） + 意愿分/三档（创新点⑤）
最后按 状态输出.zhuangtai 的契约打包，由 perception_gateway.py（协议 v1.1）推给成员三。

三件事是联调必须处理的，这里都做掉了：
  1) 采样率/帧长适配：2 个 20 ms 帧拼成 1 个 40 ms 帧，再重采样 16k -> 44.1k，
     保证 F0/谱质心与训练分布一致（yinbianma 的 lag 按 sr 计算）。
  2) 暂停语义：成员五在 endpoint 时暂停转发，本模块内部按 25 fps 继续走静音帧，
     让「沉默时长」照常累积，而不是把断流当成没数据。
  3) 时间戳对齐：视频帧按 ts 缓存，音频帧驱动帧钟；视频过期会标记 lian_ok=False。

单机演示（实时演示.py）只复用其中的 MaodunChuang。
"""
import math
import queue
import threading
import time
from collections import deque

import numpy as np

from 路径常量 import FPS, SR, SPF
import 三路编码 as bm
import 矛盾检测 as md
import 状态输出 as sc

SHANGYOU_SR = 16000          # 成员五 /ws/capture 的口径
SHANGYOU_MS = 20             # 每帧 20 ms
ZHEN_MS = 1000.0 / FPS       # 本模块帧长 40 ms
PROXY_R58 = 0.376            # 代理校准 58 维相关系数（置信度参考，非概率）
SHIPIN_GUOQI_MS = 400        # 视频帧超过这个年龄就算过期


# ======================================================================
# 音频适配：16k/20ms -> 44.1k/40ms
# ======================================================================
class YinpinShipei:
    """把上游任意采样率的 PCM 拼成 40 ms 帧，并重采样到 44.1 kHz"""

    def __init__(self, sr_in=SHANGYOU_SR):
        from scipy.signal import resample_poly
        self.sr_in = int(sr_in)
        g = math.gcd(SR, self.sr_in)
        self.up, self.down = SR // g, self.sr_in // g
        self._resample = resample_poly
        self.chu = int(round(SPF * self.sr_in / SR))     # 40 ms 在输入采样率下的点数
        self.buf = np.zeros(0, np.float32)

    def wei(self, x):
        """喂一段 float32 [-1,1]（输入采样率），吐出 0~N 个 44.1k/1764 点帧"""
        x = np.asarray(x, np.float32).reshape(-1)
        self.buf = np.concatenate([self.buf, x]) if self.buf.size else x.copy()
        out = []
        while len(self.buf) >= self.chu:
            seg = self.buf[:self.chu]
            self.buf = self.buf[self.chu:]
            up = self._resample(seg, self.up, self.down).astype(np.float32)
            if len(up) < SPF:
                up = np.pad(up, (0, SPF - len(up)))
            out.append(up[:SPF])
        return out

    @staticmethod
    def pcm16_zhuan(b):
        """PCM16 小端字节 -> float32 [-1,1]"""
        a = np.frombuffer(b, dtype="<i2")
        return (a.astype(np.float32) / 32768.0).astype(np.float32)


# ======================================================================
# 矛盾分窗口（创新点③）：实时链路复用
# ======================================================================
class MaodunChuang:
    """滚动窗口算矛盾分：说话方 25 维 + 4 维声学 + 3 维文本 -> 每帧 0~1

    文本路没有内容时 maodunfen 返回 NaN（沉默帧不计），这里如实透出 None。
    """

    def __init__(self, chuang=200):
        self.b25 = deque(maxlen=chuang)
        self.by = deque(maxlen=chuang)
        self.bw = deque(maxlen=chuang)

    def tui(self, p25, y4, wen3):
        self.b25.append(np.asarray(p25, np.float32).reshape(25))
        self.by.append(np.asarray(y4, np.float32).reshape(4))
        self.bw.append(np.asarray(wen3, np.float32).reshape(3))

    def zuijin(self, n=6):
        """返回 (score or None, evidence list)；取最近 n 帧的中位数，抗抖"""
        if len(self.b25) < 8:
            return None, []
        f = np.stack(self.b25, 0)
        y = np.stack(self.by, 0)
        w = np.stack(self.bw, 0)
        s, xj = md.maodunfen(f, y, w)
        tail = s[-min(n, len(s)):]
        v = float(np.nanmedian(tail)) if np.isfinite(tail).any() else float("nan")
        ev = []
        if np.isfinite(v):
            k = len(s) - 1
            while k >= max(0, len(s) - n):
                if xj["evidence"][k] > 0:
                    ev = ["au06_low_au12_high"]
                    break
                k -= 1
        return (None if not np.isfinite(v) else round(v, 4)), ev


def wenben_zhen(text, val=None):
    """一句话 -> 该帧的 3 维文本特征 [活跃, 效价, 强度]"""
    s = str(text or "").strip()
    if not s:
        return np.zeros(3, np.float32)
    v = float(bm.cidian_xiaojia(s)) if val is None else float(val)
    return np.array([1.0, v, abs(v)], np.float32)


def wenben_shichang(text):
    """按中文约 4 字/秒估这句话占多少帧（上游没给 t1 时用）"""
    n = len(str(text or "").strip())
    return max(1, int(round(n / 4.0 * FPS)))


# ======================================================================
# 会话：帧钟 + 状态机 + 推理 + 契约
# ======================================================================
class Huihua:
    """一路会话。音频帧驱动 25 fps 帧钟，视频帧异步解码，5 Hz 出契约。

    回调 cb(obj) 在会话线程里调用（推送/落盘由调用方负责）。
    """

    def __init__(self, session_id, sr_in=SHANGYOU_SR, cb=None,
                 chuang=200, zuishao=50, tuichu_hz=5.0, vad_thr=None,
                 cs=None, jz=None):
        from 实时演示 import ShishiYuce, jiazai_jiaozhun      # 延迟导入，避免循环
        self.sid = str(session_id)
        self.shipei = YinpinShipei(sr_in)
        self.yuce = ShishiYuce(chuang=chuang, zuishao=zuishao,
                               cs=cs, jz=jz or jiazai_jiaozhun())
        self.maodun = MaodunChuang(chuang)
        self.cb = cb
        self.tuichu_mei = max(1, int(round(FPS / tuichu_hz)))   # 每 5 帧推一次 = 5 Hz
        self.vad_thr = vad_thr

        self.yin_q = deque(maxlen=250)          # 待处理的 40 ms 帧（10 秒）
        self.shipin_q = queue.Queue(maxsize=8)  # 待解码的视频帧 (ts_ms, jpeg)
        self.suo = threading.Lock()
        self.f58 = np.zeros(58, np.float32)     # 最近一次人脸代理特征
        self.f_ok = False
        self.f_ts = -1e12
        self.blend = None                       # 最近一次 52 维 blendshape（可选展示）

        self.zhen = 0
        self.t0_ms = None
        self.paused = False
        self.ended = False
        self.underrun = 0
        self.jiance = deque(maxlen=250)         # 最近 10 秒 RMS，用于自适应底噪
        self.wen_dao = -1                       # 文本活跃到哪一帧
        self.wen_v = 0.0
        self.wen_yuan = ""
        self.dangqian = None                    # 最近一次契约
        self.dang_shang = None                  # 上一次推送的档位
        self.dang_hou = None                    # 候选新档位（防抖用）
        self.dang_hou_zhen = 0                  # 候选档位从哪一帧开始
        self.shang_tui_zhen = 0                 # 上一次推送的帧号
        self.gengxin_shi = time.time()
        self.cuowu = None
        self._threads = []
        self._stop = threading.Event()

    # ---------------- 输入 ----------------
    def wei_yinpin(self, pcm, sr=None, ts_ms=None):
        """pcm: bytes(PCM16) 或 np.float32；sr 默认 16000"""
        if self.ended:
            return 0
        if sr is not None and int(sr) != self.shipei.sr_in:
            self.shipei = YinpinShipei(int(sr))
        x = self.shipei.pcm16_zhuan(pcm) if isinstance(pcm, (bytes, bytearray)) else pcm
        frames = self.shipei.wei(x)
        with self.suo:
            if self.t0_ms is None and ts_ms is not None:
                self.t0_ms = float(ts_ms)
            for f in frames:
                self.yin_q.append(f)
            self.gengxin_shi = time.time()
        return len(frames)

    def wei_shipin(self, jpeg, ts_ms=None):
        if self.ended:
            return
        try:
            self.shipin_q.put_nowait((float(ts_ms if ts_ms is not None else time.time() * 1000), jpeg))
        except queue.Full:
            pass                                  # 背压：解码跟不上就丢最新帧
        self.gengxin_shi = time.time()

    def wei_wenben(self, text, t0_ms=None, t1_ms=None, val=None):
        """成员二给的识别文本（服务端内部转发），只用于矛盾分的文本路"""
        s = str(text or "").strip()
        if not s:
            return
        n = wenben_shichang(s)
        if t1_ms is not None and self.t0_ms is not None:
            n = max(1, int(round((float(t1_ms) - float(t0_ms or self.t0_ms)) / ZHEN_MS)))
        with self.suo:
            self.wen_yuan = s
            self.wen_v = float(bm.cidian_xiaojia(s)) if val is None else float(val)
            self.wen_dao = self.zhen + n
            self.gengxin_shi = time.time()

    def kongzhi(self, event):
        """endpoint / pause -> 暂停；resume / no_speech -> 恢复；reset / error"""
        e = str(event or "").lower()
        if e in ("endpoint", "pause", "stop_capture"):
            self.paused = True
        elif e in ("resume", "no_speech", "pending", "start"):
            self.paused = False
        elif e == "error":
            self.paused = True
            self.cuowu = "upstream_error"
        elif e == "reset":
            self.paused = False
            self.cuowu = None
            with self.suo:
                self.yin_q.clear()
        self.gengxin_shi = time.time()
        return {"session_id": self.sid, "paused": self.paused, "event": e}

    # ---------------- 内部 ----------------
    def _yin_ok(self, rms):
        self.jiance.append(float(rms))
        if self.vad_thr is not None:
            return rms > self.vad_thr
        floor = float(np.percentile(np.array(self.jiance), 20)) if len(self.jiance) >= 25 else 0.0
        return rms > max(0.02, 2.5 * floor + 0.008)

    def _shipin_xiancheng(self):
        """视频解码线程：jpeg -> MediaPipe 58 维（模型在本线程内创建）"""
        import cv2
        from 代理校准 import chuangjian_tiquqi, tiqu_zhen
        lm = None
        while not self._stop.is_set():
            try:
                ts, jpeg = self.shipin_q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if lm is None:
                    lm = chuangjian_tiquqi()
                arr = np.frombuffer(jpeg, np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                f, ok = tiqu_zhen(lm, img)
                with self.suo:
                    if ok and f is not None:
                        self.f58 = np.asarray(f, np.float32).reshape(58)
                        self.f_ok = True
                    else:
                        self.f_ok = False
                    self.f_ts = ts
            except Exception as e:                # 解码/模型异常不拖垮会话
                self.cuowu = "video:%s" % type(e).__name__
        try:
            if lm is not None:
                lm.close()
        except Exception:
            pass

    def _yi_zhen(self):
        """走一帧：取音频（没有就静音）-> 87 维 -> TCN -> 矛盾/意愿"""
        with self.suo:
            if self.paused or not self.yin_q:
                if not self.paused:
                    self.underrun += 1
                seg = np.zeros(SPF, np.float32)
            else:
                seg = self.yin_q.popleft()
            f58, f_ok, f_ts = self.f58.copy(), self.f_ok, self.f_ts
            wen_dao, wen_v = self.wen_dao, self.wen_v

        y4 = bm.yinbianma(seg[None, :], sr=SR)[0]
        yin_ok = self._yin_ok(float(y4[0])) and not self.paused
        ts_now = (self.t0_ms or 0.0) + self.zhen * ZHEN_MS
        lian_ok = bool(f_ok and (ts_now - f_ts) < SHIPIN_GUOQI_MS)

        jieguo = self.yuce.tui(f58, y4, lian_ok, yin_ok)
        self.zhen += 1
        if jieguo is None:
            return None

        p25 = jieguo.get("p25")
        if p25 is None:                          # 兼容未改动的 ShishiYuce
            from 实时演示 import proxy_to_87
            p25 = proxy_to_87(f58[None, :], y4[None, :], self.yuce.jz)[1][0]
        wen3 = np.array([1.0, wen_v, abs(wen_v)], np.float32) if self.zhen <= wen_dao \
            else np.zeros(3, np.float32)
        self.maodun.tui(p25, y4, wen3)
        md_score, md_ev = self.maodun.zuijin()

        obj = sc.zhuangtai(
            t=self.zhen - 1, z25=jieguo["state"],
            conflict=(np.nan if md_score is None else md_score),
            willing=jieguo["willing"], juece=jieguo["decision"],
            evidence=md_ev, clip=self.sid)
        obj.update({
            "schema": "member1.state.v1",
            "session_id": self.sid,
            "ts_ms": int(round(ts_now)),
            "paused": bool(self.paused),
            "ready": True,
            "frames": int(jieguo["L"]),
            "face_ok": bool(lian_ok),
            "speech": bool(yin_ok),
            "underrun": int(self.underrun),
            "confidence": self._zhixin(jieguo),
            "conflict_text": self.wen_yuan if self.zhen <= wen_dao else "",
        })
        self.dangqian = obj
        return obj

    def _zhixin(self, jieguo):
        """启发式置信度（不是标定概率）：人脸占比 + 窗口填充 + 代理精度上限"""
        ok = np.array(self.yuce.b_lian_ok, bool)
        ratio = float(ok.mean()) if ok.size else 0.0
        fill = min(1.0, jieguo["L"] / float(self.yuce.chuang))
        return round(0.4 * ratio + 0.3 * fill + 0.3 * PROXY_R58, 3)

    def _yunxing(self):
        """帧钟线程：严格 25 fps，暂停/断流都走静音帧"""
        next_t = time.perf_counter()
        while not self._stop.is_set():
            obj = None
            try:
                obj = self._yi_zhen()
            except Exception as e:
                self.cuowu = "tick:%s" % type(e).__name__
            if obj is not None:
                dang = obj["decision"]
                due = (self.zhen % self.tuichu_mei == 0)
                # 档位变化触发：新档位要稳住 0.5 秒，且距上次推送 ≥0.4 秒，避免阈值附近抖动刷屏
                if dang != self.dang_shang:
                    if dang != self.dang_hou:
                        self.dang_hou, self.dang_hou_zhen = dang, self.zhen
                    bian = (self.zhen - self.dang_hou_zhen >= int(0.5 * FPS)
                            and self.zhen - self.shang_tui_zhen >= int(0.4 * FPS))
                else:
                    self.dang_hou = None
                    bian = False
                if due or bian:
                    self.dang_shang = dang
                    self.shang_tui_zhen = self.zhen
                    if self.cb is not None:
                        try:
                            self.cb(obj)
                        except Exception as e:
                            self.cuowu = "sink:%s" % type(e).__name__
            next_t += 1.0 / FPS
            nap = next_t - time.perf_counter()
            if nap > 0:
                time.sleep(nap)
            else:
                next_t = time.perf_counter()      # 落后就重置节拍，不追帧

    # ---------------- 生命周期 ----------------
    def qidong(self):
        for target in (self._shipin_xiancheng, self._yunxing):
            th = threading.Thread(target=target, daemon=True)
            th.start()
            self._threads.append(th)
        return self

    def tingzhi(self):
        self.ended = True
        self._stop.set()
        for th in self._threads:
            th.join(timeout=1.0)
        self._threads = []

    def zhuangtai_jianbao(self):
        return {
            "session_id": self.sid,
            "frames": self.zhen,
            "paused": self.paused,
            "ready": self.dangqian is not None,
            "face_ok": self.f_ok,
            "underrun": self.underrun,
            "error": self.cuowu,
            "idle_s": round(time.time() - self.gengxin_shi, 1),
            "sr_in": self.shipei.sr_in,
        }