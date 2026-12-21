# -*- coding: utf-8 -*-
"""成员一 现场演示的台词模型（本地 Qwen2-0.5B-Instruct，状态条件口语化）

为什么是"改写"而不是"让模型自由发挥"：
    TCN 只输出 25 维听者状态（15 AU + 效价/唤醒 + 8 表情）和意愿分，本身不产生文字。
    实测本机 0.5B 小模型直接自由生成会跑题/胡言（如"您心情糟了，我来给您添麻烦"）。
    所以这里做"状态条件改写"：
      1) 训练好的 TCN 预测状态 + 意愿档位 + ASR 听到的话
         → 由 话术引擎 / 关键词 决定"要表达什么意思"（原句）；
      2) 本模块把 TCN 状态（表情、效价、唤醒、主要动作、意愿档位）和老人原话
         一起写进提示词，让本地语言模型把原句改写成自然、口语化的一句台词，
         并保持原意与是否提问；
      3) 生成结果做合法性校验（必须称呼"您"、不超长、不改变提问属性、不跑题）；
         不通过或超时就退回原句。
    模型更大（如 缓存/qwen2.5-1.5b 存在）时自动优先使用更大模型。

用法（单独测试）：
    python 台词模型.py
"""
import glob
import os
import re
import threading
import time

import numpy as np

from 路径常量 import CACHE, AU_MINGZI, BIAOQING_MINGZI

AU_ZH = {
    "AU1": "眉心上扬", "AU2": "眉梢上扬", "AU4": "皱眉", "AU6": "脸颊上扬",
    "AU7": "眼睑收紧", "AU9": "皱鼻", "AU10": "上唇抬起", "AU12": "嘴角上扬",
    "AU14": "酒窝", "AU15": "嘴角下垂", "AU17": "下巴上抬", "AU23": "抿嘴",
    "AU24": "嘴唇收紧", "AU25": "嘴唇微张", "AU26": "下颌放松",
}
BIAOQING_ZH = {
    "Neutral": "平静", "Happy": "开心", "Sad": "难过", "Surprise": "惊讶",
    "Fear": "害怕", "Disgust": "嫌弃", "Anger": "生气", "Contempt": "轻蔑",
}

SYS_PROMPT = (
    "你是陪伴老人的数字人小暖。请根据老人此刻的状态，把【原句】改写得像家常话一样自然、口语化："
    "不超过25个字，意思不变，用“您”称呼老人，原句是问句就保留提问。只输出改写后的那一句话，不加引号。"
)

EXAMPLES = [
    ("老人状态：意愿分0.79（可主动搭话），表情平静，效价-0.06，嘴角带笑。\n"
     "【原句】您今天状态不错呀，最近有什么开心的事想跟我聊聊吗？",
     "看您今天气色真好，最近有什么开心事，跟我说说呗？"),
    ("老人状态：意愿分0.45（只做安全确认），表情难过，效价-0.40。\n"
     "【原句】您先别着急，我就在这儿陪着您。哪里不舒服，慢慢跟我说。",
     "您别急，我就在这儿陪着您，哪儿不舒服就慢慢说。"),
    ("老人状态：意愿分0.80（可主动搭话），老人刚说：我最近睡不好，总是半夜醒来。\n"
     "【原句】您最近睡得怎么样？晚上睡不踏实，白天可以少睡会儿。",
     "睡不好真熬人，您白天有没有补个觉呀？"),
    ("老人状态：意愿分0.80（可主动搭话），表情开心，效价+0.50。\n"
     "【原句】出去走走心情就是好，公园里今天热闹吗？",
     "出去走走心情就是好，公园里今天热闹不？"),
]

BAD_HUA = (
    "作为AI", "作为人工智能", "语言模型", "有什么可以帮", "请问有什么",
    "很高兴为您服务", "客服", "抱歉打扰", "给您添麻烦",
)


def zhuangtai_jianyao(state, decision=None, willing=None, heard=None):
    """(25,) 状态 -> 提示词里的一行状态摘要（给模型调配语气用）"""
    st = np.asarray(state, np.float32).reshape(-1)
    ex = st[17:25]
    top = int(np.argmax(ex))
    ming = BIAOQING_ZH.get(BIAOQING_MINGZI[top], BIAOQING_MINGZI[top])
    va, ar = float(st[15]), float(st[16])
    au = st[:15]
    au_top = int(np.argmax(au))
    au_s = AU_ZH.get(AU_MINGZI[au_top], AU_MINGZI[au_top])
    wil = ("%.2f（%s）" % (float(willing), decision)) if willing is not None else "未知"
    s = "老人状态：意愿分%s，表情%s，效价%+.2f，唤醒%+.2f，%s%.2f。" % (
        wil, ming, va, ar, au_s, float(au[au_top]))
    if heard:
        s += "老人刚说：%s。" % heard
    return s


def _zichong(x):
    return set(ch for ch in str(x) if "\u4e00" <= ch <= "\u9fff")


def qingli(txt, base):
    """校验模型改写：去前缀/引号、限长、称呼必须用您、提问属性不变、不跑题；无效返回 None"""
    t = str(txt or "").strip()
    t = re.sub(r"^(回应|回答|改写|小暖|数字人|台词|输出)\s*[:：]\s*", "", t)
    t = t.split("\n")[0].strip()
    t = t.strip('"“”\'‘’「」『』 ')
    t = re.sub(r"^【原句】", "", t)
    if not t:
        return None
    if len(t) > 42:
        t = t[:40].rstrip("，,、") + "。"
    if len(t) < 4 or any(b in t for b in BAD_HUA):
        return None
    if not _zichong(t):
        return None
    if "你" in t:                       # 必须用"您"
        return None
    if "您" in str(base) and "您" not in t:
        return None
    q_base = any(c in str(base) for c in "？?吗呢")
    q_new = any(c in t for c in "？?")
    if q_new and not q_base:            # 原句不提问（如安全确认），改写也不许追问
        return None
    if q_base and not (q_new or any(c in t for c in "吗呢吧")):
        return None                     # 原句是问句，改写不能把问题弄丢
    a, b = _zichong(base), _zichong(t)
    if a and len(a & b) / float(len(a)) < 0.4:   # 与原句太不像视为跑题
        return None
    return t


def zhaomoxing(model=None):
    """按优先级找本地台词模型目录：缓存/qwen2.5-1.5b > 缓存/qwen2.5-0.5b > HF 缓存 Qwen2-0.5B-Instruct"""
    if model and os.path.isdir(model) and os.path.isfile(os.path.join(model, "config.json")):
        return model
    env = os.environ.get("TAICI_MODEL")
    if env and os.path.isdir(env):
        return env
    for c in [os.path.join(CACHE, "qwen2.5-1.5b"), os.path.join(CACHE, "qwen2.5-0.5b")]:
        if os.path.isfile(os.path.join(c, "config.json")):
            return c
    pat = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2-0.5B-Instruct/snapshots/*")
    for c in sorted(glob.glob(pat), reverse=True):
        if os.path.isfile(os.path.join(c, "config.json")):
            return c
    return None


class TaiciMoxing:
    """本地 Qwen 台词改写器（CPU float32）"""

    def __init__(self, model=None, max_new_tokens=30, threads=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.lu = zhaomoxing(model)
        if not self.lu:
            raise FileNotFoundError("找不到本地台词模型（缓存/qwen2.5-1.5b 或 HF 缓存 Qwen2-0.5B-Instruct）")
        if threads:
            torch.set_num_threads(int(threads))
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(self.lu, local_files_only=True)
        self.mdl = AutoModelForCausalLM.from_pretrained(
            self.lu, local_files_only=True, dtype=torch.float32)
        self.mdl.eval()
        self.max_new_tokens = int(max_new_tokens)
        self.jiazai_miao = time.time() - t0
        self._suo = threading.Lock()

    def _goujian(self, base, state, decision=None, willing=None, heard=None, jinqi=()):
        msg = [{"role": "system", "content": SYS_PROMPT}]
        for u, a in EXAMPLES:
            msg.append({"role": "user", "content": u})
            msg.append({"role": "assistant", "content": a})
        u = zhuangtai_jianyao(state, decision, willing, heard)
        if jinqi:
            u += "\n你刚才说过：%s，不要重复。" % (" / ".join(list(jinqi)[-2:]))
        u += "\n【原句】%s" % base
        msg.append({"role": "user", "content": u})
        return self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)

    def shengcheng(self, base, state, decision=None, willing=None, heard=None, jinqi=(),
                   temperature=0.35, top_p=0.85):
        """返回改写后的一句话（str）或 None（校验不通过时由调用方退回原句）"""
        with self._suo:
            text = self._goujian(base, state, decision, willing, heard, jinqi)
            ids = self.tok(text, return_tensors="pt")
            with self.torch.no_grad():
                out = self.mdl.generate(
                    **ids, max_new_tokens=self.max_new_tokens, do_sample=True,
                    temperature=float(temperature), top_p=float(top_p),
                    repetition_penalty=1.05, no_repeat_ngram_size=4)
            gen = self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        return qingli(gen, base)


class TaiciHoutai:
    """后台线程：只保留最新一个请求，结果放 (序号, 改写文本或 None) 给 qu()"""

    def __init__(self, model=None, max_new_tokens=30, threads=None):
        self.moxing = TaiciMoxing(model, max_new_tokens=max_new_tokens, threads=threads)
        self.suo = threading.Lock()
        self.tj = threading.Condition(self.suo)
        self.renwu = None
        self.jieguo = None
        self.hao = 0
        self.ts = threading.Thread(target=self._xunhuan, daemon=True)
        self.ts.start()

    @property
    def mingzi(self):
        lu = self.moxing.lu.rstrip("/\\")
        if "Qwen2-0.5B" in lu or "qwen2.5-0.5b" in lu:
            return "Qwen2-0.5B-Instruct"
        if "1.5b" in lu.lower():
            return "Qwen2.5-1.5B-Instruct"
        return os.path.basename(lu)

    def qingqiu(self, base, state, decision=None, willing=None, heard=None, jinqi=()):
        with self.suo:
            self.hao += 1
            self.renwu = (self.hao, str(base),
                          None if state is None else np.asarray(state, np.float32).copy(),
                          decision, None if willing is None else float(willing), heard, tuple(jinqi))
            self.tj.notify()
            return self.hao

    def qu(self):
        with self.suo:
            r = self.jieguo
            self.jieguo = None
            return r

    def _xunhuan(self):
        while True:
            with self.suo:
                while self.renwu is None:
                    self.tj.wait()
                hao, base, st, dec, wil, heard, jinqi = self.renwu
                self.renwu = None
            try:
                txt = self.moxing.shengcheng(base, st, dec, wil, heard=heard, jinqi=jinqi)
            except Exception as e:
                print("台词模型生成出错:", e)
                txt = None
            with self.suo:
                self.jieguo = (hao, txt)


def zhu():
    """单独测试：给定几种状态 + 原句看模型会怎么改写"""
    t0 = time.time()
    m = TaiciMoxing()
    print("模型：%s  加载 %.1fs" % (m.lu, time.time() - t0))
    ex = np.zeros(25, np.float32)
    ex[17] = 0.58
    ex[18] = 0.25
    ex[15:17] = [-0.06, 0.16]
    sad = np.zeros(25, np.float32)
    sad[15:17] = [-0.45, 0.1]
    sad[17] = 0.4
    sad[19] = 0.5
    happy = np.zeros(25, np.float32)
    happy[15:17] = [0.5, 0.4]
    happy[17] = 0.25
    happy[18] = 0.6
    for name, base, st, dec, wil, heard in [
        ("平静常态", "您今天感觉怎么样呀？", ex, "可主动搭话", 0.79, None),
        ("只做安全确认", "您先别着急，我就在这儿陪着您。哪里不舒服，慢慢跟我说。", sad, "只做安全确认", 0.42, None),
        ("开心", "看您心情挺好，我也跟着高兴！有什么好事呀？", happy, "可主动搭话", 0.85, None),
        ("听到睡不好", "您最近睡得怎么样？晚上睡不踏实，白天可以少睡会儿。", ex, "可主动搭话", 0.79, "我最近睡不好，总是半夜醒来。"),
        ("听到一个人", "我明白一个人待着的感觉。您别担心，我就在这儿陪您说话。", ex, "只做安全确认", 0.55, "孩子们都在外地工作，家里就我一个人。"),
    ]:
        t = time.time()
        print("[%s] %.1fs -> %s" % (name, time.time() - t,
              m.shengcheng(base, st, dec, wil, heard=heard)))


if __name__ == "__main__":
    zhu()
