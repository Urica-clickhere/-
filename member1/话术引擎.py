# -*- coding: utf-8 -*-
"""成员一 现场演示的对话话术引擎（临时规则版）

之前只有 8 条固定话术，条件一变就来回重复。现在改成：
  1) 话术库按「意愿档位 × 主导表情 × 效价/唤醒」分成 8 类，每类 6~14 条；
  2) 每类内部"洗牌袋"轮换，不连续重复；同一句停留超过 9 秒自动换下一句；
  3) 每隔约 24 秒主动抛一个新话题（吃饭/睡眠/天气/老歌/家人/回忆…）；
  4) 麦克风检测到您说话时切换到「倾听」短句轮换，停顿后接一句承接语；
  5) 可选接入 ASR（faster-whisper）：听到您说的话后按关键词（不舒服、吃饭、
     睡眠、家人、孤单、天气、散步…）给出针对性回应。

对外只有一个类 `Huashu`：
    hs = Huashu()
    new = hs.step(now, state25, decision, speaking=bool, heard=str|None)
    # new 为 (key, text) 表示该换新的一句了；None 表示继续显示当前句。
"""
import random
import re
import time


# ----------------------------------------------------------------------
# 话术库
# ----------------------------------------------------------------------
HUATI = {
    # 低意愿 / 需安抚
    "safe": [
        "您先别着急，我就在这儿陪着您。哪里不舒服，慢慢跟我说。",
        "不急不急，咱们慢慢来。您想说什么都可以，我听着。",
        "您现在还好吗？要是觉得不舒服，先坐下来歇一会儿。",
        "我在这儿呢，您不用急。有什么想说的，我一句一句听。",
        "先深呼吸一下，放松一点。我一直都在。",
        "要是累了就先歇歇，我等您。",
        "您慢慢讲，别勉强自己，我听得很清楚。",
        "没关系的，想到哪儿说到哪儿，我陪着您。",
        "您先喝口水，缓一缓，我们再聊。",
        "不着急做决定，您舒服最重要。",
    ],
    # 中等意愿：短句试探
    "probe": [
        "我在听着呢，您慢慢说，不着急。",
        "嗯，您说，我听着。",
        "您今天感觉怎么样呀？",
        "这两天过得还顺心吗？",
        "有什么想聊的，尽管跟我说。",
        "我先陪您说说话，您看想聊点什么？",
        "您要是有心事，说给我听听，我帮您分担分担。",
        "今天天气还不错，您出门走走了吗？",
        "您最近睡得好吗？",
        "家里都还好吧？有什么新鲜事吗？",
    ],
    # 高意愿：可主动搭话（默认）
    "chat": [
        "您今天状态不错呀，最近有什么开心的事想跟我聊聊吗？",
        "您平时这个时间都在做什么呀？",
        "您有什么兴趣爱好吗？比如听听戏、下下棋？",
        "您年轻的时候是做什么工作的呀？",
        "您有几个孩子呀？他们常回来看您吗？",
        "您最喜欢吃什么菜？改天可以跟家里人说说。",
        "您今天有没有出门走走？",
        "您最近在看什么电视节目呀？",
        "您会唱什么歌吗？我可想听您哼两句了。",
        "您住的地方附近有什么好玩的吗？",
        "您觉得今天过得怎么样？",
        "您有什么想跟家里人说的话吗？我帮您记着。",
        "您平时喜欢热闹还是安静呀？",
        "您今天精神头看着不错，是不是休息得好？",
    ],
    "happy": [
        "看您心情挺好，我也跟着高兴！有什么好事呀？",
        "您笑起来真精神！今天遇到什么开心事啦？",
        "听您这么一说，我都跟着开心起来了。",
        "好啊，高兴的事就要多说说，越说越开心！",
        "您今天气色不错呀，是不是有什么喜事？",
        "开心的时候就要多笑笑，我陪您一起乐呵。",
        "这真是件好事，您再多讲讲？",
        "看到您高兴，我心里也暖洋洋的。",
    ],
    "sad": [
        "听起来您心里有点难受，我在这儿陪着您，愿意的话跟我说说好吗？",
        "心里不痛快，说出来会好受一些。我听着呢。",
        "我懂您的感受，别一个人憋着，有我在。",
        "难过的时候不用硬撑，我陪您坐一会儿。",
        "您愿意的话，跟我讲讲发生了什么？",
        "慢慢来，不着急，我一直陪着您。",
    ],
    "angry": [
        "您先消消气，慢慢讲，我听着呢。",
        "这事确实让人不痛快，您别气坏了身子。",
        "先喝口水，缓缓再说，我在这儿。",
        "气归气，身体要紧，您别往心里去。",
        "您说说看是谁惹您不高兴了？我帮您分析分析。",
        "咱们先深呼吸，慢慢来。",
    ],
    "fear": [
        "别怕，有我在呢，您先深呼吸一下，慢慢说。",
        "没事的，我就在这儿陪着您，不怕。",
        "您担心什么，跟我说说，我们一起想办法。",
        "放轻松，有我在，您不是一个人。",
        "别慌，慢慢来，我听着呢。",
        "要是害怕，就看看周围，您很安全。",
    ],
    "low_va": [
        "我在的，您慢慢说，我一直在听。",
        "我在陪您呢，有什么想说的都可以讲。",
        "不想说话也没关系，我陪您安静待一会儿。",
        "您今天好像有点提不起精神，要不要歇一会儿？",
        "是不是累了？先休息一下，我在这儿等您。",
        "有什么烦心事可以跟我说说，别闷在心里。",
    ],
    "disgust": [
        "看您好像有点嫌弃的样子，是遇到什么不顺心的事了吗？",
        "有什么让您不舒服的地方，跟我说说。",
        "不喜欢就不勉强，咱们换个话题聊聊？",
    ],
    "surprise": [
        "哎哟，什么事让您这么惊讶呀？",
        "看您一脸惊喜，快跟我讲讲！",
        "是不是遇到什么意外的好事了？",
    ],
}

# 主动开新话题（长时间没换句时抽一句）
HUATI_ZHU = [
    "说到这个，您今天吃饭胃口怎么样？",
    "对了，您昨晚睡得好吗？",
    "今天外面天气怎么样，您出门了吗？",
    "您家里养花或者养小动物吗？",
    "您有没有什么特别怀念的老地方？",
    "您年轻时候最难忘的一件事是什么呀？",
    "您平时喜欢听什么歌或者戏曲？",
    "您最近身体感觉怎么样，有没有哪里不舒服？",
    "您跟邻居们平时来往多吗？",
    "您有什么拿手菜吗？",
    "您觉得现在和以前比，最大的变化是什么？",
    "要是周末家里人回来，您想跟他们做点什么？",
    "您最近有没有什么开心的小事？",
    "您平时会出去锻炼吗，比如散散步、打打太极？",
    "您喜欢看什么类型的电视节目？",
    "有什么想学的或者想试试的新鲜事吗？",
]

# 用户正在说话时的倾听短句
QINGTING = [
    "嗯嗯，我在听。",
    "嗯，您慢慢说。",
    "然后呢？",
    "嗯，我明白了。",
    "您接着说，我听着呢。",
    "对，对，我在听。",
    "嗯，是这样啊。",
    "好，您接着说。",
]

# 用户说完、但没有识别到具体内容时的承接语
CHENJIE = [
    "嗯，您说的我都记下了，接着跟我说说吧。",
    "我听到啦，您接着说。",
    "嗯，谢谢您跟我说这些，我都听着呢。",
    "好的，我记着呢，您还有想说的吗？",
]

# ASR 关键词 → 回应（按顺序匹配，先命中先用）
GUANJIAN = [
    (("疼", "痛", "不舒服", "难受", "头晕", "胸闷", "心慌", "血压", "吃药", "病"),
     "您说不舒服，先坐下歇会儿，别着急；要是厉害就告诉我，咱们联系家里人。"),
    (("吃", "饭", "饿", "菜", "粥", "喝"), "说到吃的啦，您今天吃了点什么？胃口还好吗？"),
    (("睡", "失眠", "困", "半夜", "做梦"), "您最近睡得怎么样？晚上睡不踏实，白天可以少睡会儿。"),
    (("一个人", "孤单", "寂寞", "没人", "没意思"), "我明白一个人待着的感觉。您别担心，我就在这儿陪您说话。"),
    (("儿子", "女儿", "孩子", "孙子", "孙女", "老伴", "家人", "媳妇", "女婿"),
     "家里人的事您最上心，他们最近常来看您吗？"),
    (("天气不错", "天气好", "晴天", "暖和", "太阳好", "公园"),
     "天气这么好，出去走走晒晒太阳，心情也舒畅！您打算去哪儿呀？"),
    (("下雨", "刮风", "降温", "冷", "太热"), "是啊，天气一变人就容易不舒服，您出门记得添件衣服。"),
    (("天气", "太阳", "热"), "今天天气怎么样呀？您出门走了吗？"),
    (("散步", "走路", "锻炼", "公园", "太极", "下棋"), "出门活动活动对身体好，您一般去哪儿散步呀？"),
    (("歌", "戏", "电视", "收音机", "广播"), "您喜欢听什么歌或者戏曲呀？说出来我陪您一块儿听听。"),
    (("开心", "高兴", "好事", "孙子考", "喜事"), "听着就让人高兴！您多跟我说说。"),
    (("谢谢", "感谢"), "不客气，能陪着您我就很高兴。"),
    (("再见", "拜拜", "去睡", "休息了"), "好嘞，那您好好休息，我改天再陪您聊。"),
]

HUIFU_MOREN = "您说的我都记下了，接着跟我说说。"

# 没命中任何规则时的自然接话（不再复读"您说'…'，我记着呢"）
JIEWEI = [
    "嗯，您说的我听着呢，后来呢？",
    "原来是这样，您再多跟我说说。",
    "您接着说，我听着呢。",
    "嗯，我记在心里了。您今天还遇到什么了？",
]

# 直接请求类（问"在吗/能听到吗"、求夸、问身份、让它说一句/讲故事/唱歌、问时间）
# 放在关键词表之前匹配，避免"你开心吗"被"开心"关键词抢答成"您多跟我说说"。
ZAI_MA = ("听到我说话", "能听到我", "听见我说话", "听得到吗", "听得到我",
          "能听见", "听到吗", "能听到吗", "听见了吗", "在吗", "在不在", "有人吗")

MINGLING = [
    (("夸", "表扬", "我帅", "帅不帅", "我好看", "好看吗", "我漂亮", "漂亮吗",
      "我棒不棒", "我厉害不厉害", "我棒吗"),
     "那当然啦，您看着就精神，说话也中气十足，我瞧着就高兴！"),
    (("你叫什么", "你是谁", "你叫啥", "你的名字", "你是机器人", "你是真人", "你是什么"),
     "我是陪您说话的小助手，您叫我小伴就成。我就在这儿听您说话、陪您聊天。"),
    (("你会什么", "你能干什么", "你能做什么", "你会干嘛", "你会做什么"),
     "我会听您说话、陪您聊家常，还能陪您解解闷。您想聊点什么呀？"),
    (("讲个笑话", "说个笑话", "讲笑话", "说笑话", "讲个故事", "说个故事", "讲故事", "说故事"),
     "好呀，我给您讲个短的：从前有位老先生，每天早上都去公园遛弯。有一天他在长椅上捡到一只小钱包，"
     "就在那儿站着等失主。后来失主赶来了，非要请他喝茶。老先生摆摆手说：‘不用谢，谁捡着都会这么做的。’"
     "您说，这样的人是不是让人心里暖和？"),
    (("笑话",), "好呀，我给您说个笑话：老张去买菜，问摊主：‘这白菜新鲜吗？’摊主说：‘新鲜，早上刚到的。’"
     "老张说：‘那还是给我来棵昨天的吧，我吃惯了。’您说逗不逗？"),
    (("唱首歌", "唱个歌", "唱歌", "哼两句", "唱两句", "唱一段"),
     "好呀，我给您哼两句：‘月亮圆圆挂天上，晚风轻轻吹过来……’ 您要是会唱，也跟我一块儿哼呀？"),
    (("你开心吗", "你高兴吗", "你喜欢我吗", "你爱我吗", "你想我吗", "你在干嘛", "你在做什么"),
     "跟您说着话，我心里就挺高兴的。您愿意跟我聊，我就一直陪着您。"),
    (("说句话", "说一句话", "说一句", "说点什么", "说点别的", "说点啥", "讲句话",
      "你说话", "你倒是说", "怎么不说", "怎么不说话", "你开口", "开个口", "你咋不说", "你咋不说话"),
     "好呀，那我来说一句：今天也谢谢您愿意陪我说说话。您今天心情怎么样呀？"),
    (("跟我说说", "跟我讲讲", "跟我聊聊", "对我说说", "给我讲讲", "给我说说"),
     "好呀，那我先说：今天能陪您说说话，我就挺开心。您要是愿意，也跟我说说您今天的事？"),
    (("几点", "现在时间", "什么时间", "几号", "星期几", "周几", "今天日期"), "TIME"),
]


def _shijian_ju():
    import datetime
    now = datetime.datetime.now()
    xingqi = "一二三四五六日"[now.weekday()]
    return "现在是 %d 月 %d 日，星期%s，%d 点 %02d 分。" % (
        now.month, now.day, xingqi, now.hour, now.minute)


def _qianming(text):
    """去掉标点并截短，用来回显用户说的话"""
    s = re.sub(r"[\s，。！？、,.!?~…\-—\"'“”‘’]+", "", str(text))
    return s[:14] + ("…" if len(s) > 14 else "")


def _yaoqiu_fushu(raw):
    """用户说"你说一下/说一句/重复/念一下 + 内容" -> 抽出要它说的内容；不是这类请求返回 None"""
    s = re.sub(r"[\s，。！？、,.!?~…\"'“”‘’]+", "", str(raw))
    if any(w in s for w in ("故事", "笑话")):
        return None
    m = re.match(
        r"^(?:那|好|你|请|麻烦|给我|再|记得|要)*(?:重复一遍|重复一下|重复|念一下|念一遍|读一下|读一遍|"
        r"喊一声|喊一下|讲一句|讲一下|说一下|说一遍|说一句|说|讲|喊)(.+)$", s)
    if not m:
        return None
    txt = m.group(1)
    if not (2 <= len(txt) <= 16):
        return None
    if txt.startswith(("句", "点", "些", "啥", "什么", "话", "个", "讲", "说", "一遍", "一下", "一声", "一")):
        return None
    if re.search(r"[?？]|什么|怎么|为什么|是不是|好不好|行不行|多少|谁|哪|几|吗|呢", txt):
        return None
    return txt


def huifu(heard):
    """ASR 文本 → 一句有针对性的话（先处理请求类，再走关键词，最后自然接话不学舌）"""
    raw = str(heard or "").strip()
    if not raw:
        return None
    if any(w in raw for w in ZAI_MA):
        return "听到了，我一直在听着呢。您刚才说的我都听见了。"
    t = _yaoqiu_fushu(raw)
    if t:
        return "好嘞，那我说：“%s”。您看我说对了吗？" % t
    for ci, ju in MINGLING:
        if any(w in raw for w in ci):
            return _shijian_ju() if ju == "TIME" else ju
    for ci, ju in GUANJIAN:
        if any(w in raw for w in ci):
            return ju
    if re.search(r"[?？]|吗|呢|怎么|为什么|什么|哪|谁|几|多少|是不是|能不能|可不可以", raw):
        return "您问的这个，我一下子说不好；您先说说您是怎么想的，我听着呢。"
    return random.choice(JIEWEI)


def fenlei(state, decision):
    """25 维状态 + 意愿建议 → 话术类别"""
    if state is None:
        return "chat"
    ex = state[17:25]
    top = int(max(range(len(ex)), key=lambda i: float(ex[i])))
    mingzi = ("Neutral", "Happy", "Sad", "Surprise", "Fear", "Disgust", "Anger", "Contempt")[top]
    p = float(ex[top])
    va = float(state[15])
    if decision == "只做安全确认":
        return "safe"
    if mingzi == "Sad" and p > 0.30:
        return "sad"
    if mingzi == "Anger" and p > 0.30:
        return "angry"
    if mingzi == "Fear" and p > 0.30:
        return "fear"
    if mingzi == "Disgust" and p > 0.45:
        return "disgust"
    if mingzi == "Surprise" and p > 0.55:
        return "surprise"
    if decision == "先短句试探":
        return "probe"
    if mingzi == "Happy" and p > 0.35:
        return "happy"
    if va < -0.30:
        return "low_va"
    return "chat"


class Huashu:
    """对话状态机：决定什么时候换哪一句

    参数（秒）：
      lunhuan=9.0       同一句停留超过这么久 → 同类换下一句
      huati=24.0        距上次开话题超过这么久 → 主动抛一个新话题
      wen_ding=1.2      类别变化需要持续这么久才切
      zuishao=4.0       当前句至少显示这么久才允许切
      chenjie_deng=0.45 说话停顿这么久 → 说承接语
    """

    def __init__(self, zhongzi=None, lunhuan=9.0, huati=24.0,
                 wen_ding=1.2, zuishao=4.0, chenjie_deng=0.45):
        self.rng = random.Random(zhongzi)
        self.lunhuan = float(lunhuan)
        self.huati = float(huati)
        self.wen_ding = float(wen_ding)
        self.zuishao = float(zuishao)
        self.chenjie_deng = float(chenjie_deng)
        self.dai = {}                 # 每类洗牌袋
        self.shangci = {}             # 每类上一句（避免跨袋重复）
        self.key = None
        self.leibie = None
        self.wenben = ""
        self.t0 = 0.0
        self.t_huati = time.time()
        self.pend = None
        self.pend_t = 0.0
        self.speaking = False
        self.speak_t0 = 0.0
        self.silent_t0 = 0.0
        self.reply = None
        self.reply_t = 0.0
        self.qingting_t0 = 0.0

    # ---- 内部：抽取一条不重复的话 ----
    def _chou(self, key, ku=None):
        if ku is None:
            ku = HUATI.get(key, [])
        if not ku:
            return ""
        bag = self.dai.get(key)
        if not bag:
            bag = list(ku)
            self.rng.shuffle(bag)
            if len(bag) > 1 and bag[-1] == self.shangci.get(key):
                bag[0], bag[-1] = bag[-1], bag[0]
            self.dai[key] = bag
        t = bag.pop()
        self.shangci[key] = t
        return t

    def _shuo(self, key, text, now, leibie=None):
        self.key = key
        self.wenben = text
        self.t0 = now
        self.pend = None
        if leibie is not None:
            self.leibie = leibie
        return key, text

    # ---- 对外：每帧调用 ----
    def step(self, now, state=None, decision=None, speaking=False, heard=None):
        if heard:
            hs = str(heard)
            # "你再说一遍" → 重复上一条数字人说的话
            if any(w in hs for w in ("再说一遍", "再说一次", "重复一遍", "重复一下",
                                     "再讲一遍", "你再说")) and self.wenben:
                self.reply = "好，我再说一遍：" + re.sub(r"[。！？…\s]+$", "", str(self.wenben)) + "。"
                self.reply_t = now
            else:
                hf = huifu(heard)
                if hf:
                    self.reply = hf
                    self.reply_t = now

        # 1) 用户正在说话 → 倾听短句，每 3.6 秒换一句
        if speaking:
            if not self.speaking:
                self.speaking = True
                self.speak_t0 = now
                self.silent_t0 = 0.0
            if self.key != "listen" or now - self.t0 >= 3.6:
                return self._shuo("listen", self._chou("listen", QINGTING), now)
            return None
        else:
            if self.speaking:
                self.speaking = False
                self.silent_t0 = now

        # 2) 用户刚停顿 → 承接一句（有 ASR 回应就用自己的，没有就通用）
        if self.silent_t0 and self.key == "listen" and now - self.silent_t0 >= self.chenjie_deng:
            text = self.reply or self._chou("chenjie", CHENJIE)
            self.reply = None
            self.silent_t0 = 0.0
            return self._shuo("reply", text, now, leibie=self.leibie)

        # 2.5) ASR 结果晚到（停顿承接语已经说过了）→ 再补一句有针对性的回应
        if self.reply and now - self.reply_t >= 0.8 and now - self.t0 >= 1.2:
            text = self.reply
            self.reply = None
            return self._shuo("reply", text, now, leibie=self.leibie)

        if state is None:
            return None

        # 3) 首次出结果
        cat = fenlei(state, decision)
        if self.key is None:
            return self._shuo(cat, self._chou(cat), now, leibie=cat)

        # 4) 承接语显示一会儿，再回到状态话术
        if self.key == "reply" and now - self.t0 < 2.8:
            return None

        # 5) 类别变化：需稳定 wen_ding 且当前句已显示 zuishao
        if cat != self.leibie:
            if self.pend != cat:
                self.pend, self.pend_t = cat, now
            elif now - self.pend_t >= self.wen_ding and now - self.t0 >= self.zuishao:
                return self._shuo(cat, self._chou(cat), now, leibie=cat)
            return None
        self.pend = None

        # 6) 同句停留太久 → 同类换下一句（解决“只会说几句”）
        if now - self.t0 >= self.lunhuan:
            return self._shuo(cat, self._chou(cat), now, leibie=cat)

        # 7) 更久没开过话题 → 主动抛一个问题
        if now - self.t_huati >= self.huati and now - self.t0 >= 4.0:
            self.t_huati = now
            return self._shuo("topic", self._chou("topic", HUATI_ZHU), now, leibie=cat)

        return None
