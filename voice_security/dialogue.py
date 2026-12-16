"""本地隐私分流、临时密文和离线对话。风险标签和对话意图独立判断。"""
import re
import time
import unicodedata
from collections import OrderedDict
from threading import Lock
from uuid import uuid4

from cryptography.fernet import Fernet

COMMON_VARIANTS = str.maketrans(
    "驗證碼動態簡訊帳轉匯銀號機電話幫錢給兩陸識兒孫開興樂讓會說擔難過點聽貳參",
    "验证码动态简讯账转汇银号机电话帮钱给两陆识儿孙开兴乐让会说担难过点听贰叁",
)
NUMBER_WORDS = str.maketrans(
    "零〇一二两三四五六七八九幺壹贰叁肆伍陆柒捌玖",
    "0012234567891123456789",
)
LABELS = (
    ("credential", r"验证码|校验码|动态码|(?:简讯|短信).{0,4}(?:码|数字)|密码|口令|支付码|安全码"),
    ("identity", r"身[份分]证|证件号|银行卡|卡号|信用卡|手机号|电话号码|银行账号|"
                 r"家庭住址|我(?:家)?(?:住在|的住址)|我的邮箱"),
    ("payment", r"转[账帐]|汇款|代付|打款|付款|支付|把钱.{0,6}(?:转|打|汇)|"
                r"(?:转|汇|打)(?:给.{1,5}?)?(?:点|一点|些|一些|一笔|几个)?钱|"
                r"(?:转|汇|打)(?:给.{1,5}?)?[几零一二两三四五六七八九十百千万\d]{1,10}(?:块|元)"),
)
BREAKS = re.compile(r"[\s，,。·、—\-_.:：/；;！!？?（）()\u200b-\u200d\ufeff]+")
EMAIL = re.compile(r"@[\w-]+(?:\.[\w-]+)+")
YEAR = re.compile(r"(?<!\d)(?:18|19|20)\d{2}年")
NUMBER = re.compile(r"\d{4,}")
WAIT = re.compile(r"等一等|等一下|等一会|稍等|等等|等我想想|让我想想|先别[说问]|我还没说完|别打断")
RESUME = re.compile(r"我想好了|现在可以说了|我说完了|您可以说了|你可以说了|我接着说")
DISTRESS = re.compile(r"难过|孤单|孤独|担心|睡不着|烦心|委屈|伤心|失落|沮丧|难受|"
                      r"(?:不|没|并非|谈不上).{0,5}(?:开心|高兴|快乐|好消息)")
FAMILY = re.compile(r"(?<![不没别])想(?:念)?(?:我|我的|家里的|起了|起)?"
                    r"(?:女儿|儿子|孩子|孙子|孙女|家人|老伴|家)")
JOY = re.compile(r"高兴|开心|好消息|快乐")


def normalize(text):
    return unicodedata.normalize("NFKC", text).translate(COMMON_VARIANTS)


def waiting(text):
    """同一句中明确恢复说话后，只考虑此后的等待请求。"""
    compact = BREAKS.sub("", normalize(text))
    return bool(WAIT.search(RESUME.split(compact)[-1]))


def risks(text):
    """只返回类别。年份也要保护，但不能仅凭年份推断有转账行为。"""
    normalized = normalize(text)
    compact = BREAKS.sub("", normalized)
    hits = [name for name, pattern in LABELS if re.search(pattern, compact)]
    if "identity" not in hits and EMAIL.search(normalized):
        hits.append("identity")
    numbers = compact.translate(NUMBER_WORDS)
    if NUMBER.search(YEAR.sub(" ", numbers)):
        hits.append("number")
    if YEAR.search(numbers):
        hits.append("year")
    return hits


class PrivateTurns:
    def __init__(self, ttl=300, limit=256):
        self.cipher = Fernet(Fernet.generate_key())
        self.entries = OrderedDict()
        self.ttl = ttl
        self.limit = limit
        self.lock = Lock()

    def _expire(self, now):
        while self.entries and next(iter(self.entries.values()))[0] <= now:
            self.entries.popitem(last=False)

    def expire(self):
        with self.lock:
            self._expire(time.monotonic())

    def seal(self, text):
        token = self.cipher.encrypt(text.encode())
        with self.lock:
            now = time.monotonic()
            self._expire(now)
            if len(self.entries) >= self.limit:
                self.entries.popitem(last=False)
            ref = uuid4().hex
            self.entries[ref] = (now + self.ttl, token)
        return ref


def respond(text, vault):
    """只要命中风险规则就密封整句，调用方用 risk 决定能否进入大模型。"""
    labels = risks(text)
    normalized = BREAKS.sub("", normalize(text))
    if labels:
        ref = vault.seal(text)
        intent = "privacy"
        if "payment" in labels or "credential" in labels:
            reply = "先别急着操作。请您自己打开官方应用核实，验证码和密码不要告诉别人。"
        elif "identity" in labels:
            reply = "咱们聊事情就好，具体的个人信息可以先不说。"
        elif "number" in labels:
            reply = "这串数字我就不复述了。您可以只说说想办的事。"
        elif waiting(text):
            intent, reply = "wait", "好，您慢慢想。"
        else:
            intent, reply = "listen", "您想聊聊那时候的事吗？"
        return dict(intent=intent, risk=labels, private_ref=ref, reply=reply)
    if waiting(text):
        return dict(intent="wait", risk=[], reply="好，您慢慢想。")
    rules = (
        ("listen", DISTRESS,
         "我在听。您可以慢慢说，今天哪件事最让您挂心？"),
        ("family", FAMILY,
         "听起来您有些想家人了。愿意和我说说，今天是什么让您想起了他们吗？"),
        ("joy", JOY, "听起来今天有件高兴事，愿意讲给我听听吗？"),
    )
    for intent, pattern, reply in rules:
        if pattern.search(normalized):
            return dict(intent=intent, risk=[], reply=reply)
    return dict(intent="listen", risk=[], reply="嗯，我在听，您愿意再说一点吗？")
