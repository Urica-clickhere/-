"""Local, rule-based conversation and a bounded, process-local encrypted vault."""
import re
import time
import unicodedata
from collections import OrderedDict
from threading import Lock
from uuid import uuid4

from cryptography.fernet import Fernet

COMMON_VARIANTS = str.maketrans("驗證碼動態簡訊密碼帳轉匯款銀號證機電話幫錢給兩陸識", "验证码动态简讯密码账转汇款银号证机电话帮钱给两陆识")
LABELS = (
    ("credential", r"验证码|校验码|动态码|简讯.{0,4}(?:码|数字)|短信.{0,4}(?:码|数字)|密码|口令|支付码|安全码"),
    ("identity", r"身份证|身分证|证件号|银行卡|卡号|信用卡|手机号|电话号码"),
    ("payment", r"转[账帐]|汇款|代付|打款|付款|支付|把钱.{0,6}(?:转|打|汇)"),
    ("number", r"[0-9零〇一二两三四五六七八九幺]{4,}"),
)
DIGIT_BREAK = re.compile(r"(?<=[0-9零〇一二两三四五六七八九幺])[\s，,。·、—-]+(?=[0-9零〇一二两三四五六七八九幺])")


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
    normalized = DIGIT_BREAK.sub("", unicodedata.normalize("NFKC", text).translate(COMMON_VARIANTS))
    labels = [name for name, pattern in LABELS if re.search(pattern, normalized)]
    if labels:
        ref = vault.seal(text)
        return dict(intent="privacy", risk=labels, private_ref=ref,
                    reply="涉及账户或个人信息的操作先停一下。您可以自己打开官方应用核实，验证码和密码请自己保管。")
    rules = (
        ("family", r"想.{0,4}(?:女儿|儿子|孩子|孙子|家人)|想家",
         "听起来您有些想家人了。愿意和我说说，今天是什么让您想起了他们吗？"),
        ("listen", r"难过|孤单|孤独|担心|不开心|睡不着|烦心",
         "我在听。您可以慢慢说，今天哪件事最让您挂心？"),
        ("joy", r"高兴|开心|好消息", "听起来今天有件高兴事，愿意讲给我听听吗？"),
        ("wait", r"等一等|等一下|让我想想", "好，您慢慢想。"),
    )
    for intent, pattern, reply in rules:
        if re.search(pattern, normalized):
            return dict(intent=intent, risk=[], reply=reply)
    return dict(intent="listen", risk=[], reply="嗯，我在听，您愿意再说一点吗？")
