"""每个对话各有一份短期上下文，仅在本机调用 Ollama。"""

import http.client
import json
import re
from collections import deque
from threading import Lock

from .dialogue import respond, risks


SYSTEM = """你叫小禾，是与长辈谈心的 AI。用自然的简体中文口语，对方称“您”。回复会直接读出来，一般一两句就好。语气平等、温和，不要表演，不要每句都称赞。
听出话里的情绪和否定，关心当下感受。代词结合上文理解，记得对方说过的细节和后来更正的内容。不替对方判断家庭关系和心情，不杜撰经历。避免机械复述和“您是说”式开头。
说起开心的小事可回应一个细节，不必总是追问。有疑问时只问一个具体问题。对方想要建议，直接给一个简单做法。请你写一句话时直接说出那句话，要求总结时请概括事实。
不索取或复述敏感信息，不声称已执行操作，不代用户联系别人，不作诊断。只输出可朗读的回复，不写标题、列表、表情、括号提示或动作。"""
LOCAL_MODEL = re.compile(r"(?:[A-Za-z0-9][A-Za-z0-9_.-]*/)*[A-Za-z0-9][A-Za-z0-9_.-]*(?::[A-Za-z0-9_.-]+)?")
UNSUITABLE = re.compile(
    r"<(?:think|tool|/think)|https?://|我(?:已经?|帮您|替您).{0,8}(?:发送|拨通|联系了|通知了|购买|预约成功)",
    re.IGNORECASE,
)


def _short(text, limit):
    """长句只保留开头和结尾，保留末尾的提问和更正。"""
    if len(text) <= limit:
        return text
    return text[:limit // 2] + "…" + text[-(limit // 2 - 1):]


def _ollama(model, messages):
    """固定回环地址，不读取代理配置，不跟随重定向，也不向客户端返回服务错误正文。"""
    payload = {
        "model": model, "messages": messages, "stream": False,
        "options": {"num_ctx": 8192, "num_predict": 180, "temperature": 0.3, "seed": 22},
    }
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=45)
    try:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn.request("POST", "/api/chat", body=body,
                     headers={"Content-Type": "application/json", "Connection": "close"})
        response = conn.getresponse()
        if response.status != 200:
            return ""
        data = response.read(65537)
        if len(data) > 65536:
            return ""
        result = json.loads(data)
        if not isinstance(result, dict) or result.get("done") is not True:
            return ""
        msg = result.get("message")
        if not isinstance(msg, dict) or msg.get("role") != "assistant" or msg.get("tool_calls"):
            return ""
        return msg.get("content", "")
    finally:
        conn.close()


class Conversation:
    """单会话保留最近 12 轮普通对话。清空时，进行中的请求不能把旧内容写回。"""

    def __init__(self, vault, model=""):
        self.vault = vault
        self.model = (model or "").strip()
        self._history = deque(maxlen=12)
        self._state = Lock()
        self._turn = Lock()
        self._version = 0

    def clear(self):
        with self._state:
            self._history.clear()
            self._version += 1

    def reply(self, text):
        result = respond(text, self.vault)
        result["source"] = "rule"
        # 不能只检查 intent。年份等信息也应被保护，但无需播报账户提示。
        if result["risk"] or result["intent"] == "wait" or not self.model:
            return result
        result["source"] = "fallback"
        if not LOCAL_MODEL.fullmatch(self.model) or "cloud" in self.model.lower():
            return result
        with self._state:
            version = self._version
        if not self._turn.acquire(timeout=5):
            return result
        try:
            with self._state:
                if version != self._version:
                    return result
                messages = [{"role": "system", "content": SYSTEM}]
                for question, answer in self._history:
                    messages.append({"role": "user", "content": question})
                    messages.append({"role": "assistant", "content": answer})
            messages.append({"role": "user", "content": _short(text, 1200)})
            try:
                out = _ollama(self.model, messages)
                if isinstance(out, str) and 0 < len(out.strip()) <= 400:
                    out.encode("utf-8")  # 拒绝无法编码为 UTF-8 的返回内容。
                    out = " ".join(out.strip().split())
                    if not risks(out) and not UNSUITABLE.search(out):
                        result.update(reply=out, source="ollama")
            except (OSError, http.client.HTTPException, ValueError, RecursionError):
                # 不记录请求、响应或异常内容，避免将对话写入日志。
                pass
            with self._state:
                if version == self._version:
                    self._history.append((_short(text, 128), _short(result["reply"], 128)))
                else:
                    return {"intent": "wait", "risk": [], "reply": "好，我们重新聊。", "source": "rule"}
            return result
        finally:
            self._turn.release()
