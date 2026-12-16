"""不启动实际模型，不需要外网或账号。所有语句和编号均为测试构造。"""
import json
import unittest
from unittest.mock import patch

from voice_security.conversation import Conversation
from voice_security.dialogue import PrivateTurns, respond


CHAT = "voice_security.conversation._ollama"
CONNECTION = "voice_security.conversation.http.client.HTTPConnection"


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.vault = PrivateTurns()
        self.chat = Conversation(self.vault, model="demo:local")

    def test_intent_order(self):
        for text, expected in (
            ("我今天不高兴", "listen"), ("我不是很开心", "listen"),
            ("我今天不太開心", "listen"), ("我不想家", "listen"),
            ("等一下，我想女儿了", "wait"), ("我想儿子了，等我想想", "wait"),
            ("我今天很高兴", "joy"), ("我想女儿了", "family"),
            ("等一等，帮我转账", "privacy"),
        ):
            with self.subTest(text=text):
                self.assertEqual(respond(text, self.vault)["intent"], expected)

    @patch(CHAT)
    def test_private_never_sent_or_remembered(self, generate):
        generate.return_value = "您想先聊点什么？"
        for text, label in (
            ("我是１９５６年出生的", "year"),
            ("我是一九五六年出生的", "year"),
            ("有人问我要验 证 码", "credential"),
            ("手機號", "identity"), ("我住在测试路", "identity"),
            ("demo@example.invalid", "identity"), ("帮我转账", "payment"),
            ("一，二，三，四，五，六", "number"), ("壹貳參肆", "number"),
            ("一九五六年，验证码是六五四三", "credential"),
        ):
            result = self.chat.reply(text)
            self.assertEqual(result["source"], "rule")
            self.assertIn(label, result["risk"])
            self.assertNotIn(text, result["reply"])
            token = self.vault.entries[result["private_ref"]][1]
            self.assertEqual(self.vault.cipher.decrypt(token).decode(), text)
            if label == "year":
                self.assertEqual(result["intent"], "listen")
                self.assertNotIn("密码", result["reply"])
                self.assertNotIn("转账", result["reply"])
        self.assertEqual(self.chat.reply("等一下，我想女儿了")["intent"], "wait")
        generate.assert_not_called()
        self.chat.reply("我想聊聊天")
        # 上面所有受保护内容和暂停指令均没有进入下一轮消息。
        messages = generate.call_args.args[1]
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[1]["content"], "我想聊聊天")

    @patch(CHAT)
    def test_memory_is_local_bounded_and_clearable(self, generate):
        generate.return_value = "我在听。"
        for n in range(14):
            self.assertEqual(self.chat.reply(f"我们聊第{n}件事")["source"], "ollama")
        summary = self.chat.reply("帮我总结一下刚才聊的事")
        self.assertEqual(summary["source"], "ollama")
        messages = generate.call_args.args[1]
        self.assertEqual(len(messages), 2 + 12 * 2)
        self.assertEqual(messages[1]["content"], "我们聊第2件事")
        self.assertEqual(messages[-3]["content"], "我们聊第13件事")
        self.assertEqual(messages[-2], {"role": "assistant", "content": "我在听。"})
        other = Conversation(self.vault, model="demo:local")
        other.reply("另一段对话")
        self.assertEqual(len(generate.call_args.args[1]), 2)
        self.chat.clear()
        self.chat.reply("重新开始")
        self.assertEqual(len(generate.call_args.args[1]), 2)

    @patch(CHAT)
    def test_clear_during_inference(self, generate):
        def clearing(*args):
            self.chat.clear()
            return "上一段对话的内容。"
        generate.side_effect = clearing
        self.assertNotIn("上一段", self.chat.reply("第一句话")["reply"])
        generate.side_effect = None
        generate.return_value = "好的。"
        self.chat.reply("第二句话")
        self.assertEqual(len(generate.call_args.args[1]), 2)

    @patch(CHAT)
    def test_failed_or_unsuitable_output(self, generate):
        for bad in ("", None, "不宜播报" * 200, "验证码是１２３４５６",
                    "我已经通知了家人。", "\ud800", TimeoutError(), OSError()):
            generate.side_effect = [bad]
            result = self.chat.reply("今天我很高兴")
            self.assertEqual(result["source"], "fallback")
            self.assertEqual(result["intent"], "joy")
            self.assertEqual(result["reply"], respond("今天我很高兴", self.vault)["reply"])
        generate.side_effect = ["继续聊聊吧。"]
        self.chat.reply("你还在吗")
        self.assertNotIn("１２３４５６", str(generate.call_args.args[1]))

    @patch(CHAT)
    def test_offline_default(self, generate):
        self.assertEqual(Conversation(self.vault).reply("我想女儿了")["source"], "rule")
        for name in ("demo:cloud", "https://example.invalid/model"):
            self.assertEqual(Conversation(self.vault, name).reply("您好")["source"], "fallback")
        generate.assert_not_called()

    @patch(CONNECTION)
    def test_local_http_contract(self, connect):
        conn = connect.return_value
        response = conn.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps({
            "done": True, "message": {"role": "assistant", "content": "很想她吧。"},
        }).encode()
        self.assertEqual(self.chat.reply("我想女儿了")["reply"], "很想她吧。")
        self.assertEqual(connect.call_args.args, ("127.0.0.1", 11434))
        self.assertLess(connect.call_args.kwargs["timeout"], 60)
        self.assertEqual(conn.request.call_args.args, ("POST", "/api/chat"))
        payload = json.loads(conn.request.call_args.kwargs["body"])
        self.assertEqual(payload["model"], "demo:local")
        self.assertFalse(payload["stream"])
        self.assertGreaterEqual(payload["options"]["num_ctx"], 8192)
        self.assertEqual(payload["messages"][-1]["content"], "我想女儿了")
        conn.close.assert_called_once()
        response.read.return_value = b"not json"
        self.assertEqual(self.chat.reply("聊聊天")["source"], "fallback")
        response.status = 302
        self.assertEqual(self.chat.reply("聊聊天")["source"], "fallback")
        self.assertEqual(conn.request.call_count, 3)


if __name__ == "__main__":
    unittest.main()
