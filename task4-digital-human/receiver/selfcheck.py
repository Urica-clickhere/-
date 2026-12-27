# -*- coding: utf-8 -*-
"""任务四 v1.1 静态契约自检（Python 版，零依赖）
运行：python task4-digital-human/receiver/selfcheck.py

检查 intent 闭集、无 normal、Promise 与 422 resolve、turn_id 透传、drive 消费与 proactive 契约。
行为级 5 项（表情/包络/回退/门禁/主动陪护）请在 8766 页面点按钮验证。
"""
import re
import sys
from pathlib import Path

DIR = Path(__file__).resolve().parent
errors = []


def check(cond, msg):
    if not cond:
        errors.append(msg)


def read(name):
    return (DIR / name).read_text(encoding="utf-8")


cfg_src = read("config.js")
check("window.A22_RECEIVER_CONFIG" in cfg_src, "config.js 未挂载 window.A22_RECEIVER_CONFIG")

# 1. intent 闭集 = {family, joy, listen, wait, privacy}
block = re.search(r"INTENT_EXPRESSION\s*:\s*\{(.*?)\}", cfg_src, re.S)
check(block is not None, "config.js 未找到 INTENT_EXPRESSION")
if block:
    keys = sorted(set(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*:", block.group(1))))
    want = ["family", "joy", "listen", "privacy", "wait"]
    check(keys == want, "INTENT_EXPRESSION 闭集不符: %s" % ",".join(keys))
    check("normal" not in keys, "INTENT_EXPRESSION 不得含 normal")
    for expr in re.findall(r'"([^"]+\.exp3\.json)"', block.group(1)):
        check(
            expr in {
                "Normal.exp3.json",
                "Smile.exp3.json",
                "Sad.exp3.json",
                "Surprised.exp3.json",
                "Blushing.exp3.json",
            },
            "未知表情文件: " + expr,
        )

# 2. receiver.js 契约断言
rx = read("receiver.js")
check(not re.search(r'intent\s*===?\s*["\']normal["\']', rx), "receiver.js 不得出现 intent=normal")
check(
    re.search(r"catch \(error\) \{\s*(?:\r?\n)?\s*//[^\n]*422", rx) is not None,
    "取音失败必须 resolve，不得 rethrow 阻塞 resume（catch 处需保留 422 注释标记）",
)
check("data.turn_id" in rx, "receiver.js 须透传 turn_id")
check(re.search(r'case\s+"proactive"', rx) is not None, 'receiver.js 须处理 WS event=proactive（主动陪护）')
check("normalizeExpression" in rx and "mouth_open_envelope" in rx,
      "receiver.js 须校验 live2d_expression 并消费 mouth_open_envelope")

# 3. app.js 契约断言
app = read("app.js")
check(re.search(r"return\s+(?:new\s+)?Promise", app) is not None, "app.js playVoice 必须返回 Promise")
check("payload.turn_id" in app, "app.js 元数据区须显示 turn_id")
check("mouthOpenEnvelope" in app and "sampleEnvelope" in app,
      "app.js 须按播放进度插值 mouthOpenEnvelope 驱动口型")

# 4. 模拟页三个触发按钮（含主动陪护）
html = read("index.html")
for trig in ("trigger:pending", "trigger", "proactive"):
    check('data-trigger="%s"' % trig in html, "index.html 缺少触发按钮 " + trig)

# 5. mock_teammate.py 提供 proactive + drive
mock = (DIR.parent / "mock_teammate.py").read_text(encoding="utf-8")
check("build_proactive_payload" in mock, "mock_teammate.py 缺 build_proactive_payload")
check('cmd == "proactive"' in mock or "cmd == \"proactive\"" in mock, "mock_teammate.py 缺 proactive 命令分支")

# 6. 成员三 avatar.py 副本一致性（存在时才检查）
avatar = DIR.parent.parent / "member3" / "intervention_service" / "avatar.py"
synced = "未检查（成员三目录不在同级）"
if avatar.is_file():
    py = avatar.read_text(encoding="utf-8")
    lines = py.splitlines()
    for m in re.finditer(r'\{\s*expression:\s*"([^"]+)"\s*,\s*keywords:\s*\[(.*?)\]', cfg_src, re.S):
        expression, kws = m.group(1), re.findall(r'"([^"]+)"', m.group(2))
        row = next((l for l in lines if '"%s"' % expression in l and "(" in l), None)
        if not row:
            continue
        for kw in kws:
            check('"%s"' % kw in row, "avatar.py 副本缺少关键词 %s (%s)" % (kw, expression))
    synced = "通过"

if errors:
    print("FAIL:")
    for e in errors:
        print("  -", e)
    sys.exit(1)

print("OK: intent 闭集 5 项、无 normal、Promise 与 422 resolve、drive 消费与 proactive 契约通过；表情副本一致性=%s" % synced)

# 7. 本机环境检查（只提示，不影响退出码）：缺模型/渲染库时 /live 与 8766 会退成笑脸
runtime = DIR.parent / "runtime"
vendor = runtime / "vendor"
need_model = runtime / "izumi_illust.model3.json"
need_vendor = ["live2dcubismcore.min.js", "pixi.min.js", "cubism4.min.js"]
missing = []
if not need_model.is_file():
    missing.append("runtime/izumi_illust.model3.json")
for name in need_vendor:
    if not (vendor / name).is_file():
        missing.append("runtime/vendor/" + name)

print("本机环境：")
if missing:
    print("  [缺] " + "；".join(missing))
    print("       缺模型或缺渲染库时，/live 与 8766 页面会显示笑脸或加载失败，请按 README「形象和素材」放入 runtime/。")
else:
    print("  [ok] 泉模型与三个渲染库齐全（/live 与 8766 可正常显示泉）")

try:
    import importlib.util
    deps = [n for n in ("fastapi", "uvicorn") if importlib.util.find_spec(n) is None]
    if deps:
        print("  [缺] Python 依赖 " + "、".join(deps) + "（8766 模拟服务需要，pip install fastapi uvicorn）")
    else:
        print("  [ok] fastapi、uvicorn 已安装（8766 模拟服务可启动）")
except Exception:
    pass

print("提示：行为级回归（表情/包络/回退/门禁/主动陪护）请打开 8766 页面点三个按钮验证。")
