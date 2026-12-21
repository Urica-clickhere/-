# A22 任务四 · Mock 队友服务 + 数字人接收端

## 一、先回答你的问题：这样能不能暂时解决问题？

**能，而且这是标准做法**（契约先行 + Mock 驱动开发）。

核心思路是把"队友的输出"和"你的接收"彻底拆成两个独立部分：

```
[模拟队友服务 mock_teammate.py]          [你的数字人接收端 receiver/]
  POST /dialogue  → 文本+字段    ──┐
  WS  /ws/voice   → reply 事件   ──┼──▶  receiver.js 接收 → 判断门禁 → 调 /speak
  POST /speak     → audio/wav    ──┘         → 交给 M1 播放 + 驱动口型 + 切表情
```

- 队友服务**不用等**：mock 按 GitHub 真实代码还原了全部字段和事件，你自己就能跑通整条链路。
- 你的 M1 主体**不用改**：Live2D 加载、口型、表情全都保留，只加了一层 `receiver.js`。
- 之后开会对接**成本极低**：确认真实接口后，只改 `config.js` 两个地址，接收端代码一行不用动。

**局限（要心里有数）**：mock 用的是预生成音频和固定文本，不是真的 ASR/大模型。它验证的是"接口和联动流程对不对"，不是"队友模型效果好不好"。真实效果要等联调。

---

## 二、目录结构

```
a22-mock-lab/
├── mock_teammate.py        # ① 模拟队友服务（端口 8765）
├── audio/                  # 6 个场景的 WAV（16kHz 单声道 PCM16，与队友 TTS 格式一致）
│   ├── listen.wav  family.wav  joy.wav
│   └── wait.wav    privacy.wav fallback.wav
├── receiver/               # ② 你的数字人接收端（基于 M1）
│   ├── index.html          # 页面：WS 推流 / 文字对话 / M1 原功能 / 表情
│   ├── style.css           # M1 样式 + 联调区样式
│   ├── config.js           # ★ 切换真实服务只改这里
│   ├── receiver.js         # ★ 接收接口层（唯一随接口变化而改的文件）
│   └── app.js              # M1 最后一版主体（只加了 playVoice 传参 + 回调注入）
└── README.md
```

---

## 三、运行步骤

### Windows（你的本机）

用文件管理器进入 `a22-mock-lab` 文件夹，按 `Ctrl+L` 输入 `powershell` 回车，在打开的窗口里逐行执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "fastapi" "uvicorn[standard]"
.\.venv\Scripts\python.exe mock_teammate.py
```

浏览器打开 <http://127.0.0.1:8765/>。

> 模型位置：把 `a22-mock-lab` 放到 `izumi` 文件夹里（与 `runtime` 同级），即 `E:\a22-assets\izumi\a22-mock-lab\`。因为 app.js 里模型路径是 `../runtime/...`，这样正好指向 `E:\a22-assets\izumi\runtime\izumi_illust.model3.json`。模型不用挪，代码不用改。

### 怎么用页面

1. **模拟队友推送事件（WS 主链路）**：先点一个场景按钮（如"开心"），再点"推 endpoint→reply"或"推 pending→endpoint→reply"。你会看到 reply 文本出现、字段元数据更新、表情切换、（可朗读时）播放对应音频并驱动口型。
2. **模拟文字对话**：输入一句话、选场景、点"发送并朗读"，走 `POST /dialogue` → `POST /speak`。
3. **验证门禁**：点"隐私"或"等待"场景推流，应显示文本但**不朗读**（meta 显示"不朗读"）。
4. **M1 原功能**：示例语音下拉、表情按钮都还在，可单独测。

---

## 四、mock 与真实契约的对应关系（已逐项验证）

| 接口 | 真实队友代码依据 | mock 实现 | 验证结果 |
| --- | --- | --- | --- |
| `POST /dialogue` | `api.py:182-188` | 返回 `reply/intent/risk/source`，隐私带 `private_ref` | ✅ 字段一致 |
| `POST /speak` | `api.py:195-204` | 白名单校验，返回 `audio/wav` | ✅ 白名单内 200、外 422 |
| `WS /ws/voice` | `api.py:218-294` | `pending/endpoint/reply` 事件，reply 带全部字段 | ✅ 事件名/字段一致 |
| `GET /health` | `api.py:166-180` | 返回状态字段 | ✅ |
| 朗读门禁 | 前端 `index.html:329-338` | `intent=privacy`/`risk` 非空/`wait` 不朗读 | ✅ 三场景验证通过 |
| WAV 格式 | `tts.py:83-90` 单声道 16bit | 预生成音频 s16/16000/1 | ✅ 格式一致 |

**关键契约点**（写对接代码时最容易错）：
- WS 事件字段是 `event`，不是 `type`；reply 事件里文本字段名是 `reply`。
- `risk` 是**数组**（`[]` 表示无风险），不是字符串。
- `source` ∈ `rule` / `fallback` / `ollama`。
- `/speak` 只认"本服务最近生成且未命中风险"的 reply 原文，传任意文本会 `422`。

---

## 五、切换回真实队友服务（会议确认后）

只改 `receiver/config.js` 两行：

```js
API_BASE: "http://127.0.0.1:8765",        // 队友服务地址
WS_URL:   "ws://127.0.0.1:8765/ws/voice", // 队友 WS 地址
```

然后**不要启动 mock 服务**，直接用浏览器打开队友服务的页面或把 receiver 放到队友服务能托管的位置。接收端 `receiver.js` 和 `app.js` 不用改。

> 注意：真实服务用 WinRT 在本机合成语音（Windows 才有），所以 `/speak` 必须在你的 Windows 本机跑，不能在 Linux 服务器上跑。

---

## 六、开会要跟队友确认的（代码里看不到的）

1. **端口冲突**：真实队友服务默认也是 `:8765`。联调时要么停 mock、要么给 mock 换端口（`python mock_teammate.py 8766`）。
2. **音频来源**：真实 `/speak` 依赖 Windows 中文语音，确认你本机装了中文声音；否则 `tts_ready=false`，只能看文字。
3. **数字人端形态**：是复用队友 `static/index.html` 那套前端（把 SVG 太阳换成 Live2D），还是独立页面另连 WS？架构上要定，这决定接收层是嵌进队友页面还是独立跑。
4. **成员1情绪接口**：目前 `intent/risk` 不是情绪标签，表情只能靠关键词。确认成员1什么时候提供真实特征接口。
5. **成员5采集端**：`:8770` 已实现，语音帧中继到成员2。确认数字人是否要接它的 `quality`/`capture_resumed` 事件。

---

## 七、验收自查清单

- [ ] 页面能打开，WS 显示"已连接队友服务（模拟）"
- [ ] 推 joy 场景：reply 文本出现、meta 显示 `intent=joy`、可朗读、表情变微笑、音频播放
- [ ] 推 privacy 场景：显示文本但 meta 显示"不朗读"
- [ ] 推 wait 场景：显示"好，您慢慢想"但不朗读
- [ ] 文字链路：`POST /dialogue` 拿到 reply，`POST /speak` 拿到 WAV 播放
- [ ] M1 原功能：示例语音、手动表情按钮正常
- [ ] 改 config.js 地址后能连真实服务（联调时做）
