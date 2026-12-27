# 小禾 · A22 情感陪护数字人

**模块 2 · 语音交互与安全 · v0.5.0**

用户可以用语音或文字和小禾聊天。小禾在长停顿时多等一会儿，能记住用户更正过的计划。遇到验证码、转账等敏感话题时，命中规则的内容会留在本机，由程序给出提醒。

![小禾在浏览器里朗读回复，用户可停止朗读或结束语音](docs/demo.png)

## 当前进度

实时语音默认使用本地 GRU 辅助判断停顿。窗口足够长时，若预测用户还会说话，系统会在原有等待时间上多等最多 300 毫秒。不会因模型分数低而提前抢答。权重随项目提供，运行只需 NumPy，不用另装 PyTorch 或调用云端模型。

打开小禾的状态面板可查看 GRU 是否启用。也可以查看 [本机状态](http://127.0.0.1:8765/health) 的 `turn_model`。模式 `gru` 表示正常，`fallback` 表示模型异常，系统已恢复基础判断。启动时加 `--no-gru` 可显式使用基础模式 `rules`。原有 `--rules` 仅停用生成式对话模型。

本版按对接协议 v1.1 把每轮最终对话送给成员一和成员三。普通轮包含文本，命中隐私规则的轮次隐藏原文和回复。升级后请按下方命令重新安装项目依赖。

此前的 GRU 版本通过模块二的 39 项测试，完成浏览器模拟麦克风联调。详见 [GRU 接入与联调记录](docs/turn-gru.md)。下表是 [v0.2 基础版的测试记录](测试记录.md)，不代表 GRU 的改进幅度。

| 验证项目 | 本机结果 | 接下来要确认的事 |
| --- | --- | --- |
| 普通模式切句稳定性 | 回放 4,372 条音轨，振幅减半后切句次数发生变化的音轨从 2,410 条降到 1,309 条，减少 45.7% | 原幅下检测启动却未自动切句的音轨增加 135 条。需要人工标注话轮结束时间，才能判断是否抢话或漏切。 |
| 普通话识别 | 3 种合成音各读 10 句话，30 条转写去掉标点后均与参考句一致 | 用带参考稿的真人语音测词错率和句错率。 |
| 多轮对话 | 同一会话演示 12 轮，第 11 轮触发隐私提醒，第 12 轮仍记得更正后的拍照时间 | 与采集端、状态感知、界面和数字人驱动联调，检查回声、打断和播报延迟。 |

## Windows 快速启动

推荐 Python 3.13 x64。在项目根目录打开 PowerShell，先用基础回复试跑文字界面。此步骤无需下载语音权重或安装 Ollama。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe run.py --rules
```

### 启用语音和本地模型

按 Ctrl+C 停止上面的服务。确认模型使用范围后，安装语音依赖并下载校验权重。模块二已带停顿判断权重。原始训练录音、Paraformer 和 Gemma 权重、FFmpeg 及语音运行库需另行准备。

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[asr,test]"
.\.venv\Scripts\python.exe tools\prepare_model.py --download
.\.venv\Scripts\python.exe run.py
```

- 默认使用 [Sherpa-ONNX Paraformer 中文模型](https://huggingface.co/csukuangfj/sherpa-onnx-paraformer-zh-2023-09-14/tree/main)。文件放在 `models/paraformer`。若手动下载 `model.int8.onnx` 和 `tokens.txt`，执行 `python tools/prepare_model.py` 对照实测文件的 SHA-256。推理时不下载权重。
- 若用已有的 faster-whisper 本地模型，安装 `.[whisper]`，将 `ASR_BACKEND` 设为 `whisper` 并用 `ASR_MODEL_DIR` 指向 CTranslate2 模型目录。此版本仅实测了默认的 Paraformer。
- 安装 FFmpeg 并加入当前终端的 PATH，或把 Windows 版 ffmpeg.exe 放入 bin。多轮对话需要 Ollama 在本机 11434 端口提供已安装的本地模型。Windows 后备朗读需有中文系统声音和 Windows PowerShell。
- [A22 赛题正文](https://www.fwwb.org.cn/topic/show/fb93c11c-a0c5-4973-b5a0-b6bd93c31389)和[官方补充材料](https://www.fwwb.org.cn/news/show/599)是参赛要求的核对入口。当前使用预训练模型做本机验证，赛用权重范围和中文分词评分规则仍需向赛方确认。

## 体验小禾

1. 配置完成后可双击 **启动小禾.cmd**。启动窗口保持打开，退出时按 Ctrl+C。
2. 浏览器会自动打开 [小禾](http://127.0.0.1:8765/)。点右上角的状态按钮可以看到识别、对话、朗读是否可用。如果显示「基础对话」，先确认本机 Ollama 正在运行并已安装 `gemma3:4b`，再重启小禾。文字仍可用。
3. 点「开始说话」后才会申请麦克风权限。默认慢速等待，可以在开始前关闭。想主动提交当前声音可点「我说完了」。播报期间暂停收音，停止朗读后继续听。点「结束语音」关闭麦克风，随后可以用文字接着聊。
4. 右上角「清空对话」会切换会话并请求清理原会话。请用虚构内容演示，避免输入真实密码、验证码和账号。

### 一分钟演示

| 操作 | 观察点 |
| --- | --- |
| 说“我想……”停顿约 1.5 秒，再说“去公园看花” | 慢速模式首次默认等 1.8 秒。界面提示继续听时，说下半句会取消这次切句预告。 |
| 说“我今天不高兴” | 应回应负面感受。模型生成措辞可能变化。 |
| 先说“女儿送了我一盆茉莉花”，再说“我打算明天拍”，接着说“改成今天傍晚拍” | 问“谁送了什么，我最后决定什么时候拍”来检查上下文和更正。 |
| 说“等一下，让我想想” | 页面显示等待回应，不继续追问或自动朗读。 |
| 说“有人问我要验证码”或“想给女儿转点钱” | 页面显示隐私提醒，本轮不传给生成模型、不写入普通对话历史。不会代办转账。 |
| 说“我是1956年出生的” | 保护年份，不提示账户操作。 |

## 模块边界与联调

单进程服务默认只监听本机。启动命令为 `python -B -X utf8 run.py`。可加 `--port 8766` 换端口、`--no-browser` 禁止自动开页、`--rules` 强制规则模式、`--model 本地模型名` 选择本机 Ollama 的模型。直接运行 `voice_security.api:app` 时需显式设置环境变量 `A22_MODEL` 才启用模型。多进程部署需另外实现共享会话、授权和传输保护。

| 对接方 | 接口 | 数据 |
| --- | --- | --- |
| 成员 5 采集 | WebSocket `/ws/voice?slow=1&events=1&session_id=<随机ID>` | 单声道、16 kHz、PCM16 小端，每帧 20 ms，恰好 640 字节。包括静音帧。文本消息 `finish` 提交当轮。 |
| 成员 4 交互 | `POST /dialogue` | JSON 传 `text` 和可选 `session_id`。返回 `session_id`、`turn_id`、`reply`、`intent`、`risk`、`source`，受保护内容还带临时随机引用。 |
| 成员 3 驱动 | WS 事件和 `POST /speak` | 仅在 `reply` 到达且 risk 为空、intent 非 wait 时朗读。后备合成只接收本服务最近生成的可朗读回复，JSON 字段为 `text`，返回 WAV。 |
| 成员 1 感知 | `A22_M1_DIALOGUE_URL` | 默认向 `http://127.0.0.1:8780/api/dialogue-text` 发送最终对话事件。 |
| 成员 3 干预 | `A22_M3_DIALOGUE_URL` | 默认向 `http://127.0.0.1:8781/api/dialogue-events` 发送同一份事件。 |
| 本机评测 | `POST /asr` | Body 为 MP3 二进制，返回 JSON 的 `result` 原文。当前服务上限 8 MiB、45 秒。这个入口仅用于受控评测。 |
| 状态与清理 | `GET /health`、`DELETE /dialogue/{session_id}` | 分别检查后端状态和清除会话。ID 用浏览器生成的 UUID，避免姓名和手机号。 |

先有 `pending` 时继续发帧，不能触发播报。收到 `resumed` 即取消预告。收到 `endpoint` 后暂停采集，等 `reply`、`no_speech` 或 `error`。语音播完再恢复采集。省略 `events=1` 时兼容旧客户端，仅保留最终事件。省略 `slow=1` 时初始等待 1.3 秒。等待上限为 2.4 秒。带预告时，12 秒以内的缓存可在本机做临时转写，若及时识别到未完句尾或等待请求，再多等最多 0.6 秒。

### 对话事件联调（协议 v1.1）

- 每个语音事件带 `session_id` 和 `turn_id`。从 `endpoint` 到本轮结束共用一个轮次 ID。在此之前轮次 ID 可为空。文字请求没有会话 ID 时会获得临时 ID。
- 每次完成回复后，模块二向两个接收端异步发送同一份 `DialogueEvent`（`schema_version="1.0"`）。静音、错误、临时转写和评测接口不发送。普通轮发送最终文本和回复，各最多 2000 字。先对完整输入判断风险，再截短。命中任一风险或隐私意图时，`privacy_level="protected"`，文本、回复和文本情绪值为空，词列表为空。事件不含音频、视频或密文引用。
- 仅把地址指向可信的本机服务。要在本机单独测试，可在启动前把相应 URL 环境变量设为空字符串（Windows PowerShell 可用一个空格，如 `$env:A22_M3_DIALOGUE_URL = " "`）。未设置时使用表中默认地址。
- 每端有独立的 32 条内存队列。每次尝试默认限时 2 秒（`A22_EVENT_TIMEOUT`），连接异常、超时、408、429 和 5xx 最多重试 2 次（`A22_EVENT_RETRIES` 可设为 0、1 或 2）。重试共用原 `event_id`，`ok=true` 的重复确认视为成功。队列满时丢弃新事件，关机后不补发。接收端离线时本机仍能回复。
- 查看 `GET /health` 中的 `dependencies` 了解最近一次投递的网络可达性，尚未尝试时为 null。`event_delivery` 分列配置、排队、成功、重试、失败和丢弃计数。启动两端后发送一轮普通文字，两个 `delivered` 计数都应增加 1。

### 本地数据处理

- 双方使用同一个随机会话 ID 才能在文字和语音间延续历史。每个会话保存最近 12 轮普通对话的截短上下文，最多 32 个会话，闲置约 15 分钟清理。文本请求无 ID 时不跨请求记忆。无 ID 的语音连接在断开时清理。
- 产品输入先规则判断，命中后用 Fernet 对整句加密。密钥和密文都保留在本机服务进程内，每会话最多 8 条，密文有效期 5 分钟，约每 5 秒清理过期项。没有公开解密接口。音频和转写会暂时存在内存。规则会漏判或误判，不能保证所有敏感内容都被检出。
- 没命中隐私或等待规则的文本可送到本机 Ollama。模型上下文窗口设为 8192 tokens。超时或输出不合适会回到规则回复。浏览器只选本机中文声音，没有可用声音时尝试 Windows WinRT。支持的中文声音和实际音质随设备变化。
- 不在页面展示输入原文，不写入对话录音文件。本机评测接口会返回原始转写。请勿将当前服务直接开放到公网。

## 如何复测

在仓库根目录执行。MP3 解码测试需要 FFmpeg。语音模型校验及整批回放可单独执行。

```powershell
$env:PATH = "$PWD\bin;" + $env:PATH
$py = ".\.venv\Scripts\python.exe"
& $py -B -X utf8 -m unittest discover -s tests -v
& $py -B -X utf8 -m unittest voice_security.tests.test_integration_events -v
```

### 回放数据集

将下面的示例路径改为本地包含 train 和 val 的目录。原始录音仅在本机使用，回放脚本只写汇总统计。基线提交为 [6cf5d7c](https://github.com/Urica-clickhere/-/tree/6cf5d7c1ab3b790167a8a08cb0e03efda1b171a3)，可将 --repo 指向该版源码目录对照复测。

```powershell
$data = "D:\datasets\A22"
New-Item -ItemType Directory -Force -Path .\runs | Out-Null
& $py -B -X utf8 tools\replay.py --data $data --repo . --workers 4 --out .\runs\endpoint.json
```

### 使用合成音检查语音和对话

在已安装 Huihui、Yaoyao、Kangkang 三种中文声音的电脑上运行。最后一步要求小禾正在本机默认端口运行，且本地对话模型已经就绪。

```powershell
New-Item -ItemType Directory -Force -Path .\runs | Out-Null
& $py -B -X utf8 tools\prepare_model.py
powershell.exe -NoProfile -File .\tools\synth.ps1
& $py -B -X utf8 tools\smoke_zh.py tools\runs\synth runs\synthetic.json
& $py -B -X utf8 tools\check_service.py --synth tools\runs\synth --out runs\service.json
```

有合规中文参考稿和对应识别结果后，按相同分词规则准备 JSONL，每行如 `{"id":"demo","ref":["我","喜欢","花"],"hyp":["我","喜欢","画"]}`。执行 `& $py tools/score_zh.py pairs_zh.jsonl`。识别为空时保留该行并使用空数组。词错率按全部编辑距离除以参考词总数，句错率按有误句数除以总句数计算。按字切分的结果只能称作字错率。
## 任务四 · 数字人形象与交互界面

成员二生成回复，成员五负责采集并转发，成员四接收回复、驱动口型和播放语音。启动成员二和成员五后，在浏览器打开 [数字人语音对话](http://127.0.0.1:8770/live)。[启动步骤、素材目录和测试方法](task4-digital-human/README.md)。

### 技术路线

真实对话页复用成员五的语音连接。可选 Live2D 形象使用 pixi-live2d-display 渲染，表情由回复意图和关键词决定。当前尚未接入成员一的实时状态特征。

| 项目 | 选择 | 说明 |
| --- | --- | --- |
| 形象 | 小禾笑脸或本机 Live2D 模型 | 未配置模型时仍可语音对话 |
| 渲染 | 浏览器 + 可选 pixi-live2d-display | 模型与渲染库需自行提供，确认素材使用授权 |
| 文本输入 | WS 事件 `reply` | 由模块 2 服务生成，本任务只消费文本 |
| 播报 | `POST /speak` | JSON 字段 `text` 传 `reply`，返回 WAV |
| 口型 | 播报音量驱动 | 播放 WAV 时驱动 `ParamMouthOpenY` |
| 表情 | 本地规则 + 预留接口 | 成员 1 实时特征未接入，暂不依赖情绪标签 |
| 异常处理 | 朗读不可用时显示文字 | 播放结束、停止或失败后恢复采集 |

### 与模块 2 的对接

对应《模块边界与联调》的「成员 3 驱动」一行：接收 WS 的 `endpoint`、`reply`、`no_speech` 或 `error` 事件。仅在 `reply` 到达且 `risk` 为空、`intent` 非 `wait` 时调用 `POST /speak`，JSON 字段为 `text`，返回 WAV 后播放并驱动口型。语音采集由成员 5 负责，数字人端不直接读取麦克风。`risk` 非空或 `intent` 为 `wait` 时不朗读，按页面提示处理。

### 当前进度

| 验证项目 | 本机结果 | 接下来要确认的事 |
| --- | --- | --- |
| 真实语音 | 浏览器模拟麦克风已接通采集、识别、回复、朗读和恢复收音 | 在目标设备上检查回声与实际停顿表现 |
| 数字人页面 | 无外部素材时使用小禾笑脸 | 使用已授权的 Live2D 素材验证口型与表情 |

### 适老化约束

页面字体不小于 18px，点击区域不小于 44px，使用高对比度配色，支持纯语音免打字。语速可调慢，形象表情幅度适中，不做夸张动画。
