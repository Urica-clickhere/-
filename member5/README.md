# 小禾 · 成员五「多模态采集与服务触达」v0.1.2

> 仓库位置：独立目录 `member5/`，与成员二的 `voice_security/` 等代码隔离；本模块不修改仓库里其他成员的文件。

项目报告（实现方式、设计理由、优点与测试）见 [docs/成员五-项目报告.docx](docs/成员五-项目报告.docx)、[docs/成员五-项目报告.md](docs/成员五-项目报告.md) 和 [docs/成员五-项目报告.pdf](docs/成员五-项目报告.pdf)。

赛题 A22（情感陪护虚拟数字人）成员五的独立 Python 模块。完整边界、接口契约与验收口径见 [方案文档](docs/成员五-实现方案.md)。

## 本模块做什么

启动小禾和本服务后，从采集页顶部进入[数字人语音对话](http://127.0.0.1:8770/live)。该模式进入页面后会自动申请麦克风与摄像头（浏览器首次会弹出授权），无需手动点“开始语音采集/开始视频采集”；播完、停止或免朗读后再恢复收音。详见[成员四联调说明](../task4-digital-human/README.md)。

| 能力 | 说明 |
| --- | --- |
| 麦克风语音采集链路 | 浏览器采集麦克风音频 → 成员五 Python 服务按成员二现有契约（20 ms、16 kHz、PCM16、640 字节/帧，含静音帧）转发到 `/ws/voice`；Python 侧校验帧长并统计音频质量；承接 `pending` / `resumed` / `endpoint` / `reply` / `no_speech` / `error`，`endpoint` 后暂停转发，回复后由 `resume` 或延迟自动恢复；页面提供实时电平条、本地采集帧计数与**本轮录音回听**（仅浏览器内存，不落盘），便于确认录入了什么 |
| 摄像头视频采集与质量保障 | 浏览器定时抓 JPEG 帧上传 → Python 侧解码校验、计算亮度/清晰度/告警 → 按 `A22_PERCEPTION_URL` 转发给成员一；原始音视频**不落盘** |
| 音频感知旁路（协议 v1.1） | 同一 640 字节 PCM 帧在转发成员二成功后，非阻塞旁路到成员一 `WS /ws/perception`（`A22_PERCEPTION_WS_URL`，默认 `ws://127.0.0.1:8780/ws/perception`，设为空可关闭）；`endpoint` 后暂停、恢复后继续，连接失败/断开不影响语音主链路 |
| 主动陪护播报（协议 v1.1.1） | 接收成员三经成员二转发的 `POST /api/proactive`，按 `session_id` 入队并通过 `/ws/capture` 推送 `{"event":"proactive", ...}`（含 `reply`、`drive`、`audio_wav_base64`）；`/live` 自动启动麦克风/摄像头并交给成员四 `presentReply` 播放；无连接时在内存保留（60 秒、每会话最多 8 条） |
| 家属告知触达 | 接收成员三告知（`POST /family-notices`，幂等），本地保存，家属端页面 `/family` 展示未读/已读与告知内容 |
| 反馈回流闭环 | 家属提交「有帮助 / 没帮助 / 备注」→ 本地持久化 → 配置回调地址时回传告知来源，失败自动重试，支持手动重试 |

## 运行效果

![采集控制台](docs/demo/capture.png)

![家属端告知与反馈](docs/demo/family.png)

![语音采集运行中（模拟语音回放）](docs/demo/voice-live.png)

以上为本机启动后的页面截图（采集控制台为初始状态；家属端展示了一条演示告知与已提交的「有帮助」反馈；语音采集截图来自模拟语音回放，显示本地采集帧、服务端转发帧与回复事件）。

## 快速开始（Windows PowerShell）

本模块与仓库现有 `voice_security` 相互独立，不需要改动或安装成员二的代码即可运行视频与家属端；语音中继需要成员二服务在本机运行。以下命令在仓库根目录执行：

```powershell
cd member5
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_capture.py --no-browser
```

- 采集控制台：<http://127.0.0.1:8770/capture>
- 家属端：<http://127.0.0.1:8770/family>
- 如果 pypi 下载较慢，可在安装命令中加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`（仅影响安装来源，不改变代码）。

语音联调时，先在成员二仓库根目录按其 README 启动 `run.py`（默认 `http://127.0.0.1:8765`），再启动本模块。成员二未启动时，语音采集会提示连接失败，视频与家属端仍可独立工作。

### 浏览器要求

- 使用 `http://127.0.0.1:8770` 访问（本机回环地址属于浏览器安全上下文，才允许麦克风/摄像头）。不要用局域网 IP 的 http 访问。
- 麦克风采集依赖 `AudioWorklet`（Chrome/Edge 等现代浏览器支持）；摄像头采集需要授权。
- 人脸状态使用浏览器的 `FaceDetector`（可用时传入 `face_present`，不可用时为 `null`，不会编造检测结果）。

### 语音采样排查

2026-12-20 用本机 Edge（Playwright 驱动）实测：真实麦克风（麦克风阵列 (Senary Audio)）下页面约每秒产生 50 帧 640 字节音频帧（16 kHz / 20 ms），安静环境 RMS 约 -54 dBFS；用合成的“说话 1.5 秒 + 停顿 3 秒”音频回放时，页面依次收到 `pending`、`endpoint`、`reply` 并自动恢复采集。若你那边没有数据，按下面顺序看页面提示：

1. 必须通过 `http://127.0.0.1:8770/capture` 访问，并在浏览器弹窗中允许麦克风；Windows「设置 → 隐私和安全性 → 麦克风」也要允许桌面应用使用麦克风。
2. 在「语音采集」卡片的“麦克风”下拉框选择实际使用的输入设备（默认是系统默认设备），点「开始语音采集」。
3. 看「本地采集帧」：正常时每秒约增加 50；它不增长表示浏览器/设备/权限问题，页面会在 2.5 秒后提示“未收到麦克风音频数据……”。说话时实时电平条应随声音起伏。
4. 说完一句停顿后，`endpoint` 事件会把本轮音频在浏览器内存中拼成 WAV 播放器，页面显示“上一轮已录 X 秒（Y 帧）”，可以直接点播放器回听确认录入了什么；回听前建议先停止语音采集，避免扬声器声音被再次录入。成员二现有事件不返回用户原文，如果以后回复事件带 `transcript` 字段，页面会自动显示识别文本。
5. 本地采集帧增长、但「已转发帧（服务端）」不增长：语音中继没有连上成员二，或处于 `endpoint` 之后的暂停期（暂停期本地帧仍增长、不转发是设计行为）。
6. 帧与质量数据都增长、但说话后没有 `pending` / `endpoint` / `reply`：检查是否真的在说话、麦克风是否静音，以及成员二服务是否运行（成员二的端点检测依赖输入音频能量）。
7. 页面提示“语音中继已断开（1011）”：成员二未启动或提前关闭；先启动成员二再点开始。
8. 仍不行时按 F12 打开浏览器控制台，把页面状态文字与第一条红色报错发给开发者。

注意：本机演示时成员二可能使用 `FakeASR`（固定返回文本）；页面显示“语音中继已连接”只能说明音频帧已经到达成员二，不代表识别内容正确。要看真实中文识别，请按成员二 README 启动带真实 Paraformer 模型的成员二服务。

## 目录结构

```
capture_service/
  __init__.py
  config.py          环境变量配置
  quality.py         音频/视频质量计算
  store.py           告知与反馈的本地 JSON 持久化（原子写入）
  forward.py         成员一转发、成员三回调
  relay.py           成员二 /ws/voice 中继与音频状态机
  app.py             FastAPI 路由与 WebSocket
  perception.py      成员一音频感知旁路（WS /ws/perception，非阻塞队列）
  proactive.py       主动陪护事件的内存队列与按 session 分发
  static/            采集控制台、家属端页面与脚本
run_capture.py       独立启动入口
requirements.txt     独立依赖清单
tests/               49 项自动化测试（Python unittest）
docs/成员五-实现方案.md
docs/成员五-测试记录.md
docs/demo/           页面与端到端测试截图
```

## 配置（环境变量）

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `A22_CAPTURE_HOST` | `127.0.0.1` | 监听地址 |
| `A22_CAPTURE_PORT` | `8770` | 端口 |
| `A22_VOICE_WS_URL` | `ws://127.0.0.1:8765/ws/voice` | 成员二语音 WS 地址 |
| `A22_PERCEPTION_URL` | `http://127.0.0.1:8780/perception/frames` | 成员一视频帧 HTTP 地址；设为空=只做质量检查、不转发 |
| `A22_PERCEPTION_WS_URL` | `ws://127.0.0.1:8780/ws/perception` | 成员一音频感知旁路 WS 地址；设为空=关闭旁路 |
| `A22_FEEDBACK_CALLBACK_URL` | `http://127.0.0.1:8781/api/family-feedback` | 成员三反馈回调完整 URL；设为空=只本地保存 |
| `A22_CAPTURE_DATA_DIR` | `member5/` 目录下 `data/member5`（以运行目录为准） | 告知/反馈 JSON 保存目录 |
| `A22_CAPTURE_RESUME_DELAY_MS` | `2000` | 普通采集页回复后的恢复延迟（毫秒）。数字人页等待播放确认，不使用此延迟。 |
| `A22_CAPTURE_FRAME_INTERVAL_MS` | `500` | 浏览器视频抓帧间隔（毫秒） |
| `A22_CAPTURE_FRAME_MAX_BYTES` | `1048576` | 单帧图片字节上限 |
| `A22_PERCEPTION_TIMEOUT` | `5.0` | 转发成员一超时（秒） |
| `A22_CALLBACK_TIMEOUT` | `5.0` | 反馈回调超时（秒） |
| `A22_CALLBACK_MAX_ATTEMPTS` | `3` | 回调最大尝试次数 |
| `A22_CALLBACK_RETRY_SECONDS` | `30.0` | 回调自动重试间隔（秒） |
| `A22_AUDIO_REPORT_FRAMES` | `50` | 每多少帧音频输出一次质量报告（约 1 秒） |

也可以在启动时传参覆盖（其余变量仍走环境变量）：

```powershell
.\.venv\Scripts\python.exe run_capture.py --no-browser --port 8770 `
  --voice-ws-url ws://127.0.0.1:8765/ws/voice `
  --perception-url http://127.0.0.1:8780/perception/frames `
  --perception-ws-url ws://127.0.0.1:8780/ws/perception `
  --callback-url http://127.0.0.1:8781/api/family-feedback `
  --data-dir .\data\member5
```

`/health` 现在返回统一的 `schema_version`、`ready`、`dependencies`，以及成员一旁路状态 `perception_ws_configured`、`perception_ws_connected`（按当前活跃采集会话统计）；`/api/config` 同样暴露 `perception_ws_configured`。成员一网关默认 `127.0.0.1:8780`，成员三反馈回调地址为 `http://127.0.0.1:8781/api/family-feedback`。三类外部地址现在默认指向本机联调端口，完整联调无需再手工配置；独立运行且未启动成员一/成员三时，可把对应环境变量显式设为空。HTTP 转发使用 `httpx.AsyncClient(trust_env=False)`，不会被本机无效 `HTTP(S)_PROXY` 环境变量带偏。

## 主动陪护与 /live 自动启动

成员三的主动陪护决策（`proactive_speak`）按协议 v1.1.1 经成员二转发到成员五 `POST /api/proactive`，成员五按 `session_id` 入队，再通过该会话的 `/ws/capture` 推送 `event=proactive`。成员四只消费这条事件，不需要直连成员三或成员二。

```json
{
  "event": "proactive",
  "session_id": "当前 /live 的会话 ID",
  "turn_id": "可选",
  "reply": "我在这儿呢。今天有没有哪会儿，特别想找人说说话？",
  "intent": "listen",
  "risk": [],
  "source": "member3",
  "drive": {
    "live2d_expression": "Sad.exp3.json",
    "speakable": true,
    "duration_ms": 3000,
    "mouth_open_envelope": [0.0, 0.5, 1.0, 0.5, 0.0]
  },
  "audio_wav_base64": "可选；随事件携带的 WAV，由成员四直接播放"
}
```

- 有活跃的采集连接时返回 `200`，响应 `{"ok": true, "delivered": true, "queued": false, ...}`；没有连接时按 `session_id` 暂存在内存队列并返回 `202`，同会话页面连接后自动补发。
- 队列只在内存中：每会话最多 8 条、保留 60 秒、最多 32 个会话；不写磁盘、不记录回复原文。`/health` 增加 `proactive_pending` 便于查看待发数量。
- `POST /api/proactive` 业务字段至少需要 `session_id` 和 `reply`；`event` 缺省为 `proactive`，`intent` 缺省 `listen`，`risk` 缺省 `[]`，`source` 缺省 `member3`；其余扩展字段（`drive`、`audio_wav_base64`、`turn_id` 等）原样透传。
- `/live` 进入页面后会自动申请麦克风和摄像头并自动建立采集连接，无需手动点击“开始语音采集/开始视频采集”。浏览器首次会要求用户授权；如果浏览器拦截自动播放，页面提示点击任意位置启用音频（首次点击后自动恢复）。
- 收到主动陪护时，`/live` 会把事件交给成员四 `presentReply(payload, signal)`（含 `drive` 与 `audio_wav_base64`）；播报期间暂停本地上传麦克风音频，播完自动恢复；若当前正在播报普通回复则排队，等本轮结束后播放。
- `/capture` 普通采集页仍保持手动开始行为，不受 `/live` 自动启动影响。

## 手工演示步骤

1. 启动成员五服务（见上），打开 `http://127.0.0.1:8770/capture`。
2. 语音：确认成员二已启动后点「开始语音采集」，允许麦克风，说话；页面显示 `pending` / `endpoint` / `reply` 等事件与音频质量指标；点「我说完了」提交本轮；收到回复后自动或点「继续采集」恢复。
3. 视频：点「开始视频采集」，允许摄像头；页面显示预览、亮度、清晰度、人脸状态；若未配置成员一地址，状态栏会显示「已做质量检查（未配置成员一转发地址）」。
4. 家属告知：用下面的命令模拟成员三提交一条告知，打开 `http://127.0.0.1:8770/family` 查看，点「标为已读」「有帮助 / 没帮助」并输入备注。
5. 配置 `A22_FEEDBACK_CALLBACK_URL` 重启服务后，反馈记录会显示回传状态；回调地址不可达时显示失败与重试按钮。

模拟成员三提交告知（PowerShell，UTF-8）：

```powershell
$payload = @{
  notice_id = 'demo-001'
  elder_id = 'elder-demo'
  kind = 'loneliness'
  level = 'medium'
  title = '建议给老人打个电话'
  message = '最近几次聊天里，老人多次提到想念孩子。'
  suggested_action = '今天晚上给老人打个电话。'
  source = 'manual-demo'
} | ConvertTo-Json -Compress
$bytes = [System.Text.Encoding]::UTF8.GetBytes($payload)
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8770/family-notices `
  -ContentType 'application/json; charset=utf-8' -Body $bytes
```

查看告知列表与提交反馈：

```powershell
Invoke-RestMethod -Method Get -Uri 'http://127.0.0.1:8770/family-notices?elder_id=elder-demo'
$note = [System.Text.Encoding]::UTF8.GetBytes('{"action":"helpful","note":"已经打过电话"}')
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8770/family-notices/demo-001/feedback `
  -ContentType 'application/json; charset=utf-8' -Body $note
```

## 自动化测试

在 `member5/` 目录执行：

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v
```

测试覆盖：音频/视频质量与阈值、告知校验/幂等/冲突/持久化、反馈与回调成功/重试/失败/手动重试、视频帧校验与成员一转发（未配置/成功/失败）、成员二 WS 中继（真实本地 WS 桩：帧转发、`pending`/`resumed`/`endpoint`/`reply`、暂停与 `resume`、自动恢复、成员二不可用）、音频感知旁路（`start` 握手、640 B 帧转发、暂停/恢复、断开降级、`stop`、`/health` 字段）、主动陪护 API（活跃/离线队列、会话隔离、参数校验、大小限制、TTL 与队列上限）以及页面与状态接口。当前套件共 **49 项全部通过**。完整测试记录（含浏览器端到端结果与限制）见 [docs/成员五-测试记录.md](docs/成员五-测试记录.md)。

需要本机 Chrome/Edge 与 Playwright 时，可再执行 `python -m tests.check_live`（原有 8 个 /live 语音场景）和 `python -m tests.check_proactive_live`（/live 自动启动音视频 + 主动陪护送达成员四播放）；可用环境变量 `A22_PLAYWRIGHT_CHANNEL=msedge` 指定 Edge。

本次交付在本机（Windows，Python 3.12.14，fastapi 0.168.3 / uvicorn 0.58.0 / httpx 0.28.1 / websockets 16.1.1 / Pillow 13.0.0 / numpy 2.5.5）运行：**49 项测试全部通过**；另用仓库现有成员二 API（假识别器、规则模式）做过一次真实双服务冒烟：成员五中继收到成员二的 `pending`、`endpoint`、`reply`，HTTP 接口创建告知、提交反馈、提交视频帧均返回预期结果。测试时 Starlette 的 `TestClient` 会打印一条关于 `httpx2` 的弃用提示，不影响测试结果。

**页面加载检查**：用本机 Edge 无头模式分别打开 `/capture` 与 `/family`，确认页面脚本能正常执行并渲染配置开关（「已配置 / 未配置（仅质量检查）」等）和告知列表。另用 Playwright 驱动 Edge 做了真实麦克风采样（约 50 帧/秒）和模拟语音回放（`pending` → `endpoint` → `reply` → 自动恢复），并验证摄像头假设备下的帧上传与质量指标刷新。本轮录音回听也已验证：`endpoint` 后生成的 WAV 头（RIFF/WAVE/fmt/data）、16 kHz 单声道 16 bit、数据长度与时长一致，播放器可直接回听。

**未在本环境验证的部分**：真实浏览器（Chrome/Edge）下的麦克风/摄像头授权、回声与播报打断、真实设备画质、成员一/成员三真实服务联调。这些需要按上面的手工步骤由用户在本机确认。

## 数据与隐私边界

- 原始音频帧与视频帧只在内存与网络中处理，不写入磁盘、不记录到日志；服务仅持久化告知与反馈文本（`state.json`）。
- 本地数据目录只由本模块使用；默认只监听 `127.0.0.1`。演示请使用虚构内容，不要输入真实密码、验证码、账号或姓名。
- 当前没有公网鉴权与传输加密，不能直接暴露到公网；正式部署由项目统一处理。
- 质量阈值是工程默认值（见方案文档第 6 节），不是赛题官方指标，也未做设备标定。

## 目录与改动边界

本模块全部文件都在仓库的独立目录 `member5/` 下，没有改动 `voice_security/`、`run.py`、`pyproject.toml`、`测试记录.md`、`results/` 等其他成员维护的文件：

```
member5/
  README.md
  requirements.txt
  run_capture.py
  capture_service/**
  tests/**
  docs/成员五-实现方案.md
  docs/成员五-测试记录.md
  docs/demo/**
```

说明：独立运行时在 `member5/` 目录执行 `python run_capture.py` 即可导入同目录的 `capture_service`，不需要修改仓库根目录的 `pyproject.toml`；若希望 `pip install -e .` 同时打包本模块，需要由项目负责人决定是否在 `[tool.setuptools.packages.find]` 的 `include` 中加入 `member5.capture_service*` 或单独打包 `member5/`（本模块未改动该文件）。
