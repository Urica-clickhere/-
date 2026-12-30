# 小禾数字人语音对话

## 真实联调

在仓库根目录打开 PowerShell。小禾的识别模型和中文语音按[主项目说明](../README.md)配置。数字人对话使用小禾生成的 WAV，电脑没有可用语音时保留回复文字。

1. 在第一个窗口启动成员二的服务。默认使用 8765 端口。

   ```powershell
   python run.py --no-browser
   ```

2. 在另一个窗口启动成员五的服务。首次运行需安装依赖。

   ```powershell
   python -m pip install -r member5/requirements.txt
   python member5/run_capture.py --no-browser
   ```

3. 使用本机 Chrome 或 Edge 打开 [数字人语音对话](http://127.0.0.1:8770/live)，点击「开始语音采集」，允许麦克风。无需开启摄像头。也可以从普通采集页顶部进入。
4. 说「今天我有点想女儿了」，听完回复后继续说话。点击「停止朗读」能提前结束播报并继续采集。点击采集区的「停止」会结束整个会话连接。说「等一下让我想想」或提到验证码时，只显示提示，随后继续听。

如果小禾已经运行在 8767 端口，跳过第 1 步，在第 2 步启动成员五时额外传入 `--voice-ws-url ws://127.0.0.1:8767/ws/voice`。模拟服务不要占用小禾的端口。

## 收音和播放

- 成员五独占麦克风。浏览器只连接一次 `/ws/capture?playback=client&slow=1&session_id=…`。中继把音频交给成员二，将返回的 `reply` 直接传给成员四的 `presentReply`。
- 收到 `endpoint` 后暂停转发，浏览器同时禁用麦克风音轨。等待或隐私场景，以及风险列表非空或格式异常的回复，均不请求朗读。
- 浏览器使用同源 `POST /speak`。成员五根据语音服务地址转发原文，成员二仍校验该文本是否为最近生成且允许朗读的回复。
- 播放结束、点击停止朗读、无需朗读或出现错误时，页面发送一次 `resume`。收到 `capture_resumed` 后才重新启用音轨。超过 90 秒仍未完成时会先中止取音或播放。切换会话或断开连接会取消旧轮次。
- `/capture` 保留原有的自动恢复和手动恢复行为。只改模拟页面的 WS 地址无法接收另一条连接上的语音回复。

## v1.1 契约对齐

- 播放入口：`window.A22Receiver.presentReply(payload, signal)` 返回 Promise，仅在播放结束、用户停止、取音失败或中止后 resolve；支持 AbortSignal。`payload` 至少含 `session_id`、`turn_id`、`reply`、`intent`、`risk`、`source`。
- 朗读门禁：`intent` 闭集 `{listen, family, joy, wait, privacy}`（不含 `normal`）；`privacy`、`wait` 或 `risk` 非空时不朗读，仅显示文字；`/speak` 返回 422/503 或中断时同样必须 resolve，不得阻塞成员五发送 `resume`。
- 表情真相源：`task4-digital-human/receiver/config.js` 的 `INTENT_EXPRESSION`、`EMOTION_RULES` 与 `receiver.js:canSpeak` 为唯一真相源；成员三 `avatar.py` 是副本，须由契约测试断言一致。
- 静态自检：`python task4-digital-human/receiver/selfcheck.py`（零依赖），检查 intent 闭集、无 `normal`、Promise 与 422 resolve、`turn_id` 透传、`drive` 消费与 `proactive` 契约。
- 成员四无独立服务、无 `/health`，不采集音视频、不直连成员二或成员三；无 `drive` 时保持 v1.1 本地推导。

## 成员三驱动消费（主动陪护，v1.1.1 可选）

`/live` 与模拟页都会消费成员三的 `drive`：`live2d_expression`（仅合法 `.exp3.json` 生效，命中后关闭本地表情推导）、`speakable`（与 `canSpeak` 取 AND，不可绕过隐私/等待/风险门禁）、`mouth_open_envelope`（0–1 口型包络，按播放进度线性插值驱动 `PARAM_MOUTH_OPEN_Y`，无包络才走 Web Audio RMS）。主动陪护经成员五 `/ws/capture` 推 `event: "proactive"`，入口仍是 `presentReply(payload, signal)`；任务四不轮询成员三、不新增接口。

行为级回归在 8766 页面验证：点「推主动陪护（成员三 drive）」，元数据应显示 `expr=drive 口型=drive`，表情切到 `Sad`；普通场景仍为 `expr=local 口型=local`；`privacy`/`wait` 仍不朗读。

## 形象和素材

没有 Live2D 素材时使用小禾的笑脸，口型随朗读音量变化。真实对话页从本机加载脚本。可把已有授权的模型及其相对路径依赖放入 `task4-digital-human/runtime/`，并按下列路径放置本机渲染库。该目录会作为静态资源提供，勿放入无关文件。

```text
runtime/
  izumi_illust.model3.json
  vendor/live2dcubismcore.min.js
  vendor/pixi.min.js       (6.5.10)
  vendor/cubism4.min.js    (pixi-live2d-display 0.4.0)
```

仓库已随本目录提供上述模型、库与示例 WAV（位于 `task4-digital-human/runtime/` 与 `audio/`，共 44 个文件，最大单文件约 1.1 MB）。接入其他模型时仍需一并核对表情文件名和口型参数。

## 独立模拟页

在仓库根目录运行 `python task4-digital-human/mock_teammate.py 8766`，访问 [模拟场景页](http://127.0.0.1:8766/)。这里的场景按钮发送模拟指令，只用来调试接收端。渲染库优先从本机 `/runtime/vendor/` 加载（无外网也能演示），缺失时自动回退 CDN。放入 `audio/` 下的 listen、family、joy、wait、privacy 和 fallback 同名 WAV 后可测试示例音频。缺少示例音时仍可测试文字和不朗读规则。「推主动陪护（成员三 drive）」按钮推送 `event: "proactive"`，带成员三同结构的 `drive`（`Sad.exp3.json`、20 桶 `mouth_open_envelope`、`duration_ms`）；放入 `audio/family.wav` 时随事件附带 `audio_wav_base64`，缺该文件时仍会用回退包络驱动口型并显示文字。

## 复测

在 `member5` 目录中运行 `python -m unittest discover -s tests`。已安装 Playwright 和 Chrome 时再运行 `python -m tests.check_live`。后者使用模拟麦克风和本机语音桩，检查超过两秒的播放、手动停止、等待、隐私、风险、取音错误、解码错误及切换会话。

## 已知局限与答辩注意

- **表情库只有 5 个**（`Normal`/`Smile`/`Sad`/`Surprised`/`Blushing`），`EMOTION_RULES` 关键词有限，「担心、害怕、生气、焦虑」等未覆盖时会落到 `Normal`；要补关键词需同步成员三 `avatar.py` 副本，`selfcheck.py` 会校验一致性。
- **口型是 20 桶线性插值**：按 `audio.currentTime / audio.duration` 驱动，`duration` 无效时退回 `duration_ms`；WAV 实际时长与 `duration_ms` 偏差较大时口型会略有提前/滞后。无包络时退回 Web Audio RMS，音量小则口型不明显。
- **素材已随仓库提供**：clone 后打开 `/live` 或 8766 即可加载泉模型与示例音频；若替换模型或新增渲染库，请保持 `runtime/` 下路径与上文一致，改完跑 `python receiver/selfcheck.py` 核对。
- **行为回归需人工**：本机没有 Node 时只能跑 `selfcheck.py`（静态契约断言，不执行 JS），`drive` 消费的 5 项行为（表情 / 包络 / 回退 / 门禁 / 主动陪护）请在 8766 页面点按钮验证。
- **主动陪护的真实链路**：任务四只消费 `event: "proactive"`；若真实 `/live` 收不到主动陪护，先确认成员五是否已合入上游 `POST /api/proactive` 与入队改动，任务四这侧不需要再改。
