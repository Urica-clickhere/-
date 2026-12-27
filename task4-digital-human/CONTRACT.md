# 任务四 · v1.1 契约卡

本卡对应《五人通用对接协议 v1.1 修订版》第 4.8、4.9、6.4 条，适用于 `task4-digital-human/receiver/`。成员四无独立服务、无 `/health`，静态文件由成员五 `/live` 与 `/avatar/*` 托管。

## 1. 播放入口

```js
window.A22Receiver.presentReply(payload, signal) -> Promise<void>
```

- 仅在音频实际播放结束、用户点「停止朗读」、取音失败或 `signal` 中止后 resolve；`playVoice` 监听 `ended` / `error` / `abort`。
- 成员五 `capture.js` 持 90 s `AbortController`，在 `finally` 里发送一次 `resume`；`presentReply` 不得提前 resolve，也不得在无音频时抛错阻塞 `resume`。
- v1.1 快照：`receiver.js:101`、`app.js:221`、`member5/capture_service/static/capture.js:51`。

## 2. payload 字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `session_id` | string | 浏览器生成，整条会话不变；缺失时用 `cfg.SESSION_ID` 兜底 |
| `turn_id` | string / null | 成员二在 `endpoint` 生成，同一轮 `reply` 与 `resume` 一致 |
| `reply` | string | 回复文本，不落盘 |
| `intent` | string | 闭集 `listen / family / joy / wait / privacy`，**不含 `normal`** |
| `risk` | array of string | 空数组表示未命中风险规则；非数组视为不可朗读 |
| `source` | string | 回复来源，如 `rule` / `llm` |
| `expression` | string | 表情 `.exp3.json` 文件名；有合法 `drive.live2d_expression` 时取自成员三，否则本地推导 |
| `expressionSource` | `"member3"` / `"local"` | 表情来源；`member3` 表示已关闭本地表情推导 |
| `speakable` | boolean | `canSpeak` 门禁结果；有 `drive` 时与 `drive.speakable !== false` 取 AND |
| `drive` | object / null | 成员三驱动原文，仅供调试展示，不落盘 |
| `mouthOpenEnvelope` | number[] / null | 来自 `drive.mouth_open_envelope` 的 0–1 口型包络 |
| `driveDurationMs` | number / null | 来自 `drive.duration_ms`，播放进度换算兜底 |

## 3. 朗读门禁（唯一真相源：`receiver.js:canSpeak`）

| 条件 | 结果 |
|---|---|
| `intent = privacy` 或 `intent = wait` | 不朗读，只显示文字 |
| `risk` 非数组或长度 > 0 | 不朗读，只显示文字 |
| `POST /speak` 返回 422 / 503 / 网络中断 | 不朗读，只显示文字，**Promise 必须 resolve** |
| 其余（同源 `/speak` 返回 `audio/wav`） | 播放 WAV 并以 Web Audio RMS 驱动 `ParamMouthOpenY` |

## 4. 表情真相源（唯一真相源：`config.js`）

- `INTENT_EXPRESSION` 键集合必须恰为 `{family, joy, listen, wait, privacy}`。
- `EMOTION_RULES` 按关键词匹配，`Sad.exp3.json` 含「想念」「孩子」，与成员三 `avatar.py:33` 对齐。
- 成员三 `avatar.py` 的 `INTENT_EXPRESSION`、`EMOTION_RULES`、`_speakable` 是副本，须由成员三契约测试断言与本节一致。

## 5. 交接点与边界

| 对端 | 交接内容 |
|---|---|
| 成员五 `/live` | 动态加载 `/avatar/config.js`、`/avatar/receiver.js`、`/avatar/app.js`；把完整 `reply` 事件交给 `presentReply` |
| 成员五 `/speak` | 同源代理 `POST {"text": "..."}` → `audio/wav`；成员四不改写文本、不直连成员二 |
| 成员三 `avatar.py` | 表情与门禁规则副本；v1.1.1 起可下发 `drive`（见第 6 节） |

## 6. 成员三驱动消费（`drive` / 主动陪护，v1.1.1 可选）

**真实链路（主动开口时由谁送到页面）**：

```text
成员三 decide(proactive_speak) → proactive{reply, drive, audio_wav_base64}
  → 成员二 POST /api/proactive（转发）
  → 成员五按 session 入队 → /ws/capture 推 {"event":"proactive", ...}
  → 任务四 presentReply(data, signal) → onReply(payload) → 表情 / 播放 / 口型
```

任务四**只消费成员五 `/ws/capture` 推来的事件**（自测时消费模拟页 WS 的 `proactive` 命令），不轮询成员三、不直连成员二、不新增服务。

| `drive` 字段 | 消费方 | 规则 |
|---|---|---|
| `live2d_expression` | `receiver.js:normalizeExpression` | 仅接受 `^[A-Za-z0-9_]+\.exp3\.json$`；合法则 `expressionSource=member3`，`INTENT_EXPRESSION/EMOTION_RULES` 不参与；非法/缺失回退本地推导并标 `local` |
| `speakable` | `receiver.js:canSpeak` | `speakable = canSpeak(data) && drive.speakable !== false`，不得绕过隐私/等待/risk 门禁 |
| `mouth_open_envelope` | `receiver.js:readMouthEnvelope` → `app.js:sampleEnvelope` | 0–1 数组、长度 ≥ 2 才生效；按播放进度（`currentTime/duration`，`duration` 无效用 `duration_ms`）线性插值驱动 `PARAM_MOUTH_OPEN_Y`；单轮结束/停止/失败即清空；缺省才走 Web Audio RMS |
| `duration_ms` | `app.js:playVoice` | 仅作进度换算兜底 |
| `visemes`、`gesture`、`expression`（抽象） | 暂不消费 | 保留扩展位；抽象表情名不得当 `.exp3.json` 文件名使用 |

- **无 `drive` 时**与 v1.1 行为完全一致（本地表情 + `canSpeak` + RMS 口型），不得两套推导并行。
- 主动陪护 WAV 若以 `audio_wav_base64` 随事件到达，`receiver.js` 直接解成 blob 播放，不再请求 `/speak`。
- 回归自检：`python task4-digital-human/receiver/selfcheck.py`（静态契约）；行为 5 项（drive 消费、非法表情回退、无 drive 兼容、门禁不被绕过、`proactive` 事件）在 8766 页面点按钮验证。

**不做**：不采集麦克风/摄像头、不直连成员二或成员三、不写 `/health`、不推送 `proactive` 决策（由成员三/二/五负责）；无 `drive` 时不启用 AvatarDrive。
