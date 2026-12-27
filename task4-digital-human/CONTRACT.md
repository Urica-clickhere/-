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
| `expression` | string | 成员四本地推导的 `.exp3.json` 文件名 |
| `speakable` | boolean | `canSpeak` 门禁结果 |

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
| 成员三 `avatar.py` | 表情与门禁规则副本，v1.1 不启用 `drive` |

**不做**：不采集麦克风/摄像头、不直连成员二、不写 `/health`、不开启 AvatarDrive（v1.1.1 可选：检测 `payload.drive` 后停止本地推导，未启用前不得同时跑两套逻辑）。
