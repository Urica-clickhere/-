# A22 情感陪护数字人

五人小组项目的模块 2「语音交互与安全」。当前版本供采集端和数字人端本机联调。语音端点与共情回复采用可解释的规则基线，中文语音识别可接本地 faster-whisper 模型。

## 在 Windows 上启动

安装 Python 3.11 或 3.12，在项目根目录打开 PowerShell。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m uvicorn voice_security.api:app --host 127.0.0.1 --port 8000
```

先用文本走通对话。另开 PowerShell，在仓库根目录执行：

```powershell
$body = @{text = '今天有点想女儿了'} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/dialogue -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

此例返回 `intent=family` 和一条可直接播报的中文回复。把文本换成“有人让我报验证码”可触发隐私分支。示例均可使用虚构数据。

## 接入语音识别

1. 安装 FFmpeg，使 `ffmpeg -version` 可用。MP3 接口通过 FFmpeg 在内存解码。
2. 在虚拟环境安装 `pip install -e ".[asr,test]"`，准备允许使用的、兼容 faster-whisper 的本地 CTranslate2 中文语音识别模型目录。
3. 在启动服务的 PowerShell 设置 `$env:ASR_MODEL_DIR='D:\models\whisper-ct2'`，然后启动服务。模型按需载入，使用 CPU int8。未配置模型时，文本接口仍可联调。
4. 发送普通话 MP3，响应格式为 `{"result":"识别文本"}`。

```powershell
curl.exe -H "Content-Type: audio/mpeg" --data-binary "@sample.mp3" http://127.0.0.1:8000/asr
```

仓库不附权重。赛用模型选择和训练数据需与赛题要求核对。尚未开展官方普通话 WER/SER 评测。

## 队友对接

| 调用方 | 入口 | 约定 |
| --- | --- | --- |
| 成员 5 麦克风采集 | WebSocket `/ws/voice` | 单声道、16 kHz、PCM16 小端，每条二进制消息 20 ms（640 字节）。持续发送静音帧以便识别停顿；手动结束可发文本 `finish`。 |
| 成员 4 文本交互 | `POST /dialogue` | JSON 对象含 `text`，最多 4096 字。返回 `intent`、`reply`、`risk`。 |
| 成员 3 数字人驱动 | 消费 `reply` | WS 先发 `endpoint`，再发 `reply`、`no_speech` 或 `error` 事件。只播报 `reply` 字段。单连接按轮处理。 |
| 普通话评测 | `POST /asr` | 请求体为 MP3 原始字节（≤8 MiB，≤45 秒）。返回原文供评分。面向老人的产品链路使用 WS 或 `/dialogue`。 |

WS 事件例：`{"event":"reply","intent":"family","risk":[],"reply":"听起来您有些想家人了。愿意和我说说，今天是什么让您想起了他们吗？"}`。捕获声音超过 45 秒仍未结束时返回关闭码 1008；模型不可用返回 `asr_unavailable`。采集端可在收到 `endpoint` 后暂停发帧，等数字人播报结束再恢复，避免回采扬声器声音。

## 端点与隐私

- 端点根据短帧能量、背景噪声估算和连续发声判断起点，保留约 200 ms 前导帧。初始收尾等待 1.3 秒，同一轮里已观察到的句中停顿可将等待延长至 2.4 秒。阈值需要用实际老人录音校准。音乐、持续背景人声和特别轻的声音会影响判断。
- 对转写文本检查验证码、账户凭据、证件、连续数字与转账意图。命中时整句用 Fernet 加密，业务端只收到提醒、风险类型和随机引用。密钥和密文只驻留进程内，容量上限 256 条，有效期 5 分钟，每 5 秒清理过期项。无明文对话历史，无对外解密接口。
- 原始音频和转写会短暂存在服务内存。独立的比赛接口按约定输出原始转写，应仅向评测方提供。关键词规则可能漏判或误判，当前原型限本机联调，未实现远程服务鉴权或设备操作。
- 共情回复目前涵盖思念家人、倾诉、分享喜悦与请求等待，使用本地模板，不依赖付费 API。

## 验证

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

覆盖静音与脉冲、句中停顿延长、隐私分流与密文过期、输入校验、WS 音频到回复、MP3 解码和比赛接口格式。接口测试以测试替身提供确定转写；准确率需另用真实模型和带参考文本的录音测量。
