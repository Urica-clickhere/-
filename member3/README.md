# 小禾 · 成员三「干预决策与数字人驱动」v0.2.0

> 仓库位置：独立目录 `member3/`，与成员二 `voice_security/`、成员五 `capture_service/` 隔离；本模块不修改其他成员的文件。

赛题 A22（情感陪护虚拟数字人）成员三的独立 Python 模块。完整边界、接口契约与验收口径见 [方案文档](docs/成员三-实现方案.md)。

## 本模块做什么

| 能力 | 说明 |
| --- | --- |
| 孤独感知（创新点④） | 文本 / 语音 / 视频线索 + 成员一实时状态契约（`state`/`conflict`/`willingness`）融合打分；三模态矛盾检测，识别「我很好」背后的真实状态 |
| 干预决策 | 依据分数、矛盾与成员一搭话意愿三档决定主动开口 / 家属告知；冷却期避免反复打扰；成员二 `risk` 列表或隐私/等待时抑制 |
| 家属告知生成（创新点④） | 把状态变成「一句给子女的提示」+ 建议动作，payload 对齐成员五 `NoticeIn` 契约，幂等 ID 防重复 |
| 数字人行为驱动 | 同时输出抽象表情与成员四 Live2D 表情文件名（`Normal/Smile/Sad/Surprised/Blushing.exp3.json`）、口型时间轴、动作与 `speakable` 朗读门禁 |
| TTS 音画同步 | 调用成员二 `/speak` 取 WAV，解析精确时长生成口型时间轴与 `ParamMouthOpenY` 音量包络；不可用时按字数估算时长降级 |
| 评估闭环 | 接收成员五家属反馈回调（含重试事件），本地持久化，统计告知送达与反馈，形成可追溯闭环 |

## 快速开始（Windows）

**最简单：双击 `启动成员三.cmd`**（依赖已装好），会自动打开看板。窗口保持打开，退出时按 Ctrl+C。

或手动命令行启动：

```powershell
cd E:\A22\-\member3
.\.venv\Scripts\python.exe run_intervention.py --no-browser
```

首次使用或更换电脑时，先安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

- 看板：<http://127.0.0.1:8781/>
- 健康检查：<http://127.0.0.1:8781/health>
- 接口文档：<http://127.0.0.1:8781/docs>
- 若 pypi 下载较慢，可加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。

## 一分钟演示

打开看板，直接点「运行评估与干预」：

- 上方标签显示孤独分数、等级、类型、是否主动开口、是否家属告知，以及 Live2D 表情文件与是否可朗读；
- 下方 JSON 展示完整链路：评估 → 决策 → 告知（成员五不可达时 `delivered: false`）→ 数字人驱动脚本；
- 可展开「成员一实时状态契约（可选，JSON）」粘贴 `member1/状态输出.py` 的输出，演示模型特征与规则线索的融合。

成员二、成员五未启动时也能演示：告知会标注送达失败，TTS 会降级为估算时长，决策与驱动脚本照常产出。

## 联调配置

把成员三地址配置给成员五，打通家属反馈闭环：

```powershell
$env:A22_FEEDBACK_CALLBACK_URL = "http://127.0.0.1:8781/api/family-feedback"
```

之后在成员五家属端提交「有帮助 / 没帮助」，成员三 `/api/evaluation/stats` 的 `loop_closed` 会变为 `true`。

与其他成员的数据契约：

| 对接方 | 输入 / 输出 |
| --- | --- |
| 成员一 `状态输出.py` | 接收 `state`（valence/arousal/expr）、`conflict.score`、`willingness.score/level`、`decision` 三档，整包放 `perception` 或分字段传入 |
| 成员二 `voice_security/api.py` | 接收 `/dialogue` 的 `intent`（listen/family/joy/wait/privacy）与 `risk` 列表；`/speak` 仅朗读该服务最近生成的回复 |
| 成员四 `task4-digital-human/receiver` | 输出 `live2d_expression`（与 `config.js` 对齐）、`speakable`（与 `receiver.js` `canSpeak` 一致）、`visemes`、`mouth_open_envelope` |
| 成员五 `capture_service` | 告知 POST `/family-notices` 对齐 `NoticeIn`；接收 `event=family_feedback` 回调（含重试），按 `feedback_id` 幂等 |

完整环境变量见 [方案文档第 5 节](docs/成员三-实现方案.md)。

## 自动化测试

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v
```

共 35 项测试，覆盖：孤独感知各场景与矛盾检测、成员一状态契约融合、成员一意愿三档抑制、决策与冷却、告知 payload 契约与幂等、成员四 Live2D 表情与朗读门禁、WAV 时长与音量包络、完整闭环与反馈幂等、参数校验。

## 数据与隐私边界

- 原始文本、声音、画面不落盘；本地只持久化告知文本与反馈记录（`state.json`，原子写入）。
- 老人使用匿名 `elder_id`，不收集姓名、手机号等直接身份信息。
- 默认只监听 `127.0.0.1`，不能直接暴露到公网；正式部署由项目统一处理鉴权与传输保护。
- 孤独分数是工程启发式，不是心理诊断；请勿用于医疗判断。
