# 成员一：感知与状态理解（member1）

A22 情感陪护数字人 · 成员一模块：由说话方的多模态行为（25 维 AU/VA/表情 + 58 维 3DMM + 4 维声学 = 87 维）预测听者的 25 维行为状态，并给出意愿分与三档对话建议；同时提供**现场演示**（摄像头 + 麦克风 + 实时语音识别 + 字幕话术）。

完整方法、消融、局限与复跑命令见 [`成员一_运行报告.md`](成员一_运行报告.md)。

## 目录结构

```
member1/
├─ *.py                    # 29 个脚本（感知/模型/评测/演示）
├─ 成员一_运行报告.md       # 技术报告（指标、消融、现场演示、局限、复跑）
├─ requirements.txt
├─ .gitignore
├─ 缓存/                   # 已带：训练权重、代理校准、MediaPipe 模型、索引（约 6 MB）
│  ├─ 状态预测模型.pt        # TCN 权重（1.8 MB），现场演示/复跑加载
│  ├─ 代理校准.npz          # MediaPipe 58 维 → 官方 25+58 维 岭回归参数
│  ├─ 状态预测模型参数.npz / 训练曲线.json / feature_stats.npz / knn_索引.npz / index_*.csv
│  └─ mediapipe/face_landmarker.task   # 人脸 52 blendshape 模型（3.6 MB）
└─ 输出/                   # 已带：官方指标、对照/消融、示例结果、面板截图、ASR 测试集
```

## 快速开始

环境：Windows 10/11，Python 3.12（CPU 即可跑）。

```bash
pip install -r requirements.txt
```

**数据路径**（仅复现官方指标 / 重训时需要，现场演示不需要官方数据）：

```bat
:: cmd
set A22_DATA_DIR=D:\path\to\data
:: PowerShell
$env:A22_DATA_DIR="D:\path\to\data"
```

`路径常量.py` 优先读环境变量 `A22_DATA_DIR`，否则自动向上查找 `../data`、`../../data`、`./data`。
数据目录下应为官方 `train/train/...` 与 `val/val/...`（NoXI / RECOLA 数据集不随仓库分发）。

**官方自测包**（仅 `官方指标自评.py` / `生成评测文件.py` 需要）：优先环境变量 `A22_EVAL_PACK`，否则自动查找
`../20260407101708_834/perfrdiff_eval_pack`、`../../20260407101708_834/perfrdiff_eval_pack`、`../perfrdiff_eval_pack` 等相邻目录；
目录内需有 `eval_emotion_metrics.py`、`person_specific_val.csv`、`person_specific_masked_neighbour_emotion_val.npy`。该自测包同样不随仓库分发。

### 现场演示（摄像头 + 麦克风）

```bash
python 实时演示.py                 # 默认开启实时语音识别；关窗口 / q / ESC 退出；默认 120 秒自动停
python 实时演示.py --no_asr        # 只感知表情+声学（省 CPU）
python 实时演示.py --llm           # 试用本地小模型改写台词（可选）
python 实时演示.py --mode file --video 某段.mp4 --audio 某段.wav --no_show --save 输出/实时记录/样例
```

- 摄像头帧 → MediaPipe（52 blendshape + 6 姿态）= 58 维 → `代理校准.npz` 岭回归 → 25 维 + 58 维；
  麦克风 44.1 kHz 每帧 1764 点 → 4 维声学（RMS/过零率/F0/谱质心）；拼 87 维 → 200 帧滑窗 TCN → 25 维 + 意愿分三档。
- 面板内容：**读到你的表情**（blendshape 合并 Top-3 中文名）、**TCN 预测·数字人状态**（AU 前 5 / Top-2 表情 / Valence-Arousal 条）、
  意愿分与三档建议、底部打字机字幕、`听到: …`。
- 语音识别：live 模式默认开启（faster-whisper small，首次运行自动下载模型，需联网；加载失败自动降级为只听声学）。
- 台词：TCN 只输出 25 维状态、不产生文本，字幕由 `话术引擎.py` 按「状态分类话术库 + ASR 请求/关键词」生成；
  - “在吗/能听到吗”→ 直接应答；“你说一下/说一句/重复/念一下 + 内容”→ 按内容说出来；
  - 夸我、你是谁、讲个故事/笑话、唱首歌、现在几点、说句话 → 专用回应；“你再说一遍”→ 重说上一条；其余自然接话、不复读。
- 可选 `--llm`：本地 Qwen 改写台词，校验不过回退原句（默认规则话术）。

### 官方指标复现（需要 `A22_DATA_DIR`）

```bash
python 数据缓存.py                 # 重建 缓存/train_X.npy 等大缓存（约 2.5 分钟）
python 生成评测文件.py             # v3 终版预测（默认参数即终版），输出 输出/prediction_emotion.npy
python 官方指标自评.py --prediction 输出/prediction_emotion.npy --metrics frcorr,frdiv,frdvs,frvar,frsyn,frdist --workers 8
python 对比基线.py                 # 与 REACT 基线对照
python 快速评测.py                 # 自检 val 缓存与官方 GT 一致
python 运行全部.py                 # 三出口演示 + 契约 JSON
```

ASR 子任务：

```bash
python 语音识别服务.py --host 127.0.0.1 --port 8000 --model auto
python 识别评测.py --manifest 输出/asr测试集/manifest.jsonl --model whisper_small
```

## 主要结果（官方 val，N=1086，K=10，官方口径自评）

| 指标 | 本模块 | 基线（REACT） |
|---|---:|---:|
| FRCorr | **1.9841** | 0.568 |
| FRdist（单条均值） | **171.55** | 199.56 |
| FRDiv | **21.54** | 15.03 |
| FRDvs | **25.38** | 8.67 |
| FRVar | **9.73** | 8.67 |
| FRSyn | **6.29** | 47.65 |

> 口径：官方脚本按 K 求和，FRdist 求和值 1715.46；表中 FRdist 为 ÷10 的单条均值。详见 `输出/对比基线.json` 与 `成员一_运行报告.md`。

## 输出文件（已随包提供）

- 官方指标：`输出/官方指标_主结果.json`、`官方指标_v1.5_中间_留档.json`、`官方指标_v2_留档.json`（及 `.log`）
- 基线/消融：`输出/对比基线.json`、`消融_A_风格基座.json`、`消融_B_风格+同步.json`、`实验5_最优.json`
- 示例与证据：`输出/状态示例_*.json`、`状态时间线_*.npz`、`预测候选_*.npy`、`评测样本表.csv`、`*摘要.json`、`*日志.txt`
- 现场演示：`输出/实时记录/示例_文件模式.{json,npz,_面板.png}`
- ASR 自测：`输出/asr测试集/`（TTS 合成音频 + manifest + 评测结果）

**未上传（体积大或可重建）**：`输出/prediction_emotion.npy`（777 MB，用 `生成评测文件.py` 重生成）、
`输出/预测_条件均值.npy`（39 MB）、`缓存/train_X.npy` 等四个大缓存、`缓存/whisper_*`（自动下载）、`依赖/`（pip 安装）、官方数据集。

## 脚本分组

| 分组 | 脚本 |
|---|---|
| 数据与特征 | `路径常量.py` `读取数据.py` `数据缓存.py` `特征对齐.py` `三路编码.py` `多模态融合.py` |
| 模型与状态 | `状态预测模型.py` `状态输出.py` `矛盾检测.py` `意愿判断.py` |
| 生成与评测 | `生成评测文件.py` `官方指标自评.py` `运行全部.py` `快速评测.py` `对比基线.py` `诊断基准.py` `诊断2.py` `调优候选.py` `实验1~5.py` |
| 现场演示 | `代理校准.py` `实时演示.py` `话术引擎.py` `台词模型.py` |
| 语音识别 | `语音识别服务.py` `识别评测.py` |
