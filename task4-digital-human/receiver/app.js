"use strict";

const MODEL_URL = "../runtime/izumi_illust.model3.json";

// 模型定位微调（改完刷新页面即可生效）：
//   MODEL_SCALE  人物大小，越大越大；想让腰部平切藏到底边外可调到 1.05~1.12
//   MODEL_Y_SHIFT 上下微调，正数是往下压、负数是往上提，单位像素
const MODEL_SCALE = 1.0;
const MODEL_Y_SHIFT = 0;

const canvas = document.getElementById("live2d");
const loading = document.getElementById("loading");
const status = document.getElementById("status");
const playButton = document.getElementById("play");
const stopButton = document.getElementById("stop");
const voiceSelect = document.getElementById("voice");
const audio = document.getElementById("audio");

let model = null;
let audioContext = null;
let analyser = null;
let sourceNode = null;
let animationFrame = 0;
let previousMouth = 0;
let currentExpression = "Normal.exp3.json";
let originalModelUpdate = null;

function setStatus(text, type = "") {
  status.textContent = text;
  status.className = "status" + (type ? " " + type : "");
}

function showError(message) {
  loading.hidden = false;
  loading.textContent = message;
  setStatus("加载失败", "error");
}

// 泉自带表情幅度较小，这里叠加一组更明显的参数，便于演示时看清状态差异。
const EXPRESSION_BOOSTS = {
  "Normal.exp3.json": {},
  "Smile.exp3.json": {
    "PARAM_EYE_L_SMILE": 1,
    "PARAM_EYE_R_SMILE": 1,
    "PARAM_EYE_L_OPEN": 0.45,
    "PARAM_EYE_R_OPEN": 0.45,
    "PARAM_MOUTH_FORM": 0.9
  },
  "Sad.exp3.json": {
    "PARAM_EYE_L_OPEN": 0.45,
    "PARAM_EYE_R_OPEN": 0.45,
    "PARAM_BROW_L_Y": -0.9,
    "PARAM_BROW_R_Y": -0.9,
    "PARAM_MOUTH_FORM": -0.9
  },
  "Surprised.exp3.json": {
    "PARAM_EYE_L_OPEN": 1,
    "PARAM_EYE_R_OPEN": 1,
    "PARAM_BROW_L_Y": 1,
    "PARAM_BROW_R_Y": 1,
    "PARAM_MOUTH_OPEN_Y": 0.55
  },
  "Blushing.exp3.json": {
    "PARAM_EYE_L_SMILE": 0.8,
    "PARAM_EYE_R_SMILE": 0.8,
    "PARAM_EYE_L_OPEN": 0.4,
    "PARAM_EYE_R_OPEN": 0.4,
    "PARAM_MOUTH_FORM": 0.6
  },
  "Angry.exp3.json": {
    "PARAM_EYE_L_OPEN": 0.75,
    "PARAM_EYE_R_OPEN": 0.75,
    "PARAM_BROW_L_Y": -1,
    "PARAM_BROW_R_Y": -1,
    "PARAM_MOUTH_FORM": -0.7
  }
};

const EXPRESSION_PARAMS = [
  "PARAM_EYE_L_OPEN",
  "PARAM_EYE_R_OPEN",
  "PARAM_EYE_L_SMILE",
  "PARAM_EYE_R_SMILE",
  "PARAM_BROW_L_Y",
  "PARAM_BROW_R_Y",
  "PARAM_MOUTH_FORM"
];

function applyExpressionBoost() {
  if (!model) return;
  const coreModel = model.internalModel.coreModel;
  const values = EXPRESSION_BOOSTS[currentExpression] || {};

  EXPRESSION_PARAMS.forEach((parameterId) => {
    if (!Object.prototype.hasOwnProperty.call(values, parameterId)) return;
    if (coreModel.getParameterIndex(parameterId) < 0) return;
    coreModel.setParameterValueById(parameterId, values[parameterId]);
  });
}

async function loadModel() {
  if (!window.PIXI || !PIXI.live2d) {
    showError("Live2D 渲染库未加载。请检查网络后刷新页面。");
    return;
  }

  try {
    const app = new PIXI.Application({
      view: canvas,
      autoStart: true,
      resizeTo: canvas.parentElement,
      backgroundAlpha: 0,
      antialias: true,
      resolution: Math.min(window.devicePixelRatio || 1, 2),
      autoDensity: true
    });

    model = await PIXI.live2d.Live2DModel.from(MODEL_URL, {
      autoInteract: false,
      idleMotionGroup: "__disabled__"
    });
    app.stage.addChild(model);

    // 泉模型的 Idle 动作自带 wav，加载后主动停止，避免自动播放与手动语音重叠。
    const motionManager = model.internalModel && model.internalModel.motionManager;
    if (motionManager) {
      if (motionManager.currentAudio) {
        motionManager.currentAudio.pause();
        motionManager.currentAudio.currentTime = 0;
      }
      motionManager.stopAllMotions();
      motionManager.startRandomMotion = async () => false;
      motionManager.startMotion = async () => false;
    }

    const fit = () => {
      if (!model) return;
      const scale = Math.min(app.screen.width / model.width, app.screen.height / model.height);
      model.scale.set(scale * MODEL_SCALE);
      // 锚点放在底部中心，把人物底边对齐到舞台底边（略微下压 6px 盖住接缝），
      // 这样半身模型不会再腰斩悬在背景中间。
      model.anchor.set(0.5, 1);
      model.position.set(app.screen.width / 2, app.screen.height + 6 + MODEL_Y_SHIFT);
    };

    originalModelUpdate = model.update.bind(model);
    model.update = (delta) => {
      originalModelUpdate(delta);
      applyExpressionBoost();
    };

    fit();
    window.addEventListener("resize", fit);

    loading.hidden = true;
    setStatus("模型已就绪", "ready");
    playButton.disabled = false;
  } catch (error) {
    console.error(error);
    const detail = error && error.message ? error.message : String(error);
    showError("模型加载失败：" + detail + "\n请确认通过本地 HTTP 服务打开，runtime 文件夹完整，且渲染库版本与模型匹配。");
  }
}

function closeMouth() {
  if (!model) return;
  previousMouth = 0;
  const parameter = model.internalModel.coreModel.getParameterValueById("PARAM_MOUTH_OPEN_Y");
  model.internalModel.coreModel.setParameterValueById("PARAM_MOUTH_OPEN_Y", Math.max(0, parameter));
}

function updateMouth() {
  if (!model || !analyser) return;
  const samples = new Uint8Array(analyser.fftSize);
  analyser.getByteTimeDomainData(samples);

  let sum = 0;
  for (const sample of samples) {
    const value = (sample - 128) / 128;
    sum += value * value;
  }

  const rms = Math.sqrt(sum / samples.length);
  const target = Math.min(1, rms * 5.5);
  const smoothed = previousMouth * 0.45 + target * 0.55;
  previousMouth = smoothed;
  model.internalModel.coreModel.setParameterValueById("PARAM_MOUTH_OPEN_Y", smoothed);
  animationFrame = requestAnimationFrame(updateMouth);
}

async function prepareAudio() {
  if (!audioContext) {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) throw new Error("浏览器不支持 Web Audio");
    audioContext = new AudioContextClass();
    sourceNode = audioContext.createMediaElementSource(audio);
    analyser = audioContext.createAnalyser();
    analyser.fftSize = 1024;
    analyser.smoothingTimeConstant = 0.65;
    sourceNode.connect(analyser);
    analyser.connect(audioContext.destination);
  }
  if (audioContext.state === "suspended") await audioContext.resume();
}

async function playVoice(src) {
  if (!model) return;
  stopButton.disabled = false;
  playButton.disabled = true;

  try {
    await prepareAudio();
    // 传入 WAV URL 则播放队友音频；否则回退到下拉框选中的示例音频（M1 原行为）。
    audio.src = src || voiceSelect.value;
    audio.currentTime = 0;
    await audio.play();
    setStatus("正在说话…", "ready");
    cancelAnimationFrame(animationFrame);
    updateMouth();
  } catch (error) {
    console.error(error);
    setStatus("语音播放失败", "error");
    playButton.disabled = false;
    stopButton.disabled = true;
  }
}

function stopVoice() {
  audio.pause();
  audio.currentTime = 0;
  cancelAnimationFrame(animationFrame);
  closeMouth();
  playButton.disabled = !model;
  stopButton.disabled = true;
  if (model) setStatus("模型已就绪", "ready");
}

audio.addEventListener("ended", () => {
  cancelAnimationFrame(animationFrame);
  closeMouth();
  playButton.disabled = false;
  stopButton.disabled = true;
  if (model) setStatus("模型已就绪", "ready");
});

audio.addEventListener("error", () => {
  if (!audio.src) return;
  stopVoice();
  setStatus("找不到示例语音", "error");
});

// 注意：不能直接把 playVoice 绑成事件监听器——click 事件对象会被当成 src 传入，
// 导致 audio.src 变成非法的事件对象。用无参包装，让它回退到下拉框选中的示例语音。
playButton.addEventListener("click", () => playVoice());
stopButton.addEventListener("click", stopVoice);
voiceSelect.addEventListener("change", stopVoice);

document.querySelectorAll("[data-expression]").forEach((button) => {
  button.addEventListener("click", async () => {
    if (!model) return;
    const expressionName = button.dataset.expression;
    currentExpression = expressionName;
    try {
      const success = await model.expression(expressionName);
      if (success) {
        setStatus("表情：" + button.textContent, "ready");
      } else {
        const names = model.internalModel.motionManager.expressionManager
          .definitions.map((item) => item.Name).join("、");
        console.log("可用表情：", names);
        setStatus("表情切换失败，可用表情：" + names, "error");
      }
    } catch (error) {
      console.error(error);
      setStatus("该表情设置失败", "error");
    }
  });
});

window.addEventListener("pagehide", () => {
  cancelAnimationFrame(animationFrame);
  audio.pause();
});

/* ---------- 与接收接口层对接（新增，M1 主体逻辑不变） ---------- */

const replyTextEl = document.getElementById("reply-text");
const metaEl = document.getElementById("reply-meta");

// 接收层状态回调
window.A22Receiver.onStatus = (text, type) => setStatus(text, type);

// 收到队友 reply 后的统一处理：显示文本 + 切表情 + 播放 WAV 驱动口型
window.A22Receiver.onReply = async (payload) => {
  if (replyTextEl) replyTextEl.textContent = payload.text || "";
  if (metaEl) {
    const bits = [
      "intent=" + (payload.intent || "-"),
      "risk=" + JSON.stringify(payload.risk || []),
      "source=" + (payload.source || "-"),
      payload.speakable ? "可朗读" : "不朗读"
    ];
    metaEl.textContent = bits.join("  ·  ");
  }

  // 切换表情（用 M1 已有的表情按钮逻辑）
  if (payload.expression) {
    const btn = document.querySelector('[data-expression="' + payload.expression + '"]');
    if (btn) btn.click();
    else if (model) {
      currentExpression = payload.expression;
      try { await model.expression(payload.expression); } catch (e) { console.warn(e); }
    }
  }

  // 播放队友音频并驱动口型；隐私/等待不朗读
  if (payload.speakable && payload.audioUrl) {
    await playVoice(payload.audioUrl);
  }
};

loadModel();

// 连接 mock 队友服务（接收层）
if (window.A22Receiver) window.A22Receiver.connect();
