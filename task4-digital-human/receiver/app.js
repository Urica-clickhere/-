"use strict";

const MODEL_URL = "../runtime/izumi_illust.model3.json";
const liveMode = location.pathname === "/live";
const sunMouth = document.getElementById("sunMouth");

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
let activeDrive = null; // 当前播放轮次的成员三驱动：{ envelope: number[], durationMs: number|null }

function setStatus(text, type = "") {
  status.textContent = text;
  status.className = "status" + (type ? " " + type : "");
}

function showError(message) {
  loading.hidden = false;
  if (liveMode) {
    document.getElementById("avatarNote").textContent = "小禾 · 语音模式";
    return;
  }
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
    if (!liveMode) {
      setStatus("模型已就绪", "ready");
      playButton.disabled = false;
    }
  } catch (error) {
    console.error(error);
    const detail = error && error.message ? error.message : String(error);
    showError("模型加载失败：" + detail + "\n请确认通过本地 HTTP 服务打开，runtime 文件夹完整，且渲染库版本与模型匹配。");
  }
}

function closeMouth() {
  previousMouth = 0;
  if (sunMouth) sunMouth.setAttribute("d", "M81 98q9 11 18 0");
  if (!model) return;
  model.internalModel.coreModel.setParameterValueById("PARAM_MOUTH_OPEN_Y", 0);
}

function sampleEnvelope(envelope, progress) {
  const clamped = Math.min(1, Math.max(0, progress));
  const position = clamped * (envelope.length - 1);
  const index = Math.floor(position);
  const next = Math.min(envelope.length - 1, index + 1);
  const ratio = position - index;
  return envelope[index] * (1 - ratio) + envelope[next] * ratio;
}

function updateMouth() {
  // 成员三驱动：存在 mouth_open_envelope 时按 WAV 播放进度插值，不再跑 Web Audio RMS。
  if (activeDrive && Array.isArray(activeDrive.envelope) && activeDrive.envelope.length >= 2) {
    let progress = 0;
    if (Number.isFinite(audio.duration) && audio.duration > 0) {
      progress = audio.currentTime / audio.duration;
    } else if (activeDrive.durationMs) {
      progress = (audio.currentTime * 1000) / activeDrive.durationMs;
    }
    const target = sampleEnvelope(activeDrive.envelope, progress);
    const smoothed = previousMouth * 0.35 + target * 0.65;
    previousMouth = smoothed;
    if (model) {
      model.internalModel.coreModel.setParameterValueById("PARAM_MOUTH_OPEN_Y", smoothed);
    } else if (sunMouth) {
      sunMouth.setAttribute("d", "M81 98q9 " + (11 + 22 * smoothed) + " 18 0");
    }
    animationFrame = requestAnimationFrame(updateMouth);
    return;
  }
  if (!analyser) return;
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
  if (model) {
    model.internalModel.coreModel.setParameterValueById("PARAM_MOUTH_OPEN_Y", smoothed);
  } else if (sunMouth) {
    sunMouth.setAttribute("d", "M81 98q9 " + (11 + 22 * smoothed) + " 18 0");
  }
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

let stopPlayback = null;

// play() 只表示开始播放。直到 ended、取消或失败，调用方都应保持暂停收音。
// drive 可选：{ envelope, durationMs }，来自成员三 mouth_open_envelope；缺省走 RMS。
function playVoice(src, signal, drive = null) {
  stopPlayback?.();
  if (signal?.aborted) return;
  const envelope = drive && Array.isArray(drive.envelope) && drive.envelope.length >= 2
    ? drive.envelope
    : null;
  const driveDurationMs = drive && Number.isFinite(drive.durationMs) && drive.durationMs > 0
    ? drive.durationMs
    : null;
  return new Promise((resolve) => {
    const stop = () => finish("朗读已停止");
    const ended = () => finish("朗读结束", "ready");
    const failed = () => finish("朗读失败，已保留文字", "error");
    function finish(message, type) {
      if (stopPlayback !== stop) return;
      stopPlayback = null;
      signal?.removeEventListener("abort", stop);
      audio.removeEventListener("ended", ended);
      audio.removeEventListener("error", failed);
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
      cancelAnimationFrame(animationFrame);
      stopButton.disabled = true;
      if (playButton) playButton.disabled = !model;
      setStatus(message, type);
      activeDrive = null;
      resolve();
      closeMouth();
    }
    stopPlayback = stop;
    stopButton.disabled = false;
    if (playButton) playButton.disabled = true;
    signal?.addEventListener("abort", stop, { once: true });
    audio.addEventListener("ended", ended);
    audio.addEventListener("error", failed);
    async function start() {
      if (model || (sunMouth && window.AudioContext)) await prepareAudio();
      if (stopPlayback !== stop) return;
      activeDrive = envelope ? { envelope, durationMs: driveDurationMs } : null;
      audio.src = src;
      await audio.play();
      if (stopPlayback !== stop) return;
      setStatus("正在说话…", "ready");
      updateMouth();
    }
    start().catch(failed);
  });
}

if (!liveMode) {
  playButton.addEventListener("click", () => playVoice(voiceSelect.value));
  stopButton.addEventListener("click", () => stopPlayback?.());
  voiceSelect.addEventListener("change", () => stopPlayback?.());
}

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
  stopPlayback?.();
});

/* ---------- 与接收接口层对接（新增，M1 主体逻辑不变） ---------- */

const replyTextEl = document.getElementById("reply-text");
const metaEl = document.getElementById("reply-meta");

// 接收层状态回调
window.A22Receiver.onStatus = (text, type) => setStatus(text, type);

// 收到队友 reply 后的统一处理：显示文本 + 切表情 + 播放 WAV 驱动口型
window.A22Receiver.onReply = async (payload, signal) => {
  if (replyTextEl) replyTextEl.textContent = payload.text || "";
  if (metaEl) {
    const bits = [
      "session=" + (payload.session_id || "-"),
      "turn=" + (payload.turn_id || "-"),
      "intent=" + (payload.intent || "-"),
      "risk=" + JSON.stringify(payload.risk || []),
      "source=" + (payload.source || "-"),
      "expr=" + (payload.expressionSource === "member3" ? "drive" : "local"),
      payload.mouthOpenEnvelope ? "口型=drive" : "口型=local",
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
      // 表情资源缺失不应阻塞朗读。
      Promise.resolve().then(() => model.expression(payload.expression)).catch(() => {});
    }
  }

  // 播放队友音频并驱动口型；隐私/等待不朗读。
  // 成员三驱动带 mouth_open_envelope 时按包络驱动口型，否则保留 Web Audio RMS。
  if (payload.speakable && payload.audioUrl) {
    const drive = payload.mouthOpenEnvelope
      ? { envelope: payload.mouthOpenEnvelope, durationMs: payload.driveDurationMs }
      : null;
    await playVoice(payload.audioUrl, signal, drive);
  }
};

async function initLiveModel() {
  // 真实语音页不加载第三方远程脚本。模型和渲染库可由部署者本地提供。
  try {
    const result = await fetch(MODEL_URL, { method: "HEAD" });
    if (!result.ok) return showError();
    for (const name of ["live2dcubismcore.min.js", "pixi.min.js", "cubism4.min.js"]) {
      await new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = "/runtime/vendor/" + name;
        script.onload = resolve;
        script.onerror = reject;
        document.head.appendChild(script);
      });
    }
    await loadModel();
  } catch {
    showError();
  }
}

if (liveMode) {
  void initLiveModel();
} else {
  loadModel();
  window.A22Receiver.connect();
}
