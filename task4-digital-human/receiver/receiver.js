"use strict";

/* 任务四 · 接收接口层
 *
 * 职责：把"队友的输出"翻译成"数字人的动作"。
 *   1. 连接 WS /ws/voice，接收 endpoint / reply / no_speech / error 事件
 *   2. 判断朗读门禁：intent=privacy 或 risk 非空 或 intent=wait → 不朗读
 *   3. 调 POST /dialogue 拿 reply（文字链路），调 POST /speak 拿 WAV
 *   4. 把 {reply 文本, WAV URL, 表情} 交给 app.js 播放并驱动口型
 *
 * 实际语音由采集页通过 presentReply 交付，同一轮播完后 Promise 才结束。
 */

const cfg = window.A22_RECEIVER_CONFIG;
const BASE = cfg.API_BASE;

function apiUrl(path) {
  return BASE ? BASE + path : path;
}

function wsUrl() {
  if (cfg.WS_URL) return cfg.WS_URL;
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  return `${scheme}//${location.host}/ws/voice?events=1&session_id=${encodeURIComponent(cfg.SESSION_ID)}&slow=1`;
}

const Receiver = {
  socket: null,
  onReply: null,      // 由 app.js 注入：收到可朗读回复时的回调
  onStatus: null,     // 状态回调
  lastResult: null,   // 最近一次 reply 结果（调试用）

  connect() {
    try {
      this.socket = new WebSocket(wsUrl());
      this.socket.addEventListener("open", () => {
        this._status("已连接队友服务（模拟）", "ready");
      });
      this.socket.addEventListener("message", (event) => {
        let data;
        try { data = JSON.parse(event.data); } catch { return; }
        this._handleEvent(data);
      });
      this.socket.addEventListener("close", () => {
        this._status("连接已断开", "error");
      });
      this.socket.addEventListener("error", () => {
        this._status("连接失败，请确认 mock 服务已启动", "error");
      });
    } catch (error) {
      this._status("WS 连接异常：" + error.message, "error");
    }
  },

  _status(text, type) {
    if (this.onStatus) this.onStatus(text, type);
  },

  _handleEvent(data) {
    switch (data.event) {
      case "pending":
        this._status("队友还在听，等待中…", "ready");
        break;
      case "endpoint":
        this._status("队友已说完，准备接收回复…", "ready");
        break;
      case "reply":
        this.lastResult = data;
        this._onReplyData(data);
        break;
      case "proactive":
        // 成员三主动陪护：成员五 /ws/capture 推送 event=proactive，复用同一条播报链路。
        this.lastResult = data;
        this._status("收到主动关怀，正在准备播报…", "ready");
        this._onReplyData(data);
        break;
      case "no_speech":
        this._status("未检测到语音", "error");
        break;
      case "error":
        this._status("队友服务异常：" + (data.code || ""), "error");
        break;
      default:
        break;
    }
  },

  // 从 reply 数据里决定表情（优先 intent，其次关键词）
  chooseExpression(data) {
    if (cfg.INTENT_EXPRESSION[data.intent]) {
      return cfg.INTENT_EXPRESSION[data.intent];
    }
    const text = data.reply || "";
    for (const rule of cfg.EMOTION_RULES) {
      if (rule.keywords.some((word) => text.includes(word))) return rule.expression;
    }
    return "Normal.exp3.json";
  },

  // 成员三 drive.live2d_expression 只接受合法 .exp3.json 文件名；否则回退本地推导。
  normalizeExpression(name) {
    return typeof name === "string" && /^[A-Za-z0-9_]+\.exp3\.json$/.test(name) ? name : null;
  },

  // 成员三 mouth_open_envelope：0-1 音量包络数组，长度不足 2 时忽略。
  readMouthEnvelope(drive) {
    if (!drive || !Array.isArray(drive.mouth_open_envelope)) return null;
    const values = drive.mouth_open_envelope
      .filter((value) => typeof value === "number" && Number.isFinite(value))
      .map((value) => Math.min(1, Math.max(0, value)));
    return values.length >= 2 ? values : null;
  },

  // 朗读门禁：与队友前端 static/index.html:329-338 一致
  canSpeak(data) {
    const guarded = data.intent === "privacy" || !Array.isArray(data.risk) || data.risk.length > 0;
    const wait = data.intent === "wait";
    return !guarded && !wait;
  },

  async presentReply(data, signal) {
    if (signal?.aborted) return;
    this._status("正在准备回复…", "ready");
    await this._onReplyData(data, signal);
  },

  async _onReplyData(data, signal) {
    // 成员三驱动优先：payload.drive 存在时消费 live2d_expression / speakable /
    // mouth_open_envelope / duration_ms，关闭本地表情推导；无 drive 时保持 v1.1 本地推导。
    const drive = data.drive && typeof data.drive === "object" ? data.drive : null;
    const driveExpression = drive ? this.normalizeExpression(drive.live2d_expression) : null;
    const expression = driveExpression || this.chooseExpression(data);
    const mouthOpenEnvelope = this.readMouthEnvelope(drive);
    const driveDurationMs = drive && Number.isFinite(drive.duration_ms) && drive.duration_ms > 0
      ? drive.duration_ms
      : null;
    const speakable = this.canSpeak(data) && (drive ? drive.speakable !== false : true);
    const payload = {
      session_id: data.session_id || cfg.SESSION_ID,
      turn_id: data.turn_id || null,
      text: data.reply,
      intent: data.intent,
      risk: data.risk,
      source: data.source,
      expression,
      expressionSource: driveExpression ? "member3" : "local",
      speakable,
      drive,
      mouthOpenEnvelope,
      driveDurationMs,
      audioUrl: null
    };

    if (payload.speakable) {
      try {
        if (typeof data.audio_wav_base64 === "string" && data.audio_wav_base64) {
          // 主动陪护 WAV 由成员二合成、经成员三/五透传，走同一播放与口型链路。
          const bin = atob(data.audio_wav_base64);
          const bytes = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
          payload.audioUrl = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
        } else {
          payload.audioUrl = await this.fetchSpeech(data.reply, signal);
        }
      } catch (error) {
        // 422/503/中断均不 rethrow，Promise 必须 resolve，交给成员五 resume
        this._status("音频获取失败，仅显示文字", "error");
      }
    } else {
      this._status("该回复不朗读（隐私/等待）", "ready");
    }

    try {
      if (!signal?.aborted && this.onReply) await this.onReply(payload, signal);
    } finally {
      if (payload.audioUrl) URL.revokeObjectURL(payload.audioUrl);
    }
  },

  // 文字链路：POST /dialogue → 拿 reply 结果（与 WS 的 reply 事件同结构）
  async sendText(text, scenario) {
    const body = { text, session_id: cfg.SESSION_ID };
    if (scenario) body.scenario = scenario;   // mock 专用字段；真实服务会忽略
    const response = await fetch(apiUrl("/dialogue"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      cache: "no-store"
    });
    if (!response.ok) throw new Error("对话接口返回 " + response.status);
    const data = await response.json();
    this.lastResult = data;
    await this._onReplyData(data);
  },

  // POST /speak → audio/wav → blob URL
  async fetchSpeech(text, signal) {
    // 真实会话只使用当前采集服务的同源代理。
    const response = await fetch(signal ? "/speak" : apiUrl("/speak"), {
      signal,
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      cache: "no-store"
    });
    if (!response.ok) throw new Error("TTS 接口返回 " + response.status);
    const type = response.headers.get("content-type") || "";
    if (!/^audio\/wav\b/i.test(type)) throw new Error("TTS 未返回 WAV");
    const blob = await response.blob();
    return URL.createObjectURL(blob);
  },

  // 触发 mock 端推送事件（仅 mock 支持；真实服务由用户语音触发）
  trigger(eventName = "trigger") {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) {
      this._status("WS 未连接，无法触发", "error");
      return;
    }
    this.socket.send(eventName);
  }
};

window.A22Receiver = Receiver;
