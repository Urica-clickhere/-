// 任务四 · 成员三 drive 消费动态自检（无第三方依赖，Node 18+）
// 运行：node task4-digital-human/receiver/drive_check.js
"use strict";

const fs = require("fs");
const path = require("path");
const vm = require("vm");
const dir = __dirname;

const cfgBox = { window: {} };
vm.runInNewContext(fs.readFileSync(path.join(dir, "config.js"), "utf8"), cfgBox);
const cfg = cfgBox.window.A22_RECEIVER_CONFIG;
const rxSrc = fs.readFileSync(path.join(dir, "receiver.js"), "utf8");

function makeReceiver() {
  let lastPayload = null;
  const sandbox = {
    window: { A22_RECEIVER_CONFIG: cfg },
    location: { protocol: "http:", host: "127.0.0.1:8766", pathname: "/" },
    URL: { createObjectURL: () => "blob:test", revokeObjectURL: () => {} },
    Blob: class Blob {},
    atob: (text) => Buffer.from(text, "base64").toString("binary"),
    fetch: async () => {
      throw new Error("模拟 /speak 失败：本测试不发起网络请求");
    },
    console,
  };
  vm.runInNewContext(rxSrc, sandbox);
  const receiver = sandbox.window.A22Receiver;
  receiver.onStatus = () => {};
  receiver.onReply = async (payload) => {
    lastPayload = payload;
  };
  return {
    receiver,
    get payload() {
      return lastPayload;
    },
  };
}

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

(async () => {
  // 1. drive 有效：表情/门禁/口型包络/时长全部来自成员三，关闭本地推导
  const withDrive = makeReceiver();
  await withDrive.receiver._onReplyData({
    session_id: "s1",
    turn_id: "t1",
    reply: "听您这么说，我也有些担心。",
    intent: "listen",
    risk: [],
    source: "member3",
    drive: {
      live2d_expression: "Sad.exp3.json",
      speakable: true,
      duration_ms: 2400,
      mouth_open_envelope: [0, 0.2, 0.8, 1, 0.5, 0.1],
    },
    audio_wav_base64: "UklGRg==",
  });
  const p1 = withDrive.payload;
  assert(p1, "drive 用例未触发 onReply");
  assert(p1.expression === "Sad.exp3.json", "未消费 drive.live2d_expression: " + p1.expression);
  assert(p1.expressionSource === "member3", "expressionSource 应为 member3");
  assert(p1.speakable === true, "drive.speakable=true 应可朗读");
  assert(
    Array.isArray(p1.mouthOpenEnvelope) && p1.mouthOpenEnvelope.length === 6,
    "未消费 drive.mouth_open_envelope"
  );
  assert(p1.driveDurationMs === 2400, "未消费 drive.duration_ms");

  // 2. 抽象表情名/非法文件名不得当 Live2D 表情：回退本地推导（family → Sad）
  const badExpr = makeReceiver();
  await badExpr.receiver._onReplyData({
    reply: "我在呢",
    intent: "family",
    risk: [],
    source: "member3",
    drive: { live2d_expression: "caring", speakable: true },
  });
  assert(badExpr.payload.expression === "Sad.exp3.json", "非法表情名未回退本地推导");
  assert(badExpr.payload.expressionSource === "local", "回退后 expressionSource 应为 local");
  assert(badExpr.payload.mouthOpenEnvelope === null, "无包络时应为 null");

  // 3. 无 drive（v1.1 基础 reply）：本地推导保持旧行为
  const localCase = makeReceiver();
  await localCase.receiver._onReplyData({
    reply: "今天真开心",
    intent: "joy",
    risk: [],
    source: "rule",
  });
  assert(localCase.payload.expression === "Smile.exp3.json", "无 drive 时本地表情推导改变");
  assert(localCase.payload.expressionSource === "local", "无 drive 应标 local");

  // 4. 门禁不可被 drive.speakable 绕过
  const guardCase = makeReceiver();
  await guardCase.receiver._onReplyData({
    reply: "先别急着操作",
    intent: "privacy",
    risk: ["credential"],
    source: "rule",
    drive: { live2d_expression: "Normal.exp3.json", speakable: true },
  });
  assert(guardCase.payload.speakable === false, "privacy/risk 门禁被 drive 绕过");

  // 5. WS event=proactive 复用统一播报入口
  const proactiveCase = makeReceiver();
  proactiveCase.receiver._handleEvent({
    event: "proactive",
    reply: "我在这儿呢",
    intent: "listen",
    risk: [],
    source: "member3",
    drive: { live2d_expression: "Sad.exp3.json", speakable: false },
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert(
    proactiveCase.payload && proactiveCase.payload.text === "我在这儿呢",
    "event=proactive 未进入 onReply"
  );
  assert(
    proactiveCase.payload.expression === "Sad.exp3.json",
    "proactive 未消费 drive.live2d_expression"
  );

  console.log("OK: 成员三 drive 消费 5 项通过（表情/包络/回退/门禁/主动陪护事件）");
})().catch((error) => {
  console.error("FAIL:", error.message);
  process.exitCode = 1;
});
