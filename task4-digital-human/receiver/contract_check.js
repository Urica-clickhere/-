// 任务四 v1.1 静态契约自检
// 运行：node task4-digital-human/receiver/contract_check.js
"use strict";

const fs = require("fs");
const path = require("path");
const vm = require("vm");
const dir = __dirname;

const cfgSrc = fs.readFileSync(path.join(dir, "config.js"), "utf8");
const sandbox = { window: {} };
vm.runInNewContext(cfgSrc, sandbox);
const cfg = sandbox.window.A22_RECEIVER_CONFIG;
if (!cfg) throw new Error("config.js 未挂载 window.A22_RECEIVER_CONFIG");

const want = ["family", "joy", "listen", "wait", "privacy"].sort();
const got = Object.keys(cfg.INTENT_EXPRESSION).sort();
if (JSON.stringify(want) !== JSON.stringify(got)) {
  throw new Error("INTENT_EXPRESSION 闭集不符: " + got.join(","));
}

const rxSrc = fs.readFileSync(path.join(dir, "receiver.js"), "utf8");
if (/intent\s*===?\s*["']normal["']/.test(rxSrc)) {
  throw new Error("receiver.js 不得出现 intent=normal");
}
if (!/catch \(error\) \{\s*\/\/ 422\/503/.test(rxSrc)) {
  throw new Error("取音失败必须 resolve，不得 rethrow 阻塞 resume");
}
if (!/data\.turn_id/.test(rxSrc)) {
  throw new Error("receiver.js 须透传 turn_id");
}
if (!/case "proactive"/.test(rxSrc)) {
  throw new Error("receiver.js 须处理 WS event=proactive（主动陪护）");
}
if (!/normalizeExpression/.test(rxSrc) || !/mouth_open_envelope/.test(rxSrc)) {
  throw new Error("receiver.js 须校验 live2d_expression 并消费 mouth_open_envelope");
}

const appSrc = fs.readFileSync(path.join(dir, "app.js"), "utf8");
if (!/return\s+(?:new\s+)?Promise/.test(appSrc)) {
  throw new Error("app.js playVoice 必须返回 Promise");
}
if (!/payload\.turn_id/.test(appSrc)) {
  throw new Error("app.js 元数据区须显示 turn_id");
}
if (!/mouthOpenEnvelope/.test(appSrc) || !/sampleEnvelope/.test(appSrc)) {
  throw new Error("app.js 须按播放进度插值 mouthOpenEnvelope 驱动口型");
}

// 成员三 avatar.py 副本一致性（存在时才检查）
const avatarPath = path.resolve(dir, "../../member3/intervention_service/avatar.py");
let synced = "未检查（成员三目录不在同级）";
if (fs.existsSync(avatarPath)) {
  const py = fs.readFileSync(avatarPath, "utf8");
  const lines = py.split(/\r?\n/);
  for (const rule of cfg.EMOTION_RULES) {
    const row = lines.find((l) => l.includes('"' + rule.expression + '"') && l.includes("("));
    if (!row) continue;
    for (const kw of rule.keywords) {
      if (!row.includes('"' + kw + '"')) {
        throw new Error("avatar.py 副本缺少关键词 " + kw + " (" + rule.expression + ")");
      }
    }
  }
  synced = "通过";
}

console.log("OK: intent 闭集 5 项、无 normal、Promise 与 422 resolve、drive 消费与 proactive 契约通过；表情副本一致性=" + synced);
