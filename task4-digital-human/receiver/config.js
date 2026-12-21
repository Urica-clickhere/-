// 接收端配置。切换回队友真实服务时，只改这里的 API_BASE 和 WS_URL 即可。
window.A22_RECEIVER_CONFIG = {
  // "" 表示同源（由 mock_teammate.py 托管，默认 8765）。
  // 接真实队友服务时改成 "http://127.0.0.1:8765"。
  API_BASE: "",

  // WS 地址。同源时自动推导；接真实服务时填 "ws://127.0.0.1:8765/ws/voice"。
  WS_URL: "",

  SESSION_ID: "dh-" + Math.random().toString(36).slice(2, 10),

  // 表情关键词规则（临时方案，成员1情绪接口未接入）
  EMOTION_RULES: [
    { expression: "Smile.exp3.json", keywords: ["高兴", "开心", "好消息", "快乐", "不错"] },
    { expression: "Sad.exp3.json", keywords: ["难过", "孤单", "孤独", "想家人", "惦记", "牵挂"] },
    { expression: "Surprised.exp3.json", keywords: ["惊讶", "没想到", "突然", "居然"] },
    { expression: "Blushing.exp3.json", keywords: ["谢谢", "害羞", "不好意思"] }
  ],

  INTENT_EXPRESSION: {
    family: "Sad.exp3.json",
    joy: "Smile.exp3.json",
    listen: "Normal.exp3.json",
    wait: "Normal.exp3.json",
    privacy: "Normal.exp3.json"
  }
};
