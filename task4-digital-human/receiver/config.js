// API_BASE 和 WS_URL 仅供独立模拟页面使用，/live 复用采集页的连接。
window.A22_RECEIVER_CONFIG = {
  // "" 表示同源（由 mock_teammate.py 托管，默认 8765）。
  API_BASE: "",

  // 模拟 WS 地址，同源时自动推导；仅独立模拟页使用，真实 /live 不直连成员二。
  WS_URL: "",

  SESSION_ID: "dh-" + Math.random().toString(36).slice(2, 10),

  // v1.1 表情规则唯一真相源：成员三 avatar.py 为副本，须以契约测试断言一致。
  // INTENT_EXPRESSION 键集合 = {family, joy, listen, wait, privacy}，不含 normal。
  EMOTION_RULES: [
    { expression: "Smile.exp3.json", keywords: ["高兴", "开心", "好消息", "快乐", "不错"] },
    { expression: "Sad.exp3.json", keywords: ["难过", "孤单", "孤独", "想家人", "惦记", "牵挂", "想念", "孩子"] },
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
