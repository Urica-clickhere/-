(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);

  const WARN = {
    clipping: '音量过大（削波），请离麦克风远一点',
    too_quiet: '近 1 秒音量很低（安静时正常；正在说话仍无变化请检查麦克风）',
    too_dark: '画面偏暗，请补充光线',
    too_bright: '画面过亮，请避免强光',
    blur: '画面模糊，请对准并保持稳定',
    no_face: '未检测到人脸（浏览器支持人脸检测时提示）',
  };

  const EVENTS = {
    pending: '检测到停顿，正在确认是否说完…',
    resumed: '请继续说',
    endpoint: '已检测到说完，等待回复（暂不转发音频）',
    no_speech: '未检测到有效语音',
    capture_resumed: '采集已恢复',
    error: '语音服务错误',
    proactive: '收到主动关怀',
  };

  let config = null;
  let sessionId = makeSession();
  let voice = null;
  let camera = null;
  let lastRecordingUrl = null;
  const live = location.pathname === '/live';
  let receiver = null;
  let pendingProactive = [];
  let liveAutoStarted = false;
  const MAX_PENDING_PROACTIVE = 4;

  async function initLive() {
    document.body.classList.add('live');
    document.title = '小禾 · 数字人语音对话';
    $('modeLink').href = '/capture';
    $('modeLink').textContent = '普通采集';
    $('avatarCard').hidden = false;
    $('voiceStart').disabled = true;
    try {
      await import('/avatar/config.js');
      await import('/avatar/receiver.js');
      await import('/avatar/app.js');
      receiver = window.A22Receiver;
    } catch {
      $('loading').textContent = '未找到数字人接收端，请检查 task4-digital-human/receiver 目录。';
      $('status').textContent = '可切换到普通采集';
    }
    updateVoiceButtons();
    void autoStartLive();
  }

  async function autoStartLive() {
    if (liveAutoStarted) return;
    liveAutoStarted = true;
    if (receiver) void startVoice(true);
    void startCamera();
  }

  function resumeAfterReply(s) {
    if (s === voice && s.paused && s.ws.readyState === WebSocket.OPEN) {
      s.ws.send('resume');
    }
  }

  async function presentReply(s, data, options = {}) {
    const proactive = !!options.proactive;
    if (!s || s.turn) return false;
    const turn = s.turn = new AbortController();
    // 超时先终止取音或播放，再恢复转发，避免声音进入下一轮。
    const timeout = setTimeout(() => turn.abort(), 90000);
    if (proactive) {
      s.proactiveMuted = true;
      for (const track of s.stream.getAudioTracks()) track.enabled = false;
    }
    $('stop').disabled = false;
    $('reply-text').textContent = data.reply || '';
    setVoiceStatus(
      proactive ? '小禾主动关怀播报中，暂停转发麦克风声音' : '小禾正在回复，暂停转发麦克风声音',
      'ok',
    );
    try {
      await receiver.presentReply(data, turn.signal);
    } catch (error) {
      $('status').textContent = turn.signal.aborted ? '朗读已停止' : '朗读失败，已保留文字';
    } finally {
      clearTimeout(timeout);
      if (voice === s && s.turn === turn) {
        s.turn = null;
        $('stop').disabled = true;
        if (proactive) {
          s.proactiveMuted = false;
          if (!s.paused) {
            for (const track of s.stream.getAudioTracks()) track.enabled = true;
          }
          drainProactive(s);
        } else {
          resumeAfterReply(s);
        }
      }
    }
    return true;
  }

  function rememberProactive(data) {
    if (pendingProactive.length >= MAX_PENDING_PROACTIVE) pendingProactive.shift();
    pendingProactive.push(data);
  }

  function drainProactive(s) {
    if (!live || !receiver || !pendingProactive.length) return;
    if (!s || !s.ws || s.ws.readyState !== WebSocket.OPEN) return;
    if (s.paused || s.turn || s.pending || s.proactiveMuted) return;
    const data = pendingProactive.shift();
    void presentReply(s, data, { proactive: true });
  }

  function handleProactiveEvent(data) {
    const text = typeof data.reply === 'string' ? data.reply : '';
    $('replyBox').textContent = text || '（空回复）';
    if (live) $('reply-text').textContent = text || '';
    logEvent('proactive' + (text ? '：' + text : ''));
    if (!live) {
      setVoiceStatus('收到主动关怀（普通采集页不播放）', 'ok');
      return;
    }
    if (!receiver) {
      setVoiceStatus('收到主动关怀，但数字人接收端未就绪', 'warn');
      return;
    }
    rememberProactive(data);
    if (pendingProactive.length > 1) logEvent('主动关怀已排队');
    drainProactive(voice);
  }

  function makeSession() {
    if (window.crypto && typeof window.crypto.randomUUID === 'function') {
      return window.crypto.randomUUID();
    }
    const bytes = new Uint8Array(16);
    if (window.crypto && typeof window.crypto.getRandomValues === 'function') {
      window.crypto.getRandomValues(bytes);
    } else {
      for (let i = 0; i < bytes.length; i++) bytes[i] = Math.floor(Math.random() * 256);
    }
    return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
  }

  function formatter(value, digits) {
    return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '-';
  }

  function percent(value) {
    return typeof value === 'number' && Number.isFinite(value)
      ? (value * 100).toFixed(1) + '%'
      : '-';
  }

  function warningText(warnings) {
    if (!Array.isArray(warnings) || warnings.length === 0) return '';
    return warnings.map((code) => WARN[code] || String(code)).join('；');
  }

  function setVoiceStatus(text, kind) {
    const el = $('voiceStatus');
    el.textContent = text;
    el.className = 'status' + (kind ? ' ' + kind : '');
  }

  function setCameraStatus(text, kind) {
    const el = $('cameraStatus');
    el.textContent = text;
    el.className = 'status' + (kind ? ' ' + kind : '');
  }

  function updateVoiceButtons() {
    const active = !!voice;
    $('voiceStart').disabled = active || (live && !receiver);
    $('voiceStop').disabled = !active;
    $('voiceFinish').disabled = !active || voice.paused;
    $('voiceResume').disabled = !active;
    $('voiceDevice').disabled = active;
  }

  function updateCameraButtons() {
    const active = !!camera;
    $('cameraStart').disabled = active;
    $('cameraStop').disabled = !active;
  }

  function logEvent(text) {
    const list = $('eventLog');
    const item = document.createElement('li');
    const stamp = new Date().toLocaleTimeString('zh-CN', { hour12: false });
    item.textContent = stamp + ' · ' + text;
    list.prepend(item);
    while (list.children.length > 8) list.removeChild(list.lastChild);
  }

  function renderAudio(audio) {
    if (!audio) return;
    $('audioRms').textContent = formatter(audio.rms_dbfs, 1);
    $('audioPeak').textContent = formatter(audio.peak, 3);
    $('audioClip').textContent = percent(audio.clipping_ratio);
    $('audioSilent').textContent = percent(audio.silent_ratio);
    $('audioFrames').textContent = String(audio.frames_sent ?? 0);
    $('audioInvalid').textContent = String(audio.invalid_frames ?? 0);
    $('voiceWarnings').textContent = warningText(audio.warnings);
  }

  function clearRecording() {
    if (lastRecordingUrl) {
      URL.revokeObjectURL(lastRecordingUrl);
      lastRecordingUrl = null;
    }
    const audio = $('turnAudio');
    audio.pause();
    audio.removeAttribute('src');
    audio.hidden = true;
    audio.load();
    $('turnSummary').textContent = '（还没有录音）';
    $('transcriptWrap').hidden = true;
    $('transcriptBox').textContent = '';
  }

  function finishTurn(s) {
    if (!s || !s.turnFrames || s.turnFrames.length === 0) return;
    const frames = s.turnFrames;
    s.turnFrames = [];
    const dataSize = frames.length * 640;
    const buffer = new ArrayBuffer(44 + dataSize);
    const view = new DataView(buffer);
    const write = (offset, value) => {
      for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
    };
    write(0, 'RIFF');
    view.setUint32(4, 36 + dataSize, true);
    write(8, 'WAVE');
    write(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, 16000, true);
    view.setUint32(28, 32000, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    write(36, 'data');
    view.setUint32(40, dataSize, true);
    const bytes = new Uint8Array(buffer, 44);
    let offset = 0;
    for (const frame of frames) {
      bytes.set(frame, offset);
      offset += frame.length;
    }
    if (lastRecordingUrl) URL.revokeObjectURL(lastRecordingUrl);
    lastRecordingUrl = URL.createObjectURL(new Blob([buffer], { type: 'audio/wav' }));
    const audio = $('turnAudio');
    audio.src = lastRecordingUrl;
    audio.hidden = false;
    audio.load();
    const seconds = (frames.length * 0.02).toFixed(2);
    $('turnSummary').textContent =
      '上一轮已录 ' + seconds + ' 秒（' + frames.length + ' 帧，16 kHz 单声道 PCM16），可点击播放器回听';
    if (live) $('turnSummary').textContent = '上一轮已录 ' + seconds + ' 秒，停止采集后可以回听。';
  }

  function renderVideo(quality, width, height, sent, forwarded) {
    if (!quality) return;
    $('videoSize').textContent = width + '×' + height;
    $('videoFps').textContent = formatter(quality.client_fps, 1);
    $('videoBrightness').textContent = formatter(quality.brightness, 1);
    $('videoSharpness').textContent = formatter(quality.sharpness, 1);
    $('videoFace').textContent = quality.face_present === true
      ? '检测到'
      : quality.face_present === false ? '未检测到' : '不可用';
    $('videoCount').textContent = sent + ' / ' + forwarded;
    $('cameraWarnings').textContent = warningText(quality.warnings);
  }

  function handleVoiceMessage(raw) {
    let data;
    try {
      data = JSON.parse(raw);
    } catch {
      return;
    }
    if (!data || typeof data !== 'object') return;
    const event = data.event;
    if (event === 'quality') {
      if (voice) voice.lastReportAt = performance.now();
      renderAudio(data.audio);
      return;
    }
    if (event === 'proactive') {
      handleProactiveEvent(data);
      return;
    }
    if (live && (event === 'endpoint' || event === 'reply' || event === 'no_speech')) {
      for (const track of voice.stream.getAudioTracks()) track.enabled = false;
    }
    if (event === 'reply') {
      if (voice) voice.pending = false;
      if (voice && !voice.paused) {
        voice.paused = true;
        finishTurn(voice);
      }
      const reply = typeof data.reply === 'string' ? data.reply : '';
      $('replyBox').textContent = reply || '（空回复）';
      if (typeof data.transcript === 'string' && data.transcript.trim()) {
        $('transcriptBox').textContent = data.transcript;
        $('transcriptWrap').hidden = false;
      } else {
        $('transcriptWrap').hidden = true;
      }
      logEvent('reply' + (reply ? '：' + reply : ''));
      if (live) {
        updateVoiceButtons();
        void presentReply(voice, data);
      } else {
        setVoiceStatus('收到回复，稍后自动恢复采集；也可点“继续采集”立即恢复', 'ok');
      }
      return;
    }
    if (event === 'error') {
      if (voice) voice.pending = false;
      if (live) {
        stopVoice('语音服务错误，请重新开始语音采集', 'err');
        return;
      }
      if (voice && !voice.paused) {
        voice.paused = true;
        finishTurn(voice);
      }
      const code = data.code ? String(data.code) : '未知错误';
      setVoiceStatus('语音服务错误：' + code, 'err');
      logEvent('error：' + code);
      return;
    }
    if (event === 'capture_resumed') {
      if (voice) {
        if (live) {
          for (const track of voice.stream.getAudioTracks()) track.enabled = true;
        }
        voice.paused = false;
        voice.pending = false;
        voice.turnFrames = [];
      }
      $('transcriptWrap').hidden = true;
      updateVoiceButtons();
      const reason = live ? '本轮结束' : (data.reason === 'client' ? '手动' : '自动');
      setVoiceStatus('采集已恢复（' + reason + '），请继续说', 'ok');
      logEvent('capture_resumed（' + reason + '）');
      drainProactive(voice);
      return;
    }
    const text = EVENTS[event] || String(event);
    if (event === 'endpoint' || event === 'no_speech') {
      if (voice) voice.pending = false;
      if (voice && !voice.paused) {
        voice.paused = true;
        finishTurn(voice);
      }
      setVoiceStatus(text, 'warn');
      updateVoiceButtons();
      if (live && event === 'no_speech') resumeAfterReply(voice);
    } else if (event === 'pending' || event === 'resumed') {
      if (voice) voice.pending = event === 'pending';
      setVoiceStatus(text, 'warn');
    } else {
      setVoiceStatus(text, null);
    }
    logEvent(event + (data.code ? '：' + data.code : ''));
  }

  function installWorklet() {
    class Mic extends AudioWorkletProcessor {
      constructor() {
        super();
        this.buf = new DataView(new ArrayBuffer(640));
        this.pos = 0;
        this.phase = 0;
        this.sum = 0;
        this.peak = 0;
      }
      send() {
        const frame = this.buf.buffer;
        this.port.postMessage({ frame, peak: this.peak }, [frame]);
        this.buf = new DataView(new ArrayBuffer(640));
        this.pos = 0;
        this.peak = 0;
      }
      process(inputs) {
        const channel = inputs[0][0];
        if (!channel) return true;
        for (let i = 0; i < channel.length; i++) {
          let left = 16000;
          while (left > 0) {
            const weight = Math.min(left, sampleRate - this.phase);
            this.sum += channel[i] * weight;
            left -= weight;
            this.phase += weight;
            if (this.phase === sampleRate) {
              const x = Math.min(1, Math.max(-1, this.sum / sampleRate));
              this.peak = Math.max(this.peak, Math.abs(x));
              this.buf.setInt16(this.pos, Math.round(x < 0 ? x * 32768 : x * 32767), true);
              this.pos += 2;
              this.phase = 0;
              this.sum = 0;
              if (this.pos === 640) this.send();
            }
          }
        }
        return true;
      }
    }
    registerProcessor('pcm-mic', Mic);
  }

  function cleanupVoice(s) {
    if (!s) return;
    if (s.turn) s.turn.abort();
    if (live) {
      $('stop').disabled = true;
      $('turnAudio').controls = true;
      $('status').textContent = '语音对话已停止';
    }
    if (s.watchdog) clearInterval(s.watchdog);
    if (s.ws) {
      s.ws.onopen = null;
      s.ws.onmessage = null;
      s.ws.onerror = null;
      s.ws.onclose = null;
      try { s.ws.close(); } catch { /* ignore */ }
    }
    if (s.node) {
      try { s.node.port.onmessage = null; s.node.disconnect(); } catch { /* ignore */ }
    }
    if (s.src) { try { s.src.disconnect(); } catch { /* ignore */ } }
    if (s.gain) { try { s.gain.disconnect(); } catch { /* ignore */ } }
    if (s.stream) s.stream.getTracks().forEach((track) => track.stop());
    if (s.ctx) { try { s.ctx.close(); } catch { /* ignore */ } }
  }

  function stopVoice(message, kind) {
    const s = voice;
    if (s && !s.paused) finishTurn(s);
    pendingProactive = [];
    voice = null;
    cleanupVoice(s);
    $('voiceDeviceNote').textContent = '';
    $('levelFill').style.width = '0%';
    if (message) setVoiceStatus(message, kind || 'warn');
    else setVoiceStatus('未开始', null);
    updateVoiceButtons();
  }

  function micErrorMessage(error) {
    const name = error && error.name ? error.name : '';
    switch (name) {
      case 'NotAllowedError':
      case 'SecurityError':
        return '麦克风未授权：请允许本站使用麦克风，并检查系统隐私设置里的麦克风权限';
      case 'NotFoundError':
        return '未找到麦克风设备，请检查系统输入设备';
      case 'NotReadableError':
        return '麦克风被其他程序占用或无法读取';
      case 'OverconstrainedError':
        return '当前麦克风不支持所选参数';
      case 'AbortError':
        return '麦克风采集被中断，请重试';
      default:
        return '无法打开麦克风' + (name ? '（' + name + '）' : '');
    }
  }

  async function refreshDevices() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    const select = $('voiceDevice');
    const current = select.value;
    let devices = [];
    try {
      devices = await navigator.mediaDevices.enumerateDevices();
    } catch {
      return;
    }
    const inputs = devices.filter((device) => device.kind === 'audioinput');
    select.replaceChildren(new Option('系统默认', ''));
    inputs.forEach((device, index) => {
      const id = device.deviceId || ('mic-' + index);
      const label = device.label || ('麦克风 ' + (index + 1));
      select.appendChild(new Option(label, id));
    });
    if (current && Array.from(select.options).some((option) => option.value === current)) {
      select.value = current;
    }
  }

  async function startVoice(auto = false) {
    if (voice) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.AudioContext) {
      setVoiceStatus('当前浏览器不支持麦克风采集', 'err');
      return;
    }
    const deviceId = $('voiceDevice').value;
    const s = {
      ws: null, ctx: null, node: null, src: null, stream: null, gain: null,
      localFrames: 0, sentFrames: 0, startedAt: 0, lastReportAt: 0, watchdog: null,
      paused: false, pending: false, proactiveMuted: false, turnFrames: [],
    };
    voice = s;
    if (live) {
      $('turnAudio').pause();
      $('turnAudio').controls = false;
      $('status').textContent = '正在连接小禾…';
    }
    $('audioLocalFrames').textContent = '0';
    $('turnSummary').textContent = '正在准备采集…';
    $('transcriptWrap').hidden = true;
    $('levelFill').style.width = '0%';
    setVoiceStatus('请允许浏览器使用麦克风…（若没有弹窗，请检查地址栏权限图标）', null);
    updateVoiceButtons();
    try {
      try {
        s.ctx = new AudioContext({ sampleRate: 16000 });
      } catch {
        s.ctx = new AudioContext();
      }
      if (!s.ctx.audioWorklet) throw new Error('audioWorklet unavailable');
      const resumed = s.ctx.resume().catch(() => {});
      if (auto) {
        // 页面自动进入时浏览器可能要求先有一次用户手势；不能在这里无限等待。
        await Promise.race([resumed, sleep(350)]);
      } else {
        await resumed;
      }
      const audioConstraints = {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      };
      if (deviceId) audioConstraints.deviceId = { exact: deviceId };
      const stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
      if (voice !== s) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      s.stream = stream;
      const track = stream.getAudioTracks()[0];
      if (track) {
        track.onended = () => { if (voice === s) stopVoice('麦克风已断开', 'err'); };
        $('voiceDeviceNote').textContent = '当前：' + (track.label || '默认麦克风');
      }
      // 拿到麦克风授权后再尝试一次恢复 AudioContext，兼容部分浏览器的自动播放策略。
      if (s.ctx.state === 'suspended') {
        try {
          await Promise.race([s.ctx.resume(), sleep(250)]);
        } catch { /* ignore */ }
      }
      await refreshDevices();
      const url = URL.createObjectURL(new Blob(['(' + installWorklet.toString() + ')()'], { type: 'text/javascript' }));
      try {
        await s.ctx.audioWorklet.addModule(url);
      } finally {
        URL.revokeObjectURL(url);
      }
      if (voice !== s) return;
      s.src = s.ctx.createMediaStreamSource(stream);
      s.node = new AudioWorkletNode(s.ctx, 'pcm-mic', {
        channelCount: 1,
        channelCountMode: 'explicit',
        numberOfOutputs: 1,
        outputChannelCount: [1],
      });
      // 连接到零增益节点再到 destination，确保节点被音频图持续拉动。
      s.gain = s.ctx.createGain();
      s.gain.gain.value = 0;
      s.src.connect(s.node);
      s.node.connect(s.gain);
      s.gain.connect(s.ctx.destination);
      const params = new URLSearchParams({ session_id: sessionId, slow: '1' });
      if (live) params.set('playback', 'client');
      const wsUrl = (location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws/capture?' + params.toString();
      const ws = s.ws = new WebSocket(wsUrl);
      ws.binaryType = 'arraybuffer';
      ws.onopen = () => {
        if (voice !== s) return;
        s.startedAt = performance.now();
        if (live) $('status').textContent = '我在听，您慢慢说';
        setVoiceStatus('语音中继已连接，请开始说话', 'ok');
        logEvent('语音中继已连接');
        updateVoiceButtons();
        drainProactive(s);
      };
      ws.onmessage = (event) => {
        if (voice === s) handleVoiceMessage(event.data);
      };
      ws.onerror = () => {
        if (voice === s) setVoiceStatus('语音中继连接失败，请确认成员五与成员二服务已启动', 'err');
      };
      ws.onclose = (event) => {
        if (voice !== s) return;
        stopVoice('语音中继已断开' + (event.code ? '（' + event.code + '）' : ''), 'err');
      };
      s.node.port.onmessage = ({ data }) => {
        if (voice !== s || !data || !data.frame) return;
        s.localFrames += 1;
        $('audioLocalFrames').textContent = String(s.localFrames);
        if (typeof data.peak === 'number') {
          $('levelFill').style.width = Math.min(100, Math.round(data.peak * 130)) + '%';
        }
        if (s.localFrames === 1) setVoiceStatus('麦克风已开始输出音频', 'ok');
        if (s.paused || s.proactiveMuted) return;
        const socket = s.ws;
        if (!socket || socket.readyState !== WebSocket.OPEN) return;
        if (socket.bufferedAmount > 640 * 200) return;
        socket.send(data.frame);
        s.sentFrames += 1;
        if (s.turnFrames.length < 2250) {
          s.turnFrames.push(new Uint8Array(data.frame).slice());
        }
        if (s.turnFrames.length > 0 && s.turnFrames.length % 10 === 0) {
          $('turnSummary').textContent =
            '正在采集：已录 ' + (s.turnFrames.length * 0.02).toFixed(2) +
            ' 秒（' + s.turnFrames.length + ' 帧）';
        }
      };
      s.watchdog = setInterval(() => {
        if (voice !== s || !s.startedAt || s.paused) return;
        const now = performance.now();
        if (s.localFrames === 0 && now - s.startedAt > 2500) {
          if (s.ctx && s.ctx.state === 'suspended') {
            setVoiceStatus('浏览器暂时阻止了自动播放，请点击页面任意位置启用音频', 'warn');
          } else {
            setVoiceStatus('未收到麦克风音频数据：请检查系统输入设备与浏览器麦克风权限', 'err');
          }
        } else if (s.sentFrames >= 50 && s.lastReportAt === 0 && now - s.startedAt > 4500) {
          setVoiceStatus('本地已采集音频，但服务端尚未返回质量数据，请检查语音中继连接', 'warn');
        }
      }, 1000);
    } catch (error) {
      if (voice === s) stopVoice(micErrorMessage(error), 'err');
    }
  }

  function blobToBase64(blob) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const text = String(reader.result || '');
        const index = text.indexOf(',');
        resolve(index >= 0 ? text.slice(index + 1) : '');
      };
      reader.onerror = () => reject(reader.error || new Error('read failed'));
      reader.readAsDataURL(blob);
    });
  }

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function stopCamera(message, kind) {
    const s = camera;
    camera = null;
    if (s) {
      s.running = false;
      if (s.stream) s.stream.getTracks().forEach((track) => track.stop());
      try { s.video.srcObject = null; } catch { /* ignore */ }
    }
    if (message) setCameraStatus(message, kind || 'warn');
    else setCameraStatus('未开始', null);
    updateCameraButtons();
  }

  async function cameraLoop(s) {
    const interval = Math.max(100, Number(config && config.frame_interval_ms) || 500);
    while (camera === s && s.running) {
      const started = performance.now();
      try {
        const video = s.video;
        if (video.readyState >= 2 && video.videoWidth > 0) {
          const maxSide = 640;
          const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
          const w = Math.max(1, Math.round(video.videoWidth * scale));
          const h = Math.max(1, Math.round(video.videoHeight * scale));
          if (s.canvas.width !== w || s.canvas.height !== h) {
            s.canvas.width = w;
            s.canvas.height = h;
            s.ctx = s.canvas.getContext('2d');
          }
          if (!s.ctx) s.ctx = s.canvas.getContext('2d');
          s.ctx.drawImage(video, 0, 0, w, h);
          const blob = await new Promise((resolve) => s.canvas.toBlob(resolve, 'image/jpeg', 0.7));
          if (camera !== s || !s.running) break;
          if (!blob) continue;
          const base64 = await blobToBase64(blob);
          if (camera !== s || !s.running) break;
          let face = null;
          if (s.detector) {
            try {
              const faces = await s.detector.detect(s.canvas);
              face = faces.length > 0;
            } catch {
              face = null;
            }
          }
          const now = performance.now();
          const delta = s.lastAt ? now - s.lastAt : 0;
          if (delta > 0) {
            const measured = 1000 / delta;
            s.fps = s.fps == null ? measured : s.fps * 0.7 + measured * 0.3;
          }
          s.lastAt = now;
          s.seq += 1;
          s.sent += 1;
          const payload = {
            session_id: sessionId,
            seq: s.seq,
            captured_at: new Date().toISOString(),
            width: w,
            height: h,
            mime: 'image/jpeg',
            image_base64: base64,
            client_fps: s.fps == null ? null : Math.round(s.fps * 100) / 100,
            face_present: face,
          };
          const resp = await fetch('/api/capture/frames', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
            cache: 'no-store',
          });
          let result = null;
          try { result = await resp.json(); } catch { /* ignore */ }
          if (camera !== s) break;
          if (result && result.quality) renderVideo(result.quality, w, h, s.sent, s.forwarded);
          if (result && result.forwarded) {
            s.forwarded += 1;
            $('videoCount').textContent = s.sent + ' / ' + s.forwarded;
          }
          if (!resp.ok) {
            const reason = result && (result.reason || (typeof result.detail === 'string' ? result.detail : ''));
            setCameraStatus('帧处理失败：' + (reason || resp.status), 'err');
          } else if (result && result.reason === 'not_configured') {
            setCameraStatus('视频采集中：已做质量检查（未配置成员一转发地址）', 'ok');
          } else if (result && result.forwarded) {
            setCameraStatus('视频采集中：质量检查完成并已转发成员一', 'ok');
          }
        }
      } catch (error) {
        if (camera === s) {
          setCameraStatus('视频帧处理异常：' + (error && error.message ? error.message : '未知错误'), 'err');
        }
      }
      if (camera !== s || !s.running) break;
      const elapsed = performance.now() - started;
      await sleep(Math.max(0, interval - elapsed));
    }
  }

  async function startCamera() {
    if (camera) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraStatus('当前浏览器不支持摄像头采集', 'err');
      return;
    }
    const s = {
      stream: null,
      video: $('preview'),
      canvas: document.createElement('canvas'),
      ctx: null,
      detector: null,
      running: true,
      seq: 0,
      sent: 0,
      forwarded: 0,
      lastAt: 0,
      fps: null,
    };
    camera = s;
    setCameraStatus('请允许浏览器使用摄像头…', null);
    updateCameraButtons();
    try {
      s.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
        audio: false,
      });
      if (camera !== s) {
        s.stream.getTracks().forEach((track) => track.stop());
        return;
      }
      s.video.srcObject = s.stream;
      const track = s.stream.getVideoTracks()[0];
      if (track) track.onended = () => { if (camera === s) stopCamera('摄像头已断开', 'err'); };
      try { await s.video.play(); } catch { /* ignore */ }
      if ('FaceDetector' in window) {
        try {
          s.detector = new window.FaceDetector({ maxDetectedFaces: 5, fastMode: true });
        } catch {
          s.detector = null;
        }
      }
      setCameraStatus('视频采集中（画面仅在本机处理，不保存）', 'ok');
      updateCameraButtons();
      cameraLoop(s);
    } catch (error) {
      if (camera === s) {
        const message = error && error.name === 'NotAllowedError' ? '摄像头未授权' : '无法打开摄像头';
        stopCamera(message, 'err');
      }
    }
  }

  async function loadConfig() {
    try {
      const resp = await fetch('/api/config', { cache: 'no-store' });
      config = await resp.json();
      $('cfgVoice').textContent = config.voice_relay_enabled ? '已配置' : '未配置';
      const videoLink = config.perception_configured ? '视频已配置' : '视频未配置';
      const audioLink = config.perception_ws_configured ? '音频旁路已配置' : '音频旁路未配置';
      $('cfgPerception').textContent = videoLink + ' / ' + audioLink;
      $('cfgCallback').textContent = config.callback_configured ? '已配置' : '未配置（仅本地保存）';
      $('cfgInterval').textContent = (Number(config.frame_interval_ms) || 500) + ' ms';
    } catch {
      setVoiceStatus('无法读取服务配置', 'err');
    }
  }

  function unlockLiveAudio() {
    if (!live) return;
    if (voice && voice.ctx && voice.ctx.state === 'suspended') {
      voice.ctx.resume().then(() => {
        if (voice) {
          voice.startedAt = performance.now();
          setVoiceStatus('音频已启用，请开始说话', 'ok');
        }
      }).catch(() => {});
    }
  }

  $('sessionId').textContent = sessionId;
  if (live) {
    $('stop').addEventListener('click', () => {
      pendingProactive = [];
      voice?.turn?.abort();
    });
    document.addEventListener('pointerdown', unlockLiveAudio, { capture: true });
    document.addEventListener('keydown', unlockLiveAudio, { capture: true });
    window.addEventListener('pagehide', () => stopVoice());
    void initLive();
  }
  $('newSession').addEventListener('click', () => {
    pendingProactive = [];
    stopVoice(null, null);
    stopCamera(null, null);
    sessionId = makeSession();
    $('sessionId').textContent = sessionId;
    $('replyBox').textContent = '（无）';
    if (live) $('reply-text').textContent = '';
    $('eventLog').replaceChildren();
    clearRecording();
  });
  $('voiceStart').addEventListener('click', () => startVoice());
  $('voiceStop').addEventListener('click', () => stopVoice('语音采集已停止', null));
  $('voiceFinish').addEventListener('click', () => {
    if (!voice || !voice.ws || voice.ws.readyState !== WebSocket.OPEN) return;
    voice.ws.send('finish');
    setVoiceStatus('已提交当前这句话（finish）', null);
  });
  $('voiceResume').addEventListener('click', () => {
    if (live) return;
    if (!voice || !voice.ws || voice.ws.readyState !== WebSocket.OPEN) return;
    voice.ws.send('resume');
  });
  $('cameraStart').addEventListener('click', startCamera);
  $('cameraStop').addEventListener('click', () => stopCamera('视频采集已停止', null));

  updateVoiceButtons();
  updateCameraButtons();
  loadConfig();
  refreshDevices();
  if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
    navigator.mediaDevices.addEventListener('devicechange', refreshDevices);
  }
})();
