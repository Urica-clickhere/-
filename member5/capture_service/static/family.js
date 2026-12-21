(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);

  const LEVEL = { low: ['低', 'ok'], medium: ['中', 'warn'], high: ['高', 'err'] };
  const ACTION = { helpful: '有帮助', not_helpful: '没帮助' };
  const CALLBACK = {
    not_configured: ['未配置回调（仅本地保存）', ''],
    sent: ['已回传', 'ok'],
    pending: ['等待回传/重试中', 'warn'],
    failed: ['回传失败', 'err'],
  };

  let callbackConfigured = false;

  function make(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function formatTime(value) {
    if (!value) return '-';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return String(value);
    return date.toLocaleString('zh-CN', { hour12: false });
  }

  async function request(url, options) {
    const resp = await fetch(url, Object.assign({ cache: 'no-store' }, options || {}));
    let data = null;
    try {
      data = await resp.json();
    } catch {
      data = null;
    }
    if (!resp.ok) {
      let detail = data && data.detail;
      if (Array.isArray(detail)) detail = detail.map((item) => item.msg || '').join('；');
      throw new Error(detail || ('请求失败（' + resp.status + '）'));
    }
    return data;
  }

  function renderStats(stats) {
    callbackConfigured = stats.callback_configured === true;
    const root = $('stats');
    root.replaceChildren();
    const rows = [
      ['告知总数', stats.notices.total],
      ['未读', stats.notices.unread],
      ['已读', stats.notices.read],
      ['反馈总数', stats.feedback.total],
      ['有帮助', stats.feedback.helpful],
      ['没帮助', stats.feedback.not_helpful],
      ['已回传', stats.callbacks.sent],
      ['等待/重试', stats.callbacks.pending],
      ['回传失败', stats.callbacks.failed],
      ['未配置回调', stats.callbacks.not_configured],
    ];
    for (const [label, value] of rows) {
      const box = make('div', 'metric');
      box.appendChild(make('span', '', label));
      box.appendChild(make('strong', '', String(value ?? 0)));
      root.appendChild(box);
    }
  }

  async function submitFeedback(notice, noteInput, action, buttons, msg) {
    buttons.forEach((button) => { button.disabled = true; });
    msg.textContent = '';
    try {
      await request('/family-notices/' + encodeURIComponent(notice.notice_id) + '/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action, note: noteInput.value.trim() || null }),
      });
      await load();
    } catch (error) {
      msg.textContent = '提交失败：' + error.message;
      buttons.forEach((button) => { button.disabled = false; });
    }
  }

  function renderNotice(notice) {
    const card = make('article', 'notice');

    const head = make('div', 'row');
    head.appendChild(make('h3', '', notice.title || '（无标题）'));
    head.appendChild(make('span', 'spacer'));
    const level = LEVEL[notice.level] || [String(notice.level || '-'), ''];
    head.appendChild(make('span', 'badge ' + (level[1] || ''), '等级：' + level[0]));
    head.appendChild(make('span', 'badge ' + (notice.status === 'read' ? 'ok' : 'warn'),
      notice.status === 'read' ? '已读' : '未读'));
    if (notice.expired) head.appendChild(make('span', 'badge err', '已过期'));
    card.appendChild(head);

    const meta = make('div', 'meta');
    meta.appendChild(make('span', '', '老人标识：' + (notice.elder_id || '-')));
    meta.appendChild(make('span', '', '类型：' + (notice.kind || '-')));
    meta.appendChild(make('span', '', '生成时间：' + formatTime(notice.created_at)));
    meta.appendChild(make('span', '', '接收时间：' + formatTime(notice.received_at)));
    if (notice.expires_at) meta.appendChild(make('span', '', '过期时间：' + formatTime(notice.expires_at)));
    if (notice.source) meta.appendChild(make('span', '', '来源：' + notice.source));
    card.appendChild(meta);

    card.appendChild(make('p', 'message', notice.message || ''));
    if (notice.suggested_action) {
      card.appendChild(make('p', 'action-text', '建议动作：' + notice.suggested_action));
    }

    const msg = make('p', 'warnlist');
    const form = make('div', 'feedback-form');
    if (notice.status !== 'read') {
      const readButton = make('button', 'small', '标为已读');
      readButton.type = 'button';
      readButton.addEventListener('click', async () => {
        readButton.disabled = true;
        try {
          await request('/family-notices/' + encodeURIComponent(notice.notice_id) + '/read', { method: 'POST' });
          await load();
        } catch (error) {
          msg.textContent = '操作失败：' + error.message;
          readButton.disabled = false;
        }
      });
      form.appendChild(readButton);
    }
    const noteInput = document.createElement('input');
    noteInput.type = 'text';
    noteInput.maxLength = 200;
    noteInput.placeholder = '可选备注（最多 200 字）';
    noteInput.setAttribute('aria-label', '反馈备注');
    form.appendChild(noteInput);
    const helpful = make('button', 'small', '有帮助');
    helpful.type = 'button';
    const notHelpful = make('button', 'small', '没帮助');
    notHelpful.type = 'button';
    helpful.addEventListener('click', () => submitFeedback(notice, noteInput, 'helpful', [helpful, notHelpful], msg));
    notHelpful.addEventListener('click', () => submitFeedback(notice, noteInput, 'not_helpful', [helpful, notHelpful], msg));
    form.appendChild(helpful);
    form.appendChild(notHelpful);
    card.appendChild(form);
    card.appendChild(msg);

    const feedbacks = Array.isArray(notice.feedback) ? notice.feedback : [];
    if (feedbacks.length) {
      card.appendChild(make('p', 'muted', '反馈记录：'));
      const list = make('ul', 'feedback-list');
      for (const feedback of feedbacks) {
        const item = document.createElement('li');
        item.appendChild(make('div', '',
          '反馈：' + (ACTION[feedback.action] || feedback.action || '-') +
          '；备注：' + (feedback.note || '无') +
          '；时间：' + formatTime(feedback.created_at)));
        const callback = feedback.callback || {};
        const info = CALLBACK[callback.status] || [String(callback.status || '未知'), ''];
        const line = make('div', 'row');
        line.appendChild(make('span', 'badge ' + (info[1] || ''), '回调：' + info[0]));
        if (callback.attempts) line.appendChild(make('span', 'muted', '已尝试 ' + callback.attempts + ' 次'));
        if (callback.last_error) line.appendChild(make('span', 'warnlist', '上次错误：' + callback.last_error));
        if (callback.status !== 'sent' &&
            (callback.status !== 'not_configured' || callbackConfigured)) {
          const retry = make('button', 'small', '重试回传');
          retry.type = 'button';
          retry.addEventListener('click', async () => {
            retry.disabled = true;
            try {
              await request('/api/feedback/' + encodeURIComponent(feedback.feedback_id) + '/callback/retry', { method: 'POST' });
              await load();
            } catch (error) {
              line.appendChild(make('span', 'warnlist', '重试失败：' + error.message));
              retry.disabled = false;
            }
          });
          line.appendChild(retry);
        }
        item.appendChild(line);
        list.appendChild(item);
      }
      card.appendChild(list);
    }
    return card;
  }

  function renderNotices(notices) {
    const root = $('noticeList');
    root.replaceChildren();
    if (!notices || notices.length === 0) {
      root.appendChild(make('p', 'empty', '暂无告知。成员三通过 POST /family-notices 提交后会显示在这里。'));
      return;
    }
    for (const notice of notices) root.appendChild(renderNotice(notice));
  }

  async function load() {
    const elder = $('elderFilter').value.trim();
    try {
      const query = elder ? '?elder_id=' + encodeURIComponent(elder) : '';
      const [stats, data] = await Promise.all([
        request('/api/feedback/stats'),
        request('/family-notices' + query),
      ]);
      renderStats(stats);
      renderNotices(data.notices || []);
    } catch (error) {
      $('noticeList').replaceChildren(make('p', 'empty', '加载失败：' + error.message));
    }
  }

  $('refresh').addEventListener('click', load);
  $('elderFilter').addEventListener('keydown', (event) => {
    if (event.key === 'Enter') load();
  });
  load();
})();
