(function () {
  const { renderMarkdown, parseSseFrames, escapeHtml } = window.LoopyMarkdown;

  const STORAGE_THREADS = 'loopy.ui.threads.v1';
  const STORAGE_SETTINGS = 'loopy.ui.settings.v1';
  const STORAGE_KEY = 'loopy.ui.apiKey';
  const STORAGE_THEME = 'loopy.ui.theme.v1';

  const DEFAULT_SETTINGS = {
    systemPrompt: '',
    temperature: 0.0,
    topP: 0.95,
    topK: 64,
    maxTokens: 1024,
    presencePenalty: 0.0,
    frequencyPenalty: 0.0,
    reasoningEffort: 'off',
  };

  let state = {
    threads: loadJson(STORAGE_THREADS, []),
    activeThreadId: null,
    settings: { ...DEFAULT_SETTINGS, ...loadJson(STORAGE_SETTINGS, {}) },
    serverInfo: { model: undefined, backend: 'cuda', spec_mode: 'auto', max_batch: 1 },
    statusSnapshot: null,
    streaming: false,
    abortCtrl: null,
    activeSnippet: 'curl',
  };

  // Move keys saved by older versions out of persistent settings.
  let apiKey = state.settings.apiKey || '';
  if ('apiKey' in state.settings) {
    delete state.settings.apiKey;
    saveSettings();
  }
  try {
    apiKey = sessionStorage.getItem(STORAGE_KEY) ?? apiKey;
    if (apiKey) sessionStorage.setItem(STORAGE_KEY, apiKey);
  } catch {}

  if (state.threads.length === 0) {
    state.threads.push(newThread());
  }
  state.activeThreadId = state.threads[0].id;

  function loadJson(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function saveThreads() {
    try {
      localStorage.setItem(STORAGE_THREADS, JSON.stringify(state.threads));
    } catch {}
  }

  function saveSettings() {
    try {
      localStorage.setItem(STORAGE_SETTINGS, JSON.stringify(state.settings));
    } catch {}
  }

  function newThread() {
    return {
      id: 't_' + Date.now() + '_' + Math.random().toString(36).slice(2, 7),
      title: 'New chat',
      createdAt: Date.now(),
      messages: [],
    };
  }

  function currentThread() {
    return state.threads.find((t) => t.id === state.activeThreadId) || state.threads[0];
  }

  function authHeaders(extra = {}) {
    const h = { ...extra };
    if (apiKey.trim()) {
      h['Authorization'] = 'Bearer ' + apiKey.trim();
    }
    return h;
  }

  // Theme setup
  const savedTheme = localStorage.getItem(STORAGE_THEME) || 'dark';
  applyTheme(savedTheme);

  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(STORAGE_THEME, theme);
    const btn = document.getElementById('theme-toggle');
    if (btn) btn.textContent = theme === 'dark' ? 'Light' : 'Dark';
  }

  // Elements
  const navTabs = document.querySelectorAll('.nav-tab');
  const views = document.querySelectorAll('.view');
  const narrow = window.matchMedia('(max-width: 1040px)');
  const historyBtn = document.getElementById('toggle-sidebar');
  const settingsBtn = document.getElementById('toggle-params');
  const historyPanel = document.getElementById('history-panel');
  const settingsPanel = document.getElementById('settings-panel');
  const threadListEl = document.getElementById('thread-list');
  const messagesEl = document.getElementById('messages-inner');
  const messagesScrollEl = document.getElementById('messages-scroll');
  const chatInputEl = document.getElementById('chat-input');
  const sendBtn = document.getElementById('send-btn');
  const stopBtn = document.getElementById('stop-btn');
  const effortSelect = document.getElementById('reasoning-effort');
  const modelPill = document.getElementById('model-pill-name');
  const statusDot = document.getElementById('health-dot');
  const errorBannerEl = document.getElementById('chat-error');

  // Bind navigation
  navTabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      const target = tab.getAttribute('data-view');
      navTabs.forEach((t) => t.classList.toggle('active', t === tab));
      views.forEach((v) => v.classList.toggle('active', v.id === 'view-' + target));
      historyBtn.hidden = target !== 'chat';
      settingsBtn.hidden = target !== 'chat';
      if (target !== 'chat') closeMobilePanels();
      if (target === 'connect') renderConnectSnippets();
      if (target === 'status') refreshStatus();
    });
  });

  document.getElementById('theme-toggle').addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme') || 'dark';
    applyTheme(cur === 'dark' ? 'light' : 'dark');
  });

  function showPanels(history, settings) {
    historyPanel.hidden = !history;
    settingsPanel.hidden = !settings;
    historyBtn.setAttribute('aria-expanded', String(history));
    settingsBtn.setAttribute('aria-expanded', String(settings));
  }

  function closeMobilePanels() {
    if (narrow.matches) showPanels(false, false);
  }

  function closeSettings() {
    showPanels(!historyPanel.hidden, false);
    settingsBtn.focus();
  }

  showPanels(!narrow.matches, false);
  narrow.addEventListener('change', () => showPanels(!narrow.matches, false));
  historyBtn.addEventListener('click', () => {
    showPanels(historyPanel.hidden, !narrow.matches && !settingsPanel.hidden);
  });
  settingsBtn.addEventListener('click', () => {
    showPanels(!narrow.matches && !historyPanel.hidden, settingsPanel.hidden);
  });
  document.getElementById('close-settings').addEventListener('click', closeSettings);
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape' || historyBtn.hidden) return;
    if (!settingsPanel.hidden) closeSettings();
    else if (narrow.matches) {
      closeMobilePanels();
      historyBtn.focus();
    }
  });

  document.getElementById('new-chat-btn').addEventListener('click', () => {
    if (state.streaming) stopGeneration();
    closeMobilePanels();
    const t = state.threads.find(thread => thread.messages.length === 0) || newThread();
    state.threads = [t, ...state.threads.filter(thread => thread.messages.length > 0)];
    state.activeThreadId = t.id;
    saveThreads();
    renderThreads();
    renderMessages();
    chatInputEl.focus();
  });

  document.getElementById('export-md-btn').addEventListener('click', () => {
    const t = currentThread();
    const lines = [`# ${t.title}\n`];
    for (const m of t.messages) {
      lines.push(`## ${m.role}\n`);
      if (m.reasoning) lines.push(`<details><summary>Thinking</summary>\n\n${m.reasoning}\n\n</details>\n`);
      if (m.content) lines.push(`${m.content}\n`);
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/markdown' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${t.title.replace(/[^a-z0-9_-]+/gi, '_').toLowerCase() || 'chat'}.md`;
    a.click();
    URL.revokeObjectURL(a.href);
  });

  // Bind parameter controls
  function bindRange(id, valId, prop, fmt = (v) => v) {
    const input = document.getElementById(id);
    const valEl = document.getElementById(valId);
    input.value = String(state.settings[prop]);
    valEl.textContent = fmt(state.settings[prop]);
    input.addEventListener('input', () => {
      state.settings[prop] = Number(input.value);
      valEl.textContent = fmt(state.settings[prop]);
      saveSettings();
    });
  }

  bindRange('param-temp', 'val-temp', 'temperature', (v) => Number(v).toFixed(2));
  bindRange('param-top-p', 'val-top-p', 'topP', (v) => Number(v).toFixed(2));
  bindRange('param-top-k', 'val-top-k', 'topK', (v) => String(Math.round(v)));
  bindRange('param-max-tokens', 'val-max-tokens', 'maxTokens', (v) => String(Math.round(v)));
  bindRange('param-presence', 'val-presence', 'presencePenalty', (v) => Number(v).toFixed(2));
  bindRange('param-frequency', 'val-frequency', 'frequencyPenalty', (v) => Number(v).toFixed(2));

  const sysPromptEl = document.getElementById('param-system');
  sysPromptEl.value = state.settings.systemPrompt;
  sysPromptEl.addEventListener('input', () => {
    state.settings.systemPrompt = sysPromptEl.value;
    saveSettings();
  });

  const apiKeyEl = document.getElementById('param-api-key');
  apiKeyEl.value = apiKey;
  apiKeyEl.addEventListener('input', () => {
    apiKey = apiKeyEl.value;
    try { sessionStorage.setItem(STORAGE_KEY, apiKey); } catch {}
  });

  effortSelect.value = state.settings.reasoningEffort;
  effortSelect.addEventListener('change', () => {
    state.settings.reasoningEffort = effortSelect.value;
    saveSettings();
  });

  // Renderers
  function renderThreads() {
    threadListEl.innerHTML = '';
    for (const t of state.threads) {
      if (!t.messages.length) continue;
      const btn = document.createElement('div');
      btn.className = 'thread-item' + (t.id === state.activeThreadId ? ' active' : '');
      const title = document.createElement('button');
      title.type = 'button';
      title.className = 'thread-title';
      title.textContent = t.title;
      btn.appendChild(title);

      const del = document.createElement('button');
      del.className = 'thread-del';
      del.type = 'button';
      del.textContent = 'x';
      del.title = 'Delete chat';
      del.setAttribute('aria-label', 'Delete ' + t.title);
      del.addEventListener('click', (e) => {
        e.stopPropagation();
        if (state.streaming && t.id === state.activeThreadId) stopGeneration();
        state.threads = state.threads.filter((x) => x.id !== t.id);
        if (state.threads.length === 0) state.threads.push(newThread());
        if (!state.threads.some((x) => x.id === state.activeThreadId)) {
          state.activeThreadId = state.threads[0].id;
        }
        saveThreads();
        renderThreads();
        renderMessages();
      });
      btn.appendChild(del);

      title.addEventListener('click', () => {
        if (state.streaming) stopGeneration();
        closeMobilePanels();
        state.activeThreadId = t.id;
        renderThreads();
        renderMessages();
      });
      threadListEl.appendChild(btn);
    }
  }

  function renderMessages() {
    const t = currentThread();
    document.getElementById('export-md-btn').hidden = !t.messages.length;
    messagesEl.innerHTML = '';
    if (t.messages.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'empty-state';
      empty.innerHTML =
        `<h2>Start a conversation</h2>` +
        `<div class="prompt-chips"></div>`;
      const chips = empty.querySelector('.prompt-chips');
      const samples = [
        'How does speculative decoding work?',
        'Write a Rust unit test',
        'Compare Q4 and Q8 models',
      ];
      for (const s of samples) {
        const chip = document.createElement('button');
        chip.type = 'button';
        chip.className = 'prompt-chip';
        chip.textContent = s;
        chip.addEventListener('click', () => {
          chatInputEl.value = s;
          sendMessage();
        });
        chips.appendChild(chip);
      }
      messagesEl.appendChild(empty);
      return;
    }

    t.messages.forEach((m, idx) => {
      const row = document.createElement('div');
      row.className = 'msg-row ' + m.role;

      const meta = document.createElement('div');
      meta.className = 'msg-meta';
      const who = document.createElement('span');
      who.textContent = m.role === 'user' ? 'You' : state.serverInfo.model || 'Assistant';
      meta.appendChild(who);

      if (m.stats) {
        const badge = document.createElement('span');
        badge.className = 'stats-badge';
        const parts = [];
        if (m.stats.tps) parts.push(`${m.stats.tps.toFixed(1)} tok/s`);
        if (m.stats.ttftMs) parts.push(`TTFT ${m.stats.ttftMs.toFixed(0)} ms`);
        if (m.stats.tokens) parts.push(`${m.stats.tokens} tok`);
        badge.textContent = parts.join(' | ');
        meta.appendChild(badge);
      }

      const actions = document.createElement('div');
      actions.className = 'msg-actions';
      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'msg-action-btn';
      copyBtn.textContent = 'Copy';
      copyBtn.addEventListener('click', () => {
        navigator.clipboard?.writeText(m.content || '');
        copyBtn.textContent = 'Copied';
        setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1200);
      });
      actions.appendChild(copyBtn);

      if (!state.streaming && idx === t.messages.length - 1) {
        const regen = document.createElement('button');
        regen.type = 'button';
        regen.className = 'msg-action-btn';
        regen.textContent = m.role === 'assistant' ? 'Regenerate' : 'Retry';
        regen.addEventListener('click', () => regenerateLast());
        actions.appendChild(regen);
      }
      meta.appendChild(actions);
      row.appendChild(meta);

      const bubble = document.createElement('div');
      bubble.className = 'msg-bubble';

      if (m.reasoning) {
        const det = document.createElement('details');
        det.className = 'thinking-box';
        if (m.streaming && !m.content) det.open = true;
        const sum = document.createElement('summary');
        sum.textContent = m.streaming && !m.content ? 'Thinking...' : 'Reasoning';
        const body = document.createElement('div');
        body.className = 'thinking-content';
        body.textContent = m.reasoning;
        det.appendChild(sum);
        det.appendChild(body);
        bubble.appendChild(det);
      }

      if (m.content || (m.streaming && !m.reasoning)) {
        const body = document.createElement('div');
        body.className = 'md-body';
        body.innerHTML = renderMarkdown(m.content || (m.streaming ? '...' : ''));
        body.querySelectorAll('.copy-code-btn').forEach((btn) => {
          btn.addEventListener('click', () => {
            const code = btn.closest('.code-block')?.querySelector('pre code')?.textContent || '';
            navigator.clipboard?.writeText(code);
            btn.textContent = 'Copied';
            setTimeout(() => { btn.textContent = 'Copy'; }, 1200);
          });
        });
        bubble.appendChild(body);
      }

      if (m.toolCalls && m.toolCalls.length > 0) {
        const tcBox = document.createElement('div');
        tcBox.className = 'tool-calls-box';
        for (const tc of m.toolCalls) {
          const card = document.createElement('div');
          card.className = 'tool-call-card';
          card.innerHTML =
            `<div class="tool-call-head"><span>Tool: ${escapeHtml(tc.name)}</span><span>${escapeHtml(tc.id || '')}</span></div>` +
            `<div>${escapeHtml(tc.arguments || '{}')}</div>`;
          tcBox.appendChild(card);
        }
        bubble.appendChild(tcBox);
      }

      row.appendChild(bubble);
      messagesEl.appendChild(row);
    });

    messagesScrollEl.scrollTop = messagesScrollEl.scrollHeight;
  }

  function setError(msg) {
    if (!msg) {
      errorBannerEl.style.display = 'none';
      errorBannerEl.textContent = '';
    } else {
      errorBannerEl.style.display = 'block';
      errorBannerEl.textContent = msg;
    }
  }

  function stopGeneration() {
    if (state.abortCtrl) {
      state.abortCtrl.abort();
      state.abortCtrl = null;
    }
    state.streaming = false;
    sendBtn.style.display = '';
    stopBtn.style.display = 'none';
    const t = currentThread();
    const last = t.messages[t.messages.length - 1];
    if (last && last.streaming) last.streaming = false;
    saveThreads();
    renderMessages();
  }

  stopBtn.addEventListener('click', stopGeneration);

  function regenerateLast() {
    const t = currentThread();
    if (t.messages.length === 0) return;
    if (t.messages[t.messages.length - 1].role === 'assistant') {
      t.messages.pop();
    }
    streamAssistantReply(t);
  }

  function sendMessage() {
    const text = chatInputEl.value.trim();
    if (!text || state.streaming) return;
    const t = currentThread();
    t.messages.push({ role: 'user', content: text });
    if (t.title === 'New chat') {
      t.title = text.slice(0, 44);
    }
    chatInputEl.value = '';
    chatInputEl.style.height = 'auto';
    renderThreads();
    streamAssistantReply(t);
  }

  async function streamAssistantReply(thread) {
    setError('');
    const apiMessages = [];
    if (state.settings.systemPrompt.trim()) {
      apiMessages.push({ role: 'system', content: state.settings.systemPrompt.trim() });
    }
    for (const m of thread.messages) {
      apiMessages.push({ role: m.role, content: m.content });
    }

    const assistantMsg = {
      role: 'assistant',
      content: '',
      reasoning: '',
      toolCalls: [],
      streaming: true,
      stats: null,
    };
    thread.messages.push(assistantMsg);
    state.streaming = true;
    state.abortCtrl = new AbortController();
    sendBtn.style.display = 'none';
    stopBtn.style.display = '';
    renderMessages();

    const tStart = performance.now();
    let firstTokenAt = null;
    let completionTokens = 0;

    try {
      const resp = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        signal: state.abortCtrl.signal,
        body: JSON.stringify({
          model: state.serverInfo.model,
          messages: apiMessages,
          stream: true,
          stream_options: { include_usage: true },
          max_tokens: state.settings.maxTokens,
          ...(state.serverInfo.greedy_only ? {} : {
            temperature: state.settings.temperature,
            top_p: state.settings.topP,
            top_k: state.settings.topK,
            presence_penalty: state.settings.presencePenalty,
            frequency_penalty: state.settings.frequencyPenalty,
          }),
          reasoning_effort: state.settings.reasoningEffort,
        }),
      });

      if (!resp.ok) {
        let errMsg = `HTTP ${resp.status}`;
        try {
          const j = await resp.json();
          if (j?.error?.message) errMsg = `${resp.status}: ${j.error.message}`;
        } catch {}
        if (resp.status === 401) {
          showPanels(!narrow.matches && !historyPanel.hidden, true);
          apiKeyEl.focus();
          errMsg = 'Check the API key in Chat settings and try again.';
        }
        throw new Error(errMsg);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let sseBuf = '';
      let receivedEnd = false;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        sseBuf += decoder.decode(value, { stream: true });
        const { events, rest } = parseSseFrames(sseBuf);
        sseBuf = rest;

        for (const ev of events) {
          if (ev.data === '[DONE]') {
            receivedEnd = true;
            continue;
          }
          const chunk = JSON.parse(ev.data);
          if (chunk.error) {
            throw new Error(chunk.error.message || 'Server error');
          }
          if (chunk.usage && typeof chunk.usage.completion_tokens === 'number') {
            completionTokens = chunk.usage.completion_tokens;
          }
          const delta = chunk.choices?.[0]?.delta;
          if (!delta) continue;

          if (delta.reasoning_content) {
            if (!firstTokenAt) firstTokenAt = performance.now();
            assistantMsg.reasoning += delta.reasoning_content;
          }
          if (delta.content) {
            if (!firstTokenAt) firstTokenAt = performance.now();
            assistantMsg.content += delta.content;
          }
          if (Array.isArray(delta.tool_calls)) {
            if (!firstTokenAt) firstTokenAt = performance.now();
            for (const tc of delta.tool_calls) {
              assistantMsg.toolCalls.push({
                id: tc.id || '',
                name: tc.function?.name || '',
                arguments: tc.function?.arguments || '',
              });
            }
          }
          renderMessages();
        }
      }

      if (!receivedEnd) throw new Error('The connection closed before the reply finished. Try again.');
      const tEnd = performance.now();
      const ttftMs = firstTokenAt ? firstTokenAt - tStart : tEnd - tStart;
      const decodeMs = firstTokenAt ? Math.max(1, tEnd - firstTokenAt) : Math.max(1, tEnd - tStart);
      const tps = completionTokens > 1 ? ((completionTokens - 1) / (decodeMs / 1000)) : 0;
      assistantMsg.stats = { ttftMs, tps, tokens: completionTokens };
    } catch (err) {
      if (err.name !== 'AbortError') {
        setError(err.message || String(err));
        if (!assistantMsg.content && !assistantMsg.reasoning && assistantMsg.toolCalls.length === 0) {
          thread.messages.pop();
        }
      }
    } finally {
      assistantMsg.streaming = false;
      state.streaming = false;
      state.abortCtrl = null;
      sendBtn.style.display = '';
      stopBtn.style.display = 'none';
      saveThreads();
      renderMessages();
    }
  }

  sendBtn.addEventListener('click', sendMessage);
  chatInputEl.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      sendMessage();
    }
  });
  chatInputEl.addEventListener('input', () => {
    chatInputEl.style.height = 'auto';
    chatInputEl.style.height = Math.min(chatInputEl.scrollHeight, 180) + 'px';
  });

  // Connect snippets
  function renderConnectSnippets() {
    const model = state.serverInfo.model;
    document.getElementById('copy-snippet-btn').disabled = !model;
    document.getElementById('connect-model-id').textContent = model || 'Unavailable';
    if (!model) {
      document.getElementById('connect-code').textContent = 'Waiting for the server to report its model.';
      document.getElementById('snippet-hint').textContent = '';
      return;
    }
    const { url, code } = clientExample(state.activeSnippet, window.location.origin, model);
    document.getElementById('connect-code').textContent = code;
    document.getElementById('connect-base-url').textContent = url;
    document.getElementById('snippet-hint').textContent = state.activeSnippet === 'cursor'
      ? 'If the server requires a key, replace "not-needed" in your client.'
      : 'If the server requires a key, set LOOPY_API_KEY in your shell.';
  }

  document.querySelectorAll('.snippet-tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      state.activeSnippet = tab.getAttribute('data-snippet');
      document.querySelectorAll('.snippet-tab').forEach((t) => t.classList.toggle('active', t === tab));
      renderConnectSnippets();
    });
  });

  document.getElementById('copy-snippet-btn').addEventListener('click', async (e) => {
    const text = document.getElementById('connect-code').textContent || '';
    try {
      await navigator.clipboard.writeText(text);
      e.target.textContent = 'Copied';
    } catch {
      e.target.textContent = 'Select and copy manually';
    }
    setTimeout(() => { e.target.textContent = 'Copy snippet'; }, 1200);
  });

  document.getElementById('test-api-btn').addEventListener('click', async () => {
    const outEl = document.getElementById('test-api-result');
    outEl.textContent = 'Sending test request...';
    const t0 = performance.now();
    try {
      const resp = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          model: state.serverInfo.model,
          messages: [{ role: 'user', content: 'Reply with exactly: OK' }],
          max_tokens: 16,
          temperature: 0.0,
          stream: false,
        }),
      });
      if (resp.status === 401) {
        outEl.textContent = 'Enter your API key in Chat > Settings, then test again.';
        return;
      }
      const json = await resp.json();
      const dt = (performance.now() - t0).toFixed(0);
      outEl.textContent = `HTTP ${resp.status} in ${dt} ms:\n` + JSON.stringify(json, null, 2);
    } catch (err) {
      outEl.textContent = 'Error: ' + err.message;
    }
  });

  // Health + Status polling
  async function refreshHealth() {
    try {
      const r = await fetch('/health');
      const j = await r.json();
      const modelChanged = j.model !== state.serverInfo.model;
      state.serverInfo = j;
      if (modelChanged) renderConnectSnippets();
      document.getElementById('sampling-note').hidden = !j.greedy_only;
      for (const id of ['temp', 'top-p', 'top-k', 'presence', 'frequency']) {
        document.getElementById('param-' + id).closest('.field').hidden = !!j.greedy_only;
      }
      modelPill.textContent = j.model || 'loopy';
      modelPill.title = modelPill.textContent;
      statusDot.className = 'status-dot online';
    } catch {
      state.serverInfo.model = undefined;
      renderConnectSnippets();
      modelPill.textContent = 'Offline';
      statusDot.className = 'status-dot offline';
    }
  }

  async function refreshStatus() {
    const grid = document.getElementById('status-metrics-grid');
    if (!grid) return;
    try {
      const r = await fetch('/v1/status', { headers: authHeaders() });
      if (!r.ok) {
        grid.textContent = r.status === 401
          ? 'Enter your API key in Chat > Settings to view status.'
          : `Unable to load status (HTTP ${r.status}).`;
        return;
      }
      const s = await r.json();
      state.statusSnapshot = s;
      const rssGb = (s.peak_rss_bytes / (1024 ** 3)).toFixed(2) + ' GB';
      const tiles = [
        ['Model', s.model],
        ['Backend', `${s.backend} (${s.spec_mode})`],
        ['Batch Slots', `${s.active_requests} / ${s.max_batch}`],
        ['Queue Depth', String(s.queued_requests)],
        ['Total Requests', String(s.total_requests)],
        ['Completion Tokens', String(s.total_completion_tokens)],
        ['Avg Decode Speed', `${Number(s.avg_decode_tok_s || 0).toFixed(1)} tok/s`],
        ['Avg TTFT', `${Number(s.avg_ttft_ms || 0).toFixed(1)} ms`],
        ['Context Limit', String(s.ctx_size)],
        ['Peak Host RSS', rssGb],
        ['Uptime', `${s.uptime_secs} s`],
      ];
      grid.innerHTML = tiles
        .map(
          ([k, v]) =>
            `<div class="metric-tile"><div class="metric-label">${escapeHtml(k)}</div>` +
            `<div class="metric-value">${escapeHtml(v)}</div></div>`
        )
        .join('');
    } catch (err) {
      grid.innerHTML = `<div class="error-banner">${escapeHtml(err.message)}</div>`;
    }
  }

  // Init
  renderThreads();
  renderMessages();
  renderConnectSnippets();
  refreshHealth().then(renderMessages);
  setInterval(refreshHealth, 10000);
  setInterval(() => {
    if (document.getElementById('view-status').classList.contains('active')) {
      refreshStatus();
    }
  }, 2500);
})();
