(function () {
  'use strict';
  const $ = (s, r) => (r || document).querySelector(s);
  const esc = (v) => String(v == null ? '' : v).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const safeUrl = (u) => (/^https?:\/\//i.test(u || '') ? u : '');
  const store = {
    get(k, d) { try { const v = localStorage.getItem('mfs.' + k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem('mfs.' + k, JSON.stringify(v)); } catch (e) {} }
  };

  const ERROR_RULES = [
    [/Cannot reach backend|Failed to fetch|NetworkError/i, 'Backend server unreachable', 'Could not connect to the platform server.', 'Make sure the server is running (start_project.bat) and refresh the page.'],
    [/Cancelled by user/i, 'Analysis cancelled', 'This analysis was stopped before completion.', 'Start a new analysis whenever you are ready.'],
    [/Hugging Face model .* was not found|RepositoryNotFoundError/i, 'Hugging Face model not found', 'This model repository could not be found on Hugging Face.', 'Check the model URL or org/name. If it is private, enter a Hugging Face access token.'],
    [/Private and gated models|GatedRepoError/i, 'Private or gated model', 'This model requires a Hugging Face access token or license approval.', 'Enter a valid Hugging Face token (with access approved on Hugging Face), or choose a public model.'],
    [/Only https:\/\/huggingface\.co|not a model link|Use a huggingface\.co/i, 'Invalid model link', 'That does not look like a valid public Hugging Face model link.', 'Enter a link like https://huggingface.co/openai/whisper-tiny or openai/whisper-tiny.'],
    [/out of scope|lacks the details/i, 'Repository not supported', 'This repository is missing model weights or a README/config file.', 'Choose a model repository that includes both weights and a config or model card.'],
    [/Allocation refused|too many active sessions|colab new failed/i, 'Google Colab GPU unavailable', 'Google Colab could not allocate the requested runtime right now.', 'Click "Stop all sessions" to free old runtimes, wait a moment, or choose CPU / another GPU.'],
    [/colab install failed|Colab exec exited early|OAuth session expired|Authorization code|authorization code/i, 'Google Colab deployment failed', 'Colab could not finish setting up or running the notebook.', 'Check Logs & diagnostics for details, or sign in to Google Colab again.'],
    [/venv creation failed|pip install failed|App exited early|App did not start/i, 'Local deployment failed', 'The local Python environment or Gradio app failed to start.', 'Open Logs & diagnostics to inspect the exact Python or pip output.'],
    [/Missing required consent/i, 'Consent required', 'Please review and tick all consent checkboxes before deploying.', 'Check every box in the Consent section and try again.'],
    [/\b(401|403)\b|invalid_api_key|API_KEY_INVALID|Please pass a valid API key|Invalid API key|API key not valid|Unauthorized|Authentication/i, 'Invalid API key or authorization', 'Your AI provider rejected the API key or credentials.', 'Verify your API key and Base URL in LLM Provider Settings, then try again.'],
    [/No such (analysis|deployment|file)|Notebook not found/i, 'Item not found', 'This analysis, deployment, or file no longer exists.', 'Refresh the list or select another item.'],
    [/\b404\b|Not Found|Model discovery endpoint not found/i, 'Endpoint or model not found', 'The requested AI model or API endpoint could not be found.', 'Verify the Base URL and model name in LLM Provider Settings, or enter the model name manually.'],
    [/\b429\b|\brate[- ]?limit\b|\bquota\b|usage limit|balance is empty|free tier/i, 'Rate limit or quota reached', 'The AI provider has reached its rate limit or quota.', 'Wait a minute and retry, or switch to another model or provider.'],
    [/BadRequestError|Error code: 400|\bHTTP 400\b|did not call a tool/i, 'AI provider rejected the request', 'The selected model or provider could not process this request.', 'Check your model name and Base URL in LLM Provider Settings, or try a different model.'],
    [/timed out|Timeout/i, 'Request timed out', 'The provider or tool took too long to respond.', 'Try again in a moment or choose a faster model.'],
    [/Could not connect to the provider|APIConnectionError|ConnectError/i, 'Provider unreachable', 'Could not connect to the AI provider endpoint.', 'Check the Base URL and your internet connection.'],
    [/ConnectionClosedError|Connection closed/i, 'Inspection tool closed unexpectedly', 'The background inspection process closed (usually due to low server memory).', 'Try running the analysis again.'],
    [/OpenCode/i, 'OpenCode CLI error', 'OpenCode could not complete the request.', 'Ensure OpenCode is installed and signed in, or switch to an External API Key.'],
  ];

  function friendlyError(raw) {
    const text = String(raw || 'An unexpected error occurred.');
    for (const [re, title, msg, hint] of ERROR_RULES) {
      if (re.test(text)) {
        const m = text.match(/\(([^)]{4,200})\)\.?$/);
        const detail = m ? `${msg} (${m[1]})` : msg;
        return { title, msg: detail, hint, raw: text };
      }
    }
    const clean = text
      .replace(/For more information check:\s*https?:\/\/\S+/gi, '')
      .replace(/(?:Client|Server) error '[^']*' for url '[^']*'/gi, '')
      .replace(/^(RuntimeError|ValueError|LLMError|AgentError|HTTPError|HTTPStatusError|HfHubHTTPError|HTTP \d+):\s*/i, '')
      .trim();
    return {
      title: 'Something went wrong',
      msg: clean || 'The operation could not be completed.',
      hint: 'Review your settings or check Logs & diagnostics, then try again.',
      raw: text
    };
  }

  function errBox(raw) {
    const fe = friendlyError(raw);
    return `<div class="note bad" style="margin-top:10px"><b>${esc(fe.title)}:</b> ${esc(fe.msg)}<br><span class="fine"><b>What to do:</b> ${esc(fe.hint)}</span></div>`;
  }

  function showErrorPopup(raw) {
    const old = $('#err-dialog');
    if (old) old.remove();
    const info = friendlyError(raw);
    const d = document.createElement('dialog');
    d.id = 'err-dialog';
    d.setAttribute('aria-labelledby', 'err-t');
    d.innerHTML = `
      <h3 id="err-t">${esc(info.title)}</h3>
      <p>${esc(info.msg)}</p>
      <div class="err-hint"><b>What to do:</b> ${esc(info.hint)}</div>
      <div class="row" style="justify-content:flex-end"><button class="btn primary" autofocus>OK</button></div>`;
    d.querySelector('button').addEventListener('click', () => { d.close(); d.remove(); });
    document.body.appendChild(d);
    if (d.showModal) d.showModal(); else d.setAttribute('open', '');
  }

  function toast(msg, kind) {
    if (kind === 'bad') {
      showErrorPopup(msg);
      return;
    }
    const t = document.createElement('div');
    t.className = 'toast ' + (kind || '');
    t.textContent = msg;
    $('#toasts').appendChild(t);
    setTimeout(() => t.remove(), 4000);
  }

  async function api(method, path, body) {
    const init = { method, cache: 'no-store', headers: { Accept: 'application/json' } };
    if (method !== 'GET' && method !== 'DELETE') {
      init.headers['Content-Type'] = 'application/json';
      init.body = JSON.stringify(body || {});
    }
    let res;
    try { res = await fetch(path, init); }
    catch (e) { return { ok: false, status: 0, error: 'Cannot reach backend (' + e.message + ').' }; }
    let data = null;
    let rawText = '';
    try { rawText = await res.text(); data = JSON.parse(rawText); } catch (e) {}
    if (!res.ok) {
      if (!data && res.status === 403 && /cloudflare|<title>\s*Blocked\s*<\/title>/i.test(rawText)) {
        return { ok: false, status: res.status, data: null, error: 'Request was blocked by the hosting firewall (HTTP 403).' };
      }
      const raw = data && (data.detail || data.message || data.error);
      let msg = 'HTTP ' + res.status;
      if (typeof raw === 'string') msg = raw;
      else if (Array.isArray(raw)) msg = raw.map((x) => (x && x.msg) || JSON.stringify(x)).join('; ');
      else if (raw) msg = JSON.stringify(raw);
      return { ok: false, status: res.status, data, error: msg };
    }
    return { ok: true, status: res.status, data };
  }

  const chip = (text, kind) => `<span class="chip ${kind || ''}">${esc(text)}</span>`;
  const kindOf = (s) => ({ done: 'ok', running: 'ok', ready: 'ok', succeeded: 'ok', queued: 'warn', preparing: 'warn', starting: 'warn', stopped: 'warn', failed: 'bad' }[String(s).toLowerCase()] || '');

  const S = {
    analysisId: store.get('analysisId', null),
    defaults: { provider: 'opencode', opencode_model: 'opencode/deepseek-v4.1-flash-free', openai_base_url: 'https://api.openai.com/v1' },
    llm: store.get('llm', null),
    apiKey: '', // kept in memory only, never persisted to localStorage
    hfToken: '', // optional Hugging Face token, kept in memory only
    logsOpen: {}, // deployment_id -> boolean, persists across polling & tab switches
    maxStage: {}, // analysis_id -> highest stage index reached (monotonic)
    timers: [],
    sources: []
  };
  const clearTimers = () => {
    S.timers.forEach(clearInterval);
    S.timers = [];
    S.sources.forEach((es) => { try { es.close(); } catch (e) {} });
    S.sources = [];
  };
  const every = (fn, ms) => { S.timers.push(setInterval(fn, ms)); };

  async function health() {
    const r = await api('GET', '/api/health');
    const el = $('#health');
    if (!r.ok) { el.innerHTML = `<span class="dot off"></span>Backend offline`; return; }
    if (r.data.defaults) {
      S.defaults = r.data.defaults;
      if (!S.llm) {
        S.llm = {
          provider: S.defaults.provider,
          base_url: S.defaults.openai_base_url,
          model: S.defaults.provider === 'opencode' ? S.defaults.opencode_model : ''
        };
      }
    }
    const t = r.data.tools || {};
    if (!t.opencode && (!S.llm || S.llm.provider === 'opencode')) {
      S.llm = {
        provider: 'openai',
        base_url: S.defaults.openai_base_url || 'https://api.openai.com/v1',
        model: (S.llm && S.llm.model && !S.llm.model.startsWith('opencode/')) ? S.llm.model : ''
      };
      store.set('llm', S.llm);
      const tabOpenai = $('#tab-openai');
      if (tabOpenai && $('#tab-opencode')?.classList.contains('active')) tabOpenai.click();
    }
    const statusLine = [t.rea ? 'REA' : '', t.opencode ? 'OpenCode' : '', t.colab ? 'Colab' : ''].filter(Boolean).join(' · ');
    el.innerHTML = `<span class="dot on"></span>Backend online<br><span class="fine">${esc(r.data.rea_package)}${statusLine ? ' · ' + esc(statusLine) : ''}</span>`;
  }

  function renderMd(md) {
    const lines = String(md || '').split(/\r?\n/);
    const out = [];
    let inCode = false, listTag = '', inTable = false;
    const inline = (s) => esc(s)
      .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, (_, t, u) => `<a href="${esc(u)}" target="_blank" rel="noopener noreferrer">${t}</a>`)
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>');
    const closeList = () => { if (listTag) { out.push(`</${listTag}>`); listTag = ''; } };
    const closeTable = () => { if (inTable) { out.push('</tbody></table>'); inTable = false; } };
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (line.startsWith('```') || line.startsWith('~~~~')) {
        closeList(); closeTable();
        if (!inCode) { out.push('<pre><code>'); inCode = true; }
        else { out.push('</code></pre>'); inCode = false; }
        continue;
      }
      if (inCode) { out.push(esc(line) + '\n'); continue; }
      if (/^\|.+\|$/.test(line.trim())) {
        closeList();
        const cells = line.trim().slice(1, -1).split('|').map((c) => c.trim());
        if (!inTable && i + 1 < lines.length && /^\|[\s:|-]+\|$/.test(lines[i + 1].trim())) {
          out.push(`<table><thead><tr>${cells.map((c) => `<th>${inline(c)}</th>`).join('')}</tr></thead><tbody>`);
          inTable = true;
          i++;
          continue;
        }
        if (inTable) { out.push(`<tr>${cells.map((c) => `<td>${inline(c)}</td>`).join('')}</tr>`); continue; }
      }
      closeTable();
      if (/^###\s+/.test(line)) { closeList(); out.push(`<h3>${inline(line.slice(4))}</h3>`); }
      else if (/^##\s+/.test(line)) { closeList(); out.push(`<h2>${inline(line.slice(3))}</h2>`); }
      else if (/^#\s+/.test(line)) { closeList(); out.push(`<h1>${inline(line.slice(2))}</h1>`); }
      else if (/^-\s+/.test(line)) {
        if (listTag !== 'ul') { closeList(); out.push('<ul>'); listTag = 'ul'; }
        out.push(`<li>${inline(line.slice(2))}</li>`);
      } else if (/^\d+\.\s+/.test(line)) {
        if (listTag !== 'ol') { closeList(); out.push('<ol>'); listTag = 'ol'; }
        out.push(`<li>${inline(line.replace(/^\d+\.\s+/, ''))}</li>`);
      } else if (!line.trim()) { closeList(); }
      else { closeList(); out.push(`<p>${inline(line)}</p>`); }
    }
    closeList(); closeTable();
    if (inCode) out.push('</code></pre>');
    return out.join('');
  }

  const STEPS = [
    ['fetch', 'Fetch Hugging Face metadata & configs'],
    ['placeholder', 'Build link-only sparse / pickle placeholders'],
    ['rea', 'Inspect model artifacts with REA'],
    ['agent', 'Analyze model & generate Gradio app'],
    ['validate', 'Validate syntax, PyPI & safety rules'],
    ['deploy', 'Ready for Local or Google Colab deployment']
  ];

  function spineForJob(j) {
    const status = j.status;
    const idxMap = { fetch: 0, placeholder: 1, rea: 2, agent: 3, validate: 4, done: 6 };
    const rawIdx = status === 'done' ? 6 : (idxMap[j.stage] ?? 0);
    const prevIdx = S.maxStage[j.id] ?? 0;
    const activeIdx = status === 'done' ? 6 : Math.max(prevIdx, rawIdx);
    S.maxStage[j.id] = activeIdx;
    return `<ol class="spine">${STEPS.map(([, label], idx) => {
      let cls = '', note = '';
      if (status === 'done') cls = 'ok';
      else if (status === 'failed') cls = idx <= activeIdx ? (idx === activeIdx ? 'failed' : 'ok') : '';
      else if (idx < activeIdx) cls = 'ok';
      else if (idx === activeIdx) { cls = 'active'; note = j.stage_note || j.stage || 'working'; }
      return `<li class="${cls}"><b>${esc(label)}</b><span>${esc(note)}</span></li>`;
    }).join('')}</ol>`;
  }

  function copyBtn(text, label) {
    const id = 'cp-' + Math.random().toString(36).slice(2, 9);
    setTimeout(() => {
      const el = document.getElementById(id);
      if (!el) return;
      el.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(text);
          const orig = el.textContent;
          el.textContent = 'Copied!';
          setTimeout(() => { el.textContent = orig; }, 1400);
        } catch (e) { toast('Copy failed', 'bad'); }
      });
    }, 0);
    return `<button type="button" class="btn sm" id="${id}">${esc(label || 'Copy')}</button>`;
  }

  function applyTheme(t) {
    document.documentElement.dataset.theme = t;
    store.set('theme', t);
    const btn = $('#theme-toggle');
    if (btn) btn.textContent = 'Theme: ' + (t === 'dark' ? 'Dark' : 'Light');
  }

  /* ---------- Views ---------- */
  const views = {};

  views.landing = () => `
  <div class="lp">
    <div class="lp-top"><b style="font:700 1.2rem var(--serif)">SnapDock</b><a class="btn" href="#/convert">Open workbench</a></div>
    <section class="lp-hero">
      <div>
        <h1>Inspect any public Hugging Face model without downloading weights, then deploy.</h1>
        <p class="lede">Paste a Hugging Face link. Headers and PyTorch pickle tables are fetched by HTTP Range 206, inspected statically by REA, and turned into a validated Gradio app for local or Google Colab deployment.</p>
        <div class="row"><a class="btn primary big" href="#/convert">Inspect a model</a><a class="btn big" href="#/report">Latest report</a></div>
      </div>
      <div><h3>Pipeline</h3><ol class="spine">${STEPS.map(([, n], i) => `<li style="--i:${i}"><b>${esc(n)}</b></li>`).join('')}</ol></div>
    </section>
    <section class="lp-facts">
      <div><h3>Zero-weight inspection</h3><p>Safetensors headers, GGUF prefixes, and PyTorch ZIP <code>data.pkl</code> entries are fetched via byte-range requests using NTFS sparse placeholders. No weights are downloaded.</p></div>
      <div><h3>Static safety checks</h3><p>Generated notebooks pin the commit SHA, block shell commands and unverified URLs, and check PyPI packages before delivery.</p></div>
      <div><h3>Local deployment</h3><p>Creates an isolated <code>.venv</code>, installs requirements, and launches the Gradio app on <code>127.0.0.1</code> with live logs, stop, and restart.</p></div>
      <div><h3>Google Colab deployment</h3><p>Exports a Colab-ready notebook (<code>colab_app.ipynb</code>) with <code>!pip install</code> and <code>share=True</code> for one-click cloud execution.</p></div>
    </section>
  </div>`;

  views.convert = () => `
  <h2>Inspect &amp; Generate</h2>
  <p class="lede">Enter a public Hugging Face model URL or <code>org/name</code>, choose your LLM provider, and start the analysis.</p>
  <div class="panel">
    <form id="cv-form">
      <label for="cv-url">Hugging Face model URL or org/name</label>
      <div class="row">
        <input class="grow" id="cv-url" type="text" placeholder="https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english" required>
        <button class="btn primary" type="submit" id="cv-go">Inspect &amp; Generate</button>
      </div>
      <div id="cv-key-warn" class="fine" style="display:none;margin-top:8px;color:var(--bad)">Enter an API key in LLM Provider Settings below to enable inspection (optional only for local Ollama).</div>
      <details style="margin-top:10px">
        <summary class="fine">Private or gated model? Add Hugging Face token (optional)</summary>
        <div style="margin-top:8px">
          <label for="cv-hf">Hugging Face Token (in memory only, never stored)</label>
          <input id="cv-hf" type="password" autocomplete="off" placeholder="hf_... (leave empty for public models)">
        </div>
      </details>
    </form>
  </div>

  <div class="panel" id="llm-cfg">
    <h3>Choose LLM Provider Method</h3>
    <div class="seg" role="tablist" aria-label="LLM Provider Method">
      <button type="button" id="tab-opencode" data-prov="opencode">OpenCode CLI (local / free models)</button>
      <button type="button" id="tab-openai" data-prov="openai">External API Key (OpenAI / Groq / OpenRouter / Gemini / Ollama)</button>
    </div>
    <div id="llm-api-box" style="display:none">
      <div class="row" style="margin-bottom:10px;gap:6px">
        <span class="fine">Presets:</span>
        <button type="button" class="preset" data-preset="https://api.openai.com/v1">OpenAI</button>
        <button type="button" class="preset" data-preset="https://api.groq.com/openai/v1">Groq</button>
        <button type="button" class="preset" data-preset="https://openrouter.ai/api/v1">OpenRouter</button>
        <button type="button" class="preset" data-preset="https://generativelanguage.googleapis.com/v1beta/openai">Gemini</button>
        <button type="button" class="preset" data-preset="http://127.0.0.1:11434/v1">Ollama (local)</button>
      </div>
      <div class="grid2" style="margin-bottom:12px">
        <div>
          <label for="llm-url">Base URL</label>
          <input id="llm-url" type="text" placeholder="https://api.openai.com/v1">
        </div>
        <div>
          <label for="llm-key">API Key (in memory only, never stored)</label>
          <input id="llm-key" type="password" autocomplete="off" placeholder="sk-... (optional for Ollama)">
        </div>
      </div>
    </div>
    <div class="grid2">
      <div>
        <label for="llm-model">Model name</label>
        <input id="llm-model" type="text" placeholder="opencode/deepseek-v4.1-flash-free">
      </div>
      <div>
        <label for="oc-list">Discovered models</label>
        <div class="row">
          <select id="oc-list" class="grow"><option value="">Click Discover models…</option></select>
          <button class="btn" type="button" id="oc-disc">Discover models</button>
        </div>
      </div>
    </div>
  </div>

  <div id="cv-job"></div>
  <div class="panel">
    <div class="row" style="margin-bottom:10px">
      <h3 class="grow" style="margin:0">Recent analyses</h3>
      <label class="sr-only" for="rc-q">Filter by model</label>
      <input id="rc-q" type="text" placeholder="Filter by model…" style="max-width:220px;padding:7px 10px">
      <label class="sr-only" for="rc-st">Filter by status</label>
      <select id="rc-st" style="max-width:130px;padding:7px 10px">
        <option value="">All statuses</option>
        <option value="done">Done</option>
        <option value="running">Running</option>
        <option value="queued">Queued</option>
        <option value="failed">Failed</option>
      </select>
    </div>
    <div id="cv-recent"><p class="empty">Loading…</p></div>
  </div>`;

  views.convert.after = () => {
    const mod = $('#llm-model'), burl = $('#llm-url'), key = $('#llm-key');
    const llmCfg = S.llm || { provider: S.defaults.provider, base_url: S.defaults.openai_base_url, model: S.defaults.provider === 'opencode' ? S.defaults.opencode_model : '' };
    let curProv = llmCfg.provider || S.defaults.provider;
    mod.value = llmCfg.model || '';
    burl.value = llmCfg.base_url || S.defaults.openai_base_url;
    key.value = S.apiKey || '';
    const hf = $('#cv-hf');
    hf.value = S.hfToken || '';
    hf.addEventListener('input', () => { S.hfToken = hf.value; });

    function isLocalUrl(u) {
      return /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(?::\d+)?(?:\/|$)/i.test((u || '').trim());
    }
    function syncFields() {
      const isOc = curProv === 'opencode';
      $('#tab-opencode').classList.toggle('active', isOc);
      $('#tab-openai').classList.toggle('active', !isOc);
      $('#llm-api-box').style.display = isOc ? 'none' : '';
      mod.placeholder = isOc ? S.defaults.opencode_model : 'gpt-4o-mini / llama-3.3-70b-versatile / etc.';
      S.apiKey = key.value.trim();
      const curUrl = burl.value.trim();
      const presets = [
        'https://api.openai.com/v1',
        'https://api.groq.com/openai/v1',
        'https://openrouter.ai/api/v1',
        'https://generativelanguage.googleapis.com/v1beta/openai',
        'http://127.0.0.1:11434/v1'
      ];
      if (S.apiKey && (!curUrl || presets.includes(curUrl))) {
        if (S.apiKey.startsWith('AIza')) burl.value = 'https://generativelanguage.googleapis.com/v1beta/openai';
        else if (S.apiKey.startsWith('gsk_')) burl.value = 'https://api.groq.com/openai/v1';
        else if (S.apiKey.startsWith('sk-or-')) burl.value = 'https://openrouter.ai/api/v1';
        else if (S.apiKey.startsWith('sk-')) burl.value = 'https://api.openai.com/v1';
      }
      const needsKey = !isOc && !isLocalUrl(burl.value) && !S.apiKey;
      const goBtn = $('#cv-go');
      const keyWarn = $('#cv-key-warn');
      if (goBtn) {
        goBtn.disabled = needsKey;
        goBtn.title = needsKey ? 'Enter an API key in LLM Provider Settings first' : '';
      }
      if (keyWarn) keyWarn.style.display = needsKey ? '' : 'none';
      S.llm = { provider: curProv, base_url: burl.value.trim(), model: mod.value.trim() };
      store.set('llm', S.llm);
    }
    document.querySelectorAll('[data-prov]').forEach((b) => b.addEventListener('click', () => {
      curProv = b.dataset.prov;
      if (curProv === 'openai' && mod.value.startsWith('opencode/')) mod.value = '';
      if (curProv === 'opencode' && !mod.value) mod.value = S.defaults.opencode_model;
      $('#oc-list').innerHTML = '<option value="">Click Discover models…</option>';
      syncFields();
    }));
    document.querySelectorAll('[data-preset]').forEach((b) => b.addEventListener('click', () => {
      burl.value = b.dataset.preset;
      syncFields();
    }));
    [mod, burl].forEach((el) => el.addEventListener('change', syncFields));
    burl.addEventListener('input', syncFields);
    key.addEventListener('input', syncFields);
    key.addEventListener('change', syncFields);
    key.addEventListener('paste', () => setTimeout(syncFields, 0));
    syncFields();
    setTimeout(syncFields, 250);

    $('#oc-disc').addEventListener('click', async () => {
      syncFields();
      const r = curProv === 'opencode'
        ? await api('GET', '/api/opencode/models')
        : await api('POST', '/api/llm/models', { llm: { base_url: S.llm.base_url, api_key: S.apiKey } });
      if (!r.ok || !r.data.available) { toast((r.data && r.data.error) || r.error || 'Could not list models', 'bad'); return; }
      $('#oc-list').innerHTML = r.data.models.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join('') || '<option value="">No models found</option>';
      if (r.data.models.length && !mod.value) { mod.value = r.data.models[0]; syncFields(); }
      toast(`Found ${r.data.models.length} models`, 'ok');
    });
    $('#oc-list').addEventListener('change', () => {
      if ($('#oc-list').value) { mod.value = $('#oc-list').value; syncFields(); }
    });

    let cachedRows = [];
    function renderRecentList() {
      const q = ($('#rc-q').value || '').trim().toLowerCase();
      const st = $('#rc-st').value;
      const rows = cachedRows.filter((a) =>
        (!q || a.model_id.toLowerCase().includes(q))
        && (!st || a.status === st));
      if (!rows.length) { $('#cv-recent').innerHTML = '<p class="empty">No matching analyses.</p>'; return; }
      $('#cv-recent').innerHTML = `<ul class="clean">${rows.map((a) => `
        <li class="row">
          <span class="grow"><b>${esc(a.model_id)}</b> <span class="fine">(${esc(a.llm_model)})</span></span>
          ${chip(a.status, kindOf(a.status))}
          <button class="btn" data-open="${a.id}">Open</button>
          ${(a.status === 'running' || a.status === 'queued') ? `<button class="btn danger" data-stop="${a.id}">Stop</button>` : ''}
          <button class="btn danger" data-del="${a.id}" ${a.status === 'running' ? 'disabled' : ''}>Delete</button>
        </li>`).join('')}</ul>`;
      document.querySelectorAll('[data-open]').forEach((b) => b.addEventListener('click', () => {
        S.analysisId = Number(b.dataset.open);
        store.set('analysisId', S.analysisId);
        poll().then(watchJob);
      }));
      document.querySelectorAll('[data-stop]').forEach((b) => b.addEventListener('click', async () => {
        const id = Number(b.dataset.stop);
        b.disabled = true;
        b.textContent = 'Stopping…';
        const res = await api('POST', '/api/analyses/' + id + '/cancel', {});
        if (!res.ok) { toast(res.error, 'bad'); loadRecent(); return; }
        toast('Analysis stopped', 'ok');
        loadRecent();
        if (S.analysisId === id) poll();
      }));
      document.querySelectorAll('[data-del]').forEach((b) => b.addEventListener('click', async () => {
        const id = Number(b.dataset.del);
        if (!window.confirm('Delete this analysis?')) return;
        const res = await api('DELETE', '/api/analyses/' + id);
        if (!res.ok) { toast(res.error, 'bad'); return; }
        if (S.analysisId === id) { S.analysisId = null; store.set('analysisId', null); }
        toast('Analysis deleted', 'ok');
        loadRecent();
        poll();
      }));
    }
    $('#rc-q').addEventListener('input', renderRecentList);
    $('#rc-st').addEventListener('change', renderRecentList);

    async function loadRecent() {
      const r = await api('GET', '/api/analyses');
      if (!r.ok) { $('#cv-recent').innerHTML = errBox(r.error); return; }
      cachedRows = r.data.analyses || [];
      if (!S.analysisId && cachedRows.length) { S.analysisId = cachedRows[0].id; store.set('analysisId', S.analysisId); }
      renderRecentList();
    }

    function renderJob(j) {
      const live = j.status === 'queued' || j.status === 'running';
      const fe = j.error ? friendlyError(j.error) : null;
      $('#cv-job').innerHTML = `<div class="panel">
        <div class="row"><h3 class="grow">${esc(j.model_id)}</h3>${chip(j.status, kindOf(j.status))}${live ? '<button type="button" class="btn danger sm" id="cv-cancel">Stop analysis</button>' : ''}</div>
        <p class="fine">LLM: <code>${esc(j.llm_model)}</code> ${j.commit_sha ? `· Commit: <code>${esc(j.commit_sha)}</code>` : ''}</p>
        ${fe ? `<div class="note bad"><b>${esc(fe.title)}:</b> ${esc(fe.msg)}<br><span class="fine"><b>What to do:</b> ${esc(fe.hint)}</span></div>` : ''}
        ${spineForJob(j)}
        ${j.status === 'done' ? `<div class="row" style="margin-top:12px">
          <a class="btn primary" href="#/report">View Report</a>
          <a class="btn" href="#/files">Files &amp; Zip</a>
          <a class="btn" href="#/local">Run Locally</a>
          <a class="btn" href="#/colab">Deploy to Colab</a>
        </div>` : ''}
      </div>`;
      const cb = $('#cv-cancel');
      if (cb) {
        cb.addEventListener('click', async () => {
          cb.disabled = true;
          cb.textContent = 'Stopping…';
          clearTimers();
          const res = await api('POST', '/api/analyses/' + j.id + '/cancel', {});
          if (!res.ok) { toast(res.error, 'bad'); poll(); return; }
          toast('Analysis stopped', 'ok');
          loadRecent();
          poll();
        });
      }
    }

    function watchJob() {
      clearTimers();
      if (!S.analysisId) { $('#cv-job').innerHTML = ''; return; }
      if (window.EventSource) {
        const es = new EventSource('/api/analyses/' + S.analysisId + '/stream');
        S.sources.push(es);
        es.onmessage = (ev) => {
          const j = JSON.parse(ev.data);
          renderJob(j);
          if (j.status === 'done' || j.status === 'failed') { es.close(); loadRecent(); }
        };
        es.onerror = () => { es.close(); every(poll, 2500); };
      } else {
        every(poll, 2500);
      }
    }

    async function poll() {
      if (!S.analysisId) { $('#cv-job').innerHTML = ''; return; }
      const r = await api('GET', '/api/analyses/' + S.analysisId);
      if (!r.ok) {
        if (r.status === 404) {
          S.analysisId = null;
          store.set('analysisId', null);
          clearTimers();
          $('#cv-job').innerHTML = '';
          return;
        }
        $('#cv-job').innerHTML = errBox(r.error); return;
      }
      renderJob(r.data);
      if (r.data.status === 'done' || r.data.status === 'failed') {
        clearTimers();
        loadRecent();
      }
    }

    $('#cv-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      syncFields();
      S.apiKey = key.value.trim();
      S.hfToken = hf.value.trim();
      if (S.llm.provider === 'openai' && !isLocalUrl(S.llm.base_url) && !S.apiKey) {
        toast('Please enter your API key for the selected provider before starting inspection.', 'bad');
        return;
      }
      const payload = {
        model_url: $('#cv-url').value.trim(),
        hf_token: S.hfToken.trim(),
        llm: {
          provider: S.llm.provider,
          base_url: S.llm.provider === 'openai' ? S.llm.base_url : '',
          model: S.llm.model,
          api_key: S.llm.provider === 'openai' ? S.apiKey : ''
        }
      };
      const r = await api('POST', '/api/analyses', payload);
      if (!r.ok) { toast(r.error, 'bad'); return; }
      S.analysisId = r.data.id;
      store.set('analysisId', S.analysisId);
      toast('Analysis started', 'ok');
      loadRecent();
      poll();
      watchJob();
    });

    loadRecent();
    poll().then(watchJob);
  };

  async function mountSwitcher(container, onChange, onlyDone) {
    const r = await api('GET', '/api/analyses');
    if (!r.ok) return;
    let rows = r.data.analyses || [];
    if (onlyDone) rows = rows.filter((a) => a.status === 'done');
    if (!rows.length) { container.innerHTML = ''; return; }
    if (!rows.some((a) => a.id === S.analysisId)) {
      S.analysisId = rows[0].id;
      store.set('analysisId', S.analysisId);
    }
    container.innerHTML = `<div class="panel" style="padding:12px 16px"><div class="row">
      <label for="sw-id" style="margin:0;white-space:nowrap">Selected model:</label>
      <select id="sw-id" class="grow">${rows.map((a) =>
        `<option value="${a.id}" ${a.id === S.analysisId ? 'selected' : ''}>${esc(a.model_id)} (${esc(a.llm_model)})</option>`
      ).join('')}</select>
    </div></div>`;
    container.querySelector('#sw-id').addEventListener('change', (e) => {
      S.analysisId = Number(e.target.value);
      store.set('analysisId', S.analysisId);
      onChange();
    });
  }

  async function needAnalysis(el) {
    if (!S.analysisId) { el.innerHTML = '<p class="empty">No analysis selected. Start or pick one in <a href="#/convert">Inspect &amp; Generate</a>.</p>'; return null; }
    const r = await api('GET', '/api/analyses/' + S.analysisId);
    if (!r.ok) { el.innerHTML = errBox(r.error); return null; }
    if (r.data.status !== 'done') {
      el.innerHTML = `<div class="note warn">Analysis for <b>${esc(r.data.model_id)}</b> is <b>${esc(r.data.status)}</b>. <a href="#/convert">Return to Inspect &amp; Generate</a></div>`;
      return null;
    }
    return r.data;
  }

  function parseHardware(md) {
    const pick = (re) => { const m = (md || '').match(re); return m ? m[1].trim() : ''; };
    return {
      params: pick(/^- Parameters:\s*(.+)$/m),
      weights: pick(/^- Weights:\s*(.+)$/m),
      gpuNeeded: pick(/^- GPU needed:\s*(.+)$/m),
      ram: pick(/^- RAM \(system\):\s*(.+)$/m),
      vram: pick(/^- GPU VRAM:\s*(.+)$/m),
      rec: pick(/^- Recommended hardware:\s*(.+)$/m)
    };
  }

  views.report = () => '<h2>Report</h2><div id="rp-sw"></div><div id="rp"></div>';
  views.report.after = async () => {
    const render = async () => {
      const el = $('#rp');
      const a = await needAnalysis(el);
      if (!a) return;
      let rea = [];
      try { rea = JSON.parse(a.rea_raw || '[]'); } catch (e) {}
      const hw = a.hardware || {};
      el.innerHTML = `
        <div class="panel">
          <div class="row"><h3 class="grow">${esc(a.model_id)}</h3>${chip('done', 'ok')}</div>
          <dl class="kv">
            <dt>Commit</dt><dd class="mono">${esc(a.commit_sha || '—')} ${a.commit_sha ? copyBtn(a.commit_sha, 'Copy') : ''}</dd>
            <dt>LLM</dt><dd class="mono">${esc(a.llm_model)}</dd>
            ${hw.weights ? `<dt>Size</dt><dd>${esc(hw.weights)}${hw.params ? ` (${esc(hw.params)} params)` : ''}</dd>` : ''}
            ${hw.compute ? `<dt>Compute</dt><dd>${esc(hw.compute)}</dd>` : ''}
            ${hw.ram ? `<dt>Est. RAM</dt><dd>${esc(hw.ram)}</dd>` : ''}
            ${hw.vram ? `<dt>Est. GPU VRAM</dt><dd>${esc(hw.vram)}</dd>` : ''}
          </dl>
        </div>
        <div class="panel md-body"><h3>Generated Report</h3>${renderMd(a.report_md)}</div>
        <details class="panel"><summary>Raw REA findings (${rea.length} file(s))</summary><pre>${esc(JSON.stringify(rea, null, 2))}</pre></details>
        <div class="row">
          <a class="btn primary" href="/api/analyses/${a.id}/files/package.zip">Download All (.zip)</a>
          <a class="btn" href="#/files">Files</a>
          <a class="btn" href="#/local">Run Locally</a>
          <a class="btn" href="#/colab">Deploy to Colab</a>
        </div>`;
    };
    await mountSwitcher($('#rp-sw'), render, true);
    render();
  };

  views.files = () => '<h2>Files</h2><div id="fl-sw"></div><div id="fl"></div>';
  views.files.after = async () => {
    const render = async () => {
      const el = $('#fl');
      const a = await needAnalysis(el);
      if (!a) return;
      const base = `/api/analyses/${a.id}/files`;
      let codePreview = '';
      try {
        const nb = JSON.parse(a.notebook_json || '{}');
        codePreview = (nb.cells || [])
          .filter((c) => c.cell_type === 'code')
          .map((c, i) => `# --- Cell ${i + 1} ---\n` + (Array.isArray(c.source) ? c.source.join('') : (c.source || '')))
          .join('\n\n');
      } catch (e) {}
      el.innerHTML = `
        <div class="panel">
          <h3>${esc(a.model_id)}</h3>
          <p class="fine">All generated files are ready for download.</p>
          <div class="row" style="margin:14px 0">
            <a class="btn primary" href="${base}/package.zip">Download All (.zip)</a>
            <a class="btn" href="${base}/colab_app.ipynb">Download Colab Notebook</a>
            <a class="btn" href="${base}/app.ipynb">app.ipynb</a>
            <a class="btn" href="${base}/report.md">report.md</a>
            <a class="btn" href="${base}/requirements.txt">requirements.txt</a>
            <a class="btn" href="${base}/run.bat">run.bat</a>
          </div>
        </div>
        <div class="panel"><div class="row" style="margin-bottom:8px"><h3 class="grow" style="margin:0">requirements.txt</h3>${copyBtn(a.requirements_txt || '', 'Copy')}</div><pre>${esc(a.requirements_txt || '')}</pre></div>
        ${codePreview ? `<div class="panel"><div class="row" style="margin-bottom:8px"><h3 class="grow" style="margin:0">app.ipynb code preview</h3>${copyBtn(codePreview, 'Copy code')}</div><pre>${esc(codePreview)}</pre></div>` : ''}`;
    };
    await mountSwitcher($('#fl-sw'), render, true);
    render();
  };

  /* ---------- Deployments (Local & Google Colab) ---------- */
  const CONSENT = {
    local: [
      ['untrusted_code', 'The generated app and its dependencies come from a public repository and are treated as untrusted code.'],
      ['local_no_sandbox', 'Local execution is not a security sandbox. Review app.ipynb / requirements.txt before deploying locally.']
    ],
    colab: [
      ['untrusted_code', 'The generated app and its dependencies will be executed on a Google Colab runtime.'],
      ['colab_provisioning', 'Colab runtimes run in your own Google account and use your quota/compute units.'],
      ['public_share_url', 'The Colab notebook enables Gradio share=True so anyone with the public link can access the demo while it runs.']
    ]
  };

  const consentHtml = (mode) => CONSENT[mode].map(([k, t]) =>
    `<label class="check"><input type="checkbox" data-consent="${k}"><span>${esc(t)}</span></label>`).join('');

  function readConsent() {
    const c = {};
    document.querySelectorAll('[data-consent]').forEach((x) => { c[x.dataset.consent] = x.checked; });
    return c;
  }

  function depCard(d, isOpen) {
    const lu = safeUrl(d.local_url), pu = safeUrl(d.public_url);
    const live = ['preparing', 'starting', 'running'].includes(d.state);
    return `<div class="panel">
      <div class="row"><h3 class="grow">${esc(d.mode)} deployment · ${esc(d.model_id)}</h3>${chip(d.state, kindOf(d.state))}</div>
      <div class="bar"><i style="width:${Number(d.progress) || 0}%"></i></div>
      <dl class="kv" style="margin-top:12px">
        <dt>Stage</dt><dd>${esc(d.stage)}</dd>
        ${lu ? `<dt>Local URL</dt><dd><a href="${esc(lu)}" target="_blank" rel="noopener noreferrer">${esc(lu)}</a> ${copyBtn(lu, 'Copy')}</dd>` : ''}
        ${pu ? `<dt>Public URL</dt><dd><a href="${esc(pu)}" target="_blank" rel="noopener noreferrer">${esc(pu)}</a> ${copyBtn(pu, 'Copy')}</dd>` : ''}
        ${d.outcome_reason ? `<dt>Status</dt><dd>${esc(d.outcome_reason)}</dd>` : ''}
      </dl>
      ${d.error ? errBox(d.error.message || JSON.stringify(d.error)) : ''}
      ${(d.warnings || []).length ? `<div class="note warn" style="margin-top:10px">${d.warnings.map(esc).join('<br>')}</div>` : ''}
      <div class="row" style="margin-top:12px">
        ${d.mode === 'colab' ? `<a class="btn" href="/api/deployments/${esc(d.deployment_id)}/colab_app.ipynb">Download colab_app.ipynb</a>${d.colab_session ? `<button class="btn danger" data-act="stop" ${live ? '' : 'disabled'}>Stop</button><button class="btn" data-act="restart" ${live ? 'disabled' : ''}>Restart</button>` : ''}` : ''}
        ${d.mode === 'local' ? `<button class="btn danger" data-act="stop" ${live ? '' : 'disabled'}>Stop</button><button class="btn" data-act="restart" ${live ? 'disabled' : ''}>Restart</button>` : ''}
        <button class="btn" data-act="delete">Delete</button>
      </div>
      ${d.diagnostics ? `<div style="margin-top:12px">
        <button type="button" class="btn" id="dep-logs-toggle">${isOpen ? '▲ Hide Logs &amp; diagnostics' : '▼ Show Logs &amp; diagnostics'}</button>
        <pre id="dep-logs-pre" style="margin-top:8px;display:${isOpen ? 'block' : 'none'}">${esc(d.diagnostics)}</pre>
      </div>` : ''}
    </div>`;
  }

  function mountDeployments(mode, target) {
    let sel = store.get('dep.' + mode, '');
    let lastMeta = '';
    let lastDiag = '';
    let rowsCache = [];

    function renderDep(dep, rows, force) {
      if (dep && S.logsOpen[dep.deployment_id] === undefined) {
        S.logsOpen[dep.deployment_id] = (dep.state === 'failed');
      }
      const isOpen = dep ? !!S.logsOpen[dep.deployment_id] : false;
      const metaKey = dep
        ? JSON.stringify([dep.deployment_id, dep.state, dep.stage, dep.progress, dep.local_url, dep.public_url, dep.error, !!dep.diagnostics, rows.map((x) => x.deployment_id + x.state)])
        : 'empty-' + rows.length;

      const existingPre = target.querySelector('#dep-logs-pre');
      if (!force && metaKey === lastMeta && dep && existingPre) {
        if ((dep.diagnostics || '') !== lastDiag) {
          lastDiag = dep.diagnostics || '';
          existingPre.textContent = lastDiag;
          if (isOpen) existingPre.scrollTop = existingPre.scrollHeight;
        }
        return;
      }

      lastMeta = metaKey;
      lastDiag = dep ? (dep.diagnostics || '') : '';
      let html = dep ? depCard(dep, isOpen) : '<p class="empty">No ' + mode + ' deployment yet.</p>';
      if (rows.length > 1) {
        html += `<div class="panel"><h3>All ${mode} deployments</h3><ul class="clean">${rows.map((x) => {
          const when = x.created_at ? new Date(x.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '';
          return `<li class="row"><span class="grow"><b>${esc(x.model_id)}</b>${x.gpu ? ` <span class="fine">(${esc(x.gpu)})</span>` : ''}${when ? ` <span class="fine">· ${esc(when)}</span>` : ''}</span>${chip(x.state, kindOf(x.state))}<button class="btn" data-pick="${esc(x.deployment_id)}">Show</button></li>`;
        }).join('')}</ul></div>`;
      }
      target.innerHTML = html;
      const toggleBtn = target.querySelector('#dep-logs-toggle');
      const preEl = target.querySelector('#dep-logs-pre');
      if (toggleBtn && preEl && dep) {
        toggleBtn.addEventListener('click', () => {
          const next = !S.logsOpen[dep.deployment_id];
          S.logsOpen[dep.deployment_id] = next;
          preEl.style.display = next ? 'block' : 'none';
          toggleBtn.innerHTML = next ? '&#9650; Hide Logs &amp; diagnostics' : '&#9660; Show Logs &amp; diagnostics';
        });
      }
      target.querySelectorAll('[data-pick]').forEach((b) => b.addEventListener('click', () => { sel = b.dataset.pick; store.set('dep.' + mode, sel); watch(true); }));
      target.querySelectorAll('[data-act]').forEach((b) => b.addEventListener('click', async () => {
        const act = b.dataset.act;
        if (act === 'delete' && !window.confirm('Delete this deployment?')) return;
        b.disabled = true;
        if (act === 'stop') b.textContent = 'Stopping…';
        const res = act === 'delete'
          ? await api('DELETE', '/api/deployments/' + encodeURIComponent(sel))
          : await api('POST', '/api/deployments/' + encodeURIComponent(sel) + '/' + act, {});
        if (!res.ok) toast(res.error, 'bad');
        else if (act === 'delete') { delete S.logsOpen[sel]; sel = ''; store.set('dep.' + mode, ''); toast('Deployment deleted', 'ok'); }
        else if (act === 'stop') toast('Deployment stopped', 'ok');
        watch(true);
      }));
    }

    async function tick(force) {
      const list = await api('GET', '/api/deployments?mode=' + mode);
      rowsCache = list.ok ? list.data.deployments : [];
      if (!sel && rowsCache.length) sel = rowsCache[0].deployment_id;
      let dep = null;
      if (sel) {
        const r = await api('GET', '/api/deployments/' + encodeURIComponent(sel) + '?diagnostics=1');
        if (r.ok) dep = r.data;
        else { sel = ''; store.set('dep.' + mode, ''); }
      }
      renderDep(dep, rowsCache, force);
    }

    function watch(force) {
      clearTimers();
      tick(force).then(() => {
        if (sel && window.EventSource) {
          const es = new EventSource('/api/deployments/' + encodeURIComponent(sel) + '/stream');
          S.sources.push(es);
          es.onmessage = (ev) => { renderDep(JSON.parse(ev.data), rowsCache, false); };
          es.onerror = () => { es.close(); };
        }
        every(() => tick(false), 3000);
      });
    }

    watch(true);
    return { select(id) { sel = id; store.set('dep.' + mode, id); watch(true); } };
  }

  async function triggerDeploy(mode, options, errEl, pane) {
    const a = await needAnalysis(errEl);
    if (!a) return;
    const r = await api('POST', '/api/deployments/' + mode, { analysis_id: a.id, consent: readConsent(), options });
    if (!r.ok) {
      const fe = friendlyError(r.error);
      errEl.innerHTML = `<div class="note bad"><b>${esc(fe.title)}:</b> ${esc(fe.msg)}<br><span class="fine"><b>What to do:</b> ${esc(fe.hint)}</span></div>`;
      showErrorPopup(r.error);
      return;
    }
    errEl.innerHTML = '';
    toast(mode + ' deployment created', 'ok');
    pane.select(r.data.deployment_id);
  }

  views.local = () => `
    <h2>Run locally</h2>
    <p class="lede">Creates (or reuses) a per-model <code>.venv</code>, installs <code>requirements.txt</code>, and starts the generated Gradio app on <code>127.0.0.1</code> (no startup time limit).</p>
    <div id="lc-sw"></div>
    <div id="lc-hw"></div>
    <div class="panel">
      <h3>Consent</h3>
      ${consentHtml('local')}
      <div style="max-width:260px;margin:10px 0"><label for="lc-st">Startup timeout (seconds, optional)</label><input id="lc-st" type="number" min="30" placeholder="no limit"></div>
      <div id="lc-err" style="margin:10px 0"></div>
      <button class="btn primary" id="lc-go">Deploy locally</button>
    </div>
    <div id="lc-dep"></div>`;

  views.local.after = async () => {
    const pane = mountDeployments('local', $('#lc-dep'));
    const loadHw = async () => {
      if (!S.analysisId) { $('#lc-hw').innerHTML = ''; return; }
      const r = await api('GET', '/api/analyses/' + S.analysisId);
      if (r.ok && r.data.hardware) {
        const hw = r.data.hardware;
        $('#lc-hw').innerHTML = (hw.compute || hw.ram || hw.vram)
          ? `<div class="note">${hw.compute ? `<b>${esc(hw.compute)}</b> · ` : ''}Weights: ${esc(hw.weights || '—')} · RAM: ${esc(hw.ram || '—')} · VRAM: ${esc(hw.vram || '—')}</div>`
          : '';
      }
    };
    await mountSwitcher($('#lc-sw'), loadHw, true);
    loadHw();
    $('#lc-go').addEventListener('click', () => {
      const raw = $('#lc-st').value.trim();
      const opts = raw ? { startup_timeout: Number(raw) } : {};
      triggerDeploy('local', opts, $('#lc-err'), pane);
    });
  };

  views.colab = () => `
    <h2>Google Colab</h2>
    <p class="lede">Sign in with your Google account in one click, pick a GPU, and launch directly via the official Google Colab CLI (or download <code>colab_app.ipynb</code>).</p>
    <div id="cb-sw"></div>
    <div class="panel">
      <h3>Google Account (OAuth2)</h3>
      <div id="cb-auth"><p class="empty">Checking Colab CLI auth…</p></div>
    </div>
    <div class="panel">
      <h3>Runtime &amp; GPU Selection</h3>
      <div class="grid2">
        <div>
          <label for="cb-gpu">Accelerator / GPU</label>
          <select id="cb-gpu">
            <option value="T4">NVIDIA T4 GPU (recommended free/pro)</option>
          </select>
        </div>
        <div style="display:flex;align-items:flex-end;padding-bottom:8px">
          <label class="check" style="margin:0"><input type="checkbox" id="cb-hm"><span>Request High-RAM shape (Colab Pro/Pro+)</span></label>
        </div>
      </div>
      <div id="cb-sess" style="margin-top:10px"></div>
    </div>
    <div class="panel">
      <h3>Consent</h3>
      ${consentHtml('colab')}
      <div id="cb-err" style="margin:10px 0"></div>
      <button class="btn primary" id="cb-go">Deploy to Colab</button>
    </div>
    <div id="cb-dep"></div>`;

  views.colab.after = async () => {
    await mountSwitcher($('#cb-sw'), () => {}, true);
    const pane = mountDeployments('colab', $('#cb-dep'));
    const specs = await api('GET', '/api/colab/specs');
    if (specs.ok && specs.data.specs) {
      $('#cb-gpu').innerHTML = specs.data.specs.map((s) => `<option value="${esc(s.id)}">${esc(s.label)}</option>`).join('');
    }

    async function refreshAuth() {
      const r = await api('GET', '/api/colab/status');
      const el = $('#cb-auth');
      if (!r.ok) { el.innerHTML = errBox(r.error); return; }
      const s = r.data;
      if (!s.configured) {
        el.innerHTML = `<div class="note warn">Colab CLI not found. ${esc(s.setup || '')}</div>`;
        return;
      }
      if (s.authenticated) {
        el.innerHTML = `<div class="row"><span class="grow">${chip('signed in', 'ok')} <b>${esc(s.email || 'Google Account')}</b></span><button class="btn" id="cb-out">Sign out</button></div>`;
        $('#cb-out').addEventListener('click', async () => { await api('POST', '/api/colab/logout', {}); refreshAuth(); });
        const sr = await api('GET', '/api/colab/sessions');
        $('#cb-sess').innerHTML = sr.ok && sr.data.sessions.length
          ? `<div class="row" style="margin-bottom:6px"><span class="fine grow">Active Colab sessions (${sr.data.sessions.length})</span><button class="btn danger" id="cb-stop-all">Stop all sessions</button></div><pre>${esc(sr.data.sessions.join('\n'))}</pre>`
          : '<p class="fine">No active Colab CLI sessions.</p>';
        const stopAll = $('#cb-stop-all');
        if (stopAll) {
          stopAll.addEventListener('click', async () => {
            if (!window.confirm('Stop all active Google Colab sessions?')) return;
            await api('POST', '/api/colab/stop-all', {});
            toast('Stopped active Colab sessions', 'ok');
            refreshAuth();
          });
        }
        return;
      }
      el.innerHTML = `
        <div class="row"><span class="grow">${chip('not signed in', 'warn')} <span class="fine">${esc(s.problem || 'Sign in to provision GPUs via Colab CLI')}</span></span>
        <button class="btn primary" id="cb-in">Sign in with Google</button></div>
        <div id="cb-oauth-box" style="display:none;margin-top:12px">
          <p class="fine">Google Sign-In opened in a new tab (<a id="cb-oauth-link" target="_blank" rel="noopener noreferrer">re-open link</a>). Approve access, copy the authorization code, and paste it below:</p>
          <div class="row">
            <input class="grow" id="cb-code" type="text" placeholder="Paste Google authorization code here…">
            <button class="btn primary" id="cb-finish">Complete Sign-In</button>
          </div>
        </div>`;
      $('#cb-sess').innerHTML = '';
      let pendingState = '';
      $('#cb-in').addEventListener('click', async () => {
        const l = await api('POST', '/api/colab/login', {});
        if (!l.ok) { toast(l.error, 'bad'); return; }
        pendingState = l.data.state_id;
        const u = safeUrl(l.data.authorization_url);
        if (u) {
          window.open(u, '_blank', 'noopener,noreferrer');
          $('#cb-oauth-link').href = u;
          $('#cb-oauth-box').style.display = '';
        }
      });
      $('#cb-finish').addEventListener('click', async () => {
        const code = $('#cb-code').value.trim();
        const res = await api('POST', '/api/colab/callback', { state_id: pendingState, code });
        if (!res.ok) { toast(res.error, 'bad'); return; }
        toast('Signed in to Google Colab!', 'ok');
        refreshAuth();
      });
    }

    refreshAuth();
    $('#cb-go').addEventListener('click', () => {
      triggerDeploy('colab', { gpu: $('#cb-gpu').value, high_mem: $('#cb-hm').checked, use_cli: true }, $('#cb-err'), pane);
    });
  };

  /* ---------- Router ---------- */
  function route() {
    clearTimers();
    const name = (location.hash.replace(/^#\/?/, '') || 'landing');
    const v = views[name] ? name : 'landing';
    document.body.dataset.view = v;
    document.querySelectorAll('[data-nav]').forEach((a) => {
      if (a.dataset.nav === v) a.setAttribute('aria-current', 'page');
      else a.removeAttribute('aria-current');
    });
    $('#view').innerHTML = views[v]();
    window.scrollTo(0, 0);
    if (views[v].after) Promise.resolve(views[v].after()).catch((e) => {
      $('#view').insertAdjacentHTML('afterbegin', `<div class="note bad">${esc(e.message)}</div>`);
    });
  }

  try { localStorage.removeItem('mfs.sidebarCollapsed'); } catch (e) {}
  const sysTheme = (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) ? 'dark' : 'light';
  applyTheme(store.get('theme', sysTheme));
  const tbtn = $('#theme-toggle');
  if (tbtn) tbtn.addEventListener('click', () => applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'));
  window.addEventListener('hashchange', route);
  health();
  setInterval(health, 10000);
  route();
})();
