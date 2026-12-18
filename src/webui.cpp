#include "phollama/webui.hpp"

namespace phollama {

const std::string& webui_favicon_svg() {
  static const std::string kSvg =
      R"SVG(<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#38bdf8"/><stop offset="100%" stop-color="#6366f1"/></linearGradient></defs><rect width="64" height="64" rx="14" fill="#0f172a"/><path d="M18 46V18h15c8 0 13 4.2 13 10.8S41 39.5 33 39.5h-7.5V46H18zm7.5-13h7c3.9 0 6-1.8 6-4.2s-2.1-4.3-6-4.3h-7V33z" fill="url(#g)"/><circle cx="46" cy="46" r="5" fill="#34d399"/></svg>)SVG";
  return kSvg;
}

const std::string& webui_index_html() {
  static const std::string kHtml = R"HTML(<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phollama — Local AI Inference Server</title>
<link rel="icon" type="image/svg+xml" href="/favicon.svg">
<style>
:root[data-theme="dark"]{
  --bg:#0b1120;--panel:#111827;--panel2:#1e293b;--border:#273449;
  --text:#e2e8f0;--muted:#94a3b8;--accent:#38bdf8;--accent2:#6366f1;
  --ok:#34d399;--warn:#fbbf24;--danger:#f87171;--code:#090f1d;
}
:root[data-theme="light"]{
  --bg:#f8fafc;--panel:#ffffff;--panel2:#f1f5f9;--border:#cbd5e1;
  --text:#0f172a;--muted:#475569;--accent:#0284c7;--accent2:#4f46e5;
  --ok:#059669;--warn:#d97706;--danger:#dc2626;--code:#f1f5f9;
}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.app{display:grid;grid-template-rows:52px 1fr;height:100vh}
header{display:flex;align-items:center;justify-content:space-between;padding:0 14px;background:var(--panel);border-bottom:1px solid var(--border);gap:10px}
.brand{display:flex;align-items:center;gap:9px;font-weight:700;font-size:15px}
.badge{font-size:11px;padding:2px 8px;border-radius:999px;background:rgba(56,189,248,.14);color:var(--accent);border:1px solid rgba(56,189,248,.3)}
.badge.online{background:rgba(52,211,153,.14);color:var(--ok);border-color:rgba(52,211,153,.35)}
.badge.offline{background:rgba(248,113,113,.15);color:var(--danger);border-color:rgba(248,113,113,.4)}
.controls{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
button,select,input,textarea{background:var(--panel2);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:6px 10px;font:inherit}
button{cursor:pointer;transition:.15s;white-space:nowrap}
button:hover{border-color:var(--accent)}
button.primary{background:linear-gradient(135deg,var(--accent),var(--accent2));color:#fff;border:none;font-weight:600}
button.active-tab{border-color:var(--accent);background:rgba(56,189,248,.16);color:var(--accent)}
button.danger{border-color:var(--danger);color:var(--danger)}
button.sm{font-size:11px;padding:3px 8px;border-radius:6px}
.shell{display:grid;grid-template-columns:236px 1fr 292px;min-height:0;overflow:hidden}
.shell.has-preview{grid-template-columns:220px 1fr 1fr 280px}
.shell.sidebar-hidden{grid-template-columns:1fr 292px}
.shell.sidebar-hidden.has-preview{grid-template-columns:1fr 1fr 280px}
.sidebar{display:flex;flex-direction:column;background:var(--panel);border-right:1px solid var(--border);min-height:0;padding:10px;gap:8px}
.shell.sidebar-hidden .sidebar{display:none}
.thread-list{flex:1;overflow-y:auto;display:flex;flex-direction:column;gap:4px}
.thread-item{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:7px 9px;border-radius:8px;cursor:pointer;border:1px solid transparent;font-size:13px}
.thread-item:hover{background:var(--panel2)}
.thread-item.active{background:var(--panel2);border-color:var(--accent)}
.thread-title{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1}
.thread-del{opacity:.55;font-size:12px;padding:1px 5px;border:none;background:transparent}
.thread-del:hover{opacity:1;color:var(--danger)}
.chat-pane{display:flex;flex-direction:column;min-height:0;position:relative}
.drop-overlay{display:none;position:absolute;inset:8px;border:2px dashed var(--accent);border-radius:12px;background:rgba(15,23,42,.82);z-index:20;align-items:center;justify-content:center;font-size:16px;font-weight:600;color:var(--accent)}
.drop-overlay.show{display:flex}
.arena-bar{display:none;align-items:center;gap:8px;padding:8px 14px;background:var(--panel);border-bottom:1px solid var(--border);font-size:12px;flex-wrap:wrap}
.arena-bar.show{display:flex}
.messages{flex:1;overflow-y:auto;padding:16px 18px;display:flex;flex-direction:column;gap:12px}
.msg{max-width:860px;width:100%;padding:12px 14px;border-radius:12px;border:1px solid var(--border);background:var(--panel)}
.msg.user{align-self:flex-end;background:rgba(56,189,248,.10);border-color:rgba(56,189,248,.32);max-width:740px}
.msg-role{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);margin-bottom:6px;display:flex;justify-content:space-between;align-items:center;gap:8px}
.msg-actions{display:flex;gap:4px}
.msg-body{white-space:pre-wrap;word-break:break-word}
.md{white-space:normal}
.md p{margin:0 0 8px}.md>:last-child{margin-bottom:0}
.md h1,.md h2,.md h3,.md h4,.md h5,.md h6{margin:12px 0 6px;line-height:1.3}
.md h1{font-size:1.35em}.md h2{font-size:1.2em}.md h3{font-size:1.08em}.md h4,.md h5,.md h6{font-size:1em}
.md ul,.md ol{margin:4px 0 8px;padding-left:22px}.md li{margin:2px 0}
.md code{font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--code);border:1px solid var(--border);border-radius:5px;padding:1px 5px}
.md blockquote{margin:6px 0 8px;padding:4px 10px;border-left:3px solid var(--border);color:var(--muted)}
.md hr{border:0;border-top:1px solid var(--border);margin:10px 0}
.md a{color:var(--accent)}
.md-table{overflow-x:auto;margin:8px 0}
.md table{border-collapse:collapse;font-size:13px}
.md th,.md td{border:1px solid var(--border);padding:6px 10px;text-align:left;vertical-align:top}
.md th{background:var(--panel2)}
.arena-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;width:100%;max-width:100%}
.arena-col{border:1px solid var(--border);border-radius:10px;background:var(--panel);padding:10px 12px;min-width:0}
.arena-col-head{display:flex;justify-content:space-between;align-items:center;font-size:11px;color:var(--accent);font-weight:700;margin-bottom:6px;padding-bottom:5px;border-bottom:1px solid var(--border)}
details.think{margin:6px 0 10px;padding:8px 10px;border-radius:8px;background:var(--panel2);border:1px solid var(--border)}
details.think summary{cursor:pointer;color:var(--muted);font-size:12px;font-weight:600}
details.think pre{margin:8px 0 0;white-space:pre-wrap;font-size:12px;color:var(--muted)}
.typing-indicator{display:inline-flex;align-items:center;gap:6px;padding:6px 2px;color:var(--muted);font-size:12.5px}
.typing-dots{display:inline-flex;align-items:center;gap:4px}
.typing-dots span{width:6px;height:6px;border-radius:50%;background:var(--accent);opacity:.35;animation:phPulse 1.2s ease-in-out infinite}
.typing-dots span:nth-child(2){animation-delay:.2s}
.typing-dots span:nth-child(3){animation-delay:.4s}
@keyframes phPulse{0%,80%,100%{transform:scale(.75);opacity:.35}40%{transform:scale(1.1);opacity:1}}
.code-wrap{margin:10px 0;border:1px solid var(--border);border-radius:10px;overflow:hidden;background:var(--code)}
.code-head{display:flex;justify-content:space-between;align-items:center;padding:5px 10px;background:var(--panel2);border-bottom:1px solid var(--border);font-size:11px;color:var(--muted)}
.code-wrap pre{margin:0;padding:12px;overflow-x:auto;font:12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}
.attach-bar{display:flex;flex-wrap:wrap;gap:6px;padding:0 16px 6px}
.attach-chip{display:inline-flex;align-items:center;gap:6px;font-size:12px;padding:3px 8px;border-radius:999px;background:var(--panel2);border:1px solid var(--border)}
.composer{padding:12px 16px;border-top:1px solid var(--border);background:var(--panel)}
.composer-box{display:flex;align-items:flex-end;gap:8px;padding:6px 8px;border-radius:14px;border:1px solid var(--border);background:var(--panel2);transition:border-color .15s,box-shadow .15s}
.composer-box:focus-within{border-color:var(--accent);box-shadow:0 0 0 2px rgba(56,189,248,.18)}
.composer-box textarea{flex:1;border:none;background:transparent;outline:none;resize:none;padding:6px 4px;line-height:22px;min-height:34px;max-height:180px;overflow-y:auto}
.icon-btn{width:34px;height:34px;padding:0;display:inline-flex;align-items:center;justify-content:center;border-radius:9px;flex-shrink:0;font-size:18px;line-height:1;background:transparent;border-color:transparent;color:var(--muted)}
.icon-btn:hover{background:var(--panel);border-color:var(--border);color:var(--text)}
.send-btn{height:34px;padding:0 14px;border-radius:9px;flex-shrink:0;display:inline-flex;align-items:center;justify-content:center}
.preview-pane{display:none;flex-direction:column;border-left:1px solid var(--border);background:var(--panel)}
.shell.has-preview .preview-pane{display:flex}
.preview-head{display:flex;justify-content:space-between;align-items:center;padding:8px 12px;border-bottom:1px solid var(--border);font-size:12px;font-weight:600}
iframe#previewFrame{flex:1;width:100%;border:0;background:#fff}
.hud{border-left:1px solid var(--border);background:var(--panel);padding:12px;overflow-y:auto;display:flex;flex-direction:column;gap:10px}
.card{background:var(--panel2);border:1px solid var(--border);border-radius:10px;padding:10px}
.card h3{margin:0 0 8px;font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);display:flex;justify-content:space-between;align-items:center}
.metrics{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.metric{background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:7px}
.metric .k{font-size:10.5px;color:var(--muted)}
.metric .v{font-size:14px;font-weight:700;margin-top:2px}
svg.spark{width:100%;height:50px;display:block;margin-top:6px;background:var(--panel);border-radius:8px;border:1px solid var(--border)}
.modal-bg{display:none;position:fixed;inset:0;background:rgba(2,6,23,.74);align-items:center;justify-content:center;padding:20px;z-index:50}
.modal-bg.open{display:flex}
.modal{background:var(--panel);border:1px solid var(--border);border-radius:14px;max-width:780px;width:100%;max-height:86vh;overflow-y:auto;padding:18px}
.modal-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}
.modal-sub{font-size:13px;color:var(--muted);margin:0 0 12px;line-height:1.5}
.tool-item{border:1px solid var(--border);border-radius:10px;padding:10px;margin-bottom:8px;background:var(--panel2)}
.tool-head{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.tool-where{font-size:11px;color:var(--muted);padding:2px 8px;border-radius:999px;border:1px solid var(--border)}
.tool-item pre{margin:8px 0 0;padding:8px 10px;border-radius:6px;background:var(--code);overflow-x:auto;font-size:12px;user-select:all}
.fit-Optimal{color:var(--ok);border-color:rgba(52,211,153,.4)}
.fit-Tight{color:var(--warn);border-color:rgba(251,191,36,.4)}
.fit-TooLarge{color:var(--danger);border-color:rgba(248,113,113,.4)}
.prog-bar{height:6px;border-radius:999px;background:var(--panel);overflow:hidden;margin-top:6px}
.prog-fill{height:100%;background:linear-gradient(90deg,var(--accent),var(--ok));width:0%;transition:width .15s}
@media(max-width:1080px){.shell,.shell.has-preview{grid-template-columns:1fr}.sidebar,.hud,.preview-pane{display:none}}
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <button id="toggleSidebarBtn" class="sm" title="Toggle chat history sidebar">☰</button>
      <img src="/favicon.svg" width="22" height="22" alt="Phollama">
      <span>Phollama</span>
      <span class="badge" id="statusBadge">Connecting…</span>
    </div>
    <div class="controls">
      <select id="modelSelect" title="Select active model"><option value="">Loading models…</option></select>
      <button id="arenaBtn" title="Compare 2 models side-by-side on the same prompt">Arena</button>
      <button id="modelsBtn" title="Browse curated models, check RAM fit, and pull directly">Models</button>
      <button id="connectBtn" title="Copy commands to connect Claude Code, Codex, Cursor, etc.">Connect Agents</button>
      <button id="keyBtn" title="Set Bearer API key" style="display:none">API Key</button>
      <button id="themeBtn" title="Toggle Dark/Light theme">Theme</button>
    </div>
  </header>

  <div class="shell" id="shell">
    <aside class="sidebar">
      <button id="newChatBtn" class="primary" style="width:100%">+ New Chat</button>
      <input id="threadSearch" placeholder="Search chats…" style="font-size:12px;padding:5px 8px">
      <div class="thread-list" id="threadList"></div>
    </aside>

    <section class="chat-pane" id="chatPane">
      <div class="drop-overlay" id="dropOverlay">Drop code, text, JSON, or Markdown files to attach</div>
      <div class="arena-bar" id="arenaBar">
        <b>Arena Mode (Side-by-Side):</b>
        <span>Model A:</span>
        <select id="arenaModelA"></select>
        <span>vs Model B:</span>
        <select id="arenaModelB"></select>
      </div>
      <div class="messages" id="messages"></div>
      <div class="attach-bar" id="attachBar"></div>
      <div class="composer">
        <div class="composer-box">
          <input type="file" id="fileInput" multiple style="display:none">
          <button id="attachBtn" class="icon-btn" title="Attach code/text files (or drag & drop)">+</button>
          <textarea id="prompt" rows="1" placeholder="Message Phollama… (Enter to send, Shift+Enter for newline)"></textarea>
          <button id="sendBtn" class="primary send-btn">Send</button>
          <button id="stopBtn" class="danger send-btn" style="display:none">Stop</button>
        </div>
      </div>
    </section>

    <section class="preview-pane" id="previewPane">
      <div class="preview-head">
        <span>Live Code Preview (sandboxed iframe)</span>
        <button id="closePreviewBtn" class="sm">Close</button>
      </div>
      <iframe id="previewFrame" sandbox="allow-scripts"></iframe>
    </section>

    <aside class="hud">
      <div class="card">
        <h3>Live Telemetry <span style="display:flex;gap:8px;align-items:center"><span id="gpuBadge" style="font-weight:600"></span><span id="kvHitsBadge" style="font-weight:600;color:var(--ok)"></span></span></h3>
        <div class="metrics">
          <div class="metric"><div class="k">Decode</div><div class="v" id="mTps">0.0 tok/s</div></div>
          <div class="metric"><div class="k">Spec Accept</div><div class="v" id="mSpec">0.0%</div></div>
          <div class="metric"><div class="k">Process Mem</div><div class="v" id="mRss">0 MiB</div></div>
          <div class="metric"><div class="k">Active Slots</div><div class="v" id="mSlots">0</div></div>
        </div>
        <svg class="spark" id="sparkSvg" viewBox="0 0 280 50" preserveAspectRatio="none">
          <polyline id="sparkLine" fill="none" stroke="#38bdf8" stroke-width="2" points="0,48 280,48"/>
        </svg>
      </div>

      <div class="card">
        <h3>
          Phollama Controls
          <button id="clearKvBtn" class="sm" title="Clear Radix KV prefix cache">Clear KV</button>
        </h3>
        <div style="display:grid;gap:7px">
          <label style="font-size:11.5px;color:var(--muted)">Thinking Budget
            <select id="thinkBudget" style="width:100%;margin-top:3px">
              <option value="-1">Auto (Within Max Tok)</option>
              <option value="0">Off (No-Think / Fastest)</option>
              <option value="256">256 tokens (Quick)</option>
              <option value="1024">1024 tokens (Balanced)</option>
              <option value="4096">4096 tokens (Deep)</option>
            </select>
          </label>
          <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px">
            <label style="font-size:11.5px;color:var(--muted)">Temp <input id="tempInput" type="number" min="0" max="2" step="0.1" value="0.7" style="width:100%;margin-top:3px"></label>
            <label style="font-size:11.5px;color:var(--muted)">Rep Pen <input id="repPenInput" type="number" min="1" max="2" step="0.05" value="1.0" title="Repetition penalty (1.0 = model default / off, e.g. 1.05-1.15 to discourage loops)" style="width:100%;margin-top:3px"></label>
            <label style="font-size:11.5px;color:var(--muted)">Max Tok <input id="maxTokInput" type="number" min="16" max="32768" step="64" value="4096" style="width:100%;margin-top:3px"></label>
          </div>
          <div id="ctxHint" style="font-size:11px;color:var(--muted);line-height:1.35"></div>
          <label style="font-size:11.5px;color:var(--muted)">System Prompt
            <select id="sysPreset" style="width:100%;margin-top:3px">
              <option value="">None (Model Default)</option>
              <option value="You are a senior systems engineer. Answer concisely with accurate, production-ready code.">Senior Coder</option>
              <option value="簡潔で分かりやすい日本語で回答してください。結論を先に述べ、必要な具体例のみ添えてください。">簡潔な日本語</option>
              <option value="Review the user's code strictly for bugs, race conditions, and security issues. List concrete fixes.">Strict Code Reviewer</option>
            </select>
            <textarea id="sysPrompt" rows="2" placeholder="Optional custom system prompt…" style="width:100%;margin-top:4px;font-size:12px"></textarea>
          </label>
        </div>
      </div>

      <div class="card">
        <h3>Endpoints</h3>
        <div style="font-size:11.5px;color:var(--muted);display:grid;gap:3px">
          <div>OpenAI: <code>/v1/chat/completions</code></div>
          <div>Anthropic: <code>/v1/messages</code></div>
          <div>Ollama: <code>/api/chat</code></div>
          <div>Catalog: <code>/v1/catalog</code></div>
          <div>Metrics: <code>/metrics</code></div>
        </div>
      </div>
    </aside>
  </div>
</div>

<div class="modal-bg" id="connectModal">
  <div class="modal">
    <div class="modal-head">
      <h2 style="margin:0;font-size:16px">Connect Coding Agents to Phollama</h2>
      <button id="closeConnectBtn">Close</button>
    </div>
    <p class="modal-sub">Keep this Phollama server running. For <b>CLI tools</b>, click <b>Copy</b> and paste into a <b>new terminal tab</b>. For <b>IDEs</b>, paste the Base URL into app/extension settings.</p>
    <div id="connectList"></div>
  </div>
</div>

<div class="modal-bg" id="modelsModal">
  <div class="modal">
    <div class="modal-head">
      <h2 style="margin:0;font-size:16px">Model Manager &amp; Hardware Fit</h2>
      <button id="closeModelsBtn">Close</button>
    </div>
    <p class="modal-sub" id="hwSummary">Inspecting local hardware…</p>
    <div style="display:flex;gap:8px;margin-bottom:12px">
      <input id="customPullInput" placeholder="Alias or HF repo (e.g. qwen2.5-coder:7b or org/repo:Q4_K_M)" style="flex:1">
      <button id="customPullBtn" class="primary">Pull Model</button>
    </div>
    <div id="pullStatusBox" style="display:none;margin-bottom:12px" class="tool-item">
      <div class="tool-head"><b id="pullStatusLabel">Pulling…</b><span id="pullStatusPct" class="tool-where">0%</span></div>
      <div class="prog-bar"><div class="prog-fill" id="pullProgFill"></div></div>
    </div>
    <div id="catalogList"></div>
  </div>
</div>

<script>
(() => {
  const $ = id => document.getElementById(id);
  const STORAGE_KEY = 'phollama_threads_v1';
  const messagesEl = $('messages');
  const promptEl = $('prompt');
  const sendBtn = $('sendBtn');
  const stopBtn = $('stopBtn');
  const modelSelect = $('modelSelect');
  const statusBadge = $('statusBadge');
  const shell = $('shell');
  const previewFrame = $('previewFrame');

  let threads = [];
  let activeThreadId = null;
  let loadedModels = [];
  let modelCtxMap = {};
  let modelSamplingMap = {};
  let tempUserEdited = false;
  let repPenUserEdited = false;
  let telemetryCtx = 0;
  let attachments = [];
  let arenaMode = false;
  let aborters = [];
  let tpsHistory = [];

  function getActiveCtx() {
    return Number((modelSelect.value && modelCtxMap[modelSelect.value]) || telemetryCtx || 0);
  }
  function updateCtxHint() {
    const el = $('ctxHint');
    if (!el) return;
    const ctx = getActiveCtx();
    const mv = parseInt($('maxTokInput').value, 10);
    if (ctx > 0 && Number.isFinite(mv) && mv > ctx) {
      el.style.color = 'var(--warn)';
      el.textContent = `Server context is ${ctx} tok; Max Tok (${mv}) is capped to remaining context. Restart with --ctx-size for more.`;
    } else if (ctx > 0) {
      el.style.color = 'var(--muted)';
      el.textContent = `Context window: ${ctx} tok (prompt + output)`;
    } else {
      el.textContent = '';
    }
  }
  function syncModelSamplingDefaults() {
    const ds = modelSelect.value ? modelSamplingMap[modelSelect.value] : null;
    if (!tempUserEdited && ds && typeof ds.temperature === 'number' && Number.isFinite(ds.temperature)) {
      const t = ds.temperature;
      $('tempInput').value = Number.isInteger(t) ? t.toFixed(1) : String(Number(t.toFixed(3)));
    }
    if (!repPenUserEdited && ds && typeof ds.repeat_penalty === 'number' && Number.isFinite(ds.repeat_penalty)) {
      const rp = ds.repeat_penalty;
      $('repPenInput').value = Number.isInteger(rp) ? rp.toFixed(1) : String(Number(rp.toFixed(3)));
    }
  }

  function esc(s) {
    return String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
  }
  // Inline Markdown on text already HTML-escaped by esc().
  function mdInline(s) {
    const codes = [];
    s = s.replace(/[\uE000\uE001]/g, '')
         .replace(/`([^`\n]+)`/g, (_, c) => {
           codes.push(c);
           return '\uE000' + (codes.length - 1) + '\uE001';
         });
    s = s.replace(/\*\*([^*\n]+?)\*\*/g, '<strong>$1</strong>')
         .replace(/__([^_\n]+?)__/g, '<strong>$1</strong>')
         .replace(/(^|[^*\w])\*([^*\s][^*\n]*?)\*(?!\w)/g, '$1<em>$2</em>')
         .replace(/~~([^~\n]+?)~~/g, '<del>$1</del>')
         .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s()"'<>]+)\)/g, (m, txt, url) =>
           /&(?:quot|lt|gt|#)/i.test(url)
             ? m
             : '<a href="' + url + '" target="_blank" rel="noopener noreferrer">' + txt + '</a>');
    return s.replace(/\uE000(\d+)\uE001/g, (_, i) => '<code>' + codes[+i] + '</code>');
  }
  // Dependency-free block Markdown renderer (headings, lists, tables, quotes, rules, paragraphs).
  // Calls esc() first so model output cannot produce live HTML.
  function renderMarkdown(src) {
    const lines = esc(src).split('\n');
    const isSep = l => /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$/.test(l);
    const isTableStart = k => lines[k].includes('|') && k + 1 < lines.length && isSep(lines[k + 1]);
    const cells = l => l.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim());
    const listRe = /^\s*([-*+]|\d+[.)])\s+/;
    const quoteRe = /^\s*&gt;\s?/;
    const headRe = /^(#{1,6})\s+(.*)$/;
    const hrRe = /^\s*([-*_])(\s*\1){2,}\s*$/;
    const out = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      let m;
      if (!line.trim()) { i++; continue; }
      if ((m = headRe.exec(line))) {
        const n = m[1].length;
        out.push(`<h${n}>${mdInline(m[2])}</h${n}>`);
        i++;
        continue;
      }
      if (hrRe.test(line)) { out.push('<hr>'); i++; continue; }
      if (isTableStart(i)) {
        const head = cells(line);
        i += 2;
        let html = '<div class="md-table"><table><thead><tr>' + head.map(c => `<th>${mdInline(c)}</th>`).join('') + '</tr></thead><tbody>';
        while (i < lines.length && lines[i].trim() && lines[i].includes('|')) {
          html += '<tr>' + cells(lines[i]).map(c => `<td>${mdInline(c)}</td>`).join('') + '</tr>';
          i++;
        }
        out.push(html + '</tbody></table></div>');
        continue;
      }
      if (quoteRe.test(line)) {
        const q = [];
        while (i < lines.length && quoteRe.test(lines[i])) { q.push(mdInline(lines[i].replace(quoteRe, ''))); i++; }
        out.push('<blockquote>' + q.join('<br>') + '</blockquote>');
        continue;
      }
      if (listRe.test(line)) {
        const tag = /^\s*\d+[.)]\s+/.test(line) ? 'ol' : 'ul';
        const items = [];
        while (i < lines.length && listRe.test(lines[i])) { items.push(`<li>${mdInline(lines[i].replace(listRe, ''))}</li>`); i++; }
        out.push(`<${tag}>${items.join('')}</${tag}>`);
        continue;
      }
      const para = [mdInline(line)];
      i++;
      while (i < lines.length && lines[i].trim() && !headRe.test(lines[i]) && !hrRe.test(lines[i]) &&
             !quoteRe.test(lines[i]) && !listRe.test(lines[i]) && !isTableStart(i)) {
        para.push(mdInline(lines[i]));
        i++;
      }
      out.push('<p>' + para.join('<br>') + '</p>');
    }
    return out.join('');
  }
  function apiHeaders() {
    const h = {'Content-Type': 'application/json'};
    const k = sessionStorage.getItem('phollama_api_key');
    if (k) h['Authorization'] = 'Bearer ' + k;
    return h;
  }

  function loadThreads() {
    try { threads = JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]'); } catch (_) { threads = []; }
    if (!Array.isArray(threads)) threads = [];
    if (!threads.length) {
      createThread();
    } else {
      activeThreadId = threads[0].id;
      renderThreads();
      renderMessages();
    }
  }
  function saveThreads() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(threads)); } catch (_) {}
  }
  function activeThread() {
    return threads.find(t => t.id === activeThreadId) || threads[0];
  }
  function createThread(forceNew) {
    if (aborters.length) {
      aborters.forEach(a => a.abort());
      fetch('/v1/cancel', {method: 'POST', headers: apiHeaders()}).catch(() => {});
    }
    const cur = threads.find(x => x.id === activeThreadId);
    if (!forceNew && cur && cur.messages.length === 0) {
      renderThreads();
      renderMessages();
      promptEl.focus();
      return;
    }
    const t = {id: 't_' + Date.now() + '_' + Math.random().toString(36).slice(2,6), title: 'New Chat', messages: []};
    threads.unshift(t);
    activeThreadId = t.id;
    saveThreads();
    renderThreads();
    renderMessages();
    promptEl.focus();
  }
  function renderThreads() {
    const q = ($('threadSearch').value || '').toLowerCase();
    const list = $('threadList');
    list.innerHTML = '';
    threads.filter(t => !q || t.title.toLowerCase().includes(q)).forEach(t => {
      const el = document.createElement('div');
      el.className = 'thread-item' + (t.id === activeThreadId ? ' active' : '');
      const title = document.createElement('span');
      title.className = 'thread-title';
      title.textContent = t.title;
      title.onclick = () => { activeThreadId = t.id; renderThreads(); renderMessages(); };
      const del = document.createElement('button');
      del.className = 'thread-del';
      del.textContent = '×';
      del.title = 'Delete chat';
      del.onclick = e => {
        e.stopPropagation();
        if (activeThreadId === t.id && aborters.length) {
          aborters.forEach(a => a.abort());
          fetch('/v1/cancel', {method: 'POST', headers: apiHeaders()}).catch(() => {});
        }
        threads = threads.filter(x => x.id !== t.id);
        if (!threads.length) createThread(true);
        else { if (activeThreadId === t.id) activeThreadId = threads[0].id; saveThreads(); renderThreads(); renderMessages(); }
      };
      el.appendChild(title);
      el.appendChild(del);
      list.appendChild(el);
    });
  }

  function splitThink(raw) {
    const m = raw.match(/<think>([\s\S]*?)(?:<\/think>|$)/i);
    if (!m) return {think: '', body: raw};
    return {think: m[1].trim(), body: raw.replace(m[0], '').trim()};
  }

  function renderRichContent(container, text, reasoning, finishReason, isStreaming, hitContextLimit) {
    container.innerHTML = '';
    const parsed = splitThink(text);
    const thinkText = (reasoning ? reasoning + (parsed.think ? '\n' + parsed.think : '') : parsed.think).trim();
    if (thinkText) {
      const det = document.createElement('details');
      det.className = 'think';
      const sum = document.createElement('summary');
      sum.textContent = 'Thinking (' + thinkText.length + ' chars)';
      const pre = document.createElement('pre');
      pre.textContent = thinkText;
      det.appendChild(sum);
      det.appendChild(pre);
      container.appendChild(det);
    }
    const body = parsed.body;
    if (isStreaming && !thinkText && !body.trim()) {
      const wait = document.createElement('div');
      wait.className = 'typing-indicator';
      wait.innerHTML = '<span class="typing-dots"><span></span><span></span><span></span></span><span>Reading prompt...</span>';
      container.appendChild(wait);
      return;
    }
    if (!isStreaming && thinkText && !body.trim()) {
      const note = document.createElement('div');
      note.style.cssText = 'font-size:12px;color:var(--warn);margin-top:4px';
      if (finishReason === 'length' && hitContextLimit) {
        const ctx = getActiveCtx();
        const ctxLabel = ctx > 0 ? ' (' + ctx + ' tok)' : '';
        note.textContent = 'Context window' + ctxLabel + ' reached during thinking: start a new chat, set Thinking Budget (e.g. 256 / 1024), or restart server with a larger --ctx-size.';
      } else if (finishReason === 'length') {
        note.textContent = 'Max Tok reached during thinking: increase Max Tok or set Thinking Budget (e.g. 256 / 1024).';
      } else {
        note.textContent = 'No final response text was generated.';
      }
      container.appendChild(note);
      return;
    }
    const re = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
    let last = 0, match;
    while ((match = re.exec(body)) !== null) {
      if (match.index > last) {
        const span = document.createElement('div');
        span.className = 'md';
        span.innerHTML = renderMarkdown(body.slice(last, match.index));
        container.appendChild(span);
      }
      const lang = (match[1] || 'text').toLowerCase();
      const code = match[2];
      const wrap = document.createElement('div');
      wrap.className = 'code-wrap';
      const head = document.createElement('div');
      head.className = 'code-head';
      head.innerHTML = `<span>${esc(lang)}</span>`;
      const btns = document.createElement('div');
      btns.style.display = 'flex';
      btns.style.gap = '6px';
      const copyBtn = document.createElement('button');
      copyBtn.className = 'sm';
      copyBtn.textContent = 'Copy';
      copyBtn.onclick = () => {
        navigator.clipboard.writeText(code);
        copyBtn.textContent = 'Copied!';
        setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1200);
      };
      btns.appendChild(copyBtn);
      if (['html','svg','javascript','js'].includes(lang)) {
        const prevBtn = document.createElement('button');
        prevBtn.className = 'sm';
        prevBtn.textContent = 'Preview';
        prevBtn.onclick = () => {
          shell.classList.add('has-preview');
          previewFrame.srcdoc = (lang === 'js' || lang === 'javascript')
            ? `<!doctype html><html><body><div id="app"></div><script>${code}<\/script></body></html>`
            : code;
        };
        btns.appendChild(prevBtn);
      }
      head.appendChild(btns);
      const pre = document.createElement('pre');
      pre.textContent = code;
      wrap.appendChild(head);
      wrap.appendChild(pre);
      container.appendChild(wrap);
      last = re.lastIndex;
    }
    if (last < body.length) {
      const tail = document.createElement('div');
      tail.className = 'md';
      tail.innerHTML = renderMarkdown(body.slice(last));
      container.appendChild(tail);
    }
  }

  function renderMessages(isStreamingUpdate) {
    const th = activeThread();
    const nearBottom = (messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight) < 80;
    const prevScroll = messagesEl.scrollTop;
    const openThinks = new Set();
    messagesEl.querySelectorAll('.msg, .arena-col').forEach((node, i) => {
      const d = node.querySelector('details.think');
      if (d && d.open) openThinks.add(i);
    });
    messagesEl.innerHTML = '';
    if (!th.messages.length) {
      const welcome = document.createElement('div');
      welcome.className = 'msg assistant';
      welcome.innerHTML = `<div class="msg-role"><span>Phollama</span><span>Local-first AI · Zero dependencies</span></div>
        <div class="msg-body">Ask anything, drag &amp; drop code/text files, compare 2 models side-by-side with <b>Arena</b>, or pull new models from <b>Models</b>. HTML/SVG/JS responses include a live sandboxed <b>Preview</b> button.</div>`;
      messagesEl.appendChild(welcome);
      return;
    }
    th.messages.forEach((m, idx) => {
      if (m.role === 'arena') {
        const grid = document.createElement('div');
        grid.className = 'arena-grid';
        [m.a, m.b].forEach(side => {
          const col = document.createElement('div');
          col.className = 'arena-col';
          const head = document.createElement('div');
          head.className = 'arena-col-head';
          head.innerHTML = `<span>${esc(side.model)}</span><span>${esc(side.meta || '')}</span>`;
          const body = document.createElement('div');
          body.className = 'msg-body';
          const streamingSide = isStreamingUpdate && idx === th.messages.length - 1;
          renderRichContent(body, side.content || '', side.reasoning || '', side.finishReason || '', streamingSide, !!side.hitContextLimit);
          col.appendChild(head);
          col.appendChild(body);
          grid.appendChild(col);
        });
        messagesEl.appendChild(grid);
        return;
      }
      const el = document.createElement('div');
      el.className = 'msg ' + m.role;
      const head = document.createElement('div');
      head.className = 'msg-role';
      const label = document.createElement('span');
      label.textContent = m.role === 'user' ? 'You' : (m.model || 'Phollama');
      const right = document.createElement('div');
      right.className = 'msg-actions';
      if (m.meta) {
        const meta = document.createElement('span');
        meta.style.marginRight = '6px';
        meta.textContent = m.meta;
        right.appendChild(meta);
      }
      const copyB = document.createElement('button');
      copyB.className = 'sm';
      copyB.textContent = 'Copy';
      copyB.onclick = () => {
        navigator.clipboard.writeText(m.content || '');
        copyB.textContent = 'Copied!';
        setTimeout(() => { copyB.textContent = 'Copy'; }, 1200);
      };
      right.appendChild(copyB);
      if (m.role === 'user') {
        const editB = document.createElement('button');
        editB.className = 'sm';
        editB.textContent = 'Edit';
        editB.onclick = () => {
          if (aborters.length) return;
          promptEl.value = m.content || '';
          autoResizePrompt();
          th.messages = th.messages.slice(0, idx);
          saveThreads();
          renderMessages();
          promptEl.focus();
        };
        right.appendChild(editB);
      } else if (idx === th.messages.length - 1) {
        const regenB = document.createElement('button');
        regenB.className = 'sm';
        regenB.textContent = 'Regenerate';
        regenB.onclick = () => {
          if (aborters.length) return;
          th.messages.pop();
          saveThreads();
          renderMessages();
          runCompletion();
        };
        right.appendChild(regenB);
      }
      head.appendChild(label);
      head.appendChild(right);
      const body = document.createElement('div');
      body.className = 'msg-body';
      const streamingMsg = isStreamingUpdate && idx === th.messages.length - 1;
      if (m.role === 'user') body.textContent = m.content || '';
      else renderRichContent(body, m.content || '', m.reasoning || '', m.finishReason || '', streamingMsg, !!m.hitContextLimit);
      el.appendChild(head);
      el.appendChild(body);
      messagesEl.appendChild(el);
    });
    if (openThinks.size) {
      messagesEl.querySelectorAll('.msg, .arena-col').forEach((node, i) => {
        if (openThinks.has(i)) {
          const d = node.querySelector('details.think');
          if (d) d.open = true;
        }
      });
    }
    if (!isStreamingUpdate || nearBottom) messagesEl.scrollTop = messagesEl.scrollHeight;
    else messagesEl.scrollTop = prevScroll;
  }

  function renderAttachments() {
    const bar = $('attachBar');
    bar.innerHTML = '';
    attachments.forEach((a, i) => {
      const chip = document.createElement('span');
      chip.className = 'attach-chip';
      chip.innerHTML = `<span>${esc(a.name)} (${Math.max(1, Math.round(a.content.length / 1024))} KB)</span>`;
      const x = document.createElement('button');
      x.className = 'sm';
      x.style.border = 'none';
      x.textContent = '×';
      x.onclick = () => { attachments.splice(i, 1); renderAttachments(); };
      chip.appendChild(x);
      bar.appendChild(chip);
    });
  }

  function handleFiles(fileList) {
    Array.from(fileList || []).forEach(f => {
      if (f.size > 512 * 1024) { alert(f.name + ' is larger than 512 KB'); return; }
      const reader = new FileReader();
      reader.onload = () => {
        attachments.push({name: f.name, content: String(reader.result || '')});
        renderAttachments();
      };
      reader.readAsText(f);
    });
  }

  function buildApiMessages(th) {
    const msgs = [];
    const sp = ($('sysPrompt').value || '').trim();
    if (sp) msgs.push({role: 'system', content: sp});
    th.messages.forEach(m => {
      if (m.role === 'user' || m.role === 'assistant') {
        msgs.push({role: m.role, content: m.content || ''});
      } else if (m.role === 'arena' && m.a && m.a.content) {
        msgs.push({role: 'assistant', content: m.a.content});
      }
    });
    return msgs;
  }

  async function streamSingle(modelId, apiMsgs, onUpdate, aborter) {
    const tv = parseFloat($('tempInput').value);
    const rp = parseFloat($('repPenInput').value);
    const mv = parseInt($('maxTokInput').value, 10);
    const payload = {
      model: modelId,
      messages: apiMsgs,
      stream: true,
      temperature: Number.isFinite(tv) ? tv : 0.7,
      max_tokens: (Number.isFinite(mv) && mv > 0) ? mv : 2048
    };
    if (Number.isFinite(rp) && rp >= 1.0) payload.repeat_penalty = rp;
    const tb = parseInt($('thinkBudget').value, 10);
    if (!Number.isNaN(tb) && tb >= 0) payload.reasoning_budget_tokens = tb;
    if (tb !== 0) payload.answer_room = true;

    const t0 = performance.now();
    let accText = '', accReason = '', chunkCount = 0, finishReason = '', hitContextLimit = false;
    const res = await fetch('/v1/chat/completions', {
      method: 'POST', headers: apiHeaders(), body: JSON.stringify(payload), signal: aborter.signal
    });
    if (!res.ok) throw new Error('HTTP ' + res.status + ' ' + await res.text());
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      const lines = buf.split('\n');
      buf = lines.pop() || '';
      for (const line of lines) {
        const s = line.trim();
        if (!s.startsWith('data:')) continue;
        const d = s.slice(5).trim();
        if (d === '[DONE]') continue;
        try {
          const j = JSON.parse(d);
          if (j.x_phollama_metrics && j.x_phollama_metrics.hit_context_limit) hitContextLimit = true;
          const ch = j.choices && j.choices[0];
          if (ch && ch.finish_reason) finishReason = ch.finish_reason;
          const delta = ch && ch.delta;
          if (delta) {
            if (delta.reasoning_content) { accReason += delta.reasoning_content; chunkCount++; }
            if (delta.content) { accText += delta.content; chunkCount++; }
            const sec = Math.max(0.01, (performance.now() - t0) / 1000);
            onUpdate(accText, accReason, sec.toFixed(2) + 's · ~' + (chunkCount / sec).toFixed(1) + ' tok/s');
          }
        } catch (_) {}
      }
    }
    const sec = Math.max(0.01, (performance.now() - t0) / 1000);
    let meta = sec.toFixed(2) + 's · ~' + (chunkCount / sec).toFixed(1) + ' tok/s';
    if (finishReason === 'length') meta += hitContextLimit ? ' · ctx_limit' : ' · max_tokens';
    return {content: accText, reasoning: accReason, meta, finishReason, hitContextLimit};
  }

  async function runCompletion() {
    const th = activeThread();
    const apiMsgs = buildApiMessages(th);
    sendBtn.style.display = 'none';
    stopBtn.style.display = '';
    aborters = [];

    try {
      if (arenaMode) {
        const mA = $('arenaModelA').value || modelSelect.value || 'default';
        const mB = $('arenaModelB').value || modelSelect.value || 'default';
        const entry = {role: 'arena', a: {model: mA, content: '', reasoning: '', meta: 'Streaming…'}, b: {model: mB, content: '', reasoning: '', meta: 'Streaming…'}};
        th.messages.push(entry);
        renderMessages();
        const a1 = new AbortController(), a2 = new AbortController();
        aborters.push(a1, a2);
        await Promise.all([
          streamSingle(mA, apiMsgs, (c, r, meta) => { entry.a.content = c; entry.a.reasoning = r; entry.a.meta = meta; if (activeThreadId === th.id) renderMessages(true); }, a1)
            .then(res => Object.assign(entry.a, res))
            .catch(e => { if (e.name === 'AbortError') entry.a.meta = 'Stopped'; else entry.a.content = 'Error: ' + e.message; }),
          streamSingle(mB, apiMsgs, (c, r, meta) => { entry.b.content = c; entry.b.reasoning = r; entry.b.meta = meta; if (activeThreadId === th.id) renderMessages(true); }, a2)
            .then(res => Object.assign(entry.b, res))
            .catch(e => { if (e.name === 'AbortError') entry.b.meta = 'Stopped'; else entry.b.content = 'Error: ' + e.message; })
        ]);
      } else {
        const model = modelSelect.value || 'default';
        const entry = {role: 'assistant', model, content: '', reasoning: '', meta: 'Streaming…'};
        th.messages.push(entry);
        if (activeThreadId === th.id) renderMessages();
        const ac = new AbortController();
        aborters.push(ac);
        const res = await streamSingle(model, apiMsgs, (c, r, meta) => {
          entry.content = c; entry.reasoning = r; entry.meta = meta;
          if (activeThreadId === th.id) renderMessages(true);
        }, ac);
        Object.assign(entry, res);
      }
      saveThreads();
      if (activeThreadId === th.id) renderMessages();
      pollTelemetry();
    } catch (err) {
      const last = th.messages[th.messages.length - 1];
      if (err.name === 'AbortError') {
        if (last && last.role === 'assistant') last.meta = (last.meta === 'Streaming…' ? 'Stopped' : last.meta + ' (stopped)');
      } else {
        if (last && last.role === 'assistant') { last.content = 'Error: ' + err.message; last.meta = 'Error'; }
      }
      saveThreads();
      if (activeThreadId === th.id) renderMessages();
    } finally {
      aborters = [];
      sendBtn.style.display = '';
      stopBtn.style.display = 'none';
    }
  }

  async function send() {
    let text = promptEl.value.trim();
    if ((!text && !attachments.length) || aborters.length) return;
    if (!loadedModels.length) {
      alert('No models are loaded. Click Models to pull one, or start Phollama with --models-dir <path>.');
      return;
    }
    if (attachments.length) {
      const filesBlock = attachments.map(a => `[Attached file: ${a.name}]\n\`\`\`\n${a.content}\n\`\`\``).join('\n\n');
      text = text ? (filesBlock + '\n\n' + text) : filesBlock;
      attachments = [];
      renderAttachments();
    }
    promptEl.value = '';
    promptEl.style.height = 'auto';
    const th = activeThread();
    if (!th.messages.length) {
      th.title = text.replace(/\s+/g, ' ').slice(0, 36);
      renderThreads();
    }
    th.messages.push({role: 'user', content: text});
    saveThreads();
    renderMessages();
    await runCompletion();
  }

  function autoResizePrompt() {
    promptEl.style.height = 'auto';
    promptEl.style.height = Math.min(180, Math.max(34, promptEl.scrollHeight)) + 'px';
  }
  promptEl.addEventListener('input', autoResizePrompt);

  sendBtn.onclick = send;
  stopBtn.onclick = () => {
    aborters.forEach(a => a.abort());
    fetch('/v1/cancel', {method: 'POST', headers: apiHeaders()}).catch(() => {});
  };
  let imeComposing = false;
  let imeEnterDuringComp = false;
  let pendingPostCompEnter = false;
  let lastCompEnd = 0;
  promptEl.addEventListener('compositionstart', () => {
    imeComposing = true;
    imeEnterDuringComp = false;
    pendingPostCompEnter = false;
  });
  promptEl.addEventListener('compositionend', () => {
    imeComposing = false;
    pendingPostCompEnter = !imeEnterDuringComp;
    imeEnterDuringComp = false;
    lastCompEnd = performance.now();
  });
  promptEl.addEventListener('keydown', e => {
    if (e.key !== 'Enter') {
      if (!e.isComposing && !imeComposing) pendingPostCompEnter = false;
      return;
    }
    if (e.shiftKey) return;
    if (e.isComposing || imeComposing) {
      imeEnterDuringComp = true;
      return;
    }
    if (e.keyCode === 229 || (pendingPostCompEnter && (performance.now() - lastCompEnd) < 50)) {
      pendingPostCompEnter = false;
      e.preventDefault();
      return;
    }
    pendingPostCompEnter = false;
    e.preventDefault();
    send();
  });

  $('newChatBtn').onclick = createThread;
  $('threadSearch').oninput = renderThreads;
  $('toggleSidebarBtn').onclick = () => shell.classList.toggle('sidebar-hidden');
  $('closePreviewBtn').onclick = () => shell.classList.remove('has-preview');
  try {
    const savedTheme = localStorage.getItem('phollama_theme');
    if (savedTheme === 'light' || savedTheme === 'dark') document.documentElement.dataset.theme = savedTheme;
  } catch (_) {}
  $('themeBtn').onclick = () => {
    const h = document.documentElement;
    h.dataset.theme = h.dataset.theme === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('phollama_theme', h.dataset.theme); } catch (_) {}
  };
  $('sysPreset').onchange = () => { $('sysPrompt').value = $('sysPreset').value; };
  $('thinkBudget').onchange = () => {
    const tb = parseInt($('thinkBudget').value, 10);
    const mv = parseInt($('maxTokInput').value, 10);
    if (tb > 0 && (!Number.isFinite(mv) || mv <= tb)) {
      $('maxTokInput').value = String(Math.min(32768, tb + 1024));
    }
    updateCtxHint();
  };
  $('tempInput').addEventListener('input', () => { tempUserEdited = true; });
  $('tempInput').addEventListener('change', () => { tempUserEdited = true; });
  $('repPenInput').addEventListener('input', () => { repPenUserEdited = true; });
  $('repPenInput').addEventListener('change', () => { repPenUserEdited = true; });
  $('maxTokInput').addEventListener('input', updateCtxHint);
  modelSelect.addEventListener('change', () => { updateCtxHint(); syncModelSamplingDefaults(); });
  $('arenaBtn').onclick = () => {
    arenaMode = !arenaMode;
    $('arenaBtn').classList.toggle('active-tab', arenaMode);
    $('arenaBar').classList.toggle('show', arenaMode);
  };

  $('clearKvBtn').onclick = async () => {
    const b = $('clearKvBtn');
    try {
      const r = await fetch('/v1/cache/clear', {method: 'POST', headers: apiHeaders()});
      b.textContent = r.ok ? 'Cleared!' : 'Error';
    } catch (_) { b.textContent = 'Error'; }
    setTimeout(() => { b.textContent = 'Clear KV'; }, 1400);
  };

  $('attachBtn').onclick = () => $('fileInput').click();
  $('fileInput').onchange = e => { handleFiles(e.target.files); e.target.value = ''; };
  const chatPane = $('chatPane');
  chatPane.addEventListener('dragover', e => { e.preventDefault(); $('dropOverlay').classList.add('show'); });
  chatPane.addEventListener('dragleave', e => { if (e.target === $('dropOverlay')) $('dropOverlay').classList.remove('show'); });
  chatPane.addEventListener('drop', e => {
    e.preventDefault();
    $('dropOverlay').classList.remove('show');
    handleFiles(e.dataTransfer.files);
  });

  $('keyBtn').onclick = () => {
    const cur = sessionStorage.getItem('phollama_api_key') || '';
    const v = prompt('Enter Phollama API key (stored in sessionStorage only):', cur);
    if (v === null) return;
    if (v.trim()) sessionStorage.setItem('phollama_api_key', v.trim());
    else sessionStorage.removeItem('phollama_api_key');
    refreshModels();
  };

  function populateConnectModal() {
    const base = window.location.origin;
    const model = modelSelect.value || 'default';
    const key = sessionStorage.getItem('phollama_api_key') || 'phollama';
    const tools = [
      ['Claude Code', 'Run in a new terminal', `ANTHROPIC_BASE_URL="${base}" ANTHROPIC_AUTH_TOKEN="${key}" claude --model ${model}`],
      ['OpenAI Codex CLI', 'Run in a new terminal', `OPENAI_BASE_URL="${base}/v1" OPENAI_API_KEY="${key}" codex --model ${model}`],
      ['OpenCode', 'Run in a new terminal', `OPENAI_BASE_URL="${base}/v1" OPENAI_API_KEY="${key}" opencode`],
      ['Cursor IDE', 'Settings -> Models -> Override OpenAI Base URL', `${base}/v1`],
      ['Cline / Roo Code', 'Extension Settings -> OpenAI Compatible -> Base URL', `${base}/v1`],
      ['Aider', 'Run in a new terminal', `OPENAI_API_BASE="${base}/v1" OPENAI_API_KEY="${key}" aider --model openai/${model}`],
      ['OpenClaw', 'Run in a new terminal', `OPENAI_BASE_URL="${base}/v1" OPENAI_API_KEY="${key}" openclaw --model ${model}`],
      ['Ollama Clients', 'Run in a new terminal', `export OLLAMA_HOST="${base}"`]
    ];
    const list = $('connectList');
    list.innerHTML = '';
    tools.forEach(([name, where, cmd]) => {
      const item = document.createElement('div');
      item.className = 'tool-item';
      const head = document.createElement('div');
      head.className = 'tool-head';
      head.innerHTML = `<div style="display:flex;align-items:center;gap:8px"><b>${esc(name)}</b><span class="tool-where">${esc(where)}</span></div>`;
      const btn = document.createElement('button');
      btn.className = 'sm';
      btn.textContent = 'Copy';
      btn.onclick = () => {
        navigator.clipboard.writeText(cmd);
        btn.textContent = 'Copied!';
        setTimeout(() => { btn.textContent = 'Copy'; }, 1400);
      };
      head.appendChild(btn);
      const pre = document.createElement('pre');
      pre.textContent = cmd;
      item.appendChild(head);
      item.appendChild(pre);
      list.appendChild(item);
    });
  }

  async function pullModelFromUi(spec) {
    if (!spec) return;
    const box = $('pullStatusBox');
    box.style.display = '';
    $('pullStatusLabel').textContent = 'Pulling ' + spec + '…';
    $('pullStatusPct').textContent = '0%';
    $('pullProgFill').style.width = '2%';
    try {
      const res = await fetch('/v1/models/pull', {
        method: 'POST', headers: apiHeaders(), body: JSON.stringify({name: spec, stream: true})
      });
      if (!res.ok) throw new Error('HTTP ' + res.status + ' ' + await res.text());
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      while (true) {
        const {value, done} = await reader.read();
        if (done) break;
        buf += dec.decode(value, {stream: true});
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const l of lines) {
          if (!l.trim()) continue;
          let j = null;
          try { j = JSON.parse(l); } catch (_) { continue; }
          if (j.error) throw new Error(j.error);
          if (j.total > 0) {
            const pct = Math.min(100, Math.round((j.completed / j.total) * 100));
            $('pullStatusPct').textContent = pct + '%';
            $('pullProgFill').style.width = pct + '%';
          }
          if (j.status) $('pullStatusLabel').textContent = spec + ' — ' + j.status;
        }
      }
      $('pullStatusLabel').textContent = 'Pulled ' + spec + ' (ready!)';
      $('pullStatusPct').textContent = '100%';
      $('pullProgFill').style.width = '100%';
      await refreshModels();
    } catch (e) {
      $('pullStatusLabel').textContent = 'Pull failed: ' + e.message;
    }
  }

  async function openModelsModal() {
    $('modelsModal').classList.add('open');
    const list = $('catalogList');
    list.innerHTML = '<div style="color:var(--muted)">Loading catalog…</div>';
    try {
      const r = await fetch('/v1/catalog', {headers: apiHeaders()});
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const j = await r.json();
      const hw = j.hardware || {};
      const ramGib = ((hw.total_ram_bytes || 0) / (1024**3)).toFixed(1);
      $('hwSummary').textContent = `${hw.cpu_brand || hw.os || 'Local'} · ${ramGib} GiB RAM · ${hw.gpu_name || 'CPU'}`;
      list.innerHTML = '';
      (j.recommendations || []).forEach(rec => {
        const item = document.createElement('div');
        item.className = 'tool-item';
        const head = document.createElement('div');
        head.className = 'tool-head';
        head.innerHTML = `<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <b>${esc(rec.alias)}</b>
          <span class="tool-where fit-${esc(rec.fit)}">${esc(rec.fit)}</span>
          <span class="tool-where">${esc(rec.category || '')} · ${Number(rec.disk_gib || 0).toFixed(1)} GiB</span>
        </div>`;
        const pullB = document.createElement('button');
        pullB.className = 'sm primary';
        pullB.textContent = 'Pull';
        pullB.onclick = () => pullModelFromUi(rec.alias);
        head.appendChild(pullB);
        item.appendChild(head);
        if (rec.description) {
          const desc = document.createElement('div');
          desc.style.cssText = 'font-size:12px;color:var(--muted);margin-top:6px';
          desc.textContent = rec.description;
          item.appendChild(desc);
        }
        list.appendChild(item);
      });
    } catch (e) {
      list.innerHTML = '<div style="color:var(--danger)">Failed to load catalog: ' + esc(e.message) + '</div>';
    }
  }

  $('connectBtn').onclick = () => { populateConnectModal(); $('connectModal').classList.add('open'); };
  $('closeConnectBtn').onclick = () => $('connectModal').classList.remove('open');
  $('connectModal').onclick = e => { if (e.target === $('connectModal')) $('connectModal').classList.remove('open'); };
  $('modelsBtn').onclick = openModelsModal;
  $('closeModelsBtn').onclick = () => $('modelsModal').classList.remove('open');
  $('modelsModal').onclick = e => { if (e.target === $('modelsModal')) $('modelsModal').classList.remove('open'); };
  $('customPullBtn').onclick = () => pullModelFromUi($('customPullInput').value.trim());
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      $('connectModal').classList.remove('open');
      $('modelsModal').classList.remove('open');
    }
  });

  async function refreshModels() {
    try {
      const hr = await fetch('/health');
      if (hr.ok) {
        const hj = await hr.json();
        if (hj.auth_required) $('keyBtn').style.display = '';
      }
      const r = await fetch('/v1/models', {headers: apiHeaders()});
      if (!r.ok) {
        if (r.status === 401) $('keyBtn').style.display = '';
        setStatus('offline', r.status === 401 ? 'Auth Required' : 'Offline');
        return;
      }
      const j = await r.json();
      const prevMain = modelSelect.value;
      const prevA = $('arenaModelA').value;
      const prevB = $('arenaModelB').value;
      modelCtxMap = {};
      modelSamplingMap = {};
      (j.data || []).forEach(m => {
        if (m && m.id) {
          modelCtxMap[m.id] = Number(m.context_window || m.context_length || m.max_context_length || 0);
          modelSamplingMap[m.id] = m.default_sampling || null;
        }
      });
      loadedModels = (j.data || []).map(m => m.id);
      if (loadedModels.length) {
        const opts = loadedModels.map(id => `<option value="${esc(id)}">${esc(id)}</option>`).join('');
        modelSelect.innerHTML = opts;
        $('arenaModelA').innerHTML = opts;
        $('arenaModelB').innerHTML = opts;
        if (loadedModels.includes(prevMain)) modelSelect.value = prevMain;
        if (loadedModels.includes(prevA)) $('arenaModelA').value = prevA;
        if (loadedModels.includes(prevB)) $('arenaModelB').value = prevB;
        else if (loadedModels.length > 1) $('arenaModelB').selectedIndex = 1;
      } else {
        modelSelect.innerHTML = '<option value="">No models loaded</option>';
      }
      updateCtxHint();
      syncModelSamplingDefaults();
      setStatus('online', 'Online');
    } catch (_) {
      setStatus('offline', 'Offline');
    }
  }

  function setStatus(state, label) {
    statusBadge.textContent = label;
    statusBadge.classList.remove('online', 'offline');
    if (state === 'online') statusBadge.classList.add('online');
    if (state === 'offline') statusBadge.classList.add('offline');
  }

  let wasOffline = false;
  async function pollTelemetry() {
    try {
      const r = await fetch('/v1/telemetry', {headers: apiHeaders()});
      if (r.status === 401) {
        $('keyBtn').style.display = '';
        setStatus('offline', 'Auth Required');
        return;
      }
      if (!r.ok) {
        setStatus('offline', 'Offline');
        wasOffline = true;
        return;
      }
      if (wasOffline) { wasOffline = false; refreshModels(); }
      setStatus('online', 'Online');
      const t = await r.json();
      const eng = t.engine || {};
      const sys = t.system || {};
      telemetryCtx = Number(eng.n_ctx_per_slot || 0);
      updateCtxHint();
      const tps = Number(eng.last_decode_tps || 0);
      const drafted = Number(eng.total_drafted_tokens || 0);
      const accepted = Number(eng.total_accepted_draft_tokens || 0);
      const spec = drafted > 0 ? (accepted / drafted) * 100.0 : 0;
      const memBytes = Number(sys.phys_footprint_bytes || sys.rss_bytes || 0);
      const memMib = memBytes / (1024 * 1024);
      const memStr = memMib >= 1024 ? (memMib / 1024).toFixed(2) + ' GiB' : Math.round(memMib) + ' MiB';
      const activeSlots = Number(eng.active_slots || 0);
      const totalSlots = Number(eng.n_slots || 0);
      const kvHits = Number(eng.total_radix_hits || 0) + Number(eng.total_disk_kv_hits || 0);
      $('mTps').textContent = tps.toFixed(1) + ' tok/s';
      $('mSpec').textContent = spec.toFixed(1) + '%';
      $('mRss').textContent = memStr;
      $('mSlots').textContent = totalSlots > 0 ? (activeSlots + ' / ' + totalSlots) : String(activeSlots);
      $('kvHitsBadge').textContent = kvHits > 0 ? ('KV hits: ' + kvHits) : '';
      const gb = $('gpuBadge');
      if (gb) {
        if (!eng.model_name) {
          gb.textContent = '';
        } else if (eng.is_photon) {
          gb.textContent = 'PHOTON';
          gb.style.color = 'var(--accent)';
        } else if (Number(eng.n_gpu_layers || 0) <= 0) {
          gb.textContent = 'CPU (0 GPU layers)';
          gb.style.color = 'var(--warn)';
        } else {
          const gl = Number(eng.n_gpu_layers);
          gb.textContent = gl >= 999 ? 'GPU' : ('GPU ' + gl + 'L');
          gb.style.color = 'var(--ok)';
        }
      }

      tpsHistory.push(tps);
      if (tpsHistory.length > 40) tpsHistory.shift();
      const maxV = Math.max(10, ...tpsHistory);
      const pts = tpsHistory.map((v, idx) => {
        const x = (idx / Math.max(1, tpsHistory.length - 1)) * 280;
        const y = 46 - (v / maxV) * 40;
        return x.toFixed(1) + ',' + y.toFixed(1);
      }).join(' ');
      if (pts) $('sparkLine').setAttribute('points', pts);
    } catch (_) {
      setStatus('offline', 'Offline');
      wasOffline = true;
    }
  }

  loadThreads();
  refreshModels();
  pollTelemetry();
  setInterval(pollTelemetry, 2000);
})();
</script>
</body>
</html>
)HTML";
  return kHtml;
}

}  // namespace phollama
