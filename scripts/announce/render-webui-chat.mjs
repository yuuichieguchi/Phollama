#!/usr/bin/env node
/**
 * Standalone Web UI dialogue release-announcement video renderer (1080p MP4).
 * Completely separate from scripts/demo-video.sh (which records real 1.0x benchmarks).
 * Uses headless Google Chrome (CDP) + ffmpeg. Zero npm dependencies.
 */

import { spawn, spawnSync } from 'node:child_process';
import { once } from 'node:events';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const CHROME_READY_TIMEOUT_MS = 20_000;
const DEFAULT_CHROME_CANDIDATES = [
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/Applications/Chromium.app/Contents/MacOS/Chromium',
];

function parseScenarioSemver(name) {
  const m = /^v(\d+)\.(\d+)\.(\d+)(?:-[^.]+)?\.json$/.exec(name);
  if (!m) return null;
  return [Number(m[1]), Number(m[2]), Number(m[3])];
}

function findLatestScenario(scriptDir) {
  const entries = fs.readdirSync(scriptDir);
  const candidates = [];
  for (const entry of entries) {
    const ver = parseScenarioSemver(entry);
    if (ver) {
      candidates.push({ file: path.join(scriptDir, entry), ver });
    }
  }
  if (candidates.length === 0) {
    return path.join(scriptDir, 'v0.8.0.json');
  }
  candidates.sort((a, b) => {
    for (let i = 0; i < 3; i += 1) {
      if (a.ver[i] !== b.ver[i]) return b.ver[i] - a.ver[i];
    }
    return b.file.localeCompare(a.file);
  });
  return candidates[0].file;
}

function parseArgs(argv) {
  const scriptDir = path.dirname(fileURLToPath(import.meta.url));
  const args = {
    config: findLatestScenario(scriptDir),
    out: '',
    outGif: '',
    fps: 0,
    noCamera: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--config' && i + 1 < argv.length) {
      args.config = argv[++i];
    } else if (a === '--out' && i + 1 < argv.length) {
      args.out = argv[++i];
    } else if (a === '--out-gif' && i + 1 < argv.length) {
      args.outGif = argv[++i];
    } else if (a === '--fps' && i + 1 < argv.length) {
      args.fps = Number(argv[++i]);
    } else if (a === '--no-camera') {
      args.noCamera = true;
    } else if (a === '--help' || a === '-h') {
      console.log(
        'Usage: render-webui-chat.mjs --config <scenario.json> [--out <out.mp4>] [--out-gif <out.gif>] [--fps <int>] [--no-camera]',
      );
      process.exit(0);
    } else if (!a.startsWith('-')) {
      args.config = a;
    } else {
      throw new Error(`Unknown option: ${a}`);
    }
  }
  return args;
}

function resolveChromeBinary() {
  for (const cand of DEFAULT_CHROME_CANDIDATES) {
    if (fs.existsSync(cand)) return cand;
  }
  throw new Error('Google Chrome binary not found');
}

function encodeGifPass(ffmpeg, mp4Path, gifPath, w, h, gifFps, maxColors) {
  const res = spawnSync(
    ffmpeg,
    [
      '-y',
      '-i',
      mp4Path,
      '-vf',
      `fps=${gifFps},scale=${w}:${h}:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=${maxColors}:stats_mode=full[p];[s1][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle`,
      '-loop',
      '0',
      gifPath,
    ],
    { stdio: 'pipe', encoding: 'utf8' },
  );
  if (res.status !== 0) {
    throw new Error(`ffmpeg GIF failed (${res.status}):\n${res.stderr}`);
  }
  return fs.statSync(gifPath).size;
}

function resolveFfmpegBinary() {
  for (const cand of ['/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg', 'ffmpeg']) {
    if (cand === 'ffmpeg' || fs.existsSync(cand)) return cand;
  }
  throw new Error('ffmpeg binary not found');
}

function waitForDevToolsPort(stderrStream, timeoutMs) {
  return new Promise((resolve, reject) => {
    let buffer = '';
    const timer = setTimeout(() => {
      cleanup();
      reject(new Error(`Chrome DevTools did not start within ${timeoutMs}ms\n${buffer}`));
    }, timeoutMs);

    const onData = (chunk) => {
      buffer += chunk;
      const match = /DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)\//.exec(buffer);
      if (match && match[1]) {
        cleanup();
        resolve(Number(match[1]));
      }
    };

    const cleanup = () => {
      clearTimeout(timer);
      stderrStream.off('data', onData);
    };

    stderrStream.on('data', onData);
  });
}

function connectCdp(wsUrl) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(wsUrl);
    let nextId = 1;
    const pending = new Map();

    ws.addEventListener('open', () => {
      resolve({
        call: (method, params = {}) =>
          new Promise((res, rej) => {
            const id = nextId++;
            pending.set(id, { resolve: res, reject: rej });
            ws.send(JSON.stringify({ id, method, params }));
          }),
        close: () => ws.close(),
      });
    });

    ws.addEventListener('message', (event) => {
      const msg = JSON.parse(String(event.data));
      if (msg.id === undefined) return;
      const entry = pending.get(msg.id);
      if (!entry) return;
      pending.delete(msg.id);
      if (msg.error) entry.reject(new Error(msg.error.message || `CDP error on ${msg.id}`));
      else entry.resolve(msg.result || {});
    });

    ws.addEventListener('error', (event) => {
      reject(new Error(`CDP WebSocket error: ${String(event)}`));
    });
  });
}

function escapeHtml(s) {
  return String(s ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function buildSchedule(cfg) {
  const turns = Array.isArray(cfg.turns) ? cfg.turns : [];
  let cursor = 0.25;
  const scheduled = [];

  for (let i = 0; i < turns.length; i += 1) {
    const t = turns[i];
    const userText = String(t.user || '');
    const thinkText = String(t.think || '');
    const replyText = String(t.reply || '');
    const codeObj = t.code && t.code.content ? t.code : null;
    const codeText = codeObj ? String(codeObj.content) : '';
    const tailText = String(t.tail || '');
    const ctaUrl = String(t.ctaUrl || '');

    const userTypeSec = Number(t.userTypeSec ?? Math.max(0.8, Math.min(1.6, userText.length * 0.017)));
    const sendHoldSec = Number(t.sendHoldSec ?? 0.24);
    const preAiGapSec = 0.10;

    const thinkSec = thinkText
      ? Number(t.thinkSec ?? Math.max(1.1, Math.min(2.2, thinkText.length * 0.011)))
      : 0;
    const thinkCollapseGap = thinkText ? 0.10 : 0;

    const replySec = replyText
      ? Number(t.replySec ?? Math.max(1.8, Math.min(4.8, replyText.length * 0.023)))
      : 0;
    const codeSec = codeText
      ? Number(t.codeSec ?? Math.max(1.5, Math.min(2.8, codeText.length * 0.019)))
      : 0;
    const tailSec = tailText
      ? Number(t.tailSec ?? Math.max(0.9, Math.min(2.0, tailText.length * 0.021)))
      : 0;
    const ctaFadeSec = ctaUrl ? 0.40 : 0;
    const pauseAfterSec = Number(t.pauseAfterSec ?? (i === turns.length - 1 ? 0 : 0.25));

    const typeStart = cursor;
    const typeEnd = typeStart + userTypeSec;
    const sendPressAt = typeEnd;
    const submitAt = typeEnd + sendHoldSec;
    const aiStart = submitAt + preAiGapSec;

    let pos = aiStart;
    const thinkStart = pos;
    const thinkEnd = pos + thinkSec;
    pos = thinkEnd + thinkCollapseGap;

    const replyStart = pos;
    const replyEnd = pos + replySec;
    pos = replyEnd + (replySec && codeSec ? 0.10 : 0);

    const codeStart = pos;
    const codeEnd = pos + codeSec;
    pos = codeEnd + ((codeSec || replySec) && (tailSec || ctaUrl) ? 0.10 : 0);

    const tailStart = pos;
    const tailEnd = pos + tailSec;
    pos = tailEnd;

    const ctaStart = pos;
    const ctaEnd = pos + ctaFadeSec;
    pos = ctaEnd;

    const aiEnd = pos;
    cursor = aiEnd + pauseAfterSec;

    scheduled.push({
      index: i,
      userText,
      assistantName: String(t.assistantName || cfg.header?.modelName || 'Phollama'),
      assistantSub: String(t.assistantSub || `Phollama ${cfg.header?.badgeVersion || 'v0.8.0'}`),
      thinkText,
      replyText,
      codeHeader: codeObj ? String(codeObj.header || 'sh') : '',
      codeText,
      tailText,
      ctaUrl,
      doneStatus: String(t.doneStatus || 'DONE'),
      typingCaption: String(t.typingCaption || t.caption || ''),
      replyCaption: String(t.replyCaption || t.caption || ''),
      typeStart,
      typeEnd,
      sendPressAt,
      submitAt,
      aiStart,
      thinkStart,
      thinkEnd,
      replyStart,
      replyEnd,
      codeStart,
      codeEnd,
      tailStart,
      tailEnd,
      ctaStart,
      ctaEnd,
      aiEnd,
    });
  }

  const outroHoldSec = Number(cfg.outroHoldSec ?? 2.5);
  const totalSec = Math.max(6.0, cursor + outroHoldSec);
  return { scheduled, totalSec };
}

function resolveBrandLogoDataUri() {
  try {
    const scriptDir = path.dirname(fileURLToPath(import.meta.url));
    const webuiPath = path.resolve(scriptDir, '../../src/webui.cpp');
    if (!fs.existsSync(webuiPath)) return '';
    const src = fs.readFileSync(webuiPath, 'utf8');
    const fnIdx = src.indexOf('webui_favicon_svg()');
    if (fnIdx < 0) return '';
    const endIdx = src.indexOf('return kSvg;', fnIdx);
    const body = src.slice(fnIdx, endIdx > fnIdx ? endIdx : fnIdx + 40000);
    // Join chunked C++ raw string literals: s += R"SVG(...)SVG";
    const joined = [...body.matchAll(/R"SVG\(([\s\S]*?)\)SVG"/g)].map((m) => m[1]).join('');
    const m = /href="(data:image\/png;base64,[^"]+)"/.exec(joined);
    return m && m[1] ? m[1] : '';
  } catch {
    return '';
  }
}

function buildHtml(cfg, scheduleInfo, fps, width, height, noCamera) {
  const header = cfg.header || {};
  const sidebar = cfg.sidebar || {};
  const hud = cfg.hud || {};
  const camRaw = cfg.camera || {};
  const cameraCfg = {
    enabled: noCamera ? false : (camRaw.enabled !== false),
    typingZoom: Number(camRaw.typingZoom ?? 1.54),
    replyZoom: Number(camRaw.replyZoom ?? 1.44),
    smoothness: Number(camRaw.smoothness ?? 6.5),
    outroPullbackSec: Number(camRaw.outroPullbackSec ?? 1.2),
    outroSettleSec: Number(camRaw.outroSettleSec ?? 0.6),
  };
  const brandDataUri = resolveBrandLogoDataUri();
  const brandIconHtml = brandDataUri
    ? `<img src="${brandDataUri}" width="28" height="28" style="border-radius:7px;display:block;flex-shrink:0" alt="Phollama">`
    : `<svg width="28" height="28" viewBox="0 0 64 64" aria-hidden="true">
        <defs>
          <linearGradient id="pbg" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#2c2c32"/>
            <stop offset="100%" stop-color="#141418"/>
          </linearGradient>
          <linearGradient id="pg" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#f5f5f7"/>
            <stop offset="100%" stop-color="#a1a1aa"/>
          </linearGradient>
        </defs>
        <rect x="2" y="2" width="60" height="60" rx="16" fill="url(#pbg)" stroke="rgba(255,255,255,0.16)" stroke-width="1.5"/>
        <path d="M19 45V19h14c7.2 0 12 3.8 12 9.8s-4.8 9.8-12 9.8h-6.8V45H19zm7.2-12.5h6.3c3.5 0 5.4-1.5 5.4-3.7s-1.9-3.7-5.4-3.7h-6.3v7.4z" fill="url(#pg)"/>
        <circle cx="46" cy="45" r="4.5" fill="#3b82c4"/>
      </svg>`;
  const introCaption = String(cfg.introCaption || '');
  const outroCaption = String(cfg.outroCaption || '');
  const pastThreads = Array.isArray(sidebar.pastThreads) ? sidebar.pastThreads : [];
  const metrics = Array.isArray(hud.metrics) ? hud.metrics.slice(0, 4) : [];
  const configRows = Array.isArray(hud.configRows) ? hud.configRows : [];
  const { scheduled, totalSec } = scheduleInfo;
  const totalFrames = Math.round(totalSec * fps);

  const turnsHtml = scheduled
    .map((tr) => {
      const thinkBlock = tr.thinkText
        ? `<details class="think" id="a${tr.index}-think" style="display:none">
             <summary id="a${tr.index}-think-sum">Thinking…</summary>
             <pre id="a${tr.index}-think-body"></pre>
           </details>`
        : '';
      const codeBlock = tr.codeText
        ? `<div class="code-wrap" id="a${tr.index}-code-wrap" style="display:none">
             <div class="code-head"><span>${escapeHtml(tr.codeHeader)}</span><span>Copy</span></div>
             <pre id="a${tr.index}-code"></pre>
           </div>`
        : '';
      const ctaBlock =
        tr.tailText || tr.ctaUrl
          ? `<div id="a${tr.index}-cta-wrap" style="display:none">
               ${tr.tailText ? `<div class="msg-body" id="a${tr.index}-tail" style="margin-bottom:4px"></div>` : ''}
               ${tr.ctaUrl ? `<div class="repo-callout" id="a${tr.index}-repo">${escapeHtml(tr.ctaUrl)}</div>` : ''}
             </div>`
          : '';
      return `
        <div class="msg user" id="u${tr.index}" style="display:none">
          <div class="msg-role">
            <span>You</span>
            <span class="msg-actions"><span class="msg-btn">Copy</span><span class="msg-btn">Edit</span></span>
          </div>
          <div class="msg-body" id="u${tr.index}-body"></div>
        </div>
        <div class="msg" id="a${tr.index}" style="display:none">
          <div class="msg-role">
            <span>${escapeHtml(tr.assistantName)} <span style="color:#64748b">· ${escapeHtml(tr.assistantSub)}</span></span>
            <span class="msg-meta">
              <span id="a${tr.index}-stat">STREAMING…</span>
              <span class="msg-btn">Copy</span>
            </span>
          </div>
          ${thinkBlock}
          <div class="msg-body" id="a${tr.index}-body" style="display:none"></div>
          ${codeBlock}
          ${ctaBlock}
        </div>`;
    })
    .join('\n');

  const metricsHtml = metrics
    .map((m, idx) => {
      const toneClass =
        m.tone === 'ok' ? 'ok' : m.tone === 'warn' ? 'warn' : m.tone === 'accent' ? 'accent' : '';
      const idAttr = m.isSlots ? ' id="mSlots"' : ` id="mMetric${idx}"`;
      return `<div class="metric"><div class="k">${escapeHtml(m.label)}</div><div class="v ${toneClass}"${idAttr}>${escapeHtml(m.value)}</div></div>`;
    })
    .join('\n');

  const configRowsHtml = configRows
    .map((r) => {
      const style = r.tone === 'ok' ? ' style="color:var(--ok)"' : '';
      return `<div class="kv-row"><span class="kv-k">${escapeHtml(r.label)}</span><span class="kv-v"${style}>${escapeHtml(r.value)}</span></div>`;
    })
    .join('\n');

  const pastThreadsHtml = pastThreads
    .map(
      (th) =>
        `<div class="thread-item"><span class="thread-title">${escapeHtml(th)}</span></div>`,
    )
    .join('\n');

  const scheduleJson = JSON.stringify(scheduled).replaceAll('<', '\\u003c');

  return `<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<style>
  :root {
    --bg: #121212;
    --bg-glow: none;
    --sidebar-bg: #1c1c1c;
    --topbar-bg: #181818;
    --panel: #242424;
    --panel-solid: #1c1c1c;
    --panel2: rgba(255, 255, 255, 0.055);
    --panel2-hover: rgba(255, 255, 255, 0.09);
    --surface-elev: #2c2c2c;
    --border: rgba(255, 255, 255, 0.085);
    --border-strong: rgba(255, 255, 255, 0.14);
    --inset-hi: inset 0 1px 0 rgba(255, 255, 255, 0.07);
    --text: #f5f5f7;
    --text-soft: #d1d1d6;
    --muted: #8e8e93;
    --accent: #3b82c4;
    --accent-soft: rgba(59, 130, 196, 0.16);
    --accent-ring: rgba(59, 130, 196, 0.28);
    --accent2: #5a6999;
    --user-bubble: rgba(255, 255, 255, 0.085);
    --user-bubble-border: rgba(255, 255, 255, 0.07);
    --ok: #3b9b6d;
    --ok-soft: rgba(59, 155, 109, 0.16);
    --warn: #c9963b;
    --warn-soft: rgba(201, 150, 59, 0.16);
    --danger: #c45750;
    --danger-soft: rgba(196, 87, 80, 0.16);
    --code: #0e0e0e;
    --composer-bg: #242424;
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.35);
    --shadow-md: 0 10px 28px rgba(0, 0, 0, 0.38), 0 2px 6px rgba(0, 0, 0, 0.28);
    --sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Segoe UI", Roboto, sans-serif;
    --mono: ui-monospace, "SF Mono", SFMono-Regular, Menlo, Monaco, monospace;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  html, body {
    width: ${width}px;
    height: ${height}px;
    overflow: hidden;
    background: var(--bg);
    color: var(--text);
    font: 17.5px/1.55 var(--sans);
    -webkit-font-smoothing: antialiased;
    letter-spacing: -0.006em;
  }

  #viewport {
    position: relative;
    width: ${width}px;
    height: ${height}px;
    overflow: hidden;
    background: var(--bg);
    background-image: var(--bg-glow);
  }

  .app {
    display: grid;
    grid-template-rows: 64px 1fr;
    width: ${width}px;
    height: ${height}px;
    background: transparent;
    transform-origin: 0 0;
    will-change: transform;
  }

  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 20px;
    background: var(--topbar-bg);
    border-bottom: 1px solid var(--border);
    gap: 12px;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 11px;
    font-weight: 600;
    font-size: 19px;
    letter-spacing: -0.015em;
    color: var(--text);
  }

  .btn {
    background: var(--panel2);
    color: var(--text-soft);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 7px 13px;
    font: inherit;
    font-size: 14.5px;
    font-weight: 500;
    white-space: nowrap;
  }

  .btn.sm {
    font-size: 14px;
    padding: 5px 10px;
    border-radius: 8px;
    background: transparent;
    border-color: transparent;
    color: var(--muted);
  }

  .btn.primary {
    background: var(--accent);
    color: #fff;
    border: 1px solid rgba(255, 255, 255, 0.14);
    font-weight: 600;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.22);
  }

  .btn.danger {
    border-color: rgba(255, 69, 58, 0.34);
    color: var(--danger);
    background: var(--danger-soft);
    font-weight: 600;
  }

  .badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12.5px;
    font-weight: 500;
    padding: 3px 10px;
    border-radius: 999px;
    background: var(--panel2);
    color: var(--text-soft);
    border: 1px solid var(--border);
  }

  .badge::before {
    content: "";
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: currentColor;
    opacity: 0.85;
  }

  .badge.online {
    background: var(--ok-soft);
    color: var(--ok);
    border-color: rgba(59, 155, 109, 0.34);
  }

  .badge.exp {
    background: var(--panel2);
    color: var(--text-soft);
    border-color: var(--border-strong);
  }

  .badge.exp::before {
    display: none;
  }

  .controls {
    display: flex;
    align-items: center;
    gap: 6px;
  }

  header .controls .btn {
    background: transparent;
    border-color: transparent;
    color: var(--text-soft);
    padding: 6px 11px;
    border-radius: 8px;
    font-size: 14.5px;
  }

  .model-select {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 6px 14px;
    font-size: 14.5px;
    font-weight: 500;
    font-family: var(--mono);
    color: var(--text);
    box-shadow: var(--shadow-sm);
  }

  .shell {
    display: grid;
    grid-template-columns: 268px 1fr 352px;
    min-height: 0;
    overflow: hidden;
  }

  .sidebar {
    display: flex;
    flex-direction: column;
    background: var(--sidebar-bg);
    border-right: 1px solid var(--border);
    padding: 16px 12px 14px;
    gap: 11px;
    min-height: 0;
  }

  .new-chat-btn {
    height: 40px;
    border-radius: 11px;
    background: var(--surface-elev);
    color: var(--text);
    border: 1px solid var(--border-strong);
    font-weight: 600;
    font-size: 14.5px;
    letter-spacing: -0.01em;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: var(--inset-hi), var(--shadow-sm);
  }

  .search-box {
    background: var(--panel2);
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 8px 12px;
    font-size: 13.5px;
    color: var(--muted);
  }

  .sidebar-section-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--muted);
    padding: 6px 10px 0;
  }

  .thread-list {
    display: flex;
    flex-direction: column;
    gap: 4px;
    flex: 1;
  }

  .thread-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 12px;
    border-radius: 10px;
    border: 1px solid transparent;
    font-size: 14px;
    color: var(--muted);
  }

  .thread-item.active {
    background: var(--panel2-hover);
    border-color: var(--border);
    color: var(--text);
    font-weight: 600;
    box-shadow: var(--inset-hi);
  }

  .thread-title {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .sidebar-foot {
    padding: 8px 10px 0;
    border-top: 1px solid var(--border);
    font-size: 12px;
    color: var(--muted);
    font-family: var(--mono);
    text-align: center;
  }

  .chat-pane {
    display: flex;
    flex-direction: column;
    min-height: 0;
    background: transparent;
  }

  .messages {
    position: relative;
    flex: 1;
    overflow-y: hidden;
    padding: 26px 40px;
    display: flex;
    flex-direction: column;
    gap: 20px;
  }

  .msg {
    width: 100%;
    max-width: 1040px;
    padding: 6px 8px;
    border-radius: 14px;
    border: none;
    background: transparent;
    box-shadow: none;
  }

  .msg.user {
    align-self: flex-end;
    background: transparent;
    border: none;
    border-radius: 0;
    padding: 0;
    max-width: 820px;
    box-shadow: none;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
  }

  .msg-role {
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    width: 100%;
  }

  .msg.user .msg-role {
    color: var(--muted);
    justify-content: flex-end;
    padding-right: 4px;
    gap: 8px;
  }

  .msg.user .msg-body {
    background: var(--user-bubble);
    border: 1px solid var(--user-bubble-border);
    box-shadow: var(--inset-hi), var(--shadow-sm);
    border-radius: 18px 18px 6px 18px;
    padding: 10px 16px;
    color: var(--text);
  }

  .msg-meta {
    display: flex;
    align-items: center;
    gap: 8px;
    font-family: var(--mono);
    font-size: 12px;
    color: var(--muted);
    font-weight: 500;
  }

  .msg-actions { display: flex; gap: 6px; }

  .msg-btn {
    background: transparent;
    border: 1px solid transparent;
    color: var(--muted);
    font-size: 12px;
    padding: 2px 8px;
    border-radius: 6px;
  }

  .msg-body {
    font-size: 18px;
    line-height: 1.62;
    color: var(--text-soft);
    white-space: pre-wrap;
    word-break: break-word;
  }

  details.think {
    margin: 4px 0 12px;
    padding: 7px 12px;
    border-radius: 11px;
    background: var(--panel2);
    border: 1px solid var(--border);
  }

  details.think summary {
    list-style: none;
    color: var(--muted);
    font-size: 13.5px;
    font-weight: 500;
    display: flex;
    align-items: center;
    gap: 8px;
  }

  details.think summary::before { content: '▸'; display: inline-block; }
  details.think[open] summary::before { content: '▾'; }

  details.think pre {
    margin: 8px 0 2px;
    white-space: pre-wrap;
    font-family: var(--mono);
    font-size: 13.5px;
    line-height: 1.55;
    color: var(--muted);
  }

  .code-wrap {
    margin: 12px 0;
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    background: var(--code);
    box-shadow: var(--shadow-sm);
  }

  .code-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 12px;
    background: var(--panel2);
    border-bottom: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 500;
    color: var(--muted);
  }

  .code-head span:last-child {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 2px 9px;
    font-family: var(--sans);
    font-size: 11.5px;
    color: var(--text-soft);
  }

  .code-wrap pre {
    margin: 0;
    padding: 13px 14px;
    font: 15.5px/1.55 var(--mono);
    color: var(--text);
    white-space: pre-wrap;
  }

  .repo-callout {
    margin-top: 10px;
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 9px 16px;
    border-radius: 11px;
    background: var(--accent-soft);
    border: 1px solid rgba(59, 130, 196, 0.42);
    font-family: var(--mono);
    font-size: 16.5px;
    font-weight: 600;
    color: #8ab8e6;
  }

  .caret {
    display: inline-block;
    width: 9px;
    height: 20px;
    vertical-align: -3px;
    margin-left: 2px;
    background: var(--accent);
    border-radius: 2px;
  }

  .composer {
    padding: 10px 40px 76px;
    border-top: none;
    background: transparent;
  }

  .scene-caption {
    position: absolute;
    left: 50%;
    bottom: 12px;
    transform: translateX(-50%);
    z-index: 40;
    max-width: 1560px;
    padding: 7px 20px;
    border-radius: 999px;
    background: rgba(18, 20, 24, 0.92);
    border: 1px solid rgba(255, 255, 255, 0.14);
    color: #f3f4f6;
    font-size: 17px;
    font-weight: 500;
    line-height: 1.25;
    letter-spacing: -0.005em;
    white-space: nowrap;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.42);
    pointer-events: none;
  }

  .composer-box {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 7px 8px 7px 9px;
    border-radius: 18px;
    border: 1px solid var(--border-strong);
    background: var(--composer-bg);
    max-width: 1040px;
    margin: 0 auto;
    box-shadow: var(--inset-hi), var(--shadow-md);
  }

  .composer-box.typing {
    border-color: rgba(59, 130, 196, 0.55);
    box-shadow: var(--shadow-md), 0 0 0 2.5px var(--accent-ring), var(--inset-hi);
  }

  .icon-btn {
    width: 36px;
    height: 36px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border-radius: 999px;
    font-size: 22px;
    color: var(--muted);
  }

  .composer-input {
    flex: 1;
    font-size: 17px;
    line-height: 26px;
    min-height: 28px;
    color: var(--text);
    white-space: pre-wrap;
  }

  .composer-placeholder { color: var(--muted); }

  .send-btn {
    height: 36px;
    padding: 0 16px;
    border-radius: 999px;
    font-size: 14px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }

  .send-btn.pressed {
    transform: scale(0.96);
    filter: brightness(1.1);
  }

  .hud {
    border-left: 1px solid var(--border);
    background: var(--sidebar-bg);
    padding: 16px 14px;
    display: flex;
    flex-direction: column;
    gap: 13px;
    min-height: 0;
  }

  .card {
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 13px;
    box-shadow: var(--inset-hi);
  }

  .card h3 {
    margin: 0 0 11px;
    font-size: 11.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.055em;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }

  .metrics {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 9px;
  }

  .metric {
    background: transparent;
    border: none;
    border-radius: 8px;
    padding: 6px 4px;
  }

  .metric .k { font-size: 11.5px; color: var(--muted); }
  .metric .v { font-size: 17.5px; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; color: var(--text); }
  .v.warn { color: var(--warn); }
  .v.ok { color: var(--text); }
  .v.accent { color: var(--accent); }

  svg.spark {
    width: 100%;
    height: 52px;
    display: block;
    margin-top: 8px;
    background: transparent;
    border-radius: 10px;
    border: none;
  }

  .kv-list { display: grid; gap: 7px; font-size: 13.5px; }

  .kv-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: transparent;
    border: none;
    border-bottom: 1px solid var(--border);
    border-radius: 0;
    padding: 6px 2px;
  }

  .kv-row:last-child { border-bottom: none; padding-bottom: 2px; }

  .kv-k { color: var(--muted); }
  .kv-v { font-family: var(--mono); font-weight: 500; color: var(--text); font-size: 12.5px; }

  .repo-box {
    background: var(--panel2);
    border: 1px solid var(--border-strong);
    border-radius: 10px;
    padding: 9px 10px;
    font-family: var(--mono);
    font-size: 10.5px;
    letter-spacing: -0.02em;
    color: var(--accent);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .plat-note { margin-top: 8px; font-size: 12.5px; color: var(--muted); }
</style>
</head>
<body>
<div id="viewport">
<div class="app" id="app">
  <header>
    <div class="brand">
      <div class="btn sm">☰</div>
      ${brandIconHtml}
      <span>Phollama</span>
      <span class="badge">${escapeHtml(header.badgeVersion || 'v0.17.0')}</span>
      <span class="badge online">${escapeHtml(header.statusLabel || 'Online')}</span>
      ${header.extraBadge ? `<span class="badge exp">${escapeHtml(header.extraBadge)}</span>` : ''}
    </div>
    <div class="controls">
      <div class="model-select">${escapeHtml(header.modelName || 'Phollama')} ▾</div>
      <div class="btn">Tools</div>
      <div class="btn">Workspace</div>
      <div class="btn">Arena</div>
      <div class="btn">Fusion</div>
      <div class="btn">Models</div>
      <div class="btn">Setup</div>
      <div class="btn">Connect Agents</div>
      <div class="btn">Theme</div>
    </div>
  </header>

  <div class="shell">
    <aside class="sidebar">
      <div class="new-chat-btn">+ New Chat</div>
      <div class="search-box">Search chats…</div>
      <div class="sidebar-section-label">Conversations</div>
      <div class="thread-list">
        <div class="thread-item active">
          <span class="thread-title">${escapeHtml(sidebar.activeThread || 'Phollama Release')}</span>
        </div>
        ${pastThreadsHtml}
      </div>
      <div class="sidebar-foot">Phollama ${escapeHtml(header.badgeVersion || 'v0.11.0')}</div>
    </aside>

    <section class="chat-pane">
      <div class="messages" id="messages">
        ${turnsHtml}
      </div>
      <div class="composer">
        <div class="composer-box" id="composerBox">
          <div class="icon-btn">+</div>
          <div class="composer-input" id="composerInput">
            <span class="composer-placeholder">Message Phollama…</span>
          </div>
          <div class="btn primary send-btn" id="sendBtn">Send</div>
          <div class="btn danger send-btn" id="stopBtn" style="display:none">Stop</div>
        </div>
      </div>
    </section>

    <aside class="hud">
      <div class="card">
        <h3>${escapeHtml(hud.metricsTitle || 'Verified Metrics')} <span style="color:var(--ok);font-weight:600">${escapeHtml(hud.metricsBadge || '')}</span></h3>
        <div class="metrics">${metricsHtml}</div>
        <svg class="spark" viewBox="0 0 280 50" preserveAspectRatio="none">
          <polyline id="sparkLine" fill="none" stroke="#3b82c4" stroke-width="2.2" points="0,44 280,44"/>
        </svg>
        ${hud.sparkNote ? `<div style="font-size:12.5px;color:var(--muted);margin-top:6px">${escapeHtml(hud.sparkNote)}</div>` : ''}
      </div>

      <div class="card">
        <h3>${escapeHtml(hud.configTitle || 'Runtime Config')}</h3>
        <div class="kv-list">${configRowsHtml}</div>
      </div>

      <div class="card">
        <h3>${escapeHtml(hud.repoTitle || 'Repository & Binaries')}</h3>
        <div class="repo-box">${escapeHtml(hud.repoUrl || 'https://github.com/yuuichieguchi/Phollama')}</div>
        ${hud.repoNote ? `<div class="plat-note">${escapeHtml(hud.repoNote)}</div>` : ''}
      </div>
    </aside>
  </div>
</div>
<div class="scene-caption" id="sceneCaption" style="display:none"></div>
</div>

<script>
  const TOTAL_FRAMES = ${totalFrames};
  const FPS = ${fps};
  const TOTAL_SEC = TOTAL_FRAMES / FPS;
  const WIDTH = ${width};
  const HEIGHT = ${height};
  const CAM = ${JSON.stringify(cameraCfg)};
  const TURNS = ${scheduleJson};
  const INTRO_CAPTION = ${JSON.stringify(introCaption).replaceAll('<', '\\u003c')};
  const OUTRO_CAPTION = ${JSON.stringify(outroCaption).replaceAll('<', '\\u003c')};
  const camState = { fx: WIDTH / 2, fy: HEIGHT / 2, s: 1.0, initialized: false };

  function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }
  function clamp01(x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
  function easeInOutCubic(t) {
    t = clamp01(t);
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }
  function blinkCaret(t) { return (Math.floor(t * 2.6) % 2 === 0) ? '<span class="caret"></span>' : ''; }
  function escapeHtmlJs(s) {
    return s.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
  }
  function renderTextWithCaret(el, fullText, progress, showCaret, t) {
    const n = Math.floor(clamp01(progress) * fullText.length);
    el.innerHTML = escapeHtmlJs(fullText.slice(0, n)) + (showCaret ? blinkCaret(t) : '');
  }

  window.__totalFrames = TOTAL_FRAMES;
  window.__renderFrame = function(frameIdx) {
    const t = frameIdx / FPS;
    const composerBox = document.getElementById('composerBox');
    const composerInput = document.getElementById('composerInput');
    const sendBtn = document.getElementById('sendBtn');
    const stopBtn = document.getElementById('stopBtn');
    const mSlots = document.getElementById('mSlots');
    const sparkLine = document.getElementById('sparkLine');

    let composerText = '';
    let isTyping = false;
    let sendPressed = false;
    let activeStream = false;

    for (const tr of TURNS) {
      if (t >= tr.typeStart && t < tr.submitAt) {
        isTyping = true;
        const p = clamp01((t - tr.typeStart) / Math.max(0.01, tr.typeEnd - tr.typeStart));
        composerText = tr.userText.slice(0, Math.floor(p * tr.userText.length));
        sendPressed = (t >= tr.sendPressAt);
        break;
      }
      if (t >= tr.submitAt && t < tr.aiEnd) {
        activeStream = true;
        break;
      }
    }

    if (isTyping) {
      composerBox.className = 'composer-box typing';
      composerInput.innerHTML = escapeHtmlJs(composerText) + blinkCaret(t);
    } else {
      composerBox.className = 'composer-box';
      composerInput.innerHTML = '<span class="composer-placeholder">Message Phollama… (Enter to send, Shift+Enter for newline)</span>';
    }

    if (activeStream) {
      sendBtn.style.display = 'none';
      stopBtn.style.display = 'inline-flex';
      if (mSlots) { mSlots.textContent = '1 / 1'; mSlots.style.color = '#3b9b6d'; }
    } else {
      sendBtn.style.display = 'inline-flex';
      sendBtn.className = sendPressed ? 'btn primary send-btn pressed' : 'btn primary send-btn';
      stopBtn.style.display = 'none';
      if (mSlots) { mSlots.textContent = '0 / 1'; mSlots.style.color = '#3b82c4'; }
    }

    const pts = [];
    for (let x = 0; x <= 280; x += 14) {
      const wave = activeStream
        ? 25 + Math.sin(t * 5.0 + x * 0.05) * 9 + Math.cos(t * 2.4 + x * 0.09) * 5
        : 43;
      pts.push(x + ',' + wave.toFixed(1));
    }
    sparkLine.setAttribute('points', pts.join(' '));

    for (const tr of TURNS) {
      const uEl = document.getElementById('u' + tr.index);
      const aEl = document.getElementById('a' + tr.index);
      if (t >= tr.submitAt) {
        uEl.style.display = 'block';
        document.getElementById('u' + tr.index + '-body').textContent = tr.userText;
      } else {
        uEl.style.display = 'none';
      }

      if (t >= tr.aiStart) {
        aEl.style.display = 'block';
        const statEl = document.getElementById('a' + tr.index + '-stat');
        const bodyEl = document.getElementById('a' + tr.index + '-body');

        if (tr.thinkText) {
          const thinkEl = document.getElementById('a' + tr.index + '-think');
          const thinkSum = document.getElementById('a' + tr.index + '-think-sum');
          const thinkBody = document.getElementById('a' + tr.index + '-think-body');
          thinkEl.style.display = 'block';
          if (t < tr.thinkEnd + 0.05) {
            thinkEl.setAttribute('open', '');
            thinkSum.textContent = 'Thinking…';
            const tp = clamp01((t - tr.thinkStart) / Math.max(0.01, tr.thinkEnd - tr.thinkStart));
            renderTextWithCaret(thinkBody, tr.thinkText, tp, true, t);
          } else {
            thinkEl.removeAttribute('open');
            thinkSum.textContent = 'Thinking (' + tr.thinkText.length + ' chars)';
            thinkBody.textContent = tr.thinkText;
          }
        }

        if (tr.replyText && t >= tr.replyStart) {
          bodyEl.style.display = 'block';
          const rp = clamp01((t - tr.replyStart) / Math.max(0.01, tr.replyEnd - tr.replyStart));
          renderTextWithCaret(bodyEl, tr.replyText, rp, rp < 1.0 && !tr.codeText, t);
        } else {
          bodyEl.style.display = 'none';
        }

        if (tr.codeText) {
          const codeWrap = document.getElementById('a' + tr.index + '-code-wrap');
          const codeEl = document.getElementById('a' + tr.index + '-code');
          if (t >= tr.codeStart) {
            codeWrap.style.display = 'block';
            const cp = clamp01((t - tr.codeStart) / Math.max(0.01, tr.codeEnd - tr.codeStart));
            renderTextWithCaret(codeEl, tr.codeText, cp, cp < 1.0, t);
          } else {
            codeWrap.style.display = 'none';
          }
        }

        if (tr.tailText || tr.ctaUrl) {
          const ctaWrap = document.getElementById('a' + tr.index + '-cta-wrap');
          if (t >= tr.tailStart) {
            ctaWrap.style.display = 'block';
            if (tr.tailText) {
              const tailEl = document.getElementById('a' + tr.index + '-tail');
              const tp = clamp01((t - tr.tailStart) / Math.max(0.01, tr.tailEnd - tr.tailStart));
              renderTextWithCaret(tailEl, tr.tailText, tp, tp < 1.0 && !tr.ctaUrl, t);
            }
            if (tr.ctaUrl) {
              const repoEl = document.getElementById('a' + tr.index + '-repo');
              const alpha = clamp01((t - tr.ctaStart) / Math.max(0.01, tr.ctaEnd - tr.ctaStart));
              repoEl.style.opacity = alpha.toFixed(3);
              if (t >= tr.aiEnd) {
                repoEl.style.borderColor = 'rgba(59, 130, 196, 0.65)';
                repoEl.style.boxShadow = 'none';
              } else {
                repoEl.style.borderColor = 'rgba(59, 130, 196, 0.42)';
                repoEl.style.boxShadow = 'none';
              }
            }
          } else {
            ctaWrap.style.display = 'none';
          }
        }

        if (tr.thinkText && t < tr.thinkEnd + 0.05) {
          statEl.textContent = 'THINKING…';
        } else if (t < tr.aiEnd) {
          statEl.textContent = 'STREAMING…';
        } else {
          statEl.textContent = tr.doneStatus;
        }
      } else {
        aEl.style.display = 'none';
      }
    }

    const msgs = document.getElementById('messages');
    msgs.scrollTop = Math.max(0, msgs.scrollHeight - msgs.clientHeight);

    const captionEl = document.getElementById('sceneCaption');
    if (captionEl) {
      let capText = '';
      if (TURNS.length > 0) {
        if (t < TURNS[0].typeStart) {
          capText = INTRO_CAPTION;
        } else {
          for (const tr of TURNS) {
            if (t >= tr.typeStart && t < tr.submitAt) {
              capText = tr.typingCaption;
              break;
            }
            if (t >= tr.submitAt && t < tr.aiEnd) {
              capText = tr.replyCaption;
              break;
            }
          }
          if (!capText) {
            const lastTurn = TURNS[TURNS.length - 1];
            if (t >= lastTurn.aiEnd) {
              capText = OUTRO_CAPTION;
            } else {
              for (let idx = TURNS.length - 1; idx >= 0; idx -= 1) {
                if (t >= TURNS[idx].aiEnd) {
                  capText = TURNS[idx].replyCaption;
                  break;
                }
              }
            }
          }
        }
      }
      if (capText) {
        captionEl.textContent = capText;
        captionEl.style.display = 'block';
      } else {
        captionEl.style.display = 'none';
      }
    }

    const appEl = document.getElementById('app');
    if (CAM.enabled && TURNS.length > 0) {
      let targetFx = WIDTH / 2;
      let targetFy = HEIGHT / 2;
      let targetS = 1.0;

      let activeTurn = null;
      for (const tr of TURNS) {
        if (t >= tr.typeStart && t < tr.aiEnd) {
          activeTurn = tr;
          break;
        }
      }

      const lastTurn = TURNS[TURNS.length - 1];
      let smoothRate = CAM.smoothness;
      if (activeTurn) {
        if (t < activeTurn.submitAt) {
          targetS = CAM.typingZoom;
          const p = clamp01((t - activeTurn.typeStart) / Math.max(0.01, activeTurn.typeEnd - activeTurn.typeStart));
          targetFx = 885 + 65 * p;
          targetFy = 972;
        } else if (t < activeTurn.aiStart) {
          targetS = CAM.replyZoom;
          const uEl = document.getElementById('u' + activeTurn.index);
          const topY = 68 + (uEl.offsetTop - msgs.scrollTop);
          targetFx = 917;
          targetFy = topY + uEl.offsetHeight * 0.5;
        } else {
          targetS = CAM.replyZoom;
          const aEl = document.getElementById('a' + activeTurn.index);
          const topY = 68 + (aEl.offsetTop - msgs.scrollTop);
          const bottomY = topY + aEl.offsetHeight;
          const visH = HEIGHT / targetS;
          targetFx = 917;
          targetFy = (aEl.offsetHeight <= visH * 0.72)
            ? (topY + bottomY) * 0.5
            : (bottomY - visH * 0.42);
        }
      } else if (t >= lastTurn.aiEnd) {
        const aLast = document.getElementById('a' + lastTurn.index);
        const topY = 68 + (aLast.offsetTop - msgs.scrollTop);
        const bottomY = topY + aLast.offsetHeight;
        const zoomS = CAM.replyZoom;
        const visH = HEIGHT / zoomS;
        const holdFx = 917;
        const holdFy = (aLast.offsetHeight <= visH * 0.72)
          ? (topY + bottomY) * 0.5
          : (bottomY - visH * 0.42);
        const pullEnd = TOTAL_SEC - CAM.outroSettleSec;
        const pullStart = pullEnd - CAM.outroPullbackSec;
        if (CAM.outroPullbackSec > 0 && t >= pullStart) {
          const pullP = easeInOutCubic((t - pullStart) / CAM.outroPullbackSec);
          targetFx = holdFx + (WIDTH / 2 - holdFx) * pullP;
          targetFy = holdFy + (HEIGHT / 2 - holdFy) * pullP;
          targetS = zoomS + (1.0 - zoomS) * pullP;
          smoothRate = CAM.smoothness * 2.2;
        } else {
          targetFx = holdFx;
          targetFy = holdFy;
          targetS = zoomS;
        }
      }

      if (!camState.initialized || frameIdx === 0) {
        camState.fx = targetFx;
        camState.fy = targetFy;
        camState.s = targetS;
        camState.initialized = true;
      } else {
        const k = 1 - Math.exp(-smoothRate / FPS);
        camState.fx += (targetFx - camState.fx) * k;
        camState.fy += (targetFy - camState.fy) * k;
        camState.s += (targetS - camState.s) * k;
      }

      const tx = clamp(WIDTH / 2 - camState.fx * camState.s, WIDTH - WIDTH * camState.s, 0);
      const ty = clamp(HEIGHT / 2 - camState.fy * camState.s, HEIGHT - HEIGHT * camState.s, 0);
      appEl.style.transform = 'translate3d(' + tx.toFixed(2) + 'px,' + ty.toFixed(2) + 'px,0) scale(' + camState.s.toFixed(5) + ')';
    } else {
      appEl.style.transform = 'none';
    }
  };
</script>
</body>
</html>`;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const cfgPath = path.resolve(args.config);
  const cfg = JSON.parse(fs.readFileSync(cfgPath, 'utf8'));

  const fps = Number(args.fps || cfg.fps || 30);
  const width = Number(cfg.width || 1920);
  const height = Number(cfg.height || 1080);
  const ver = String(cfg.version || '0.8.0').replace(/^v/, '');
  const outMp4 = path.resolve(args.out || cfg.output || `dist/announce/phollama-v${ver}-announce.mp4`);

  const scheduleInfo = buildSchedule(cfg);
  const chrome = resolveChromeBinary();
  const ffmpeg = resolveFfmpegBinary();

  const workRoot = fs.realpathSync(fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'phollama-announce-')));
  const chromeProfile = path.join(workRoot, 'chrome-profile');
  const htmlPath = path.join(workRoot, 'announce_webui.html');
  const tmpMp4 = path.join(workRoot, 'output.mp4');
  fs.mkdirSync(chromeProfile, { recursive: true, mode: 0o700 });
  fs.writeFileSync(htmlPath, buildHtml(cfg, scheduleInfo, fps, width, height, args.noCamera), 'utf8');

  const chromeChild = spawn(
    chrome,
    [
      '--headless=new',
      '--disable-gpu',
      '--no-sandbox',
      '--disable-dev-shm-usage',
      '--remote-debugging-port=0',
      `--window-size=${width},${height}`,
      '--hide-scrollbars',
      `--user-data-dir=${chromeProfile}`,
      'about:blank',
    ],
    { stdio: ['ignore', 'ignore', 'pipe'] },
  );
  chromeChild.stderr.setEncoding('utf8');

  let cdp;
  let ffmpegChild;

  try {
    const debugPort = await waitForDevToolsPort(chromeChild.stderr, CHROME_READY_TIMEOUT_MS);
    const targetsRes = await fetch(`http://127.0.0.1:${debugPort}/json/list`);
    const targets = await targetsRes.json();
    const pageTarget = targets.find((t) => t.type === 'page' && t.webSocketDebuggerUrl) || targets[0];
    if (!pageTarget || !pageTarget.webSocketDebuggerUrl) {
      throw new Error('Chrome DevTools exposed no page target');
    }

    cdp = await connectCdp(pageTarget.webSocketDebuggerUrl);
    await cdp.call('Page.enable');
    await cdp.call('Emulation.setDeviceMetricsOverride', {
      width,
      height,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await cdp.call('Page.navigate', { url: pathToFileURL(htmlPath).href });

    const deadline = Date.now() + 15_000;
    let totalFrames = 0;
    while (Date.now() < deadline) {
      const res = await cdp.call('Runtime.evaluate', {
        expression: 'typeof window.__renderFrame === "function" ? window.__totalFrames : 0',
        returnByValue: true,
      });
      if (typeof res?.result?.value === 'number' && res.result.value > 0) {
        totalFrames = res.result.value;
        break;
      }
      await new Promise((r) => setTimeout(r, 50));
    }
    if (!totalFrames) throw new Error('Compositor failed to initialize __renderFrame');

    await cdp.call('Runtime.evaluate', {
      expression: 'document.fonts.ready.then(() => document.fonts.size)',
      awaitPromise: true,
      returnByValue: true,
    });

    console.log(`[announce] Rendering ${totalFrames} frames (${(totalFrames / fps).toFixed(1)}s @ ${fps}fps)...`);

    ffmpegChild = spawn(
      ffmpeg,
      [
        '-y',
        '-f',
        'image2pipe',
        '-vcodec',
        'png',
        '-framerate',
        String(fps),
        '-i',
        '-',
        '-c:v',
        'libx264',
        '-pix_fmt',
        'yuv420p',
        '-colorspace',
        'bt709',
        '-color_primaries',
        'bt709',
        '-color_trc',
        'bt709',
        '-color_range',
        'tv',
        '-x264-params',
        'colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off',
        '-crf',
        '17',
        '-preset',
        'medium',
        '-movflags',
        '+faststart',
        tmpMp4,
      ],
      { stdio: ['pipe', 'ignore', 'pipe'] },
    );

    let ffmpegStderr = '';
    ffmpegChild.stderr.setEncoding('utf8').on('data', (c) => {
      ffmpegStderr += c;
    });
    const ffmpegExited = once(ffmpegChild, 'close');

    for (let frame = 0; frame < totalFrames; frame += 1) {
      await cdp.call('Runtime.evaluate', {
        expression: `window.__renderFrame(${frame})`,
        returnByValue: true,
      });
      const shot = await cdp.call('Page.captureScreenshot', { format: 'png' });
      const buf = Buffer.from(shot.data, 'base64');
      if (!ffmpegChild.stdin.write(buf)) {
        await once(ffmpegChild.stdin, 'drain');
      }
    }

    ffmpegChild.stdin.end();
    const [mp4Code] = await ffmpegExited;
    if (mp4Code !== 0) {
      throw new Error(`ffmpeg failed (${mp4Code}):\n${ffmpegStderr}`);
    }

    fs.mkdirSync(path.dirname(outMp4), { recursive: true });
    fs.copyFileSync(tmpMp4, `${outMp4}.tmp`);
    fs.renameSync(`${outMp4}.tmp`, outMp4);
    const sz = fs.statSync(outMp4).size;
    console.log(`[announce] Wrote ${outMp4} (${(sz / 1048576).toFixed(2)} MiB)`);

    const gifTarget = args.outGif || cfg.outputGif || '';
    if (gifTarget) {
      const outGif = path.resolve(gifTarget);
      const tmpGif = path.join(workRoot, 'output.gif');
      let gifSize = encodeGifPass(ffmpeg, tmpMp4, tmpGif, 1080, 608, 13, 128);
      if (gifSize > 6 * 1024 * 1024) {
        console.log(`[announce] GIF ${(gifSize / 1048576).toFixed(2)} MiB > 6 MiB, retrying at 960x540 @ 12fps...`);
        gifSize = encodeGifPass(ffmpeg, tmpMp4, tmpGif, 960, 540, 12, 96);
      }
      if (gifSize > 6.5 * 1024 * 1024) {
        console.log(`[announce] GIF ${(gifSize / 1048576).toFixed(2)} MiB > 6.5 MiB, retrying at 864x486 @ 11fps...`);
        gifSize = encodeGifPass(ffmpeg, tmpMp4, tmpGif, 864, 486, 11, 80);
      }
      fs.mkdirSync(path.dirname(outGif), { recursive: true });
      fs.copyFileSync(tmpGif, `${outGif}.tmp`);
      fs.renameSync(`${outGif}.tmp`, outGif);
      console.log(`[announce] Wrote ${outGif} (${(gifSize / 1048576).toFixed(2)} MiB)`);
    }
  } finally {
    if (cdp) cdp.close();
    if (ffmpegChild && ffmpegChild.exitCode === null && ffmpegChild.signalCode === null) {
      ffmpegChild.kill('SIGKILL');
    }
    if (chromeChild.exitCode === null && chromeChild.signalCode === null) {
      chromeChild.kill('SIGKILL');
    }
    fs.rmSync(workRoot, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
