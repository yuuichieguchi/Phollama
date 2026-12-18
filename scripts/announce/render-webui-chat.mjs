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
      `fps=${gifFps},scale=${w}:${h}:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=${maxColors}:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle`,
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
    const sendHoldSec = Number(t.sendHoldSec ?? 0.18);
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
    const sendPressAt = Math.max(typeStart, typeEnd - 0.15);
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
    --bg: #0b1120;
    --panel: #111827;
    --panel2: #1e293b;
    --border: #273449;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent2: #6366f1;
    --ok: #34d399;
    --warn: #fbbf24;
    --danger: #f87171;
    --code: #090f1d;
    --sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, sans-serif;
    --mono: ui-monospace, "SF Mono", SFMono-Regular, Menlo, Monaco, monospace;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  html, body {
    width: ${width}px;
    height: ${height}px;
    overflow: hidden;
    background: var(--bg);
    color: var(--text);
    font: 18px/1.55 var(--sans);
    -webkit-font-smoothing: antialiased;
  }

  #viewport {
    position: relative;
    width: ${width}px;
    height: ${height}px;
    overflow: hidden;
    background: var(--bg);
  }

  .app {
    display: grid;
    grid-template-rows: 68px 1fr;
    width: ${width}px;
    height: ${height}px;
    background: var(--bg);
    transform-origin: 0 0;
    will-change: transform;
  }

  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 22px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    gap: 14px;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
    font-weight: 700;
    font-size: 21px;
    letter-spacing: -0.01em;
  }

  .btn {
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 7px 14px;
    font: inherit;
    font-size: 15px;
    font-weight: 500;
    white-space: nowrap;
  }

  .btn.sm {
    font-size: 14px;
    padding: 5px 10px;
    border-radius: 8px;
  }

  .btn.primary {
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    color: #fff;
    border: none;
    font-weight: 600;
  }

  .btn.danger {
    border-color: var(--danger);
    color: var(--danger);
    background: rgba(248, 113, 113, 0.08);
    font-weight: 600;
  }

  .badge {
    font-size: 13px;
    font-weight: 600;
    padding: 3px 11px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.14);
    color: var(--accent);
    border: 1px solid rgba(56, 189, 248, 0.32);
  }

  .badge.online {
    background: rgba(52, 211, 153, 0.14);
    color: var(--ok);
    border-color: rgba(52, 211, 153, 0.36);
  }

  .badge.exp {
    background: rgba(251, 191, 36, 0.13);
    color: var(--warn);
    border-color: rgba(251, 191, 36, 0.35);
  }

  .controls {
    display: flex;
    align-items: center;
    gap: 9px;
  }

  .model-select {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 7px 14px;
    font-size: 15px;
    font-family: var(--mono);
    color: var(--text);
  }

  .shell {
    display: grid;
    grid-template-columns: 270px 1fr 356px;
    min-height: 0;
    overflow: hidden;
  }

  .sidebar {
    display: flex;
    flex-direction: column;
    background: var(--panel);
    border-right: 1px solid var(--border);
    padding: 16px 14px;
    gap: 12px;
    min-height: 0;
  }

  .search-box {
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 8px 12px;
    font-size: 14px;
    color: var(--muted);
  }

  .thread-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .thread-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 12px;
    border-radius: 9px;
    border: 1px solid transparent;
    font-size: 14.5px;
    color: var(--muted);
  }

  .thread-item.active {
    background: var(--panel2);
    border-color: var(--accent);
    color: var(--text);
    font-weight: 600;
  }

  .thread-title {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .chat-pane {
    display: flex;
    flex-direction: column;
    min-height: 0;
    background:
      radial-gradient(circle at 50% 0%, rgba(56, 189, 248, 0.05), transparent 55%),
      var(--bg);
  }

  .messages {
    position: relative;
    flex: 1;
    overflow-y: hidden;
    padding: 24px 36px;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }

  .msg {
    width: 100%;
    max-width: 1060px;
    padding: 16px 20px;
    border-radius: 14px;
    border: 1px solid var(--border);
    background: var(--panel);
    box-shadow: 0 10px 26px rgba(2, 6, 23, 0.35);
  }

  .msg.user {
    align-self: flex-end;
    background: rgba(56, 189, 248, 0.11);
    border-color: rgba(56, 189, 248, 0.36);
    max-width: 820px;
  }

  .msg-role {
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
  }

  .msg.user .msg-role { color: var(--accent); }

  .msg-meta {
    display: flex;
    align-items: center;
    gap: 8px;
    font-family: var(--mono);
    font-size: 12.5px;
    color: var(--muted);
    font-weight: 500;
  }

  .msg-actions { display: flex; gap: 6px; }

  .msg-btn {
    background: var(--panel2);
    border: 1px solid var(--border);
    color: var(--muted);
    font-size: 12px;
    padding: 3px 9px;
    border-radius: 6px;
  }

  .msg-body {
    font-size: 19px;
    line-height: 1.56;
    color: var(--text);
    white-space: pre-wrap;
    word-break: break-word;
  }

  details.think {
    margin: 4px 0 12px;
    padding: 10px 14px;
    border-radius: 10px;
    background: var(--panel2);
    border: 1px solid var(--border);
  }

  details.think summary {
    list-style: none;
    color: var(--muted);
    font-size: 14px;
    font-weight: 600;
    display: flex;
    align-items: center;
    gap: 8px;
  }

  details.think summary::before { content: '▸'; display: inline-block; }
  details.think[open] summary::before { content: '▾'; }

  details.think pre {
    margin-top: 8px;
    white-space: pre-wrap;
    font-family: var(--mono);
    font-size: 14.5px;
    line-height: 1.48;
    color: #94a3b8;
  }

  .code-wrap {
    margin: 12px 0;
    border: 1px solid var(--border);
    border-radius: 11px;
    overflow: hidden;
    background: var(--code);
  }

  .code-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 14px;
    background: var(--panel2);
    border-bottom: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 13px;
    color: var(--muted);
  }

  .code-wrap pre {
    margin: 0;
    padding: 14px 16px;
    font: 16.5px/1.52 var(--mono);
    color: #7dd3fc;
    white-space: pre-wrap;
  }

  .repo-callout {
    margin-top: 10px;
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 9px 16px;
    border-radius: 10px;
    background: rgba(56, 189, 248, 0.13);
    border: 1px solid rgba(56, 189, 248, 0.42);
    font-family: var(--mono);
    font-size: 17.5px;
    font-weight: 700;
    color: #7dd3fc;
  }

  .caret {
    display: inline-block;
    width: 9px;
    height: 20px;
    vertical-align: -3px;
    margin-left: 2px;
    background: var(--accent);
    border-radius: 1px;
  }

  .composer {
    padding: 14px 36px 20px;
    border-top: 1px solid var(--border);
    background: var(--panel);
  }

  .composer-box {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 14px;
    border-radius: 15px;
    border: 1px solid var(--border);
    background: var(--panel2);
    max-width: 1180px;
    margin: 0 auto;
  }

  .composer-box.typing {
    border-color: var(--accent);
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.18);
  }

  .icon-btn {
    width: 38px;
    height: 38px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border-radius: 9px;
    font-size: 22px;
    color: var(--muted);
  }

  .composer-input {
    flex: 1;
    font-size: 17.5px;
    line-height: 26px;
    min-height: 28px;
    color: var(--text);
    white-space: pre-wrap;
  }

  .composer-placeholder { color: var(--muted); }

  .send-btn {
    height: 40px;
    padding: 0 20px;
    border-radius: 10px;
    font-size: 15.5px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }

  .send-btn.pressed {
    transform: scale(0.96);
    filter: brightness(1.15);
  }

  .hud {
    border-left: 1px solid var(--border);
    background: var(--panel);
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    min-height: 0;
  }

  .card {
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
  }

  .card h3 {
    margin: 0 0 10px;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }

  .metrics {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }

  .metric {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 9px 11px;
  }

  .metric .k { font-size: 12.5px; color: var(--muted); }
  .metric .v { font-size: 17.5px; font-weight: 700; margin-top: 3px; }
  .v.warn { color: var(--warn); }
  .v.ok { color: var(--ok); }
  .v.accent { color: var(--accent); }

  svg.spark {
    width: 100%;
    height: 54px;
    display: block;
    margin-top: 10px;
    background: var(--panel);
    border-radius: 9px;
    border: 1px solid var(--border);
  }

  .kv-list { display: grid; gap: 8px; font-size: 14.5px; }

  .kv-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 11px;
  }

  .kv-k { color: var(--muted); }
  .kv-v { font-family: var(--mono); font-weight: 600; color: var(--text); font-size: 13.5px; }

  .repo-box {
    background: var(--panel);
    border: 1px solid rgba(56, 189, 248, 0.3);
    border-radius: 9px;
    padding: 10px 10px;
    font-family: var(--mono);
    font-size: 11.5px;
    letter-spacing: -0.02em;
    color: var(--accent);
    white-space: nowrap;
  }

  .plat-note { margin-top: 8px; font-size: 13px; color: var(--muted); }
</style>
</head>
<body>
<div id="viewport">
<div class="app" id="app">
  <header>
    <div class="brand">
      <div class="btn sm">☰</div>
      <svg width="28" height="28" viewBox="0 0 64 64" aria-hidden="true">
        <defs>
          <linearGradient id="pg" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#38bdf8"/>
            <stop offset="100%" stop-color="#6366f1"/>
          </linearGradient>
        </defs>
        <rect width="64" height="64" rx="14" fill="#0f172a"/>
        <path d="M18 46V18h15c8 0 13 4.2 13 10.8S41 39.5 33 39.5h-7.5V46H18zm7.5-13h7c3.9 0 6-1.8 6-4.2s-2.1-4.3-6-4.3h-7V33z" fill="url(#pg)"/>
        <circle cx="46" cy="46" r="5" fill="#34d399"/>
      </svg>
      <span>Phollama</span>
      <span class="badge">${escapeHtml(header.badgeVersion || 'v0.8.0')}</span>
      <span class="badge online">${escapeHtml(header.statusLabel || 'Online')}</span>
      ${header.extraBadge ? `<span class="badge exp">${escapeHtml(header.extraBadge)}</span>` : ''}
    </div>
    <div class="controls">
      <div class="model-select">${escapeHtml(header.modelName || 'Phollama')} ▾</div>
      <div class="btn">Arena</div>
      <div class="btn">Models</div>
      <div class="btn">Connect Agents</div>
      <div class="btn">Theme</div>
    </div>
  </header>

  <div class="shell">
    <aside class="sidebar">
      <div class="btn primary" style="text-align:center">+ New Chat</div>
      <div class="search-box">Search chats…</div>
      <div class="thread-list">
        <div class="thread-item active">
          <span class="thread-title">${escapeHtml(sidebar.activeThread || 'Phollama Release')}</span>
        </div>
        ${pastThreadsHtml}
      </div>
    </aside>

    <section class="chat-pane">
      <div class="messages" id="messages">
        ${turnsHtml}
      </div>
      <div class="composer">
        <div class="composer-box" id="composerBox">
          <div class="icon-btn">+</div>
          <div class="composer-input" id="composerInput">
            <span class="composer-placeholder">Message Phollama… (Enter to send, Shift+Enter for newline)</span>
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
          <polyline id="sparkLine" fill="none" stroke="#38bdf8" stroke-width="2.2" points="0,44 280,44"/>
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
</div>

<script>
  const TOTAL_FRAMES = ${totalFrames};
  const FPS = ${fps};
  const TOTAL_SEC = TOTAL_FRAMES / FPS;
  const WIDTH = ${width};
  const HEIGHT = ${height};
  const CAM = ${JSON.stringify(cameraCfg)};
  const TURNS = ${scheduleJson};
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
      if (mSlots) { mSlots.textContent = '1 / 1'; mSlots.style.color = '#34d399'; }
    } else {
      sendBtn.style.display = 'inline-flex';
      sendBtn.className = sendPressed ? 'btn primary send-btn pressed' : 'btn primary send-btn';
      stopBtn.style.display = 'none';
      if (mSlots) { mSlots.textContent = '0 / 1'; mSlots.style.color = '#38bdf8'; }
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
                const s = 0.5 + 0.5 * Math.sin((t - tr.aiEnd) * 3.5);
                repoEl.style.borderColor = 'rgba(56, 189, 248, ' + (0.42 + 0.28 * s).toFixed(3) + ')';
                repoEl.style.boxShadow = '0 0 24px rgba(56, 189, 248, ' + (0.22 * s).toFixed(3) + ')';
              } else {
                repoEl.style.borderColor = 'rgba(56, 189, 248, 0.42)';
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
          targetFy = 975;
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
