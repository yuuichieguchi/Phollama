#!/usr/bin/env node
/**
 * Render a 1.0x real-time Phollama TUI + chat demo recording into 1080p MP4 and README GIF
 * via headless Google Chrome (CDP) + ffmpeg. Zero npm dependencies.
 */

import { execFile, spawn } from 'node:child_process';
import { once } from 'node:events';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

const VIDEO_WIDTH = 1920;
const VIDEO_HEIGHT = 1080;
const VIDEO_FPS = 20;
const SUPERSAMPLE = 2;
const SUMMARY_CARD_SEC = 3.4;
const XFADE_SEC = 0.35;
const CHROME_READY_TIMEOUT_MS = 20_000;
const FFMPEG_TIMEOUT_MS = 240_000;

const DEFAULT_CHROME_CANDIDATES = [
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/Applications/Chromium.app/Contents/MacOS/Chromium',
];

function parseArgs(argv) {
  const scriptDir = path.dirname(fileURLToPath(import.meta.url));
  const defaultConfig = path.join(scriptDir, 'config.json');
  const args = {
    recording: 'dist/demo/recording.json',
    config: fs.existsSync(defaultConfig) ? defaultConfig : '',
    version: '',
    noSummary: false,
    mp4: '',
    gif: '',
    updateReadmeGif: '',
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--recording' && i + 1 < argv.length) {
      args.recording = argv[++i];
    } else if (a === '--config' && i + 1 < argv.length) {
      args.config = argv[++i];
    } else if (a === '--version' && i + 1 < argv.length) {
      args.version = argv[++i];
    } else if (a === '--no-summary') {
      args.noSummary = true;
    } else if (a === '--mp4' && i + 1 < argv.length) {
      args.mp4 = argv[++i];
    } else if (a === '--gif' && i + 1 < argv.length) {
      args.gif = argv[++i];
    } else if (a === '--update-readme-gif' && i + 1 < argv.length) {
      args.updateReadmeGif = argv[++i];
    } else if (a === '--help' || a === '-h') {
      console.log(
        'Usage: node render.mjs --recording <json> [--config <config.json>] [--version <ver>] [--no-summary] [--mp4 <out.mp4>] [--gif <out.gif>] [--update-readme-gif <assets/phollama-demo.gif>]',
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }
  return args;
}

function readRepoVersion() {
  const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
  const verFile = path.join(repoRoot, 'VERSION');
  if (fs.existsSync(verFile)) {
    const val = fs.readFileSync(verFile, 'utf8').trim().replace(/^v/, '');
    if (val) return val;
  }
  return '0.6.0';
}

function deriveShortModel(modelPath) {
  if (!modelPath) return 'qwen4/35b-a3b';
  const parts = String(modelPath).split('/').filter(Boolean);
  if (parts.length >= 2) return `${parts[parts.length - 2]}/${parts[parts.length - 1]}`;
  return parts[0] || String(modelPath);
}

function applyTemplate(template, vars) {
  return String(template || '')
    .replaceAll('{version}', vars.version)
    .replaceAll('{modelLabel}', vars.modelLabel)
    .replaceAll('{flags}', vars.flags)
    .replaceAll('{recorded_tps}', vars.recorded_tps)
    .replaceAll('{recorded_mem}', vars.recorded_mem);
}

function resolveChromeBinary() {
  const override = process.env.CHROME_PATH;
  if (override && fs.existsSync(override)) return override;
  for (const c of DEFAULT_CHROME_CANDIDATES) {
    if (fs.existsSync(c)) return c;
  }
  for (const name of ['google-chrome', 'chromium', 'chromium-browser']) {
    for (const dir of (process.env.PATH || '').split(path.delimiter)) {
      if (!dir) continue;
      const full = path.join(dir, name);
      if (fs.existsSync(full)) return full;
    }
  }
  throw new Error('Google Chrome / Chromium not found.');
}

function resolveFfmpegBinary() {
  const override = process.env.FFMPEG_PATH;
  if (override && fs.existsSync(override)) return override;
  for (const dir of (process.env.PATH || '').split(path.delimiter)) {
    if (!dir) continue;
    const full = path.join(dir, 'ffmpeg');
    if (fs.existsSync(full)) return full;
  }
  throw new Error('ffmpeg not found on PATH.');
}

function fontFaceCss() {
  const homeFonts = path.join(os.homedir(), 'Library', 'Fonts');
  const faces = [
    { file: path.join(homeFonts, 'JetBrainsMonoNerdFont-Regular.ttf'), weight: 400 },
    { file: path.join(homeFonts, 'JetBrainsMonoNerdFont-Medium.ttf'), weight: 500 },
    { file: path.join(homeFonts, 'JetBrainsMonoNerdFont-Bold.ttf'), weight: 700 },
  ];
  return faces
    .filter((entry) => fs.existsSync(entry.file))
    .map(
      (entry) => `@font-face {
  font-family: "JetBrainsMono Nerd Font";
  src: url("${pathToFileURL(entry.file).href}") format("truetype");
  font-weight: ${entry.weight};
  font-style: normal;
}`,
    )
    .join('\n');
}

function escapeHtml(text) {
  return String(text)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function buildCompositorHtml(recording, opts = {}) {
  const cfg = opts.cfg || {};
  const meta = recording.meta || {};
  const metrics = recording.metrics || {};
  const ver = String(opts.version || meta.version || readRepoVersion()).replace(/^v/, '');
  const shortModel = String(meta.short_model || deriveShortModel(meta.model));
  const modelLabel = String(meta.model_label || cfg.modelLabel || 'Qwen4-35B-A3B');

  let serveFlags = '';
  if (Array.isArray(meta.serve_args) && meta.serve_args.length) {
    serveFlags = meta.serve_args.filter((x) => x !== '--tui').join(' ');
  } else if (typeof meta.flags === 'string' && meta.flags.trim()) {
    serveFlags = meta.flags.replace(/(?:^|\s)--tui(?=\s|$)/g, ' ').replace(/\s+/g, ' ').trim();
  } else if (Array.isArray(cfg.serveArgs)) {
    serveFlags = cfg.serveArgs.filter((x) => x !== '--tui').join(' ');
  } else {
    serveFlags = '--fast --moe-quant q2_k';
  }
  const serveFlagsWithTui = serveFlags ? `${serveFlags} --tui` : '--tui';

  let recordedValues = [];
  if (Array.isArray(recording.turns) && recording.turns.length) {
    recordedValues = recording.turns.map((t) => Number(t.decode_tps || 0)).filter((v) => v > 0);
  } else {
    recordedValues = [Number(metrics.turn1_decode_tps || 0), Number(metrics.turn2_decode_tps || 0)].filter((v) => v > 0);
  }
  const minTps = recordedValues.length ? Math.min(...recordedValues) : 33.6;
  const maxTps = recordedValues.length ? Math.max(...recordedValues) : 37.1;
  const realChatSpeed =
    recordedValues.length >= 2 && Math.abs(maxTps - minTps) >= 0.05
      ? `${minTps.toFixed(1)}–${maxTps.toFixed(1)} tok/s`
      : `${maxTps.toFixed(2)} tok/s`;
  const memLabel = `${Number(metrics.process_mem_gib || 13.05).toFixed(2)} GiB · Swap ${metrics.swap_delta ?? 0}`;

  const tplVars = {
    version: ver,
    modelLabel,
    flags: serveFlags,
    recorded_tps: realChatSpeed,
    recorded_mem: memLabel,
  };

  const sumCfg = cfg.summary || {};
  const summaryTitle = applyTemplate(
    sumCfg.title || 'Phollama v{version} · {modelLabel} Real-Time Speedup',
    tplVars,
  );
  const summarySubtitle = applyTemplate(
    sumCfg.subtitle || 'Apple M1 Pro (32 GiB Unified Memory) · External USB SSD · Zero Disk Duplication',
    tplVars,
  );
  const summaryBadge = applyTemplate(sumCfg.badge || 'UP TO 50.9 tok/s', tplVars);
  const summaryInstall = applyTemplate(
    sumCfg.installCommand || 'curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh',
    tplVars,
  );

  const defaultRows = [
    { label: 'Baseline (--cpu-moe 4 GiB cache)', speed: '2.60–2.85 tok/s', detail: '~169 MB/s SSD', highlight: false },
    { label: 'v0.5.0 (--moe-quant q2_k)', speed: '16.03 tok/s', detail: '0 MB/s SSD', highlight: false },
    { label: 'v{version} ({flags}, serve --tui + chat)', speed: '{recorded_tps}', detail: '{recorded_mem}', highlight: true },
    { label: 'v{version} ({flags}, bench + MTP)', speed: '50.87 tok/s', detail: '73.1% MTP', highlight: true },
  ];
  const rawRows = Array.isArray(sumCfg.rows) && sumCfg.rows.length ? sumCfg.rows : defaultRows;
  const summaryRows = rawRows.map((r) => ({
    label: applyTemplate(r.label, tplVars),
    speed: applyTemplate(r.speed, tplVars),
    detail: applyTemplate(r.detail, tplVars),
    highlight: Boolean(r.highlight),
  }));

  const payload = {
    meta: { ...meta, version: ver, duration_ms: meta.duration_ms || 15000 },
    turns: Array.isArray(recording.turns) ? recording.turns : [],
    events: recording.events || {},
    metrics,
    cols: recording.cols || 80,
    rows: recording.rows || 34,
    snapshots: recording.snapshots || [],
    fps: VIDEO_FPS,
    supersample: SUPERSAMPLE,
    summarySec: opts.noSummary ? 0 : SUMMARY_CARD_SEC,
    summaryBadge,
    xfadeSec: XFADE_SEC,
  };
  const payloadJson = JSON.stringify(payload).replaceAll('<', '\\u003c');

  const summaryRowsHtml = summaryRows
    .map(
      (r) => `<div class="sum-row sum-item${r.highlight ? ' highlight' : ''}">
        <span>${escapeHtml(r.label)}</span>
        <span class="sum-num">${escapeHtml(r.speed)}</span>
        <span class="sum-detail">${escapeHtml(r.detail)}</span>
      </div>`,
    )
    .join('\n');

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  ${fontFaceCss()}
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: ${VIDEO_WIDTH}px;
    height: ${VIDEO_HEIGHT}px;
    overflow: hidden;
    background: #06090f;
    color: #e6edf3;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Hiragino Sans", sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .stage {
    position: relative;
    width: ${VIDEO_WIDTH}px;
    height: ${VIDEO_HEIGHT}px;
    background: #06090f;
    transform-origin: 0 0;
  }
  .app-window {
    position: absolute;
    left: 76px;
    top: 46px;
    width: 1768px;
    height: 988px;
    border-radius: 16px;
    background: #1f1e2d;
    border: 1px solid #2e2d42;
    box-shadow: 0 0 0 1px #141320;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  .titlebar {
    position: relative;
    height: 50px;
    flex-shrink: 0;
    border-bottom: 1px solid #2c2b3f;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 22px;
    background: #181724;
  }
  .traffic-group {
    display: flex;
    align-items: center;
    gap: 8px;
    z-index: 1;
  }
  .traffic { width: 14px; height: 14px; border-radius: 50%; }
  .traffic.red { background: #e06c75; }
  .traffic.yellow { background: #e5c07b; }
  .traffic.green { background: #98c379; }
  .titlebar-center {
    position: absolute;
    left: 50%;
    transform: translateX(-50%);
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 16px;
    font-weight: 500;
    color: #b3becd;
    letter-spacing: -0.01em;
    white-space: nowrap;
  }
  .titlebar-right {
    display: flex;
    align-items: center;
    gap: 10px;
    z-index: 1;
  }
  .pill {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 14px;
    font-weight: 600;
    color: #7cc4fa;
    background: #232236;
    border: 1px solid #353450;
    border-radius: 8px;
    padding: 5px 12px;
    white-space: nowrap;
  }
  .pill-tps {
    color: #b3becd;
  }
  .pill-tps.active {
    color: #7ee787;
    background: #173324;
    border-color: #3b7d54;
  }
  .window-content {
    position: relative;
    width: 1768px;
    height: 938px;
    background: #1f1e2d;
    overflow: hidden;
  }
  .pane-headers {
    position: absolute;
    left: 0;
    top: 0;
    width: 1768px;
    height: 30px;
    display: flex;
    background: #1b1a29;
    border-bottom: 1px solid #2e2d42;
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 13px;
    color: #8f9bb3;
  }
  .pane-hdr-left {
    width: 883px;
    padding: 0 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .pane-hdr-div {
    width: 1px;
    height: 30px;
    background: #2e2d42;
  }
  .pane-hdr-right {
    width: 884px;
    padding: 0 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .pane-tag {
    color: #7cc4fa;
    font-weight: 600;
  }
  .term-pane {
    position: absolute;
    top: 30px;
    height: 908px;
    display: block;
  }
  #canvas-left {
    left: 0;
    width: 883px;
  }
  .pane-divider {
    position: absolute;
    left: 883px;
    top: 30px;
    width: 1px;
    height: 908px;
    background: #2e2d42;
  }
  #canvas-right {
    left: 884px;
    width: 884px;
  }
  .summary-layer {
    position: absolute;
    inset: 0;
    background: #1f1e2d;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    opacity: 0;
    pointer-events: none;
  }
  .sum-title {
    font-size: 44px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #e6edf3;
    margin-bottom: 10px;
    text-align: center;
  }
  .sum-sub {
    font-size: 21px;
    color: #b3becd;
    margin-bottom: 34px;
    text-align: center;
  }
  .sum-row {
    display: grid;
    grid-template-columns: 740px 300px 380px;
    align-items: center;
    width: 1460px;
    height: 70px;
    margin-bottom: 12px;
    padding: 0 28px;
    border-radius: 12px;
    background: #262538;
    border: 2px solid #383752;
    font-size: 24px;
    color: #e6edf3;
  }
  .sum-row.head {
    height: 44px;
    background: transparent;
    border-color: transparent;
    font-size: 17px;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #7a869a;
    margin-bottom: 6px;
  }
  .sum-row.highlight {
    background: #173324;
    border-color: #7ee787;
  }
  .sum-num {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-weight: 700;
    font-size: 28px;
  }
  .sum-row.highlight .sum-num {
    color: #7ee787;
  }
  .sum-detail {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 20px;
    color: #b3becd;
  }
  .sum-install {
    margin-top: 26px;
    padding: 16px 28px;
    border-radius: 12px;
    background: #181724;
    border: 1px solid #383752;
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 20px;
    color: #7cc4fa;
  }
</style>
</head>
<body>
  <div class="stage" id="stage">
    <div class="app-window">
      <div class="titlebar">
        <div class="traffic-group">
          <div class="traffic red"></div>
          <div class="traffic yellow"></div>
          <div class="traffic green"></div>
        </div>
        <div class="titlebar-center">Phollama v${escapeHtml(ver)} · ${escapeHtml(modelLabel)}${serveFlags ? ' (' + escapeHtml(serveFlags) + ')' : ''}</div>
        <div class="titlebar-right">
          <div class="pill" id="pill-time">1.0x REAL-TIME · 00:00.0</div>
          <div class="pill pill-tps" id="pill-tps">IDLE</div>
        </div>
      </div>
      <div class="window-content">
        <div class="pane-headers" id="pane-headers">
          <div class="pane-hdr-left">
            <span>./build/Phollama serve .../${escapeHtml(shortModel)} ${escapeHtml(serveFlagsWithTui)}</span>
            <span class="pane-tag">TUI</span>
          </div>
          <div class="pane-hdr-div"></div>
          <div class="pane-hdr-right">
            <span>./build/Phollama chat</span>
            <span class="pane-tag">CHAT</span>
          </div>
        </div>
        <canvas class="term-pane" id="canvas-left" width="${883 * SUPERSAMPLE}" height="${908 * SUPERSAMPLE}"></canvas>
        <div class="pane-divider" id="pane-divider"></div>
        <canvas class="term-pane" id="canvas-right" width="${884 * SUPERSAMPLE}" height="${908 * SUPERSAMPLE}"></canvas>
        <div class="summary-layer" id="summary-layer">
          <div class="sum-title sum-item">${escapeHtml(summaryTitle)}</div>
          <div class="sum-sub sum-item">${escapeHtml(summarySubtitle)}</div>
          <div class="sum-row head sum-item">
            <span>Configuration</span>
            <span>Decode Speed</span>
            <span>Footprint / I/O</span>
          </div>
          ${summaryRowsHtml}
          <div class="sum-install sum-item">${escapeHtml(summaryInstall)}</div>
        </div>
      </div>
    </div>
  </div>
<script>
const DATA = ${payloadJson};
const stage = document.getElementById('stage');
const canvasLeft = document.getElementById('canvas-left');
const canvasRight = document.getElementById('canvas-right');
const summaryLayer = document.getElementById('summary-layer');
const summaryItems = Array.from(document.querySelectorAll('.sum-item'));
const pillTime = document.getElementById('pill-time');
const pillTps = document.getElementById('pill-tps');

const TERMINAL_BG = '#1f1e2d';
const TERMINAL_FG = '#e6edf3';
const MONO_FONT_FAMILY = '"JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace';
const PANE_H = 908;
const LEFT_W = 883;
const RIGHT_W = 884;

const clamp01 = (v) => Math.max(0, Math.min(1, v));
const easeInOutCubic = (t) => {
  const x = clamp01(t);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
};
const easeOutCubic = (t) => 1 - Math.pow(1 - clamp01(t), 3);

const charCells = (ch) => {
  const cp = ch.codePointAt(0) || 0;
  if (cp >= 0x2500 && cp <= 0x259f) return 1;
  if (
    (cp >= 0x3000 && cp <= 0x30ff) ||
    (cp >= 0x3400 && cp <= 0x9fff) ||
    (cp >= 0xac00 && cp <= 0xd7af) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0xff01 && cp <= 0xff60) ||
    (cp >= 0xffe0 && cp <= 0xffe6) ||
    (cp >= 0x1f300 && cp <= 0x1faff) ||
    (cp >= 0x2600 && cp <= 0x27bf)
  ) {
    return 2;
  }
  return 1;
};

const SHADE_ALPHA = { '░': 0.22, '▒': 0.45, '▓': 0.72 };
const SPARK_HEIGHTS = {
  '▁': 1 / 8, '▂': 2 / 8, '▃': 3 / 8, '▄': 4 / 8,
  '▅': 5 / 8, '▆': 6 / 8, '▇': 7 / 8, '█': 8 / 8,
};

const drawBlockOrShade = (ctx, ch, x0, y0, x1, y1, color, dimAlpha) => {
  const w = x1 - x0;
  const h = y1 - y0;
  const xm = Math.round((x0 + x1) / 2);
  const ym = Math.round((y0 + y1) / 2);
  ctx.fillStyle = color;
  const spark = SPARK_HEIGHTS[ch];
  if (spark !== undefined) {
    const bh = Math.max(2, Math.round(h * spark));
    ctx.globalAlpha = dimAlpha;
    ctx.fillRect(x0, y1 - bh, w, bh);
    return true;
  }
  if (ch === '▀') {
    ctx.globalAlpha = dimAlpha;
    ctx.fillRect(x0, y0, w, ym - y0);
    return true;
  }
  if (ch === '▌') {
    ctx.globalAlpha = dimAlpha;
    ctx.fillRect(x0, y0, xm - x0, h);
    return true;
  }
  if (ch === '▐') {
    ctx.globalAlpha = dimAlpha;
    ctx.fillRect(xm, y0, x1 - xm, h);
    return true;
  }
  const shade = SHADE_ALPHA[ch];
  if (shade !== undefined) {
    ctx.globalAlpha = shade * dimAlpha;
    ctx.fillRect(x0, y0, w, h);
    return true;
  }
  return false;
};

const BOX_CHARS = new Set(['─', '│', '┌', '┐', '└', '┘', '╭', '╮', '╰', '╯', '┬', '┴', '├', '┤', '┼', '═', '║']);

const drawBoxDrawing = (ctx, ch, x0, y0, x1, y1, color, dimAlpha) => {
  if (!BOX_CHARS.has(ch)) return false;
  const xm = (x0 + x1) * 0.5;
  const ym = (y0 + y1) * 0.5;
  const r = Math.min(x1 - x0, y1 - y0) * 0.36;
  ctx.save();
  ctx.globalAlpha = dimAlpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.4;
  ctx.lineCap = 'butt';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  if (ch === '─' || ch === '═') {
    ctx.moveTo(x0, ym); ctx.lineTo(x1, ym);
  } else if (ch === '│' || ch === '║') {
    ctx.moveTo(xm, y0); ctx.lineTo(xm, y1);
  } else if (ch === '┌') {
    ctx.moveTo(xm, y1); ctx.lineTo(xm, ym); ctx.lineTo(x1, ym);
  } else if (ch === '┐') {
    ctx.moveTo(x0, ym); ctx.lineTo(xm, ym); ctx.lineTo(xm, y1);
  } else if (ch === '└') {
    ctx.moveTo(xm, y0); ctx.lineTo(xm, ym); ctx.lineTo(x1, ym);
  } else if (ch === '┘') {
    ctx.moveTo(x0, ym); ctx.lineTo(xm, ym); ctx.lineTo(xm, y0);
  } else if (ch === '╭') {
    ctx.moveTo(xm, y1); ctx.arcTo(xm, ym, x1, ym, r); ctx.lineTo(x1, ym);
  } else if (ch === '╮') {
    ctx.moveTo(x0, ym); ctx.arcTo(xm, ym, xm, y1, r); ctx.lineTo(xm, y1);
  } else if (ch === '╰') {
    ctx.moveTo(xm, y0); ctx.arcTo(xm, ym, x1, ym, r); ctx.lineTo(x1, ym);
  } else if (ch === '╯') {
    ctx.moveTo(x0, ym); ctx.arcTo(xm, ym, xm, y0, r); ctx.lineTo(xm, y0);
  } else if (ch === '┬') {
    ctx.moveTo(x0, ym); ctx.lineTo(x1, ym); ctx.moveTo(xm, ym); ctx.lineTo(xm, y1);
  } else if (ch === '┴') {
    ctx.moveTo(x0, ym); ctx.lineTo(x1, ym); ctx.moveTo(xm, y0); ctx.lineTo(xm, ym);
  } else if (ch === '├') {
    ctx.moveTo(xm, y0); ctx.lineTo(xm, y1); ctx.moveTo(xm, ym); ctx.lineTo(x1, ym);
  } else if (ch === '┤') {
    ctx.moveTo(xm, y0); ctx.lineTo(xm, y1); ctx.moveTo(x0, ym); ctx.lineTo(xm, ym);
  } else if (ch === '┼') {
    ctx.moveTo(x0, ym); ctx.lineTo(x1, ym); ctx.moveTo(xm, y0); ctx.lineTo(xm, y1);
  }
  ctx.stroke();
  ctx.restore();
  return true;
};

const renderPane = (canvas, paneW, snap, timeSec, drawCursor) => {
  const ctx = canvas.getContext('2d');
  if (!ctx || !snap) return;

  const cellW = paneW / DATA.cols;
  const cellH = PANE_H / DATA.rows;

  ctx.setTransform(DATA.supersample, 0, 0, DATA.supersample, 0, 0);
  ctx.globalAlpha = 1;
  ctx.fillStyle = TERMINAL_BG;
  ctx.fillRect(0, 0, paneW, PANE_H);

  const lines = snap.lines || [];
  for (let row = 0; row < DATA.rows; row += 1) {
    const spans = lines[row] || [];
    const y0 = Math.round(row * cellH);
    const y1 = Math.round((row + 1) * cellH);
    const rowH = y1 - y0;
    let col = 0;

    for (let i = 0; i < spans.length; i += 1) {
      const sp = spans[i];
      const chars = Array.from(sp.text);
      let spanCols = 0;
      for (let k = 0; k < chars.length; k += 1) spanCols += charCells(chars[k]);

      let fg = sp.fg || TERMINAL_FG;
      let bg = sp.bg || '';
      if (sp.inverse) {
        const nextBg = fg;
        fg = bg || TERMINAL_BG;
        bg = nextBg;
      }

      const spanX0 = Math.round(col * cellW);
      const spanX1 = Math.round((col + spanCols) * cellW);

      if (bg) {
        ctx.globalAlpha = 1;
        ctx.fillStyle = bg;
        ctx.fillRect(spanX0, y0, spanX1 - spanX0, rowH);
      }

      const dimAlpha = sp.dim ? 0.65 : 1;
      const fontWeight = sp.bold ? '700 ' : '400 ';
      const fontStyle = sp.italic ? 'italic ' : '';
      const fontSpec = fontStyle + fontWeight + '16.5px ' + MONO_FONT_FAMILY;

      let cellCol = col;
      for (let k = 0; k < chars.length; k += 1) {
        const ch = chars[k];
        const w = charCells(ch);
        const cx0 = Math.round(cellCol * cellW);
        const cx1 = Math.round((cellCol + w) * cellW);

        if (
          !drawBlockOrShade(ctx, ch, cx0, y0, cx1, y1, fg, dimAlpha) &&
          !drawBoxDrawing(ctx, ch, cx0, y0, cx1, y1, fg, dimAlpha) &&
          ch !== ' '
        ) {
          ctx.globalAlpha = dimAlpha;
          ctx.fillStyle = fg;
          ctx.font = fontSpec;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(ch, (cx0 + cx1) * 0.5, y0 + rowH * 0.52);
        }

        cellCol += w;
      }

      if (sp.underline && spanCols > 0) {
        ctx.globalAlpha = dimAlpha;
        ctx.fillStyle = fg;
        ctx.fillRect(spanX0, y1 - 3, spanX1 - spanX0, 1.5);
      }

      col += spanCols;
    }
  }

  const cursor = snap.cursor;
  if (drawCursor && cursor && cursor.visible) {
    const blinkOn = Math.floor(timeSec * 2) % 2 === 0;
    if (blinkOn) {
      const cx0 = Math.round(cursor.x * cellW);
      const cx1 = Math.round((cursor.x + 1) * cellW);
      const cy0 = Math.round(cursor.y * cellH) + 3;
      const cy1 = Math.round((cursor.y + 1) * cellH) - 3;
      ctx.globalAlpha = 0.78;
      ctx.fillStyle = '#7cc4fa';
      ctx.fillRect(cx0, cy0, Math.max(2, cx1 - cx0), Math.max(4, cy1 - cy0));
    }
  }
  ctx.globalAlpha = 1;
};

const snapshotAt = (tMs) => {
  const arr = DATA.snapshots;
  if (!arr.length) return null;
  let lo = 0;
  let hi = arr.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (arr[mid].t_ms <= tMs) lo = mid;
    else hi = mid - 1;
  }
  return arr[lo];
};

const durationMs = Math.max(1000, Number(DATA.meta.duration_ms || 15000));
const termFrames = Math.ceil((durationMs / 1000) * DATA.fps);
const summaryFrames = DATA.summarySec > 0 ? Math.ceil(DATA.summarySec * DATA.fps) : 0;
const xfadeFrames = DATA.summarySec > 0 ? Math.max(2, Math.round(DATA.xfadeSec * DATA.fps)) : 0;
window.__totalFrames = termFrames + summaryFrames;

const ev = DATA.events || {};
const turns = Array.isArray(DATA.turns) && DATA.turns.length
  ? DATA.turns
  : [
      { done_ms: Number(ev.turn1_done_ms || durationMs * 0.45), stats_row: Number(ev.turn1_stats_row || 14), next_type_start_ms: ev.turn2_type_start_ms },
      { done_ms: Number(ev.turn2_done_ms || durationMs * 0.85), stats_row: Number(ev.turn2_stats_row || 18) },
    ];
const t1Done = Number(turns[0].done_ms || durationMs * 0.45);
const tLastDone = Number(turns[turns.length - 1].done_ms || durationMs * 0.85);
const cellHRight = PANE_H / DATA.rows;
const t1Row = Math.max(4, Math.min(DATA.rows - 4, Number(turns[0].stats_row || 14)));
const nextTypeMs = turns.length > 1 ? Number(turns[1].type_start_ms || turns[0].next_type_start_ms || t1Done + 2000) : (t1Done + 2000);

const applyCameraAt = (tMs) => {
  // Smooth 1.0x -> zoom onto Turn 1 stats -> 1.0x -> zoom onto TUI Request Log -> 1.0x
  const z1Start = t1Done + 150;
  const z1End = Math.min(z1Start + 1900, nextTypeMs - 100);
  const z2Start = turns.length > 1 ? tLastDone + 200 : -1;
  const z2End = durationMs - 250;

  let zoom = 1.0;
  let fx = 960;
  let fy = 540;

  const evalSegment = (start, end, targetZoom, txTarget, tyTarget) => {
    if (end - start < 700 || tMs < start || tMs > end) return;
    const ramp = 350;
    let w = 1.0;
    if (tMs < start + ramp) w = easeInOutCubic((tMs - start) / ramp);
    else if (tMs > end - ramp) w = easeInOutCubic((end - tMs) / ramp);
    zoom = 1.0 + (targetZoom - 1.0) * w;
    fx = txTarget;
    fy = tyTarget;
  };

  if (tMs >= z1Start && tMs <= z1End) {
    const rightCenterX = 76 + 884 + RIGHT_W * 0.5;
    const rightStatsY = 46 + 50 + 30 + (t1Row + 0.5) * cellHRight;
    evalSegment(z1Start, z1End, 1.5, rightCenterX, rightStatsY);
  } else if (tMs >= z2Start && tMs <= z2End) {
    const leftCenterX = 76 + LEFT_W * 0.5;
    const tuiLogY = 46 + 50 + 30 + 13.5 * cellHRight;
    evalSegment(z2Start, z2End, 1.46, leftCenterX, tuiLogY);
  }

  if (zoom <= 1.001) {
    stage.style.transform = 'none';
    return;
  }
  const rawTx = ${VIDEO_WIDTH} * 0.5 - zoom * fx;
  const rawTy = ${VIDEO_HEIGHT} * 0.5 - zoom * fy;
  const minTx = ${VIDEO_WIDTH} * (1 - zoom);
  const minTy = ${VIDEO_HEIGHT} * (1 - zoom);
  const tx = Math.max(minTx, Math.min(0, rawTx));
  const ty = Math.max(minTy, Math.min(0, rawTy));
  stage.style.transform = 'translate(' + tx.toFixed(2) + 'px, ' + ty.toFixed(2) + 'px) scale(' + zoom.toFixed(4) + ')';
};

const applySummaryReveal = (sec) => {
  for (let i = 0; i < summaryItems.length; i += 1) {
    const local = easeOutCubic((sec - i * 0.06) / 0.28);
    const el = summaryItems[i];
    el.style.opacity = String(local);
    el.style.transform = 'translateY(' + ((1 - local) * 10).toFixed(2) + 'px)';
  }
};

window.__renderFrame = (frameIndex) => {
  const timeSec = frameIndex / DATA.fps;

  if (frameIndex < termFrames) {
    const tMs = Math.min(durationMs, Math.round((frameIndex / DATA.fps) * 1000));
    const snap = snapshotAt(tMs);
    renderPane(canvasLeft, LEFT_W, snap ? snap.left : null, timeSec, false);
    renderPane(canvasRight, RIGHT_W, snap ? snap.right : null, timeSec, true);
    applyCameraAt(tMs);

    const secStr = (tMs / 1000).toFixed(1).padStart(4, '0');
    pillTime.textContent = '1.0x REAL-TIME · ' + secStr + 's';

    const tps = snap ? Number(snap.live_tps || 0) : 0;
    const phase = snap ? String(snap.phase || 'idle') : 'idle';
    if (tps > 0.1) {
      pillTps.textContent = tps.toFixed(1) + ' tok/s';
      pillTps.className = 'pill pill-tps active';
    } else if (phase === 'prefill') {
      pillTps.textContent = 'PREFILL...';
      pillTps.className = 'pill pill-tps';
    } else {
      pillTps.textContent = 'READY';
      pillTps.className = 'pill pill-tps';
    }

    if (xfadeFrames > 0 && frameIndex >= termFrames - xfadeFrames) {
      const fadeStart = termFrames - xfadeFrames;
      const alpha = easeOutCubic((frameIndex - fadeStart) / xfadeFrames);
      summaryLayer.style.opacity = String(alpha);
      applySummaryReveal(alpha * 0.25);
    } else {
      summaryLayer.style.opacity = '0';
    }
    return;
  }

  stage.style.transform = 'none';
  summaryLayer.style.opacity = '1';
  const sumSec = (frameIndex - termFrames) / DATA.fps;
  applySummaryReveal(0.25 + sumSec);
  pillTime.textContent = '1.0x VERIFIED BENCHMARKS';
  pillTps.textContent = DATA.summaryBadge || 'UP TO 50.9 tok/s';
  pillTps.className = 'pill pill-tps active';
};

window.__renderFrame(0);
</script>
</body>
</html>`;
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
            const id = nextId;
            nextId += 1;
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

async function encodeGifPass(ffmpeg, mp4Path, gifPath, width, height, fps, maxColors) {
  await execFileAsync(
    ffmpeg,
    [
      '-y',
      '-i',
      mp4Path,
      '-vf',
      `fps=${fps},scale=${width}:${height}:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=${maxColors}:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle`,
      '-loop',
      '0',
      gifPath,
    ],
    { timeout: FFMPEG_TIMEOUT_MS },
  );
  return fs.statSync(gifPath).size;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const recPath = path.resolve(args.recording);
  const recording = JSON.parse(fs.readFileSync(recPath, 'utf8'));

  let cfg = {};
  if (args.config && fs.existsSync(args.config)) {
    cfg = JSON.parse(fs.readFileSync(path.resolve(args.config), 'utf8'));
  }

  const ver = String(args.version || recording.meta?.version || readRepoVersion()).replace(/^v/, '');
  const mp4Path = path.resolve(args.mp4 || `dist/demo/phollama-v${ver}.mp4`);
  const gifPath = path.resolve(args.gif || `dist/demo/phollama-v${ver}.gif`);
  const chrome = resolveChromeBinary();
  const ffmpeg = resolveFfmpegBinary();

  const workRoot = fs.realpathSync(fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'phollama-demo-render-')));
  const chromeProfile = path.join(workRoot, 'chrome-profile');
  const htmlPath = path.join(workRoot, 'compositor.html');
  const tmpMp4 = path.join(workRoot, 'output.mp4');
  const tmpGif = path.join(workRoot, 'output.gif');
  fs.mkdirSync(chromeProfile, { recursive: true, mode: 0o700 });
  fs.writeFileSync(htmlPath, buildCompositorHtml(recording, { version: ver, cfg, noSummary: args.noSummary }), 'utf8');

  const chromeChild = spawn(
    chrome,
    [
      '--headless=new',
      '--disable-gpu',
      '--no-sandbox',
      '--disable-dev-shm-usage',
      '--remote-debugging-port=0',
      `--window-size=${VIDEO_WIDTH},${VIDEO_HEIGHT}`,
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
      width: VIDEO_WIDTH,
      height: VIDEO_HEIGHT,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await cdp.call('Page.navigate', { url: pathToFileURL(htmlPath).href });

    const readyDeadline = Date.now() + 15_000;
    let totalFrames = 0;
    while (Date.now() < readyDeadline) {
      const res = await cdp.call('Runtime.evaluate', {
        expression: 'typeof window.__renderFrame === "function" ? window.__totalFrames : 0',
        returnByValue: true,
      });
      const val = res?.result?.value;
      if (typeof val === 'number' && val > 0) {
        totalFrames = val;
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

    console.log(`[demo:render] Rendering ${totalFrames} frames (${(totalFrames / VIDEO_FPS).toFixed(1)}s @ ${VIDEO_FPS}fps)...`);

    ffmpegChild = spawn(
      ffmpeg,
      [
        '-y',
        '-f',
        'image2pipe',
        '-vcodec',
        'png',
        '-framerate',
        String(VIDEO_FPS),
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
    ffmpegChild.stderr.setEncoding('utf8').on('data', (chunk) => {
      ffmpegStderr += chunk;
    });
    const ffmpegExited = once(ffmpegChild, 'close');

    for (let frame = 0; frame < totalFrames; frame += 1) {
      await cdp.call('Runtime.evaluate', {
        expression: `window.__renderFrame(${frame})`,
        returnByValue: true,
      });
      const shot = await cdp.call('Page.captureScreenshot', { format: 'png' });
      const pngBuffer = Buffer.from(shot.data, 'base64');
      if (!ffmpegChild.stdin.write(pngBuffer)) {
        await once(ffmpegChild.stdin, 'drain');
      }
    }

    ffmpegChild.stdin.end();
    const [mp4Code] = await ffmpegExited;
    if (mp4Code !== 0) {
      throw new Error(`ffmpeg MP4 failed (${mp4Code}):\n${ffmpegStderr}`);
    }

    let gifSize = await encodeGifPass(ffmpeg, tmpMp4, tmpGif, 1200, 675, 15, 192);
    if (gifSize > 6 * 1024 * 1024) {
      console.log(`[demo:render] GIF ${(gifSize / 1048576).toFixed(2)} MiB > 6 MiB, retrying at 1080x608 @ 14fps...`);
      gifSize = await encodeGifPass(ffmpeg, tmpMp4, tmpGif, 1080, 608, 14, 160);
    }
    if (gifSize > 8 * 1024 * 1024) {
      console.log(`[demo:render] GIF ${(gifSize / 1048576).toFixed(2)} MiB > 8 MiB, retrying at 960x540 @ 12fps...`);
      gifSize = await encodeGifPass(ffmpeg, tmpMp4, tmpGif, 960, 540, 12, 128);
    }

    fs.mkdirSync(path.dirname(mp4Path), { recursive: true });
    fs.copyFileSync(tmpMp4, `${mp4Path}.tmp`);
    fs.renameSync(`${mp4Path}.tmp`, mp4Path);

    fs.mkdirSync(path.dirname(gifPath), { recursive: true });
    fs.copyFileSync(tmpGif, `${gifPath}.tmp`);
    fs.renameSync(`${gifPath}.tmp`, gifPath);

    if (args.updateReadmeGif) {
      const readmeGif = path.resolve(args.updateReadmeGif);
      fs.mkdirSync(path.dirname(readmeGif), { recursive: true });
      fs.copyFileSync(gifPath, `${readmeGif}.tmp`);
      fs.renameSync(`${readmeGif}.tmp`, readmeGif);
      console.log(`[demo:render] Updated ${readmeGif} (${(gifSize / 1048576).toFixed(2)} MiB)`);
    }

    console.log(`[demo:render] Wrote ${mp4Path} and ${gifPath} (${(gifSize / 1048576).toFixed(2)} MiB)`);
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
