#!/usr/bin/env node
/**
 * Reusable JSON-driven release summary card GIF/MP4 renderer.
 * Uses headless Google Chrome (CDP) + ffmpeg. Zero npm dependencies.
 * Completely separate from scripts/demo-video.sh (which records real 1.0x benchmarks).
 */

import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(SCRIPT_DIR, '../..');

const CHROME_CANDIDATES = [
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/Applications/Chromium.app/Contents/MacOS/Chromium',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
];

const FFMPEG_CANDIDATES = [
  '/opt/homebrew/bin/ffmpeg',
  '/usr/local/bin/ffmpeg',
  'ffmpeg',
];

function printHelp() {
  console.log(`Usage: render-release-card.mjs [config.json] [options]

Render a config-driven animated release summary card GIF (and companion MP4)
using headless Google Chrome (CDP) + ffmpeg.

Options:
  --config <path>     Card JSON config (default: latest scripts/announce/card-v*.json)
  --out-gif <path>    Output GIF path (default: config.outputGif or dist/announce/...)
  --out-mp4 <path>    Output MP4 path (default: config.outputMp4 or dist/announce/...)
  --fps <int>         Frame rate override (default: config.fps or 20)
  --duration <sec>    Duration override in seconds (default: config.durationSec or 11.0)
  --no-mp4            Skip companion MP4 generation
  -h, --help          Show this help`);
}

function parseSemver(name) {
  const m = /card-v(\d+)\.(\d+)\.(\d+)(?:-[^.]+)?\.json$/.exec(name);
  if (!m) return null;
  return [Number(m[1]), Number(m[2]), Number(m[3])];
}

function findLatestCardConfig() {
  const entries = fs.readdirSync(SCRIPT_DIR);
  const candidates = [];
  for (const entry of entries) {
    const ver = parseSemver(entry);
    if (ver) {
      candidates.push({ file: path.join(SCRIPT_DIR, entry), ver });
    }
  }
  if (candidates.length === 0) {
    const fallback = path.join(SCRIPT_DIR, 'card-v0.8.2.json');
    if (fs.existsSync(fallback)) return fallback;
    throw new Error(`No card-v*.json config files found in ${SCRIPT_DIR}`);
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
  const args = {
    config: '',
    outGif: '',
    outMp4: '',
    fps: 0,
    durationSec: 0,
    noMp4: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--config' && i + 1 < argv.length) {
      args.config = argv[++i];
    } else if (a === '--out-gif' && i + 1 < argv.length) {
      args.outGif = argv[++i];
    } else if (a === '--out-mp4' && i + 1 < argv.length) {
      args.outMp4 = argv[++i];
    } else if (a === '--fps' && i + 1 < argv.length) {
      args.fps = Number(argv[++i]);
    } else if (a === '--duration' && i + 1 < argv.length) {
      args.durationSec = Number(argv[++i]);
    } else if (a === '--no-mp4') {
      args.noMp4 = true;
    } else if (a === '-h' || a === '--help') {
      printHelp();
      process.exit(0);
    } else if (!a.startsWith('-')) {
      args.config = a;
    } else {
      throw new Error(`Unknown option: ${a}`);
    }
  }
  return args;
}

function resolveChrome() {
  const envChrome = process.env.CHROME_BIN;
  if (envChrome && fs.existsSync(envChrome)) return envChrome;
  for (const p of CHROME_CANDIDATES) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error('Google Chrome or Chromium binary not found (set CHROME_BIN to override)');
}

function resolveFfmpeg() {
  const envFfmpeg = process.env.FFMPEG_BIN;
  if (envFfmpeg && (envFfmpeg === 'ffmpeg' || fs.existsSync(envFfmpeg))) return envFfmpeg;
  for (const p of FFMPEG_CANDIDATES) {
    if (p === 'ffmpeg' || fs.existsSync(p)) return p;
  }
  throw new Error('ffmpeg binary not found (set FFMPEG_BIN to override)');
}

function waitForDevToolsPort(stderrStream, timeoutMs = 20000) {
  return new Promise((resolve, reject) => {
    let buf = '';
    const cleanup = () => {
      clearTimeout(timer);
      stderrStream.off('data', onData);
    };
    const timer = setTimeout(() => {
      cleanup();
      reject(new Error(`Chrome DevTools timeout:\n${buf}`));
    }, timeoutMs);
    const onData = (chunk) => {
      buf += chunk;
      const m = /DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)\//.exec(buf);
      if (m && m[1]) {
        cleanup();
        resolve(Number(m[1]));
      }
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
    ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id === undefined) return;
      const entry = pending.get(msg.id);
      if (!entry) return;
      pending.delete(msg.id);
      if (msg.error) entry.reject(new Error(msg.error.message || 'CDP error'));
      else entry.resolve(msg.result || {});
    });
    ws.addEventListener('error', (err) => reject(err));
  });
}

function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function badgeToneClass(tone) {
  if (tone === 'emerald') return 'badge-emerald';
  if (tone === 'orange') return 'badge-orange';
  return 'badge-blue';
}

function fillToneClass(tone) {
  if (tone === 'gray') return 'fill-gray';
  if (tone === 'emerald') return 'fill-emerald';
  if (tone === 'sky' || tone === 'amber') return 'fill-sky';
  return 'fill-blue';
}

function formatNum(num, decimals = 2) {
  const n = Number(num);
  if (!Number.isFinite(n)) return String(num ?? '');
  return n.toFixed(decimals);
}

function renderBarRow(bar, barId, valId) {
  const labelHtml = bar.strong
    ? `<strong>${escapeHtml(bar.label)}</strong>`
    : `<span>${escapeHtml(bar.label)}</span>`;

  const hasAnimNums = bar.endNum !== undefined && bar.startNum !== undefined;
  const initialValText = bar.valueText !== undefined
    ? String(bar.valueText)
    : hasAnimNums
      ? `${formatNum(bar.endNum, bar.decimals ?? 2)}${bar.unit ?? ''}`
      : '';

  const valHtml = bar.strong
    ? `<strong id="${valId}">${escapeHtml(initialValText)}</strong>`
    : `<span id="${valId}">${escapeHtml(initialValText)}</span>`;

  const pct = bar.endPct !== undefined ? Number(bar.endPct) : Number(bar.pct ?? 0);
  const toneCls = fillToneClass(bar.tone);

  return `<div class="bar-row">
    <div class="bar-meta">${labelHtml}${valHtml}</div>
    <div class="bar-track"><div class="bar-fill ${toneCls}" id="${barId}" style="width:${pct.toFixed(1)}%"></div></div>
  </div>`;
}

function renderCardHtml(card, idx) {
  const cid = `card-${idx}`;
  const badgeCls = badgeToneClass(card.badge?.tone);
  const headerHtml = `<div class="card-head">
    <span class="card-idx">${escapeHtml(card.indexLabel)}</span>
    <span class="card-badge ${badgeCls}">${escapeHtml(card.badge?.text || '')}</span>
  </div>
  <div class="card-title">${escapeHtml(card.title)}</div>`;

  if (card.type === 'bars') {
    const barsHtml = (card.bars || [])
      .map((b, bIdx) => renderBarRow(b, `${cid}-bar-${bIdx}`, `${cid}-val-${bIdx}`))
      .join('\n');

    const chipsHtml = (card.chips || []).length
      ? `<div class="chips" id="${cid}-chips">${card.chips
          .map((c) => `<span class="chip">${escapeHtml(c)}</span>`)
          .join('')}</div>`
      : '';

    const okPillsHtml = (card.okPills || []).length
      ? `<div class="ok-row" id="${cid}-ok">${card.okPills
          .map((p) => `<span class="ok-pill">${escapeHtml(p)}</span>`)
          .join('')}</div>`
      : '';

    const noteHtml = card.note
      ? `<div class="sub-note" id="${cid}-note">${escapeHtml(card.note)}</div>`
      : '';

    return `<article class="card" id="${cid}">
      <div>
        ${headerHtml}
        <div class="bars">${barsHtml}</div>
      </div>
      <div>
        ${chipsHtml}
        ${okPillsHtml}
        ${noteHtml}
      </div>
    </article>`;
  }

  if (card.type === 'memory') {
    const barHtml = card.bar
      ? `<div class="bars">${renderBarRow(card.bar, `${cid}-mem-bar`, `${cid}-mem-val`)}</div>`
      : '';

    const statsHtml = (card.stats || []).length
      ? `<div class="mem-stats" id="${cid}-stats">${card.stats
          .map(
            (s) =>
              `<div class="mem-box"><div class="mk">${escapeHtml(s.label)}</div><div class="mv">${escapeHtml(s.value)}</div></div>`,
          )
          .join('')}</div>`
      : '';

    const bannerHtml = card.banner
      ? `<div class="swap-banner" id="${cid}-banner"><span>${escapeHtml(card.banner.left)}</span><span>${escapeHtml(card.banner.right)}</span></div>`
      : '';

    return `<article class="card" id="${cid}">
      <div>
        ${headerHtml}
        ${barHtml}
      </div>
      <div>
        ${statsHtml}
        ${bannerHtml}
      </div>
    </article>`;
  }

  if (card.type === 'checklist') {
    const itemsHtml = (card.items || [])
      .map(
        (item, iIdx) => `<div class="fix-item" id="${cid}-fix-${iIdx}">
          <div class="fix-left"><span class="fix-check">✓</span><span class="fix-name">${escapeHtml(item.name)}</span></div>
          <span class="fix-desc">${escapeHtml(item.detail)}</span>
        </div>`,
      )
      .join('\n');

    return `<article class="card" id="${cid}">
      <div>${headerHtml}</div>
      <div class="fix-list">${itemsHtml}</div>
    </article>`;
  }

  throw new Error(`Unsupported card type '${card.type}' on card ${idx}`);
}

function normalizeConfig(raw, cliOverrides) {
  const width = Number(raw.width || 864);
  const height = Number(raw.height || 1080);
  const scale = Number(raw.scale || 2);
  const fps = cliOverrides.fps > 0 ? cliOverrides.fps : Number(raw.fps || 20);
  const durationSec =
    cliOverrides.durationSec > 0 ? cliOverrides.durationSec : Number(raw.durationSec || 11.0);
  const totalFrames = Math.max(1, Math.round(fps * durationSec));

  const cards = (raw.cards || []).map((c, idx) => {
    const count = (raw.cards || []).length || 1;
    const spanStart = 0.7;
    const spanEnd = Math.max(2.7, durationSec - 2.9);
    const step = (spanEnd - spanStart) / count;
    const defaultSpotlight = [
      Number((spanStart + idx * step).toFixed(2)),
      Number((spanStart + (idx + 1) * step).toFixed(2)),
    ];
    let cardOut = {
      ...c,
      spotlight: Array.isArray(c.spotlight) && c.spotlight.length === 2
        ? [Number(c.spotlight[0]), Number(c.spotlight[1])]
        : defaultSpotlight,
    };

    if (cardOut.type === 'bars' && cardOut.compare && !Array.isArray(cardOut.bars)) {
      const cmp = cardOut.compare;
      const prevVal = Number(cmp.prevValue);
      const newVal = Number(cmp.newValue);
      const dec = cmp.decimals ?? 2;
      const unit = cmp.unit ?? '';
      const maxVal = Math.max(prevVal, newVal, 1e-9);
      const prevPct = Number(((prevVal / maxVal) * 100).toFixed(1));
      const newPct = Number(((newVal / maxVal) * 100).toFixed(1));
      const higherIsBetter = cmp.higherIsBetter !== false;
      const ratio = higherIsBetter
        ? newVal / Math.max(prevVal, 1e-9)
        : prevVal / Math.max(newVal, 1e-9);

      if (!cardOut.badge?.text || cardOut.badge.text === 'auto') {
        cardOut.badge = {
          tone: cardOut.badge?.tone || (cmp.tone === 'emerald' ? 'emerald' : 'blue'),
          text: `${ratio.toFixed(2)}x FASTER`,
        };
      }

      cardOut.bars = [
        {
          label: cmp.prevLabel,
          valueText: `${prevVal.toFixed(dec)}${unit}`,
          pct: prevPct,
          tone: 'gray',
        },
        {
          label: cmp.newLabel,
          strong: true,
          startNum: prevVal,
          endNum: newVal,
          decimals: dec,
          unit,
          startPct: prevPct,
          endPct: newPct,
          tone: cmp.tone || 'blue',
          animDur: cmp.animDur ?? 0.9,
        },
      ];
    }

    return cardOut;
  });

  return {
    version: String(raw.version || '0.0.0'),
    width,
    height,
    scale,
    fps,
    durationSec,
    totalFrames,
    outputGif: raw.outputGif || `dist/announce/phollama-v${raw.version || '0.0.0'}-x-announce.gif`,
    outputMp4: raw.outputMp4 || `dist/announce/phollama-v${raw.version || '0.0.0'}-x-announce.mp4`,
    hero: raw.hero || {},
    sectionBar: raw.sectionBar || {},
    cards,
    footer: raw.footer || {},
  };
}

function buildHtml(cfg) {
  const { width, height, fps, totalFrames, hero, sectionBar, cards, footer } = cfg;
  const specLinesHtml = (hero.spec?.lines || [])
    .map((line) => escapeHtml(line))
    .join('<br>');
  const cardsHtml = cards.map((card, idx) => renderCardHtml(card, idx)).join('\n');

  const runtimeCfg = {
    fps,
    totalFrames,
    cards: cards.map((c, idx) => ({
      id: `card-${idx}`,
      type: c.type,
      spotlight: c.spotlight,
      bars: (c.bars || []).map((b, bIdx) => ({
        barId: `card-${idx}-bar-${bIdx}`,
        valId: `card-${idx}-val-${bIdx}`,
        startPct: b.startPct,
        endPct: b.endPct,
        startNum: b.startNum,
        endNum: b.endNum,
        decimals: b.decimals ?? 2,
        unit: b.unit ?? '',
        animDur: b.animDur ?? 0.9,
      })),
      bar: c.bar
        ? {
            barId: `card-${idx}-mem-bar`,
            valId: `card-${idx}-mem-val`,
            startPct: c.bar.startPct ?? 0,
            endPct: c.bar.endPct ?? 50,
            startNum: c.bar.startNum,
            endNum: c.bar.endNum,
            decimals: c.bar.decimals ?? 2,
            unit: c.bar.unit ?? '',
            animDur: c.bar.animDur ?? 0.85,
          }
        : null,
      hasChips: (c.chips || []).length > 0,
      hasOk: (c.okPills || []).length > 0,
      hasNote: Boolean(c.note),
      hasStats: (c.stats || []).length > 0,
      hasBanner: Boolean(c.banner),
      itemCount: (c.items || []).length,
    })),
    footer: {
      command: String(footer.command || 'Phollama update'),
      typingWindow: Array.isArray(footer.typingWindow) ? footer.typingWindow : [6.4, 7.4],
      cursorStopSec: Number(footer.cursorStopSec ?? 8.2),
    },
  };

  const runtimeJson = JSON.stringify(runtimeCfg).replace(/</g, '\\u003c');

  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: ${width}px;
    height: ${height}px;
    overflow: hidden;
    background: #eef2f7;
    color: #0f172a;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, sans-serif;
    font-variant-numeric: tabular-nums;
    -webkit-font-smoothing: antialiased;
  }
  .canvas {
    width: ${width}px;
    height: ${height}px;
    display: flex;
    flex-direction: column;
    background: #eef2f7;
  }

  /* HERO BANNER */
  .hero {
    position: relative;
    height: 274px;
    padding: 24px 32px 22px;
    color: #ffffff;
    background: linear-gradient(135deg, #0b1437 0%, #153184 44%, #1d4ed8 100%);
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .hero::before {
    content: "";
    position: absolute;
    inset: 0;
    background-image: radial-gradient(rgba(255,255,255,0.12) 1px, transparent 1px);
    background-size: 20px 20px;
    pointer-events: none;
  }
  .hero::after {
    content: "";
    position: absolute;
    right: -70px;
    top: -80px;
    width: 360px;
    height: 360px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(56,189,248,0.32) 0%, rgba(56,189,248,0) 70%);
    pointer-events: none;
  }
  .hero-top {
    position: relative;
    z-index: 1;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .brand-pill {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.11em;
    color: rgba(255,255,255,0.92);
  }
  .brand-pill svg {
    width: 26px;
    height: 26px;
    border-radius: 7px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.28);
  }
  .out-now {
    background: #ffffff;
    color: #153184;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.12em;
    padding: 6px 15px;
    border-radius: 999px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.18);
  }
  .hero-main {
    position: relative;
    z-index: 1;
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 18px;
  }
  .hero-left {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .ver-num {
    font-size: 76px;
    font-weight: 900;
    line-height: 0.92;
    letter-spacing: -0.04em;
    color: #ffffff;
  }
  .ver-num .v-prefix {
    color: rgba(147, 197, 253, 0.85);
    font-weight: 800;
  }
  .hero-headline {
    font-size: 27px;
    font-weight: 800;
    line-height: 1.18;
    letter-spacing: -0.02em;
    margin-top: 4px;
  }
  .hero-pill-wrap {
    margin-top: 4px;
  }
  .hero-pill {
    display: inline-block;
    background: #ffffff;
    color: #153184;
    font-size: 20px;
    font-weight: 800;
    padding: 4px 13px 5px;
    border-radius: 9px;
    letter-spacing: -0.015em;
    box-shadow: 0 4px 14px rgba(0,0,0,0.16);
  }
  .hero-spec {
    width: 318px;
    flex-shrink: 0;
    background: rgba(9, 17, 46, 0.62);
    border: 1px solid rgba(147, 197, 253, 0.28);
    border-radius: 14px;
    padding: 13px 15px;
    backdrop-filter: blur(8px);
  }
  .spec-kicker {
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.11em;
    color: #7dd3fc;
    text-transform: uppercase;
    margin-bottom: 6px;
  }
  .spec-model {
    font-size: 15px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 4px;
  }
  .spec-line {
    font-size: 12px;
    font-weight: 600;
    color: rgba(226, 232, 240, 0.9);
    line-height: 1.45;
  }

  /* MIDDLE SECTION */
  .body-wrap {
    flex: 1;
    padding: 20px 28px 18px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .section-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #475569;
    text-transform: uppercase;
    margin-bottom: 12px;
  }
  .section-bar .dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10b981;
    margin-right: 7px;
  }
  .grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    grid-auto-rows: 1fr;
    gap: 14px;
    flex: 1;
  }
  .card {
    background: #ffffff;
    border-radius: 16px;
    padding: 18px 20px;
    border: 1.5px solid #dbe3ee;
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transform-origin: center center;
  }
  .card.active {
    border-color: #2563eb;
    box-shadow: 0 12px 28px rgba(37, 99, 235, 0.16);
  }
  .card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 11.5px;
    font-weight: 800;
    letter-spacing: 0.09em;
    text-transform: uppercase;
  }
  .card-idx {
    color: #ea580c;
  }
  .card-badge {
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 800;
    letter-spacing: 0.06em;
  }
  .badge-blue { background: #eff6ff; color: #1d4ed8; }
  .badge-emerald { background: #ecfdf5; color: #047857; }
  .badge-orange { background: #fff7ed; color: #c2410c; }

  .card-title {
    font-size: 24px;
    font-weight: 900;
    letter-spacing: -0.025em;
    color: #0f172a;
    margin-top: 4px;
    line-height: 1.15;
  }

  /* BAR COMPARISONS */
  .bars {
    display: flex;
    flex-direction: column;
    gap: 9px;
    margin: 10px 0 8px;
  }
  .bar-row {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .bar-meta {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 700;
    color: #475569;
  }
  .bar-meta strong {
    color: #0f172a;
  }
  .bar-track {
    width: 100%;
    height: 13px;
    border-radius: 999px;
    background: #e2e8f0;
    overflow: hidden;
  }
  .bar-fill {
    height: 100%;
    border-radius: 999px;
  }
  .fill-gray { background: #94a3b8; }
  .fill-blue { background: linear-gradient(90deg, #2563eb, #06b6d4); }
  .fill-emerald { background: linear-gradient(90deg, #059669, #34d399); }
  .fill-sky { background: linear-gradient(90deg, #0284c7, #38bdf8); }

  /* CHIPS & PILLS */
  .chips {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin-top: 2px;
  }
  .chip {
    background: #f1f5f9;
    border: 1px solid #e2e8f0;
    color: #334155;
    font-size: 11.5px;
    font-weight: 700;
    padding: 4px 8px;
    border-radius: 8px;
  }
  .ok-row {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin-top: 6px;
  }
  .ok-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: #dcfce7;
    color: #065f46;
    font-size: 11.5px;
    font-weight: 800;
    padding: 5px 10px;
    border-radius: 999px;
  }
  .sub-note {
    font-size: 12px;
    font-weight: 600;
    color: #475569;
    line-height: 1.35;
    margin-top: 6px;
  }

  /* MEMORY BOX */
  .mem-stats {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin: 6px 0;
  }
  .mem-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 8px 10px;
  }
  .mem-box .mk {
    font-size: 10.5px;
    font-weight: 700;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  .mem-box .mv {
    font-size: 14px;
    font-weight: 800;
    color: #0f172a;
    margin-top: 2px;
  }
  .swap-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #dcfce7;
    border: 1px solid #86efac;
    color: #065f46;
    border-radius: 10px;
    padding: 7px 12px;
    font-size: 13px;
    font-weight: 800;
  }

  /* FIXES LIST */
  .fix-list {
    display: flex;
    flex-direction: column;
    gap: 7px;
    margin: 8px 0 4px;
  }
  .fix-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 7px 10px;
    gap: 8px;
  }
  .fix-item.checked {
    background: #f0fdf4;
    border-color: #bbf7d0;
  }
  .fix-left {
    display: flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
  }
  .fix-check {
    width: 19px;
    height: 19px;
    border-radius: 50%;
    background: #10b981;
    color: #ffffff;
    font-size: 11px;
    font-weight: 900;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }
  .fix-name {
    font-size: 12.5px;
    font-weight: 800;
    color: #0f172a;
  }
  .fix-desc {
    font-size: 11.5px;
    font-weight: 600;
    color: #475569;
    white-space: nowrap;
  }

  /* FOOTER TERMINAL BAR */
  .cmd-bar {
    margin-top: 14px;
    background: #0b1120;
    color: #e2e8f0;
    border-radius: 14px;
    padding: 13px 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.14);
  }
  .cmd-left {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, monospace;
    font-size: 16px;
    font-weight: 700;
    color: #38bdf8;
    display: flex;
    align-items: center;
    gap: 4px;
  }
  .cmd-prompt {
    color: #64748b;
    margin-right: 6px;
  }
  .cursor {
    display: inline-block;
    width: 9px;
    height: 18px;
    background: #38bdf8;
    vertical-align: middle;
  }
  .cmd-right {
    font-size: 12px;
    font-weight: 700;
    color: #cbd5e1;
    letter-spacing: 0.02em;
  }
  .footer-meta {
    margin-top: 10px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 700;
    color: #475569;
  }
  .footer-handle {
    color: #0f172a;
    font-weight: 800;
  }
</style>
</head>
<body>
<div class="canvas">
  <section class="hero">
    <div class="hero-top">
      <div class="brand-pill">
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
          <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#38bdf8"/><stop offset="100%" stop-color="#6366f1"/></linearGradient></defs>
          <rect width="64" height="64" rx="14" fill="#0f172a"/>
          <path d="M18 46V18h15c8 0 13 4.2 13 10.8S41 39.5 33 39.5h-7.5V46H18zm7.5-13h7c3.9 0 6-1.8 6-4.2s-2.1-4.3-6-4.3h-7V33z" fill="url(#g)"/>
          <circle cx="46" cy="46" r="5" fill="#34d399"/>
        </svg>
        <span>${escapeHtml(hero.eyebrow || 'PHOLLAMA / STABLE RELEASE')}</span>
      </div>
      <div class="out-now">${escapeHtml(hero.statusPill || 'OUT NOW')}</div>
    </div>

    <div class="hero-main">
      <div class="hero-left">
        <div class="ver-num"><span class="v-prefix">${escapeHtml(hero.versionPrefix ?? 'v')}</span>${escapeHtml(cfg.version)}</div>
        <div class="hero-headline">${escapeHtml(hero.headline || '')}</div>
        <div class="hero-pill-wrap">
          <span class="hero-pill">${escapeHtml(hero.highlightPill || '')}</span>
        </div>
      </div>

      <div class="hero-spec">
        <div class="spec-kicker">${escapeHtml(hero.spec?.kicker || '')}</div>
        <div class="spec-model">${escapeHtml(hero.spec?.title || '')}</div>
        <div class="spec-line">${specLinesHtml}</div>
      </div>
    </div>
  </section>

  <section class="body-wrap">
    <div>
      <div class="section-bar">
        <span><span class="dot"></span>${escapeHtml(sectionBar.left || '')}</span>
        <span>${escapeHtml(sectionBar.right || '')}</span>
      </div>

      <div class="grid">
        ${cardsHtml}
      </div>
    </div>

    <div>
      <div class="cmd-bar">
        <div class="cmd-left">
          <span class="cmd-prompt">$</span>
          <span id="cmdTyped">${escapeHtml(footer.command || 'Phollama update')}</span>
          <span class="cursor" id="cmdCursor"></span>
        </div>
        <div class="cmd-right">${escapeHtml(footer.platforms || '')}</div>
      </div>
      <div class="footer-meta">
        <span>${escapeHtml(footer.leftMeta || '')}</span>
        <span class="footer-handle">${escapeHtml(footer.rightMeta || '')}</span>
      </div>
    </div>
  </section>
</div>

<script>
const CFG = ${runtimeJson};
window.__totalFrames = CFG.totalFrames;

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
function easeOutCubic(t) { return 1 - Math.pow(1 - clamp(t, 0, 1), 3); }

function animCardDeal(el, t, start, dur) {
  const p = easeOutCubic((t - start) / dur);
  el.style.opacity = String(0.15 + 0.85 * p);
  el.style.transform = 'translateY(' + ((1 - p) * 14).toFixed(2) + 'px) scale(' + (0.97 + 0.03 * p).toFixed(4) + ')';
}

window.__renderFrame = function(frameIdx) {
  const t = frameIdx / CFG.fps;

  CFG.cards.forEach((card, idx) => {
    const el = document.getElementById(card.id);
    if (!el) return;

    animCardDeal(el, t, idx * 0.12, 0.42);

    const [spotStart, spotEnd] = card.spotlight;
    el.classList.toggle('active', t >= spotStart && t < spotEnd);

    if (card.type === 'bars') {
      let animOrd = 0;
      card.bars.forEach((b) => {
        if (b.startPct === undefined || b.endPct === undefined) return;
        const barStart = spotStart + animOrd * 0.14;
        animOrd += 1;
        const p = easeOutCubic((t - barStart) / (b.animDur || 0.85));
        const barEl = document.getElementById(b.barId);
        if (barEl) {
          const pct = b.startPct + (b.endPct - b.startPct) * p;
          barEl.style.width = pct.toFixed(1) + '%';
        }
        if (b.startNum !== undefined && b.endNum !== undefined) {
          const valEl = document.getElementById(b.valId);
          if (valEl) {
            const cur = b.startNum + (b.endNum - b.startNum) * p;
            valEl.textContent = cur.toFixed(b.decimals) + b.unit;
          }
        }
      });

      if (card.hasChips) {
        const chipsEl = document.getElementById(card.id + '-chips');
        if (chipsEl) {
          chipsEl.style.opacity = String(0.35 + 0.65 * easeOutCubic((t - (spotStart + 0.55)) / 0.35));
        }
      }
      if (card.hasOk) {
        const okEl = document.getElementById(card.id + '-ok');
        if (okEl) {
          okEl.style.opacity = String(0.25 + 0.75 * easeOutCubic((t - (spotStart + 0.85)) / 0.35));
        }
      }
      if (card.hasNote) {
        const noteEl = document.getElementById(card.id + '-note');
        if (noteEl) {
          noteEl.style.opacity = String(0.35 + 0.65 * easeOutCubic((t - (spotStart + 0.90)) / 0.35));
        }
      }
    } else if (card.type === 'memory') {
      if (card.bar) {
        const b = card.bar;
        const p = easeOutCubic((t - spotStart) / (b.animDur || 0.85));
        const barEl = document.getElementById(b.barId);
        if (barEl) {
          const pct = b.startPct + (b.endPct - b.startPct) * p;
          barEl.style.width = pct.toFixed(1) + '%';
        }
        if (b.startNum !== undefined && b.endNum !== undefined) {
          const valEl = document.getElementById(b.valId);
          if (valEl) {
            const cur = b.startNum + (b.endNum - b.startNum) * p;
            valEl.textContent = cur.toFixed(b.decimals) + b.unit;
          }
        }
      }
      if (card.hasStats) {
        const statsEl = document.getElementById(card.id + '-stats');
        if (statsEl) {
          statsEl.style.opacity = String(0.35 + 0.65 * easeOutCubic((t - (spotStart + 0.55)) / 0.35));
        }
      }
      if (card.hasBanner) {
        const bannerEl = document.getElementById(card.id + '-banner');
        if (bannerEl) {
          bannerEl.style.opacity = String(0.30 + 0.70 * easeOutCubic((t - (spotStart + 0.85)) / 0.35));
        }
      }
    } else if (card.type === 'checklist') {
      for (let i = 0; i < card.itemCount; i += 1) {
        const itemEl = document.getElementById(card.id + '-fix-' + i);
        if (!itemEl) continue;
        const start = spotStart + i * 0.34;
        const fp = easeOutCubic((t - start) / 0.30);
        itemEl.style.opacity = String(0.25 + 0.75 * fp);
        itemEl.classList.toggle('checked', t >= start + 0.16);
      }
    }
  });

  const cmdFull = CFG.footer.command;
  const typeStart = CFG.footer.typingWindow[0];
  const typeEnd = CFG.footer.typingWindow[1];
  const typeSpan = Math.max(0.1, typeEnd - typeStart);
  const cp = clamp((t - typeStart) / typeSpan, 0, 1);
  const shown = t < 0.10 ? 0 : Math.max(1, Math.round(cmdFull.length * cp));
  document.getElementById('cmdTyped').textContent = cmdFull.slice(0, t >= typeEnd + 0.05 ? cmdFull.length : shown);
  document.getElementById('cmdCursor').style.opacity =
    t >= CFG.footer.cursorStopSec ? '0' : (Math.floor(t * 2.5) % 2 === 0 ? '1' : '0.15');
};
</script>
</body>
</html>`;
}

function resolveOutputPath(outPath) {
  return path.isAbsolute(outPath) ? outPath : path.resolve(REPO_ROOT, outPath);
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const configPath = args.config
    ? path.resolve(process.cwd(), args.config)
    : findLatestCardConfig();

  if (!fs.existsSync(configPath)) {
    throw new Error(`Config file not found: ${configPath}`);
  }

  const rawCfg = JSON.parse(fs.readFileSync(configPath, 'utf8'));
  const cfg = normalizeConfig(rawCfg, args);

  const outGif = resolveOutputPath(args.outGif || cfg.outputGif);
  const outMp4 = resolveOutputPath(args.outMp4 || cfg.outputMp4);

  const chrome = resolveChrome();
  const ffmpeg = resolveFfmpeg();

  const workRoot = fs.realpathSync(
    fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'phollama-card-')),
  );
  const chromeProfile = path.join(workRoot, 'profile');
  const htmlPath = path.join(workRoot, 'card.html');
  fs.mkdirSync(chromeProfile, { recursive: true, mode: 0o700 });
  fs.writeFileSync(htmlPath, buildHtml(cfg), 'utf8');

  const chromeChild = spawn(
    chrome,
    [
      '--headless=new',
      '--disable-gpu',
      '--no-sandbox',
      '--disable-dev-shm-usage',
      '--remote-debugging-port=0',
      `--window-size=${cfg.width},${cfg.height}`,
      '--hide-scrollbars',
      `--user-data-dir=${chromeProfile}`,
      'about:blank',
    ],
    { stdio: ['ignore', 'ignore', 'pipe'] },
  );
  chromeChild.stderr.setEncoding('utf8');

  let cdp;
  try {
    const port = await waitForDevToolsPort(chromeChild.stderr);
    const targetsRes = await fetch(`http://127.0.0.1:${port}/json/list`);
    const targets = await targetsRes.json();
    const pageTarget = targets.find((t) => t.type === 'page' && t.webSocketDebuggerUrl) || targets[0];
    if (!pageTarget?.webSocketDebuggerUrl) throw new Error('No Chrome page target found');

    cdp = await connectCdp(pageTarget.webSocketDebuggerUrl);
    await cdp.call('Page.enable');
    await cdp.call('Emulation.setDeviceMetricsOverride', {
      width: cfg.width,
      height: cfg.height,
      deviceScaleFactor: cfg.scale,
      mobile: false,
    });
    await cdp.call('Page.navigate', { url: pathToFileURL(htmlPath).href });

    for (let i = 0; i < 60; i += 1) {
      const r = await cdp.call('Runtime.evaluate', {
        expression: 'typeof window.__renderFrame === "function"',
        returnByValue: true,
      });
      if (r?.result?.value === true) break;
      await new Promise((res) => setTimeout(res, 50));
    }

    console.log(
      `[announce-card] Config: ${path.relative(REPO_ROOT, configPath)} | Capturing ${cfg.totalFrames} frames (${cfg.width}x${cfg.height} @ ${cfg.scale}x)...`,
    );
    for (let f = 0; f < cfg.totalFrames; f += 1) {
      await cdp.call('Runtime.evaluate', {
        expression: `window.__renderFrame(${f})`,
        returnByValue: true,
      });
      const shot = await cdp.call('Page.captureScreenshot', { format: 'png' });
      const framePath = path.join(workRoot, `frame_${String(f).padStart(4, '0')}.png`);
      fs.writeFileSync(framePath, Buffer.from(shot.data, 'base64'));
    }

    const pattern = path.join(workRoot, 'frame_%04d.png');
    const palette = path.join(workRoot, 'palette.png');

    if (!args.noMp4) {
      fs.mkdirSync(path.dirname(outMp4), { recursive: true });
      const mp4Res = spawnSync(
        ffmpeg,
        [
          '-y',
          '-framerate', String(cfg.fps),
          '-i', pattern,
          '-vf', `scale=${cfg.width}:${cfg.height}:flags=lanczos`,
          '-c:v', 'libx264',
          '-pix_fmt', 'yuv420p',
          '-crf', '16',
          '-preset', 'medium',
          '-movflags', '+faststart',
          outMp4,
        ],
        { stdio: 'pipe', encoding: 'utf8' },
      );
      if (mp4Res.status !== 0) throw new Error(`ffmpeg mp4 failed:\n${mp4Res.stderr}`);
      const mp4Mb = (fs.statSync(outMp4).size / 1048576).toFixed(2);
      console.log(`[announce-card] Wrote ${outMp4} (${mp4Mb} MiB)`);
    }

    fs.mkdirSync(path.dirname(outGif), { recursive: true });
    const palRes = spawnSync(
      ffmpeg,
      [
        '-y',
        '-framerate', String(cfg.fps),
        '-i', pattern,
        '-vf', `scale=${cfg.width}:${cfg.height}:flags=lanczos,palettegen=max_colors=256:stats_mode=diff`,
        palette,
      ],
      { stdio: 'pipe', encoding: 'utf8' },
    );
    if (palRes.status !== 0) throw new Error(`ffmpeg palettegen failed:\n${palRes.stderr}`);

    const gifRes = spawnSync(
      ffmpeg,
      [
        '-y',
        '-framerate', String(cfg.fps),
        '-i', pattern,
        '-i', palette,
        '-lavfi', `scale=${cfg.width}:${cfg.height}:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle`,
        '-loop', '0',
        outGif,
      ],
      { stdio: 'pipe', encoding: 'utf8' },
    );
    if (gifRes.status !== 0) throw new Error(`ffmpeg gif failed:\n${gifRes.stderr}`);

    const gifMb = (fs.statSync(outGif).size / 1048576).toFixed(2);
    console.log(`[announce-card] Wrote ${outGif} (${gifMb} MiB)`);
  } finally {
    if (cdp) cdp.close();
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
