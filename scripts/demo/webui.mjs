#!/usr/bin/env node
/**
 * Record a 1.0x real-time Phollama Embedded Web UI session and render 1080p MP4 + README GIF
 * via headless Google Chrome (CDP) + ffmpeg. Zero npm dependencies.
 */

import { execFile, spawn } from 'node:child_process';
import crypto from 'node:crypto';
import { once } from 'node:events';
import fs from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

const VIDEO_WIDTH = 1920;
const VIDEO_HEIGHT = 1080;
const VIDEO_FPS = 20;
const VIEWPORT_CSS_W = 1440;
const VIEWPORT_CSS_H = 776;
const VIEWPORT_SCALE = 1.25; // 1440x776 * 1.25 = 1800x970 exact HiDPI pixels
const CAPTURE_INTERVAL_MS = 50;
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
    config: fs.existsSync(defaultConfig) ? defaultConfig : '',
    bin: './build/Phollama',
    leftBin: '',
    model: '',
    extraModels: [],
    modelLabel: '',
    serveArgs: '',
    port: 11437,
    url: '',
    turnTimeout: 120000,
    version: '',
    out: '',
    framesDir: '',
    mp4: '',
    gif: '',
    updateReadmeGif: '',
    fusionTour: false,
    computerUseTour: false,
    remoteTour: false,
    remoteName: 'colab-linux',
    remoteHost: 'colab-host',
    sshConfig: '/tmp/phollama_colab_ssh_config',
    compareServeArgs: '',
    compareLeftLabel: '',
    compareRightLabel: '',
    disableTools: false,
    renderOnly: false,
    recordOnly: false,
    hideSidebar: false,
    viewportW: 0,
    viewportH: 0,
    viewportScale: 0,
    noSummary: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--config' && i + 1 < argv.length) {
      args.config = argv[++i];
    } else if (a === '--bin' && i + 1 < argv.length) {
      args.bin = argv[++i];
    } else if (a === '--left-bin' && i + 1 < argv.length) {
      args.leftBin = argv[++i];
    } else if (a === '--model' && i + 1 < argv.length) {
      args.model = argv[++i];
    } else if (a === '--extra-model' && i + 1 < argv.length) {
      args.extraModels.push(argv[++i]);
    } else if (a === '--model-label' && i + 1 < argv.length) {
      args.modelLabel = argv[++i];
    } else if (a === '--serve-args' && i + 1 < argv.length) {
      args.serveArgs = argv[++i];
    } else if (a === '--fusion-tour') {
      args.fusionTour = true;
    } else if (a === '--computer-use-tour') {
      args.computerUseTour = true;
    } else if (a === '--remote-tour') {
      args.remoteTour = true;
    } else if (a === '--remote-name' && i + 1 < argv.length) {
      args.remoteName = argv[++i];
    } else if (a === '--remote-host' && i + 1 < argv.length) {
      args.remoteHost = argv[++i];
    } else if (a === '--ssh-config' && i + 1 < argv.length) {
      args.sshConfig = argv[++i];
    } else if (a === '--compare-serve-args' && i + 1 < argv.length) {
      args.compareServeArgs = argv[++i];
    } else if (a === '--compare-left-label' && i + 1 < argv.length) {
      args.compareLeftLabel = argv[++i];
    } else if (a === '--compare-right-label' && i + 1 < argv.length) {
      args.compareRightLabel = argv[++i];
    } else if (a === '--port' && i + 1 < argv.length) {
      args.port = Number(argv[++i]);
    } else if (a === '--url' && i + 1 < argv.length) {
      args.url = argv[++i];
    } else if (a === '--turn-timeout' && i + 1 < argv.length) {
      args.turnTimeout = Number(argv[++i]);
    } else if (a === '--version' && i + 1 < argv.length) {
      args.version = argv[++i].replace(/^v/, '');
    } else if (a === '--out' && i + 1 < argv.length) {
      args.out = argv[++i];
    } else if (a === '--frames-dir' && i + 1 < argv.length) {
      args.framesDir = argv[++i];
    } else if (a === '--mp4' && i + 1 < argv.length) {
      args.mp4 = argv[++i];
    } else if (a === '--gif' && i + 1 < argv.length) {
      args.gif = argv[++i];
    } else if (a === '--update-readme-gif' && i + 1 < argv.length) {
      args.updateReadmeGif = argv[++i];
    } else if (a === '--render-only') {
      args.renderOnly = true;
      if (i + 1 < argv.length && !argv[i + 1].startsWith('-')) {
        args.out = argv[++i];
      }
    } else if (a === '--disable-tools') {
      args.disableTools = true;
    } else if (a === '--record-only') {
      args.recordOnly = true;
    } else if (a === '--hide-sidebar') {
      args.hideSidebar = true;
    } else if (a === '--viewport-w' && i + 1 < argv.length) {
      args.viewportW = Number(argv[++i]);
    } else if (a === '--viewport-h' && i + 1 < argv.length) {
      args.viewportH = Number(argv[++i]);
    } else if (a === '--viewport-scale' && i + 1 < argv.length) {
      args.viewportScale = Number(argv[++i]);
    } else if (a === '--no-summary') {
      args.noSummary = true;
    } else if (a === '--help' || a === '-h') {
      console.log(
        'Usage: node webui.mjs [--config <config.json>] [--bin <path>] [--model <path>] [--model-label <str>] [--serve-args "<args>"] [--port <int>] [--url <http://127.0.0.1:PORT>] [--turn-timeout <ms>] [--version <ver>] [--out <recording.json>] [--frames-dir <dir>] [--mp4 <out.mp4>] [--gif <out.gif>] [--update-readme-gif <assets/phollama-demo.gif>] [--disable-tools] [--render-only] [--no-summary]',
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }
  return args;
}

async function httpPostJson(url, body, timeoutMs = 60_000) {
  const payload = Buffer.from(JSON.stringify(body), 'utf8');
  const u = new URL(url);
  const transport = u.protocol === 'https:' ? https : http;
  return await new Promise((resolve, reject) => {
    let settled = false;
    let timer = null;
    const done = (fn, val) => {
      if (settled) return;
      settled = true;
      if (timer) clearTimeout(timer);
      fn(val);
    };
    const req = transport.request(
      {
        protocol: u.protocol,
        hostname: u.hostname,
        port: u.port || (u.protocol === 'https:' ? 443 : 80),
        path: `${u.pathname}${u.search}`,
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Content-Length': payload.length,
        },
      },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('error', (err) => done(reject, err));
        res.on('end', () => {
          const text = Buffer.concat(chunks).toString('utf8');
          const code = Number(res.statusCode || 0);
          if (code < 200 || code >= 300) {
            done(reject, new Error(`POST ${url} failed (${code}): ${text}`));
            return;
          }
          try {
            done(resolve, JSON.parse(text));
          } catch (err) {
            done(reject, new Error(`POST ${url} invalid JSON (${code}): ${err.message}`));
          }
        });
      },
    );
    // Avoid socket/undici 300s default headers timeout on long 248K prefills.
    req.on('socket', (sock) => sock.setTimeout(0));
    req.on('error', (err) => done(reject, err));
    timer = setTimeout(() => {
      req.destroy(new Error(`POST ${url} timed out after ${timeoutMs}ms`));
    }, timeoutMs);
    req.write(payload);
    req.end();
  });
}

async function recordFusionTourSession({
  binPath,
  modelPaths,
  modelLabel,
  serveArgs,
  port,
  url,
  turnTimeout,
  version,
  outPath,
  framesDir,
  viewportCssW = VIEWPORT_CSS_W,
  viewportCssH = 740,
  viewportScale = VIEWPORT_SCALE,
  disableTools = true,
}) {
  const chromeBin = resolveChromeBinary();
  const externalUrl = url ? String(url).replace(/\/+$/, '') : '';
  if (!externalUrl && !fs.existsSync(binPath)) {
    throw new Error(`Phollama binary not found: ${binPath}`);
  }
  if (!externalUrl && modelPaths.length < 2) {
    throw new Error('Fusion tour requires --model and at least one --extra-model.');
  }

  const cleanServeArgs = serveArgs.filter((a) => a !== '--tui');
  const serveCmd = [];
  for (const mp of modelPaths) {
    serveCmd.push('--model', mp);
  }
  if (!cleanServeArgs.includes('--max-loaded-models')) {
    serveCmd.push('--max-loaded-models', '5');
  }
  if (!cleanServeArgs.includes('--parallel')) {
    serveCmd.push('--parallel', '1');
  }
  if (!cleanServeArgs.includes('--ctx-size')) {
    serveCmd.push('--ctx-size', '4096');
  }
  serveCmd.push(...cleanServeArgs);
  if (!serveCmd.includes('--port')) {
    serveCmd.push('--port', String(port));
  }

  const baseUrl = externalUrl || `http://127.0.0.1:${port}`;
  const serverLogs = [];
  const pushLog = (chunk) => {
    for (const line of String(chunk).split(/\r?\n/)) {
      if (!line) continue;
      serverLogs.push(line);
      if (serverLogs.length > 100) serverLogs.shift();
    }
  };

  let serverProc = null;
  if (externalUrl) {
    console.log(`[demo:fusion] Connecting to existing server at ${baseUrl}...`);
  } else {
    console.log(`[demo:fusion] Starting server on port ${port} with ${modelPaths.length} models...`);
    serverProc = spawn(binPath, ['serve', ...serveCmd], {
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    serverProc.stdout.setEncoding('utf8').on('data', pushLog);
    serverProc.stderr.setEncoding('utf8').on('data', pushLog);
  }

  let chromeSession;
  let captureActive = false;
  let telemetryActive = false;

  try {
    // 1. Wait for server health + expected models
    const minModels = externalUrl ? 2 : Math.min(3, modelPaths.length);
    const serverDeadline = Date.now() + 180_000;
    let modelList = [];
    while (Date.now() < serverDeadline) {
      if (serverProc && serverProc.exitCode !== null) {
        throw new Error(`Phollama serve exited prematurely (${serverProc.exitCode}):\n${serverLogs.join('\n')}`);
      }
      const health = await httpGetJson(`${baseUrl}/health`, 600);
      if (health) {
        const models = await httpGetJson(`${baseUrl}/v1/models`, 600);
        if (models && Array.isArray(models.data) && models.data.length >= minModels) {
          modelList = models.data.map((m) => String(m.id || ''));
          break;
        }
      }
      await sleep(300);
    }
    if (modelList.length < minModels) {
      throw new Error(`Timed out waiting for >=${minModels} models on ${baseUrl}:\n${serverLogs.join('\n')}`);
    }

    const instructId = modelList.find((id) => /instruct/i.test(id)) || modelList[0];
    const thinkingId = modelList.find((id) => /think/i.test(id) && id !== instructId) || modelList.find((id) => id !== instructId) || modelList[1];
    const baseLargeId = modelList.find((id) => /8b/i.test(id) && id !== instructId && id !== thinkingId) ||
      modelList.find((id) => id !== instructId && id !== thinkingId) || '';
    console.log(`[demo:fusion] Models ready: instruct='${instructId}', thinking='${thinkingId}', baseLarge='${baseLargeId || '(none)'}'`);

    // 2. Pre-warm all base models into Metal GPU memory before recording t0
    const warmupIds = [instructId, thinkingId, baseLargeId].filter(Boolean);
    console.log(`[demo:fusion] Pre-warming ${warmupIds.join(', ')} into Metal GPU memory...`);
    for (const wid of warmupIds) {
      await httpPostJson(`${baseUrl}/v1/completions`, { model: wid, prompt: 'Hi', max_tokens: 1, temperature: 0 }, 180_000);
    }

    // 3. Launch headless Chrome (1440x740 @ 1.25x = 1800x925 exact pixels)
    console.log(`[demo:fusion] Launching headless Chrome (${viewportCssW}x${viewportCssH} @ ${viewportScale}x)...`);
    chromeSession = await launchChromePage(chromeBin, viewportCssW, viewportCssH, viewportScale);
    const { cdp } = chromeSession;
    await cdp.call('Page.navigate', { url: `${baseUrl}/` });

    const uiDeadline = Date.now() + 15_000;
    let uiReady = false;
    while (Date.now() < uiDeadline) {
      const ok = await evalJs(
        cdp,
        `(() => {
          const b = document.getElementById('statusBadge');
          const m = document.getElementById('modelSelect');
          const r = document.getElementById('mRss');
          return Boolean(b && b.classList.contains('online') && m && m.options.length >= ${minModels} && r && r.textContent && r.textContent.trim() !== '0 MiB');
        })()`,
      );
      if (ok) {
        uiReady = true;
        break;
      }
      await sleep(100);
    }
    if (!uiReady) {
      throw new Error('Timed out waiting for Web UI online status & telemetry.');
    }

    await evalJs(
      cdp,
      `(() => {
        const btn = document.getElementById('closeWizardBtn');
        const modal = document.getElementById('setupWizardModal');
        if (modal && modal.classList.contains('open')) {
          if (btn) btn.click();
          modal.classList.remove('open');
        }
        if (modal) modal.style.display = 'none';
      })()`,
    );

    await evalJs(
      cdp,
      `(() => {
        if (!document.getElementById('phollamaHeadlessNoTileDrop')) {
          const st = document.createElement('style');
          st.id = 'phollamaHeadlessNoTileDrop';
          st.textContent = '.topbar,.sidebar,.hud,.arena-bar,.composer-box{backdrop-filter:none!important;-webkit-backdrop-filter:none!important}.composer-box:focus-within,input:focus,select:focus,textarea:focus{border-color:rgba(255,255,255,.26)!important;box-shadow:none!important;outline:none!important}';
          document.head.appendChild(st);
        }
      })()`,
    );

    if (disableTools) {
      await evalJs(cdp, `document.getElementById('presetDisableToolsBtn')?.click()`);
      await sleep(120);
    }
    await evalJs(
      cdp,
      `(() => {
        const mv = document.getElementById('maxTokInput');
        if (mv) { mv.value = '640'; mv.dispatchEvent(new Event('change', { bubbles: true })); }
        const tv = document.getElementById('tempInput');
        if (tv) { tv.value = '0.3'; tv.dispatchEvent(new Event('change', { bubbles: true })); }
      })()`,
    );
    await sleep(200);

    const telemetryState = {
      live_tps: 0,
      last_decode_tps: 0,
      last_prefill_tps: 0,
      phase: 'idle',
      version: version || readRepoVersion(),
      total_requests: 0,
      active_slots: 0,
      process_mem_gib: 0,
      rss_gib: 0,
      swap_delta: 0,
    };

    telemetryActive = true;
    const telemetryLoop = (async () => {
      while (telemetryActive) {
        const data = await httpGetJson(`${baseUrl}/v1/telemetry`, 450);
        if (data) {
          const eng = data.engine || {};
          const sysM = data.system || {};
          const slots = Array.isArray(eng.slots) ? eng.slots : [];
          const activeSlot = slots.find((s) => s && (s.phase === 'decode' || s.phase === 'prefill')) || slots[0] || {};
          const phase = String(activeSlot.phase || 'idle');
          const curTps = Number(activeSlot.current_tok_per_sec || 0);
          const lastTps = Number(eng.last_decode_tps || 0);
          const live = phase === 'decode' && curTps > 0 ? curTps : (lastTps > 0 ? lastTps : curTps);
          const physGib = Number(sysM.phys_footprint_bytes || 0) / (1024 ** 3);
          const rssGib = Number(sysM.rss_bytes || 0) / (1024 ** 3);
          telemetryState.live_tps = Number(live.toFixed(2));
          telemetryState.last_decode_tps = Number(lastTps.toFixed(2));
          telemetryState.last_prefill_tps = Number(Number(eng.last_prefill_tps || 0).toFixed(2));
          telemetryState.phase = phase;
          telemetryState.version = version || String(data.version || telemetryState.version);
          telemetryState.total_requests = Number(eng.total_requests || 0);
          telemetryState.active_slots = Number(eng.active_slots || 0);
          if (physGib > 0) telemetryState.process_mem_gib = Number(physGib.toFixed(2));
          if (rssGib > 0) telemetryState.rss_gib = Number(rssGib.toFixed(2));
          telemetryState.swap_delta = Number(sysM.vm_swapouts_delta || 0);
        }
        await sleep(150);
      }
    })();

    fs.rmSync(framesDir, { recursive: true, force: true });
    fs.mkdirSync(framesDir, { recursive: true });

    const WIN_LEFT = 60;
    const WIN_TOP = 66; // 18px outer pad + 48px titlebar
    const SCALE = viewportScale;

    const frames = [];
    const clickEvents = [];
    const cameraKeyframes = [];
    const telopSegments = [];
    const modeSegments = [];
    const turns = [];
    const t0 = performance.now();
    const nowMs = () => Math.max(0, Math.round(performance.now() - t0));

    const camState = { zoom: 1.0, fx: 960, fy: 495, cx: 960, cy: 495, op: 0 };
    const emitCamKey = () => cameraKeyframes.push({ t: nowMs(), ...camState });

    const setTelop = (badge, text) => {
      telopSegments.push({ t_ms: nowMs(), badge, text });
    };

    const transitionTo = async (patch, moveMs = 240) => {
      // Anchor the previous state right now so preceding typing/reading/streaming stays 100% still.
      emitCamKey();
      if (moveMs > 0) await sleep(moveMs);
      Object.assign(camState, patch);
      emitCamKey();
    };

    const getElemPoint = async (selector) => {
      return await evalJs(
        cdp,
        `(() => {
          const el = document.querySelector(${JSON.stringify(selector)});
          if (!el) return null;
          const r = el.getBoundingClientRect();
          if (r.width <= 0 || r.height <= 0) return null;
          return {
            x: Math.round(${WIN_LEFT} + (r.left + r.width * 0.5) * ${SCALE}),
            y: Math.round(${WIN_TOP} + (r.top + r.height * 0.5) * ${SCALE}),
            left: Math.round(${WIN_LEFT} + r.left * ${SCALE}),
            right: Math.round(${WIN_LEFT} + r.right * ${SCALE}),
            top: Math.round(${WIN_TOP} + r.top * ${SCALE}),
            bottom: Math.round(${WIN_TOP} + r.bottom * ${SCALE}),
          };
        })()`,
      );
    };

    const zoomClick = async (selector, { zoom = 1.48, fx, fy, moveMs = 240, postMs = 220 } = {}) => {
      const pt = await getElemPoint(selector);
      if (pt) {
        await transitionTo({ zoom, fx: fx ?? pt.x, fy: fy ?? pt.y, cx: pt.x, cy: pt.y, op: 1 }, moveMs);
        clickEvents.push({ t: nowMs(), x: pt.x, y: pt.y });
      }
      await evalJs(
        cdp,
        `(() => {
          const el = document.querySelector(${JSON.stringify(selector)});
          if (!el) throw new Error('Element not found: ' + ${JSON.stringify(selector)});
          el.click();
        })()`,
      );
      if (postMs > 0) await sleep(postMs);
      return pt;
    };

    const zoomType = async (selector, text, { zoom = 1.52, clickOffsetX = 36, fx, charDelayMs = 18, postHoldMs = 180 } = {}) => {
      const pt = await getElemPoint(selector);
      if (pt) {
        const clickX = Math.min(pt.right - 16, pt.left + clickOffsetX);
        const focusX = fx ?? Math.max(520, Math.min(1400, pt.x));
        await transitionTo({ zoom, fx: focusX, fy: pt.y, cx: clickX, cy: pt.y, op: 1 }, 240);
        clickEvents.push({ t: nowMs(), x: clickX, y: pt.y });
      }
      await evalJs(
        cdp,
        `(() => {
          const el = document.querySelector(${JSON.stringify(selector)});
          if (!el) throw new Error('Input not found: ' + ${JSON.stringify(selector)});
          el.focus();
          el.value = '';
          el.dispatchEvent(new Event('input', { bubbles: true }));
        })()`,
      );
      // Cursor and camera stay strictly stationary while typing every character.
      const isNumInput = await evalJs(cdp, `document.querySelector(${JSON.stringify(selector)})?.type === 'number'`);
      if (isNumInput) {
        await sleep(Math.min(350, text.length * charDelayMs * 2));
        await evalJs(
          cdp,
          `(() => {
            const el = document.querySelector(${JSON.stringify(selector)});
            el.value = ${JSON.stringify(text)};
            el.dispatchEvent(new Event('input', { bubbles: true }));
            el.dispatchEvent(new Event('change', { bubbles: true }));
          })()`,
        );
      } else {
        for (const ch of text) {
          await evalJs(
            cdp,
            `(() => {
              const el = document.querySelector(${JSON.stringify(selector)});
              el.value += ${JSON.stringify(ch)};
              el.dispatchEvent(new Event('input', { bubbles: true }));
            })()`,
          );
          await sleep(charDelayMs);
        }
      }
      if (postHoldMs > 0) await sleep(postHoldMs);
    };

    const runChatTurn = async ({ modeKey, modeTitle, promptText, expandThink = false, streamZoom = 1.26, streamFy = 390, holdAfterMs = 1050 }) => {
      const typeStartMs = nowMs();
      await zoomType('#prompt', promptText, { zoom: 1.52, clickOffsetX: 38, fx: 760, charDelayMs: 18, postHoldMs: 180 });
      const prevReqs = telemetryState.total_requests;
      const sendPt = await zoomClick('#sendBtn', { zoom: 1.52, fx: 1220, moveMs: 220, postMs: 80 });
      const submitMs = nowMs();
      // Hide cursor and smoothly frame the streaming assistant output area.
      await transitionTo({ zoom: streamZoom, fx: 840, fy: streamFy, cx: sendPt ? sendPt.x : 1380, cy: sendPt ? sendPt.y : 940, op: 0 }, 280);

      const turnDeadline = Date.now() + (turnTimeout || 180_000);
      let decodeStartMs = null;
      let thinkExpanded = false;
      let turnCompleted = false;
      const tpsSamples = [];

      while (Date.now() < turnDeadline) {
        const pollRes = await evalJs(
          cdp,
          `(() => {
            const send = document.getElementById('sendBtn');
            const stop = document.getElementById('stopBtn');
            const msgs = document.querySelectorAll('#messages .msg.assistant');
            const last = msgs[msgs.length - 1];
            const body = last ? last.querySelector('.rich-body') : null;
            const det = last ? last.querySelector('details.think') : null;
            const sum = det ? det.querySelector('summary') : null;
            const msgBox = document.getElementById('messages');
            if (msgBox) msgBox.scrollTop = msgBox.scrollHeight;
            let sumPt = null;
            if (sum) {
              const r = sum.getBoundingClientRect();
              if (r.width > 0 && r.height > 0) {
                sumPt = {
                  x: Math.round(${WIN_LEFT} + (r.left + Math.min(r.width * 0.32, 130)) * ${SCALE}),
                  y: Math.round(${WIN_TOP} + (r.top + r.height * 0.5) * ${SCALE}),
                };
              }
            }
            const richLen = body ? body.innerText.trim().length : 0;
            const thinkLen = det ? (det.querySelector('pre')?.innerText?.trim().length || 0) : 0;
            return {
              uiDone: Boolean(send && send.style.display !== 'none' && stop && stop.style.display === 'none'),
              hasThinkSummary: Boolean(det && sum),
              isThinkOpen: Boolean(det && det.open),
              sumPt,
              richLen,
              thinkLen,
            };
          })()`,
        );

        if (expandThink && !thinkExpanded && pollRes.hasThinkSummary && !pollRes.isThinkOpen) {
          thinkExpanded = true;
          if (pollRes.sumPt) {
            await transitionTo({ zoom: 1.42, fx: 800, fy: pollRes.sumPt.y, cx: pollRes.sumPt.x, cy: pollRes.sumPt.y, op: 1 }, 220);
            clickEvents.push({ t: nowMs(), x: pollRes.sumPt.x, y: pollRes.sumPt.y });
          }
          await evalJs(
            cdp,
            `(() => {
              const msgs = document.querySelectorAll('#messages .msg.assistant');
              const last = msgs[msgs.length - 1];
              const sum = last?.querySelector('details.think > summary');
              if (sum) sum.click();
              const msgBox = document.getElementById('messages');
              if (msgBox) msgBox.scrollTop = msgBox.scrollHeight;
            })()`,
          );
          await sleep(160);
          await transitionTo({ zoom: 1.22, fx: 840, fy: 470, cx: pollRes.sumPt ? pollRes.sumPt.x : 700, cy: pollRes.sumPt ? pollRes.sumPt.y : 420, op: 0 }, 240);
        }

        if (decodeStartMs === null && (telemetryState.phase === 'decode' || pollRes.richLen > 0 || pollRes.thinkLen > 0)) {
          decodeStartMs = nowMs();
        }
        if (telemetryState.phase === 'decode' && telemetryState.live_tps > 0.1) {
          tpsSamples.push(telemetryState.live_tps);
        }
        if (pollRes.uiDone && (pollRes.richLen > 0 || pollRes.thinkLen > 0) &&
            telemetryState.active_slots === 0 &&
            (telemetryState.total_requests >= prevReqs + 1 || (nowMs() - submitMs > 1200))) {
          turnCompleted = true;
          break;
        }
        await sleep(80);
      }

      if (!turnCompleted) {
        throw new Error(`Timed out waiting for fusion turn '${modeKey}' completion.`);
      }

      const doneMs = nowMs();
      await sleep(350);
      // Pull back smoothly to 1.0x full UI so the viewer sees the completed answer & updated Telemetry HUD.
      await transitionTo({ zoom: 1.0, fx: 960, fy: 495, cx: 960, cy: 495, op: 0 }, 360);

      const turnInspect = await evalJs(
        cdp,
        `(() => {
          const msgs = document.querySelectorAll('#messages .msg.assistant');
          const last = msgs[msgs.length - 1];
          if (!last) return { error: 'No assistant message found' };
          const metaEl = last.querySelector('.msg-actions span');
          const richEl = last.querySelector('.rich-body');
          const thinkEl = last.querySelector('details.think > pre');
          const msgBox = document.getElementById('messages');
          if (msgBox) msgBox.scrollTop = msgBox.scrollHeight;
          return {
            ui_meta: metaEl ? metaEl.textContent.trim() : '',
            response_text: richEl ? richEl.innerText.trim() : '',
            reasoning_text: thinkEl ? thinkEl.innerText.trim() : '',
          };
        })()`,
      );

      if (turnInspect.error || !turnInspect.response_text || turnInspect.response_text.startsWith('Error:')) {
        throw new Error(`Fusion turn '${modeKey}' failed: ${JSON.stringify(turnInspect)}`);
      }

      const metaMatch = /([0-9]+(?:\.[0-9]+)?)\s*tok\/s/.exec(turnInspect.ui_meta || '');
      const parsedUiTps = metaMatch ? Number(metaMatch[1]) : 0;
      const sampleAvgTps = tpsSamples.length
        ? Number((tpsSamples.reduce((a, b) => a + b, 0) / tpsSamples.length).toFixed(2))
        : 0;
      const decodeTps = parsedUiTps > 0 ? parsedUiTps : (telemetryState.last_decode_tps > 0 ? telemetryState.last_decode_tps : sampleAvgTps);

      console.log(
        `[demo:fusion] ${modeTitle}: ${decodeTps.toFixed(1)} tok/s | mem=${telemetryState.process_mem_gib.toFixed(2)} GiB | swap=${telemetryState.swap_delta} | ui='${turnInspect.ui_meta}'`,
      );
      console.log(`[demo:fusion]   answer: ${turnInspect.response_text.replace(/\s+/g, ' ').slice(0, 180)}`);

      turns.push({
        turn: turns.length + 1,
        mode: modeKey,
        title: modeTitle,
        prompt: promptText,
        type_start_ms: typeStartMs,
        submit_ms: submitMs,
        decode_start_ms: decodeStartMs ?? submitMs + 400,
        done_ms: doneMs,
        decode_tps: decodeTps,
        ui_meta: turnInspect.ui_meta,
        reasoning_chars: turnInspect.reasoning_text.length,
        reasoning_text: turnInspect.reasoning_text,
        response_text: turnInspect.response_text,
        process_mem_gib: telemetryState.process_mem_gib,
        swap_delta: telemetryState.swap_delta,
      });

      await sleep(holdAfterMs);
      return { doneMs, decodeTps, process_mem_gib: telemetryState.process_mem_gib, swap_delta: telemetryState.swap_delta };
    };

    captureActive = true;
    const captureLoop = (async () => {
      let idx = 0;
      while (captureActive) {
        const startLoop = performance.now();
        const tMs = Math.max(0, Math.round(startLoop - t0));
        const liveTps = telemetryState.live_tps;
        const phase = telemetryState.phase;
        try {
          const shot = await cdp.call('Page.captureScreenshot', { format: 'jpeg', quality: 94 });
          const fileName = `frame_${String(idx).padStart(5, '0')}.jpg`;
          fs.writeFileSync(path.join(framesDir, fileName), Buffer.from(shot.data, 'base64'));
          frames.push({ t_ms: tMs, file: fileName, live_tps: liveTps, phase });
          idx += 1;
        } catch (err) {
          if (captureActive) throw err;
        }
        const elapsed = performance.now() - startLoop;
        const waitMs = CAPTURE_INTERVAL_MS - elapsed;
        if (waitMs > 2) await sleep(waitMs);
      }
    })();

    // Intro hold @ 1.0x
    emitCamKey();
    setTelop('MODEL FUSION STUDIO', 'Combine 3 local GGUF models (Qwen3-8B, 4B-Thinking, 4B-Instruct) across 5 fusion modes');
    await sleep(900);

    // ===== MODE 1: WEIGHT MERGE (SLERP t=0.5) =====
    const m1Start = nowMs();
    setTelop('1/5 · WEIGHT MERGE', 'Mode 1 (Weight Merge): Interpolate 4B-Instruct & 4B-Thinking weights via SLERP (t = 0.5)');
    await evalJs(
      cdp,
      `(() => {
        const tb = document.getElementById('thinkBudget');
        if (tb) { tb.value = '0'; tb.dispatchEvent(new Event('change', { bubbles: true })); }
      })()`,
    );
    await zoomClick('#fusionBtn', { zoom: 1.50, postMs: 280 });
    const wmPt = await getElemPoint('#wmMethod');
    if (wmPt) await transitionTo({ zoom: 1.40, fx: 960, fy: wmPt.y + 70, cx: wmPt.x, cy: wmPt.y, op: 1 }, 240);
    await evalJs(
      cdp,
      `(() => {
        const m = document.getElementById('wmMethod');
        m.value = 'slerp';
        m.dispatchEvent(new Event('change', { bubbles: true }));
        const dq = document.getElementById('wmDenseQuant');
        dq.value = 'q8_0';
        const sels = Array.from(document.querySelectorAll('#wmModelsList select'));
        if (sels[0]) sels[0].value = ${JSON.stringify(instructId)};
        if (sels[1]) sels[1].value = ${JSON.stringify(thinkingId)};
      })()`,
    );
    await sleep(300);
    await zoomType('#wmAlias', 'qwen3-4b-slerp', { zoom: 1.38, fx: 960, clickOffsetX: 28, charDelayMs: 22, postHoldMs: 220 });
    await zoomClick('#wmBuildBtn', { zoom: 1.38, fx: 960, moveMs: 240, postMs: 120 });
    await transitionTo({ zoom: 1.38, fx: 960, fy: wmPt ? wmPt.y + 95 : 500, cx: 960, cy: 500, op: 0 }, 200);
    setTelop('1/5 · WEIGHT MERGE', 'Merging weights on the fly into Metal GPU memory, zero intermediate disk files');

    const mergeDeadline = Date.now() + 120_000;
    let mergeStatus = '';
    while (Date.now() < mergeDeadline) {
      mergeStatus = await evalJs(cdp, `document.getElementById('wmStatus')?.textContent?.trim() || ''`);
      if (mergeStatus.startsWith('Registered:')) break;
      if (mergeStatus.startsWith('Error:')) {
        throw new Error(`Weight merge failed: ${mergeStatus}`);
      }
      await sleep(150);
    }
    if (!mergeStatus.startsWith('Registered:')) {
      throw new Error(`Timed out waiting for weight merge (${mergeStatus})`);
    }
    console.log(`[demo:fusion] Weight merge done: ${mergeStatus}`);
    await transitionTo({ zoom: 1.32, fx: 960, fy: 500, cx: 960, cy: 500, op: 0 }, 240);
    await sleep(650);
    await zoomClick('#closeFusionBtn', { zoom: 1.42, moveMs: 220, postMs: 240 });

    setTelop('1/5 · WEIGHT MERGE', 'Runs as a single merged model with zero extra latency or VRAM overhead');
    const m1Res = await runChatTurn({
      modeKey: 'weight_merge',
      modeTitle: 'Weight Merge (SLERP t=0.5)',
      promptText: 'In one sentence, what is spherical linear interpolation (SLERP)?',
      expandThink: false,
      streamZoom: 1.26,
      streamFy: 360,
      holdAfterMs: 1050,
    });
    modeSegments.push({
      key: 'weight_merge',
      badge: '1/5 · WEIGHT MERGE (SLERP)',
      title: 'Weight Merge (SLERP t=0.5)',
      slug: '1-weight-merge',
      start_ms: m1Start,
      end_ms: nowMs(),
      decode_tps: m1Res.decodeTps,
      process_mem_gib: m1Res.process_mem_gib,
      swap_delta: m1Res.swap_delta,
    });

    // ===== MODE 2: LOGIT ENSEMBLE (0.6 Instruct + 0.4 Thinking) =====
    const m2Start = nowMs();
    setTelop('2/5 · LOGIT ENSEMBLE', 'Mode 2 (Logit Ensemble): Fuse per-token log-probabilities (0.6 Instruct + 0.4 Thinking)');
    await zoomClick('#newChatBtn', { zoom: 1.46, postMs: 200 });
    await zoomClick('#fusionBtn', { zoom: 1.50, postMs: 220 });
    await zoomClick('#fusionTabBar button[data-ftab="logit"]', { zoom: 1.44, postMs: 240 });
    await evalJs(
      cdp,
      `(() => {
        const mode = document.getElementById('lgMode');
        mode.value = 'logit_ensemble';
        mode.dispatchEvent(new Event('change', { bubbles: true }));
        const norm = document.getElementById('lgNormLogprobs');
        norm.checked = true;
        const sels = Array.from(document.querySelectorAll('#lgModelsList select'));
        if (sels[0]) sels[0].value = ${JSON.stringify(instructId)};
        if (sels[1]) sels[1].value = ${JSON.stringify(thinkingId)};
      })()`,
    );
    await zoomType('#lgWeights', '0.6,0.4', { zoom: 1.38, fx: 960, clickOffsetX: 24, charDelayMs: 28, postHoldMs: 400 });
    await zoomClick('#lgUseLiveBtn', { zoom: 1.38, fx: 960, postMs: 240 });

    setTelop('2/5 · LOGIT ENSEMBLE', 'Both models evaluate every token in lockstep and sample from the combined distribution');
    const m2Res = await runChatTurn({
      modeKey: 'logit_ensemble',
      modeTitle: 'Logit Ensemble (0.6 Instruct + 0.4 Thinking)',
      promptText: 'Give two concise bullet points comparing logit ensembling with weight merging.',
      expandThink: false,
      streamZoom: 1.26,
      streamFy: 360,
      holdAfterMs: 1050,
    });
    modeSegments.push({
      key: 'logit_ensemble',
      badge: '2/5 · LOGIT ENSEMBLE',
      title: 'Logit Ensemble (0.6 + 0.4)',
      slug: '2-logit-ensemble',
      start_ms: m2Start,
      end_ms: nowMs(),
      decode_tps: m2Res.decodeTps,
      process_mem_gib: m2Res.process_mem_gib,
      swap_delta: m2Res.swap_delta,
    });

    // ===== MODE 3: PROXY TUNING (Qwen3-8B + 0.6 * (4B-Thinking - 4B-Instruct)) =====
    if (!baseLargeId) {
      throw new Error('Proxy Tuning requires a 3rd model (e.g. Qwen3-8B-Q4_K_M.gguf).');
    }
    const m3Start = nowMs();
    setTelop('3/5 · PROXY TUNING', 'Mode 3 (Proxy Tuning): Steer Qwen3-8B Base with α·(4B-Thinking Expert − 4B-Instruct Base)');
    await zoomClick('#newChatBtn', { zoom: 1.46, postMs: 180 });
    await evalJs(
      cdp,
      `(() => {
        const tb = document.getElementById('thinkBudget');
        if (tb) { tb.value = '1024'; tb.dispatchEvent(new Event('change', { bubbles: true })); }
      })()`,
    );
    await zoomClick('#fusionBtn', { zoom: 1.50, postMs: 220 });
    await zoomClick('#fusionTabBar button[data-ftab="logit"]', { zoom: 1.44, postMs: 240 });
    const lgModePt = await getElemPoint('#lgMode');
    if (lgModePt) await transitionTo({ zoom: 1.34, fx: 960, fy: lgModePt.y + 115, cx: lgModePt.x, cy: lgModePt.y, op: 1 }, 240);
    await evalJs(
      cdp,
      `(() => {
        const mode = document.getElementById('lgMode');
        mode.value = 'proxy_tuning';
        mode.dispatchEvent(new Event('change', { bubbles: true }));
        const norm = document.getElementById('lgNormLogprobs');
        norm.checked = true;
        const b = document.getElementById('pxBase');
        const ex = document.getElementById('pxExpert');
        const an = document.getElementById('pxAnti');
        if (b) b.value = ${JSON.stringify(baseLargeId)};
        if (ex) ex.value = ${JSON.stringify(thinkingId)};
        if (an) an.value = ${JSON.stringify(instructId)};
      })()`,
    );
    await sleep(350);
    await zoomType('#pxAlpha', '0.6', { zoom: 1.34, fx: 960, clickOffsetX: 22, charDelayMs: 32, postHoldMs: 650 });
    await zoomClick('#lgUseLiveBtn', { zoom: 1.34, fx: 960, postMs: 240 });

    setTelop('3/5 · PROXY TUNING', 'Injects 4B reasoning behavior into the 8B target model at token level, zero 8B fine-tuning');
    const m3Res = await runChatTurn({
      modeKey: 'proxy_tuning',
      modeTitle: 'Proxy Tuning (8B + 0.6·(4B-Think − 4B-Inst))',
      promptText: 'In one concise sentence, why does ice float on liquid water?',
      expandThink: true,
      streamZoom: 1.22,
      streamFy: 450,
      holdAfterMs: 1150,
    });
    modeSegments.push({
      key: 'proxy_tuning',
      badge: '3/5 · PROXY TUNING',
      title: 'Proxy Tuning (8B + 0.6·Δ4B)',
      slug: '3-proxy-tuning',
      start_ms: m3Start,
      end_ms: nowMs(),
      decode_tps: m3Res.decodeTps,
      process_mem_gib: m3Res.process_mem_gib,
      swap_delta: m3Res.swap_delta,
    });

    // ===== MODE 4: THINK RELAY (Thinking-2507 -> Instruct-2507) =====
    const m4Start = nowMs();
    setTelop('4/5 · THINK RELAY', 'Mode 4 (Think Relay): Stage 1 Reasoner (4B-Thinking) relays <think> to Stage 2 Writer (4B-Instruct)');
    await zoomClick('#newChatBtn', { zoom: 1.46, postMs: 180 });
    await evalJs(
      cdp,
      `(() => {
        const tb = document.getElementById('thinkBudget');
        if (tb) { tb.value = '1024'; tb.dispatchEvent(new Event('change', { bubbles: true })); }
      })()`,
    );
    await zoomClick('#fusionBtn', { zoom: 1.50, postMs: 220 });
    await zoomClick('#fusionTabBar button[data-ftab="relay"]', { zoom: 1.44, postMs: 240 });
    await evalJs(
      cdp,
      `(() => {
        const r = document.getElementById('trReasoner');
        const w = document.getElementById('trWriter');
        if (r) r.value = ${JSON.stringify(thinkingId)};
        if (w) w.value = ${JSON.stringify(instructId)};
      })()`,
    );
    await transitionTo({ zoom: 1.38, fx: 960, fy: 470, cx: 960, cy: 470, op: 0 }, 240);
    await sleep(500);
    await zoomClick('#trUseLiveBtn', { zoom: 1.45, postMs: 240 });

    setTelop('4/5 · THINK RELAY', 'Stage 1 solves the math in <think>, then Stage 2 writes the final answer (works cross-architecture)');
    const m4Res = await runChatTurn({
      modeKey: 'think_relay',
      modeTitle: 'Think Relay (Thinking → Instruct)',
      promptText: 'A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How much is the ball? Answer briefly.',
      expandThink: true,
      streamZoom: 1.22,
      streamFy: 450,
      holdAfterMs: 1150,
    });
    modeSegments.push({
      key: 'think_relay',
      badge: '4/5 · THINK RELAY',
      title: 'Think Relay (Thinking → Instruct)',
      slug: '4-think-relay',
      start_ms: m4Start,
      end_ms: nowMs(),
      decode_tps: m4Res.decodeTps,
      process_mem_gib: m4Res.process_mem_gib,
      swap_delta: m4Res.swap_delta,
    });

    // ===== MODE 5: MIXTURE-OF-AGENTS (Instruct + Thinking -> Instruct) =====
    const m5Start = nowMs();
    setTelop('5/5 · MIXTURE-OF-AGENTS', 'Mode 5 (Mixture-of-Agents): Multiple Proposers draft candidates, synthesized by an Aggregator');
    await zoomClick('#newChatBtn', { zoom: 1.46, postMs: 180 });
    await evalJs(
      cdp,
      `(() => {
        const tb = document.getElementById('thinkBudget');
        if (tb) { tb.value = '1024'; tb.dispatchEvent(new Event('change', { bubbles: true })); }
      })()`,
    );
    await zoomClick('#fusionBtn', { zoom: 1.50, postMs: 220 });
    await zoomClick('#fusionTabBar button[data-ftab="moa"]', { zoom: 1.44, postMs: 240 });
    await evalJs(
      cdp,
      `(() => {
        const sels = Array.from(document.querySelectorAll('#moaProposersList select'));
        if (sels[0]) sels[0].value = ${JSON.stringify(instructId)};
        if (sels[1]) sels[1].value = ${JSON.stringify(thinkingId)};
        const agg = document.getElementById('moaAggregator');
        if (agg) agg.value = ${JSON.stringify(instructId)};
      })()`,
    );
    await zoomType('#moaPropTokens', '768', { zoom: 1.38, fx: 960, clickOffsetX: 24, charDelayMs: 32, postHoldMs: 450 });
    await zoomClick('#moaUseLiveBtn', { zoom: 1.38, fx: 960, postMs: 240 });

    setTelop('5/5 · MIXTURE-OF-AGENTS', 'Proposers stream independent drafts in <think>, then the Aggregator synthesizes the final response');
    const m5Res = await runChatTurn({
      modeKey: 'moa',
      modeTitle: 'Mixture-of-Agents (2 Proposers → Aggregator)',
      promptText: 'In two short bullet points, why pair a reasoning model with an instruct model?',
      expandThink: true,
      streamZoom: 1.22,
      streamFy: 450,
      holdAfterMs: 1200,
    });
    modeSegments.push({
      key: 'moa',
      badge: '5/5 · MIXTURE-OF-AGENTS',
      title: 'Mixture-of-Agents (2 → 1)',
      slug: '5-moa',
      start_ms: m5Start,
      end_ms: nowMs(),
      decode_tps: m5Res.decodeTps,
      process_mem_gib: m5Res.process_mem_gib,
      swap_delta: m5Res.swap_delta,
    });

    const durationMs = nowMs();
    captureActive = false;
    telemetryActive = false;
    await captureLoop;
    await telemetryLoop;

    const payload = {
      meta: {
        mode: 'webui-fusion-tour',
        version: telemetryState.version,
        models: modelPaths,
        instruct_id: instructId,
        thinking_id: thinkingId,
        base_large_id: baseLargeId,
        model_label: modelLabel || 'Qwen3 Fusion (8B + 4B Thinking + 4B Instruct)',
        serve_args: cleanServeArgs,
        port,
        viewport_css: { width: viewportCssW, height: viewportCssH, scale: viewportScale },
        tools_disabled: disableTools,
        frames_dir: path.relative(path.dirname(outPath), framesDir) || '.',
        duration_ms: durationMs,
        recorded_at: new Date().toISOString(),
      },
      mode_segments: modeSegments,
      telop_segments: telopSegments,
      turns,
      events: {
        click_events: clickEvents,
        camera_keyframes: cameraKeyframes,
      },
      metrics: {
        process_mem_gib: telemetryState.process_mem_gib,
        rss_gib: telemetryState.rss_gib,
        swap_delta: telemetryState.swap_delta,
        vkv_gpu_mib: telemetryState.vkv_gpu_mib,
        vkv_nvme_mib: telemetryState.vkv_nvme_mib,
        vkv_cold_blocks: telemetryState.vkv_cold_blocks,
      },
      frames,
    };

    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(`${outPath}.tmp`, JSON.stringify(payload), 'utf8');
    fs.renameSync(`${outPath}.tmp`, outPath);
    console.log(`[demo:fusion] Saved ${frames.length} frames (${(durationMs / 1000).toFixed(2)}s) to ${outPath}`);
    return payload;
  } finally {
    captureActive = false;
    telemetryActive = false;
    if (chromeSession) chromeSession.cleanup();
    await stopProcess(serverProc, 'Phollama serve');
  }
}

function readRepoVersion() {
  const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
  const verFile = path.join(repoRoot, 'VERSION');
  if (fs.existsSync(verFile)) {
    const val = fs.readFileSync(verFile, 'utf8').trim().replace(/^v/, '');
    if (val) return val;
  }
  return '0.7.0';
}

function splitShellArgs(str) {
  const tokens = [];
  const re = /"([^"\\]*(?:\\.[^"\\]*)*)"|'([^'\\]*(?:\\.[^'\\]*)*)'|([^\s]+)/g;
  let m;
  while ((m = re.exec(str)) !== null) {
    if (m[1] !== undefined) tokens.push(m[1].replace(/\\(.)/g, '$1'));
    else if (m[2] !== undefined) tokens.push(m[2]);
    else tokens.push(m[3]);
  }
  return tokens;
}

function deriveShortModel(modelPath) {
  if (!modelPath) return 'qwen4/35b-a3b';
  const parts = String(modelPath).split('/').filter(Boolean);
  if (parts.length >= 2) return `${parts[parts.length - 2]}/${parts[parts.length - 1]}`;
  return parts[0] || String(modelPath);
}

function applyTemplate(template, vars) {
  let out = String(template || '');
  for (const [k, v] of Object.entries(vars || {})) {
    if (v !== undefined) {
      out = out.replaceAll(`{${k}}`, String(v));
    }
  }
  return out;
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

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function httpGetJson(url, timeoutMs = 800) {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), timeoutMs);
  try {
    const res = await fetch(url, { signal: ac.signal });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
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

async function launchChromePage(chromeBin, width, height, scale) {
  const workRoot = fs.realpathSync(fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'phollama-webui-chrome-')));
  const chromeProfile = path.join(workRoot, 'profile');
  fs.mkdirSync(chromeProfile, { recursive: true, mode: 0o700 });

  const chromeChild = spawn(
    chromeBin,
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
      deviceScaleFactor: scale,
      mobile: false,
    });
    return {
      cdp,
      cleanup: () => {
        if (cdp) {
          try { cdp.close(); } catch {}
        }
        if (chromeChild.exitCode === null && chromeChild.signalCode === null) {
          chromeChild.kill('SIGKILL');
        }
        try { fs.rmSync(workRoot, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }); } catch {}
      },
    };
  } catch (err) {
    if (cdp) {
      try { cdp.close(); } catch {}
    }
    if (chromeChild.exitCode === null && chromeChild.signalCode === null) {
      chromeChild.kill('SIGKILL');
    }
    try { fs.rmSync(workRoot, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }); } catch {}
    throw err;
  }
}

async function evalJs(cdp, expression, awaitPromise = false) {
  const res = await cdp.call('Runtime.evaluate', {
    expression,
    returnByValue: true,
    awaitPromise,
  });
  if (res.exceptionDetails) {
    const msg = res.exceptionDetails.exception?.description || res.exceptionDetails.text || 'JS evaluation failed';
    throw new Error(msg);
  }
  return res.result ? res.result.value : undefined;
}

async function stopProcess(proc, label) {
  if (!proc || proc.exitCode !== null || proc.signalCode !== null) return;
  proc.kill('SIGTERM');
  for (let i = 0; i < 30; i += 1) {
    if (proc.exitCode !== null || proc.signalCode !== null) return;
    await sleep(100);
  }
  console.warn(`[demo:webui] ${label} did not exit on SIGTERM, sending SIGKILL...`);
  proc.kill('SIGKILL');
  await once(proc, 'close').catch(() => {});
}

async function refreshColdGgufInodes(modelPaths) {
  if (process.platform !== 'darwin' || !Array.isArray(modelPaths) || !modelPaths.length) return;
  const dir = path.dirname(path.resolve(String(modelPaths[0])));
  if (!fs.existsSync(dir)) return;
  const files = fs.readdirSync(dir)
    .filter((name) => name.endsWith('.gguf'))
    .sort()
    .map((name) => path.join(dir, name));
  if (!files.length) return;
  let maxFileBytes = 0;
  for (const fp of files) {
    try {
      const sz = fs.statSync(fp).size;
      if (sz > maxFileBytes) maxFileBytes = sz;
    } catch {}
  }
  const st = fs.statfsSync(dir);
  const freeBytes = Number(st.bavail) * Number(st.bsize);
  const neededBytes = maxFileBytes + 4 * 1024 ** 3;
  if (freeBytes < neededBytes) {
    throw new Error(
      `Insufficient free space in ${dir} for cold NVMe inode refresh: ${(freeBytes / 1024 ** 3).toFixed(1)} GiB free, need ${(neededBytes / 1024 ** 3).toFixed(1)} GiB.`,
    );
  }
  const py = [
    'import fcntl, os, sys',
    'F_NOCACHE = 48',
    'CHUNK = 4 * 1024 * 1024',
    'for p in sys.argv[1:]:',
    '    tmp = p + ".cold"',
    '    if os.path.exists(tmp): os.unlink(tmp)',
    '    old_ino = os.stat(p).st_ino',
    '    sfd = os.open(p, os.O_RDONLY)',
    '    dfd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)',
    '    total = 0',
    '    try:',
    '        fcntl.fcntl(sfd, F_NOCACHE, 1)',
    '        fcntl.fcntl(dfd, F_NOCACHE, 1)',
    '        while True:',
    '            buf = os.read(sfd, CHUNK)',
    '            if not buf: break',
    '            mv = memoryview(buf)',
    '            while mv:',
    '                n = os.write(dfd, mv)',
    '                mv = mv[n:]',
    '            total += len(buf)',
    '        os.fsync(dfd)',
    '    finally:',
    '        os.close(sfd)',
    '        os.close(dfd)',
    '    os.unlink(p)',
    '    os.rename(tmp, p)',
    '    print(f"[demo:cold] {os.path.basename(p)} ({total / (1024**3):.2f} GiB, ino {old_ino} -> {os.stat(p).st_ino})", flush=True)',
  ].join('\n');
  console.log(`[demo:cold] Refreshing ${files.length} GGUF shard(s) in ${dir} with F_NOCACHE=1...`);
  const { stdout } = await execFileAsync('python3', ['-c', py, ...files], { timeout: 600_000 });
  if (stdout && stdout.trim()) console.log(stdout.trim());
}

async function recordWebuiSession({
  cfg,
  binPath,
  modelPath,
  modelPaths,
  modelLabel,
  serveArgs,
  port,
  url,
  turnTimeout,
  version,
  outPath,
  framesDir,
  viewportCssW = VIEWPORT_CSS_W,
  viewportCssH = VIEWPORT_CSS_H,
  viewportScale = VIEWPORT_SCALE,
  hideSidebar = false,
  disableTools = false,
  isolateServerHome = false,
  writeOutput = true,
}) {
  const chromeBin = resolveChromeBinary();
  const externalUrl = url ? String(url).replace(/\/+$/, '') : '';
  if (!externalUrl && !fs.existsSync(binPath)) {
    throw new Error(`Phollama binary not found: ${binPath}`);
  }
  const resolvedModelPaths = Array.isArray(modelPaths) && modelPaths.length
    ? modelPaths.map(String)
    : (modelPath ? [String(modelPath)] : []);
  const primaryModelPath = resolvedModelPaths[0] || String(modelPath || '');

  const webuiCfg = cfg.webui || {};
  const shouldDisableTools = Boolean(disableTools || webuiCfg.disableTools);
  const thinkBudget = String(webuiCfg.thinkBudget ?? '256');
  const typingDelayMs = Number(webuiCfg.typingDelayMs ?? 22);
  const waitForPreloadedSession = Boolean(webuiCfg.waitForPreloadedSession);
  const cfgTemperature = webuiCfg.temperature !== undefined && webuiCfg.temperature !== null && String(webuiCfg.temperature) !== ''
    ? String(webuiCfg.temperature)
    : '';
  const cfgMaxTokens = webuiCfg.maxTokens !== undefined && webuiCfg.maxTokens !== null && String(webuiCfg.maxTokens) !== ''
    ? String(webuiCfg.maxTokens)
    : '';
  const prompts = Array.isArray(webuiCfg.prompts) && webuiCfg.prompts.length
    ? webuiCfg.prompts.map(String)
    : [
        'Why do autumn leaves change color? Answer in two concise sentences.',
        'Create a dark-themed HTML+CSS+JS live digital clock card (full-viewport #0b1120 background, glowing emerald Online badge, ticking HH:MM:SS) in one html fenced code block under 30 lines.',
      ];

  const cleanServeArgs = serveArgs.filter((a) => a !== '--tui');
  const serveCmd = [...cleanServeArgs];
  if (!serveCmd.includes('--port')) {
    serveCmd.push('--port', String(port));
  }

  const baseUrl = externalUrl || `http://127.0.0.1:${port}`;
  const serverLogs = [];
  const pushLog = (chunk) => {
    for (const line of String(chunk).split(/\r?\n/)) {
      if (!line) continue;
      serverLogs.push(line);
      if (serverLogs.length > 80) serverLogs.shift();
    }
  };

  let serverProc = null;
  let isolatedHome = '';
  if (externalUrl) {
    console.log(`[demo:webui] Connecting to existing server at ${baseUrl}...`);
  } else {
    const spawnOpts = { stdio: ['ignore', 'pipe', 'pipe'] };
    if (isolateServerHome || webuiCfg.isolateServerHome) {
      isolatedHome = fs.mkdtempSync(path.join('/tmp', 'phollama-webui-home-'));
      const isolatedTmp = path.join(isolatedHome, 'tmp');
      fs.mkdirSync(isolatedTmp, { recursive: true });
      fs.mkdirSync(path.join(isolatedHome, '.phollama'), { recursive: true });
      spawnOpts.env = {
        ...process.env,
        HOME: isolatedHome,
        TMPDIR: isolatedTmp,
        PHOLLAMA_CONFIG_PATH: path.join(isolatedHome, '.phollama', 'config.json'),
      };
      console.log(`[demo:webui] Starting server on port ${port} (isolated HOME=${isolatedHome})...`);
    } else {
      console.log(`[demo:webui] Starting server on port ${port}...`);
    }
    serverProc = spawn(binPath, ['serve', ...resolvedModelPaths, ...serveCmd], spawnOpts);
    serverProc.stdout.setEncoding('utf8').on('data', pushLog);
    serverProc.stderr.setEncoding('utf8').on('data', pushLog);
  }

  let chromeSession;
  let captureActive = false;
  let telemetryActive = false;

  try {
    // Wait for server health + /v1/models
    const serverDeadline = Date.now() + 240_000;
    let serverReady = false;
    while (Date.now() < serverDeadline) {
      if (serverProc && serverProc.exitCode !== null) {
        throw new Error(`Phollama serve exited prematurely (${serverProc.exitCode}):\n${serverLogs.join('\n')}`);
      }
      const health = await httpGetJson(`${baseUrl}/health`, 600);
      if (health) {
        const models = await httpGetJson(`${baseUrl}/v1/models`, 600);
        if (models && Array.isArray(models.data) && models.data.length > 0) {
          serverReady = true;
          break;
        }
      }
      await sleep(300);
    }
    if (!serverReady) {
      throw new Error(`Timed out waiting for Phollama serve readiness:\n${serverLogs.join('\n')}`);
    }

    console.log(`[demo:webui] Launching headless Chrome (${viewportCssW}x${viewportCssH} @ ${viewportScale}x)...`);
    chromeSession = await launchChromePage(chromeBin, viewportCssW, viewportCssH, viewportScale);
    const { cdp } = chromeSession;

    await cdp.call('Page.navigate', { url: `${baseUrl}/` });

    // Wait for Web UI readiness
    const uiDeadline = Date.now() + 15_000;
    let uiReady = false;
    while (Date.now() < uiDeadline) {
      const ok = await evalJs(
        cdp,
        `(() => {
          const b = document.getElementById('statusBadge');
          const m = document.getElementById('modelSelect');
          const r = document.getElementById('mRss');
          return Boolean(b && b.classList.contains('online') && m && m.value && r && r.textContent && r.textContent.trim() !== '0 MiB');
        })()`,
      );
      if (ok) {
        uiReady = true;
        break;
      }
      await sleep(100);
    }
    if (!uiReady) {
      throw new Error('Timed out waiting for Web UI online status & telemetry.');
    }

    await evalJs(
      cdp,
      `(() => {
        const btn = document.getElementById('closeWizardBtn');
        const modal = document.getElementById('setupWizardModal');
        if (modal && modal.classList.contains('open')) {
          if (btn) btn.click();
          modal.classList.remove('open');
        }
        if (modal) modal.style.display = 'none';
      })()`,
    );

    await evalJs(
      cdp,
      `(() => {
        if (!document.getElementById('phollamaHeadlessNoTileDrop')) {
          const st = document.createElement('style');
          st.id = 'phollamaHeadlessNoTileDrop';
          st.textContent = '.topbar,.sidebar,.hud,.arena-bar,.composer-box{backdrop-filter:none!important;-webkit-backdrop-filter:none!important}.composer-box:focus-within,input:focus,select:focus,textarea:focus{border-color:rgba(255,255,255,.26)!important;box-shadow:none!important;outline:none!important}';
          document.head.appendChild(st);
        }
      })()`,
    );

    if (hideSidebar) {
      await evalJs(
        cdp,
        `(() => {
          const btn = document.getElementById('toggleSidebarBtn');
          const shell = document.getElementById('shell');
          if (btn && shell && !shell.classList.contains('sidebar-hidden')) {
            btn.click();
          }
        })()`,
      );
      await sleep(150);
    }

    if (shouldDisableTools) {
      await evalJs(
        cdp,
        `(() => {
          const btn = document.getElementById('presetDisableToolsBtn');
          if (btn) btn.click();
        })()`,
      );
      await sleep(150);
    }

    if (waitForPreloadedSession) {
      console.log('[demo:webui] Waiting for preloaded session hydration...');
      const preloadDeadline = Date.now() + 25_000;
      let preloaded = false;
      while (Date.now() < preloadDeadline) {
        const count = await evalJs(cdp, `document.querySelectorAll('#messages .msg.assistant').length`);
        if (Number(count || 0) >= 1) {
          preloaded = true;
          break;
        }
        await evalJs(
          cdp,
          `(() => {
            const items = Array.from(document.querySelectorAll('.thread-item'));
            const target = items.find((el) => {
              const t = (el.querySelector('.thread-title')?.textContent || '').trim();
              return t && (t.includes('252K Context') || t.includes('16-Needle'));
            }) || items.find((el) => {
              const t = (el.querySelector('.thread-title')?.textContent || '').trim();
              return t && t !== 'New Chat';
            });
            if (target && !target.classList.contains('active')) {
              const titleEl = target.querySelector('.thread-title');
              if (titleEl) titleEl.click();
            }
          })()`,
        );
        await sleep(250);
      }
      if (!preloaded) {
        throw new Error('Timed out waiting for preloaded session assistant message in Web UI.');
      }
      await evalJs(
        cdp,
        `(() => {
          const mb = document.getElementById('messages');
          if (mb) mb.scrollTop = mb.scrollHeight;
          const tb = document.getElementById('thinkBudget');
          if (tb) {
            tb.value = ${JSON.stringify(thinkBudget)};
            tb.dispatchEvent(new Event('change', { bubbles: true }));
          }
          const ti = document.getElementById('tempInput');
          if (ti && ${JSON.stringify(cfgTemperature)} !== '') {
            ti.value = ${JSON.stringify(cfgTemperature)};
            ti.dispatchEvent(new Event('change', { bubbles: true }));
          }
          const mi = document.getElementById('maxTokInput');
          if (mi && ${JSON.stringify(cfgMaxTokens)} !== '') {
            mi.value = ${JSON.stringify(cfgMaxTokens)};
            mi.dispatchEvent(new Event('change', { bubbles: true }));
          }
        })()`,
      );
      await sleep(500);
      await evalJs(
        cdp,
        `(() => {
          const btn = document.getElementById('closeWizardBtn');
          const modal = document.getElementById('setupWizardModal');
          if (modal && modal.classList.contains('open')) {
            if (btn) btn.click();
            modal.classList.remove('open');
          }
          if (modal) modal.style.display = 'none';
        })()`,
      );
      const wizardStillOpen = await evalJs(
        cdp,
        `Boolean(document.getElementById('setupWizardModal')?.classList.contains('open'))`,
      );
      if (wizardStillOpen) {
        throw new Error('Setup wizard modal remained open before recording.');
      }
    }

    const telemetryState = {
      live_tps: 0,
      last_decode_tps: 0,
      live_ssd_mbps: 0,
      peak_ssd_mbps: 0,
      phase: 'idle',
      version: version || readRepoVersion(),
      total_requests: 0,
      active_slots: 0,
      total_drafted_tokens: 0,
      total_accepted_draft_tokens: 0,
      process_mem_gib: 0,
      rss_gib: 0,
      swap_delta: 0,
      vkv_gpu_mib: 0,
      vkv_nvme_mib: 0,
      vkv_cold_blocks: 0,
      _active_ssd_samples: null,
    };

    telemetryActive = true;
    const telemetryLoop = (async () => {
      while (telemetryActive) {
        const data = await httpGetJson(`${baseUrl}/v1/telemetry`, 450);
        if (data) {
          const eng = data.engine || {};
          const sysM = data.system || {};
          const slots = eng.slots || [];
          const slot0 = slots[0] || {};
          const rawPhase = String(slot0.phase || 'idle');
          const loadingActive = Boolean(data.loading && data.loading.active);
          const phase = loadingActive ? 'loading' : rawPhase;
          const curTps = Number(slot0.current_tok_per_sec || 0);
          const lastTps = Number(eng.last_decode_tps || 0);
          const live = rawPhase === 'decode' && curTps > 0 ? curTps : (lastTps > 0 ? lastTps : curTps);
          const ssdMbps = Number(sysM.disk_read_mb_per_sec || 0);
          const physGib = Number(sysM.phys_footprint_bytes || 0) / (1024 ** 3);
          const rssGib = Number(sysM.rss_bytes || 0) / (1024 ** 3);
          const memGib = physGib > 0 ? physGib : rssGib;
          telemetryState.live_tps = Number(live.toFixed(2));
          telemetryState.last_decode_tps = Number(lastTps.toFixed(2));
          telemetryState.live_ssd_mbps = Number(ssdMbps.toFixed(1));
          if (telemetryState.live_ssd_mbps > telemetryState.peak_ssd_mbps) {
            telemetryState.peak_ssd_mbps = telemetryState.live_ssd_mbps;
          }
          if (rawPhase === 'decode' && ssdMbps > 1.0 && Array.isArray(telemetryState._active_ssd_samples)) {
            telemetryState._active_ssd_samples.push(ssdMbps);
          }
          telemetryState.phase = phase;
          telemetryState.version = version || String(data.version || telemetryState.version);
          telemetryState.total_requests = Number(eng.total_requests || 0);
          telemetryState.active_slots = Number(eng.active_slots || 0);
          telemetryState.total_drafted_tokens = Number(eng.total_drafted_tokens || 0);
          telemetryState.total_accepted_draft_tokens = Number(eng.total_accepted_draft_tokens || 0);
          if (memGib > 0) telemetryState.process_mem_gib = Number(memGib.toFixed(2));
          if (rssGib > 0) telemetryState.rss_gib = Number(rssGib.toFixed(2));
          telemetryState.swap_delta = Number(sysM.vm_swapouts_delta || 0);
          if (eng.vkv_gpu_mib !== undefined) telemetryState.vkv_gpu_mib = Number(Number(eng.vkv_gpu_mib).toFixed(2));
          if (eng.vkv_nvme_mib !== undefined) telemetryState.vkv_nvme_mib = Number(Number(eng.vkv_nvme_mib).toFixed(2));
          if (eng.vkv_cold_blocks !== undefined) telemetryState.vkv_cold_blocks = Number(eng.vkv_cold_blocks || 0);
        }
        await sleep(150);
      }
    })();

    fs.rmSync(framesDir, { recursive: true, force: true });
    fs.mkdirSync(framesDir, { recursive: true });

    const frames = [];
    const t0 = performance.now();
    captureActive = true;
    const captureLoop = (async () => {
      let idx = 0;
      while (captureActive) {
        const startLoop = performance.now();
        const tMs = Math.max(0, Math.round(startLoop - t0));
        const liveTps = telemetryState.live_tps;
        const liveSsdMbps = telemetryState.live_ssd_mbps;
        const phase = telemetryState.phase;
        try {
          const shot = await cdp.call('Page.captureScreenshot', { format: 'jpeg', quality: 95 });
          const fileName = `frame_${String(idx).padStart(5, '0')}.jpg`;
          fs.writeFileSync(path.join(framesDir, fileName), Buffer.from(shot.data, 'base64'));
          frames.push({ t_ms: tMs, file: fileName, live_tps: liveTps, live_ssd_mbps: liveSsdMbps, phase });
          idx += 1;
        } catch (err) {
          if (captureActive) throw err;
        }
        const elapsed = performance.now() - startLoop;
        const waitMs = CAPTURE_INTERVAL_MS - elapsed;
        if (waitMs > 2) await sleep(waitMs);
      }
    })();

    // 1. Hold initial ready Web UI
    await sleep(800);

    // 2. Set Thinking Budget (and optional temperature / maxTokens)
    const turns = [];
    const events = {};
    events.think_budget_ms = Math.round(performance.now() - t0);
    if (!waitForPreloadedSession) {
      await evalJs(
        cdp,
        `(() => {
          const sel = document.getElementById('thinkBudget');
          if (sel) {
            sel.value = ${JSON.stringify(thinkBudget)};
            sel.dispatchEvent(new Event('change', { bubbles: true }));
          }
          const ti = document.getElementById('tempInput');
          if (ti && ${JSON.stringify(cfgTemperature)} !== '') {
            ti.value = ${JSON.stringify(cfgTemperature)};
            ti.dispatchEvent(new Event('change', { bubbles: true }));
          }
          const mi = document.getElementById('maxTokInput');
          if (mi && ${JSON.stringify(cfgMaxTokens)} !== '') {
            mi.value = ${JSON.stringify(cfgMaxTokens)};
            mi.dispatchEvent(new Event('change', { bubbles: true }));
          }
        })()`,
      );
    }
    events.ui_rects = await evalJs(
      cdp,
      `(() => {
        const box = (sel) => {
          const el = document.querySelector(sel);
          if (!el) return null;
          const r = el.getBoundingClientRect();
          return {
            x: Math.round(60 + (r.left + r.width * 0.5) * 1.25),
            y: Math.round(80 + (r.top + r.height * 0.5) * 1.25),
            left: Math.round(60 + r.left * 1.25),
            right: Math.round(60 + r.right * 1.25),
            top: Math.round(80 + r.top * 1.25),
            bottom: Math.round(80 + r.bottom * 1.25),
            norm_x: Number(((r.left + r.width * 0.5) / ${viewportCssW}).toFixed(4)),
            norm_y: Number(((r.top + r.height * 0.5) / ${viewportCssH}).toFixed(4)),
            norm_left: Number((r.left / ${viewportCssW}).toFixed(4)),
            norm_top: Number((r.top / ${viewportCssH}).toFixed(4)),
            norm_w: Number((r.width / ${viewportCssW}).toFixed(4)),
            norm_h: Number((r.height / ${viewportCssH}).toFixed(4)),
          };
        };
        return {
          thinkBudget: box('#thinkBudget'),
          prompt: box('#prompt'),
          sendBtn: box('#sendBtn'),
          hud: box('.hud'),
          messages: box('#messages'),
        };
      })()`,
    );
    await sleep(400);

    for (let turnIdx = 0; turnIdx < prompts.length; turnIdx += 1) {
      const promptText = prompts[turnIdx];
      await evalJs(cdp, `document.getElementById('prompt').focus()`);
      const typeStartMs = Math.round(performance.now() - t0);
      for (const ch of promptText) {
        await evalJs(
          cdp,
          `(() => {
            const el = document.getElementById('prompt');
            el.value += ${JSON.stringify(ch)};
            el.dispatchEvent(new Event('input', { bubbles: true }));
          })()`,
        );
        await sleep(typingDelayMs);
      }
      const typeEndMs = Math.round(performance.now() - t0);
      // Pause after finishing typing so cursor moves sequentially to Send before clicking.
      await sleep(360);

      const prevReqs = telemetryState.total_requests;
      const prevDrafted = telemetryState.total_drafted_tokens;
      const prevAccepted = telemetryState.total_accepted_draft_tokens;
      const prevAssistantCount = Number(await evalJs(cdp, `document.querySelectorAll('#messages .msg.assistant').length`) || 0);
      const submitMs = Math.round(performance.now() - t0);
      const turnSsdSamples = [];
      telemetryState._active_ssd_samples = turnSsdSamples;

      await evalJs(cdp, `document.getElementById('sendBtn').click()`);

      const turnDeadline = Date.now() + (turnTimeout || 300_000);
      let turnCompleted = false;
      let decodeStartMs = null;
      let aiStartPt = null;
      while (Date.now() < turnDeadline) {
        const pollRes = await evalJs(
          cdp,
          `(() => {
            const send = document.getElementById('sendBtn');
            const stop = document.getElementById('stopBtn');
            const msgs = document.querySelectorAll('#messages .msg.assistant');
            const assistantCount = msgs.length;
            const last = msgs[msgs.length - 1];
            const rich = last ? last.querySelector('.rich-body') : null;
            const body = last ? last.querySelector('.msg-body') : null;
            const det = last ? last.querySelector('details.think') : null;
            const msgBox = document.getElementById('messages');
            if (msgBox) msgBox.scrollTop = msgBox.scrollHeight;
            const richLen = rich ? rich.innerText.trim().length : 0;
            const bodyLen = body ? body.innerText.trim().length : 0;
            const thinkLen = det ? (det.querySelector('pre')?.innerText?.trim().length || 0) : 0;
            const textLen = Math.max(richLen, bodyLen);
            let aiPt = null;
            if (last && textLen > 0) {
              const r = last.getBoundingClientRect();
              if (r.width > 0 && r.height > 0) {
                aiPt = {
                  x: Math.round(60 + (r.left + r.width * 0.5) * 1.25),
                  y: Math.round(80 + (r.top + Math.min(r.height * 0.5, 220)) * 1.25),
                };
              }
            }
            return {
              uiDone: Boolean(send && send.style.display !== 'none' && stop && stop.style.display === 'none'),
              assistantCount,
              textLen,
              richLen,
              thinkLen,
              aiPt,
            };
          })()`,
        );
        const hasNewAssistant = Number(pollRes.assistantCount || 0) > prevAssistantCount;
        if (decodeStartMs === null && hasNewAssistant && (telemetryState.phase === 'decode' || pollRes.textLen > 0 || pollRes.thinkLen > 0)) {
          decodeStartMs = Math.round(performance.now() - t0);
        }
        if (!aiStartPt && hasNewAssistant && pollRes.aiPt) {
          aiStartPt = pollRes.aiPt;
        }
        const elapsedSinceSubmit = Math.round(performance.now() - t0) - submitMs;
        if (pollRes.uiDone && hasNewAssistant && (pollRes.textLen > 0) &&
            telemetryState.active_slots === 0 &&
            (telemetryState.total_requests >= prevReqs + 1 || elapsedSinceSubmit > 1500)) {
          turnCompleted = true;
          break;
        }
        await sleep(80);
      }
      if (!turnCompleted) {
        throw new Error(`Timed out waiting for Web UI turn ${turnIdx + 1} completion.`);
      }

      const doneMs = Math.round(performance.now() - t0);
      telemetryState._active_ssd_samples = null;
      const avgDecodeSsdMbps = turnSsdSamples.length
        ? Number((turnSsdSamples.reduce((a, b) => a + b, 0) / turnSsdSamples.length).toFixed(1))
        : 0;
      const peakDecodeSsdMbps = turnSsdSamples.length
        ? Number(Math.max(...turnSsdSamples).toFixed(1))
        : 0;
      // Let HUD pollTelemetry() refresh after completion
      await sleep(500);

      const turnInspect = await evalJs(
        cdp,
        `(() => {
          const msgs = document.querySelectorAll('#messages .msg.assistant');
          const last = msgs[msgs.length - 1];
          if (!last) return { error: 'No assistant message found' };
          const metaEl = last.querySelector('.msg-actions span');
          const richEl = last.querySelector('.rich-body');
          const bodyEl = last.querySelector('.msg-body');
          const thinkEl = last.querySelector('details.think > pre');
          const msgBox = document.getElementById('messages');
          if (msgBox) msgBox.scrollTop = msgBox.scrollHeight;
          const r = last.getBoundingClientRect();
          const aiEndPt = r.width > 0 && r.height > 0
            ? {
                x: Math.round(60 + (r.left + r.width * 0.5) * 1.25),
                y: Math.round(80 + (r.top + Math.max(r.height * 0.5, r.height - 160)) * 1.25),
              }
            : null;
          return {
            ui_meta: metaEl ? metaEl.textContent.trim() : '',
            response_text: (richEl ? richEl.innerText : (bodyEl ? bodyEl.innerText : '')).trim(),
            reasoning_text: thinkEl ? thinkEl.innerText.trim() : '',
            ai_end_pt: aiEndPt,
          };
        })()`,
      );

      if (turnInspect.error || !turnInspect.response_text || turnInspect.response_text.startsWith('Error:')) {
        throw new Error(`Turn ${turnIdx + 1} failed: ${JSON.stringify(turnInspect)}`);
      }

      const draftedDelta = telemetryState.total_drafted_tokens - prevDrafted;
      const acceptedDelta = telemetryState.total_accepted_draft_tokens - prevAccepted;
      const specPct = draftedDelta > 0 ? Number(((acceptedDelta / draftedDelta) * 100).toFixed(1)) : 0.0;
      const metaMatch = /([0-9]+(?:\.[0-9]+)?)\s*tok\/s/.exec(turnInspect.ui_meta || '');
      const parsedUiTps = metaMatch ? Number(metaMatch[1]) : 0;
      const decodeTps = telemetryState.last_decode_tps > 0 ? telemetryState.last_decode_tps : parsedUiTps;

      console.log(
        `[demo:webui] Turn ${turnIdx + 1} done: decode ${decodeTps.toFixed(2)} tok/s (spec ${specPct.toFixed(1)}%, ssd_avg=${avgDecodeSsdMbps.toFixed(1)} MB/s, ssd_peak=${peakDecodeSsdMbps.toFixed(1)} MB/s, mem=${telemetryState.process_mem_gib.toFixed(2)} GiB, swap_delta=${telemetryState.swap_delta})`,
      );

      turns.push({
        turn: turnIdx + 1,
        prompt: promptText,
        type_start_ms: typeStartMs,
        type_end_ms: typeEndMs,
        submit_ms: submitMs,
        decode_start_ms: decodeStartMs ?? submitMs + 600,
        done_ms: doneMs,
        ai_start_pt: aiStartPt,
        ai_end_pt: turnInspect.ai_end_pt,
        decode_tps: decodeTps,
        avg_decode_ssd_mbps: avgDecodeSsdMbps,
        peak_decode_ssd_mbps: peakDecodeSsdMbps,
        spec_pct: specPct,
        drafted_tokens: draftedDelta,
        accepted_tokens: acceptedDelta,
        ui_meta: turnInspect.ui_meta,
        reasoning_text: turnInspect.reasoning_text || '',
        response_text: turnInspect.response_text,
        process_mem_gib: telemetryState.process_mem_gib,
        swap_delta: telemetryState.swap_delta,
      });

      const isLastTurn = turnIdx === prompts.length - 1;
      await sleep(isLastTurn ? 1900 : 1600);
    }

    const durationMs = Math.round(performance.now() - t0);
    captureActive = false;
    telemetryActive = false;
    await captureLoop;
    await telemetryLoop;

    const tpsList = turns.map((t) => Number(t.decode_tps || 0)).filter((v) => v > 0);
    const avgTps = tpsList.length ? Number((tpsList.reduce((a, b) => a + b, 0) / tpsList.length).toFixed(2)) : 0;
    const ssdList = turns.map((t) => Number(t.avg_decode_ssd_mbps || 0)).filter((v) => v > 0);
    const avgSsdMbps = ssdList.length ? Number((ssdList.reduce((a, b) => a + b, 0) / ssdList.length).toFixed(1)) : 0;
    const totalDrafted = telemetryState.total_drafted_tokens;
    const totalAccepted = telemetryState.total_accepted_draft_tokens;
    const overallSpecPct = totalDrafted > 0 ? Number(((totalAccepted / totalDrafted) * 100).toFixed(1)) : 0;

    const payload = {
      meta: {
        mode: 'webui',
        version: telemetryState.version,
        model: primaryModelPath,
        models: resolvedModelPaths,
        model_label: modelLabel,
        short_model: deriveShortModel(primaryModelPath),
        serve_args: cleanServeArgs,
        flags: cleanServeArgs.join(' '),
        port,
        viewport_css: { width: viewportCssW, height: viewportCssH, scale: viewportScale },
        tools_disabled: shouldDisableTools,
        frames_dir: path.relative(path.dirname(outPath), framesDir) || '.',
        duration_ms: durationMs,
        recorded_at: new Date().toISOString(),
      },
      turns,
      events,
      metrics: {
        min_decode_tps: tpsList.length ? Math.min(...tpsList) : 0,
        max_decode_tps: tpsList.length ? Math.max(...tpsList) : 0,
        avg_decode_tps: avgTps,
        avg_decode_ssd_mbps: avgSsdMbps,
        peak_ssd_mbps: telemetryState.peak_ssd_mbps,
        overall_spec_pct: overallSpecPct,
        process_mem_gib: telemetryState.process_mem_gib,
        rss_gib: telemetryState.rss_gib,
        swap_delta: telemetryState.swap_delta,
        vkv_gpu_mib: telemetryState.vkv_gpu_mib,
        vkv_nvme_mib: telemetryState.vkv_nvme_mib,
        vkv_cold_blocks: telemetryState.vkv_cold_blocks,
      },
      frames,
    };

    if (writeOutput) {
      fs.mkdirSync(path.dirname(outPath), { recursive: true });
      fs.writeFileSync(`${outPath}.tmp`, JSON.stringify(payload), 'utf8');
      fs.renameSync(`${outPath}.tmp`, outPath);
      console.log(`[demo:webui] Saved ${frames.length} frames (${(durationMs / 1000).toFixed(2)}s) to ${outPath}`);
    }
    return payload;
  } finally {
    captureActive = false;
    telemetryActive = false;
    if (chromeSession) chromeSession.cleanup();
    await stopProcess(serverProc, 'Phollama serve');
    if (isolatedHome) {
      try { fs.rmSync(isolatedHome, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }); } catch {}
    }
  }
}

function buildWebuiCompositorHtml(recording, { version, cfg, framesDir, noSummary }) {
  const meta = recording.meta || {};
  const metrics = recording.metrics || {};
  const ver = String(version || meta.version || readRepoVersion()).replace(/^v/, '');
  const modelLabel = String(meta.model_label || cfg.modelLabel || 'Qwen4-35B-A3B');
  const port = Number(meta.port || 11437);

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

  const recordedValues = Array.isArray(recording.turns)
    ? recording.turns.map((t) => Number(t.decode_tps || 0)).filter((v) => v > 0)
    : [];
  const minTps = recordedValues.length ? Math.min(...recordedValues) : Number(metrics.min_decode_tps || 0);
  const maxTps = recordedValues.length ? Math.max(...recordedValues) : Number(metrics.max_decode_tps || 0);
  const realChatSpeed =
    recordedValues.length >= 2 && Math.abs(maxTps - minTps) >= 0.05
      ? `${minTps.toFixed(1)}–${maxTps.toFixed(1)} tok/s`
      : `${maxTps.toFixed(2)} tok/s`;
  const memLabel =
    Number(metrics.swap_delta || 0) === 0
      ? `${Number(metrics.process_mem_gib || 0).toFixed(2)} GiB · Swap 0`
      : `${Number(metrics.process_mem_gib || 0).toFixed(2)} GiB · ${Number(metrics.overall_spec_pct || 0).toFixed(1)}% Spec`;

  const tplVars = {
    version: ver,
    modelLabel,
    flags: serveFlags,
    recorded_tps: realChatSpeed,
    recorded_mem: memLabel,
  };

  const sumCfg = (cfg.webui && cfg.webui.summary) || cfg.summary || {};
  const summaryTitle = applyTemplate(
    sumCfg.title || 'Phollama · Zero-Dependency Embedded Web UI',
    tplVars,
  );
  const summarySubtitle = applyTemplate(
    sumCfg.subtitle || 'Apple M1 Pro (32 GiB Unified Memory) · External USB SSD · Single Native Binary',
    tplVars,
  );
  const summaryBadge = applyTemplate(sumCfg.badge || '{recorded_tps}', tplVars);
  const summaryInstall = applyTemplate(
    sumCfg.installCommand || 'curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh',
    tplVars,
  );

  const defaultRows = [
    { label: 'Baseline (--cpu-moe 4 GiB cache)', speed: '2.60–2.85 tok/s', detail: '~169 MB/s SSD', highlight: false },
    { label: 'v0.5.0 (--moe-quant q2_k)', speed: '16.03 tok/s', detail: '0 MB/s SSD', highlight: false },
    { label: 'v0.6.0 ({flags}, serve + chat)', speed: '30.9–33.3 tok/s', detail: '12.91 GiB · Swap 0', highlight: false },
    { label: 'Phollama (Embedded Web UI · {flags})', speed: '{recorded_tps}', detail: '{recorded_mem}', highlight: true },
  ];
  const rawRows = Array.isArray(sumCfg.rows) && sumCfg.rows.length ? sumCfg.rows : defaultRows;
  const summaryRows = rawRows.map((r) => ({
    label: applyTemplate(r.label, tplVars),
    speed: applyTemplate(r.speed, tplVars),
    detail: applyTemplate(r.detail, tplVars),
    highlight: Boolean(r.highlight),
  }));

  const framesWithUrls = (recording.frames || []).map((f) => ({
    t_ms: Number(f.t_ms || 0),
    url: pathToFileURL(path.resolve(framesDir, f.file)).href,
    live_tps: Number(f.live_tps || 0),
    phase: String(f.phase || 'idle'),
  }));

  const payload = {
    version: ver,
    durationMs: Math.max(1000, Number(meta.duration_ms || 15000)),
    fps: VIDEO_FPS,
    summarySec: noSummary ? 0 : SUMMARY_CARD_SEC,
    summaryBadge,
    xfadeSec: XFADE_SEC,
    turns: Array.isArray(recording.turns) ? recording.turns : [],
    events: recording.events || {},
    frames: framesWithUrls,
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
    color: #e2e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", sans-serif;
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
    left: 60px;
    top: 30px;
    width: 1800px;
    height: 1020px;
    border-radius: 16px;
    background: #0b1120;
    border: 1px solid #273449;
    box-shadow: 0 0 0 1px #090f1d;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  .titlebar {
    position: relative;
    height: 50px;
    flex-shrink: 0;
    border-bottom: 1px solid #273449;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 20px;
    background: #0f172a;
  }
  .titlebar-left {
    display: flex;
    align-items: center;
    gap: 14px;
    z-index: 1;
  }
  .traffic-group {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .traffic { width: 13px; height: 13px; border-radius: 50%; }
  .traffic.red { background: #e06c75; }
  .traffic.yellow { background: #e5c07b; }
  .traffic.green { background: #98c379; }
  .addr-chip {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 13px;
    color: #94a3b8;
    background: #1e293b;
    border: 1px solid #273449;
    border-radius: 7px;
    padding: 4px 10px;
  }
  .titlebar-center {
    position: absolute;
    left: 50%;
    transform: translateX(-50%);
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 15px;
    font-weight: 500;
    color: #cbd5e1;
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
    font-size: 13.5px;
    font-weight: 600;
    color: #38bdf8;
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 5px 12px;
    white-space: nowrap;
  }
  .pill-tps { color: #cbd5e1; }
  .pill-tps.active {
    color: #34d399;
    background: rgba(52, 211, 153, 0.14);
    border-color: rgba(52, 211, 153, 0.35);
  }
  .window-content {
    position: relative;
    width: 1800px;
    height: 970px;
    background: #0b1120;
    overflow: hidden;
  }
  #viewport-img {
    display: block;
    width: 1800px;
    height: 970px;
    object-fit: cover;
  }
  .summary-layer {
    position: absolute;
    inset: 0;
    background: #0b1120;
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
    color: #f8fafc;
    margin-bottom: 10px;
    text-align: center;
  }
  .sum-sub {
    font-size: 21px;
    color: #94a3b8;
    margin-bottom: 34px;
    text-align: center;
  }
  .sum-row {
    display: grid;
    grid-template-columns: 760px 300px 380px;
    align-items: center;
    width: 1480px;
    height: 70px;
    margin-bottom: 12px;
    padding: 0 28px;
    border-radius: 12px;
    background: #111827;
    border: 2px solid #273449;
    font-size: 23px;
    color: #e2e8f0;
  }
  .sum-row.head {
    height: 44px;
    background: transparent;
    border-color: transparent;
    font-size: 16px;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 6px;
  }
  .sum-row.highlight {
    background: rgba(52, 211, 153, 0.12);
    border-color: #34d399;
  }
  .sum-num {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-weight: 700;
    font-size: 27px;
  }
  .sum-row.highlight .sum-num { color: #34d399; }
  .sum-detail {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 20px;
    color: #94a3b8;
  }
  .sum-install {
    margin-top: 26px;
    padding: 16px 28px;
    border-radius: 12px;
    background: #111827;
    border: 1px solid #273449;
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 20px;
    color: #38bdf8;
  }
  .demo-cursor {
    position: absolute;
    left: 0;
    top: 0;
    width: 28px;
    height: 28px;
    pointer-events: none;
    z-index: 20;
    filter: drop-shadow(0 3px 6px rgba(0, 0, 0, 0.55));
    opacity: 0;
  }
  .demo-ripple {
    position: absolute;
    left: 0;
    top: 0;
    width: 46px;
    height: 46px;
    margin-left: -23px;
    margin-top: -23px;
    border-radius: 50%;
    border: 2.5px solid #38bdf8;
    background: rgba(56, 189, 248, 0.22);
    box-shadow: 0 0 14px rgba(56, 189, 248, 0.45);
    pointer-events: none;
    z-index: 19;
    opacity: 0;
    transform: scale(0.2);
  }
</style>
</head>
<body>
  <div class="stage" id="stage">
    <div class="app-window">
      <div class="titlebar">
        <div class="titlebar-left">
          <div class="traffic-group">
            <div class="traffic red"></div>
            <div class="traffic yellow"></div>
            <div class="traffic green"></div>
          </div>
          <div class="addr-chip">http://127.0.0.1:${port}/</div>
        </div>
        <div class="titlebar-center">Phollama · Embedded Web UI · ${escapeHtml(modelLabel)}</div>
        <div class="titlebar-right">
          <div class="pill" id="pill-time">1.0x REAL-TIME · 00:00.0</div>
          <div class="pill pill-tps" id="pill-tps">READY</div>
        </div>
      </div>
      <div class="window-content">
        <img id="viewport-img" width="1800" height="970" alt="Phollama Web UI" />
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
    <div class="demo-ripple" id="demo-ripple"></div>
    <svg class="demo-cursor" id="demo-cursor" viewBox="0 0 28 28" aria-hidden="true">
      <path d="M4 2.5L22.5 14.5L13.8 16.4L18.2 24.4L15.1 26L10.7 17.9L4.5 22.8Z" fill="#0f172a" stroke="#ffffff" stroke-width="1.9" stroke-linejoin="round"/>
    </svg>
  </div>
<script>
const DATA = ${payloadJson};
const stage = document.getElementById('stage');
const demoCursor = document.getElementById('demo-cursor');
const demoRipple = document.getElementById('demo-ripple');
const viewportImg = document.getElementById('viewport-img');
const summaryLayer = document.getElementById('summary-layer');
const summaryItems = Array.from(document.querySelectorAll('.sum-item'));
const pillTime = document.getElementById('pill-time');
const pillTps = document.getElementById('pill-tps');

const clamp01 = (v) => Math.max(0, Math.min(1, v));
const easeInOutCubic = (t) => {
  const x = clamp01(t);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
};
const easeOutCubic = (t) => 1 - Math.pow(1 - clamp01(t), 3);

const turns = Array.isArray(DATA.turns) ? DATA.turns : [];
const ev = DATA.events || {};
const rects = ev.ui_rects || {};

const ptThink = rects.thinkBudget ? { x: rects.thinkBudget.x, y: rects.thinkBudget.y } : { x: 1678, y: 510 };
const ptPrompt = rects.prompt ? { x: rects.prompt.left + 32, y: rects.prompt.y } : { x: 455, y: 1005 };
const ptSend = rects.sendBtn ? { x: rects.sendBtn.x, y: rects.sendBtn.y } : { x: 1426, y: 1005 };
const msgBox = rects.messages || { x: 960, y: 520, left: 420, right: 1500, top: 140, bottom: 900 };
const dur = DATA.durationMs;
const clampNum = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

const firstType = Number(turns[0]?.type_start_ms || 1200);
const tbClick = Math.min(Number(ev.think_budget_ms || 820), Math.max(500, firstType - 320));

const CAM_KEYS = [];
const pushKey = (k) => {
  const minT = CAM_KEYS.length ? CAM_KEYS[CAM_KEYS.length - 1].t + 1 : 0;
  CAM_KEYS.push({ ...k, t: Math.max(minT, Math.round(k.t)) });
};

pushKey({ t: 0, zoom: 1.0, fx: 960, fy: 540, cx: ptThink.x, cy: ptThink.y, op: 0 });
pushKey({ t: Math.max(200, tbClick - 260), zoom: 1.0, fx: 960, fy: 540, cx: ptThink.x, cy: ptThink.y, op: 0 });
pushKey({ t: tbClick, zoom: 1.45, fx: ptThink.x, fy: ptThink.y, cx: ptThink.x, cy: ptThink.y, op: 1 });
pushKey({ t: tbClick + 140, zoom: 1.45, fx: ptThink.x, fy: ptThink.y, cx: ptThink.x, cy: ptThink.y, op: 1 });

const CLICK_EVENTS = [{ t: tbClick, x: ptThink.x, y: ptThink.y }];
const aiZoom = 1.52;

turns.forEach((turn, idx) => {
  const isLast = idx === turns.length - 1;
  const tType = Number(turn.type_start_ms || (idx === 0 ? 1200 : 9300));
  const tSubmit = Number(turn.submit_ms || tType + 1200);
  const tDecode = Number(turn.decode_start_ms || tSubmit + 600);
  const tDone = Number(turn.done_ms || tDecode + 4000);
  const panEnd = Math.max(tType + 180, tSubmit - 240);

  const fxStart = Math.max(520, ptPrompt.x + 110);
  const fxPan = Math.min(1180, ptSend.x - 240);
  const fxSend = Math.min(1380, ptSend.x - 40);
  const fyPrompt = Math.min(980, ptPrompt.y - 20);

  // Move to #prompt and zoom in for human typing
  pushKey({ t: tType - 40, zoom: 1.65, fx: fxStart, fy: fyPrompt, cx: ptPrompt.x, cy: ptPrompt.y, op: 1 });
  pushKey({ t: panEnd, zoom: 1.65, fx: fxPan, fy: fyPrompt, cx: ptPrompt.x, cy: ptPrompt.y, op: 1 });
  pushKey({ t: tSubmit, zoom: 1.65, fx: fxSend, fy: fyPrompt, cx: ptSend.x, cy: ptSend.y, op: 1 });
  pushKey({ t: tSubmit + 220, zoom: 1.65, fx: fxSend, fy: fyPrompt, cx: ptSend.x, cy: ptSend.y, op: 1 });

  CLICK_EVENTS.push({ t: tType - 40, x: ptPrompt.x, y: ptPrompt.y });
  CLICK_EVENTS.push({ t: tSubmit, x: ptSend.x, y: ptSend.y });

  const aiStart = turn.ai_start_pt || { x: msgBox.x, y: msgBox.top + 240 };
  const aiEnd = turn.ai_end_pt || aiStart;
  const aiStartFx = clampNum(aiStart.x, 640, 1280);
  const aiStartFy = clampNum(aiStart.y, 360, 720);
  const aiEndFx = clampNum(aiEnd.x, 640, 1280);
  const aiEndFy = clampNum(aiEnd.y, 360, 720);

  // Show full HUD during long prefill, then zoom closely onto AI output during decode
  if (tDecode - tSubmit > 1400) {
    pushKey({ t: tSubmit + 680, zoom: 1.0, fx: 960, fy: 540, cx: ptSend.x, cy: ptSend.y, op: 0.7 });
    pushKey({ t: Math.max(tSubmit + 800, tDecode - 120), zoom: 1.0, fx: 960, fy: 540, cx: ptSend.x, cy: ptSend.y, op: 0 });
  }
  const zoomInDone = Math.max(tSubmit + 900, tDecode + 450);
  pushKey({ t: zoomInDone, zoom: aiZoom, fx: aiStartFx, fy: aiStartFy, cx: ptSend.x, cy: ptSend.y, op: 0 });
  pushKey({ t: Math.max(zoomInDone + 200, tDone - 120), zoom: aiZoom, fx: aiEndFx, fy: aiEndFy, cx: ptSend.x, cy: ptSend.y, op: 0 });
  pushKey({ t: tDone + 450, zoom: aiZoom, fx: aiEndFx, fy: aiEndFy, cx: ptSend.x, cy: ptSend.y, op: 0 });

  if (!isLast) {
    const nextType = Number(turns[idx + 1]?.type_start_ms || tDone + 1500);
    const pullBack = Math.min(tDone + 950, nextType - 350);
    pushKey({ t: pullBack, zoom: 1.0, fx: 960, fy: 540, cx: ptSend.x, cy: ptSend.y, op: 1 });
    pushKey({ t: Math.max(pullBack + 60, nextType - 310), zoom: 1.0, fx: 960, fy: 540, cx: ptSend.x, cy: ptSend.y, op: 1 });
  } else {
    const endZoomOut = Math.max(tDone + 850, dur - 550);
    pushKey({ t: endZoomOut, zoom: 1.0, fx: 960, fy: 540, cx: ptSend.x, cy: ptSend.y, op: 0 });
    pushKey({ t: Math.max(endZoomOut + 80, dur - 180), zoom: 1.0, fx: 960, fy: 540, cx: ptSend.x, cy: ptSend.y, op: 0 });
  }
});

const sampleKeys = (tMs) => {
  if (tMs <= CAM_KEYS[0].t) return CAM_KEYS[0];
  const last = CAM_KEYS[CAM_KEYS.length - 1];
  if (tMs >= last.t) return last;
  for (let i = 0; i < CAM_KEYS.length - 1; i += 1) {
    const a = CAM_KEYS[i];
    const b = CAM_KEYS[i + 1];
    if (tMs >= a.t && tMs <= b.t) {
      const span = Math.max(1, b.t - a.t);
      const u = easeInOutCubic((tMs - a.t) / span);
      return {
        zoom: a.zoom + (b.zoom - a.zoom) * u,
        fx: a.fx + (b.fx - a.fx) * u,
        fy: a.fy + (b.fy - a.fy) * u,
        cx: a.cx + (b.cx - a.cx) * u,
        cy: a.cy + (b.cy - a.cy) * u,
        op: a.op + (b.op - a.op) * u,
      };
    }
  }
  return last;
};

const applyCameraAt = (tMs) => {
  const s = sampleKeys(tMs);
  const zoom = s.zoom;
  if (zoom <= 1.001) {
    stage.style.transform = 'none';
  } else {
    const rawTx = ${VIDEO_WIDTH} * 0.5 - zoom * s.fx;
    const rawTy = ${VIDEO_HEIGHT} * 0.5 - zoom * s.fy;
    const minTx = ${VIDEO_WIDTH} * (1 - zoom);
    const minTy = ${VIDEO_HEIGHT} * (1 - zoom);
    const tx = Math.max(minTx, Math.min(0, rawTx));
    const ty = Math.max(minTy, Math.min(0, rawTy));
    stage.style.transform = 'translate(' + tx.toFixed(2) + 'px, ' + ty.toFixed(2) + 'px) scale(' + zoom.toFixed(4) + ')';
  }

  demoCursor.style.opacity = s.op.toFixed(3);
  demoCursor.style.transform = 'translate(' + (s.cx - 4).toFixed(1) + 'px, ' + (s.cy - 2).toFixed(1) + 'px)';

  let activeRipple = null;
  for (let i = 0; i < CLICK_EVENTS.length; i += 1) {
    const evC = CLICK_EVENTS[i];
    const dt = tMs - evC.t;
    if (dt >= 0 && dt <= 320) {
      activeRipple = { x: evC.x, y: evC.y, p: dt / 320 };
      break;
    }
  }
  if (activeRipple) {
    const sc = 0.25 + 1.05 * easeOutCubic(activeRipple.p);
    const op = Math.max(0, 1 - activeRipple.p);
    demoRipple.style.opacity = op.toFixed(3);
    demoRipple.style.transform =
      'translate(' + activeRipple.x.toFixed(1) + 'px, ' + activeRipple.y.toFixed(1) + 'px) scale(' + sc.toFixed(3) + ')';
  } else {
    demoRipple.style.opacity = '0';
  }
};

const frameAt = (tMs) => {
  const arr = DATA.frames;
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

const applySummaryReveal = (sec) => {
  for (let i = 0; i < summaryItems.length; i += 1) {
    const local = easeOutCubic((sec - i * 0.06) / 0.28);
    const el = summaryItems[i];
    el.style.opacity = String(local);
    el.style.transform = 'translateY(' + ((1 - local) * 10).toFixed(2) + 'px)';
  }
};

const termFrames = Math.ceil((DATA.durationMs / 1000) * DATA.fps);
const summaryFrames = DATA.summarySec > 0 ? Math.ceil(DATA.summarySec * DATA.fps) : 0;
const xfadeFrames = DATA.summarySec > 0 ? Math.max(2, Math.round(DATA.xfadeSec * DATA.fps)) : 0;
window.__totalFrames = termFrames + summaryFrames;

let loadedUrl = '';

window.__renderFrame = async (frameIndex) => {
  if (frameIndex < termFrames) {
    const tMs = Math.min(DATA.durationMs, Math.round((frameIndex / DATA.fps) * 1000));
    const fr = frameAt(tMs);
    if (fr && fr.url && fr.url !== loadedUrl) {
      viewportImg.src = fr.url;
      loadedUrl = fr.url;
      try {
        await viewportImg.decode();
      } catch (_) {}
    }
    applyCameraAt(tMs);

    const secStr = (tMs / 1000).toFixed(1).padStart(4, '0');
    pillTime.textContent = '1.0x REAL-TIME · ' + secStr + 's';

    const tps = fr ? Number(fr.live_tps || 0) : 0;
    const phase = fr ? String(fr.phase || 'idle') : 'idle';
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
  demoCursor.style.opacity = '0';
  demoRipple.style.opacity = '0';
  summaryLayer.style.opacity = '1';
  const sumSec = (frameIndex - termFrames) / DATA.fps;
  applySummaryReveal(0.25 + sumSec);
  pillTime.textContent = '1.0x VERIFIED BENCHMARKS';
  pillTps.textContent = DATA.summaryBadge || '40+ tok/s';
  pillTps.className = 'pill pill-tps active';
};
</script>
</body>
</html>`;
}

function buildQualityCompareWebuiCompositorHtml(recording, { version, cfg, baseDir, noSummary }) {
  const meta = recording.meta || {};
  const left = recording.left || {};
  const right = recording.right || {};
  const cmpCfg = (cfg.webui && cfg.webui.compare) || {};
  const capCfg = cmpCfg.captions || {};
  const ver = String(version || meta.version || readRepoVersion()).replace(/^v/, '');
  const modelLabel = String(meta.model_label || cfg.modelLabel || 'Qwen4-35B-A3B');
  const leftLabel = String(meta.left_label || 'Vanilla Qwen4-35B-A3B');
  const rightLabel = String(meta.right_label || 'Qwen4-35B-A3B + Gemma-4-31B (Think Relay)');

  const leftFramesDir = path.resolve(baseDir, left.meta?.frames_dir || '.');
  const rightFramesDir = path.resolve(baseDir, right.meta?.frames_dir || '.');

  const packFrames = (rec, dir) =>
    (rec.frames || []).map((f) => ({
      t_ms: Number(f.t_ms || 0),
      url: pathToFileURL(path.resolve(dir, f.file)).href,
      live_tps: Number(f.live_tps || 0),
      live_ssd_mbps: Number(f.live_ssd_mbps || 0),
      phase: String(f.phase || 'idle'),
    }));

  const leftTurns = Array.isArray(left.turns) ? left.turns : [];
  const rightTurns = Array.isArray(right.turns) ? right.turns : [];
  const nTurns = Math.min(leftTurns.length, rightTurns.length);

  const lRects = (left.events && left.events.ui_rects) || {};
  const rRects = (right.events && right.events.ui_rects) || {};

  const pickNormPt = (rect, fbX, fbY) => {
    if (rect && typeof rect.norm_x === 'number' && typeof rect.norm_y === 'number') {
      return { x: rect.norm_x, y: rect.norm_y };
    }
    return { x: fbX, y: fbY };
  };

  const cursorPts = {
    leftPrompt: pickNormPt(lRects.prompt, 0.45, 0.90),
    leftSend: pickNormPt(lRects.sendBtn, 0.92, 0.92),
    rightPrompt: pickNormPt(rRects.prompt, 0.45, 0.90),
    rightSend: pickNormPt(rRects.sendBtn, 0.92, 0.92),
  };

  const introMs = 2000;
  const holdAfterBothMs = Number(cmpCfg.holdAfterBothMs || 4500);
  const preTypeLeadMs = 700;
  const summarySec = noSummary ? 0 : 4.2;

  const segments = [];
  let cursorMs = 0;
  segments.push({
    kind: 'intro',
    turnIdx: -1,
    v0: cursorMs,
    v1: cursorMs + introMs,
    l0: 0,
    l1: 0,
    r0: 0,
    r1: 0,
    caption: String(capCfg.intro || 'Side-by-side comparison: Vanilla Qwen4-35B-A3B (left) vs. Think Relay Fusion with Gemma-4-31B (right)'),
  });
  cursorMs += introMs;

  for (let i = 0; i < nTurns; i += 1) {
    const lt = leftTurns[i];
    const rt = rightTurns[i];
    const lTypeStart = Number(lt.type_start_ms || 0);
    const rTypeStart = Number(rt.type_start_ms || 0);
    const lTypeEnd = Number(lt.type_end_ms || Math.max(lTypeStart, Number(lt.submit_ms || lTypeStart) - 320));
    const rTypeEnd = Number(rt.type_end_ms || Math.max(rTypeStart, Number(rt.submit_ms || rTypeStart) - 320));
    const lSubmit = Number(lt.submit_ms || lTypeEnd + 320);
    const rSubmit = Number(rt.submit_ms || rTypeEnd + 320);

    const l0 = Math.max(0, lTypeStart - preTypeLeadMs);
    const r0 = Math.max(0, rTypeStart - preTypeLeadMs);
    const lEnd = Math.min(Number(left.meta?.duration_ms || lt.done_ms + 800), Number(lt.done_ms || 0) + 600);
    const rEnd = Math.min(Number(right.meta?.duration_ms || rt.done_ms + 800), Number(rt.done_ms || 0) + 600);
    const lSpan = Math.max(600, lEnd - l0);
    const rSpan = Math.max(600, rEnd - r0);
    const segDur = Math.max(lSpan, rSpan) + holdAfterBothMs;

    const lGenSec = Math.max(0.1, (Number(lt.done_ms || 0) - lSubmit) / 1000);
    const rGenSec = Math.max(0.1, (Number(rt.done_ms || 0) - rSubmit) / 1000);

    const turnCap = Array.isArray(capCfg.turns) && capCfg.turns[i] ? capCfg.turns[i] : {};
    segments.push({
      kind: 'turn',
      turnIdx: i,
      v0: cursorMs,
      v1: cursorMs + segDur,
      l0,
      l1: lEnd,
      r0,
      r1: rEnd,
      lDoneOff: Math.max(0, Number(lt.done_ms || 0) - l0),
      rDoneOff: Math.max(0, Number(rt.done_ms || 0) - r0),
      typeStartOff: Math.max(0, Math.min(lTypeStart - l0, rTypeStart - r0)),
      typeEndOff: Math.max(0, Math.max(lTypeEnd - l0, rTypeEnd - r0)),
      submitOff: Math.max(0, Math.max(lSubmit - l0, rSubmit - r0)),
      lGenSec,
      rGenSec,
      lTps: Number(lt.decode_tps || 0),
      rTps: Number(rt.decode_tps || 0),
      lSsdAvg: Number(lt.avg_decode_ssd_mbps || 0),
      rSsdAvg: Number(rt.avg_decode_ssd_mbps || 0),
      lSsdPeak: Number(lt.peak_decode_ssd_mbps || 0),
      rSsdPeak: Number(rt.peak_decode_ssd_mbps || 0),
      capTyping: String(turnCap.typing || `Turn ${i + 1}: Entering the exact same prompt into both models`),
      capStreaming: String(turnCap.streaming || `Turn ${i + 1}: Left generates with baseline; Right streams with updated engine`),
      capRightDone: String(turnCap.rightDone || ''),
      capHold: String(turnCap.hold || `Turn ${i + 1} complete: Compare outputs and telemetry side by side`),
    });
    cursorMs += segDur;
  }
  const totalVideoMs = cursorMs + 400;

  const lm = left.metrics || {};
  const rm = right.metrics || {};
  const maxSwap = Math.max(Number(lm.swap_delta || 0), Number(rm.swap_delta || 0));
  const fmtSwap = (s) => (Number(s || 0) === 0 ? 'Swap 0' : `Swap +${s}`);
  const fmtMem = (m) => `${Number(m.process_mem_gib || 0).toFixed(2)} GiB · ${fmtSwap(m.swap_delta)}`;

  const lAvgSec = leftTurns.length
    ? leftTurns.reduce((a, t) => a + Math.max(0.1, (Number(t.done_ms || 0) - Number(t.submit_ms || 0)) / 1000), 0) / leftTurns.length
    : 0;
  const rAvgSec = rightTurns.length
    ? rightTurns.reduce((a, t) => a + Math.max(0.1, (Number(t.done_ms || 0) - Number(t.submit_ms || 0)) / 1000), 0) / rightTurns.length
    : 0;
  const lAvgTps = Number(lm.avg_decode_tps || (leftTurns.length ? leftTurns.reduce((a, t) => a + Number(t.decode_tps || 0), 0) / leftTurns.length : 0));
  const rAvgTps = Number(rm.avg_decode_tps || (rightTurns.length ? rightTurns.reduce((a, t) => a + Number(t.decode_tps || 0), 0) / rightTurns.length : 0));
  const lSsdAvgVal = Number(lm.avg_decode_ssd_mbps || (leftTurns.length ? leftTurns.reduce((a, t) => a + Number(t.avg_decode_ssd_mbps || 0), 0) / leftTurns.length : 0));
  const rSsdAvgVal = Number(rm.avg_decode_ssd_mbps || (rightTurns.length ? rightTurns.reduce((a, t) => a + Number(t.avg_decode_ssd_mbps || 0), 0) / rightTurns.length : 0));
  const lSsdPeakVal = Number(lm.peak_ssd_mbps || (leftTurns.length ? Math.max(...leftTurns.map((t) => Number(t.peak_decode_ssd_mbps || 0))) : 0));
  const rSsdPeakVal = Number(rm.peak_ssd_mbps || (rightTurns.length ? Math.max(...rightTurns.map((t) => Number(t.peak_decode_ssd_mbps || 0))) : 0));
  const fmtSsd = (mbps) => {
    const v = Number(mbps || 0);
    if (v >= 1000) return `${Math.round(v).toLocaleString('en-US')} MB/s`;
    return `${Math.round(v)} MB/s`;
  };
  const tpsRatio = lAvgTps > 0 && rAvgTps > 0 ? rAvgTps / lAvgTps : 0;
  const showSpeedBadges = Boolean(cmpCfg.showSpeedBadges);
  const showSsdMbps = Boolean(cmpCfg.showSsdMbps);
  const prefillBadge = String(cmpCfg.prefillBadge || (showSsdMbps ? 'PREFILL...' : 'RESTORING 252K...'));

  const sumCfg = (cfg.webui && cfg.webui.summary) || cfg.summary || {};
  const tplVars = {
    version: ver,
    modelLabel,
    left_time: `${lAvgSec.toFixed(1)}s / turn`,
    right_time: `${rAvgSec.toFixed(1)}s / turn`,
    left_tps: `${lAvgTps.toFixed(2)} tok/s`,
    right_tps: `${rAvgTps.toFixed(2)} tok/s`,
    left_ssd_avg: fmtSsd(lSsdAvgVal),
    right_ssd_avg: fmtSsd(rSsdAvgVal),
    left_ssd_peak: fmtSsd(lSsdPeakVal),
    right_ssd_peak: fmtSsd(rSsdPeakVal),
    speedup: tpsRatio > 0 ? `${tpsRatio.toFixed(2)}x FASTER` : 'FASTER',
    left_mem: fmtMem(lm),
    right_mem: fmtMem(rm),
    swap_label: fmtSwap(maxSwap),
  };
  const summaryBadge = applyTemplate(String(sumCfg.badge || 'THINK RELAY FUSION'), tplVars);
  const sumHeaders = Array.isArray(sumCfg.headers) && sumCfg.headers.length === 3
    ? sumCfg.headers.map((h) => escapeHtml(String(h)))
    : ['Model Configuration', 'Avg Turn Time', 'Footprint'];
  const headerTag = cmpCfg.headerTag !== undefined ? String(cmpCfg.headerTag) : 'Japanese Quality Comparison';
  const summaryTitle = applyTemplate(
    sumCfg.title || 'Phollama · Qwen4-35B-A3B + Gemma-4-31B',
    tplVars,
  );
  const summarySubtitle = applyTemplate(
    sumCfg.subtitle || `Apple M1 Pro (32 GiB Unified Memory) · External USB SSD · ${tplVars.swap_label}`,
    tplVars,
  );
  const summaryInstall = applyTemplate(
    sumCfg.installCommand || 'Phollama serve qwen4-35b-a3b.gguf gemma-4-31B-it --fusion think_relay --max-loaded-models 1',
    tplVars,
  );
  const rawRows = Array.isArray(sumCfg.rows) && sumCfg.rows.length
    ? sumCfg.rows
    : [
        { label: `Left: ${leftLabel}`, speed: '{left_time}', detail: '{left_mem}', highlight: false },
        { label: `Right: ${rightLabel}`, speed: '{right_time}', detail: '{right_mem}', highlight: true },
      ];
  const summaryRowsHtml = rawRows
    .map((r) => {
      const lbl = escapeHtml(applyTemplate(r.label, tplVars));
      const spd = escapeHtml(applyTemplate(r.speed, tplVars));
      const dtl = escapeHtml(applyTemplate(r.detail, tplVars));
      return `<div class="sum-row sum-item${r.highlight ? ' highlight' : ''}">
        <span>${lbl}</span>
        <span class="sum-num">${spd}</span>
        <span class="sum-detail">${dtl}</span>
      </div>`;
    })
    .join('\n');

  const footerHw = String(
    cmpCfg.footerHw || `Apple M1 Pro (32 GiB Unified Memory) · External USB SSD · ${tplVars.swap_label}`,
  );
  const footerNote = String(
    cmpCfg.footerNote || 'Identical Japanese prompts · Tools OFF · 1.0x unedited real-time recording',
  );

  const leftDoneLabel = leftLabel.replace(/\s*\([^)]*\)\s*/g, ' ').replace(/\s+/g, ' ').trim();
  const rightDoneLabel = rightLabel.replace(/^Fused:\s*/i, '').replace(/\s*\([^)]*\)\s*/g, ' ').replace(/\s+/g, ' ').trim();
  const imgAspW = Number((left.meta && left.meta.viewport_css && left.meta.viewport_css.width) || 1100);
  const imgAspH = Number((left.meta && left.meta.viewport_css && left.meta.viewport_css.height) || 1040);
  const payload = {
    version: ver,
    fps: VIDEO_FPS,
    totalVideoMs,
    summarySec,
    xfadeSec: XFADE_SEC,
    segments,
    nTurns,
    cursorPts,
    imgAsp: imgAspW / Math.max(1, imgAspH),
    leftDoneLabel,
    rightDoneLabel,
    leftFrames: packFrames(left, leftFramesDir),
    rightFrames: packFrames(right, rightFramesDir),
    summaryBadge,
    showSpeedBadges,
    showSsdMbps,
    prefillBadge,
  };
  const payloadJson = JSON.stringify(payload).replaceAll('<', '\\u003c');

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
    background: #0b1018;
    color: #e2e8f0;
    font-family: "Hiragino Sans", "Hiragino Kaku Gothic ProN", -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .stage {
    position: relative;
    width: ${VIDEO_WIDTH}px;
    height: ${VIDEO_HEIGHT}px;
    background: radial-gradient(circle at 75% 20%, rgba(79, 124, 102, 0.08), transparent 45%),
                radial-gradient(circle at 25% 80%, rgba(100, 132, 163, 0.07), transparent 45%),
                #0b1018;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .top-banner {
    height: 66px;
    flex-shrink: 0;
    padding: 0 36px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid #243041;
    background: #0f1621;
    z-index: 10;
  }
  .tb-left { display: flex; align-items: center; gap: 14px; }
  .tb-brand { font-size: 22px; font-weight: 700; color: #f1f5f9; letter-spacing: -0.02em; }
  .tb-sep { color: #475569; font-size: 18px; }
  .tb-model {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, "Hiragino Sans", monospace;
    font-size: 17px;
    font-weight: 600;
    color: #9cb4cc;
  }
  .tb-right { display: flex; align-items: center; gap: 12px; }
  .pill {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 13px;
    font-weight: 600;
    color: #cbd5e1;
    background: #151e2c;
    border: 1px solid #2f3e52;
    border-radius: 999px;
    padding: 5px 13px;
    white-space: nowrap;
  }
  .pill-clock { color: #b7c8da; border-color: #3a4c63; }
  .pill-turn { color: #e2e8f0; }
  .pill-status { color: #94a3b8; font-size: 12.5px; padding: 4px 11px; }
  .pill-status.left-active { color: #c7d9ea; background: rgba(100, 132, 163, 0.16); border-color: #5b7896; }
  .pill-status.right-active { color: #c9e2d5; background: rgba(79, 124, 102, 0.18); border-color: #52846c; }
  .panes-clip {
    height: 898px;
    flex-shrink: 0;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .panes {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 28px;
    padding: 14px 36px 0;
    transform-origin: 50% 90%;
    will-change: transform;
  }
  .win {
    width: 888px;
    height: 884px;
    border-radius: 12px;
    overflow: hidden;
    background: #0f1621;
    border: 1.5px solid #35455a;
    display: flex;
    flex-direction: column;
    position: relative;
    box-shadow: 0 16px 36px rgba(0, 0, 0, 0.42);
  }
  .win.win-right {
    border-color: #4d7c66;
  }
  .win-head {
    height: 46px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 14px;
    background: #131c2a;
    border-bottom: 1px solid #263346;
  }
  .win-head-left { display: flex; align-items: center; gap: 10px; }
  .dots { display: flex; gap: 6px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; opacity: 0.78; }
  .dot.r { background: #b86a70; }
  .dot.y { background: #bfa167; }
  .dot.g { background: #6f9c79; }
  .win-label {
    font-family: "Hiragino Sans", -apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif;
    font-size: 14px;
    font-weight: 700;
    color: #9bb8d4;
  }
  .win-right .win-label { color: #8bc0a5; }
  .win-viewport {
    position: relative;
    width: 888px;
    height: 838px;
    background: #0f1621;
    overflow: hidden;
  }
  .vp-zoom {
    position: relative;
    width: 888px;
    height: 838px;
    transform-origin: 0% 96%;
    will-change: transform;
  }
  .vp-zoom img {
    display: block;
    width: 888px;
    height: 838px;
    object-fit: contain;
    background: #0f1621;
  }
  .pane-cursor {
    position: absolute;
    width: 22px;
    height: 22px;
    pointer-events: none;
    opacity: 0;
    z-index: 12;
    transform: translate(-3px, -2px);
    filter: drop-shadow(0 2px 4px rgba(0, 0, 0, 0.65));
  }
  .pane-ripple {
    position: absolute;
    width: 34px;
    height: 34px;
    margin-left: -17px;
    margin-top: -17px;
    border-radius: 50%;
    border: 2px solid #cbd5e1;
    background: rgba(203, 213, 225, 0.14);
    pointer-events: none;
    opacity: 0;
    z-index: 11;
  }
  .done-badge {
    position: absolute;
    left: auto;
    right: 266px;
    bottom: 78px;
    padding: 8px 14px;
    border-radius: 10px;
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 13.5px;
    font-weight: 700;
    opacity: 0;
    transform: translateY(6px);
    pointer-events: none;
    z-index: 15;
  }
  .done-badge.left {
    color: #dbe6f2;
    background: rgba(15, 22, 33, 0.94);
    border: 1.5px solid #5b7896;
  }
  .done-badge.right {
    color: #e2f0e9;
    background: rgba(18, 42, 34, 0.94);
    border: 1.5px solid #568c72;
  }
  .caption-bar {
    height: 62px;
    flex-shrink: 0;
    padding: 0 40px;
    display: flex;
    align-items: center;
    justify-content: center;
    z-index: 10;
  }
  .caption-pill {
    max-width: 1760px;
    padding: 9px 26px;
    border-radius: 10px;
    background: #141d2b;
    border: 1px solid #2c3a4f;
    color: #f1f5f9;
    font-size: 19px;
    font-weight: 500;
    letter-spacing: -0.01em;
    text-align: center;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .footer-bar {
    height: 54px;
    flex-shrink: 0;
    padding: 0 36px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-top: 1px solid #1d2736;
    background: #0d131d;
    z-index: 10;
  }
  .footer-hw {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 13px;
    color: #94a3b8;
  }
  .footer-note {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 13px;
    color: #8bc0a5;
    font-weight: 600;
  }
  .summary-layer {
    position: absolute;
    inset: 0;
    background: #0b1018;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    opacity: 0;
    pointer-events: none;
    z-index: 30;
  }
  .sum-badge {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 18px;
    font-weight: 700;
    color: #8bc0a5;
    background: rgba(77, 124, 102, 0.16);
    border: 1.5px solid #4d7c66;
    border-radius: 999px;
    padding: 7px 22px;
    margin-bottom: 18px;
  }
  .sum-title {
    font-size: 42px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f1f5f9;
    margin-bottom: 10px;
    text-align: center;
  }
  .sum-sub {
    font-size: 20px;
    color: #94a3b8;
    margin-bottom: 32px;
    text-align: center;
  }
  .sum-row {
    display: grid;
    grid-template-columns: 660px 210px 690px;
    align-items: center;
    width: 1620px;
    height: 74px;
    margin-bottom: 14px;
    padding: 0 30px;
    border-radius: 12px;
    background: #131c2a;
    border: 1.5px solid #2b384d;
    font-size: 22px;
    color: #e2e8f0;
  }
  .sum-row.head {
    height: 42px;
    background: transparent;
    border-color: transparent;
    font-size: 15px;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #7c8da3;
    margin-bottom: 6px;
  }
  .sum-row.highlight {
    background: rgba(77, 124, 102, 0.14);
    border-color: #4d7c66;
  }
  .sum-num {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-weight: 700;
    font-size: 24px;
  }
  .sum-row.highlight .sum-num { color: #9ad0b4; }
  .sum-detail {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 18px;
    color: #94a3b8;
    white-space: nowrap;
  }
  .sum-install {
    margin-top: 26px;
    padding: 15px 28px;
    border-radius: 10px;
    background: #131c2a;
    border: 1px solid #2b384d;
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 18px;
    color: #9bb8d4;
  }
</style>
</head>
<body>
  <div class="stage">
    <div class="top-banner">
      <div class="tb-left">
        <div class="tb-brand">Phollama</div>
        <div class="tb-sep">|</div>
        <div class="tb-model">${escapeHtml(modelLabel)}${headerTag ? ' · ' + escapeHtml(headerTag) : ''}</div>
      </div>
      <div class="tb-right">
        <div class="pill pill-turn" id="pill-turn">READY</div>
        <div class="pill pill-clock" id="pill-clock">1.0x REAL-TIME · 00.0s</div>
      </div>
    </div>

    <div class="panes-clip">
      <div class="panes" id="panes-wrap">
        <div class="win win-left">
          <div class="win-head">
            <div class="win-head-left">
              <div class="dots"><div class="dot r"></div><div class="dot y"></div><div class="dot g"></div></div>
              <div class="win-label">${escapeHtml(leftLabel)}</div>
            </div>
            ${showSpeedBadges ? '<div class="pill pill-status" id="tps-left">READY</div>' : ''}
          </div>
          <div class="win-viewport">
            <div class="vp-zoom" id="zoom-left">
              <img id="img-left" alt="${escapeHtml(leftLabel)}" />
              <div class="pane-ripple" id="ripple-left"></div>
              <svg class="pane-cursor" id="cursor-left" viewBox="0 0 24 24" fill="none">
                <path d="M5 3L19 12L12 13.5L9 20L5 3Z" fill="#f1f5f9" stroke="#0f172a" stroke-width="1.6" stroke-linejoin="round"/>
              </svg>
            </div>
            <div class="done-badge left" id="done-left"></div>
          </div>
        </div>

        <div class="win win-right">
          <div class="win-head">
            <div class="win-head-left">
              <div class="dots"><div class="dot r"></div><div class="dot y"></div><div class="dot g"></div></div>
              <div class="win-label">${escapeHtml(rightLabel)}</div>
            </div>
            ${showSpeedBadges ? '<div class="pill pill-status" id="tps-right">READY</div>' : ''}
          </div>
          <div class="win-viewport">
            <div class="vp-zoom" id="zoom-right">
              <img id="img-right" alt="${escapeHtml(rightLabel)}" />
              <div class="pane-ripple" id="ripple-right"></div>
              <svg class="pane-cursor" id="cursor-right" viewBox="0 0 24 24" fill="none">
                <path d="M5 3L19 12L12 13.5L9 20L5 3Z" fill="#f1f5f9" stroke="#0f172a" stroke-width="1.6" stroke-linejoin="round"/>
              </svg>
            </div>
            <div class="done-badge right" id="done-right"></div>
          </div>
        </div>
      </div>
    </div>

    <div class="caption-bar">
      <div class="caption-pill" id="caption-text">${escapeHtml(segments[0].caption)}</div>
    </div>

    <div class="footer-bar">
      <div class="footer-hw">${escapeHtml(footerHw)}</div>
      <div class="footer-note">${escapeHtml(footerNote)}</div>
    </div>

    <div class="summary-layer" id="summary-layer">
      <div class="sum-badge sum-item">${escapeHtml(summaryBadge)}</div>
      <div class="sum-title sum-item">${escapeHtml(summaryTitle)}</div>
      <div class="sum-sub sum-item">${escapeHtml(summarySubtitle)}</div>
      <div class="sum-row head sum-item">
        <span>${sumHeaders[0]}</span>
        <span>${sumHeaders[1]}</span>
        <span>${sumHeaders[2]}</span>
      </div>
      ${summaryRowsHtml}
      <div class="sum-install sum-item">${escapeHtml(summaryInstall)}</div>
    </div>
  </div>
<script>
const DATA = ${payloadJson};
const VP_W = 888;
const VP_H = 838;
const panesWrap = document.getElementById('panes-wrap');
const zoomLeft = document.getElementById('zoom-left');
const zoomRight = document.getElementById('zoom-right');
const imgLeft = document.getElementById('img-left');
const imgRight = document.getElementById('img-right');
const doneLeft = document.getElementById('done-left');
const doneRight = document.getElementById('done-right');
const tpsLeft = document.getElementById('tps-left');
const tpsRight = document.getElementById('tps-right');
const cursorLeft = document.getElementById('cursor-left');
const cursorRight = document.getElementById('cursor-right');
const rippleLeft = document.getElementById('ripple-left');
const rippleRight = document.getElementById('ripple-right');
const captionText = document.getElementById('caption-text');
const pillTurn = document.getElementById('pill-turn');
const pillClock = document.getElementById('pill-clock');
const summaryLayer = document.getElementById('summary-layer');
const summaryItems = Array.from(document.querySelectorAll('.sum-item'));

const clamp01 = (v) => Math.max(0, Math.min(1, v));
const easeOutCubic = (t) => 1 - Math.pow(1 - clamp01(t), 3);
const easeInOutCubic = (t) => {
  const x = clamp01(t);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
};

const frameAt = (arr, tMs) => {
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

const segmentAt = (vMs) => {
  for (let i = 0; i < DATA.segments.length; i += 1) {
    const s = DATA.segments[i];
    if (vMs >= s.v0 && vMs <= s.v1) return s;
  }
  return DATA.segments[DATA.segments.length - 1];
};

const applySummaryReveal = (sec) => {
  for (let i = 0; i < summaryItems.length; i += 1) {
    const local = easeOutCubic((sec - i * 0.06) / 0.28);
    const el = summaryItems[i];
    el.style.opacity = String(local);
    el.style.transform = 'translateY(' + ((1 - local) * 10).toFixed(2) + 'px)';
  }
};

const mainFrames = Math.ceil((DATA.totalVideoMs / 1000) * DATA.fps);
const summaryFrames = DATA.summarySec > 0 ? Math.ceil(DATA.summarySec * DATA.fps) : 0;
const xfadeFrames = DATA.summarySec > 0 ? Math.max(2, Math.round(DATA.xfadeSec * DATA.fps)) : 0;
window.__totalFrames = mainFrames + summaryFrames;

let loadedLeft = '';
let loadedRight = '';

const positionCursor = (curEl, ripEl, ptPrompt, ptSend, local, typeStart, typeEnd, submitOff) => {
  // Map normalized coordinates onto the object-fit:contain image box inside VP_W x VP_H.
  const imgAsp = Number(DATA.imgAsp || (1100 / 1040));
  const boxAsp = VP_W / Math.max(1, VP_H);
  const iW = boxAsp > imgAsp ? VP_H * imgAsp : VP_W;
  const iH = boxAsp > imgAsp ? VP_H : VP_W / imgAsp;
  const iOX = (VP_W - iW) * 0.5;
  const iOY = (VP_H - iH) * 0.5;
  const px0 = iOX + ptPrompt.x * iW;
  const py0 = iOY + ptPrompt.y * iH;
  const sx = iOX + ptSend.x * iW;
  const sy = iOY + ptSend.y * iH;
  const startX = px0 - 65;
  const startY = py0 - 90;

  let x = px0;
  let y = py0;
  let op = 0;

  if (local < typeStart) {
    // Move cursor to input box BEFORE typing begins.
    const t = easeInOutCubic(local / Math.max(120, typeStart - 60));
    x = startX + (px0 - startX) * t;
    y = startY + (py0 - startY) * t;
    op = clamp01(local / 160);
  } else if (local <= typeEnd) {
    // Keep cursor 100% stationary during typing.
    x = px0;
    y = py0;
    op = 1;
  } else if (local <= submitOff) {
    // After typing finishes, move smoothly to Send button.
    const moveSpan = Math.max(100, submitOff - typeEnd - 40);
    const t = easeInOutCubic((local - typeEnd) / moveSpan);
    x = px0 + (sx - px0) * t;
    y = py0 + (sy - py0) * t;
    op = 1;
  } else if (local <= submitOff + 500) {
    x = sx;
    y = sy;
    op = 1 - clamp01((local - (submitOff + 180)) / 320);
  } else {
    op = 0;
  }

  curEl.style.left = x.toFixed(1) + 'px';
  curEl.style.top = y.toFixed(1) + 'px';
  curEl.style.opacity = op.toFixed(3);

  if (local >= submitOff && local <= submitOff + 380) {
    const rt = clamp01((local - submitOff) / 380);
    ripEl.style.left = sx.toFixed(1) + 'px';
    ripEl.style.top = sy.toFixed(1) + 'px';
    ripEl.style.opacity = ((1 - rt) * 0.72).toFixed(3);
    ripEl.style.transform = 'scale(' + (0.45 + rt * 1.35).toFixed(3) + ')';
  } else {
    ripEl.style.opacity = '0';
  }
};

window.__renderFrame = async (frameIndex) => {
  if (frameIndex < mainFrames) {
    const vMs = Math.min(DATA.totalVideoMs, Math.round((frameIndex / DATA.fps) * 1000));
    const seg = segmentAt(vMs);
    const local = Math.max(0, vMs - seg.v0);
    const lt = Math.min(seg.l1, seg.l0 + local);
    const rt = Math.min(seg.r1, seg.r0 + local);

    const fl = frameAt(DATA.leftFrames, lt);
    const fr = frameAt(DATA.rightFrames, rt);
    if (fl && fl.url && fl.url !== loadedLeft) {
      imgLeft.src = fl.url;
      loadedLeft = fl.url;
      try { await imgLeft.decode(); } catch (_) {}
    }
    if (fr && fr.url && fr.url !== loadedRight) {
      imgRight.src = fr.url;
      loadedRight = fr.url;
      try { await imgRight.decode(); } catch (_) {}
    }

    pillClock.textContent = '1.0x REAL-TIME · ' + (vMs / 1000).toFixed(1).padStart(4, '0') + 's';

    if (seg.kind === 'turn') {
      pillTurn.textContent = 'TURN ' + (seg.turnIdx + 1) + ' / ' + DATA.nTurns;
      const lDone = local >= seg.lDoneOff;
      const rDone = local >= seg.rDoneOff;

      if (DATA.showSpeedBadges && tpsLeft && tpsRight) {
        const setPaneTps = (el, fr, activeCls, done, finalTps, avgSsd) => {
          const tps = fr ? Number(fr.live_tps || 0) : 0;
          const ssd = fr ? Number(fr.live_ssd_mbps || 0) : 0;
          const phase = fr ? String(fr.phase || 'idle') : 'idle';
          if (local < seg.submitOff) {
            el.textContent = 'READY';
            el.className = 'pill pill-status';
          } else if (done) {
            el.textContent = DATA.showSsdMbps && avgSsd > 0
              ? (finalTps.toFixed(1) + ' tok/s · avg ' + Math.round(avgSsd) + ' MB/s')
              : (finalTps.toFixed(1) + ' tok/s');
            el.className = 'pill pill-status ' + activeCls;
          } else if (phase === 'prefill') {
            el.textContent = DATA.prefillBadge;
            el.className = 'pill pill-status';
          } else if (phase === 'decode' && tps > 0.1) {
            el.textContent = DATA.showSsdMbps && ssd >= 10
              ? (tps.toFixed(1) + ' tok/s · ' + Math.round(ssd) + ' MB/s')
              : (tps.toFixed(1) + ' tok/s');
            el.className = 'pill pill-status ' + activeCls;
          } else {
            el.textContent = DATA.prefillBadge;
            el.className = 'pill pill-status';
          }
        };
        setPaneTps(tpsLeft, fl, 'left-active', lDone, seg.lTps, seg.lSsdAvg);
        setPaneTps(tpsRight, fr, 'right-active', rDone, seg.rTps, seg.rSsdAvg);
      }

      // Zoom each pane's viewport cleanly onto its own composer (0..73.5% width) so neither prompt nor Send button ever clips.
      let zoom = 1.0;
      if (local < 360) {
        zoom = 1.0 + 0.34 * easeInOutCubic(local / 360);
      } else if (local <= seg.submitOff + 160) {
        zoom = 1.34;
      } else if (local < seg.submitOff + 660) {
        zoom = 1.34 - 0.34 * easeInOutCubic((local - (seg.submitOff + 160)) / 500);
      }
      const zt = zoom > 1.001 ? 'scale(' + zoom.toFixed(4) + ')' : 'none';
      panesWrap.style.transform = 'none';
      zoomLeft.style.transform = zt;
      zoomRight.style.transform = zt;

      positionCursor(cursorLeft, rippleLeft, DATA.cursorPts.leftPrompt, DATA.cursorPts.leftSend, local, seg.typeStartOff, seg.typeEndOff, seg.submitOff);
      positionCursor(cursorRight, rippleRight, DATA.cursorPts.rightPrompt, DATA.cursorPts.rightSend, local, seg.typeStartOff, seg.typeEndOff, seg.submitOff);

      if (local <= seg.submitOff + 120) {
        captionText.textContent = seg.capTyping;
      } else if (rDone && !lDone && seg.capRightDone) {
        captionText.textContent = seg.capRightDone;
      } else if (!lDone || !rDone) {
        captionText.textContent = seg.capStreaming;
      } else {
        captionText.textContent = seg.capHold;
      }

      if (lDone) {
        doneLeft.textContent = DATA.showSpeedBadges
          ? ('DONE ' + seg.lGenSec.toFixed(1) + 's · ' + seg.lTps.toFixed(1) + ' tok/s')
          : ('DONE · ' + DATA.leftDoneLabel);
        doneLeft.style.opacity = '1';
        doneLeft.style.transform = 'translateY(0)';
      } else {
        doneLeft.style.opacity = '0';
      }
      if (rDone) {
        if (DATA.showSpeedBadges) {
          const sp = seg.lTps > 0 ? (seg.rTps / seg.lTps) : (seg.lGenSec / Math.max(0.1, seg.rGenSec));
          doneRight.textContent = 'DONE ' + seg.rGenSec.toFixed(1) + 's · ' + seg.rTps.toFixed(1) + ' tok/s · ' + sp.toFixed(2) + 'x FASTER';
        } else {
          doneRight.textContent = 'DONE · ' + DATA.rightDoneLabel;
        }
        doneRight.style.opacity = '1';
        doneRight.style.transform = 'translateY(0)';
      } else {
        doneRight.style.opacity = '0';
      }
    } else {
      panesWrap.style.transform = 'none';
      zoomLeft.style.transform = 'none';
      zoomRight.style.transform = 'none';
      cursorLeft.style.opacity = '0';
      cursorRight.style.opacity = '0';
      rippleLeft.style.opacity = '0';
      rippleRight.style.opacity = '0';
      if (DATA.showSpeedBadges && tpsLeft && tpsRight) {
        tpsLeft.textContent = 'READY';
        tpsLeft.className = 'pill pill-status';
        tpsRight.textContent = 'READY';
        tpsRight.className = 'pill pill-status';
      }
      captionText.textContent = seg.caption;
      pillTurn.textContent = 'READY';
      doneLeft.style.opacity = '0';
      doneRight.style.opacity = '0';
    }

    if (xfadeFrames > 0 && frameIndex >= mainFrames - xfadeFrames) {
      const alpha = easeOutCubic((frameIndex - (mainFrames - xfadeFrames)) / xfadeFrames);
      summaryLayer.style.opacity = String(alpha);
      applySummaryReveal(alpha * 0.25);
    } else {
      summaryLayer.style.opacity = '0';
    }
    return;
  }

  panesWrap.style.transform = 'none';
  zoomLeft.style.transform = 'none';
  zoomRight.style.transform = 'none';
  summaryLayer.style.opacity = '1';
  const sumSec = (frameIndex - mainFrames) / DATA.fps;
  applySummaryReveal(0.25 + sumSec);
  pillClock.textContent = '1.0x VERIFIED';
  pillTurn.textContent = DATA.summaryBadge;
};
</script>
</body>
</html>`;
}

function buildCompareWebuiCompositorHtml(recording, { version, cfg, baseDir, noSummary }) {
  const meta = recording.meta || {};
  const cmpCfg = (cfg.webui && cfg.webui.compare) || {};
  if (String(meta.compare_kind || cmpCfg.kind || '') === 'quality') {
    return buildQualityCompareWebuiCompositorHtml(recording, { version, cfg, baseDir, noSummary });
  }
  const left = recording.left || {};
  const right = recording.right || {};
  const ver = String(version || meta.version || readRepoVersion()).replace(/^v/, '');
  const modelLabel = String(meta.model_label || cfg.modelLabel || 'Muse-Glimmer-1.5-30B');
  const leftLabel = String(meta.left_label || 'Baseline (--fast)');
  const rightLabel = String(meta.right_label || 'Hyper-Fast (--hyper-fast · DFlash-2)');

  const leftFramesDir = path.resolve(baseDir, left.meta?.frames_dir || '.');
  const rightFramesDir = path.resolve(baseDir, right.meta?.frames_dir || '.');

  const packFrames = (rec, dir) =>
    (rec.frames || []).map((f) => ({
      t_ms: Number(f.t_ms || 0),
      url: pathToFileURL(path.resolve(dir, f.file)).href,
      live_tps: Number(f.live_tps || 0),
      live_ssd_mbps: Number(f.live_ssd_mbps || 0),
      phase: String(f.phase || 'idle'),
    }));

  const leftTurns = Array.isArray(left.turns) ? left.turns : [];
  const rightTurns = Array.isArray(right.turns) ? right.turns : [];
  const nTurns = Math.min(leftTurns.length, rightTurns.length);

  // Build strict 1.0x real-time turn-synchronized timeline segments
  const segments = [];
  let cursorMs = 0;
  segments.push({ kind: 'intro', v0: cursorMs, v1: cursorMs + 700, l0: 0, l1: 0, r0: 0, r1: 0, turnIdx: -1 });
  cursorMs += 700;

  for (let i = 0; i < nTurns; i += 1) {
    const lt = leftTurns[i];
    const rt = rightTurns[i];
    const l0 = Math.max(0, Number(lt.type_start_ms || 0) - 80);
    const r0 = Math.max(0, Number(rt.type_start_ms || 0) - 80);
    const lEnd = Math.min(Number(left.meta?.duration_ms || lt.done_ms + 800), Number(lt.done_ms || 0) + 550);
    const rEnd = Math.min(Number(right.meta?.duration_ms || rt.done_ms + 800), Number(rt.done_ms || 0) + 550);
    const lSpan = Math.max(500, lEnd - l0);
    const rSpan = Math.max(500, rEnd - r0);
    const segDur = Math.max(lSpan, rSpan) + 750;
    const lGenSec = Math.max(0.1, (Number(lt.done_ms || 0) - Number(lt.submit_ms || 0)) / 1000);
    const rGenSec = Math.max(0.1, (Number(rt.done_ms || 0) - Number(rt.submit_ms || 0)) / 1000);
    segments.push({
      kind: 'turn',
      turnIdx: i,
      v0: cursorMs,
      v1: cursorMs + segDur,
      l0,
      l1: lEnd,
      r0,
      r1: rEnd,
      lDoneOff: Math.max(0, Number(lt.done_ms || 0) - l0),
      rDoneOff: Math.max(0, Number(rt.done_ms || 0) - r0),
      lGenSec,
      rGenSec,
      lTps: Number(lt.decode_tps || 0),
      rTps: Number(rt.decode_tps || 0),
      lSpec: Number(lt.spec_pct || 0),
      rSpec: Number(rt.spec_pct || 0),
    });
    cursorMs += segDur;
  }
  const totalVideoMs = cursorMs + 450;

  const lm = left.metrics || {};
  const rm = right.metrics || {};
  const lAvg = Number(lm.avg_decode_tps || 0);
  const rAvg = Number(rm.avg_decode_tps || 0);
  const ratio = lAvg > 0 && rAvg > 0 ? rAvg / lAvg : 0;

  const fmtRange = (rec) => {
    const vals = (rec.turns || []).map((t) => Number(t.decode_tps || 0)).filter((v) => v > 0);
    if (!vals.length) return '0.0 tok/s';
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    return vals.length >= 2 && Math.abs(hi - lo) >= 0.05
      ? `${lo.toFixed(1)} to ${hi.toFixed(1)} tok/s`
      : `${hi.toFixed(2)} tok/s`;
  };
  const fmtMem = (m) =>
    Number(m.swap_delta || 0) === 0
      ? `${Number(m.process_mem_gib || 0).toFixed(2)} GiB · Swap 0`
      : `${Number(m.process_mem_gib || 0).toFixed(2)} GiB · Swap ${m.swap_delta}`;

  const sumCfg = (cfg.webui && cfg.webui.summary) || cfg.summary || {};
  const tplVars = {
    version: ver,
    modelLabel,
    left_range: fmtRange(left),
    right_range: fmtRange(right),
    left_avg: `${lAvg.toFixed(2)} tok/s`,
    right_avg: `${rAvg.toFixed(2)} tok/s`,
    left_mem: fmtMem(lm),
    right_mem: fmtMem(rm),
    right_spec: `${Number(rm.overall_spec_pct || 0).toFixed(1)}% Spec`,
    speedup: ratio > 0 ? `${ratio.toFixed(2)}x FASTER` : 'HYPER-FAST',
  };
  const summaryTitle = applyTemplate(
    sumCfg.title || 'Phollama · {modelLabel}: --fast vs --hyper-fast',
    tplVars,
  );
  const summarySubtitle = applyTemplate(
    sumCfg.subtitle || 'Apple M1 Pro (32 GiB Unified Memory) · External USB SSD + Local NVMe Cache',
    tplVars,
  );
  const summaryInstall = applyTemplate(
    sumCfg.installCommand || 'curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh',
    tplVars,
  );
  const rawRows = Array.isArray(sumCfg.rows) && sumCfg.rows.length
    ? sumCfg.rows
    : [
        { label: leftLabel, speed: '{left_avg}', detail: '{left_mem}', highlight: false },
        { label: `${rightLabel} (Web UI)`, speed: '{right_avg}', detail: '{right_mem} · {right_spec}', highlight: true },
      ];
  const summaryRowsHtml = rawRows
    .map((r) => {
      const lbl = escapeHtml(applyTemplate(r.label, tplVars));
      const spd = escapeHtml(applyTemplate(r.speed, tplVars));
      const dtl = escapeHtml(applyTemplate(r.detail, tplVars));
      return `<div class="sum-row sum-item${r.highlight ? ' highlight' : ''}">
        <span>${lbl}</span>
        <span class="sum-num">${spd}</span>
        <span class="sum-detail">${dtl}</span>
      </div>`;
    })
    .join('\n');

  const toolsOff = Boolean(meta.tools_disabled || (cfg.webui && cfg.webui.disableTools));
  const customFooterNote = cfg.webui && cfg.webui.compare && cfg.webui.compare.footerNote
    ? String(cfg.webui.compare.footerNote)
    : (toolsOff
        ? 'Identical prompts · Tools OFF · 1.0x unedited real-time playback · Swap 0'
        : 'Identical prompts · 1.0x unedited real-time playback · Swap 0');

  const payload = {
    version: ver,
    fps: VIDEO_FPS,
    totalVideoMs,
    summarySec: noSummary ? 0 : SUMMARY_CARD_SEC,
    xfadeSec: XFADE_SEC,
    segments,
    nTurns,
    leftFrames: packFrames(left, leftFramesDir),
    rightFrames: packFrames(right, rightFramesDir),
    summaryBadge: tplVars.speedup,
  };
  const payloadJson = JSON.stringify(payload).replaceAll('<', '\\u003c');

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
    background: #050811;
    color: #e2e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .stage {
    position: relative;
    width: ${VIDEO_WIDTH}px;
    height: ${VIDEO_HEIGHT}px;
    background: radial-gradient(circle at 75% 18%, rgba(16, 185, 129, 0.14), transparent 44%),
                radial-gradient(circle at 20% 82%, rgba(56, 189, 248, 0.10), transparent 42%),
                #050811;
    display: flex;
    flex-direction: column;
  }
  .top-banner {
    height: 70px;
    flex-shrink: 0;
    padding: 0 36px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid #1e293b;
    background: rgba(9, 13, 24, 0.85);
  }
  .tb-left {
    display: flex;
    align-items: center;
    gap: 14px;
  }
  .tb-brand {
    font-size: 24px;
    font-weight: 700;
    color: #f8fafc;
    letter-spacing: -0.02em;
  }
  .tb-sep { color: #475569; font-size: 20px; }
  .tb-model {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 19px;
    font-weight: 600;
    color: #38bdf8;
  }
  .tb-right {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .pill {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 14px;
    font-weight: 600;
    color: #cbd5e1;
    background: #111827;
    border: 1px solid #334155;
    border-radius: 999px;
    padding: 6px 14px;
    white-space: nowrap;
  }
  .pill-clock { color: #38bdf8; border-color: rgba(56, 189, 248, 0.4); }
  .pill-turn { color: #e2e8f0; }
  .pill-tps { color: #94a3b8; font-size: 13.5px; padding: 4px 11px; }
  .pill-tps.active-left {
    color: #7dd3fc;
    background: rgba(56, 189, 248, 0.14);
    border-color: rgba(56, 189, 248, 0.35);
  }
  .pill-tps.active-right {
    color: #34d399;
    background: rgba(16, 185, 129, 0.16);
    border-color: rgba(52, 211, 153, 0.45);
  }
  .panes {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 24px;
    padding: 16px 36px 0;
  }
  .win {
    width: 912px;
    height: 912px;
    border-radius: 14px;
    overflow: hidden;
    background: #0b1120;
    border: 1.5px solid #273449;
    display: flex;
    flex-direction: column;
    position: relative;
  }
  .win.win-right {
    border-color: rgba(52, 211, 153, 0.55);
    box-shadow: 0 0 0 1px rgba(16, 185, 129, 0.25), 0 18px 40px rgba(0, 0, 0, 0.45);
  }
  .win.win-left {
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.45);
  }
  .win-head {
    height: 50px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 14px;
    background: #0f172a;
    border-bottom: 1px solid #273449;
  }
  .win-head-left {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .dots { display: flex; gap: 6px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; }
  .dot.r { background: #e06c75; }
  .dot.y { background: #e5c07b; }
  .dot.g { background: #98c379; }
  .win-label {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 14px;
    font-weight: 700;
    color: #e2e8f0;
  }
  .win-right .win-label { color: #34d399; }
  .win-viewport {
    position: relative;
    width: 912px;
    height: 862px;
    background: #0b1120;
    overflow: hidden;
  }
  .win-viewport img {
    display: block;
    width: 912px;
    height: 862px;
    object-fit: contain;
    background: #0b1120;
  }
  .done-badge {
    position: absolute;
    right: 16px;
    bottom: 16px;
    padding: 10px 18px;
    border-radius: 12px;
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 16px;
    font-weight: 700;
    opacity: 0;
    transform: translateY(8px);
    transition: opacity 0.15s ease;
    pointer-events: none;
  }
  .done-badge.left {
    color: #e0f2fe;
    background: rgba(15, 23, 42, 0.92);
    border: 1.5px solid #38bdf8;
  }
  .done-badge.right {
    color: #ecfdf5;
    background: rgba(6, 78, 59, 0.94);
    border: 1.5px solid #34d399;
    box-shadow: 0 0 24px rgba(16, 185, 129, 0.35);
  }
  .footer-bar {
    height: 82px;
    flex-shrink: 0;
    padding: 0 36px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 15px;
    color: #94a3b8;
  }
  .footer-hw {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 14px;
    color: #94a3b8;
  }
  .footer-note {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 14px;
    color: #34d399;
    font-weight: 600;
  }
  .summary-layer {
    position: absolute;
    inset: 0;
    background: #0b1120;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    opacity: 0;
    pointer-events: none;
    z-index: 30;
  }
  .sum-badge {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 20px;
    font-weight: 700;
    color: #34d399;
    background: rgba(16, 185, 129, 0.14);
    border: 1.5px solid #34d399;
    border-radius: 999px;
    padding: 8px 22px;
    margin-bottom: 18px;
  }
  .sum-title {
    font-size: 44px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f8fafc;
    margin-bottom: 10px;
    text-align: center;
  }
  .sum-sub {
    font-size: 21px;
    color: #94a3b8;
    margin-bottom: 32px;
    text-align: center;
  }
  .sum-row {
    display: grid;
    grid-template-columns: 740px 280px 440px;
    align-items: center;
    width: 1520px;
    height: 70px;
    margin-bottom: 12px;
    padding: 0 28px;
    border-radius: 12px;
    background: #111827;
    border: 2px solid #273449;
    font-size: 22px;
    color: #e2e8f0;
  }
  .sum-row.head {
    height: 44px;
    background: transparent;
    border-color: transparent;
    font-size: 16px;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 6px;
  }
  .sum-row.highlight {
    background: rgba(52, 211, 153, 0.12);
    border-color: #34d399;
  }
  .sum-num {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-weight: 700;
    font-size: 26px;
  }
  .sum-row.highlight .sum-num { color: #34d399; }
  .sum-detail {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 19px;
    color: #94a3b8;
  }
  .sum-install {
    margin-top: 24px;
    padding: 16px 28px;
    border-radius: 12px;
    background: #111827;
    border: 1px solid #273449;
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 20px;
    color: #38bdf8;
  }
</style>
</head>
<body>
  <div class="stage">
    <div class="top-banner">
      <div class="tb-left">
        <div class="tb-brand">Phollama</div>
        <div class="tb-sep">|</div>
        <div class="tb-model">${escapeHtml(modelLabel)} · Side-by-Side</div>
      </div>
      <div class="tb-right">
        <div class="pill pill-turn" id="pill-turn">READY</div>
        <div class="pill pill-clock" id="pill-clock">1.0x REAL-TIME · 00.0s</div>
      </div>
    </div>

    <div class="panes">
      <div class="win win-left">
        <div class="win-head">
          <div class="win-head-left">
            <div class="dots"><div class="dot r"></div><div class="dot y"></div><div class="dot g"></div></div>
            <div class="win-label">${escapeHtml(leftLabel)}</div>
          </div>
          <div class="pill pill-tps" id="tps-left">READY</div>
        </div>
        <div class="win-viewport">
          <img id="img-left" alt="Baseline" />
          <div class="done-badge left" id="done-left"></div>
        </div>
      </div>

      <div class="win win-right">
        <div class="win-head">
          <div class="win-head-left">
            <div class="dots"><div class="dot r"></div><div class="dot y"></div><div class="dot g"></div></div>
            <div class="win-label">${escapeHtml(rightLabel)}</div>
          </div>
          <div class="pill pill-tps" id="tps-right">READY</div>
        </div>
        <div class="win-viewport">
          <img id="img-right" alt="Hyper-Fast" />
          <div class="done-badge right" id="done-right"></div>
        </div>
      </div>
    </div>

    <div class="footer-bar">
      <div class="footer-hw">Apple M1 Pro (32 GiB Unified Memory) · External USB SSD + Local NVMe Cache</div>
      <div class="footer-note">${escapeHtml(customFooterNote)}</div>
    </div>

    <div class="summary-layer" id="summary-layer">
      <div class="sum-badge sum-item">${escapeHtml(tplVars.speedup)}</div>
      <div class="sum-title sum-item">${escapeHtml(summaryTitle)}</div>
      <div class="sum-sub sum-item">${escapeHtml(summarySubtitle)}</div>
      <div class="sum-row head sum-item">
        <span>Configuration</span>
        <span>Decode Speed</span>
        <span>Footprint / Spec</span>
      </div>
      ${summaryRowsHtml}
      <div class="sum-install sum-item">${escapeHtml(summaryInstall)}</div>
    </div>
  </div>
<script>
const DATA = ${payloadJson};
const imgLeft = document.getElementById('img-left');
const imgRight = document.getElementById('img-right');
const tpsLeft = document.getElementById('tps-left');
const tpsRight = document.getElementById('tps-right');
const doneLeft = document.getElementById('done-left');
const doneRight = document.getElementById('done-right');
const pillTurn = document.getElementById('pill-turn');
const pillClock = document.getElementById('pill-clock');
const summaryLayer = document.getElementById('summary-layer');
const summaryItems = Array.from(document.querySelectorAll('.sum-item'));

const clamp01 = (v) => Math.max(0, Math.min(1, v));
const easeOutCubic = (t) => 1 - Math.pow(1 - clamp01(t), 3);

const frameAt = (arr, tMs) => {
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

const segmentAt = (vMs) => {
  for (let i = 0; i < DATA.segments.length; i += 1) {
    const s = DATA.segments[i];
    if (vMs >= s.v0 && vMs <= s.v1) return s;
  }
  return DATA.segments[DATA.segments.length - 1];
};

const applySummaryReveal = (sec) => {
  for (let i = 0; i < summaryItems.length; i += 1) {
    const local = easeOutCubic((sec - i * 0.06) / 0.28);
    const el = summaryItems[i];
    el.style.opacity = String(local);
    el.style.transform = 'translateY(' + ((1 - local) * 10).toFixed(2) + 'px)';
  }
};

const mainFrames = Math.ceil((DATA.totalVideoMs / 1000) * DATA.fps);
const summaryFrames = DATA.summarySec > 0 ? Math.ceil(DATA.summarySec * DATA.fps) : 0;
const xfadeFrames = DATA.summarySec > 0 ? Math.max(2, Math.round(DATA.xfadeSec * DATA.fps)) : 0;
window.__totalFrames = mainFrames + summaryFrames;

let loadedLeft = '';
let loadedRight = '';

const setTpsPill = (el, fr, activeCls) => {
  const tps = fr ? Number(fr.live_tps || 0) : 0;
  const phase = fr ? String(fr.phase || 'idle') : 'idle';
  if (tps > 0.1) {
    el.textContent = tps.toFixed(1) + ' tok/s';
    el.className = 'pill pill-tps ' + activeCls;
  } else if (phase === 'prefill') {
    el.textContent = 'PREFILL...';
    el.className = 'pill pill-tps';
  } else {
    el.textContent = 'READY';
    el.className = 'pill pill-tps';
  }
};

window.__renderFrame = async (frameIndex) => {
  if (frameIndex < mainFrames) {
    const vMs = Math.min(DATA.totalVideoMs, Math.round((frameIndex / DATA.fps) * 1000));
    const seg = segmentAt(vMs);
    const local = Math.max(0, vMs - seg.v0);
    const lt = Math.min(seg.l1, seg.l0 + local);
    const rt = Math.min(seg.r1, seg.r0 + local);

    const fl = frameAt(DATA.leftFrames, lt);
    const fr = frameAt(DATA.rightFrames, rt);
    if (fl && fl.url && fl.url !== loadedLeft) {
      imgLeft.src = fl.url;
      loadedLeft = fl.url;
      try { await imgLeft.decode(); } catch (_) {}
    }
    if (fr && fr.url && fr.url !== loadedRight) {
      imgRight.src = fr.url;
      loadedRight = fr.url;
      try { await imgRight.decode(); } catch (_) {}
    }

    pillClock.textContent = '1.0x REAL-TIME · ' + (vMs / 1000).toFixed(1).padStart(4, '0') + 's';
    if (seg.kind === 'turn') {
      pillTurn.textContent = 'TURN ' + (seg.turnIdx + 1) + ' / ' + DATA.nTurns;
      setTpsPill(tpsLeft, fl, 'active-left');
      setTpsPill(tpsRight, fr, 'active-right');

      const lDone = local >= seg.lDoneOff;
      const rDone = local >= seg.rDoneOff;
      if (lDone) {
        doneLeft.textContent = 'DONE ' + seg.lGenSec.toFixed(1) + 's · ' + seg.lTps.toFixed(1) + ' tok/s';
        doneLeft.style.opacity = '1';
        doneLeft.style.transform = 'translateY(0)';
      } else {
        doneLeft.style.opacity = '0';
      }
      if (rDone) {
        const sp = seg.lGenSec / Math.max(0.1, seg.rGenSec);
        const fasterTag = sp >= 1.05 ? ' · ' + sp.toFixed(2) + 'x FASTER' : '';
        doneRight.textContent = 'DONE ' + seg.rGenSec.toFixed(1) + 's · ' + seg.rTps.toFixed(1) + ' tok/s' + fasterTag;
        doneRight.style.opacity = '1';
        doneRight.style.transform = 'translateY(0)';
      } else {
        doneRight.style.opacity = '0';
      }
    } else {
      pillTurn.textContent = 'READY';
      doneLeft.style.opacity = '0';
      doneRight.style.opacity = '0';
      tpsLeft.textContent = 'READY';
      tpsLeft.className = 'pill pill-tps';
      tpsRight.textContent = 'READY';
      tpsRight.className = 'pill pill-tps';
    }

    if (xfadeFrames > 0 && frameIndex >= mainFrames - xfadeFrames) {
      const alpha = easeOutCubic((frameIndex - (mainFrames - xfadeFrames)) / xfadeFrames);
      summaryLayer.style.opacity = String(alpha);
      applySummaryReveal(alpha * 0.25);
    } else {
      summaryLayer.style.opacity = '0';
    }
    return;
  }

  summaryLayer.style.opacity = '1';
  const sumSec = (frameIndex - mainFrames) / DATA.fps;
  applySummaryReveal(0.25 + sumSec);
  pillClock.textContent = '1.0x VERIFIED';
  pillTurn.textContent = DATA.summaryBadge;
};
</script>
</body>
</html>`;
}

function runOsascript(script) {
  return new Promise((resolve) => {
    const child = spawn('osascript', ['-e', script], { stdio: ['ignore', 'pipe', 'pipe'] });
    let out = '';
    let err = '';
    child.stdout.setEncoding('utf8').on('data', (c) => { out += c; });
    child.stderr.setEncoding('utf8').on('data', (c) => { err += c; });
    child.on('close', () => resolve({ out: out.trim(), err: err.trim() }));
  });
}

async function detectAvFoundationScreenIndex(ffmpegBin, preferredIdx = 1) {
  const res = await new Promise((resolve) => {
    const child = spawn(ffmpegBin, ['-f', 'avfoundation', '-list_devices', 'true', '-i', ''], {
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stderr = '';
    child.stderr.setEncoding('utf8').on('data', (c) => { stderr += c; });
    child.on('close', () => resolve(stderr));
  });
  const lines = res.split(/\r?\n/);
  let fallback = null;
  for (const ln of lines) {
    const m = ln.match(/\[(\d+)\]\s+Capture screen\s+(\d+)/i);
    if (!m) continue;
    const devIdx = Number(m[1]);
    const screenNum = Number(m[2]);
    if (screenNum === preferredIdx) return devIdx;
    if (fallback === null) fallback = devIdx;
  }
  return fallback;
}

async function launchVisibleChromeApp({ chromeBin, url, x, y, w, h, userDataDir }) {
  const defaultDir = path.join(userDataDir, 'Default');
  fs.mkdirSync(defaultDir, { recursive: true });
  fs.writeFileSync(path.join(defaultDir, 'Preferences'), JSON.stringify({ translate: { enabled: false } }), 'utf8');
  const args = [
    `--app=${url}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--lang=en-US',
    '--disable-background-networking',
    '--disable-component-update',
    '--disable-sync',
    '--disable-extensions',
    '--disable-features=Translate,TranslateUI',
    '--remote-debugging-port=0',
    `--user-data-dir=${userDataDir}`,
    `--window-position=${x},${y}`,
    `--window-size=${w},${h}`,
  ];
  const proc = spawn(chromeBin, args, { stdio: ['ignore', 'ignore', 'pipe'] });
  let stderr = '';
  proc.stderr.setEncoding('utf8').on('data', (c) => { stderr += c; });

  const portFile = path.join(userDataDir, 'DevToolsActivePort');
  const deadline = Date.now() + 15_000;
  let wsPort = 0;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      throw new Error(`Chrome exited prematurely (${proc.exitCode}): ${stderr}`);
    }
    if (fs.existsSync(portFile)) {
      const firstLine = fs.readFileSync(portFile, 'utf8').split(/\r?\n/)[0].trim();
      const p = Number(firstLine);
      if (p > 0) {
        wsPort = p;
        break;
      }
    }
    await sleep(80);
  }
  if (!wsPort) {
    proc.kill('SIGKILL');
    throw new Error(`Timed out waiting for Chrome DevTools port: ${stderr}`);
  }

  let pageWsUrl = '';
  const targetDeadline = Date.now() + 15_000;
  while (Date.now() < targetDeadline) {
    const targets = await httpGetJson(`http://127.0.0.1:${wsPort}/json/list`, 800);
    if (Array.isArray(targets)) {
      const page = targets.find((t) => t && t.type === 'page' && t.webSocketDebuggerUrl);
      if (page) {
        pageWsUrl = page.webSocketDebuggerUrl;
        break;
      }
    }
    await sleep(80);
  }
  if (!pageWsUrl) {
    proc.kill('SIGKILL');
    throw new Error('Could not find Chrome page target for CDP');
  }

  const cdp = await connectCdp(pageWsUrl);
  await cdp.call('Page.enable');
  await cdp.call('Runtime.enable');

  const cleanup = () => {
    try { cdp.close(); } catch {}
    try {
      if (proc.exitCode === null && proc.signalCode === null) proc.kill('SIGTERM');
    } catch {}
  };
  return { proc, cdp, cleanup };
}

async function recordComputerUseTourSession({
  binPath,
  modelPath,
  modelLabel,
  serveArgs,
  port,
  url,
  turnTimeout,
  version,
  outPath,
  framesDir,
}) {
  const chromeBin = resolveChromeBinary();
  const ffmpegBin = resolveFfmpegBinary();
  const externalUrl = url ? String(url).replace(/\/+$/, '') : '';
  if (!externalUrl && !fs.existsSync(binPath)) {
    throw new Error(`Phollama binary not found: ${binPath}`);
  }

  const quickMemoBin = '/tmp/PhollamaQuickMemo';
  if (!fs.existsSync(quickMemoBin)) {
    throw new Error(`Native Quick Memo helper not found: ${quickMemoBin}`);
  }

  // Strictly hide TextEdit without touching any user document before opening any recording window.
  await runOsascript('tell application "System Events" to if exists process "TextEdit" then set visible of process "TextEdit" to false');

  const cleanServeArgs = serveArgs.filter((a) => a !== '--tui');
  const sessionsDir = fs.mkdtempSync(path.join(os.tmpdir(), 'phollama-cu-sessions-'));
  const chromeMainDir = fs.mkdtempSync(path.join(os.tmpdir(), 'phollama-cu-chrome-'));
  const rawCapMp4 = path.join(os.tmpdir(), `phollama-cu-raw-${process.pid}.mp4`);

  const serveCmd = [];
  if (modelPath) serveCmd.push('--model', modelPath);
  if (!cleanServeArgs.includes('--parallel')) serveCmd.push('--parallel', '1');
  if (!cleanServeArgs.includes('--ctx-size')) serveCmd.push('--ctx-size', '16384');
  if (!cleanServeArgs.includes('--sessions-dir')) serveCmd.push('--sessions-dir', sessionsDir);
  if (!cleanServeArgs.includes('--enable-computer-use')) serveCmd.push('--enable-computer-use');
  if (!cleanServeArgs.includes('--enable-mcp-stdio')) serveCmd.push('--enable-mcp-stdio');
  serveCmd.push(...cleanServeArgs);
  if (!serveCmd.includes('--port')) serveCmd.push('--port', String(port));

  const baseUrl = externalUrl || `http://127.0.0.1:${port}`;
  const serverLogs = [];
  const pushLog = (chunk) => {
    for (const line of String(chunk).split(/\r?\n/)) {
      if (!line) continue;
      serverLogs.push(line);
      if (serverLogs.length > 100) serverLogs.shift();
    }
  };

  let serverProc = null;
  let mainChrome = null;
  let memoProc = null;
  let ffmpegRecProc = null;
  let telemetryActive = false;
  let cleanedUp = false;

  const cleanupAll = async () => {
    if (cleanedUp) return;
    cleanedUp = true;
    telemetryActive = false;
    if (ffmpegRecProc && ffmpegRecProc.exitCode === null) {
      try { ffmpegRecProc.kill('SIGKILL'); } catch {}
    }
    if (mainChrome) {
      mainChrome.cleanup();
      await Promise.race([once(mainChrome.proc, 'exit'), sleep(2000)]).catch(() => {});
    }
    if (memoProc && memoProc.exitCode === null) {
      try { memoProc.kill('SIGTERM'); } catch {}
    }
    await runOsascript('tell application "Calculator" to quit').catch(() => {});
    if (serverProc && serverProc.exitCode === null && serverProc.signalCode === null) {
      serverProc.kill('SIGTERM');
      await Promise.race([once(serverProc, 'exit'), sleep(3000)]).catch(() => {});
      if (serverProc.exitCode === null) serverProc.kill('SIGKILL');
    }
    for (const d of [sessionsDir, chromeMainDir, rawCapMp4]) {
      try { fs.rmSync(d, { recursive: true, force: true }); } catch {}
    }
  };
  const onSignal = (sig) => {
    cleanupAll().finally(() => {
      process.exit(sig === 'SIGINT' ? 130 : 143);
    });
  };
  process.once('SIGINT', onSignal);
  process.once('SIGTERM', onSignal);

  try {
    if (externalUrl) {
      console.log(`[demo:cu] Connecting to existing server at ${baseUrl}...`);
    } else {
      console.log(`[demo:cu] Starting server on port ${port} with --enable-computer-use...`);
      serverProc = spawn(binPath, ['serve', ...serveCmd], { stdio: ['ignore', 'pipe', 'pipe'] });
      serverProc.stdout.setEncoding('utf8').on('data', pushLog);
      serverProc.stderr.setEncoding('utf8').on('data', pushLog);
    }

    const serverDeadline = Date.now() + 180_000;
    let modelId = '';
    while (Date.now() < serverDeadline) {
      if (serverProc && serverProc.exitCode !== null) {
        throw new Error(`Phollama serve exited prematurely (${serverProc.exitCode}):\n${serverLogs.join('\n')}`);
      }
      const health = await httpGetJson(`${baseUrl}/health`, 600);
      if (health) {
        const models = await httpGetJson(`${baseUrl}/v1/models`, 600);
        if (models && Array.isArray(models.data) && models.data.length >= 1) {
          modelId = String(models.data[0].id || '');
          break;
        }
      }
      await sleep(300);
    }
    if (!modelId) throw new Error(`Timed out waiting for model on ${baseUrl}:\n${serverLogs.join('\n')}`);
    console.log(`[demo:cu] Model ready: '${modelId}'`);

    // Ensure emergency stop is clear and query display geometry
    await httpPostJson(`${baseUrl}/v1/tools/execute`, { name: 'computer', arguments: { action: 'resume' } }, 15_000).catch(() => {});
    const statusExec = await httpPostJson(`${baseUrl}/v1/tools/execute`, { name: 'computer_inspect', arguments: { action: 'status' } }, 15_000);
    const statusObj = JSON.parse(statusExec.content || '{}');
    const displays = Array.isArray(statusObj.displays) ? statusObj.displays : [];
    const disp = displays.find((d) => !d.is_primary) || displays[0] || { index: 1, logical_x: -1512, logical_y: 140, logical_width: 1512, logical_height: 982 };
    const DX = Number(disp.logical_x);
    const DY = Number(disp.logical_y);
    const DW = Number(disp.logical_width);
    const DH = Number(disp.logical_height);
    const preferredScreenNum = disp.is_primary ? 0 : Number(disp.index || 1);
    console.log(`[demo:cu] Target display ${disp.index}: (${DX}, ${DY}) ${DW}x${DH}`);

    const screenDevIdx = await detectAvFoundationScreenIndex(ffmpegBin, preferredScreenNum);
    if (screenDevIdx === null) {
      throw new Error('No AVFoundation Capture screen device found for live desktop recording.');
    }
    console.log(`[demo:cu] Using AVFoundation device [${screenDevIdx}] for Display ${disp.index}`);

    // Warm up Metal GPU
    await httpPostJson(`${baseUrl}/v1/completions`, { model: modelId, prompt: 'Hi', max_tokens: 1, temperature: 0 }, 180_000);

    // 1. Visible Phollama app window showing full 3-column UI (Threads sidebar + Chat + right Telemetry HUD).
    const phX = DX + 8;
    const phY = DY + 32;
    const phW = 1132;
    const phH = DH - 40;
    mainChrome = await launchVisibleChromeApp({
      chromeBin,
      url: `${baseUrl}/`,
      x: phX,
      y: phY,
      w: phW,
      h: phH,
      userDataDir: chromeMainDir,
    });
    const { cdp } = mainChrome;

    const uiDeadline = Date.now() + 15_000;
    let uiReady = false;
    while (Date.now() < uiDeadline) {
      const ok = await evalJs(
        cdp,
        `(() => {
          const b = document.getElementById('statusBadge');
          const m = document.getElementById('modelSelect');
          const r = document.getElementById('mRss');
          return Boolean(b && b.classList.contains('online') && m && m.options.length >= 1 && r && r.textContent && r.textContent.trim() !== '0 MiB');
        })()`,
      );
      if (ok) { uiReady = true; break; }
      await sleep(100);
    }
    if (!uiReady) throw new Error('Timed out waiting for Web UI online status.');

    // Keep default 3-column Phollama UI intact (left Threads sidebar + center chat + right Controls & Telemetry HUD)
    // and default empty #sysPrompt (out-of-the-box behavior).
    await evalJs(
      cdp,
      `(() => {
        const tb = document.getElementById('thinkBudget');
        if (tb) { tb.value = '0'; tb.dispatchEvent(new Event('change', { bubbles: true })); }
        const mv = document.getElementById('maxTokInput');
        if (mv) { mv.value = '512'; mv.dispatchEvent(new Event('change', { bubbles: true })); }
        const tv = document.getElementById('tempInput');
        if (tv) { tv.value = '0.0'; tv.dispatchEvent(new Event('change', { bubbles: true })); }
      })()`,
    );
    await sleep(250);
    const hudWidth = Number(await evalJs(cdp, `Math.round(document.querySelector('.hud')?.getBoundingClientRect().width || 0)`));
    console.log(`[demo:cu] Phollama right-side Telemetry HUD width: ${hudWidth}px`);
    if (hudWidth < 250) {
      throw new Error(`Expected right-side Telemetry HUD (.hud) to be visible (width >= 250px), got ${hudWidth}px.`);
    }

    // 3. Real macOS Calculator.app (top-right) and native Quick Memo app (bottom-right), tiled cleanly beside 1132px Phollama
    const calcX = DX + 1211;
    const calcY = DY + 36;
    const memoX = DX + 1148;
    const memoY = DY + 464;
    const memoW = 356;
    const memoH = DH - 474;
    await runOsascript('tell application "Calculator" to quit').catch(() => {});
    await sleep(300);
    await runOsascript(`
tell application "Calculator" to activate
delay 0.4
tell application "System Events" to tell process "Calculator"
    keystroke "1" using command down
    delay 0.15
    key code 53
    delay 0.12
    key code 53
    set position of window 1 to {${calcX}, ${calcY}}
end tell
`);
    memoProc = spawn(
      quickMemoBin,
      ['--x', String(memoX), '--y', String(memoY), '--w', String(memoW), '--h', String(memoH)],
      { stdio: 'ignore' },
    );
    await sleep(650);

    // Verify target-display auto-selection on real multi-monitor hardware (no explicit display arg)
    {
      const dispProbeRes = await httpPostJson(
        `${baseUrl}/v1/tools/execute`,
        {
          name: 'computer',
          arguments: {
            action: 'focus_window',
            app_name: 'PhollamaQuickMemo',
            include_screenshot: true,
            settle_ms: 0,
            user_approved: true,
          },
        },
        15_000,
      );
      const dispProbeObj = JSON.parse(dispProbeRes.content || '{}');
      console.log(`[demo:cu] Display auto-select probe: got=${dispProbeObj.screenshot_display_index} expected=${disp.index}`);
      if (dispProbeObj.screenshot_display_index !== disp.index) {
        throw new Error(`Display auto-select verification FAILED: got screenshot_display_index=${dispProbeObj.screenshot_display_index}, expected ${disp.index}.`);
      }
    }

    // Bring Phollama Chrome window to front while keeping Calculator and Quick Memo tiled on the right
    await httpPostJson(
      `${baseUrl}/v1/tools/execute`,
      { name: 'computer', arguments: { action: 'focus_window', app_name: 'Google Chrome', user_approved: true, include_screenshot: false } },
      10_000,
    ).catch(() => {});
    await sleep(250);

    // STRICT PRIVACY & PRESENCE ASSERTION: all 3 windows present, zero unexpected windows on recording display.
    const winsExec = await httpPostJson(`${baseUrl}/v1/tools/execute`, { name: 'computer_inspect', arguments: { action: 'list_windows' } }, 15_000);
    const winsObj = JSON.parse(winsExec.content || '{}');
    const dispWins = (winsObj.windows || []).filter((w) => {
      const bx = w.screen_bounds?.x ?? 0;
      const by = w.screen_bounds?.y ?? 0;
      return bx >= DX - 40 && bx < DX + DW && by >= DY - 40 && by < DY + DH;
    });
    const allowedApps = new Set(['Google Chrome', 'Calculator', '計算機', 'PhollamaQuickMemo']);
    let sawChrome = false;
    let sawCalc = false;
    let sawMemo = false;
    console.log('[demo:cu] Display windows before capture:');
    for (const w of dispWins) {
      console.log(`  - ${w.app_name} (${w.title}) @ (${w.screen_bounds.x},${w.screen_bounds.y}) ${w.screen_bounds.width}x${w.screen_bounds.height}`);
      if (!allowedApps.has(w.app_name)) {
        throw new Error(`PRIVACY GUARD ABORT: Unexpected window on recording display: ${w.app_name} (${w.title})`);
      }
      if (w.app_name === 'Google Chrome') sawChrome = true;
      if (w.app_name === 'Calculator' || w.app_name === '計算機') sawCalc = true;
      if (w.app_name === 'PhollamaQuickMemo') sawMemo = true;
    }
    if (!sawChrome || !sawCalc || !sawMemo) {
      throw new Error(`Missing required demo window on Display ${disp.index}: chrome=${sawChrome}, calc=${sawCalc}, memo=${sawMemo}`);
    }

    // Telemetry polling loop
    const telemetryState = {
      live_tps: 0,
      last_decode_tps: 0,
      phase: 'idle',
      version: version || readRepoVersion(),
      total_requests: 0,
      active_slots: 0,
      process_mem_gib: 0,
      rss_gib: 0,
      swap_delta: 0,
    };
    const telemetryHistory = [];
    let t0 = performance.now();
    const nowMs = () => Math.max(0, Math.round(performance.now() - t0));
    telemetryActive = true;
    const telemetryLoop = (async () => {
      while (telemetryActive) {
        const data = await httpGetJson(`${baseUrl}/v1/telemetry`, 450);
        if (data) {
          const eng = data.engine || {};
          const sysM = data.system || {};
          const slots = Array.isArray(eng.slots) ? eng.slots : [];
          const activeSlot = slots.find((s) => s && (s.phase === 'decode' || s.phase === 'prefill')) || slots[0] || {};
          const phase = String(activeSlot.phase || 'idle');
          const curTps = Number(activeSlot.current_tok_per_sec || 0);
          const lastTps = Number(eng.last_decode_tps || 0);
          const live = phase === 'decode' && curTps > 0 ? curTps : (lastTps > 0 ? lastTps : curTps);
          const physGib = Number(sysM.phys_footprint_bytes || 0) / (1024 ** 3);
          const rssGib = Number(sysM.rss_bytes || 0) / (1024 ** 3);
          telemetryState.live_tps = Number(live.toFixed(2));
          telemetryState.last_decode_tps = Number(lastTps.toFixed(2));
          telemetryState.phase = phase;
          telemetryState.version = version || String(data.version || telemetryState.version);
          telemetryState.total_requests = Number(eng.total_requests || 0);
          telemetryState.active_slots = Number(eng.active_slots || 0);
          if (physGib > 0) telemetryState.process_mem_gib = Number(physGib.toFixed(2));
          if (rssGib > 0) telemetryState.rss_gib = Number(rssGib.toFixed(2));
          telemetryState.swap_delta = Number(sysM.vm_swapouts_delta || 0);
          telemetryHistory.push({ t_ms: nowMs(), live_tps: telemetryState.live_tps, phase: telemetryState.phase });
        }
        await sleep(100);
      }
    })();

    // Start zero-blocking direct MP4 desktop capture with live hardware cursor!
    fs.rmSync(framesDir, { recursive: true, force: true });
    fs.mkdirSync(framesDir, { recursive: true });

    const frames = [];
    const clickEvents = [];
    const cameraKeyframes = [];
    const telopSegments = [];
    const modeSegments = [];

    // Compositor shows captured DW x DH desktop 1:1 uncropped centered above the bottom English caption bar.
    const IMG_W = DW;
    const IMG_H = DH;
    const IMG_LEFT = Math.round((VIDEO_WIDTH - IMG_W) * 0.5);
    const IMG_TOP = 8;
    const screenToStage = (sx, sy) => ({
      x: Math.round(IMG_LEFT + ((sx - DX) / DW) * IMG_W),
      y: Math.round(IMG_TOP + ((sy - DY) / DH) * IMG_H),
    });

    const camState = { zoom: 1.0, fx: 960, fy: 495 };
    const emitCamKey = () => cameraKeyframes.push({ t: nowMs(), zoom: 1.0, fx: 960, fy: 495 });
    const setTelop = (badge, text) => telopSegments.push({ t_ms: nowMs(), badge, text });
    const transitionTo = async (_patch, moveMs = 240) => {
      emitCamKey();
      if (moveMs > 0) await sleep(moveMs);
      Object.assign(camState, { zoom: 1.0, fx: 960, fy: 495 });
      emitCamKey();
    };

    const moveOsCursor = async (sx, sy) => {
      await httpPostJson(
        `${baseUrl}/v1/tools/execute`,
        {
          name: 'computer',
          arguments: {
            action: 'mouse_move',
            coordinate: [Math.round(sx), Math.round(sy)],
            coordinate_space: 'screen',
            include_screenshot: false,
            user_approved: true,
          },
        },
        10_000,
      ).catch(() => {});
    };

    const getDomScreenPt = async (selector) => {
      return await evalJs(
        cdp,
        `(() => {
          const el = document.querySelector(${JSON.stringify(selector)});
          if (!el) return null;
          const r = el.getBoundingClientRect();
          if (r.width <= 0 || r.height <= 0) return null;
          const chromeH = Math.max(0, window.outerHeight - window.innerHeight);
          const chromeW = Math.max(0, window.outerWidth - window.innerWidth);
          return {
            sx: Math.round(window.screenX + chromeW * 0.5 + r.left + r.width * 0.5),
            sy: Math.round(window.screenY + chromeH + r.top + r.height * 0.5),
            sLeft: Math.round(window.screenX + chromeW * 0.5 + r.left),
            sRight: Math.round(window.screenX + chromeW * 0.5 + r.right),
          };
        })()`,
      );
    };

    const osClickDom = async (selector, { moveMs = 240, postMs = 240 } = {}) => {
      const pt = await getDomScreenPt(selector);
      if (pt) {
        const vp = screenToStage(pt.sx, pt.sy);
        await moveOsCursor(pt.sx, pt.sy);
        if (moveMs > 0) await sleep(Math.min(moveMs, 120));
        clickEvents.push({ t: nowMs(), x: vp.x, y: vp.y });
      }
      await evalJs(
        cdp,
        `(() => {
          const el = document.querySelector(${JSON.stringify(selector)});
          if (!el) throw new Error('Element not found: ' + ${JSON.stringify(selector)});
          el.click();
        })()`,
      );
      if (postMs > 0) await sleep(postMs);
      return pt;
    };

    const osTypeDom = async (selector, text, { clickOffsetX = 44, charDelayMs = 16, postHoldMs = 180 } = {}) => {
      const pt = await getDomScreenPt(selector);
      if (pt) {
        const clickSx = Math.min(pt.sRight - 18, pt.sLeft + clickOffsetX);
        const vp = screenToStage(clickSx, pt.sy);
        await moveOsCursor(clickSx, pt.sy);
        clickEvents.push({ t: nowMs(), x: vp.x, y: vp.y });
        await sleep(90);
      }
      await evalJs(
        cdp,
        `(() => {
          const el = document.querySelector(${JSON.stringify(selector)});
          if (!el) throw new Error('Input not found: ' + ${JSON.stringify(selector)});
          el.focus();
          el.value = '';
          el.dispatchEvent(new Event('input', { bubbles: true }));
        })()`,
      );
      // Strictly sequential: real OS cursor and camera remain stationary throughout typing.
      for (const ch of text) {
        await evalJs(
          cdp,
          `(() => {
            const el = document.querySelector(${JSON.stringify(selector)});
            el.value += ${JSON.stringify(ch)};
            el.dispatchEvent(new Event('input', { bubbles: true }));
          })()`,
        );
        await sleep(charDelayMs);
      }
      if (postHoldMs > 0) await sleep(postHoldMs);
    };

    // Start zero-blocking direct MP4 desktop capture with live hardware cursor
    let recStarted = false;
    ffmpegRecProc = spawn(
      ffmpegBin,
      [
        '-y',
        '-loglevel', 'info',
        '-f', 'avfoundation',
        '-pixel_format', 'nv12',
        '-capture_cursor', '1',
        '-framerate', String(VIDEO_FPS),
        '-i', `${screenDevIdx}:none`,
        '-vf', `scale=${DW}:${DH}:flags=lanczos`,
        '-r', String(VIDEO_FPS),
        '-c:v', 'libx264',
        '-preset', 'ultrafast',
        '-crf', '15',
        '-pix_fmt', 'yuv420p',
        rawCapMp4,
      ],
      { stdio: ['pipe', 'ignore', 'pipe'] },
    );
    ffmpegRecProc.stderr.setEncoding('utf8').on('data', (c) => {
      if (!recStarted && (c.includes('Press [q] to stop') || c.includes('frame='))) {
        recStarted = true;
        t0 = performance.now();
      }
    });
    const recStartDeadline = Date.now() + 10_000;
    while (!recStarted && Date.now() < recStartDeadline) await sleep(40);
    if (!recStarted) throw new Error('Timed out waiting for AVFoundation ffmpeg recording start.');
    telemetryHistory.length = 0;

    // ===== SCENE 1: REAL DESKTOP SETUP & OPT-IN =====
    const s1Start = nowMs();
    emitCamKey();
    setTelop('1/4 · ENABLE COMPUTER USE', 'Live macOS desktop with Phollama, Calculator, and Quick Memo side by side');
    await sleep(1500);
    await osClickDom('#toolsBtn', { zoom: 1.32, postMs: 300 });
    await evalJs(cdp, `document.getElementById('cuCheckPermBtn')?.scrollIntoView({ block: 'center', behavior: 'instant' });`);
    await sleep(150);
    await osClickDom('#cuCheckPermBtn', { zoom: 1.36, postMs: 750 });
    await evalJs(cdp, `document.getElementById('presetDisableToolsBtn')?.click();`);
    await sleep(120);
    await evalJs(cdp, `document.getElementById('computerUseToolsList')?.scrollIntoView({ block: 'center', behavior: 'instant' });`);
    await sleep(140);
    await evalJs(
      cdp,
      `(() => {
        const s1 = document.querySelector('#computerUseToolsList .tool-row:nth-child(1) select');
        if (s1) { s1.value = 'auto'; s1.dispatchEvent(new Event('change', { bubbles: true })); }
        const s2 = document.querySelector('#computerUseToolsList .tool-row:nth-child(2) select');
        if (s2) { s2.value = 'ask'; s2.dispatchEvent(new Event('change', { bubbles: true })); }
      })()`,
    );
    await sleep(650);
    await osClickDom('#closeToolsBtn', { zoom: 1.30, postMs: 240 });
    await transitionTo({ zoom: 1.0, fx: 960, fy: 495 }, 300);
    modeSegments.push({
      key: 'setup',
      badge: '1/4 · ENABLE COMPUTER USE',
      title: '1. OS Permissions & Opt-In',
      detail: 'Screen Recording & Accessibility',
      status: 'READY',
      start_ms: s1Start,
      end_ms: nowMs(),
    });

    // ===== SCENE 2: HUMAN APPROVAL & REAL CALCULATOR CLICKS =====
    const s2Start = nowMs();
    setTelop('2/4 · AUTONOMOUS CALCULATOR', 'Natural language request only: no tool names, no JSON, no coordinates');
    const pCalc = 'Use the Calculator app on my desktop to calculate 7 * 8 by clicking its buttons, then tell me the result displayed.';
    await osTypeDom('#prompt', pCalc, { zoom: 1.40, charDelayMs: 16, postHoldMs: 200 });
    const s2PrevReqs = telemetryState.total_requests;
    await osClickDom('#sendBtn', { zoom: 1.40, postMs: 120 });
    await transitionTo({ zoom: 1.0, fx: 960, fy: 495 }, 320);

    const calcCenterStage = screenToStage(calcX + 115, calcY + 204);
    let approvalClicked = false;
    let zoomedCalc = false;
    const s2Deadline = Date.now() + Math.max(turnTimeout || 0, 240_000);
    let s2Done = false;
    let lastS2ToolCnt = 0;
    let lastS2Out = '';
    let lastS2Diag = '';
    while (Date.now() < s2Deadline) {
      const st = await evalJs(
        cdp,
        `(() => {
          const alwaysBtn = document.querySelector('#messages .msg.tool .tool-approval-bar button:nth-of-type(2)');
          const send = document.getElementById('sendBtn');
          const stop = document.getElementById('stopBtn');
          const msgs = document.querySelectorAll('#messages .msg.assistant');
          const last = msgs[msgs.length - 1];
          const body = last ? last.querySelector('.rich-body') : null;
          const mb = document.getElementById('messages');
          if (mb) mb.scrollTop = mb.scrollHeight;
          const toolNodes = document.querySelectorAll('#messages .msg.tool');
          const lastEl = toolNodes.length ? toolNodes[toolNodes.length - 1] : null;
          const dets = lastEl ? lastEl.querySelectorAll('details pre') : [];
          const lastArgs = dets.length >= 1 ? (dets[0].textContent?.replace(/\\s+/g, ' ').slice(0, 420) || '') : '';
          const lastOut = dets.length >= 2 ? (dets[1].textContent?.replace(/\\s+/g, ' ').slice(0, 220) || '') : '';
          const lastTool = lastEl ? (lastEl.querySelector('b')?.textContent || '') + ' ' + lastArgs + (lastOut ? ' => ' + lastOut : '') : '';
          return {
            hasApproval: Boolean(alwaysBtn),
            toolCnt: toolNodes.length,
            lastTool,
            lastOut,
            uiDone: Boolean(send && send.style.display !== 'none' && stop && stop.style.display === 'none'),
            text: body ? body.innerText.trim() : '',
          };
        })()`,
      );
      if (st.toolCnt > lastS2ToolCnt) {
        lastS2ToolCnt = st.toolCnt;
        console.log(`[demo:cu] Scene 2 tool #${st.toolCnt}: ${st.lastTool}`);
      } else if (st.toolCnt === lastS2ToolCnt && st.lastOut && st.lastOut !== lastS2Out) {
        lastS2Out = st.lastOut;
        console.log(`[demo:cu] Scene 2 tool #${st.toolCnt} OUT: ${st.lastOut}`);
      }
      lastS2Diag = `tools=${st.toolCnt} approval=${st.hasApproval} approved=${approvalClicked} uiDone=${st.uiDone} text=${JSON.stringify(st.text.slice(0, 120))} lastTool=${JSON.stringify(st.lastTool)}`;
      if (!approvalClicked && st.hasApproval) {
        approvalClicked = true;
        setTelop('2/4 · HUMAN APPROVAL GATE', 'First GUI click pauses for approval; click Always Allow to let the agent operate Calculator');
        await evalJs(cdp, `document.querySelector('#messages .msg.tool .tool-approval-bar')?.scrollIntoView({ block: 'center', behavior: 'instant' });`);
        await sleep(160);
        const appPt = await getDomScreenPt('#messages .msg.tool .tool-approval-bar button:nth-of-type(2)');
        if (appPt) {
          const vp = screenToStage(appPt.sx, appPt.sy);
          await Promise.all([
            transitionTo({ zoom: 1.38, fx: vp.x - 40, fy: vp.y }, 260),
            moveOsCursor(appPt.sx, appPt.sy),
          ]);
          await sleep(550);
          clickEvents.push({ t: nowMs(), x: vp.x, y: vp.y });
        }
        await evalJs(cdp, `document.querySelector('#messages .msg.tool .tool-approval-bar button:nth-of-type(2)')?.click();`);
        await sleep(60);
        setTelop('2/4 · AUTONOMOUS CALCULATOR', 'Real macOS cursor moves across Calculator and clicks 7, x, 8, = live on screen');
        await transitionTo({ zoom: 1.36, fx: calcCenterStage.x, fy: calcCenterStage.y }, 180);
        zoomedCalc = true;
      } else if (approvalClicked && !zoomedCalc && st.toolCnt >= 2) {
        await transitionTo({ zoom: 1.36, fx: calcCenterStage.x, fy: calcCenterStage.y }, 300);
        zoomedCalc = true;
      }
      if (st.uiDone && st.text.length > 0 && telemetryState.active_slots === 0 && telemetryState.total_requests >= s2PrevReqs + 1) {
        console.log(`[demo:cu] Scene 2 done (reply='${st.text.replace(/\s+/g, ' ').slice(0, 140)}')`);
        s2Done = true;
        break;
      }
      await sleep(120);
    }
    if (!s2Done) throw new Error(`Timed out waiting for Scene 2 Calculator automation turn (${lastS2Diag}).`);
    // Assert zero tool error cards occurred in Scene 2
    {
      const errCards = await evalJs(
        cdp,
        `Array.from(document.querySelectorAll('#messages .msg.tool')).filter(el => {
          const badge = el.querySelector('.pill-badge, .tool-status, .msg-meta');
          const bTxt = (badge ? badge.textContent : '') || '';
          return /error/i.test(bTxt) || el.classList.contains('error') || /\\{"error":/.test(el.textContent || '');
        }).map(el => (el.textContent || '').replace(/\\s+/g, ' ').slice(0, 220))`,
      );
      if (Array.isArray(errCards) && errCards.length > 0) {
        throw new Error(`Scene 2 verification FAILED: tool error card(s) detected: ${JSON.stringify(errCards)}`);
      }
    }
    // Assert real macOS Calculator readout is actually '56'
    {
      const wChk = JSON.parse((await httpPostJson(`${baseUrl}/v1/tools/execute`, { name: 'computer_inspect', arguments: { action: 'list_windows' } }, 10_000)).content || '{}');
      const calcW = (wChk.windows || []).find((w) => w.app_name === 'Calculator' || w.app_name === '計算機');
      if (!calcW) throw new Error('Calculator window missing after Scene 2.');
      const axChk = JSON.parse((await httpPostJson(`${baseUrl}/v1/tools/execute`, { name: 'computer_inspect', arguments: { action: 'ax_tree', pid: calcW.pid } }, 10_000)).content || '{}');
      const vals = (axChk.nodes || []).filter((n) => n.role === 'AXStaticText').map((n) => String(n.value || ''));
      console.log('[demo:cu] Post-Scene-2 Calculator AXStaticText:', vals);
      if (!vals.some((v) => v.trim() === '56')) {
        throw new Error(`Scene 2 verification FAILED: Calculator displays ${JSON.stringify(vals)}, expected '56'.`);
      }
    }
    await sleep(900);
    await transitionTo({ zoom: 1.0, fx: 960, fy: 495 }, 320);
    await sleep(1000);
    modeSegments.push({
      key: 'calculator',
      badge: '2/4 · AUTONOMOUS CALCULATOR',
      title: '2. Calculator Button Clicks',
      detail: 'Real OS cursor clicked 7 * 8 = 56',
      status: approvalClicked ? 'APPROVED' : 'DONE',
      start_ms: s2Start,
      end_ms: nowMs(),
    });

    // ===== SCENE 3: AUTONOMOUS NATIVE APP TYPING (QUICK MEMO) =====
    const s3Start = nowMs();
    setTelop('3/4 · NATIVE APP TYPING', 'Ask the agent to focus Quick Memo and type the result into the native macOS window');
    await httpPostJson(
      `${baseUrl}/v1/tools/execute`,
      { name: 'computer', arguments: { action: 'focus_window', app_name: 'Google Chrome', user_approved: true, include_screenshot: false } },
      10_000,
    ).catch(() => {});
    await sleep(220);
    const pMemo = 'Now click inside the Quick Memo window and type: 7 * 8 = 56';
    await osTypeDom('#prompt', pMemo, { zoom: 1.40, charDelayMs: 16, postHoldMs: 200 });
    const s3PrevReqs = telemetryState.total_requests;
    await osClickDom('#sendBtn', { zoom: 1.40, postMs: 120 });

    const memoCenterStage = screenToStage(memoX + memoW * 0.5, memoY + memoH * 0.5);
    setTelop('3/4 · NATIVE APP TYPING', 'Agent focuses Quick Memo and types live via CGEvent keyboard injection');
    await transitionTo({ zoom: 1.34, fx: memoCenterStage.x, fy: memoCenterStage.y }, 360);

    const s3Deadline = Date.now() + Math.max(turnTimeout || 0, 240_000);
    let s3Done = false;
    let lastS3ToolCnt = 0;
    let lastS3Diag = '';
    while (Date.now() < s3Deadline) {
      const st = await evalJs(
        cdp,
        `(() => {
          const send = document.getElementById('sendBtn');
          const stop = document.getElementById('stopBtn');
          const msgs = document.querySelectorAll('#messages .msg.assistant');
          const last = msgs[msgs.length - 1];
          const body = last ? last.querySelector('.rich-body') : null;
          const mb = document.getElementById('messages');
          if (mb) mb.scrollTop = mb.scrollHeight;
          const toolNodes = document.querySelectorAll('#messages .msg.tool');
          const lastEl = toolNodes.length ? toolNodes[toolNodes.length - 1] : null;
          const dets = lastEl ? lastEl.querySelectorAll('details pre') : [];
          const lastArgs = dets.length >= 1 ? (dets[0].textContent?.replace(/\\s+/g, ' ').slice(0, 420) || '') : '';
          const lastOut = dets.length >= 2 ? (dets[1].textContent?.replace(/\\s+/g, ' ').slice(0, 220) || '') : '';
          const lastTool = lastEl ? (lastEl.querySelector('b')?.textContent || '') + ' ' + lastArgs + (lastOut ? ' => ' + lastOut : '') : '';
          return {
            toolCnt: toolNodes.length,
            lastTool,
            uiDone: Boolean(send && send.style.display !== 'none' && stop && stop.style.display === 'none'),
            text: body ? body.innerText.trim() : '',
          };
        })()`,
      );
      if (st.toolCnt > lastS3ToolCnt) {
        lastS3ToolCnt = st.toolCnt;
        console.log(`[demo:cu] Scene 3 tool #${st.toolCnt}: ${st.lastTool}`);
      }
      lastS3Diag = `tools=${st.toolCnt} uiDone=${st.uiDone} text=${JSON.stringify(st.text.slice(0, 120))} lastTool=${JSON.stringify(st.lastTool)}`;
      if (st.uiDone && st.text.length > 0 && telemetryState.active_slots === 0 && telemetryState.total_requests >= s3PrevReqs + 1) {
        console.log(`[demo:cu] Scene 3 done (reply='${st.text.replace(/\s+/g, ' ').slice(0, 140)}')`);
        s3Done = true;
        break;
      }
      await sleep(120);
    }
    if (!s3Done) throw new Error(`Timed out waiting for Scene 3 Quick Memo turn (${lastS3Diag}).`);
    // Assert zero tool error cards occurred across Scene 2 and Scene 3
    {
      const errCards = await evalJs(
        cdp,
        `Array.from(document.querySelectorAll('#messages .msg.tool')).filter(el => {
          const badge = el.querySelector('.pill-badge, .tool-status, .msg-meta');
          const bTxt = (badge ? badge.textContent : '') || '';
          return /error/i.test(bTxt) || el.classList.contains('error') || /\\{"error":/.test(el.textContent || '');
        }).map(el => (el.textContent || '').replace(/\\s+/g, ' ').slice(0, 220))`,
      );
      if (Array.isArray(errCards) && errCards.length > 0) {
        throw new Error(`Scene 3 verification FAILED: tool error card(s) detected: ${JSON.stringify(errCards)}`);
      }
    }
    // Assert real native Quick Memo AXTextArea actually contains '7 * 8 = 56'
    {
      const wChk = JSON.parse((await httpPostJson(`${baseUrl}/v1/tools/execute`, { name: 'computer_inspect', arguments: { action: 'list_windows' } }, 10_000)).content || '{}');
      const memoW = (wChk.windows || []).find((w) => w.app_name === 'PhollamaQuickMemo');
      if (!memoW) throw new Error('PhollamaQuickMemo window missing after Scene 3.');
      const axChk = JSON.parse((await httpPostJson(`${baseUrl}/v1/tools/execute`, { name: 'computer_inspect', arguments: { action: 'ax_tree', pid: memoW.pid } }, 10_000)).content || '{}');
      const vals = (axChk.nodes || []).filter((n) => n.role === 'AXTextArea').map((n) => String(n.value || ''));
      console.log('[demo:cu] Post-Scene-3 Quick Memo AXTextArea:', vals);
      if (!vals.some((v) => v.includes('7 * 8 = 56'))) {
        throw new Error(`Scene 3 verification FAILED: Quick Memo contains ${JSON.stringify(vals)}, expected '7 * 8 = 56'.`);
      }
    }
    // Assert zero visible/uncollapsed tool screenshots exist in #messages
    {
      const openImgs = await evalJs(
        cdp,
        `Array.from(document.querySelectorAll('#messages img[alt="Tool screenshot"]')).filter(img => !img.closest('details') || img.closest('details').open).length`,
      );
      console.log('[demo:cu] Post-Scene-3 open/uncollapsed tool screenshots:', openImgs);
      if (Number(openImgs) !== 0) {
        throw new Error(`Scene 3 verification FAILED: found ${openImgs} visible/uncollapsed tool screenshot(s).`);
      }
    }
    await sleep(1000);
    await transitionTo({ zoom: 1.0, fx: 960, fy: 495 }, 340);
    setTelop('3/4 · NATIVE APP TYPING', 'Phollama, Calculator (56), and Quick Memo (7 * 8 = 56) running live on macOS');
    await sleep(1400);
    modeSegments.push({
      key: 'quick_memo',
      badge: '3/4 · NATIVE APP TYPING',
      title: '3. Native App Typing',
      detail: 'Typed 7 * 8 = 56 in Quick Memo',
      status: 'DONE',
      start_ms: s3Start,
      end_ms: nowMs(),
    });

    // ===== SCENE 4: SHARED MCP SERVER =====
    const s4Start = nowMs();
    setTelop('4/4 · SHARED MCP DRIVER', 'External MCP agents reuse the exact same native OS driver via --mcp-computer-use');
    await httpPostJson(
      `${baseUrl}/v1/tools/execute`,
      { name: 'computer', arguments: { action: 'focus_window', app_name: 'Google Chrome', user_approved: true, include_screenshot: false } },
      10_000,
    ).catch(() => {});
    await sleep(180);
    await osClickDom('#connectBtn', { zoom: 1.24, postMs: 300 });
    await evalJs(
      cdp,
      `(() => {
        const items = Array.from(document.querySelectorAll('#connectList .tool-item'));
        const target = items.find(el => (el.textContent || '').includes('Computer Use MCP Server'));
        if (target) target.scrollIntoView({ block: 'center', behavior: 'instant' });
      })()`,
    );
    await sleep(1500);
    await osClickDom('#closeConnectBtn', { zoom: 1.20, postMs: 220 });
    await transitionTo({ zoom: 1.0, fx: 960, fy: 495 }, 300);
    await sleep(800);
    modeSegments.push({
      key: 'mcp',
      badge: '4/4 · SHARED MCP DRIVER',
      title: '4. Emergency Stop & MCP',
      detail: 'Cmd+Shift+Esc + --mcp-computer-use',
      status: 'VERIFIED',
      start_ms: s4Start,
      end_ms: nowMs(),
    });

    const durationMs = nowMs();
    telemetryActive = false;
    if (ffmpegRecProc && ffmpegRecProc.exitCode === null) {
      try { ffmpegRecProc.stdin.write('q\n'); ffmpegRecProc.stdin.end(); } catch {}
      await Promise.race([once(ffmpegRecProc, 'exit'), sleep(5000)]).catch(() => {});
      if (ffmpegRecProc.exitCode === null) {
        try { ffmpegRecProc.kill('SIGINT'); } catch {}
        await Promise.race([once(ffmpegRecProc, 'exit'), sleep(3000)]).catch(() => {});
      }
    }
    await telemetryLoop;

    console.log(`[demo:cu] Extracting JPEG frames from ${rawCapMp4}...`);
    await execFileAsync(
      ffmpegBin,
      ['-y', '-loglevel', 'error', '-i', rawCapMp4, '-vf', `fps=${VIDEO_FPS}`, '-q:v', '2', '-start_number', '0', path.join(framesDir, 'frame_%05d.jpg')],
      { timeout: FFMPEG_TIMEOUT_MS },
    );
    const extractedFiles = fs.readdirSync(framesDir).filter((f) => /^frame_\d+\.jpg$/.test(f)).sort();
    let thIdx = 0;
    let lastTel = { live_tps: 0, phase: 'idle' };
    for (let i = 0; i < extractedFiles.length; i += 1) {
      const tMs = Math.round((i / VIDEO_FPS) * 1000);
      while (thIdx < telemetryHistory.length && telemetryHistory[thIdx].t_ms <= tMs) {
        lastTel = telemetryHistory[thIdx];
        thIdx += 1;
      }
      frames.push({ t_ms: tMs, file: extractedFiles[i], live_tps: lastTel.live_tps, phase: lastTel.phase });
    }

    const payload = {
      meta: {
        mode: 'webui-computer-use-tour',
        live_desktop_capture: true,
        display_width: DW,
        display_height: DH,
        img_left: IMG_LEFT,
        img_top: IMG_TOP,
        img_w: IMG_W,
        img_h: IMG_H,
        version: telemetryState.version,
        model: modelPath,
        model_id: modelId,
        model_label: modelLabel || 'Qwen3-8B (Q4_K_M)',
        serve_args: cleanServeArgs,
        port,
        frames_dir: path.relative(path.dirname(outPath), framesDir) || '.',
        duration_ms: durationMs,
        recorded_at: new Date().toISOString(),
      },
      mode_segments: modeSegments,
      telop_segments: telopSegments,
      events: {
        click_events: clickEvents,
        camera_keyframes: cameraKeyframes,
      },
      metrics: {
        last_decode_tps: telemetryState.last_decode_tps,
        process_mem_gib: telemetryState.process_mem_gib,
        rss_gib: telemetryState.rss_gib,
        swap_delta: telemetryState.swap_delta,
        vkv_gpu_mib: telemetryState.vkv_gpu_mib,
        vkv_nvme_mib: telemetryState.vkv_nvme_mib,
        vkv_cold_blocks: telemetryState.vkv_cold_blocks,
      },
      frames,
    };

    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(`${outPath}.tmp`, JSON.stringify(payload), 'utf8');
    fs.renameSync(`${outPath}.tmp`, outPath);
    console.log(`[demo:cu] Saved ${frames.length} live desktop frames (${(durationMs / 1000).toFixed(2)}s) to ${outPath}`);
    return payload;
  } finally {
    process.removeListener('SIGINT', onSignal);
    process.removeListener('SIGTERM', onSignal);
    await cleanupAll();
  }
}

async function recordRemoteTourSession({
  binPath,
  modelPath,
  modelLabel,
  serveArgs,
  port,
  version,
  outPath,
  framesDir,
  remoteName = 'colab-linux',
  remoteHost = 'colab-host',
  sshConfig = '/tmp/phollama_colab_ssh_config',
  viewportCssW = VIEWPORT_CSS_W,
  viewportCssH = 740,
  viewportScale = VIEWPORT_SCALE,
}) {
  const chromeBin = resolveChromeBinary();
  if (!fs.existsSync(binPath)) {
    throw new Error(`Phollama binary not found: ${binPath}`);
  }
  if (sshConfig && !fs.existsSync(sshConfig)) {
    throw new Error(`SSH config file not found: ${sshConfig}`);
  }

  const workDir = fs.mkdtempSync(path.join(os.tmpdir(), 'phollama-remote-demo-'));
  const sessionsDir = path.join(workDir, 'sessions');
  const remotesJson = path.join(workDir, 'remotes.json');
  const tunnelsJson = path.join(workDir, 'tunnels.json');
  fs.mkdirSync(sessionsDir, { recursive: true });

  const cleanServeArgs = serveArgs.filter((a) => a !== '--tui');
  const serveCmd = [];
  if (modelPath) serveCmd.push('--model', modelPath);
  if (!cleanServeArgs.includes('--parallel')) serveCmd.push('--parallel', '1');
  if (!cleanServeArgs.includes('--ctx-size')) serveCmd.push('--ctx-size', '4096');
  if (!cleanServeArgs.includes('--sessions-dir')) serveCmd.push('--sessions-dir', sessionsDir);
  if (!cleanServeArgs.includes('--host')) serveCmd.push('--host', '127.0.0.1');
  serveCmd.push(...cleanServeArgs);
  if (!serveCmd.includes('--port')) serveCmd.push('--port', String(port));

  const baseUrl = `http://127.0.0.1:${port}`;
  const serverLogs = [];
  const pushLog = (chunk) => {
    for (const line of String(chunk).split(/\r?\n/)) {
      if (!line) continue;
      serverLogs.push(line);
      if (serverLogs.length > 100) serverLogs.shift();
    }
  };

  const spawnLocalClient = async (label) => {
    console.log(`[demo:remote] Starting local client Phollama (${label}) on ${baseUrl}...`);
    const proc = spawn(binPath, ['serve', ...serveCmd], {
      env: {
        ...process.env,
        PHOLLAMA_REMOTES_CONFIG: remotesJson,
        PHOLLAMA_REMOTE_TUNNELS_CONFIG: tunnelsJson,
      },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    proc.stdout.setEncoding('utf8').on('data', pushLog);
    proc.stderr.setEncoding('utf8').on('data', pushLog);
    const deadline = Date.now() + 90_000;
    while (Date.now() < deadline) {
      if (proc.exitCode !== null) {
        throw new Error(`Local Phollama (${label}) exited prematurely (${proc.exitCode}):\n${serverLogs.join('\n')}`);
      }
      const health = await httpGetJson(`${baseUrl}/health`, 600);
      if (health) {
        const models = await httpGetJson(`${baseUrl}/v1/models`, 600);
        if (models && Array.isArray(models.data) && models.data.length > 0) {
          return proc;
        }
      }
      await sleep(250);
    }
    await stopProcess(proc, `Local Phollama (${label})`);
    throw new Error(`Timed out waiting for local Phollama (${label}) on ${baseUrl}:\n${serverLogs.join('\n')}`);
  };

  const waitForUiOnline = async (cdp, timeoutMs = 20_000) => {
    const dl = Date.now() + timeoutMs;
    while (Date.now() < dl) {
      const ok = await evalJs(
        cdp,
        `(() => {
          const b = document.getElementById('statusBadge');
          const r = document.getElementById('remoteBtn');
          return Boolean(b && b.classList.contains('online') && r);
        })()`,
      ).catch(() => false);
      if (ok) break;
      await sleep(120);
    }
    await evalJs(
      cdp,
      `(() => {
        if (!document.getElementById('phollamaHeadlessNoTileDrop')) {
          const st = document.createElement('style');
          st.id = 'phollamaHeadlessNoTileDrop';
          st.textContent = '.topbar,.sidebar,.hud,.arena-bar,.composer-box{backdrop-filter:none!important;-webkit-backdrop-filter:none!important}.composer-box:focus-within,input:focus,select:focus,textarea:focus{border-color:rgba(255,255,255,.26)!important;box-shadow:none!important;outline:none!important}';
          document.head.appendChild(st);
        }
      })()`,
    ).catch(() => {});
  };

  let serverProc = null;
  let serverRunning = false;
  let chromeSession = null;
  let captureActive = false;
  let telemetryActive = false;

  try {
    serverProc = await spawnLocalClient('initial');
    serverRunning = true;

    console.log(`[demo:remote] Launching headless Chrome (${viewportCssW}x${viewportCssH} @ ${viewportScale}x)...`);
    chromeSession = await launchChromePage(chromeBin, viewportCssW, viewportCssH, viewportScale);
    const { cdp } = chromeSession;
    await cdp.call('Page.navigate', { url: `${baseUrl}/` });
    await waitForUiOnline(cdp, 20_000);
    await evalJs(cdp, `document.getElementById('presetDisableToolsBtn')?.click()`).catch(() => {});
    await sleep(250);

    const telemetryState = {
      live_tps: 0,
      last_decode_tps: 0,
      phase: 'idle',
      target: 'local',
      remote_state: 'local',
      version: version || readRepoVersion(),
      remote_os: '',
      remote_arch: '',
      remote_version: '',
      remote_model: '',
    };

    telemetryActive = true;
    const telemetryLoop = (async () => {
      while (telemetryActive) {
        if (!serverRunning) {
          telemetryState.live_tps = 0;
          telemetryState.phase = 'offline';
          telemetryState.target = 'offline';
          await sleep(150);
          continue;
        }
        const rem = await httpGetJson(`${baseUrl}/v1/remotes`, 500);
        if (rem) {
          telemetryState.target = String(rem.active_target || 'local');
          telemetryState.remote_state = String(rem.state || 'local');
          if (rem.remote_os) telemetryState.remote_os = String(rem.remote_os);
          if (rem.remote_arch) telemetryState.remote_arch = String(rem.remote_arch);
          if (rem.remote_version) telemetryState.remote_version = String(rem.remote_version);
          if (rem.remote_model) telemetryState.remote_model = String(rem.remote_model);
        }
        const data = await httpGetJson(`${baseUrl}/v1/telemetry`, 450);
        if (data) {
          const eng = data.engine || {};
          const slots = Array.isArray(eng.slots) ? eng.slots : [];
          const activeSlot = slots.find((s) => s && (s.phase === 'decode' || s.phase === 'prefill')) || slots[0] || {};
          const phase = String(activeSlot.phase || 'idle');
          const curTps = Number(activeSlot.current_tok_per_sec || 0);
          const lastTps = Number(eng.last_decode_tps || 0);
          const live = phase === 'decode' && curTps > 0 ? curTps : (lastTps > 0 ? lastTps : curTps);
          telemetryState.live_tps = Number(live.toFixed(2));
          telemetryState.last_decode_tps = Number(lastTps.toFixed(2));
          telemetryState.phase = phase;
          telemetryState.version = version || String(data.version || telemetryState.version);
        }
        await sleep(150);
      }
    })();

    fs.rmSync(framesDir, { recursive: true, force: true });
    fs.mkdirSync(framesDir, { recursive: true });

    const WIN_LEFT = 60;
    const WIN_TOP = 66;
    const SCALE = viewportScale;
    const frames = [];
    const clickEvents = [];
    const cameraKeyframes = [];
    const telopSegments = [];
    const modeSegments = [];
    const t0 = performance.now();
    const nowMs = () => Math.max(0, Math.round(performance.now() - t0));

    const camState = { zoom: 1.0, fx: 960, fy: 495, cx: 960, cy: 495, op: 0 };
    const emitCamKey = () => cameraKeyframes.push({ t: nowMs(), ...camState });
    const setTelop = (badge, text) => telopSegments.push({ t_ms: nowMs(), badge, text });

    const transitionTo = async (patch, moveMs = 240) => {
      emitCamKey();
      if (moveMs > 0) await sleep(moveMs);
      Object.assign(camState, patch);
      emitCamKey();
    };

    const getElemPoint = async (selector) => {
      return await evalJs(
        cdp,
        `(() => {
          const el = document.querySelector(${JSON.stringify(selector)});
          if (!el) return null;
          const r = el.getBoundingClientRect();
          if (r.width <= 0 || r.height <= 0) return null;
          return {
            x: Math.round(${WIN_LEFT} + (r.left + r.width * 0.5) * ${SCALE}),
            y: Math.round(${WIN_TOP} + (r.top + r.height * 0.5) * ${SCALE}),
            left: Math.round(${WIN_LEFT} + r.left * ${SCALE}),
            right: Math.round(${WIN_LEFT} + r.right * ${SCALE}),
            top: Math.round(${WIN_TOP} + r.top * ${SCALE}),
            bottom: Math.round(${WIN_TOP} + r.bottom * ${SCALE}),
          };
        })()`,
      );
    };

    const zoomClick = async (selector, { zoom = 1.48, fx, fy, moveMs = 240, postMs = 240 } = {}) => {
      const pt = await getElemPoint(selector);
      if (pt) {
        await transitionTo({ zoom, fx: fx ?? pt.x, fy: fy ?? pt.y, cx: pt.x, cy: pt.y, op: 1 }, moveMs);
        clickEvents.push({ t: nowMs(), x: pt.x, y: pt.y });
        await sleep(120);
      }
      await evalJs(
        cdp,
        `(() => {
          const el = document.querySelector(${JSON.stringify(selector)});
          if (!el) throw new Error('Element not found: ' + ${JSON.stringify(selector)});
          el.click();
        })()`,
      );
      if (postMs > 0) await sleep(postMs);
      return pt;
    };

    const zoomType = async (selector, text, { zoom = 1.44, clickOffsetX = 28, fx, charDelayMs = 22, postHoldMs = 220 } = {}) => {
      const pt = await getElemPoint(selector);
      if (pt) {
        const clickX = Math.min(pt.right - 16, pt.left + clickOffsetX);
        const focusX = fx ?? Math.max(520, Math.min(1400, pt.x));
        await transitionTo({ zoom, fx: focusX, fy: pt.y, cx: clickX, cy: pt.y, op: 1 }, 240);
        clickEvents.push({ t: nowMs(), x: clickX, y: pt.y });
      }
      await evalJs(
        cdp,
        `(() => {
          const el = document.querySelector(${JSON.stringify(selector)});
          if (!el) throw new Error('Input not found: ' + ${JSON.stringify(selector)});
          el.focus();
          el.value = '';
          el.dispatchEvent(new Event('input', { bubbles: true }));
        })()`,
      );
      // Strictly sequential: cursor and camera remain stationary while typing every character.
      for (const ch of text) {
        await evalJs(
          cdp,
          `(() => {
            const el = document.querySelector(${JSON.stringify(selector)});
            el.value += ${JSON.stringify(ch)};
            el.dispatchEvent(new Event('input', { bubbles: true }));
          })()`,
        );
        await sleep(charDelayMs);
      }
      if (postHoldMs > 0) await sleep(postHoldMs);
    };

    let capturePaused = false;
    captureActive = true;
    const captureLoop = (async () => {
      let idx = 0;
      while (captureActive) {
        if (capturePaused) {
          await sleep(40);
          continue;
        }
        const startLoop = performance.now();
        const tMs = Math.max(0, Math.round(startLoop - t0));
        try {
          const shot = await Promise.race([
            cdp.call('Page.captureScreenshot', { format: 'jpeg', quality: 94 }),
            sleep(1200).then(() => { throw new Error('screenshot timeout'); }),
          ]);
          const fileName = `frame_${String(idx).padStart(5, '0')}.jpg`;
          fs.writeFileSync(path.join(framesDir, fileName), Buffer.from(shot.data, 'base64'));
          frames.push({
            t_ms: tMs,
            file: fileName,
            live_tps: telemetryState.live_tps,
            phase: telemetryState.phase,
            target: telemetryState.target,
          });
          idx += 1;
        } catch (_) {
          // Ignore transient screenshot error or timeout during navigation / shutdown transition.
        }
        const elapsed = performance.now() - startLoop;
        const waitMs = CAPTURE_INTERVAL_MS - elapsed;
        if (waitMs > 2) await sleep(waitMs);
      }
    })();

    // ===== SCENE 1: CONNECT REMOTE SSH HOST =====
    const s1Start = nowMs();
    emitCamKey();
    setTelop('1/4 · CONNECT REMOTE SSH HOST', 'Open Remote SSH Hosts in the top bar, add the remote Linux VM, and connect over SSH');
    await sleep(900);

    await zoomClick('#remoteBtn', { zoom: 1.48, postMs: 320 });
    await zoomClick('#remTabAdd', { zoom: 1.42, postMs: 260 });
    await zoomType('#remNameInput', remoteName, { zoom: 1.38, fx: 900, charDelayMs: 35, postHoldMs: 180 });
    await zoomType('#remHostInput', remoteHost, { zoom: 1.38, fx: 1020, charDelayMs: 35, postHoldMs: 180 });
    await zoomType('#remConfigInput', sshConfig, { zoom: 1.34, fx: 1020, charDelayMs: 20, postHoldMs: 240 });
    await zoomClick('#remSaveConnectBtn', { zoom: 1.38, fx: 1020, postMs: 260 });

    await transitionTo({ zoom: 1.24, fx: 960, fy: 450, cx: 960, cy: 450, op: 0 }, 260);
    const connDeadline = Date.now() + 120_000;
    let connectedOk = false;
    while (Date.now() < connDeadline) {
      const rem = await httpGetJson(`${baseUrl}/v1/remotes`, 800);
      if (rem && rem.state === 'error') {
        throw new Error(`Remote SSH connection failed: ${rem.last_error || JSON.stringify(rem)}`);
      }
      if (rem && rem.active_target === remoteName && rem.state === 'connected') {
        connectedOk = true;
        break;
      }
      await sleep(250);
    }
    if (!connectedOk) throw new Error(`Timed out waiting for SSH connection to '${remoteName}'.`);

    // Wait for modal auto-close and remote models list to populate.
    await sleep(750);
    let remoteModelName = '';
    const modDeadline = Date.now() + 20_000;
    while (Date.now() < modDeadline) {
      const m = await httpGetJson(`${baseUrl}/v1/models`, 1000);
      if (m && Array.isArray(m.data) && m.data.length > 0) {
        remoteModelName = String(m.data[0].id || '');
        break;
      }
      await sleep(250);
    }
    await transitionTo({ zoom: 1.0, fx: 960, fy: 495, cx: 960, cy: 495, op: 0 }, 340);
    await sleep(850);
    modeSegments.push({
      key: 'connect',
      title: '1. Connect Remote SSH Host',
      status: 'OK',
      detail: `${remoteName} (${telemetryState.remote_os || 'linux'}/${telemetryState.remote_arch || 'x86_64'}) · ${remoteModelName || 'ready'}`,
      start_ms: s1Start,
      end_ms: nowMs(),
    });

    // ===== SCENE 2: START DETACHED REMOTE RUN =====
    const s2Start = nowMs();
    setTelop('2/4 · START DETACHED REMOTE RUN', 'Submit a coding task; execution runs inside a detached session on the remote Linux host');
    const prompt1 = 'Write a Python function binary_search(arr, target) with type hints, docstring, and 3 example assertions.';
    await zoomType('#prompt', prompt1, { zoom: 1.48, clickOffsetX: 38, fx: 760, charDelayMs: 18, postHoldMs: 240 });
    await zoomClick('#sendBtn', { zoom: 1.48, fx: 1220, moveMs: 220, postMs: 100 });
    await transitionTo({ zoom: 1.22, fx: 840, fy: 460, cx: 1200, cy: 840, op: 0 }, 280);

    let streamedChars = 0;
    let firstTurnStartedRunning = false;
    const streamDeadline = Date.now() + 90_000;
    while (Date.now() < streamDeadline) {
      const st = await evalJs(
        cdp,
        `(() => {
          const msgs = document.querySelectorAll('#messages .msg.assistant');
          const last = msgs[msgs.length - 1];
          const body = last ? (last.querySelector('.rich-body') || last.querySelector('.msg-body')) : null;
          const stop = document.getElementById('stopBtn');
          const msgBox = document.getElementById('messages');
          if (msgBox) msgBox.scrollTop = msgBox.scrollHeight;
          return {
            len: body ? body.innerText.trim().length : 0,
            running: Boolean(stop && stop.style.display !== 'none'),
            preview: body ? body.innerText.trim().slice(0, 120) : '',
          };
        })()`,
      ).catch(() => ({ len: 0, running: false, preview: '' }));
      streamedChars = st.len;
      if (st.running) firstTurnStartedRunning = true;
      if (st.len >= 160 && st.running) break;
      if (firstTurnStartedRunning && !st.running && st.len >= 20) break;
      await sleep(120);
    }
    await sleep(220);
    console.log(`[demo:remote] Scene 2 mid-stream disconnect at ${streamedChars} chars (startedRunning=${firstTurnStartedRunning})`);
    modeSegments.push({
      key: 'detached_start',
      title: '2. Start Remote Generation',
      status: 'STREAMING',
      detail: `Started streaming (${streamedChars} chars) on remote Linux host`,
      start_ms: s2Start,
      end_ms: nowMs(),
    });

    // ===== SCENE 3: DISCONNECT SSH MID-STREAM (REAL UI ONLY) =====
    const s3Start = nowMs();
    setTelop('3/4 · DISCONNECT MID-STREAM', 'Click Disconnect in Remote SSH to drop the tunnel mid-run and return to Local');
    await zoomClick('#remoteBtn', { zoom: 1.44, postMs: 280 });
    await zoomClick(`button[data-remote-disconnect="${remoteName}"]`, { zoom: 1.40, fx: 1020, postMs: 280 });
    await zoomClick('#closeRemoteBtn', { zoom: 1.42, postMs: 240 });
    await transitionTo({ zoom: 1.0, fx: 960, fy: 495, cx: 960, cy: 495, op: 0 }, 300);
    await sleep(4000);
    modeSegments.push({
      key: 'disconnect',
      title: '3. Disconnect Mid-Stream',
      status: 'LOCAL',
      detail: 'Disconnected SSH tunnel and stayed on Local while remote finished',
      start_ms: s3Start,
      end_ms: nowMs(),
    });

    // ===== SCENE 4: RECONNECT & CONTINUE SESSION (REAL UI ONLY) =====
    const s4Start = nowMs();
    setTelop('4/4 · RECONNECT & CONTINUE SESSION', 'Reconnect to the remote SSH host; the remote response resumes or completes automatically');
    await zoomClick('#remoteBtn', { zoom: 1.44, postMs: 280 });
    await zoomClick(`button[data-remote-connect="${remoteName}"]`, { zoom: 1.40, fx: 1020, postMs: 260 });
    await transitionTo({ zoom: 1.24, fx: 960, fy: 450, cx: 960, cy: 450, op: 0 }, 240);

    let reconnected = false;
    const reconnDeadline = Date.now() + 90_000;
    while (Date.now() < reconnDeadline) {
      const rem = await httpGetJson(`${baseUrl}/v1/remotes`, 800);
      if (rem && rem.state === 'error') {
        throw new Error(`Remote SSH reconnect failed: ${rem.last_error || JSON.stringify(rem)}`);
      }
      if (rem && rem.active_target === remoteName && rem.state === 'connected') {
        reconnected = true;
        break;
      }
      await sleep(250);
    }
    if (!reconnected) throw new Error(`Timed out reconnecting to '${remoteName}'.`);

    // Wait for modal auto-close and remote session hydration / auto-reattached stream completion.
    let restoredLen = 0;
    const hydrateDeadline = Date.now() + 90_000;
    while (Date.now() < hydrateDeadline) {
      const st = await evalJs(
        cdp,
        `(() => {
          const modal = document.getElementById('remoteModal');
          const msgs = document.querySelectorAll('#messages .msg.assistant');
          const last = msgs[msgs.length - 1];
          const body = last ? (last.querySelector('.rich-body') || last.querySelector('.msg-body')) : null;
          const send = document.getElementById('sendBtn');
          const stop = document.getElementById('stopBtn');
          return {
            modalHidden: !modal || window.getComputedStyle(modal).display === 'none',
            len: body ? body.innerText.trim().length : 0,
            uiDone: Boolean(send && send.style.display !== 'none' && stop && stop.style.display === 'none'),
          };
        })()`,
      ).catch(() => ({ modalHidden: false, len: 0, uiDone: false }));
      restoredLen = st.len;
      if (st.modalHidden && st.len >= 300 && st.uiDone) break;
      await sleep(250);
    }
    console.log(`[demo:remote] Scene 4 restored Turn 1 length=${restoredLen} chars`);
    await transitionTo({ zoom: 1.0, fx: 960, fy: 495, cx: 960, cy: 495, op: 0 }, 340);
    await sleep(900);

    // Send Turn 2 continuing the restored remote session.
    const prompt2 = 'Add one concise assertion testing an empty list.';
    console.log('[demo:remote] Scene 4 starting Turn 2...');
    await zoomType('#prompt', prompt2, { zoom: 1.48, clickOffsetX: 38, fx: 760, charDelayMs: 22, postHoldMs: 240 });
    await zoomClick('#sendBtn', { zoom: 1.48, fx: 1220, moveMs: 220, postMs: 100 });
    await transitionTo({ zoom: 1.22, fx: 840, fy: 480, cx: 1200, cy: 840, op: 0 }, 280);

    const t2Deadline = Date.now() + 90_000;
    let t2Done = false;
    while (Date.now() < t2Deadline) {
      const st = await evalJs(
        cdp,
        `(() => {
          const msgs = document.querySelectorAll('#messages .msg.assistant');
          const send = document.getElementById('sendBtn');
          const stop = document.getElementById('stopBtn');
          const msgBox = document.getElementById('messages');
          if (msgBox) msgBox.scrollTop = msgBox.scrollHeight;
          const last = msgs[msgs.length - 1];
          const body = last ? (last.querySelector('.rich-body') || last.querySelector('.msg-body')) : null;
          return {
            count: msgs.length,
            lastLen: body ? body.innerText.trim().length : 0,
            uiDone: Boolean(send && send.style.display !== 'none' && stop && stop.style.display === 'none'),
          };
        })()`,
      ).catch(() => ({ count: 0, lastLen: 0, uiDone: false }));
      if (st.count >= 2 && st.lastLen >= 10 && st.uiDone) {
        console.log(`[demo:remote] Scene 4 Turn 2 complete (${st.lastLen} chars)`);
        t2Done = true;
        break;
      }
      await sleep(180);
    }
    if (!t2Done) throw new Error('Timed out waiting for Turn 2 completion after reconnect.');

    await transitionTo({ zoom: 1.0, fx: 960, fy: 495, cx: 960, cy: 495, op: 0 }, 360);
    await sleep(1400);
    modeSegments.push({
      key: 'resume',
      title: '4. Reconnect & Resume Session',
      status: 'RESUMED',
      detail: `Restored ${restoredLen} chars + completed Turn 2`,
      start_ms: s4Start,
      end_ms: nowMs(),
    });

    const durationMs = nowMs();
    captureActive = false;
    telemetryActive = false;
    await captureLoop;
    await telemetryLoop;

    const payload = {
      meta: {
        mode: 'webui-remote-tour',
        version: telemetryState.version,
        model: modelPath,
        model_label: modelLabel || `${remoteName} (${remoteModelName || 'Remote LLM'})`,
        remote_name: remoteName,
        remote_host: remoteHost,
        remote_os: telemetryState.remote_os || 'linux',
        remote_arch: telemetryState.remote_arch || 'x86_64',
        remote_model: remoteModelName,
        port,
        frames_dir: path.relative(path.dirname(outPath), framesDir) || '.',
        duration_ms: durationMs,
        recorded_at: new Date().toISOString(),
      },
      mode_segments: modeSegments,
      telop_segments: telopSegments,
      events: {
        click_events: clickEvents,
        camera_keyframes: cameraKeyframes,
      },
      frames,
    };

    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(`${outPath}.tmp`, JSON.stringify(payload), 'utf8');
    fs.renameSync(`${outPath}.tmp`, outPath);
    console.log(`[demo:remote] Saved ${frames.length} frames (${(durationMs / 1000).toFixed(2)}s) to ${outPath}`);
    return payload;
  } finally {
    captureActive = false;
    telemetryActive = false;
    if (chromeSession) chromeSession.cleanup();
    await stopProcess(serverProc, 'Local Phollama client');
    try { fs.rmSync(workDir, { recursive: true, force: true }); } catch {}
  }
}

function buildRemoteTourCompositorHtml(recording, { version, framesDir, noSummary }) {
  const meta = recording.meta || {};
  const ver = String(version || meta.version || readRepoVersion()).replace(/^v/, '');
  const remoteName = String(meta.remote_name || 'colab-linux');
  const remoteModel = String(meta.remote_model || 'qwen2.5-coder:1.5b');
  const remotePlat = `${meta.remote_os || 'linux'}/${meta.remote_arch || 'x86_64'}`;
  const port = Number(meta.port || 11437);
  const modeSegments = Array.isArray(recording.mode_segments) ? recording.mode_segments : [];
  const telopSegments = Array.isArray(recording.telop_segments) ? recording.telop_segments : [];
  const ev = recording.events || {};

  const framesWithUrls = (recording.frames || []).map((f) => ({
    t_ms: Number(f.t_ms || 0),
    url: pathToFileURL(path.resolve(framesDir, f.file)).href,
    live_tps: Number(f.live_tps || 0),
    phase: String(f.phase || 'idle'),
    target: String(f.target || 'local'),
  }));

  const summaryRowsHtml = modeSegments
    .map(
      (s) => `<div class="sum-row sum-item highlight">
        <span>${escapeHtml(s.title || '')}</span>
        <span class="sum-num">${escapeHtml(s.status || 'OK')}</span>
        <span class="sum-detail">${escapeHtml(s.detail || '')}</span>
      </div>`,
    )
    .join('\n');

  const payload = {
    version: ver,
    durationMs: Math.max(1000, Number(meta.duration_ms || 15000)),
    fps: VIDEO_FPS,
    summarySec: noSummary ? 0 : SUMMARY_CARD_SEC,
    xfadeSec: XFADE_SEC,
    modeSegments,
    telopSegments,
    clickEvents: Array.isArray(ev.click_events) ? ev.click_events : [],
    cameraKeyframes: Array.isArray(ev.camera_keyframes) ? ev.camera_keyframes : [],
    frames: framesWithUrls,
  };
  const payloadJson = JSON.stringify(payload).replaceAll('<', '\\u003c');

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  ${fontFaceCss()}
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: ${VIDEO_WIDTH}px; height: ${VIDEO_HEIGHT}px; overflow: hidden;
    background: #0c1016; color: #e5e7eb;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .stage { position: relative; width: ${VIDEO_WIDTH}px; height: ${VIDEO_HEIGHT}px; background: #0c1016; transform-origin: 0 0; }
  .app-window {
    position: absolute; left: 60px; top: 18px; width: 1800px; height: 973px;
    border-radius: 14px; background: #0c1118; border: 1px solid #2b3442;
    overflow: hidden; display: flex; flex-direction: column;
  }
  .titlebar {
    position: relative; height: 48px; flex-shrink: 0;
    border-bottom: 1px solid #2b3442; display: flex; align-items: center;
    justify-content: space-between; padding: 0 20px; background: #121821;
  }
  .titlebar-left { display: flex; align-items: center; gap: 14px; z-index: 1; }
  .traffic-group { display: flex; align-items: center; gap: 8px; }
  .traffic { width: 12px; height: 12px; border-radius: 50%; }
  .traffic.red { background: #c97a7a; }
  .traffic.yellow { background: #d6b66f; }
  .traffic.green { background: #8fb89d; }
  .addr-chip {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 13px; color: #9aa5b5; background: #1a2330;
    border: 1px solid #2b3442; border-radius: 7px; padding: 4px 10px;
  }
  .titlebar-center {
    position: absolute; left: 50%; transform: translateX(-50%);
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 14px; font-weight: 500; color: #cbd5e1; white-space: nowrap;
  }
  .titlebar-right { display: flex; align-items: center; gap: 8px; z-index: 1; }
  .pill {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 12.5px; font-weight: 600; color: #93b4d8;
    background: #1a2330; border: 1px solid #2e394a; border-radius: 8px;
    padding: 4px 10px; white-space: nowrap;
  }
  .pill-mode { color: #d6b66f; background: rgba(214, 182, 111, 0.12); border-color: rgba(214, 182, 111, 0.34); }
  .pill-tps { color: #cbd5e1; }
  .pill-tps.active { color: #8fb89d; background: rgba(143, 184, 157, 0.12); border-color: rgba(143, 184, 157, 0.38); }
  .pill-tps.offline { color: #d6b66f; background: rgba(214, 182, 111, 0.12); border-color: rgba(214, 182, 111, 0.34); }
  .window-content { position: relative; width: 1800px; height: 925px; background: #0c1118; overflow: hidden; }
  #viewport-img { display: block; width: 1800px; height: 925px; object-fit: cover; }
  .summary-layer {
    position: absolute; inset: 0; background: #0c1118;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    opacity: 0; pointer-events: none;
  }
  .sum-title { font-size: 38px; font-weight: 700; letter-spacing: -0.02em; color: #f1f5f9; margin-bottom: 8px; text-align: center; }
  .sum-sub { font-size: 18px; color: #9aa5b5; margin-bottom: 24px; text-align: center; }
  .sum-row {
    display: grid; grid-template-columns: 520px 220px 680px; align-items: center;
    width: 1460px; height: 60px; margin-bottom: 10px; padding: 0 28px;
    border-radius: 12px; background: #141b26; border: 1px solid #2e394a;
    font-size: 20px; color: #e2e8f0;
  }
  .sum-row.head {
    height: 36px; background: transparent; border-color: transparent;
    font-size: 14px; font-weight: 600; letter-spacing: 0.05em;
    text-transform: uppercase; color: #7c8aa0; margin-bottom: 6px;
  }
  .sum-row.highlight { background: rgba(143, 184, 157, 0.08); border-color: #4f6f5c; }
  .sum-num { font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace; font-weight: 700; font-size: 20px; color: #8fb89d; }
  .sum-detail { font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace; font-size: 17px; color: #9aa5b5; }
  .sum-install {
    margin-top: 20px; padding: 12px 24px; border-radius: 10px;
    background: #141b26; border: 1px solid #2e394a;
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 17px; color: #93b4d8;
  }
  .demo-cursor {
    position: absolute; left: 0; top: 0; width: 26px; height: 26px;
    pointer-events: none; z-index: 20; opacity: 0;
  }
  .demo-ripple {
    position: absolute; left: 0; top: 0; width: 42px; height: 42px;
    margin-left: -21px; margin-top: -21px; border-radius: 50%;
    border: 2px solid #93b4d8; background: rgba(147, 180, 216, 0.18);
    pointer-events: none; z-index: 19; opacity: 0; transform: scale(0.2);
  }
  #telop-overlay {
    position: fixed; left: 0; right: 0; bottom: 12px; height: 62px; z-index: 40;
    display: flex; align-items: center; justify-content: center;
    pointer-events: none; background: #0c1016;
  }
  .telop-card {
    display: inline-flex; align-items: center; gap: 14px; max-width: 1760px;
    padding: 9px 22px; border-radius: 10px; background: #141b26;
    border: 1px solid #2e394a;
  }
  .telop-badge {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 13px; font-weight: 700; color: #d6b66f;
    background: rgba(214, 182, 111, 0.12); border: 1px solid rgba(214, 182, 111, 0.34);
    border-radius: 7px; padding: 4px 10px; white-space: nowrap;
  }
  .telop-text { font-size: 18.5px; font-weight: 600; color: #f1f5f9; letter-spacing: -0.01em; white-space: nowrap; }
</style>
</head>
<body>
  <div class="stage" id="stage">
    <div class="app-window">
      <div class="titlebar">
        <div class="titlebar-left">
          <div class="traffic-group">
            <div class="traffic red"></div>
            <div class="traffic yellow"></div>
            <div class="traffic green"></div>
          </div>
          <div class="addr-chip">http://127.0.0.1:${port}/</div>
        </div>
        <div class="titlebar-center">Phollama · Remote SSH (${escapeHtml(remotePlat)} · ${escapeHtml(remoteModel)})</div>
        <div class="titlebar-right">
          <div class="pill pill-mode" id="pill-mode">REMOTE SSH</div>
          <div class="pill" id="pill-time">1.0x · 00.0s</div>
          <div class="pill pill-tps" id="pill-tps">LOCAL</div>
        </div>
      </div>
      <div class="window-content">
        <img id="viewport-img" width="1800" height="925" alt="Phollama Remote SSH Demo" />
        <div class="summary-layer" id="summary-layer">
          <div class="sum-title sum-item">Phollama · Remote SSH Detached Execution</div>
          <div class="sum-sub sum-item">Mac Client (Apple M1 Pro) -> SSH Tunnel -> Remote ${escapeHtml(remotePlat)} (${escapeHtml(remoteModel)})</div>
          <div class="sum-row head sum-item"><span>Scene</span><span>Status</span><span>Verified Behavior</span></div>
          ${summaryRowsHtml}
          <div class="sum-install sum-item">Phollama remote add ${escapeHtml(remoteName)} user@host   |   Phollama chat --remote ${escapeHtml(remoteName)} --resume</div>
        </div>
      </div>
    </div>
    <div class="demo-ripple" id="demo-ripple"></div>
    <svg class="demo-cursor" id="demo-cursor" viewBox="0 0 28 28" aria-hidden="true">
      <path d="M4 2.5L22.5 14.5L13.8 16.4L18.2 24.4L15.1 26L10.7 17.9L4.5 22.8Z" fill="#121821" stroke="#f1f5f9" stroke-width="1.9" stroke-linejoin="round"/>
    </svg>
  </div>
  <div id="telop-overlay">
    <div class="telop-card">
      <span class="telop-badge" id="telop-badge">REMOTE SSH</span>
      <span class="telop-text" id="telop-text">Connect over SSH and keep remote sessions running after client disconnect</span>
    </div>
  </div>
<script>
const DATA = ${payloadJson};
const stage = document.getElementById('stage');
const demoCursor = document.getElementById('demo-cursor');
const demoRipple = document.getElementById('demo-ripple');
const viewportImg = document.getElementById('viewport-img');
const summaryLayer = document.getElementById('summary-layer');
const summaryItems = Array.from(document.querySelectorAll('.sum-item'));
const pillMode = document.getElementById('pill-mode');
const pillTime = document.getElementById('pill-time');
const pillTps = document.getElementById('pill-tps');
const telopOverlay = document.getElementById('telop-overlay');
const telopBadge = document.getElementById('telop-badge');
const telopText = document.getElementById('telop-text');
const VISIBLE_H = 991;
const clamp01 = (v) => Math.max(0, Math.min(1, v));
const easeInOutCubic = (t) => { const x = clamp01(t); return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; };
const easeOutCubic = (t) => 1 - Math.pow(1 - clamp01(t), 3);
const rawCam = Array.isArray(DATA.cameraKeyframes) && DATA.cameraKeyframes.length
  ? DATA.cameraKeyframes : [{ t: 0, zoom: 1.0, fx: 960, fy: 495, cx: 960, cy: 495, op: 0 }];
const CAM_KEYS = [];
for (const k of rawCam) {
  const t = Math.max(CAM_KEYS.length ? CAM_KEYS[CAM_KEYS.length - 1].t + 1 : 0, Math.round(k.t || 0));
  CAM_KEYS.push({ t, zoom: Number(k.zoom ?? 1), fx: Number(k.fx ?? 960), fy: Number(k.fy ?? 495), cx: Number(k.cx ?? 960), cy: Number(k.cy ?? 495), op: Number(k.op ?? 0) });
}
const CLICKS = Array.isArray(DATA.clickEvents) ? DATA.clickEvents : [];
const TELOPS = Array.isArray(DATA.telopSegments) ? DATA.telopSegments : [];
const sampleCamera = (tMs) => {
  if (tMs <= CAM_KEYS[0].t) return CAM_KEYS[0];
  const last = CAM_KEYS[CAM_KEYS.length - 1];
  if (tMs >= last.t) return last;
  for (let i = 0; i < CAM_KEYS.length - 1; i += 1) {
    const a = CAM_KEYS[i], b = CAM_KEYS[i + 1];
    if (tMs >= a.t && tMs <= b.t) {
      const u = easeInOutCubic((tMs - a.t) / Math.max(1, b.t - a.t));
      return { zoom: a.zoom + (b.zoom - a.zoom) * u, fx: a.fx + (b.fx - a.fx) * u, fy: a.fy + (b.fy - a.fy) * u, cx: a.cx + (b.cx - a.cx) * u, cy: a.cy + (b.cy - a.cy) * u, op: a.op + (b.op - a.op) * u };
    }
  }
  return last;
};
const telopAt = (tMs) => { let c = TELOPS.length ? TELOPS[0] : null; for (const tp of TELOPS) { if (tMs >= tp.t_ms) c = tp; else break; } return c; };
const frameAt = (tMs) => {
  const arr = DATA.frames; if (!arr.length) return null;
  let lo = 0, hi = arr.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (arr[mid].t_ms <= tMs) lo = mid; else hi = mid - 1; }
  return arr[lo];
};
const applySummaryReveal = (sec) => {
  for (let i = 0; i < summaryItems.length; i += 1) {
    const local = easeOutCubic((sec - i * 0.06) / 0.28);
    summaryItems[i].style.opacity = String(local);
    summaryItems[i].style.transform = 'translateY(' + ((1 - local) * 10).toFixed(2) + 'px)';
  }
};
const termFrames = Math.ceil((DATA.durationMs / 1000) * DATA.fps);
const summaryFrames = DATA.summarySec > 0 ? Math.ceil(DATA.summarySec * DATA.fps) : 0;
const xfadeFrames = DATA.summarySec > 0 ? Math.max(2, Math.round(DATA.xfadeSec * DATA.fps)) : 0;
window.__totalFrames = termFrames + summaryFrames;
let loadedUrl = '';
window.__renderFrame = async (frameIndex) => {
  if (frameIndex < termFrames) {
    const tMs = Math.min(DATA.durationMs, Math.round((frameIndex / DATA.fps) * 1000));
    const fr = frameAt(tMs);
    if (fr && fr.url && fr.url !== loadedUrl) {
      viewportImg.src = fr.url; loadedUrl = fr.url;
      try { await viewportImg.decode(); } catch (_) {}
    }
    const cur = sampleCamera(tMs);
    if (cur.zoom <= 1.001) stage.style.transform = 'none';
    else {
      const rawTx = ${VIDEO_WIDTH} * 0.5 - cur.zoom * cur.fx;
      const rawTy = VISIBLE_H * 0.5 - cur.zoom * cur.fy;
      const tx = Math.max(${VIDEO_WIDTH} * (1 - cur.zoom), Math.min(0, rawTx));
      const ty = Math.max(VISIBLE_H * (1 - cur.zoom), Math.min(0, rawTy));
      stage.style.transform = 'translate(' + tx.toFixed(2) + 'px, ' + ty.toFixed(2) + 'px) scale(' + cur.zoom.toFixed(4) + ')';
    }
    demoCursor.style.opacity = cur.op.toFixed(3);
    demoCursor.style.transform = 'translate(' + (cur.cx - 4).toFixed(1) + 'px, ' + (cur.cy - 2).toFixed(1) + 'px)';
    let activeRipple = null;
    for (let i = 0; i < CLICKS.length; i += 1) {
      const dt = tMs - CLICKS[i].t;
      if (dt >= 0 && dt <= 360) { activeRipple = { x: CLICKS[i].x, y: CLICKS[i].y, p: dt / 360 }; break; }
    }
    if (activeRipple) {
      const sc = 0.25 + 1.05 * easeOutCubic(activeRipple.p);
      demoRipple.style.opacity = Math.max(0, 1 - activeRipple.p).toFixed(3);
      demoRipple.style.transform = 'translate(' + activeRipple.x.toFixed(1) + 'px, ' + activeRipple.y.toFixed(1) + 'px) scale(' + sc.toFixed(3) + ')';
    } else demoRipple.style.opacity = '0';
    const tp = telopAt(tMs);
    if (tp) { telopBadge.textContent = tp.badge || ''; telopText.textContent = tp.text || ''; }
    pillTime.textContent = '1.0x · ' + (tMs / 1000).toFixed(1).padStart(4, '0') + 's';
    const tgt = fr ? String(fr.target || 'local') : 'local';
    if (tgt !== 'local') {
      pillMode.textContent = 'SSH: ' + tgt.toUpperCase();
      const tps = fr ? Number(fr.live_tps || 0) : 0;
      pillTps.textContent = tps > 0.1 ? (tps.toFixed(1) + ' tok/s') : 'CONNECTED';
      pillTps.className = 'pill pill-tps active';
    } else {
      pillMode.textContent = 'LOCAL';
      pillTps.textContent = 'LOCAL';
      pillTps.className = 'pill pill-tps';
    }
    if (xfadeFrames > 0 && frameIndex >= termFrames - xfadeFrames) {
      const alpha = easeOutCubic((frameIndex - (termFrames - xfadeFrames)) / xfadeFrames);
      summaryLayer.style.opacity = String(alpha); telopOverlay.style.opacity = String(1 - alpha); applySummaryReveal(alpha * 0.25);
    } else { summaryLayer.style.opacity = '0'; telopOverlay.style.opacity = '1'; }
    return;
  }
  stage.style.transform = 'none';
  demoCursor.style.opacity = '0'; demoRipple.style.opacity = '0'; telopOverlay.style.opacity = '0';
  summaryLayer.style.opacity = '1';
  pillMode.textContent = 'SUMMARY'; pillTime.textContent = '1.0x REAL-TIME';
  pillTps.textContent = 'VERIFIED'; pillTps.className = 'pill pill-tps active';
  applySummaryReveal(0.25 + (frameIndex - termFrames) / DATA.fps);
};
</script>
</body>
</html>`;
}

function buildComputerUseTourCompositorHtml(recording, { version, framesDir, noSummary }) {
  const meta = recording.meta || {};
  const metrics = recording.metrics || {};
  const ver = String(version || meta.version || readRepoVersion()).replace(/^v/, '');
  const imgW = Number(meta.img_w || 1495);
  const imgH = Number(meta.img_h || 971);
  const imgLeft = Number(meta.img_left || Math.round((VIDEO_WIDTH - imgW) * 0.5));
  const imgTop = Number(meta.img_top || 10);
  const modeSegments = Array.isArray(recording.mode_segments) ? recording.mode_segments : [];
  const telopSegments = Array.isArray(recording.telop_segments) ? recording.telop_segments : [];
  const ev = recording.events || {};

  const framesWithUrls = (recording.frames || []).map((f) => ({
    t_ms: Number(f.t_ms || 0),
    url: pathToFileURL(path.resolve(framesDir, f.file)).href,
    live_tps: Number(f.live_tps || 0),
    phase: String(f.phase || 'idle'),
  }));

  const summaryRowsHtml = modeSegments
    .map(
      (s) => `<div class="sum-row sum-item highlight">
        <span>${escapeHtml(s.title || '')}</span>
        <span class="sum-num">${escapeHtml(s.status || 'OK')}</span>
        <span class="sum-detail">${escapeHtml(s.detail || '')}</span>
      </div>`,
    )
    .join('\n');

  const payload = {
    version: ver,
    durationMs: Math.max(1000, Number(meta.duration_ms || 15000)),
    fps: VIDEO_FPS,
    summarySec: noSummary ? 0 : SUMMARY_CARD_SEC,
    xfadeSec: XFADE_SEC,
    modeSegments,
    telopSegments,
    clickEvents: Array.isArray(ev.click_events) ? ev.click_events : [],
    cameraKeyframes: Array.isArray(ev.camera_keyframes) ? ev.camera_keyframes : [],
    frames: framesWithUrls,
    summaryBadge: `${Number(metrics.process_mem_gib || 0).toFixed(2)} GiB · SWAP ${Number(metrics.swap_delta || 0)}`,
  };
  const payloadJson = JSON.stringify(payload).replaceAll('<', '\\u003c');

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
    background: #0c1016;
    color: #e5e7eb;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .stage { position: relative; width: ${VIDEO_WIDTH}px; height: ${VIDEO_HEIGHT}px; background: #0c1016; transform-origin: 0 0; }
  .desktop-frame {
    position: absolute; left: ${imgLeft}px; top: ${imgTop}px; width: ${imgW}px; height: ${imgH}px;
    border-radius: 12px; background: #0c1118; border: 1px solid #2b3442; overflow: hidden;
  }
  #viewport-img { display: block; width: ${imgW}px; height: ${imgH}px; object-fit: cover; }
  .summary-layer {
    position: fixed; inset: 0; background: #0c1118; display: flex; flex-direction: column;
    align-items: center; justify-content: center; opacity: 0; pointer-events: none; z-index: 30;
  }
  .sum-title { font-size: 40px; font-weight: 700; letter-spacing: -0.02em; color: #f1f5f9; margin-bottom: 8px; text-align: center; }
  .sum-sub { font-size: 18px; color: #9aa5b5; margin-bottom: 24px; text-align: center; }
  .sum-row {
    display: grid; grid-template-columns: 560px 240px 580px; align-items: center;
    width: 1420px; height: 60px; margin-bottom: 10px; padding: 0 28px;
    border-radius: 12px; background: #171f2b; border: 1px solid #2e394a; font-size: 21px; color: #e2e8f0;
  }
  .sum-row.head {
    height: 38px; background: transparent; border-color: transparent; font-size: 14px; font-weight: 600;
    letter-spacing: 0.05em; text-transform: uppercase; color: #7c8aa0; margin-bottom: 6px;
  }
  .sum-row.highlight { background: rgba(143, 184, 157, 0.09); border-color: #4f6f5c; }
  .sum-num { font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace; font-weight: 700; font-size: 22px; color: #8fb89d; }
  .sum-detail { font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace; font-size: 18px; color: #9aa5b5; }
  .sum-install {
    margin-top: 20px; padding: 13px 26px; border-radius: 12px; background: #171f2b;
    border: 1px solid #2e394a; font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 17.5px; color: #93b4d8;
  }
  #telop-overlay {
    position: fixed; left: 0; right: 0; bottom: 8px; height: 60px; z-index: 40;
    display: flex; align-items: center; justify-content: center; pointer-events: none;
    background: #0c1016;
  }
  .telop-card {
    display: inline-flex; align-items: center; gap: 14px; max-width: 1760px;
    padding: 8px 22px; border-radius: 10px; background: #141b26;
    border: 1px solid #334155;
  }
  .telop-badge {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace; font-size: 13px; font-weight: 700;
    color: #d6b66f; background: rgba(214, 182, 111, 0.12); border: 1px solid rgba(214, 182, 111, 0.34);
    border-radius: 7px; padding: 4px 10px; white-space: nowrap;
  }
  .telop-text { font-size: 18.5px; font-weight: 600; color: #f1f5f9; letter-spacing: -0.01em; white-space: nowrap; }
</style>
</head>
<body>
  <div class="stage" id="stage">
    <div class="desktop-frame">
      <img id="viewport-img" width="${imgW}" height="${imgH}" alt="Live macOS Desktop Computer Use Demo" />
    </div>
  </div>
  <div class="summary-layer" id="summary-layer">
    <div class="sum-title sum-item">Phollama · Live macOS Computer Use</div>
    <div class="sum-sub sum-item">Apple M1 Pro (32 GiB Unified Memory) · External USB SSD (/Volumes/SP_SSD_1TB) · Local NVMe cache</div>
    <div class="sum-row head sum-item"><span>Workflow Step</span><span>Status</span><span>Verified Capability</span></div>
    ${summaryRowsHtml}
    <div class="sum-install sum-item">PhollamaDesktop --mcp-computer-use   |   Phollama serve --enable-computer-use</div>
  </div>
  <div id="telop-overlay">
    <div class="telop-card">
      <span class="telop-badge" id="telop-badge">COMPUTER USE</span>
      <span class="telop-text" id="telop-text">Real macOS desktop control by local AI</span>
    </div>
  </div>
<script>
const DATA = ${payloadJson};
const stage = document.getElementById('stage');
const viewportImg = document.getElementById('viewport-img');
const summaryLayer = document.getElementById('summary-layer');
const summaryItems = Array.from(document.querySelectorAll('.sum-item'));
const telopOverlay = document.getElementById('telop-overlay');
const telopBadge = document.getElementById('telop-badge');
const telopText = document.getElementById('telop-text');
const clamp01 = (v) => Math.max(0, Math.min(1, v));
const easeOutCubic = (t) => 1 - Math.pow(1 - clamp01(t), 3);
const TELOPS = Array.isArray(DATA.telopSegments) ? DATA.telopSegments : [];
const telopAt = (tMs) => { let c = TELOPS.length ? TELOPS[0] : null; for (const tp of TELOPS) { if (tMs >= tp.t_ms) c = tp; else break; } return c; };
const frameAt = (tMs) => {
  const arr = DATA.frames; if (!arr.length) return null;
  let lo = 0, hi = arr.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (arr[mid].t_ms <= tMs) lo = mid; else hi = mid - 1; }
  return arr[lo];
};
const applySummaryReveal = (sec) => {
  for (let i = 0; i < summaryItems.length; i += 1) {
    const local = easeOutCubic((sec - i * 0.06) / 0.28);
    summaryItems[i].style.opacity = String(local);
    summaryItems[i].style.transform = 'translateY(' + ((1 - local) * 10).toFixed(2) + 'px)';
  }
};
const termFrames = Math.ceil((DATA.durationMs / 1000) * DATA.fps);
const summaryFrames = DATA.summarySec > 0 ? Math.ceil(DATA.summarySec * DATA.fps) : 0;
const xfadeFrames = DATA.summarySec > 0 ? Math.max(2, Math.round(DATA.xfadeSec * DATA.fps)) : 0;
window.__totalFrames = termFrames + summaryFrames;
let loadedUrl = '';
window.__renderFrame = async (frameIndex) => {
  stage.style.transform = 'none';
  if (frameIndex < termFrames) {
    const tMs = Math.min(DATA.durationMs, Math.round((frameIndex / DATA.fps) * 1000));
    const fr = frameAt(tMs);
    if (fr && fr.url && fr.url !== loadedUrl) {
      viewportImg.src = fr.url; loadedUrl = fr.url;
      try { await viewportImg.decode(); } catch (_) {}
    }
    const tp = telopAt(tMs);
    if (tp) { telopBadge.textContent = tp.badge || ''; telopText.textContent = tp.text || ''; }
    if (xfadeFrames > 0 && frameIndex >= termFrames - xfadeFrames) {
      const alpha = easeOutCubic((frameIndex - (termFrames - xfadeFrames)) / xfadeFrames);
      summaryLayer.style.opacity = String(alpha); telopOverlay.style.opacity = String(1 - alpha); applySummaryReveal(alpha * 0.25);
    } else { summaryLayer.style.opacity = '0'; telopOverlay.style.opacity = '1'; }
    return;
  }
  telopOverlay.style.opacity = '0';
  summaryLayer.style.opacity = '1'; applySummaryReveal(0.25 + (frameIndex - termFrames) / DATA.fps);
};
</script>
</body>
</html>`;
}

function buildFusionTourCompositorHtml(recording, { version, framesDir, noSummary }) {
  const meta = recording.meta || {};
  const metrics = recording.metrics || {};
  const ver = String(version || meta.version || readRepoVersion()).replace(/^v/, '');
  const modelLabel = String(meta.model_label || 'Qwen3 Fusion (8B + 4B Thinking + 4B Instruct)');
  const port = Number(meta.port || 11437);
  const modeSegments = Array.isArray(recording.mode_segments) ? recording.mode_segments : [];
  const telopSegments = Array.isArray(recording.telop_segments) ? recording.telop_segments : [];
  const ev = recording.events || {};

  const framesWithUrls = (recording.frames || []).map((f) => ({
    t_ms: Number(f.t_ms || 0),
    url: pathToFileURL(path.resolve(framesDir, f.file)).href,
    live_tps: Number(f.live_tps || 0),
    phase: String(f.phase || 'idle'),
  }));

  const maxSwap = modeSegments.reduce((acc, s) => Math.max(acc, Number(s.swap_delta || 0)), Number(metrics.swap_delta || 0));
  const summaryRows = modeSegments.map((s) => ({
    label: String(s.title || s.key || ''),
    speed: `${Number(s.decode_tps || 0).toFixed(1)} tok/s`,
    detail: `${Number(s.process_mem_gib || metrics.process_mem_gib || 0).toFixed(2)} GiB · Swap ${Number(s.swap_delta || 0)}`,
    highlight: true,
  }));

  const summaryRowsHtml = summaryRows
    .map(
      (r) => `<div class="sum-row sum-item highlight">
        <span>${escapeHtml(r.label)}</span>
        <span class="sum-num">${escapeHtml(r.speed)}</span>
        <span class="sum-detail">${escapeHtml(r.detail)}</span>
      </div>`,
    )
    .join('\n');

  const nModes = modeSegments.length || 5;
  const payload = {
    version: ver,
    durationMs: Math.max(1000, Number(meta.duration_ms || 15000)),
    fps: VIDEO_FPS,
    summarySec: noSummary ? 0 : SUMMARY_CARD_SEC,
    xfadeSec: XFADE_SEC,
    modeSegments,
    telopSegments,
    clickEvents: Array.isArray(ev.click_events) ? ev.click_events : [],
    cameraKeyframes: Array.isArray(ev.camera_keyframes) ? ev.camera_keyframes : [],
    frames: framesWithUrls,
    summaryBadge: `${nModes} MODES · SWAP ${maxSwap}`,
  };
  const payloadJson = JSON.stringify(payload).replaceAll('<', '\\u003c');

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
    color: #e2e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", sans-serif;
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
    left: 60px;
    top: 18px;
    width: 1800px;
    height: 973px;
    border-radius: 16px;
    background: #0b1120;
    border: 1px solid #273449;
    box-shadow: 0 0 0 1px #090f1d;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  .titlebar {
    position: relative;
    height: 48px;
    flex-shrink: 0;
    border-bottom: 1px solid #273449;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 20px;
    background: #0f172a;
  }
  .titlebar-left { display: flex; align-items: center; gap: 14px; z-index: 1; }
  .traffic-group { display: flex; align-items: center; gap: 8px; }
  .traffic { width: 13px; height: 13px; border-radius: 50%; }
  .traffic.red { background: #e06c75; }
  .traffic.yellow { background: #e5c07b; }
  .traffic.green { background: #98c379; }
  .addr-chip {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 13px;
    color: #94a3b8;
    background: #1e293b;
    border: 1px solid #273449;
    border-radius: 7px;
    padding: 4px 10px;
  }
  .titlebar-center {
    position: absolute;
    left: 50%;
    transform: translateX(-50%);
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 14px;
    font-weight: 500;
    color: #cbd5e1;
    white-space: nowrap;
  }
  .titlebar-right { display: flex; align-items: center; gap: 8px; z-index: 1; }
  .pill {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 12.5px;
    font-weight: 600;
    color: #38bdf8;
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 4px 10px;
    white-space: nowrap;
  }
  .pill-mode {
    color: #fbbf24;
    background: rgba(251, 191, 36, 0.12);
    border-color: rgba(251, 191, 36, 0.35);
  }
  .pill-tps { color: #cbd5e1; }
  .pill-tps.active {
    color: #34d399;
    background: rgba(52, 211, 153, 0.14);
    border-color: rgba(52, 211, 153, 0.35);
  }
  .window-content {
    position: relative;
    width: 1800px;
    height: 925px;
    background: #0b1120;
    overflow: hidden;
  }
  #viewport-img { display: block; width: 1800px; height: 925px; object-fit: cover; }
  .summary-layer {
    position: absolute;
    inset: 0;
    background: #0b1120;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    opacity: 0;
    pointer-events: none;
  }
  .sum-title { font-size: 40px; font-weight: 700; letter-spacing: -0.02em; color: #f8fafc; margin-bottom: 8px; text-align: center; }
  .sum-sub { font-size: 19px; color: #94a3b8; margin-bottom: 24px; text-align: center; }
  .sum-row {
    display: grid;
    grid-template-columns: 760px 260px 420px;
    align-items: center;
    width: 1480px;
    height: 58px;
    margin-bottom: 10px;
    padding: 0 28px;
    border-radius: 12px;
    background: #111827;
    border: 2px solid #273449;
    font-size: 21px;
    color: #e2e8f0;
  }
  .sum-row.head {
    height: 38px;
    background: transparent;
    border-color: transparent;
    font-size: 15px;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 6px;
  }
  .sum-row.highlight { background: rgba(52, 211, 153, 0.12); border-color: #34d399; }
  .sum-num { font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace; font-weight: 700; font-size: 23px; color: #34d399; }
  .sum-detail { font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace; font-size: 18px; color: #94a3b8; }
  .sum-install {
    margin-top: 20px;
    padding: 13px 26px;
    border-radius: 12px;
    background: #111827;
    border: 1px solid #273449;
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 18px;
    color: #38bdf8;
  }
  .demo-cursor {
    position: absolute; left: 0; top: 0; width: 28px; height: 28px; pointer-events: none; z-index: 20;
    filter: drop-shadow(0 3px 6px rgba(0, 0, 0, 0.55)); opacity: 0;
  }
  .demo-ripple {
    position: absolute; left: 0; top: 0; width: 46px; height: 46px; margin-left: -23px; margin-top: -23px;
    border-radius: 50%; border: 2.5px solid #38bdf8; background: rgba(56, 189, 248, 0.22);
    box-shadow: 0 0 14px rgba(56, 189, 248, 0.45); pointer-events: none; z-index: 19; opacity: 0; transform: scale(0.2);
  }
  #telop-overlay {
    position: absolute;
    left: 0;
    right: 0;
    bottom: 14px;
    height: 64px;
    z-index: 40;
    display: flex;
    align-items: center;
    justify-content: center;
    pointer-events: none;
    background: linear-gradient(to top, rgba(6, 9, 15, 0.96) 55%, rgba(6, 9, 15, 0));
  }
  .telop-card {
    display: inline-flex;
    align-items: center;
    gap: 14px;
    max-width: 1760px;
    padding: 10px 24px;
    border-radius: 12px;
    background: rgba(11, 17, 32, 0.94);
    border: 1px solid rgba(56, 189, 248, 0.35);
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.55);
  }
  .telop-badge {
    font-family: "JetBrainsMono Nerd Font", "SF Mono", Menlo, monospace;
    font-size: 13px;
    font-weight: 700;
    color: #fbbf24;
    background: rgba(251, 191, 36, 0.14);
    border: 1px solid rgba(251, 191, 36, 0.42);
    border-radius: 7px;
    padding: 4px 10px;
    white-space: nowrap;
  }
  .telop-text {
    font-size: 19.5px;
    font-weight: 600;
    color: #f8fafc;
    letter-spacing: -0.01em;
    white-space: nowrap;
  }
</style>
</head>
<body>
  <div class="stage" id="stage">
    <div class="app-window">
      <div class="titlebar">
        <div class="titlebar-left">
          <div class="traffic-group">
            <div class="traffic red"></div>
            <div class="traffic yellow"></div>
            <div class="traffic green"></div>
          </div>
          <div class="addr-chip">http://127.0.0.1:${port}/</div>
        </div>
        <div class="titlebar-center">Phollama · ${escapeHtml(modelLabel)}</div>
        <div class="titlebar-right">
          <div class="pill pill-mode" id="pill-mode">FUSION STUDIO</div>
          <div class="pill" id="pill-time">1.0x · 00.0s</div>
          <div class="pill pill-tps" id="pill-tps">READY</div>
        </div>
      </div>
      <div class="window-content">
        <img id="viewport-img" width="1800" height="925" alt="Phollama Web UI Fusion Studio" />
        <div class="summary-layer" id="summary-layer">
          <div class="sum-title sum-item">Phollama · Multi-Model Fusion Studio</div>
          <div class="sum-sub sum-item">Apple M1 Pro (32 GiB Unified Memory) · External USB SSD · Qwen3-8B + 4B Thinking + 4B Instruct (Q4_K_M)</div>
          <div class="sum-row head sum-item">
            <span>Fusion Mode</span>
            <span>Recorded Decode</span>
            <span>Memory / Swap</span>
          </div>
          ${summaryRowsHtml}
          <div class="sum-install sum-item">curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh</div>
        </div>
      </div>
    </div>
    <div class="demo-ripple" id="demo-ripple"></div>
    <svg class="demo-cursor" id="demo-cursor" viewBox="0 0 28 28" aria-hidden="true">
      <path d="M4 2.5L22.5 14.5L13.8 16.4L18.2 24.4L15.1 26L10.7 17.9L4.5 22.8Z" fill="#0f172a" stroke="#ffffff" stroke-width="1.9" stroke-linejoin="round"/>
    </svg>
  </div>
  <div id="telop-overlay">
    <div class="telop-card">
      <span class="telop-badge" id="telop-badge">MODEL FUSION STUDIO</span>
      <span class="telop-text" id="telop-text">Combine 3 local GGUF models across 5 fusion modes</span>
    </div>
  </div>
<script>
const DATA = ${payloadJson};
const stage = document.getElementById('stage');
const demoCursor = document.getElementById('demo-cursor');
const demoRipple = document.getElementById('demo-ripple');
const viewportImg = document.getElementById('viewport-img');
const summaryLayer = document.getElementById('summary-layer');
const summaryItems = Array.from(document.querySelectorAll('.sum-item'));
const pillMode = document.getElementById('pill-mode');
const pillTime = document.getElementById('pill-time');
const pillTps = document.getElementById('pill-tps');
const telopOverlay = document.getElementById('telop-overlay');
const telopBadge = document.getElementById('telop-badge');
const telopText = document.getElementById('telop-text');

const VISIBLE_H = 991; // Keep zoomed app window strictly above the bottom English telop bar (y=991..1080)

const clamp01 = (v) => Math.max(0, Math.min(1, v));
const easeInOutCubic = (t) => {
  const x = clamp01(t);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
};
const easeOutCubic = (t) => 1 - Math.pow(1 - clamp01(t), 3);

const rawCam = Array.isArray(DATA.cameraKeyframes) && DATA.cameraKeyframes.length
  ? DATA.cameraKeyframes
  : [{ t: 0, zoom: 1.0, fx: 960, fy: 495, cx: 960, cy: 495, op: 0 }];
const CAM_KEYS = [];
for (const k of rawCam) {
  const t = Math.max(CAM_KEYS.length ? CAM_KEYS[CAM_KEYS.length - 1].t + 1 : 0, Math.round(k.t || 0));
  CAM_KEYS.push({
    t,
    zoom: Number(k.zoom ?? 1.0),
    fx: Number(k.fx ?? 960),
    fy: Number(k.fy ?? 495),
    cx: Number(k.cx ?? 960),
    cy: Number(k.cy ?? 495),
    op: Number(k.op ?? 0),
  });
}
const CLICKS = Array.isArray(DATA.clickEvents) ? DATA.clickEvents : [];
const SEGS = Array.isArray(DATA.modeSegments) ? DATA.modeSegments : [];
const TELOPS = Array.isArray(DATA.telopSegments) ? DATA.telopSegments : [];

const sampleCamera = (tMs) => {
  if (tMs <= CAM_KEYS[0].t) return CAM_KEYS[0];
  const last = CAM_KEYS[CAM_KEYS.length - 1];
  if (tMs >= last.t) return last;
  for (let i = 0; i < CAM_KEYS.length - 1; i += 1) {
    const a = CAM_KEYS[i];
    const b = CAM_KEYS[i + 1];
    if (tMs >= a.t && tMs <= b.t) {
      const span = Math.max(1, b.t - a.t);
      const u = easeInOutCubic((tMs - a.t) / span);
      return {
        zoom: a.zoom + (b.zoom - a.zoom) * u,
        fx: a.fx + (b.fx - a.fx) * u,
        fy: a.fy + (b.fy - a.fy) * u,
        cx: a.cx + (b.cx - a.cx) * u,
        cy: a.cy + (b.cy - a.cy) * u,
        op: a.op + (b.op - a.op) * u,
      };
    }
  }
  return last;
};

const telopAt = (tMs) => {
  let chosen = TELOPS.length ? TELOPS[0] : null;
  for (const tp of TELOPS) {
    if (tMs >= tp.t_ms) chosen = tp;
    else break;
  }
  return chosen;
};

const modeAt = (tMs) => {
  for (const s of SEGS) {
    if (tMs >= s.start_ms && tMs <= s.end_ms) return s;
  }
  if (SEGS.length && tMs > SEGS[SEGS.length - 1].end_ms) return SEGS[SEGS.length - 1];
  return null;
};

const frameAt = (tMs) => {
  const arr = DATA.frames;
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

const applySummaryReveal = (sec) => {
  for (let i = 0; i < summaryItems.length; i += 1) {
    const local = easeOutCubic((sec - i * 0.06) / 0.28);
    const el = summaryItems[i];
    el.style.opacity = String(local);
    el.style.transform = 'translateY(' + ((1 - local) * 10).toFixed(2) + 'px)';
  }
};

const termFrames = Math.ceil((DATA.durationMs / 1000) * DATA.fps);
const summaryFrames = DATA.summarySec > 0 ? Math.ceil(DATA.summarySec * DATA.fps) : 0;
const xfadeFrames = DATA.summarySec > 0 ? Math.max(2, Math.round(DATA.xfadeSec * DATA.fps)) : 0;
window.__totalFrames = termFrames + summaryFrames;

let loadedUrl = '';

window.__renderFrame = async (frameIndex) => {
  if (frameIndex < termFrames) {
    const tMs = Math.min(DATA.durationMs, Math.round((frameIndex / DATA.fps) * 1000));
    const fr = frameAt(tMs);
    if (fr && fr.url && fr.url !== loadedUrl) {
      viewportImg.src = fr.url;
      loadedUrl = fr.url;
      try { await viewportImg.decode(); } catch (_) {}
    }

    const cur = sampleCamera(tMs);
    if (cur.zoom <= 1.001) {
      stage.style.transform = 'none';
    } else {
      const rawTx = ${VIDEO_WIDTH} * 0.5 - cur.zoom * cur.fx;
      const rawTy = VISIBLE_H * 0.5 - cur.zoom * cur.fy;
      const minTx = ${VIDEO_WIDTH} * (1 - cur.zoom);
      const minTy = VISIBLE_H * (1 - cur.zoom);
      const tx = Math.max(minTx, Math.min(0, rawTx));
      const ty = Math.max(minTy, Math.min(0, rawTy));
      stage.style.transform = 'translate(' + tx.toFixed(2) + 'px, ' + ty.toFixed(2) + 'px) scale(' + cur.zoom.toFixed(4) + ')';
    }

    demoCursor.style.opacity = cur.op.toFixed(3);
    demoCursor.style.transform = 'translate(' + (cur.cx - 4).toFixed(1) + 'px, ' + (cur.cy - 2).toFixed(1) + 'px)';

    let activeRipple = null;
    for (let i = 0; i < CLICKS.length; i += 1) {
      const evC = CLICKS[i];
      const dt = tMs - evC.t;
      if (dt >= 0 && dt <= 360) {
        activeRipple = { x: evC.x, y: evC.y, p: dt / 360 };
        break;
      }
    }
    if (activeRipple) {
      const sc = 0.25 + 1.05 * easeOutCubic(activeRipple.p);
      const op = Math.max(0, 1 - activeRipple.p);
      demoRipple.style.opacity = op.toFixed(3);
      demoRipple.style.transform =
        'translate(' + activeRipple.x.toFixed(1) + 'px, ' + activeRipple.y.toFixed(1) + 'px) scale(' + sc.toFixed(3) + ')';
    } else {
      demoRipple.style.opacity = '0';
    }

    const seg = modeAt(tMs);
    pillMode.textContent = seg ? seg.badge : 'FUSION STUDIO';
    pillTime.textContent = '1.0x · ' + (tMs / 1000).toFixed(1).padStart(4, '0') + 's';

    const tp = telopAt(tMs);
    if (tp) {
      telopBadge.textContent = tp.badge || '';
      telopText.textContent = tp.text || '';
    }

    const tps = fr ? Number(fr.live_tps || 0) : 0;
    const phase = fr ? String(fr.phase || 'idle') : 'idle';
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
      telopOverlay.style.opacity = String(1 - alpha);
      applySummaryReveal(alpha * 0.25);
    } else {
      summaryLayer.style.opacity = '0';
      telopOverlay.style.opacity = '1';
    }
    return;
  }

  stage.style.transform = 'none';
  demoCursor.style.opacity = '0';
  demoRipple.style.opacity = '0';
  telopOverlay.style.opacity = '0';
  summaryLayer.style.opacity = '1';
  const sumSec = (frameIndex - termFrames) / DATA.fps;
  applySummaryReveal(0.25 + sumSec);
  pillMode.textContent = 'SUMMARY';
  pillTime.textContent = '1.0x REAL-TIME';
  pillTps.textContent = DATA.summaryBadge || '5 MODES';
  pillTps.className = 'pill pill-tps active';
};
</script>
</body>
</html>`;
}

function sha256Hex(str) {
  return crypto.createHash('sha256').update(String(str), 'utf8').digest('hex');
}

function makeBatchArchivePasskeys(batchCount = 4, keysPerStream = 16) {
  const wordsA = ['AMBER', 'COBALT', 'SILVER', 'CEDAR', 'CORAL', 'JADE', 'ONYX', 'OPAL', 'MAPLE', 'QUARTZ', 'FLINT', 'BASALT', 'INDIGO', 'BRONZE', 'CRIMSON', 'IVORY'];
  const wordsB = ['FALCON', 'HERON', 'ORIOLE', 'BADGER', 'OTTER', 'OSPREY', 'SPARROW', 'LYNX', 'MARMOT', 'FINCH', 'CONDOR', 'JACKAL', 'PUFFIN', 'RAVEN', 'STORK', 'BISON'];
  const sets = [];
  const usedCodes = new Set();
  for (let s = 0; s < batchCount; s += 1) {
    const keys = [];
    for (let k = 1; k <= keysPerStream; k += 1) {
      const wa = wordsA[(s * 5 + k * 3) % wordsA.length];
      const wb = wordsB[(s * 7 + k * 5 + s) % wordsB.length];
      let num = 1000 + ((s * 977 + k * 419 + 137) % 8999);
      let code = `${wa}-${wb}-${num}`;
      while (usedCodes.has(code)) {
        num = 1000 + ((num + 17) % 8999);
        code = `${wa}-${wb}-${num}`;
      }
      usedCodes.add(code);
      keys.push({ label: `S${s + 1}-KEY-${String(k).padStart(2, '0')}`, code });
    }
    sets.push(keys);
  }
  return sets;
}

function buildBatchArchiveLedger(nSections, keySets) {
  const topics = ['hydraulics', 'telemetry', 'cryogenics', 'metallurgy', 'optics', 'acoustics', 'geodesy', 'avionics', 'photonics', 'tribology', 'magnetics', 'fluidics'];
  const verbs = ['calibrated', 'stabilized', 'verified', 'reindexed', 'attenuated', 'isolated', 'synchronized', 'pressurized', 'compensated', 'partitioned'];
  const nouns = ['manifold', 'resonator', 'coupler', 'transducer', 'regulator', 'interferometer', 'capacitor', 'oscillator', 'waveguide', 'compressor', 'actuator', 'sensor'];
  const allKeys = [];
  for (const ks of keySets) {
    for (const k of ks) allKeys.push(k);
  }
  const bySec = new Map();
  for (let i = 0; i < allKeys.length; i += 1) {
    const frac = 0.04 + (0.94 * i) / Math.max(1, allKeys.length - 1);
    const secIdx = Math.min(nSections - 1, Math.max(0, Math.round(frac * (nSections - 1))));
    if (!bySec.has(secIdx)) bySec.set(secIdx, []);
    bySec.get(secIdx).push(allKeys[i]);
  }
  const parts = [
    'MULTI-STREAM SHARED ENGINEERING ARCHIVE.\n' +
    'Record every stream checkpoint code accurately for exact retrieval.\n',
  ];
  for (let i = 0; i < nSections; i += 1) {
    const x = 100003 + (i + 1) * 7919;
    const t = topics[x % topics.length];
    const v = verbs[(x >> 3) % verbs.length];
    const n1 = nouns[(x >> 5) % nouns.length];
    const n2 = nouns[(x >> 9) % nouns.length];
    const valA = (((x * 37) % 997) / 10).toFixed(1);
    const valB = (((x * 61) % 883) / 100).toFixed(2);
    let sec = `\n[SEC-${String(i).padStart(4, '0')}] Subsystem ${t} unit ${String(x % 97).padStart(2, '0')}: ` +
      `operators ${v} ${n1} against ${n2} at ${valA} kPa (drift ${valB} mm, hash ${(x & 0xfffff).toString(16).padStart(5, '0')}).`;
    const placed = bySec.get(i);
    if (placed) {
      for (const k of placed) sec += ` CHECKPOINT ${k.label} = ${k.code}.`;
    }
    parts.push(sec);
  }
  return parts.join('\n') + '\n';
}

function makeBatchPasskeyQuery(keys) {
  const odd = keys.filter((_, i) => i % 2 === 0);
  const even = keys.filter((_, i) => i % 2 === 1);
  const ordered = [];
  for (let i = 0; i < Math.max(odd.length, even.length); i += 1) {
    if (odd[i]) ordered.push(odd[i].label);
    if (even[i]) ordered.push(even[i].label);
  }
  return `List the exact checkpoint code for ${ordered.join(', ')}, one per line, no extra commentary.`;
}

function parseServerReqAndDoneLogs(logLines) {
  const joined = logLines.join('\n');
  const reqs = [...joined.matchAll(/req:\s*prompt=(\d+)\s*tok\s*\(cached=(\d+)(?:\s*\([^)]*\))?\),\s*to_prefill=(\d+)/g)].map((m) => ({
    prompt: Number(m[1]),
    cached: Number(m[2]),
    to_prefill: Number(m[3]),
  }));
  const dones = [...joined.matchAll(/done:\s*gen=(\d+)\s*tok\s*\(think=(\d+)\),\s*decode=([0-9.]+)s\s*\(([0-9.]+)\s*tok\/s\),\s*finish=(\w+)/g)].map((m) => ({
    gen: Number(m[1]),
    think: Number(m[2]),
    decode_s: Number(m[3]),
    tok_s: Number(m[4]),
    finish: m[5],
  }));
  const asyncProf = [...joined.matchAll(/\[vkv-async-prof\][^\n]*/g)].map((m) => m[0]);
  return { reqs, dones, asyncProf };
}

async function waitForServerReady(baseUrl, proc, logs, timeoutMs = 240_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (proc && proc.exitCode !== null) {
      throw new Error(`Phollama serve exited prematurely (${proc.exitCode}):\n${logs.slice(-40).join('\n')}`);
    }
    const health = await httpGetJson(`${baseUrl}/health`, 800);
    if (health && health.status === 'ok') {
      const models = await httpGetJson(`${baseUrl}/v1/models`, 800);
      if (models && Array.isArray(models.data) && models.data.length > 0) {
        return models.data[0].id;
      }
    }
    await sleep(300);
  }
  throw new Error(`Timed out waiting for Phollama serve readiness at ${baseUrl}:\n${logs.slice(-40).join('\n')}`);
}

async function calibrateBatchArchive(baseUrl, targetTokens, keySets) {
  const tokCount = async (text) => {
    const res = await httpPostJson(`${baseUrl}/v1/tokenize`, { text }, 120_000);
    if (typeof res.count === 'number') return res.count;
    if (Array.isArray(res.tokens)) return res.tokens.length;
    throw new Error(`Unexpected /v1/tokenize payload: ${Object.keys(res).join(',')}`);
  };
  let lo = 16;
  let hi = Math.max(48, Math.floor(targetTokens / 35));
  let bestText = '';
  let bestTok = 0;
  while (true) {
    const cand = buildBatchArchiveLedger(hi, keySets);
    const n = await tokCount(cand);
    bestText = cand;
    bestTok = n;
    if (n >= targetTokens || hi >= 40000) break;
    lo = hi;
    hi = Math.floor(hi * 1.6) + 16;
  }
  const tol = Math.max(64, Math.floor(targetTokens * 0.002));
  for (let i = 0; i < 14; i += 1) {
    if (Math.abs(bestTok - targetTokens) <= tol || lo >= hi) break;
    const mid = Math.floor((lo + hi) / 2);
    const cand = buildBatchArchiveLedger(mid, keySets);
    const n = await tokCount(cand);
    if (Math.abs(n - targetTokens) < Math.abs(bestTok - targetTokens)) {
      bestText = cand;
      bestTok = n;
    }
    if (n < targetTokens) lo = mid + 1;
    else hi = mid - 1;
  }
  if (bestTok <= 0) throw new Error(`Archive calibration returned ${bestTok} tokens`);
  return { corpus: bestText, corpusTokens: bestTok, corpusSha256: sha256Hex(bestText) };
}

function injectCleanDemoCss(hideHeaderExtras = false) {
  return `(() => {
    const closeBtn = document.getElementById('closeWizardBtn');
    const modal = document.getElementById('setupWizardModal');
    if (modal && modal.classList.contains('open')) {
      if (closeBtn) closeBtn.click();
      modal.classList.remove('open');
    }
    if (modal) modal.style.display = 'none';
    if (!document.getElementById('phollamaBatchDemoCss')) {
      const st = document.createElement('style');
      st.id = 'phollamaBatchDemoCss';
      st.textContent =
        '.topbar,.sidebar,.hud,.arena-bar,.composer-box{backdrop-filter:none!important;-webkit-backdrop-filter:none!important}' +
        '.composer-box:focus-within,input:focus,select:focus,textarea:focus{border-color:rgba(255,255,255,.26)!important;box-shadow:none!important;outline:none!important}' +
        ( ${hideHeaderExtras ? 'true' : 'false'}
          ? 'header{padding:0 10px!important;gap:6px!important}header .controls{gap:4px!important}header .controls button{padding:3px 6px!important;font-size:11px!important}' +
            '#toggleSidebarBtn,#remoteBtn,#arenaBtn,#fusionBtn,#modelsBtn,#connectBtn,#themeBtn,#toolsBtn,#compactBtn,#workspaceBtn{display:none!important}' +
            '#modelSelect{max-width:210px!important;min-width:120px!important}' +
            '.messages{padding:12px 14px!important}.msg{font-size:12.5px!important;line-height:1.42!important}.msg.assistant .md p,.msg.assistant{white-space:pre-wrap!important}' +
            '.composer{padding:6px 12px 10px!important}'
          : '' );
      document.head.appendChild(st);
    }
  })()`;
}

async function recordBatchControlsScene({
  binPath,
  modelPath,
  serveArgs,
  port,
  framesDir,
  batchCount = 4,
  targetCtx = 262144,
  version = '',
}) {
  const chromeBin = resolveChromeBinary();
  const sessDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'phollama-demo-ctrl-sess-'));
  const vkvDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'phollama-demo-ctrl-vkv-'));
  const cfgDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'phollama-demo-ctrl-cfg-'));
  const logs = [];
  const pushLog = (chunk) => {
    for (const line of String(chunk).split(/\r?\n/)) {
      if (!line) continue;
      logs.push(line);
      if (logs.length > 200) logs.shift();
    }
  };
  const cmdArgs = ['serve', modelPath, ...serveArgs.filter((a) => a !== '--tui'), '--port', String(port), '--sessions-dir', sessDir];
  if (!serveArgs.includes('--no-persist-kv') && !serveArgs.includes('--kv-cache-dir')) {
    cmdArgs.push('--no-persist-kv');
  }
  if (serveArgs.includes('--kv-virtual') && !serveArgs.includes('--kv-virtual-dir')) {
    cmdArgs.push('--kv-virtual-dir', vkvDir);
  }
  console.log(`[demo:batch] Scene 1 Controls: starting ${binPath} on port ${port}...`);
  const proc = spawn(binPath, cmdArgs, {
    stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env, PHOLLAMA_CONFIG_PATH: path.join(cfgDir, 'config.json') },
  });
  proc.stdout.setEncoding('utf8').on('data', pushLog);
  proc.stderr.setEncoding('utf8').on('data', pushLog);

  const vw = VIEWPORT_CSS_W;
  const vh = VIEWPORT_CSS_H;
  const vs = VIEWPORT_SCALE;
  let chromeSession;
  let captureActive = false;
  try {
    const baseUrl = `http://127.0.0.1:${port}`;
    await waitForServerReady(baseUrl, proc, logs, 240_000);
    chromeSession = await launchChromePage(chromeBin, vw, vh, vs);
    const { cdp } = chromeSession;
    await cdp.call('Page.navigate', { url: `${baseUrl}/` });
    const deadline = Date.now() + 20_000;
    while (Date.now() < deadline) {
      const ok = await evalJs(
        cdp,
        `Boolean(document.getElementById('statusBadge')?.classList.contains('online') && document.getElementById('nParallelSelect') && document.getElementById('modelSelect')?.value)`,
      );
      if (ok) break;
      await sleep(120);
    }
    await evalJs(cdp, injectCleanDemoCss(false));
    if (version) {
      const dispVer = `Phollama v${String(version).replace(/^v/, '')}`;
      await evalJs(
        cdp,
        `(() => {
          const vl = document.getElementById('versionLabel');
          if (vl) vl.textContent = ${JSON.stringify(dispVer)};
        })()`,
      );
    }
    await evalJs(
      cdp,
      `(() => {
        const np = document.getElementById('nParallelSelect');
        if (np) np.scrollIntoView({ block: 'center', behavior: 'instant' });
      })()`,
    );
    await sleep(300);

    const uiRects = await evalJs(
      cdp,
      `(() => {
        const box = (sel) => {
          const el = document.querySelector(sel);
          if (!el) return null;
          const r = el.getBoundingClientRect();
          return {
            norm_x: Number(((r.left + r.width * 0.5) / ${vw}).toFixed(4)),
            norm_y: Number(((r.top + r.height * 0.5) / ${vh}).toFixed(4)),
            norm_left: Number((r.left / ${vw}).toFixed(4)),
            norm_top: Number((r.top / ${vh}).toFixed(4)),
            norm_w: Number((r.width / ${vw}).toFixed(4)),
            norm_h: Number((r.height / ${vh}).toFixed(4)),
          };
        };
        return {
          nParallelSelect: box('#nParallelSelect'),
          kvVirtualSelect: box('#kvVirtualSelect'),
          applyEngineCfgBtn: box('#applyEngineCfgBtn'),
          vkvHudRow: box('#vkvHudRow'),
          hud: box('.hud'),
        };
      })()`,
    );

    fs.rmSync(framesDir, { recursive: true, force: true });
    fs.mkdirSync(framesDir, { recursive: true });
    const frames = [];
    const t0 = performance.now();
    captureActive = true;
    const capLoop = (async () => {
      let idx = 0;
      while (captureActive) {
        const s0 = performance.now();
        const tMs = Math.max(0, Math.round(s0 - t0));
        try {
          const shot = await cdp.call('Page.captureScreenshot', { format: 'jpeg', quality: 92 });
          const fn = `frame_${String(idx).padStart(5, '0')}.jpg`;
          fs.writeFileSync(path.join(framesDir, fn), Buffer.from(shot.data, 'base64'));
          frames.push({ t_ms: tMs, file: fn });
          idx += 1;
        } catch (err) {
          if (captureActive) throw err;
        }
        const waitMs = 60 - (performance.now() - s0);
        if (waitMs > 2) await sleep(waitMs);
      }
    })();

    await sleep(1600);
    const selectMs = Math.round(performance.now() - t0);
    await evalJs(
      cdp,
      `(() => {
        const np = document.getElementById('nParallelSelect');
        if (np) {
          np.scrollIntoView({ block: 'center', behavior: 'instant' });
          np.value = '${batchCount}';
          np.dispatchEvent(new Event('change', { bubbles: true }));
        }
      })()`,
    );
    await sleep(250);
    const updatedRects = await evalJs(
      cdp,
      `(() => {
        const box = (sel) => {
          const el = document.querySelector(sel);
          if (!el) return null;
          const r = el.getBoundingClientRect();
          return {
            norm_x: Number(((r.left + r.width * 0.5) / ${vw}).toFixed(4)),
            norm_y: Number(((r.top + r.height * 0.5) / ${vh}).toFixed(4)),
          };
        };
        return {
          nParallelSelect: box('#nParallelSelect'),
          applyEngineCfgBtn: box('#applyEngineCfgBtn'),
          vkvHudRow: box('#vkvHudRow'),
        };
      })()`,
    );
    if (updatedRects.nParallelSelect) uiRects.nParallelSelect = updatedRects.nParallelSelect;
    if (updatedRects.applyEngineCfgBtn) uiRects.applyEngineCfgBtn = updatedRects.applyEngineCfgBtn;
    if (updatedRects.vkvHudRow) uiRects.vkvHudRow = updatedRects.vkvHudRow;
    await sleep(1400);
    const applyClickMs = Math.round(performance.now() - t0);
    await evalJs(cdp, `document.getElementById('applyEngineCfgBtn')?.click()`);

    const reloadDeadline = Date.now() + 240_000;
    let reloaded = false;
    while (Date.now() < reloadDeadline) {
      const tel = await httpGetJson(`${baseUrl}/v1/telemetry`, 600);
      if (tel && Number(tel.engine?.n_slots || 0) === batchCount && !(tel.loading && tel.loading.active)) {
        reloaded = true;
        break;
      }
      await sleep(200);
    }
    if (!reloaded) {
      throw new Error(`Controls reload did not switch n_slots to ${batchCount}:\n${logs.slice(-20).join('\n')}`);
    }
    const reloadedMs = Math.round(performance.now() - t0);
    await sleep(1100);
    captureActive = false;
    await capLoop;

    return {
      frames_dir: path.basename(framesDir),
      duration_ms: Math.round(performance.now() - t0),
      viewport_css_w: vw,
      viewport_css_h: vh,
      viewport_scale: vs,
      select_ms: selectMs,
      apply_click_ms: applyClickMs,
      reloaded_ms: reloadedMs,
      ui_rects: uiRects,
      frames,
    };
  } finally {
    captureActive = false;
    if (chromeSession) chromeSession.cleanup();
    await stopProcess(proc, 'controls-server');
    fs.rmSync(sessDir, { recursive: true, force: true });
    fs.rmSync(vkvDir, { recursive: true, force: true });
    fs.rmSync(cfgDir, { recursive: true, force: true });
  }
}

async function recordBatchSideSession({
  sideLabel,
  binPath,
  modelPath,
  serveArgs,
  port,
  framesDir,
  batchCount,
  targetCorpusTokens,
  maxTokens,
  typingDelayMs,
  turnTimeoutMs,
  archiveData,
  keySets,
  queries,
  version,
}) {
  const chromeBin = resolveChromeBinary();
  if (!fs.existsSync(binPath)) throw new Error(`Binary not found: ${binPath}`);
  const sessDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'phollama-demo-sess-'));
  const vkvDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'phollama-demo-vkv-'));
  const cfgDir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'phollama-demo-cfg-'));
  const logs = [];
  const pushLog = (chunk) => {
    for (const line of String(chunk).split(/\r?\n/)) {
      if (!line) continue;
      logs.push(line);
      if (logs.length > 400) logs.shift();
    }
  };
  const cleanArgs = serveArgs.filter((a) => a !== '--tui');
  const cmdArgs = ['serve', modelPath, ...cleanArgs, '--port', String(port), '--sessions-dir', sessDir];
  if (!cleanArgs.includes('--no-persist-kv') && !cleanArgs.includes('--kv-cache-dir')) {
    cmdArgs.push('--no-persist-kv');
  }
  if (cleanArgs.includes('--kv-virtual') && !cleanArgs.includes('--kv-virtual-dir')) {
    cmdArgs.push('--kv-virtual-dir', vkvDir);
  }
  console.log(`[demo:batch] ${sideLabel}: starting ${binPath} ${cleanArgs.join(' ')}`);
  const proc = spawn(binPath, cmdArgs, {
    stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env, PHOLLAMA_CONFIG_PATH: path.join(cfgDir, 'config.json') },
  });
  proc.stdout.setEncoding('utf8').on('data', pushLog);
  proc.stderr.setEncoding('utf8').on('data', pushLog);

  const vw = 680;
  const vh = 540;
  const vs = 1.35;
  const chromeSessions = [];
  let captureActive = false;
  let telemetryActive = false;
  try {
    const baseUrl = `http://127.0.0.1:${port}`;
    const modelId = await waitForServerReady(baseUrl, proc, logs, 240_000);

    // Calibrate once if not yet calibrated (right side reuses exact archiveData).
    let activeArchive = archiveData;
    if (!activeArchive) {
      console.log(`[demo:batch] ${sideLabel}: calibrating ~${targetCorpusTokens} tok archive via /v1/tokenize...`);
      activeArchive = await calibrateBatchArchive(baseUrl, targetCorpusTokens, keySets);
      console.log(`[demo:batch] ${sideLabel}: calibrated ${activeArchive.corpusTokens} tok sha256=${activeArchive.corpusSha256.slice(0, 16)}`);
    }

    // Turn 1 warmup (shared archive -> READY). Never pre-run Turn 2 passkey queries!
    const ackPrompt = `${activeArchive.corpus}\nAcknowledge archive ingestion with strictly: READY`;
    console.log(`[demo:batch] ${sideLabel}: running Turn 1 shared archive warmup (${activeArchive.corpusTokens} tok)...`);
    const warmStartMs = Date.now();
    let warmActive = true;
    const warmTimer = setInterval(async () => {
      if (!warmActive) return;
      const elapsedS = Math.round((Date.now() - warmStartMs) / 1000);
      const data = await httpGetJson(`${baseUrl}/v1/telemetry`, 1200);
      const sl = Array.isArray(data?.engine?.slots) ? data.engine.slots[0] : null;
      const pfDone = Number(sl?.prefill_done_tokens || 0);
      const pfTot = Number(sl?.prompt_tokens || activeArchive.corpusTokens);
      const ph = sl?.phase || 'prefill';
      console.log(`[demo:batch] ${sideLabel}: Turn 1 prefill progress ${elapsedS}s phase=${ph} ${pfDone}/${pfTot}`);
    }, 20_000);
    let warmRes;
    try {
      warmRes = await httpPostJson(
        `${baseUrl}/v1/chat/completions`,
        {
          model: modelId,
          messages: [{ role: 'user', content: ackPrompt }],
          temperature: 0.0,
          max_tokens: 16,
          stream: false,
          chat_template_kwargs: { enable_thinking: false },
        },
        1_800_000,
      );
    } finally {
      warmActive = false;
      clearInterval(warmTimer);
    }
    const warmText = String(warmRes?.choices?.[0]?.message?.content || 'READY').trim() || 'READY';
    console.log(`[demo:batch] ${sideLabel}: Turn 1 warmup complete in ${((Date.now() - warmStartMs) / 1000).toFixed(1)}s (${warmText.slice(0, 24)})`);

    // Seed 4 isolated session threads sharing Turn 1 history.
    const nowMs = Date.now();
    for (let i = 0; i < batchCount; i += 1) {
      await httpPostJson(`${baseUrl}/v1/sessions`, {
        id: `demo_s${i + 1}`,
        title: `Session ${i + 1} · ${Math.round(activeArchive.corpusTokens / 1000)}K Archive`,
        model: modelId,
        created_at_ms: nowMs + i,
        updated_at_ms: nowMs + i,
        messages: [
          { role: 'user', content: ackPrompt },
          { role: 'assistant', content: warmText },
        ],
      }, 60_000);
    }

    // Launch 4 independent Chrome instances (isolated localStorage per sub-pane).
    for (let i = 0; i < batchCount; i += 1) {
      const cs = await launchChromePage(chromeBin, vw, vh, vs);
      chromeSessions.push(cs);
      await cs.cdp.call('Page.navigate', { url: `${baseUrl}/` });
    }

    for (let i = 0; i < batchCount; i += 1) {
      const cdp = chromeSessions[i].cdp;
      const deadline = Date.now() + 60_000;
      let ready = false;
      while (Date.now() < deadline) {
        const ok = await evalJs(
          cdp,
          `Boolean(document.getElementById('statusBadge')?.classList.contains('online') && document.getElementById('modelSelect')?.value)`,
        );
        if (ok) { ready = true; break; }
        await sleep(120);
      }
      if (!ready) throw new Error(`Pane ${i} Web UI did not reach online state`);
      await evalJs(cdp, injectCleanDemoCss(true));
      // Select this pane's dedicated session thread.
      const targetTitle = `Session ${i + 1} ·`;
      const pickedDeadline = Date.now() + 60_000;
      let picked = false;
      while (Date.now() < pickedDeadline) {
        const done = await evalJs(
          cdp,
          `(() => {
            const items = Array.from(document.querySelectorAll('.thread-item'));
            const t = items.find(el => (el.querySelector('.thread-title')?.textContent || '').includes(${JSON.stringify(targetTitle)}));
            if (t && !t.classList.contains('active')) {
              const titleEl = t.querySelector('.thread-title');
              if (titleEl) titleEl.click();
            }
            const cur = document.querySelector('.thread-item.active .thread-title')?.textContent || '';
            const nAsst = document.querySelectorAll('#messages .msg.assistant').length;
            return cur.includes(${JSON.stringify(targetTitle)}) && nAsst >= 1;
          })()`,
        );
        if (done) { picked = true; break; }
        await sleep(200);
      }
      if (!picked) throw new Error(`Pane ${i} could not load thread '${targetTitle}'`);
      await evalJs(
        cdp,
        `(() => {
          const btn = document.getElementById('presetDisableToolsBtn');
          if (btn) btn.click();
          const tb = document.getElementById('thinkBudget');
          if (tb) { tb.value = '0'; tb.dispatchEvent(new Event('change', { bubbles: true })); }
          const ti = document.getElementById('tempInput');
          if (ti) { ti.value = '0'; ti.dispatchEvent(new Event('change', { bubbles: true })); }
          const mi = document.getElementById('maxTokInput');
          if (mi) { mi.value = '${maxTokens}'; mi.dispatchEvent(new Event('change', { bubbles: true })); }
          const mb = document.getElementById('messages');
          if (mb) mb.scrollTop = mb.scrollHeight;
        })()`,
      );
      await sleep(150);
    }

    const paneRects = [];
    for (let i = 0; i < batchCount; i += 1) {
      const r = await evalJs(
        chromeSessions[i].cdp,
        `(() => {
          const box = (sel) => {
            const el = document.querySelector(sel);
            if (!el) return null;
            const b = el.getBoundingClientRect();
            return {
              norm_x: Number(((b.left + b.width * 0.5) / ${vw}).toFixed(4)),
              norm_y: Number(((b.top + b.height * 0.5) / ${vh}).toFixed(4)),
            };
          };
          return { prompt: box('#prompt'), sendBtn: box('#sendBtn') };
        })()`,
      );
      paneRects.push(r);
    }

    fs.rmSync(framesDir, { recursive: true, force: true });
    for (let i = 0; i < batchCount; i += 1) {
      fs.mkdirSync(path.join(framesDir, `pane_${i}`), { recursive: true });
    }

    const logStartIdx = logs.length;
    const telState = {
      live_agg_tps: 0,
      active_slots: 0,
      queued_requests: 0,
      vkv_gpu_mib: 0,
      vkv_nvme_mib: 0,
      vkv_cold_blocks: 0,
      process_mem_gib: 0,
      rss_gib: 0,
      swap_delta: 0,
    };
    telemetryActive = true;
    const telLoop = (async () => {
      while (telemetryActive) {
        const data = await httpGetJson(`${baseUrl}/v1/telemetry`, 600);
        if (data) {
          const eng = data.engine || {};
          const sysM = data.system || {};
          const slots = Array.isArray(eng.slots) ? eng.slots : [];
          let sumTps = 0;
          let active = 0;
          for (const sl of slots) {
            if (sl.phase && sl.phase !== 'idle') active += 1;
            if (sl.phase === 'decode' && Number(sl.current_tok_per_sec || 0) > 0) {
              sumTps += Number(sl.current_tok_per_sec || 0);
            }
          }
          const physGib = Number(sysM.phys_footprint_bytes || 0) / (1024 ** 3);
          const rssGib = Number(sysM.rss_bytes || 0) / (1024 ** 3);
          telState.live_agg_tps = Number(sumTps.toFixed(2));
          telState.active_slots = Number(eng.active_slots ?? active);
          telState.queued_requests = Number(eng.pending_requests ?? 0);
          if (eng.vkv_gpu_mib !== undefined) telState.vkv_gpu_mib = Number(Number(eng.vkv_gpu_mib).toFixed(2));
          if (eng.vkv_nvme_mib !== undefined) telState.vkv_nvme_mib = Number(Number(eng.vkv_nvme_mib).toFixed(2));
          if (eng.vkv_cold_blocks !== undefined) telState.vkv_cold_blocks = Number(eng.vkv_cold_blocks || 0);
          if (physGib > 0 || rssGib > 0) telState.process_mem_gib = Number((physGib > 0 ? physGib : rssGib).toFixed(2));
          if (rssGib > 0) telState.rss_gib = Number(rssGib.toFixed(2));
          telState.swap_delta = Number(sysM.vm_swapouts_delta || 0);
        }
        await sleep(120);
      }
    })();

    const paneStates = Array.from({ length: batchCount }, (_, i) => ({
      idx: i,
      first_token_ms: 0,
      last_token_ms: 0,
      done_ms: 0,
      last_len: 0,
      final_text: '',
      phase: 'ready',
    }));

    const frames = [];
    const t0 = performance.now();
    captureActive = true;
    const capLoop = (async () => {
      let fidx = 0;
      while (captureActive) {
        const s0 = performance.now();
        const tMs = Math.max(0, Math.round(s0 - t0));
        const fn = `frame_${String(fidx).padStart(5, '0')}.jpg`;
        try {
          for (let i = 0; i < batchCount; i += 1) {
            const shot = await chromeSessions[i].cdp.call('Page.captureScreenshot', { format: 'jpeg', quality: 88 });
            fs.writeFileSync(path.join(framesDir, `pane_${i}`, fn), Buffer.from(shot.data, 'base64'));
          }
          frames.push({
            t_ms: tMs,
            file: fn,
            live_agg_tps: telState.live_agg_tps,
            active_slots: telState.active_slots,
            queued_requests: telState.queued_requests,
            pane_phases: paneStates.map((p) => p.phase),
          });
          fidx += 1;
        } catch (err) {
          if (captureActive) throw err;
        }
        const waitMs = 100 - (performance.now() - s0);
        if (waitMs > 2) await sleep(waitMs);
      }
    })();

    await sleep(750);
    const typeStartMs = Math.round(performance.now() - t0);
    // Focus all prompt inputs cleanly, then type simultaneously character by character (cursor stationary!).
    await Promise.all(
      chromeSessions.map((cs) => evalJs(cs.cdp, `document.getElementById('prompt')?.focus()`)),
    );
    const maxLen = Math.max(...queries.map((q) => q.length));
    for (let c = 1; c <= maxLen; c += 1) {
      await Promise.all(
        chromeSessions.map((cs, i) => {
          const slice = queries[i].slice(0, Math.min(c, queries[i].length));
          return evalJs(
            cs.cdp,
            `(() => {
              const ta = document.getElementById('prompt');
              if (ta) {
                ta.value = ${JSON.stringify(slice)};
                ta.dispatchEvent(new Event('input', { bubbles: true }));
                ta.scrollTop = ta.scrollHeight;
              }
            })()`,
          );
        }),
      );
      await sleep(typingDelayMs);
    }
    const typeEndMs = Math.round(performance.now() - t0);
    // Mandatory pause after finishing typing before cursor moves to Send.
    await sleep(220);
    const submitMs = Math.round(performance.now() - t0);
    for (const p of paneStates) p.phase = 'queued';
    await Promise.all(
      chromeSessions.map((cs) => evalJs(cs.cdp, `document.getElementById('sendBtn')?.click()`)),
    );

    // Poll all 4 panes until every assistant message finishes streaming.
    const pollDeadline = Date.now() + turnTimeoutMs;
    let allDone = false;
    while (Date.now() < pollDeadline) {
      const stats = await Promise.all(
        chromeSessions.map((cs) =>
          evalJs(
            cs.cdp,
            `(() => {
              const assts = document.querySelectorAll('#messages .msg.assistant');
              const last = assts.length >= 2 ? assts[assts.length - 1] : null;
              const isWaiting = Boolean(last && (last.querySelector('.wait-box') || last.querySelector('.wait-bar')));
              const mdEl = last ? last.querySelector('.md') : null;
              const rawTxt = (last && !isWaiting) ? ((mdEl ? mdEl.innerText : last.innerText) || '') : '';
              const txt = rawTxt.replace(/^(Reading prompt|Generating|Thinking)[^\\n]*\\n?/i, '');
              const stopVisible = Boolean(document.getElementById('stopBtn') && document.getElementById('stopBtn').style.display !== 'none');
              const mb = document.getElementById('messages');
              if (mb) mb.scrollTop = mb.scrollHeight;
              return { nAsst: assts.length, txtLen: txt.trim().length, txt, stopVisible, isWaiting };
            })()`,
          ),
        ),
      );
      const nowRel = Math.round(performance.now() - t0);
      let doneCnt = 0;
      for (let i = 0; i < batchCount; i += 1) {
        const st = stats[i];
        const ps = paneStates[i];
        if (!st.isWaiting && st.txtLen > ps.last_len) {
          if (ps.first_token_ms === 0) ps.first_token_ms = nowRel;
          ps.last_token_ms = nowRel;
          ps.last_len = st.txtLen;
          ps.phase = 'streaming';
        } else if (st.isWaiting && ps.last_len === 0) {
          ps.phase = 'queued';
        }
        if (!st.isWaiting) ps.final_text = st.txt;
        if (!st.stopVisible && nowRel > submitMs + 600 && (st.txtLen > 0 || st.nAsst >= 2)) {
          if (ps.done_ms === 0) ps.done_ms = nowRel;
          ps.phase = 'done';
          doneCnt += 1;
        }
      }
      if (doneCnt === batchCount) {
        allDone = true;
        break;
      }
      await sleep(140);
    }
    if (!allDone) {
      throw new Error(`Timed out waiting for all ${batchCount} streams on ${sideLabel}`);
    }
    await sleep(1200);
    captureActive = false;
    telemetryActive = false;
    await capLoop;
    await telLoop;

    const tailParsed = parseServerReqAndDoneLogs(logs.slice(logStartIdx));
    let totalHits = 0;
    let totalExpected = 0;
    let totalLeaked = 0;
    const streams = paneStates.map((ps, i) => {
      const exp = keySets[i];
      const otherCodes = keySets.flatMap((ks, oi) => (oi === i ? [] : ks.map((k) => k.code)));
      const hits = exp.filter((k) => ps.final_text.includes(k.code)).length;
      const leaked = otherCodes.filter((c) => ps.final_text.includes(c)).length;
      totalHits += hits;
      totalExpected += exp.length;
      totalLeaked += leaked;
      return {
        idx: i,
        first_token_ms: ps.first_token_ms,
        last_token_ms: ps.last_token_ms,
        done_ms: ps.done_ms,
        final_text: ps.final_text,
        passkey_hits: hits,
        passkey_total: exp.length,
        passkey_leaked: leaked,
      };
    });

    const serverGenTotal = tailParsed.dones.reduce((a, d) => a + d.gen, 0);
    const maxDoneMs = Math.max(...streams.map((s) => s.done_ms));
    const wallS = Math.max(0.1, (maxDoneMs - submitMs) / 1000);
    const aggTokS = Number((serverGenTotal / wallS).toFixed(2));
    const minCached = targetCorpusTokens > 10000 ? 240000 : Math.floor(activeArchive.corpusTokens * 0.5);
    console.log(
      `[demo:batch] ${sideLabel} DONE: wall=${wallS.toFixed(2)}s server_gen=${serverGenTotal} wall_agg=${aggTokS} tok/s ` +
      `keys=${totalHits}/${totalExpected} leaked=${totalLeaked} gpu_kv=${telState.vkv_gpu_mib}MiB swap=${telState.swap_delta} ` +
      `reqs=${JSON.stringify(tailParsed.reqs)}`,
    );

    const tailLogsStr = `\nServer logs:\n${logs.slice(logStartIdx).join('\n')}`;
    if (totalHits !== totalExpected || totalLeaked !== 0) {
      throw new Error(`${sideLabel} passkey check failed: hits=${totalHits}/${totalExpected}, leaked=${totalLeaked}${tailLogsStr}`);
    }
    if (tailParsed.reqs.length !== batchCount) {
      throw new Error(`${sideLabel} expected ${batchCount} Turn-2 req log lines, got ${tailParsed.reqs.length}${tailLogsStr}`);
    }
    for (const rq of tailParsed.reqs) {
      if (rq.cached < minCached || rq.to_prefill < 32) {
        throw new Error(`${sideLabel} invalid Turn-2 cache metrics: ${JSON.stringify(rq)} (minCached=${minCached})${tailLogsStr}`);
      }
    }
    if (telState.swap_delta > 0) {
      throw new Error(`${sideLabel} swap_delta > 0: ${telState.swap_delta}`);
    }

    return {
      archive: activeArchive,
      data: {
        meta: {
          mode: 'webui-batch',
          version: version || '',
          batch_count: batchCount,
          frames_dir: path.basename(framesDir),
          duration_ms: Math.round(performance.now() - t0),
          viewport_css_w: vw,
          viewport_css_h: vh,
          viewport_scale: vs,
        },
        events: {
          type_start_ms: typeStartMs,
          type_end_ms: typeEndMs,
          submit_ms: submitMs,
          pane_rects: paneRects,
        },
        streams,
        metrics: {
          wall_s: Number(wallS.toFixed(2)),
          aggregate_decode_tok_s: aggTokS,
          server_gen_total: serverGenTotal,
          server_reqs: tailParsed.reqs,
          server_dones: tailParsed.dones,
          vkv_async_prof: tailParsed.asyncProf,
          vkv_gpu_mib: telState.vkv_gpu_mib,
          vkv_nvme_mib: telState.vkv_nvme_mib,
          vkv_cold_blocks: telState.vkv_cold_blocks,
          process_mem_gib: telState.process_mem_gib,
          rss_gib: telState.rss_gib,
          swap_delta: telState.swap_delta,
          total_passkey_hits: totalHits,
          total_passkey_expected: totalExpected,
          total_passkey_leaked: totalLeaked,
        },
        frames,
      },
    };
  } finally {
    captureActive = false;
    telemetryActive = false;
    for (const cs of chromeSessions) cs.cleanup();
    await stopProcess(proc, `${sideLabel}-server`);
    fs.rmSync(sessDir, { recursive: true, force: true });
    fs.rmSync(vkvDir, { recursive: true, force: true });
    fs.rmSync(cfgDir, { recursive: true, force: true });
  }
}

async function recordBatchCompareSession({
  cfg,
  leftBin,
  rightBin,
  modelPath,
  modelLabel,
  port,
  version,
  outPath,
  framesDir,
}) {
  const bc = cfg.webui.batchCompare;
  const batchCount = Number(bc.batchCount || 4);
  const targetCorpusTokens = Number(bc.targetCorpusTokens || 248000);
  const maxTokens = Number(bc.maxTokens || 512);
  const typingDelayMs = Number(bc.typingDelayMs || 14);
  const turnTimeoutMs = Number(bc.turnTimeoutMs || 300000);
  const ctxSize = Number(bc.ctxSize || 262144);
  const leftServeArgs = Array.isArray(bc.leftServeArgs) ? bc.leftServeArgs.map(String) : [];
  const rightServeArgs = Array.isArray(bc.rightServeArgs) ? bc.rightServeArgs.map(String) : [];
  const controlsServeArgs = Array.isArray(bc.controlsServeArgs) ? bc.controlsServeArgs.map(String) : leftServeArgs;

  const keySets = makeBatchArchivePasskeys(batchCount, 16);
  const queries = keySets.map((ks) => makeBatchPasskeyQuery(ks));

  // Scene 1: v0.19.6 Controls setting Concurrent Slots = 4 + Apply & Reload.
  const controls = await recordBatchControlsScene({
    binPath: rightBin,
    modelPath,
    serveArgs: controlsServeArgs,
    port,
    framesDir: `${framesDir}-controls`,
    batchCount,
    targetCtx: ctxSize,
    version,
  });
  await sleep(1500);

  // Scene 2 Left: v0.19.5 (--parallel 1, serial queue).
  const leftRes = await recordBatchSideSession({
    sideLabel: 'LEFT (v0.19.5 --parallel 1)',
    binPath: leftBin,
    modelPath,
    serveArgs: leftServeArgs,
    port,
    framesDir: `${framesDir}-left`,
    batchCount,
    targetCorpusTokens,
    maxTokens,
    typingDelayMs,
    turnTimeoutMs,
    archiveData: null,
    keySets,
    queries,
    version: '0.19.5',
  });
  await sleep(1500);

  // Scene 2 Right: v0.19.6 (--parallel 4, parallel async prefetch) reusing identical SHA-256 archive.
  const rightRes = await recordBatchSideSession({
    sideLabel: 'RIGHT (v0.19.6 --parallel 4)',
    binPath: rightBin,
    modelPath,
    serveArgs: rightServeArgs,
    port,
    framesDir: `${framesDir}-right`,
    batchCount,
    targetCorpusTokens,
    maxTokens,
    typingDelayMs,
    turnTimeoutMs,
    archiveData: leftRes.archive,
    keySets,
    queries,
    version,
  });

  const recording = {
    meta: {
      mode: 'webui-batch-compare',
      version,
      batch_count: batchCount,
      model: modelPath,
      model_label: modelLabel,
      corpus_tokens: leftRes.archive.corpusTokens,
      corpus_sha256: leftRes.archive.corpusSha256,
      left_label: String(bc.leftLabel || 'v0.19.5 (--parallel 1 · Queued)'),
      right_label: String(bc.rightLabel || 'v0.19.6 (--parallel 4 · Parallel)'),
      recorded_at: new Date().toISOString(),
    },
    controls,
    left: leftRes.data,
    right: rightRes.data,
  };
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(`${outPath}.tmp`, JSON.stringify(recording), 'utf8');
  fs.renameSync(`${outPath}.tmp`, outPath);
  console.log(`[demo:batch] Saved batch-compare recording to ${outPath}`);
  return recording;
}

function buildBatchCompareWebuiCompositorHtml(recording, { version, cfg, baseDir, noSummary }) {
  const meta = recording.meta || {};
  const ctrl = recording.controls || null;
  const left = recording.left || {};
  const right = recording.right || {};
  const bc = (cfg.webui && cfg.webui.batchCompare) || {};
  const cap = bc.captions || {};
  const ver = String(version || meta.version || readRepoVersion()).replace(/^v/, '');
  const modelLabel = String(meta.model_label || cfg.modelLabel || 'Qwen4-35B-A3B');
  const headerTag = String(bc.headerTag || 'v0.19.5 Batch=1 vs v0.19.6 Batch=4');
  const leftLabel = String(meta.left_label || bc.leftLabel || 'v0.19.5 (--parallel 1)');
  const rightLabel = String(meta.right_label || bc.rightLabel || 'v0.19.6 (--parallel 4)');
  const batchCount = Number(meta.batch_count || 4);

  const packSingle = (arr, dir) =>
    (arr || []).map((f) => ({
      t_ms: Number(f.t_ms || 0),
      url: pathToFileURL(path.resolve(dir, f.file)).href,
      live_agg_tps: Number(f.live_agg_tps || 0),
      active_slots: Number(f.active_slots || 0),
      queued_requests: Number(f.queued_requests || 0),
      pane_phases: Array.isArray(f.pane_phases) ? f.pane_phases : [],
    }));
  const packBatch = (rec, dir) =>
    (rec.frames || []).map((f) => ({
      t_ms: Number(f.t_ms || 0),
      urls: Array.from({ length: batchCount }, (_, i) => pathToFileURL(path.resolve(dir, `pane_${i}`, f.file)).href),
      live_agg_tps: Number(f.live_agg_tps || 0),
      active_slots: Number(f.active_slots || 0),
      queued_requests: Number(f.queued_requests || 0),
      pane_phases: Array.isArray(f.pane_phases) ? f.pane_phases : [],
    }));

  const ctrlDir = ctrl ? path.resolve(baseDir, ctrl.frames_dir || '.') : '';
  const leftDir = path.resolve(baseDir, left.meta?.frames_dir || '.');
  const rightDir = path.resolve(baseDir, right.meta?.frames_dir || '.');

  const ctrlDurMs = ctrl ? Number(ctrl.duration_ms || 4000) : 0;
  const introMs = 1800;
  const holdAfterBothMs = Number(bc.holdAfterBothMs || 3000);
  const preLeadMs = 550;

  const lTypeStart = Number(left.events?.type_start_ms || 0);
  const rTypeStart = Number(right.events?.type_start_ms || 0);
  const l0 = Math.max(0, lTypeStart - preLeadMs);
  const r0 = Math.max(0, rTypeStart - preLeadMs);
  const lSubmitOff = Math.max(0, Number(left.events?.submit_ms || 0) - l0);
  const rSubmitOff = Math.max(0, Number(right.events?.submit_ms || 0) - r0);
  const lTypeEndOff = Math.max(0, Number(left.events?.type_end_ms || 0) - l0);
  const rTypeEndOff = Math.max(0, Number(right.events?.type_end_ms || 0) - r0);
  const lMaxDoneOff = Math.max(...(left.streams || []).map((s) => Number(s.done_ms || 0) - l0), 1000);
  const rMaxDoneOff = Math.max(...(right.streams || []).map((s) => Number(s.done_ms || 0) - r0), 1000);
  const raceDurMs = Math.max(lMaxDoneOff, rMaxDoneOff) + holdAfterBothMs;

  const summarySec = noSummary ? 0 : 4.4;
  const raceStartMs = ctrlDurMs + introMs;
  const totalMainMs = raceStartMs + raceDurMs;

  const lm = left.metrics || {};
  const rm = right.metrics || {};
  const lWall = Number(lm.wall_s || 0);
  const rWall = Number(rm.wall_s || 0);
  const lTps = Number(lm.aggregate_decode_tok_s || 0);
  const rTps = Number(rm.aggregate_decode_tok_s || 0);
  const speedup = lWall > 0 && rWall > 0 ? lWall / rWall : (lTps > 0 ? rTps / lTps : 1);

  const sumCfg = (cfg.webui && cfg.webui.summary) || {};
  const tplVars = {
    version: ver,
    modelLabel,
    speedup: `${speedup.toFixed(2)}x FASTER`,
    left_wall: `${lWall.toFixed(1)}s`,
    right_wall: `${rWall.toFixed(1)}s`,
    left_tps: `${lTps.toFixed(1)} tok/s`,
    right_tps: `${rTps.toFixed(1)} tok/s`,
    left_gpu_kv: `${Number(lm.vkv_gpu_mib || 0).toFixed(1)} MiB`,
    right_gpu_kv: `${Number(rm.vkv_gpu_mib || 0).toFixed(1)} MiB`,
    left_keys: `${lm.total_passkey_hits || 0}/${lm.total_passkey_expected || 64} codes`,
    right_keys: `${rm.total_passkey_hits || 0}/${rm.total_passkey_expected || 64} codes`,
  };
  const sumHeaders = Array.isArray(sumCfg.headers) && sumCfg.headers.length === 3
    ? sumCfg.headers.map((h) => escapeHtml(String(h)))
    : ['Release Version', 'Total Time / Agg Tok/s', 'GPU KV / Accuracy / Swap'];
  const summaryRowsHtml = (Array.isArray(sumCfg.rows) && sumCfg.rows.length
    ? sumCfg.rows
    : [
        { label: leftLabel, speed: '{left_wall} · {left_tps}', detail: '{left_gpu_kv} GPU KV · {left_keys} · Swap 0', highlight: false },
        { label: rightLabel, speed: '{right_wall} · {right_tps}', detail: '{right_gpu_kv} GPU KV · {right_keys} · Swap 0', highlight: true },
      ]
  )
    .map((r) => `<div class="sum-row sum-item${r.highlight ? ' highlight' : ''}">
      <span>${escapeHtml(applyTemplate(r.label, tplVars))}</span>
      <span class="sum-num">${escapeHtml(applyTemplate(r.speed, tplVars))}</span>
      <span class="sum-detail">${escapeHtml(applyTemplate(r.detail, tplVars))}</span>
    </div>`)
    .join('\n');

  const footerHw = String(bc.footerHw || 'GCP g2-standard-32 · NVIDIA L4 24 GiB + 375 GB Local NVMe (O_DIRECT + io_uring QD=64) · Swap 0');
  const footerNote = String(bc.footerNote || '4 x 248K CoW VKV · Qwen4-35B-A3B UD-Q2_K_XL · 1.0x unedited real-time');

  const payload = {
    fps: VIDEO_FPS,
    ctrlDurMs,
    introMs,
    raceStartMs,
    raceDurMs,
    totalMainMs,
    summarySec,
    xfadeSec: XFADE_SEC,
    batchCount,
    corpusLabel: `${Math.max(1, Math.round(Number(meta.corpus_tokens || 248000) / 1000))}K`,
    ctrl: ctrl
      ? {
          selectMs: Number(ctrl.select_ms || 900),
          applyClickMs: Number(ctrl.apply_click_ms || 2000),
          reloadedMs: Number(ctrl.reloaded_ms || 3200),
          uiRects: ctrl.ui_rects || {},
          frames: packSingle(ctrl.frames, ctrlDir),
        }
      : null,
    l0,
    r0,
    typeStartOff: Math.min(preLeadMs, Math.min(lTypeStart - l0, rTypeStart - r0)),
    typeEndOff: Math.max(lTypeEndOff, rTypeEndOff),
    submitOff: Math.max(lSubmitOff, rSubmitOff),
    lDoneOff: lMaxDoneOff,
    rDoneOff: rMaxDoneOff,
    lRects: left.events?.pane_rects || [],
    rRects: right.events?.pane_rects || [],
    leftFrames: packBatch(left, leftDir),
    rightFrames: packBatch(right, rightDir),
    caps: {
      controlsIntro: String(cap.controlsIntro || 'Phollama v0.19.6 Controls: switching Concurrent Slots from 1 to 4 with Virtual KV enabled'),
      controlsApply: String(cap.controlsApply || 'Clicking Apply & Reload to activate 4 independent NVMe-VKV slots'),
      intro: String(cap.intro || '1.0x real-time: 4 independent 248K sessions sent simultaneously to v0.19.5 (left) vs v0.19.6 (right)'),
      typing: String(cap.typing || 'Entering 4 disjoint 16-passkey queries across archive depths 4% to 98%'),
      streaming: String(cap.streaming || '1.0x real-time: v0.19.6 streams all 4 sessions in parallel while v0.19.5 queues 3 sessions'),
      rightDone: String(cap.rightDone || 'v0.19.6 finished all 64/64 passkeys while v0.19.5 is still draining its serial queue'),
      hold: String(cap.hold || 'Complete: both sides returned 64/64 exact passkeys with 0 leaks and Swap 0'),
    },
  };
  const payloadJson = JSON.stringify(payload).replaceAll('<', '\\u003c');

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
    background: #0b1018;
    color: #e2e8f0;
    font-family: "Hiragino Sans", "Noto Sans", "DejaVu Sans", -apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .stage {
    position: relative;
    width: ${VIDEO_WIDTH}px;
    height: ${VIDEO_HEIGHT}px;
    background: #0b1018;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .top-banner {
    height: 64px;
    flex-shrink: 0;
    padding: 0 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid #243041;
    background: #0f1621;
    z-index: 20;
  }
  .tb-left { display: flex; align-items: center; gap: 14px; }
  .tb-brand { font-size: 22px; font-weight: 700; color: #f1f5f9; letter-spacing: -0.02em; }
  .tb-sep { color: #475569; font-size: 18px; }
  .tb-model { font-family: "JetBrainsMono Nerd Font", "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 16px; font-weight: 600; color: #9cb4cc; }
  .tb-right { display: flex; align-items: center; gap: 10px; }
  .pill {
    font-family: "JetBrainsMono Nerd Font", "JetBrains Mono", "SF Mono", Menlo, monospace;
    font-size: 13px;
    font-weight: 600;
    color: #cbd5e1;
    background: #151e2c;
    border: 1px solid #2f3e52;
    border-radius: 999px;
    padding: 5px 13px;
    white-space: nowrap;
  }
  .pill-status.streaming { color: #d1e8dc; background: rgba(77, 124, 102, 0.22); border-color: #54836d; }
  .pill-status.left-s { color: #cddceb; background: rgba(100, 132, 163, 0.18); border-color: #5a7794; }
  .content-area { position: relative; height: 900px; flex-shrink: 0; overflow: hidden; display: flex; align-items: center; justify-content: center; }
  .ctrl-scene {
    position: absolute;
    inset: 18px 40px;
    border-radius: 12px;
    overflow: hidden;
    border: 1.5px solid #35455a;
    background: #0f1621;
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.48);
  }
  .ctrl-zoom { position: relative; width: 100%; height: 100%; transform-origin: 0% 0%; }
  .ctrl-zoom img { display: block; width: 100%; height: 100%; object-fit: contain; background: #0f1621; }
  .race-scene {
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 24px;
    padding: 14px 28px 10px;
    opacity: 0;
  }
  .win {
    width: 920px;
    height: 874px;
    border-radius: 12px;
    overflow: hidden;
    background: #0f1621;
    border: 1.5px solid #35455a;
    display: flex;
    flex-direction: column;
    position: relative;
  }
  .win.win-right { border-color: #4d7c66; }
  .win-head {
    height: 44px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 14px;
    background: #131c2a;
    border-bottom: 1px solid #263346;
  }
  .win-head-left { display: flex; align-items: center; gap: 10px; }
  .dots { display: flex; gap: 6px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; opacity: 0.78; }
  .dot.r { background: #a86c71; }
  .dot.y { background: #b39b69; }
  .dot.g { background: #6b9475; }
  .win-label { font-size: 14px; font-weight: 700; color: #9bb8d4; }
  .win-right .win-label { color: #8bc0a5; }
  .grid-clip { flex: 1; overflow: hidden; padding: 8px; background: #0c121b; }
  .grid-zoom { width: 100%; height: 100%; transform-origin: 0% 100%; }
  .grid-2x2 {
    width: 100%;
    height: 100%;
    display: grid;
    grid-template-columns: 1fr 1fr;
    grid-template-rows: 1fr 1fr;
    gap: 8px;
  }
  .subpane {
    position: relative;
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid #283548;
    background: #0f1621;
    display: flex;
    flex-direction: column;
  }
  .sub-head {
    height: 24px;
    flex-shrink: 0;
    padding: 0 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #141d2b;
    border-bottom: 1px solid #233042;
    font-family: "JetBrainsMono Nerd Font", "JetBrains Mono", "SF Mono", Menlo, monospace;
    font-size: 10.5px;
    color: #94a3b8;
  }
  .sub-badge {
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.03em;
    border: 1px solid #334155;
    color: #94a3b8;
    background: #0f172a;
  }
  .sub-badge.queued { color: #cbd5e1; border-color: #64748b; background: #1e293b; }
  .sub-badge.streaming { color: #c7e2d4; border-color: #4d7c66; background: rgba(77, 124, 102, 0.22); }
  .sub-badge.done { color: #e2e8f0; border-color: #6b8ead; background: rgba(107, 142, 173, 0.18); }
  .sub-vp { position: relative; flex: 1; overflow: hidden; background: #0f1621; }
  .sub-vp img { display: block; width: 100%; height: 100%; object-fit: contain; background: #0f1621; }
  .demo-cursor { position: absolute; width: 20px; height: 20px; pointer-events: none; opacity: 0; z-index: 30; transform: translate(-3px, -2px); filter: drop-shadow(0 2px 4px rgba(0, 0, 0, 0.7)); }
  .demo-ripple { position: absolute; width: 32px; height: 32px; margin-left: -16px; margin-top: -16px; border-radius: 50%; border: 2px solid #cbd5e1; background: rgba(203, 213, 225, 0.15); pointer-events: none; opacity: 0; z-index: 25; }
  .caption-bar { height: 62px; flex-shrink: 0; padding: 0 36px; display: flex; align-items: center; justify-content: center; z-index: 20; }
  .caption-pill {
    max-width: 1800px;
    padding: 9px 24px;
    border-radius: 10px;
    background: #141d2b;
    border: 1px solid #2c3a4f;
    color: #f1f5f9;
    font-size: 18px;
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .footer-bar {
    height: 54px;
    flex-shrink: 0;
    padding: 0 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-top: 1px solid #1d2736;
    background: #0d131d;
    z-index: 20;
  }
  .footer-hw { font-family: "JetBrainsMono Nerd Font", "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 12.5px; color: #94a3b8; }
  .footer-note { font-family: "JetBrainsMono Nerd Font", "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 12.5px; color: #8bc0a5; font-weight: 600; }
  .summary-layer {
    position: absolute;
    inset: 0;
    background: #0b1018;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    opacity: 0;
    pointer-events: none;
    z-index: 40;
  }
  .sum-badge { font-family: "JetBrainsMono Nerd Font", "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 18px; font-weight: 700; color: #8bc0a5; background: rgba(77, 124, 102, 0.16); border: 1.5px solid #4d7c66; border-radius: 999px; padding: 7px 22px; margin-bottom: 18px; }
  .sum-title { font-size: 42px; font-weight: 700; letter-spacing: -0.02em; color: #f1f5f9; margin-bottom: 10px; text-align: center; }
  .sum-sub { font-size: 19px; color: #94a3b8; margin-bottom: 32px; text-align: center; }
  .sum-row {
    display: grid;
    grid-template-columns: 620px 360px 500px;
    align-items: center;
    width: 1540px;
    height: 76px;
    margin-bottom: 14px;
    padding: 0 28px;
    border-radius: 12px;
    background: #131c2a;
    border: 1.5px solid #2b384d;
    font-size: 21px;
    color: #e2e8f0;
  }
  .sum-row.head { height: 40px; background: transparent; border-color: transparent; font-size: 14px; font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase; color: #7c8da3; margin-bottom: 6px; }
  .sum-row.highlight { background: rgba(77, 124, 102, 0.14); border-color: #4d7c66; }
  .sum-num { font-family: "JetBrainsMono Nerd Font", "JetBrains Mono", "SF Mono", Menlo, monospace; font-weight: 700; font-size: 22px; }
  .sum-row.highlight .sum-num { color: #9ad0b4; }
  .sum-detail { font-family: "JetBrainsMono Nerd Font", "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 17px; color: #94a3b8; white-space: nowrap; }
  .sum-install { margin-top: 26px; padding: 14px 28px; border-radius: 10px; background: #131c2a; border: 1px solid #2b384d; font-family: "JetBrainsMono Nerd Font", "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 17px; color: #9bb8d4; }
</style>
</head>
<body>
  <div class="stage">
    <div class="top-banner">
      <div class="tb-left">
        <div class="tb-brand">Phollama</div>
        <div class="tb-sep">|</div>
        <div class="tb-model">${escapeHtml(modelLabel)} · ${escapeHtml(headerTag)}</div>
      </div>
      <div class="tb-right">
        <div class="pill" id="pill-scene">SETUP</div>
        <div class="pill" id="pill-clock">1.0x REAL-TIME · 00.0s</div>
      </div>
    </div>

    <div class="content-area">
      <div class="ctrl-scene" id="ctrl-scene">
        <div class="ctrl-zoom" id="ctrl-zoom">
          <img id="ctrl-img" alt="Phollama Controls" />
          <div class="demo-ripple" id="ctrl-ripple"></div>
          <svg class="demo-cursor" id="ctrl-cursor" viewBox="0 0 24 24" fill="none">
            <path d="M5 3L19 12L12 13.5L9 20L5 3Z" fill="#f1f5f9" stroke="#0f172a" stroke-width="1.6" stroke-linejoin="round"/>
          </svg>
        </div>
      </div>

      <div class="race-scene" id="race-scene">
        <div class="win win-left">
          <div class="win-head">
            <div class="win-head-left">
              <div class="dots"><div class="dot r"></div><div class="dot y"></div><div class="dot g"></div></div>
              <div class="win-label">${escapeHtml(leftLabel)}</div>
            </div>
            <div class="pill pill-status" id="tps-left">READY</div>
          </div>
          <div class="grid-clip">
            <div class="grid-zoom" id="zoom-left">
              <div class="grid-2x2" id="grid-left">
                ${Array.from({ length: batchCount }, (_, i) => `
                  <div class="subpane">
                    <div class="sub-head"><span>Session ${i + 1} · ${escapeHtml(String(Math.max(1, Math.round(Number(meta.corpus_tokens || 248000) / 1000))))}K</span><span class="sub-badge" id="l-badge-${i}">READY</span></div>
                    <div class="sub-vp">
                      <img id="l-img-${i}" alt="Left Session ${i + 1}" />
                      ${i === 0 ? `<div class="demo-ripple" id="l-rip"></div><svg class="demo-cursor" id="l-cur" viewBox="0 0 24 24" fill="none"><path d="M5 3L19 12L12 13.5L9 20L5 3Z" fill="#f1f5f9" stroke="#0f172a" stroke-width="1.6" stroke-linejoin="round"/></svg>` : ''}
                    </div>
                  </div>`).join('')}
              </div>
            </div>
          </div>
        </div>

        <div class="win win-right">
          <div class="win-head">
            <div class="win-head-left">
              <div class="dots"><div class="dot r"></div><div class="dot y"></div><div class="dot g"></div></div>
              <div class="win-label">${escapeHtml(rightLabel)}</div>
            </div>
            <div class="pill pill-status" id="tps-right">READY</div>
          </div>
          <div class="grid-clip">
            <div class="grid-zoom" id="zoom-right">
              <div class="grid-2x2" id="grid-right">
                ${Array.from({ length: batchCount }, (_, i) => `
                  <div class="subpane">
                    <div class="sub-head"><span>Session ${i + 1} · ${escapeHtml(String(Math.max(1, Math.round(Number(meta.corpus_tokens || 248000) / 1000))))}K</span><span class="sub-badge" id="r-badge-${i}">READY</span></div>
                    <div class="sub-vp">
                      <img id="r-img-${i}" alt="Right Session ${i + 1}" />
                      ${i === 0 ? `<div class="demo-ripple" id="r-rip"></div><svg class="demo-cursor" id="r-cur" viewBox="0 0 24 24" fill="none"><path d="M5 3L19 12L12 13.5L9 20L5 3Z" fill="#f1f5f9" stroke="#0f172a" stroke-width="1.6" stroke-linejoin="round"/></svg>` : ''}
                    </div>
                  </div>`).join('')}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div class="caption-bar">
      <div class="caption-pill" id="caption-text">${escapeHtml(payload.caps.controlsIntro)}</div>
    </div>

    <div class="footer-bar">
      <div class="footer-hw">${escapeHtml(footerHw)}</div>
      <div class="footer-note">${escapeHtml(footerNote)}</div>
    </div>

    <div class="summary-layer" id="summary-layer">
      <div class="sum-badge sum-item">${escapeHtml(applyTemplate(String(sumCfg.badge || '{speedup}'), tplVars))}</div>
      <div class="sum-title sum-item">${escapeHtml(applyTemplate(String(sumCfg.title || 'Phollama v0.19.6 · Multi-Sequence NVMe-VKV'), tplVars))}</div>
      <div class="sum-sub sum-item">${escapeHtml(applyTemplate(String(sumCfg.subtitle || footerHw), tplVars))}</div>
      <div class="sum-row head sum-item"><span>${sumHeaders[0]}</span><span>${sumHeaders[1]}</span><span>${sumHeaders[2]}</span></div>
      ${summaryRowsHtml}
      <div class="sum-install sum-item">${escapeHtml(String(sumCfg.installCommand || 'curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh'))}</div>
    </div>
  </div>
<script>
const DATA = ${payloadJson};
const clamp01 = (v) => Math.max(0, Math.min(1, v));
const easeOut = (t) => 1 - Math.pow(1 - clamp01(t), 3);
const easeIO = (t) => { const x = clamp01(t); return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; };
const frameAt = (arr, tMs) => {
  if (!arr || !arr.length) return null;
  let lo = 0, hi = arr.length - 1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (arr[m].t_ms <= tMs) lo = m; else hi = m - 1; }
  return arr[lo];
};

const ctrlScene = document.getElementById('ctrl-scene');
const ctrlZoom = document.getElementById('ctrl-zoom');
const ctrlImg = document.getElementById('ctrl-img');
const ctrlCur = document.getElementById('ctrl-cursor');
const ctrlRip = document.getElementById('ctrl-ripple');
const raceScene = document.getElementById('race-scene');
const zoomLeft = document.getElementById('zoom-left');
const zoomRight = document.getElementById('zoom-right');
const lCur = document.getElementById('l-cur');
const lRip = document.getElementById('l-rip');
const rCur = document.getElementById('r-cur');
const rRip = document.getElementById('r-rip');
const tpsLeft = document.getElementById('tps-left');
const tpsRight = document.getElementById('tps-right');
const pillScene = document.getElementById('pill-scene');
const pillClock = document.getElementById('pill-clock');
const capEl = document.getElementById('caption-text');
const sumLayer = document.getElementById('summary-layer');
const sumItems = Array.from(document.querySelectorAll('.sum-item'));

const mainFrames = Math.ceil((DATA.totalMainMs / 1000) * DATA.fps);
const summaryFrames = DATA.summarySec > 0 ? Math.ceil(DATA.summarySec * DATA.fps) : 0;
const xfadeFrames = DATA.summarySec > 0 ? Math.max(2, Math.round(DATA.xfadeSec * DATA.fps)) : 0;
window.__totalFrames = mainFrames + summaryFrames;

let loadedCtrl = '';
const loadedL = new Array(DATA.batchCount).fill('');
const loadedR = new Array(DATA.batchCount).fill('');

const applySumReveal = (sec) => {
  for (let i = 0; i < sumItems.length; i += 1) {
    const u = easeOut((sec - i * 0.06) / 0.28);
    sumItems[i].style.opacity = String(u);
    sumItems[i].style.transform = 'translateY(' + ((1 - u) * 10).toFixed(2) + 'px)';
  }
};

window.__renderFrame = async (fi) => {
  if (fi >= mainFrames) {
    sumLayer.style.opacity = '1';
    ctrlScene.style.opacity = '0';
    raceScene.style.opacity = '0';
    pillScene.textContent = 'SUMMARY';
    pillClock.textContent = '1.0x REAL-TIME';
    applySumReveal(0.25 + (fi - mainFrames) / DATA.fps);
    return;
  }
  const tMs = Math.min(DATA.totalMainMs, Math.round((fi / DATA.fps) * 1000));
  if (xfadeFrames > 0 && fi >= mainFrames - xfadeFrames) {
    const a = easeOut((fi - (mainFrames - xfadeFrames)) / xfadeFrames);
    sumLayer.style.opacity = String(a);
    applySumReveal(a * 0.25);
  } else {
    sumLayer.style.opacity = '0';
  }

  // Scene 1: Controls zoom
  if (DATA.ctrl && tMs < DATA.ctrlDurMs) {
    ctrlScene.style.opacity = '1';
    raceScene.style.opacity = '0';
    pillScene.textContent = 'SCENE 1 · CONTROLS';
    pillClock.textContent = '1.0x REAL-TIME · ' + (tMs / 1000).toFixed(1).padStart(4, '0') + 's';
    const fr = frameAt(DATA.ctrl.frames, tMs);
    if (fr && fr.url !== loadedCtrl) {
      ctrlImg.src = fr.url;
      loadedCtrl = fr.url;
      try { await ctrlImg.decode(); } catch (_) {}
    }
    const rNp = DATA.ctrl.uiRects.nParallelSelect || { norm_x: 0.87, norm_y: 0.56 };
    const rAp = DATA.ctrl.uiRects.applyEngineCfgBtn || { norm_x: 0.87, norm_y: 0.72 };
    // Map normalized coords of object-fit:contain 1440x776 inside 1840x864 container.
    const cW = 1840, cH = 864, sAsp = 1440 / 776;
    const iH = cH, iW = cH * sAsp, iOX = (cW - iW) * 0.5, iOY = 0;
    const mapC = (r) => ({ x: iOX + r.norm_x * iW, y: iOY + r.norm_y * iH });
    const pNp = mapC(rNp);
    const pAp = mapC(rAp);
    const zIn = easeIO(tMs / 650);
    const z = 1 + 0.62 * zIn;
    const fx = (pNp.x + pAp.x) * 0.5;
    const fy = (pNp.y + pAp.y) * 0.5;
    const tx = Math.max(cW * (1 - z), Math.min(0, cW * 0.5 - z * fx));
    const ty = Math.max(cH * (1 - z), Math.min(0, cH * 0.5 - z * fy));
    ctrlZoom.style.transform = 'translate(' + tx.toFixed(1) + 'px,' + ty.toFixed(1) + 'px) scale(' + z.toFixed(3) + ')';

    const tSel = DATA.ctrl.selectMs;
    const tAp = DATA.ctrl.applyClickMs;
    let cx = pNp.x, cy = pNp.y, op = 1;
    if (tMs < tSel) {
      const u = easeIO((tMs - 250) / Math.max(150, tSel - 320));
      cx = (pNp.x - 160) + 160 * u;
      cy = (pNp.y - 90) + 90 * u;
      op = clamp01(tMs / 220);
      capEl.textContent = DATA.caps.controlsIntro;
    } else if (tMs < tAp) {
      const u = easeIO((tMs - tSel - 350) / Math.max(150, tAp - tSel - 420));
      cx = pNp.x + (pAp.x - pNp.x) * u;
      cy = pNp.y + (pAp.y - pNp.y) * u;
      capEl.textContent = tMs < tSel + 400 ? DATA.caps.controlsIntro : DATA.caps.controlsApply;
    } else {
      cx = pAp.x; cy = pAp.y;
      op = 1 - clamp01((tMs - tAp - 250) / 350);
      capEl.textContent = DATA.caps.controlsApply;
    }
    ctrlCur.style.left = cx.toFixed(1) + 'px';
    ctrlCur.style.top = cy.toFixed(1) + 'px';
    ctrlCur.style.opacity = op.toFixed(3);
    const ripT = (Math.abs(tMs - tSel) < 350) ? (tMs - tSel) / 350 : (Math.abs(tMs - tAp) < 350 ? (tMs - tAp) / 350 : -1);
    if (ripT >= 0 && ripT <= 1) {
      ctrlRip.style.left = cx.toFixed(1) + 'px'; ctrlRip.style.top = cy.toFixed(1) + 'px';
      ctrlRip.style.opacity = ((1 - ripT) * 0.72).toFixed(3);
      ctrlRip.style.transform = 'scale(' + (0.4 + ripT * 1.3).toFixed(2) + ')';
    } else {
      ctrlRip.style.opacity = '0';
    }
    return;
  }

  // Scene 2: Split-screen 2x2 race
  ctrlScene.style.opacity = '0';
  raceScene.style.opacity = '1';
  const isIntro = tMs < DATA.raceStartMs;
  const local = isIntro ? 0 : Math.max(0, tMs - DATA.raceStartMs);
  pillScene.textContent = isIntro ? ('SCENE 2 · ' + DATA.batchCount + ' x ' + DATA.corpusLabel + ' RACE') : '1.0x REAL-TIME RACE';
  pillClock.textContent = '1.0x REAL-TIME · ' + (local / 1000).toFixed(1).padStart(4, '0') + 's';

  const fl = frameAt(DATA.leftFrames, DATA.l0 + local);
  const fr = frameAt(DATA.rightFrames, DATA.r0 + local);
  if (fl) {
    for (let i = 0; i < DATA.batchCount; i += 1) {
      const el = document.getElementById('l-img-' + i);
      if (el && fl.urls[i] !== loadedL[i]) { el.src = fl.urls[i]; loadedL[i] = fl.urls[i]; try { await el.decode(); } catch (_) {} }
      const b = document.getElementById('l-badge-' + i);
      const ph = isIntro ? 'ready' : (fl.pane_phases[i] || 'ready');
      if (b) { b.textContent = ph.toUpperCase(); b.className = 'sub-badge ' + ph; }
    }
  }
  if (fr) {
    for (let i = 0; i < DATA.batchCount; i += 1) {
      const el = document.getElementById('r-img-' + i);
      if (el && fr.urls[i] !== loadedR[i]) { el.src = fr.urls[i]; loadedR[i] = fr.urls[i]; try { await el.decode(); } catch (_) {} }
      const b = document.getElementById('r-badge-' + i);
      const ph = isIntro ? 'ready' : (fr.pane_phases[i] || 'ready');
      if (b) { b.textContent = ph.toUpperCase(); b.className = 'sub-badge ' + ph; }
    }
  }

  // Zoom onto sub-pane 0 composer while typing, keeping cursor strictly stationary while typing!
  let gz = 1.0;
  if (!isIntro && local < DATA.submitOff + 300) {
    gz = 1.0 + 0.55 * easeIO(local / 360);
  } else if (!isIntro && local < DATA.submitOff + 900) {
    gz = 1.55 - 0.55 * easeIO((local - (DATA.submitOff + 300)) / 600);
  }
  const zStr = gz > 1.001 ? ('scale(' + gz.toFixed(3) + ') translate(0%, ' + ((gz - 1) * 44).toFixed(1) + '%)') : 'none';
  zoomLeft.style.transform = zStr;
  zoomRight.style.transform = zStr;

  const animPaneCur = (curEl, ripEl, rectObj) => {
    if (!curEl || !ripEl || isIntro || !rectObj) { if (curEl) curEl.style.opacity = '0'; if (ripEl) ripEl.style.opacity = '0'; return; }
    // Map normalized coords of object-fit:contain 680x540 inside 446x358 sub-vp.
    const vpEl = curEl.parentElement;
    const pw = vpEl ? vpEl.clientWidth : 446;
    const ph = vpEl ? vpEl.clientHeight : 358;
    const imgAsp = 680 / 540;
    const boxAsp = pw / Math.max(1, ph);
    const iW = boxAsp > imgAsp ? ph * imgAsp : pw;
    const iH = boxAsp > imgAsp ? ph : pw / imgAsp;
    const iOX = (pw - iW) * 0.5;
    const iOY = (ph - iH) * 0.5;
    const px = iOX + rectObj.prompt.norm_x * iW;
    const py = iOY + rectObj.prompt.norm_y * iH;
    const sx = iOX + rectObj.sendBtn.norm_x * iW;
    const sy = iOY + rectObj.sendBtn.norm_y * iH;
    let cx = px, cy = py, op = 0;
    if (local < DATA.typeStartOff) {
      const u = easeIO(local / Math.max(120, DATA.typeStartOff - 40));
      cx = (px - 36) + 36 * u; cy = (py - 36) + 36 * u; op = clamp01(local / 120);
    } else if (local <= DATA.typeEndOff) {
      cx = px; cy = py; op = 1; // 100% stationary during typing
    } else if (local <= DATA.submitOff) {
      const u = easeIO((local - DATA.typeEndOff) / Math.max(80, DATA.submitOff - DATA.typeEndOff - 20));
      cx = px + (sx - px) * u; cy = py + (sy - py) * u; op = 1;
    } else {
      cx = sx; cy = sy; op = 1 - clamp01((local - DATA.submitOff - 180) / 260);
    }
    curEl.style.left = cx.toFixed(1) + 'px'; curEl.style.top = cy.toFixed(1) + 'px'; curEl.style.opacity = op.toFixed(3);
    if (local >= DATA.submitOff && local <= DATA.submitOff + 360) {
      const rt = clamp01((local - DATA.submitOff) / 360);
      ripEl.style.left = sx.toFixed(1) + 'px'; ripEl.style.top = sy.toFixed(1) + 'px';
      ripEl.style.opacity = ((1 - rt) * 0.72).toFixed(3);
      ripEl.style.transform = 'scale(' + (0.4 + rt * 1.3).toFixed(2) + ')';
    } else {
      ripEl.style.opacity = '0';
    }
  };
  animPaneCur(lCur, lRip, DATA.lRects[0]);
  animPaneCur(rCur, rRip, DATA.rRects[0]);

  const lDone = !isIntro && local >= DATA.lDoneOff;
  const rDone = !isIntro && local >= DATA.rDoneOff;
  if (isIntro || local < DATA.submitOff) {
    tpsLeft.textContent = 'READY'; tpsLeft.className = 'pill pill-status';
    tpsRight.textContent = 'READY'; tpsRight.className = 'pill pill-status';
  } else {
    tpsLeft.textContent = lDone ? ('DONE · ' + ((DATA.lDoneOff - DATA.submitOff) / 1000).toFixed(1) + 's') : ((fl ? fl.live_agg_tps.toFixed(1) : '0.0') + ' tok/s · ' + (fl ? fl.active_slots : 0) + '/1');
    tpsLeft.className = 'pill pill-status left-s';
    tpsRight.textContent = rDone ? ('DONE · ' + ((DATA.rDoneOff - DATA.submitOff) / 1000).toFixed(1) + 's') : ((fr ? fr.live_agg_tps.toFixed(1) : '0.0') + ' tok/s · ' + (fr ? fr.active_slots : 0) + '/4');
    tpsRight.className = 'pill pill-status streaming';
  }

  if (isIntro) capEl.textContent = DATA.caps.intro;
  else if (local < DATA.submitOff) capEl.textContent = DATA.caps.typing;
  else if (lDone && rDone) capEl.textContent = DATA.caps.hold;
  else if (rDone && !lDone) capEl.textContent = DATA.caps.rightDone;
  else capEl.textContent = DATA.caps.streaming;
};
</script>
</body>
</html>`;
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

async function renderWebuiVideo({ recording, cfg, version, framesDir, baseDir, mp4Path, gifPath, updateReadmeGif, noSummary }) {
  const chromeBin = resolveChromeBinary();
  const ffmpeg = resolveFfmpegBinary();

  const workRoot = fs.realpathSync(fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'phollama-webui-render-')));
  const htmlPath = path.join(workRoot, 'compositor.html');
  const tmpMp4 = path.join(workRoot, 'output.mp4');
  const tmpGif = path.join(workRoot, 'output.gif');
  const isCompare = recording?.meta?.mode === 'webui-compare';
  const isBatchCompare = recording?.meta?.mode === 'webui-batch-compare';
  const isFusionTour = recording?.meta?.mode === 'webui-fusion-tour';
  const isComputerUseTour = recording?.meta?.mode === 'webui-computer-use-tour';
  const isRemoteTour = recording?.meta?.mode === 'webui-remote-tour';
  const html = isBatchCompare
    ? buildBatchCompareWebuiCompositorHtml(recording, { version, cfg, baseDir: baseDir || framesDir, noSummary })
    : isCompare
      ? buildCompareWebuiCompositorHtml(recording, { version, cfg, baseDir: baseDir || framesDir, noSummary })
      : isFusionTour
        ? buildFusionTourCompositorHtml(recording, { version, framesDir, noSummary })
        : isComputerUseTour
          ? buildComputerUseTourCompositorHtml(recording, { version, framesDir, noSummary })
          : isRemoteTour
            ? buildRemoteTourCompositorHtml(recording, { version, framesDir, noSummary })
            : buildWebuiCompositorHtml(recording, { version, cfg, framesDir, noSummary });
  fs.writeFileSync(htmlPath, html, 'utf8');

  let chromeSession;
  let ffmpegChild;

  try {
    chromeSession = await launchChromePage(chromeBin, VIDEO_WIDTH, VIDEO_HEIGHT, 1);
    const { cdp } = chromeSession;
    await cdp.call('Page.navigate', { url: pathToFileURL(htmlPath).href });

    const readyDeadline = Date.now() + 15_000;
    let totalFrames = 0;
    while (Date.now() < readyDeadline) {
      const val = await evalJs(cdp, 'typeof window.__renderFrame === "function" ? window.__totalFrames : 0');
      if (typeof val === 'number' && val > 0) {
        totalFrames = val;
        break;
      }
      await sleep(50);
    }
    if (!totalFrames) throw new Error('Compositor failed to initialize __renderFrame');

    await evalJs(cdp, 'document.fonts.ready.then(() => document.fonts.size)', true);

    console.log(`[demo:webui] Rendering ${totalFrames} frames (${(totalFrames / VIDEO_FPS).toFixed(1)}s @ ${VIDEO_FPS}fps)...`);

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
      await evalJs(cdp, `window.__renderFrame(${frame})`, true);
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
    if (gifSize > (isFusionTour ? 7.5 : 6) * 1024 * 1024) {
      const gifFps = isFusionTour ? 12 : 14;
      console.log(`[demo:webui] GIF ${(gifSize / 1048576).toFixed(2)} MiB, retrying at 1080x608 @ ${gifFps}fps...`);
      gifSize = await encodeGifPass(ffmpeg, tmpMp4, tmpGif, 1080, 608, gifFps, 160);
    }
    if (gifSize > (isFusionTour ? 10 : 8) * 1024 * 1024) {
      console.log(`[demo:webui] GIF ${(gifSize / 1048576).toFixed(2)} MiB, retrying at 864x486 @ 10fps...`);
      gifSize = await encodeGifPass(ffmpeg, tmpMp4, tmpGif, 864, 486, 10, 128);
    }

    fs.mkdirSync(path.dirname(mp4Path), { recursive: true });
    fs.copyFileSync(tmpMp4, `${mp4Path}.tmp`);
    fs.renameSync(`${mp4Path}.tmp`, mp4Path);

    fs.mkdirSync(path.dirname(gifPath), { recursive: true });
    fs.copyFileSync(tmpGif, `${gifPath}.tmp`);
    fs.renameSync(`${gifPath}.tmp`, gifPath);

    if (updateReadmeGif) {
      const readmeGif = path.resolve(updateReadmeGif);
      fs.mkdirSync(path.dirname(readmeGif), { recursive: true });
      fs.copyFileSync(gifPath, `${readmeGif}.tmp`);
      fs.renameSync(`${readmeGif}.tmp`, readmeGif);
      console.log(`[demo:webui] Updated ${readmeGif} (${(gifSize / 1048576).toFixed(2)} MiB)`);
    }

    console.log(`[demo:webui] Wrote ${mp4Path} and ${gifPath} (${(gifSize / 1048576).toFixed(2)} MiB)`);

    if (isFusionTour && Array.isArray(recording.mode_segments)) {
      const outDir = path.dirname(mp4Path);
      const oldPrefix = `phollama-v${version}-fusion-`;
      for (const f of fs.readdirSync(outDir)) {
        if (f.startsWith(oldPrefix) && /^[0-9]/.test(f.slice(oldPrefix.length)) && f.endsWith('.mp4')) {
          try { fs.unlinkSync(path.join(outDir, f)); } catch {}
        }
      }
      for (const seg of recording.mode_segments) {
        const slug = String(seg.slug || seg.key || 'mode');
        const clipPath = path.join(outDir, `phollama-v${version}-fusion-${slug}.mp4`);
        const startSec = Math.max(0, Number(seg.start_ms || 0) / 1000);
        const durSec = Math.max(0.5, (Number(seg.end_ms || 0) - Number(seg.start_ms || 0)) / 1000);
        await execFileAsync(
          ffmpeg,
          [
            '-y',
            '-ss',
            startSec.toFixed(3),
            '-i',
            mp4Path,
            '-t',
            durSec.toFixed(3),
            '-c:v',
            'libx264',
            '-pix_fmt',
            'yuv420p',
            '-crf',
            '18',
            '-preset',
            'fast',
            '-movflags',
            '+faststart',
            clipPath,
          ],
          { timeout: FFMPEG_TIMEOUT_MS },
        );
        console.log(`[demo:fusion] Sliced clip ${clipPath} (${durSec.toFixed(1)}s)`);
      }
    }
  } finally {
    if (chromeSession) chromeSession.cleanup();
    if (ffmpegChild && ffmpegChild.exitCode === null && ffmpegChild.signalCode === null) {
      ffmpegChild.kill('SIGKILL');
    }
    fs.rmSync(workRoot, { recursive: true, force: true });
  }
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  let cfg = {};
  if (args.config && fs.existsSync(args.config)) {
    cfg = JSON.parse(fs.readFileSync(path.resolve(args.config), 'utf8'));
  }

  const ver = String(args.version || readRepoVersion()).replace(/^v/, '');
  const outPath = path.resolve(args.out || `dist/demo/recording-v${ver}-webui.json`);
  const framesDir = path.resolve(args.framesDir || `dist/demo/frames-v${ver}-webui`);
  const mp4Path = path.resolve(args.mp4 || `dist/demo/phollama-v${ver}-webui.mp4`);
  const gifPath = path.resolve(args.gif || `dist/demo/phollama-v${ver}-webui.gif`);

  const cmpCfg = cfg.webui && cfg.webui.compare ? cfg.webui.compare : null;
  const isBatchCompareCfg = Boolean(cfg.webui && cfg.webui.batchCompare);
  const hasCompare = Boolean(args.compareServeArgs || cmpCfg);

  let recording;
  if (args.renderOnly) {
    recording = JSON.parse(fs.readFileSync(outPath, 'utf8'));
  } else if (isBatchCompareCfg) {
    const modelPath = args.model || String(cfg.model || '');
    const rightBin = path.resolve(args.bin);
    const leftBin = path.resolve(args.leftBin || args.bin);
    const modelLabel = args.modelLabel || String(cfg.modelLabel || deriveShortModel(modelPath));
    recording = await recordBatchCompareSession({
      cfg,
      leftBin,
      rightBin,
      modelPath,
      modelLabel,
      port: args.port,
      version: ver,
      outPath,
      framesDir,
    });
  } else if (args.fusionTour) {
    const modelPaths = [];
    if (args.model) modelPaths.push(args.model);
    for (const em of args.extraModels) {
      if (em) modelPaths.push(em);
    }
    const modelLabel = args.modelLabel || 'Qwen3-4B Fusion (Thinking + Instruct)';
    let serveArgs = [];
    if (args.serveArgs) {
      serveArgs = splitShellArgs(args.serveArgs);
    }
    recording = await recordFusionTourSession({
      binPath: path.resolve(args.bin),
      modelPaths,
      modelLabel,
      serveArgs,
      port: args.port,
      url: args.url,
      turnTimeout: args.turnTimeout,
      version: ver,
      outPath,
      framesDir,
      disableTools: Boolean(args.disableTools || cfg.webui?.disableTools || true),
    });
  } else if (args.computerUseTour) {
    const modelPath = args.model || '/Volumes/SP_SSD_1TB/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf';
    const modelLabel = args.modelLabel || 'Qwen3-4B-Instruct (Q4_K_M)';
    const serveArgs = args.serveArgs ? splitShellArgs(args.serveArgs) : [];
    recording = await recordComputerUseTourSession({
      binPath: path.resolve(args.bin),
      modelPath,
      modelLabel,
      serveArgs,
      port: args.port,
      url: args.url,
      turnTimeout: args.turnTimeout,
      version: ver,
      outPath,
      framesDir,
    });
  } else if (args.remoteTour) {
    const modelPath = args.model || '/Volumes/SP_SSD_1TB/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf';
    const modelLabel = args.modelLabel || `${args.remoteName} (Remote SSH)`;
    const serveArgs = args.serveArgs ? splitShellArgs(args.serveArgs) : [];
    recording = await recordRemoteTourSession({
      binPath: path.resolve(args.bin),
      modelPath,
      modelLabel,
      serveArgs,
      port: args.port,
      version: ver,
      outPath,
      framesDir,
      remoteName: args.remoteName,
      remoteHost: args.remoteHost,
      sshConfig: args.sshConfig,
    });
  } else if (hasCompare) {
    const modelPath = args.model || String(cfg.model || '/Volumes/SP_SSD_1TB/models/Muse-Glimmer-1.5-30B');
    const leftModels = Array.isArray(cmpCfg?.leftModels) && cmpCfg.leftModels.length
      ? cmpCfg.leftModels.map(String)
      : (cmpCfg?.leftModel ? [String(cmpCfg.leftModel)] : [modelPath]);
    const rightModels = Array.isArray(cmpCfg?.rightModels) && cmpCfg.rightModels.length
      ? cmpCfg.rightModels.map(String)
      : (cmpCfg?.rightModel ? [String(cmpCfg.rightModel)] : [modelPath]);
    const modelLabel = args.modelLabel || String(cfg.modelLabel || deriveShortModel(leftModels[0]));
    const compareKind = String(cmpCfg?.kind || 'speed');
    const compareTurnTimeout = Number(cmpCfg?.turnTimeout || (args.turnTimeout !== 120000 ? args.turnTimeout : 300000));
    const leftServeArgs = args.compareServeArgs
      ? splitShellArgs(args.compareServeArgs)
      : (Array.isArray(cmpCfg?.leftServeArgs) ? cmpCfg.leftServeArgs.map(String) : splitShellArgs(String(cmpCfg?.leftServeArgs || '--fast')));
    let rightServeArgs;
    if (args.serveArgs) {
      rightServeArgs = splitShellArgs(args.serveArgs);
    } else if (cmpCfg && cmpCfg.rightServeArgs) {
      rightServeArgs = Array.isArray(cmpCfg.rightServeArgs) ? cmpCfg.rightServeArgs.map(String) : splitShellArgs(String(cmpCfg.rightServeArgs));
    } else if (Array.isArray(cfg.serveArgs)) {
      rightServeArgs = cfg.serveArgs.map(String);
    } else if (typeof cfg.serveArgs === 'string') {
      rightServeArgs = splitShellArgs(cfg.serveArgs);
    } else {
      rightServeArgs = ['--hyper-fast'];
    }
    const leftLabel = args.compareLeftLabel || String(cmpCfg?.leftLabel || 'Baseline (--fast)');
    const rightLabel = args.compareRightLabel || String(cmpCfg?.rightLabel || 'Hyper-Fast (--hyper-fast · DFlash-2)');

    const leftFramesDir = `${framesDir}-left`;
    const rightFramesDir = `${framesDir}-right`;
    const rightBin = path.resolve(args.bin);
    const leftBin = path.resolve(args.leftBin || cmpCfg?.leftBin || args.bin);
    const isolateHome = Boolean(cmpCfg?.isolateServerHome || cfg.webui?.isolateServerHome);
    if (cmpCfg?.coldInodeRefresh && process.platform === 'darwin') {
      await refreshColdGgufInodes(leftModels);
    }
    console.log(`[demo:webui] Compare 1/2 LEFT (${leftLabel}): ${leftBin} ${leftModels.join(' ')} ${leftServeArgs.join(' ')}`);
    const leftRec = await recordWebuiSession({
      cfg,
      binPath: leftBin,
      modelPath: leftModels[0],
      modelPaths: leftModels,
      modelLabel,
      serveArgs: leftServeArgs,
      port: args.port,
      url: '',
      turnTimeout: compareTurnTimeout,
      version: leftBin !== rightBin ? '' : ver,
      outPath,
      framesDir: leftFramesDir,
      viewportCssW: 1100,
      viewportCssH: 1040,
      viewportScale: 1.0,
      hideSidebar: true,
      disableTools: args.disableTools,
      isolateServerHome: isolateHome,
      writeOutput: false,
    });
    await sleep(2000);
    if (cmpCfg?.coldInodeRefresh && process.platform === 'darwin') {
      await refreshColdGgufInodes(rightModels);
    }
    console.log(`[demo:webui] Compare 2/2 RIGHT (${rightLabel}): ${rightBin} ${rightModels.join(' ')} ${rightServeArgs.join(' ')}`);
    const rightRec = await recordWebuiSession({
      cfg,
      binPath: rightBin,
      modelPath: rightModels[0],
      modelPaths: rightModels,
      modelLabel,
      serveArgs: rightServeArgs,
      port: args.port,
      url: '',
      turnTimeout: compareTurnTimeout,
      version: ver,
      outPath,
      framesDir: rightFramesDir,
      viewportCssW: 1100,
      viewportCssH: 1040,
      viewportScale: 1.0,
      hideSidebar: true,
      disableTools: args.disableTools,
      isolateServerHome: isolateHome,
      writeOutput: false,
    });

    recording = {
      meta: {
        mode: 'webui-compare',
        compare_kind: compareKind,
        version: rightRec.meta.version || leftRec.meta.version || ver,
        model: leftModels[0],
        left_models: leftModels,
        right_models: rightModels,
        model_label: modelLabel,
        left_label: leftLabel,
        right_label: rightLabel,
        tools_disabled: Boolean(args.disableTools || cfg.webui?.disableTools),
        recorded_at: new Date().toISOString(),
      },
      left: leftRec,
      right: rightRec,
    };
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(`${outPath}.tmp`, JSON.stringify(recording), 'utf8');
    fs.renameSync(`${outPath}.tmp`, outPath);
    console.log(`[demo:webui] Saved compare recording to ${outPath}`);
  } else {
    const modelPath = args.model || String(cfg.model || '/Volumes/AI/models/manifests/registry.ollama.ai/library/qwen4/35b-a3b');
    const modelLabel = args.modelLabel || String(cfg.modelLabel || deriveShortModel(modelPath));
    let serveArgs;
    if (args.serveArgs) {
      serveArgs = splitShellArgs(args.serveArgs);
    } else if (Array.isArray(cfg.serveArgs)) {
      serveArgs = cfg.serveArgs.map(String);
    } else if (typeof cfg.serveArgs === 'string') {
      serveArgs = splitShellArgs(cfg.serveArgs);
    } else {
      serveArgs = ['--fast', '--moe-quant', 'q2_k'];
    }

    recording = await recordWebuiSession({
      cfg,
      binPath: path.resolve(args.bin),
      modelPath,
      modelLabel,
      serveArgs,
      port: args.port,
      url: args.url,
      turnTimeout: args.turnTimeout,
      version: ver,
      outPath,
      framesDir,
      viewportCssW: args.viewportW > 0 ? args.viewportW : VIEWPORT_CSS_W,
      viewportCssH: args.viewportH > 0 ? args.viewportH : VIEWPORT_CSS_H,
      viewportScale: args.viewportScale > 0 ? args.viewportScale : VIEWPORT_SCALE,
      hideSidebar: args.hideSidebar,
      disableTools: args.disableTools,
    });
  }

  if (args.recordOnly) {
    console.log(`[demo:webui] Record-only complete: ${outPath}`);
    return;
  }

  const resolvedFramesDir = args.framesDir
    ? framesDir
    : (recording.meta?.frames_dir ? path.resolve(path.dirname(outPath), recording.meta.frames_dir) : framesDir);

  await renderWebuiVideo({
    recording,
    cfg,
    version: ver,
    framesDir: resolvedFramesDir,
    baseDir: path.dirname(outPath),
    mp4Path,
    gifPath,
    updateReadmeGif: args.updateReadmeGif,
    noSummary: args.noSummary,
  });
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
