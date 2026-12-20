#!/usr/bin/env node
/**
 * Record a 1.0x real-time Phollama Embedded Web UI session and render 1080p MP4 + README GIF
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
    model: '',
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
    compareServeArgs: '',
    compareLeftLabel: '',
    compareRightLabel: '',
    disableTools: false,
    renderOnly: false,
    noSummary: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--config' && i + 1 < argv.length) {
      args.config = argv[++i];
    } else if (a === '--bin' && i + 1 < argv.length) {
      args.bin = argv[++i];
    } else if (a === '--model' && i + 1 < argv.length) {
      args.model = argv[++i];
    } else if (a === '--model-label' && i + 1 < argv.length) {
      args.modelLabel = argv[++i];
    } else if (a === '--serve-args' && i + 1 < argv.length) {
      args.serveArgs = argv[++i];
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

async function recordWebuiSession({
  cfg,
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
  viewportCssW = VIEWPORT_CSS_W,
  viewportCssH = VIEWPORT_CSS_H,
  viewportScale = VIEWPORT_SCALE,
  hideSidebar = false,
  disableTools = false,
  writeOutput = true,
}) {
  const chromeBin = resolveChromeBinary();
  const externalUrl = url ? String(url).replace(/\/+$/, '') : '';
  if (!externalUrl && !fs.existsSync(binPath)) {
    throw new Error(`Phollama binary not found: ${binPath}`);
  }

  const webuiCfg = cfg.webui || {};
  const shouldDisableTools = Boolean(disableTools || webuiCfg.disableTools);
  const thinkBudget = String(webuiCfg.thinkBudget ?? '256');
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
  if (externalUrl) {
    console.log(`[demo:webui] Connecting to existing server at ${baseUrl}...`);
  } else {
    console.log(`[demo:webui] Starting server on port ${port}...`);
    serverProc = spawn(binPath, ['serve', modelPath, ...serveCmd], {
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    serverProc.stdout.setEncoding('utf8').on('data', pushLog);
    serverProc.stderr.setEncoding('utf8').on('data', pushLog);
  }

  let chromeSession;
  let captureActive = false;
  let telemetryActive = false;

  try {
    // Wait for server health + /v1/models
    const serverDeadline = Date.now() + 180_000;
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

    const telemetryState = {
      live_tps: 0,
      last_decode_tps: 0,
      phase: 'idle',
      version: version || readRepoVersion(),
      total_requests: 0,
      active_slots: 0,
      total_drafted_tokens: 0,
      total_accepted_draft_tokens: 0,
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
          const slots = eng.slots || [];
          const slot0 = slots[0] || {};
          const phase = String(slot0.phase || 'idle');
          const curTps = Number(slot0.current_tok_per_sec || 0);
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
          telemetryState.total_drafted_tokens = Number(eng.total_drafted_tokens || 0);
          telemetryState.total_accepted_draft_tokens = Number(eng.total_accepted_draft_tokens || 0);
          if (physGib > 0) telemetryState.process_mem_gib = Number(physGib.toFixed(2));
          if (rssGib > 0) telemetryState.rss_gib = Number(rssGib.toFixed(2));
          telemetryState.swap_delta = Number(sysM.vm_swapouts_delta || 0);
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
        const phase = telemetryState.phase;
        try {
          const shot = await cdp.call('Page.captureScreenshot', { format: 'jpeg', quality: 95 });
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

    // 1. Hold initial ready Web UI
    await sleep(800);

    // 2. Set Thinking Budget (Quick = 256)
    const turns = [];
    const events = {};
    events.think_budget_ms = Math.round(performance.now() - t0);
    await evalJs(
      cdp,
      `(() => {
        const sel = document.getElementById('thinkBudget');
        sel.value = ${JSON.stringify(thinkBudget)};
        sel.dispatchEvent(new Event('change', { bubbles: true }));
      })()`,
    );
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
      const typeStartMs = Math.round(performance.now() - t0);

      await evalJs(cdp, `document.getElementById('prompt').focus()`);
      for (const ch of promptText) {
        await evalJs(
          cdp,
          `(() => {
            const el = document.getElementById('prompt');
            el.value += ${JSON.stringify(ch)};
            el.dispatchEvent(new Event('input', { bubbles: true }));
          })()`,
        );
        await sleep(22);
      }

      const prevReqs = telemetryState.total_requests;
      const prevDrafted = telemetryState.total_drafted_tokens;
      const prevAccepted = telemetryState.total_accepted_draft_tokens;
      const submitMs = Math.round(performance.now() - t0);

      await evalJs(cdp, `document.getElementById('sendBtn').click()`);

      const turnDeadline = Date.now() + (turnTimeout || 120_000);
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
            const last = msgs[msgs.length - 1];
            const body = last ? last.querySelector('.msg-body') : null;
            const textLen = body ? body.innerText.trim().length : 0;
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
              textLen,
              aiPt,
            };
          })()`,
        );
        if (decodeStartMs === null && (telemetryState.phase === 'decode' || pollRes.textLen > 0)) {
          decodeStartMs = Math.round(performance.now() - t0);
        }
        if (!aiStartPt && pollRes.aiPt) {
          aiStartPt = pollRes.aiPt;
        }
        if (pollRes.uiDone && telemetryState.total_requests >= prevReqs + 1 && telemetryState.active_slots === 0) {
          turnCompleted = true;
          break;
        }
        await sleep(80);
      }
      if (!turnCompleted) {
        throw new Error(`Timed out waiting for Web UI turn ${turnIdx + 1} completion.`);
      }

      const doneMs = Math.round(performance.now() - t0);
      // Let HUD pollTelemetry() refresh after completion
      await sleep(500);

      const turnInspect = await evalJs(
        cdp,
        `(() => {
          const msgs = document.querySelectorAll('#messages .msg.assistant');
          const last = msgs[msgs.length - 1];
          if (!last) return { error: 'No assistant message found' };
          const metaEl = last.querySelector('.msg-actions span');
          const bodyEl = last.querySelector('.msg-body');
          const r = last.getBoundingClientRect();
          const aiEndPt = r.width > 0 && r.height > 0
            ? {
                x: Math.round(60 + (r.left + r.width * 0.5) * 1.25),
                y: Math.round(80 + (r.top + Math.max(r.height * 0.5, r.height - 160)) * 1.25),
              }
            : null;
          return {
            ui_meta: metaEl ? metaEl.textContent.trim() : '',
            response_text: bodyEl ? bodyEl.innerText.trim() : '',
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
      const decodeTps = telemetryState.last_decode_tps;

      console.log(
        `[demo:webui] Turn ${turnIdx + 1} done: decode ${decodeTps.toFixed(2)} tok/s (spec ${specPct.toFixed(1)}%, swap_delta=${telemetryState.swap_delta})`,
      );

      turns.push({
        turn: turnIdx + 1,
        prompt: promptText,
        type_start_ms: typeStartMs,
        submit_ms: submitMs,
        decode_start_ms: decodeStartMs ?? submitMs + 600,
        done_ms: doneMs,
        ai_start_pt: aiStartPt,
        ai_end_pt: turnInspect.ai_end_pt,
        decode_tps: decodeTps,
        spec_pct: specPct,
        drafted_tokens: draftedDelta,
        accepted_tokens: acceptedDelta,
        ui_meta: turnInspect.ui_meta,
        response_text: turnInspect.response_text,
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
    const totalDrafted = telemetryState.total_drafted_tokens;
    const totalAccepted = telemetryState.total_accepted_draft_tokens;
    const overallSpecPct = totalDrafted > 0 ? Number(((totalAccepted / totalDrafted) * 100).toFixed(1)) : 0;

    const payload = {
      meta: {
        mode: 'webui',
        version: telemetryState.version,
        model: modelPath,
        model_label: modelLabel,
        short_model: deriveShortModel(modelPath),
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
        overall_spec_pct: overallSpecPct,
        process_mem_gib: telemetryState.process_mem_gib,
        rss_gib: telemetryState.rss_gib,
        swap_delta: telemetryState.swap_delta,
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
    sumCfg.title || 'Phollama v{version} · Zero-Dependency Embedded Web UI',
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
    { label: 'v{version} (Embedded Web UI · {flags})', speed: '{recorded_tps}', detail: '{recorded_mem}', highlight: true },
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
        <div class="titlebar-center">Phollama v${escapeHtml(ver)} · Embedded Web UI · ${escapeHtml(modelLabel)}</div>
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

function buildCompareWebuiCompositorHtml(recording, { version, cfg, baseDir, noSummary }) {
  const meta = recording.meta || {};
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
    sumCfg.title || 'Phollama v{version} · {modelLabel}: --fast vs --hyper-fast',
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
        <div class="tb-brand">Phollama v${escapeHtml(ver)}</div>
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
  const html = isCompare
    ? buildCompareWebuiCompositorHtml(recording, { version, cfg, baseDir: baseDir || framesDir, noSummary })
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
    if (gifSize > 6 * 1024 * 1024) {
      console.log(`[demo:webui] GIF ${(gifSize / 1048576).toFixed(2)} MiB > 6 MiB, retrying at 1080x608 @ 14fps...`);
      gifSize = await encodeGifPass(ffmpeg, tmpMp4, tmpGif, 1080, 608, 14, 160);
    }
    if (gifSize > 8 * 1024 * 1024) {
      console.log(`[demo:webui] GIF ${(gifSize / 1048576).toFixed(2)} MiB > 8 MiB, retrying at 960x540 @ 12fps...`);
      gifSize = await encodeGifPass(ffmpeg, tmpMp4, tmpGif, 960, 540, 12, 128);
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
  const hasCompare = Boolean(args.compareServeArgs || (cmpCfg && cmpCfg.leftServeArgs));

  let recording;
  if (args.renderOnly) {
    recording = JSON.parse(fs.readFileSync(outPath, 'utf8'));
  } else if (hasCompare) {
    const modelPath = args.model || String(cfg.model || '/Volumes/SP_SSD_1TB/models/Muse-Glimmer-1.5-30B');
    const modelLabel = args.modelLabel || String(cfg.modelLabel || deriveShortModel(modelPath));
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
    console.log(`[demo:webui] Compare 1/2 LEFT (${leftLabel}): ${leftServeArgs.join(' ')}`);
    const leftRec = await recordWebuiSession({
      cfg,
      binPath: path.resolve(args.bin),
      modelPath,
      modelLabel,
      serveArgs: leftServeArgs,
      port: args.port,
      url: '',
      turnTimeout: args.turnTimeout,
      version: ver,
      outPath,
      framesDir: leftFramesDir,
      viewportCssW: 1100,
      viewportCssH: 1040,
      viewportScale: 1.0,
      hideSidebar: true,
      disableTools: args.disableTools,
      writeOutput: false,
    });
    await sleep(2000);
    console.log(`[demo:webui] Compare 2/2 RIGHT (${rightLabel}): ${rightServeArgs.join(' ')}`);
    const rightRec = await recordWebuiSession({
      cfg,
      binPath: path.resolve(args.bin),
      modelPath,
      modelLabel,
      serveArgs: rightServeArgs,
      port: args.port,
      url: '',
      turnTimeout: args.turnTimeout,
      version: ver,
      outPath,
      framesDir: rightFramesDir,
      viewportCssW: 1100,
      viewportCssH: 1040,
      viewportScale: 1.0,
      hideSidebar: true,
      disableTools: args.disableTools,
      writeOutput: false,
    });

    recording = {
      meta: {
        mode: 'webui-compare',
        version: rightRec.meta.version || leftRec.meta.version || ver,
        model: modelPath,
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
      disableTools: args.disableTools,
    });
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
