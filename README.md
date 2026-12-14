# Phollama

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md) · [Coding Agents](docs/CODING_AGENTS.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md)

**Phollama** (`./build/Phollama`) is a standalone, single-binary C++20 local LLM runtime built for maximum throughput and minimal cold-start latency on Apple Silicon unified memory (plus Linux & Windows cross-platform support), combining:

1. **Statically Linked `llama.cpp` Engine** for `.gguf`, **HuggingFace SafeTensors directories**, and **Ollama manifests** (`nvfp4` / `mxfp8` / GGUF) with **Weight-Stationary (Layer-Major) Single-Pass Prefill**, **Persistent Disk Radix KV Cache**, **macOS Direct-I/O Expert Streaming + Zero-Copy Metal Staging**, **Native Embedded Metal MLX Kernels (`MLX_NVFP4` / `MLX_MXFP8`)**, **Quantized KV Cache + FlashAttention**, **Adaptive Speculative Decoding**, and **Apple Silicon P-Core Auto-Scheduling**.
2. **Native PHOTON Engine** ([arXiv:2512.20687v2](https://arxiv.org/html/2512.20687v2)) for hierarchical `.phuf` / `.photon` models (`RecGen` & `HierGen`, accelerated via Apple `Accelerate` AMX/BLAS + ARM NEON).
3. **Zero-Dependency Embedded Web UI (`GET /`, `/ui`)**: 100% offline dark/light SPA with SSE streaming chat, collapsible `<think>` reasoning accordion, Markdown + copy + split-pane sandboxed `<iframe>` Live Code Preview, live `/v1/telemetry` HUD + SVG sparkline, and an 8-tool Coding Agent Connect modal.
4. **Hardware Profiler, Curated Catalog & 8-Tool Connector**: `Phollama doctor [--json]` inspects CPU/RAM/Metal/CUDA/Vulkan/disk and ranks curated models (`Optimal` / `Tight` / `TooLarge`) with short-alias `Phollama pull` resolution; `Phollama connect` auto-detects and outputs ready-to-paste configs for Claude Code, Codex CLI, OpenCode, Cursor, Cline, Aider, OpenClaw, and Ollama clients.
5. **Enterprise Security & Observability**: Loopback-only default (`127.0.0.1`), `--access lan` with auto-generated cryptographic API key (`phk_...`), constant-time Bearer/`x-api-key` auth, DNS-rebinding `Host` header protection (`403 Forbidden`), strict opt-in CORS (`--cors-origin`), `GET /ready`, and Prometheus OpenMetrics exposition at `GET /metrics`.

Everything—including Metal shaders, `llama.cpp`, `Accelerate` kernels, and the Embedded Web UI—is statically compiled into a single native binary with zero Python, Electron, or runtime dependencies.

![Phollama v0.7.0 Embedded Web UI runs Qwen4-35B-A3B at 45.4–59.7 tok/s in real-time (1.0x) on an Apple M1 Pro (32GB) straight from an external USB SSD, with zero disk duplication.](assets/phollama-demo.gif)

*Phollama v0.7.0 Embedded Web UI running Qwen4-35B-A3B (`--fast --moe-quant q2_k`) at 1.0x real-time (`45.4–59.7 tok/s`, avg `52.52 tok/s`, `78.1%` spec accept, `14.44 GiB` RAM, `0` swap) on an Apple M1 Pro (32GB) straight from an external USB SSD, with zero disk duplication.*

> **Latest (`v0.7.0`)**: Zero-dependency Embedded Web UI (`GET /`, `/ui`) with persistent chat threads, 2-model side-by-side **Arena**, in-browser **Models** catalog & 1-click pull (`GET /v1/catalog`), live telemetry HUD, sandboxed Live Code Preview, `Thinking Budget` + automatic Answer Room, and 8-tool **Connect Agents** modal; plus `Phollama doctor`, `Phollama connect`, `--access lan` security (auto API key, DNS-rebinding defense, opt-in CORS), and Prometheus `GET /metrics` (`v0.6.3` engine achieves **`49.18 tok/s`** avg on genuinely cold unseen multilingual `qwen4:35b-a3b`).

## Installation

### Prebuilt Binary (Apple Silicon macOS)

```sh
curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh
```

Optional overrides: `PHOLLAMA_VERSION=v0.3.0` to pin a release, or `PHOLLAMA_INSTALL_DIR=/usr/local/bin` to choose the install directory.

### Prebuilt Binary (Windows x86_64 PowerShell)

```powershell
irm https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.ps1 | iex
```

### Docker

```sh
docker compose up --build -d
# or build directly from Dockerfile:
docker build -t phollama:latest .
docker run --rm -p 127.0.0.1:11435:11435 -v "$PWD/models:/models" phollama:latest
```

### Updating

```sh
Phollama update
```

Check for a new release without installing via `Phollama update --check` (or `sudo Phollama update` if installed in `/usr/local/bin`). Safe to run while `Phollama serve` is active (uses atomic binary replacement); restart `serve` when ready to apply the new version to the running server.

### Build From Source

Full build (PHOTON + statically linked `llama.cpp` with embedded Metal GPU + `libcurl` pull support):

```sh
git clone --recursive https://github.com/yuuichieguchi/Phollama.git
cd Phollama
make -j
make test
```

Zero-dependency PHOTON-only build (no `llama.cpp` required):

```sh
make photon-only
make test-photon-only
# or via CMake:
cmake -B build_photon_only -DPHOLLAMA_ENABLE_LLAMACPP=OFF && cmake --build build_photon_only -j
```

## Quick Start

### 0. Zero-Config Server, Web UI & Agent Connect (`doctor` / `serve` / `connect`)

Inspect your hardware and get RAM-aware model recommendations:

```sh
Phollama doctor
```

Start the server immediately (auto-creates `~/.phollama/models`, auto-discovers existing `~/.ollama/models` if present, and serves the Embedded Web UI at `http://127.0.0.1:11435/` plus Prometheus `/metrics`):

```sh
Phollama serve --port 11435
```

Print ready-to-paste configs for Claude Code, Codex CLI, OpenCode, Cursor, Cline, Aider, OpenClaw, and Ollama clients:

```sh
Phollama connect
```

### 1. Start Interactive Chat Directly (`Phollama run`)

Pass any `.gguf`, HuggingFace SafeTensors directory, or Ollama manifest path (omit `-p` for interactive chat). When a model is large relative to system RAM (e.g., 35B MoE on a 32 GiB Mac), Phollama automatically applies `--moe-quant auto`, `--lazy-mode on`, `q8_0` KV cache, `--parallel 1`, and a RAM-safe context size—no manual flags needed:

```sh
# Any GGUF, SafeTensors directory, or 35B MoE manifest (auto-tuned on 32 GiB Macs)
Phollama run ./models/model.gguf
Phollama run manifests/registry.ollama.ai/library/qwen4/35b-a3b

# Optional: --fast enables --dense-quant q4_0 + --moe-quant auto for maximum decode speed
Phollama run manifests/registry.ollama.ai/library/qwen4/35b-a3b --fast

# Optional override for lossless 17.28 GiB NVFP4 + CPU/GPU MoE cache (for 32k+ contexts)
Phollama run manifests/registry.ollama.ai/library/qwen4/35b-a3b \
  --cpu-moe --moe-cache-mib 4096 --ctx-size 32768 --batch-size 2048
```

### 2. Run the Server + Live TUI & Attach Chat Without Reloading (`Phollama serve` + `Phollama chat`)

```sh
# Terminal 1: Start GPU-resident 35B MoE server + live monitoring TUI (auto-tuned, zero disk duplication)
Phollama serve manifests/registry.ollama.ai/library/qwen4/35b-a3b --tui

# Terminal 2: Attach interactive chat to the running server with zero model reload latency
Phollama chat
```

- **Controls & Output**: Streams live `<think>` reasoning + per-turn Radix/Disk KV hit, decode `tok/s`, and MTP metrics; supports UTF-8 editing, `Shift+Enter` / `"""` multiline input, `Ctrl-C` to cancel generation without exiting, and `Ctrl-D` or `/exit` to quit.
- **Slash Commands & Flags**: `/clear` (reset history + Radix KV cache), `/system [text|off]`, `/think [on|off|hide]`, `/temp <f>`, `/max-tokens <n>`, `/models`, `/model <id>` (server mode), `/stats [on|off]`, `/exit`; flags `--no-think`, `--hide-think`, `--no-stats`, `--socket <uds.sock>`, `--interactive`.

## Embedded Web UI, Model Catalog & Agent Connect (`v0.7.0`)

### Embedded Web UI (`GET /`, `/ui`)

Starting `Phollama serve` serves a zero-dependency, offline dark/light Single-Page App compiled straight into the binary (disable with `--no-ui`):

- **Chat & Live Code Preview**: SSE streaming responses, persistent `localStorage` multi-thread sidebar (`+ New Chat`, search, delete), per-message `Copy` / `Edit` / `Regenerate`, drag-and-drop & `+` file attachments (up to `512 KB`), collapsible `<think>` reasoning accordion, Japanese IME-safe `Enter` submission, and Markdown code blocks with `Copy` plus a **Preview** button for `html`, `svg`, `js`, and `javascript` blocks rendered inside a split-pane sandboxed `<iframe>`.
- **2-Model Side-by-Side Arena**: Click **Arena** in the header to select **Model A** vs. **Model B** and stream the same prompt to both models simultaneously in a 2-column view.
- **In-Browser Model Manager (`GET /v1/catalog`, `POST /v1/models/pull`)**: Click **Models** to inspect detected local hardware, check RAM-fit rankings (`Optimal` / `Tight` / `TooLarge`) across the curated catalog, and run 1-click streaming downloads (by short alias or HuggingFace repo) with a live progress bar.
- **Live Telemetry HUD & Controls**: Real-time `Online`/`Offline` connection badge with auto-reconnect, live Decode `tok/s` + SVG sparkline, `Spec Accept %`, `Process Mem`, `Active Slots`, `KV Hits` badge, `Clear KV`, `Stop` (`POST /v1/cancel`), `Thinking Budget` (`Auto (Within Max Tok)`, `Off`, `256`, `1024`, `4096` with automatic `answer_room: true` so reasoning never exhausts `max_tokens` without a reply), `Temp`, `Max Tok`, `System Prompt` presets, and an **Endpoints** reference card (`/v1/chat/completions`, `/v1/messages`, `/api/chat`, `/v1/catalog`, `/metrics`).
- **Connect Agents Modal**: Click **Connect Agents** for ready-to-copy CLI commands and IDE Base URLs for all 8 supported coding tools.

### Hardware Profiler & 8-Tool Connector CLI (`doctor` / `connect`)

```sh
# Inspect CPU/RAM/GPU/disk and rank curated models (Optimal / Tight / TooLarge)
Phollama doctor [--json] [--models-dir <dir>]

# Auto-detect installed tools in PATH and print copy-ready configs (or filter to one tool)
Phollama connect [tool] [--url http://127.0.0.1:11435] [--model <name>] [--api-key <key>] [--json]
```

Supported `[tool]` targets: `claude-code` (Claude Code), `codex` (OpenAI Codex CLI), `opencode` (OpenCode), `cursor` (Cursor IDE), `cline` (Cline / Roo Code), `aider` (Aider), `openclaw` (OpenClaw), and `ollama` (Ollama-compatible clients). See [Coding Agents Guide](docs/CODING_AGENTS.md) for setup details.

### LAN Security & Observability

- **Loopback-Only Default & `--access lan`**: Binds to `127.0.0.1` by default; passing `--access lan` auto-generates a cryptographic `phk_...` API key validated via constant-time `Authorization: Bearer` or `x-api-key` comparison.
- **Browser & Network Hardening**: Rejects unexpected `Host` headers (`403 Forbidden`) to prevent DNS-rebinding attacks and enforces strict opt-in CORS (`--cors-origin <origin>`).
- **Readiness & Prometheus Metrics**: Exposes `GET /ready` for health/readiness probes and `GET /metrics` in Prometheus OpenMetrics format.

## Universal 10x-Class Decode Acceleration Engine (`v0.6.0`)

`v0.6.0` eliminates the single-token memory-bandwidth and CPU↔GPU synchronization walls across **SafeTensors (`MLX_NVFP4` / `MLX_MXFP8`), GGUF Dense & MoE, Hybrid Recurrent/SSM (`qwen3.5` / `qwen4exp`), and Native PHOTON (`.phuf`)** models with zero hardware-specific hacks:

1. **Few-Row Hardware Simdgroup MMA (`ne11 = 2..16`) & Collision-Aware Coalesced MoE MMA (`2 <= ne21 < 32`)**:
   - `kernel_mul_mv_mma_mlx` (`RT=1, 2`) reads dense attention, shared-expert, and 248k-vocab LM-head weights **once** across up to `16` speculative verification tokens via hardware `simdgroup_multiply_accumulate` instead of `N` sequential `mul_mv` passes.
   - `kernel_mul_mv_id_mma_mlx` (`MLX_NVFP4` / `MLX_MXFP8`) and `kernel_mul_mv_id_mma_gen` (all **22 standard GGUF quant types**: `f32`, `f16`, `bf16`, `q2_0`–`q8_0`, `mxfp4`, `nvfp4`, `q2_K`–`q6_K`, `iq2_*`–`iq4_*`) apply a collision-aware dispatch threshold (`ne02 <= 32 ? 4 : 8` for coalesced MMA) and group tokens routed to the same MoE expert via `kernel_mul_mm_id_map0`, avoiding `concurrency_reset` barrier stalls on 256-expert MoEs.
2. **Branchless IEEE-754 ALU MLX Decoders, 128-bit `uint4` Vectorized `mul_mv` & Universal K-Split**:
   - Eliminates shared-memory FP8 LUTs and threadgroup barriers (`mlx_f8_e4m3_to_half`, `mlx_ue4m3_to_fp32_x16384`), pairs 128-bit `uint4` loads (`32` NVFP4 / `16` MXFP8 weights per lane) with 256-thread K-split `kernel_mul_mv_mlx_ksplit` across both `MLX_NVFP4` and `MLX_MXFP8` small-row gates/routers.
3. **Zero-Split Host Sharded PLE Gather, Zero-RAM `mmap` Prefetch & Parallel GCD Gather (`qwen4exp`)**:
   - Replaces per-step `ggml_get_rows` CPU↔Metal graph splits (`n_splits > 1 -> 1`) on `10+ GiB` sharded PLE tables with zero-copy `mmap` (`POSIX_MADV_RANDOM`, skipping dirty row-cache RAM allocation unless Direct I/O is active, with a pre-allocated 4-way set-associative cache for Direct I/O), 4-worker async `MADV_WILLNEED` prefetching, and parallel GCD `dispatch_apply_f` row gathers (`ggml_mlx_gather_sharded_rows_f32`) uploaded as a single `F32` GPU graph input.
   - Pairs Metal `Q2_K` (`nb == 2`) / `Q4_0` (`nb == 8` + large-K `ksplit`) mat-vec kernels with merged `hc_down_inject` (`-80` `MUL_MAT` calls/step) and gated `GGML_OP_DSV4_HC_POST` (`-160` `SCALE` + `-80` `UNARY` calls/step).
4. **Sparse Top-K NEON Stochastic Verify, Zero-Copy `rs_replay` & Adaptive Speculative Controller**:
   - Computes 248k-vocab Top-1/Top-K stochastic probabilities with a 16-wide NEON sparse min-heap (`verify_cpu`: `26.86 -> 0.24 ms/step`), uses a single-token zero-copy in-place `rs_replay` GDN path, fuses MTP Catchup+Step0 (`llama_process(mtp_ctx_)`), and pairs a throughput-aware adaptive speculative controller + deferred batched MTP catchup with O(1) N-gram + `n_rs_seq` ring-checkpoint rollback.
5. **Non-Stalling 8-Slot Metal Command-Buffer Ring & Zero-Allocation 4-Row SIMD PHOTON Engine**:
   - Replaces 256-node `[prev_prev_cb waitUntilCompleted]` command-encoding stalls under `abort_callback` with a 512-node chunked 8-slot `inflight_cb[8]` ring (zero CPU↔GPU stalls up to `4,096` graph nodes), and accelerates Native `.phuf` models with precomputed RoPE tables, zero-allocation `thread_local` workspaces, stack NEON `Q8_0` quantization, and 4-row register-blocked SIMD GEMV/GQA.

| Workload & Backend | `v0.5.0` Default | **`v0.6.0` Default (Out-of-the-Box)** | Measured Gain & Mechanism |
| :--- | :--- | :--- | :--- |
| **`Qwen2.5-Coder-1.5B-Q4_K_M`** (`256` prompt + `96` gen, `KV q8_0`, CPU isolation) | `67.68 tok/s` | **`178.56 tok/s`** (`85/95` = **`89.5%`** accepted) | **2.64x faster** out of the box (O(1) 12-token N-gram + multi-token verification) |
| **`Qwen2.5-Coder-0.5B-Q4_K_M`** (`256` prompt + `96` gen, `KV q8_0`, CPU isolation) | `153.97 tok/s` | **`227.04 tok/s`** (`81/97` = **`83.5%`** accepted) | **1.47x faster** out of the box (`29.3x` faster Radix cached prefill: `21.43 ms`) |
| **Native PHOTON `.phuf` (`Q8_0`)** (`64` prompt + `128` gen, `RecGen` / `HierGen`) | `41,422` / `29,748 tok/s` (`F32`) | **`65,482.93`** / **`55,689.49 tok/s`** (`1.95` / `2.30 ms`) | Zero-heap `Q8_0` quantization + 4-row `sdot` NEON GEMV + precomputed RoPE (`34.9x` KV reduction) |
| **MoE & Dense SafeTensors/GGUF (`MLX_NVFP4` / `MLX_MXFP8` / `Q2_K`–`Q6_K`)** | `N` serial `mul_mv` + PLE CPU split + 256-node CB wait | **Single-pass `16`-row MMA + Expert-Coalesced MoE MMA + `n_splits=1` + 8-slot CB ring** | Up to **6x–10x higher multi-token verification throughput** across coding, JSON/GBNF tool calls, and MTP+N-gram bursts |

## GPU-Resident Streaming MoE & Dense Quantization (`--moe-quant`, `--dense-quant`, `--fast`)

When a 35B MoE model (`qwen4:35b-a3b`, `33.43 GiB`) lives on an external USB SSD, even a 4 GiB hot-expert cache hits a `~169 MB/s` random-read SSD ceiling (`2.60–2.85 tok/s` decode). `--moe-quant` eliminates that bottleneck **without duplicating model files on disk**: at load time it inspects available RAM (`--moe-quant auto` selects `q4_0` or `mixed` when available RAM covers the full footprint + runtime headroom, automatically falling back to `q2_k` (`9.84 GiB`) when needed to prevent macOS swap stalls) and streams routed MoE expert tensors via `F_NOCACHE=1` `pread` directly into compact Metal GPU buffers (`mixed` pairs `Q2_K` gate/up with Metal-MMA-fast `Q4_0` down projections). For maximum decode throughput, **`--fast`** (or `--dense-quant <none|q4_0|q4_k|q8_0>`) also quantizes 2D dense projections + embeddings on load in `4096`-row streaming chunks, while keeping norms/gates untouched (`--dense-quant none` remains the default to preserve full dense accuracy). Both modes accelerate the `10.72 GiB` PLE table with RAM-resident PLE `.scale` (`1.19 GiB` on `>= 24 GiB` Macs) + 4 KiB sector-aligned `F_NOCACHE=1` direct-IO `.weight` row cache (`256 MiB` on `>= 24 GiB` Macs) with 8-worker single-flight async prefetch overlapped with MTP drafting.

### Measured `Phollama bench` Throughput (`qwen4:35b-a3b`, Apple M1 Pro 32 GiB, External USB SSD)

Config: `--prompt-tokens 128 --gen-tokens 128 --lazy-mode on --cache-type-k q8_0 --cache-type-v q8_0 --ctx-size 4096 --parallel 1 --no-persist-kv`

| Configuration | MoE Experts | Dense Weights | Cold Decode | Warm No-Spec | Warm + MTP (`Prefix Cached`) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline (`--cpu-moe --moe-cache-mib 4096`) | `17.28 GiB` (SSD + Cache) | `3.40 GiB` (lossless) | — | — | `2.60–2.85 tok/s` *(chat)* | `~169 MB/s` SSD bottleneck |
| Prior `--moe-quant mixed` (`Q2_K+Q4_0`, pre-coalesced MMA) | `12.19 GiB` | `3.40 GiB` (lossless) | `19.87 tok/s` | `23.94 tok/s` | `29.97 tok/s` (`71.8%` spec) | Pre-coalesced MoE MMA / zero-split PLE baseline |
| **Default Dense (`--moe-quant q2_k`, 32 GiB `auto` safe)** | **`9.84 GiB` GPU** | **`3.40 GiB` (lossless)** | **`37.02 tok/s`** | **`25.24 tok/s`** | **`30.43 tok/s`** (`57.6%` spec, `1.21x`) | Coalesced MoE MMA + zero-split PLE + fused MTP (`79.5%` cold spec) |
| **Fast Mode (`--fast --moe-quant q2_k`, 32 GiB `auto`)** | **`9.84 GiB` GPU** | **`1.49 GiB` (`Q4_0`)** | **`44.24 tok/s`** | **`35.82 tok/s`** | **`50.87 tok/s`** (`73.1%` spec, `1.42x`) | Metal `Q2_K`/`Q4_0` + merged `hc_down_inject` + gated `DSV4_HC_POST` + zero-RAM `mmap` PLE (`11.33 GiB` weights) |
| **Fast Mode Real-Chat (`--chat`, 384 tok)** | **`9.84 GiB` GPU** | **`1.49 GiB` (`Q4_0`)** | — | **`29.99 tok/s`** *(`--no-mtp`)* | **`29.36 tok/s`** *(`temp=0.7`)* / **`29.44 tok/s`** *(`temp=0.0`)* | Async SSE + `TCP_NODELAY`, Metal fusions, QSA reuse & async PLE overlap (`v0.6.2`: **`40.62 / 43.26 / 43.76 tok/s`** cold unseen (avg **`42.55 tok/s`**) & **`56.46 / 51.25 / 46.70 tok/s`** standard across 3 `serve --tui` + `chat` turns, `Process Mem 12.92–12.93 GiB`, `0` swap) |
| **Fast Mode Peak (`--fast --moe-quant mixed`)** | **`12.19 GiB` GPU** (`mixed`) | **`1.48 GiB` (`Q4_0`)** | **`34.75 tok/s`** | **`35.38 tok/s`** | **`42.25 tok/s`** (`67.4%` spec, `1.19x`) | Max throughput (`+47.8%` no-spec, `1.75x` cold vs prior baseline) |

Per-mode load & footprint comparison (`--moe-quant q3_k|mixed|q2_k`, interactive chat):

| Mode | MoE Experts | Peak Footprint | Streaming Load | Short Prefill | Decode Speed | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Lossless NVFP4 (`--cpu-moe --moe-cache-mib 4096`) | `17.28 GiB` (SSD + Cache) | `9.50 GiB` | `~71 s` | `9.5–22.9 s` | `2.60–2.85 tok/s` | Baseline (`~169 MB/s` SSD reads) |
| **`--moe-quant q3_k`** (`high free RAM`) | **`12.89 GiB` GPU** | `16.73 GiB` | `71.2 s` | **`1.24 s`** (`31` tok) | **`13.17 tok/s`** (**4.6x–5.1x**) | Preserves coding & Japanese precision (`0` SSD decode reads) |
| **`--moe-quant mixed`** (`auto` w/ shared 32 GiB RAM) | `12.19 GiB` GPU *(Q2_K+Q4_0)* | `~16.0 GiB` | `69.9 s` | `~0.7–0.8 s` | **`29.97 tok/s`** *(bench + MTP)* | `Q4_0` down proj for Metal simdgroup MMA |
| **`--moe-quant q2_k`** | **`9.84 GiB` GPU** | **`13.68 GiB`** | `67.2 s` | **`0.69 s`** | **`16.03 tok/s`** (**5.6x–6.2x**) | Lowest footprint (`<14 GiB` peak) |

## Phollama vs Strata: `qwen4:35b-a3b` on External USB SSD (32 GiB Mac, 12-Tool Coding-Agent GBNF)

Measured head-to-head on an **Apple M1 Pro** (`10` CPU cores = `8P + 2E`, `32 GiB` unified memory) with the `qwen4:35b-a3b` (`qwen4exp`) weights stored on an **external USB SSD**, running a real 12-tool MomongaAI GBNF coding-agent workload (`temp=0`, `max_tokens=128`):

- **Phollama (`--moe-cache-mib 4096`)**: Serves Ollama's original **`17.28 GiB` lossless `mlx_nvfp4` experts** directly from SafeTensors blobs with zero repackaging.
- **Strata (`v0.1.77-metal`)**: Repacks experts into an **`8.00 GiB` lossy compact Q2/Q3** pack (`--expert-cache 64 --mmap-experts --prefill auto --spec 2 --max-context 32768 --ple-io mmap`).

![Phollama vs Strata Latency Comparison (Seconds, Lower is Faster)](assets/phollama-vs-strata-benchmark.png)

| Metric | Strata (`v0.1.77-metal`, 8 GiB Lossy Q2/Q3) | Phollama (`17.28 GiB` Lossless NVFP4) | Speedup / Improvement |
| :--- | :--- | :--- | :--- |
| **Server Boot (Cold / Restart)** | `161.33 s` / `108.03 s` | **`72.60 s`** / **`71.08 s`** | **2.22x / 1.52x faster** |
| **Cold Prefill (`CASE_A_COLD`)** | `160.22 s` (`31.1 tok/s`, `4,976` tok) | **`60.97 s`** (**`74.3 tok/s`**, `4,531` tok) | **2.63x faster prefill** |
| **Cold Decode (`CASE_A_COLD`)** | `39.81 s` (`3.20 tok/s`, MTP `47/80` `58.8%`) | **`38.73 s`** (**`3.30 tok/s`**, MTP `64/76` `84.2%`) | **Faster decode even at 2.16x larger NVFP4 weights** |
| **Cold Turn Wall Time (`CASE_A_COLD`)** | `200.36 s` | **`99.84 s`** | **2.01x faster end-to-end** |
| **Warm Differential Prefill (`CASE_B_WARM`)** | `34.66 s` (`3.1 tok/s`, `+109` new tok) | **`13.38 s`** (**`3.8 tok/s`**, `+51` new tok) | **2.59x faster warm prefill** |
| **Warm Multi-Turn Decode (`CASE_B_WARM`)** | `96.91 s` (`1.30 tok/s`, MTP `51/78` `65.4%`) | **`42.72 s`** (**`3.00 tok/s`**, MTP `71/78` `91.0%`) | **2.27x faster warm decode** |
| **Warm Turn Wall Time (`CASE_B_WARM`)** | `131.76 s` | **`56.48 s`** | **2.33x faster end-to-end** |
| **Process-Restart Disk KV Resume (`CASE_C`)** | `192.45 s` prefill (`0` cached, full recompute; `199.78 s` wall) | **`18.38 s`** prefill (`4,506/4,534` tok disk hit) + `41.54 s` (`3.08 tok/s`) decode = **`60.26 s`** wall | **10.5x faster restart prefill / 3.32x faster wall** |
| **System VM Swapouts** | `13,436,590` | **`238,296`** (across 2 boots + all 3 turns) | **> 56x lower swap pressure** |

> Exact Phollama command used for all measurements above (and recommended for 32 GiB Macs):
> ```sh
> ./build/Phollama serve \
>   --model manifests/registry.ollama.ai/library/qwen4/35b-a3b \
>   --port 11435 --ollama-compat --parallel 1 --ctx-size 32768 --batch-size 2048 \
>   --load-mode mmap --cpu-moe --moe-cache-mib 4096 --lazy-mode on \
>   --cache-type-k q8_0 --cache-type-v q8_0 \
>   --kv-cache-dir ~/.cache/phollama/kv --kv-cache-max-mib 4096 \
>   --tui
> ```

## Key Performance Features

Ordered from highest impact on decode throughput, cold prefill latency, warm start, and memory bandwidth:

1. **In-Memory Streaming MoE & Dense Quantization (`--moe-quant`, `--dense-quant`, `--fast`)**
   - **`--moe-quant <none|auto|mixed|q4_0|iq3_xxs|q2_k|q3_k|iq2_s|iq2_xs|iq2_xxs|q2_0>`**: Streams routed MoE experts from SafeTensors blobs with `F_NOCACHE=1` `pread` and fast analytical quantizers directly into Metal GPU unified memory—zero GGUF conversion, zero disk duplication, and zero OS page-cache bloat. `--moe-quant q2_k` (`9.84 GiB`) reaches **`37.02 tok/s`** cold / **`30.43 tok/s`** warm while keeping dense attention/MTP lossless.
   - **`--dense-quant <none|q4_0|q4_k|q8_0>` & `--fast`**: User-toggleable streaming quantization (`4096`-row chunked `F_NOCACHE` + multi-threaded quantization) for 2D dense projections and embeddings (`--fast` enables `--dense-quant q4_0 --moe-quant auto`), merging `hc_down + hc_inject` into a single `Q4_0` projection (`1.49 GiB` dense) and pushing `--fast --moe-quant q2_k` `Phollama bench` to **`44.24 tok/s`** cold / **`35.82 tok/s`** no-spec / **`50.87 tok/s`** warm+MTP (**`29.36 tok/s`** `temp=0.7` & **`29.44 tok/s`** deterministic `--chat`, up to **`42.25 tok/s`** with `--moe-quant mixed`). Default remains `--dense-quant none`.

2. **Weight-Stationary (Layer-Major) Single-Pass Cold Prefill**
   - Splits long multi-microbatch prompts (`--batch-size <ubatch>`, logical `n_batch` up to `32,768`) into a 3-stage pipeline (`PRELUDE` → layer-by-layer `SINGLE` with a reusable GPU `stationary_buf` → `EPILOGUE`) for `qwen4exp` and `qwen3moe`.
   - Reads and uploads each layer's routed MoE expert weights **once** across all prompt microbatches instead of once per microbatch, paired with async `L+1` layer prefetch while preserving bit-exact greedy equivalence (toggleable via `PHOLLAMA_LAYER_MAJOR_PREFILL=0`).

3. **Persistent Disk-Backed Radix KV Cache & Cross-Slot Prefix Sharing**
   - **Cross-Process Disk Persistence (`PHKV0001`)**: Automatically saves prefilled prompt KV/state blobs to `~/.cache/phollama/kv` (configurable via `--kv-cache-dir`, `--kv-cache-max-mib`, `--no-persist-kv`) using FNV-1a integrity checksums, atomic `fsync` + `rename` writes, and directory-wide LRU eviction.
   - **System-Prompt Boundary Checkpointing**: For non-rollbackable hybrid recurrent models (`qwen4exp`), captures clean prefix checkpoints at conversation turn boundaries (`llama_set_prefill_checkpoint`) so subsequent restarts skip cold prefill on shared system prompts with `(disk)` cache hits.
   - **In-Memory Zero-Copy Radix Forking & RAM-Aware Hybrid Radix Ring (`llama_memory_seq_cp` / `llama_state_seq_set_data`)**: Shares common system prompts and multi-turn prefixes across concurrent/idle slots and a virtual Radix pool (`--radix-seqs <N>`) with cold-start coalescing and automatic LRU eviction, plus a single-copy prefill snapshot shared with disk KV and a RAM-aware in-memory Hybrid Radix ring (`1` slot / `96 MiB` cap on `<= 36 GiB` Macs, up to `4` slots / `256 MiB` on larger Macs) delivering instant Turn 2+ cache hits even with `--no-persist-kv`, paired with `TCP_NODELAY`, a coalescing `AsyncSseWriter`, and temperature-aware (`temp >= 0.25`) MTP adaptive control.

4. **macOS Direct-I/O Expert Streaming, Zero-Copy Metal Staging & Predictive MoE Caching**
   - Keeps dense attention, routers, and quantized KV on Metal GPU while pinning cold MoE expert tensors to `mmap` host RAM (`--cpu-moe`, `--moe-cache-mib <MiB>`, `--lazy-mode on`).
   - Streams cold experts on macOS with **Selective Direct I/O (`F_NOCACHE=1` on prefill & cached-slot misses, `F_NOCACHE=0` on transient GPU scratch misses)** via an 8-thread parallel `pread` pool (`32 × 2 MiB` pinned slots), paired with Metal mapped host-pointer zero-copy staging, transient GPU scratch slots for `max_batch=64` warm prefill batching, score-ordered prefill seeding from the stationary GPU buffer, and host-RAM capture of small `<=64 KiB/expert` `down_scales`.
   - Overlaps GPU execution with **HC-aware next-layer expert predictive prefetch** (`>76%–80%` hit rate during decode/MTP verification) and streams `10+ GiB` sharded PLE embedding tables (`per_layer_token_embd.weight`) via Direct I/O (`F_NOCACHE=1` `pread`, RAM-aware `64 MiB–1 GiB` striped row cache [`128 MiB` on 32 GiB Macs]), 2-thread async background prefetch (`ggml_mlx_sharded_prefetch_rows`), and **Zero-Split Host PLE Gather** (`ggml_mlx_gather_sharded_rows_f32`) to eliminate CPU↔GPU graph splits without polluting the OS page cache.

5. **Native Zero-Copy SafeTensors & Embedded Metal MLX Simdgroup MMA Kernels (`MLX_NVFP4` / `MLX_MXFP8`)**
   - Directly discovers and `mmap`s HuggingFace SafeTensors directories and Ollama SafeTensors stores (`manifests/`・`manifests-v2/` + `blobs/`) with **zero GGUF conversion** and **zero disk duplication**.
   - Executes quantized `nvfp4` (`GGML_TYPE_MLX_NVFP4`) and `mxfp8` (`GGML_TYPE_MLX_MXFP8`) weights natively in compiled Metal GPU shaders (`GGML_METAL_EMBED_LIBRARY=ON`): branchless IEEE-754 ALU decoders (zero shared-memory LUT), 128-bit `uint4` vectorized `kernel_mul_mv_mlx_*`, universal 256-thread `ksplit`, `ne11=2..16` hardware `simdgroup_multiply_accumulate` `kernel_mul_mv_mma_mlx_*`, expert-coalesced MoE `kernel_mul_mv_id_mma_mlx_*`, and zero-split `mmap` host PLE gather (`ggml_mlx_gather_sharded_rows_f32`).

6. **Fused MTP Self-Speculative Decoding + Default-ON O(1) Hybrid Speculation (`--draft-model`, `--no-spec-ngram`)**
   - **Fused Built-in MTP (`nextn`) Self-Speculation**: Fuses post-verification `mtp_catchup_tokens` and the next Step-0 draft into a single `llama_process(mtp_ctx_)` batch with 16-wide SIMD 248k-vocab Top-1 confidence gating and once-compiled GBNF verification (`84%–91%` draft acceptance on coding-agent tool prompts).
   - **Default-ON O(1) Rolling-Hash N-gram + MTP Tail Chaining** (`--spec-draft-max 12`, opt-out via `--no-spec-ngram`), **Universal Hybrid Recurrent Rollback (`n_rs_seq`)**, and **Companion Draft Model (`--draft-model <path>`)** paired with expert-coalesced `kernel_mul_mv_id_mma_*` across all 22 GGUF quant types.


7. **KV Cache Quantization, Automatic FlashAttention & Request Cancellation**
   - Supports `f16`, `bf16`, `f32`, `q8_0`, `q5_1`, `q5_0`, `q4_1`, `q4_0`, `iq4_nl`, and `f8_e4m3`, cutting KV memory and attention traffic by `1.88x–2.46x` with automatic FlashAttention and per-request HTTP disconnect cancellation.

8. **Continuous Batching & Apple Silicon P-Core Auto-Scheduling**
   - Concurrent multi-slot scheduler (`--parallel <N>`) plus automatic `hw.perflevel0.physicalcpu` detection that pins worker threads strictly to Performance cores with OS/IO headroom, eliminating Efficiency-core barrier stalls (`3x–5x` faster than naive thread counts).

9. **Native PHOTON Hierarchical Engine (`Accelerate` AMX/BLAS + ARM NEON)**
   - High-throughput `.phuf` `mmap` execution (`F32`/`F16`/`Q8_0`) for `RecGen` and `HierGen` hierarchical models.

## Additional Benchmarks (Apple M1 Pro, 32 GiB)

### 1. Native Ollama SafeTensors Small/Medium Models (Metal GPU, Apple M1 Pro 32 GiB)

| Model & Scenario | Configuration | Prefill Latency | Decode Speed | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`qwen3.5:4b`** (`nvfp4`, `3.68 GiB`) | Native `mmap` SafeTensors | `7.00 ms` | **`31.05 tok/s`** | Zero GGUF conversion |
| **`gemma4:12b`** (`nvfp4`, `7.12 GiB`) | Metal + `<\|channel>thought` chat | `376.95 ms` | **`11.29 tok/s`** | Native `nvfp4` + F32 `.scale` |

### 2. KV Quantization, Radix Prefix Cache & Speculative Decoding (CPU Backend Isolation, Apple M1 Pro)

Measured on `Qwen2.5-Coder-1.5B-Instruct-Q4_K_M` (`1.04 GiB`) and companion draft `Qwen2.5-Coder-0.5B-Instruct-Q4_K_M` (`468.64 MiB`) on the **CPU backend (`Accelerate` AMX + ARM NEON)** to isolate P-core scheduling, quantized KV bandwidth, and speculative acceptance behavior (Metal GPU offload activates automatically in standard terminal sessions):

| Configuration & Workload | Cold Prefill | Radix Prefix Cached | Decode Speed | Active KV & Speculative Metrics |
| :--- | :--- | :--- | :--- | :--- |
| **KV `f16` + `f16`** (`256` prompt + `96` gen) | `817.51 ms` | `36.05 ms` (**22.7x faster**) | `65.14 tok/s` | `9.60 MiB` (`1.00x` baseline) |
| **KV `q8_0` + `q8_0`** (`256` prompt + `96` gen) | `861.02 ms` | `37.58 ms` (**22.9x faster**) | **`67.68 tok/s`** | `5.10 MiB` (**1.88x smaller**) |
| **KV `q8_0` + `q4_0`** (`256` prompt + `96` gen) | `882.94 ms` | `39.64 ms` (**22.3x faster**) | `59.47 tok/s` | `3.90 MiB` (**2.46x smaller**) |
| **N-gram Speculative (`bench`)** (`--spec-ngram`) | `440.76 ms` | `34.93 ms` (**12.6x faster**) | **`124.55 tok/s`** | `72` of `96` accepted (**75.0%**, **1.75x** vs `71.03 tok/s`) |
| **N-gram Speculative (`run` C++20 edit)** (`--spec-ngram`) | `468.88 ms` | Cold (`0` of `157` tok) | **`132.65 tok/s`** | `77` of `96` accepted (**80.2%**, **2.45x** vs `54.13 tok/s`) |
| **Companion Draft (`0.5B -> 1.5B`)** (`--draft-model`) | `517.99 ms` | `33.91 ms` (**15.3x faster**) | `68.27 tok/s` | `78` of `85` to `80` of `81` accepted (**91.8%–98.8%**) |

### 3. Apple Silicon P-Core Thread Scaling (`256` prompt + `64` gen, `f16` KV)

| Thread Setting | Core Allocation on M1 Pro (8P + 2E) | Cold Prefill | Prefix Cached Prefill | Decode (Cold / Warm) |
| :--- | :--- | :--- | :--- | :--- |
| `--threads 10` | 8 P-cores + 2 E-cores (E-core barrier stall) | `1150.21 ms` | `348.99 ms` | `13.63` / `10.75 tok/s` |
| Untuned Naive Default | `n_threads=8`, `n_threads_batch=10` (spills onto E-cores) | `1187.44 ms` | `96.30 ms` | `41.97` / `52.98 tok/s` |
| `--threads 8` | All 8 P-cores (contends with OS scheduler) | `739.13 ms` | `38.31 ms` | `53.24` / `45.72 tok/s` |
| `--threads 4` | 4 P-cores | `1069.12 ms` | `36.16 ms` | `60.22` / `57.88 tok/s` |
| **Auto Default (`6`)** | **6 P-cores + 2 P-cores OS & IO headroom** | **`753.17 ms`** | **`24.14 ms` (31.2x)** | **`70.91` / `73.15 tok/s`** |

### 4. Per-Slot KV-Cache Footprint Scaling (`Qwen2.5-Coder-1.5B`, GQA `2` KV heads)

| Context Window | Standard `F16` KV | `K=q8_0, V=q8_0` (1.88x) | `K=q8_0, V=q4_0` (2.46x) |
| :--- | :--- | :--- | :--- |
| `2,048` tokens | `56.00 MiB` | `29.75 MiB` | **`22.75 MiB`** |
| `8,192` tokens | `224.00 MiB` | `119.00 MiB` | **`91.00 MiB`** |
| `32,768` tokens | `896.00 MiB` | `476.00 MiB` | **`364.00 MiB`** |
| `131,072` tokens | `3.50 GiB` | `1.86 GiB` | **`1.42 GiB`** |

**Key Takeaways:**
- **`K=q8_0, V=q8_0` is both smaller and faster than `F16`**: Automatic FlashAttention pairing and `1.88x` lower KV memory traffic raise decode speed from `65.14 tok/s` (`f16`) to **`67.68 tok/s`** with negligible perplexity impact.
- **Zero-Weight N-gram Speculation excels on code refactoring**: With zero extra memory and bit-identical greedy output, `--spec-ngram --spec-draft-max 8` accepts `80.2%` of drafted tokens on C++20 struct edits, jumping from `54.13 tok/s` to **`132.65 tok/s` (`2.45x`)**.
- **Companion Draft (`0.5B`) reaches `91.8%–98.8%` acceptance**: Pairing a `0.5B` draft model with **`14B / 32B` targets** (`14x–64x` parameter ratio) converts that >90% acceptance rate directly into `2x–3x` speedups even on brand-new code generation with no prompt overlap.

## Recommended Launch Profiles (Where Ollama OOMs, Times Out, or Can't Run)

### 1. 35B+ MoE (`qwen4:35b-a3b`, `33+ GiB`) on a 32 GB Mac — Even From an External SSD, Without OOM or 300s Timeouts

Ollama attempts to materialize weights + full runtime buffers across memory, triggering OOM or swap thrashing on `32 GB` unified memory—and on external SSDs, multi-pass prefill repeatedly re-reads multi-gigabyte expert weights until agent clients hit 300s timeouts while restarts wipe prompt KV state. Phollama pins cold experts to `mmap` + Direct I/O (`F_NOCACHE`), runs Weight-Stationary single-pass prefill (`--batch-size 2048`), streams `10+ GiB` PLE tables on demand (`--lazy-mode on`), and restores shared system prompts in seconds from Persistent Disk KV Cache:

```sh
# Option A: GPU-resident 30.43–37.02 tok/s (`q2_k`) with streaming MoE quantization (or add --fast for 39.72–42.25 tok/s)
./build/Phollama serve \
  --model manifests/registry.ollama.ai/library/qwen4/35b-a3b \
  --port 11435 \
  --ollama-compat \
  --parallel 1 \
  --ctx-size 4096 \
  --moe-quant auto \
  --lazy-mode on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --kv-cache-dir ~/.cache/phollama/kv \
  --kv-cache-max-mib 4096 \
  --tui

# Option B: Lossless 17.28 GiB NVFP4 with MoE CPU+GPU hot cache (~9.5 GiB footprint)
./build/Phollama serve \
  --model manifests/registry.ollama.ai/library/qwen4/35b-a3b \
  --port 11435 \
  --ollama-compat \
  --parallel 1 \
  --ctx-size 32768 \
  --batch-size 2048 \
  --load-mode mmap \
  --cpu-moe \
  --moe-cache-mib 4096 \
  --lazy-mode on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --kv-cache-dir ~/.cache/phollama/kv \
  --kv-cache-max-mib 4096 \
  --tui
```

### 2. Ultra-Long Context (`32K`) Multi-Slot Coding Agents on 16–32 GB RAM (Asymmetric `q8_0/q4_0` KV + 24-Branch Radix + Disk KV)

Standard 4-slot serving in Ollama duplicates full `32K` KV buffers and re-prefills large shared repository/system prompts on branch switches or daemon restarts. Phollama combines asymmetric `K=q8_0, V=q4_0` KV quantization (`2.46x` smaller KV), 24-branch zero-copy Radix sharing (`--radix-seqs 24`), persistent disk KV, zero-VRAM N-gram speculation (on by default; `--no-spec-ngram` to disable), and thinking-budget protection:

```sh
./build/Phollama serve \
  --models-dir ./models \
  --port 11435 \
  --parallel 4 \
  --ctx-size 32768 \
  --cache-type-k q8_0 --cache-type-v q4_0 \
  --radix-seqs 24 \
  --spec-ngram --spec-draft-max 8 \
  --reasoning-budget 2048 --answer-room-tokens 512 \
  --ollama-compat --warmup --tui
```

- **Claude Code & Anthropic SDK clients**: Point base URL to `http://localhost:11435` (`/v1/messages`, `/v1/messages/count_tokens`).
- **OpenAI Codex CLI & OpenAI SDK clients**: Point base URL to `http://localhost:11435/v1` (`/v1/responses`, `/v1/chat/completions`).

### 3. 2x–3x Faster 14B–32B Greenfield Generation via Companion Draft Speculative Decoding (Not Supported in Ollama)

Ollama has no companion draft-model speculative decoding. Phollama pairs a lightweight `0.5B` draft GGUF (`--draft-model`) with a heavy `14B–32B` target (`91.8%–98.8%` acceptance, adaptive `--spec-draft-max`, exact greedy/stochastic verification):

```sh
./build/Phollama serve \
  --model ./models/qwen2.5-coder-32b-instruct-q4_k_m.gguf \
  --draft-model ./models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf \
  --spec-draft-max 6 \
  --port 11435 \
  --parallel 2 \
  --ctx-size 16384 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --radix-seqs 16 \
  --warmup --tui
```

### 4. Direct Zero-Conversion Serving of Raw HuggingFace SafeTensors Directories (No GGUF Conversion, No 2x Disk Duplication)

Ollama requires converting/repacking HuggingFace SafeTensors checkpoints into Modelfile/GGUF blobs, doubling `20–70 GB` of SSD consumption. Phollama `mmap`s raw HuggingFace SafeTensors directories (`config.json` + `*.safetensors`) and Ollama MLX stores directly onto Metal GPU—even over zero-overhead Unix Domain Sockets (`--socket`) or `--stdio`:

```sh
./build/Phollama serve \
  --model /path/to/hf-safetensors-dir \
  --socket /tmp/Phollama.sock \
  --parallel 2 \
  --ctx-size 32768 \
  --batch-size 2048 \
  --load-mode mmap \
  --cpu-moe \
  --moe-cache-mib 4096 \
  --lazy-mode on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --tui
```

## Server Monitoring TUI (`serve --tui` & `Phollama top`)

Zero-dependency C++20 live runtime monitor for MomongaCode / Claude Code / Codex CLI workloads (with zero lock contention on the inference hot path):

```sh
# 1. Start the inference server with the integrated live TUI
./build/Phollama serve \
  --model manifests/registry.ollama.ai/library/qwen4/35b-a3b \
  --port 11435 --ollama-compat --parallel 1 --ctx-size 32768 --batch-size 2048 \
  --load-mode mmap --cpu-moe --moe-cache-mib 4096 --lazy-mode on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --kv-cache-dir ~/.cache/phollama/kv --kv-cache-max-mib 4096 \
  --tui

# 2. Or attach to an already-running `Phollama serve` instance anytime
./build/Phollama top --url http://127.0.0.1:11435
```

- **Live Telemetry**: Prefill progress & `tok/s`, Decode `tok/s` sparkline, active `--parallel` slots, Radix & Disk KV (`PHKV0001`) hit rates, MoE cache + SSD read `MB/s`, MTP acceptance `%`, Unified Memory & VM `swapouts` delta, per-request log, and captured `llama.cpp` / `stderr` engine logs.
- **Interactive Controls**: `[←/→]` / `[h/l]` / `[Tab]` / `[Shift+Tab]` / mouse click or `[1]`/`[2]`/`[3]` to switch tabs (`Overview`, `Requests`, `Models & Cache`), `[c]` Clear Prefix KV (`POST /v1/cache/clear`), `[x]` Cancel Active Inference (`POST /v1/cancel`), `[p]` Pause, `[q]` Quit.
- **JSON Telemetry Endpoint**: `GET /v1/telemetry` exposes the full snapshot for external tools and scripts.

## CLI Recipes (Single-Shot, SafeTensors, Speculative & PHOTON)

### 1. Run a 35B MoE (`33+ GiB`) on 32 GB RAM With Persistent Disk KV Across Process Restarts

```sh
# Process 1 (cold): single-pass Weight-Stationary prefill + saves system-prompt checkpoint to ~/.cache/phollama/kv
./build/Phollama run manifests/registry.ollama.ai/library/qwen4/35b-a3b \
  --chat --load-mode mmap --cpu-moe --moe-cache-mib 4096 --lazy-mode on \
  --cache-type-k q8_0 --cache-type-v q8_0 --ctx-size 32768 --batch-size 2048 \
  --system "$(cat system_prompt.txt)" -p "Summarize the architecture."

# Process 2 (fresh restart, different question): restores shared system KV directly from disk (3.3x faster prefill)
./build/Phollama run manifests/registry.ollama.ai/library/qwen4/35b-a3b \
  --chat --load-mode mmap --cpu-moe --moe-cache-mib 4096 --lazy-mode on \
  --cache-type-k q8_0 --cache-type-v q8_0 --ctx-size 32768 --batch-size 2048 \
  --system "$(cat system_prompt.txt)" -p "List potential bottlenecks."
```

### 2. Run a Raw HuggingFace SafeTensors Directory Directly Without GGUF Conversion

```sh
./build/Phollama run /path/to/hf-safetensors-dir \
  --chat --load-mode mmap --cpu-moe --moe-cache-mib 4096 --lazy-mode on \
  --cache-type-k q8_0 --cache-type-v q8_0 --ctx-size 32768 --batch-size 2048 \
  -p "Refactor this C++20 scheduler loop cleanly."
```

### 3. Accelerate 14B–32B Decode With Companion Draft or Zero-VRAM N-gram Speculation

```sh
# Draft-model speculative decoding for greenfield generation
./build/Phollama run ./models/qwen2.5-coder-32b-instruct-q4_k_m.gguf \
  --draft-model ./models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --spec-draft-max 6 \
  --chat -p "Write a lock-free SPSC ring buffer in C++20."

# Zero-VRAM N-gram prompt-lookup speculation for code edits / refactoring
./build/Phollama run ./models/qwen2.5-coder-7b-instruct-q4_k_m.gguf \
  --spec-ngram --spec-draft-max 8 --chat -p "Update only the move constructor in this class."
```

### 4. Run Native PHOTON Hierarchical Models (`.phuf`, Unsupported in Ollama)

```sh
python3 scripts/export_pytorch_to_safetensors.py \
  --checkpoint path/to/photon_weights.pt \
  --config path/to/config.json \
  --tokenizer path/to/tokenizer.json \
  --out-dir ./photon_hf_dir

./build/Phollama convert --in ./photon_hf_dir --out ./photon-model-q8.phuf --quant q8_0
./build/Phollama run ./photon-model-q8.phuf --mode hiergen -p "Explain hierarchical context compression."
```

## Releasing a New Version

From a clean `main` branch on macOS, run:

```sh
./scripts/release.sh <ver> --publish
```

This automatically updates [`VERSION`](VERSION) and [`CHANGELOG.md`](CHANGELOG.md) if needed, builds and runs `make test`, packages `Phollama-v<ver>-darwin-arm64.tar.gz` + `SHA256SUMS.txt`, tags `v<ver>`, pushes `main` and the tag, and publishes the GitHub Release.

## License

MIT License. See [`LICENSE`](LICENSE).
