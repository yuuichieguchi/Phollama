# Changelog

All notable changes to Phollama are documented in this file.

## [0.5.0] - 2026-12-11

### Added
- **In-Memory Streaming MoE Quantization (`--moe-quant`)**:
  - Added `--moe-quant <off|auto|q3_k|mixed|q2_k|iq2_s|iq2_xs|iq2_xxs|q2_0>` to stream routed MoE expert tensors from SafeTensors directly into compact Metal GPU buffers via `F_NOCACHE=1` `pread` without duplicating model files on disk.
  - Achieves **4.6x–6.2x faster decode** (`13.17–16.27 tok/s` vs `2.60–2.85 tok/s` SSD-bound baseline) and `0 MB/s` SSD reads during decode for `qwen4:35b-a3b` on a 32 GiB Apple Silicon Mac while keeping dense attention/MTP layers lossless and PLE lazy-streamed.
  - Added fast analytical Q2_K / Q3_K row quantizers and 256-entry NVFP4/MXFP8 dequant LUTs, plus TUI `MoE / IO` and telemetry reporting for the resolved quantization mode.
- **Memory-Aware `--moe-quant auto` Selection**:
  - Dynamically inspects live macOS available RAM (`hw.memsize` + `host_statistics64`) to pick `q3_k`, `mixed`, or `q2_k`, preventing macOS memory compression stalls when desktop apps occupy part of unified memory.
- **Width-Safe Live Startup Progress Bar**:
  - Added single-line, terminal-width-clamped (`TIOCGWINSZ`) ASCII startup progress reporting covering both dense-weight loading (`Loading dense [...] XX%`) and per-tensor MoE streaming quantization (`done/total`, `GB`, `MB/s`, `ETA`) so split terminal panes never wrap or scroll.

### Documentation
- Updated `README.md` with `--moe-quant` benchmarks, dynamic `auto` selection behavior, and atomic live-server update guidance for `Phollama update`.

## [0.4.0] - 2026-12-11

### Added
- **Interactive Chat REPL (`Phollama chat` & `Phollama run`)**:
  - Direct local streaming chat REPL when invoking `Phollama run <model>` without `-p` on a terminal (supporting `.gguf`, raw HuggingFace SafeTensors directories, Ollama manifests, and `.phuf`), preserving backward compatibility for `-p` single-shot and piped execution.
  - Added `Phollama chat` to attach directly to an already-running `Phollama serve` instance over TCP (`--url` / `--host` / `--port`) or Unix Domain Socket (`--socket`) with zero model reload latency and automatic model discovery via `GET /v1/models`.
- **Zero-Dependency Raw-Mode UTF-8/CJK Line Editor**:
  - Proper Enter (`\r` / `\n` / Kitty CSI-u `\x1b[13u` / SS3 `\x1bOM`) submission without `^M` echoing, UTF-8/Japanese editing & Backspace, `←/→` cursor navigation, `Home/End`, `Ctrl-A/E/K/U/W`, `↑/↓` input history, `Shift+Enter`/`Alt+Enter`/`"""`/trailing-`\` multiline input, bracketed paste, `Ctrl-C` non-destructive generation cancellation, and `Ctrl-D` / `/exit` exit.
- **Live Thinking & Per-Turn Telemetry**:
  - Streams `<think>` reasoning alongside per-turn Prefill latency, Radix/Disk KV hits (`disk_kv_cache_hit` exposed in `x_phollama_metrics`), Decode `tok/s`, KV footprint, and MTP acceptance metrics.
  - Added interactive slash commands (`/help`, `/clear`, `/system`, `/think [on|off|hide]`, `/temp`, `/max-tokens`, `/models`, `/model`, `/stats`, `/exit`) and flags (`--no-think`, `--hide-think`, `--no-stats`, `--interactive`).

### Documentation
- **README Quick Start**: Promoted interactive chat & server+chat workflows to `## Quick Start` right below `## Installation` and standardized Ollama manifest example paths.

## [0.3.2] - 2026-12-11

### Added
- **Native Self-Update (`Phollama update`)**:
  - Added `Phollama update [--check] [--version <tag>] [--force] [--target <path>]` using built-in `libcurl` + pure C++20 SemVer & SHA-256 verification + `posix_spawn` tar extraction + atomic `rename` binary replacement.
  - Documented `Phollama update` under `## Installation -> ### Updating` in `README.md`.

## [0.3.1] - 2026-12-11

### Added & Changed
- **TUI Left/Right Tab Navigation**: Added `←` / `→`, `h` / `l`, `Shift+Tab`, and footer tab mouse clicks to switch between `Overview`, `Requests`, and `Models & Cache`.
- **One-Line Installer (`install.sh`)**: Added `curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh` with SHA-256 checksum verification.
- **README & Release Flow**: Placed the TUI screenshot, `## Installation`, and Strata comparison at the top of `README.md`; updated `scripts/release.sh <ver> --publish` to auto-bump `VERSION` and `CHANGELOG.md`.

## [0.3.0] - 2026-12-11

### Added
- **Zero-Dependency Server Monitoring TUI (`Phollama serve --tui` & `Phollama top`)**:
  - Real-time 3-tab terminal dashboard (`Overview`, `Requests`, `Models & Cache`) using a double-buffered UTF-8/CJK-aware 24-bit TrueColor ANSI diff renderer.
  - Displays live Prefill progress & `tok/s`, Decode `tok/s` sparklines, per-slot state (`IDLE`/`PREFILL`/`DECODE`), Radix Prefix KV & Persistent Disk KV (`PHKV0001`) hits, MoE GPU cache & process SSD read `MB/s`, MTP/Speculative acceptance rates, macOS Unified Memory & VM swapouts delta, recent API request logs, and captured `stderr`/`llama.cpp` engine logs.
  - Supports remote attachment via `Phollama top [--url <url> | --host <h> --port <p> | --socket <uds>]` over TCP or Unix Domain Sockets.
  - Interactive operator controls: `[c]` Clear Prefix KV Cache, `[x]` Cancel Active Inference (via non-destructive per-request `cancel_flag`), `[p]` Pause/Resume, `[1/2/3]` Tab switching.
- **Runtime Telemetry & Control API**:
  - Added `GET /v1/telemetry`, `POST /v1/cache/clear`, and `POST /v1/cancel` (protected by `--api-key` when configured).
  - Updated `GET /health` with `"version"` and `"uptime_sec"`.
  - Added non-blocking `LlamaEngine::telemetry_snapshot()` and `KvDiskCache::list_entries()`.
- **Version Management & GitHub Release Automation**:
  - Added `VERSION`, `include/phollama/version.hpp`, and `Phollama --version` / `-v` / `version`.
  - Added `scripts/release.sh` for automated Apple Silicon release packaging, SHA-256 checksums, tagging, and GitHub Release publishing.

## [0.2.0] - 2026-12-11

### Performance & Engine Milestones
- Weight-Stationary (Layer-Major) single-pass cold prefill (`74.3 tok/s` on `qwen4:35b-a3b` NVFP4 from external USB SSD on M1 Pro 32 GiB).
- Persistent Disk-Backed Radix KV Cache (`PHKV0001`) with system-prompt boundary checkpointing for hybrid recurrent models (`10.5x` faster restart prefill).
- macOS Direct-I/O (`F_NOCACHE`) 8-thread expert streaming, zero-copy Metal staging, predictive MoE expert caching, and Direct-I/O sharded PLE row cache (`>56x` lower VM swapouts).
- Native zero-copy HuggingFace & Ollama SafeTensors loading with embedded Metal MLX kernels (`MLX_NVFP4` / `MLX_MXFP8`) and built-in MTP (`nextn`) self-speculative decoding (`84%–91%` acceptance).
- Raised `RLIMIT_NOFILE` at startup, FD cache eviction on `EMFILE`, and adaptive `F_NOCACHE` under macOS memory pressure.
