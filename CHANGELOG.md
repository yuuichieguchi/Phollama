# Changelog

All notable changes to Phollama are documented in this file.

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
