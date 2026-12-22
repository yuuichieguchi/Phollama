# Phollama Architecture

Phollama embeds its Web UI and inference engines in a C++20 executable. The standard Apple Silicon build uses Metal and Accelerate. The [Windows build](WINDOWS.md) uses CPU inference, Winsock and Schannel.

## High-Level System Overview

```mermaid
flowchart TB
    CLI["CLI: doctor | plan | setup | serve | status | stop | run | chat | top | connect | mcp-server | bench | pull | convert | cache | update"]
    CLI --> Server["HTTP/1.1 + SSE Server (src/server.cpp)"]
    Server --> Security["Security Layer (src/security.cpp)<br/>DNS-Rebinding Defense · Constant-Time Auth · Strict Opt-In CORS"]
    Server --> WebUI["Embedded Web UI (src/webui.cpp)<br/>GET / · /ui · /favicon.svg · Sandboxed Live Preview"]
    Server --> Metrics["Observability (src/telemetry.cpp + src/security.cpp)<br/>GET /metrics (Prometheus) · /v1/telemetry · --tui"]
    Server --> APIs["Multi-Protocol Router<br/>OpenAI Chat & Responses · Anthropic Messages · Ollama"]
    APIs --> Registry["ModelRegistry (src/registry.cpp)<br/>LRU Lifecycle · Zero-Copy Manifest Loading"]
    Registry --> Llama["LlamaEngine (src/llama_engine.cpp)<br/>Metal MLX NVFP4/MXFP8 · Direct-I/O PLE Cache · Disk Radix KV · MTP"]
    Registry --> Photon["PhotonEngine (src/photon.cpp)<br/>Hierarchical .phuf (RecGen / HierGen) · Accelerate AMX + NEON"]
```

## Core Subsystems

### 1. Dual Inference Engines
- **Statically Linked `llama.cpp` Engine (`src/llama_engine.cpp`, `src/safetensors_gguf.cpp`)**:
  - Loads `.gguf`, HuggingFace SafeTensors directories, and Ollama manifests (`nvfp4` / `mxfp8` / GGUF) for supported model architectures.
  - **Embedded Metal MLX Kernels**: Native `MLX_NVFP4` and `MLX_MXFP8` dequantization/GEMV/MMA kernels compiled directly into the binary.
  - **Direct-I/O Expert & PLE Streaming**: Sector-aligned (4 KiB) `F_NOCACHE=1` direct-I/O cache (`256 MiB`, 8 workers, single-flight prefetch coalescing) with RAM-resident PLE `.scale` (`1.19 GiB`) on supported Macs.
  - **Persistent Disk Radix, Modular & Spill KV Cache (`src/kv_disk_cache.cpp`, `src/llama_engine.cpp`)**: Prefix-keyed KV states persisted across server restarts, Winnowing content-defined modular KV chunks (`<fp>_mod_<hash>_<len>.kvcache` with a `'PHCB'` metadata footer, excluded from prefix lookup) composed via RoPE position shifting and selective boundary + high-KV-deviation recomputation on standard (non-hybrid, non-recurrent) Transformer KV caches, and active long-context KV spill storage (`--kv-spill-dir`, `--kv-spill-max-mib`) with exact-match guard on hybrid/recurrent models (`!supports_partial_seq_rm_`).
  - **Live KV Streaming, Dynamic KV Growth & Hadamard Q4 KV (`patches/llama.cpp-mlx-native.patch`, `src/llama_engine.cpp`)**: Full-context KV layers beyond `--kv-resident <n>` can be placed in pinned host RAM (`CUDA_Host` on discrete CUDA) and streamed during attention via a 2-slot ping-pong VRAM staging ring and async PCIe H2D/D2H DMA (`--kv-streaming`, `--kv-resident <n>`), with a synchronous fallback on backends without multi-stream events. Dynamic KV growth (`--kv-grow`, `--kv-grow-init <n>`) starts with a compact 256-aligned allocation and expands monotonically on demand via `llama_context_kv_grow()`. Hadamard-rotated Q4 KV (`--kv-hadamard` / `--no-kv-hadamard`, or `--cache-type-k/v hq4_0`) keeps rotation tensors on the layer's compute device even when KV layers live in host RAM and supports 32-element blocks when forced on.
  - **Sensitivity-Based Mixed-Precision Quantization & Imatrix (`include/phollama/imatrix.hpp`, `src/imatrix.cpp`, `src/safetensors_gguf.cpp`, `src/llama_engine.cpp`)**: Supports external GGUF imatrix (`.in_sum2`/`.counts`), legacy `.dat`, and `.phsp.json` sensitivity profiles (`--imatrix`, `--no-imatrix`, `--imatrix-auto-fetch`, `--sensitivity-profile`), with built-in profiles for `qwen4-35b-a3b`, `deepseek-v4.1-flash`, `nemochonk-nano-95b-a7b`, `qwen3-moe`, and `generic-moe`. Uses a strictly convex rate-distortion knapsack allocator (`--moe-quant mixed --moe-bpw <float>`) across depth, projection role (`down_proj` vs `gate`/`up`), full-attention vs linear-attention layer flags, and calibrated channel variance. Passes per-expert and shared imatrix slices through both `QuantizeMoeExperts`/`QuantizeDense` and `ExternalMoeMxfp4` (`llama-moe-cache.cpp`), using bounded column-RMS fallback when `ggml_quantize_requires_imatrix` has no external calibration, and folds the 64-bit imatrix fingerprint into `.phdc` and `PHMC0002` cache keys. Provides native `Phollama imatrix` (`LlamaEngine::collect_imatrix_to_gguf`) to collect activation statistics directly into GGUF imatrix files and `Phollama ppl` (`LlamaEngine::evaluate_perplexity`) to measure held-out perplexity, full-vocabulary KL divergence (`PHLG0001` reference logits), and top-1 match rate.
  - **Adaptive Speculative Decoding & Sampling Safeguards**: Combines Multi-Token Prediction (MTP) and O(1) N-gram speculative drafting, reads GGUF `general.sampling.penalty_present` / `penalty_freq` metadata, and applies anti-loop defaults (`repeat_penalty=1.05`, `presence_penalty=0.6`, `min_p=0.05`) on low-bit MoE quantizations when model defaults leave penalties disabled.
  - **Discrete GPU Async PCIe H2D DMA & MoE Streaming (`llama-moe-cache.cpp`, `src/llama_engine.cpp`)**: On non-Apple discrete GPUs (NVIDIA CUDA), `--cpu-moe` / `--n-cpu-moe` experts reside in pinned host RAM (`CUDA_Host`, bounded by `--moe-arena-pin-gib` with automatic pageable fallback) and stream over a dedicated async PCIe H2D backend (`h2d_backend`) using ping-pong pinned staging buffers, double-buffered layer-major prefill overlap events, and a double-buffered VRAM prefetch ring (`vram_pred_buf[2]`).
  - **Vision, Multi-GPU, Co-activation & Backends**: Optional `libmtmd` multimodal vision projector support (`--mmproj`, `--vision auto|on|off|gpu|cpu`, `--image-min-tokens`, `--image-max-tokens`), multi-GPU splitting (`--gpus`, `--layer-split`, `--split-mode`, `--main-gpu`, `--tensor-split`, `--peer-device` enabling P2P/NVLink, `--pipeline-windows` configuring scheduler copy windows up to 8), disaggregated prefill/decode execution (`--prefill-gpu`, `--decode-gpu` with KV/recurrent state transfer and single-GPU fallback), hot-path MoE co-activation tracking and cross-layer prefetch/seeding (`.phca` via `llama_set_moe_coactivation_callbacks`, `--moe-adapt-mid` adaptive mid-occupancy swap/bias tuning, `--moe-arena-pin-gib` pinned RAM arena cap, `--prefill-skip-tail-layers` ingestion-only tail-layer MoE bypass clamped to 25%), Linux `io_uring` batched reads integrated into `moe_cache_reader::upload()` (`PHMC0002` hits) and `src/moe_coactivation.cpp` with `pread` fallback, and build-time support for Metal (macOS), CUDA (Linux x86-64/aarch64, Windows), AMD ROCm/HIP (`PHOLLAMA_ENABLE_HIP`), Intel Arc SYCL (`PHOLLAMA_ENABLE_SYCL`), and Vulkan (`PHOLLAMA_ENABLE_VULKAN`).
- **Companion Subsystems**:
  - `src/image_gen.cpp`: safe subprocess image generation backend (`POST /v1/images/generations`, `GET /v1/artifacts/<name>`).
  - `src/sessions.cpp`: atomic disk-backed JSON chat sessions and branching (`/v1/sessions`, `/v1/sessions/<id>/branch`).
  - `src/skills.cpp`: `SKILL.md` frontmatter discovery and keyword routing (`/v1/skills`, `/v1/skills/match`).
  - `src/mcp_server.cpp`: built-in stdio JSON-RPC 2.0 MCP server (`Phollama mcp-server`).
  - `src/planner.cpp`: dry-run memory and launch estimator (`Phollama plan`, `serve --plan`).
  - `src/profiles.cpp`: saved JSON profiles (`--profile`, `--save-profile`, `--set KEY=VALUE`) and `Phollama setup` wizard.
  - `src/daemon.cpp`: background server lifecycle (`serve --daemon`, `status`, `stop`).
- **Native PHOTON Engine (`src/photon.cpp`, `src/phuf.cpp`)**:
  - Implements hierarchical multi-resolution autoregressive generation (`RecGen` and `HierGen`, Theorem A.6 equivalence) with Apple `Accelerate` AMX/BLAS and ARM NEON acceleration.

### 2. Embedded Web UI (`src/webui.cpp`)
- Served directly from `GET /`, `GET /ui`, and `GET /favicon.svg`. Local chat works offline. Remote model downloads require network access.
- Features: real-time SSE streaming chat, collapsible `<think>` reasoning accordion, image attachments, browser Web Speech dictation, disk session sync, hover-only icon message actions (Copy, Rewind with Undo, Branch, Regenerate), streaming context compaction (`/v1/compact`), 2x2 sampling controls (`Temp`, `Max Tok`, `Rep Pen`, `Pres Pen`), Markdown rendering with nested bold/italic support and copy buttons, split-pane **Live Code Preview** in a sandboxed `<iframe sandbox="allow-scripts">`, collapsible **Workspace & Deliverables** sidebar, loaded `SKILL.md` list, live `/v1/telemetry` HUD with SVG tok/s sparkline, and an interactive Coding Agent Connect modal.

### 3. Hardware Profiler & Curated Catalog (`src/catalog.cpp`)
- Cross-platform detection (macOS `sysctl`/Metal unified memory, Linux `/proc/meminfo` & GPU probes, Windows GlobalMemoryStatusEx).
- Evaluates 9 curated models (`qwen2.5-coder:0.5b` through `deepseek-r1:32b`) against available working memory (`Optimal` / `Tight` / `TooLarge`) and resolves short aliases automatically in `Phollama pull`.

### 4. Security & Observability (`src/security.cpp`, `src/server.cpp`)
- **Localhost by default**: Binds to `127.0.0.1:11435`.
- **`--access lan`**: Switches bind address to `0.0.0.0` and auto-generates a 128-bit cryptographic API key (`phk_<32 hex>`).
- **Constant-Time Auth**: All Bearer and `x-api-key` checks use `constant_time_equals()` to prevent timing side-channels.
- **DNS-Rebinding Defense**: Validates HTTP `Host` headers against the bound address/loopback aliases, returning `403 Forbidden` on mismatched hosts.
- **Strict Opt-In CORS**: No `Access-Control-Allow-Origin` header is emitted unless `--cors-origin <origin>` is explicitly configured.
- **Prometheus `/metrics`**: Exposes OpenMetrics-compatible counters and gauges for request volume, generated tokens, decode throughput, KV cache hits, MoE cache stats, MTP acceptance, and RSS memory.

### 5. Agentic Tool Runtime & Entity-Grounded Decoding (`src/grammar.cpp`, `src/tools.cpp`, `src/mcp.cpp`, `src/server.cpp`)
- **Entity-Grounded Sampler**: Combines a 256-bit bitmap `SuffixAutomaton` and `WorkspacePathTrie` inside the `llama_sampler_i` chain (`phollama_entity_grounding`) and `PhotonEngine`, preventing invalid path and edit-target tokens while enforcing JSON escape viability and premature-close protection.
- **SWAN / PASTE Speculative Execution**: `SpeculativeToolTap` feeds streamed tokens to a 2-thread background pool restricted strictly to read-only built-in and `readOnlyHint` (non-destructive) MCP tools, keeping approval-required write/shell tools outside the speculative path and invalidating caches via `mutation_epoch` on mutations.
- **Preemptible Next-Turn KV Pre-Prefill**: When a turn ends with read-only tool calls only, a background worker runs a cancelable `max_tokens = 0` prefill for the assembled next-turn history and aborts immediately when any foreground generation arrives.

### 6. Live Reasoning & KV Control Subsystems (F4, F5, F6, F7, F9)
- **Live `<think>` Hot-Splice (F4)**: Active SSE streams register a `LiveRequestControl` queue keyed by `X-Request-Id`. `POST /v1/interject` appends `format_live_interjection`-wrapped user override tokens (unless `"raw": true`), interrupts speculative multi-token draft verification on pending entries, and drains them at the next decode step boundary without dropping the HTTP stream or recomputing existing KV entries. `ThinkGatedGrammarCtx` keeps lazy GBNF tool grammars inactive inside `<think>` so thinking text never prematurely triggers constrained decoding, and `think_closed` enforcement is synchronized across `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/api/chat`, and all three engines (`LlamaEngine`, `PhotonEngine`, `FusionEngine`).
- **Idle KVzip & File Watcher Daemon (F5)**: Runs on the scheduler thread only during idle windows (`--idle-grace-ms`) with single-step preemption on foreground arrival. `compress_llama_seq_state_kvzip` combines RoPE-invariant K/V L2 norms (rank-1 `norm_k * norm_v`), global Value-centroid rarity, local Key distinctiveness, and bilateral subword-span smoothing (with optional reconstruction-probe Value cosine salience and atomic external entity span scores), persists compressed blobs with a `'PHKZ'` footer in `src/kv_disk_cache.cpp`, and allows logical prompt admission up to `4x` `--ctx-size` when compressed physical KV cells fit inside the slot budget. Paired with `WorkspaceFileWatcher` (`FSEvents` on macOS, `inotify` on Linux).
- **Incremental Code / LSP Rollback (F6)**: `src/code_verifier.cpp` pairs `CodeVerifier` (compiler subprocesses with `poll` timeout and optional persistent stdio JSON-RPC 2.0 `LspStdioClient`) with `IncrementalCodeStreamVerifier`, tracking exact raw byte offsets to align `InTurnRewindController` checkpoints even under stop-sequence holdback. `IncrementalCodeStreamVerifier` honors `prompt_opens_think` so illustrative code fences inside `<think>` are skipped even when the chat template opens `<think>`, and emits `format_actionable_diagnostic` hints on both post-fence and pre-fence rewinds.
- **Git-Style KV Branches (F7)**: Reserves unified-KV sequence IDs for zero-copy `llama_memory_seq_cp` forks, supporting `rewind`, `squash-merge` (discarding intermediate KV cells and appending summary tokens directly at the parent cursor), and explicit deletion. Wired into `connect.cpp` capabilities and `fusion.cpp` MoA cleanup.
- **Continuous Concept Space Soft Thinking (F9)**: Inside `<think>`, `LlamaEngine` executes an embedding-only `SoftThinkingDecode` batch fed with `sum_i p_i * e_i` (via `llama_model_get_tok_embd_rows`) and `PhotonEngine` mixes embeddings natively, switching back to discrete tokens on Cold-Stop entropy convergence or `</think>`. Radix snapshots truncate before the first soft step.
