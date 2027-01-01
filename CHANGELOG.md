# Changelog

All notable changes to Phollama are documented in this file.

## [0.19.8] - 2027-01-02

Phollama `v0.19.8` introduces **`prefill_swap` B3 decode-only MoE cache reclaim**, **fused adaptive L1 tie-break MoE Cache Routing** across all 4 layers (`Engine/API`, `Desktop App`, `Web UI`, `CLI/TUI`), **Metal FP32 Design C2 K-quant MoE kernels** with DFlash2 bucket calibration and draft-tree L1 miss bounding, and **byte-for-byte official Qwen4 `chat_template` parity** with unified thinking-budget rewriting across every inference path.

### Fixes & Improvements

- **`prefill_swap` B3 Reclaim & Fused Adaptive MoE Cache Routing (`include/phollama/{engine,planner,registry,safetensors_gguf,storage_config,telemetry}.hpp`, `src/{llama_engine,main,planner,profiles,registry,server,storage_config,telemetry,tui,webui}.cpp`, `desktop/src/server_launcher.cpp`, `patches/llama.cpp-mlx-native.patch`)**:
  - Reclaims decode-only MoE cache banks during `decode_layer_major()` prefill and restores them for decode, freeing UMA headroom for long-prompt prefill without shrinking decode L1 residency.
  - Added fused adaptive L1 tie-break MoE Cache Routing (`--moe-cache-bias <0..5>`, default `0.30`, disable with `--no-moe-cache-bias`), wired end-to-end across Engine/API (`GET/POST /v1/engine/config` `moe_cache_routing`), Desktop App smoke test, Web UI (`moeCacheRoutingSelect`), and CLI/TUI.
  - Restored adaptive L1 tie-break routing and EMA updates across `n_tokens >= 1 && n_tokens <= max_verify_batch` when `!low_l1_spec_verify`, fixing disabled NextN MTP and high-L1 32GB tie-break routing.
- **Metal FP32 Design C2 K-Quant MoE Kernels, DFlash2 Calibration & UMA Reserve Fixes (`include/phollama/llama_engine.hpp`, `src/{llama_engine,safetensors_gguf}.cpp`, `patches/llama.cpp-mlx-native.patch`, `tests/test_all.cpp`)**:
  - Added Metal FP32 Design C2 `Q4_K`/`Q5_K`/`Q6_K` MoE kernels with `[MetalMoeKqC2Parity]` unit test coverage.
  - Added layer-major prefill support across `qwen4exp`/`qwen3moe`/`qwen35moe`/`qwen3next`, DFlash2 bucket-4/bucket-8 calibration, draft-tree L1 miss bounding (`dspark_p_min_ = 0.30f` under offloaded MoE cache), UMA GGUF `pred_prefetch` disable, and `rs_replay` / lazy NextN MTP UMA reserve fixes.
- **Official Qwen4 `chat_template` Parity Across All 4 Layers (`include/phollama/model_chat_profile.hpp`, `src/models/{chat_profile,qwen_chat}.cpp`, `src/{chat,engine,fusion,main,server,session_runner}.cpp`, `tests/test_all.cpp`)**:
  - Fixed `"Hello"` with Tools returning empty final content after `<think>` by implementing `Qwen4ExpChatProfile` matching Qwen4's official Jinja `tokenizer.chat_template` (`Reasoning effort is set to high/low/off.`, tool block merge, compact `</tool_call><tool_call>` history formatting, and `<|im_start|>assistant\n<think>` prompt).
  - Centralized `apply_thinking_budget_to_formatted_prompt` and leading-newline `<think>` stream splitting (`InThinkLeadingNl` / `ThinkStreamSplitter`) across `server.cpp`, `session_runner.cpp`, `chat.cpp`, `engine.cpp`, `fusion.cpp`, and `main.cpp`, verified by `[Qwen4OfficialChatTemplateParity]`.
- **Regression Gate & Verified Apple M1 Pro 32GB Results (`scripts/bench-16g-gate.py`, `scripts/bench-nvme-gate.py`, `docs/BENCHMARKS.md`)**:
  - Added anti-fraud 16GB/32GB cold interleaved gate (`scripts/bench-16g-gate.py` vs clean `f2bf669`) and raised `bench-nvme-gate.py` `max_tokens` to `8192`.
  - `bench-16g-gate.py` (`VERDICT: PASS`, 7/7 cases): `32g_default_chat` `25.61 -> 26.74 tok/s`, `32g_default_code` `34.94 -> 36.33 tok/s`, `32g_default_longpf` `10,793.1 -> 10,747.5 ms`, `16g_n1` `15.09 -> 16.10 tok/s`, `16g_df2_chat` `21.39 -> 26.96 tok/s`, `16g_df2_code` `24.40 -> 31.73 tok/s`, `16g_longpf_df2` `11,072.6 -> 10,755.0 ms`.
  - `bench-nvme-gate.py` (`VERDICT: PASS`, `Swap +0`): `chat` `22.82 tok/s` (`MTP 46.8%`, `14.20 / 17.61 GiB`), `agent` `25.42 tok/s` (`MTP 51.6%`, `14.75 / 18.12 GiB`).
  - Cold 3-turn `serve --tui` + `chat` (`max_tokens=8192`, `Swap +0`): `24.36 / 23.68 / 32.50 tok/s` (avg **`26.85 tok/s`**, `spec 30.7% / 33.5% / 48.8%`, `15.72 / 18.90 GiB`); `PhollamaDesktop.app` (`serve --desktop` + Tools, `Swap +0`): `23.90 tok/s` (`DFlash2 32.5%`, `14.62 / 18.24 GiB`, `finish_reason=stop`).

## [0.19.7] - 2026-12-31

Phollama `v0.19.7` accelerates standalone **4-bit MoE Direct-I/O NVMe streaming** (zero CLI flags, empty `HOME`, zero external draft models) with **Two-Pass UMA Async GPU/NVMe Overlap**, **256 KiB decode piece striping**, **NVMe-VKV layer-major prefill with L1 pre-seeding**, and **built-in NextN MTP coexistence** under `128K` `NVMe-VKV`, achieving `1.95x` to `2.67x` faster decode and up to `3.27x` faster coding-agent prefill over `v0.19.6` on Apple M1 Pro 32GB internal NVMe with `Swap +0`.

### Fixes & Improvements

- **Two-Pass UMA Async GPU/NVMe Overlap & 256 KiB Direct-I/O Striping (`patches/llama.cpp-mlx-native.patch`, `src/llama_engine.cpp`, `include/phollama/llama_engine.hpp`)**:
  - Allocated a second host slot-map (`slot_map_miss`) per cached layer so Split A executes L1-hit routed experts and the Shared Expert (`ffn_shexp`) on the Metal GPU concurrently while background worker threads `pread` missed experts (`F_NOCACHE=1` Direct I/O) into disjoint UMA cache/scratch slots, followed by a sync-free Split B (`wait_uma_async` + async blit without `ggml_backend_synchronize`), enabled even when `use_gpu_scratch=true` on Apple Silicon.
  - Added adaptive `256 KiB` sub-chunk striping (`moe_cache_reader::prepare_uma_pieces`) for `<= 16 MiB` GGUF Direct-I/O decode batches with elevator-sorted file offsets to saturate `QD=9..12` across 12 NVMe worker threads, while keeping `2 MiB` pieces for large layer-major prefills.
  - Added Metal 4-row SIMD `mul_mv_id` dispatch improvements for `Q4_K`/`Q5_K`/`Q6_K`.
- **NVMe-VKV Layer-Major Prefill & L1 Pre-Seeding (`patches/llama.cpp-mlx-native.patch`, `src/llama_engine.cpp`)**:
  - Enabled `decode_layer_major` prefill under `NVMe-VKV` (`n_batch` up to `8192` inside `16384`/`8192` VKV hot-token prefill windows) and marked `selected_experts` as a graph output (`GGML_TENSOR_FLAG_OUTPUT`) in `use_stationary` mode so `ggml-alloc` preserves router IDs for zero-extra-I/O `seed_layer_from_stationary` L1 pre-seeding.
- **Built-In NextN MTP Coexistence & Smart-Load Auto-Tuning (`src/safetensors_gguf.cpp`, `src/llama_engine.cpp`, `src/main.cpp`, `src/registry.cpp`, `include/phollama/safetensors_gguf.hpp`, `tests/test_all.cpp`)**:
  - Kept built-in NextN MTP (`blk.40`) GPU-resident under `--cpu-moe` on `qwen4exp` (`>= 16 GiB` RAM) and bounded `mtp_ctx_` per-slot KV windows to `min(base_slot_ctx, 32768)` under `NVMe-VKV`, enabling self-speculative decoding out of the box with zero external `DFlash2` draft model.
  - Upgraded `probe_model_uncached_read_mbps` to `QD=4` `1 MiB` `F_NOCACHE=1` probing; on fast NVMe (`>= 450 MB/s`), preserves exact router selection (skipping `--moe-cache-aware`) and sets `moe_cache_cpu_share = 0.0f` when `moe_cache_mib >= 4096`.
  - Refined zero-swap macOS UMA fit budgeting in `safetensors_gguf.cpp` to account for PLE, OS, KV, and compute reserves.
- **Verified Apple M1 Pro 32GB Internal NVMe Results (Standalone `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL` `34.09 GiB`, Empty `HOME`, Zero CLI Flags, `Swap +0`, vs `v0.19.6` `2649bd4`)**:
  - `32 GiB` default chat (`31` prompt / `191` gen tok): `12.58` to `24.55 tok/s` (`1.95x`, MTP `51.0%`), NVMe decode avg `857.1` to `1,354.4 MB/s` (peak `2,231.9` to `2,522.2 MB/s`), `Process Mem 16.48 GiB`, `RSS 19.49 GiB`.
  - `24 GiB` cap chat (`PHOLLAMA_UMA_CAP_MIB=24576`): `10.90` to `25.16 tok/s` (`2.31x`, MTP `51.0%`), NVMe decode avg `768.0` to `1,470.0 MB/s` (peak `2,295.7` to `2,586.6 MB/s`), `Process Mem 12.84 GiB`, `RSS 16.25 GiB`.
  - `18 GiB` cap chat (`PHOLLAMA_UMA_CAP_MIB=18432`): `9.73` to `22.03 tok/s` (`2.26x`, MTP `51.0%`), NVMe decode avg `604.1` to `1,720.8 MB/s` (peak `1,942.3` to `2,488.0 MB/s`), `Process Mem 8.63 GiB`, `RSS 12.04 GiB`.
  - `32 GiB` coding-agent (`7,366` prompt / `191` gen tok): decode `8.93` to `23.81 tok/s` (`2.67x`, MTP `45.7%`), prefill `94.13` to `42.72 s` (`2.20x` faster), total SSD read `61.48` to `28.35 GB` (`-53.9%`).
  - `24 GiB` cap coding-agent (`7,366` prompt / `191` gen tok): decode `10.02` to `22.65 tok/s` (`2.26x`, MTP `45.7%`), prefill `133.91` to `40.95 s` (`3.27x` faster), total SSD read `247.22` to `31.71 GB` (`-87.2%`).
- **Pre-Release Stability & Cross-Platform UMA Zero-Swap Safety (`include/phollama/safetensors_gguf.hpp`, `src/safetensors_gguf.cpp`, `src/llama_engine.cpp`, `src/main.cpp`, `src/registry.cpp`, `patches/llama.cpp-mlx-native.patch`, `scripts/bench-nvme-gate.py`, `tests/test_all.cpp`)**:
  - Fixed Windows two-pass UMA build stubs and UTF-16 uncached read probe alignment, abort deadlock in `moe_cache_reader::finish_uma_pieces`, stale `slot_map_miss` fallback corruption, two-pass L2 RAM cache slot leaks, `--no-moe-cache-aware` NVMe probe skipping, and discrete-GPU/multi-slot `kv_virtual_hot_tokens` over-allocation.
  - Fixed macOS `query_system_ram_bytes()` overcounting inactive anonymous pages (`compute_macos_available_ram_bytes`) and generalized the zero-swap UMA MoE safety clamp (`compute_uma_moe_cache_safe_cap_bytes`) with dynamic `decode_layer_major` prefill buffer reservation (`llama_model_max_host_moe_layer_bytes`) across macOS, Windows, and Linux UMA/APU/iGPU systems.
  - Added fixed NVMe MoE chat + coding-agent gate benchmark script (`scripts/bench-nvme-gate.py`).
- **Demo Scripts & Docs Sync (`scripts/demo/webui.mjs`, `scripts/demo/config-qwen4-nvme-moe-v0.19.7.json`, `docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md`, `docs/{en,ja,zh-CN}/model-settings.md`)**:
  - Added `v0.19.6` vs `v0.19.7` cold NVMe Web UI comparison recording config, per-server isolated `HOME`, cold GGUF inode refresh, live `SSD Read MB/s` telemetry badges, and `object-fit: contain` cursor mapping.
  - Fixed duplicate `tpsLeft`/`tpsRight` declaration in `buildCompareWebuiCompositorHtml`.

## [0.19.6] - 2026-12-30

Phollama `v0.19.6` extends **NVMe-VKV asynchronous decode prefetch** to multi-sequence execution (`--parallel 2..16`), unifies VKV session ownership and lifecycle management, wires **Concurrent Slots** parity across Engine/API, Desktop App, Web UI, and CLI/TUI, aligns CUDA multi-slice FlashAttention Stream-K blocks and forward `ssm_conv` tree-verification tap order, and enables **Auto Answer Room** by default.

### Fixes & Improvements

- **Multi-Sequence NVMe-VKV Asynchronous Decode Prefetch & Concurrent Slots Parity (`include/phollama/vkv_decode_scheduler.hpp`, `include/phollama/nvme_kv_store.hpp`, `src/nvme_kv_store.cpp`, `src/llama_engine.cpp`, `src/safetensors_gguf.cpp`, `src/server.cpp`, `src/webui.cpp`, `src/tui.cpp`, `patches/llama.cpp-mlx-native.patch`)**:
  - Unified VKV sequence ownership under `VkvSessionManager` with RAII `VkvSnapshotHandle` lifetime management, header-only two-pass `VkvDecodeScheduler` decode phasing (eliminating idle-slot pollution and zero-overlap stalls), disjoint per-sequence Region A slabs, persistent thread-local sliding-window Linux `io_uring` (`QD=64`) with safe submit/error handling, batched `score_qsa_index_multi_layer`, and bounded `VkvWorkerPool` scaling while preserving the macOS `batch=1` GCD `QOS_CLASS_USER_INITIATED` fast path.
  - Added full Concurrent Slots (`--parallel` / `n_parallel`, up to 8 slots in Web UI/TUI) parity including dynamic UMA KV reservation, multi-slot `HybridRadix` scaling, KV Cache HUD control consolidation, and `v_trans` / `n_ubatch > 1024` / `seq_keep` / `seq_rm(-1)` / `state_read_meta(-1)` safety fixes.
  - Verified on GCP `g2-standard-32` (`NVIDIA L4 24 GiB + 375 GB Local NVMe`, `O_DIRECT` + `io_uring QD=64`, `UD-Q2_K_XL`): `248.3K x 4` (`993K` independent context, `j=1.0`, `4/4` CoW hits) improved Turn 1 from `30.80` to `72.78 tok/s` (`2.36x`, client `89.88 tok/s`, p95 `141.50 -> 49.91 ms`, `-64.7%`) and Turn 2 from `31.12` to `70.20 tok/s` (`2.26x`, client `91.16 tok/s`, p95 `147.86 -> 52.41 ms`, `>80 ms = 0`), with `64/64` passkeys, `leaked = 0`, `371.88 MiB` GPU KV, and `Swap +0.0 MiB`; `248.3K x 2` (`j=1.0`) improved `1.95x` to `2.04x` (`53.25 / 57.05 tok/s`, `32/32` passkeys).
  - Verified zero regression on GCP `g2-standard-16` same-VM head-to-head vs `v0.19.5` (`26b0cd8`): beat `v0.19.5` on `7/7` turns (`+1.1%` to `+10.6%` server `tok/s`, `avg_bg_ms` `-16.6%` to `-19.1%`, `avg_wait_ms` `-91.6%` to `-92.1%`).
  - Verified on Apple M1 Pro 32GB `PhollamaDesktop.app` (`serve --desktop`): `40.8K / 41.0K` `batch=1` `+22.6% / +26.9%` (`26.19 / 27.70 tok/s`), `24.1K x 2` `batch=2` `+27.4% / +41.2%` (`41.47 / 43.03 tok/s`), `16.0K x 4` `batch=4` `+15.3% / +17.3%` (`44.27 / 43.25 tok/s`), and symmetric `41K` ABBA parity vs `main` (`80773de`), with `Swap +0.0 MiB`.
  - Synced `docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md` (Section 8), and `docs/{en,ja,zh-CN}/{model-settings,usage}.md`.
- **CUDA Multi-Slice Tree Verification & Forward `ssm_conv` Tap Alignment (`patches/llama.cpp-mlx-native.patch`, `tests/test_all.cpp`, `tests/test_nvme_vkv_main.cpp`)**:
  - Aligned CUDA FlashAttention Stream-K block counts to `Q->ne[3]` so no block crosses sequence boundaries, achieving bit-for-bit `0 ULP` Horton-Strahler slice-invariance on NVIDIA L4 (`[GpuFlashAttnKvRowsSliceInvarianceParity] max_perm_diff=0`, `[Qwen4ExpVerifyTreeParity] min_cos=1, max_logit_diff=0`).
  - Unified tree `ggml_ssm_conv_ext` forward tap accumulation order across CUDA, Metal, and CPU, guarded tree conv fusion and per-node QSA row selection, and replaced standalone dummy model checks with production `VkvSessionManager` + `VkvDecodeScheduler` tests (`B=1..8`).
- **Default Auto Answer Room, Hybrid Radix Protection & Web UI Polish (`src/llama_engine.cpp`, `src/server.cpp`, `src/webui.cpp`, `src/chat.cpp`, `src/fusion.cpp`, `src/main.cpp`)**:
  - Enabled Auto Answer Room (`25%` thinking budget reserve) by default across Engine, API, Desktop App, Web UI, and CLI (`--no-answer-room` to opt out).
  - Deduplicated redundant post-`<think>` `HybridRadix` snapshots and protected queued sibling prefixes from eviction.
  - Hydrated existing sessions on Web UI startup, replaced neon blue focus and selection rings with neutral monochrome borders, and added `v0.19.6` batch=4 Web UI demo video scripts (`scripts/demo/config-qwen4-vkv-batch4-l4.json`).

## [0.19.5] - 2026-12-28

Phollama `v0.19.5` adds **NVMe-VKV asynchronous decode prefetch** with GPU compute overlap and batched H2D uploads, hiding the 4-token decode refresh latency spike while preserving constant `O(1)` GPU KV VRAM (`100.94 MiB`), `Swap +0`, and 100% passkey recall.

### Fixes & Improvements

- **NVMe-VKV Asynchronous Decode Prefetch & Batched H2D (`include/phollama/nvme_kv_store.hpp`, `src/nvme_kv_store.cpp`, `src/llama_engine.cpp`, `patches/llama.cpp-mlx-native.patch`)**:
  - Overlaps the 4-token NVMe-VKV decode refresh (`score_qsa_index`, pure `VkvWorkingSetTracker::preview_refresh_with_config`, single batched multi-layer Direct-I/O read, and `Q4->Q8` repack into a contiguous staging buffer) behind fused single-token GPU decode graphs via persistent `VkvPrefetchWorker` (enabled by default; set `PHOLLAMA_VKV_ASYNC_PREFETCH=0` to force synchronous refreshes).
  - Keeps prefill (`n_tokens > 1`) and the first generated decode token (`vkv_decode_age == 0`) on the synchronous 0-staleness path, while subsequent decode steps run without mid-graph splits or `ggml_backend_synchronize`, capturing `indexer_q` into a ~20 KiB persistent GPU buffer (`vkv_q_cap_groups`) and committing all 10 layers via batched H2D `ggml_backend_tensor_set_n` (2 calls total), preserving constant `O(1)` GPU KV VRAM (`100.94 MiB`).
  - Enforces monotonic `vkv_epoch` validation, RAII `active_blk_reads_` read pinning (lock-free against concurrent `append_block_*`), and cancel-and-drain barriers across all lifecycle mutations (`clear`, `seq_rm`, `seq_cp`, `seq_keep`, `seq_add`, `seq_div`, `state_write`, `state_read`, `state_drop`, `set_vkv_callbacks(nullptr)`, destructor, `commit_verify_tree_path`, `HybridRadixEntry` snapshot/restore, and `vkv_evict_if_needed` on slot allocation).
  - Fixed Linux `liburing 2.1` compatibility (Ubuntu 22.04) by using `io_uring_sqe_set_data` / `io_uring_cqe_get_data` with `uintptr_t`.
- **Formal Checks, Tests & Benchmarks (`tests/test_nvme_vkv_main.cpp`, `tests/test_nvme_vkv.inc`, `docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md`, `docs/{en,ja,zh-CN}/model-settings.md`)**:
  - Added `[VkvAsyncPrefetchModelCheck]` (820-state bounded BFS model check), `[VkvAsyncPrefetchParity]`, `[VkvAsyncPrefetchLifecycleRaces]`, and `[VkvAsyncPrefetchConcurrentAppend]`.
  - Verified on GCP `g2-standard-16` (NVIDIA L4 24 GiB + 375 GB Local NVMe `ext4`, `O_DIRECT` + `io_uring`, `UD-Q2_K_XL` 252.3K to 253.1K tokens): `jaccard=1.0` improved Turn 1 from `27.38` to `48.53 tok/s` (`+77.2%`, ITL p95 `116.80 -> 28.53 ms`, `-75.6%`) and Turn 2 (`16/16` passkeys) from `23.53` to `46.50 tok/s` (`+97.6%`, ITL p95 `129.57 -> 26.78 ms`, `-79.3%`, zero ITLs `> 80 ms`); `jaccard=0.85` 4-turn improved `+67.5%` to `+99.6%` (`39.09` to `51.14 tok/s`, ITL p95 `-67.2%` to `-75.9%`, `8/8`, `8/8`, `16/16` passkeys), with `100.94 MiB` GPU KV and `Swap +0`.
  - Verified on Apple M1 Pro 32GB (CLI 41.4K 2-turn CoW: `+38.2%` to `+43.2%` Turn 1 decode, `-60.5%` to `-63.5%` ITL p95, `8/8` passkeys; `PhollamaDesktop.app` `--smoke-test` + 16.1K `--desktop` A/B: `28.54 -> 31.73 tok/s`, `+11.2%`, ITL p95 `-32.9%`, `6/6` passkeys).
  - Updated `docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md` (Section 7), and `docs/{en,ja,zh-CN}/model-settings.md`.

## [0.19.4] - 2026-12-28

Phollama `v0.19.4` accelerates multi-token `NVMe-VKV` QSA index scoring across macOS, Linux, and Windows with cache-tiled, `B`-packed SIMD GEMM microkernels and parallel SIMD dequantization/reduction, fixes `>32K` CoW `NVMe-VKV` prefix cache restore, and adds verified Linux CUDA 256K and Apple M1 Pro 32GB full 1M-token `NVMe-VKV` benchmarks to `docs/BENCHMARKS.md`.

### Fixes & Improvements

- **Cache-Tiled `B`-Packed `vkv_sgemm_nt` Microkernels for Linux & Windows (`include/phollama/nvme_kv_store.hpp`, `src/nvme_kv_store.cpp`)**:
  - Replaced the per-row 1x4 inner-product loop in non-Accelerate `vkv_sgemm_nt` with BLIS-style cache-tiled (`KC=256`, `NC=128`, `MC=96`), 64-byte-aligned thread-local `B`-packed 2D register-blocked microkernels (`6x16` / `4x16` / `2x16` / `1x16` runtime-dispatched AVX2+FMA on `x86_64`, `6x8` / `4x8` / `2x8` / `1x8` NEON `vfmaq_laneq_f32` on `ARM64`, plus small-`M` and scalar fallbacks), parallelized over `(M, N)` tiles via `VkvWorkerPool` with zero external BLAS dependencies while preserving macOS `PHOLLAMA_USE_ACCELERATE` (`cblas_sgemm`).
  - Eliminated GCC 13.3 `6x16` AVX2 hot-loop `(%rbp)` stack spills via `noinline` microkernels, `a0`/`a3`/`lda` SIB addressing, `VKV_RESTRICT`, and `#pragma GCC unroll 1`, speeding up `QsaScaleProbe` (`512-tok x 131072-blk`) from `636.53 ms` to `226.88 ms` portable (`2.81x`) and `224.95 ms` native (`2.83x`) on GCP `c2-standard-8` (Intel Xeon 3.10 GHz, 4 physical cores / 8 threads, GCC 13.3.0), while maintaining zero non-dispatched AVX/AVX2/FMA instructions under `PHOLLAMA_PORTABLE_BUILD=ON`.
- **Parallel Multi-Token QSA Scoring & `>32K` CoW VKV Restore (`include/phollama/nvme_kv_store.hpp`, `src/nvme_kv_store.cpp`, `src/llama_engine.cpp`)**:
  - Added SIMD (ARM NEON / x86_64 AVX2) `vkv_dequantize_q8_0` with 8-way parallel dequantization and L2-tiled parallel SIMD min-heap reduction in `NvmeKvStore::score_qsa_index` (preserving exact `pid` tie-breaking parity), amortized disk-floor checks across 64 blocks, and added explicit geometric `phys_qsa_q8_` reserve in `write_block_record_locked`.
  - Fixed `has_dflash_draft_mem` in `src/llama_engine.cpp` so prompts exceeding `draft_n_ctx_per_slot_` (32K) reuse `HybridRadix` CoW VKV snapshots, fixed `<think>` chunk-boundary checkpoint splits (`idx <= sl.prompt_cursor + take`), and guarded `active_ckpt_prefix` capture with `!kv_virtual_active_`.
- **Tests & Benchmarks (`tests/test_nvme_vkv_main.cpp`, `docs/BENCHMARKS.md`, `CHANGELOG.md`)**:
  - Added `[VkvSgemmNtParity]` (191 cases covering `K=0`, guard canaries, non-multiple `M`/`N`/`K` tails, and parallel tile splits, `max_err < 1e-4`), bit-exact `vkv_dequantize_q8_0` parity, `[MultiChunkMultiTokTieBreak]` (5,000 blocks, 32 tokens), and informational `[QsaScaleProbe]`.
  - Added Linux CUDA + hardware NVMe `O_DIRECT` + `io_uring` 256K `NVMe-VKV` benchmarks (Section 5) and Apple M1 Pro 32GB Unified Memory + External USB SSD + Local NVMe cache full `1,009,210`-token 2-turn `NVMe-VKV` benchmark (Section 6: `100.94 MiB` GPU KV, `9.96 GiB` NVMe, `14.16 GiB` peak RSS, `Swap +0`, `3/3` verbatim passkeys, `18.44 tok/s` decode, Turn 2 `1.81 s` client TTFT) to `docs/BENCHMARKS.md`, and clarified `v0.19.0` `NVMe-VKV` `O(1)` GPU VRAM vs `O(N)` NVMe paging wording.

## [0.19.3] - 2026-12-28

Phollama `v0.19.3` fixes the auto-tuner to evaluate discrete GPU free VRAM rather than host RAM alone, adds Linux `/proc/meminfo` `MemAvailable` parsing, and restores Windows `GlobalMemoryStatusEx` RAM detection across Engine/API, Desktop App, Web UI, and CLI/TUI.

### Fixes & Improvements

- **Discrete GPU VRAM-Aware Auto-Tuner (`include/phollama/safetensors_gguf.hpp`, `src/llama_engine.cpp`, `src/safetensors_gguf.cpp`, `src/registry.cpp`, `src/main.cpp`)**:
  - Added `query_discrete_gpu_memory()` across CUDA, ROCm/HIP, Vulkan, and SYCL (excluding Apple Metal UMA, integrated `GGML_BACKEND_DEVICE_TYPE_IGPU`, `GGML_CUDA_ENABLE_UNIFIED_MEMORY`, and AMD Ryzen AI Max / Strix Halo APUs, and respecting `--gpu-layers 0`, `--gpus`, `--split-mode none`, `--prefill-gpu`/`--decode-gpu`, and `--peer-device`).
  - Updated `apply_smart_load_defaults()` so models whose weights, KV cache, and compute headroom fit in discrete GPU free VRAM stay fully GPU-resident without auto-enabling `--cpu-moe` or `--moe-cache-mib` (stepping down auto `--ctx-size` if needed before giving up GPU residency), fixing the default-launch Desktop App and CLI regression on discrete 24 GB GPUs (such as NVIDIA L4).
  - Sized `--moe-cache-mib` against remaining discrete GPU free VRAM when MoE models exceed VRAM, and preserved exact UMA behavior on Apple Silicon and APU systems.
- **Cross-Platform Host RAM Detection (`src/safetensors_gguf.cpp`)**:
  - Updated Linux `query_system_ram_bytes()` to parse `/proc/meminfo` `MemAvailable` via `parse_proc_meminfo_bytes()` (with `MemFree + Buffers + Cached + SReclaimable` fallback) instead of `sysconf(_SC_AVPHYS_PAGES)` (`MemFree`), preventing warm OS page caches from collapsing auto-tuner budgets.
  - Implemented Windows `GlobalMemoryStatusEx` RAM reporting in `query_system_ram_bytes()`, restoring auto-tuner functionality on Windows.
- **Hardware Detection, Planner, Docs & Tests (`src/catalog.cpp`, `src/planner.cpp`, `docs/{en,ja,zh-CN}/model-settings.md`, `docs/BENCHMARKS.md`, `tests/test_all.cpp`)**:
  - Populated discrete GPU VRAM, device name, and backend flags in `detect_hardware()` for Linux and Windows (`Phollama doctor`, Desktop setup wizard, Web UI `/v1/setup/status`), and aligned `compute_launch_plan()` VRAM fit and MoE cache estimates.
  - Added `[SmartLoadDiscreteGpuAndMeminfo]` regression coverage, synced `model-settings.md` across English/Japanese/Simplified Chinese, and removed the invalid L4 NVMe-VKV benchmark section from `docs/BENCHMARKS.md`.

## [0.19.2] - 2026-12-28

Phollama `v0.19.2` closes the remaining cross-platform `NVMe-VKV` SIMD, thread-pool, async I/O, and Linux `io_uring` parity gaps across macOS, Linux, and Windows, adds `[SimdScoringAndRepackParity]` regression tests, and records verified Linux CUDA + hardware NVMe long-context benchmarks in `docs/BENCHMARKS.md`.

### Fixes & Improvements

- **Cross-Platform `NVMe-VKV` SIMD & Worker-Pool Parity (`include/phollama/nvme_kv_store.hpp`, `src/nvme_kv_store.cpp`)**:
  - Added runtime CPUID/XGETBV-dispatched AVX2+FMA single-token QSA scoring (`vkv_score_qsa_single_range_avx2_fma`) and parallel SIMD multi-token GEMM (`vkv_sgemm_nt`) on `x86_64` with safe portable scalar fallback under `PHOLLAMA_PORTABLE_BUILD=ON`.
  - Added `x86_64` SSE2 `Q4->Q8` repack (`vkv_repack_q4_0_to_q8_0`) matching ARM64 NEON.
  - Added persistent RAII `VkvWorkerPool` replacing per-call `std::thread` spawns on Linux and Windows.
  - Enabled Windows `.kvblk` `FILE_FLAG_OVERLAPPED` single-thread batched async QD=16 `ReadFile` (with buffered overlapped fallback) and `SetFileInformationByHandle` (`FileEndOfFileInfo`) file truncation.
- **Portable Linux `io_uring` Packaging (`CMakeLists.txt`, `.github/workflows/`, `docker/sycl-builder.Dockerfile`)**:
  - Preferred static `liburing.a` under `PHOLLAMA_PORTABLE_BUILD=ON` so portable release binaries keep `io_uring` support without adding a dynamic `liburing.so` runtime dependency.
  - Added `liburing-dev` across `linux-ci.yml`, `linux-cuda.yml`, `linux-arm64-cuda.yml`, `linux-hip.yml`, `linux-sycl.yml`, `desktop-linux.yml`, and `docker/sycl-builder.Dockerfile`.
- **Tests & Benchmarks (`tests/test_nvme_vkv_main.cpp`, `docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md`)**:
  - Added `[SimdScoringAndRepackParity]` verifying bit-exact `Q4->Q8` repack and `1-tok`/`8-tok` shift-invariant peak-normalized QSA scoring parity (`err < 1e-4`).
  - Synced `docs/ARCHITECTURE.md` and added Linux NVIDIA L4 + hardware NVMe `O_DIRECT` + static `liburing.a` long-context `NVMe-VKV` benchmarks (`2.6K` to `192K`, including `--kv-virtual-jaccard 0.99` forced cold-block churn) to `docs/BENCHMARKS.md`.

## [0.19.1] - 2026-12-28

Phollama `v0.19.1` completes cross-platform 4 KiB-aligned **Direct-I/O** for `NVMe-VKV` (`.kvblk`) across macOS, Linux, and Windows, fixes Windows Unicode path and truncation defects in `NvmeKvStore`, fixes a header-failure self-deadlock, and adds standalone cross-platform `test_nvme_vkv` coverage across CI workflows.

### Fixes & Improvements

- **Cross-Platform `NVMe-VKV` Direct-I/O (`include/phollama/nvme_kv_store.hpp`, `src/nvme_kv_store.cpp`)**:
  - Added RAII 4 KiB-aligned buffer `VkvAlignedBuffer` (`posix_memalign` on POSIX, `_aligned_malloc` on Windows) for all `.kvblk` Direct-I/O transfers (header writes, block record writes, and coalesced reads across `io_uring`, GCD `dispatch_apply_f`, and worker thread pools).
  - Enabled OS page-cache bypass on `.kvblk` across all three desktop OSes with automatic buffered fallback when unsupported by the filesystem: macOS `F_NOCACHE` + `F_RDAHEAD=0`, Linux `O_DIRECT` + `io_uring` (with `flock` acquired prior to probe), and Windows `FILE_FLAG_NO_BUFFERING`.
  - Exposed `VkvStoreStats::direct_io_active` and `NvmeKvStore::is_direct_io_active()`, added defensive 4 KiB alignment checks on Linux/Windows Direct-I/O paths, and printed `direct_io=on|off` in `LlamaEngine::format_diagnostics()`.
- **`NvmeKvStore` Correctness & Windows Unicode Support**:
  - Fixed a self-deadlock in `NvmeKvStore::open()` when header sector writes fail by introducing `close_locked()`.
  - Fixed Windows header writes previously passing raw `blk_fd_` / `idx_fd_` (`-1`) instead of `blk_fd_arg()` / `idx_fd_arg()`.
  - Added Windows `SetFilePointerEx` + `SetEndOfFile` truncation in `clear_all()` and incompatible-manifest reset.
  - Replaced `CreateFileA` and ANSI path handling with UTF-8 to UTF-16 `CreateFileW` / `path_from_utf8()` so non-ASCII and Japanese Windows user directories work end-to-end.
  - Moved Linux `flock(LOCK_EX | LOCK_NB)` acquisition ahead of the `O_DIRECT` header probe to eliminate a concurrent open race.
- **Cross-Platform Verification & CI (`tests/test_nvme_vkv_main.cpp`, `CMakeLists.txt`, `.github/workflows/`)**:
  - Added standalone cross-platform `test_nvme_vkv` covering `VkvAlignedBuffer`, all quantization formats, multi-run disjoint coalesced reads, manifest reload/reset, physical 4 KiB truncation, orphan reaping, and Unicode directory paths.
  - Wired `test_nvme_vkv` into macOS/Linux/Windows CTest, `.github/workflows/linux-ci.yml`, `.github/workflows/windows-cuda.yml` (`scripts/build-windows-cuda.ps1`), and `.github/workflows/desktop-windows.yml`.

## [0.19.0] - 2026-12-27

Phollama `v0.19.0` introduces **Tiered Virtual KV (`NVMe-VKV`)** for constant `O(1)` GPU KV VRAM on long-context workloads (backed by `O(N)` NVMe paging with quantized cold blocks and sparse/top-k selection), **CoW multi-turn VKV prefix cache restore**, and **deterministic greedy (`temperature=0`) decoding**.

### Highlights

- **Tiered Virtual KV (`NVMe-VKV`, `--kv-virtual <auto|on|off>`)**:
  - Added a 3-layer 4 KiB-aligned Direct-I/O NVMe block KV store (`PHVK0001`, `.kvblk` / `.kvidx` / `.kvman`) supporting macOS `F_NOCACHE` QD=16 coalesced `pread`, Linux `io_uring`, CoW reference counting for sequence branching, `hq4_0` / `q8_0` / `asym` cold block formats, and `DiskCacheGuard` disk-floor protection.
  - Added hybrid QSA Indexer paging (`qwen4exp`) via `llama_vkv_callbacks` and per-layer split-graph `execute_kv_stream_split`, featuring a 4x over-provisioned GPU LRU working-set cache (`VkvWorkingSetTracker`), per-layer contiguous 64-block slabs, ARM NEON direct `q_f32 * k_q8_0` scoring, zero-float `Q4->Q8` repack, shift-invariant peak-normalized multi-token QSA scoring, and a 4-token decode refresh cadence.
  - Added reversible Idle KVzip (`compress_llama_seq_state_kvzip_tiered` + `'PHVK'` footer + `recall_cold_kv_blocks_for_query`) with a 2-level hierarchical min-max box index (256-tok L1 superboxes -> 16-tok L2 leaf boxes) and live follow-up query recall for standard full-attention models.
  - Implemented region-aware `llama_kv_cache` `state_write` / `state_read` (`prefix_cell_count` + `VKVS` footer) and CoW `HybridRadixEntry` snapshot/restore so multi-turn follow-ups reuse prefilled VKV state directly.
  - Verified on Apple M1 Pro 32GB + External SSD + Local NVMe cache (`qwen4:35b-a3b`, `--fast --moe-quant q2_k`, `--kv-virtual-quant hq4_0`, `--kv-virtual-hot-tokens 512`): 110,323-token prompt with `3/3` passkey recall, continuous 1,350-section summary (`Section 0000` to `1349`, `#103` to `#23036`), `6/6` verbatim follow-up extraction, `100.94 MiB` fixed GPU KV, `21.8 tok/s` Turn 1 decode, Turn 2 TTFT `4.1 s` (`cached_tokens=110,323` vs `585 s` cold prefill), and `--ctx-size 1048576` (1M context configuration) verified at 22.8K tokens (full 1M-token prefill not yet benchmarked).
  - Exposed VKV telemetry (`vkv_enabled`, `vkv_gpu_mib`, `vkv_nvme_mib`, `vkv_cold_blocks`, `vkv_refresh_hits/misses`, `vkv_pread_ms`) through Planner, `/v1/telemetry`, Prometheus `/metrics`, `--tui`, and the Desktop App / Web UI telemetry HUD (`KV Cache` card showing `Virtual KV: On` / `Virtual KV: Off`, real GPU KV MiB on both On and Off, live active NVMe MiB/GiB, cold block count, and accurate startup `GPU`/`CPU` badge).
  - Enforced leak-proof ephemeral Virtual KV disk lifecycle: per-instance `flock`-locked ephemeral `.kvblk`/`.kvidx` files unlinked deterministically on close/unload/reload (Windows exclusive open + delete), physical truncation back to `4 KiB` in `drop_sequence()` when all blocks are freed, and automatic `NvmeKvStore::cleanup_orphaned_files()` reaping on startup (CLI & Desktop), non-persistent open, and `Virtual KV Storage` directory switch.
  - Added Desktop App / Web UI **Context & Virtual KV** controls (Context Window `Auto` to `1M`, Virtual KV `On (Auto)`/`On (Force)`/`Off`, Virtual KV Quant `hq4_0`/`q8_0`/`asym`, Virtual KV Storage `kv_virtual_dir` for internal default, external volumes, or custom path, live **Apply & Reload** shown only when modified), `GET/POST /v1/engine/config`, `AppStorageConfig` persistence for `--desktop` restarts, and O(1) smart-load KV reserve accounting so large virtual contexts do not shrink `moe_cache_mib`.
  - Enabled `128K` (`131072`) default context with `NVMe-VKV` automatically active out-of-the-box on `qwen4exp`, while keeping companion `DFlash-2` speculative decoding active alongside `NVMe-VKV` (capped at `32K` draft KV, cleanly stepping aside past `32K` while `NVMe-VKV` continues to `128K` to `1M`). Fixed `global_kv_bytes` reporting under QSA `NVMe-VKV` to report actual GPU pool bytes (`vkv_gpu_bytes_actual_`).
- **Deterministic Greedy Decoding (`temperature=0`) & VKV Correctness**:
  - Isolated greedy decode (`temperature <= 0.0`) from wall-clock timing feedback in DFlash2 (`dflash_*_ms_ema` and calibration probes) and adaptive speculative auto-pause (`spec_ema_ms_per_tok`), verified byte-for-byte repeatable across cold runs on both 22.8K (`--kv-virtual off` with DFlash2) and 110K (`--kv-virtual on` 2-turn + `.kvblk`/`.kvidx` SHA-256 parity).
  - Disabled `spec_ngram` and unused recurrent rollback states under QSA `NVMe-VKV` (matching MTP and DFlash2 isolation), fixed `mem_idx_stale` clearing before post-compute eviction with UMA `ggml_backend_sched_synchronize`, fixed the QSA `indexer_k` write-after-read race, and prevented double Walsh-Hadamard rotation when `llama.cpp` KV rotation is active.
- **CI & Build Infrastructure**:
  - Added a lightweight Linux GCC CPU build check for `Phollama` and `test_all`, reused release/staging caches, pruned old ccache entries, and tuned Windows CUDA builds.

## [0.18.1] - 2026-12-26

Phollama `v0.18.1` focuses on **Model Fusion (`think_relay` / `moa`)** stability and telemetry, **Thinking Budget** boundary sampling correctness, and **Unigram (`UGM`) / SafeTensors** model compatibility.

### Highlights

- **Model Fusion (`think_relay` & `moa`) Reliability, Telemetry & Demos**:
  - Preload the Stage 1 model at `Phollama serve` startup for `think_relay` and `moa` so the first turn starts without a cold-load stall.
  - Emit `think_closed` on Stage 1 to Stage 2 handoff, propagate live GPU layer and decode telemetry across `OrchestratedFusionEngine` and `SessionRunner`, and display active Stage 2 model loading state in the embedded Web UI.
  - Accumulate `cached_prompt_tokens`, `radix_cache_hit`, and `disk_kv_cache_hit` across orchestrated fusion stages and compute `prefill tok/s` from uncached prompt tokens only, preventing inflated prefill rates on cached multi-turn prompts.
  - Guard UTF-8 multibyte boundaries in fusion reasoning relay, JSON serialization, and streaming output.
  - Switched Web UI and TUI `Prefill` telemetry from `tok/s` to cumulative per-turn elapsed prefill duration (`last_prefill_ms`, formatted as `42 ms` below `1000 ms` and `1.24 s` at or above `1000 ms`), keeping `Prefill` and `Decode` monotonic across `OrchestratedFusionEngine` stage handoffs and model loading.
  - Fixed `KV HITS` double-counting (`+2` per Disk KV hit) by making `disk_kv_cache_hit` and `radix_cache_hit` mutually exclusive in `LlamaEngine`.
  - Added a real-time side-by-side Think Relay comparison demo (`Qwen4-35B-A3B -> LLM-jp-4.2-8B`, recorded on Apple M1 Pro 32GB + External USB SSD + Q4_0 Dense Cache) to `docs/{en,ja,zh-CN}/model-fusion.md`, and removed version labels from demo video templates and configs.
- **Thinking Budget & Sampling Stability**:
  - Reset the sampler penalty ring buffer (`"penalties"`) and introspection filter at both natural and budget-forced `</think>` boundaries so thinking-phase penalties do not bleed into the final answer.
  - Suppress stray non-EOG closing-think tokens (`close_think_token_id_`) after `</think>` has already closed.
- **Tokenizer, SafeTensors & Dense Cache (`.phdc`) Compatibility**:
  - Added SentencePiece Unigram (`UGM`) byte-fallback token support (e.g., `LLM-jp-4.2-8B-thinking`), Llama RoPE unpermute handling during SafeTensors GGUF conversion, and Harmony channel support in `think_relay`.
  - Fixed tied-weight (`token_embd.weight` / `output.weight`) handling in `.phdc` Q4_0/Q8_0 dense caching (e.g., `gemma-4-31B-it`).
- **Documentation**:
  - Unified `docs/BENCHMARKS.md` comparison tables to an engine-row layout.

## [0.18.0] - 2026-12-26

Phollama `v0.18.0` adds cross-platform native **Computer Use**, **Remote SSH host management** with detached session execution, **Metal / DFlash2** decode and scheduling optimizations, faster Desktop startup scanning, and live-streaming syntax-highlighted code blocks in the embedded Web UI.

### Highlights

- **Cross-Platform Native Computer Use (Desktop & MCP)**:
  - Added a shared native Computer Use driver across macOS, Windows, and Linux for `PhollamaDesktop`, `Phollama mcp-server`, and `Phollama connect`.
  - Improved live OS targeting, display selection, and collapsed screenshot preview cards in the Web UI.
- **Remote SSH Host Management & Detached Session Runs**:
  - Added the `Phollama remote` CLI, `--remote` support on `chat`, `top`, and `connect`, and a top-bar Local/SSH host switcher with `#remoteModal` in the Web UI.
  - Added user-space auto-bootstrap, OpenSSH `ControlMaster` loopback tunnels with reconnect watchdog, transparent `/v1/remotes*` HTTP/SSE proxying, and `0600`-permissioned `remotes.json` / `remote_tunnels.json`.
  - Added server-owned detached session execution (`/v1/sessions/<id>/{runs,events,runs/cancel,runs/approve}`) with monotonic SSE replay, 4 MiB snapshot compaction, periodic/terminal `SessionStore` checkpointing, and `ask`/`auto` tool approval.
  - Hardened daemon lifecycle with POSIX `fork + setsid + execv` `--daemon-child` (Metal XPC safe), Windows detached spawn, `0600` `daemon.json`, `status --json --include-auth`, and `POST /v1/daemon/shutdown`.
- **Metal, DFlash2 & MoE Performance**:
  - Added an online Dinkelbach `DFlash2` controller, dual-bucket `{4,8}` verify scheduler, lock-free PLE pool, and startup MMA warmup.
  - Added 4-row `MXFP4`/`NVFP4` SIMD decode, `NVFP4` `mul_mv_ext`, zero-barrier `Q5_K` `lm_head` (`NSG=1 NT=2`), 4-pass `down_exps` with `dl`-factored `IQ2`/`IQ3` `dot16`, and ARM NEON `mlx_affine4` repack.
  - Added Metal 4.1 `NAX` cooperative tensor kernels (`MLX_NVFP4`/`MLX_MXFP8`, falling back to Metal 3 on M1 Pro; physical Apple M5 runtime throughput unverified).
  - Fixed SWA `DFlash-2` prefix-cache sync across short Disk, Radix, Spill, and Modular KV prefixes.
- **Desktop Startup, Model Loading & Embedded Web UI**:
  - Accelerated startup model scanning (`256 KiB` `BufferedFileReader` GGUF header probing, metadata reuse in `ModelRegistry::scan_directory`, fast-path SafeTensors/Ollama vision probing, and skipping Ollama internal directories) and `/health` polling (`15ms` then `50ms`), reducing `PhollamaDesktop --smoke-test` from `16.377s` to `0.360s` across 12 local models.
  - Added live-streaming code blocks with syntax highlighting and a native Desktop clipboard copy bridge, and removed the permanent right gutter from the sidebar conversation list and the Wrap toggle from code block headers.
  - Added auto-quantization for large dense SafeTensors, lazy-loaded `mmproj`, filtering of companion/MTP-only drafts from primary model lists, `NemoChonk` MXFP8-scaled GGUF loading (`GGML_TYPE_MLX_MXFP8`), `IQ2_XSS -> IQ2_XXS` pull normalization, `mistral-5-nano` catalog alias, and tuned 16 GiB / 192k MoE defaults.

## [0.17.0] - 2026-12-24

Phollama `v0.17.0` introduces the native **Desktop App** across macOS, Windows, and Linux, automatic **zero-swap MoE streaming** for models larger than RAM, zero-conversion **Nemotron-H & MLX 4-bit SafeTensors** support, and prebuilt **AMD ROCm / Intel Arc SYCL / Linux ARM64 CUDA** releases.

### Highlights

- **Native Desktop App (macOS, Windows & Linux)**:
  - Lightweight native desktop shell (`WKWebView` on macOS, `WebView2` on Windows, `WebKitGTK` on Linux) that starts and stops the local server automatically.
  - Includes a 2-step **Setup Wizard** (storage drive selection + one-click model download or local model discovery), `Phollama models dir` / `models move`, an **About Phollama** window, and built-in update checks.
  - Official macOS builds are Apple Developer ID signed and notarized; Windows `.exe` and Linux `.AppImage` installers bundle CUDA 12 runtime libraries (driver-only, with automatic CPU fallback) and link `Phollama` CLI onto `PATH`.
- **Zero-Swap MoE Auto-Streaming & Companion `DFlash2` Pairing**:
  - Models whose weights exceed swap-free memory headroom (`1x-3x RAM` MoE GGUF and 4-bit MLX checkpoints, configurable via `PHOLLAMA_UMA_CAP_MIB`) automatically enable Direct-I/O expert streaming (`--cpu-moe`, `--moe-cache-mib`, `--moe-cache-aware`, `--lazy-mode on`) and attach an async Direct-I/O cache for large split-GGUF token embedding tables.
  - Automatically pairs local sibling `Qwen4-35B-A3B-DFlash2-*.gguf` draft models for speculative decoding (disable with `--no-mtp`).
- **Zero-Conversion `Nemotron-H` & MLX 4-Bit SafeTensors**:
  - Load `Nemotron-H` (`nemotron_h` / `nemotron_h_moe`) and MLX 4-bit affine SafeTensors directories directly in place without GGUF conversion, including zero-RAM per-expert SSD streaming.
- **Expanded GPU Backends & Discrete CUDA Async PCIe DMA**:
  - Official prebuilt binaries now cover **Apple Silicon Metal**, **NVIDIA CUDA 12** (`x86_64` & `aarch64`), **AMD ROCm/HIP**, and **Intel Arc SYCL**.
  - Added pinned host-to-GPU async PCIe DMA MoE streaming for 12 to 24 GB discrete NVIDIA GPUs (`--moe-arena-pin-gib`, `--moe-adapt-mid`), disaggregated `--prefill-gpu` / `--decode-gpu`, `.phca` co-activation prefetching, and Linux `io_uring` batched cache reads.

### Benchmarks (Apple M1 Pro 32GB)

Cold 3-turn English `Phollama serve --tui` + `Phollama chat` on **Apple M1 Pro 32GB Unified Memory + External USB SSD (`/Volumes/SP_SSD_1TB`) + Local NVMe cache** vs. `Magnitude 0.3.50` ([full benchmark report](https://github.com/yuuichieguchi/Phollama/blob/main/docs/BENCHMARKS.md)):

| Model | Memory Budget | Phollama v0.17.0 | Magnitude 0.3.50 | Peak RSS (v0.17.0 vs. Magnitude) |
| :--- | :--- | :---: | :---: | :---: |
| `Qwen4-35B-A3B-NVFP4` (43.9 GB) + `DFlash2` | 32 GB native | **`22.09 tok/s`** (`1.84x`) | `12.01 tok/s` | `20.25 GiB` vs. `16.05 GiB` (`Swap +0`) |
| `Qwen4-35B-A3B-NVFP4` (43.9 GB) + `DFlash2` | 16 GiB cap (`4K` / `32K` ctx) | **`15.64` / `14.78 tok/s`** (`1.50x` / `1.42x`) | `10.42 tok/s` | **`8.95` / `7.28 GiB`** vs. `16.33 GiB` |
| `Nemotron-30B-A3B` MXFP4 GGUF (17.1 GB) | 32 GB native | **`32.50 tok/s`** (`1.76x`) | `18.43 tok/s` | `19.28 GiB` vs. `19.37 GiB` (`Swap +0`) |
| `Nemotron-30B-A3B` MXFP4 GGUF (17.1 GB) | 16 GiB cap (`4K` ctx) | **`13.38 tok/s`** (`1.49x`) | `8.98 tok/s` | **`9.87 GiB`** vs. `17.84 GiB` (`Swap +0`) |
| `Nemotron-30B-A3B` MLX 4-bit SafeTensors (17.8 GB) | 32 GB / 16 GiB cap | **`45.29` / `9.07 tok/s`** | Unsupported | `21.41` / **`10.33 GiB`** |

*Note: On a shared 32 GB macOS desktop session, full-residency 17.8 GB MLX 4-bit uses `21.41 GiB RSS` and can trigger background OS swapout; set `PHOLLAMA_UMA_CAP_MIB=16384` or `--cpu-moe` to hold RSS at `10.33 GiB` without swap growth.*

### Quantization, KV Cache & Vision

- **Live KV Streaming, Dynamic Growth & Hadamard Q4 KV**: Stream long-context KV layers from pinned host RAM (`--kv-streaming`, `--kv-resident`), grow KV capacity dynamically (`--kv-grow`, `--kv-grow-init`), and quantize KV caches to Hadamard-rotated 4-bit (`--kv-hadamard`, `hq4_0`).
- **imatrix & Mixed-Precision MoE Quantization**: Load GGUF/legacy imatrix files or built-in sensitivity profiles (`--imatrix`, `--moe-quant mixed --moe-bpw`, `--sensitivity-profile`), collect calibration stats via `Phollama imatrix`, and evaluate perplexity / KL divergence via `Phollama ppl`.
- **Main-Scheduler Multimodal Vision**: Vision requests now execute inside the continuous-batching scheduler (with Prefix KV Cache, multi-slot concurrency, and speculative decoding) and load embedded SafeTensors vision weights automatically under `--vision auto|on|gpu|cpu` without a separate `--mmproj` file.

## [0.16.0] - 2026-12-22

- **Live `<think>` Interjection & KV Hot-Splice (`POST /v1/interject`, `GET /v1/requests/active`)**:
  - Added mid-stream `<think>...</think>` steering without cancelling the active SSE stream or recomputing prefix KV cache (`request_id`, `X-Request-Id` header, targeted `POST /v1/cancel`, `409 Conflict` guard after `</think>` unless `allow_outside_think` is set, lazy `<tool_call>` GBNF grammar gating inside `<think>`, and `spliced_tokens` budget accounting).
  - Updated the embedded Web UI to send live interjections from the single `#prompt` composer via `Cmd+Enter` (macOS) or `Ctrl+Enter` (Windows/Linux), rendering applied interjections chronologically as user message bubbles and reconciling any `</think>`-race note back into `#prompt`.
- **Autonomous Idle-GPU KVzip Compression & Workspace Prewarm Daemon (`POST /v1/kv/compress`, `GET /v1/kv/daemon`)**:
  - Added attention- and reconstruction-guided query-agnostic KVzip compression across F32, F16, and Q8_0 KV caches (`PHKZ` persistent metadata footers, up to `4x` extended logical context admission on compressed prefixes, `--kvzip-ratio <0.1..1.0>`, `--kvzip-min-tokens <n>`).
  - Added preemptible idle-GPU background scheduling (`--no-idle-daemon`, `--idle-grace-ms <ms>`) with OS-native workspace watching (macOS `FSEvents`, Linux `inotify`, and polling fallback) for proactive chunk tokenization and modular KV prewarming.
- **Compiler & LSP In-Turn KV Checkpoint Rollback Regeneration (`--verify-code`)**:
  - Added statement- and block-boundary KV checkpointing with background compiler checks (`clang++`/`g++ -fsyntax-only`, `clang`/`gcc`, `python3` AST, `node --check`, `tsc --noEmit`, JSON, or `--code-verifier-cmd <cmd>`) and persistent JSON-RPC 2.0 stdio LSP diagnostics (`--lsp-cmd <cmd>`).
  - Rewinds broken fenced code blocks or `write_file`/`edit_file` tool calls in-turn with diagnostic hints before broken bytes reach SSE (`verify_code`, `--max-code-rewinds <n>`), while staying muted inside `<think>...</think>` reasoning.
- **Zero-Copy Git-Style KV Context Branching & Squash-Merge API (`/v1/kv/branches`)**:
  - Added HTTP context-folding endpoints (`GET/POST /v1/kv/branches`, `POST /v1/kv/branches/fork`, `POST /v1/kv/branches/rewind`, `POST /v1/kv/branches/squash-merge`, `DELETE /v1/kv/branches/<id>`, and `X-Phollama-KV-Branch` header) for zero-copy subagent KV prefix forking, intermediate tool-log KV reclamation, and summary squash-merging without parent prefix recomputation.
- **Training-Free Soft Thinking Continuous Concept Space Reasoning (`--soft-thinking`)**:
  - Added probability-weighted top-k token embedding mixture feedback inside `<think>...</think>` across `LlamaEngine` and `PhotonEngine` with Shannon entropy Cold-Stop convergence (`soft_thinking`, `--soft-thinking-topk <1..64>`, `--soft-thinking-entropy <f>`) and automatic Radix prefix-cache truncation at the first continuous-embedding divergence point.
- **Embedded Web UI Thinking Card, Layout Stability & Action Order Polish**:
  - Collapsed Thinking panels by default with a flicker-free live ~4-line streaming tail preview during active reasoning and clean auto-collapse on completion without WebKit GPU mask repaint artifacts.
  - Stabilized horizontal layout with symmetric `scrollbar-gutter: stable both-edges` and `minmax(0, 1fr)` grid tracks, unified hover action button order across messages (`Copy`, `Branch`, then `Rewind` on user messages or `Regenerate` on the latest assistant message), added HUD Controls toggles for Soft Thinking and Verify Code, and added `Escape`/backdrop close on the Model Fusion Studio modal.
- **Cross-Platform Portability, Documentation & CLI Help**:
  - Added `g++`/`gcc` fallback and `phollama_getpid()` portability in `src/code_verifier.cpp`, explicit STL includes for GCC/MSVC, and hermetic KV cache isolation in the F4/F5/F6/F7/F9 test suite.
  - Synchronized `README.md`, `README.ja.md`, `README.zh-CN.md`, `docs/{en,ja,zh-CN}/{usage,model-settings}.md`, `docs/ARCHITECTURE.md`, `docs/CODING_AGENTS.md`, and `Phollama --help`.

## [0.15.0] - 2026-12-22

- **Agentic Acceleration (Entity Grounding, Speculative Read-Only Tools & Modular KV)**:
  - Added Suffix-Automaton and workspace path-trie entity-grounded edit decoding (`--tools-root`, `--no-entity-grounding`) to constrain edit-tool paths and target substrings (`old_text` / `old_string`) to real workspace contents across JSON, Mistral `[TOOL_CALLS]`, Qwen XML, and DeepSeek DSML.
  - Added overlapping speculative read-only tool execution (`read_file`, `list_dir`, `search_files`, `web_fetch`, `web_search`, and `readOnlyHint` non-destructive MCP tools) with preemptible next-turn KV pre-prefill and `mutation_epoch` invalidation (`--no-spec-tools`).
  - Added Winnowing content-defined modular KV composition (CacheBlend) for non-hybrid, non-recurrent Transformer KV caches (`--kv-blend-ratio <0..0.5>`, default `0.125`, disable with `--no-modular-kv`), reusing document chunks across reordered or prefix-edited prompts.
- **Multimodal Vision, Image Generation & Voice Dictation**:
  - Added optional `libmtmd` vision projector support (`--mmproj`, `--vision auto|on|off|gpu|cpu`, `--image-min-tokens`, `--image-max-tokens`) and multimodal image attachments in the embedded Web UI.
  - Added OpenAI-compatible image generation (`POST /v1/images/generations`, `GET /v1/artifacts/<name>`) via safe subprocess backend flags (`--image-gen-bin`, `--image-gen-model`, `--image-gen-dir`, `--image-gen-steps`, `--image-gen-cfg`).
  - Added browser Web Speech voice dictation with a Voice Language selector in HUD Controls.
- **Multi-GPU, Alternative Backends & Linux `io_uring`**:
  - Added multi-GPU layer/row splitting (`--gpus`, `--layer-split`, `--split-mode layer|row|none`, `--main-gpu`, `--tensor-split`, `--peer-device`, `--pipeline-windows`, `--prefill-gpu`, `--decode-gpu`).
  - Added AMD ROCm/HIP (`HIP=1`), Intel Arc SYCL (`SYCL=1`), and Vulkan (`VULKAN=1`) source build support, Linux helper scripts (`scripts/build-linux-{hip,sycl}.sh`, `scripts/package-linux-{hip,sycl}.sh`), CI workflows (`.github/workflows/linux-{hip,sycl,arm64-cuda}.yml`), and automatic Linux `liburing` / `io_uring` batched read detection with `pread` fallback.
- **Sessions, Streaming Compaction, Skills, Safety Gate & MCP Server**:
  - Added atomic disk-backed chat sessions and branching (`GET/POST /v1/sessions`, `GET/DELETE /v1/sessions/<id>`, `POST /v1/sessions/<id>/branch`, `--sessions-dir`) with Web UI sync, `localStorage` fallback, Rewind with Undo bar, and Branch actions.
  - Added streaming context compaction (`POST /v1/compact`, alias `/v1/sessions/compact`) with live progress card, single consolidated summary card, Auto-compact toggle (`--auto-compact`, `--compact-threshold`), separate compaction reasoning effort (`--compact-reasoning-effort off|low|medium|high`), and CLI `/compact`.
  - Added collapsible **Workspace & Deliverables** sidebar (`GET /v1/workspace/files`, `GET /v1/workspace/file`), local `SKILL.md` discovery and matching (`GET /v1/skills`, `POST /v1/skills/match`, `--skills-dir`, `--auto-skills`, `--no-skills`), built-in stdio JSON-RPC 2.0 MCP server (`Phollama mcp-server`), and fail-closed pluggable tool execution policy (`--safety-gate`, `--safety-gate-timeout-ms`, `scripts/phollama-safety-gate.mjs`).
- **KV Spill, MoE Co-Activation & Operator CLI Workflows**:
  - Added active long-context KV spill storage (`--kv-spill-dir`, `--kv-spill-max-mib`) with exact-match restoration safety for hybrid/recurrent models (`!supports_partial_seq_rm_`), plus MoE co-activation tracking (`.phca`, `--moe-adapt-mid`, `--moe-arena-pin-gib`, `--moe-coactivation-path`, `--no-moe-coactivation`, `--prefill-skip-tail-layers`).
  - Added `Phollama plan`, `setup`, `status`, `stop`, `bench compare`, `--daemon`, `--log-file`, `--profile`, `--save-profile`, `--set KEY=VALUE`, `--tier compact|balanced|ultra`, and `--provider auto|unsloth|official|bartowski|mlx`.
- **Reliability, Sampling & Web UI Fixes**:
  - Excluded the prefill-sampled first token from decode `tok/s` calculations and recorded accurate `decode` elapsed time and `tok/s` on client-disconnected/cancelled generations.
  - Read GGUF `general.sampling.penalty_present` and `general.sampling.penalty_freq` metadata and applied safe anti-loop defaults (`repeat_penalty=1.05`, `presence_penalty=0.6`, `min_p=0.05`) on low-bit MoE quantizations (`q2_k`, `q2_0`, `iq2_s`, `iq2_xs`, `iq2_xxs`, `iq1_s`) when model defaults disable penalties and `min_p`.
  - Preserved intra-turn `reasoning_content` and full tool call/result history across reloads with clean `<tool_call>` boundaries and Qwen XML tool guidance.
  - Polished the embedded Web UI: compact composer with SVG `+` and mic buttons, hover-only icon message actions (Copy, Rewind, Branch, Regenerate), non-overlapping toast/undo bar with unified card heights, 2x2 sampling controls (`Temp`, `Max Tok`, `Rep Pen`, `Pres Pen`), and nested bold/italic Markdown rendering.
- **Documentation & CLI Help**:
  - Split detailed guides into `docs/{en,ja,zh-CN}/`, removed `README` from release archives, synchronized localized `README` and docs plus `docs/ARCHITECTURE.md` and `docs/CODING_AGENTS.md`, and updated `Phollama --help` with all implemented flags and HTTP endpoints.

## [0.14.0] - 2026-12-21

- **Multi-Model Fusion Studio (5 Fusion Modes across CLI, HTTP API, and Embedded Web UI)**:
  - **`weight_merge` (`linear` / `slerp`)**: Added load-time streaming weight interpolation across GGUF, HuggingFace SafeTensors directories, and Ollama manifests (`load_merged_model_native` with 8-thread parallel row dequantization, SLERP/Linear interpolation, and target quantization) with zero intermediate disk files, running at single-model speed and memory footprint.
  - **`logit_ensemble` & `proxy_tuning`**: Added token-level log-softmax and raw-logit probability fusion across same-tokenizer models (`LogitFusionEngine`), supporting weighted ensembles and 3-model Proxy Tuning (`Base + alpha * (Expert - SmallBase)`) with optional GBNF grammar constraints, Thinking Budget enforcement, and stop-sequence holdback flushing on EOG.
  - **`think_relay` & `moa` (Mixture-of-Agents)**: Added cross-architecture multi-stage orchestration (`OrchestratedFusionEngine`) where each stage uses its own native tokenizer and chat template, relaying Stage 1 `<think>...</think>` reasoning into a Stage 2 Writer (`think_relay`, adapting automatically to both thinking and non-thinking Writers) or synthesizing independent Proposer drafts through an Aggregator (`moa`) with stateful stream-level `<think>` tag filtering.
  - **CLI, HTTP API & Embedded Web UI**: Added `--fusion`, `--fusion-model`, `--fusion-weights`, `--merge-method`, `--slerp-t`, `--proxy-alpha`, `--fusion-raw-logits`, `--aggregator-model`, `--moa-proposer-tokens`, and `--fusion-alias` across `serve`, `run`, `inspect`, and `bench`; added `POST /v1/models/fusion`, `POST /v1/models/fusion/delete`, `DELETE /v1/models/<id>`, and inline `"fusion"` request support on `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, and `/api/chat`; and added the **Model Fusion Studio** modal in the embedded Web UI with live merge progress telemetry (`1%` to `99%`), transient fusion HUD decode throughput tracking, and 5-mode Web UI demo tour recording (`--fusion-tour`).
  - **Multi-Model Default KV Sizing & SSE Error Propagation**: Defaulted multi-model `Phollama serve` / `ModelRegistry` launches (when `--parallel` and `--ctx-size` are unset) to single-slot `4096`-token KV cache per model to prevent UMA exhaustion during 3-model fusion, added `try/catch` SSE error emission across `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, and `/api/chat`, surfaced SSE errors in Web UI with final state re-rendering, used live server `telemetryCtx` for the context-window hint, and passed live `cancel_flag` pointers into `LlamaEngine::eval_next_logits`.
- **`Phollama pull` Single-Line Progress Bar & HTTP 302 Redirect Fix**:
  - Replaced multi-line TTY download progress logs with an in-place `\r\x1b[2K` progress bar fitted to terminal width while keeping 10%-step milestone lines for non-TTY output.
  - Suppressed `libcurl` progress callbacks while `HTTP_CODE` is `3xx` (`src/pull.cpp`) so HuggingFace HTTP 302 redirect bodies (`~1.10 KiB`) no longer emit a false `100%` line before the real model download begins.
  - Matched CLI `Phollama run --chat --reasoning-budget 0` with `HttpServer` by closing ChatML `<think>\n\n</think>\n\n` prefill blocks cleanly, and eliminated single-line per-keystroke `<textarea>` resize reflows in the embedded Web UI (`autoResizePrompt`).

## [0.13.0] - 2026-12-20

- **`--hyper-fast` Lossless DFlash-2 Speculative Decoding (`Muse-Glimmer-1.5-30B`)**:
  - Added `--hyper-fast` across `serve`, `run`, `inspect`, and `bench`, applying Q4_0 dense quantization, Q8_0 KV cache, and single-slot UMA defaults (`--ctx-size 4096`, `--parallel 1`) and automatically pairing Meta's official DFlash-2 companion drafter (`spec_draft_max = 7`, 8-token Metal MMA verification block).
  - Automatically discovers a local sibling or cached `Muse-Glimmer-1.5-30B-assistant` SafeTensors directory (preserving DFlash-2's 5 selector and dynamic-convolution weights in BF16 while quantizing the 5-layer backbone to Q4_0) or downloads the companion INT4 DFlash-2 draft GGUF (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, ~1.75 GiB) into `~/.phollama/drafts/` with `>= 3.0 GiB` free-space validation and automatic fallback to `--fast` when offline.
  - Added zero-copy `draft_only` anchor-row skipping in `dflash2.cpp` (`patches/llama.cpp-mlx-native.patch`), pre-detected external DFlash/DFlash2 drafts before context creation to avoid oversized `4096` logical batch reservation (~3.3 GiB UMA savings on 32 GB Macs), and synchronized DFlash/DFlash2 KV positions on final decode steps for multi-turn prefix-cache continuation.
  - Official cold 3-turn `Phollama serve --tui` + `Phollama chat` benchmark on **Apple M1 Pro 32 GB Unified Memory + External USB SSD + Local NVMe cache** (`Muse-Glimmer-1.5-30B` SafeTensors, `--hyper-fast --no-persist-kv`): **3-turn avg `13.69 tok/s`** (Turn 1: `11.24`, Turn 2: `12.43`, Turn 3: `17.41 tok/s`, `+3.12 tok/s` over `--fast` at `10.58 tok/s`), `Process Mem 17.65 GiB (RSS 16.76 GiB)`, **`Swap +0`**.
- **GPU-Synchronized Prefill Telemetry & `Muse-Glimmer` Thinking-Budget Wrap-Up Fix**:
  - Synchronized GPU execution at the end of `PrefillChunk` steps (`src/llama_engine.cpp`) before recording `prefill_ms`, `last_prefill_tps`, and `decode_ms` start timestamps so single-batch Metal prefills report true GPU prefill latency rather than asynchronous command-buffer submission time.
  - Added `ModelChatProfile::post_think_close_suffix()` (`"<|start|>assistant to=user<|message|>"` on `muse-glimmer`) so forced Thinking Budget wrap-ups transition cleanly into the user-facing response envelope without leaking internal reasoning.
- **Side-by-Side Web UI Demo Comparison & Documentation**:
  - Added 1.0x real-time side-by-side Web UI comparison recording and `--disable-tools` support to `scripts/demo-video.sh` and `scripts/demo/webui.mjs`, fixed 80-column wrapped stats parsing in `scripts/demo/record.py`, and documented `--hyper-fast` across `README.md`, `README.ja.md`, and `README.zh-CN.md`.

## [0.12.0] - 2026-12-20

- **Portable Linux x86-64 CUDA 12 Releases (`Phollama-v0.12.0-linux-x86_64-cuda.tar.gz`)**:
  - Added portable driver-only Linux x86-64 CUDA 12.8 builds (`scripts/build-linux-cuda.sh`, `scripts/package-linux-cuda.sh`, `.github/workflows/linux-cuda.yml`) bundling `lib/libcudart.so.12`, `lib/libcublas.so.12`, and `lib/libcublasLt.so.12` with `$ORIGIN` RPATH (`-Wl,--disable-new-dtags`), `GGML_CUDA_NO_VMM=ON`, `GGML_CUDA_NCCL=OFF`, and Turing+ (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_120a`) CUDA architectures.
  - Updated `install.sh` and `Phollama update` (`src/updater.cpp`) to install, SHA-256 verify, and atomically self-update Linux x86-64 CUDA binaries and bundled shared libraries.
- **Portable Windows x86-64 CUDA 12 Releases (`phollama-windows-x86_64-cuda.zip`)**:
  - Added native MSVC + Ninja + CUDA 12.4 portable Windows x86-64 builds (`scripts/build-windows-cuda.ps1`, `scripts/package-windows-cuda.ps1`, `.github/workflows/windows-cuda.yml`) with static Schannel `libcurl` and bundled `cudart64_12.dll`, `cublas64_12.dll`, and `cublasLt64_12.dll`.
  - Updated `install.ps1` and `tests/windows.ps1` to auto-detect NVIDIA drivers (`nvidia-smi` / `nvcuda.dll`) and select the CUDA package when available, with `$env:PHOLLAMA_BACKEND` (`auto`, `cuda`, `cpu`) override and CPU fallback.
- **Cross-Platform MSVC/Linux Portability & Atomic 8-Asset Release Pipeline**:
  - Added `src/posix_compat.hpp` (64-bit `_stat64` for >2 GiB models on Windows, POSIX compatibility helpers), MSVC `fseeko` (`_fseeki64`) support in `patches/llama.cpp-mlx-native.patch`, portable 128-bit PCG64 and `mul_div_u64`, `std::filesystem` directory traversal, `src/webui.cpp` string literal chunking for MSVC `C2026`, and C++17 isolation for `third_party/llama.cpp`.
  - Integrated parallel Linux/Windows CUDA GitHub Actions builds with `ccache` into `scripts/release.sh` to verify and publish all 8 release assets atomically, and updated `README.md`, `README.ja.md`, `README.zh-CN.md`, and `docs/WINDOWS.md`.

## [0.11.1] - 2026-12-19

- **Web UI Tools Toggle & Preset Fixes**:
  - Fixed the `Disable All` button in the embedded Web UI Tools modal (`src/webui.cpp`) so disabling tools updates all browser, server, and MCP per-tool checkboxes and HUD badge consistently (including existing saved disabled states).
  - Fixed individual tool toggles (`setToolPref`) and MCP server connections so re-enabling a single tool after `Disable All` activates only that tool, and unchecking the last active tool cleanly transitions back to `Tools`.
  - Replaced the Japanese-only `簡潔な日本語` system prompt preset with the language-agnostic `Concise Assistant` preset, and added regression assertions in `tests/test_all.cpp`.
- **Demo Animation Refresh**:
  - Updated the README Web UI animation (`assets/phollama-demo.gif`) to match the Local AI Studio design.

## [0.11.0] - 2026-12-19

- **Disk Cache Safety Guard, Interactive `[y/N]` Alerts & `Phollama cache` CLI**:
  - Added a unified, user-configurable disk cache safety guard (`include/phollama/disk_cache_guard.hpp`, `src/disk_cache_guard.cpp`) covering all four persistent disk caches (`.phmc` MoE expert cache, `.gguf` SafeTensors mmap cache, `.phdc` quantized dense cache, and `.kvcache` persistent KV cache).
  - Replaced loose per-cache margins (`512 MiB` / `1 GiB`) with configurable free-space safety floors (default `20 GiB` on system/boot volumes, `8 GiB` on external volumes, plus a `2 GiB` hard OS crash floor), a default `64 GiB` total cache cap across `~/.cache/phollama`, and a `32 GiB` per-file `.phmc` cap.
  - Added interactive `[y/N]` confirmation alerts (defaulting safely to `No` in non-interactive, `--stdio`, and active TUI sessions) before placing large/auto-tiered caches onto the system drive, crossing the user's safety floor, or deleting oldest unused cache files to reclaim space (never silently deleting old caches).
  - Added `llama_set_phmc_disk_guard` to `patches/llama.cpp-mlx-native.patch` so `.phmc` caches re-check free disk space on reopen and runtime file growth, pausing further growth and reusing materialized slots if disk space reaches the safety floor.
  - Added `Phollama cache status`, `Phollama cache config`, and `Phollama cache prune` subcommands alongside `--disk-reserve-gib`, `--external-reserve-gib`, `--cache-max-gib`, `--moe-disk-cache-max-gib`, `--cache-yes`, and `--cache-no` flags.
- **DFlash / DFlash2 SafeTensors Support & Exact UMA Dense Budgeting**:
  - Added standard DFlash and DFlash2 speculative decoding for GGUF and direct SafeTensors draft models (matching `DFlash2DraftModel` / `Muse-Glimmer-1.5-30B-assistant`).
  - Added exact byte-level Apple Silicon UMA dense GPU layer budgeting (excluding VLM vision weights, computing exact KV/compute reserves, and bounding partial offload by swap-free reclaimable RAM) plus improved external tensor prefetch throttling and live progress/cancellation.
- **Native Muse-Glimmer Model Support**:
  - Added native SafeTensors conversion and chat profiles for `muse-glimmer`, stripped message framing tokens across CLI/server responses, and returned HTTP `500` on model load failures.
- **Embedded Web UI Redesign (Local AI Studio)**:
  - Redesigned the embedded Web UI (`src/webui.cpp`) with refreshed dark/light themes, translucent glass surfaces, a welcome hero with quick-start prompt chips, sparkline area fill, and improved prefill-to-decode live status transitions.

## [0.10.1] - 2026-12-19

- **Catalog Recommended Flags Alignment**:
  - Updated `recommend_models` in `src/catalog.cpp` so suggested ultra-MoE flags match `apply_smart_load_defaults` dynamically (`--cpu-moe --moe-cache-mib <auto> --moe-cache-aware --lazy-mode on --batch-size 256`, adding `--dense-quant q4_k` when RAM is `<= 40 GiB`).
  - Updated the corresponding assertion in `tests/test_all.cpp` and aligned `README.md` / `README.ja.md` `DeepSeek-V4.1-Flash-1214` quickstarts with zero-flag auto-tune defaults.

## [0.10.0] - 2026-12-19

- **NemoChonk-Nano Support**:
  - Added full `NemoChonk-Nano` support with dedicated SafeTensors conversion and chat/tool-call profiles, tokenizer handling, `llama.cpp` patch updates, and unit tests.
- **Non-Blocking 4K-Aligned Predictive MoE Prefetch & DSpark UMA/EV Tuning**:
  - Unified macOS UMA GPU free-memory clamping (`kReserveBytes=5632 MiB`, `kGpuReserveBytes=2560 MiB`, `draft_ram_floor=2048 MiB`), added expected-value (EV) draft cutoff gating for `DSpark`, and updated ultra-MoE SafeTensors auto-tune defaults on `<= 40 GiB` RAM systems (`--dense-quant q4_k --moe-cache-mib 10240 --moe-cache-aware --batch-size 256`).
  - Switched predictive MoE prefetching to 4K-aligned `phmc_aligned_buf` for zero-copy reads and replaced the blocking queue with a double-buffered, non-blocking 4-thread worker pool (`O(1)` cancellation, `pred=0 ms`).
  - Official cold 3-turn `Phollama serve --tui` benchmark on **Apple M1 Pro 32 GB Unified Memory + External USB SSD (`SP_SSD_1TB`) + Local NVMe `.phmc`** (`DeepSeek-V4.1-Flash-1214`, `475.3 GiB` native SafeTensors, `--ctx-size 2048 --no-spec-ngram --max-tokens 128`): **3-turn avg `3.32 tok/s`** (Turn 1: `2.92`, Turn 2: `3.40`, Turn 3: `3.63 tok/s`), total prefill **`11.53 s`**, `Process Mem 17.49 GiB (RSS 16.54 GiB)`, **`Swap +0`**.
- **Head-to-Head Benchmark vs. Strata `v0.2.34` (`Qwen4-35B-A3B`)**:
  - On **Apple M1 Pro 32 GB Unified Memory + External USB SSD (`SP_SSD_1TB`)** (identical 3 unseen English prompts, `temp=0`, `max_tokens=128`, cold boot): Phollama `v0.10.0` (`q2_k`) achieved **`37.22 tok/s`** avg decode (`1.34x` faster than Strata `v0.2.34` Compact at `27.77 tok/s`), **`1,080.9 ms`** total prefill (`2.13x` faster than `2,298.3 ms`), **`37.94 s`** cold boot (`1.69x` faster than `64 s`), and exact Turn 3 math reasoning (`42 croissants`) with `0` extra swap.
- **Model Profile Refactoring & WebUI Version / Update Notice**:
  - Extracted model-specific SafeTensors conversion profiles and chat/tool-call profiles from `LlamaEngine`, and isolated Engram disk cache and MoE cache policy contracts.
  - Added version display and update notice in the centered WebUI sidebar footer and enabled scanning HF directories alongside the Ollama store.

## [0.9.0] - 2026-12-19

- **Embedded Web UI Tool Calling & Multi-Step Agent Loop**:
  - Enabled autonomous multi-step tool calling by default in the embedded Web UI (`tool_choice: "auto"`), streaming `delta.tool_calls` arguments live and rendering collapsible tool execution cards cleanly inside the chat timeline.
  - Added browser-native tools (`get_current_time`, `calculate`, `search_attachments`), SSRF-guarded server web tools (`web_search`, `web_fetch`), and workspace-jailed local tools (`list_dir`, `read_file`, `search_files`, `write_file`, `edit_file`, `run_shell`).
  - Added per-call confirmation (`Approve`, `Always Allow (this chat)`, `Deny`) for write, shell, and MCP calls while auto-running read-only browser, web, and file inspection tools.
  - Auto-enabled local tools on loopback `Phollama serve` (`127.0.0.1` / `localhost` / `::1`) while keeping LAN binds opt-in via `--enable-local-tools`, alongside `--disable-local-tools`, `--tools-root`, `--tools-allow-write`, `--tools-allow-shell`, and `--mcp-config`.
- **Built-in MCP Client (Streamable HTTP/SSE & POSIX stdio)**:
  - Added `McpManager`, `ToolRuntime`, and server endpoints (`/v1/tools`, `/v1/tools/execute`, `/v1/mcp/servers*`) supporting Streamable HTTP/SSE (`Mcp-Session-Id`) and POSIX stdio transports with inherited file descriptor cleanup and secret redaction.
- **In-Place Streaming UI for Thinking Panels**:
  - Replaced full-DOM teardown during streaming (`renderMessages(true)`) with keyed in-place DOM updates and `thinkOpenState` (`WeakMap`) so Thinking panels stay expandable and collapsible while tokens stream.
- **Qwen4Exp PLE & External USB SSD Storage Probe Fix**:
  - Isolated DeepSeek-V4.1 Engram zero-on-miss caching into `ggml_mlx_gather_engram_rows_f32` (with lazy `ensure_phec()`) so shared Qwen4Exp PLE (`ggml_mlx_gather_sharded_rows_f32`) never zero-fills cache misses.
  - Replaced the single-read throughput threshold in `MlxShardedRowCache` with an 8-read median latency probe (`> 4 ms`) so external USB SSDs are not misclassified as rotational HDDs.

## [0.8.6] - 2026-12-18

- **Native DeepSeek-V4.1 / V4 / V3.2 DSML Tool Calling (`deepseek41`, `deepseek4`, `deepseek2`)**:
  - Added `ToolCallFormat` (`DeepSeekDsmlV41` leading-space `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>` tags and `DeepSeekDsmlV4` `<｜DSML｜tool_calls>` / `<｜DSML｜function_calls>` tags) detection in `LlamaEngine`, preserving `｜DSML｜` as a visible structural user-defined token (`kTokenUserDefined`) during SafeTensors-to-GGUF vocabulary conversion and `token_to_piece_str` decoding.
  - Aligned `deepseek41` chat formatting with DeepSeek-V4.1's official `Reasoning Effort: 75` system header, canonical `## Tools` DSML schema preamble, DSML assistant `tool_calls` serialization, `<tool_result>` user-turn wrapping, and automatic non-thinking `</think>` prompt switching.
  - Extended `parse_tool_calls_payload`, `parse_assistant_output_text`, and streaming tag splitters across all 4 HTTP APIs (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, and `/api/chat`) to parse single and parallel DSML `invoke` blocks (`string="true"` literal values and `string="false"` JSON values) and strip surrounding quotes on `<function="...">` / `<parameter="...">` XML attributes without leaking `｜DSML｜` markup into `content`.
- **DSML GBNF Grammar & Optional Parameter Enforcement**:
  - Added strict (`tool_choice: "required"` / forced function) and lazy (`tool_choice: "auto"`) DSML GBNF generation in `tools_to_gbnf` with required-vs-optional parameter partitioning, single-optional-parameter deduplication, string `enum` literal rules, compact `dsml-ws` tag separators, and a general `dsml-str-val ::= ([^<] | "<" [^/\uFF5C])*` string rule that prevents bogus closing-tag loops inside string arguments.
- **DSpark Draft Fallback, Native Thinking Wrap-Up Guard & PHMC Crash Safety**:
  - Guarded `DSpark` draft context allocation when MoE cache sizing falls back to `0` under tight unified memory budgets, logging a clean warning and continuing without `DSpark` instead of crashing in `ggml_vec_dot_mxfp4_q8_0`.
  - Updated `run_engine_with_budget_guard` in `HttpServer` to recognize `LlamaEngine`'s in-loop native Thinking Budget / Answer Room wrap-up sequence without truncating mid-word or triggering a redundant re-prefill.
  - Hardened `PHMC0002` persistent MoE disk-cache slot eviction (`llama-moe-cache.cpp` patch) by pre-invalidating overwritten `s2k` entries on disk with `fsync`/`fdatasync` before writing new expert payloads and syncing payload writes before committing metadata.

## [0.8.5] - 2026-12-18

- **Native Qwen XML Tool Calling & Official Template Alignment (`qwen35`, `qwen35moe`, `qwen4exp`)**:
  - Added `uses_xml_tool_calls` and `uses_tool_response_tag` capability detection in `ModelMetadata` / `LlamaEngine`, rendering Qwen's official `# Tools` prompt (`<tools>` JSON signatures + `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`), XML assistant `tool_calls` history, and Qwen3.5 `<tool_response>` wrapping (while preserving Qwen4's native `<|im_start|>tool` role).
  - Implemented shared `parse_tool_call_payload` supporting JSON, markdown-fenced JSON, Qwen XML (`<parameter=key>` and `<parameter name="key">`), and bare `<function=...>` blocks across `parse_assistant_output_text` and all 4 HTTP API endpoints (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, and `/api/chat` streaming and non-streaming).
  - Preserved non-EOG structural markup tokens (`<tool_call>`, `</tool_call>`, `<think>`, `</think>`, `<tool_response>`, `</tool_response>`, etc.) in `token_to_piece_str` even when marked `LLAMA_TOKEN_ATTR_CONTROL` in GGUF vocabularies.
- **Tool GBNF Grammar & Speculative Sampler Fixes**:
  - Fixed double `llama_sampler_accept` calls after `llama_sampler_sample` on speculative decoding and greedy fallback paths that corrupted stateful GBNF grammar samplers.
  - Passed resolved single-token `trigger_tokens` to `llama_sampler_init_grammar_lazy_patterns`, relaxed lazy JSON `tool_choice: "auto"` argument grammar to accept any key order (`object`), added XML tool grammar support for `required` / forced-function modes while allowing free generation in XML `auto` mode, and supported CRLF in GBNF `ws`.
- **HTTP Client Compatibility & False Cancellation Fixes**:
  - Fixed `ClientDisconnectWatcher` falsely cancelling non-SSE TCP requests with HTTP `499` when clients perform a clean TCP half-close (`shutdown(SHUT_WR)` with `SO_ERROR == 0`).
  - Added `Transfer-Encoding: chunked` request body decoding and `Expect: 100-continue` support to `read_http_request`.
  - Raised default `max_tokens` when omitted by clients from `128` / `512` / `1024` to `4096` so thinking models do not truncate inside `<think>` with empty `content`.

## [0.8.4] - 2026-12-18

- **Model Sampling Defaults Inheritance & Web UI Controls**:
  - Extracted model-native sampling defaults (`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`) from Hugging Face `generation_config.json`, Ollama `application/vnd.ollama.image.params`, and GGUF `general.sampling.*` metadata (`ModelSamplingDefaults`), exposed them via `GET /v1/models` (`default_sampling`), and inherited them automatically across `HttpServer` and CLI (`Phollama run` / `chat`, adding `--presence-penalty` and `--frequency-penalty`).
  - Updated the embedded Web UI to replace the hardcoded `Temp: 0.2` default with model-inherited `Temp` (fallback `0.7`) and added a `Rep Pen` control synced to `default_sampling.repeat_penalty` while respecting manual user edits.
- **Anti-Repetition & Speculative Draft Filter Consistency**:
  - Expanded `llama_sampler_init_penalties` window (`penalty_last_n`) from `64` to `256` tokens to break longer phrase repetition loops.
  - Cloned stateful target filter chains (`llama_sampler_clone`) across MTP, L1 self-speculation, DSpark, and companion draft proposers so draft proposals honor active repeat/presence/frequency penalties and GBNF grammar state.
- **Forced `</think>` Wrap-Up & `<think>` Re-Open Suppression**:
  - Added conditional `<think>` token suppression after Thinking Budget / Answer Room forced close and when `reasoning_budget_tokens == 0` (covering both sampler chains and fast argmax/top-k paths), preventing models from re-opening `<think>` and returning empty `content`.
  - Added a clean wrap-up transition cue before forced `</think>` (automatically falling back to `\n</think>\n\n` under tight context budgets) and injected empty `<think>\n\n</think>\n\n` on ChatML templates when `reasoning_budget_tokens == 0`.
- **Precision-Sensitive Dense Tensor Protection (`--fast` / `--dense-quant q4_0|q4_k`)**:
  - Protected `token_embd.weight`, `output.weight` (`lm_head`), and Hyper-Connection routing weights (`hc_*`) from 4-bit dense quantization: existing compact quantized sources (e.g. `MXFP8`) retain their native precision and float sources upgrade to `Q8_0`, preserving logit calibration across large vocabularies while keeping memory compact.

## [0.8.3] - 2026-12-18

- **Context-Aware Answer Room & `hit_context_limit` Telemetry**:
  - Clamped Answer Room (`</think>` forced-close reservation) in `LlamaEngine` (both token emission and speculative decoding boundary) and `HttpServer` (`run_engine_with_budget_guard`) to the remaining context window `min(max_tokens, n_ctx_per_slot - prompt_len - 2)`, so increasing `Max Tok` past the server's context window no longer disables automatic `</think>` wrap-up or exhausts context mid-thought.
  - Added `hit_context_limit` to `GenerationStats` and `x_phollama_metrics`.
  - Updated the embedded Web UI to show the active server/model context window below `Max Tok`, warn when `Max Tok` exceeds the server context size, and distinguish `ctx_limit` from `max_tokens` in message metadata and empty-body notices.
- **Web UI Japanese IME Enter Handling**:
  - Fixed an IME confirmation bug in the Web UI `#prompt` textarea where browsers/IMEs firing `compositionend` before `keydown(Enter)` (such as macOS Safari/WebKit and Japanese IMEs) inserted a stray newline on the first Enter, and removed the 100ms post-composition dead zone so a rapid second Enter sends immediately without inserting a newline.

## [0.8.2] - 2026-12-18

- **Apple M1 Pro 32 GB MoE Performance & `llama.cpp v1.2.0` + `DSpark` Upgrade**:
  - Upgraded the bundled `llama.cpp` backend to `v1.2.0` with native `DSpark` speculative draft support, Metal UMA zero-copy MoE streaming (`pread` into shared `MTLBuffer` slots), persistent `PHMC0002` frequency-ranked hot-expert tier, and calibrated `SQRT_SOFTPLUS` cache-aware router bias (`--moe-cache-aware`).
  - Cold 3-turn `Phollama serve --tui` benchmark on local **Apple M1 Pro 32 GB Unified Memory** (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, `475.3 GiB` native SafeTensors on external USB HDD + local NVMe `.phmc`, `--dense-quant q4_k --moe-cache-mib 10240 --ctx-size 2048 --batch-size 256 --no-spec-ngram --moe-cache-aware --tui`):
    - **3-turn average decode: `2.90 tok/s`** (Turn 1: `2.65 tok/s`, Turn 2: `2.76 tok/s`, Turn 3: `3.29 tok/s`), **`20.3x` faster** than `v0.8.1` (`0.14 tok/s` on Turn 1; Turn 1 vs Turn 1: **`18.6x` faster**), with loop-free 3-turn completions and exact Turn 3 math reasoning (`11:30 AM`).
    - **Total 3-turn prefill: `36.95 s`** (Turn 1: `4.71 s`, Turn 2: `12.18 s`, Turn 3: `20.05 s`), **`>65.6x` faster** than `v0.8.1` (`>2,424.95 s`: Turn 1 `624.66 s` [**`132.6x` faster**], Turn 2 timed out `>1,800.30 s`), `Process Mem 15.81 GiB` (`RSS 15.60 GiB`, Peak RSS `16,130.53 MiB`), `Swap -8.00 MiB` (zero swap).
- **Web UI Markdown Rendering (#5)**:
  - Added dependency-free, XSS-safe Markdown rendering (`renderMarkdown` / `mdInline`) outside fenced code blocks for headings, bold, italic, strikethrough, inline code, tables, ordered and unordered lists, blockquotes, horizontal rules, and `http(s)://` links.
- **Graceful GPU VRAM Fallback & Device Visibility (#4)**:
  - `LlamaEngine` now degrades gracefully when full context allocation exceeds VRAM (reducing `--parallel` slots first, then trying partial GPU layer offload) before falling back to CPU with a clear warning, without poisoning GPU offload for models loaded later in the same server process.
  - Effective `gpu_layers` and active parallel slots are now displayed in the `Phollama serve` startup banner and the Web UI Live Telemetry badge (`gpuBadge`). Added `make CUDA=1 -j` support and low-VRAM `--parallel 1` documentation.
- **IEEE 754 `fp32 -> fp16` Rounding Carry Fix (#2)**:
  - Unified `fp32_to_fp16` and `f32_to_f16` on an exact IEEE 754 round-to-nearest-even encoder that preserves mantissa-to-exponent rounding carries, bumped the converted-GGUF cache fingerprint (`gguf_conv_v2_ieee_f16`), and added exhaustive round-trip and `Q2_K` scale carry tests.
- **Linux GCC 13 & CUDA Test Suite Compatibility (#1, #3)**:
  - Added missing `<climits>` include in `src/updater.cpp` for Linux GCC 13 builds (`PATH_MAX`).
  - Fixed Linux x86-64 + CUDA test suite compatibility (zeroed control/EOG rows in synthetic GGUF test models, `ggml_backend_dev_supports_op` guard for Apple MLX native-op tests on non-Metal GPUs, and relative GPU `MUL_MAT_ID` tolerance for `q8_1`-quantized activations).

## [0.8.1] - 2026-12-17

- **`--moe-cache-aware` Guarded Cache-Aware MoE Routing**: Added opt-in `--moe-cache-aware` (and `--no-moe-cache-aware`) flag enabling Edge-Exact + Guarded Soft L1/L2 Router Bias (`mode 4`: full exact routing on early edge layers, L1-full warmup guard, no consecutive-layer skips, per-token skip cap). Default top-k routing remains untouched when the flag is omitted.
- **`PHOLLAMA_SPEC_L1` Default Fix**: Set speculative L1 expert prefetch (`PHOLLAMA_SPEC_L1`) default to OFF (`0`) to avoid wasted storage reads during MoE decoding.
- **Cold 3-Turn GCP Benchmark (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, `475 GiB` SafeTensors on Local NVMe SSD, L4 24 GB + 32 GB RAM)**:
  - Model load via persistent `.phdc` cache: **`38.07s`** (`VmSwap=0 kB`).
  - Cold (`drop_caches`) 3-turn average with `--dense-quant q4_k --moe-cache-mib 16384 --ctx-size 2048 --moe-cache-aware`: **`9.37 tok/s`** (Turn 1: `9.31 tok/s`, Turn 2: `9.27 tok/s`, Turn 3: `9.52 tok/s`), peak `VmHWM=26.19 GiB` (`27,458,336 kB`), `VmSwap=0 kB`.
- **WebUI Demo Capture**: Updated `scripts/demo/webui.mjs` with `--url`, `--turn-timeout`, and dynamic close-up camera framing on both user prompt input and streaming AI output.

## [0.8.0] - 2026-12-16

### Added
- **Experimental `deepseek-ai/DeepSeek-V4.1-Flash-1214` Support (M1 Pro 32 GB)**:
  - Native Hugging Face SafeTensors direct streaming loader (`deepseek41` architecture) with `F_NOCACHE=1` Direct-I/O for MXFP4 (`"I8"` / `"U8"`) routed experts and 256 MiB Engram lookup cache, FP8 block32 scales, `vision.` prefix skip, and UTF-16 `CFString` normalization preserving leading `U+FEFF` BOM in Engram `token_map`.
  - RAM-aware 32 GB auto-tune (`--cpu-moe`, `--lazy-mode on`, KV `q8_0`, `--parallel 1`, `--batch-size 32`) plus curated catalog & `Phollama pull` entries (`475.3 GiB` native SafeTensors and `279.8 GiB` Split GGUF `UD-IQ2_XXS` discovery).

### Fixed
- **External MoE Lazy-Loading & Cache Clamping**:
  - Skipped `POSIX_MADV_WILLNEED` and zero-copy mapping on mixed Dense+MoE SafeTensors shards in `llama_model_base::load_tensors_external` to prevent page-cache exhaustion and stalls.
  - Added `llama_moe_cache::ext_moe_max_ubatch()` clamping of `cparams.n_ubatch` / `cparams.n_rs_seq` to prevent `MUL_MAT_ID` null-slot `SIGSEGV` under constrained MoE cache budgets (e.g., `--moe-cache-mib 1024`).
  - Reordered `llama-context.cpp` initialization so backend setup, `moe_cache`, and `n_ubatch`/`n_rs_seq` clamping run before `model.create_memory(...)`, preventing `GGML_ASSERT(n_ubatch > n_keep_tail)`.

### Verification Notes & Known Limitations
- **Developer Environment Caveat**: The developer only has an external USB HDD (~50–70 MB/s) on hand, so fast external SSD (NVMe / USB4) throughput (`tok/s`) has **not** been benchmarked yet.
- **Verified on Real 475.26 GiB Weights (M1 Pro 32 GB + External USB HDD)**:
  - Model load (`--dense-quant q4_k --moe-cache-mib 1024 --ctx-size 2048`) completed in `152.5s` (`Dense q4_k: 343/343 tensors, 8.87 -> 4.28 GiB`).
  - 2-turn streaming functional smoke test (`max_tokens=24` / `16`) completed cleanly with coherent English reasoning, **Peak RSS 5.73 GiB**, **Swap delta +0.00 MiB**, and **`vm_swapouts_delta=0`** (no OS crash or swap pressure).
  - Unit & integration suite (`test_all`) passed all 35 tests (CPU + Metal GPU).
- **Not Yet Verified**:
  - Real-world SSD `--tui` inference speed (`tok/s`) and full post-`</think>` EOS completions (HDD test stopped at `max_tokens=24` / `16` due to ~50–70 MB/s disk read limits).
  - Real-weight execution of the `279.8 GiB` Split GGUF (`deepseek-v4.1-flash:iq2_xxs`) variant (tested via synthetic miniature tests only).

### Docs
- docs(readme): add concise Why Phollama and benchmark summary across READMEs (`0654919`)
- docs: remove outdated v0.7.0 macOS-only caveat for Windows (`7484cf5`)

## [0.7.3] - 2026-12-15

### Changes
- docs: align docker-compose, docs, and Windows test with default ~/.phollama/models and pull aliases
- docs(readme): clean up top language links, move demo GIF above Installation, and split Installation from Quick Start

## [0.7.2] - 2026-12-15

### Changes
- chore(release): remove GitHub Actions and publish all platforms atomically

## [0.7.1] - 2026-12-14

### Changes
- fix(release): preserve multiline commit subjects on macOS awk
- fix: support hf: pull specs and unify default models directory
- feat: port Phollama to Windows x86-64 and automate tested release packaging
- docs: move Quick Start above full Installation section in README.md
- docs: simplify Quick Start to Web UI launch only across READMEs
- docs: document v0.7.0 Web UI, catalog, connect, and security details in READMEs
- docs(demo): add v0.7.0 Web UI demo mode and update README demo GIF

## [0.7.0] - 2026-12-14

### Added
- **Zero-Dependency Embedded Web UI (`GET /`, `/ui`)**:
  - Offline dark/light SPA compiled directly into the single binary with SSE streaming chat, persistent `localStorage` multi-thread sidebar (`+ New Chat`, search, delete), per-message `Copy` / `Edit` / `Regenerate`, drag-and-drop & `+` file attachments, collapsible `<think>` accordion, Markdown code blocks with copy & split-pane sandboxed `<iframe>` Live Code Preview, and macOS Japanese IME-safe `Enter` submission.
  - **2-Model Side-by-Side Arena Mode**: Compare two loaded models simultaneously on the same prompt.
  - **In-Browser Model Manager (`GET /v1/catalog`)**: Displays local hardware specs, RAM-fit rankings (`Optimal` / `Tight` / `TooLarge`), and 1-click streaming `POST /v1/models/pull` with progress bar and alias resolution.
  - **Live Telemetry HUD & Phollama Controls**: Real-time `Online`/`Offline` connection badge with auto-reconnect, live Decode `tok/s` + SVG sparkline, Speculative Accept %, Process Mem, Active Slots, KV Hits badge, `Clear KV`, `Stop` (`POST /v1/cancel`), `Thinking Budget` (`Auto (Within Max Tok)` + automatic `answer_room: true` so thinking never exhausts `max_tokens` without a reply), `Temp`, `Max Tok`, and `System Prompt` presets.
  - **Connect Agents Modal**: Copy-ready commands and base URLs for Claude Code, OpenAI Codex CLI, OpenCode, Cursor IDE, Cline / Roo Code, Aider, OpenClaw, and Ollama clients.
- **Hardware Profiler, Curated Catalog & 8-Tool Connector CLIs**:
  - Added `Phollama doctor [--json]` (hardware inspection + RAM-fit model recommendations) and `Phollama connect [--tool <name>] [--url <url>]` with short-alias resolution in `Phollama pull` and `POST /v1/models/pull`.
- **Enterprise Security & Observability**:
  - Loopback-only default (`127.0.0.1`), `--access lan` with auto-generated cryptographic API key (`phk_...`), constant-time Bearer/`x-api-key` comparison, DNS-rebinding `Host` header protection (`403 Forbidden`), strict opt-in CORS (`--cors-origin`), `GET /ready`, and Prometheus OpenMetrics exposition at `GET /metrics`.
- **Cross-Platform Packaging & Multilingual Docs**:
  - Added `Dockerfile`, `docker-compose.yml`, Windows `install.ps1`, `SECURITY.md`, `CONTRIBUTING.md`, `README.ja.md`, and `README.zh-CN.md`.

## [0.6.3] - 2026-12-12

### Performance (`49.18 tok/s` Avg Genuinely Cold Unseen Multilingual `--tui` Chat on `qwen4:35b-a3b`)
- **RAM-Resident PLE Scales + 4 KiB Sector-Aligned Direct-IO Weight Cache & Single-Flight Prefetch**:
  - Loads `1.19 GiB` PLE `.scale` slices into RAM in parallel (`dispatch_apply_f`) on Apple Macs with `>= 24 GiB` RAM (raising soft `RLIMIT_NOFILE` to `4096`; override via `PHOLLAMA_PLE_RAM_SCALES=0|1`), switching `.weight` reads to 4 KiB sector-aligned `F_NOCACHE=1` direct `pread` with a `256 MiB` row cache and 8 async prefetch workers.
  - Added single-flight in-flight deduplication in `MlxShardedRowCache` so gather waits on in-flight prefetch reads instead of issuing duplicate SSD reads, cutting cold PLE gather from `9.02 ms/call` to `2.85–3.15 ms/call` (`~65%` cache hit rate).
- **Metal Decode Kernel & Build Improvements**:
  - Added quarter-block `Q4_0` `r2`/`r3` (`NSG=4`, `float4` aligned `y`, 32-bit `q32` loads; `NR0=8` on `ne01 >= 65536` / `r3 ne01 >= 2048`, `NR0=2` on `r3 ne01 <= 512`) and `ksplit_r2`/`ksplit_r3` (`NR0=4`), register-only zero-smem `Q2_K nb2` (`NR0=16`), `Q2_K nb8` (`NR0=32`), and single-pass `F32` router `kernel_mul_mv_f32_f32_4_r2`.
  - Added `CMAKE_CONFIGURE_DEPENDS` on `patches/llama.cpp-mlx-native.patch` so patch edits always trigger reconfigure, and added `PHOLLAMA_MTP_P_CHAIN` / `PHOLLAMA_MTP_P_MIN_LATER` confidence gates for multi-step MTP.
- **Verified Live `--tui` Benchmark (Genuinely Cold Unseen Multilingual `Japanese + English` 3-Turn, `qwen4:35b-a3b`, Apple M1 Pro 32 GiB, external USB SSD, `Phollama serve --fast --moe-quant q2_k --tui` + `Phollama chat`, `temp=0.7`)**:
  - Turn 1 (Japanese): **`45.43 tok/s`** (`spec 66.6%`, prefill `324.7 ms`)
  - Turn 2 (Japanese): **`53.24 tok/s`** (`spec 90.9%`, prefill `1.71 s`)
  - Turn 3 (English): **`48.87 tok/s`** (`spec 83.1%`, prefill `7.30 s`)
  - 3-Turn Average: **`49.18 tok/s`**, `Process Mem 14.98 GiB` (`RSS 15.11 GiB`), `Swap +0`.

## [0.6.2] - 2026-12-12

### Fixed & Performance (`40.6–43.8 tok/s` Cold Unseen / `46.7–56.5 tok/s` Standard Live `--tui` Chat on `qwen4:35b-a3b`)
- **Fixed `v0.6.1` PLE Direct-I/O Regression & Non-Blocking Parallel `mmap` Prefetch**:
  - Restored default zero-copy `mmap` (`POSIX_MADV_RANDOM`) for sharded PLE tables on Apple platforms unless `--load-mode dio` or `PHOLLAMA_PLE_DIRECT_IO=1` is requested, fixing the uncached `F_NOCACHE=1` SSD read stall introduced in `v0.6.1`.
  - Converted `llama_prefetch` on Apple platforms to non-blocking GCD parallel pre-fault (`dispatch_group_async_f` + `dispatch_apply_f`) with automatic stale-generation cancellation and a bounded `256 MiB` (`16,384`-page) `MADV_DONTNEED` RSS cap ring, removing synchronous `madvise` stalls during MTP catch-up and keeping `Process Mem` under `13 GiB` (`Swap +0`).
  - Removed duplicate `prefetch_ple_for_slot_next_token` before `mtp_catchup` and aligned `ple_conf_thresh` to `p_min`.
- **Metal Compute & Command-Buffer Scheduling**:
  - Halved threadgroup count in `Q2_K` `nb8` MoE mat-vec (`NR0=16`, `th_max=1024`).
  - Cached Metal command-buffer chunk boundaries and async PLE sync points across decode steps, and restored early `128`-node first-chunk submission while preserving Layer `0–1` PLE overlap.
  - Cropped `res_hc` via `inp_out_ids` before FFN in `graph_mtp` (`qwen4exp`) and capped `Q4_0` MMA tiling (`nsg <= 8`, `nt <= 2` for `ne00 <= 512`).
- **Lower `--tui` & Telemetry Overhead**:
  - Cached static macOS sysctls (`hw.memsize`, `host_page_size`), rate-limited `SystemMetricsSampler::sample()` OS syscalls to `1000 ms`, defaulted TUI refresh to `250 ms` without per-tick terminal size queries, and cached `KvDiskCache` metadata via an atomic `mutation_gen_` counter.
- **Verified Live `--tui` Benchmarks (`qwen4:35b-a3b`, Apple M1 Pro 32 GiB, external USB SSD, `Phollama serve --fast --moe-quant q2_k --tui` + `Phollama chat`, `temp=0.7`)**:
  - **Cold Unseen 3-turn prompts**: **`40.62 / 43.26 / 43.76 tok/s`** (avg **`42.55 tok/s`**, spec `68.6% / 71.0% / 70.7%`), `Process Mem 12.92 GiB`, `RSS 14.64 GiB`, `Swap +0`.
  - **Standard 3-turn prompts**: **`56.46 / 51.25 / 46.70 tok/s`** (spec `100.0% / 78.8% / 68.5%`), `Process Mem 12.93 GiB`, `RSS 13.27 GiB`, `Swap +0`.

## [0.6.1] - 2026-12-12

### Performance (`+5.2–5.3 tok/s` on `qwen4:35b-a3b` Real Chat vs `v0.6.0`)
- **Metal Compute & Dispatch Fusions**:
  - Fused `CONV_REPLAY_SILU`, `CPY_4`, and `RMS_NORM_MUL_SIGMOID_MUL` in Metal kernels (`ggml-metal-common.cpp` / `ggml-metal-ops.cpp`), eliminating intermediate dispatches per decode step.
  - Added `Q4_0` `r2` batched mat-vec kernel (`kernel_mul_mv_q4_0_f32_r2` via `block_q4_0_dot_y2`) and `F32` `nxpsg=8` optimization for `M=2` MTP verify steps.
  - Vectorized `gated_delta_net` (`NSG == 4`) with `float4` loads/stores and moved scalar `ls` read out of the vectorized path.
  - Zero-copy `spk` / `spv` / `spgb` tensor aliasing and exact QSA `all_pools` `full_sel` mask sharing across layers (reducing `LIGHTNING_INDEXER` / `TOP_K` / `TOP_K_MASK` dispatches from `10` to `1` per step).
- **Async PLE Host Gather & Prefetch Pipeline**:
  - Restored `F_NOCACHE=1` (`ple_nocache = ple_use_row_cache_fd`) on Apple platforms and cleared pending stale prefetch items (`clear_pending_prefetch()`) in `MlxShardedRowCache` (`n_workers = 4`) to eliminate duplicate external-SSD reads.
  - Overlapped PLE host gather and Metal upload asynchronously (`ggml_mlx_ple_async_start` / `target` / `wait`) with Metal Layers `0–1`, cutting PLE gather stall time from `7.19 ms/call` to `4.07 ms/call`.
  - Tightened `ple_conf_thresh` to `0.75f` when `!moe_offload_active_` and skipped redundant final-draft PLE prefetch before `submit`.
- **Verified Benchmarks (`qwen4:35b-a3b`, Apple M1 Pro 32 GiB, external USB SSD, `--fast --moe-quant q2_k`, `temp=0.7`)**:
  - Live `Phollama serve --tui` + `Phollama chat` (`3` turns): **`39.51 / 36.29 / 35.51 tok/s`** (Turn 2 `+5.22 tok/s`, Turn 3 `+5.32 tok/s` vs `v0.6.0` `38.03 / 31.07 / 30.19 tok/s`), `Process Mem 13.00 GiB`, `Swap +0`.
  - Headless (`Phollama serve` API): up to **`46.04 tok/s`** on Turn 3 (`661 tok`).

## [0.6.0] - 2026-12-12

### Added & Performance
- **Zero-Split Host Sharded PLE Gather & Default `mmap` Random-Access (`qwen4exp`)**:
  - Eliminated per-step CPU↔Metal compute-graph splits (`n_splits > 1 -> 1`) on `per_layer_tok_embd` (`mlx_shards`) by gathering and dequantizing PLE rows on the host (`ggml_mlx_gather_sharded_rows_f32` with `256 MiB` row cache and automatic multi-threading for `>= 256` rows) and feeding a single `F32` input tensor directly into the unified GPU graph.
  - Switched sharded PLE loading to default to zero-copy `mmap` (`POSIX_MADV_RANDOM`) instead of uncached Direct I/O `pread()` unless `--load-mode dio` or `PHOLLAMA_PLE_DIRECT_IO=1` is requested.
- **Branchless IEEE-754 ALU MLX Decoders, 128-bit Vectorized `mul_mv`, K-Split & Few-Row Simdgroup MMA (`ne11 = 2..16`)**:
  - Replaced shared-memory FP8 LUTs and threadgroup barriers in `mlx.metal` with exact branchless IEEE-754 ALU decoders (`mlx_f8_e4m3_to_half`, `mlx_ue4m3_to_fp32_x16384`), 128-bit `uint4` loads (`32` NVFP4 / `16` MXFP8 weights per lane), and 256-thread K-split `kernel_mul_mv_mlx_ksplit` for both `MLX_NVFP4` and `MLX_MXFP8`.
  - Added hardware `simdgroup_multiply_accumulate` `kernel_mul_mv_mma_mlx` (`RT=1` for `2..8`, `RT=2` for `9..16`) so multi-token speculative verification reads dense attention, shared-expert, and 248k-vocab LM-head weights **once** across up to `16` tokens.
- **Expert-Coalesced Multi-Token MoE Simdgroup MMA (`2 <= ne21 < 32`) Across MLX & All 22 GGML Quants**:
  - Added `kernel_mul_mv_id_mma_mlx` (`MLX_NVFP4` / `MLX_MXFP8`) and `kernel_mul_mv_id_mma_gen` (`f32`, `f16`, `bf16`, `q2_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`, `mxfp4`, `nvfp4`, `q2_K`–`q6_K`, `iq2_*`–`iq4_*`) paired with `kernel_mul_mm_id_map0` expert grouping, reading each active MoE expert's weights once across routed tokens during speculative verification.
- **Fused MTP Catchup+Step0 Batching, 16-Wide SIMD Confidence & Default-ON O(1) Hybrid Speculative Decoding**:
  - Fused post-verification `mtp_catchup_tokens` and the next step's MTP Step-0 proposal into a single `llama_process(mtp_ctx_)` batch and replaced scalar 248k-vocab `exp` confidence loops with two-stage 16-wide SIMD argmax + masked `exp`.
  - Enabled O(1) rolling-hash suffix-table N-gram speculation (`1024` buckets × 4-way recency ring, adaptive zero-regret precision gating, and MTP+N-gram hybrid tail chaining) by default (`spec_ngram = true`, `spec_draft_max = 12`, opt-out via `--no-spec-ngram`), and unlocked `n_rs_seq` ring-checkpoint speculative rollback across all hybrid recurrent models (`qwen3.5`, `qwen4exp`).
  - Boosts out-of-the-box `Phollama bench` decode throughput on `Qwen2.5-Coder-1.5B-Q4_K_M` (`KV q8_0`, CPU backend alone) from `67.68 tok/s` (`v0.5.0` default) to **`178.56 tok/s`** (`89.5%` acceptance, **2.64x faster** with zero extra flags) and `Qwen2.5-Coder-0.5B-Q4_K_M` to **`227.04 tok/s`** (`83.5%` acceptance).
- **Non-Stalling 8-Slot Metal Command-Buffer Ring (`ggml-metal-context.m`)**:
  - Replaced 256-node `[prev_prev_cb waitUntilCompleted]` synchronous encoding stalls under `abort_callback` with a 512-node chunked 8-slot `inflight_cb[8]` ring, eliminating CPU↔GPU pipeline bubbles on `<= 4,096`-node decode & verification graphs while keeping cancellation instant.
- **Native PHOTON (`.phuf`) Zero-Allocation Workspace, Precomputed RoPE & 4-Row Register-Blocked SIMD GEMV/GQA**:
  - Added per-level precomputed RoPE `cos`/`sin` tables, `thread_local` zero-allocation transformer workspaces, stack-allocated NEON `Q8_0` activation quantization, 4-row register-blocked `F32`/`F16`/`Q8_0` SIMD GEMV, and KV-head-grouped SIMD GQA—reaching **`65,482.93 tok/s`** (`RecGen`) and **`55,689.49 tok/s`** (`HierGen`) on `Q8_0` `.phuf` models.
- **RAM-Aware Smart Load Defaults for One-Line Launch**:
  - Passing a model path directly to `Phollama run <path>` or `Phollama serve <path>` automatically applies `--moe-quant auto`, `--lazy-mode on`, `q8_0` KV cache, `--parallel 1`, and a RAM-safe context size for large models (overridable by explicit flags).
- **Fast Streaming Dense Quantization (`--fast` / `--dense-quant`) & Strict No-Swap Auto MoE**:
  - Added `--fast` (`--dense-quant q4_0` + `--moe-quant auto`) and `--dense-quant <none|q4_0|q4_k|q8_0>` in `4096`-row streaming chunks with zero disk duplication (`none` remains default), tightened `--moe-quant auto` headroom checks to prevent macOS swap stalls, sized Direct I/O PLE row cache by RAM (`128 MiB` on 32 GiB Macs), and unified the startup load progress bar to advance monotonically.
- **Real-Chat `serve --tui` + `chat`, Metal `Q2_K`/`Q4_0`/HC & Hybrid Radix Optimizations**:
  - Added Metal `Q2_K` (`nb == 2`) / `Q4_0` (`nb == 8` + large-K `ksplit`) kernels, merged `hc_down_inject` and gated `GGML_OP_DSV4_HC_POST`, 4-worker async `MADV_WILLNEED` PLE prefetch + parallel GCD gather + 4-way Direct I/O PLE cache, Sparse Top-K NEON stochastic verify (`26.86 -> 0.24 ms/step`), zero-copy single-token `rs_replay`, Hybrid Radix Cache (`1` slot / `96 MiB` cap on `<= 36 GiB` Macs), unified prefill state snapshots (eliminating duplicate `llama_state_seq_get_data` copies), `TCP_NODELAY` + coalescing `AsyncSseWriter` on SSE streaming, and `temperature >= 0.25` MTP tuning (`0.55` confidence + non-blocking `finish_slot`). Verified on `qwen4:35b-a3b --fast --moe-quant q2_k` (Apple M1 Pro 32 GiB, external USB SSD): **`37.05 / 33.65 / 33.61 tok/s`** (`Process Mem 13.05 GiB`, `0` swap) across 3 real `Phollama serve --tui` + `Phollama chat` turns (`temp=0.7`), and **`50.87 tok/s`** (`73.1%` spec) in `Phollama bench`.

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
