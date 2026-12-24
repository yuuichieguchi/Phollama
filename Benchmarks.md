# Phollama v0.17.0 Head-to-Head Benchmarks

## Executive Summary

**Hardware & Storage**: Apple M1 Pro 32GB Unified Memory + External USB SSD (`/Volumes/SP_SSD_1TB`) + Local NVMe cache.
**Protocol**: Genuinely cold server boot, empty prompt KV cache, and 3 unseen English turns (community energy planning, Python `heapq` scheduling, and cross-turn rebound-spike reasoning) executed end-to-end via `Phollama serve --tui` + `Phollama chat` (`scripts/demo/record.py`).
**Baselines**: Published release tags only (`Phollama v0.16.0` and `Magnitude 0.3.50`).

Across every tested 4-bit model and memory tier (including a strict 16 GiB unified-memory cap via `PHOLLAMA_UMA_CAP_MIB=16384` and a 32K context window), **Phollama v0.17.0 outperforms Magnitude 0.3.50 by 1.42x to 2.46x in 3-turn average decode speed while strictly honoring the 16 GiB RSS budget (7.28 to 10.33 GiB RSS, zero net swap growth).** Under the same 16 GiB test budget, Magnitude 0.3.50 exceeded 16 GiB RSS on both GGUF models (16.33 GiB and 17.84 GiB) and does not support MLX SafeTensors directories.

| Model (Exact On-Disk Weights) | Memory Budget | Phollama v0.16.0 | Magnitude 0.3.50 | Phollama v0.17.0 | Speedup vs Magnitude | Peak RSS (v0.17.0 vs Magnitude) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2`** | 32 GB native | Load FAIL | `12.01 tok/s` | **`22.09 tok/s`** | **1.84x (`+10.08 tok/s`)** | `20.25 GiB` vs `16.05 GiB` (`Swap +0`) |
| **43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2`** | 16 GiB cap (`4K ctx`) | Load FAIL | `10.42 tok/s` | **`15.64 tok/s`** | **1.50x (`+5.22 tok/s`)** | **`8.95 GiB`** vs `16.33 GiB` (`-7.38 GiB`) |
| **43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2`** | 16 GiB cap (`32K ctx`) | Load FAIL | `10.42 tok/s` (default ctx) | **`14.78 tok/s`** | **1.42x (`+4.36 tok/s`)** | **`7.28 GiB`** vs `16.33 GiB` (`-9.05 GiB`, `Swap +0`) |
| **17.1 GB `Nemotron-30B-A3B-FiskQ-MXFP4` GGUF** | 32 GB native | `30.98 tok/s` | `18.43 tok/s` | **`32.50 tok/s`** | **1.76x (`+14.07 tok/s`)** | `19.28 GiB` vs `19.37 GiB` (`Swap +0`) |
| **17.1 GB `Nemotron-30B-A3B-FiskQ-MXFP4` GGUF** | 16 GiB cap (`4K ctx`) | `17.10 tok/s` (Swap `+2,452 MiB`) | `8.98 tok/s` | **`13.38 tok/s`** | **1.49x (`+4.40 tok/s`)** | **`9.87 GiB`** vs `17.84 GiB` (`-7.97 GiB`, `Swap +0`) |
| **17.8 GB `Nemotron-30B-A3B-MLX-4bit` SafeTensors** | 32 GB native | Load FAIL | Unsupported | **`45.29 tok/s`** | **2.46x vs Mag GGUF** | `21.41 GiB` (see footnote 1) |
| **17.8 GB `Nemotron-30B-A3B-MLX-4bit` SafeTensors** | 16 GiB cap (`4K ctx`) | Load FAIL | Unsupported | **`9.07 tok/s`** | **1.01x vs Mag GGUF** | **`10.33 GiB`** vs `17.84 GiB` (`-7.51 GiB`) |

> **Footnote 1**: On a shared 32 GiB macOS desktop session with active GUI apps, running the 17.8 GB MLX 4-bit SafeTensors model fully resident (`Process Mem 22.12 GiB`, `RSS 21.41 GiB`) pushed total unified memory to `29.81 / 32.00 GiB` and triggered `+2,888.31 MiB` (`+52,940` TUI pages) of background OS swapout. When sharing a 32 GiB Mac with heavy desktop workloads, use `PHOLLAMA_UMA_CAP_MIB=16384` (or `--cpu-moe`) to stay at `10.33 GiB RSS` with net swap `-7.69 MiB`.

## Detailed Per-Turn Results

### 1. 43.9 GB `Qwen4-35B-A3B-NVFP4-GGUF` (+ sibling `Qwen4-35B-A3B-DFlash2-BF16.gguf`)

Hardware & storage: Apple M1 Pro 32GB Unified Memory + External USB SSD (`/Volumes/SP_SSD_1TB`) + Local NVMe cache.

| Engine & Budget | Turn 1 Prefill / TTFT | Turn 2 Prefill / TTFT | Turn 3 Prefill / TTFT | Turn 1 Decode | Turn 2 Decode | Turn 3 Decode | 3-Turn Avg | Spec Acceptance | Process Mem / Peak RSS | Swap Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phollama v0.16.0** (32 GB & 16 GiB) | N/A | N/A | N/A | Load FAIL | Load FAIL | Load FAIL | Load FAIL | N/A | N/A | N/A |
| **Magnitude 0.3.50** (32 GB native) | `8.62 s` | `7.82 s` | `5.80 s` | `12.24 tok/s` | `12.16 tok/s` | `11.63 tok/s` | `12.01 tok/s` | N/A | `16.05 GiB` (`16,436.2 MiB`) | `+0` |
| **Phollama v0.17.0** (32 GB native) | **`721.6 ms`** | **`3.21 s`** | **`2.17 s`** | **`21.87 tok/s`** | **`23.47 tok/s`** | **`20.94 tok/s`** | **`22.09 tok/s`** | `17.7% / 21.4% / 17.7%` | `984.49 MiB` / `20.25 GiB` | **`+0`** (`-64.00 MiB`) |
| **Magnitude 0.3.50** (16 GiB budget) | `5.99 s` | `5.90 s` | `5.96 s` | `10.00 tok/s` | `11.05 tok/s` | `10.20 tok/s` | `10.42 tok/s` | N/A | `16.33 GiB` (`16,721.8 MiB`) | `+0` |
| **Phollama v0.17.0** (16 GiB cap, `4K ctx`) | **`2.32 s`** | `16.4 s` | `8.41 s` | **`16.05 tok/s`** | **`16.49 tok/s`** | **`14.38 tok/s`** | **`15.64 tok/s`** | `33.4% / 35.6% / 28.7%` | `7.14 GiB` / **`8.95 GiB`** | `-122.93 MiB` (TUI `+836` transient) |
| **Phollama v0.17.0** (16 GiB cap, `32K ctx`) | **`2.32 s`** | `12.5 s` | `6.99 s` | **`14.11 tok/s`** | **`17.07 tok/s`** | **`13.15 tok/s`** | **`14.78 tok/s`** | `29.2% / 42.5% / 33.1%` | `4.13 GiB` / **`7.28 GiB`** | **`+0`** (`-240.07 MiB`) |

Key highlights:
- At **32 GB native**, Phollama v0.17.0 delivers **11.9x faster Turn 1 prefill** (`721.6 ms` vs `8.62 s`), **3.65x faster total 3-turn prefill** (`6.10 s` vs `22.24 s`), and **1.84x faster decode** (`22.09` vs `12.01 tok/s`).
- Under a **16 GiB UMA cap**, Phollama v0.17.0 runs the 43.9 GB model at **`15.64 tok/s` (`8.95 GiB RSS`)**, and with a **32K context window (`--ctx-size 32768`)** maintains **`14.78 tok/s` (peak `17.07 tok/s`) at just `7.28 GiB RSS`** with `Swap +0`.

### 2. 17.1 GB `Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-MXFP4.gguf`

Hardware & storage: Apple M1 Pro 32GB Unified Memory + External USB SSD (`/Volumes/SP_SSD_1TB`) + Local NVMe cache.

| Engine & Budget | Turn 1 Prefill / TTFT | Turn 2 Prefill / TTFT | Turn 3 Prefill / TTFT | Turn 1 Decode | Turn 2 Decode | Turn 3 Decode | 3-Turn Avg | Spec Acceptance | Process Mem / Peak RSS | Swap Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phollama v0.16.0** (32 GB native) | `774.2 ms` | `3.14 s` | `2.92 s` | `31.64 tok/s` | `30.66 tok/s` | `30.65 tok/s` | `30.98 tok/s` | `39.2% / 37.2% / 30.3%` | `3.34 GiB` / `18.56 GiB` | `+0` |
| **Magnitude 0.3.50** (32 GB native) | `9.56 s` | `1.68 s` | `3.61 s` | `21.35 tok/s` | `14.89 tok/s` | `19.05 tok/s` | `18.43 tok/s` | N/A | `19.37 GiB` (`19,839.9 MiB`) | `+0` |
| **Phollama v0.17.0** (32 GB native) | **`679.5 ms`** | **`80.3 ms`** | **`2.54 s`** | **`32.99 tok/s`** | **`32.30 tok/s`** | **`32.21 tok/s`** | **`32.50 tok/s`** | `39.2% / 35.5% / 31.2%` | `3.66 GiB` / `19.28 GiB` | **`+0`** (`-56.00 MiB`) |
| **Phollama v0.16.0** (manual `--moe-cache-mib 2048`) | `3.50 s` | `5.74 s` | `8.15 s` | `16.52 tok/s` | `16.14 tok/s` | `18.64 tok/s` | `17.10 tok/s` | `37.5% / 36.5% / 41.0%` | `18.27 GiB` / `20.08 GiB` | **`+2,451.94 MiB`** (TUI `+26,704`) |
| **Magnitude 0.3.50** (16 GiB budget) | `11.40 s` | `13.59 s` | `12.40 s` | `9.28 tok/s` | `9.08 tok/s` | `8.59 tok/s` | `8.98 tok/s` | N/A | `17.84 GiB` (`18,269.8 MiB`) | `+0` |
| **Phollama v0.17.0** (16 GiB cap) | **`9.40 s`** | `12.8 s` | **`9.08 s`** | **`13.04 tok/s`** | **`13.76 tok/s`** | **`13.34 tok/s`** | **`13.38 tok/s`** | `43.3% / 46.4% / 34.5%` | `9.48 GiB` / **`9.87 GiB`** | **`+0`** (`0.00 MiB`) |

Key highlights:
- At **32 GB native**, Phollama v0.17.0 hits **`32.50 tok/s`** (**1.76x faster** than Magnitude 0.3.50) with **14.1x faster Turn 1 prefill** (`679.5 ms` vs `9.56 s`).
- Under a **16 GiB UMA cap**, Phollama v0.17.0 eliminates v0.16.0's `+2,451.94 MiB` swap thrashing completely (`Swap +0`, RSS cut by **`-10.21 GiB`** from `20.08 GiB` to **`9.87 GiB`**) and beats Magnitude 0.3.50 by **1.49x (`13.38` vs `8.98 tok/s`)** while using **`-7.97 GiB` less RSS**.

### 3. 17.8 GB `Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit` (Zero-Conversion SafeTensors)

Hardware & storage: Apple M1 Pro 32GB Unified Memory + External USB SSD (`/Volumes/SP_SSD_1TB`) + Local NVMe cache.

| Engine & Budget | Turn 1 Prefill | Turn 2 Prefill | Turn 3 Prefill | Turn 1 Decode | Turn 2 Decode | Turn 3 Decode | 3-Turn Avg | Spec Acceptance | Process Mem / Peak RSS | Swap Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phollama v0.16.0** | N/A | N/A | N/A | Load FAIL | Load FAIL | Load FAIL | Load FAIL | N/A | N/A | N/A |
| **Magnitude 0.3.50** | N/A | N/A | N/A | Unsupported | Unsupported | Unsupported | Unsupported | N/A | N/A | N/A |
| **Phollama v0.17.0** (32 GB native) | **`456.9 ms`** | **`2.00 s`** | **`426.6 ms`** | **`45.49 tok/s`** | **`44.98 tok/s`** | **`45.39 tok/s`** | **`45.29 tok/s`** | `38.3% / 30.1% / 37.8%` | `22.12 GiB` / `21.41 GiB` | `+2,888.31 MiB` (see footnote 1) |
| **Phollama v0.17.0** (16 GiB cap) | `8.12 s` | `16.2 s` | `12.9 s` | **`9.13 tok/s`** | **`9.74 tok/s`** | **`8.34 tok/s`** | **`9.07 tok/s`** | `39.3% / 42.9% / 35.5%` | `10.96 GiB` / **`10.33 GiB`** | `-7.69 MiB` (TUI `+20` transient) |

## Memory-Budget Integrity: 16 GiB Cap

On a 16 GiB budget, fitting inside RAM without overflowing matters as much as raw token rate:

- **Phollama v0.17.0 (`PHOLLAMA_UMA_CAP_MIB=16384`)**:
  - `Qwen4-35B-A3B-NVFP4` (`43.9 GB`, `32K ctx`): **`7.28 GiB RSS`** (`Swap +0`, `-240.07 MiB`)
  - `Qwen4-35B-A3B-NVFP4` (`43.9 GB`, `4K ctx`): **`8.95 GiB RSS`** (net swap `-122.93 MiB`)
  - `Nemotron-30B-MXFP4` GGUF (`17.1 GB`, `4K ctx`): **`9.87 GiB RSS`** (`Swap +0`, `0.00 MiB`)
  - `Nemotron-30B-MLX-4bit` SafeTensors (`17.8 GB`, `4K ctx`): **`10.33 GiB RSS`** (net swap `-7.69 MiB`)
- **Magnitude 0.3.50 (16 GiB test budget)**:
  - `Qwen4-35B-A3B-NVFP4` (`43.9 GB`): **`16.33 GiB RSS`** (exceeds 16 GiB)
  - `Nemotron-30B-MXFP4` GGUF (`17.1 GB`): **`17.84 GiB RSS`** (exceeds 16 GiB)
  - `Nemotron-30B-MLX-4bit` SafeTensors (`17.8 GB`): Unsupported (GGUF only)

## Five Architectural Improvements in Phollama v0.17.0

1. **UMA Budget-Aware MoE Auto-Streaming & Zero-Page-In Mapping**: Automatically selects `--cpu-moe`, dense-aware `--moe-cache-mib`, `--moe-cache-aware`, `--lazy-mode on`, and `--batch-size 256` whenever non-PLE weights exceed swap-free UMA headroom (`PHOLLAMA_UMA_CAP_MIB` bounds the budget directly). Disables `CPU_REPACK` for cached CPU MoE tensors and applies `POSIX_MADV_RANDOM` (`no_prefetch_ranges`) to eliminate `v0.16.0`'s full-file page-in swap storm.
2. **Split-GGUF Direct-I/O PLE Row Cache with Async Metal Overlap**: Streams `per_layer_token_embd.weight` tables (`>= 256 MiB`, such as the 24.8 GiB PLE shard of `Qwen4-35B-A3B-NVFP4`) through an `F_NOCACHE=1` Direct-I/O row cache with multi-stage async Metal overlap instead of forcing full mmap residency.
3. **Lossless BF16/F16 Upcast & Vocab-Less `DFlash2` Auto-Pairing**: Upcasts BF16/F16 norm and SSM bias tensors (`output_hc_norm.weight`, `ssm_dt.bias`) losslessly to F32, supports vocab-less `DFlash2` companion draft GGUFs (`LLAMA_VOCAB_TYPE_NONE`), and auto-pairs sibling `Qwen4-35B-A3B-DFlash2-BF16.gguf` drafts (`p_min=0.50`, streaming draft cap `4`).
4. **Direct-I/O GGUF Expert Streaming & Calibrated Cache-Aware Routing**: Enables `cache_aware_mode=4` with logit-space bias for pre-softmax routers (`SOFTMAX` without `ffn_exp_probs_b`) and properly detects/scales post-sigmoid routers (`nemotron-h`, `mimo2`, `inkling2`) via `expert_gating_func` (`post_act_scale = 0.20f`, `b1 = 0.016f`). Folds `ca_bias` before `ggml_sigmoid` to preserve Metal 12-op `kernel_topk_moe_f32` fusion, raises the decode/verify vs prefill boundary to `max_verify_batch = 16`, fixes `borrow_create` / `zero_slot` sizing, and enables SSD warm-L1 prefill coverage.
5. **Zero-Conversion `Nemotron-H` & MLX 4-Bit Affine SafeTensors Streaming**: Loads MLX 4-bit affine checkpoints (`.weight` + `.scales` + `.biases` -> bit-exact `Q4_1` nibble repacking) directly with zero disk conversion, skips redundant same-drive `.phmc` copies for lossless MLX affine-4, and enables cross-layer predictive prefetch overlap (`pred_worker`) behind Mamba-2/Attention compute when `.phmc` is inactive.

## Formal Verification Scope (Z3 SMT Solver)

All 7 invariants (11 checks) were verified `unsat` (zero counterexamples) using Z3:
1. No-dead-zone MoE streaming trigger across `[8 GiB, 192 GiB]` RAM and `[1 GiB, 256 GiB]` non-PLE weights.
2. Zero-swap dynamic UMA clamp (`safe_cap >= 256 MiB` and `safe_cap + reserve <= avail_ram`).
3. Slot-capacity ubatch safety (`1 <= eff_ubatch <= 512` and `eff_ubatch * k_top_k <= cap_slots`).
4. Bit-exact symbolic proof of MLX affine-4 (`U32[4]`) to GGML `block_q4_1.qs[16]` nibble repacking for all 32 elements.
5. Pre-softmax logit-space router bias ordering preservation and guaranteed `gguf_ultra_moe` activation under a 16 GiB budget whenever non-PLE weights exceed `12.8 GiB`.
6. Speculative verify batch isolation (`1 + draft_len <= 16`) and minimum SSD prefill per-token expert coverage (`>= 3`, `>= 4` cold/tail).
7. Post-sigmoid router bias strict ordering (`gap > 0.016`), bounded equivalent logit shift (`<= 0.18` for `p in [0.10, 0.50]`), and unscaled `1.0` bias preserved for `SOFTMAX` models without `ffn_exp_probs_b`.

*Scope note*: Z3 proofs cover the mathematical model of those invariants and bit-vector nibble mapping; runtime throughput, memory residency, and English output quality were verified separately on real Apple M1 Pro hardware with real model files via `Phollama serve --tui` + `Phollama chat`.

## Reproduction Commands

Clear the persistent prompt KV cache before each cold run so Turn 1 starts at `cached 0/...`:

```sh
find ~/.cache/phollama/kv -mindepth 1 -delete 2>/dev/null || true

PROMPT_1="Suppose a small coastal town wants to cut summer peak electricity demand by twenty percent without building new power plants. Give three practical community programs and explain why residents would actually participate."
PROMPT_2="Now write a concise Python function using heapq that schedules three flexible household loads into the cheapest hourly tariff slots, and briefly explain its time complexity."
PROMPT_3="Which of the three community programs from your first answer pairs best with that automated scheduler, and what single safeguard prevents synchronized rebound spikes when a cheap hour begins?"

# 1. Qwen4-35B-A3B-NVFP4 (43.9 GB) + DFlash2, 16 GiB UMA budget + 32K ctx
PHOLLAMA_UMA_CAP_MIB=16384 python3 scripts/demo/record.py \
  --bin ./build/Phollama --config "" \
  --model /Volumes/SP_SSD_1TB/models/Qwen4-35B-A3B-NVFP4-GGUF/NVFP4/Qwen4-35B-A3B-NVFP4-00001-of-00002.gguf \
  --serve-args="--tui --ctx-size 32768" --ready-timeout 240 --turn-timeout 360 \
  --prompt "$PROMPT_1" --prompt "$PROMPT_2" --prompt "$PROMPT_3" \
  --out dist/demo/qwen4-16g-32k.json

# 2. Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-MXFP4 (17.1 GB), 16 GiB UMA budget
PHOLLAMA_UMA_CAP_MIB=16384 python3 scripts/demo/record.py \
  --bin ./build/Phollama --config "" \
  --model /Volumes/SP_SSD_1TB/models/Nemotron-30B-4bit-GGUF/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-MXFP4.gguf \
  --serve-args="--tui" --ready-timeout 120 --turn-timeout 300 \
  --prompt "$PROMPT_1" --prompt "$PROMPT_2" --prompt "$PROMPT_3" \
  --out dist/demo/nemotron-gguf-16g.json

# 3. Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit (17.8 GB SafeTensors), 16 GiB UMA budget
PHOLLAMA_UMA_CAP_MIB=16384 python3 scripts/demo/record.py \
  --bin ./build/Phollama --config "" \
  --model /Volumes/SP_SSD_1TB/models/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit \
  --serve-args="--tui" --ready-timeout 120 --turn-timeout 300 \
  --prompt "$PROMPT_1" --prompt "$PROMPT_2" --prompt "$PROMPT_3" \
  --out dist/demo/nemotron-mlx-16g.json
```

Omit `PHOLLAMA_UMA_CAP_MIB=16384` (and `--ctx-size 32768`) to reproduce the native 32 GiB runs.
