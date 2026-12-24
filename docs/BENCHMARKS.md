# Phollama Benchmarks & Reproduction Guide

## Interactive chat release protocol

Use [record.py](../scripts/demo/record.py) with a cold server, an empty prompt cache and three previously unseen English prompts. Include ordinary conversation and use diverse vocabulary. Supply all three prompts explicitly because the demo configuration uses different prompts.

```sh
python3 scripts/demo/record.py --model "$MODEL" --serve-args="--fast --moe-quant q2_k" \
  --prompt "$FIRST_PROMPT" --prompt "$SECOND_PROMPT" --prompt "$THIRD_PROMPT" \
  --out dist/demo/interactive-chat.json
```

The recorder starts `Phollama serve --tui` and `Phollama chat`. Check that each answer is complete, natural English without repetition loops. Record each turn's prefill, decode rate and draft acceptance, the three-turn average, Process Mem, RSS and swap delta. Compare like-for-like runs on the same hardware and model. Check per-step latency as well as acceptance. The release threshold is an improvement of at least 2.00 tok/s over the current release on main, with no quality regression and zero additional swap.

## Historical diagnostics

The tables below cover different workloads, models and cache states. Keep these measurements separate from release results. The Web UI demo is a recording of two browser prompts.

## 0. Phollama v0.17.0 vs. Magnitude 0.3.50 & Phollama v0.16.0 (Apple M1 Pro 32 GiB / 16 GiB UMA Budget, External USB SSD)

Hardware & storage: Apple M1 Pro 32GB Unified Memory + External USB SSD (`/Volumes/SP_SSD_1TB`) + Local NVMe cache.
Workload: genuinely cold 3-turn English conversational + Python `heapq` + cross-turn reasoning prompts via `Phollama serve --tui` + `Phollama chat` (`scripts/demo/record.py`). See [Benchmarks.md](../Benchmarks.md) for full per-turn metrics, formal verification scope, and reproduction commands.

| Model (Exact On-Disk Weights) | Memory Budget | Phollama v0.16.0 | Magnitude 0.3.50 | Phollama v0.17.0 | Speedup vs Magnitude | Peak RSS (v0.17.0 vs Magnitude) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen4-35B-A3B-NVFP4` (`43.9 GB`) + `DFlash2` | 32 GB native | Load FAIL | `12.01 tok/s` | **`22.09 tok/s`** | **1.84x** | `20.25 GiB` vs `16.05 GiB` (`Swap +0`) |
| `Qwen4-35B-A3B-NVFP4` (`43.9 GB`) + `DFlash2` | 16 GiB cap (`4K ctx`) | Load FAIL | `10.42 tok/s` | **`15.64 tok/s`** | **1.50x** | **`8.95 GiB`** vs `16.33 GiB` |
| `Qwen4-35B-A3B-NVFP4` (`43.9 GB`) + `DFlash2` | 16 GiB cap (`32K ctx`) | Load FAIL | `10.42 tok/s` (default ctx) | **`14.78 tok/s`** | **1.42x** | **`7.28 GiB`** vs `16.33 GiB` (`Swap +0`) |
| `Nemotron-30B-A3B-FiskQ-MXFP4` GGUF (`17.1 GB`) | 32 GB native | `30.98 tok/s` | `18.43 tok/s` | **`32.50 tok/s`** | **1.76x** | `19.28 GiB` vs `19.37 GiB` (`Swap +0`) |
| `Nemotron-30B-A3B-FiskQ-MXFP4` GGUF (`17.1 GB`) | 16 GiB cap (`4K ctx`) | `17.10 tok/s` (Swap `+2,452 MiB`) | `8.98 tok/s` | **`13.38 tok/s`** | **1.49x** | **`9.87 GiB`** vs `17.84 GiB` (`Swap +0`) |
| `Nemotron-30B-A3B-MLX-4bit` SafeTensors (`17.8 GB`) | 32 GB native | Load FAIL | Unsupported | **`45.29 tok/s`** | **2.46x vs Mag GGUF** | `21.41 GiB` (desktop OS swap `+2,888 MiB`) |
| `Nemotron-30B-A3B-MLX-4bit` SafeTensors (`17.8 GB`) | 16 GiB cap (`4K ctx`) | Load FAIL | Unsupported | **`9.07 tok/s`** | **1.01x vs Mag GGUF** | **`10.33 GiB`** vs `17.84 GiB` |

## 1. Phollama vs. Strata (Apple M1 Pro 32 GiB, External USB SSD)

### 1a. `Qwen4-35B-A3B` Cold 3-Turn Chat (vs. Strata `v0.2.34`)

Hardware & storage: Apple M1 Pro 32 GiB Unified Memory + external USB SSD (`SP_SSD_1TB`).
Workload: identical 3 unseen English conversational prompts (`temp=0.0`, `max_tokens=128`, cold server boot):
- **Phollama (`v0.10.0` / `main`)**: `qwen4:35b-a3b` Ollama SafeTensors/MLX manifest (`--fast --moe-quant q2_k --ctx-size 2048`)
- **Strata (`v0.2.34` / build `0.1.84`)**: `Qwen4-35B-A3B Compact` (`14 GB .strata + 11 GB PLE-Q4.gguf + 358 MB MTP`, `--context 4k --vision off`)

| Metric | Strata (`v0.2.34` `Compact`) | Phollama (`q2_k`) | Speedup |
| :--- | :---: | :---: | :---: |
| Cold Boot | `64 s` | **`37.94 s`** | **1.69x faster** |
| Turn 1 Prefill | `857.1 ms` | **`310.1 ms`** | **2.76x faster** |
| Turn 2 Prefill | `561.7 ms` | **`263.2 ms`** | **2.13x faster** |
| Turn 3 Prefill | `879.5 ms` | **`507.6 ms`** | **1.73x faster** |
| Total 3-Turn Prefill | `2,298.3 ms` | **`1,080.9 ms`** | **2.13x faster** |
| Turn 1 Decode | `28.26 tok/s` (`spec 71.6%`) | **`33.83 tok/s`** (`spec 57.0%`) | **+19.7%** |
| Turn 2 Decode | `26.93 tok/s` (`spec 62.8%`) | **`37.27 tok/s`** (`spec 61.7%`) | **+38.4%** |
| Turn 3 Decode | `28.12 tok/s` (`spec 70.1%`) | **`40.58 tok/s`** (`spec 61.0%`) | **+44.3%** |
| 3-Turn Avg Decode | `27.77 tok/s` | **`37.22 tok/s`** | **1.34x (+9.45 tok/s)** |
| Swap Delta | `-32.00 MiB` | **`-16.00 MiB`** | **Zero extra swap** |

### 1b. 12-Tool Agentic Prompt (vs. Strata `v0.1.77-metal`)

Workload: 12-tool MomongaAI GBNF agentic prompt (`temp=0`, `max_tokens=128`), comparing:
- **Phollama**: `17.28 GiB` lossless NVFP4 (`--moe-cache-mib 4096`)
- **Strata**: `v0.1.77-metal` (`8.00 GiB` lossy Q2/Q3)

| Metric | Strata (`v0.1.77-metal`) | Phollama (Lossless NVFP4) | Speedup / Reduction |
| :--- | :---: | :---: | :---: |
| Server Boot (Cold) | `161.33 s` | **`72.60 s`** | **2.22x faster** |
| Server Boot (Restart) | `108.03 s` | **`71.08 s`** | **1.52x faster** |
| Cold Prefill (`CASE_A_COLD`) | `160.22 s` (`31.1 tok/s`, 4,976 tok) | **`60.97 s`** (**`74.3 tok/s`**, 4,531 tok) | **2.63x faster** |
| Cold Decode (`CASE_A_COLD`) | `39.81 s` (`3.20 tok/s`, MTP `47/80` `58.8%`) | **`38.73 s`** (**`3.30 tok/s`**, MTP `64/76` `84.2%`) | **Higher MTP + faster** |
| Cold Turn Wall (`CASE_A_COLD`) | `200.36 s` | **`99.84 s`** | **2.01x faster** |
| Warm Diff Prefill (`CASE_B_WARM`) | `34.66 s` (`3.1 tok/s`, +109 tok) | **`13.38 s`** (**`3.8 tok/s`**, +51 tok) | **2.59x faster** |
| Warm Decode (`CASE_B_WARM`) | `96.91 s` (`1.30 tok/s`, MTP `51/78` `65.4%`) | **`42.72 s`** (**`3.00 tok/s`**, MTP `71/78` `91.0%`) | **2.27x faster** |
| Warm Turn Wall (`CASE_B_WARM`) | `131.76 s` | **`56.48 s`** | **2.33x faster** |
| Restart Disk KV Resume (`CASE_C`) | `192.45 s` prefill (`0` cached, `199.78 s` wall) | **`18.38 s`** prefill (`4,506/4,534` hit, **`60.26 s`** wall) | **10.5x prefill / 3.32x wall** |
| System VM Swapouts | `13,436,590` | **`238,296`** | **> 56x lower** |

## 1c. Linux NVIDIA L4 24 GiB CUDA Diagnostic (`Qwen4-35B-A3B`, Single-Turn CLI)

Hardware & storage: GCE `g2-standard-8` (NVIDIA L4 `23,034 MiB` VRAM, compute capability `8.9`, driver `580.196.07`, CUDA `12.9.41`, `8` vCPU Cascade Lake Xeon lacking `avx512_vbmi`, `31 GiB` RAM, `150G` PD-SSD `nvme_card-pd`). This single-turn CLI measurement is separate from the official Apple M1 Pro 32 GiB cold 3-turn `serve --tui` + `chat` release gate protocol.

Fix verified in this run: `patches/llama.cpp-mlx-native.patch` previously ignored `ggml_dsv4_hc_post_gated` (`op_params[0] != 0`) inside `ggml/src/ggml-cuda/dsv4-hc.cu` (CUDA/HIP) and `ggml/src/ggml-sycl/dsv4-hc.cpp` (SYCL), producing garbled `qwen4exp` tokens on CUDA. After applying `2.0f * sigmoid(inject)` when `op_params[0] != 0`, output became coherent, technically accurate English.

| Arm / Configuration | Model / Pack | Prefill | Decode | Spec / KV / Memory | Output Quality |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Phollama CUDA** (default auto) | `Qwen4-35B-A3B-UD-Q2_K_XL` (`25.77 GiB`, 2 shards) | `464.70 ms` (`0/23` tok) | **`63.17 tok/s`** | `KV(q8_0/q8_0) 3.11 MiB`, `spec 66/127 (52.0%)`, Max RSS `16,157,064 KiB`, `Swaps: 0`, wall `10.01 s` | Coherent English (`<think>` truncated at `127` tok) |
| **Phollama CUDA** (`--cache-type-k f16 --cache-type-v f16 --no-mtp --no-spec-ngram`) | `Qwen4-35B-A3B-UD-Q2_K_XL` (`25.77 GiB`, 2 shards) | `401.50 ms` (`0/23` tok) | **`64.83 tok/s`** | `KV(f16/f16) 5.86 MiB` | Coherent English (`<think>` truncated at `127` tok) |
| **Strata `v0.2.37`** (engine `0.1.89`, `sm_89`) | `Qwen4-35B-A3B-Compact.strata` (`11 GiB` + `11 GiB PLE-Q4.gguf` + `358 MiB MTP`) | N/A | N/A | Exit code `1` (PCIe probe `12.3 GB/s`) | Blocked: canonical `Q2_0` pack requires `AVX512-VBMI`, absent on GCE Cascade Lake Xeon (`avx avx2 avx512_vnni avx512bw avx512cd avx512dq avx512f avx512vl`) |

Commands:

```sh
./build/desktop-linux/Phollama run \
  ~/models/qwen4-phollama/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf \
  --chat --temp 0 --max-tokens 128 --ctx-size 4096 \
  -p "Explain how flash attention reduces GPU memory bandwidth usage in three clear paragraphs."
```

## 2. `v0.6.3` Cold 3-Turn Multilingual Live Chat (`qwen4:35b-a3b`)

Hardware: Apple M1 Pro 32 GiB, external USB SSD.
Command: `Phollama serve <qwen4:35b-a3b> --fast --moe-quant q2_k --tui` + `Phollama chat` (3 cold unseen Japanese + English turns):
- Turn decode speeds: **`45.43 / 53.24 / 48.87 tok/s`** (average **`49.18 tok/s`**)
- Speculative acceptance: **`66.6% / 90.9% / 83.1%`**
- Memory footprint: **`Process Mem 14.98 GiB`**, **`RSS 15.11 GiB`**, **`Swap +0`**

## 3. `Phollama bench` (`qwen4:35b-a3b`, M1 Pro 32 GiB)

| Configuration | Cold | Warm (No-Spec) | Warm + MTP |
| :--- | :---: | :---: | :---: |
| `--fast --moe-quant q2_k` | `44.24 tok/s` | `35.82 tok/s` | **`50.87 tok/s`** (`73.1%` spec, `1.42x`) |
| Default dense `--moe-quant q2_k` | `37.02 tok/s` | `25.24 tok/s` | `30.43 tok/s` |

## 4. Additional Verified Models

| Model / Engine | Configuration | Throughput |
| :--- | :--- | :---: |
| `Qwen2.5-Coder-1.5B-Q4_K_M` | CPU isolation | **`178.56 tok/s`** (`89.5%` N-gram spec, `2.64x` vs v0.5.0) |
| `Qwen2.5-Coder-0.5B` | Standard | **`227.04 tok/s`** (`83.5%` spec) |
| `qwen3.5:4b` | Standard | **`31.05 tok/s`** |
| `gemma4:12b` | Standard | **`11.29 tok/s`** |
| Native PHOTON `.phuf` (`Q8_0`) | `RecGen` / `HierGen` | **`65,482.93`** / **`55,689.49 tok/s`** |

## CPU and KV cache diagnostics

### KV Quantization, Radix Prefix Cache & Speculative Decoding (CPU Backend Isolation, Apple M1 Pro)

Measured on `Qwen2.5-Coder-1.5B-Instruct-Q4_K_M` (`1.04 GiB`) and companion draft `Qwen2.5-Coder-0.5B-Instruct-Q4_K_M` (`468.64 MiB`) on the **CPU backend (`Accelerate` AMX + ARM NEON)** to isolate P-core scheduling, quantized KV bandwidth, and speculative acceptance behavior (Metal GPU offload activates automatically in standard terminal sessions):

| Configuration & Workload | Cold Prefill | Radix Prefix Cached | Decode Speed | Active KV & Speculative Metrics |
| :--- | :--- | :--- | :--- | :--- |
| **KV `f16` + `f16`** (`256` prompt + `96` gen) | `817.51 ms` | `36.05 ms` (**22.7x faster**) | `65.14 tok/s` | `9.60 MiB` (`1.00x` baseline) |
| **KV `q8_0` + `q8_0`** (`256` prompt + `96` gen) | `861.02 ms` | `37.58 ms` (**22.9x faster**) | **`67.68 tok/s`** | `5.10 MiB` (**1.88x smaller**) |
| **KV `q8_0` + `q4_0`** (`256` prompt + `96` gen) | `882.94 ms` | `39.64 ms` (**22.3x faster**) | `59.47 tok/s` | `3.90 MiB` (**2.46x smaller**) |
| **N-gram Speculative (`bench`)** (`--spec-ngram`) | `440.76 ms` | `34.93 ms` (**12.6x faster**) | **`124.55 tok/s`** | `72` of `96` accepted (**75.0%**, **1.75x** vs `71.03 tok/s`) |
| **N-gram Speculative (`run` C++20 edit)** (`--spec-ngram`) | `468.88 ms` | Cold (`0` of `157` tok) | **`132.65 tok/s`** | `77` of `96` accepted (**80.2%**, **2.45x** vs `54.13 tok/s`) |
| **Companion Draft (`0.5B -> 1.5B`)** (`--draft-model`) | `517.99 ms` | `33.91 ms` (**15.3x faster**) | `68.27 tok/s` | `78` of `85` to `80` of `81` accepted (**91.8%–98.8%**) |

### Apple Silicon P-Core Thread Scaling (`256` prompt + `64` gen, `f16` KV)

| Thread Setting | Core Allocation on M1 Pro (8P + 2E) | Cold Prefill | Prefix Cached Prefill | Decode (Cold / Warm) |
| :--- | :--- | :--- | :--- | :--- |
| `--threads 10` | 8 P-cores + 2 E-cores (E-core barrier stall) | `1150.21 ms` | `348.99 ms` | `13.63` / `10.75 tok/s` |
| Untuned Naive Default | `n_threads=8`, `n_threads_batch=10` (spills onto E-cores) | `1187.44 ms` | `96.30 ms` | `41.97` / `52.98 tok/s` |
| `--threads 8` | All 8 P-cores (contends with OS scheduler) | `739.13 ms` | `38.31 ms` | `53.24` / `45.72 tok/s` |
| `--threads 4` | 4 P-cores | `1069.12 ms` | `36.16 ms` | `60.22` / `57.88 tok/s` |
| **Auto Default (`6`)** | **6 P-cores + 2 P-cores OS & IO headroom** | **`753.17 ms`** | **`24.14 ms` (31.2x)** | **`70.91` / `73.15 tok/s`** |

### Per-Slot KV-Cache Footprint Scaling (`Qwen2.5-Coder-1.5B`, GQA `2` KV heads)

| Context Window | Standard `F16` KV | `K=q8_0, V=q8_0` (1.88x) | `K=q8_0, V=q4_0` (2.46x) |
| :--- | :--- | :--- | :--- |
| `2,048` tokens | `56.00 MiB` | `29.75 MiB` | **`22.75 MiB`** |
| `8,192` tokens | `224.00 MiB` | `119.00 MiB` | **`91.00 MiB`** |
| `32,768` tokens | `896.00 MiB` | `476.00 MiB` | **`364.00 MiB`** |
| `131,072` tokens | `3.50 GiB` | `1.86 GiB` | **`1.42 GiB`** |

The companion-draft row used a 0.5B draft and a 1.5B target. Larger target models require their own measurements.
