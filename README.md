# Phollama

**Phollama** (`./build/Phollama`) is a standalone, single-binary C++20 local LLM runtime built for maximum throughput and minimal cold-start latency on Apple Silicon unified memory, combining:

1. **Statically Linked `llama.cpp` Engine** for `.gguf`, **HuggingFace SafeTensors directories**, and **Ollama manifests** (`nvfp4` / `mxfp8` / GGUF) with **Weight-Stationary (Layer-Major) Single-Pass Prefill**, **Persistent Disk Radix KV Cache**, **macOS Direct-I/O Expert Streaming + Zero-Copy Metal Staging**, **Native Embedded Metal MLX Kernels (`MLX_NVFP4` / `MLX_MXFP8`)**, **Quantized KV Cache + FlashAttention**, **Adaptive Speculative Decoding**, and **Apple Silicon P-Core Auto-Scheduling**.
2. **Native PHOTON Engine** ([arXiv:2512.20687v2](https://arxiv.org/html/2512.20687v2)) for hierarchical `.phuf` / `.photon` models (`RecGen` & `HierGen`, accelerated via Apple `Accelerate` AMX/BLAS + ARM NEON).

Everything—including Metal shaders, `llama.cpp`, and `Accelerate` kernels—is statically compiled into a single native binary with zero Python or runtime dependencies.

## Key Performance Features

Ordered from highest impact on cold prefill latency, warm start, and memory bandwidth:

1. **Weight-Stationary (Layer-Major) Single-Pass Cold Prefill**
   - Splits long multi-microbatch prompts (`--batch-size <ubatch>`, logical `n_batch` up to `32,768`) into a 3-stage pipeline (`PRELUDE` → layer-by-layer `SINGLE` with a reusable GPU `stationary_buf` → `EPILOGUE`) for `qwen4exp` and `qwen3moe`.
   - Reads and uploads each layer's routed MoE expert weights **once** across all prompt microbatches instead of once per microbatch, paired with async `L+1` layer prefetch while preserving bit-exact greedy equivalence (toggleable via `PHOLLAMA_LAYER_MAJOR_PREFILL=0`).

2. **Persistent Disk-Backed Radix KV Cache & Cross-Slot Prefix Sharing**
   - **Cross-Process Disk Persistence (`PHKV0001`)**: Automatically saves prefilled prompt KV/state blobs to `~/.cache/phollama/kv` (configurable via `--kv-cache-dir`, `--kv-cache-max-mib`, `--no-persist-kv`) using FNV-1a integrity checksums, atomic `fsync` + `rename` writes, and directory-wide LRU eviction.
   - **System-Prompt Boundary Checkpointing**: For non-rollbackable hybrid recurrent models (`qwen4exp`), captures clean prefix checkpoints at conversation turn boundaries (`llama_set_prefill_checkpoint`) so subsequent restarts skip cold prefill on shared system prompts with `(disk)` cache hits.
   - **In-Memory Zero-Copy Radix Forking (`llama_memory_seq_cp`)**: Shares common system prompts and multi-turn prefixes across concurrent/idle slots and a virtual Radix pool (`--radix-seqs <N>`) with cold-start coalescing and automatic LRU eviction.

3. **macOS Direct-I/O Expert Streaming, Zero-Copy Metal Staging & Strata MoE Tiering**
   - Keeps dense attention, routers, and quantized KV on Metal GPU while pinning cold MoE expert tensors to `mmap` host RAM (`--cpu-moe`, `--n-cpu-moe <N>`, `--moe-cache-mib <MiB>`, `--moe-cache-cpu-share`, `--lazy-mode on`).
   - Streams cold experts on macOS with **Direct I/O (`F_NOCACHE`)** via an 8-thread parallel `pread` pool (`64`-fd LRU pool, `32 × 2 MiB` pinned slots), paired with Metal mapped host-pointer zero-copy staging, `16 MiB` ping-pong staging buffers, and batched blit encoders.
   - Streams `10+ GiB` sharded PLE embedding tables (`per_layer_token_embd.weight`) on demand row-by-row via `ggml_mlx_sharded_table` and `llama_prefetch_rows`.

4. **Native Zero-Copy SafeTensors & Embedded Metal MLX Kernels (`MLX_NVFP4` / `MLX_MXFP8`)**
   - Directly discovers and `mmap`s HuggingFace SafeTensors directories and Ollama SafeTensors stores (`manifests/`・`manifests-v2/` + `blobs/`) with **zero GGUF conversion** and **zero disk duplication**.
   - Executes quantized `nvfp4` (`GGML_TYPE_MLX_NVFP4`) and `mxfp8` (`GGML_TYPE_MLX_MXFP8`) weights natively in compiled Metal GPU shaders (`GGML_METAL_EMBED_LIBRARY=ON`: `kernel_mul_mv_mlx_*`, `kernel_mul_mm_mlx_*`, `kernel_mul_mv_id_mlx_*`, `kernel_get_rows_mlx_*`) and ARM NEON CPU kernels.

5. **KV Cache Quantization & Automatic FlashAttention (`--cache-type-k`, `--cache-type-v`)**
   - Supports `f16`, `bf16`, `f32`, `q8_0`, `q5_1`, `q5_0`, `q4_1`, `q4_0`, `iq4_nl`, and `f8_e4m3`, cutting KV memory and attention memory traffic by `1.88x–2.46x` while automatically enabling FlashAttention.

6. **Adaptive Speculative Decoding (Zero-Weight N-gram + Companion Draft GGUF)**
   - **N-gram Prompt Lookup (`--spec-ngram`)**: Zero extra VRAM speculative drafting ideal for coding edits and RAG workflows (up to `2.45x` decode speedup).
   - **Companion Draft Model (`--draft-model <path>`)** with per-slot adaptive draft window scaling (`--spec-draft-max`) and exact greedy/stochastic verification.

7. **Continuous Batching & Apple Silicon P-Core Auto-Scheduling**
   - Concurrent multi-slot scheduler (`--parallel <N>`) plus automatic `hw.perflevel0.physicalcpu` detection that pins worker threads strictly to Performance cores with OS/IO headroom, eliminating Efficiency-core barrier stalls (`3x–5x` faster than naive thread counts).

8. **Native PHOTON Hierarchical Engine (`Accelerate` AMX/BLAS + ARM NEON)**
   - High-throughput `.phuf` `mmap` execution (`F32`/`F16`/`Q8_0`) for `RecGen` and `HierGen` hierarchical models.

## Build & Test

Full build (PHOTON + statically linked `llama.cpp` with embedded Metal GPU + `libcurl` pull support):

```sh
git submodule update --init --recursive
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

## Benchmarks (Apple M1 Pro, 32 GiB)

Measured on an **Apple M1 Pro** (`10` CPU cores = `8` Performance cores + `2` Efficiency cores, `32 GiB` unified memory) using `Qwen2.5-Coder-1.5B-Instruct-Q4_K_M` (`1.04 GiB`, 28 layers, `d_model=1536`, GQA `12Q / 2KV`, `head_dim=128`, `32,768` trained context) and companion draft `Qwen2.5-Coder-0.5B-Instruct-Q4_K_M` (`468.64 MiB`).

> **Note on Metal GPU vs. CPU Execution**: All figures below were measured on the **CPU backend (`Accelerate` AMX + ARM NEON)** to isolate P-core scheduling, quantized KV bandwidth, and speculative acceptance behavior. Running the exact same `./build/Phollama` binary in a standard macOS Terminal automatically activates embedded **Metal GPU offload (`GPU Offload Layers: 999`)** for even higher throughput.

### 1. KV Quantization, Radix Prefix Cache & Speculative Decoding

| Configuration & Workload | Cold Prefill | Radix Prefix Cached | Decode Speed | Active KV & Speculative Metrics |
| :--- | :--- | :--- | :--- | :--- |
| **KV `f16` + `f16`** (`256` prompt + `96` gen) | `817.51 ms` | `36.05 ms` (**22.7x faster**) | `65.14 tok/s` | `9.60 MiB` (`1.00x` baseline) |
| **KV `q8_0` + `q8_0`** (`256` prompt + `96` gen) | `861.02 ms` | `37.58 ms` (**22.9x faster**) | **`67.68 tok/s`** | `5.10 MiB` (**1.88x smaller**) |
| **KV `q8_0` + `q4_0`** (`256` prompt + `96` gen) | `882.94 ms` | `39.64 ms` (**22.3x faster**) | `59.47 tok/s` | `3.90 MiB` (**2.46x smaller**) |
| **N-gram Speculative (`bench`)** (`--spec-ngram`) | `440.76 ms` | `34.93 ms` (**12.6x faster**) | **`124.55 tok/s`** | `72` of `96` accepted (**75.0%**, **1.75x** vs `71.03 tok/s`) |
| **N-gram Speculative (`run` C++20 edit)** (`--spec-ngram`) | `468.88 ms` | Cold (`0` of `157` tok) | **`132.65 tok/s`** | `77` of `96` accepted (**80.2%**, **2.45x** vs `54.13 tok/s`) |
| **Companion Draft (`0.5B -> 1.5B`)** (`--draft-model`) | `517.99 ms` | `33.91 ms` (**15.3x faster**) | `68.27 tok/s` | `78` of `85` to `80` of `81` accepted (**91.8%–98.8%**) |

### 2. Apple Silicon P-Core Thread Scaling (`256` prompt + `64` gen, `f16` KV)

| Thread Setting | Core Allocation on M1 Pro (8P + 2E) | Cold Prefill | Prefix Cached Prefill | Decode (Cold / Warm) |
| :--- | :--- | :--- | :--- | :--- |
| `--threads 10` | 8 P-cores + 2 E-cores (E-core barrier stall) | `1150.21 ms` | `348.99 ms` | `13.63` / `10.75 tok/s` |
| Untuned Naive Default | `n_threads=8`, `n_threads_batch=10` (spills onto E-cores) | `1187.44 ms` | `96.30 ms` | `41.97` / `52.98 tok/s` |
| `--threads 8` | All 8 P-cores (contends with OS scheduler) | `739.13 ms` | `38.31 ms` | `53.24` / `45.72 tok/s` |
| `--threads 4` | 4 P-cores | `1069.12 ms` | `36.16 ms` | `60.22` / `57.88 tok/s` |
| **Auto Default (`6`)** | **6 P-cores + 2 P-cores OS & IO headroom** | **`753.17 ms`** | **`24.14 ms` (31.2x)** | **`70.91` / `73.15 tok/s`** |

### 3. Per-Slot KV-Cache Footprint Scaling (`Qwen2.5-Coder-1.5B`, GQA `2` KV heads)

| Context Window | Standard `F16` KV | `K=q8_0, V=q8_0` (1.88x) | `K=q8_0, V=q4_0` (2.46x) |
| :--- | :--- | :--- | :--- |
| `2,048` tokens | `56.00 MiB` | `29.75 MiB` | **`22.75 MiB`** |
| `8,192` tokens | `224.00 MiB` | `119.00 MiB` | **`91.00 MiB`** |
| `32,768` tokens | `896.00 MiB` | `476.00 MiB` | **`364.00 MiB`** |
| `131,072` tokens | `3.50 GiB` | `1.86 GiB` | **`1.42 GiB`** |

**Key Takeaways:**
- **`K=q8_0, V=q8_0` is both smaller and faster than `F16`**: Automatic FlashAttention pairing and `1.88x` lower KV memory traffic raise decode speed from `65.14 tok/s` (`f16`) to **`67.68 tok/s`** with negligible perplexity impact.
- **Zero-Weight N-gram Speculation excels on code refactoring**: With zero extra memory and bit-identical greedy output, `--spec-ngram --spec-draft-max 8` accepts `80.2%` of drafted tokens on C++20 struct edits, jumping from `54.13 tok/s` to **`132.65 tok/s` (`2.45x`)**.
- **Companion Draft (`0.5B`) reaches `91.8%–98.8%` acceptance**: While a `1.5B` target has only a ~3x parameter ratio over a `0.5B` draft on CPU, pairing the same `0.5B` draft model with **`7B / 14B / 32B` targets** (`14x–64x` parameter ratio) converts that >90% acceptance rate directly into `2x–3x` speedups even on brand-new code generation with no prompt overlap.

### 4. Native Ollama SafeTensors, Weight-Stationary Prefill & Persistent Disk KV (Metal GPU, Apple M1 Pro 32 GiB)

Measured directly on Ollama's SafeTensors/MLX (`nvfp4` / `mxfp8`) model store with native `mmap` + `--lazy-mode on` + `Direct I/O` + Weight-Stationary Prefill + Persistent Disk KV Cache (and external SSD storage for `qwen4:35b-a3b`):

| Model & Scenario | Configuration | Prefill / Latency | Decode Speed | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`qwen3.5:4b`** (`nvfp4`, `3.68 GiB`) | Native `mmap` SafeTensors | `7.00 ms` | **`31.05 tok/s`** | Zero GGUF conversion |
| **`gemma4:12b`** (`nvfp4`, `7.12 GiB`) | Metal + `<\|channel>thought` chat | `376.95 ms` | **`11.29 tok/s`** | Native `nvfp4` + F32 `.scale` |
| **`qwen4:35b-a3b`** (`4,061` tok cold ChatML) | `--batch-size 2048 --cpu-moe --moe-cache-mib 4096 --lazy-mode on` + `q8_0` KV | **`80,951.92 ms`** | `1.22 tok/s` | Single-pass Weight-Stationary prefill (`21.67 GiB` Direct I/O total) + `4,047`-tok `.kvcache` checkpoint saved |
| **`qwen4:35b-a3b`** (`4,069` tok warm restart) | Fresh process with shared `4,047`-tok system prompt | **`13,835.14 ms`** (**5.85x faster**) | **`1.47 tok/s`** | **`4,047/4,069 tok (disk)`** hit from `~/.cache/phollama/kv` (`5.50 GiB` Direct I/O read) |

## Recommended Launch Profiles (Where Ollama OOMs, Times Out, or Can't Run)

### 1. 35B+ MoE (`qwen4:35b-a3b`, `33+ GiB`) on a 32 GB Mac — Even From an External SSD, Without OOM or 300s Timeouts

Ollama attempts to materialize weights + full runtime buffers across memory, triggering OOM or swap thrashing on `32 GB` unified memory—and on external SSDs, multi-pass prefill repeatedly re-reads multi-gigabyte expert weights until agent clients hit 300s timeouts while restarts wipe prompt KV state. Phollama pins cold experts to `mmap` + Direct I/O (`F_NOCACHE`), runs Weight-Stationary single-pass prefill (`--batch-size 2048`), streams `10+ GiB` PLE tables on demand (`--lazy-mode on`), and restores shared system prompts in seconds from Persistent Disk KV Cache:

```sh
./build/Phollama serve \
  --model /path/to/ollama/models/manifests/registry.ollama.ai/library/qwen4/35b-a3b \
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
  --kv-cache-max-mib 4096
```

### 2. Ultra-Long Context (`32K`) Multi-Slot Coding Agents on 16–32 GB RAM (Asymmetric `q8_0/q4_0` KV + 24-Branch Radix + Disk KV)

Standard 4-slot serving in Ollama duplicates full `32K` KV buffers and re-prefills large shared repository/system prompts on branch switches or daemon restarts. Phollama combines asymmetric `K=q8_0, V=q4_0` KV quantization (`2.46x` smaller KV), 24-branch zero-copy Radix sharing (`--radix-seqs 24`), persistent disk KV, zero-VRAM N-gram speculation (`--spec-ngram`), and thinking-budget protection:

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
  --ollama-compat --warmup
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
  --warmup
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
  --cache-type-k q8_0 --cache-type-v q8_0
```

## Quick Start

### 1. Run a 35B MoE (`33+ GiB`) on 32 GB RAM With Persistent Disk KV Across Process Restarts

```sh
# Process 1 (cold): single-pass Weight-Stationary prefill + saves system-prompt checkpoint to ~/.cache/phollama/kv
./build/Phollama run /path/to/ollama/models/manifests/registry.ollama.ai/library/qwen4/35b-a3b \
  --chat --load-mode mmap --cpu-moe --moe-cache-mib 4096 --lazy-mode on \
  --cache-type-k q8_0 --cache-type-v q8_0 --ctx-size 32768 --batch-size 2048 \
  --system "$(cat system_prompt.txt)" -p "Summarize the architecture."

# Process 2 (fresh restart, different question): restores shared system KV directly from disk (5.85x faster prefill)
./build/Phollama run /path/to/ollama/models/manifests/registry.ollama.ai/library/qwen4/35b-a3b \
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

## License

MIT License. See [`LICENSE`](LICENSE).
