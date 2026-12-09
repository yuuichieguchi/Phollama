# Phollama

**Phollama** (`./build/Phollama`) is a standalone, single-binary C++20 local LLM runtime and multi-protocol agent inference server (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, and Ollama) that unifies:

1. **Native PHOTON Engine** ([arXiv:2512.20687v2](https://arxiv.org/html/2512.20687v2)) for hierarchical `.phuf` / `.photon` models (RecGen & HierGen, accelerated on Apple Silicon via `Accelerate` AMX/BLAS + ARM NEON).
2. **Statically Linked `llama.cpp` Engine** for `.gguf` LLMs, **HuggingFace SafeTensors directories**, and **Ollama manifests** (both legacy GGUF blobs and modern SafeTensors/MLX `nvfp4`/`mxfp8` models such as Qwen3.5, Qwen4-MoE, and Gemma 4) with embedded Apple Silicon **Metal GPU** shaders (`GGML_METAL_EMBED_LIBRARY=ON`), **Streaming `mmap` / Lazy GGUF Cache**, **Cross-Slot Shared Radix Prefix KV Cache**, **Quantized KV Cache (`q8_0`/`q4_0`/`iq4_nl`/`f8_e4m3`)**, **Speculative Decoding (Draft GGUF + Zero-Weight N-gram Prompt Lookup)**, **Strata-Style Heterogeneous MoE Memory Tiering**, **Live Thinking Budget & Answer Room Enforcement**, and **GBNF Grammar Enforcement**.

Everything—including Metal shaders, `llama.cpp`, and system `libcurl` model pulling—lives in a single native binary with zero third-party runtime dependencies, serving over **TCP**, **Unix Domain Sockets**, and **`--stdio` pipes**.

## Key Features

- **Dual-Backend Unified Inference (`InferenceEngine`)**
  - Automatic format detection across `.phuf`, `.gguf`, **HuggingFace SafeTensors directories** (`config.json` + `*.safetensors`), and **Ollama manifests** (`manifests/` & `manifests-v2/`) independent of file extension.
  - **PHOTON Native**: Multi-level Hierarchical Encoder/Decoder, GQA, RoPE, RMSNorm, SwiGLU, `RecGen` / `HierGen`, plus `F32`/`F16`/`Q8_0` `.phuf` `mmap` loader and SafeTensors converter.
  - **Next-Gen GGUF & SafeTensors (`llama.cpp`)**: Full quantization support (`Q4_K_M`, `Q8_0`, `F16`, `NVFP4`, etc.), Apple Silicon Metal GPU offload + automatic CPU fallback, **Apple Silicon Performance-Core Auto-Detection** (`hw.perflevel0.physicalcpu`, eliminating Efficiency-core barrier stalls), FlashAttention, native GGUF / `tokenizer_config.json` chat templates, and **Continuous Batching** (`--parallel <N>`, default 4 concurrent slots).
- **Native SafeTensors & Ollama Manifest Loader with `mmap` / Lazy Cache**
  - Directly discovers and loads modern Ollama SafeTensors stores (`manifests/`・`manifests-v2/` + `blobs/`) and HuggingFace SafeTensors directories with zero Python runtime dependencies, natively converting MLX `nvfp4` -> `GGML_TYPE_NVFP4` (with F32 `.scale`), `mxfp8` -> `Q8_0`, sharded PLE tables, and Gated Delta Net / Hyper-Connection / Indexer weights on the fly.
  - **Streaming Content-Addressed GGUF `mmap` Cache**: Automatically materializes SafeTensors sources on first load using multi-threaded, chunked streaming (default `$HOME/.cache/phollama/gguf`, overridable via `--gguf-cache-dir <dir>` or `PHOLLAMA_GGUF_CACHE_DIR`) so subsequent loads attach in seconds and run with native `LLAMA_LOAD_MODE_MMAP` / `dio` + `LLAMA_LAZY_MODE_ON`/`auto` (on-demand PLE table row reads via `TENSOR_READ_LAZY` + Strata `--cpu-moe` / `--moe-cache-mib` tiering). Pass `--no-gguf-cache` to force zero-disk virtual `FILE*` streaming.
- **Cross-Slot Shared Radix Prefix KV Cache & Quantized KV Cache**
  - **Zero-Copy Radix Forking (`llama_memory_seq_cp`)**: Shares common system prompts, tool definitions, and multi-turn conversation branches across all active/idle parallel slots plus a virtual Radix snapshot pool (`--radix-seqs <N>`) with cold-start concurrent shared-prefix coalescing and automatic LRU eviction under memory pressure.
  - **KV Cache Quantization (`--cache-type-k`, `--cache-type-v`)**: Supports `f16`, `bf16`, `f32`, `q8_0`, `q5_1`, `q5_0`, `q4_1`, `q4_0`, `iq4_nl`, and `f8_e4m3` (up to ~3.6x KV memory reduction on standard GGUF models).
- **Adaptive Speculative Decoding Engine (Zero-Weight N-gram + Companion Draft GGUF)**
  - **N-gram Prompt Lookup (`--spec-ngram`)**: Zero extra VRAM speculative drafting ideal for coding agents, refactoring, and RAG/tool-use workflows.
  - **Companion Draft Model (`--draft-model <path>`)**: Runs a lightweight GGUF draft model alongside the target model with exact bit-for-bit greedy/GBNF verification and exact Leviathan/Chen stochastic rejection sampling.
  - **Per-Slot Adaptive Draft Window**: Dynamically scales draft proposals per step based on live acceptance rate—doubling up to `--spec-draft-max` on full-step hits and contracting immediately on misses to eliminate wasted rejected compute.
- **Strata-Style Heterogeneous MoE Offloading & Memory Tiering**
  - Works across both `.gguf` and SafeTensors / Ollama MoE models (including `qwen4exp` 10+ GiB PLE tables via `TENSOR_READ_LAZY`): keep dense attention & routers on GPU while pinning cold routed MoE expert tensors to clean file-backed `mmap` CPU RAM (`--cpu-moe`, `--n-cpu-moe <N>`, `--override-tensor <regex=buft>`), paired with an adaptive GPU hot-expert cache (`--moe-cache-mib`, `--moe-cache-cpu-share`), Direct I/O / lazy tensor loading (`--load-mode`, `--lazy-mode`), and `--warmup`.
- **Structured Outputs, Multi-Protocol Agent APIs & Live Thinking Budget**
  - **GBNF Grammar Enforcement**: Compiles `response_format` (`json_object` and `json_schema`), `text.format`, and OpenAI/Anthropic `tools` / `tool_choice` directly into `llama.cpp` grammar samplers.
  - **Live Thinking Budget & Answer Room (`--reasoning-budget`, `--answer-room`)**: Tracks `<think>...</think>` live during token generation and injects forced `</think>` wrap-up tokens directly into the active KV stream when the thinking budget or answer-room reserve is reached.
- **Multi-Model Hosting (`ModelRegistry`) & Native Model Pull**
  - Auto-discover `.phuf`, `.gguf`, HuggingFace SafeTensors directories, and Ollama model stores (`manifests/` / `manifests-v2/` + `blobs/`, also addressable via `ollama/<model>`) via `--models-dir <dir>` with lazy loading and LRU eviction (`--max-loaded-models`).
  - Download models directly via `Phollama pull` or HTTP (`POST /api/pull`, `POST /v1/models/pull`) from `hf://org/repo[:quant]`, `https://`, or `file://` with `.part` resume, magic verification, and live registration into the running server.
- **Drop-In OpenAI, Anthropic & Ollama-Compatible Server**
  - OpenAI Chat & Responses endpoints: `GET /health`, `GET /v1/models`, `GET /v1/models/<id>`, `POST /v1/models/pull`, `POST /v1/chat/completions`, `POST /v1/responses`, `POST /v1/completions`, `POST /v1/tokenize`.
  - Anthropic Messages endpoints: `POST /v1/messages`, `POST /v1/messages/count_tokens` (compatible with Claude Code and Anthropic SDKs).
  - Ollama-compatible endpoints (`--ollama-compat`): `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/chat`, `POST /api/generate`, `POST /api/pull`.
  - Supports `--socket /path/to/Phollama.sock`, `--stdio`, and `Phollama count-tokens` (`stdin` to integer token count).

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

### 4. Native Ollama SafeTensors & `mmap` Lazy Tiering (Metal GPU, Apple M1 Pro 32 GiB)

Verified directly on Ollama's SafeTensors/MLX (`nvfp4` / `mxfp8`) model store using cached `mmap` + `lazy` row loading:

| Model (`Ollama SafeTensors`) | Configuration | Prefill / Latency | Decode Speed | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`qwen3.5:4b`** (`nvfp4`, `3.68 GiB`) | Default `mmap` cache (hit) | `7.00 ms` | **`31.05 tok/s`** | Instant startup from cached GGUF |
| **`gemma4:12b`** (`nvfp4`, `7.12 GiB`) | Metal + `<\|channel>thought` chat | `376.95 ms` | **`11.29 tok/s`** | Native `nvfp4` + F32 `.scale` |
| **`qwen4:35b-a3b`** (`nvfp4`/`mxfp8` + `10.7 GiB` PLE, `33.41 GiB`) | Virtual stream (no `mmap`) + `--cpu-moe --moe-cache-mib 4096` | `32,783 ms` | `1.43 tok/s` | Baseline before `mmap` / `lazy` cache |
| **`qwen4:35b-a3b`** (`mmap` + `lazy`) | `--cpu-moe --moe-cache-mib 4096 --lazy-mode on` + `q8_0` KV | **`6,694 ms`** (**4.9x faster**) | **`3.23 tok/s`** (**2.26x faster**) | `35s` end-to-end startup + reply; `70.7%` MoE cache hit rate; lazy `per_layer_token_embd.weight` |

## Recommended Launch Profiles

### 1. Local Coding Agent Daemon (Claude Code & OpenAI Codex CLI)

Best all-around profile for `16–32 GB` Apple Silicon Macs: automatic Metal GPU offload + auto P-core threads + `q8_0` quantized KV + 16-branch Radix Prefix Cache + zero-VRAM N-gram speculative decoding + Answer Room guard so `<think>` blocks never starve tool calls or final answers.

```sh
./build/Phollama serve \
  --models-dir ./models \
  --port 11435 \
  --parallel 4 \
  --ctx-size 16384 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --radix-seqs 16 \
  --spec-ngram --spec-draft-max 8 \
  --answer-room-tokens 512 \
  --warmup
```

- **Claude Code & Anthropic SDK clients**: Point your Anthropic base URL to `http://localhost:11435` (serves `http://localhost:11435/v1/messages` and `http://localhost:11435/v1/messages/count_tokens`, accepting any local placeholder API key unless `--api-key` is configured).
- **OpenAI Codex CLI & OpenAI SDK clients**: Point your OpenAI base URL to `http://localhost:11435/v1` (serves `http://localhost:11435/v1/responses` and `http://localhost:11435/v1/chat/completions`).

### 2. 7B–32B Target + 0.5B Companion Draft Speculative Decoding

Ideal when running `7B`, `14B`, or `32B` dense coding or reasoning models and generating greenfield code or long answers where prompt N-gram overlap is low:

```sh
./build/Phollama serve \
  --model ./models/qwen2.5-coder-7b-instruct-q4_k_m.gguf \
  --draft-model ./models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf \
  --spec-draft-max 6 \
  --port 11435 \
  --parallel 2 \
  --ctx-size 16384 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --radix-seqs 16 \
  --warmup
```

### 3. Ultra-Long Context (32K–128K) & High-Concurrency Multi-Slot Serving

Uses asymmetric `K=q8_0, V=q4_0` KV quantization (`2.46x` KV memory reduction) to fit deep repository-wide contexts across concurrent agent slots:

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

### 4. Large 30B+ MoE Models on 32 GB Unified Memory (GGUF or Ollama SafeTensors + Strata Tiering)

Keeps shared dense attention layers, routers, quantized KV cache, and a hot-expert cache on GPU while pinning cold routed MoE expert tensors (and huge PLE tables via `--lazy-mode on`) to `mmap`-backed CPU RAM. Works for both `.gguf` and Ollama/HuggingFace SafeTensors models:

```sh
# Host an Ollama SafeTensors MoE model (e.g., qwen4:35b-a3b) with mmap + lazy PLE + 4 GiB GPU MoE cache
./build/Phollama serve \
  --model /path/to/ollama/models/manifests/registry.ollama.ai/library/qwen4/35b-a3b \
  --port 11435 \
  --ollama-compat \
  --parallel 1 \
  --ctx-size 8192 \
  --cpu-moe \
  --moe-cache-mib 4096 \
  --moe-cache-cpu-share 0.5 \
  --lazy-mode on \
  --cache-type-k q8_0 --cache-type-v q8_0
```

You can also host an entire Ollama model store at once with `--models-dir /path/to/ollama/models --max-loaded-models 1`. SafeTensors models automatically cache their converted GGUF representation in `$HOME/.cache/phollama/gguf` (override with `--gguf-cache-dir <dir>` or `PHOLLAMA_GGUF_CACHE_DIR`, or pass `--no-gguf-cache` to stream directly without writing to disk).

## Quick Start

### 1. Pull, Inspect, List, or Run Models

```sh
# Pull a GGUF model from HuggingFace Hub with resume & magic verification
./build/Phollama pull hf://Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M --models-dir ./models

# List or inspect any .phuf, .gguf, HuggingFace SafeTensors dir, or Ollama store
./build/Phollama models --models-dir ./models
./build/Phollama models --models-dir /path/to/ollama/models
./build/Phollama inspect ./models/qwen2.5-coder-7b-instruct-q4_k_m.gguf

# Run interactive/chat inference (GGUF or SafeTensors/Ollama manifest)
./build/Phollama run ./models/qwen2.5-coder-7b-instruct-q4_k_m.gguf --chat -p "Explain PHOTON in 3 bullets"
./build/Phollama run /path/to/ollama/models/manifests/registry.ollama.ai/library/qwen4/35b-a3b \
  --chat --cpu-moe --moe-cache-mib 4096 --cache-type-k q8_0 --cache-type-v q8_0 \
  --ctx-size 4096 --max-tokens 256 -p "Hello"

# Host an entire Ollama store (both legacy GGUF & modern SafeTensors) with Ollama-compatible endpoints
./build/Phollama serve --models-dir /path/to/ollama/models --port 11435 --ollama-compat --max-loaded-models 1

# Benchmark GGUF Cold Prefill vs Prefix-Cached Prefill (or PHOTON HierGen vs RecGen)
./build/Phollama bench --model ./models/qwen2.5-coder-7b-instruct-q4_k_m.gguf --prompt-tokens 128 --gen-tokens 64
```

### 2. Serve Multiple Models with Continuous Batching, Radix KV, Speculative & MoE Tiering

```sh
# Serve .phuf and .gguf models with quantized KV cache, Radix prefix sharing, N-gram speculation & thinking budget
./build/Phollama serve --models-dir ./models --port 11435 --parallel 4 \
  --radix-seqs 16 --cache-type-k q8_0 --cache-type-v q8_0 \
  --spec-ngram --spec-draft-max 6 --reasoning-budget 2048 --answer-room --ollama-compat

# Run large MoE models beyond GPU VRAM with Strata-style CPU/RAM expert tiering & hot-expert VRAM cache
./build/Phollama serve --model ./models/moe-model.gguf --port 11435 \
  --cpu-moe --moe-cache-mib 2048 --moe-cache-cpu-share 0.5 --warmup

# Or serve over Unix Domain Socket or stdio pipes for coding agents (Claude Code, Codex CLI, etc.)
./build/Phollama serve --models-dir ./models --socket /tmp/Phollama.sock --parallel 4
./build/Phollama serve --models-dir ./models --stdio
```

### 3. Generate a Toy PHOTON Model or Convert SafeTensors -> PHUF

```sh
./build/Phollama init-toy --out photon-toy.phuf --quant q8_0

python3 scripts/export_pytorch_to_safetensors.py \
  --checkpoint path/to/photon_weights.pt \
  --config path/to/config.json \
  --tokenizer path/to/tokenizer.json \
  --out-dir ./photon_hf_dir

./build/Phollama convert --in ./photon_hf_dir --out ./photon-model-q8.phuf --quant q8_0
```

## License

MIT License. See [`LICENSE`](LICENSE).
