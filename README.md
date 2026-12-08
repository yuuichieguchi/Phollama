# Phollama

**Phollama** (`./build/Phollama`) is a standalone, single-binary C++20 local LLM runtime and multi-protocol agent inference server (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, and Ollama) that unifies:

1. **Native PHOTON Engine** ([arXiv:2512.20687v2](https://arxiv.org/html/2512.20687v2)) for hierarchical `.phuf` / `.photon` models (RecGen & HierGen, accelerated on Apple Silicon via `Accelerate` AMX/BLAS + ARM NEON).
2. **Statically Linked `llama.cpp` Engine** for standard and MoE `.gguf` LLMs (Llama, Qwen2/2.5/3, Mistral, Gemma, DeepSeek, Phi, Mixtral, Qwen3-MoE, etc.) with embedded Apple Silicon **Metal GPU** shaders (`GGML_METAL_EMBED_LIBRARY=ON`), **Cross-Slot Shared Radix Prefix KV Cache**, **Quantized KV Cache (`q8_0`/`q4_0`/`iq4_nl`/`f8_e4m3`)**, **Speculative Decoding (Draft GGUF + Zero-Weight N-gram Prompt Lookup)**, **Strata-Style Heterogeneous MoE Memory Tiering**, **Live Thinking Budget & Answer Room Enforcement**, and **GBNF Grammar Enforcement**.

Everything—including Metal shaders, `llama.cpp`, and system `libcurl` model pulling—lives in a single native binary with zero third-party runtime dependencies, serving over **TCP**, **Unix Domain Sockets**, and **`--stdio` pipes**.

## Key Features

- **Dual-Backend Unified Inference (`InferenceEngine`)**
  - Automatic magic-byte format detection (`PHUF` vs `GGUF`) independent of file extension.
  - **PHOTON Native**: Multi-level Hierarchical Encoder/Decoder, GQA, RoPE, RMSNorm, SwiGLU, `RecGen` / `HierGen`, plus `F32`/`F16`/`Q8_0` `.phuf` `mmap` loader and SafeTensors converter.
  - **Next-Gen GGUF (`llama.cpp`)**: Full quantization support (`Q4_K_M`, `Q8_0`, `F16`, etc.), Apple Silicon Metal GPU offload + automatic CPU fallback, FlashAttention, native GGUF chat templates, and **Continuous Batching** (`--parallel <N>`, default 4 concurrent slots).
- **Cross-Slot Shared Radix Prefix KV Cache & Quantized KV Cache**
  - **Zero-Copy Radix Forking (`llama_memory_seq_cp`)**: Shares common system prompts, tool definitions, and multi-turn conversation branches across all active/idle parallel slots plus a virtual Radix snapshot pool (`--radix-seqs <N>`) with cold-start concurrent shared-prefix coalescing and automatic LRU eviction under memory pressure.
  - **KV Cache Quantization (`--cache-type-k`, `--cache-type-v`)**: Supports `f16`, `bf16`, `f32`, `q8_0`, `q5_1`, `q5_0`, `q4_1`, `q4_0`, `iq4_nl`, and `f8_e4m3` (up to ~3.6x KV memory reduction on standard GGUF models).
- **Speculative Decoding Engine (Zero-Weight N-gram + Companion Draft GGUF)**
  - **N-gram Prompt Lookup (`--spec-ngram`)**: Zero extra VRAM speculative drafting ideal for coding agents, refactoring, and RAG/tool-use workflows.
  - **Companion Draft Model (`--draft-model <path>`)**: Runs a lightweight GGUF draft model alongside the target model with exact bit-for-bit greedy/GBNF verification and exact Leviathan/Chen stochastic rejection sampling.
- **Strata-Style Heterogeneous MoE Offloading & Memory Tiering**
  - Keep dense attention & routers on GPU while pinning cold routed MoE expert tensors to System RAM (`--cpu-moe`, `--n-cpu-moe <N>`, `--override-tensor <regex=buft>`), paired with an adaptive GPU hot-expert cache (`--moe-cache-mib`, `--moe-cache-cpu-share`), Direct I/O / lazy tensor loading (`--load-mode`, `--lazy-mode`), and `--warmup`.
- **Structured Outputs, Multi-Protocol Agent APIs & Live Thinking Budget**
  - **GBNF Grammar Enforcement**: Compiles `response_format` (`json_object` and `json_schema`), `text.format`, and OpenAI/Anthropic `tools` / `tool_choice` directly into `llama.cpp` grammar samplers.
  - **Live Thinking Budget & Answer Room (`--reasoning-budget`, `--answer-room`)**: Tracks `<think>...</think>` live during token generation and injects forced `</think>` wrap-up tokens directly into the active KV stream when the thinking budget or answer-room reserve is reached.
- **Multi-Model Hosting (`ModelRegistry`) & Native Model Pull**
  - Auto-discover `.phuf` / `.gguf` models via `--models-dir <dir>` with lazy loading and LRU eviction (`--max-loaded-models`).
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

## Quick Start

### 1. Pull, Inspect, List, or Run Models

```sh
# Pull a GGUF model from HuggingFace Hub with resume & magic verification
./build/Phollama pull hf://Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M --models-dir ./models

# List or inspect any .phuf or .gguf model
./build/Phollama models --models-dir ./models
./build/Phollama inspect ./models/qwen2.5-coder-7b-instruct-q4_k_m.gguf

# Run interactive/chat inference
./build/Phollama run ./models/qwen2.5-coder-7b-instruct-q4_k_m.gguf --chat -p "Explain PHOTON in 3 bullets"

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
