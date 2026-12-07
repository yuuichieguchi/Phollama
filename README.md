# Phollama

**Phollama** (`./build/Phollama`) is a standalone, single-binary C++20 local LLM runtime and OpenAI/Ollama-compatible server that unifies:

1. **Native PHOTON Engine** ([arXiv:2512.20687v2](https://arxiv.org/html/2512.20687v2)) for hierarchical `.phuf` / `.photon` models (RecGen & HierGen, accelerated on Apple Silicon via `Accelerate` AMX/BLAS + ARM NEON).
2. **Statically Linked `llama.cpp` Engine** for standard `.gguf` LLMs (Llama, Qwen2/2.5/3, Mistral, Gemma, DeepSeek, Phi, MoE, etc.) with embedded Apple Silicon **Metal GPU** shaders (`GGML_METAL_EMBED_LIBRARY=ON`), FlashAttention, **Multi-Slot Continuous Batching** (`--parallel`), **Prefix-Affinity KV Cache**, and **GBNF Grammar Enforcement**.

Everything—including Metal shaders, `llama.cpp`, and system `libcurl` model pulling—lives in a single native binary with zero third-party runtime dependencies, serving over **TCP**, **Unix Domain Sockets**, and **`--stdio` pipes**.

## Key Features

- **Dual-Backend Unified Inference (`InferenceEngine`)**
  - Automatic magic-byte format detection (`PHUF` vs `GGUF`) independent of file extension.
  - **PHOTON Native**: Multi-level Hierarchical Encoder/Decoder, GQA, RoPE, RMSNorm, SwiGLU, `RecGen` / `HierGen`, plus `F32`/`F16`/`Q8_0` `.phuf` `mmap` loader and SafeTensors converter.
  - **Standard GGUF (`llama.cpp`)**: Full quantization support (`Q4_K_M`, `Q8_0`, `F16`, etc.), Apple Silicon Metal GPU offload + automatic CPU fallback, FlashAttention, native GGUF chat templates, and **Continuous Batching** (`--parallel <N>`, default 4 concurrent slots) with per-slot **Prefix-Affinity KV Cache** (`usage.prompt_tokens_details.cached_tokens`).
- **Structured Outputs, Reasoning & Tool Calling**
  - **GBNF Grammar Enforcement**: Compiles `response_format` (`json_object` and `json_schema`) and OpenAI `tools` / `tool_choice` (`auto` lazy grammar, `required`, or specific function) directly into `llama.cpp` grammar samplers.
  - **Reasoning Separation**: Extracts `<think>...</think>` blocks into `reasoning_content` (and SSE `delta.reasoning_content`) independently of `content` and `tool_calls`.
- **Multi-Model Hosting (`ModelRegistry`) & Native Model Pull**
  - Auto-discover `.phuf` / `.gguf` models via `--models-dir <dir>` with lazy loading and LRU eviction (`--max-loaded-models`).
  - Download models directly via `Phollama pull` or HTTP (`POST /api/pull`, `POST /v1/models/pull`) from `hf://org/repo[:quant]`, `https://`, or `file://` with `.part` resume, magic verification, and live registration into the running server.
- **Drop-In OpenAI & Ollama-Compatible Server**
  - OpenAI endpoints: `GET /health`, `GET /v1/models`, `GET /v1/models/<id>`, `POST /v1/models/pull`, `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/tokenize`.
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

### 2. Serve Multiple Models with Continuous Batching

```sh
# Serve an entire directory of .phuf and .gguf models with 4 concurrent slots
./build/Phollama serve --models-dir ./models --port 11435 --parallel 4 --ollama-compat

# Or serve over Unix Domain Socket or stdio pipes for coding agents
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
