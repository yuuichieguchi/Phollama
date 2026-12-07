# Phollama

**Phollama** (`./build/Phollama`) is a standalone, single-binary C++20 local LLM runtime and OpenAI/Ollama-compatible server that unifies:

1. **Native PHOTON Engine** ([arXiv:2512.20687v2](https://arxiv.org/html/2512.20687v2)) for hierarchical `.phuf` / `.photon` models (RecGen & HierGen, accelerated on Apple Silicon via `Accelerate` AMX/BLAS + ARM NEON).
2. **Statically Linked `llama.cpp` Engine** for standard `.gguf` LLMs (Llama, Qwen2/2.5/3, Mistral, Gemma, DeepSeek, Phi, MoE, etc.) with embedded Apple Silicon **Metal GPU** shaders (`GGML_METAL_EMBED_LIBRARY=ON`), FlashAttention, Prefix KV Cache, and native GGUF chat templates.

Because everything (including Metal shaders and `llama.cpp`) is compiled into a single self-contained native binary, Phollama serves both PHOTON and conventional GGUF models over **TCP**, **Unix Domain Sockets**, and **`--stdio` pipes** with zero external runtime dependencies.

## Key Features

- **Dual-Backend Unified Inference (`InferenceEngine`)**
  - Automatic magic-byte format detection (`PHUF` vs `GGUF`) independent of file extension.
  - **PHOTON Native**: Multi-level Hierarchical Encoder/Decoder, GQA, RoPE, RMSNorm, SwiGLU, `RecGen` (top-level `KV^(L)` only) and `HierGen`, plus `F32`/`F16`/`Q8_0` `.phuf` `mmap` loader and SafeTensors converter.
  - **Standard GGUF (`llama.cpp`)**: Full quantization support (`Q4_K_M`, `Q8_0`, `F16`, etc.), Apple Silicon Metal GPU offload + automatic CPU fallback, FlashAttention, native GGUF Jinja/built-in chat templates, and **Prefix KV Cache** (`prompt_tokens_details.cached_tokens`).
- **Multi-Model Hosting (`ModelRegistry`)**
  - Register multiple `--model` files or auto-discover models via `--models-dir <dir>` (header-only fast metadata probing).
  - Lazy loading on first request with LRU eviction (`--max-loaded-models`).
- **Drop-In OpenAI & Ollama-Compatible Server + Coding-Agent Integration**
  - OpenAI endpoints: `GET /health`, `GET /v1/models`, `GET /v1/models/<id>`, `POST /v1/chat/completions` (non-streaming JSON & SSE `stream: true`, streaming + non-streaming `<tool_call>` extraction into OpenAI `tool_calls`), `POST /v1/completions`, `POST /v1/tokenize`.
  - Ollama-compatible endpoints (`--ollama-compat`): `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/chat`, `POST /api/generate`.
  - Supports `--socket /path/to/Phollama.sock`, `--stdio`, and `Phollama count-tokens` (`stdin` to integer token count).

## Build & Test

Full build (PHOTON + statically linked `llama.cpp` with embedded Metal GPU support; requires `cmake` and a C++20 compiler):

```sh
git submodule update --init --recursive
make -j
make test
```

Zero-dependency PHOTON-only build (no CMake / no `llama.cpp` required):

```sh
make photon-only
make test-photon-only
# or via CMake:
cmake -B build_photon_only -DPHOLLAMA_ENABLE_LLAMACPP=OFF && cmake --build build_photon_only -j
```

## Quick Start

### 1. Run CLI Inference, Inspect, or List Models

```sh
# Inspect any .phuf or .gguf model
./build/Phollama inspect path/to/model.gguf

# List all PHUF and GGUF models in a directory
./build/Phollama models --models-dir ./models

# Run a GGUF model with chat template & Metal GPU
./build/Phollama run path/to/model.gguf --chat -p "Explain PHOTON in 3 bullets" --max-tokens 128

# Benchmark GGUF Cold Prefill vs Prefix-Cached Prefill (or PHOTON HierGen vs RecGen)
./build/Phollama bench --model path/to/model.gguf --prompt-tokens 128 --gen-tokens 64
```

### 2. Serve Multiple Models (PHOTON + GGUF)

```sh
# Serve an entire directory of .phuf and .gguf models over TCP (default 127.0.0.1:11435)
./build/Phollama serve --models-dir ./models --port 11435 --ollama-compat

# Or serve explicit models over Unix Domain Socket or stdio pipes
./build/Phollama serve --model model-a.gguf --model model-b.phuf --socket /tmp/Phollama.sock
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
