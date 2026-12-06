# Phollama

**Phollama** (`./build/Phollama`) is a standalone, zero-dependency C++20 inference engine and OpenAI-compatible local server purpose-built for **PHOTON** (*Parallel Hierarchical Operation for TOp-down Networks*, [arXiv:2512.20687v2](https://arxiv.org/html/2512.20687v2)).

Standard local LLM servers (`llama.cpp`, Ollama, LM Studio) assume flat token-by-token autoregressive decoding and cannot load or execute PHOTON's multi-resolution hierarchical encoder, top-down local parallel decoders, or recursive top-level KV-cache updates (`RecGen`). Phollama implements the complete PHOTON execution graph in a single native binary—accelerated on Apple Silicon via `Accelerate` AMX/BLAS + ARM NEON—serving `/v1/chat/completions`, `/v1/models`, and `/health` over **TCP**, **Unix Domain Sockets**, and **stdio pipes**.

## Key Features

- **Native PHOTON Architecture (`arXiv:2512.20687v2`)**
  - Multi-level **Hierarchical Encoder** with both pure-concatenation (`concat`) and linear-projection (`concat+linear`) Context Chunkers, Grouped-Query Attention (GQA), RoPE, RMSNorm, and SwiGLU.
  - Multi-level **Hierarchical Decoder** with learned starting latents, Context Converters, and strictly bounded `O(R_l + C_l)` local causal KV windows.
  - Supports both **`RecGen`** (Section 2.3.3: retains *only* top-level `KV^(L)` and updates directly from bottleneck reconstructions without bottom-up re-encoding) and **`HierGen`** (Section 2.3.2: exact multi-level encoder KV updates), including arbitrary non-multiple prompt lengths.
- **PHUF Single-File `mmap` Format & SafeTensors Converter**
  - Zero-copy `mmap` model loading in `.phuf` (*PHOTON Unified Format*) with `F32`, `F16`, and GGML-style 32-element symmetric `Q8_0` block quantization.
  - Built-in converter (`Phollama convert`) from HuggingFace-style `config.json` + `model.safetensors` (+ optional `tokenizer.json`) into quantized `.phuf` files.
- **Drop-In OpenAI & Coding-Agent Managed Server**
  - Serves `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` (both non-streaming JSON and SSE `stream: true`, structured function calling, and real-time `x_photon_metrics` KV-reduction telemetry), plus optional `--ollama-compat` endpoints (`/api/tags`, `/api/show`, `/api/chat`).
  - Supports `--socket /path/to/Phollama.sock`, `--stdio`, and `Phollama count-tokens` (`stdin` to integer token count) for zero-port-conflict managed integration with terminal coding agents.

## Build & Test (Zero External Dependencies)

Requires only a C++20 compiler (`clang++` or `g++`; automatically links `Accelerate.framework` on macOS):

```sh
make -j
make test
```

## Quick Start

### 1. Generate a runnable toy PHOTON model (or convert a SafeTensors checkpoint)

```sh
# Create a runnable 2-level (C_1=4, C_2=4, B=16) Q8_0 PHOTON model for testing
./build/Phollama init-toy --out photon-toy.phuf --quant q8_0

# Inspect hierarchy layers and KV-cache reduction vs. Vanilla Transformer up to 1M context
./build/Phollama inspect photon-toy.phuf
```

To convert a trained PyTorch / SafeTensors PHOTON checkpoint:

```sh
python3 scripts/export_pytorch_to_safetensors.py \
  --checkpoint path/to/photon_weights.pt \
  --config path/to/config.json \
  --tokenizer path/to/tokenizer.json \
  --out-dir ./photon_hf_dir

./build/Phollama convert --in ./photon_hf_dir --out ./photon-model-q8.phuf --quant q8_0
```

### 2. Run CLI Generation or Benchmark `RecGen` vs `HierGen`

```sh
./build/Phollama run photon-toy.phuf -p "Hello PHOTON!" --mode recgen --max-tokens 64
./build/Phollama bench --model photon-toy.phuf --prompt-tokens 128 --gen-tokens 64
```

### 3. Start the OpenAI-Compatible Server (TCP or Unix Socket)

```sh
# TCP server (default 127.0.0.1:11435)
./build/Phollama serve --model photon-toy.phuf --port 11435 --mode recgen

# Or Unix Domain Socket server
./build/Phollama serve --model photon-toy.phuf --socket /tmp/Phollama.sock
```

Every `/v1/chat/completions` response includes live PHOTON memory telemetry under `x_photon_metrics`:

```json
{
  "mode": "recgen",
  "prefill_ms": 1.42,
  "decode_ms": 3.18,
  "tokens_per_sec": 10062.89,
  "global_kv_bytes": 4096,
  "local_kv_bytes": 6144,
  "vanilla_equivalent_kv_bytes": 131072,
  "kv_reduction_ratio": 12.8
}
```

## License

MIT License. See [`LICENSE`](LICENSE).
