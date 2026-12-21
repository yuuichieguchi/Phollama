# Phollama

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

Phollama runs language models locally from a single C++20 executable. Chat in a browser or terminal, or connect a coding agent to the local HTTP server. The Web UI is embedded in the executable. Once you have the model, you can chat offline.

The llama.cpp backend loads GGUF files, supported Hugging Face SafeTensors directories and Ollama manifests. The PHOTON backend runs [RecGen and HierGen](https://arxiv.org/html/2512.20687v2) models in `.phuf` or `.photon` format. On Apple Silicon, the standard build uses Metal and Accelerate.

![Phollama Web UI showing a conversation and code output](assets/phollama-demo.gif)

*Embedded Web UI overview showcasing 475.3 GiB DeepSeek-V4.1-Flash-1214 metrics from a 32 GB M1 Pro Mac + external USB HDD (~50-70 MB/s) + local NVMe cache (2.90 tok/s 3-turn avg decode, 36.95 s 3-turn cold prefill, zero swap). See the [benchmark guide](docs/BENCHMARKS.md) for the cold three-turn terminal chat protocol.*

## Why Phollama?

- **Built for memory-constrained MoE & long prompts**: Streaming MoE/dense quantization, Direct-I/O weight caching, and a persistent disk Radix KV cache that survives restarts.
- **Verified benchmark (32 GB M1 Pro + external USB SSD, `Qwen4-35B-A3B` cold 3-turn chat)**: **1.34×** faster decode (`37.22` vs `27.77 tok/s`), **2.13×** faster total prefill (`1,080.9` vs `2,298.3 ms`), and **1.69×** faster cold boot (`37.94` vs `64 s`) than Strata `v0.2.34` (`Compact`) with zero extra swap ([benchmarks](docs/BENCHMARKS.md)).
- **Verified benchmark (32 GB M1 Pro + external USB SSD, 12-tool agentic prompt)**: Lossless NVFP4 achieved **2.63×** faster cold prefill, **10.5×** faster post-restart KV resume, and **>56×** fewer VM swapouts than Strata `v0.1.77-metal` ([benchmarks](docs/BENCHMARKS.md)).

## Installation

**macOS (Apple Silicon) & Linux x86-64** (NVIDIA CUDA 12, driver-only, no CUDA Toolkit required):

```sh
curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh
```

**Windows x86-64** (PowerShell, auto-detects NVIDIA CUDA 12 driver or falls back to CPU):

```powershell
irm https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.ps1 | iex
```

For Docker, source builds, platform details and updates, see [Updating and other platforms](#updating-and-other-platforms).

## Quick Start

Choose **one** of the following ways to start the server. If you already have a model, replace the example path with your GGUF file, SafeTensors directory or Ollama manifest.

```sh
Phollama serve /path/to/model.gguf --port 11435
```

**No model yet?** Download Qwen2.5-Coder 0.5B Instruct into `~/.phollama/models` (or `$PHOLLAMA_MODELS`), then start the server.

```sh
Phollama pull qwen2.5-coder:0.5b
Phollama serve --port 11435
```

**Already have a 35B MoE model on a 32 GB Mac?** This example uses an existing Ollama manifest and quantizes weights at load time. Adjust the path to your model store.

```sh
Phollama serve /path/to/manifests/registry.ollama.ai/library/qwen4/35b-a3b --fast --moe-quant q2_k --port 11435
```

**Running `Muse-Glimmer-1.5-30B` on a 32 GB Mac with `--hyper-fast`:** Quantizes dense weights to Q4_0 with a Q8_0 KV cache and automatically pairs a local sibling `Muse-Glimmer-1.5-30B-assistant` SafeTensors directory (or downloads the companion INT4 DFlash-2 draft GGUF into `~/.phollama/drafts/`) for lossless speculative decoding (`13.69 tok/s` 3-turn cold chat average, up to `17.41 tok/s` on code turns vs `10.58 tok/s` with `--fast`, `17.65 GiB` Process Mem, zero swap on a 32 GB Apple M1 Pro + external USB SSD + local NVMe cache).

```sh
Phollama serve /path/to/Muse-Glimmer-1.5-30B --hyper-fast --port 11435
```

**Running `deepseek-ai/DeepSeek-V4.1-Flash-1214` on an M1 Pro (32 GB RAM) + external storage (Experimental):** On `<= 40 GiB` RAM, Phollama auto-tunes `--cpu-moe`, `--dense-quant q4_k`, `--moe-cache-mib` (up to `10240`), `--moe-cache-aware`, `--lazy-mode on`, `F_NOCACHE=1` Direct-I/O for both MXFP4 experts & 256 MiB Engram lookup cache, Q8_0 KV cache, and `--batch-size 256` with no extra flags required:

```sh
export PHOLLAMA_MODELS=/Volumes/ExternalSSD/phollama-models

# Option A: Split GGUF (~280 GiB storage)
Phollama pull deepseek-v4.1-flash:iq2_xxs
Phollama serve "$PHOLLAMA_MODELS"/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-*.gguf --tui

# Option B: Native Hugging Face SafeTensors directory (~475.3 GiB storage, zero conversion)
# All optimal 32 GB flags above are applied automatically (override explicitly if needed)
Phollama pull deepseek-v4.1-flash
Phollama serve "$PHOLLAMA_MODELS"/DeepSeek-V4.1-Flash-1214 --tui
```

Leave the server running and open [http://127.0.0.1:11435/](http://127.0.0.1:11435/). Press Ctrl+C in the server terminal to stop it.

## Chat and manage models

- **Chat** streams responses, saves threads in the browser and supports file attachments up to 512 KB. Expand the reasoning panel or preview HTML, SVG and JavaScript in a sandboxed frame.
- **Models** shows the local hardware profile, estimated memory fit and download progress. Downloads require network access and a build with libcurl.
- **Arena** compares two models side by side. Register both with `Phollama serve --model ./a.gguf --model ./b.gguf` and select them in Arena.
- **Fusion** opens Model Fusion Studio to combine multiple models via on-the-fly weight merging (`linear` / `slerp`), token-level logit fusion / Proxy Tuning, Think Relay, or Mixture-of-Agents.
- **Thinking Budget** controls reasoning. Answer Room reserves tokens for the final response. The telemetry panel shows memory use, active slots, cache hits and draft acceptance.
- **Connect Agents** provides client configuration examples. Use `--no-ui` to disable the Web UI.

For a terminal session, run `Phollama run /path/to/model.gguf`. Add `-p "Explain this algorithm."` for a single request. To reuse a running server, open a second terminal and run `Phollama chat`. Use `/clear` to reset the conversation and `/exit` to quit.

```sh
# Terminal 1
Phollama serve /path/to/model.gguf --tui
```

```sh
# Terminal 2
Phollama chat
```

Run `Phollama top` to monitor an existing server. Use the arrow keys to switch views, `c` to clear the prefix cache, `x` to cancel generation and `q` to quit the monitor.

## Connect clients

`Phollama doctor` estimates which catalog models fit in memory. `Phollama connect` prints settings for Claude Code, Codex CLI, OpenCode, Cursor, Cline, Aider, OpenClaw and Ollama clients. See the [coding agent guide](docs/CODING_AGENTS.md).

```sh
Phollama doctor --json
Phollama connect
Phollama connect codex --url http://127.0.0.1:11435
```

| Client or service | Endpoint |
| --- | --- |
| OpenAI-compatible clients | `/v1/chat/completions`, `/v1/responses` |
| Anthropic-compatible clients | `/v1/messages`, `/v1/messages/count_tokens` |
| Ollama clients | `/api/chat` and `/api/tags` with `serve --ollama-compat` |
| Model management | `GET /v1/models`, `GET /v1/catalog`, `POST /v1/models/pull`, `POST /v1/models/fusion`, `POST /v1/models/fusion/delete` |
| Monitoring | `GET /ready`, `GET /metrics`, `GET /v1/telemetry` |

The server binds to `127.0.0.1` by default. For LAN access, add `--access lan`. Unless you supply `--api-key`, Phollama generates a key at startup. Clients send it in `Authorization: Bearer <key>` or `x-api-key`. Use `--cors-origin` to allow a specific browser origin. See [Security](SECURITY.md).

## Model Fusion

Combine multiple local models directly in the **Embedded Web UI** (**Fusion** button → **Model Fusion Studio**), via CLI flags (`serve`, `run`, `inspect`, `bench`), or through the HTTP API.

**Choosing a fusion mode:**

- **"Mix strengths of multiple models with zero extra inference latency or memory"** → **`weight_merge`** (`linear` / `slerp`): Interpolates weights on the fly at load time with zero intermediate disk files, running at single-model speed and VRAM.
- **"Blend per-token probabilities across same-tokenizer models without modifying weights"** → **`logit_ensemble`**: Combines each model's log-softmax distribution with custom weights at every decoding step.
- **"Inject behavior or specialization from small models into a large base model without retraining it"** → **`proxy_tuning`**: Steers a large base model at token level via `Base + α·(Expert − SmallBase)` using a small tuned/base pair.
- **"Combine different architectures (e.g., a strong reasoning model + a natural-writing model)"** → **`think_relay`**: Stage 1 Reasoner generates `<think>...</think>`, and Stage 2 Writer generates the final response, each using its own native tokenizer and chat template.
- **"Have multiple different architectures draft candidate answers and synthesize one best response"** → **`moa`** (Mixture-of-Agents): Multiple Proposers draft independently and an Aggregator refines and merges them into one final answer.

| Mode (`--fusion`) | Best for | Key options |
| --- | --- | --- |
| `weight_merge` | Zero runtime overhead (single-model speed & memory) across GGUF, SafeTensors, and Ollama manifests | `--merge-method linear\|slerp`, `--slerp-t <0..1>`, `--fusion-weights <w1,w2,...>`, `--dense-quant`, `--moe-quant` |
| `logit_ensemble` | Token-level probability fusion across same-tokenizer models | `--fusion-weights <w1,w2,...>`, `--raw-logits` (disable log-softmax normalization) |
| `proxy_tuning` | Steering a large base model with small tuned/base pair (`Base + α·(Expert − SmallBase)`) | `--proxy-alpha <f>`, `--raw-logits` |
| `think_relay` | Cross-architecture two-stage relay (Stage 1 Reasoner `<think>` → Stage 2 Writer final answer) | Each stage uses its own native tokenizer and chat template |
| `moa` | Cross-architecture Mixture-of-Agents (multiple Proposers → Aggregator synthesis) | `--moa-aggregator <model>`, `--moa-proposer-tokens <n>` |

```sh
# 1. On-the-fly SLERP weight merge (runs as one model)
Phollama serve --model ./Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --model ./Qwen3-4B-Thinking-2507-Q4_K_M.gguf \
  --fusion weight_merge --merge-method slerp --slerp-t 0.5 \
  --dense-quant q8_0 --fusion-alias qwen3-4b-slerp

# 2. Token-level logit ensemble (same tokenizer)
Phollama serve --model ./a.gguf --model ./b.gguf \
  --fusion logit_ensemble --fusion-weights 0.6,0.4

# 3. Proxy Tuning (Large Base + alpha * (Small Expert - Small Base))
Phollama serve --model ./Qwen3-8B-Q4_K_M.gguf \
  --model ./Qwen3-4B-Thinking-2507-Q4_K_M.gguf \
  --model ./Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --fusion proxy_tuning --proxy-alpha 0.6

# 4. Cross-architecture Think Relay (Reasoner -> Writer)
Phollama serve --model ./reasoner.gguf --model ./writer.gguf \
  --fusion think_relay --fusion-alias relay

# 5. Mixture-of-Agents (Proposers -> Aggregator)
Phollama serve --model ./proposer-a.gguf --model ./proposer-b.gguf \
  --fusion moa --moa-aggregator ./proposer-a.gguf --moa-proposer-tokens 224
```

**HTTP API:** Register a persistent virtual/merged model with `POST /v1/models/fusion` (unload via `POST /v1/models/fusion/delete` or `DELETE /v1/models/<id>`), or pass an inline `"fusion"` object to `POST /v1/chat/completions`, `POST /v1/responses`, `POST /v1/completions`, or `POST /api/chat` (inline fusion supports `logit_ensemble`, `proxy_tuning`, `think_relay`, and `moa`; create `weight_merge` models once via `POST /v1/models/fusion`).

```sh
curl -s http://127.0.0.1:11435/v1/models/fusion \
  -H 'Content-Type: application/json' \
  -d '{"mode":"think_relay","alias":"my-relay","models":["reasoner","writer"]}'
```

## Model and memory settings

Run `Phollama --help` for the full option list. These settings depend on the model and backend.

| Goal | Options |
| --- | --- |
| Reduce memory use for supported MoE models | `--moe-quant auto` selects an expert quantization based on memory. `--fast` also quantizes dense weights. Quantization can affect output quality. |
| Keep experts on the CPU with a GPU cache | `--cpu-moe --moe-cache-mib 4096` |
| Cache-aware MoE routing (experimental) | `--moe-cache-aware` enables guarded L1/L2 cache-aware expert routing on large MoE models while preserving exact routing on edge layers (off by default). |
| Reduce KV cache size | `--cache-type-k q8_0 --cache-type-v q4_0` |
| Reuse prompt prefixes across restarts | `--kv-cache-dir ~/.cache/phollama/kv --kv-cache-max-mib 4096` |
| Serve several requests | `--parallel 4 --ctx-size 32768` increases the memory required for context (`serve` defaults to `--parallel 4`; pass `--parallel 1` on 4 to 8 GiB VRAM GPUs to minimize KV cache VRAM). |
| Accelerate `Muse-Glimmer-1.5-30B` with companion DFlash-2 | `--hyper-fast` applies Q4_0 dense quantization, Q8_0 KV cache, and single-slot UMA defaults, and auto-pairs the official DFlash-2 drafter (using a local `Muse-Glimmer-1.5-30B-assistant` directory or downloading the INT4 draft GGUF into `~/.phollama/drafts/`). |
| Try speculative decoding | Use `--spec-ngram` for repeated text or `--draft-model ./draft.gguf` for a compatible draft model. Gains depend on the workload and verification cost. |

For example, to serve a directory of models with a persistent KV cache, run

```sh
Phollama serve --models-dir ~/.phollama/models --parallel 2 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --kv-cache-dir ~/.cache/phollama/kv --kv-cache-max-mib 4096 --tui
```

### PHOTON conversion

The optional PyTorch export step requires Python and the dependencies listed in the [export script](scripts/export_pytorch_to_safetensors.py).

```sh
python3 scripts/export_pytorch_to_safetensors.py \
  --checkpoint path/to/photon_weights.pt --config path/to/config.json \
  --tokenizer path/to/tokenizer.json --out-dir ./photon_hf_dir
Phollama convert --in ./photon_hf_dir --out ./photon-model-q8.phuf --quant q8_0
Phollama run ./photon-model-q8.phuf --mode hiergen -p "Explain hierarchical context compression."
```

## Updating and other platforms

### Apple Silicon macOS & Linux x86-64

Use the [Installation](#installation) command above. If it prints an instruction to update `PATH`, run that command before starting Phollama. Set `PHOLLAMA_VERSION` or `PHOLLAMA_INSTALL_DIR` to override the release or installation directory.

Run `Phollama update --check` to check for a new version and `Phollama update` to install it (supported on Apple Silicon macOS and prebuilt Linux x86_64 CUDA). Restart running servers to use the new executable.

On Linux x86_64, the prebuilt CUDA 12 archive bundles `libcudart.so.12`, `libcublas.so.12`, and `libcublasLt.so.12`, so only a CUDA 12 compatible NVIDIA driver is required (no CUDA Toolkit). `install.sh` places the binary in `${INSTALL_DIR}` and the runtime libraries in the sibling `lib/phollama/` directory (or `${INSTALL_DIR}/lib/` for non-`bin` directories).

### Windows x86-64

Use the [Installation](#installation) PowerShell command above. When an NVIDIA GPU driver is detected and the release includes the CUDA 12 package (`phollama-windows-x86_64-cuda.zip`, driver-only, no CUDA Toolkit required), `install.ps1` selects it automatically; otherwise it installs the CPU package. Set `$env:PHOLLAMA_BACKEND = 'cuda'` or `'cpu'` to override, and close Phollama before rerunning the installer to update.

See [Windows build and testing](docs/WINDOWS.md) to build CPU or CUDA executables from source.

### Linux and macOS source builds

Install Git, Make, CMake 3.20 or newer, a C++20 compiler and the libcurl development files. Clone with submodules to include llama.cpp.

```sh
git clone --recursive https://github.com/yuuichieguchi/Phollama.git
cd Phollama
make -j
make test
./build/Phollama --version
```

For NVIDIA CUDA builds on Linux (requires CUDA Toolkit), pass `CUDA=1`:

```sh
make CUDA=1 -j
```

For a PHOTON-only build, use `make photon-only` and `make test-photon-only`.

### Docker

From a recursive checkout, put models in `~/.phollama/models` (or set `PHOLLAMA_MODELS`) and run `docker compose up --build -d`. The [Compose configuration](docker-compose.yml) mounts that directory at `/models` and publishes port 11435 on the host loopback interface.

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md) · [Coding agents](docs/CODING_AGENTS.md) · [Windows](docs/WINDOWS.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md)

## License

[MIT](LICENSE)
