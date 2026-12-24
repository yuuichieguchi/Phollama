<p align="center">
  <img alt="Phollama: Single-binary C++20 Local LLM Server" src="assets/phollama-header.jpg" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

Phollama runs language models locally from a single C++20 executable. Chat in a browser or terminal, or connect a coding agent to the local HTTP server. The Web UI is embedded in the executable. Once you have the model, you can chat offline.

The llama.cpp backend loads GGUF files, supported Hugging Face SafeTensors directories and Ollama manifests. The PHOTON backend runs [RecGen and HierGen](https://arxiv.org/html/2512.20687v2) models in `.phuf` or `.photon` format. On Apple Silicon, the standard build uses Metal and Accelerate.

![Phollama Web UI showing a conversation and code output](assets/phollama-demo.gif)

*Phollama v0.17.0 Embedded Web UI overview showcasing verified metrics on Apple M1 Pro 32GB + external USB SSD (`/Volumes/SP_SSD_1TB`) + local NVMe cache: 43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2` (`22.09 tok/s` at 32 GB, `15.64 tok/s` at `8.95 GiB RSS` with 16 GiB cap, `14.78 tok/s` at `7.28 GiB RSS` with 32K context, `Swap +0`), 17.1 GB `Nemotron-30B` MXFP4 GGUF (`32.50` / `13.38 tok/s`), and zero-conversion 17.8 GB MLX 4-bit SafeTensors (`45.29 tok/s`), beating `Magnitude 0.3.50` by 1.42x to 2.46x. See the [benchmark guide](docs/BENCHMARKS.md) for the cold three-turn terminal chat protocol.*

## Why Phollama?

- **Run large MoE models beyond RAM without swap**: Stream 30B to 475B+ MoE weights on 16 to 32 GB Macs and 12 to 24 GB discrete GPUs using Direct-I/O expert caching, pinned async PCIe DMA, load-time mixed-precision quantization, and a persistent disk KV cache that survives restarts ([model & memory settings](docs/en/model-settings.md)).
- **Zero-conversion GGUF, SafeTensors, MLX 4-bit & Ollama support**: Load existing checkpoints and embedded vision weights directly in place without creating duplicate files, with native DFlash-2 / MTP speculative decoding and [multi-model fusion](docs/en/model-fusion.md).
- **Single C++20 binary + native Desktop App, ready for coding agents**: Ships an embedded Web UI, lightweight native desktop app (`macOS` / `Linux` / `Windows`), terminal TUI/chat, MCP client & server, and OpenAI / Anthropic / Ollama APIs with workspace-grounded file edits, mid-`<think>` steering, and KV branching ([usage](docs/en/usage.md), [coding agents](docs/CODING_AGENTS.md)).
- **Verified real-hardware throughput & memory discipline**: On **Apple M1 Pro 32GB + External USB SSD (`/Volumes/SP_SSD_1TB`) + Local NVMe cache** (cold 3-turn `serve --tui` + `chat` vs. `Magnitude 0.3.50` and `Phollama v0.16.0`), Phollama `v0.17.0` achieves **1.42x to 2.46x** faster decode (**`22.09 tok/s`** on 43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2`, **`32.50 tok/s`** on 17.1 GB `Nemotron-30B` MXFP4 GGUF, **`45.29 tok/s`** on 17.8 GB MLX 4-bit SafeTensors) while holding 16 GiB-capped runs to **`7.28 to 10.33 GiB RSS`** with `Swap +0` ([benchmarks](docs/BENCHMARKS.md)).

## Installation

**macOS (Apple Silicon) & Linux (NVIDIA CUDA / AMD HIP / Intel SYCL, aarch64 CUDA):**

```sh
# CLI / TUI
curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh

# Desktop App (includes CLI / TUI)
curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | PHOLLAMA_INSTALL_DESKTOP=1 sh
```

**Windows (x86-64, NVIDIA CUDA / CPU):**

```powershell
# CLI / TUI
irm https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.ps1 | iex

# Desktop App (includes CLI / TUI)
$env:PHOLLAMA_INSTALL_DESKTOP='1'; irm https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.ps1 | iex
```

For backend overrides (`PHOLLAMA_BACKEND`), Docker, source builds, platform details, and updates, see [Updating and other platforms](docs/en/platforms.md).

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

**Running `deepseek-ai/DeepSeek-V4.1-Flash-1214` on an M1 Pro (32 GB RAM) + external storage (Experimental):** On `<= 40 GiB` RAM, Phollama auto-tunes `--cpu-moe`, `--dense-quant q4_k`, `--moe-cache-mib` (up to `10240`), `--moe-cache-aware`, `--lazy-mode on`, `F_NOCACHE=1` Direct-I/O for both MXFP4 experts & 256 MiB Engram lookup cache, Q8_0 KV cache, and `--batch-size 256` with no extra flags required.

**UMA budget-aware MoE auto-streaming & native Nemotron-H / MLX 4-bit support:** Any `1x-3x RAM` MoE GGUF or compact 4-bit MLX SafeTensors model whose non-PLE weights exceed swap-free UMA headroom automatically enables `--cpu-moe`, `--moe-cache-mib`, `--moe-cache-aware`, `--lazy-mode on`, and `--batch-size 256`. Split-GGUF `per_layer_token_embd.weight` tables (`>= 256 MiB`) automatically attach an `F_NOCACHE=1` Direct-I/O row cache with async Metal overlap. Local sibling `DFlash2` companion drafts for `Qwen4-35B-A3B` are paired automatically when speculative decoding is enabled (disable with `--no-mtp`). `Nemotron-H` (`nemotron_h` / `nemotron_h_moe`) SafeTensors and MLX 4-bit affine checkpoints (`.weight` + `.scales` + `.biases` -> lossless `Q4_1`) load directly and support zero-RAM per-expert SSD streaming. Set `PHOLLAMA_UMA_CAP_MIB` to bound the effective UMA RAM/VRAM budget for testing or multi-tenant isolation.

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

Leave the server running and open [http://127.0.0.1:11435/](http://127.0.0.1:11435/). To chat in a terminal instead, run `Phollama chat` in a second terminal. Press Ctrl+C in the server terminal to stop it.

## Documentation

- [Usage](docs/en/usage.md): Web UI, terminal chat, monitoring, client connections and HTTP API.
- [Model Fusion](docs/en/model-fusion.md): combine multiple models with `weight_merge`, `logit_ensemble`, `proxy_tuning`, `think_relay` and `moa`.
- [Model and memory settings](docs/en/model-settings.md): MoE quantization, caches, speculative decoding and PHOTON conversion.
- [Updating and other platforms](docs/en/platforms.md): updates, Windows, source builds and Docker.

[All guides](docs/en/README.md) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md) · [Coding agents](docs/CODING_AGENTS.md) · [Windows](docs/WINDOWS.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md)

## License

[MIT](LICENSE)
