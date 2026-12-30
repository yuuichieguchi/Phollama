<p align="center">
  <img alt="Phollama: Single-binary C++20 Local LLM Server" src="assets/phollama-header.jpg" width="100%">
</p>

<p align="center">
  <a href="https://github.com/yuuichieguchi/Phollama/releases/latest"><img alt="Download latest release" src="https://img.shields.io/github/v/release/yuuichieguchi/Phollama?label=download&color=1f9d73"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-3c9a2e"></a>
  <a href="https://github.com/sponsors/yuuichieguchi"><img alt="Sponsor on GitHub" src="https://img.shields.io/badge/Sponsor-db61a2?logo=GitHub-Sponsors&logoColor=white"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

Phollama runs language models locally from a single C++20 executable or native Desktop App. Chat in the Desktop App, browser, or terminal, or connect a coding agent to the local HTTP server. The Web UI is embedded in the executable. Once you have the model, you can chat offline.

The llama.cpp backend loads GGUF files, supported Hugging Face SafeTensors directories and Ollama manifests. The PHOTON backend runs [RecGen and HierGen](https://arxiv.org/html/2512.20687v2) models in `.phuf` or `.photon` format. On Apple Silicon, the standard build uses Metal and Accelerate.

![Phollama Web UI showing a conversation and code output](assets/phollama-demo.gif)

*Phollama v0.17.0 Embedded Web UI overview showcasing verified metrics on Apple M1 Pro 32GB + external USB SSD (`/Volumes/SP_SSD_1TB`) + local NVMe cache: 43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2` (`22.09 tok/s` at 32 GB, `15.64 tok/s` at `8.95 GiB RSS` with 16 GiB cap, `14.78 tok/s` at `7.28 GiB RSS` with 32K context, `Swap +0`), 17.1 GB `Nemotron-30B` MXFP4 GGUF (`32.50` / `13.38 tok/s`), and zero-conversion 17.8 GB MLX 4-bit SafeTensors (`45.29 tok/s`), beating `Magnitude 0.3.50` by 1.42x to 2.46x. See the [benchmark guide](docs/BENCHMARKS.md) for the cold three-turn terminal chat protocol.*

## Why Phollama?

- **Run large MoE models beyond RAM without swap**: Stream 30B to 475B+ MoE weights on 16 to 32 GB Macs and 12 to 24 GB discrete GPUs using Direct-I/O expert caching, pinned async PCIe DMA, load-time mixed-precision quantization, a persistent disk KV cache that survives restarts, and Tiered Virtual KV (`NVMe-VKV`, configurable in Desktop App Controls or via `--kv-virtual`) for long-context Direct-I/O KV paging ([model & memory settings](docs/en/model-settings.md)).
- **Zero-conversion GGUF, SafeTensors, MLX 4-bit & Ollama support**: Load existing checkpoints and embedded vision weights directly in place without creating duplicate files, with native DFlash-2 / MTP speculative decoding and [multi-model fusion](docs/en/model-fusion.md).
- **Remote SSH & detached sessions**: Connect the Desktop App, Web UI, or CLI (`Phollama remote`, `chat --remote`) to remote Linux, macOS, or Windows (OpenSSH) hosts with automatic user-space bootstrap and server-owned session runs that continue running even when the client disconnects or shuts down, then re-attach live on reconnect ([usage](docs/en/usage.md)).
- **Single C++20 binary + native Desktop App, ready for coding agents**: Ships an embedded Web UI, lightweight native desktop app (`macOS` / `Linux` / `Windows`), cross-platform **Computer Use** (shared native OS driver for Desktop UI and external MCP agents via `PhollamaDesktop --mcp-computer-use` or `Phollama mcp-server --computer-use`), terminal TUI/chat, MCP client & server, and OpenAI / Anthropic / Ollama APIs with workspace-grounded file edits, mid-`<think>` steering, and KV branching ([usage](docs/en/usage.md), [coding agents](docs/CODING_AGENTS.md)).
- **Verified real-hardware throughput & memory discipline**: On **Apple M1 Pro 32GB + External USB SSD (`/Volumes/SP_SSD_1TB`) + Local NVMe cache** (cold 3-turn `serve --tui` + `chat` vs. `Magnitude 0.3.50`), Phollama `v0.17.0` achieves **1.42x to 2.46x** faster decode (**`22.09 tok/s`** on 43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2`, **`32.50 tok/s`** on 17.1 GB `Nemotron-30B` MXFP4 GGUF, **`45.29 tok/s`** on 17.8 GB MLX 4-bit SafeTensors) while holding 16 GiB-capped runs to **`7.28 to 10.33 GiB RSS`** with `Swap +0` ([benchmarks](docs/BENCHMARKS.md)).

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

### Desktop App

1. Launch the app:
   - **macOS**: Open **Phollama** from `Applications` (or run `open -a Phollama`).
   - **Windows**: Open **Phollama** from the Start Menu or Desktop shortcut.
   - **Linux**: Run `PhollamaDesktop`.
2. The Desktop App starts and stops the local inference server automatically in the background.
3. On first launch without a local model, the 2-step **Setup Wizard** opens automatically:
   - **1. Storage Disk**: Pick where models are stored (internal disk or an external SSD/drive, with an option to move existing local models).
   - **2. Choose Model**: Select an existing local model or download a recommended model for your hardware in one click, then start chatting.

Use **Models** in the top bar anytime to download or switch models, **Setup** to change the storage disk, and **Connect Agents** to copy client configurations for Claude Code, Codex CLI, Cursor, Cline, or Aider. Installing the Desktop App also puts `Phollama` CLI on your `PATH`.

### CLI / TUI

**Download a model and start the server** (models are saved in `~/.phollama/models` or `$PHOLLAMA_MODELS`):

```sh
Phollama doctor                 # optional: inspect hardware fit and recommended catalog models
Phollama pull qwen2.5-coder:0.5b
Phollama serve --tui            # omit --tui to run without the terminal dashboard
```

**Or serve an existing local model** (GGUF file, Hugging Face SafeTensors / MLX 4-bit directory, or Ollama manifest):

```sh
Phollama serve /path/to/model.gguf --port 11435
```

Once the server is running (default port `11435`), open [http://127.0.0.1:11435/](http://127.0.0.1:11435/) in a browser, run `Phollama chat` in a second terminal (or `Phollama run /path/to/model.gguf` for a standalone one-process terminal session), or run `Phollama connect` to configure coding agents. Press `Ctrl+C` in the server terminal to stop it.

**Large MoE & Dense models on 16 to 32 GB RAM / external SSDs:** Models whose weights exceed swap-free RAM/VRAM headroom (`1x-3x RAM` MoE GGUF, MLX 4-bit SafeTensors, and `DeepSeek-V4.1-Flash-1214`) automatically enable zero-swap Direct-I/O expert streaming (`--cpu-moe`, `--moe-cache-mib`, `--lazy-mode on`, with `--moe-cache-aware` auto-enabled on slower `< 450 MB/s` drives while fast NVMe preserves exact routing, Two-Pass UMA async GPU/NVMe overlap, and `256 KiB` decode striping), keep built-in NextN MTP (`blk.40`) enabled on `qwen4exp` (`>= 16 GiB` RAM) alongside `128K` `NVMe-VKV`, and pair local sibling `DFlash2` draft models with no extra flags. Large 16-bit dense SafeTensors models (such as `Muse-Glimmer-1.5-30B` and `gemma-4-31B-it`) that exceed swap-free UMA headroom automatically apply `--dense-quant q8_0` or `q4_0` and pair local companion `DFlash-2` drafters automatically. You can also apply load-time quantization (`--fast`, `--moe-quant`, or `--hyper-fast`):

```sh
# Zero-swap auto-streaming from an external SSD (GGUF, SafeTensors, or MLX 4-bit)
export PHOLLAMA_MODELS=/Volumes/ExternalSSD/phollama-models
Phollama pull deepseek-v4.1-flash:iq2_xxs
Phollama serve "$PHOLLAMA_MODELS"/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-*.gguf --tui

# Load-time quantization on an existing 35B MoE Ollama manifest, or --hyper-fast with DFlash-2 draft pairing
Phollama serve /path/to/manifests/registry.ollama.ai/library/qwen4/35b-a3b --fast --moe-quant q2_k
Phollama serve /path/to/Muse-Glimmer-1.5-30B --hyper-fast
```

See [Model and memory settings](docs/en/model-settings.md) for all quantization, MoE streaming, multi-GPU, and KV cache options.

## Documentation

- [Usage](docs/en/usage.md): Web UI, remote SSH and detached sessions, terminal chat, monitoring, client connections and HTTP API.
- [Model Fusion](docs/en/model-fusion.md): combine multiple models with `weight_merge`, `logit_ensemble`, `proxy_tuning`, `think_relay` and `moa`.
- [Model and memory settings](docs/en/model-settings.md): MoE quantization, caches, speculative decoding and PHOTON conversion.
- [Updating and other platforms](docs/en/platforms.md): updates, Windows, source builds and Docker.

[All guides](docs/en/README.md) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md) · [Coding agents](docs/CODING_AGENTS.md) · [Windows](docs/WINDOWS.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md)

## License

[MIT](LICENSE)
