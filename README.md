<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/phollama-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/phollama-banner-light.png">
    <img alt="Phollama" src="assets/phollama-banner-light.png" width="460">
  </picture>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

Phollama runs language models locally from a single C++20 executable. Chat in a browser or terminal, or connect a coding agent to the local HTTP server. The Web UI is embedded in the executable. Once you have the model, you can chat offline.

The llama.cpp backend loads GGUF files, supported Hugging Face SafeTensors directories and Ollama manifests. The PHOTON backend runs [RecGen and HierGen](https://arxiv.org/html/2512.20687v2) models in `.phuf` or `.photon` format. On Apple Silicon, the standard build uses Metal and Accelerate.

![Phollama Web UI showing a conversation and code output](assets/phollama-demo.gif)

*Embedded Web UI overview showcasing 475.3 GiB DeepSeek-V4.1-Flash-1214 metrics from a 32 GB M1 Pro Mac + external USB HDD (~50-70 MB/s) + local NVMe cache (2.90 tok/s 3-turn avg decode, 36.95 s 3-turn cold prefill, zero swap). See the [benchmark guide](docs/BENCHMARKS.md) for the cold three-turn terminal chat protocol.*

## Why Phollama?

- **Built for memory-constrained MoE & long prompts**: Streaming MoE/dense quantization with imatrix and sensitivity-based mixed precision (`--imatrix`, `--moe-quant mixed --moe-bpw`, `--sensitivity-profile`), Direct-I/O weight caching, and a persistent disk Radix KV cache that survives restarts.
- **Agentic tool grounding & non-prefix modular KV reuse**: Suffix-Automaton logit constraints eliminate hallucinated edit targets (`--tools-root`), read-only tools and next-turn KV prefill overlap speculatively with token generation, and CacheBlend modular KV composition reuses document chunks across reordered or edited prompts on standard Transformer models ([coding agents](docs/CODING_AGENTS.md), [settings](docs/en/model-settings.md)).
- **Multimodal, multi-GPU, sessions & operator workflows**: Optional `libmtmd` vision input integrated into the main continuous-batching scheduler (with Prefix KV Cache, multi-slot concurrency, MTP/DFlash speculative decoding, and F4-F9 features), automatic embedded SafeTensors vision loading under `--vision auto|on|gpu|cpu` (Qwen4, Qwen3-VL, Qwen2-VL, Muse-Glimmer, DeepSeek-V4.1) without a separate `--mmproj` GGUF, repeatable `Phollama run --image <path>`, OpenAI-compatible image generation (`POST /v1/images/generations`), browser Web Speech dictation, multi-GPU layer/row splitting (`--gpus`, `--layer-split`, `--split-mode`, `--peer-device`, `--pipeline-windows`), disaggregated prefill/decode (`--prefill-gpu`, `--decode-gpu`), discrete CUDA pinned host MoE async PCIe H2D DMA (`--moe-arena-pin-gib`, `--moe-adapt-mid`, `--prefill-skip-tail-layers`), Linux `io_uring` batched cache reads, hot-path MoE co-activation prefetching (`.phca`), native Desktop App (`WKWebView` / `WebKitGTK` / `WebView2`) with a 2-step First-Run Setup Wizard and verified `models dir` / `models move`, official AMD ROCm/HIP, Intel Arc SYCL and Linux aarch64 CUDA release assets (plus `dsv4_hc_post_gated` CUDA/HIP and SYCL fixes for `qwen4exp`), disk-backed sessions with Rewind/Undo, Branch, `/compact`, Workspace & Deliverables sidebar, built-in `Phollama mcp-server`, `SKILL.md` catalogs, pluggable `--safety-gate`, active KV spill (`--kv-spill-dir`), live KV streaming (`--kv-streaming`, `--kv-resident`), dynamic KV growth (`--kv-grow`, `--kv-grow-init`), Hadamard-rotated Q4 KV (`--kv-hadamard`, `hq4_0`), plus `plan`, `setup`, `status`, `stop`, `--daemon`, `--profile`, `--tier`, and `bench compare`.
- **Live agentic reasoning & KV controls (F4, F5, F6, F7, F9)**: Hot-splice guidance mid-`<think>` without dropping SSE (`POST /v1/interject`, or `Cmd+Enter` on macOS / `Ctrl+Enter` on Windows/Linux in the Web UI), autonomously compress idle KV states with KVzip (`--kvzip-ratio`, extending admitted logical context up to `4x` `--ctx-size` when compressed prefixes fit physically) and prewarm edited workspace files via `FSEvents`/`inotify`, roll back broken code blocks in-turn via compiler/LSP verification (`--verify-code`), fork and squash-merge zero-copy KV branches for subagents (`/v1/kv/branches/*`), and enable training-free continuous concept space reasoning inside `<think>` (`--soft-thinking`).
- **Verified benchmark (32 GB M1 Pro + external USB SSD, `Qwen4-35B-A3B` cold 3-turn chat)**: **1.34×** faster decode (`37.22` vs `27.77 tok/s`), **2.13×** faster total prefill (`1,080.9` vs `2,298.3 ms`), and **1.69×** faster cold boot (`37.94` vs `64 s`) than Strata `v0.2.34` (`Compact`) with zero extra swap ([benchmarks](docs/BENCHMARKS.md)).
- **Verified benchmark (32 GB M1 Pro + external USB SSD, 12-tool agentic prompt)**: Lossless NVFP4 achieved **2.63×** faster cold prefill, **10.5×** faster post-restart KV resume, and **>56×** fewer VM swapouts than Strata `v0.1.77-metal` ([benchmarks](docs/BENCHMARKS.md)).

## Installation

### Desktop App (GUI Installer)

Download the latest release installer from [GitHub Releases](https://github.com/yuuichieguchi/Phollama/releases/latest):

- **macOS (Apple Silicon)**: Download `Phollama-v<VER>-macos-arm64.dmg` (Apple Metal, Developer ID signed and Apple notarized), open it, drag `Phollama.app` into `Applications`, and launch.
- **Windows (x86-64)**: Download and run `Phollama-v<VER>-windows-x64-setup.exe` (NVIDIA CUDA 12 built-in with automatic CPU fallback, driver-only).
- **Linux (x86-64)**: Download `Phollama-v<VER>-linux-x86_64.AppImage` (NVIDIA CUDA 12 built-in with automatic CPU fallback), make it executable (`chmod +x`), and run. For **AMD ROCm HIP** or **Intel Arc SYCL**, run `PHOLLAMA_INSTALL_DESKTOP=1 curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh` to auto-detect your GPU backend and install both the native GPU engine and Desktop App together (the AppImage automatically uses your matching host `Phollama` binary).

On first launch with no models configured, the 2-step Setup Wizard shows a compact detected hardware line and opens directly to **1. Storage Disk** (with native folder picker and verified `Phollama models move`), followed by **2. Choose Model** to pick a local model or download a recommended model.

### CLI / Server (Terminal)

**macOS (Apple Silicon) & Linux (x86-64 CUDA / AMD HIP / Intel SYCL, aarch64 CUDA)** (driver-only where applicable; optional backend override with `PHOLLAMA_BACKEND=auto|cuda|hip|sycl`, or add `PHOLLAMA_INSTALL_DESKTOP=1` to install the Desktop App):

```sh
curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh
```

**Windows x86-64** (PowerShell, auto-detects NVIDIA CUDA 12 driver or falls back to CPU; set `$env:PHOLLAMA_INSTALL_DESKTOP='1'` to fetch the `.exe` Setup installer):

```powershell
irm https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.ps1 | iex
```

From the CLI, manage storage with `Phollama models dir [<new_dir>]` and `Phollama models move <model|--all> --to <dst_dir> [--set-default]`, or start the server in desktop mode via `Phollama serve --desktop`.

For Docker, source builds, platform details and updates, see [Updating and other platforms](docs/en/platforms.md).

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

Leave the server running and open [http://127.0.0.1:11435/](http://127.0.0.1:11435/). To chat in a terminal instead, run `Phollama chat` in a second terminal. Press Ctrl+C in the server terminal to stop it.

## Documentation

- [Usage](docs/en/usage.md): Web UI, terminal chat, monitoring, client connections and HTTP API.
- [Model Fusion](docs/en/model-fusion.md): combine multiple models with `weight_merge`, `logit_ensemble`, `proxy_tuning`, `think_relay` and `moa`.
- [Model and memory settings](docs/en/model-settings.md): MoE quantization, caches, speculative decoding and PHOTON conversion.
- [Updating and other platforms](docs/en/platforms.md): updates, Windows, source builds and Docker.

[All guides](docs/en/README.md) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md) · [Coding agents](docs/CODING_AGENTS.md) · [Windows](docs/WINDOWS.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md)

## License

[MIT](LICENSE)
