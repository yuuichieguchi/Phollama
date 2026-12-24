<p align="center">
  <img alt="Phollama: 单文件 C++20 本地 LLM 推理服务器" src="assets/phollama-header.jpg" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

Phollama 是用 C++20 编写的本地语言模型推理服务器。你可以在浏览器或终端中对话，也可以将编程工具接入本地 HTTP 服务。Web UI 内置于可执行文件中，下载模型后即可离线对话。

llama.cpp 后端可加载 GGUF 文件、受支持的 Hugging Face SafeTensors 目录和 Ollama 清单。[PHOTON](https://arxiv.org/html/2512.20687v2) 后端支持 `.phuf` 和 `.photon` 模型。

![Phollama 内置 Web UI 对话与代码展示](assets/phollama-demo.gif)

*Phollama v0.17.0 内置 Web UI 功能概览（展示 Apple M1 Pro 32GB + 外置 USB SSD `/Volumes/SP_SSD_1TB` + 本地 NVMe 缓存上的实测数据：43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2` 达 32 GB `22.09 tok/s`、16 GiB 上限 `15.64 tok/s` [`8.95 GiB RSS`]、32K 上下文 `14.78 tok/s` [`7.28 GiB RSS`，`Swap +0`]；17.1 GB `Nemotron-30B` MXFP4 GGUF 达 `32.50` / `13.38 tok/s`；零转换 17.8 GB MLX 4-bit SafeTensors 达 `45.29 tok/s`，相对 `Magnitude 0.3.50` 提升 1.42x 至 2.46x）。正式终端三轮英文对话测试流程详见[基准测试指南](docs/BENCHMARKS.md)。*

## 为什么选择 Phollama？

- **无交换运行超出内存容量的大型 MoE 模型**：结合 Direct-I/O 专家缓存、锁页异步 PCIe DMA、加载时混合精度量化与跨重启保留的持久化磁盘 KV 缓存，可在 16 至 32 GB Mac 与 12 至 24 GB 独立显卡上流畅运行 30B 至 475B+ MoE 模型（[模型与内存设置](docs/zh-CN/model-settings.md)）。
- **零转换直接加载 GGUF、SafeTensors、MLX 4-bit 与 Ollama 模型库**：无需生成重复转换文件即可原位加载现有权重与内置视觉模块，原生支持 DFlash-2 / MTP 无损投机解码与[多模型融合（Model Fusion）](docs/zh-CN/model-fusion.md)。
- **单文件 C++20 可执行程序 + 原生桌面应用，专为编程代理打造**：内置 Web UI、轻量级原生桌面端（macOS / Linux / Windows）、终端 TUI/对话、MCP 客户端与服务端，以及兼容 OpenAI / Anthropic / Ollama 的 HTTP API，支持工作区文件实体约束编辑、`<think>` 期间实时介入与零拷贝 KV 分支（[使用方法](docs/zh-CN/usage.md)、[编程工具配置](docs/CODING_AGENTS.md)）。
- **经实机验证的吞吐性能与严格内存控制**：在 **Apple M1 Pro 32GB + 外置 USB SSD（`/Volumes/SP_SSD_1TB`）+ 本地 NVMe 缓存**的冷启动 3 轮对话实测中（`serve --tui` + `chat`，对比已发布的 `Magnitude 0.3.50` 与 `Phollama v0.16.0`），Phollama `v0.17.0` 解码速度达到 `Magnitude 0.3.50` 的 **1.42x 至 2.46x**（43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2` 达 **`22.09 tok/s`**、17.1 GB `Nemotron-30B` MXFP4 GGUF 达 **`32.50 tok/s`**、17.8 GB MLX 4-bit SafeTensors 达 **`45.29 tok/s`**），并在 16 GiB 内存上限下将 RSS 严格控制在 **`7.28 至 10.33 GiB`**（`Swap +0`）（[基准测试指南](docs/BENCHMARKS.md)）。

## 安装

**macOS（Apple Silicon）/ Linux（NVIDIA CUDA / AMD HIP / Intel SYCL，aarch64 CUDA）：**

```sh
# CLI / TUI
curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh

# Desktop App（同时包含 CLI / TUI）
curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | PHOLLAMA_INSTALL_DESKTOP=1 sh
```

**Windows（x86-64，NVIDIA CUDA / CPU）：**

```powershell
# CLI / TUI
irm https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.ps1 | iex

# Desktop App（同时包含 CLI / TUI）
$env:PHOLLAMA_INSTALL_DESKTOP='1'; irm https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.ps1 | iex
```

关于后端指定（`PHOLLAMA_BACKEND`）、Docker、源码构建、各平台详情及更新说明，请参见[更新与其他平台](docs/zh-CN/platforms.md)。

## 快速上手

请根据你的情况**选择一种**启动方式。

### 已有本地模型

将示例路径替换为 GGUF 文件、SafeTensors 目录或 Ollama 清单的实际路径。

```sh
Phollama serve /path/to/model.gguf --port 11435
```

### 首次下载模型

将小型模型 Qwen2.5-Coder 0.5B Instruct 下载到 `~/.phollama/models`（或 `$PHOLLAMA_MODELS`），然后启动服务器。

```sh
Phollama pull qwen2.5-coder:0.5b
Phollama serve --port 11435
```

### 在 32 GB Mac 上运行 35B MoE 模型

以下示例直接使用已有的 Ollama 清单，并在加载时量化权重。请按模型的存储位置修改路径。

```sh
Phollama serve /path/to/manifests/registry.ollama.ai/library/qwen4/35b-a3b --fast --moe-quant q2_k --port 11435
```

### 在 32 GB Mac 上以 `--hyper-fast` 运行 `Muse-Glimmer-1.5-30B`

`--hyper-fast` 会对稠密权重应用 `q4_0` 量化与 `q8_0` KV 缓存，并自动配对官方 DFlash-2 草稿模型进行无损投机解码（优先复用同级目录或 `~/.phollama/drafts/` 下的 `Muse-Glimmer-1.5-30B-assistant` SafeTensors 目录，未找到时自动下载 INT4 DFlash-2 草稿 GGUF 至 `~/.phollama/drafts/`；在 32 GB Apple M1 Pro + 外置 USB SSD + 本地 NVMe 缓存的冷启动 3 轮英文对话实测中，3 轮平均解码达 `13.69 tok/s`，代码轮峰值 `17.41 tok/s`，对比 `--fast` 的 `10.58 tok/s`，Process Mem `17.65 GiB`，零交换）。

```sh
Phollama serve /path/to/Muse-Glimmer-1.5-30B --hyper-fast --port 11435
```

### 在 M1 Pro（32 GB 内存）+ 外置存储上运行 `deepseek-ai/DeepSeek-V4.1-Flash-1214`（Experimental）

在内存不超过 40 GiB 的环境中，无需任何额外参数，Phollama 会自动应用 `--cpu-moe`、`--dense-quant q4_k`、`--moe-cache-mib`（最高 `10240`）、`--moe-cache-aware`、`--lazy-mode on`、`F_NOCACHE=1` Direct-I/O（MXFP4 专家 + 256 MiB Engram 查找缓存）、KV `q8_0` 以及 `--batch-size 256`。

**UMA 预算感知 MoE 自动流式加载与原生 Nemotron-H / MLX 4-bit 支持：** 对于非 PLE 权重超出无交换 UMA 余量的 `1x-3x RAM` MoE GGUF 或紧凑 4-bit MLX SafeTensors 模型，Phollama 会自动启用 `--cpu-moe`、`--moe-cache-mib`、`--moe-cache-aware`、`--lazy-mode on` 与 `--batch-size 256`。分片 GGUF 中的 `per_layer_token_embd.weight` 表（`>= 256 MiB`）会自动挂载带异步 Metal 重叠的 `F_NOCACHE=1` Direct-I/O 行缓存。启用投机解码时，本地同级的 `Qwen4-35B-A3B` 配套 `DFlash2` 草稿模型也会自动配对（可通过 `--no-mtp` 禁用）。`Nemotron-H`（`nemotron_h` / `nemotron_h_moe`）SafeTensors 与 MLX 4-bit affine 检查点（`.weight` + `.scales` + `.biases` 无损重排为 `Q4_1`）支持直接加载并按专家从 SSD 零内存流式读取。可通过设置 `PHOLLAMA_UMA_CAP_MIB` 限制用于测试或多租户隔离的有效 UMA RAM/VRAM 预算。

```sh
export PHOLLAMA_MODELS=/Volumes/ExternalSSD/phollama-models

# 方案 A：分片 GGUF（约 280 GiB 存储）
Phollama pull deepseek-v4.1-flash:iq2_xxs
Phollama serve "$PHOLLAMA_MODELS"/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-*.gguf --tui

# 方案 B：原生 Hugging Face SafeTensors 目录（约 475.3 GiB 存储，无需转换）
# 上述 32 GB 最优参数会自动应用（需要时可显式覆盖）
Phollama pull deepseek-v4.1-flash
Phollama serve "$PHOLLAMA_MODELS"/DeepSeek-V4.1-Flash-1214 --tui
```

保持服务器运行，在浏览器中打开 [http://127.0.0.1:11435/](http://127.0.0.1:11435/)。也可以在另一个终端中执行 `Phollama chat`。要停止服务器，请在启动它的终端中按 Ctrl+C。

## 文档

- [使用方法](docs/zh-CN/usage.md)：Web UI、终端对话、监控、客户端连接与 HTTP API。
- [多模型融合（Model Fusion）](docs/zh-CN/model-fusion.md)：通过 `weight_merge`、`logit_ensemble`、`proxy_tuning`、`think_relay` 和 `moa` 组合多个模型。
- [模型与内存设置](docs/zh-CN/model-settings.md)：MoE 量化、缓存、投机解码与 PHOTON 转换。
- [更新与其他平台](docs/zh-CN/platforms.md)：更新、Windows、源码构建与 Docker。

[文档索引](docs/zh-CN/README.md) · [架构](docs/ARCHITECTURE.md) · [基准测试](docs/BENCHMARKS.md) · [编程工具配置](docs/CODING_AGENTS.md) · [Windows](docs/WINDOWS.md) · [安全策略](SECURITY.md) · [贡献指南](CONTRIBUTING.md)

## 许可证

[MIT](LICENSE)
