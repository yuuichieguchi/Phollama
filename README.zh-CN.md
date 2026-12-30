<p align="center">
  <img alt="Phollama: 单文件 C++20 本地 LLM 推理服务器" src="assets/phollama-header.jpg" width="100%">
</p>

<p align="center">
  <a href="https://github.com/yuuichieguchi/Phollama/releases/latest"><img alt="Download latest release" src="https://img.shields.io/github/v/release/yuuichieguchi/Phollama?label=download&color=1f9d73"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-3c9a2e"></a>
  <a href="https://github.com/sponsors/yuuichieguchi"><img alt="Sponsor on GitHub" src="https://img.shields.io/badge/Sponsor-db61a2?logo=GitHub-Sponsors&logoColor=white"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

Phollama 是用 C++20 编写的本地语言模型推理服务器。你可以在桌面应用、浏览器或终端中对话，也可以将编程工具接入本地 HTTP 服务。Web UI 内置于可执行文件中，下载模型后即可离线对话。

llama.cpp 后端可加载 GGUF 文件、受支持的 Hugging Face SafeTensors 目录和 Ollama 清单。[PHOTON](https://arxiv.org/html/2512.20687v2) 后端支持 `.phuf` 和 `.photon` 模型。

![Phollama 内置 Web UI 对话与代码展示](assets/phollama-demo.gif)

*Phollama v0.17.0 内置 Web UI 功能概览（展示 Apple M1 Pro 32GB + 外置 USB SSD `/Volumes/SP_SSD_1TB` + 本地 NVMe 缓存上的实测数据：43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2` 达 32 GB `22.09 tok/s`、16 GiB 上限 `15.64 tok/s` [`8.95 GiB RSS`]、32K 上下文 `14.78 tok/s` [`7.28 GiB RSS`，`Swap +0`]；17.1 GB `Nemotron-30B` MXFP4 GGUF 达 `32.50` / `13.38 tok/s`；零转换 17.8 GB MLX 4-bit SafeTensors 达 `45.29 tok/s`，相对 `Magnitude 0.3.50` 提升 1.42x 至 2.46x）。正式终端三轮英文对话测试流程详见[基准测试指南](docs/BENCHMARKS.md)。*

## 为什么选择 Phollama？

- **无交换运行超出内存容量的大型 MoE 模型**：结合 Direct-I/O 专家缓存、锁页异步 PCIe DMA、加载时混合精度量化、跨重启保留的持久化磁盘 KV 缓存以及面向长上下文的分层虚拟 KV（`NVMe-VKV`，可在 Desktop App 的 Controls 或通过 `--kv-virtual` 配置），可在 16 至 32 GB Mac 与 12 至 24 GB 独立显卡上流畅运行 30B 至 475B+ MoE 模型（[模型与内存设置](docs/zh-CN/model-settings.md)）。
- **零转换直接加载 GGUF、SafeTensors、MLX 4-bit 与 Ollama 模型库**：无需生成重复转换文件即可原位加载现有权重与内置视觉模块，原生支持 DFlash-2 / MTP 无损投机解码与[多模型融合（Model Fusion）](docs/zh-CN/model-fusion.md)。
- **远程 SSH 连接与后台持续会话**：支持从 Desktop App、Web UI 或 CLI（`Phollama remote`、`chat --remote`）通过 SSH 连接远程 Linux、macOS 或 Windows（OpenSSH）主机，提供无需 sudo 的用户态自动部署与服务端托管会话运行；即使客户端断线、关闭或关机，远程推理与工具执行仍会继续并在重连时无缝恢复（[使用方法](docs/zh-CN/usage.md)）。
- **单文件 C++20 可执行程序 + 原生桌面应用，专为编程代理打造**: 内置 Web UI、轻量级原生桌面端（macOS / Linux / Windows）、跨平台 **Computer Use**（桌面 UI 与外部 MCP 客户端共用同一原生 OS 驱动: `PhollamaDesktop --mcp-computer-use` / `Phollama mcp-server --computer-use`）、终端 TUI/对话、MCP 客户端与服务端，以及兼容 OpenAI / Anthropic / Ollama 的 HTTP API，支持工作区文件实体约束编辑、`<think>` 期间实时介入与零拷贝 KV 分支（[使用方法](docs/zh-CN/usage.md)、[编程工具配置](docs/CODING_AGENTS.md)）。
- **经实机验证的吞吐性能与严格内存控制**：在 **Apple M1 Pro 32GB + 外置 USB SSD（`/Volumes/SP_SSD_1TB`）+ 本地 NVMe 缓存**的冷启动 3 轮对话实测中（`serve --tui` + `chat`，对比 `Magnitude 0.3.50`），Phollama `v0.17.0` 解码速度达到 `Magnitude 0.3.50` 的 **1.42x 至 2.46x**（43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2` 达 **`22.09 tok/s`**、17.1 GB `Nemotron-30B` MXFP4 GGUF 达 **`32.50 tok/s`**、17.8 GB MLX 4-bit SafeTensors 达 **`45.29 tok/s`**），并在 16 GiB 内存上限下将 RSS 严格控制在 **`7.28 至 10.33 GiB`**（`Swap +0`）（[基准测试指南](docs/BENCHMARKS.md)）。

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

### Desktop App

1. 启动应用：
   - **macOS**：从 `Applications` 打开 **Phollama**（或运行 `open -a Phollama`）。
   - **Windows**：从开始菜单或桌面快捷方式打开 **Phollama**。
   - **Linux**：运行 `PhollamaDesktop`。
2. 桌面应用会在后台自动启动并在退出时自动关闭本地推理服务。
3. 首次启动且尚无本地模型时，会自动打开 2 步 **Setup Wizard**：
   - **1. Storage Disk**：选择模型存储位置（内置磁盘或外置 SSD/移动硬盘，支持勾选校验迁移已有本地模型）。
   - **2. Choose Model**：选择已有本地模型，或一键下载适配当前硬件的推荐模型并直接开始对话。

之后可随时点击顶部栏的 **Models** 下载或切换模型、点击 **Setup** 更改存储磁盘、点击 **Connect Agents** 复制 Claude Code、Codex CLI、Cursor、Cline 或 Aider 的接入配置。安装 Desktop App 时也会同时将 `Phollama` CLI 加入 `PATH`。

### CLI / TUI

**下载模型并启动服务**（模型保存在 `~/.phollama/models` 或 `$PHOLLAMA_MODELS`）：

```sh
Phollama doctor                 # 可选：查看硬件诊断与推荐模型列表
Phollama pull qwen2.5-coder:0.5b
Phollama serve --tui            # 不需要终端监控面板时可省略 --tui
```

**或直接加载已有本地模型**（支持 GGUF 文件、Hugging Face SafeTensors / MLX 4-bit 目录或 Ollama 清单）：

```sh
Phollama serve /path/to/model.gguf --port 11435
```

服务启动后（默认端口 `11435`），可在浏览器中打开 [http://127.0.0.1:11435/](http://127.0.0.1:11435/)，或在另一个终端运行 `Phollama chat` 对话（如需无需独立服务的单进程终端对话可运行 `Phollama run /path/to/model.gguf`，查看编程工具接入命令可运行 `Phollama connect`）。在服务所在终端按 `Ctrl+C` 即可停止服务。

**在 16 至 32 GB 内存或外置 SSD 上运行大型 MoE 与稠密模型：** 当模型权重超出无交换可用内存/显存时（如 `1x-3x RAM` 的 MoE GGUF、MLX 4-bit SafeTensors 与 `DeepSeek-V4.1-Flash-1214`），Phollama 会自动启用零交换 Direct-I/O 专家流式加载（`--cpu-moe`、`--moe-cache-mib`、`--lazy-mode on`；仅在低于 `450 MB/s` 的较慢驱动器上自动启用 `--moe-cache-aware`，而在高速 NVMe 上保留精确路由并启用双阶段 UMA 异步 GPU/NVMe 重叠与 `256 KiB` 解码条带化读取），在 `qwen4exp`（`>= 16 GiB` 内存）上保留内置 NextN MTP（`blk.40`）与 `128K` `NVMe-VKV` 共存，并自动配对同级目录中的 `DFlash2` 草稿模型，无需额外参数。对于超出无交换 UMA 余量的大型 16-bit 稠密 SafeTensors 模型（如 `Muse-Glimmer-1.5-30B` 与 `gemma-4-31B-it`），也会自动应用 `--dense-quant q8_0` 或 `q4_0` 并自动配对本地 `DFlash-2` 草稿模型。也可搭配加载时量化（`--fast`、`--moe-quant` 或 `--hyper-fast`）：

```sh
# 从外置 SSD 零交换自动流式加载（支持 GGUF、SafeTensors 或 MLX 4-bit）
export PHOLLAMA_MODELS=/Volumes/ExternalSSD/phollama-models
Phollama pull deepseek-v4.1-flash:iq2_xxs
Phollama serve "$PHOLLAMA_MODELS"/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-*.gguf --tui

# 对已有 35B MoE Ollama 清单进行加载时量化，或使用带 DFlash-2 自动配对的 --hyper-fast
Phollama serve /path/to/manifests/registry.ollama.ai/library/qwen4/35b-a3b --fast --moe-quant q2_k
Phollama serve /path/to/Muse-Glimmer-1.5-30B --hyper-fast
```

完整的量化、MoE 流式加载、多 GPU 与 KV 缓存参数请参见[模型与内存设置](docs/zh-CN/model-settings.md)。

## 文档

- [使用方法](docs/zh-CN/usage.md)：Web UI、远程 SSH 连接与后台持续会话、终端对话、监控、客户端连接与 HTTP API。
- [多模型融合（Model Fusion）](docs/zh-CN/model-fusion.md)：通过 `weight_merge`、`logit_ensemble`、`proxy_tuning`、`think_relay` 和 `moa` 组合多个模型。
- [模型与内存设置](docs/zh-CN/model-settings.md)：MoE 量化、缓存、投机解码与 PHOTON 转换。
- [更新与其他平台](docs/zh-CN/platforms.md)：更新、Windows、源码构建与 Docker。

[文档索引](docs/zh-CN/README.md) · [架构](docs/ARCHITECTURE.md) · [基准测试](docs/BENCHMARKS.md) · [编程工具配置](docs/CODING_AGENTS.md) · [Windows](docs/WINDOWS.md) · [安全策略](SECURITY.md) · [贡献指南](CONTRIBUTING.md)

## 许可证

[MIT](LICENSE)
