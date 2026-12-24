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

Phollama 是用 C++20 编写的本地语言模型推理服务器。你可以在浏览器或终端中对话，也可以将编程工具接入本地 HTTP 服务。Web UI 内置于可执行文件中，下载模型后即可离线对话。

llama.cpp 后端可加载 GGUF 文件、受支持的 Hugging Face SafeTensors 目录和 Ollama 清单。[PHOTON](https://arxiv.org/html/2512.20687v2) 后端支持 `.phuf` 和 `.photon` 模型。

![Phollama 内置 Web UI 对话与代码展示](assets/phollama-demo.gif)

*内置 Web UI 功能概览（展示 32 GB M1 Pro Mac + 外置 USB HDD [~50-70 MB/s] + 本地 NVMe 缓存运行 475.3 GiB DeepSeek-V4.1-Flash-1214 的实测数据：三轮平均解码 2.90 tok/s、三轮冷预填充总计 36.95 s、零交换）。正式终端三轮英文对话测试流程详见[基准测试指南](docs/BENCHMARKS.md)。*

## 为什么选择 Phollama？

- **面向内存受限的 MoE 与长提示词场景**：支持 imatrix 与敏感度混合精度（`--imatrix`、`--moe-quant mixed --moe-bpw`、`--sensitivity-profile`）的流式 MoE/Dense 量化、Direct-I/O 权重缓存，以及跨重启保留的持久化磁盘 Radix KV 缓存。
- **面向编程代理的实体约束解码与非前缀模块化 KV 复用**：通过后缀自动机（Suffix Automaton）在 Logit 阶段将编辑工具的目标字符串约束在真实工作区文件内（`--tools-root`），在生成过程中并行预执行只读工具与下一轮 KV 预填充，并在标准（非混合）Transformer 模型上通过 CacheBlend 模块化 KV 合成在文档重排或局部修改后复用块级 KV 缓存（[编程工具配置](docs/CODING_AGENTS.md)、[模型与内存设置](docs/zh-CN/model-settings.md)）。
- **多模态、多 GPU、会话管理与运维工作流**：支持集成到主连续批处理调度器的 `libmtmd` 视觉输入（支持 Prefix KV Cache、多槽位并发、MTP/DFlash 投机解码和 F4-F9 功能）、无需额外 `--mmproj` GGUF 的 SafeTensors 内置视觉权重自动加载（`--vision auto|on|gpu|cpu`，支持 Qwen4、Qwen3-VL、Qwen2-VL、Muse-Glimmer、DeepSeek-V4.1）、可重复指定的 `Phollama run --image <path>`、OpenAI 兼容图像生成（`POST /v1/images/generations`）、浏览器 Web Speech 语音听写、多 GPU 层/行切分（`--gpus`、`--layer-split`、`--split-mode`、`--peer-device`、`--pipeline-windows`）、Prefill/Decode 分离执行（`--prefill-gpu`、`--decode-gpu`）、离散 CUDA 锁页主机 MoE 异步 PCIe H2D DMA（`--moe-arena-pin-gib`、`--moe-adapt-mid`、`--prefill-skip-tail-layers`）、Linux `io_uring` 批量读取、热路径 MoE 共激活预取（`.phca`）、原生 Desktop App（`WKWebView` / `WebKitGTK` / `WebView2`）及 2 步首次启动向导与带校验的 `models dir` / `models move`、AMD ROCm/HIP、Intel Arc SYCL 与 Linux aarch64 CUDA 官方发布资产（含 `qwen4exp` 的 `dsv4_hc_post_gated` CUDA/HIP 与 SYCL 修复）、支持 Rewind/Undo、Branch 与 `/compact` 的磁盘持久化会话、Workspace & Deliverables 侧边栏、内置 `Phollama mcp-server`、`SKILL.md` 技能目录、可插拔 `--safety-gate`、活跃 KV 溢出（`--kv-spill-dir`）、实时 KV 流式传输（`--kv-streaming`、`--kv-resident`）、动态 KV 扩容（`--kv-grow`、`--kv-grow-init`）、Hadamard 旋转 Q4 KV（`--kv-hadamard`、`hq4_0`）、低比特 MoE 防重复默认采样，以及 `plan`、`setup`、`status`、`stop`、`--daemon`、`--profile`、`--tier` 和 `bench compare`。
- **实时思考介入、空闲 KV 压缩、编译校验回滚、KV 分支与 Soft Thinking (F4/F5/F6/F7/F9)**：无需断开 SSE 即可在 `<think>` 期间热插入补充提示（`POST /v1/interject`，Web UI 中可在 macOS 按 `Cmd+Enter`、Windows/Linux 按 `Ctrl+Enter`）；在 GPU 空闲期自动执行 KVzip 压缩（物理 KV 可容纳时将逻辑上下文准入扩展至 `--ctx-size` 的 `4x`）并基于 `FSEvents`/`inotify` 预热已编辑文件 KV；联动编译器/LSP 在同一回合内回滚并重写错误代码块（`--verify-code`）；为子代理提供零拷贝 Git 式 KV 分支与 Squash 合并 API（`/v1/kv/branches/*`）；并原生支持免训练连续概念空间推理（`--soft-thinking`）。
- **实测基准（Apple M1 Pro 32GB + 外置 USB SSD `/Volumes/SP_SSD_1TB` + 本地 NVMe 缓存，对比 Magnitude `0.3.50` 与 Phollama `v0.16.0`）**：冷启动 3 轮 `serve --tui` + `chat` 在所有测试的 4-bit 模型与内存上限下均超越 Magnitude `0.3.50`，且在 `PHOLLAMA_UMA_CAP_MIB=16384` 限制下 RSS 严格低于 16 GiB：43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2` 达 **`22.09`** vs `12.01 tok/s`（32 GB）和 **`15.64`** vs `10.42 tok/s` / **`8.95 GiB RSS`**（16 GiB 上限；`--ctx-size 32768` 下达 **`14.78 tok/s`** / **`7.28 GiB RSS`**，`Swap +0`）；17.1 GB `Nemotron-30B` MXFP4 GGUF 达 **`32.50`** vs `18.43 tok/s`（32 GB）和 **`13.38`** vs `8.98 tok/s` / **`9.87 GiB RSS`**（16 GiB 上限，`Swap +0`）；零转换 17.8 GB MLX 4-bit SafeTensors 达 **`45.29 tok/s`**（32 GB）/ **`9.07 tok/s`**（**`10.33 GiB RSS`**，16 GiB 上限）（[Benchmarks.md](Benchmarks.md)）。
- **实测基准（32 GB M1 Pro + 外置 USB SSD，`Qwen4-35B-A3B` 冷启动 3 轮对话）**：相比 Strata `v0.2.34`（`Compact`），解码速度 **1.34×**（`37.22` vs `27.77 tok/s`）、总预填充 **2.13×**（`1,080.9` vs `2,298.3 ms`）、冷启动 **1.69×**（`37.94` vs `64 s`），无额外交换（[基准测试详情](docs/BENCHMARKS.md)）。
- **实测基准（32 GB M1 Pro + 外置 USB SSD，12 工具代理提示词）**：无损 NVFP4 相比 Strata `v0.1.77-metal` 实现了 **2.63×** 冷预填充加速、**10.5×** 重启后 KV 恢复加速和 **>56×** VM 交换减少（[基准测试详情](docs/BENCHMARKS.md)）。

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

[文档索引](docs/zh-CN/README.md) · [架构](docs/ARCHITECTURE.md) · [对比基准测试](Benchmarks.md) · [基准测试](docs/BENCHMARKS.md) · [编程工具配置](docs/CODING_AGENTS.md) · [Windows](docs/WINDOWS.md) · [安全策略](SECURITY.md) · [贡献指南](CONTRIBUTING.md)

## 许可证

[MIT](LICENSE)
