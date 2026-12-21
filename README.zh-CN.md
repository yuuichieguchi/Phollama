# Phollama

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

Phollama 是用 C++20 编写的本地语言模型推理服务器。你可以在浏览器或终端中对话，也可以将编程工具接入本地 HTTP 服务。Web UI 内置于可执行文件中，下载模型后即可离线对话。

llama.cpp 后端可加载 GGUF 文件、受支持的 Hugging Face SafeTensors 目录和 Ollama 清单。[PHOTON](https://arxiv.org/html/2512.20687v2) 后端支持 `.phuf` 和 `.photon` 模型。

![Phollama 内置 Web UI 对话与代码展示](assets/phollama-demo.gif)

*内置 Web UI 功能概览（展示 32 GB M1 Pro Mac + 外置 USB HDD [~50-70 MB/s] + 本地 NVMe 缓存运行 475.3 GiB DeepSeek-V4.1-Flash-1214 的实测数据：三轮平均解码 2.90 tok/s、三轮冷预填充总计 36.95 s、零交换）。正式终端三轮英文对话测试流程详见[基准测试指南](docs/BENCHMARKS.md)。*

## 为什么选择 Phollama？

- **面向内存受限的 MoE 与长提示词场景**：支持流式 MoE/Dense 量化、Direct-I/O 权重缓存，以及跨重启保留的持久化磁盘 Radix KV 缓存。
- **实测基准（32 GB M1 Pro + 外置 USB SSD，`Qwen4-35B-A3B` 冷启动 3 轮对话）**：相比 Strata `v0.2.34`（`Compact`），解码速度 **1.34×**（`37.22` vs `27.77 tok/s`）、总预填充 **2.13×**（`1,080.9` vs `2,298.3 ms`）、冷启动 **1.69×**（`37.94` vs `64 s`），无额外交换（[基准测试详情](docs/BENCHMARKS.md)）。
- **实测基准（32 GB M1 Pro + 外置 USB SSD，12 工具代理提示词）**：无损 NVFP4 相比 Strata `v0.1.77-metal` 实现了 **2.63×** 冷预填充加速、**10.5×** 重启后 KV 恢复加速和 **>56×** VM 交换减少（[基准测试详情](docs/BENCHMARKS.md)）。

## 安装

**macOS（Apple Silicon）/ Linux x86-64**（NVIDIA CUDA 12，仅需驱动，无需 CUDA Toolkit）：

```sh
curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh
```

**Windows x86-64**（PowerShell，自动检测 NVIDIA CUDA 12 驱动，未检测到时回退到 CPU 版）：

```powershell
irm https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.ps1 | iex
```

如果安装程序提示需要配置 `PATH`，请先执行它给出的命令。Docker、从源码构建、各平台详情及更新说明请参见[更新与其他平台](#更新与其他平台)。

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

## 开始对话

保持服务器运行，在浏览器中打开 [http://127.0.0.1:11435/](http://127.0.0.1:11435/)。也可以在另一个终端中执行 `Phollama chat`。要停止服务器，请在启动它的终端中按 Ctrl+C。

- **Chat** 将对话历史保存在浏览器中，支持文件附件以及 HTML、SVG 和 JavaScript 预览。
- **Models** 可查看模型的预计内存需求和下载进度。下载需要网络连接和支持 libcurl 的构建版本。
- **Arena** 可并排比较两个模型对同一问题的回答。启动时用 `--model ./a.gguf --model ./b.gguf` 注册两个模型。
- **Fusion**（Model Fusion Studio）支持通过实时权重合并（`linear` / `slerp`）、Logit 合成 / Proxy Tuning、`Think Relay` 与 `Mixture-of-Agents` 组合多个模型进行对话。
- **Thinking Budget** 用于调整推理预算。监控面板显示内存占用、缓存命中情况和草稿令牌接受率。

## 多模型融合（Model Fusion）

可直接通过 **内置 Web UI**（顶部 **Fusion** 按钮 → **Model Fusion Studio**）、CLI 参数（`serve` / `run` / `inspect` / `bench`）或 HTTP API 组合多个本地模型。

**按需求选择融合模式：**

- **“不牺牲推理速度和内存，融合多个模型的优势领域”** → **`weight_merge`（加载时流式权重合并：`linear` / `slerp`）**：不生成中间磁盘文件，加载时直接插值权重，以单模型速度和显存运行。
- **“不修改权重，在每个 token 上实时混合相同分词器模型的预测概率”** → **`logit_ensemble`（Logit 合成）**：按自定义权重实时融合各模型的 Log-Softmax 概率分布。
- **“无需重新训练大模型，用小模型实时注入行为或专业能力”** → **`proxy_tuning`（Proxy Tuning）**：通过 `Base + α·(Expert − SmallBase)` 利用小型微调/基座模型对的 logit 差异引导大型基座模型。
- **“组合不同架构的模型（例如：强推理模型 + 自然语言表达模型）”** → **`think_relay`（多阶段编排 / `<think>` 接力）**：第一阶段推理模型生成 `<think>...</think>`，第二阶段写作模型各自使用原生分词器与对话模板生成最终回答。
- **“让多个不同架构模型分别起草候选答案，再合成为一个高质量回答”** → **`moa`（多阶段编排 / Mixture-of-Agents）**：多个 Proposer 独立生成候选答案，由 Aggregator 纠错并整合为最终回答。

| 模式（`--fusion`） | 适用场景 | 主要参数 |
| --- | --- | --- |
| `weight_merge` | 加载时流式权重合并，保持单模型速度与内存（支持 GGUF / SafeTensors / Ollama 清单） | `--merge-method linear\|slerp`, `--slerp-t <0..1>`, `--fusion-weights <w1,w2,...>`, `--dense-quant`, `--moe-quant` |
| `logit_ensemble` | 在相同分词器模型间进行 token 级概率融合 | `--fusion-weights <w1,w2,...>`, `--raw-logits`（关闭 log-softmax 归一化） |
| `proxy_tuning` | 用小型微调/基座模型对引导大型基座模型（`Base + α·(Expert − SmallBase)`） | `--proxy-alpha <f>`, `--raw-logits` |
| `think_relay` | 跨架构两阶段 `<think>` 推理接力（各阶段使用各自原生分词器与对话模板） | 依次指定 Reasoner 与 Writer |
| `moa` | 跨架构多模型提案并由 Aggregator 汇总（Mixture-of-Agents） | `--moa-aggregator <model>`, `--moa-proposer-tokens <n>` |

```sh
# 1. 加载时 SLERP 权重合并（以单模型运行）
Phollama serve --model ./Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --model ./Qwen3-4B-Thinking-2507-Q4_K_M.gguf \
  --fusion weight_merge --merge-method slerp --slerp-t 0.5 \
  --dense-quant q8_0 --fusion-alias qwen3-4b-slerp

# 2. Token 级 Logit 集成（相同分词器）
Phollama serve --model ./a.gguf --model ./b.gguf \
  --fusion logit_ensemble --fusion-weights 0.6,0.4

# 3. Proxy Tuning（大 Base + α * (小 Expert - 小 Base)）
Phollama serve --model ./Qwen3-8B-Q4_K_M.gguf \
  --model ./Qwen3-4B-Thinking-2507-Q4_K_M.gguf \
  --model ./Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --fusion proxy_tuning --proxy-alpha 0.6

# 4. 跨架构 Think Relay（Reasoner -> Writer）
Phollama serve --model ./reasoner.gguf --model ./writer.gguf \
  --fusion think_relay --fusion-alias relay

# 5. Mixture-of-Agents（多个 Proposer -> Aggregator 汇总）
Phollama serve --model ./proposer-a.gguf --model ./proposer-b.gguf \
  --fusion moa --moa-aggregator ./proposer-a.gguf --moa-proposer-tokens 224
```

**HTTP API：** 通过 `POST /v1/models/fusion` 注册虚拟/合并模型（使用 `POST /v1/models/fusion/delete` 或 `DELETE /v1/models/<id>` 卸载），也可在 `POST /v1/chat/completions`、`/v1/responses`、`/v1/completions`、`/api/chat` 请求体中传入内联 `"fusion"` 对象（内联支持 `logit_ensemble`、`proxy_tuning`、`think_relay`、`moa`；`weight_merge` 请先通过 `POST /v1/models/fusion` 创建）。

```sh
curl -s http://127.0.0.1:11435/v1/models/fusion \
  -H 'Content-Type: application/json' \
  -d '{"mode":"think_relay","alias":"my-relay","models":["reasoner","writer"]}'
```

## 连接编程工具

`Phollama doctor` 根据硬件配置推荐模型。`Phollama connect` 可显示 Claude Code、Codex CLI、OpenCode、Cursor、Cline、Aider、OpenClaw 和 Ollama 兼容客户端的连接配置。

```sh
Phollama doctor --json
Phollama connect
Phollama connect codex --url http://127.0.0.1:11435
```

如需使用 Ollama 兼容接口，请在启动时加上 `--ollama-compat`。服务器默认监听 `127.0.0.1`。使用 `--access lan` 开放局域网访问时，若未指定 `--api-key`，服务器会自动生成密钥。监控接口包括 `GET /ready`、`GET /metrics` 和 `GET /v1/telemetry`。

## 更新与其他平台

- **macOS / Linux x86_64（CUDA 12）** 可用 `Phollama update --check` 检查更新，再执行 `Phollama update` 安装更新。Linux x86_64 预编译包已内置 `libcudart.so.12`、`libcublas.so.12` 和 `libcublasLt.so.12`，无需安装 CUDA Toolkit（仅需兼容 CUDA 12 的 NVIDIA 驱动）。
- **Windows x86-64（CUDA 12 / CPU）** 可通过 [PowerShell 安装程序](install.ps1) 直接安装。检测到 NVIDIA GPU 驱动时会自动选择 CUDA 12 版本（仅需驱动，无需 CUDA Toolkit），否则安装 CPU 版本（可通过 `$env:PHOLLAMA_BACKEND` 指定 `'cuda'` 或 `'cpu'`；更新时请先关闭 Phollama 再重新运行）。详见 [Windows 安装与构建指南](docs/WINDOWS.md)。
- **Docker** 用户可将模型放入 `~/.phollama/models`（或设置 `PHOLLAMA_MODELS`），然后在包含子模块的仓库中运行 `docker compose up --build -d`。

## 从源码构建

在 macOS 和 Linux 上，请先安装 Git、Make、CMake 3.20 或更高版本、支持 C++20 的编译器和 libcurl 开发文件。

```sh
git clone --recursive https://github.com/yuuichieguchi/Phollama.git
cd Phollama
make -j
make test
./build/Phollama --version
```

[架构](docs/ARCHITECTURE.md) · [编程工具配置](docs/CODING_AGENTS.md) · [安全策略](SECURITY.md) · [贡献指南](CONTRIBUTING.md) · [MIT 许可证](LICENSE)
