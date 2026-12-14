<div align="center">

# Phollama

**单二进制 C++20 本地大模型推理服务器 — 超越 Strata 与 Ollama 的极致性能**

[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](#从源码构建)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platforms](https://img.shields.io/badge/Platforms-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey.svg)](#安装)

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

</div>

**Phollama** 是一个零运行时依赖的独立 C++20 本地大模型推理服务器，将静态链接的 `llama.cpp`（Metal / CUDA / Vulkan / HIP）、原生 **PHOTON** 引擎（[arXiv:2512.20687v2](https://arxiv.org/html/2512.20687v2)）、**内置 Web UI（`GET /`）**、**Prometheus `/metrics`**、硬件诊断 **`Phollama doctor`** 以及 8 大编程智能体一键连接器 **`Phollama connect`** 编译进单个原生可执行文件——无 Python、无 Electron、零遥测。

![Phollama v0.7.0 内置 Web UI 在 Apple M1 Pro 32GB 上以 1.0x 实时运行 Qwen4-35B-A3B（45.4–59.7 tok/s）](assets/phollama-demo.gif)

> **`v0.6.3` 实测亮点（`qwen4:35b-a3b` / Apple M1 Pro 32 GiB / 外置 USB SSD）**：
> 冷启动日英双语 3 轮对话（`Phollama serve --fast --moe-quant q2_k --tui` + `Phollama chat`）达到 **`45.43 / 53.24 / 48.87 tok/s`**（均值 **`49.18 tok/s`**，推测解码接受率 `66.6% / 90.9% / 83.1%`，`Process Mem 14.98 GiB`，`RSS 15.11 GiB`，`Swap +0`）；`Phollama bench` 最高达 **`50.87 tok/s`**。

---

## 核心基准测试：Phollama vs. Strata

![Phollama vs Strata 基准测试对比](assets/phollama-vs-strata-benchmark.png)

Apple M1 Pro（32 GiB 统一内存），外置 USB SSD，12 工具 MomongaAI GBNF 负载（`temp=0`, `max_tokens=128`），对比 **Phollama（`17.28 GiB` 无损 NVFP4, `--moe-cache-mib 4096`）** 与 **Strata（`v0.1.77-metal`, `8.00 GiB` 有损 Q2/Q3）**：

| 指标 | Strata (`v0.1.77-metal`) | Phollama（无损 NVFP4） | Phollama 优势 |
| :--- | :---: | :---: | :---: |
| **服务启动（冷启动 / 重启）** | `161.33 s` / `108.03 s` | **`72.60 s`** / **`71.08 s`** | **快 2.22x / 1.52x** |
| **冷预填充（`CASE_A_COLD`）** | `160.22 s` (`31.1 tok/s`) | **`60.97 s`** (**`74.3 tok/s`**) | **快 2.63x** |
| **冷解码（`CASE_A_COLD`）** | `39.81 s` (`3.20 tok/s`, MTP `58.8%`) | **`38.73 s`** (**`3.30 tok/s`**, MTP `84.2%`) | **更高精度且更快** |
| **热增量预填充（`CASE_B_WARM`）** | `34.66 s` (`3.1 tok/s`) | **`13.38 s`** (**`3.8 tok/s`**) | **快 2.59x** |
| **热解码（`CASE_B_WARM`）** | `96.91 s` (`1.30 tok/s`, MTP `65.4%`) | **`42.72 s`** (**`3.00 tok/s`**, MTP `91.0%`) | **快 2.27x** |
| **重启磁盘 KV 恢复（`CASE_C`）** | `192.45 s` 预填充（`199.78 s` 总耗时） | **`18.38 s`** 预填充（**`60.26 s`** 总耗时） | **预填充快 10.5x / 总耗时快 3.32x** |
| **系统 VM 换出次数** | `13,436,590` | **`238,296`** | **降低 > 56x** |

---

## 60 秒快速上手

```sh
# 1. 检测硬件并获取内存适配的模型推荐
Phollama doctor

# 2. 使用短别名拉取精选模型（支持断点续传）
Phollama pull qwen4:35b-a3b

# 3. 启动服务器（内置 Web UI + OpenAI/Anthropic/Ollama API + Prometheus /metrics）
Phollama serve --port 11435

# 4. 打开内置 Web UI：http://127.0.0.1:11435/

# 5. 一键连接 Claude Code、Codex CLI、OpenCode、Cursor、Cline、Aider、OpenClaw
Phollama connect
```

## 内置 Web UI、模型目录与编程智能体连接（`v0.7.0`）

### 内置 Web UI（`GET /`、`/ui`，可通过 `--no-ui` 禁用）

运行 `Phollama serve` 即可访问直接编译进单个二进制文件的零依赖离线深/浅色 SPA：

- **对话与实时代码预览（Live Code Preview）**：支持 SSE 流式输出、`localStorage` 多会话侧边栏（新建、搜索、删除）、单条消息 `Copy` / `Edit` / `Regenerate`、拖拽与 `+` 文件附件（上限 `512 KB`）、可折叠 `<think>` 推理块、输入法友好的 `Enter` 发送，以及支持 `html` / `svg` / `js` / `javascript` 代码块在分栏沙盒 `<iframe>` 中一键 **Preview**。
- **双模型同屏竞技场（Arena）**：点击顶栏 **Arena** 选择 **Model A** 与 **Model B**，同一提示词同时流式输出并左右分栏对比。
- **浏览器内模型管理（`GET /v1/catalog`、`POST /v1/models/pull`）**：点击 **Models** 查看本机硬件信息与精选目录的 RAM 适配评级（`Optimal` / `Tight` / `TooLarge`），支持按短别名或 HuggingFace 仓库一键流式拉取并显示进度条。
- **实时遥测 HUD 与推理控制**：实时展示 `Online`/`Offline` 连接状态、Decode `tok/s` + SVG 折线图、`Spec Accept %`、`Process Mem`、`Active Slots`、`KV Hits` 徽章；提供 `Clear KV`、`Stop`（`POST /v1/cancel`）、`Thinking Budget`（`Auto (Within Max Tok)` / `Off` / `256` / `1024` / `4096`，自动启用 `answer_room: true` 防止思考耗尽 `max_tokens`）、`Temp`、`Max Tok` 与 `System Prompt` 预设。
- **Connect Agents 弹窗**：直接复制 8 大主流编程智能体与客户端的接入命令和 Base URL。

### 硬件诊断与 8 大工具连接 CLI（`doctor` / `connect`）

```sh
# 检测 CPU / RAM / GPU / 磁盘并按内存适配度推荐模型与启动参数
Phollama doctor [--json] [--models-dir <dir>]

# 自动检测 PATH 中的工具并输出可复制配置（或按工具筛选）
Phollama connect [tool] [--url http://127.0.0.1:11435] [--model <name>] [--api-key <key>] [--json]
```

支持的 `[tool]`：`claude-code`（Claude Code）、`codex`（OpenAI Codex CLI）、`opencode`（OpenCode）、`cursor`（Cursor IDE）、`cline`（Cline / Roo Code）、`aider`（Aider）、`openclaw`（OpenClaw）与 `ollama`（Ollama 兼容客户端）。详见 [编程智能体连接指南 (EN)](docs/CODING_AGENTS.md)。

### 局域网安全、可观测性与跨平台安装

- **默认本地回环与 `--access lan`**：默认仅监听 `127.0.0.1`；使用 `--access lan` 时自动生成加密 API 密钥（`phk_...`）并进行恒定时间 `Authorization: Bearer` / `x-api-key` 校验，同时提供防 DNS 重绑定的 `Host` 校验（`403 Forbidden`）与严格按需开启的 `--cors-origin <origin>`。
- **就绪探针与 Prometheus 指标**：提供 `GET /ready` 与 OpenMetrics 格式的 `GET /metrics`。
- **Windows 与 Docker**：新增 Windows x86_64 PowerShell 安装脚本 [`install.ps1`](install.ps1)（`irm https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.ps1 | iex`）以及 [`Dockerfile`](Dockerfile) / [`docker-compose.yml`](docker-compose.yml)。

## 安装与从源码构建

```sh
# macOS (Apple Silicon) 预编译安装
curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh

# 从源码构建
git clone --recursive https://github.com/yuuichieguchi/Phollama.git
cd Phollama
make -j && make test
```
