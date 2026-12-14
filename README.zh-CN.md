<div align="center">

# Phollama

**单二进制 C++20 本地大模型推理服务器 — 超越 Strata 与 Ollama 的极致性能**

[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](#从源码构建)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platforms](https://img.shields.io/badge/Platforms-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey.svg)](#安装)

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

</div>

**Phollama** 是一个零运行时依赖的独立 C++20 本地大模型推理服务器，将静态链接的 `llama.cpp`（Metal / CUDA / Vulkan / HIP）、原生 **PHOTON** 引擎（[arXiv:2512.20687v2](https://arxiv.org/html/2512.20687v2)）、**内置 Web UI（`GET /`）**、**Prometheus `/metrics`**、硬件诊断 **`Phollama doctor`** 以及 8 大编程智能体一键连接器 **`Phollama connect`** 编译进单个原生可执行文件——无 Python、无 Electron、零遥测。

![Phollama v0.7.0 内置 Web UI](assets/phollama-webui.png)

![Phollama v0.6.0 在 Apple M1 Pro 32GB 上以 1.0x 实时运行 Qwen4-35B-A3B](assets/phollama-demo.gif)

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

## 安装与从源码构建

```sh
# macOS (Apple Silicon) 预编译安装
curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh

# 从源码构建
git clone --recursive https://github.com/yuuichieguchi/Phollama.git
cd Phollama
make -j && make test
```
