# Phollama

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

Phollama 是用 C++20 编写的本地语言模型推理服务器。你可以在浏览器或终端中对话，也可以将编程工具接入本地 HTTP 服务。Web UI 内置于可执行文件中，下载模型后即可离线对话。

llama.cpp 后端可加载 GGUF 文件、受支持的 Hugging Face SafeTensors 目录和 Ollama 清单。[PHOTON](https://arxiv.org/html/2512.20687v2) 后端支持 `.phuf` 和 `.photon` 模型。

![Phollama 内置 Web UI 对话与代码展示](assets/phollama-demo.gif)

*这段演示以原速展示了在 M1 Pro Mac（32 GB 内存，外置 USB SSD）上的两轮浏览器对话。正式的对话性能测试在终端中使用三轮英文对话，详见[基准测试指南](docs/BENCHMARKS.md)。*

## 安装

在搭载 Apple Silicon 的 Mac 上执行以下命令。如果安装程序提示需要配置 `PATH`，请先执行它给出的命令。Windows、Docker、从源码构建及更新说明请参见[更新与其他平台](#更新与其他平台)。

```sh
curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh
```

## 快速上手

请根据你的情况**选择一种**启动方式。

### 已有本地模型

将示例路径替换为 GGUF 文件、SafeTensors 目录或 Ollama 清单的实际路径。

```sh
Phollama serve /path/to/model.gguf --port 11435
```

### 首次下载模型

从 Hugging Face 下载小型模型 Qwen2.5-Coder 0.5B Instruct，保存到当前目录，再指定该文件启动服务器。

```sh
Phollama pull hf://Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF:Q4_K_M --out ./qwen-coder.gguf
Phollama serve ./qwen-coder.gguf --port 11435
```

### 在 32 GB Mac 上运行 35B MoE 模型

以下示例直接使用已有的 Ollama 清单，并在加载时量化权重。请按模型的存储位置修改路径。

```sh
Phollama serve /path/to/manifests/registry.ollama.ai/library/qwen4/35b-a3b --fast --moe-quant q2_k --port 11435
```

## 开始对话

保持服务器运行，在浏览器中打开 [http://127.0.0.1:11435/](http://127.0.0.1:11435/)。也可以在另一个终端中执行 `Phollama chat`。要停止服务器，请在启动它的终端中按 Ctrl+C。

- **Chat** 将对话历史保存在浏览器中，支持文件附件以及 HTML、SVG 和 JavaScript 预览。
- **Models** 可查看模型的预计内存需求和下载进度。下载需要网络连接和支持 libcurl 的构建版本。
- **Arena** 可并排比较两个模型对同一问题的回答。启动时用 `--model ./a.gguf --model ./b.gguf` 注册两个模型。
- **Thinking Budget** 用于调整推理预算。监控面板显示内存占用、缓存命中情况和草稿令牌接受率。

## 连接编程工具

`Phollama doctor` 根据硬件配置推荐模型。`Phollama connect` 可显示 Claude Code、Codex CLI、OpenCode、Cursor、Cline、Aider、OpenClaw 和 Ollama 兼容客户端的连接配置。

```sh
Phollama doctor --json
Phollama connect
Phollama connect codex --url http://127.0.0.1:11435
```

如需使用 Ollama 兼容接口，请在启动时加上 `--ollama-compat`。服务器默认监听 `127.0.0.1`。使用 `--access lan` 开放局域网访问时，若未指定 `--api-key`，服务器会自动生成密钥。监控接口包括 `GET /ready`、`GET /metrics` 和 `GET /v1/telemetry`。

## 更新与其他平台

- **macOS** 可用 `Phollama update --check` 检查更新，再执行 `Phollama update` 安装更新。
- **Windows x86-64** 使用 CPU 版本。v0.7.0 仅发布了 macOS 二进制文件。请先在[发布页](https://github.com/yuuichieguchi/Phollama/releases)确认存在 `phollama-windows-x86_64.zip` 和配套的 `.sha256` 文件，再使用 [PowerShell 安装程序](install.ps1)。也可以参考 [Windows 构建与测试指南](docs/WINDOWS.md)。
- **Docker** 用户可在包含子模块的仓库中将模型放入 `./models`，然后运行 `docker compose up --build -d`。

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
