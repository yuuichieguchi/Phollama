[English](../en/usage.md) · [日本語](../ja/usage.md) · [简体中文](usage.md) | [README](../../README.zh-CN.md) | [文档索引](README.md)

# 使用方法

## 对话与模型管理

按照[快速上手](../../README.zh-CN.md#快速上手)打开 Desktop App，或通过 CLI 启动服务并在浏览器中打开 [http://127.0.0.1:11435/](http://127.0.0.1:11435/)（在服务终端按 Ctrl+C 可停止 CLI 服务）。

- **Chat** 以流式方式显示回答，并通过 `/v1/sessions` 将对话线程持久化到磁盘（带浏览器 `localStorage` 回退）。支持文本与多模态图片附件、浏览器 Web Speech 语音听写（HUD Controls 内提供 Voice Language 选择）、悬停显示的消息下方图标操作（**Copy**、**Branch**、带撤销横幅的 **Rewind**、**Regenerate**），以及流式手动/自动上下文 **Compact**（实时进度卡片、合并为单张的摘要卡片、Auto-compact 开关与独立的 Compaction Effort `off`/`low`/`medium`/`high`）。模型处于 `<think>` 思考期间时，可在单个输入框中按 `Cmd+Enter`（macOS）或 `Ctrl+Enter`（Windows/Linux），通过 `POST /v1/interject` 在不断开流的前提下实时热插入补充提示（生成期间普通 `Enter` 保持拦截，以防误发草稿或输入法候选）；插入的消息会按时间顺序显示为 `<think>` 块之间的用户消息气泡，并持久化至 `/v1/sessions`（**Arena** 模式同样支持）。推理面板默认折叠（思考期间在折叠框内实时流式显示最新约 4 行，随时点击展开全文），围栏代码块（支持 ` ``` ` 与 ` ~~~ `、`c++`、`c#`、文件名头部与嵌套围栏）会在闭合围栏到达前即实时渲染为带语法高亮的代码卡片，并提供一键 **Copy**（桌面端走原生剪贴板桥接，浏览器端带回退方案）以及 HTML/SVG/JavaScript 沙箱 **Preview**，还可在可折叠的 **Workspace & Deliverables** 侧边栏与工具面板中查看工作区文件、生成产物与已加载的 `SKILL.md` 技能。
- **Models** 可查看本地硬件信息、预计内存需求和下载进度。下载需要网络连接和支持 libcurl 的构建版本。
- **Arena** 可并排比较两个模型对同一问题的回答。用 `Phollama serve --model ./a.gguf --model ./b.gguf` 注册两个模型，然后在 Arena 中选择。
- **Fusion**（Model Fusion Studio）支持通过实时权重合并（`linear` / `slerp`）、Logit 合成 / Proxy Tuning、`Think Relay` 与 `Mixture-of-Agents` 组合多个模型进行对话。详见[多模型融合（Model Fusion）](model-fusion.md)。
- **Controls & Telemetry** 提供 Thinking Budget、Answer Room（默认 `Auto` / 启用，可按会话或通过 `--no-answer-room` 覆盖）、2x2 采样网格（`Temp`、`Max Tok`、`Rep Pen`、`Pres Pen`）、`Soft Thinking (F9)` 与 `Verify Code (F6)` 开关、Context Window（`Auto` 至 `1M`）、**Concurrent Slots**（`Auto`、`1`、`2`、`4`、`8`）、**Virtual KV** 模式/量化（`Virtual KV Quant`）以及 **Virtual KV Storage**（`Internal (Default)`、外接卷或自定义路径）切换与即时应用重载（桌面模式下通过 `/v1/engine/config` 持久化）、Voice Language、Auto-compact 与 Compaction Effort。监控面板显示内存占用、活动槽位、缓存命中情况、草稿令牌接受率，以及 `KV Cache` 状态（`Virtual KV: Off` / `Virtual KV: On`、GPU/NVMe 占用与冷块数）。
- **Desktop Computer Use（按需启用，macOS / Windows / Linux）**：在 **Tools -> Computer Use** 中启用 `computer_inspect` 和 `computer`。工具截图在聊天记录中默认折叠在 `Screenshot` 行内（点击后展开），采用滑动窗口（仅保留最近 2 张工具截图）以控制 KV 缓存占用，并自动选择被操作窗口所在的显示器。选择非视觉模型时会自动跳过操作后的截图采集（仍可显式调用 `screenshot` 动作），纯文本模型会自动回退为 Accessibility / UI Automation 文本提示。按 `Cmd+Shift+Esc`（macOS）或 `Ctrl+Alt+Esc`（Windows / Linux）或点击 **Emergency Stop** 可立即紧急停止，点击 **Resume** 恢复。外部 MCP 客户端可通过 `PhollamaDesktop --mcp-computer-use`、`Phollama mcp-server --computer-use [--computer-use-only]` 或 `Phollama serve --enable-computer-use` 共用同一原生 OS 驱动。
- **Connect Agents** 提供客户端配置示例。使用 `--no-ui` 可关闭 Web UI。

## 终端对话与监控

要在终端中对话，请运行 `Phollama run /path/to/model.gguf`。如只需单次请求，加上 `-p "Explain this algorithm."`。要复用已在运行的服务器，请在另一个终端中运行 `Phollama chat`。在 `Phollama chat` 中，使用 `/compact [off|low|medium|high]` 摘要早期对话释放上下文，使用 `/clear` 重置对话，`/exit` 退出。

```sh
# 终端 1
Phollama serve /path/to/model.gguf --tui
```

```sh
# 终端 2
Phollama chat
```

运行 `Phollama top` 可监控已有的服务器（`--tui` 概览面板最多显示 8 个并发活动槽位）。用方向键切换视图，按 `c` 清除前缀缓存，按 `x` 取消生成，按 `q` 退出监控。

## 连接客户端

`Phollama doctor` 会根据硬件配置估算哪些目录模型可以放入内存。`Phollama connect` 可显示 Claude Code、Codex CLI、OpenCode、Cursor、Cline、Aider、OpenClaw 和 Ollama 兼容客户端的连接配置。详见[编程工具配置](../CODING_AGENTS.md)。

```sh
Phollama doctor --json
Phollama connect
Phollama connect codex --url http://127.0.0.1:11435
```

| 客户端或用途 | 端点 |
| --- | --- |
| OpenAI 兼容客户端 | `/v1/chat/completions`、`/v1/responses` |
| Anthropic 兼容客户端 | `/v1/messages`、`/v1/messages/count_tokens` |
| Ollama 客户端 | `/api/chat` 与 `/api/tags`（需要 `serve --ollama-compat`） |
| 模型管理 | `GET /v1/models`、`GET /v1/catalog`、`POST /v1/models/pull`、`POST /v1/models/fusion`、`POST /v1/models/fusion/delete` |
| 工具、技能与 MCP | `GET /v1/tools`、`POST /v1/tools/execute`、`GET /v1/mcp/servers`、`POST /v1/mcp/servers`、`GET /v1/skills`、`POST /v1/skills/match` |
| 会话、工作区与图像 | `GET/POST /v1/sessions`、`GET/DELETE /v1/sessions/<id>`、`POST /v1/sessions/<id>/branch`、`POST /v1/compact`（别名 `/v1/sessions/compact`）、`GET /v1/workspace/files`、`GET /v1/workspace/file`、`POST /v1/images/generations`、`GET /v1/artifacts/<name>` |
| 实时控制与 KV API | `GET /v1/requests/active`、`POST /v1/interject`、`POST /v1/cancel`、`GET/POST /v1/engine/config`、`GET /v1/kv/daemon`、`POST /v1/kv/compress`、`/v1/kv/branches*` |
| 监控 | `GET /ready`、`GET /metrics`、`GET /v1/telemetry` |

## CLI 工作流命令

```sh
Phollama plan qwen3.6:35b-a3b --tier compact --json
Phollama setup --family qwen3.6:35b-a3b --tier compact --save-profile daily --yes
Phollama serve --profile daily --daemon --log-file ~/.phollama/logs/server.log
Phollama status --json
Phollama stop
Phollama bench --model /path/to/model.gguf --json --save base.json
Phollama bench compare base.json candidate.json
Phollama mcp-server --url http://127.0.0.1:11435
```

## 远程 SSH 连接与后台持续会话

通过桌面应用 / Web UI（顶部栏的 **Local / SSH** 切换按钮）或 CLI，可通过 SSH 连接远程 **Linux**、**macOS** 或 **Windows (OpenSSH Server)** 主机并操作远程 Phollama：

- **自动安装与更新（无需 sudo）**：若远程主机未安装或版本过旧，同平台会直接通过 SSH 上传本地二进制，跨平台会通过带 SHA-256 校验的安装脚本安装至 `~/.phollama/bin/Phollama`（Windows 为 `%LOCALAPPDATA%\Phollama\bin\Phollama.exe`）。
- **断线不中断的后台执行与重连**：推理和多步工具执行由远程 `Phollama serve --daemon` 通过 `POST /v1/sessions/<id>/runs` 托管，并通过 `GET /v1/sessions/<id>/events` 推送。即使断开 SSH、关闭客户端或关机，远程任务仍会继续运行，重连后可恢复进度或无缝续接实时输出。
- **CLI 命令**：
  ```sh
  Phollama remote add gpu-box alice@192.168.1.50 --workdir /home/alice/project
  Phollama remote connect gpu-box
  Phollama chat --remote gpu-box --resume
  Phollama top --remote gpu-box
  Phollama connect claude-code --remote gpu-box
  Phollama remote disconnect gpu-box   # 保留远程守护进程和运行中的任务
  Phollama remote stop gpu-box         # 显式停止远程守护进程
  ```
  在 `Phollama chat` 中可使用 `/sessions`、`/attach [id|latest]`、`/new`、`/approve`、`/deny` 和 `/detach`。

## 网络访问与安全

服务器默认监听 `127.0.0.1`。如需开放局域网访问，请加上 `--access lan`。若未指定 `--api-key`，Phollama 会在启动时自动生成密钥。客户端通过 `Authorization: Bearer <key>` 或 `x-api-key` 发送密钥。使用 `--cors-origin` 可允许特定的浏览器来源。详见[安全策略](../../SECURITY.md)。
