[English](../en/usage.md) · [日本語](../ja/usage.md) · [简体中文](usage.md) | [README](../../README.zh-CN.md) | [文档索引](README.md)

# 使用方法

## 对话与模型管理

按照[快速上手](../../README.zh-CN.md#快速上手)启动服务器后，在浏览器中打开 [http://127.0.0.1:11435/](http://127.0.0.1:11435/)。要停止服务器，请在启动它的终端中按 Ctrl+C。

- **Chat** 以流式方式显示回答，将对话历史保存在浏览器中，支持最大 512 KB 的文件附件。可展开推理面板，也可在沙箱框架中预览 HTML、SVG 和 JavaScript。
- **Models** 可查看本地硬件信息、预计内存需求和下载进度。下载需要网络连接和支持 libcurl 的构建版本。
- **Arena** 可并排比较两个模型对同一问题的回答。用 `Phollama serve --model ./a.gguf --model ./b.gguf` 注册两个模型，然后在 Arena 中选择。
- **Fusion**（Model Fusion Studio）支持通过实时权重合并（`linear` / `slerp`）、Logit 合成 / Proxy Tuning、`Think Relay` 与 `Mixture-of-Agents` 组合多个模型进行对话。详见[多模型融合（Model Fusion）](model-fusion.md)。
- **Thinking Budget** 用于调整推理预算。Answer Room 会为最终回答预留 token。监控面板显示内存占用、活动槽位、缓存命中情况和草稿令牌接受率。
- **Connect Agents** 提供客户端配置示例。使用 `--no-ui` 可关闭 Web UI。

## 终端对话与监控

要在终端中对话，请运行 `Phollama run /path/to/model.gguf`。如只需单次请求，加上 `-p "Explain this algorithm."`。要复用已在运行的服务器，请在另一个终端中运行 `Phollama chat`。使用 `/clear` 重置对话，`/exit` 退出。

```sh
# 终端 1
Phollama serve /path/to/model.gguf --tui
```

```sh
# 终端 2
Phollama chat
```

运行 `Phollama top` 可监控已有的服务器。用方向键切换视图，按 `c` 清除前缀缓存，按 `x` 取消生成，按 `q` 退出监控。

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
| 工具与 MCP | `GET /v1/tools`、`POST /v1/tools/execute`、`GET /v1/mcp/servers`、`POST /v1/mcp/servers` |
| 实时控制与 KV API | `GET /v1/requests/active`、`POST /v1/interject`、`POST /v1/cancel`、`GET /v1/kv/daemon`、`POST /v1/kv/compress`、`/v1/kv/branches*` |
| 监控 | `GET /ready`、`GET /metrics`、`GET /v1/telemetry` |

## 网络访问与安全

服务器默认监听 `127.0.0.1`。如需开放局域网访问，请加上 `--access lan`。若未指定 `--api-key`，Phollama 会在启动时自动生成密钥。客户端通过 `Authorization: Bearer <key>` 或 `x-api-key` 发送密钥。使用 `--cors-origin` 可允许特定的浏览器来源。详见[安全策略](../../SECURITY.md)。
