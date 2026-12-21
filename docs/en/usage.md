[English](usage.md) · [日本語](../ja/usage.md) · [简体中文](../zh-CN/usage.md) | [README](../../README.md) | [Docs Index](README.md)

# Usage

## Chat and manage models

Start a server as described in the [Quick Start](../../README.md#quick-start), then open [http://127.0.0.1:11435/](http://127.0.0.1:11435/). Press Ctrl+C in the server terminal to stop it.

- **Chat** streams responses, saves threads in the browser and supports file attachments up to 512 KB. Expand the reasoning panel or preview HTML, SVG and JavaScript in a sandboxed frame.
- **Models** shows the local hardware profile, estimated memory fit and download progress. Downloads require network access and a build with libcurl.
- **Arena** compares two models side by side. Register both with `Phollama serve --model ./a.gguf --model ./b.gguf` and select them in Arena.
- **Fusion** opens Model Fusion Studio to combine multiple models via on-the-fly weight merging (`linear` / `slerp`), token-level logit fusion / Proxy Tuning, Think Relay, or Mixture-of-Agents. See [Model Fusion](model-fusion.md).
- **Thinking Budget** controls reasoning. Answer Room reserves tokens for the final response. The telemetry panel shows memory use, active slots, cache hits and draft acceptance.
- **Connect Agents** provides client configuration examples. Use `--no-ui` to disable the Web UI.

## Terminal chat and monitoring

For a terminal session, run `Phollama run /path/to/model.gguf`. Add `-p "Explain this algorithm."` for a single request. To reuse a running server, open a second terminal and run `Phollama chat`. Use `/clear` to reset the conversation and `/exit` to quit.

```sh
# Terminal 1
Phollama serve /path/to/model.gguf --tui
```

```sh
# Terminal 2
Phollama chat
```

Run `Phollama top` to monitor an existing server. Use the arrow keys to switch views, `c` to clear the prefix cache, `x` to cancel generation and `q` to quit the monitor.

## Connect clients

`Phollama doctor` estimates which catalog models fit in memory. `Phollama connect` prints settings for Claude Code, Codex CLI, OpenCode, Cursor, Cline, Aider, OpenClaw and Ollama clients. See the [coding agent guide](../CODING_AGENTS.md).

```sh
Phollama doctor --json
Phollama connect
Phollama connect codex --url http://127.0.0.1:11435
```

| Client or service | Endpoint |
| --- | --- |
| OpenAI-compatible clients | `/v1/chat/completions`, `/v1/responses` |
| Anthropic-compatible clients | `/v1/messages`, `/v1/messages/count_tokens` |
| Ollama clients | `/api/chat` and `/api/tags` with `serve --ollama-compat` |
| Model management | `GET /v1/models`, `GET /v1/catalog`, `POST /v1/models/pull`, `POST /v1/models/fusion`, `POST /v1/models/fusion/delete` |
| Tools & MCP | `GET /v1/tools`, `POST /v1/tools/execute`, `GET /v1/mcp/servers`, `POST /v1/mcp/servers` |
| Live control & KV API | `GET /v1/requests/active`, `POST /v1/interject`, `POST /v1/cancel`, `GET /v1/kv/daemon`, `POST /v1/kv/compress`, `/v1/kv/branches*` |
| Monitoring | `GET /ready`, `GET /metrics`, `GET /v1/telemetry` |

## Network access and security

The server binds to `127.0.0.1` by default. For LAN access, add `--access lan`. Unless you supply `--api-key`, Phollama generates a key at startup. Clients send it in `Authorization: Bearer <key>` or `x-api-key`. Use `--cors-origin` to allow a specific browser origin. See [Security](../../SECURITY.md).
