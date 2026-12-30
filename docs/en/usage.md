[English](usage.md) · [日本語](../ja/usage.md) · [简体中文](../zh-CN/usage.md) | [README](../../README.md) | [Docs Index](README.md)

# Usage

## Chat and manage models

Open the Desktop App, or start a server from the CLI as described in the [Quick Start](../../README.md#quick-start) and open [http://127.0.0.1:11435/](http://127.0.0.1:11435/) (press Ctrl+C in the server terminal to stop a CLI server).

- **Chat** streams responses, syncs threads to disk via `/v1/sessions` (with browser `localStorage` fallback), supports text and multimodal image attachments, browser Web Speech voice dictation (with Voice Language selector in HUD Controls), hover-only per-message icon actions (**Copy**, **Branch**, **Rewind** with Undo banner, **Regenerate**), and streaming manual/auto context **Compact** (live progress card, single consolidated summary card, Auto-compact toggle, and separate compaction reasoning effort `off`/`low`/`medium`/`high`). While a model is actively thinking inside `<think>`, press `Cmd+Enter` (macOS) or `Ctrl+Enter` (Windows/Linux) in the single prompt box to send a live `<think>` interjection via `POST /v1/interject` without disconnecting the stream (plain `Enter` remains blocked during generation so drafts and IME composition are not sent accidentally); interjected updates appear chronologically as user message bubbles between `<think>` blocks and persist in `/v1/sessions` (also supported in **Arena**). Expand the reasoning panel (collapsed by default with a live 4-line streaming preview while thinking, expandable on click), view fenced code blocks (` ``` ` and ` ~~~ `, including `c++`, `c#`, filename headers, and nested fences) streamed live inside syntax-highlighted code cards before the closing fence arrives with one-click **Copy** (native Desktop clipboard bridge with browser fallback) and sandboxed HTML, SVG and JavaScript **Preview**, or inspect workspace files, generated artifacts, and loaded `SKILL.md` skills in the collapsible **Workspace & Deliverables** sidebar and Tools panel.
- **Models** shows the local hardware profile, estimated memory fit and download progress. Downloads require network access and a build with libcurl.
- **Arena** compares two models side by side. Register both with `Phollama serve --model ./a.gguf --model ./b.gguf` and select them in Arena.
- **Fusion** opens Model Fusion Studio to combine multiple models via on-the-fly weight merging (`linear` / `slerp`), token-level logit fusion / Proxy Tuning, Think Relay, or Mixture-of-Agents. See [Model Fusion](model-fusion.md).
- **Controls & Telemetry** provides Thinking Budget, Answer Room (defaults to `Auto` / enabled by default; override per session or via `--no-answer-room`), a 2x2 sampling grid (`Temp`, `Max Tok`, `Rep Pen`, `Pres Pen`), `Soft Thinking (F9)` and `Verify Code (F6)` toggles, Context Window (`Auto` to `1M`), **Concurrent Slots** (`Auto`, `1`, `2`, `4`, `8`), **Virtual KV** mode/quant (`Virtual KV Quant`), and **Virtual KV Storage** (`Internal (Default)`, mounted external volumes, or custom path) with live Apply & reload (persisted in Desktop mode via `/v1/engine/config`), Voice Language, Auto-compact, and Compaction Effort. The telemetry panel shows memory use, active slots, cache hits, draft acceptance, and a live `KV Cache` row (`Virtual KV: Off` / `Virtual KV: On`, GPU MiB, NVMe MiB/GiB, and cold block count).
- **Desktop Computer Use (opt-in, macOS / Windows / Linux)**: Enable `computer_inspect` and `computer` under **Tools -> Computer Use**. Tool screenshots stay tucked inside a collapsed `Screenshot` row in the chat timeline (click to expand), use a sliding window (latest 2 tool images attached) to keep KV cache usage compact, and automatically target the display containing the operated window. When a non-vision model is selected, automatic post-action screenshot capture is skipped (explicit `screenshot` actions remain available), and text-only models automatically fall back to Accessibility / UI Automation text notes. Press `Cmd+Shift+Esc` (macOS) or `Ctrl+Alt+Esc` (Windows/Linux), or click **Emergency Stop**, to halt immediately; click **Resume** to clear. External MCP clients share the exact same native OS driver via `PhollamaDesktop --mcp-computer-use`, `Phollama mcp-server --computer-use [--computer-use-only]`, or `Phollama serve --enable-computer-use`.
- **Connect Agents** provides client configuration examples. Use `--no-ui` to disable the Web UI.

## Terminal chat and monitoring

For a terminal session, run `Phollama run /path/to/model.gguf`. Add `-p "Explain this algorithm."` for a single request. To reuse a running server, open a second terminal and run `Phollama chat`. In `Phollama chat`, use `/compact [off|low|medium|high]` to summarize earlier turns, `/clear` to reset the conversation, and `/exit` to quit.

```sh
# Terminal 1
Phollama serve /path/to/model.gguf --tui
```

```sh
# Terminal 2
Phollama chat
```

Run `Phollama top` to monitor an existing server (`--tui` overview displays up to 8 concurrent active slots). Use the arrow keys to switch views, `c` to clear the prefix cache, `x` to cancel generation and `q` to quit the monitor.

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
| Tools & MCP | `GET /v1/tools`, `POST /v1/tools/execute`, `GET /v1/mcp/servers`, `POST /v1/mcp/servers`, `GET /v1/skills`, `POST /v1/skills/match` |
| Sessions, Workspace & Media | `GET/POST /v1/sessions`, `GET/DELETE /v1/sessions/<id>`, `POST /v1/sessions/<id>/branch`, `POST /v1/compact` (alias `/v1/sessions/compact`), `GET /v1/workspace/files`, `GET /v1/workspace/file`, `POST /v1/images/generations`, `GET /v1/artifacts/<name>` |
| Live control & KV API | `GET /v1/requests/active`, `POST /v1/interject`, `POST /v1/cancel`, `GET/POST /v1/engine/config`, `GET /v1/kv/daemon`, `POST /v1/kv/compress`, `/v1/kv/branches*` |
| Monitoring | `GET /ready`, `GET /metrics`, `GET /v1/telemetry` |

## CLI Workflow Commands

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

In `Phollama chat`, use `/compact [off|low|medium|high]` to summarize earlier turns and free context.

## Remote SSH & detached sessions

Connect the Desktop App / Web UI (via the **Local / SSH** switcher in the top bar) or the CLI to any remote **Linux**, **macOS**, or **Windows (OpenSSH Server)** PC over SSH:

- **Auto-bootstrap (user-space, no sudo)**: If `Phollama` is missing or older on the remote host, Phollama uploads the matching local binary (same OS/arch) or runs the release installer with SHA-256 verification (cross-OS/arch) into `~/.phollama/bin/Phollama` (or `%LOCALAPPDATA%\Phollama\bin\Phollama.exe` on Windows).
- **Persistent detached execution**: Inference and multi-step tool execution run inside the remote `Phollama serve --daemon` via `POST /v1/sessions/<id>/runs` and stream over `GET /v1/sessions/<id>/events`. Disconnecting the SSH tunnel, closing the app, or shutting down your client PC does not stop the remote daemon or cancel active runs. Reconnecting loads the persisted session state or live-reattaches to the running stream.
- **CLI commands**:
  ```sh
  Phollama remote add gpu-box alice@192.168.1.50 --workdir /home/alice/project
  Phollama remote connect gpu-box
  Phollama chat --remote gpu-box --resume
  Phollama top --remote gpu-box
  Phollama connect claude-code --remote gpu-box
  Phollama remote disconnect gpu-box   # keeps remote daemon and active runs alive
  Phollama remote stop gpu-box         # explicitly stops remote daemon
  ```
  In `Phollama chat`, use `/sessions`, `/attach [id|latest]`, `/new`, `/approve`, `/deny`, and `/detach`.

## Network access and security

The server binds to `127.0.0.1` by default. For LAN access, add `--access lan`. Unless you supply `--api-key`, Phollama generates a key at startup. Clients send it in `Authorization: Bearer <key>` or `x-api-key`. Use `--cors-origin` to allow a specific browser origin. See [Security](../../SECURITY.md).
