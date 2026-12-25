# Coding Agents Integration Guide

Phollama speaks **OpenAI Chat Completions**, **OpenAI Responses API**, **Anthropic Messages API**, and **Ollama API** natively from a single server.

Start the server with `--ollama-compat` to expose the Ollama routes. Replace the sample model ID with an ID from `GET /v1/models`.

Run `Phollama connect` to auto-detect tools in your `$PATH` and print ready-to-paste commands and configs:

```sh
Phollama connect
# Or inspect a specific tool:
Phollama connect claude-code --url http://127.0.0.1:11435 --model qwen4:35b-a3b
# Or open/reuse an SSH tunnel to a remote Phollama daemon and print local forwarded env vars:
Phollama connect claude-code --remote gpu-box
# Or export machine-readable JSON:
Phollama connect --json
```

Passing `--remote <name|user@host>` ensures the remote Phollama daemon and a local `127.0.0.1` SSH tunnel are active so local coding agents (Claude Code, Codex, OpenCode, Cursor, Cline, Aider, OpenClaw) connect transparently to the remote machine over loopback.

## Supported Tools

### 1. Claude Code (Anthropic Messages API)

```sh
export ANTHROPIC_BASE_URL="http://127.0.0.1:11435"
export ANTHROPIC_AUTH_TOKEN="phollama"
claude --model qwen4:35b-a3b
```

### 2. OpenAI Codex CLI (OpenAI Responses API)

```sh
export OPENAI_BASE_URL="http://127.0.0.1:11435/v1"
export OPENAI_API_KEY="phollama"
codex --model qwen4:35b-a3b
```

### 3. OpenCode

```sh
OPENAI_BASE_URL="http://127.0.0.1:11435/v1" OPENAI_API_KEY="phollama" opencode
```

### 4. Cursor IDE

Open **Settings -> Models**:
- **OpenAI API Key**: `phollama` (or your `--api-key`)
- **Override OpenAI Base URL**: `http://127.0.0.1:11435/v1`
- **Custom Model Name**: `qwen4:35b-a3b`

### 5. Cline / Roo Code

In the extension settings:
- **API Provider**: `OpenAI Compatible`
- **Base URL**: `http://127.0.0.1:11435/v1`
- **API Key**: `phollama`
- **Model ID**: `qwen4:35b-a3b`

### 6. Aider

```sh
OPENAI_API_BASE="http://127.0.0.1:11435/v1" OPENAI_API_KEY="phollama" aider --model openai/qwen4:35b-a3b
```

### 7. OpenClaw

```sh
OPENAI_BASE_URL="http://127.0.0.1:11435/v1" OPENAI_API_KEY="phollama" openclaw --model qwen4:35b-a3b
```

### 8. Ollama-Compatible Clients

Start Phollama with `--ollama-compat`, then point any Ollama client at Phollama:

```sh
export OLLAMA_HOST="http://127.0.0.1:11435"
```

### 9. Built-In Phollama MCP Server

External coding agents can inspect and control Phollama over stdio JSON-RPC 2.0:

```json
{
  "mcpServers": {
    "phollama": {
      "command": "Phollama",
      "args": ["mcp-server", "--url", "http://127.0.0.1:11435"]
    }
  }
}
```

Exposed tools: `phollama_status`, `phollama_list_models`, `phollama_doctor`, `phollama_plan`, `phollama_start_server`, `phollama_stop_server`, `phollama_clear_cache`, and `phollama_compact`.

### 9b. Cross-Platform Computer Use MCP Server (`macOS` / `Windows` / `Linux`)

External MCP clients can reuse the exact same native OS Computer Use driver that powers `PhollamaDesktop`:

```json
{
  "mcpServers": {
    "phollama-computer-use": {
      "command": "/Applications/Phollama.app/Contents/MacOS/PhollamaDesktop",
      "args": ["--mcp-computer-use"]
    }
  }
}
```

On Windows and Linux, replace `command` with your `PhollamaDesktop` path (or combine with server-management tools via `Phollama mcp-server --computer-use --url http://127.0.0.1:11435`, or expose only Computer Use tools with `--computer-use-only`). To enable the same tools directly over HTTP in `Phollama serve`, pass `--enable-computer-use`.

Exposed Computer Use tools:
- `computer_inspect` (read-only): `status`, `screenshot`, `list_windows`, `ax_tree`, `cursor_position`.
- `computer` (mutating, approval-required): `left_click`, `right_click`, `middle_click`, `double_click`, `triple_click`, `mouse_move`, `left_mouse_down`, `left_mouse_up`, `left_click_drag`, `scroll`, `type`, `key`, `wait`, `focus_window`, `resume`, `emergency_stop`.

Safety controls: emergency stop hotkey (`Cmd+Shift+Escape` on macOS, `Ctrl+Alt+Escape` on Windows and Linux), cross-process halt sentinel file, and manual pointer movement interrupt guard. On macOS, launching via `PhollamaDesktop --mcp-computer-use` attributes Screen Recording and Accessibility TCC permissions directly to `Phollama.app`.

### 10. Local `SKILL.md` Catalogs & Pluggable Safety Gate

Place `SKILL.md` files (YAML frontmatter `name`, `description`, `triggers`, `tools`) in `~/.phollama/skills`, `<tools_root>/.phollama/skills`, or pass `--skills-dir <dir>`. Query them via `GET /v1/skills` and `POST /v1/skills/match`, or inject top matches automatically with `--auto-skills` (or `"x_enable_skills": true`).

To apply a custom policy before tool execution, pass `--safety-gate scripts/phollama-safety-gate.mjs` (or set `PHOLLAMA_SAFETY_GATE`), optionally tuning timeout with `--safety-gate-timeout-ms <ms>`. The gate receives JSON on stdin and returns `{ "decision": "allow"|"readonly"|"require_approval"|"deny", "reason": "..." }`. Any crash, timeout, or invalid JSON fails closed with HTTP 403.

For long coding agent sessions, call `POST /v1/compact` (alias `/v1/sessions/compact`) explicitly or start the server with `--auto-compact --compact-threshold 0.85 --compact-reasoning-effort off|low|medium|high` (or pass `"x_auto_compact": true` per request) to summarize earlier turns while preserving recent context.

## Agentic Acceleration (Entity Grounding, Speculative Read-Only Tools & Modular KV)

Point Phollama at your workspace when serving coding agents:

```sh
Phollama serve /path/to/model --tools-root /path/to/workspace --port 11435
```

- **Entity-Grounded Edit Decoding (`--tools-root <dir>`, `--no-entity-grounding`)**:
  Builds an $O(N)$ Suffix Automaton over real workspace file contents and a path trie over editable files, masking logits to $-\infty$ while generating path and target-substring arguments (`old_text`, `old_string`, `old_str`, `Target`, `target`) for edit-capable tools (`edit_file`, `replace_in_file`, `str_replace*`, and schemas pairing a path key with an edit-target key). Works across JSON `<tool_call>`, forced JSON schemas, Mistral `[TOOL_CALLS]`, Qwen XML `<function=...>`, and DeepSeek DSML. Disable globally with `--no-entity-grounding` or per request with `"x_entity_grounding": false`.
- **Overlapping Speculative Read-Only Tools & Next-Turn KV Pre-Prefill (`--no-spec-tools`)**:
  Preloads workspace files mentioned in `<think>` or partial tool arguments (SWAN), starts background execution as soon as each read-only tool call closes (PASTE: `read_file`, `list_dir`, `search_files`, `web_fetch`, `web_search`, and MCP tools with `annotations.readOnlyHint: true` and without `destructiveHint: true`), and runs a preemptible idle `max_tokens: 0` prefill for the next turn when all emitted tool calls are read-only. Approval-required tools (`write_file`, `edit_file`, `run_shell`, and non-read-only MCP tools) are never executed speculatively, and any write/edit invalidates cached speculative entries and file automatons via `mutation_epoch`. Disable globally with `--no-spec-tools` or per request with `"x_speculative_tools": false`. Inspect live counters in `GET /v1/tools` under `speculative_stats`.
- **Non-Prefix Modular KV Composition (`--no-modular-kv`, `--kv-blend-ratio <0..0.5>`)**:
  On standard (non-hybrid, non-recurrent) Transformer KV caches, Phollama stores content-defined Winnowing document chunks in RAM and on disk (`<fp>_mod_<hash>_<len>.kvcache`) and composes reordered or prefix-edited prompts using RoPE position shifting (`llama_memory_seq_add`) with selective boundary and high-KV-deviation recomputation (default `0.125`). Per-request reuse counts are exposed in `x_phollama_metrics` (`modular_kv_cache_hit`, `modular_kv_chunks_matched`, `modular_kv_reused_tokens`, `modular_kv_recomputed_tokens`). Hybrid and recurrent architectures fall back automatically to prefix KV matching.
- **Live `<think>` Interjection (F4)**:
  Active SSE streams across `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses`, and `/api/chat` (`--ollama-compat`) return an `X-Request-Id` header and appear in `GET /v1/requests/active`. Send `POST /v1/interject` with `{"request_id": "<id>", "text": "..."}` (plus optional `"raw"`, `"close_think"`, and `"allow_outside_think"` booleans) to hot-splice guidance wrapped as an active user message update directly into the KV cache at the next step boundary without disconnecting the stream. Once `</think>` has closed, `POST /v1/interject` returns `409 Conflict` unless `"allow_outside_think": true` is passed. In the embedded Web UI, press `Cmd+Enter` (macOS) or `Ctrl+Enter` (Windows/Linux) in the single prompt box during `<think>` (plain `Enter` remains blocked while streaming). Cancel a specific stream with `POST /v1/cancel` and `{"request_id": "<id>"}`.
- **Idle KVzip Compression & Workspace Prewarm Daemon (F5)**:
  When no foreground generation is running (after `--idle-grace-ms`, default `400`), Phollama compresses idle sequences using RoPE-invariant KVzip scoring (combining Value/Key norms, global centroid rarity, local Key distinctiveness, and subword-span smoothing, with optional reconstruction-probe salience; `--kvzip-ratio`, default `0.28`; `--kvzip-min-tokens`, default `256`) and watches `--tools-root` via macOS `FSEvents` (Linux `inotify`) to prewarm edited file chunks. When compressed prefixes fit physically inside the slot KV budget, logical prompt admission extends up to `4x` `--ctx-size`. Any arriving foreground request preempts background work immediately. Inspect or trigger manually with `GET /v1/kv/daemon` and `POST /v1/kv/compress`, or disable with `--no-idle-daemon`.
- **Compiler / LSP In-Turn KV Rollback (F6)**:
  Enable with `--verify-code` (or per request `"verify_code": true`) and optional `--code-verifier-cmd <cmd>`, `--lsp-cmd <cmd>`, and `--max-code-rewinds <n>` (default `3`). Fenced code blocks and `write_file`/`edit_file` tool arguments are verified incrementally at block boundaries; confirmed errors rewind KV in-turn, inject a short silent diagnostic hint, and regenerate without emitting broken code bytes to SSE.
- **Git-Style KV Context Branching (F7)**:
  Use `GET /v1/kv/branches`, `POST /v1/kv/branches`, `POST /v1/kv/branches/fork`, `POST /v1/kv/branches/rewind`, `POST /v1/kv/branches/squash-merge`, and `DELETE /v1/kv/branches/<id>` to fork parent KV prefixes with zero copy, run subagents on isolated branches (bound via `X-Phollama-KV-Branch: <id>` or `"kv_branch"`), discard intermediate subagent KV blocks, and splice only summary tokens onto the parent cursor.
- **Soft Thinking Continuous Concept Reasoning (F9)**:
  Enable with `--soft-thinking` (or per request `"soft_thinking": true`, `"soft_thinking_max_topk"`, `"soft_thinking_entropy_threshold"`). Inside `<think>`, Phollama feeds the probability-weighted embedding mixture `sum_i p_i * e_i` back into the input layer until Cold-Stop entropy convergence or `</think>`, then returns to discrete token sampling.
