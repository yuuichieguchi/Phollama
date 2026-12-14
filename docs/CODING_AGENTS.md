# Coding Agents Integration Guide

Phollama speaks **OpenAI Chat Completions**, **OpenAI Responses API**, **Anthropic Messages API**, and **Ollama API** natively from a single server.

Start the server with `--ollama-compat` to expose the Ollama routes. Replace the sample model ID with an ID from `GET /v1/models`.

Run `Phollama connect` to auto-detect tools in your `$PATH` and print ready-to-paste commands and configs:

```sh
Phollama connect
# Or inspect a specific tool:
Phollama connect claude-code --url http://127.0.0.1:11435 --model qwen4:35b-a3b
# Or export machine-readable JSON:
Phollama connect --json
```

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
