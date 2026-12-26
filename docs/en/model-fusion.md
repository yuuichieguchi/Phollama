[English](model-fusion.md) · [日本語](../ja/model-fusion.md) · [简体中文](../zh-CN/model-fusion.md) | [README](../../README.md) | [Docs Index](README.md)

# Model Fusion

Combine multiple local models directly in the **Embedded Web UI** (**Fusion** button → **Model Fusion Studio**), via CLI flags (`serve`, `run`, `inspect`, `bench`), or through the HTTP API.

## Demos

### Think Relay (Dual-Resident): `Qwen4-35B-A3B` -> `LLM-jp-4.2-8B`

![Side-by-side comparison: Vanilla Qwen4-35B-A3B vs. Qwen4-35B-A3B to LLM-jp-4.2-8B Think Relay](../../assets/phollama-fusion-qwen4-llmjp42-ja.gif)

*1.0x unedited real-time recording on Apple M1 Pro 32GB Unified Memory + External USB SSD + Q4_0 Dense Cache (`.phdc`), `Thinking Budget: 256`, Tools OFF. Left: vanilla `Qwen4-35B-A3B` (`18.9s/turn`, `26.5` / `27.5 tok/s`, `16.75 GiB`) mixes foreign tokens and meta-notes into Japanese answers. Right: `think_relay` (`--fusion think_relay --max-loaded-models 2 --dense-quant q4_0`) keeps both models resident (`22.94 GiB`, `14.8s/turn`, Turn 2 in `7.8s` at `29.6 tok/s`) and relays `Qwen4` reasoning into `LLM-jp-4.2-8B` for natural 3-sentence Japanese.*

### Think Relay (Single-Slot Swapping): `Qwen4-35B-A3B` -> `Gemma-4-31B-it`

![Side-by-side comparison: Vanilla Qwen4-35B-A3B vs. Qwen4-35B-A3B to Gemma-4-31B-it Think Relay](../../assets/phollama-fusion-qwen4-gemma4-ja.gif)

*1.0x unedited real-time recording on Apple M1 Pro 32GB Unified Memory + External USB SSD + Q4_0 Dense Cache (`.phdc`), `Thinking Budget: 256`, Tools OFF. Left: vanilla `Qwen4-35B-A3B` (Ora 2.6bpw) shows foreign-language bleed and typos. Right: `think_relay` (`--fusion think_relay --max-loaded-models 1 --dense-quant q4_0`) swaps between the 35B MoE reasoner and the 31B dense writer within 32 GB Unified Memory to produce clean, natural Japanese.*

## Choosing a fusion mode

- **"Mix strengths of multiple models with zero extra inference latency or memory"** → **`weight_merge`** (`linear` / `slerp`): Interpolates weights on the fly at load time with zero intermediate disk files, running at single-model speed and VRAM.
- **"Blend per-token probabilities across same-tokenizer models without modifying weights"** → **`logit_ensemble`**: Combines each model's log-softmax distribution with custom weights at every decoding step.
- **"Inject behavior or specialization from small models into a large base model without retraining it"** → **`proxy_tuning`**: Steers a large base model at token level via `Base + α·(Expert − SmallBase)` using a small tuned/base pair.
- **"Combine different architectures (e.g., a strong reasoning model + a natural-writing model)"** → **`think_relay`**: Stage 1 Reasoner generates `<think>...</think>`, and Stage 2 Writer generates the final response, each using its own native tokenizer and chat template.
- **"Have multiple different architectures draft candidate answers and synthesize one best response"** → **`moa`** (Mixture-of-Agents): Multiple Proposers draft independently and an Aggregator refines and merges them into one final answer.

| Mode (`--fusion`) | Best for | Key options |
| --- | --- | --- |
| `weight_merge` | Zero runtime overhead (single-model speed & memory) across GGUF, SafeTensors, and Ollama manifests | `--merge-method linear\|slerp`, `--slerp-t <0..1>`, `--fusion-weights <w1,w2,...>`, `--dense-quant`, `--moe-quant` |
| `logit_ensemble` | Token-level probability fusion across same-tokenizer models | `--fusion-weights <w1,w2,...>`, `--raw-logits` (disable log-softmax normalization) |
| `proxy_tuning` | Steering a large base model with small tuned/base pair (`Base + α·(Expert − SmallBase)`) | `--proxy-alpha <f>`, `--raw-logits` |
| `think_relay` | Cross-architecture two-stage relay (Stage 1 Reasoner `<think>` → Stage 2 Writer final answer) | Each stage uses its own native tokenizer and chat template |
| `moa` | Cross-architecture Mixture-of-Agents (multiple Proposers → Aggregator synthesis) | `--moa-aggregator <model>`, `--moa-proposer-tokens <n>` |

## CLI examples

```sh
# 1. On-the-fly SLERP weight merge (runs as one model)
Phollama serve --model ./Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --model ./Qwen3-4B-Thinking-2507-Q4_K_M.gguf \
  --fusion weight_merge --merge-method slerp --slerp-t 0.5 \
  --dense-quant q8_0 --fusion-alias qwen3-4b-slerp

# 2. Token-level logit ensemble (same tokenizer)
Phollama serve --model ./a.gguf --model ./b.gguf \
  --fusion logit_ensemble --fusion-weights 0.6,0.4

# 3. Proxy Tuning (Large Base + alpha * (Small Expert - Small Base))
Phollama serve --model ./Qwen3-8B-Q4_K_M.gguf \
  --model ./Qwen3-4B-Thinking-2507-Q4_K_M.gguf \
  --model ./Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --fusion proxy_tuning --proxy-alpha 0.6

# 4. Cross-architecture Think Relay (Reasoner -> Writer)
Phollama serve --model ./reasoner.gguf --model ./writer.gguf \
  --fusion think_relay --fusion-alias relay

# 5. Mixture-of-Agents (Proposers -> Aggregator)
Phollama serve --model ./proposer-a.gguf --model ./proposer-b.gguf \
  --fusion moa --moa-aggregator ./proposer-a.gguf --moa-proposer-tokens 224
```

## HTTP API

Register a persistent virtual/merged model with `POST /v1/models/fusion` (unload via `POST /v1/models/fusion/delete` or `DELETE /v1/models/<id>`), or pass an inline `"fusion"` object to `POST /v1/chat/completions`, `POST /v1/responses`, `POST /v1/completions`, or `POST /api/chat` (inline fusion supports `logit_ensemble`, `proxy_tuning`, `think_relay`, and `moa`; create `weight_merge` models once via `POST /v1/models/fusion`).

```sh
curl -s http://127.0.0.1:11435/v1/models/fusion \
  -H 'Content-Type: application/json' \
  -d '{"mode":"think_relay","alias":"my-relay","models":["reasoner","writer"]}'
```
