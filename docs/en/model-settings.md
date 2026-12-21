[English](model-settings.md) · [日本語](../ja/model-settings.md) · [简体中文](../zh-CN/model-settings.md) | [README](../../README.md) | [Docs Index](README.md)

# Model and memory settings

Run `Phollama --help` for the full option list. These settings depend on the model and backend.

| Goal | Options |
| --- | --- |
| Reduce memory use for supported MoE models | `--moe-quant auto` selects an expert quantization based on memory. `--fast` also quantizes dense weights. Quantization can affect output quality. |
| Keep experts on the CPU with a GPU cache | `--cpu-moe --moe-cache-mib 4096` |
| Cache-aware MoE routing (experimental) | `--moe-cache-aware` enables guarded L1/L2 cache-aware expert routing on large MoE models while preserving exact routing on edge layers (off by default). |
| Reduce KV cache size | `--cache-type-k q8_0 --cache-type-v q4_0` |
| Reuse prompt prefixes across restarts | `--kv-cache-dir ~/.cache/phollama/kv --kv-cache-max-mib 4096` |
| Compose non-prefix modular KV chunks (CacheBlend) | Enabled by default on standard (non-hybrid, non-recurrent) Transformer KV caches to reuse content-defined document chunks when prompt segments are reordered or edited. Tune selective recomputation with `--kv-blend-ratio <0..0.5>` (default `0.125`) or disable with `--no-modular-kv`. Hybrid/recurrent models fall back automatically to prefix KV matching. |
| Serve several requests | `--parallel 4 --ctx-size 32768` increases the memory required for context (`serve` defaults to `--parallel 4`; pass `--parallel 1` on 4 to 8 GiB VRAM GPUs to minimize KV cache VRAM). |
| Accelerate `Muse-Glimmer-1.5-30B` with companion DFlash-2 | `--hyper-fast` applies Q4_0 dense quantization, Q8_0 KV cache, and single-slot UMA defaults, and auto-pairs the official DFlash-2 drafter (using a local `Muse-Glimmer-1.5-30B-assistant` directory or downloading the INT4 draft GGUF into `~/.phollama/drafts/`). |
| Try speculative decoding | Use `--spec-ngram` for repeated text or `--draft-model ./draft.gguf` for a compatible draft model. Gains depend on the workload and verification cost. |
| Ground edit-tool targets & speculate read-only tools | `--tools-root <dir>` (alias `--tools-workdir <dir>`) scopes local file tools, constrains edit-tool path and target-substring (`old_text` / `old_string`) logits to real workspace files via a Suffix Automaton, and speculatively runs read-only tools (`read_file`, `list_dir`, `search_files`, `web_fetch`, `web_search`, and `readOnlyHint` MCP tools) with background next-turn KV pre-prefill. Disable individually with `--no-entity-grounding` or `--no-spec-tools`. |
| Idle KVzip compression & workspace prewarm (F5) | Runs automatically while the GPU is idle (`--idle-grace-ms <ms>`, default `400`). Tunes retention ratio with `--kvzip-ratio <0.1..1.0>` (default `0.28`) and minimum sequence length with `--kvzip-min-tokens <n>` (default `256`). Disable with `--no-idle-daemon`. |
| In-turn compiler / LSP code verification (F6) | `--verify-code` rolls back broken code blocks inside the active turn using compiler or stdio LSP checks (`--code-verifier-cmd <cmd>`, `--lsp-cmd <cmd>`, `--max-code-rewinds <n>`). |
| Soft Thinking continuous concept reasoning (F9) | `--soft-thinking` mixes top embedding candidates inside `<think>` until Cold-Stop entropy convergence or `</think>`. Tune with `--soft-thinking-topk <1..64>` and `--soft-thinking-entropy <f>`. |

For example, to serve a directory of models with a persistent KV cache, run

```sh
Phollama serve --models-dir ~/.phollama/models --parallel 2 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --kv-cache-dir ~/.cache/phollama/kv --kv-cache-max-mib 4096 --tui
```

## PHOTON conversion

The optional PyTorch export step requires Python and the dependencies listed in the [export script](../../scripts/export_pytorch_to_safetensors.py).

```sh
python3 scripts/export_pytorch_to_safetensors.py \
  --checkpoint path/to/photon_weights.pt --config path/to/config.json \
  --tokenizer path/to/tokenizer.json --out-dir ./photon_hf_dir
Phollama convert --in ./photon_hf_dir --out ./photon-model-q8.phuf --quant q8_0
Phollama run ./photon-model-q8.phuf --mode hiergen -p "Explain hierarchical context compression."
```
