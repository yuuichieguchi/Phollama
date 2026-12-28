[English](model-settings.md) · [日本語](../ja/model-settings.md) · [简体中文](../zh-CN/model-settings.md) | [README](../../README.md) | [Docs Index](README.md)

# Model and memory settings

Run `Phollama --help` for the full option list. These settings depend on the model and backend.

| Goal | Options |
| --- | --- |
| Reduce memory use for supported MoE models | `--moe-quant auto` selects an expert quantization based on memory. `--fast` also quantizes dense weights. Quantization can affect output quality. |
| Sensitivity-based mixed-precision quantization (imatrix / GSQ-RCO) | `--imatrix <path\|auto\|none>` loads upstream GGUF imatrix (`.in_sum2`/`.counts`), legacy `.dat`, or `.phsp.json` sensitivity profiles (auto-discovers model sidecars and `~/.cache/phollama/imatrix/`, falling back to built-in profiles `qwen4-35b-a3b`, `deepseek-v4.1-flash`, `nemochonk-nano-95b-a7b`, `qwen3-moe`, `generic-moe`). Disable with `--no-imatrix`, enable optional remote fetch with `--imatrix-auto-fetch` (via `PHOLLAMA_IMATRIX_BASE_URL` or profile URL), override profile with `--sensitivity-profile <id\|path>`, and tune `--moe-quant mixed` budget with `--moe-bpw <float>`. Dense `.phdc` and MoE `PHMC0002` disk caches include the imatrix fingerprint to prevent cross-profile collisions. |
| Native imatrix calibration & PPL/KLD evaluation | `Phollama imatrix <model> -f <text_file> -o <out.gguf> [--chunk-size <n>] [--chunks <n>]` collects per-tensor activation statistics (including MoE expert projections) into GGUF imatrix format. `Phollama ppl <model> -f <text_file> [--chunk-size <n>] [--chunks <n>] [--save-logits <path>] [--ref-logits <path>] [--json]` measures held-out perplexity, full-vocabulary KL divergence (`PHLG0001` reference logits), and top-1 match rate. Both accept standard engine quantization flags (`--dense-quant`, `--moe-quant`, `--imatrix`, `--no-imatrix`, `--moe-bpw`, `--sensitivity-profile`). |
| Low-bit MoE anti-loop sampling defaults | When `--moe-quant` is `q2_k`, `q2_0`, `iq2_s`, `iq2_xs`, `iq2_xxs`, or `iq1_s` and model defaults leave repetition/presence/frequency penalties and `min_p` disabled, Phollama automatically applies `repeat_penalty=1.05`, `presence_penalty=0.6`, and `min_p=0.05`. Explicit CLI flags or API parameters always override. |
| Keep experts on the CPU with a GPU cache | `--cpu-moe --moe-cache-mib 4096`. For `1x-3x RAM` MoE GGUF and 4-bit MLX SafeTensors models whose non-PLE weights exceed swap-free UMA headroom, Phollama enables `--cpu-moe`, `--moe-cache-mib` (dynamic floor down to `256 MiB`), `--moe-cache-aware`, `--lazy-mode on`, and `--batch-size 256` automatically (plus `--no-mtp` on `<= 24 GiB` RAM when non-PLE weights exceed physical RAM; override with `--mtp` or `--draft-model`). On discrete GPUs (CUDA, ROCm, Vulkan, SYCL), the auto-tuner evaluates free VRAM rather than host RAM: models that fit in discrete VRAM stay fully GPU-resident without `--cpu-moe`, and models exceeding VRAM auto-enable `--cpu-moe` with `--moe-cache-mib` sized to remaining free VRAM. Split-GGUF `per_layer_token_embd.weight` tables (`>= 256 MiB`) attach an `F_NOCACHE=1` Direct-I/O row cache automatically. Block-32 MXFP8 (`F8_E4M3` + `I8` UE8M0 `.scale`) GGUFs load with zero repacking, `Phollama pull mistral-5-nano:iq2_xxs` fetches `NemoChonk-Nano-95B-A7B-Preview`, and standalone MTP-only draft GGUFs are excluded from primary model selection. Use `PHOLLAMA_UMA_CAP_MIB=<mib>` to cap the effective UMA budget. For `DeepSeek-V4.1-Flash-1214` (`Phollama pull deepseek-v4.1-flash:iq2_xxs` or zero-conversion SafeTensors `Phollama pull deepseek-v4.1-flash`) on `<= 40 GiB` RAM, Phollama also auto-applies `--dense-quant q4_k`, `Q8_0` KV cache, and `F_NOCACHE=1` Direct-I/O for MXFP4 experts and the 256 MiB Engram lookup cache. |
| Cache-aware MoE routing (experimental) | `--moe-cache-aware` enables guarded L1/L2 cache-aware expert routing on large MoE models while preserving exact routing on edge layers (off by default). |
| Reduce KV cache size | `--cache-type-k q8_0 --cache-type-v q4_0` |
| Reuse prompt prefixes across restarts | `--kv-cache-dir ~/.cache/phollama/kv --kv-cache-max-mib 4096` |
| Compose non-prefix modular KV chunks (CacheBlend) | Enabled by default on standard (non-hybrid, non-recurrent) Transformer KV caches to reuse content-defined document chunks when prompt segments are reordered or edited. Tune selective recomputation with `--kv-blend-ratio <0..0.5>` (default `0.125`) or disable with `--no-modular-kv`. Hybrid/recurrent models fall back automatically to prefix KV matching. |
| Serve several requests | `--parallel 4 --ctx-size 32768` increases the memory required for context (`serve` defaults to `--parallel 4`; pass `--parallel 1` on 4 to 8 GiB VRAM GPUs to minimize KV cache VRAM). |
| Accelerate `Muse-Glimmer-1.5-30B` & `Qwen4-35B-A3B` with companion DFlash-2 | When a 16-bit dense SafeTensors model exceeds swap-free UMA headroom, Phollama automatically selects `--dense-quant q8_0` (when Q8_0 fits full GPU residency) or `--dense-quant q4_0` instead of MoE auto-quant, and auto-pairs any local companion DFlash-2 draft model (`Muse-Glimmer-1.5-30B-assistant` or `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`). `--hyper-fast` additionally forces Q4_0 dense quantization and allows downloading the official INT4 draft GGUF into `~/.phollama/drafts/` if missing. For `Qwen4-35B-A3B`, any local companion `Qwen4-35B-A3B-DFlash2-*.gguf` in the model directory, its parent directory, `PHOLLAMA_DRAFT_DIR`, or `~/.phollama/drafts/` is paired automatically when MTP is enabled (disable with `--no-mtp`, override with `--draft-model`). Auxiliary `dflash` and `clip` companion artifacts are excluded from directory model lists. |
| Load `Nemotron-H` & MLX 4-bit affine SafeTensors directly | Native `nemotron_h` / `nemotron_h_moe` conversion profile with `tekken` pre-tokenizer and lossless MLX 4-bit affine (`.weight` + `.scales` + `.biases` to `Q4_1`) repacking. When `--cpu-moe` is active (auto or explicit), 3D MLX 4-bit affine MoE expert tensors stream per expert from `.safetensors` via Direct-I/O with zero host RAM allocation. |
| Try speculative decoding | Use `--spec-ngram` for repeated text or `--draft-model ./draft.gguf` for a compatible draft model. Gains depend on the workload and verification cost. |
| Ground edit-tool targets & speculate read-only tools | `--tools-root <dir>` (alias `--tools-workdir <dir>`) scopes local file tools, constrains edit-tool path and target-substring (`old_text` / `old_string`) logits to real workspace files via a Suffix Automaton, and speculatively runs read-only tools (`read_file`, `list_dir`, `search_files`, `web_fetch`, `web_search`, and `readOnlyHint` MCP tools) with background next-turn KV pre-prefill. Disable individually with `--no-entity-grounding` or `--no-spec-tools`. |
| Enable multimodal vision input (`libmtmd`) | `--vision auto\|on\|off\|gpu\|cpu` (optional `--mmproj /path/to/mmproj.gguf`; SafeTensors VLM directories and Ollama manifests for Qwen4-VL, Qwen3/3.5-VL, Qwen2/2.5-VL, Muse-Glimmer, and DeepSeek-V4.1 automatically materialize and cache their embedded vision weights; bounds: `--image-min-tokens <n>`, `--image-max-tokens <n>`). Pass `--image <path>` to `Phollama run` (repeatable). Vision executes inside the main continuous-batching scheduler with prefix KV caching, concurrent slots, MTP/DFlash speculation, and F4 to F9 controls. |
| Configure OpenAI-compatible image generation | `--image-gen-bin /path/to/sd-cli --image-gen-model /path/to/model.gguf --image-gen-dir <dir> --image-gen-steps 8 --image-gen-cfg 1.0`. |
| Multi-GPU layer/row splitting & disaggregated prefill/decode | `--gpus 0,1 --layer-split auto` (or explicit cut points like `--layer-split 11,24,36`), `--split-mode layer|row|none`, `--main-gpu <id>`, `--tensor-split <f1,f2,...>`, `--peer-device` (enables CUDA P2P/NVLink), `--pipeline-windows <n>` (1..8 scheduler copy windows), `--prefill-gpu <id> --decode-gpu <id>` (runs prefill on GPU P and transfers KV/state to GPU D when distinct valid GPUs exist). |
| Tier presets & provider selection | `--tier compact|balanced|ultra` and `--provider auto|unsloth|official|bartowski|mlx`. Explicit user flags override tier defaults. |
| Active long-context KV spill, CUDA pinned MoE & co-activation | `--kv-spill-dir <dir> --kv-spill-max-mib 4096`, `--moe-adapt-mid` (adaptive swap/bias tuning at 15% to 65% VRAM occupancy), `--moe-arena-pin-gib <gib>` (pinned host RAM `CUDA_Host` / `cudaHostRegister` budget cap), `--moe-coactivation-path <file.phca>` (hot-path recording, cross-layer prefetch, and cold seeding), `--no-moe-coactivation`, `--prefill-skip-tail-layers <n>` (ingestion-only tail-layer MoE bypass, clamped to 25% of layers). On Linux with `liburing`, `PHMC0002` cache reads use batched `io_uring`. |
| Live KV streaming, dynamic KV growth & Hadamard Q4 KV | `--kv-streaming` (streams full-context KV layers from pinned host RAM via a 2-slot VRAM staging ring and async PCIe H2D/D2H DMA), `--kv-resident <n>` (number of KV layers kept resident in VRAM; implies `--kv-streaming`), `--kv-grow` (starts compact and grows KV capacity dynamically up to `--ctx-size`), `--kv-grow-init <n>` (initial per-slot KV capacity for `--kv-grow`), `--kv-hadamard` (forces Walsh-Hadamard KV rotation and defaults unset KV types to `q4_0`), `--no-kv-hadamard` (disables KV rotation), `--cache-type-k hq4_0 --cache-type-v hq4_0` (shorthand for `q4_0` + Hadamard rotation). |
| Tiered Virtual KV (`NVMe-VKV`) | Enabled automatically out-of-the-box at `128K` (`131072`) context on `qwen4exp` alongside companion `DFlash-2` speculative decoding (draft KV capped at `32K`, stepping aside cleanly beyond `32K`). Configurable in Desktop App / Web UI **Controls** (Context Window, Virtual KV `On (Auto)` / `On (Force)` / `Off`, Virtual KV Quant, Virtual KV Storage `kv_virtual_dir` for internal default, external volumes, or custom path, persisted via `GET/POST /v1/engine/config`) or via CLI flags: `--kv-virtual <auto\|on\|off>` (default `auto`: stays inert when context fits in resident memory; pages cold KV blocks to 4 KiB-aligned Direct-I/O NVMe storage using QSA pooled-key indexing on `qwen4exp` or reversible KVzip with a 2-level min-max box index on full-attention models), `--kv-virtual-dir <dir>` (NVMe block store directory), `--kv-virtual-max-mib <mib>` (disk budget cap, default `16384`), `--kv-virtual-hot-tokens <n>` (resident GPU hot ring per sequence, default `512`), `--kv-virtual-quant <hq4_0\|q8_0\|asym>` (cold block format, default `hq4_0`), `--kv-virtual-jaccard <0..1>` (adaptive working-set refresh threshold, default `0.85`). Decode refreshes after the first generated token run via asynchronous prefetch overlapped with GPU compute by default (set `PHOLLAMA_VKV_ASYNC_PREFETCH=0` to force synchronous refreshes). |
| Profiles, daemon & dry-run plan | `--profile <name|path>`, `--save-profile <name>`, repeatable `--set KEY=VALUE`, `--plan` (`--json`), `--daemon`, and `--log-file <path>`. |
| Sessions, compaction, skills & safety gate | `--sessions-dir <dir>`, `--auto-compact`, `--compact-threshold 0.85`, `--compact-reasoning-effort off|low|medium|high`, `--skills-dir <dir>`, `--auto-skills`, `--no-skills`, `--safety-gate <script_or_bin>`, `--safety-gate-timeout-ms <ms>`. |
| Idle KVzip compression & workspace prewarm (F5) | Runs automatically while the GPU is idle (`--idle-grace-ms <ms>`, default `400`). Tunes retention ratio with `--kvzip-ratio <0.1..1.0>` (default `0.28`) and minimum sequence length with `--kvzip-min-tokens <n>` (default `256`). When compressed prefixes fit physically in slot KV memory, admitted logical prompt length extends up to `4x` `--ctx-size`. Edited files under `--tools-root` are prewarmed via macOS `FSEvents` / Linux `inotify`. Disable with `--no-idle-daemon`. |
| In-turn compiler / LSP code verification (F6) | `--verify-code` rolls back broken code blocks inside the active turn using compiler or stdio LSP checks (`--code-verifier-cmd <cmd>`, `--lsp-cmd <cmd>`, `--max-code-rewinds <n>`). |
| Soft Thinking continuous concept reasoning (F9) | `--soft-thinking` mixes top embedding candidates inside `<think>` until Cold-Stop entropy convergence or `</think>`. Tune with `--soft-thinking-topk <1..64>` and `--soft-thinking-entropy <f>`. |

For example, to serve a directory of models with a persistent KV cache, run

```sh
Phollama serve --models-dir ~/.phollama/models --parallel 2 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --kv-cache-dir ~/.cache/phollama/kv --kv-cache-max-mib 4096 --tui
```

Additional examples:

```sh
# Multi-GPU split with tier preset and dry-run plan
Phollama serve /path/to/model.gguf --gpus 0,1 --layer-split auto --tier compact --plan --json

# Multimodal vision input
Phollama serve /path/to/model.gguf --mmproj /path/to/mmproj.gguf --vision gpu --image-max-tokens 1024

# Agent session with compaction, SKILL.md catalog, and fail-closed safety gate
Phollama serve /path/to/model.gguf --tools-root /path/to/workspace \
  --auto-compact --compact-threshold 0.85 --compact-reasoning-effort low \
  --auto-skills --safety-gate scripts/phollama-safety-gate.mjs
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
