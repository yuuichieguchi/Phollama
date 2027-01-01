# Phollama Benchmarks & Reproduction Guide

## Interactive chat release protocol

Use [record.py](../scripts/demo/record.py) with a cold server, an empty prompt cache and three previously unseen English prompts. Include ordinary conversation and use diverse vocabulary. Supply all three prompts explicitly because the demo configuration uses different prompts.

```sh
python3 scripts/demo/record.py --model "$MODEL" --serve-args="--fast --moe-quant q2_k" \
  --prompt "$FIRST_PROMPT" --prompt "$SECOND_PROMPT" --prompt "$THIRD_PROMPT" \
  --out dist/demo/interactive-chat.json
```

The recorder starts `Phollama serve --tui` and `Phollama chat`. Check that each answer is complete, natural English without repetition loops. Record each turn's prefill, decode rate and draft acceptance, the three-turn average, Process Mem, RSS and swap delta. Compare like-for-like runs on the same hardware and model. Check per-step latency as well as acceptance. The release threshold is an improvement of at least 2.00 tok/s over the current release on main, with no quality regression and zero additional swap.

## 1. Inference Server Comparison

**Primary Hardware & Storage**: **Apple M1 Pro 32GB Unified Memory + External USB SSD (`/Volumes/SP_SSD_1TB`) + Local NVMe cache** (the single Linux NVIDIA L4 24 GiB CUDA row is explicitly labeled).
**Compared Servers**:
- **Phollama** (leftmost column): latest `perf/beat-inferrax` on `dc2d7a7` (included in `v0.18.0`, zero manual CLI quantization flags); historical `v0.17.0` and `v0.10.0` measurements are explicitly labeled.
- **Magnitude `0.3.50`**: GGUF-only server tested on the same checkpoints and memory budgets.
- **Strata** (`v0.2.34` / build `0.1.84`, `v0.1.77-metal`, and `v0.2.37` / engine `0.1.89` on CUDA): `.strata` compact-pack server.
- **Inferrax `0.1.0`** (`erfanzar/inferrax` commit `73e8659`): compiled locally with `rustc 1.93.1` (`cargo build --release --locked`).

**Convention**: **Bold** marks the best verified number in each row (higher is better for `tok/s`; lower is better for RSS, prefill/boot/wall latency, and swapouts).

| Model | Setup | Metric | Phollama | Magnitude | Strata | Inferrax |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B-NVFP4` (`43.9 GB`) + `DFlash2`** | `M1 Pro 32 GB` | `3-turn avg decode` | **`25.78 tok/s`** (`v0.17.0`: `22.09`, note 1) | `12.01 tok/s` | Not tested | Unsupported (`EXIT=1`, GGUF) |
| **`Qwen4-35B-A3B-NVFP4` (`43.9 GB`) + `DFlash2`** | `M1 Pro 32 GB` | `Turn 1 prefill` | **`679.2 ms`** (`v0.17.0`: `721.6 ms`) | `8.62 s` | Not tested | Unsupported |
| **`Qwen4-35B-A3B-NVFP4` (`43.9 GB`) + `DFlash2`** | `M1 Pro 32 GB` | `Peak RSS` | `16.67 GiB` (`+222.19 MiB`, note 1; `v0.17.0`: `20.25 GiB`) | **`16.05 GiB`** (`Swap +0`) | Not tested | Unsupported |
| **`Qwen4-35B-A3B-NVFP4` (`43.9 GB`) + `DFlash2`** | `M1 Pro 16 GiB cap (4K ctx)` | `3-turn avg decode` | **`17.61 tok/s`** (`v0.17.0`: `15.64`) | `10.42 tok/s` | Not tested | Unsupported (`EXIT=1`, GGUF) |
| **`Qwen4-35B-A3B-NVFP4` (`43.9 GB`) + `DFlash2`** | `M1 Pro 16 GiB cap (4K ctx)` | `Peak RSS` | **`9.68 GiB`** (`Swap +0`; `v0.17.0`: `8.95 GiB`) | `16.33 GiB` (over cap) | Not tested | Unsupported |
| **`Qwen4-35B-A3B-NVFP4` (`43.9 GB`) + `DFlash2`** | `M1 Pro 16 GiB cap (32K ctx)` | `3-turn avg decode` | **`14.78 tok/s`** (`v0.17.0`) | `10.42 tok/s` (default ctx) | Not tested | Unsupported (`EXIT=1`, GGUF) |
| **`Qwen4-35B-A3B-NVFP4` (`43.9 GB`) + `DFlash2`** | `M1 Pro 16 GiB cap (32K ctx)` | `Peak RSS` | **`7.28 GiB`** (`v0.17.0`, `Swap +0`) | `16.33 GiB` (over cap) | Not tested | Unsupported |
| **`Nemotron-30B-MXFP4` GGUF (`17.1 GB`)** | `M1 Pro 32 GB` | `3-turn avg decode` | **`33.46 tok/s`** (`v0.17.0`: `32.50`) | `18.43 tok/s` | Not tested | Unsupported (`EXIT=1`, GGUF) |
| **`Nemotron-30B-MXFP4` GGUF (`17.1 GB`)** | `M1 Pro 32 GB` | `Turn 1 prefill` | **`578.1 ms`** (`v0.17.0`: `679.5 ms`) | `9.56 s` | Not tested | Unsupported |
| **`Nemotron-30B-MXFP4` GGUF (`17.1 GB`)** | `M1 Pro 32 GB` | `Peak RSS` | **`19.32 GiB`** (`Swap +0`; `v0.17.0`: `19.28 GiB`) | `19.37 GiB` (`Swap +0`) | Not tested | Unsupported |
| **`Nemotron-30B-MXFP4` GGUF (`17.1 GB`)** | `M1 Pro 16 GiB cap (4K ctx)` | `3-turn avg decode` | **`17.18 tok/s`** (`v0.17.0`: `13.38`) | `8.98 tok/s` | Not tested | Unsupported (`EXIT=1`, GGUF) |
| **`Nemotron-30B-MXFP4` GGUF (`17.1 GB`)** | `M1 Pro 16 GiB cap (4K ctx)` | `Peak RSS` | **`10.42 GiB`** (`-47.75 MiB`; `v0.17.0`: `9.87 GiB`) | `17.84 GiB` (over cap) | Not tested | Unsupported |
| **`Nemotron-30B-MLX-4bit` SafeTensors (`17.8 GB`)** | `M1 Pro 32 GB` | `3-turn avg decode` | **`45.29 tok/s`** (`v0.17.0`, note 2) | Unsupported (GGUF only) | Not tested | Unsupported (`EXIT=1`, `nemotron_h`) |
| **`Nemotron-30B-MLX-4bit` SafeTensors (`17.8 GB`)** | `M1 Pro 32 GB` | `Peak RSS` | **`21.41 GiB`** (`v0.17.0`, note 2) | Unsupported | Not tested | Unsupported |
| **`Nemotron-30B-MLX-4bit` SafeTensors (`17.8 GB`)** | `M1 Pro 16 GiB cap (4K ctx)` | `3-turn avg decode` | **`13.50 tok/s`** (`v0.17.0`: `9.07`) | Unsupported (GGUF only) | Not tested | Unsupported (`EXIT=1`, `nemotron_h`) |
| **`Nemotron-30B-MLX-4bit` SafeTensors (`17.8 GB`)** | `M1 Pro 16 GiB cap (4K ctx)` | `Peak RSS` | **`11.00 GiB`** (`Swap +0`; `v0.17.0`: `10.33 GiB`) | Unsupported | Not tested | Unsupported |
| **`Qwen4-35B-A3B` (`q2_k` vs `Compact`)** | `M1 Pro 32 GB (temp=0, 128 tok)` | `Cold boot` | **`37.94 s`** (`v0.10.0`) | Not tested | `64 s` (`v0.2.34`) | Unsupported (`EXIT=1`) |
| **`Qwen4-35B-A3B` (`q2_k` vs `Compact`)** | `M1 Pro 32 GB (temp=0, 128 tok)` | `3-turn total prefill` | **`1,080.9 ms`** (`v0.10.0`) | Not tested | `2,298.3 ms` (`v0.2.34`) | Unsupported (`EXIT=1`) |
| **`Qwen4-35B-A3B` (`q2_k` vs `Compact`)** | `M1 Pro 32 GB (temp=0, 128 tok)` | `3-turn avg decode` | **`37.22 tok/s`** (`v0.10.0`) | Not tested | `27.77 tok/s` (`v0.2.34`) | Unsupported (`EXIT=1`) |
| **`Qwen4-35B-A3B` (12-tool agentic)** | `M1 Pro 32 GB (temp=0, 128 tok)` | `Cold decode` | **`3.30 tok/s`** (NVFP4) | Not tested | `3.20 tok/s` (`v0.1.77` Q2/Q3) | Unsupported (`EXIT=1`) |
| **`Qwen4-35B-A3B` (12-tool agentic)** | `M1 Pro 32 GB (temp=0, 128 tok)` | `Warm decode` | **`3.00 tok/s`** (NVFP4) | Not tested | `1.30 tok/s` (`v0.1.77` Q2/Q3) | Unsupported (`EXIT=1`) |
| **`Qwen4-35B-A3B` (12-tool agentic)** | `M1 Pro 32 GB (temp=0, 128 tok)` | `Cold wall time` | **`99.84 s`** (NVFP4) | Not tested | `200.36 s` (`v0.1.77`) | Unsupported (`EXIT=1`) |
| **`Qwen4-35B-A3B` (12-tool agentic)** | `M1 Pro 32 GB (temp=0, 128 tok)` | `Warm wall time` | **`56.48 s`** (NVFP4) | Not tested | `131.76 s` (`v0.1.77`) | Unsupported (`EXIT=1`) |
| **`Qwen4-35B-A3B` (12-tool agentic)** | `M1 Pro 32 GB (temp=0, 128 tok)` | `Restart Disk KV prefill` | **`18.38 s`** (`4,506/4,534` hit) | Not tested | `192.45 s` (`0` cached) | Unsupported (`EXIT=1`) |
| **`Qwen4-35B-A3B` (12-tool agentic)** | `M1 Pro 32 GB (temp=0, 128 tok)` | `System VM swapouts` | **`238,296`** | Not tested | `13,436,590` | Unsupported (`EXIT=1`) |
| **`Qwen4-35B-A3B`** | `Linux NVIDIA L4 24 GiB CUDA` | `Single-turn decode` | **`63.17 tok/s`** (auto; `64.83` no-spec) | Not tested | Blocked (`EXIT=1`, `AVX512-VBMI`) | Not tested |
| **`Qwen4-35B-A3B-DFlash2-BF16.gguf`** | `Local checkpoint (790 MB)` | `Support` | **Supported** (auto-paired) | Not tested | Not tested | Unsupported (`EXIT=1`, `Not a directory`) |
| **Raw Ollama `qwen4/35b-a3b`** | `Local checkpoint` | `Support` | **Supported** (note 3) | Not tested | Not tested | Unsupported (`EXIT=1`, `Not a directory`) |
| **HF SafeTensors `qwen4/35b-a3b`** | `Local checkpoint (1,466 shards)` | `Support` | **Supported** (`MLX_NVFP4` + `MLX_MXFP8`) | Unsupported (GGUF only) | Not tested | Unsupported (`EXIT=1`, missing `linear_attn.conv1d.weight`) |
| **`DeepSeek-V4.1-Flash-1214`** | `Local checkpoint (deepseek_v41_text)` | `Support` | **Supported** (native SafeTensors) | Unsupported (GGUF only) | Not tested | Unsupported (`EXIT=1`, `deepseek_v41_text`) |
| **`gemma-4-31B-it`** | `Local checkpoint (gemma4_text)` | `Support` | **Supported** (text + `libmtmd` vision) | Unsupported (GGUF only) | Not tested | Unsupported (`EXIT=1`, `gemma4_text`) |
| **`Muse-Glimmer-1.5-30B`** | `Local checkpoint (muse_glimmer_text)` | `Support` | **Supported** (text + `libmtmd` vision) | Unsupported (GGUF only) | Not tested | Unsupported (`EXIT=1`, `muse_glimmer_text`) |

Summary gains on Apple M1 Pro 32GB:
- Over **Phollama `v0.17.0`**, the `dc2d7a7` (`v0.18.0`) zero-flag runs improved cold 3-turn average decode speed by **`+0.96` to `+4.43 tok/s` (`+3.0%` to `+48.8%`)**.
- Over **Magnitude `0.3.50`**, Phollama `dc2d7a7` (`v0.18.0`) achieves **`1.69x` to `2.15x`** speedup on tested GGUF workloads (`1.42x` to `2.46x` on `v0.17.0`). On the 16 GiB budget, Magnitude `0.3.50` exceeded 16 GiB RSS on both GGUF models (`16.33 GiB` and `17.84 GiB`).
- Over **Strata**, Phollama achieves **`1.34x` (`+9.45 tok/s`)** on cold 3-turn `Qwen4-35B-A3B` (`v0.10.0` vs `v0.2.34`) and **`2.27x`** faster warm decode on the 12-tool agentic prompt (vs `v0.1.77-metal`).
- Across all 9 local checkpoints on Apple M1 Pro 32GB, **Inferrax `0.1.0` (`73e8659`)** exited with `EXIT=1` and could not serve any of them.

> **Note 1 (`Qwen4-35B-A3B-NVFP4` 32 GB native shared desktop session)**: On the shared 32 GiB desktop session (`vm.swapusage` started at `8263.12M / 9216.00M`), `dc2d7a7` reduced RSS from `20.25 GiB` (`v0.17.0`) to `16.67 GiB` while background desktop pressure moved system swap `+222.19 MiB` (`TUI Swap +20952` pages). `Nemotron-30B-MLX-4bit` 32 GB native was skipped for the `dc2d7a7` session because `free` swap headroom was `1226.44 MiB` and full residency requires `~22 GiB`.
> **Note 2 (`v0.17.0` `Nemotron-30B-MLX-4bit` 32 GB native OS swapout)**: On a shared 32 GiB macOS desktop session with active GUI apps, running the 17.8 GB MLX 4-bit SafeTensors model fully resident (`Process Mem 22.12 GiB`, `RSS 21.41 GiB`) pushed total unified memory to `29.81 / 32.00 GiB` and triggered `+2,888.31 MiB` (`+52,940` TUI pages) of background OS swapout. When sharing a 32 GiB Mac with heavy desktop workloads, use `PHOLLAMA_UMA_CAP_MIB=16384` (or `--cpu-moe`) to stay at `10.33 to 11.00 GiB RSS` with `Swap +0`.
> **Note 3 (Raw Ollama `qwen4/35b-a3b` zero-flag gate excluded)**: A separate zero-flag 16 GiB cap run on the raw Ollama `qwen4/35b-a3b` SafeTensors manifest (`dist/demo/build3-qwen4-ollama-st-16g.json`) inherited `temperature=1.0, presence_penalty=0, repeat_penalty=1, min_p=0` from the Ollama manifest's `params` blob (`sha256-448d2943...`). Because `resolved_moe_quant == "none"`, `apply_low_bit_moe_sampling_guard` did not override those defaults and Turn 1 drifted into a repetition loop (`4059 tok`), truncating Turns 2 and 3. That run is excluded from headline throughput claims (compare Section 2d for `--fast --moe-quant q2_k`, where the anti-loop guard activates).

## 2. Detailed Per-Turn & Workload Breakdowns

**Protocol for Sections 2a to 2c**: Genuinely cold server boot, cleared `~/.cache/phollama/kv`, and 3 unseen English turns executed end-to-end via `Phollama serve --tui` + `Phollama chat` (`scripts/demo/record.py`). `dc2d7a7` runs use `--config "" --serve-args="--tui" --chat-args="--max-tokens 4096"` (zero manual CLI quantization flags). Hardware & storage: Apple M1 Pro 32GB Unified Memory + External USB SSD (`/Volumes/SP_SSD_1TB`) + Local NVMe cache. Bold values mark the best result within each memory-budget tier.

### 2a. 43.9 GB `Qwen4-35B-A3B-NVFP4-GGUF` (+ sibling `Qwen4-35B-A3B-DFlash2-BF16.gguf`)

| Engine & Budget | Turn 1 Prefill | Turn 2 Prefill | Turn 3 Prefill | Turn 1 Decode | Turn 2 Decode | Turn 3 Decode | 3-Turn Avg | Spec Acceptance | Process Mem / Peak RSS | Swap Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phollama (`dc2d7a7`, `v0.18.0`)** (32 GB native) | **`679.2 ms`** | `4.73 s` | `6.82 s` | **`23.92 tok/s`** | **`29.45 tok/s`** | **`23.96 tok/s`** | **`25.78 tok/s`** | `41.8% / 53.3% / 45.3%` | `1.03 GiB` / `16.67 GiB` | `+222.19 MiB` (`TUI +20952`, note 1) |
| **Phollama `v0.17.0`** (32 GB native) | `721.6 ms` | **`3.21 s`** | **`2.17 s`** | `21.87 tok/s` | `23.47 tok/s` | `20.94 tok/s` | `22.09 tok/s` | `17.7% / 21.4% / 17.7%` | `984.49 MiB` / `20.25 GiB` | **`+0`** (`-64.00 MiB`) |
| **Magnitude `0.3.50`** (32 GB native) | `8.62 s` | `7.82 s` | `5.80 s` | `12.24 tok/s` | `12.16 tok/s` | `11.63 tok/s` | `12.01 tok/s` | N/A | **`16.05 GiB`** (`16,436.2 MiB`) | `+0` |
| **Phollama (`dc2d7a7`, `v0.18.0`)** (16 GiB cap, `4K ctx`) | `2.34 s` | `19.4 s` | `27.9 s` | **`17.30 tok/s`** | **`18.85 tok/s`** | **`16.67 tok/s`** | **`17.61 tok/s`** | `45.3% / 61.9% / 45.8%` | `7.23 GiB` / `9.68 GiB` | **`-216.00 MiB`** (`Swap +0`) |
| **Phollama `v0.17.0`** (16 GiB cap, `4K ctx`) | **`2.32 s`** | `16.4 s` | `8.41 s` | `16.05 tok/s` | `16.49 tok/s` | `14.38 tok/s` | `15.64 tok/s` | `33.4% / 35.6% / 28.7%` | `7.14 GiB` / **`8.95 GiB`** | `-122.93 MiB` (TUI `+836` transient) |
| **Magnitude `0.3.50`** (16 GiB budget) | `5.99 s` | **`5.90 s`** | **`5.96 s`** | `10.00 tok/s` | `11.05 tok/s` | `10.20 tok/s` | `10.42 tok/s` | N/A | `16.33 GiB` (`16,721.8 MiB`) | `+0` |
| **Phollama `v0.17.0`** (16 GiB cap, `32K ctx`) | **`2.32 s`** | `12.5 s` | `6.99 s` | **`14.11 tok/s`** | **`17.07 tok/s`** | **`13.15 tok/s`** | **`14.78 tok/s`** | `29.2% / 42.5% / 33.1%` | `4.13 GiB` / **`7.28 GiB`** | **`+0`** (`-240.07 MiB`) |

Key highlights:
- At **32 GB native**, Phollama `dc2d7a7` (`v0.18.0`) delivers **`25.78 tok/s`** (**2.15x** vs Magnitude `0.3.50`, **`+3.69 tok/s`** over `v0.17.0`) and **12.7x faster Turn 1 prefill** (`679.2 ms` vs `8.62 s`). `v0.17.0` delivered **3.65x faster total 3-turn prefill** (`6.10 s` vs `22.24 s`).
- Under a **16 GiB UMA cap**, Phollama `dc2d7a7` runs the 43.9 GB model at **`17.61 tok/s` (`9.68 GiB RSS`, `Swap +0`)**, and `v0.17.0` with a **32K context window (`--ctx-size 32768`)** maintains **`14.78 tok/s` (peak `17.07 tok/s`) at just `7.28 GiB RSS`** with `Swap +0`.
- **Output quality & prefix-sync notes**:
  - `dc2d7a7` `Qwen4` Turns 2 and 3 printed `cached 0/1240` / `cached 0/1644` (32 GB native) and `cached 0/1562` / `cached 0/2053` (16 GiB cap). This is intentional behavior from `main` commit `dc2d7a7` (`fix(dflash): preserve SWA DFlash-2 sync across short Disk, Radix, Spill, and Modular KV prefixes`), which clamps donor-less prefix reuse when `<think>` is stripped and `prompt.size() <= dspark_swa_win_ + 1` (`2049` tokens) so `DFlash2` keeps its sliding-window draft KV synchronized (`41.8%` to `61.9%` acceptance vs `17.7%` to `21.4%` in `v0.17.0`).
  - In `build2-qwen4-16g.json`, Turns 2 and 3 hit thinking budget close (`budget-closed`) with minor wording typos (`"Timsamento"`, `"Guidline"`) and a trailing `"*"` bullet on Turn 3, with zero repetition loops and complete code/answers. All other `dc2d7a7` runs produced complete English with zero loops.

### 2b. 17.1 GB `Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-MXFP4.gguf`

| Engine & Budget | Turn 1 Prefill | Turn 2 Prefill | Turn 3 Prefill | Turn 1 Decode | Turn 2 Decode | Turn 3 Decode | 3-Turn Avg | Spec Acceptance | Process Mem / Peak RSS | Swap Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phollama (`dc2d7a7`, `v0.18.0`)** (32 GB native) | **`578.1 ms`** | `3.62 s` | **`2.53 s`** | **`33.98 tok/s`** | **`33.23 tok/s`** | **`33.16 tok/s`** | **`33.46 tok/s`** | `36.2% / 35.3% / 33.2%` | `3.76 GiB` / `19.32 GiB` | **`-72.00 MiB`** (`Swap +0`) |
| **Phollama `v0.17.0`** (32 GB native) | `679.5 ms` | **`80.3 ms`** | `2.54 s` | `32.99 tok/s` | `32.30 tok/s` | `32.21 tok/s` | `32.50 tok/s` | `39.2% / 35.5% / 31.2%` | `3.66 GiB` / **`19.28 GiB`** | **`+0`** (`-56.00 MiB`) |
| **Magnitude `0.3.50`** (32 GB native) | `9.56 s` | `1.68 s` | `3.61 s` | `21.35 tok/s` | `14.89 tok/s` | `19.05 tok/s` | `18.43 tok/s` | N/A | `19.37 GiB` (`19,839.9 MiB`) | `+0` |
| **Phollama (`dc2d7a7`, `v0.18.0`)** (16 GiB cap) | **`2.89 s`** | `17.8 s` | **`8.24 s`** | **`17.02 tok/s`** | **`18.57 tok/s`** | **`15.96 tok/s`** | **`17.18 tok/s`** | `29.1% / 49.7% / 38.2%` | `9.49 GiB` / `10.42 GiB` | **`-47.75 MiB`** (`TUI +16`) |
| **Phollama `v0.17.0`** (16 GiB cap) | `9.40 s` | **`12.8 s`** | `9.08 s` | `13.04 tok/s` | `13.76 tok/s` | `13.34 tok/s` | `13.38 tok/s` | `43.3% / 46.4% / 34.5%` | `9.48 GiB` / **`9.87 GiB`** | **`+0`** (`0.00 MiB`) |
| **Magnitude `0.3.50`** (16 GiB budget) | `11.40 s` | `13.59 s` | `12.40 s` | `9.28 tok/s` | `9.08 tok/s` | `8.59 tok/s` | `8.98 tok/s` | N/A | `17.84 GiB` (`18,269.8 MiB`) | `+0` |

Key highlights:
- At **32 GB native**, Phollama `dc2d7a7` hits **`33.46 tok/s`** (**1.82x faster** than Magnitude `0.3.50`, **`+0.96 tok/s`** over `v0.17.0`) with **16.5x faster Turn 1 prefill** (`578.1 ms` vs `9.56 s`).
- Under a **16 GiB UMA cap**, Phollama `dc2d7a7` jumps **`+3.80 tok/s` (`+28.4%`)** over `v0.17.0` to **`17.18 tok/s`** (**1.91x faster** than Magnitude `0.3.50`) while holding RSS at **`10.42 GiB`** (`-7.42 GiB` less than Magnitude `0.3.50`).

### 2c. 17.8 GB `Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit` (Zero-Conversion SafeTensors)

| Engine & Budget | Turn 1 Prefill | Turn 2 Prefill | Turn 3 Prefill | Turn 1 Decode | Turn 2 Decode | Turn 3 Decode | 3-Turn Avg | Spec Acceptance | Process Mem / Peak RSS | Swap Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phollama `v0.17.0`** (32 GB native) | **`456.9 ms`** | **`2.00 s`** | **`426.6 ms`** | **`45.49 tok/s`** | **`44.98 tok/s`** | **`45.39 tok/s`** | **`45.29 tok/s`** | `38.3% / 30.1% / 37.8%` | `22.12 GiB` / `21.41 GiB` | `+2,888.31 MiB` (note 2) |
| **Phollama (`dc2d7a7`, `v0.18.0`)** (16 GiB cap) | `9.43 s` | **`13.2 s`** | **`10.4 s`** | **`15.90 tok/s`** | **`10.85 tok/s`** | **`13.75 tok/s`** | **`13.50 tok/s`** | `39.4% / 39.2% / 39.1%` | `11.00 GiB` / `11.00 GiB` | **`-96.00 MiB`** (`Swap +0`) |
| **Phollama `v0.17.0`** (16 GiB cap) | **`8.12 s`** | `16.2 s` | `12.9 s` | `9.13 tok/s` | `9.74 tok/s` | `8.34 tok/s` | `9.07 tok/s` | `39.3% / 42.9% / 35.5%` | `10.96 GiB` / **`10.33 GiB`** | `-7.69 MiB` (TUI `+20` transient) |
| **Magnitude `0.3.50`** | N/A | N/A | N/A | Unsupported | Unsupported | Unsupported | Unsupported | N/A | N/A | N/A |
| **Inferrax `0.1.0`** (`73e8659`) | N/A | N/A | N/A | Unsupported (`EXIT=1`, `nemotron_h`) | Unsupported | Unsupported | Unsupported | N/A | N/A | N/A |

Under the 16 GiB cap, `dc2d7a7` improved decode speed by **`+4.43 tok/s` (`+48.8%`)** over `v0.17.0` (`13.50` vs `9.07 tok/s`) with complete English output, zero loops, and `Swap +0`.

### 2d. `Qwen4-35B-A3B` Cold 3-Turn Chat (`q2_k` vs. Strata `v0.2.34` `Compact`)

Hardware & storage: Apple M1 Pro 32 GiB Unified Memory + external USB SSD (`SP_SSD_1TB`).
Workload: identical 3 unseen English conversational prompts (`temp=0.0`, `max_tokens=128`, cold server boot):
- **Phollama (`v0.10.0` / `main`)**: `qwen4:35b-a3b` Ollama SafeTensors/MLX manifest (`--fast --moe-quant q2_k --ctx-size 2048`)
- **Strata (`v0.2.34` / build `0.1.84`)**: `Qwen4-35B-A3B Compact` (`14 GB .strata + 11 GB PLE-Q4.gguf + 358 MB MTP`, `--context 4k --vision off`)

| Metric | Phollama (`q2_k`) | Strata (`Compact`) | Speedup |
| :--- | :---: | :---: | :---: |
| Cold Boot | **`37.94 s`** | `64 s` | **1.69x faster** |
| Turn 1 Prefill | **`310.1 ms`** | `857.1 ms` | **2.76x faster** |
| Turn 2 Prefill | **`263.2 ms`** | `561.7 ms` | **2.13x faster** |
| Turn 3 Prefill | **`507.6 ms`** | `879.5 ms` | **1.73x faster** |
| Total 3-Turn Prefill | **`1,080.9 ms`** | `2,298.3 ms` | **2.13x faster** |
| Turn 1 Decode | **`33.83 tok/s`** (`spec 57.0%`) | `28.26 tok/s` (`spec 71.6%`) | **+19.7%** |
| Turn 2 Decode | **`37.27 tok/s`** (`spec 61.7%`) | `26.93 tok/s` (`spec 62.8%`) | **+38.4%** |
| Turn 3 Decode | **`40.58 tok/s`** (`spec 61.0%`) | `28.12 tok/s` (`spec 70.1%`) | **+44.3%** |
| 3-Turn Avg Decode | **`37.22 tok/s`** | `27.77 tok/s` | **1.34x (+9.45 tok/s)** |
| Swap Delta | `-16.00 MiB` | `-32.00 MiB` | Zero extra swap |

### 2e. `Qwen4-35B-A3B` 12-Tool Agentic Prompt (Lossless NVFP4 vs. Strata `v0.1.77-metal`)

Workload: 12-tool MomongaAI GBNF agentic prompt (`temp=0`, `max_tokens=128`), comparing:
- **Phollama**: `17.28 GiB` lossless NVFP4 (`--moe-cache-mib 4096`)
- **Strata**: `v0.1.77-metal` (`8.00 GiB` lossy Q2/Q3)

| Engine | Server Boot (Cold) | Server Boot (Restart) | Cold Prefill (`CASE_A_COLD`) | Cold Decode (`CASE_A_COLD`) | Cold Turn Wall (`CASE_A_COLD`) | Warm Diff Prefill (`CASE_B_WARM`) | Warm Decode (`CASE_B_WARM`) | Warm Turn Wall (`CASE_B_WARM`) | Restart Disk KV Resume (`CASE_C`) | System VM Swapouts |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phollama** (Lossless NVFP4) | **`72.60 s`** | **`71.08 s`** | **`60.97 s`** (**`74.3 tok/s`**, 4,531 tok) | **`38.73 s`** (**`3.30 tok/s`**, MTP `64/76` `84.2%`) | **`99.84 s`** | **`13.38 s`** (**`3.8 tok/s`**, +51 tok) | **`42.72 s`** (**`3.00 tok/s`**, MTP `71/78` `91.0%`) | **`56.48 s`** | **`18.38 s`** prefill (`4,506/4,534` hit, **`60.26 s`** wall) | **`238,296`** |
| **Strata** (Lossy Q2/Q3) | `161.33 s` | `108.03 s` | `160.22 s` (`31.1 tok/s`, 4,976 tok) | `39.81 s` (`3.20 tok/s`, MTP `47/80` `58.8%`) | `200.36 s` | `34.66 s` (`3.1 tok/s`, +109 tok) | `96.91 s` (`1.30 tok/s`, MTP `51/78` `65.4%`) | `131.76 s` | `192.45 s` prefill (`0` cached, `199.78 s` wall) | `13,436,590` |
| **Speedup / Reduction** | **2.22x faster** | **1.52x faster** | **2.63x faster** | **Higher MTP + faster** | **2.01x faster** | **2.59x faster** | **2.27x faster** | **2.33x faster** | **10.5x prefill / 3.32x wall** | **> 56x lower** |

### 2f. Linux NVIDIA L4 24 GiB CUDA Diagnostic (`Qwen4-35B-A3B`, Single-Turn CLI)

Hardware & storage: GCE `g2-standard-8` (NVIDIA L4 `23,034 MiB` VRAM, compute capability `8.9`, driver `580.196.07`, CUDA `12.9.41`, `8` vCPU Cascade Lake Xeon lacking `avx512_vbmi`, `31 GiB` RAM, `150G` PD-SSD `nvme_card-pd`). This single-turn CLI measurement is separate from the official Apple M1 Pro 32 GiB cold 3-turn `serve --tui` + `chat` release gate protocol.

Fix verified in this run: `patches/llama.cpp-mlx-native.patch` previously ignored `ggml_dsv4_hc_post_gated` (`op_params[0] != 0`) inside `ggml/src/ggml-cuda/dsv4-hc.cu` (CUDA/HIP) and `ggml/src/ggml-sycl/dsv4-hc.cpp` (SYCL), producing garbled `qwen4exp` tokens on CUDA. After applying `2.0f * sigmoid(inject)` when `op_params[0] != 0`, output became coherent, technically accurate English.

| Arm / Configuration | Model / Pack | Prefill | Decode | Spec / KV / Memory | Output Quality |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Phollama CUDA** (default auto) | `Qwen4-35B-A3B-UD-Q2_K_XL` (`25.77 GiB`, 2 shards) | `464.70 ms` (`0/23` tok) | `63.17 tok/s` | `KV(q8_0/q8_0) 3.11 MiB`, `spec 66/127 (52.0%)`, Max RSS `16,157,064 KiB`, `Swaps: 0`, wall `10.01 s` | Coherent English (`<think>` truncated at `127` tok) |
| **Phollama CUDA** (`--cache-type-k f16 --cache-type-v f16 --no-mtp --no-spec-ngram`) | `Qwen4-35B-A3B-UD-Q2_K_XL` (`25.77 GiB`, 2 shards) | **`401.50 ms`** (`0/23` tok) | **`64.83 tok/s`** | `KV(f16/f16) 5.86 MiB` | Coherent English (`<think>` truncated at `127` tok) |
| **Strata `v0.2.37`** (engine `0.1.89`, `sm_89`) | `Qwen4-35B-A3B-Compact.strata` (`11 GiB` + `11 GiB PLE-Q4.gguf` + `358 MiB MTP`) | N/A | N/A | Exit code `1` (PCIe probe `12.3 GB/s`) | Blocked: canonical `Q2_0` pack requires `AVX512-VBMI`, absent on GCE Cascade Lake Xeon (`avx avx2 avx512_vnni avx512bw avx512cd avx512dq avx512f avx512vl`) |

Command:

```sh
./build/desktop-linux/Phollama run \
  ~/models/qwen4-phollama/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf \
  --chat --temp 0 --max-tokens 128 --ctx-size 4096 \
  -p "Explain how flash attention reduces GPU memory bandwidth usage in three clear paragraphs."
```

## 3. Methodology Context, Architecture & Formal Verification

### Hardware & Methodology Context on Inferrax's Self-Reported M5 Max Numbers

Inferrax's published `README.md` / `BENCHMARKS.md` numbers (`181.1` to `182.8 tok/s` ordinary greedy, `227.5` to `274.9 tok/s` with `DFlash2` on `Qwen4-35B-A3B-MLX-4bit`) were measured on an **Apple M5 Max (40-core GPU, 64 GiB unified memory, 614 GB/s bandwidth, macOS 27.3, Metal 4.1 hardware `NAX` tensor units)** with warm in-RAM weights and single-turn greedy `128`-token output. Those figures are **not** directly comparable to cold 3-turn conversational chat on **Apple M1 Pro 32GB (`~200 GB/s` unified memory, `~3.1x` lower bandwidth, no `NAX` hardware) + External USB SSD (`/Volumes/SP_SSD_1TB`)**.

In this branch (`perf/beat-inferrax` / `v0.18.0`), Phollama adds Metal 4.1 `NAX` cooperative tensor kernels (`kernel_mul_mm_tensor_mlx` `128x64` and `kernel_mul_mm_id_tensor_mlx` `64x32` under `#ifdef GGML_METAL_HAS_TENSOR`) for zero-copy `MLX_NVFP4` and `MLX_MXFP8`. **Verification limit**: **physical Apple M5 `NAX` runtime throughput of those kernels is unverified on physical Apple M5 hardware**; on local Apple M1 Pro 32GB, `test_all` verified compilation and clean runtime fallback to the Metal 3 `MLX` kernels.

### Architectural Upgrades

#### `perf/beat-inferrax` (on `dc2d7a7`, included in `v0.18.0`)

1. **Build 1 (Async Direct-I/O PLE Prefetch + Online Dinkelbach `DFlash2` Controller)**: Exposed `llama_model_has_ple_stream`, extended async PLE n-gram prefetch to `DFlash`/`DFlash2` and external drafts (`heavy_verify_io` cap `5`), and added an online Dinkelbach fractional-programming depth solver with right-censored Kaplan-Meier survival EMAs and filtration-adapted prefix-unbiased stopping (`[DinkelbachDFlash2]` unit test).
2. **Build 2 (Metal 3 4-Row `MXFP4`/`NVFP4` Decode, `NVFP4` `mul_mv_ext`, ARM NEON Repack)**: Enabled `GGML_TYPE_NVFP4` in `mul_mv_ext`, raised `N_R0_MXFP4` and `N_R0_NVFP4` from `2` to `4` with explicit row bounds guards, and vectorized `repack_mlx_affine4_to_q4_1` with ARM NEON (`vld1q_u8`/`vzip1q_u8`/`vzip2q_u8`/`vsliq_n_u8`) in both `llama-moe-cache.cpp` and `src/safetensors_gguf.cpp` (`[NeonMlxAffine4Repack]` byte-exactness unit test). Kept `kernel_mul_mv_mma_mlx` / `kernel_mul_mv_id_mma_mlx` in exact `simdgroup_float8x8` after real Metal GPU testing (`tests/test_all.cpp:3091`) showed FP16 activation truncation violated the `< 5e-3f` accuracy check.
3. **Build 3 (Metal 4.1 `NAX` Cooperative Tensor Kernels)**: Added `kernel_mul_mm_tensor_mlx` (`128x64`, `smem=4096`) and `kernel_mul_mm_id_tensor_mlx` (`64x32`, `NR1H=16`, `smem=8192`) using `mpp::tensor_ops::matmul2d` (`bfloat` when `GGML_METAL_HAS_BF16`, else `half`) wired behind `props_dev->has_tensor` in `ggml-metal-device.cpp`.

#### Five Architectural Improvements in Phollama `v0.17.0`

1. **UMA Budget-Aware MoE Auto-Streaming & Zero-Page-In Mapping**: Automatically selects `--cpu-moe`, dense-aware `--moe-cache-mib`, `--moe-cache-aware`, `--lazy-mode on`, and `--batch-size 256` whenever non-PLE weights exceed swap-free UMA headroom (`PHOLLAMA_UMA_CAP_MIB` bounds the budget directly). Disables `CPU_REPACK` for cached CPU MoE tensors and applies `POSIX_MADV_RANDOM` (`no_prefetch_ranges`) to eliminate full-file page-in swap storms.
2. **Split-GGUF Direct-I/O PLE Row Cache with Async Metal Overlap**: Streams `per_layer_token_embd.weight` tables (`>= 256 MiB`, such as the 24.8 GiB PLE shard of `Qwen4-35B-A3B-NVFP4`) through an `F_NOCACHE=1` Direct-I/O row cache with multi-stage async Metal overlap instead of forcing full mmap residency.
3. **Lossless BF16/F16 Upcast & Vocab-Less `DFlash2` Auto-Pairing**: Upcasts BF16/F16 norm and SSM bias tensors (`output_hc_norm.weight`, `ssm_dt.bias`) losslessly to F32, supports vocab-less `DFlash2` companion draft GGUFs (`LLAMA_VOCAB_TYPE_NONE`), and auto-pairs sibling `Qwen4-35B-A3B-DFlash2-BF16.gguf` drafts (`p_min=0.50`, streaming draft cap `4`).
4. **Direct-I/O GGUF Expert Streaming & Calibrated Cache-Aware Routing**: Enables `cache_aware_mode=4` with logit-space bias for pre-softmax routers (`SOFTMAX` without `ffn_exp_probs_b`) and properly detects/scales post-sigmoid routers (`nemotron-h`, `mimo2`, `inkling2`) via `expert_gating_func` (`post_act_scale = 0.20f`, `b1 = 0.016f`). Folds `ca_bias` before `ggml_sigmoid` to preserve Metal 12-op `kernel_topk_moe_f32` fusion, raises the decode/verify vs prefill boundary to `max_verify_batch = 16`, fixes `borrow_create` / `zero_slot` sizing, and enables SSD warm-L1 prefill coverage.
5. **Zero-Conversion `Nemotron-H` & MLX 4-Bit Affine SafeTensors Streaming**: Loads MLX 4-bit affine checkpoints (`.weight` + `.scales` + `.biases` -> bit-exact `Q4_1` nibble repacking) directly with zero disk conversion, skips redundant same-drive `.phmc` copies for lossless MLX affine-4, and enables cross-layer predictive prefetch overlap (`pred_worker`) behind Mamba-2/Attention compute when `.phmc` is inactive.

### Formal Verification Scope

**Exhaustive Python 3 verification (`formal_verify_spec_and_neon.py`, `z3` unavailable locally for Builds 1-3)**:
- **Property 1 (Dinkelbach global fixed-point optimality)**: `PASS` across `4,608` parameter cases (`max_resid=1.776e-15`).
- **Property 2 (Filtration-adapted prefix stopping unbiasedness)**: `PASS` across `784` simplex pairs (`max_err=0.000e+00`, `tree_err=1.110e-16`); naive post-sample cutoff falsified (`bias=0.0750`).
- **Property 3 (Right-censored KM EMA + NEON `mlx_affine4 -> q4_1` bit-exactness)**: `PASS` across `5,000` KM steps, `32` one-hot nibbles, and `10,000` random blocks.
- *Scope limits*: Exhaustive checks validate the discrete mathematical model and nibble permutation; real-hardware throughput, memory residency, and English output quality were verified separately via `Phollama serve --tui` + `Phollama chat` on Apple M1 Pro 32GB.

**Z3 SMT Solver (`v0.17.0`, all 7 invariants / 11 checks `unsat`, zero counterexamples)**:
1. No-dead-zone MoE streaming trigger across `[8 GiB, 192 GiB]` RAM and `[1 GiB, 256 GiB]` non-PLE weights.
2. Zero-swap dynamic UMA clamp (`safe_cap >= 256 MiB` and `safe_cap + reserve <= avail_ram`).
3. Slot-capacity ubatch safety (`1 <= eff_ubatch <= 512` and `eff_ubatch * k_top_k <= cap_slots`).
4. Bit-exact symbolic proof of MLX affine-4 (`U32[4]`) to GGML `block_q4_1.qs[16]` nibble repacking for all 32 elements.
5. Pre-softmax logit-space router bias ordering preservation and guaranteed `gguf_ultra_moe` activation under a 16 GiB budget whenever non-PLE weights exceed `12.8 GiB`.
6. Speculative verify batch isolation (`1 + draft_len <= 16`) and minimum SSD prefill per-token expert coverage (`>= 3`, `>= 4` cold/tail).
7. Post-sigmoid router bias strict ordering (`gap > 0.016`), bounded equivalent logit shift (`<= 0.18` for `p in [0.10, 0.50]`), and unscaled `1.0` bias preserved for `SOFTMAX` models without `ffn_exp_probs_b`.

*Scope note*: Z3 proofs cover the mathematical model of those invariants and bit-vector nibble mapping; runtime throughput, memory residency, and English output quality were verified separately on real Apple M1 Pro hardware with real model files via `Phollama serve --tui` + `Phollama chat`.

### Reproduction Commands

Clear the persistent prompt KV cache before each cold run so Turn 1 starts at `cached 0/...`:

```sh
find ~/.cache/phollama/kv -mindepth 1 -delete 2>/dev/null || true

PROMPT_1="Suppose a small coastal town wants to cut summer peak electricity demand by twenty percent without building new power plants. Give three practical community programs and explain why residents would actually participate."
PROMPT_2="Now write a concise Python function using heapq that schedules three flexible household loads into the cheapest hourly tariff slots, and briefly explain its time complexity."
PROMPT_3="Which of the three community programs from your first answer pairs best with that automated scheduler, and what single safeguard prevents synchronized rebound spikes when a cheap hour begins?"

# 1. Phollama zero-flag cold 3-turn gate (dc2d7a7 / v0.18.0, 16 GiB cap)
PHOLLAMA_UMA_CAP_MIB=16384 python3 scripts/demo/record.py \
  --bin ./build/Phollama --config "" --serve-args="--tui" --chat-args="--max-tokens 4096" \
  --model /Volumes/SP_SSD_1TB/models/Qwen4-35B-A3B-NVFP4-GGUF/NVFP4/Qwen4-35B-A3B-NVFP4-00001-of-00002.gguf \
  --ready-timeout 300 --turn-timeout 420 \
  --prompt "$PROMPT_1" --prompt "$PROMPT_2" --prompt "$PROMPT_3" \
  --out dist/demo/build2-qwen4-16g.json

# 2. Qwen4-35B-A3B-NVFP4 (43.9 GB) + DFlash2, 16 GiB UMA budget + 32K ctx (v0.17.0)
PHOLLAMA_UMA_CAP_MIB=16384 python3 scripts/demo/record.py \
  --bin ./build/Phollama --config "" \
  --model /Volumes/SP_SSD_1TB/models/Qwen4-35B-A3B-NVFP4-GGUF/NVFP4/Qwen4-35B-A3B-NVFP4-00001-of-00002.gguf \
  --serve-args="--tui --ctx-size 32768" --ready-timeout 240 --turn-timeout 360 \
  --prompt "$PROMPT_1" --prompt "$PROMPT_2" --prompt "$PROMPT_3" \
  --out dist/demo/qwen4-16g-32k.json

# 3. Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-MXFP4 (17.1 GB), 16 GiB UMA budget
PHOLLAMA_UMA_CAP_MIB=16384 python3 scripts/demo/record.py \
  --bin ./build/Phollama --config "" \
  --model /Volumes/SP_SSD_1TB/models/Nemotron-30B-4bit-GGUF/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-MXFP4.gguf \
  --serve-args="--tui" --ready-timeout 120 --turn-timeout 300 \
  --prompt "$PROMPT_1" --prompt "$PROMPT_2" --prompt "$PROMPT_3" \
  --out dist/demo/nemotron-gguf-16g.json

# 4. Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit (17.8 GB SafeTensors), 16 GiB UMA budget
PHOLLAMA_UMA_CAP_MIB=16384 python3 scripts/demo/record.py \
  --bin ./build/Phollama --config "" \
  --model /Volumes/SP_SSD_1TB/models/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit \
  --serve-args="--tui" --ready-timeout 120 --turn-timeout 300 \
  --prompt "$PROMPT_1" --prompt "$PROMPT_2" --prompt "$PROMPT_3" \
  --out dist/demo/nemotron-mlx-16g.json

# 5. Inferrax 0.1.0 (73e8659) local build and compatibility probe
git clone --depth 1 https://github.com/erfanzar/inferrax.git /tmp/inferrax-bench
PATH="$HOME/.cargo/bin:$PATH" cargo build --release --locked --manifest-path /tmp/inferrax-bench/Cargo.toml
/tmp/inferrax-bench/target/release/inferrax inspect /Volumes/SP_SSD_1TB/models/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit
/tmp/inferrax-bench/target/release/inferrax serve /Volumes/SP_SSD_1TB/models/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit --plain --port 18099
```

Omit `PHOLLAMA_UMA_CAP_MIB=16384` (and `--ctx-size 32768`) to reproduce the native 32 GiB runs.

## 4. Historical Diagnostics & Single-Server Baselines

The tables below cover different workloads, models and cache states. Keep these measurements separate from release results. The Web UI demo is a recording of two browser prompts.

### `v0.6.3` Cold 3-Turn Multilingual Live Chat (`qwen4:35b-a3b`)

Hardware: Apple M1 Pro 32 GiB, external USB SSD.
Command: `Phollama serve <qwen4:35b-a3b> --fast --moe-quant q2_k --tui` + `Phollama chat` (3 cold unseen Japanese + English turns):
- Turn decode speeds: **`45.43 / 53.24 / 48.87 tok/s`** (average **`49.18 tok/s`**)
- Speculative acceptance: **`66.6% / 90.9% / 83.1%`**
- Memory footprint: **`Process Mem 14.98 GiB`**, **`RSS 15.11 GiB`**, **`Swap +0`**

### `Phollama bench` (`qwen4:35b-a3b`, M1 Pro 32 GiB)

| Configuration | Cold | Warm (No-Spec) | Warm + MTP |
| :--- | :---: | :---: | :---: |
| `--fast --moe-quant q2_k` | `44.24 tok/s` | `35.82 tok/s` | **`50.87 tok/s`** (`73.1%` spec, `1.42x`) |
| Default dense `--moe-quant q2_k` | `37.02 tok/s` | `25.24 tok/s` | `30.43 tok/s` |

### Additional Verified Models

| Model / Engine | Configuration | Throughput |
| :--- | :--- | :---: |
| `Qwen2.5-Coder-1.5B-Q4_K_M` | CPU isolation | **`178.56 tok/s`** (`89.5%` N-gram spec, `2.64x` vs v0.5.0) |
| `Qwen2.5-Coder-0.5B` | Standard | **`227.04 tok/s`** (`83.5%` spec) |
| `qwen3.5:4b` | Standard | **`31.05 tok/s`** |
| `gemma4:12b` | Standard | **`11.29 tok/s`** |
| Native PHOTON `.phuf` (`Q8_0`) | `RecGen` / `HierGen` | **`65,482.93`** / **`55,689.49 tok/s`** |

## CPU and KV cache diagnostics

### KV Quantization, Radix Prefix Cache & Speculative Decoding (CPU Backend Isolation, Apple M1 Pro)

Measured on `Qwen2.5-Coder-1.5B-Instruct-Q4_K_M` (`1.04 GiB`) and companion draft `Qwen2.5-Coder-0.5B-Instruct-Q4_K_M` (`468.64 MiB`) on the **CPU backend (`Accelerate` AMX + ARM NEON)** to isolate P-core scheduling, quantized KV bandwidth, and speculative acceptance behavior (Metal GPU offload activates automatically in standard terminal sessions):

| Configuration & Workload | Cold Prefill | Radix Prefix Cached | Decode Speed | Active KV & Speculative Metrics |
| :--- | :--- | :--- | :--- | :--- |
| **KV `f16` + `f16`** (`256` prompt + `96` gen) | `817.51 ms` | `36.05 ms` (**22.7x faster**) | `65.14 tok/s` | `9.60 MiB` (`1.00x` baseline) |
| **KV `q8_0` + `q8_0`** (`256` prompt + `96` gen) | `861.02 ms` | `37.58 ms` (**22.9x faster**) | **`67.68 tok/s`** | `5.10 MiB` (**1.88x smaller**) |
| **KV `q8_0` + `q4_0`** (`256` prompt + `96` gen) | `882.94 ms` | `39.64 ms` (**22.3x faster**) | `59.47 tok/s` | `3.90 MiB` (**2.46x smaller**) |
| **N-gram Speculative (`bench`)** (`--spec-ngram`) | `440.76 ms` | `34.93 ms` (**12.6x faster**) | **`124.55 tok/s`** | `72` of `96` accepted (**75.0%**, **1.75x** vs `71.03 tok/s`) |
| **N-gram Speculative (`run` C++20 edit)** (`--spec-ngram`) | `468.88 ms` | Cold (`0` of `157` tok) | **`132.65 tok/s`** | `77` of `96` accepted (**80.2%**, **2.45x** vs `54.13 tok/s`) |
| **Companion Draft (`0.5B -> 1.5B`)** (`--draft-model`) | `517.99 ms` | `33.91 ms` (**15.3x faster**) | `68.27 tok/s` | `78` of `85` to `80` of `81` accepted (**91.8%–98.8%**) |

### Apple Silicon P-Core Thread Scaling (`256` prompt + `64` gen, `f16` KV)

| Thread Setting | Core Allocation on M1 Pro (8P + 2E) | Cold Prefill | Prefix Cached Prefill | Decode (Cold / Warm) |
| :--- | :--- | :--- | :--- | :--- |
| `--threads 10` | 8 P-cores + 2 E-cores (E-core barrier stall) | `1150.21 ms` | `348.99 ms` | `13.63` / `10.75 tok/s` |
| Untuned Naive Default | `n_threads=8`, `n_threads_batch=10` (spills onto E-cores) | `1187.44 ms` | `96.30 ms` | `41.97` / `52.98 tok/s` |
| `--threads 8` | All 8 P-cores (contends with OS scheduler) | `739.13 ms` | `38.31 ms` | `53.24` / `45.72 tok/s` |
| `--threads 4` | 4 P-cores | `1069.12 ms` | `36.16 ms` | `60.22` / `57.88 tok/s` |
| **Auto Default (`6`)** | **6 P-cores + 2 P-cores OS & IO headroom** | **`753.17 ms`** | **`24.14 ms` (31.2x)** | **`70.91` / `73.15 tok/s`** |

### Per-Slot KV-Cache Footprint Scaling (`Qwen2.5-Coder-1.5B`, GQA `2` KV heads)

| Context Window | Standard `F16` KV | `K=q8_0, V=q8_0` (1.88x) | `K=q8_0, V=q4_0` (2.46x) |
| :--- | :--- | :--- | :--- |
| `2,048` tokens | `56.00 MiB` | `29.75 MiB` | **`22.75 MiB`** |
| `8,192` tokens | `224.00 MiB` | `119.00 MiB` | **`91.00 MiB`** |
| `32,768` tokens | `896.00 MiB` | `476.00 MiB` | **`364.00 MiB`** |
| `131,072` tokens | `3.50 GiB` | `1.86 GiB` | **`1.42 GiB`** |

The companion-draft row used a 0.5B draft and a 1.5B target. Larger target models require their own measurements.

## 5. Tiered Virtual KV (NVMe-VKV) on Linux CUDA + Hardware NVMe

### Conclusion

Under continuous cold 4-token NVMe reads at 256K context on a 100% GPU-resident CUDA setup, decode throughput drops by roughly 60% compared to short context, while GPU KV memory stays constant and passkey recall remains 100%. Roughly one third of the added latency comes from hardware NVMe `O_DIRECT` + `io_uring` reads, and roughly two thirds comes from per-layer CUDA synchronization, CPU QSA scoring, repacking, and PCIe H2D upload on the 4-token refresh cadence.

### Data

| Condition | Prompt Tokens | Prefill | Decode (`tok/s`) | Delta vs 4.8K | ITL `p50 / p95 / p99` (ms) | GPU KV | NVMe KV / Cold Blocks | Decode Hits / Misses (`miss%`) | Decode `pread` (`ms/tok`) | Decode NVMe Read (`MiB`, `KiB/tok`) | Peak VRAM | Passkeys |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Run 1: 4.8K baseline (`jaccard=0.85`, cold) | `4,847` | `5.40 s` (`897.7 tok/s`) | **`48.26`** | `0.0%` | `22.63 / 24.25 / 42.99` | `100.94 MiB` | `44.68 MiB` (`11,050`) | `0 / 0` (`0.0%`) | `0.00` | `0.00` (`0.0`) | `15,270 MiB` | N/A |
| Run 2 Turn 1 (cold): 251.5K localized (`jaccard=0.85`) | `251,499` | `1,936.61 s` (`129.9 tok/s`) | **`20.44`** | `-57.6%` | `24.10 / 159.38 / 181.60` | `100.94 MiB` | `2,541.07 MiB` (`628,420`) | `86 / 854` (`90.8%`) | `9.44` | `875.09` (`2,339.7`) | `15,330 MiB` | N/A |
| Run 2 Turn 2: 252.0K 8-needle Set A (`jaccard=0.85`) | `251,983` (`488` new) | `7.80 s` (`62.6 tok/s`) | **`19.56`** | `-59.5%` | `23.92 / 159.24 / 173.46` | `100.94 MiB` | `2,545.60 MiB` (`629,540`) | `39 / 821` (`95.5%`) | `10.33` | `851.00` (`2,496.9`) | `15,330 MiB` | **`8/8`** |
| Run 2 Turn 3: 252.4K 8-needle Set B (`jaccard=0.85`) | `252,432` (`453` new) | `7.11 s` (`63.7 tok/s`) | **`19.65`** | `-59.3%` | `24.03 / 158.28 / 189.53` | `100.94 MiB` | `2,550.45 MiB` (`630,740`) | `24 / 906` (`97.4%`) | `10.18` | `911.28` (`2,475.2`) | `15,330 MiB` | **`8/8`** |
| Run 2 Turn 4: 252.9K 16-needle alternating (`jaccard=0.85`) | `252,934` (`506` new) | `7.81 s` (`64.8 tok/s`) | **`23.01`** | `-52.3%` | `23.88 / 128.01 / 140.70` | `100.94 MiB` | `2,557.20 MiB` (`632,410`) | `155 / 1,185` (`88.4%`) | `7.22` | `912.57` (`1,717.8`) | `15,330 MiB` | **`16/16`** |
| Run 3 Turn 1 (cold): 251.5K Set A (`jaccard=1.0`, forced churn) | `251,555` | `1,951.67 s` (`128.9 tok/s`) | **`19.25`** | `-60.1%` | `24.13 / 159.59 / 178.98` | `100.94 MiB` | `2,541.15 MiB` (`628,440`) | `0 / 820` (`100.0%`) | `10.74` | `844.78` (`2,574.6`) | `15,330 MiB` | **`8/8`** |
| Run 3 Turn 2: 252.0K 16-needle alternating (`jaccard=1.0`) | `252,016` (`465` new) | `7.47 s` (`62.3 tok/s`) | **`19.78`** | `-59.0%` | `23.93 / 154.89 / 175.91` | `100.94 MiB` | `2,547.82 MiB` (`630,090`) | `0 / 1,320` (`100.0%`) | `10.34` | `1,273.53` (`2,446.7`) | `15,330 MiB` | **`16/16`** |

- **100% miss latency breakdown (`jaccard=1.0`, `20.72` -> `50.55` to `51.95 ms/tok`, `+29.83` to `+31.23 ms/tok`)**:
  - Non-refresh steps: `ITL p50 = 23.93` to `24.13 ms`.
  - Every-4th-token refresh steps: `ITL p95 = 154.89` to `159.59 ms`, `p99 = 175.91` to `178.98 ms`.
  - Hardware NVMe `O_DIRECT` + `io_uring` `pread`: `10.34` to `10.74 ms/tok` (`2.39` to `2.51 MiB/tok`, `411` to `445` read IOs/tok).
  - Remaining refresh overhead (10-layer CUDA graph split/sync, 8-thread AVX2+FMA QSA CPU scoring across `~62.8K` cold blocks/layer, `Q4->Q8` repack, PCIe H2D): `19.49` to `20.48 ms/tok`.
- **Memory & cleanup**: GPU KV remained constant at `100.94 MiB`, peak VRAM stayed at `15,330 MiB` (`+60 MiB` vs `4.8K`), `Swap = 0` (`pswpout +0`), and `/mnt/nvme/vkv` contained zero `.kvblk`/`.kvidx` files after `SIGTERM`.
- **Hardware NVMe baseline (`fio`, 4 KiB random read, `O_DIRECT` + `io_uring`, 2 GiB file on `/mnt/nvme`)**:
  - `QD=1`: `8,059 IOPS`, `31.5 MiB/s`, avg `117.1 us`, p99 `175.1 us`.
  - `QD=16`: `99,406 IOPS`, `388.3 MiB/s`, avg `157.7 us`, p99 `346.1 us`.

### Environment

- **VM & GPU**: GCP `g2-standard-16` (`16` vCPU / `8` physical cores Intel Xeon @ 2.20 GHz with AVX2+FMA, `62 GiB` RAM), NVIDIA L4 (`23,034 MiB` VRAM, driver `580.196.07`, bundled CUDA 12 runtime).
- **Storage**: 375 GB Local NVMe SSD (`ext4` on `/mnt/nvme`), `O_DIRECT` verified on `.kvblk` via `/proc/<pid>/fdinfo` (`flags=0140002`) + static `liburing.a`.
- **Software & Model**: `Phollama v0.19.3` (`b53a4fd`), `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q2_K_XL`, `25.78 GiB`: `15.05 GiB` non-PLE 100% GPU-resident + `10.73 GiB` PLE shard, `gpu_layers=all`, `moe_offload_active=false`).
- **Workload**: Non-repetitive 64-section technical ledger (`251,450` corpus tokens, 16 planted passkeys across depth 5% to 97%), `temperature=0`, `chat_template_kwargs.enable_thinking=false`, single-`user` prompt with in-place multi-turn continuation (avoiding a `v0.19.3` `system`-boundary mid-prefill checkpoint bug at `src/llama_engine.cpp:12150` that saved `has_vkv_state=false`).
- **Launch command**:

```sh
./Phollama serve Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf \
  --host 127.0.0.1 --port 11435 \
  --ctx-size 262144 --batch-size 512 --parallel 1 \
  --no-mtp --no-spec-ngram \
  --no-local-tools --no-web-tools --no-mcp \
  --kv-virtual on --kv-virtual-quant hq4_0 --kv-virtual-jaccard 0.85 \
  --kv-virtual-dir /mnt/nvme/vkv
```

### Direct-I/O Storage Random-Read Diagnostics (Internal NVMe vs. External USB SSD)

On macOS Direct-I/O (`F_NOCACHE=1`, `F_RDAHEAD=0`), Apple M1 Pro 32GB internal NVMe (`/tmp`, `/dev/disk3s5`) is **`2.71x`** faster at `4K QD=1` (`62.53` vs `23.07 MB/s`), **`4.70x`** faster at `4K QD=16` (`669.49` vs `142.49 MB/s`), and **`5.58x`** faster at `64K QD=16` (`3,657.88` vs `655.78 MB/s`) than the external USB SSD (`/Volumes/SP_SSD_1TB`, `/dev/disk9s1`). Coalescing `4K` reads into `64K` at `QD=16` increases throughput **`5.46x`** on internal NVMe and **`4.60x`** on the external USB SSD (`5.02x` on a cold 28.3 GiB model file).

| Workload | Internal NVMe (1 GiB) | External USB SSD (1 GiB) | External USB SSD (28.3 GiB cold) | Ratio (NVMe vs. USB 1 GiB) |
| :--- | :---: | :---: | :---: | :---: |
| **4K randread QD=1** | **`62.53 MB/s`** (`59.63 MiB/s`, `15,266 IOPS`, avg `65.32 us`, p50 `64.92 us`, p99 `77.21 us`) | `23.07 MB/s` (`22.00 MiB/s`, `5,633 IOPS`, avg `177.48 us`, p50 `176.42 us`, p99 `200.33 us`) | `18.00 MB/s` (`17.17 MiB/s`, `4,394 IOPS`, avg `227.52 us`, p50 `214.50 us`, p99 `310.88 us`) | **`2.71x`** |
| **4K randread QD=16** | **`669.49 MB/s`** (`638.47 MiB/s`, `163,450 IOPS`, avg `97.59 us`, p50 `94.12 us`, p99 `165.12 us`) | `142.49 MB/s` (`135.89 MiB/s`, `34,787 IOPS`, avg `459.79 us`, p50 `438.42 us`, p99 `1,007.96 us`) | `119.58 MB/s` (`114.04 MiB/s`, `29,193 IOPS`, avg `547.84 us`, p50 `529.21 us`, p99 `953.00 us`) | **`4.70x`** |
| **64K randread QD=16** | **`3,657.88 MB/s`** (`3,488.43 MiB/s`, `55,815 IOPS`, avg `286.47 us`, p50 `226.58 us`, p99 `821.00 us`) | `655.78 MB/s` (`625.40 MiB/s`, `10,006 IOPS`, avg `1,598.56 us`, p50 `1,352.83 us`, p99 `11,668.00 us`) | `600.32 MB/s` (`572.51 MiB/s`, `9,160 IOPS`, avg `1,746.22 us`, p50 `1,710.46 us`, p99 `2,576.00 us`) | **`5.58x`** |

Methodology (isolated storage microbenchmark, separate from the cold 3-turn chat release gate): 4 KiB-aligned `posix_memalign` `pread` loops (`F_NOCACHE=1`, `F_RDAHEAD=0`, 5.0 s per case, XOR payload checksum) over a freshly written 1 GiB non-zero incompressible PRNG file (`F_NOCACHE=1` + `F_FULLFSYNC`, deleted on exit) on both drives, plus a read-only cold cross-check on an existing 28.3 GiB model file (`/Volumes/SP_SSD_1TB/models/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf`).

## 6. Tiered Virtual KV (NVMe-VKV) Full 1M-Token 2-Turn Benchmark (Apple M1 Pro 32GB)

### Conclusion

On **Apple M1 Pro 32GB Unified Memory + External USB SSD (`/Volumes/SP_SSD_1TB`) + Local NVMe cache**, Phollama (`e4dd5b4`, upcoming `v0.19.4`) runs a full **`1,009,210`-token** `Qwen4-35B-A3B` 2-turn conversation with constant **`100.94 MiB`** GPU KV VRAM, **`9.96 GiB`** active NVMe storage, **`14.16 GiB`** peak RSS, and **`Swap +0`** (`vm_swapouts_delta = 0`). Turn 1 achieves **`3/3` verbatim passkey recall** (at 10%, 50%, and 90% depth) and **`18.44 tok/s`** decode after a **`6,221.40 s`** (`1h 43m 41s`, `162.2 tok/s`) cold prefill. Turn 2 restores all `1,009,210` cached tokens via CoW VKV `HybridRadix` with **`0.94 s` engine prefill (`1.81 s` client TTFT)**, **`18.07 tok/s`** decode, and only **`+0.24 MiB`** additional NVMe storage.

This long-context NVMe-VKV benchmark is separate from the cold 3-turn chat release gate protocol.

### Data

| Turn | Prompt Tokens | Cached Tokens | Engine Prefill / Client TTFT | Decode (`tok/s`, Engine / Client) | Output (`gen` / `think`) | GPU KV | NVMe KV / Cold Blocks | Recall / Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Turn 1 (cold 1M)** | `1,009,210` | `0` | **`6,221.40 s`** (`162.2 tok/s`) / `6,222.13 s` | **`18.44`** / `18.91` | `243` / `190` (`finish=stop`) | **`100.94 MiB`** | `10,199.32 MiB` (`9.96 GiB`, `2,522,350`) | **`3/3`** verbatim (`ALPHA` 10%, `BETA` 50%, `GAMMA` 90% + all 3 facility names) |
| **Turn 2 (CoW VKV restore)** | `1,009,290` (`80` new) | **`1,009,210`** | **`0.94 s`** (`85.0 tok/s`) / **`1.81 s`** | **`18.07`** / `18.57` | `190` / `157` (`finish=stop`) | **`100.94 MiB`** | `10,199.56 MiB` (`9.96 GiB`, `2,522,410`, **`+0.24 MiB`**) | Verbatim `BETA` confirmation + all 3 facility names |

- **Memory, swap & cleanup**:
  - Peak RSS: **`14.16 GiB`** (`14,499.7 MiB`); final RSS: `13.75 GiB` (`14,082.9 MiB`); `phys_footprint`: `15.80 GiB` (`16,960,861,552` bytes).
  - System swap: `0.00M -> 0.00M` (`Swap +0.0 MiB`, `vm_swapouts_delta = 0`).
  - Live NVMe files prior to shutdown: `10,333,528,064` B `.kvblk` + `363,292,048` B `.kvidx`. After `SIGTERM`, `~/.cache/phollama/vkv` contained zero leftover files.
- **Turn 2 CoW VKV telemetry**: `vkv_refresh_hits = 35`, `vkv_refresh_misses = 20,605`, cumulative `vkv_pread_ms = 131,948.093 ms` (Turn 1: `26 / 20,124`, `130,033.386 ms`).

### Environment

- **Hardware & Storage**: `Apple M1 Pro 32GB Unified Memory + External USB SSD (/Volumes/SP_SSD_1TB) + Local NVMe cache` (`~/.cache/phollama/vkv`).
- **Software & Commit**: Phollama `e4dd5b4` (upcoming `v0.19.4`, built from `b53a4fd` with SIMD/parallel multi-token QSA scoring and `>32K` CoW VKV `HybridRadix` restore fix).
- **Model**: `Qwen4-35B-A3B` (`qwen4:35b-a3b` Ollama SafeTensors manifest, `--fast --moe-quant q2_k`, dense `q4_0` from `.phdc` cache, auto-paired `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` stepping aside past `32K`).
- **Workload**: Non-repetitive `10,834`-section engineering log archive (`3,116,390` bytes, `1,009,210` tokens) with three planted passkey override codes at 10% (`AMBER-FALCON-7492`), 50% (`COBALT-HERON-3815`), and 90% (`SILVER-CEDAR-9264`) depth, `temperature=0.0`, Turn 1 `reasoning_budget_tokens=512` / `max_tokens=1024`, Turn 2 `reasoning_budget_tokens=256` / `max_tokens=512`.
- **Unit tests**: `./build/test_nvme_vkv` (`ALL PASS`, including multi-chunk tie-break parity and `512-tok x 131072-blk` QSA scale probe at `66.90 ms/call`) and `./build/test_all` (`ALL PHOLLAMA TESTS PASSED!`).
- **40K 2-turn smoke pre-check** (same flags): Turn 1 `39,949 tok` (`192.75 s` TTFT, `23.1 tok/s` decode, `3/3` recall, `400.23 MiB` NVMe); Turn 2 `40,038 tok` (`39,949` cached, `1.14 s` TTFT, `23.5 tok/s` decode, `400.56 MiB` NVMe, `Swap +0.0 MiB`).

### Launch Command

```sh
./build/Phollama serve /Volumes/SP_SSD_1TB/models/manifests/registry.ollama.ai/library/qwen4/35b-a3b \
  --fast --moe-quant q2_k \
  --ctx-size 1048576 \
  --kv-virtual on --kv-virtual-quant hq4_0 --kv-virtual-hot-tokens 512 --kv-virtual-max-mib 16384 \
  --parallel 1 --no-local-tools --no-web-tools --no-mcp --port 11499
```

## 7. Tiered Virtual KV (NVMe-VKV) Async Decode Prefetch A/B (M1 Pro, Desktop, and GCP L4)

### Conclusion

Overlapping the 4-token NVMe-VKV decode refresh (`score_qsa_index` + `VkvWorkingSetTracker::preview_refresh_with_config` + batched Direct-I/O read + `Q4->Q8` repack) behind fused GPU decode steps with batched H2D upload (`ggml_backend_tensor_set_n`) hides virtually the entire refresh stall while preserving strict `O(1)` GPU KV VRAM (`100.94 MiB`), `Swap +0`, and 100% passkey recall (`8/8` and `16/16`):

- **GCP NVIDIA L4 24 GiB + 375 GB Local NVMe (`ext4`, `O_DIRECT` + `io_uring`, 252.3K to 253.1K tokens)**:
  - `jaccard=1.0` (100% miss): Turn 1 decode improved from `27.38` to **`48.53 tok/s` (`+77.2%`)**, ITL p95 dropped `116.80` to **`28.53 ms` (`-75.6%`)**; Turn 2 (`16/16` alternating) improved from `23.53` to **`46.50 tok/s` (`+97.6%`)**, ITL p95 dropped `129.57` to **`26.78 ms` (`-79.3%`)**. All `avg_bg_ms = 54.87 ms` overlapped cleanly (`avg_wait_ms = 0.55 ms`, zero ITLs `> 80 ms`).
  - `jaccard=0.85` (4-turn): Turn 1 improved `19.58` to **`39.09 tok/s` (`+99.6%`)**, Turn 2 `28.40` to **`51.14 tok/s` (`+80.1%`)**, Turn 3 `28.34` to **`47.46 tok/s` (`+67.5%`)**, Turn 4 (`16/16` alternating) `25.15` to **`47.31 tok/s` (`+88.1%`)**. ITL p95 dropped `67.2%` to `75.9%` across all 4 turns (`avg_bg_ms = 58.49 ms`, `avg_wait_ms = 4.68 ms`).
- **Apple M1 Pro 32GB (CLI 41.4K 2-turn CoW + `PhollamaDesktop.app` 16.1K `--desktop`)**:
  - CLI 41.4K `jaccard=1.0`: Turn 1 improved `20.44` to **`29.27 tok/s` (`+43.2%`)**, ITL p95 `106.66` to **`42.10 ms` (`-60.5%`)**; Turn 2 (CoW restore) `24.00` to **`28.52 tok/s` (`+18.8%`)**, ITL p95 `73.36` to **`42.27 ms` (`-42.4%`)**, `avg_wait_ms = 0.00 ms`.
  - CLI 41.4K `jaccard=0.85`: Turn 1 improved `21.21` to **`29.32 tok/s` (`+38.2%`)**, ITL p95 `100.68` to **`36.77 ms` (`-63.5%`)**; Turn 2 (CoW restore) `25.03` to **`28.29 tok/s` (`+13.0%`)**, ITL p95 `68.87` to **`44.23 ms` (`-35.8%`)**, `avg_wait_ms = 0.07 ms`.
  - Desktop bundle (`PhollamaDesktop.app/Contents/MacOS/Phollama serve --desktop`, 16.1K, `jaccard=1.0`): improved `28.54` to **`31.73 tok/s` (`+11.2%`)**, ITL p95 `65.49` to **`43.94 ms` (`-32.9%`)**, `6/6` passkeys, `avg_wait_ms = 0.00 ms`.

These NVMe-VKV A/B measurements are separate from the cold 3-turn chat release gate protocol.

### Data

#### Stage 2: GCP Linux CUDA (`g2-standard-16`, NVIDIA L4 24 GiB + 375 GB Local NVMe `ext4`)

| Run / Turn | Mode (`PHOLLAMA_VKV_ASYNC_PREFETCH`) | Prompt Tokens (Cached) | Prefill / TTFT | Decode (`tok/s`) | Delta vs `=0` | ITL `p50 / p95 / p99` (ms) | `>80` / `>120` ms | GPU KV | NVMe KV / Cold Blocks | Hits / Misses (`miss%`) | `pread` (ms) | Peak VRAM | Passkeys |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Smoke 4.8K (`j=0.85`) | `=1` | `4,784` (`0`) | `5.73 s` | **`57.04`** | N/A | `22.54 / 24.00 / 24.05` | `0 / 0` | `100.94 MiB` | `43.79 MiB` (`10,830`) | `0 / 0` (`0.0%`) | `0.0` | `15,260 MiB` | `4/4` |
| Smoke 16K (`j=1.0`) | `=0` | `16,009` (`0`) | `17.87 s` | `41.78` | baseline | `19.77 / 60.71 / 66.90` | `0 / 0` | `100.94 MiB` | `157.90 MiB` (`39,050`) | `6 / 464` (`98.7%`) | `556.6` | `15,318 MiB` | `8/8` |
| Smoke 16K (`j=1.0`) | `=1` | `16,009` (`0`) | `17.72 s` | **`53.48`** | **`+28.0%`** | `20.60 / 27.50 / 28.03` | `0 / 0` | `100.94 MiB` | `157.90 MiB` (`39,050`) | `3 / 467` (`99.4%`) | `488.7` | `15,298 MiB` | `8/8` |
| Run J1.0 Turn 1 (Set A) | `=0` | `252,358` (`0`) | `483.66 s` | `27.38` | baseline | `21.78 / 116.80 / 127.57` | `26 / 5` | `100.94 MiB` | `2,547.13 MiB` (`629,920`) | `0 / 5,080` (`100.0%`) | `24,572.4` | `15,318 MiB` | `8/8` |
| Run J1.0 Turn 1 (Set A) | `=1` | `252,358` (`0`) | `478.23 s` | **`48.53`** | **`+77.2%`** | `21.74 / 28.53 / 29.01` | `0 / 0` | `100.94 MiB` | `2,547.13 MiB` (`629,920`) | `0 / 5,080` (`100.0%`) | `24,556.7` | `15,298 MiB` | `8/8` |
| Run J1.0 Turn 2 (16 alt) | `=0` | `252,620` (`252,354`) | `2.57 s` | `23.53` | baseline | `24.25 / 129.57 / 150.61` | `58 / 21` | `100.94 MiB` | `2,551.09 MiB` (`630,900`) | `0 / 660` (`100.0%`) | `2,252.6` | `15,318 MiB` | `16/16` |
| Run J1.0 Turn 2 (16 alt) | `=1` | `252,620` (`252,354`) | `2.27 s` | **`46.50`** | **`+97.6%`** | `23.42 / 26.78 / 28.11` | `0 / 0` | `100.94 MiB` | `2,551.09 MiB` (`630,900`) | `0 / 660` (`100.0%`) | `2,077.0` | `15,298 MiB` | `16/16` |
| Run J0.85 Turn 1 (cold) | `=0` | `252,298` (`0`) | `475.00 s` | `19.58` | baseline | `24.22 / 179.92 / 213.93` | `52 / 40` | `100.94 MiB` | `2,547.50 MiB` (`630,010`) | `60 / 5,250` (`98.9%`) | `26,131.3` | `15,318 MiB` | N/A |
| Run J0.85 Turn 1 (cold) | `=1` | `252,298` (`0`) | `476.99 s` | **`39.09`** | **`+99.6%`** | `24.63 / 59.02 / 86.68` | `3 / 0` | `100.94 MiB` | `2,547.50 MiB` (`630,010`) | `58 / 5,252` (`98.9%`) | `26,098.3` | `15,298 MiB` | N/A |
| Run J0.85 Turn 2 (Set A) | `=0` | `252,605` (`252,294`) | `2.74 s` | `28.40` | baseline | `19.94 / 112.21 / 140.14` | `26 / 5` | `100.94 MiB` | `2,549.64 MiB` (`630,540`) | `56 / 284` (`83.5%`) | `1,009.9` | `15,318 MiB` | `8/8` |
| Run J0.85 Turn 2 (Set A) | `=1` | `252,605` (`252,294`) | `2.48 s` | **`51.14`** | **`+80.1%`** | `21.03 / 29.94 / 37.08` | `0 / 0` | `100.94 MiB` | `2,549.64 MiB` (`630,540`) | `61 / 279` (`82.1%`) | `985.9` | `15,298 MiB` | `8/8` |
| Run J0.85 Turn 3 (Set B) | `=0` | `252,817` (`252,601`) | `2.63 s` | `28.34` | baseline | `18.48 / 120.24 / 142.51` | `26 / 6` | `100.94 MiB` | `2,551.82 MiB` (`631,080`) | `61 / 279` (`82.1%`) | `1,047.5` | `15,320 MiB` | `8/8` |
| Run J0.85 Turn 3 (Set B) | `=1` | `252,817` (`252,601`) | `2.23 s` | **`47.46`** | **`+67.5%`** | `18.65 / 30.33 / 40.57` | `0 / 0` | `100.94 MiB` | `2,551.82 MiB` (`631,080`) | `69 / 271` (`79.7%`) | `966.7` | `15,300 MiB` | `8/8` |
| Run J0.85 Turn 4 (16 alt) | `=0` | `253,082` (`252,813`) | `2.44 s` | `25.15` | baseline | `19.36 / 119.61 / 139.45` | `54 / 11` | `100.94 MiB` | `2,555.74 MiB` (`632,050`) | `86 / 574` (`87.0%`) | `1,817.8` | `15,320 MiB` | `16/16` |
| Run J0.85 Turn 4 (16 alt) | `=1` | `253,082` (`252,813`) | `2.16 s` | **`47.31`** | **`+88.1%`** | `18.67 / 28.78 / 34.67` | `0 / 0` | `100.94 MiB` | `2,555.74 MiB` (`632,050`) | `88 / 572` (`86.7%`) | `1,732.4` | `15,300 MiB` | `16/16` |

- **L4 `[vkv-async-prof]`**:
  - Smoke 16K: `submitted=32 staged=32 committed=31 cancelled=0 stale_discarded=0 failed=0 avg_bg_ms=17.52 avg_wait_ms=0.00`.
  - Run J1.0 (`252K`): `submitted=96 staged=96 committed=94 cancelled=0 stale_discarded=1 failed=0 avg_bg_ms=54.87 avg_wait_ms=0.55`.
  - Run J0.85 (`252K`): `submitted=183 staged=183 committed=179 cancelled=0 stale_discarded=3 failed=0 avg_bg_ms=58.49 avg_wait_ms=4.68`.
- **Memory, Direct-I/O & cleanup**: `O_DIRECT` verified via `/proc/<pid>/fdinfo` (`flags=0140002`, `o_direct=True`), `liburing.so.2` (`2.1-2build1`), `Swap +0.0 MiB` across all runs, peak RSS `2,319.5 MiB`, zero leftover `vkv_*` files in `/mnt/nvme/vkv` after `SIGTERM`.

#### Stage 1: Apple M1 Pro 32GB (CLI 41.4K 2-Turn CoW + `PhollamaDesktop.app` 16.1K)

| Run / Turn | Surface | Mode (`=0` / `=1`) | Prompt Tokens (Cached) | Decode (`tok/s`) | Delta vs `=0` | ITL `p50 / p95 / p99` (ms) | GPU KV | Swap Delta | Passkeys | `[vkv-async-prof]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Run J1.0 Turn 1 (cold) | CLI | `=0` | `41,387` (`0`) | `20.44` | baseline | `36.01 / 106.66 / 142.94` | `100.94 MiB` | `0.0 MiB` | `8/8` | N/A |
| Run J1.0 Turn 1 (cold) | CLI | `=1` | `41,387` (`0`) | **`29.27`** | **`+43.2%`** | `35.47 / 42.10 / 71.44` | `100.94 MiB` | `-8.0 MiB` | `8/8` | `144/144/142, bg=39.57 ms, wait=0.00 ms` |
| Run J1.0 Turn 2 (CoW) | CLI | `=0` | `41,834` (`41,383`) | `24.00` | baseline | `35.80 / 73.36 / 102.69` | `100.94 MiB` | `0.0 MiB` | `8/8` | N/A |
| Run J1.0 Turn 2 (CoW) | CLI | `=1` | `41,781` (`41,383`) | **`28.52`** | **`+18.8%`** | `34.95 / 42.27 / 99.03` | `100.94 MiB` | `-8.0 MiB` | `8/8` | (shared process total above) |
| Run J0.85 Turn 1 (cold) | CLI | `=0` | `41,387` (`0`) | `21.21` | baseline | `35.99 / 100.68 / 133.76` | `100.94 MiB` | `0.0 MiB` | `8/8` | N/A |
| Run J0.85 Turn 1 (cold) | CLI | `=1` | `41,387` (`0`) | **`29.32`** | **`+38.2%`** | `35.47 / 36.77 / 70.01` | `100.94 MiB` | `0.0 MiB` | `8/8` | `149/149/147, bg=35.18 ms, wait=0.07 ms` |
| Run J0.85 Turn 2 (CoW) | CLI | `=0` | `41,803` (`41,383`) | `25.03` | baseline | `35.87 / 68.87 / 83.59` | `100.94 MiB` | `0.0 MiB` | `8/8` | N/A |
| Run J0.85 Turn 2 (CoW) | CLI | `=1` | `41,759` (`41,383`) | **`28.29`** | **`+13.0%`** | `35.42 / 44.23 / 105.29` | `100.94 MiB` | `0.0 MiB` | `8/8` | (shared process total above) |
| Desktop 16K (`j=1.0`) | `PhollamaDesktop.app` | `=0` | `16,074` (`0`) | `28.54` | baseline | `35.70 / 65.49 / 76.76` | `100.94 MiB` | `0.0 MiB` | `6/6` | N/A |
| Desktop 16K (`j=1.0`) | `PhollamaDesktop.app` | `=1` | `16,074` (`0`) | **`31.73`** | **`+11.2%`** | `36.15 / 43.94 / 69.79` | `100.94 MiB` | `0.0 MiB` | `6/6` | `24/24/23, bg=18.20 ms, wait=0.00 ms` |

- `PhollamaDesktop.app` `--smoke-test` passed (`health=200 setup=200 engine_cfg=200 ui=200`), and Desktop HTTP checks confirmed `desktop_mode: true`, `is_desktop: true`, `POST /v1/engine/config` (`persist: false`) returning `200`, and `kvVirtualSelect`/`vkvHudRow` present in UI. Zero leftover `vkv_*` files across all runs.

### Environment

- **Stage 2 (GCP Linux CUDA)**: `g2-standard-16` (`us-west1-a`, `16` vCPU / `8` physical cores Intel Xeon @ 2.20 GHz with AVX2+FMA+AVX-512, `62 GiB` RAM, Ubuntu 22.04 kernel `6.8.0-1077-gcp`), NVIDIA L4 (`23,034 MiB` VRAM, driver `580.196.07`, CUDA `12.9.41`, `sm_89`), 375 GB Local NVMe SSD (`ext4` on `/mnt/nvme`), `liburing 2.1-2build1`, `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q2_K_XL`, `gpu_layers=all`), `--ctx-size 262144 --batch-size 512 --parallel 1 --no-mtp --no-spec-ngram --no-local-tools --no-web-tools --no-mcp --kv-virtual on --kv-virtual-quant hq4_0 --kv-virtual-dir /mnt/nvme/vkv`. Build `Phollama v0.19.4` (worktree branch `perf/vkv-async-prefetch`).
- **Stage 1 (macOS Metal)**: `Apple M1 Pro 32GB Unified Memory + External USB SSD (/Volumes/SP_SSD_1TB) + Local NVMe cache` (`~/.cache/phollama/vkv`), `Qwen4-35B-A3B` (`qwen4:35b-a3b` manifest, `--fast --moe-quant q2_k`, `--ctx-size 262144 --batch-size 512 --parallel 1 --no-mtp --no-spec-ngram --no-local-tools --no-web-tools --no-mcp --kv-virtual on --kv-virtual-quant hq4_0`).
- **Unit & formal tests**: `./build/test_nvme_vkv` (`ALL PASS` on both macOS and Linux, including `VkvAsyncPrefetchModelCheck` 820 BFS states, `VkvAsyncPrefetchParity`, `VkvAsyncPrefetchLifecycleRaces`, and `VkvAsyncPrefetchConcurrentAppend`) and `./build/test_all` (`ALL PHOLLAMA TESTS PASSED!`).

## 8. Multi-Sequence NVMe-VKV Async Decode Prefetch (`batch=1/2/4`, Desktop App, `g2-standard-32`, and `g2-standard-16` Zero-Regression Gate)

### Conclusion

Extending NVMe-VKV asynchronous decode prefetch to multi-sequence execution (`--parallel 2/4/.../8`) with single-owner `VkvSessionManager` + RAII `VkvSnapshotHandle`, header-only two-pass `VkvDecodeScheduler`, disjoint per-sequence Region A slabs, bounded compute/IO `VkvWorkerPool` (preserving the macOS `batch=1` GCD `QOS_CLASS_USER_INITIATED` fast path), persistent thread-local sliding-window Linux `io_uring` (`QD=64`), batched `score_qsa_index_multi_layer`, multi-slot `HybridRadix` scaling, and `Q->ne[3]`-aligned CUDA FlashAttention Stream-K blocks (`38e5b93`) delivers strong multi-sequence speedups on both Apple Silicon Desktop and GCP NVIDIA L4, achieves bit-for-bit `0 ULP` Horton-Strahler tree-verify invariance on NVIDIA L4 (`[Qwen4ExpVerifyTreeParity] min_cos=1, max_logit_diff=0`), and beats `v0.19.5` on `7/7` turns in a direct same-VM head-to-head comparison on `g2-standard-16`:

- **Apple M1 Pro 32GB `PhollamaDesktop.app` (`serve --desktop`, `finish=stop`, `Swap +0.0 MiB`)**:
  - `batch=1` (`40.8K / 41.0K`, 2-turn CoW): Turn 1 `21.36` to **`26.19 tok/s` (`+22.6%`)**, p95 `74.12` to **`63.36 ms`** (`>80 ms`: `3 -> 0`), `8/8`; Turn 2 `21.82` to **`27.70 tok/s` (`+26.9%`)**, p95 `81.47` to **`37.00 ms`** (`>80 ms`: `11 -> 0`), `16/16`, `avg_wait_ms = 0.00 ms`.
  - `batch=2` (`24.1K x 2`, `2/2` CoW hits): Turn 1 `32.55` to **`41.47 tok/s` (`+27.4%`)**, p95 `76.62` to **`71.02 ms`**; Turn 2 `30.47` to **`43.03 tok/s` (`+41.2%`)**, p95 `83.92` to **`72.22 ms`**, `leaked = 0`, `avg_wait_ms = 0.00 ms`, `workers = 2`.
  - `batch=4` (`16.0K x 4`, `4/4` CoW hits): Turn 1 `38.40` to **`44.27 tok/s` (`+15.3%`)**, p95 `129.94` to **`99.04 ms`** (`>80 ms`: `73..74 -> 7..8`), `32/32`; Turn 2 `36.86` to **`43.25 tok/s` (`+17.3%`)**, p95 `136.00` to **`101.73 ms`** (`>80 ms`: `166..167 -> 25..27`), `64/64`, `leaked = 0`, `avg_wait_ms = 0.00 ms`, `workers = 2`.
- **Apple M1 Pro 32GB Symmetric `41K` ABBA vs `main` (`80773de`, internal NVMe)**:
  - `branch` avg `26.12` (`set_a`) / `27.88 tok/s` (`alt_16`) vs `main` avg `26.31` / `27.60 tok/s`, `avg_wait_ms = 0.00 ms` on both.
- **GCP `g2-standard-32` (`asia-southeast1-b`, commit `38e5b93`, `1x NVIDIA L4 24 GiB`, `32` vCPU / `16` physical cores, `1x 375 GiB` Local NVMe `ext4`, `O_DIRECT` + `io_uring QD=64`)**:
  - `fio` `4K randread`: `QD=16` `102k IOPS / 398 MiB/s` -> **`QD=64` `180k IOPS / 702 MiB/s` (`+76%`)**.
  - `batch=2` (`248.3K x 2`, `j=1.0`, `2/2` CoW hits): Turn 1 `27.27` to **`53.25 tok/s` (`1.95x`, client `61.81`)**, p95 `130.81` to **`35.98 ms` (`-72.5%`)**, `16/16`; Turn 2 `28.02` to **`57.05 tok/s` (`2.04x`, client `62.18`)**, p95 `124.43` to **`36.66 ms` (`-70.5%`)**, `32/32`, `leaked = 0`, `avg_wait_ms = 0.00 ms`, `VRAM = 15,480 MiB`, `Swap +0.0 MiB`.
  - `batch=2` (`248.3K x 2`, `j=0.85`, `2/2` CoW hits): Turn 1 **`55.56 tok/s`** (client `61.11`, p95 **`36.41 ms`**), `16/16`; Turn 2 **`64.65 tok/s`** (client `69.39`, p95 **`34.59 ms`**), `32/32`, `leaked = 0`, `avg_wait_ms = 0.00 ms`.
  - `batch=4` (`248.3K x 4 = 993K` independent context, `j=1.0`, `4/4` CoW hits): Turn 1 `30.80` to **`72.78 tok/s` (`2.36x`, client `89.88`)**, p95 `141.50` to **`49.91 ms` (`-64.7%`)**, `32/32`; Turn 2 `31.12` to **`70.20 tok/s` (`2.26x`, client `91.16`)**, `[profile]` `126.18` to **`42.63 ms/st` (`-66.2%`)**, p95 `147.86` to **`52.41 ms` (`-64.6%`)**, `>80 ms` spikes `72..167 -> 0`, `64/64`, `leaked = 0`, `avg_wait_ms = 0.00 ms`, `workers = 3`, `VRAM = 15,876 MiB`, `Swap +0.0 MiB`.
- **GCP `g2-standard-16` Mandatory Zero-Regression Gate (`asia-southeast1-b`, same-VM, same-compiler CUDA 12.9 / GCC 11.4 vs `v0.19.5` `26b0cd8`)**:
  - `v0.19.5` telemetry overhead (`prof=0` vs `prof=1`): `16K` `44.90` vs `44.22 tok/s` (`-1.5%`); `253K alt_16` `43.03` vs `42.52 tok/s` (`-1.2%`).
  - `branch` (`38e5b93`) beat `v0.19.5` on **`7/7` turns** (`+1.1%` to `+10.6%` server `tok/s`), reducing `avg_bg_ms` by **`-16.6%` to `-19.1%`** and `avg_wait_ms` by **`-91.6%` to `-92.1%`**, with `o_direct = True`, `Swap +0.0 MiB`, `cpu_steal = 0.0%`, and `leftover = []`.

These NVMe-VKV measurements are separate from the cold 3-turn chat release gate protocol.

### Data

#### Stage 1: Apple M1 Pro 32GB `PhollamaDesktop.app` (`serve --desktop`) & Symmetric `41K` ABBA

| Run / Turn | `batch` | Mode (`=0`/`=1`) | Prompt Tokens (Cached) | Server Agg (`tok/s`) | Delta vs `=0` | Avg ITL `p50 / p95` (ms) | `>80` ms | Passkeys / Leaked | `finish` | `[vkv-async-prof]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 40.8K Turn 1 (Set A) | `1` | `=0` | `40,760` (`0`) | `21.36` | baseline | `35.91 / 74.12` | `3` | `8/8` / `0` | `stop` | N/A |
| 40.8K Turn 1 (Set A) | `1` | `=1` | `40,760` (`0`) | **`26.19`** | **`+22.6%`** | `35.12 / 63.36` | `0` | `8/8` / `0` | `stop` | `68/68/66, bg=38.69 ms, wait=0.00 ms, w=1` |
| 41.0K Turn 2 (16 alt) | `1` | `=0` | `40,963` (`40,756`) | `21.82` | baseline | `35.79 / 81.47` | `11` | `16/16` / `0` | `stop` | N/A |
| 41.0K Turn 2 (16 alt) | `1` | `=1` | `40,963` (`40,756`) | **`27.70`** | **`+26.9%`** | `35.32 / 37.00` | `0` | `16/16` / `0` | `stop` | (shared process total above) |
| 24.1K x 2 Turn 1 (Set A) | `2` | `=0` | `24,134..24,170` (`2/2` hit) | `32.55` | baseline | `64.33 / 76.62` | `2/2` | `16/16` / `0` | `stop` | N/A |
| 24.1K x 2 Turn 1 (Set A) | `2` | `=1` | `24,134..24,170` (`2/2` hit) | **`41.47`** | **`+27.4%`** | `44.12 / 71.02` | `1/1` | `15/16`* / `0` | `stop` | `137/137/133, bg=26.48 ms, wait=0.00 ms, w=2` |
| 24.4K x 2 Turn 2 (16 alt) | `2` | `=0` | `24,385..24,425` (`2/2` hit) | `30.47` | baseline | `50.28 / 83.92` | `13/11` | `31/32`* / `0` | `stop` | N/A |
| 24.4K x 2 Turn 2 (16 alt) | `2` | `=1` | `24,385..24,425` (`2/2` hit) | **`43.03`** | **`+41.2%`** | `42.93 / 72.22` | `3/3` | `31/32`* / `0` | `stop` | (shared process total above) |
| 16.0K x 4 Turn 1 (Set A) | `4` | `=0` | `15,970..16,109` (`4/4` hit) | `38.40` | baseline | `92.62 / 129.94` | `73..74` | `32/32` / `0` | `stop` | N/A |
| 16.0K x 4 Turn 1 (Set A) | `4` | `=1` | `15,959..16,109` (`4/4` hit) | **`44.27`** | **`+15.3%`** | `72.07 / 99.04` | `7..8` | `32/32` / `0` | `stop` | `328/328/318, bg=18.34 ms, wait=0.00 ms, w=2` |
| 16.3K x 4 Turn 2 (16 alt) | `4` | `=0` | `16,225..16,365` (`4/4` hit) | `36.86` | baseline | `93.99 / 136.00` | `166..167` | `64/64` / `0` | `stop` | N/A |
| 16.3K x 4 Turn 2 (16 alt) | `4` | `=1` | `16,210..16,365` (`4/4` hit) | **`43.25`** | **`+17.3%`** | `73.73 / 101.73` | `25..27` | `64/64` / `0` | `stop` | (shared process total above) |

- `*` Case-only differences on `24K` `b2`: `CORal-FALCON-3341` (`a0 alt_16`), `CRIMson-SPARROW-2503` (`a1 set_a`), and `CRIMson-ORIOLE-5263` (`a1 alt_16`); all code words and digits matched 100%.
- Symmetric `41K` ABBA on internal NVMe (`mac_abba_nvme_sym`): `B1/B2` `25.96 / 26.27` (`set_a`, avg `26.12`) and `27.96 / 27.79` (`alt_16`, avg `27.88`) vs `main` `M1/M2` `26.27 / 26.35` (`set_a`, avg `26.31`) and `27.83 / 27.37` (`alt_16`, avg `27.60`), `avg_wait_ms = 0.00 ms`.
- `PhollamaDesktop.app` `--smoke-test` passed (`health=200 setup=200 engine_cfg=200 ui=200`), `Swap +0.0 MiB` (`-280.0` to `0.0 MiB`), and zero leftover `vkv_*` files across all runs.

#### Stage 2: GCP `g2-standard-32` (`asia-southeast1-b`, commit `38e5b93`, `1x NVIDIA L4 24 GiB`, `32` vCPU / `16` physical cores, `1x 375 GiB` Local NVMe `ext4`)

| Run / Turn | `batch` | `jaccard` | Mode (`=0`/`=1`) | Per-Stream Tokens (Cache) | Server Agg / Client Agg (`tok/s`) | Speedup vs `=0` (srv) | Avg / Worst `p95` (ms) | `>80` ms / stream | Max VRAM | Passkeys / Leaked | `finish` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Smoke 16K x 4 (Set A, 32 tok) | `4` | `1.0` | `=1` | `15,959..16,109` (`4/4` hit) | **`71.91` / `131.28`** | N/A | `32.53 / 32.59` | `0` | `15,876 MiB` | `7/32`* / `0` | `length` |
| 248.4K x 2 Turn 1 (Set A) | `2` | `1.0` | `=0` | `248,420..248,455` (`2/2` hit) | `27.27` / `28.62` | baseline | `130.81 / 130.81` | `36..37` | `15,480 MiB` | `16/16` / `0` | `stop` |
| 248.4K x 2 Turn 1 (Set A) | `2` | `1.0` | `=1` | `248,420..248,455` (`2/2` hit) | **`53.25` / `61.81`** | **`1.95x`** | **`35.98 / 35.99`** (`-72.5%`) | `0` | `15,480 MiB` | `16/16` / `0` | `stop` |
| 248.7K x 2 Turn 2 (16 alt) | `2` | `1.0` | `=0` | `248,671..248,710` (`2/2` hit) | `28.02` / `28.96` | baseline | `124.43 / 124.45` | `82` | `15,480 MiB` | `32/32` / `0` | `stop` |
| 248.7K x 2 Turn 2 (16 alt) | `2` | `1.0` | `=1` | `248,671..248,710` (`2/2` hit) | **`57.05` / `62.18`** | **`2.04x`** | **`36.66 / 36.67`** (`-70.5%`) | `0` | `15,480 MiB` | `32/32` / `0` | `stop` |
| 248.4K x 2 Turn 1 (Set A) | `2` | `0.85` | `=1` | `248,420..248,455` (`2/2` hit) | **`55.56` / `61.11`** | N/A | **`36.41 / 36.42`** | `0` | `15,480 MiB` | `16/16` / `0` | `stop` |
| 248.7K x 2 Turn 2 (16 alt) | `2` | `0.85` | `=1` | `248,671..248,710` (`2/2` hit) | **`64.65` / `69.39`** | N/A | **`34.59 / 34.59`** | `0` | `15,480 MiB` | `32/32` / `0` | `stop` |
| 248.4K x 4 Turn 1 (Set A) | `4` | `1.0` | `=0` | `248,339..248,455` (`4/4` hit) | `30.80` / `32.83` | baseline | `141.50 / 141.54` | `72..74` | `15,876 MiB` | `32/32` / `0` | `stop` |
| 248.4K x 4 Turn 1 (Set A) | `4` | `1.0` | `=1` | `248,339..248,455` (`4/4` hit) | **`72.78` / `89.88`** | **`2.36x`** | **`49.91 / 49.96`** (`-64.7%`) | `0` | `15,876 MiB` | `32/32` / `0` | `stop` |
| 248.7K x 4 Turn 2 (16 alt) | `4` | `1.0` | `=0` | `248,590..248,710` (`4/4` hit) | `31.12` / `31.33` | baseline | `147.86 / 147.88` | `166..167` | `15,876 MiB` | `64/64` / `0` | `stop` |
| 248.7K x 4 Turn 2 (16 alt) | `4` | `1.0` | `=1` | `248,590..248,710` (`4/4` hit) | **`70.20` / `91.16`** | **`2.26x`** | **`52.41 / 52.42`** (`-64.6%`) | `0` | `15,876 MiB` | `64/64` / `0` | `stop` |

- `*` Smoke run uses `--max-tokens 32`, intentionally truncating the 8-key response after ~2 keys per stream.
- **`g2-standard-32` `[vkv-async-prof]`**:
  - `smoke_16k_b4_a1`: `submitted=34 staged=33 committed=28 cancelled=1 stale_discarded=1 failed=0 avg_bg_ms=14.80 avg_wait_ms=0.00 workers=2`.
  - `b2_j10_a1`: `submitted=137 staged=137 committed=133 cancelled=0 stale_discarded=2 failed=0 avg_bg_ms=38.09 avg_wait_ms=0.00 workers=2`.
  - `b2_j085_a1`: `submitted=137 staged=137 committed=133 cancelled=0 stale_discarded=2 failed=0 avg_bg_ms=39.53 avg_wait_ms=0.00 workers=2`.
  - `b4_j10_a1`: `submitted=275 staged=275 committed=267 cancelled=0 stale_discarded=4 failed=0 avg_bg_ms=40.15 avg_wait_ms=0.00 workers=3`.
- **`g2-standard-32` `fio` (`io_uring`, `direct=1`, 1 GiB file on `/mnt/nvme` `ext4`)**:
  - `4k qd=16`: `102k IOPS`, `398 MiB/s` (`clat avg=153.15 us`).
  - `4k qd=64`: **`180k IOPS`, `702 MiB/s`** (`clat avg=352.24 us`, `+76%` vs `QD=16`).
- `O_DIRECT` verified via `/proc/<pid>/fdinfo` (`flags=0140002`, `o_direct=True`), `cpu_steal = 0.0%`, `Swap +0.0 MiB`, zero leftover `vkv_*` files after `SIGTERM`.

#### Stage 3: GCP `g2-standard-16` Telemetry Overhead Isolation & Same-VM Zero-Regression Gate (`v0.19.5` vs `38e5b93`)

##### `v0.19.5` (`26b0cd8`) Profiling Overhead Check (`prof=0` vs `prof=1`)

| Workload (`batch=1`, `j=1.0`, `async=1`) | Prompt Tokens | `prof=0` (`srv / cli tok/s`, p95) | `prof=1` (`srv / cli tok/s`, p95) | Delta (`srv`) | Passkeys |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 16K `set_a` | `16,037` | `44.90 / 47.18` (`27.73 ms`) | `44.22 / 46.18` (`28.06 ms`) | `-1.5%` | `8/8` / `8/8` |
| 253K `set_a` | `253,391` | `36.45 / 43.46` (`28.13 ms`) | `36.79 / 44.76` (`25.30 ms`) | `+0.9%` | `0/8`* / `0/8`* |
| 253K `alt_16` | `253,545` | `43.03 / 44.40` (`34.96 ms`) | `42.52 / 43.85` (`32.66 ms`) | `-1.2%` | `16/16` / `16/16` |

##### 7-Turn Head-to-Head (`v0.19.5` `26b0cd8` vs `branch` `38e5b93`, identical SHA-256 inputs)

| Workload (`batch=1`, `async=1`) | Prompt Tokens (Cached) | `v0.19.5` (`srv tok/s` / p95 ms) | `38e5b93` (`srv tok/s` / p95 ms) | Delta (`srv` / p95) | Passkeys (`v0.19.5` -> `38e5b93`) | `avg_bg_ms` (`v0.19.5` -> `38e5b93`) | `avg_wait_ms` (`v0.19.5` -> `38e5b93`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 16K `j=1.0` `set_a` | `16,037` (`0`) | `44.22` / `28.06` | **`45.13`** / `28.13` | **`+2.1%`** / `+0.2%` | `8/8` -> `8/8` | `20.14` -> **`16.29 ms`** (`-19.1%`) | `0.00` -> `0.00 ms` |
| 253K `j=1.0` `set_a` | `253,391` (`0`) | `36.79` / `25.30` | **`37.86`** / `25.45` | **`+2.9%`** / `+0.6%` | `0/8`* -> `0/8`* | `58.86` -> **`47.70 ms`** (`-19.0%`) | `1.51` -> **`0.12 ms`** (`-92.1%`) |
| 253K `j=1.0` `alt_16` | `253,545` (`253,387`) | `42.52` / `32.66` | **`43.44`** / **`31.17`** | **`+2.2%` / `-4.6%`** | `16/16` -> `16/16` | (shared above) | (shared above) |
| 253K `j=0.85` `cold_corpus` | `253,353` (`0`) | `40.82` / `49.72` | **`43.13`** / **`32.90`** | **`+5.7%` / `-33.8%`** | N/A | `59.72` -> **`49.83 ms`** (`-16.6%`) | `4.62` -> **`0.39 ms`** (`-91.6%`) |
| 253K `j=0.85` `set_a` | `253,841 / 253,935` (`253,349`) | `39.80` / `29.07` | **`40.93`** / **`24.88`** | **`+2.8%` / `-14.4%`** | `0/8`* -> **`8/8`** | (shared above) | (shared above) |
| 253K `j=0.85` `set_b` | `253,951 / 254,094` (`253,837 / 253,931`) | `37.86` / `24.97` | **`41.89`** / `30.54` | **`+10.6%`** / `+22.3%` | `0/8`* -> **`8/8`** | (shared above) | (shared above) |
| 253K `j=0.85` `alt_16` | `254,105 / 254,302` (`253,947 / 254,090`) | `43.17` / `29.48` | **`43.65`** / `30.18` | **`+1.1%`** / `+2.4%` | `0/16`* -> **`16/16`** | (shared above) | (shared above) |

- `*` Literal key label echoes (`KEY-01\nKEY-02\n...`) rather than code values; on `253K j=0.85`, `38e5b93` recalled `8/8`, `8/8`, and `16/16` verbatim.
- **`g2-standard-16` `fio` (`io_uring`, `direct=1`, 1 GiB file on `/mnt/nvme` `ext4`)**: `4k qd=16` `103k IOPS / 401 MiB/s` (`clat avg=152.05 us`); `4k qd=64` `180k IOPS / 703 MiB/s` (`clat avg=352.00 us`).
- SHA-256 inputs: `l4_16k_b1.json` = `0fc8fe049fa6e4fd6779e6e9ed80dc57c74f1144ae6b56e34eaac0527e4c3cc4`, `l4_252k_b1.json` = `f51c81a7b522232d07bb0a055b134337e7e8a773df6dbef0221f9c26f4464d92`.
- `O_DIRECT` verified (`flags=0140002`, `o_direct=True`), `cpu_steal = 0.0%`, `Swap +0.0 MiB`, zero leftover `vkv_*` files after `SIGTERM`.

### Environment & Verification

- **Stage 1 (macOS Metal, Desktop App)**: `Apple M1 Pro 32GB Unified Memory + External USB SSD (/Volumes/SP_SSD_1TB) + Local NVMe cache` (`~/.cache/phollama/vkv`), `PhollamaDesktop.app/Contents/MacOS/Phollama serve --desktop`, `qwen4:35b-a3b` (`--fast --moe-quant q2_k --ctx-size 262144 --batch-size 512 --kv-virtual on --kv-virtual-quant hq4_0 --no-mtp --no-spec-ngram --no-local-tools --no-web-tools --no-mcp`).
- **Stage 2 (GCP Linux CUDA)**: `g2-standard-32` (`asia-southeast1-b`, Ubuntu 22.04 kernel `6.8.0-1081-gcp`, `1x NVIDIA L4 23,034 MiB`, driver `580.196.07`, CUDA `12.9.86`, GCC `11.4.0`, `32` vCPU / `16` physical cores Intel Xeon @ 2.20 GHz, `125 GiB` RAM, `1x 375 GiB` Local NVMe `ext4` on `/mnt/nvme`, `liburing 2.1-2build1`), `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q2_K_XL` 2-shard GGUF).
- **Stage 3 (GCP Linux CUDA)**: `g2-standard-16` (`asia-southeast1-b`, Ubuntu 22.04 kernel `6.8.0-1081-gcp`, `1x NVIDIA L4 23,034 MiB`, driver `580.196.07`, CUDA `12.9.86`, GCC `11.4.0`, `16` vCPU / `8` physical cores, `62 GiB` RAM, `1x 375 GiB` Local NVMe `ext4` on `/mnt/nvme`, `liburing 2.1-2build1`).
- **Unit & formal tests**: `./build/test_nvme_vkv` (`ALL PASS` on macOS, `g2-standard-16`, and `g2-standard-32`, including production `VkvSessionManager` + `VkvDecodeScheduler` `B=1..8` checks, `VkvMultiLayerScoringParity`, and `VkvMultiSeqAsyncPrefetchConcurrent`) and `./build/test_all` (`0 SKIPs`, `ALL PHOLLAMA TESTS PASSED!` on macOS, `g2-standard-16`, and `g2-standard-32`, including `[GpuFlashAttnKvRowsSliceInvarianceParity] max_perm_diff=0` and `[Qwen4ExpVerifyTreeParity] min_cos=1, max_logit_diff=0`).

## 9. Standalone 4-bit `Qwen4-35B-A3B` NVMe Direct-I/O Streaming (`v0.19.6` vs `v0.19.7`, Zero Flags)

**Hardware & Storage**: **Apple M1 Pro 32GB Unified Memory + Internal NVMe SSD**.
**Model**: Standalone 4-bit `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL`, `34.09 GiB` 2-shard GGUF, zero external `DFlash2` draft model).
**Methodology**: Cold NVMe inodes (each `.gguf` shard rewritten sequentially with `F_NOCACHE=1` before each run), isolated empty `HOME` (`/tmp/phollama_clean_home`), zero CLI tuning flags (`env_overrides=[]` except `PHOLLAMA_UMA_CAP_MIB` for `24 GiB` and `18 GiB` cap tiers), `draft_model_enabled: false`, `max_tokens=192`, `Swap +0` (`swap_delta == 0`) on every run. Baseline is release tag `v0.19.6` (`2649bd4`); candidate is `v0.19.7` (`e3aed9f`).

### 5-Workload Comparison (`v0.19.6` vs `v0.19.7`)

| Workload | Prompt / Gen Tokens | Decode (`v0.19.6` -> `v0.19.7`) | Speedup | MTP Accept (`v0.19.7`) | Prefill (`v0.19.6` -> `v0.19.7`) | NVMe Decode Avg (Peak) MB/s | Total SSD Read (GB) | `v0.19.7` Process Mem / RSS | Swap Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`32 GiB` default chat** | `31 / 191` | `12.58` -> **`24.55 tok/s`** | **`1.95x`** (`+11.97`) | `100/196` (`51.0%`) | `2,227.0` -> **`2,043.4 ms`** | `857.1 (2,231.9)` -> **`1,354.4 (2,522.2)`** | `20.21` -> **`17.59`** | `16.48 / 19.49 GiB` | `0` |
| **`24 GiB` cap chat** (`24576`) | `31 / 191` | `10.90` -> **`25.16 tok/s`** | **`2.31x`** (`+14.26`) | `100/196` (`51.0%`) | `1,999.8` -> **`1,811.0 ms`** | `768.0 (2,295.7)` -> **`1,470.0 (2,586.6)`** | `20.14` -> **`18.05`** | `12.84 / 16.25 GiB` | `0` |
| **`18 GiB` cap chat** (`18432`) | `31 / 191` | `9.73` -> **`22.03 tok/s`** | **`2.26x`** (`+12.30`) | `100/196` (`51.0%`) | `1,398.0` -> `1,909.9 ms` | `604.1 (1,942.3)` -> **`1,720.8 (2,488.0)`** | `17.22` -> `23.91` | `8.63 / 12.04 GiB` | `0` |
| **`32 GiB` coding-agent** | `7,366 / 191` | `8.93` -> **`23.81 tok/s`** | **`2.67x`** (`+14.88`) | `95/208` (`45.7%`) | `94,130.7` -> **`42,715.3 ms`** (`2.20x`) | `209.3 (426.7)` -> **`331.0 (648.6)`** | `61.48` -> **`28.35`** (`-53.9%`) | `17.82 / 20.34 GiB` | `0` |
| **`24 GiB` cap coding-agent** (`24576`) | `7,366 / 191` | `10.02` -> **`22.65 tok/s`** | **`2.26x`** (`+12.63`) | `95/208` (`45.7%`) | `133,909.6` -> **`40,947.1 ms`** (`3.27x`) | `587.7 (2,118.1)` -> **`642.4 (1,018.7)`** | `247.22` -> **`31.71`** (`-87.2%`) | `14.20 / 17.63 GiB` | `0` |

### Embedded Web UI Side-by-Side Recording (`1.0x` Real-Time, Cold NVMe)

Recorded via `./scripts/demo-video.sh --webui --no-readme-gif --version 0.19.7 --config scripts/demo/config-qwen4-nvme-moe-v0.19.7.json --left-bin /tmp/Phollama_v0_19_6 --bin ./build/Phollama` (`dist/demo/recording-v0.19.7-webui.json`, `thinkBudget=0`, `maxTokens=384`, Tools OFF, isolated empty `HOME`, cold `.gguf` inode refresh before each server):

| Side | Decode Speed | Spec Accept | Prefill (HUD) | NVMe Decode Avg (Peak) MB/s | Process Mem / RSS | Swap Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0.19.6` (Left, Zero Flags)** | `11.16 tok/s` | `0.0%` (`0/0`) | `2.34 s` | `903.5` (`2,227.7`) | `13.31 / 16.19 GiB` | `0` |
| **`v0.19.7` (Right, Zero Flags)** | **`19.61 tok/s`** (`1.76x`) | `45.2%` (`71/157`) | `2.36 s` | **`1,377.2` (`2,596.8`)** | `15.29 / 17.94 GiB` | `0` |

These standalone NVMe streaming benchmarks are separate from the cold 3-turn external USB SSD chat release gate protocol.

## 10. `v0.19.8` Adaptive MoE Cache Routing, `prefill_swap` Reclaim & Official Qwen4 Template Parity

**Hardware & Storage**: **Apple M1 Pro 32GB Unified Memory + Internal NVMe SSD**.
**Model**: `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL`, `34.09 GiB` 2-shard GGUF), companion draft `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` where auto-paired or specified.
**Candidate Binary**: `build/Phollama` (`sha256=8c7bcbca7c595116dbfc721489a12ef36e22e6c519ba9f37428478f595981cc0`, matching `bbdf7c4` + `549bd5a`).

### Anti-Fraud 16GB/32GB Cold Interleaved Gate (`scripts/bench-16g-gate.py` vs Clean `f2bf669`)

Log: `/tmp/phollama_16g_gate_20270101_231519.log` (`VERDICT: PASS`, 7/7 cases, candidate `garbage=None`):

| Case | Metric | Clean `f2bf669` (`b7e66d64`) | `v0.19.8` (`8c7bcbca`) | Prefill (`f2bf669` -> `v0.19.8`) | Swap Delta |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`32g_default_chat`** | Decode `tok/s` | `25.61` | **`26.74`** | `2,701.1` -> **`2,521.1 ms`** | `-8.00 MB` |
| **`32g_default_code`** | Decode `tok/s` | `34.94` | **`36.33`** | `2,303.6` -> `2,319.9 ms` | `0.00 MB` |
| **`32g_default_longpf`** | Prefill `ms` | `10,793.1` | **`10,747.5`** | (`decode 24.50` -> `23.68 tok/s`) | `-8.00 MB` |
| **`16g_n1`** | Decode `tok/s` | `15.09` | **`16.10`** | `2,326.6` -> `2,578.7 ms` | `-24.00 MB` |
| **`16g_df2_chat`** | Decode `tok/s` | `21.39` | **`26.96`** | `2,747.1` -> **`2,469.9 ms`** | `0.00 MB` |
| **`16g_df2_code`** | Decode `tok/s` | `24.40` | **`31.73`** | `2,388.2` -> `2,394.2 ms` | `0.00 MB` |
| **`16g_longpf_df2`** | Prefill `ms` | `11,072.6` | **`10,755.0`** | (`decode 13.96` -> **`17.83 tok/s`**) | `0.00 MB` |

### Fixed NVMe MoE Chat + Coding-Agent Gate (`scripts/bench-nvme-gate.py`)

Log: `/tmp/phollama_nvme_gate_20270102_001038.json` (`SCRIPT_SHA256: 1d66140790f54a355080c38ba06f46bd99dded70846c559d9a4f0d59b647d432`, `VERDICT: PASS`):

| Workload | Prompt / Gen Tokens | Prefill (`ms`) | Decode (`tok/s`) | MTP Accept | NVMe Decode Avg (Peak) MB/s | Total SSD Read (GB) | Process Mem / RSS | Swap Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`chat`** | `52 / 125` (`stop`) | `2,595.6` | **`22.82`** | `73/156` (`46.8%`) | `1,459.2` (`2,511.6`) | `12.93` | `14.20 / 17.61 GiB` | `0` |
| **`agent`** | `7,201 / 1,641` (`stop`) | `42,139.2` | **`25.42`** | `1,013/1,964` (`51.6%`) | `271.7` (`652.3`) | `40.36` | `14.75 / 18.12 GiB` | `0` |

### Cold 3-Turn `serve --tui` + `chat` & Desktop Bundle (`serve --desktop` + Tools)

- **Cold 3-turn `serve --tui` + `chat`** (`/tmp/phollama_v0198_cold_3turn_tui_gate.json`, `max_tokens=8192`, auto-tuned default flags with companion `DFlash2`):
  - Turn 1: `prefill 2.17 s`, **`24.36 tok/s`**, `spec 329/1073 (30.7%)`, `559 tok` (`think 272`)
  - Turn 2: `prefill 3.94 s`, **`23.68 tok/s`**, `spec 1939/5785 (33.5%)`, `3484 tok` (`think 2219`)
  - Turn 3: `prefill 6.52 s`, **`32.50 tok/s`**, `spec 1389/2848 (48.8%)`, `1912 tok` (`think 1410`)
  - 3-turn average: **`26.85 tok/s`**, `Process Mem 15.72 GiB (RSS 18.90 GiB)`, **`Swap +0`**, complete English, zero repetition loops.
- **Desktop Bundle (`PhollamaDesktop.app` `serve --desktop` + Tools)** (`/tmp/phollama_v0198_desktop_gate.json`, `max_tokens=8192`, 1 function tool enabled):
  - `prompt=189`, `completion=586 (think=229)`, `finish_reason=stop`, `prefill 4,168.9 ms`, **`23.90 tok/s`**, `DFlash2 339/1044 (32.5%)`, `reasoning_chars=1027`, `output_chars=1463`, `Process Mem 14.62 GiB (RSS 18.24 GiB)`, **`Swap +0`**, `loop_check=ok`.
