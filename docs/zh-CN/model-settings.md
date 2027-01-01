[English](../en/model-settings.md) · [日本語](../ja/model-settings.md) · [简体中文](model-settings.md) | [README](../../README.zh-CN.md) | [文档索引](README.md)

# 模型与内存设置

运行 `Phollama --help` 可查看完整的选项列表。下列设置的效果取决于模型和后端。

| 目标 | 选项 |
| --- | --- |
| 降低受支持 MoE 模型的内存占用 | `--moe-quant auto` 会根据内存选择专家量化方式。`--fast` 还会量化稠密权重。量化可能影响输出质量。 |
| 基于敏感度的混合精度量化（imatrix / 等效 GSQ-RCO） | `--imatrix <path\|auto\|none>` 支持加载 GGUF imatrix（`.in_sum2`/`.counts`）、传统 `.dat` 或 `.phsp.json` 敏感度配置（自动探测模型目录与 `~/.cache/phollama/imatrix/`，无外部文件时回退至内置配置 `qwen4-35b-a3b`、`deepseek-v4.1-flash`、`nemochonk-nano-95b-a7b`、`qwen3-moe`、`generic-moe`）。使用 `--no-imatrix` 禁用、`--imatrix-auto-fetch` 启用可选远程拉取、`--sensitivity-profile <id\|path>` 覆盖配置、`--moe-bpw <float>` 设置 `--moe-quant mixed` 的目标平均位宽。`.phdc` 与 `PHMC0002` 磁盘缓存键包含 imatrix 指纹以避免冲突。 |
| 原生 imatrix 校准与 PPL/KLD 评估 | `Phollama imatrix <model> -f <text_file> -o <out.gguf> [--chunk-size <n>] [--chunks <n>]` 会收集各张量（含 MoE 专家投影）的激活统计并保存为 GGUF imatrix 文件。`Phollama ppl <model> -f <text_file> [--chunk-size <n>] [--chunks <n>] [--save-logits <path>] [--ref-logits <path>] [--json]` 用于测量困惑度、全词表 KL 散度（对比 `PHLG0001` 参考 logits）与 top-1 一致率。两条命令均支持 `--dense-quant`、`--moe-quant`、`--imatrix`、`--no-imatrix`、`--moe-bpw`、`--sensitivity-profile` 等常用参数。 |
| 低比特 MoE 防重复默认采样 | 当 `--moe-quant` 为 `q2_k`、`q2_0`、`iq2_s`、`iq2_xs`、`iq2_xxs` 或 `iq1_s`，且模型默认值未启用惩罚与 `min_p` 时，Phollama 会自动应用 `repeat_penalty=1.05`、`presence_penalty=0.6` 与 `min_p=0.05`。显式 CLI 参数或 API 参数始终优先。 |
| 将专家保留在 CPU 并使用 GPU 缓存 | `--cpu-moe --moe-cache-mib 4096`。对于非 PLE 权重超出无交换 UMA 余量的 `1x-3x RAM` MoE GGUF 与 4-bit MLX SafeTensors 模型，Phollama 会自动启用 `--cpu-moe`、`--moe-cache-mib`（动态下限可至 `256 MiB`）、`--lazy-mode on` 和 `--batch-size 256`。在实测读取速度低于 `450 MB/s` 的存储上还会自动启用 `--moe-cache-aware`；在高速 NVMe（`>= 450 MB/s`）上则保留精确路由与 100% GPU UMA L1 槽位（`moe_cache_mib >= 4096` 时 `moe_cache_cpu_share = 0.0f`），并启用双阶段 UMA 异步 GPU/NVMe 重叠与 `256 KiB` 解码条带化读取。`qwen4exp` 在物理内存 `>= 16 GiB` 时可保留内置 NextN MTP（`blk.40`）常驻 GPU 并与 `128K` `NVMe-VKV` 共存（草稿 KV 上限 `32K`）；其他模型在物理内存不超过 `24 GiB` 且非 PLE 权重超过物理内存时会自动启用 `--no-mtp`（可通过 `--mtp` 或 `--draft-model` 覆盖）。在独立 GPU（CUDA、ROCm、Vulkan、SYCL）环境中，自动调优器依据空闲 VRAM 而非主机 RAM 进行判定：可放入独立 VRAM 的模型保持全 GPU 驻留且不启用 `--cpu-moe`，超出 VRAM 的模型则自动启用 `--cpu-moe` 并按剩余空闲 VRAM 计算 `--moe-cache-mib`。分片 GGUF 的 `per_layer_token_embd.weight` 表（`>= 256 MiB`）会自动挂载 `F_NOCACHE=1` Direct-I/O 行缓存。block-32 MXFP8（`F8_E4M3` + `I8` UE8M0 `.scale`）GGUF 支持零重打包直接加载，`Phollama pull mistral-5-nano:iq2_xxs` 可拉取 `NemoChonk-Nano-95B-A7B-Preview`，且独立的仅 MTP 草稿 GGUF 会从主模型自动选择中排除。可使用 `PHOLLAMA_UMA_CAP_MIB=<mib>` 限制有效 UMA 预算。在不超过 40 GiB 内存的环境中运行 `DeepSeek-V4.1-Flash-1214`（分片 GGUF 使用 `Phollama pull deepseek-v4.1-flash:iq2_xxs`，零转换 SafeTensors 使用 `Phollama pull deepseek-v4.1-flash`）时，还会自动启用 `--dense-quant q4_k`、`q8_0` KV 缓存以及针对 MXFP4 专家与 256 MiB Engram 查找缓存的 `F_NOCACHE=1` Direct-I/O。 |
| 缓存感知的 MoE 路由（实验性） | `--moe-cache-aware` 在大型 MoE 模型上启用带保护的 L1/L2 缓存感知专家路由，同时在边缘层保持精确路由（默认关闭）。融合自适应 L1 tie-break MoE Cache Routing 默认启用（`--moe-cache-bias <0..5>`，默认 `0.30`，可用 `--no-moe-cache-bias` 或 Desktop App / Web UI **Controls** 中的 **MoE Cache Routing** 切换，通过 `GET/POST /v1/engine/config` 的 `moe_cache_routing` 持久化），同时在按层预填充期间启用 `prefill_swap` 仅解码 MoE 缓存回收。 |
| 减小 KV 缓存大小 | `--cache-type-k q8_0 --cache-type-v q4_0` |
| 跨重启复用提示词前缀 | `--kv-cache-dir ~/.cache/phollama/kv --kv-cache-max-mib 4096` |
| 跨非前缀顺序复用模块化 KV 块（CacheBlend） | 在标准（非混合、非循环）Transformer KV 缓存上默认启用。当提示词中的文档顺序重排或前部文档被修改时，通过 RoPE 位置偏移与边界选择性重算（默认 `0.125`，可用 `--kv-blend-ratio <0..0.5>` 调整）复用未变更块的 KV。传入 `--no-modular-kv` 可关闭；混合/循环架构模型会自动回退至前缀 KV 匹配。 |
| 同时处理多个请求 | `--parallel 4 --ctx-size 32768` 会增加上下文所需的内存（`serve` 默认使用 `--parallel 4`；在 4 到 8 GiB 显存的 GPU 上，可指定 `--parallel 1` 以最小化 KV 缓存显存）。也可在 Desktop App / Web UI 的 **Controls** 中通过 **Concurrent Slots**（`Auto`, `1`, `2`, `4`, `8`，通过 `GET/POST /v1/engine/config` 的 `n_parallel` 持久化）进行设置。 |
| 用配套的 DFlash-2 加速 `Muse-Glimmer-1.5-30B` 与 `Qwen4-35B-A3B` | 当 16-bit 稠密 SafeTensors 模型超出无交换 UMA 余量时，Phollama 会自动选择 `--dense-quant q8_0`（Q8_0 可完整驻留 GPU 时）或 `--dense-quant q4_0`，不再误用 MoE 自动量化，并自动配对本地 DFlash-2 草稿模型（`Muse-Glimmer-1.5-30B-assistant` 或 `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`）。`--hyper-fast` 还会强制使用 Q4_0 稠密量化并在缺失时将官方 INT4 草稿 GGUF 下载到 `~/.phollama/drafts/`。对于 `Qwen4-35B-A3B`，启用 MTP 时会自动配对模型目录、父目录、`PHOLLAMA_DRAFT_DIR` 或 `~/.phollama/drafts/` 下的本地 `Qwen4-35B-A3B-DFlash2-*.gguf`（可使用 `--no-mtp` 禁用或用 `--draft-model` 覆盖）。辅助用的 `dflash` 与 `clip` 模型会自动从目录扫描的模型列表中排除。 |
| 直接加载 `Nemotron-H` 与 MLX 4-bit affine SafeTensors | 原生支持 `nemotron_h` / `nemotron_h_moe` 转换配置（含 `tekken` 预分词器）及无损 MLX 4-bit affine（`.weight` + `.scales` + `.biases` 转为 `Q4_1`）重排。启用 `--cpu-moe`（自动或显式）时，3D MLX 4-bit affine MoE 专家张量直接通过 Direct-I/O 从 `.safetensors` 按专家流式读取，主机 RAM 分配为零。 |
| 尝试投机解码 | 对重复文本使用 `--spec-ngram`，对兼容的草稿模型使用 `--draft-model ./draft.gguf`。收益取决于工作负载和验证开销。 |
| 编辑工具参数实体约束与只读工具投机预执行 | `--tools-root <dir>`（别名 `--tools-workdir <dir>`）用于限定工作区目录，利用后缀自动机将编辑工具的路径与目标子串（`old_text` / `old_string`）约束为真实文件子串，并在流式生成期间并行预执行只读工具（`read_file`、`list_dir`、`search_files`、`web_fetch`、`web_search` 及带 `readOnlyHint` 的 MCP 工具）与下一轮后台 KV 预填充。可分别用 `--no-entity-grounding` 或 `--no-spec-tools` 关闭。 |
| 多模态视觉输入（`libmtmd`） | `--vision auto\|on\|off\|gpu\|cpu`（可选 `--mmproj /path/to/mmproj.gguf`；Qwen4-VL、Qwen3/3.5-VL、Qwen2/2.5-VL、Muse-Glimmer、DeepSeek-V4.1 的 SafeTensors 目录或 Ollama 清单会自动提取并缓存内置视觉权重，无需外部 `--mmproj`；token 范围：`--image-min-tokens <n>`、`--image-max-tokens <n>`）。`Phollama run --image <path>` 支持传入图片（可重复）。视觉推理已集成至主连续批处理调度器，支持前缀 KV 缓存、并发槽位、MTP/DFlash 投机解码以及 F4 至 F9 功能。 |
| OpenAI 兼容图像生成 | `--image-gen-bin /path/to/sd-cli --image-gen-model /path/to/model.gguf --image-gen-dir <dir> --image-gen-steps 8 --image-gen-cfg 1.0`。 |
| 多 GPU 层/行切分与 Prefill/Decode 分离 | `--gpus 0,1 --layer-split auto`（或显式切分点如 `--layer-split 11,24,36`）、`--split-mode layer|row|none`、`--main-gpu <id>`、`--tensor-split <f1,f2,...>`、`--peer-device`（启用 CUDA P2P/NVLink）、`--pipeline-windows <n>`（设置 1..8 个调度流水线副本窗口）、`--prefill-gpu <id> --decode-gpu <id>`（指定两个不同有效 GPU 时分离执行 Prefill 与 Decode 并传输 KV/状态）。 |
| 档位预设与提供方选择 | `--tier compact|balanced|ultra` 与 `--provider auto|unsloth|official|bartowski|mlx`。显式参数会覆盖档位默认值。 |
| 活跃 KV 溢出、CUDA 锁页 MoE 与共激活预取 | `--kv-spill-dir <dir> --kv-spill-max-mib 4096`、`--moe-adapt-mid`（VRAM 占用率 15% 至 65% 时的自适应置换与偏置调节）、`--moe-arena-pin-gib <gib>`（`CUDA_Host` / `cudaHostRegister` 锁页主机内存上限）、`--moe-coactivation-path <file.phca>`（热路径记录、跨层预取与冷启动预热）、`--no-moe-coactivation`、`--prefill-skip-tail-layers <n>`（仅对无输出预填充块跳过末尾层 MoE，最多 25% 层数）。在 Linux + `liburing` 下 `PHMC0002` 缓存读取使用 `io_uring` 批量提交。 |
| 实时 KV 流式传输、动态 KV 扩容与 Hadamard Q4 KV | `--kv-streaming`（将完整上下文 KV 层放在锁页主机 RAM，通过双槽 VRAM 暂存环与异步 PCIe H2D/D2H DMA 流式传输）、`--kv-resident <n>`（保留在 VRAM 中的 KV 层数，自动开启 `--kv-streaming`）、`--kv-grow`（启动时按小容量分配，按需动态扩展至 `--ctx-size`）、`--kv-grow-init <n>`（`--kv-grow` 每槽初始容量）、`--kv-hadamard`（强制启用 Walsh-Hadamard KV 旋转并将未指定 KV 类型设为 `q4_0`）、`--no-kv-hadamard`（禁用 KV 旋转）、`--cache-type-k hq4_0 --cache-type-v hq4_0`（`q4_0` + Hadamard 旋转的简写）。 |
| 思考预算与 Auto Answer Room | `--reasoning-budget <n>` 用于限制 `<think>` token 数。Auto Answer Room（`--answer-room` / `--no-answer-room` / `--answer-room-tokens <n>`）在 Engine、API、Desktop App、Web UI 与 CLI 中默认启用，在触达 `max_tokens` 前自动结束 `<think>` 并预留回答 token 空间。 |
| 分层虚拟 KV（`NVMe-VKV`） | 在 `qwen4exp` 上默认以 `128K`（`131072`）上下文自动启用，并与配套 `DFlash-2` 投机解码共存（草稿 KV 上限 `32K`，超过 `32K` 自动回退常规解码）。可在 Desktop App / Web UI 的 **Controls**（Context Window、Concurrent Slots `n_parallel`、Virtual KV `On (Auto)` / `On (Force)` / `Off`、Virtual KV Quant、Virtual KV Storage `kv_virtual_dir`：内置默认/外接卷/自定义路径，通过 `GET/POST /v1/engine/config` 持久化并重载）或通过 CLI 参数配置：`--kv-virtual <auto\|on\|off>`（默认 `auto`：上下文可放入常驻内存时保持关闭；在 `qwen4exp` 上使用 QSA pooled-key 索引，在纯全注意力模型上使用可逆 KVzip 与两级 min-max 边界框索引，将冷 KV 块分页至 4 KiB 对齐 Direct-I/O NVMe 存储）、`--kv-virtual-dir <dir>`（存储目录）、`--kv-virtual-max-mib <mib>`（磁盘容量上限，默认 `16384`）、`--kv-virtual-hot-tokens <n>`（每序列 GPU 热环长度，默认 `512`）、`--kv-virtual-quant <hq4_0\|q8_0\|asym>`（冷块量化格式，默认 `hq4_0`）、`--kv-virtual-jaccard <0..1>`（自适应刷新 Jaccard 阈值，默认 `0.85`）。支持 `--parallel 2/4/.../8` 多序列并发执行，采用单一所有者 `VkvSessionManager` + RAII 快照句柄、按序列隔离的 GPU 工作集分片、两遍 `VkvDecodeScheduler` 刷新相位交错、最多 8 个并发异步预取工作线程（`clamp(n_parallel, 1, 8)`，默认启用，设置 `PHOLLAMA_VKV_ASYNC_PREFETCH=0` 可切换回同步刷新）、受限计算/IO 线程池与物理核心数自动扩展（可用 `PHOLLAMA_VKV_THREADS` 覆盖），以及 Linux 常驻滑动窗口 `io_uring`（`QD=64`，可用 `PHOLLAMA_VKV_IO_QD` 覆盖，支持部分提交与 `-EINTR` 重试安全）。 |
| 配置文件、守护进程与试运行规划 | `--profile <name|path>`、`--save-profile <name>`、可重复传入的 `--set KEY=VALUE`、`--plan`（`--json`）、`--daemon` 与 `--log-file <path>`。 |
| 会话、压缩、技能与安全门禁 | `--sessions-dir <dir>`、`--auto-compact`、`--compact-threshold 0.85`、`--compact-reasoning-effort off|low|medium|high`、`--skills-dir <dir>`、`--auto-skills`、`--no-skills`、`--safety-gate <script_or_bin>`、`--safety-gate-timeout-ms <ms>`。 |
| 空闲 KVzip 压缩与工作区 KV 预热 (F5) | GPU 空闲期自动运行（`--idle-grace-ms <ms>`，默认 `400`）。可用 `--kvzip-ratio <0.1..1.0>`（默认 `0.28`）和 `--kvzip-min-tokens <n>`（默认 `256`）调整。当压缩后的物理 KV 可容纳于槽位内时，逻辑提示词准入长度可扩展至 `--ctx-size` 的 `4x`。`--tools-root` 下的文件编辑会通过 macOS `FSEvents` / Linux `inotify` 预热。禁用请指定 `--no-idle-daemon`。 |
| 同回合编译器/LSP 校验回滚 (F6) | `--verify-code` 在同一生成回合内检测代码错误并回滚 KV 重新生成（支持 `--code-verifier-cmd <cmd>`、`--lsp-cmd <cmd>`、`--max-code-rewinds <n>`）。 |
| Soft Thinking 连续概念空间推理 (F9) | `--soft-thinking` 在 `<think>` 阶段将高概率嵌入混合向量直接反馈至输入层（支持 `--soft-thinking-topk <1..64>`、`--soft-thinking-entropy <f>`）。 |

例如，要在使用持久化 KV 缓存的同时提供一个模型目录，请运行：

```sh
Phollama serve --models-dir ~/.phollama/models --parallel 2 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --kv-cache-dir ~/.cache/phollama/kv --kv-cache-max-mib 4096 --tui
```

更多示例：

```sh
# 多 GPU 切分、档位预设与试运行规划
Phollama serve /path/to/model.gguf --gpus 0,1 --layer-split auto --tier compact --plan --json

# 多模态视觉输入
Phollama serve /path/to/model.gguf --mmproj /path/to/mmproj.gguf --vision gpu --image-max-tokens 1024

# 启用自动压缩、SKILL.md 目录与 fail-closed 安全门禁
Phollama serve /path/to/model.gguf --tools-root /path/to/workspace \
  --auto-compact --compact-threshold 0.85 --compact-reasoning-effort low \
  --auto-skills --safety-gate scripts/phollama-safety-gate.mjs
```

## PHOTON 转换

可选的 PyTorch 导出步骤需要 Python 以及[导出脚本](../../scripts/export_pytorch_to_safetensors.py)中列出的依赖。

```sh
python3 scripts/export_pytorch_to_safetensors.py \
  --checkpoint path/to/photon_weights.pt --config path/to/config.json \
  --tokenizer path/to/tokenizer.json --out-dir ./photon_hf_dir
Phollama convert --in ./photon_hf_dir --out ./photon-model-q8.phuf --quant q8_0
Phollama run ./photon-model-q8.phuf --mode hiergen -p "Explain hierarchical context compression."
```
