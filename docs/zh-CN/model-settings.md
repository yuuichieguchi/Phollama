[English](../en/model-settings.md) · [日本語](../ja/model-settings.md) · [简体中文](model-settings.md) | [README](../../README.zh-CN.md) | [文档索引](README.md)

# 模型与内存设置

运行 `Phollama --help` 可查看完整的选项列表。下列设置的效果取决于模型和后端。

| 目标 | 选项 |
| --- | --- |
| 降低受支持 MoE 模型的内存占用 | `--moe-quant auto` 会根据内存选择专家量化方式。`--fast` 还会量化稠密权重。量化可能影响输出质量。 |
| 将专家保留在 CPU 并使用 GPU 缓存 | `--cpu-moe --moe-cache-mib 4096` |
| 缓存感知的 MoE 路由（实验性） | `--moe-cache-aware` 在大型 MoE 模型上启用带保护的 L1/L2 缓存感知专家路由，同时在边缘层保持精确路由（默认关闭）。 |
| 减小 KV 缓存大小 | `--cache-type-k q8_0 --cache-type-v q4_0` |
| 跨重启复用提示词前缀 | `--kv-cache-dir ~/.cache/phollama/kv --kv-cache-max-mib 4096` |
| 跨非前缀顺序复用模块化 KV 块（CacheBlend） | 在标准（非混合、非循环）Transformer KV 缓存上默认启用。当提示词中的文档顺序重排或前部文档被修改时，通过 RoPE 位置偏移与边界选择性重算（默认 `0.125`，可用 `--kv-blend-ratio <0..0.5>` 调整）复用未变更块的 KV。传入 `--no-modular-kv` 可关闭；混合/循环架构模型会自动回退至前缀 KV 匹配。 |
| 同时处理多个请求 | `--parallel 4 --ctx-size 32768` 会增加上下文所需的内存（`serve` 默认使用 `--parallel 4`；在 4 到 8 GiB 显存的 GPU 上，可指定 `--parallel 1` 以最小化 KV 缓存显存）。 |
| 用配套的 DFlash-2 加速 `Muse-Glimmer-1.5-30B` | `--hyper-fast` 会应用 Q4_0 稠密量化、Q8_0 KV 缓存和单槽位 UMA 默认值，并自动配对官方 DFlash-2 草稿模型（使用本地的 `Muse-Glimmer-1.5-30B-assistant` 目录，或将 INT4 草稿 GGUF 下载到 `~/.phollama/drafts/`）。 |
| 尝试投机解码 | 对重复文本使用 `--spec-ngram`，对兼容的草稿模型使用 `--draft-model ./draft.gguf`。收益取决于工作负载和验证开销。 |
| 编辑工具参数实体约束与只读工具投机预执行 | `--tools-root <dir>`（别名 `--tools-workdir <dir>`）用于限定工作区目录，利用后缀自动机将编辑工具的路径与目标子串（`old_text` / `old_string`）约束为真实文件子串，并在流式生成期间并行预执行只读工具（`read_file`、`list_dir`、`search_files`、`web_fetch`、`web_search` 及带 `readOnlyHint` 的 MCP 工具）与下一轮后台 KV 预填充。可分别用 `--no-entity-grounding` 或 `--no-spec-tools` 关闭。 |
| 空闲 KVzip 压缩与工作区 KV 预热 (F5) | GPU 空闲期自动运行（`--idle-grace-ms <ms>`，默认 `400`）。可用 `--kvzip-ratio <0.1..1.0>`（默认 `0.28`）和 `--kvzip-min-tokens <n>`（默认 `256`）调整，或用 `--no-idle-daemon` 关闭。 |
| 同回合编译器/LSP 校验回滚 (F6) | `--verify-code` 在同一生成回合内检测代码错误并回滚 KV 重新生成（支持 `--code-verifier-cmd <cmd>`、`--lsp-cmd <cmd>`、`--max-code-rewinds <n>`）。 |
| Soft Thinking 连续概念空间推理 (F9) | `--soft-thinking` 在 `<think>` 阶段将高概率嵌入混合向量直接反馈至输入层（支持 `--soft-thinking-topk <1..64>`、`--soft-thinking-entropy <f>`）。 |

例如，要在使用持久化 KV 缓存的同时提供一个模型目录，请运行：

```sh
Phollama serve --models-dir ~/.phollama/models --parallel 2 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --kv-cache-dir ~/.cache/phollama/kv --kv-cache-max-mib 4096 --tui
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
