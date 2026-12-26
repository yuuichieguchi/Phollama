[English](../en/model-fusion.md) · [日本語](../ja/model-fusion.md) · [简体中文](model-fusion.md) | [README](../../README.zh-CN.md) | [文档索引](README.md)

# 多模型融合（Model Fusion）

可直接通过 **内置 Web UI**（顶部 **Fusion** 按钮 → **Model Fusion Studio**）、CLI 参数（`serve` / `run` / `inspect` / `bench`）或 HTTP API 组合多个本地模型。

## 演示

### Think Relay（双模型常驻）：`Qwen4-35B-A3B` -> `LLM-jp-4.2-8B`

![对比演示：原生 Qwen4-35B-A3B 与 Qwen4-35B-A3B -> LLM-jp-4.2-8B Think Relay](../../assets/phollama-fusion-qwen4-llmjp42-ja.gif)

*在 Apple M1 Pro 32GB 统一内存 + 外置 USB SSD + Q4_0 Dense Cache（`.phdc`）、`Thinking Budget: 256`、关闭 Tools 下的 1.0x 原速实时录制。左侧：原生 `Qwen4-35B-A3B`（`18.9s/turn`、`26.5` / `27.5 tok/s`、`16.75 GiB`）在日语回答中混入外语词和草稿注释。右侧：`think_relay`（`--fusion think_relay --max-loaded-models 2 --dense-quant q4_0`）保持双模型常驻（`22.94 GiB`、`14.8s/turn`，第 2 轮 `7.8s` / `29.6 tok/s`），将 `Qwen4` 推理结果接力给 `LLM-jp-4.2-8B`，输出自然流畅的三句日语。*

### Think Relay（单槽位切换）：`Qwen4-35B-A3B` -> `Gemma-4-31B-it`

![对比演示：原生 Qwen4-35B-A3B 与 Qwen4-35B-A3B -> Gemma-4-31B-it Think Relay](../../assets/phollama-fusion-qwen4-gemma4-ja.gif)

*在 Apple M1 Pro 32GB 统一内存 + 外置 USB SSD + Q4_0 Dense Cache（`.phdc`）、`Thinking Budget: 256`、关闭 Tools 下的 1.0x 原速实时录制。左侧：原生 `Qwen4-35B-A3B`（Ora 2.6bpw）出现异语混入和错字。右侧：`think_relay`（`--fusion think_relay --max-loaded-models 1 --dense-quant q4_0`）在 32 GB 统一内存内按阶段切换 35B MoE 推理模型与 31B 稠密写作模型，生成自然通顺的日语。*

## 按需求选择融合模式

- **“不牺牲推理速度和内存，融合多个模型的优势领域”** → **`weight_merge`（加载时流式权重合并：`linear` / `slerp`）**：不生成中间磁盘文件，加载时直接插值权重，以单模型速度和显存运行。
- **“不修改权重，在每个 token 上实时混合相同分词器模型的预测概率”** → **`logit_ensemble`（Logit 合成）**：按自定义权重实时融合各模型的 Log-Softmax 概率分布。
- **“无需重新训练大模型，用小模型实时注入行为或专业能力”** → **`proxy_tuning`（Proxy Tuning）**：通过 `Base + α·(Expert − SmallBase)` 利用小型微调/基座模型对的 logit 差异引导大型基座模型。
- **“组合不同架构的模型（例如：强推理模型 + 自然语言表达模型）”** → **`think_relay`（多阶段编排 / `<think>` 接力）**：第一阶段推理模型生成 `<think>...</think>`，第二阶段写作模型各自使用原生分词器与对话模板生成最终回答。
- **“让多个不同架构模型分别起草候选答案，再合成为一个高质量回答”** → **`moa`（多阶段编排 / Mixture-of-Agents）**：多个 Proposer 独立生成候选答案，由 Aggregator 纠错并整合为最终回答。

| 模式（`--fusion`） | 适用场景 | 主要参数 |
| --- | --- | --- |
| `weight_merge` | 加载时流式权重合并，保持单模型速度与内存（支持 GGUF / SafeTensors / Ollama 清单） | `--merge-method linear\|slerp`, `--slerp-t <0..1>`, `--fusion-weights <w1,w2,...>`, `--dense-quant`, `--moe-quant` |
| `logit_ensemble` | 在相同分词器模型间进行 token 级概率融合 | `--fusion-weights <w1,w2,...>`, `--raw-logits`（关闭 log-softmax 归一化） |
| `proxy_tuning` | 用小型微调/基座模型对引导大型基座模型（`Base + α·(Expert − SmallBase)`） | `--proxy-alpha <f>`, `--raw-logits` |
| `think_relay` | 跨架构两阶段 `<think>` 推理接力（各阶段使用各自原生分词器与对话模板） | 依次指定 Reasoner 与 Writer |
| `moa` | 跨架构多模型提案并由 Aggregator 汇总（Mixture-of-Agents） | `--moa-aggregator <model>`, `--moa-proposer-tokens <n>` |

## CLI 示例

```sh
# 1. 加载时 SLERP 权重合并（以单模型运行）
Phollama serve --model ./Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --model ./Qwen3-4B-Thinking-2507-Q4_K_M.gguf \
  --fusion weight_merge --merge-method slerp --slerp-t 0.5 \
  --dense-quant q8_0 --fusion-alias qwen3-4b-slerp

# 2. Token 级 Logit 集成（相同分词器）
Phollama serve --model ./a.gguf --model ./b.gguf \
  --fusion logit_ensemble --fusion-weights 0.6,0.4

# 3. Proxy Tuning（大 Base + α * (小 Expert - 小 Base)）
Phollama serve --model ./Qwen3-8B-Q4_K_M.gguf \
  --model ./Qwen3-4B-Thinking-2507-Q4_K_M.gguf \
  --model ./Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --fusion proxy_tuning --proxy-alpha 0.6

# 4. 跨架构 Think Relay（Reasoner -> Writer）
Phollama serve --model ./reasoner.gguf --model ./writer.gguf \
  --fusion think_relay --fusion-alias relay

# 5. Mixture-of-Agents（多个 Proposer -> Aggregator 汇总）
Phollama serve --model ./proposer-a.gguf --model ./proposer-b.gguf \
  --fusion moa --moa-aggregator ./proposer-a.gguf --moa-proposer-tokens 224
```

## HTTP API

通过 `POST /v1/models/fusion` 注册虚拟/合并模型（使用 `POST /v1/models/fusion/delete` 或 `DELETE /v1/models/<id>` 卸载），也可在 `POST /v1/chat/completions`、`POST /v1/responses`、`POST /v1/completions`、`POST /api/chat` 请求体中传入内联 `"fusion"` 对象（内联支持 `logit_ensemble`、`proxy_tuning`、`think_relay`、`moa`；`weight_merge` 请先通过 `POST /v1/models/fusion` 创建）。

```sh
curl -s http://127.0.0.1:11435/v1/models/fusion \
  -H 'Content-Type: application/json' \
  -d '{"mode":"think_relay","alias":"my-relay","models":["reasoner","writer"]}'
```
