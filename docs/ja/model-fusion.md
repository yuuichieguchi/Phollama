[English](../en/model-fusion.md) · [日本語](model-fusion.md) · [简体中文](../zh-CN/model-fusion.md) | [README](../../README.ja.md) | [ドキュメント一覧](README.md)

# モデルの合体（Model Fusion）

**組み込み Web UI**（ヘッダーの **Fusion** ボタン → **Model Fusion Studio**）、CLI フラグ（`serve` / `run` / `inspect` / `bench`）、HTTP API から複数のローカルモデルを組み合わせられます。

## デモ

### Think Relay（2モデル常駐）：`Qwen4-35B-A3B` -> `LLM-jp-4.2-8B`

![比較デモ：素の Qwen4-35B-A3B と Qwen4-35B-A3B -> LLM-jp-4.2-8B の Think Relay](../../assets/phollama-fusion-qwen4-llmjp42-ja.gif)

*Apple M1 Pro 32GB ユニファイドメモリ + 外付け USB SSD + Q4_0 Dense Cache（`.phdc`）、`Thinking Budget: 256`、Tools OFF、1.0倍速無編集の実時間録画。左：素の `Qwen4-35B-A3B`（`18.9s/turn`、`26.5` / `27.5 tok/s`、`16.75 GiB`）は日本語の回答に外国語やメタ思考が混入。右：`think_relay`（`--fusion think_relay --max-loaded-models 2 --dense-quant q4_0`）は両モデルを常駐させたまま（`22.94 GiB`、`14.8s/turn`、Turn 2 は `7.8s` / `29.6 tok/s`）`Qwen4` の思考を `LLM-jp-4.2-8B` に引き継ぎ、自然な3文の日本語を生成します。*

### Think Relay（1スロット入れ替え）：`Qwen4-35B-A3B` -> `Gemma-4-31B-it`

![比較デモ：素の Qwen4-35B-A3B と Qwen4-35B-A3B -> Gemma-4-31B-it の Think Relay](../../assets/phollama-fusion-qwen4-gemma4-ja.gif)

*Apple M1 Pro 32GB ユニファイドメモリ + 外付け USB SSD + Q4_0 Dense Cache（`.phdc`）、`Thinking Budget: 256`、Tools OFF、1.0倍速無編集の実時間録画。左：素の `Qwen4-35B-A3B`（Ora 2.6bpw）は他言語の混入や誤字が発生。右：`think_relay`（`--fusion think_relay --max-loaded-models 1 --dense-quant q4_0`）は 32 GB メモリ内で 35B MoE 思考モデルと 31B Dense 表現モデルを切り替えながらリレーし、自然で整った日本語を出力します。*

## 目的に応じた使い分け

- **「推論速度もメモリも一切犠牲にせず、複数モデルの得意分野を混ぜたい」** → **`weight_merge`（ロード時オンザフライ重みマージ：`linear` / `slerp`）**：中間ファイルを書き出さずロード時に重みを直接補間し、単一モデルと同じ速度・VRAM で動作します。
- **「重みを書き換えずに、同一トークナイザの複数モデルの予測確率を毎トークン混ぜ合わせたい」** → **`logit_ensemble`（ロジット合成）**：各モデルの Log-Softmax 確率分布を重み付きでリアルタイム合成します。
- **「巨大モデルを再学習せずに、小型モデルで挙動や専門性をリアルタイム注入したい」** → **`proxy_tuning`（Proxy Tuning）**：`Base + α·(Expert − SmallBase)` により、小型モデル対のロジット差分で大型ベースモデルの出力をステアリングします。
- **「アーキテクチャが違うモデル同士（例: 思考が強いモデル＋日本語が自然なモデル）を組み合わせたい」** → **`think_relay`（多段オーケストレーション / `<think>` リレー）**：第1段の思考モデルが `<think>...</think>` で推論し、思考ログを引き継いだ第2段の表現モデルが各自本来のトークナイザ・テンプレートで最終回答を生成します。
- **「アーキテクチャが違う複数モデルに別視点の案を出させ、最後に1つの高品質な回答へ統合したい」** → **`moa`（多段オーケストレーション / Mixture-of-Agents）**：複数の Proposer が候補回答を作成し、Aggregator モデルが誤りを補正・統合して最終回答を生成します。

| 方式（`--fusion`） | 向いている用途 | 主なオプション |
| --- | --- | --- |
| `weight_merge` | 単一モデルと同等の速度・メモリで重みを合成（GGUF / SafeTensors / Ollama マニフェスト対応） | `--merge-method linear\|slerp`, `--slerp-t <0..1>`, `--fusion-weights <w1,w2,...>`, `--dense-quant`, `--moe-quant` |
| `logit_ensemble` | 同一トークナイザのモデル間でトークン確率を合成 | `--fusion-weights <w1,w2,...>`, `--raw-logits`（log-softmax 正規化を無効化） |
| `proxy_tuning` | 大型ベースモデルを小型の学習済み／ベースモデル対で制御（`Base + α·(Expert − SmallBase)`） | `--proxy-alpha <f>`, `--raw-logits` |
| `think_relay` | 異種アーキテクチャ間で `<think>` 推論と最終回答を2段リレー（各モデル本来のトークナイザ・テンプレートを使用） | 第1段 Reasoner → 第2段 Writer の順に指定 |
| `moa` | 異種アーキテクチャの複数モデル案を Aggregator が統合（Mixture-of-Agents） | `--moa-aggregator <model>`, `--moa-proposer-tokens <n>` |

## CLI の例

```sh
# 1. オンザフライ SLERP 重みマージ（単一モデルとして動作）
Phollama serve --model ./Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --model ./Qwen3-4B-Thinking-2507-Q4_K_M.gguf \
  --fusion weight_merge --merge-method slerp --slerp-t 0.5 \
  --dense-quant q8_0 --fusion-alias qwen3-4b-slerp

# 2. トークン単位のロジット合成（同一トークナイザ）
Phollama serve --model ./a.gguf --model ./b.gguf \
  --fusion logit_ensemble --fusion-weights 0.6,0.4

# 3. Proxy Tuning（大型 Base + α * (小型 Expert - 小型 Base)）
Phollama serve --model ./Qwen3-8B-Q4_K_M.gguf \
  --model ./Qwen3-4B-Thinking-2507-Q4_K_M.gguf \
  --model ./Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --fusion proxy_tuning --proxy-alpha 0.6

# 4. 異種アーキテクチャの Think Relay（Reasoner -> Writer）
Phollama serve --model ./reasoner.gguf --model ./writer.gguf \
  --fusion think_relay --fusion-alias relay

# 5. Mixture-of-Agents（複数 Proposer -> Aggregator 統合）
Phollama serve --model ./proposer-a.gguf --model ./proposer-b.gguf \
  --fusion moa --moa-aggregator ./proposer-a.gguf --moa-proposer-tokens 224
```

## HTTP API

`POST /v1/models/fusion` で仮想／マージ済みモデルを登録できます（削除は `POST /v1/models/fusion/delete` または `DELETE /v1/models/<id>`）。また、`POST /v1/chat/completions`・`POST /v1/responses`・`POST /v1/completions`・`POST /api/chat` にインラインの `"fusion"` オブジェクトを渡すこともできます（インライン指定は `logit_ensemble` / `proxy_tuning` / `think_relay` / `moa` に対応し、`weight_merge` は `POST /v1/models/fusion` で事前作成します）。

```sh
curl -s http://127.0.0.1:11435/v1/models/fusion \
  -H 'Content-Type: application/json' \
  -d '{"mode":"think_relay","alias":"my-relay","models":["reasoner","writer"]}'
```
