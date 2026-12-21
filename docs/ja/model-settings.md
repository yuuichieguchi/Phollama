[English](../en/model-settings.md) · [日本語](model-settings.md) · [简体中文](../zh-CN/model-settings.md) | [README](../../README.ja.md) | [ドキュメント一覧](README.md)

# モデルとメモリの設定

オプションの全一覧は `Phollama --help` で確認できます。ここに挙げた設定は、モデルとバックエンドによって効果が異なります。

| 目的 | オプション |
| --- | --- |
| 対応する MoE モデルのメモリ使用量を減らす | `--moe-quant auto` はメモリ容量に応じてエキスパートの量子化方式を選びます。`--fast` は Dense 重みも量子化します。量子化は出力品質に影響する場合があります。 |
| エキスパートを CPU に置き、GPU にキャッシュする | `--cpu-moe --moe-cache-mib 4096` |
| キャッシュを考慮した MoE ルーティング（実験的） | `--moe-cache-aware` は、大規模 MoE モデルで L1/L2 キャッシュを考慮したエキスパートルーティングを保護付きで有効にします。端の層では厳密なルーティングを維持します（既定ではオフ）。 |
| KV キャッシュのサイズを減らす | `--cache-type-k q8_0 --cache-type-v q4_0` |
| 再起動後もプロンプトのプレフィックスを再利用する | `--kv-cache-dir ~/.cache/phollama/kv --kv-cache-max-mib 4096` |
| 文書の順序が変わってもチャンク単位で KV キャッシュを再利用する（CacheBlend） | 非ハイブリッド・非リカーレントの標準 Transformer モデルでは既定で有効です。プロンプト内の文書順序が入れ替わった場合や先頭文書が編集された場合に、変更のないチャンクの KV を RoPE 位置シフトと境界部分の選択再計算（既定 `0.125`、`--kv-blend-ratio <0..0.5>` で調整）により再利用します。無効化は `--no-modular-kv` を指定します。ハイブリッド/リカーレントモデルでは自動的にプレフィックスキャッシュへフォールバックします。 |
| 複数のリクエストを同時に処理する | `--parallel 4 --ctx-size 32768` を指定すると、コンテキストに必要なメモリが増えます（`serve` の既定は `--parallel 4` です。VRAM が 4〜8 GiB の GPU では `--parallel 1` を指定すると KV キャッシュの VRAM 使用量を最小にできます）。 |
| `Muse-Glimmer-1.5-30B` を付属の DFlash-2 で高速化する | `--hyper-fast` は Dense 重みの Q4_0 量子化、Q8_0 KV キャッシュ、シングルスロットの UMA 既定値を適用し、公式 DFlash-2 ドラフトモデルを自動で組み合わせます（ローカルの `Muse-Glimmer-1.5-30B-assistant` ディレクトリを使うか、INT4 ドラフト GGUF を `~/.phollama/drafts/` にダウンロードします）。 |
| 投機デコーディングを試す | 繰り返しの多いテキストには `--spec-ngram`、互換性のあるドラフトモデルがある場合は `--draft-model ./draft.gguf` を使います。効果はワークロードと検証コストによって変わります。 |
| ファイル編集引数の実体拘束と Read-Only ツールの先行実行 | `--tools-root <dir>`（別名 `--tools-workdir <dir>`）でローカルファイルツールの対象ディレクトリを指定すると、編集ツールのパスと置換対象文字列（`old_text` / `old_string`）を実在ファイルの部分文字列へ Suffix Automaton でロジット拘束します。あわせて副作用のない Read-Only ツール（`read_file`、`list_dir`、`search_files`、`web_fetch`、`web_search`、`readOnlyHint` 付き MCP ツール）を生成中に並列先行実行し、次ターン用 KV もバックグラウンドで先行プリフィルします。個別無効化は `--no-entity-grounding` または `--no-spec-tools` を使います。 |
| アイドル KVzip 圧縮とワークスペース先行 KV 準備 (F5) | GPU アイドル中に自動実行されます（`--idle-grace-ms <ms>`、既定 `400`）。保持率は `--kvzip-ratio <0.1..1.0>`（既定 `0.28`）、最小トークン数は `--kvzip-min-tokens <n>`（既定 `256`）で調整できます。無効化は `--no-idle-daemon`。 |
| 同一ターン内コンパイラ/LSP 検証巻き戻し (F6) | `--verify-code` で生成コードの構文/型エラーを検出し、KV キャッシュを同一ターン内で巻き戻して再生成します（`--code-verifier-cmd <cmd>`、`--lsp-cmd <cmd>`、`--max-code-rewinds <n>`）。 |
| Soft Thinking 連続概念空間推論 (F9) | `--soft-thinking` で `<think>` 中に上位確率の埋め込み混合ベクトルを次ステップ入力へ戻します（`--soft-thinking-topk <1..64>`、`--soft-thinking-entropy <f>`）。 |

たとえば、モデルを置いたディレクトリを永続的な KV キャッシュ付きで提供するには、次のように実行します。

```sh
Phollama serve --models-dir ~/.phollama/models --parallel 2 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --kv-cache-dir ~/.cache/phollama/kv --kv-cache-max-mib 4096 --tui
```

## PHOTON 変換

任意の PyTorch エクスポート手順には、Python と[エクスポートスクリプト](../../scripts/export_pytorch_to_safetensors.py)に記載された依存パッケージが必要です。

```sh
python3 scripts/export_pytorch_to_safetensors.py \
  --checkpoint path/to/photon_weights.pt --config path/to/config.json \
  --tokenizer path/to/tokenizer.json --out-dir ./photon_hf_dir
Phollama convert --in ./photon_hf_dir --out ./photon-model-q8.phuf --quant q8_0
Phollama run ./photon-model-q8.phuf --mode hiergen -p "Explain hierarchical context compression."
```
