[English](../en/model-settings.md) · [日本語](model-settings.md) · [简体中文](../zh-CN/model-settings.md) | [README](../../README.ja.md) | [ドキュメント一覧](README.md)

# モデルとメモリの設定

オプションの全一覧は `Phollama --help` で確認できます。ここに挙げた設定は、モデルとバックエンドによって効果が異なります。

| 目的 | オプション |
| --- | --- |
| 対応する MoE モデルのメモリ使用量を減らす | `--moe-quant auto` はメモリ容量に応じてエキスパートの量子化方式を選びます。`--fast` は Dense 重みも量子化します。量子化は出力品質に影響する場合があります。 |
| 感度ベース混合精度量子化（imatrix / GSQ-RCO 相当） | `--imatrix <path\|auto\|none>` で GGUF 形式 imatrix（`.in_sum2`/`.counts`）、レガシー `.dat`、または `.phsp.json` 感度プロファイルを読み込みます（未指定時はモデル同ディレクトリや `~/.cache/phollama/imatrix/` を自動探索し、内蔵プロファイル `qwen4-35b-a3b`・`deepseek-v4.1-flash`・`nemochonk-nano-95b-a7b`・`qwen3-moe`・`generic-moe` へフォールバック）。`--no-imatrix` で無効化、`--imatrix-auto-fetch` で任意のリモート取得（`PHOLLAMA_IMATRIX_BASE_URL` 等）、`--sensitivity-profile <id\|path>` でプロファイル指定、`--moe-bpw <float>` で `--moe-quant mixed` の目標平均ビット幅を指定できます。`.phdc` および `PHMC0002` ディスクキャッシュは imatrix フィンガープリントをキーに含め、異プロファイル混在を防ぎます。 |
| ネイティブ imatrix 収集と PPL/KLD 評価 | `Phollama imatrix <model> -f <text_file> -o <out.gguf> [--chunk-size <n>] [--chunks <n>]` は MoE エキスパートを含む各テンソルの活性化統計を収集し、GGUF 形式の imatrix ファイルへ保存します。`Phollama ppl <model> -f <text_file> [--chunk-size <n>] [--chunks <n>] [--save-logits <path>] [--ref-logits <path>] [--json]` は Perplexity、全語彙 KL ダイバージェンス（`PHLG0001` 参照ロジット比較）、top-1 一致率を計測します。いずれも `--dense-quant`、`--moe-quant`、`--imatrix`、`--no-imatrix`、`--moe-bpw`、`--sensitivity-profile` などの標準フラグを併用できます。 |
| 低ビット MoE の繰り返し防止サンプリング既定値 | `--moe-quant` が `q2_k`、`q2_0`、`iq2_s`、`iq2_xs`、`iq2_xxs`、`iq1_s` で、かつモデル側デフォルトで各種ペナルティと `min_p` が無効な場合、自動的に `repeat_penalty=1.05`、`presence_penalty=0.6`、`min_p=0.05` を適用します。CLI フラグや API パラメータで明示指定した値は常に優先されます。 |
| エキスパートを CPU に置き、GPU にキャッシュする | `--cpu-moe --moe-cache-mib 4096`。PLE 以外の重みがスワップなしの UMA 空き容量を超える `1x-3x RAM` MoE GGUF や 4-bit MLX SafeTensors モデルでは、`--cpu-moe`、`--moe-cache-mib`（動的最小値 `256 MiB`）、`--lazy-mode on`、`--batch-size 256` が自動で有効になります。読み込み速度が `450 MB/s` 未満のドライブでは `--moe-cache-aware` も自動有効になりますが、高速 NVMe（`450 MB/s` 以上）では厳密なルーティングと 100% GPU UMA L1 スロット（`moe_cache_mib >= 4096` 時に `moe_cache_cpu_share = 0.0f`）、2 パス UMA 非同期 GPU/NVMe オーバーラップ、`256 KiB` デコードストライピングが適用されます。`qwen4exp` では物理メモリ `16 GiB` 以上で内蔵 NextN MTP（`blk.40`）が `128K` `NVMe-VKV` と共存したまま GPU 常駐します（ドラフト KV 上限 `32K`）。その他のモデルで物理メモリ `24 GiB` 以下かつ PLE 以外の重みが物理メモリを超える場合は `--no-mtp` を自動適用します（明示的な `--mtp` や `--draft-model` で上書き可能）。独立 GPU（CUDA・ROCm・Vulkan・SYCL）環境では、自動チューナーはホスト RAM ではなく空き VRAM を基準に判定し、空き VRAM に収まるモデルは `--cpu-moe` なしで GPU 全層常駐とし、収まらないモデルは `--cpu-moe` を自動付与して `--moe-cache-mib` を残りの空き VRAM に合わせて設定します。分割 GGUF の `per_layer_token_embd.weight` テーブル（`>= 256 MiB`）には `F_NOCACHE=1` Direct-I/O 行キャッシュが自動で接続されます。block-32 MXFP8（`F8_E4M3` + `I8` UE8M0 `.scale`）GGUF はリパックなしで直接読み込まれ、`Phollama pull mistral-5-nano:iq2_xxs` で `NemoChonk-Nano-95B-A7B-Preview` を取得できます。また、単体の MTP 専用ドラフト GGUF は通常モデルの自動選択対象から除外されます。実効 UMA 予算を制限するには `PHOLLAMA_UMA_CAP_MIB=<mib>` を使用してください。また、メモリ 40 GiB 以下の環境で `DeepSeek-V4.1-Flash-1214`（分割 GGUF は `Phollama pull deepseek-v4.1-flash:iq2_xxs`、変換不要の SafeTensors は `Phollama pull deepseek-v4.1-flash`）を実行すると、`--dense-quant q4_k`、KV キャッシュ `q8_0`、および MXFP4 エキスパートと 256 MiB Engram キャッシュ向けの `F_NOCACHE=1` Direct-I/O も自動適用されます。 |
| キャッシュを考慮した MoE ルーティング（実験的） | `--moe-cache-aware` は、大規模 MoE モデルで L1/L2 キャッシュを考慮したエキスパートルーティングを保護付きで有効にします。端の層では厳密なルーティングを維持します（既定ではオフ）。また、融合適応型 L1 tie-break MoE Cache Routing（`--moe-cache-bias <0..5>`、既定 `0.30`、`--no-moe-cache-bias` または Desktop App / Web UI **Controls** の **MoE Cache Routing** で切替可、`GET/POST /v1/engine/config` の `moe_cache_routing` で永続化）および層単位プリフィル時の `prefill_swap` デコード専用 MoE キャッシュ回収が既定で有効です。 |
| KV キャッシュのサイズを減らす | `--cache-type-k q8_0 --cache-type-v q4_0` |
| 再起動後もプロンプトのプレフィックスを再利用する | `--kv-cache-dir ~/.cache/phollama/kv --kv-cache-max-mib 4096` |
| 文書の順序が変わってもチャンク単位で KV キャッシュを再利用する（CacheBlend） | 非ハイブリッド・非リカーレントの標準 Transformer モデルでは既定で有効です。プロンプト内の文書順序が入れ替わった場合や先頭文書が編集された場合に、変更のないチャンクの KV を RoPE 位置シフトと境界部分の選択再計算（既定 `0.125`、`--kv-blend-ratio <0..0.5>` で調整）により再利用します。無効化は `--no-modular-kv` を指定します。ハイブリッド/リカーレントモデルでは自動的にプレフィックスキャッシュへフォールバックします。 |
| 複数のリクエストを同時に処理する | `--parallel 4 --ctx-size 32768` を指定すると、コンテキストに必要なメモリが増えます（`serve` の既定は `--parallel 4` です。VRAM が 4〜8 GiB の GPU では `--parallel 1` を指定すると KV キャッシュの VRAM 使用量を最小にできます）。Desktop App / Web UI の **Controls** にある **Concurrent Slots**（`Auto`, `1`, `2`, `4`, `8`、`GET/POST /v1/engine/config` の `n_parallel` で永続化）からも設定できます。 |
| `Muse-Glimmer-1.5-30B` および `Qwen4-35B-A3B` を付属の DFlash-2 で高速化する | 16-bit Dense SafeTensors モデルがスワップなしの UMA 空き容量を超える場合、MoE 用自動量子化ではなく `--dense-quant q8_0`（GPU 全層常駐可能な場合）または `--dense-quant q4_0` を自動選択し、ローカルの DFlash-2 ドラフトモデル（`Muse-Glimmer-1.5-30B-assistant` または `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`）を追加フラグなしで自動ペアリングします。`--hyper-fast` は明示的に Q4_0 Dense 量子化を適用し、未取得であれば公式 INT4 ドラフト GGUF を `~/.phollama/drafts/` にダウンロードします。`Qwen4-35B-A3B` では、MTP が有効なときにモデルディレクトリ、親ディレクトリ、`PHOLLAMA_DRAFT_DIR`、`~/.phollama/drafts/` 内の `Qwen4-35B-A3B-DFlash2-*.gguf` を自動でペアリングします（無効化は `--no-mtp`、上書きは `--draft-model`）。補助用の `dflash` および `clip` モデルはモデル一覧の自動スキャンから除外されます。 |
| `Nemotron-H` および MLX 4-bit affine SafeTensors を直接ロードする | `tekken` プリトークナイザおよびロスレス MLX 4-bit affine（`.weight` + `.scales` + `.biases` を `Q4_1` へ変換）リパッキングを備えたネイティブ `nemotron_h` / `nemotron_h_moe` 変換プロファイルに対応しています。`--cpu-moe` が有効な場合（自動または明示指定）、3D MLX 4-bit affine MoE エキスパートテンソルはホスト RAM 割り当てゼロで `.safetensors` からエキスパート単位で Direct-I/O ストリーミングされます。 |
| 投機デコーディングを試す | 繰り返しの多いテキストには `--spec-ngram`、互換性のあるドラフトモデルがある場合は `--draft-model ./draft.gguf` を使います。効果はワークロードと検証コストによって変わります。 |
| ファイル編集引数の実体拘束と Read-Only ツールの先行実行 | `--tools-root <dir>`（別名 `--tools-workdir <dir>`）でローカルファイルツールの対象ディレクトリを指定すると、編集ツールのパスと置換対象文字列（`old_text` / `old_string`）を実在ファイルの部分文字列へ Suffix Automaton でロジット拘束します。あわせて副作用のない Read-Only ツール（`read_file`、`list_dir`、`search_files`、`web_fetch`、`web_search`、`readOnlyHint` 付き MCP ツール）を生成中に並列先行実行し、次ターン用 KV もバックグラウンドで先行プリフィルします。個別無効化は `--no-entity-grounding` または `--no-spec-tools` を使います。 |
| マルチモーダル視覚入力（`libmtmd`） | `--vision auto\|on\|off\|gpu\|cpu`（任意の `--mmproj /path/to/mmproj.gguf` に対応。Qwen4-VL、Qwen3/3.5-VL、Qwen2/2.5-VL、Muse-Glimmer、DeepSeek-V4.1 の SafeTensors ディレクトリや Ollama マニフェストは内蔵ビジョン重みを自動でキャッシュ変換するため `--mmproj` 不要。トークン上限: `--image-min-tokens <n>`、`--image-max-tokens <n>`）。`Phollama run --image <path>` で画像を渡せます（複数指定可）。Vision 推論はメインの連続バッチングスケジューラ上で動作し、Prefix KV キャッシュ・並列スロット・MTP/DFlash 投機デコード・F4〜F9 と連携します。 |
| OpenAI 互換の画像生成 | `--image-gen-bin /path/to/sd-cli --image-gen-model /path/to/model.gguf --image-gen-dir <dir> --image-gen-steps 8 --image-gen-cfg 1.0`。 |
| マルチ GPU のレイヤー/行分割と Prefill/Decode 分離 | `--gpus 0,1 --layer-split auto`（または `--layer-split 11,24,36` のような分割点指定）、`--split-mode layer|row|none`、`--main-gpu <id>`、`--tensor-split <f1,f2,...>`、`--peer-device`（CUDA P2P/NVLink を有効化）、`--pipeline-windows <n>`（スケジューラのパイプラインコピー数を 1..8 で制御）、`--prefill-gpu <id> --decode-gpu <id>`（異なる有効 GPU 指定時に Prefill と Decode を分離実行し KV/状態を転送）。 |
| ティアプリセットとプロバイダー選択 | `--tier compact|balanced|ultra` と `--provider auto|unsloth|official|bartowski|mlx`。明示フラグはティア既定値を上書きします。 |
| アクティブ KV スピル・CUDA ピン留め MoE・共起プリフェッチ | `--kv-spill-dir <dir> --kv-spill-max-mib 4096`、`--moe-adapt-mid`（VRAM 占有率 15%〜65% での適応スワップ・バイアス制御）、`--moe-arena-pin-gib <gib>`（`CUDA_Host` / `cudaHostRegister` ピン留めホスト RAM 上限）、`--moe-coactivation-path <file.phca>`（推論ホットパス記録・層間プリフェッチ・起動時シード）、`--no-moe-coactivation`、`--prefill-skip-tail-layers <n>`（非出力プリフィル時の末尾層 MoE バイパス、層数の最大 25%）。Linux + `liburing` 環境では `PHMC0002` キャッシュ読み込みに `io_uring` バッチリードを使用します。 |
| ライブ KV ストリーミング・動的 KV 拡張・Hadamard Q4 KV | `--kv-streaming`（ピン留めホスト RAM 上の KV 層を 2 スロット VRAM ステージングリングと非同期 PCIe H2D/D2H DMA でストリーミング）、`--kv-resident <n>`（VRAM 常駐させる KV 層数、`--kv-streaming` を暗黙有効化）、`--kv-grow`（起動時は小さく確保し `--ctx-size` まで動的拡張）、`--kv-grow-init <n>`（`--kv-grow` の初期スロットあたり容量）、`--kv-hadamard`（Walsh-Hadamard KV 回転を強制有効化し、未指定時は `q4_0` を既定値に設定）、`--no-kv-hadamard`（KV 回転を無効化）、`--cache-type-k hq4_0 --cache-type-v hq4_0`（`q4_0` + Hadamard 回転の短縮指定）。 |
| 思考予算と Auto Answer Room | `--reasoning-budget <n>` で `<think>` のトークン数を制限します。Auto Answer Room（`--answer-room` / `--no-answer-room` / `--answer-room-tokens <n>`）は Engine・API・Desktop App・Web UI・CLI 全体で既定有効になっており、`max_tokens` 到達前に `<think>` を自動で閉じて回答トークン領域を確保します。 |
| 階層型仮想 KV（`NVMe-VKV`） | `qwen4exp` では既定の `128K`（`131072`）コンテキストで `DFlash-2` 投機デコードと両立した状態で自動有効（ドラフト KV 上限 `32K`、32K 超で自動的に通常デコードへ移行）。Desktop App / Web UI の **Controls**（Context Window、Concurrent Slots `n_parallel`、Virtual KV `On (Auto)` / `On (Force)` / `Off`、Virtual KV Quant、Virtual KV Storage `kv_virtual_dir`: 内蔵既定・外付けドライブ・任意パス、`GET/POST /v1/engine/config` 経由で永続化・再ロード）または CLI フラグで設定可能: `--kv-virtual <auto\|on\|off>`（既定 `auto`: コンテキストが常駐メモリに収まる場合は無効のまま動作。`qwen4exp` では QSA pooled-key 索引、通常 Full-Attention モデルでは可逆 KVzip + 2 階層 min-max ボックス索引を用いて冷 KV ブロックを 4 KiB 境界 Direct-I/O NVMe ストアへ退避）、`--kv-virtual-dir <dir>`（保存先ディレクトリ）、`--kv-virtual-max-mib <mib>`（上限容量、既定 `16384`）、`--kv-virtual-hot-tokens <n>`（シーケンスあたり GPU ホットリング長、既定 `512`）、`--kv-virtual-quant <hq4_0\|q8_0\|asym>`（冷ブロック形式、既定 `hq4_0`）、`--kv-virtual-jaccard <0..1>`（適応リフレッシュの Jaccard 閾値、既定 `0.85`）。`--parallel 2/4/.../8` のマルチシーケンス実行に対応し、単一オーナー `VkvSessionManager` + RAII スナップショット管理、シーケンスごとに独立した GPU ワーキングセット領域、2 パス `VkvDecodeScheduler` による位相スタガリング、最大 8 並列の非同期プリフェッチワーカー（`clamp(n_parallel, 1, 8)`、既定有効、同期経路へ戻す場合は `PHOLLAMA_VKV_ASYNC_PREFETCH=0`）、境界付き計算/IO プールによる物理コア数自動スケーリング（`PHOLLAMA_VKV_THREADS` で上書き可）、Linux の常駐スライディングウィンドウ `io_uring`（`QD=64`、`PHOLLAMA_VKV_IO_QD` で上書き可、部分送信・`-EINTR` 安全）で動作します。 |
| プロファイル・デーモン・ドライラン計画 | `--profile <name|path>`、`--save-profile <name>`、繰り返し指定可能な `--set KEY=VALUE`、`--plan`（`--json`）、`--daemon`、`--log-file <path>`。 |
| セッション・圧縮・スキル・安全ゲート | `--sessions-dir <dir>`、`--auto-compact`、`--compact-threshold 0.85`、`--compact-reasoning-effort off|low|medium|high`、`--skills-dir <dir>`、`--auto-skills`、`--no-skills`、`--safety-gate <script_or_bin>`、`--safety-gate-timeout-ms <ms>`。 |
| アイドル KVzip 圧縮とワークスペース先行 KV 準備 (F5) | GPU アイドル中に自動実行されます（`--idle-grace-ms <ms>`、既定 `400`）。保持率は `--kvzip-ratio <0.1..1.0>`（既定 `0.28`）、最小トークン数は `--kvzip-min-tokens <n>`（既定 `256`）で調整できます。圧縮後の実 KV がスロット内に収まる場合、受け入れ可能な論理プロンプト長は `--ctx-size` の最大 `4x` まで拡張されます。`--tools-root` 配下の編集ファイルは macOS `FSEvents` / Linux `inotify` で先行準備されます。無効化は `--no-idle-daemon`。 |
| 同一ターン内コンパイラ/LSP 検証巻き戻し (F6) | `--verify-code` で生成コードの構文/型エラーを検出し、KV キャッシュを同一ターン内で巻き戻して再生成します（`--code-verifier-cmd <cmd>`、`--lsp-cmd <cmd>`、`--max-code-rewinds <n>`）。 |
| Soft Thinking 連続概念空間推論 (F9) | `--soft-thinking` で `<think>` 中に上位確率の埋め込み混合ベクトルを次ステップ入力へ戻します（`--soft-thinking-topk <1..64>`、`--soft-thinking-entropy <f>`）。 |

たとえば、モデルを置いたディレクトリを永続的な KV キャッシュ付きで提供するには、次のように実行します。

```sh
Phollama serve --models-dir ~/.phollama/models --parallel 2 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --kv-cache-dir ~/.cache/phollama/kv --kv-cache-max-mib 4096 --tui
```

その他の実行例:

```sh
# マルチ GPU 分割・ティア指定・ドライラン計画
Phollama serve /path/to/model.gguf --gpus 0,1 --layer-split auto --tier compact --plan --json

# マルチモーダル視覚入力
Phollama serve /path/to/model.gguf --mmproj /path/to/mmproj.gguf --vision gpu --image-max-tokens 1024

# 自動圧縮・SKILL.md・fail-closed 安全ゲート付きのエージェントサーバー
Phollama serve /path/to/model.gguf --tools-root /path/to/workspace \
  --auto-compact --compact-threshold 0.85 --compact-reasoning-effort low \
  --auto-skills --safety-gate scripts/phollama-safety-gate.mjs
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
