<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/phollama-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/phollama-banner-light.png">
    <img alt="Phollama" src="assets/phollama-banner-light.png" width="460">
  </picture>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

Phollama は、手元の言語モデルをブラウザやターミナルから使える C++20 製の推論サーバーです。
Web UI は実行ファイルに組み込まれており、モデルを取得した後はオフラインで会話できます。

llama.cpp で GGUF ファイル、対応する Hugging Face の SafeTensors ディレクトリ、Ollama のマニフェストを読み込めます。
[PHOTON](https://arxiv.org/html/2512.20687v2) エンジンは `.phuf` と `.photon` 形式に対応しています。

![Phollama の Web UI で会話し、コードを表示する様子](assets/phollama-demo.gif)

*組み込み Web UI の紹介アニメーション（32 GB M1 Pro Mac + 外付け USB HDD [~50-70 MB/s] + ローカル NVMe キャッシュ上での 475.3 GiB DeepSeek-V4.1-Flash-1214 実測値: 3ターン平均 2.90 tok/s、3ターン合計プリフィル 36.95 s、スワップゼロ）。対話速度の公式計測手順は [ベンチマークガイド](docs/BENCHMARKS.md) を参照してください。*

## Phollama を選ぶ理由

- **メモリ制約下の MoE と長文プロンプトに最適化**: imatrix・感度ベース混合精度量子化（`--imatrix`、`--moe-quant mixed --moe-bpw`、`--sensitivity-profile`）対応のストリーミング MoE/Dense 量子化、Direct-I/O 重みキャッシュ、再起動後も維持される永続ディスク Radix KV キャッシュを搭載。
- **コーディングエージェント向けの引数実体拘束とモジュール型 KV 再利用**: Suffix Automaton によるロジット拘束でファイル編集引数の不一致を防ぎ（`--tools-root`）、Read-Only ツールの先行実行と次ターン KV の先行プリフィルを生成と並列化します。さらに非ハイブリッド Transformer モデルでは、参照文書の順序入れ替えや一部編集時もチャンク単位で KV キャッシュを再利用します（[コーディングツールの設定](docs/CODING_AGENTS.md)、[モデルとメモリの設定](docs/ja/model-settings.md)）。
- **マルチモーダル・マルチ GPU・セッション管理・運用ワークフロー**: メイン連続バッチングスケジューラ統合の `libmtmd` 視覚入力（Prefix KV Cache、マルチスロット並列、MTP/DFlash 投機デコード、F4-F9 対応）、外部 `--mmproj` GGUF 不要の SafeTensors 内蔵ビジョン重み自動ロード（`--vision auto|on|gpu|cpu`、Qwen4・Qwen3-VL・Qwen2-VL・Muse-Glimmer・DeepSeek-V4.1 対応）、`Phollama run --image <path>`（複数指定可）、OpenAI 互換の画像生成（`POST /v1/images/generations`）、ブラウザの Web Speech 音声入力、マルチ GPU レイヤー/行分割（`--gpus`、`--layer-split`、`--split-mode`、`--peer-device`、`--pipeline-windows`）、Prefill/Decode 分離実行（`--prefill-gpu`、`--decode-gpu`）、離散 CUDA ピン留めホスト MoE 非同期 PCIe H2D DMA（`--moe-arena-pin-gib`、`--moe-adapt-mid`、`--prefill-skip-tail-layers`）、Linux `io_uring` バッチリード、推論ホットパス MoE 共起プリフェッチ（`.phca`）、ネイティブ Desktop App（`WKWebView` / `WebKitGTK` / `WebView2`）と 2 ステップ初回ウィザードおよび検証付き `models dir` / `models move`、AMD ROCm/HIP・Intel Arc SYCL・Linux aarch64 CUDA の公式リリース資産（`qwen4exp` 向け `dsv4_hc_post_gated` CUDA/HIP・SYCL 修正を含む）、Rewind/Undo・Branch・`/compact` 対応のディスク永続セッション、Workspace & Deliverables サイドバー、組み込み `Phollama mcp-server`、`SKILL.md` カタログ、プラガブルな `--safety-gate`、アクティブ KV スピル（`--kv-spill-dir`）、ライブ KV ストリーミング（`--kv-streaming`、`--kv-resident`）、動的 KV 拡張（`--kv-grow`、`--kv-grow-init`）、Hadamard 回転付き Q4 KV（`--kv-hadamard`、`hq4_0`）、低ビット MoE の繰り返し防止サンプリング既定値、さらに `plan`・`setup`・`status`・`stop`・`--daemon`・`--profile`・`--tier`・`bench compare` を備えています。
- **ライブ思考介入・自律 KV 圧縮・コード検証巻き戻し・KV 分岐・Soft Thinking (F4/F5/F6/F7/F9)**: SSE を切断せず `<think>` 中に補足指示を挿入（`POST /v1/interject`、Web UI では macOS の `Cmd+Enter` / Windows・Linux の `Ctrl+Enter`）、アイドル GPU 時間で KVzip 圧縮（圧縮後の実 KV が収まる場合、論理コンテキスト上限を `--ctx-size` の最大 `4x` まで拡張）と `FSEvents`/`inotify` 連動ワークスペース先行 KV 準備を実行、コンパイラ/LSP 検証で誤ったコードを同一ターン内で KV ロールバック再生成（`--verify-code`）、サブエージェント向けにゼロコピー KV 分岐と Squash 統合を提供（`/v1/kv/branches/*`）、学習不要の連続概念空間推論（`--soft-thinking`）をネイティブ実行します。
- **実測ベンチマーク（Apple M1 Pro 32GB + 外付け USB SSD `/Volumes/SP_SSD_1TB` + ローカル NVMe キャッシュ、Magnitude `0.3.50`・Phollama `v0.16.0` 比較）**: コールド 3 ターン `serve --tui` + `chat` で、テストしたすべての 4-bit モデルとメモリ枠で Magnitude `0.3.50` を上回り、`PHOLLAMA_UMA_CAP_MIB=16384` 指定時も RSS を厳密に 16 GiB 未満に抑えます。43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2` では **`22.09`** vs `12.01 tok/s`（32 GB）および **`15.64`** vs `10.42 tok/s` / **`8.95 GiB RSS`**（16 GiB 上限、`--ctx-size 32768` では **`14.78 tok/s`** / **`7.28 GiB RSS`**、`Swap +0`）、17.1 GB `Nemotron-30B` MXFP4 GGUF では **`32.50`** vs `18.43 tok/s`（32 GB）および **`13.38`** vs `8.98 tok/s` / **`9.87 GiB RSS`**（16 GiB 上限、`Swap +0`）、変換不要の 17.8 GB MLX 4-bit SafeTensors では **`45.29 tok/s`**（32 GB）/ **`9.07 tok/s`**（**`10.33 GiB RSS`**、16 GiB 上限）を記録しています（[Benchmarks.md](Benchmarks.md)）。
- **実測ベンチマーク（32 GB M1 Pro + 外付け USB SSD・`Qwen4-35B-A3B` コールド 3 ターン対話）**: Strata `v0.2.34`（`Compact`）比でデコード **1.34×**（`37.22` vs `27.77 tok/s`）・合計プリフィル **2.13×**（`1,080.9` vs `2,298.3 ms`）・コールド起動 **1.69×**（`37.94` vs `64 s`）、追加スワップ **0**（[ベンチマーク詳細](docs/BENCHMARKS.md)）。
- **実測ベンチマーク（32 GB M1 Pro + 外付け USB SSD・12 ツールエージェント評価）**: ロスレス NVFP4 が Strata `v0.1.77-metal` 比でコールドプリフィル **2.63×**・再起動後 KV 復元 **10.5×**・VM スワップアウト **56× 以上削減**（[ベンチマーク詳細](docs/BENCHMARKS.md)）。

## インストール

**macOS（Apple Silicon）・Linux（NVIDIA CUDA / AMD HIP / Intel SYCL、aarch64 CUDA）:**

```sh
# CLI / TUI
curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh

# Desktop App（CLI / TUI も利用可能）
curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | PHOLLAMA_INSTALL_DESKTOP=1 sh
```

**Windows（x86-64、NVIDIA CUDA / CPU）:**

```powershell
# CLI / TUI
irm https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.ps1 | iex

# Desktop App（CLI / TUI も利用可能）
$env:PHOLLAMA_INSTALL_DESKTOP='1'; irm https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.ps1 | iex
```

バックエンド指定（`PHOLLAMA_BACKEND`）、Docker、ソースビルド、各環境の詳細、更新については[その他の環境と更新](docs/ja/platforms.md)を参照してください。

## クイックスタート

以下の方法から、手元の環境に合う起動方法を**1つ**選んでください。

### 手元のモデルを使う

サンプルのパスを、GGUF ファイル、SafeTensors ディレクトリ、または Ollama マニフェストのパスに置き換えます。

```sh
Phollama serve /path/to/model.gguf --port 11435
```

### 初めてモデルをダウンロードする

小型モデルの Qwen2.5-Coder 0.5B Instruct を `~/.phollama/models`（または `$PHOLLAMA_MODELS`）にダウンロードし、サーバーを起動します。

```sh
Phollama pull qwen2.5-coder:0.5b
Phollama serve --port 11435
```

### 32 GB の Mac で 35B MoE モデルを使う

Ollama のマニフェストを指定し、読み込み時に重みを量子化する例です。
パスはモデルの保存先に合わせて変更してください。

```sh
Phollama serve /path/to/manifests/registry.ollama.ai/library/qwen4/35b-a3b --fast --moe-quant q2_k --port 11435
```

### 32GBのMacで`Muse-Glimmer-1.5-30B`を`--hyper-fast`で動かす

`--hyper-fast`を指定すると、Dense重みの`q4_0`量子化とKVキャッシュの`q8_0`化に加えて、公式DFlash-2ドラフトモデルを自動で組み合わせてロスレス投機デコーディングを有効にします。同じ親ディレクトリ（または`~/.phollama/drafts/`）に`Muse-Glimmer-1.5-30B-assistant`があれば優先利用し、未配置の場合はINT4 DFlash-2ドラフトGGUFを`~/.phollama/drafts/`へ自動取得します（32GB Apple M1 Pro＋外付けUSB SSD＋ローカルNVMeキャッシュでのコールド3ターン英語対話実測: `--fast`の3ターン平均`10.58 tok/s`に対し平均`13.69 tok/s`、コード生成ターン最大`17.41 tok/s`、Process Mem `17.65 GiB`、スワップゼロ）。

```sh
Phollama serve /path/to/Muse-Glimmer-1.5-30B --hyper-fast --port 11435
```

**M1 Pro（32GB RAM）＋外付けストレージで`deepseek-ai/DeepSeek-V4.1-Flash-1214`を動かす場合（Experimental）：**
メモリ40GiB以下の環境では、オプション指定なしで`--cpu-moe`、`--dense-quant q4_k`、`--moe-cache-mib`（最大`10240`）、`--moe-cache-aware`、`--lazy-mode on`、`F_NOCACHE=1` Direct-I/O（MXFP4エキスパート＋256MiB Engramキャッシュ）、KV `q8_0`、`--batch-size 256`が自動適用されます。

**UMA 予算に応じた MoE 自動ストリーミングおよびネイティブ Nemotron-H / MLX 4-bit 対応:** PLE 以外の重みがスワップなしの UMA 空き容量を超える `1x-3x RAM` MoE GGUF やコンパクトな 4-bit MLX SafeTensors モデルでは、`--cpu-moe`、`--moe-cache-mib`、`--moe-cache-aware`、`--lazy-mode on`、`--batch-size 256` が自動で有効になります。分割 GGUF の `per_layer_token_embd.weight` テーブル（`>= 256 MiB`）には、非同期 Metal オーバーラップ付きの `F_NOCACHE=1` Direct-I/O 行キャッシュが自動で接続されます。投機デコーディングが有効な場合、`Qwen4-35B-A3B` 向けの同階層にある `DFlash2` ドラフトモデルも自動でペアリングされます（無効化は `--no-mtp`）。`Nemotron-H`（`nemotron_h` / `nemotron_h_moe`）SafeTensors および MLX 4-bit affine チェックポイント（`.weight` + `.scales` + `.biases` -> ロスレス `Q4_1`）を直接ロードし、RAM 消費ゼロのエキスパート単位 SSD ストリーミングに対応します。テストやマルチテナント分離向けに実効 UMA RAM/VRAM 予算を制限する場合は `PHOLLAMA_UMA_CAP_MIB` を設定してください。

```sh
export PHOLLAMA_MODELS=/Volumes/ExternalSSD/phollama-models

# 方法 A: 分割 GGUF（ストレージ約 280 GiB）
Phollama pull deepseek-v4.1-flash:iq2_xxs
Phollama serve "$PHOLLAMA_MODELS"/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-*.gguf --tui

# 方法 B: Hugging Face SafeTensors 直接ストリーミング（ストレージ約 475.3 GiB・GGUF 変換不要）
# 32 GB Mac 向けの最適設定は自動適用されます（必要時のみフラグで上書き）
Phollama pull deepseek-v4.1-flash
Phollama serve "$PHOLLAMA_MODELS"/DeepSeek-V4.1-Flash-1214 --tui
```

サーバーを起動したまま、ブラウザで [http://127.0.0.1:11435/](http://127.0.0.1:11435/) を開きます。ターミナルで会話する場合は、別のターミナルで `Phollama chat` を実行します。サーバーを停止するには、起動したターミナルで Ctrl+C を押します。

## ドキュメント

- [使い方](docs/ja/usage.md): Web UI、ターミナルでの会話、監視、クライアントとの接続、HTTP API。
- [モデルの合体（Model Fusion）](docs/ja/model-fusion.md): `weight_merge`、`logit_ensemble`、`proxy_tuning`、`think_relay`、`moa` で複数モデルを組み合わせます。
- [モデルとメモリの設定](docs/ja/model-settings.md): MoE 量子化、キャッシュ、投機デコーディング、PHOTON 変換。
- [その他の環境と更新](docs/ja/platforms.md): 更新、Windows、ソースビルド、Docker。

[ドキュメント一覧](docs/ja/README.md) · [アーキテクチャ](docs/ARCHITECTURE.md) · [徹底比較ベンチマーク](Benchmarks.md) · [ベンチマーク](docs/BENCHMARKS.md) · [コーディングツールの設定](docs/CODING_AGENTS.md) · [Windows](docs/WINDOWS.md) · [セキュリティ](SECURITY.md) · [開発への参加](CONTRIBUTING.md)

## ライセンス

[MIT](LICENSE)
