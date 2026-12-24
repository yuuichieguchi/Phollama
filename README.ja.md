<p align="center">
  <img alt="Phollama: 単一バイナリの C++20 ローカル LLM サーバー" src="assets/phollama-header.jpg" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

Phollama は、手元の言語モデルをブラウザやターミナルから使える C++20 製の推論サーバーです。
Web UI は実行ファイルに組み込まれており、モデルを取得した後はオフラインで会話できます。

llama.cpp で GGUF ファイル、対応する Hugging Face の SafeTensors ディレクトリ、Ollama のマニフェストを読み込めます。
[PHOTON](https://arxiv.org/html/2512.20687v2) エンジンは `.phuf` と `.photon` 形式に対応しています。

![Phollama の Web UI で会話し、コードを表示する様子](assets/phollama-demo.gif)

*Phollama v0.17.0 組み込み Web UI の紹介アニメーション（Apple M1 Pro 32GB + 外付け USB SSD `/Volumes/SP_SSD_1TB` + ローカル NVMe キャッシュ上の実測値: 43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2` で 32 GB `22.09 tok/s` / 16 GiB 上限 `15.64 tok/s` [`8.95 GiB RSS`] / 32K コンテキスト `14.78 tok/s` [`7.28 GiB RSS`、`Swap +0`]、17.1 GB `Nemotron-30B` MXFP4 GGUF で `32.50` / `13.38 tok/s`、変換不要 17.8 GB MLX 4-bit SafeTensors で `45.29 tok/s`、`Magnitude 0.3.50` 比 1.42〜2.46 倍）。対話速度の公式計測手順は [ベンチマークガイド](docs/BENCHMARKS.md) を参照してください。*

## Phollama を選ぶ理由

- **RAM を超える大規模 MoE モデルをスワップなしで実行**: Direct-I/O エキスパートキャッシュ、非同期 PCIe DMA、読み込み時の混合精度量子化、再起動後も残る永続ディスク KV キャッシュを組み合わせ、16〜32 GB の Mac や 12〜24 GB VRAM の GPU で 30B〜475B 超の MoE モデルを動かせます（[モデルとメモリの設定](docs/ja/model-settings.md)）。
- **変換不要で GGUF・SafeTensors・MLX 4-bit・Ollama を直接ロード**: 手元のモデルや内蔵ビジョン重みを複製ファイルなしでそのまま読み込めます。DFlash-2 / MTP によるロスレス投機デコーディングや[複数モデルの合体（Model Fusion）](docs/ja/model-fusion.md)にも対応しています。
- **単一 C++20 バイナリとネイティブ Desktop App でエージェント連携まで完結**: 組み込み Web UI、軽量なネイティブアプリ（macOS / Linux / Windows）、ターミナル TUI / チャット、MCP クライアント・サーバー、OpenAI / Anthropic / Ollama 互換 API を同梱しています。実在ファイルに基づく編集引数の拘束、`<think>` 中の指示挿入、KV 分岐もそのまま使えます（[使い方](docs/ja/usage.md)、[コーディングツールの設定](docs/CODING_AGENTS.md)）。
- **実機で検証済みの速度とメモリ上限の厳守**: **Apple M1 Pro 32GB + 外付け USB SSD（`/Volumes/SP_SSD_1TB`）+ ローカル NVMe キャッシュ**でのコールド 3 ターン対話（`serve --tui` + `chat`、`Magnitude 0.3.50` および `Phollama v0.16.0` と比較）において、`Magnitude 0.3.50` 比 **1.42〜2.46 倍**のデコード速度（43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2` で **`22.09 tok/s`**、17.1 GB `Nemotron-30B` MXFP4 GGUF で **`32.50 tok/s`**、17.8 GB MLX 4-bit SafeTensors で **`45.29 tok/s`**）を達成しつつ、16 GiB 上限設定時も RSS を **`7.28〜10.33 GiB`**（`Swap +0`）に抑えます（[ベンチマーク詳細](docs/BENCHMARKS.md)）。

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

[ドキュメント一覧](docs/ja/README.md) · [アーキテクチャ](docs/ARCHITECTURE.md) · [ベンチマーク](docs/BENCHMARKS.md) · [コーディングツールの設定](docs/CODING_AGENTS.md) · [Windows](docs/WINDOWS.md) · [セキュリティ](SECURITY.md) · [開発への参加](CONTRIBUTING.md)

## ライセンス

[MIT](LICENSE)
