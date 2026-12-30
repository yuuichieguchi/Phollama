<p align="center">
  <img alt="Phollama: 単一バイナリの C++20 ローカル LLM サーバー" src="assets/phollama-header.jpg" width="100%">
</p>

<p align="center">
  <a href="https://github.com/yuuichieguchi/Phollama/releases/latest"><img alt="Download latest release" src="https://img.shields.io/github/v/release/yuuichieguchi/Phollama?label=download&color=1f9d73"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-3c9a2e"></a>
  <a href="https://github.com/sponsors/yuuichieguchi"><img alt="Sponsor on GitHub" src="https://img.shields.io/badge/Sponsor-db61a2?logo=GitHub-Sponsors&logoColor=white"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

Phollama は、手元の言語モデルをデスクトップアプリ、ブラウザ、ターミナルから使える C++20 製の推論サーバーです。
Web UI は実行ファイルに組み込まれており、モデルを取得した後はオフラインで会話できます。

llama.cpp で GGUF ファイル、対応する Hugging Face の SafeTensors ディレクトリ、Ollama のマニフェストを読み込めます。
[PHOTON](https://arxiv.org/html/2512.20687v2) エンジンは `.phuf` と `.photon` 形式に対応しています。

![Phollama の Web UI で会話し、コードを表示する様子](assets/phollama-demo.gif)

*Phollama v0.17.0 組み込み Web UI の紹介アニメーション（Apple M1 Pro 32GB + 外付け USB SSD `/Volumes/SP_SSD_1TB` + ローカル NVMe キャッシュ上の実測値: 43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2` で 32 GB `22.09 tok/s` / 16 GiB 上限 `15.64 tok/s` [`8.95 GiB RSS`] / 32K コンテキスト `14.78 tok/s` [`7.28 GiB RSS`、`Swap +0`]、17.1 GB `Nemotron-30B` MXFP4 GGUF で `32.50` / `13.38 tok/s`、変換不要 17.8 GB MLX 4-bit SafeTensors で `45.29 tok/s`、`Magnitude 0.3.50` 比 1.42〜2.46 倍）。対話速度の公式計測手順は [ベンチマークガイド](docs/BENCHMARKS.md) を参照してください。*

## Phollama を選ぶ理由

- **RAM を超える大規模 MoE モデルをスワップなしで実行**: Direct-I/O エキスパートキャッシュ、非同期 PCIe DMA、読み込み時の混合精度量子化、再起動後も残る永続ディスク KV キャッシュ、長文向け階層型仮想 KV（`NVMe-VKV`、Desktop App の Controls または `--kv-virtual` で設定可能）を組み合わせ、16〜32 GB の Mac や 12〜24 GB VRAM の GPU で 30B〜475B 超の MoE モデルを動かせます（[モデルとメモリの設定](docs/ja/model-settings.md)）。
- **変換不要で GGUF・SafeTensors・MLX 4-bit・Ollama を直接ロード**: 手元のモデルや内蔵ビジョン重みを複製ファイルなしでそのまま読み込めます。DFlash-2 / MTP によるロスレス投機デコーディングや[複数モデルの合体（Model Fusion）](docs/ja/model-fusion.md)にも対応しています。
- **リモート SSH 接続とデタッチ継続セッション**: Desktop App、Web UI、CLI（`Phollama remote`、`chat --remote`）から Linux / macOS / Windows（OpenSSH）のリモート PC へ SSH 接続し、sudo 不要の自動ブートストラップとリモート側デーモン主導のセッション実行により、クライアント切断や電源オフ後も生成・ツール実行を継続し再接続時にそのまま復帰できます（[使い方](docs/ja/usage.md)）。
- **単一 C++20 バイナリとネイティブ Desktop App でエージェント連携まで完結**: 組み込み Web UI、軽量なネイティブアプリ（macOS / Linux / Windows）、クロスプラットフォーム **Computer Use**（Desktop UI と外部 MCP エージェントが同じネイティブ OS ドライバを共有: `PhollamaDesktop --mcp-computer-use` / `Phollama mcp-server --computer-use`）、ターミナル TUI / チャット、MCP クライアント・サーバー、OpenAI / Anthropic / Ollama 互換 API を同梱しています。実在ファイルに基づく編集引数の拘束、`<think>` 中の指示挿入、KV 分岐もそのまま使えます（[使い方](docs/ja/usage.md)、[コーディングツールの設定](docs/CODING_AGENTS.md)）。
- **実機で検証済みの速度とメモリ上限の厳守**: **Apple M1 Pro 32GB + 外付け USB SSD（`/Volumes/SP_SSD_1TB`）+ ローカル NVMe キャッシュ**でのコールド 3 ターン対話（`serve --tui` + `chat`、`Magnitude 0.3.50` と比較）において、`Magnitude 0.3.50` 比 **1.42〜2.46 倍**のデコード速度（43.9 GB `Qwen4-35B-A3B-NVFP4` + `DFlash2` で **`22.09 tok/s`**、17.1 GB `Nemotron-30B` MXFP4 GGUF で **`32.50 tok/s`**、17.8 GB MLX 4-bit SafeTensors で **`45.29 tok/s`**）を達成しつつ、16 GiB 上限設定時も RSS を **`7.28〜10.33 GiB`**（`Swap +0`）に抑えます（[ベンチマーク詳細](docs/BENCHMARKS.md)）。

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

### Desktop App

1. アプリを起動します。
   - **macOS**：`Applications` から **Phollama** を開きます（または `open -a Phollama` を実行します）。
   - **Windows**：スタートメニューまたはデスクトップの **Phollama** を開きます。
   - **Linux**：`PhollamaDesktop` を実行します。
2. ローカルの推論サーバーはバックグラウンドで自動起動し、アプリを閉じると自動で停止します。
3. 初回起動時にローカルモデルがまだない場合は、2 ステップの **Setup Wizard** が自動で開きます。
   - **1. Storage Disk**：モデルの保存先（内蔵ディスクや外付け SSD など）を選びます。既存のローカルモデルを検証付きで移動することもできます。
   - **2. Choose Model**：手元のモデルを選ぶか、ハードウェアに合う推奨モデルをワンクリックでダウンロードして会話を始めます。

起動後は画面上部の **Models** からモデルの追加や切り替え、**Setup** から保存先ディスクの変更、**Connect Agents** から Claude Code、Codex CLI、Cursor、Cline、Aider などの接続設定のコピーができます。
Desktop App をインストールすると、ターミナルから `Phollama` CLI もそのまま使えます。

### CLI / TUI

**初めてモデルをダウンロードして起動する**（モデルは `~/.phollama/models` または `$PHOLLAMA_MODELS` に保存されます）：

```sh
Phollama doctor                 # 任意: ハードウェア診断と推奨モデル一覧を表示
Phollama pull qwen2.5-coder:0.5b
Phollama serve --tui            # TUI ダッシュボードなしで起動する場合は --tui を省略
```

**手元のモデルを指定して起動する**（GGUF ファイル、Hugging Face SafeTensors / MLX 4-bit ディレクトリ、Ollama マニフェストに対応）：

```sh
Phollama serve /path/to/model.gguf --port 11435
```

サーバーの起動後（既定ポート `11435`）は、ブラウザで [http://127.0.0.1:11435/](http://127.0.0.1:11435/) を開くか、別のターミナルで `Phollama chat` を実行して会話します（サーバーを分けずに単体で対話する場合は `Phollama run /path/to/model.gguf`、コーディングツールの接続設定を表示する場合は `Phollama connect` を使います）。
サーバーを停止するには、起動したターミナルで `Ctrl+C` を押します。

**16〜32 GB メモリ環境や外付け SSD での大規模 MoE・Dense モデル実行：**
重みがスワップなしの空きメモリを超えるモデル（`1x-3x RAM` の MoE GGUF、MLX 4-bit SafeTensors、`DeepSeek-V4.1-Flash-1214` など）では、追加フラグなしでスワップゼロの Direct-I/O エキスパートストリーミング（`--cpu-moe`、`--moe-cache-mib`、`--lazy-mode on`、`450 MB/s` 未満の低速ドライブのみ `--moe-cache-aware` を自動有効化し、高速 NVMe では厳密ルーティング・2 パス UMA 非同期 GPU/NVMe オーバーラップ・`256 KiB` デコードストライピングを適用）、`qwen4exp`（`16 GiB` 以上）での `128K` `NVMe-VKV` 共存内蔵 NextN MTP（`blk.40`）、およびローカル同階層の `DFlash2` ドラフト自動ペアリングが有効になります。また、`Muse-Glimmer-1.5-30B` や `gemma-4-31B-it` のような大規模 16-bit Dense SafeTensors モデルがスワップなしの UMA 空き容量を超える場合は、`--dense-quant q8_0` または `q4_0` とローカルの `DFlash-2` ドラフト自動ペアリングが自動で適用されます。
読み込み時の量子化（`--fast`、`--moe-quant`、`--hyper-fast`）も併用できます。

```sh
# 外付け SSD からのスワップゼロ自動ストリーミング（GGUF、SafeTensors、MLX 4-bit に対応）
export PHOLLAMA_MODELS=/Volumes/ExternalSSD/phollama-models
Phollama pull deepseek-v4.1-flash:iq2_xxs
Phollama serve "$PHOLLAMA_MODELS"/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-*.gguf --tui

# 既存の 35B MoE Ollama マニフェストの読み込み時量子化、または DFlash-2 自動ペアリング付き --hyper-fast
Phollama serve /path/to/manifests/registry.ollama.ai/library/qwen4/35b-a3b --fast --moe-quant q2_k
Phollama serve /path/to/Muse-Glimmer-1.5-30B --hyper-fast
```

量子化、MoE ストリーミング、マルチ GPU、KV キャッシュの全オプションは[モデルとメモリの設定](docs/ja/model-settings.md)を参照してください。

## ドキュメント

- [使い方](docs/ja/usage.md): Web UI、リモート SSH 接続とデタッチ継続セッション、ターミナルでの会話、監視、クライアントとの接続、HTTP API。
- [モデルの合体（Model Fusion）](docs/ja/model-fusion.md): `weight_merge`、`logit_ensemble`、`proxy_tuning`、`think_relay`、`moa` で複数モデルを組み合わせます。
- [モデルとメモリの設定](docs/ja/model-settings.md): MoE 量子化、キャッシュ、投機デコーディング、PHOTON 変換。
- [その他の環境と更新](docs/ja/platforms.md): 更新、Windows、ソースビルド、Docker。

[ドキュメント一覧](docs/ja/README.md) · [アーキテクチャ](docs/ARCHITECTURE.md) · [ベンチマーク](docs/BENCHMARKS.md) · [コーディングツールの設定](docs/CODING_AGENTS.md) · [Windows](docs/WINDOWS.md) · [セキュリティ](SECURITY.md) · [開発への参加](CONTRIBUTING.md)

## ライセンス

[MIT](LICENSE)
