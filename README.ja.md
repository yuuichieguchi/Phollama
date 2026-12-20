# Phollama

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

Phollama は、手元の言語モデルをブラウザやターミナルから使える C++20 製の推論サーバーです。
Web UI は実行ファイルに組み込まれており、モデルを取得した後はオフラインで会話できます。

llama.cpp で GGUF ファイル、対応する Hugging Face の SafeTensors ディレクトリ、Ollama のマニフェストを読み込めます。
[PHOTON](https://arxiv.org/html/2512.20687v2) エンジンは `.phuf` と `.photon` 形式に対応しています。

![Phollama の Web UI で会話し、コードを表示する様子](assets/phollama-demo.gif)

*組み込み Web UI の紹介アニメーション（32 GB M1 Pro Mac + 外付け USB HDD [~50-70 MB/s] + ローカル NVMe キャッシュ上での 475.3 GiB DeepSeek-V4.1-Flash-1214 実測値: 3ターン平均 2.90 tok/s、3ターン合計プリフィル 36.95 s、スワップゼロ）。対話速度の公式計測手順は [ベンチマークガイド](docs/BENCHMARKS.md) を参照してください。*

## Phollama を選ぶ理由

- **メモリ制約下の MoE と長文プロンプトに最適化**: ストリーミング MoE/Dense 量子化、Direct-I/O 重みキャッシュ、再起動後も維持される永続ディスク Radix KV キャッシュを搭載。
- **実測ベンチマーク（32 GB M1 Pro + 外付け USB SSD・`Qwen4-35B-A3B` コールド 3 ターン対話）**: Strata `v0.2.34`（`Compact`）比でデコード **1.34×**（`37.22` vs `27.77 tok/s`）・合計プリフィル **2.13×**（`1,080.9` vs `2,298.3 ms`）・コールド起動 **1.69×**（`37.94` vs `64 s`）、追加スワップ **0**（[ベンチマーク詳細](docs/BENCHMARKS.md)）。
- **実測ベンチマーク（32 GB M1 Pro + 外付け USB SSD・12 ツールエージェント評価）**: ロスレス NVFP4 が Strata `v0.1.77-metal` 比でコールドプリフィル **2.63×**・再起動後 KV 復元 **10.5×**・VM スワップアウト **56× 以上削減**（[ベンチマーク詳細](docs/BENCHMARKS.md)）。

## インストール

**macOS（Apple Silicon）・Linux x86-64**（NVIDIA CUDA 12対応、ドライバのみでCUDA Toolkit不要）：

```sh
curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | sh
```

**Windows x86-64**（PowerShell、NVIDIA CUDA 12ドライバを自動検出、未検出時はCPU版をインストール）：

```powershell
irm https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.ps1 | iex
```

インストーラーが`PATH`の設定方法を表示した場合は、そのコマンドも実行してください。Docker、ソースビルド、各環境の詳細、更新については[その他の環境と更新](#その他の環境と更新)を参照してください。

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

## チャットを始める

サーバーを起動したまま、ブラウザで [http://127.0.0.1:11435/](http://127.0.0.1:11435/) を開きます。
ターミナルで会話する場合は、別のターミナルで `Phollama chat` を実行します。
サーバーを停止するには、起動したターミナルで Ctrl+C を押します。

- **Chat** では会話履歴をブラウザに保存できます。ファイルの添付や HTML、SVG、JavaScript のプレビューにも対応しています。
- **Models** ではメモリに収まるモデルの目安を確認し、モデルをダウンロードできます。ダウンロードにはネット接続と libcurl 対応ビルドが必要です。
- **Arena** では2つのモデルに同じ質問を送り、回答を左右に並べて比較できます。起動時に `--model ./a.gguf --model ./b.gguf` を指定して両方を登録します。
- **Thinking Budget** で推論に使うトークン数を調整できます。監視パネルにはメモリ使用量、キャッシュの利用状況、ドラフトトークンの採用率が表示されます。

## コーディングツールと接続する

`Phollama doctor` はハードウェアを調べ、メモリ容量に合うモデルを提案します。
`Phollama connect` は Claude Code、Codex CLI、OpenCode、Cursor、Cline、Aider、OpenClaw、Ollama 互換クライアントの8種類の接続設定を表示します。

```sh
Phollama doctor --json
Phollama connect
Phollama connect codex --url http://127.0.0.1:11435
```

Ollama 互換 API を使う場合は、起動時に `--ollama-compat` を追加してください。
既定の待ち受け先は `127.0.0.1` です。
LAN に公開する場合は `--access lan` を指定します。
`--api-key` を省略すると、起動時に API キーが生成されます。
監視には `GET /ready`、`GET /metrics`、`GET /v1/telemetry` を使えます。

## その他の環境と更新

- **macOS・Linux x86_64（CUDA 12）**では`Phollama update --check`で更新の有無を確認し、`Phollama update`で更新します。Linux x86_64のビルド済みパッケージには`libcudart.so.12`、`libcublas.so.12`、`libcublasLt.so.12`が同梱されているため、CUDA Toolkitの導入は不要です（CUDA 12対応NVIDIAドライバのみ必要）。
- **Windows x86-64（CUDA 12 / CPU）**ではPowerShellから[インストーラー](install.ps1)でインストールできます。NVIDIA GPUドライバが検出された場合はCUDA 12版（CUDA Toolkit不要、ドライバのみ）を自動選択し、それ以外はCPU版を入れます（`$env:PHOLLAMA_BACKEND`で`'cuda'`/`'cpu'`を明示指定可能。更新時はPhollamaを終了して再実行）。詳しくは[Windows版のインストールとビルド](docs/WINDOWS.md)を参照してください。
- **Docker** では、`~/.phollama/models`（または `PHOLLAMA_MODELS`）にモデルを置き、サブモジュールを含めて取得したリポジトリで `docker compose up --build -d` を実行します。

macOS と Linux でソースからビルドするには、Git、Make、CMake 3.20 以降、C++20 対応コンパイラ、libcurl の開発用ファイルを用意します。

```sh
git clone --recursive https://github.com/yuuichieguchi/Phollama.git
cd Phollama
make -j
make test
./build/Phollama --version
```

[アーキテクチャ](docs/ARCHITECTURE.md) · [コーディングツールの設定](docs/CODING_AGENTS.md) · [セキュリティ](SECURITY.md) · [開発への参加](CONTRIBUTING.md) · [MIT ライセンス](LICENSE)
