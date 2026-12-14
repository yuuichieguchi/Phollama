# Phollama (日本語)

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

**Phollama** は、Python も Electron も外部ランタイムも不要な単一ネイティブ C++20 バイナリのローカル LLM 推論サーバーです。静的リンクされた `llama.cpp`（Metal / CUDA / Vulkan / HIP）、独自 **PHOTON** エンジン（[arXiv:2512.20687v2](https://arxiv.org/html/2512.20687v2)）、内蔵 Web UI（`GET /`）、Prometheus `/metrics`、ハードウェア診断 `Phollama doctor`、8 大コーディングエージェント接続 `Phollama connect` を 1 本に統合しています。

![Phollama v0.7.0 内蔵 Web UI デモ（45.4–59.7 tok/s・1.0x リアルタイム）](assets/phollama-demo.gif)

> **`v0.6.3` 実測ハイライト（`qwen4:35b-a3b` / Apple M1 Pro 32 GiB / 外付け USB SSD）**:
> コールド 3 ターン日英会話（`Phollama serve --fast --moe-quant q2_k --tui` + `Phollama chat`）で **`45.43 / 53.24 / 48.87 tok/s`**（平均 **`49.18 tok/s`**、推測採択率 `66.6% / 90.9% / 83.1%`、`Process Mem 14.98 GiB`、`RSS 15.11 GiB`、`Swap +0`）。`Phollama bench` では最大 **`50.87 tok/s`**。

## Phollama vs. Strata 実測ベンチマーク

![Phollama vs Strata ベンチマーク比較](assets/phollama-vs-strata-benchmark.png)

Apple M1 Pro（32 GiB）、外付け USB SSD、12 ツール MomongaAI GBNF ワークロード（`temp=0`, `max_tokens=128`）にて **Phollama（`17.28 GiB` ロスレス NVFP4, `--moe-cache-mib 4096`）** と **Strata（`v0.1.77-metal`, `8.00 GiB` 非可逆 Q2/Q3）** を比較：

| 計測項目 | Strata (`v0.1.77-metal`) | Phollama（ロスレス NVFP4） | 優位性 |
| :--- | :---: | :---: | :---: |
| サーバー起動（コールド / 再起動） | `161.33 s` / `108.03 s` | **`72.60 s`** / **`71.08 s`** | **2.22x / 1.52x 高速** |
| コールドプリフィル（`CASE_A_COLD`） | `160.22 s` (`31.1 tok/s`) | **`60.97 s`** (**`74.3 tok/s`**) | **2.63x 高速** |
| コールドデコード（`CASE_A_COLD`） | `39.81 s` (`3.20 tok/s`, MTP `58.8%`) | **`38.73 s`** (**`3.30 tok/s`**, MTP `84.2%`) | **高精度かつ高速** |
| ウォーム差分プリフィル（`CASE_B_WARM`） | `34.66 s` (`3.1 tok/s`) | **`13.38 s`** (**`3.8 tok/s`**) | **2.59x 高速** |
| ウォームデコード（`CASE_B_WARM`） | `96.91 s` (`1.30 tok/s`, MTP `65.4%`) | **`42.72 s`** (**`3.00 tok/s`**, MTP `91.0%`) | **2.27x 高速** |
| 再起動後ディスク KV 復帰（`CASE_C`） | `192.45 s` プリフィル（`199.78 s` 総時間） | **`18.38 s`** プリフィル（**`60.26 s`** 総時間） | **プリフィル 10.5x / 総時間 3.32x** |
| システム VM スワップアウト回数 | `13,436,590` | **`238,296`** | **56x 以上少ない** |

## クイックスタート

```sh
# 1. ハードウェア診断と推奨モデル表示
Phollama doctor

# 2. エイリアス指定でモデル取得
Phollama pull qwen4:35b-a3b

# 3. サーバー起動（内蔵 Web UI・OpenAI/Anthropic/Ollama API・Prometheus /metrics）
Phollama serve --port 11435

# 4. Web UI: http://127.0.0.1:11435/
# 5. コーディングエージェント接続設定を表示
Phollama connect
```

## 内蔵 Web UI・モデル管理・エージェント連携（`v0.7.0`）

### 内蔵 Web UI（`GET /`, `/ui`、`--no-ui` で無効化可）

`Phollama serve` を起動するだけで、単一バイナリに組み込まれたゼロ依存・完全オフラインのダーク/ライト SPA を利用できます。

- **チャット & Live Code Preview**: SSE ストリーミングチャット、`localStorage` 保存のマルチスレッドサイドバー（新規作成・検索・削除）、メッセージごとの `Copy` / `Edit` / `Regenerate`、ドラッグ＆ドロップ / `+` によるファイル添付（最大 `512 KB`）、折りたたみ式 `<think>` アコーディオン、日本語 IME 対応の `Enter` 送信を搭載。`html` / `svg` / `js` / `javascript` コードブロックは分割ペインのサンドボックス `<iframe>` で **Preview** 表示できます。
- **2 モデル並列比較（Arena）**: ヘッダーの **Arena** から **Model A** と **Model B** を選び、同じプロンプトを同時に左右 2 カラムで比較できます。
- **ブラウザ内モデル管理（`GET /v1/catalog`, `POST /v1/models/pull`）**: **Models** モーダルでローカル環境を診断し、厳選カタログの各モデルを RAM 適合度（`Optimal` / `Tight` / `TooLarge`）付きで一覧表示。短いエイリアスや HuggingFace リポジトリ指定で、進捗バー付きの 1 クリックダウンロードが可能です。
- **ライブテレメトリ HUD & 推論コントロール**: `Online`/`Offline` 接続バッジ、Decode `tok/s` + SVG スパークライン、`Spec Accept %`、`Process Mem`、`Active Slots`、`KV Hits` バッジをリアルタイム表示。`Clear KV`、`Stop`（`POST /v1/cancel`）、`Thinking Budget`（`Auto (Within Max Tok)` / `Off` / `256` / `1024` / `4096`、`answer_room: true` 自動付与で思考による `max_tokens` 枯渇を防止）、`Temp`、`Max Tok`、`System Prompt` プリセットを備えます。
- **Connect Agents モーダル**: 8 つの主要コーディングツール向け接続コマンド・Base URL をそのままコピーできます。

### ハードウェア診断 & 8 大ツール連携 CLI（`doctor` / `connect`）

```sh
# CPU / RAM / GPU / ディスク空き容量を検査し、RAM に合うモデルと推奨フラグを提案
Phollama doctor [--json] [--models-dir <dir>]

# PATH 内のツールを自動検出し、コピペ可能な接続設定を出力
Phollama connect [tool] [--url http://127.0.0.1:11435] [--model <name>] [--api-key <key>] [--json]
```

対応 `[tool]`: `claude-code`（Claude Code）、`codex`（OpenAI Codex CLI）、`opencode`（OpenCode）、`cursor`（Cursor IDE）、`cline`（Cline / Roo Code）、`aider`（Aider）、`openclaw`（OpenClaw）、`ollama`（Ollama 互換クライアント）。詳細は [コーディングエージェント接続ガイド (EN)](docs/CODING_AGENTS.md) を参照してください。

### LAN セキュリティ・可観測性・クロスプラットフォーム対応

- **セキュアなデフォルト & `--access lan`**: デフォルトはループバック限定（`127.0.0.1`）。`--access lan` 指定時は暗号学的 API キー（`phk_...`）を自動生成し、定数時間比較（`Authorization: Bearer` / `x-api-key`）で認証します。さらに DNS リバインディング対策の `Host` ヘッダー検証（`403 Forbidden`）およびオプトイン CORS（`--cors-origin <origin>`）を備えます。
- **ヘルスチェック & Prometheus**: `GET /ready` と OpenMetrics 形式の `GET /metrics` を提供します。
- **Windows / Docker**: Windows x86_64 向け PowerShell インストーラ [`install.ps1`](install.ps1)（`irm https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.ps1 | iex`）および [`Dockerfile`](Dockerfile) / [`docker-compose.yml`](docker-compose.yml) を同梱しています。

## ソースからのビルド

```sh
git clone --recursive https://github.com/yuuichieguchi/Phollama.git
cd Phollama
make -j && make test
```

## ドキュメント

- [アーキテクチャ詳細 (EN)](docs/ARCHITECTURE.md)
- [ベンチマーク詳細 (EN)](docs/BENCHMARKS.md)
- [コーディングエージェント接続ガイド (EN)](docs/CODING_AGENTS.md)
- [セキュリティポリシー (EN)](SECURITY.md)
- [コントリビュートガイド (EN)](CONTRIBUTING.md)
