[English](../en/usage.md) · [日本語](usage.md) · [简体中文](../zh-CN/usage.md) | [README](../../README.ja.md) | [ドキュメント一覧](README.md)

# 使い方

## チャットとモデルの管理

[クイックスタート](../../README.ja.md#クイックスタート)の手順で Desktop App を開くか、CLI でサーバーを起動してブラウザから [http://127.0.0.1:11435/](http://127.0.0.1:11435/) を開きます（CLI サーバーを停止するには、起動したターミナルで Ctrl+C を押します）。

- **Chat** では応答をストリーミング表示し、会話スレッドを `/v1/sessions` 経由でディスクへ永続化します（ブラウザ `localStorage` フォールバック付き）。テキストおよびマルチモーダル画像添付、ブラウザ Web Speech 音声入力（HUD Controls 内の Voice Language セレクタ）、ホバー表示のメッセージ下アイコン操作（**Copy**、**Branch**、Undo バナー付き **Rewind**、**Regenerate**）、ストリーミング対応の手動/自動コンテキスト **Compact**（ライブ進捗カード、単一に統合される要約カード、Auto-compact トグル、推論と独立した Compaction Effort `off`/`low`/`medium`/`high`）に対応しています。モデルが `<think>` 中のときは、単一の入力欄で `Cmd+Enter`（macOS）または `Ctrl+Enter`（Windows/Linux）を押すと、ストリームを切断せずに `POST /v1/interject` でライブ途中介入できます（生成中の通常 `Enter` は下書きや IME 変換の誤送信を防ぐためブロックされます）。介入メッセージは `<think>` ブロック間にユーザー発言として時系列で表示され、`/v1/sessions` にも保存されます（**Arena** でも同様に対応）。推論パネルは既定で折りたたまれ（思考中は枠内で最新約 4 行がリアルタイムにストリーミング表示され、クリックでいつでも全文を展開できます）、コードブロック（` ``` ` / ` ~~~ `、`c++`・`c#`・ファイル名ヘッダー・ネストされたフェンスに対応）は閉じフェンス到達前からシンタックスハイライト付きカードとしてライブ表示され、ワンクリック **Copy**（Desktop アプリではネイティブクリップボードブリッジ、ブラウザではフォールバック対応）および HTML・SVG・JavaScript のサンドボックス付き **Preview** を備えています。さらに開閉式 **Workspace & Deliverables** サイドバーでのワークスペースファイル・生成成果物確認、読み込まれた `SKILL.md` スキル一覧の確認も可能です。
- **Models** ではローカルのハードウェア情報、メモリに収まるかどうかの目安、ダウンロードの進捗を確認できます。ダウンロードにはネット接続と libcurl 対応ビルドが必要です。
- **Arena** では2つのモデルに同じ質問を送り、回答を左右に並べて比較できます。`Phollama serve --model ./a.gguf --model ./b.gguf` で両方を登録し、Arena で選択します。
- **Fusion**（Model Fusion Studio）では、オンザフライ重みマージ（`linear` / `slerp`）、ロジット合成 / Proxy Tuning、`Think Relay`、`Mixture-of-Agents` の各方式で複数モデルを組み合わせて対話できます。詳しくは[モデルの合体（Model Fusion）](model-fusion.md)を参照してください。
- **Controls & Telemetry** では Thinking Budget、Answer Room（既定 `Auto` / 有効、セッション単位または `--no-answer-room` で変更可）、2x2 サンプリング設定（`Temp`、`Max Tok`、`Rep Pen`、`Pres Pen`）、`Soft Thinking (F9)` および `Verify Code (F6)` トグル、Context Window（`Auto`〜`1M`）、**Concurrent Slots**（`Auto`、`1`、`2`、`4`、`8`）、**Virtual KV** モード/量子化（`Virtual KV Quant`）、および **Virtual KV Storage**（`Internal (Default)`・接続中の外付けドライブ・任意パス）の切替と即時適用・再ロード（Desktop モードでは `/v1/engine/config` 経由で永続化）、Voice Language、Auto-compact、Compaction Effort を調整できます。監視パネルにはメモリ使用量、アクティブなスロット、キャッシュの利用状況、ドラフトトークンの採用率、および `KV Cache` の状態（`Virtual KV: Off` / `Virtual KV: On`、GPU/NVMe 使用量と冷ブロック数）が表示されます。
- **Desktop Computer Use（オプトイン、macOS / Windows / Linux）**: **Tools -> Computer Use** から `computer_inspect` と `computer` を有効にできます。ツールのスクリーンショットはチャット欄では折りたたまれた `Screenshot` 行内に格納され（クリック時のみ展開）、スライディングウィンドウ（直近 2 件のツール画像のみ添付）で KV キャッシュ消費を抑えつつ、操作対象ウィンドウのあるディスプレイを自動で撮影します。非ビジョンモデル選択時は操作後の自動スクリーンショット撮影をスキップし（明示的な `screenshot` アクションは引き続き利用可能）、テキスト専用モデルでは自動的に Accessibility / UI Automation テキスト注記へフォールバックします。緊急停止は `Cmd+Shift+Esc`（macOS）または `Ctrl+Alt+Esc`（Windows / Linux）、または **Emergency Stop** ボタンで行い、解除は **Resume** で行います。外部 MCP クライアントからも `PhollamaDesktop --mcp-computer-use`、`Phollama mcp-server --computer-use [--computer-use-only]`、または `Phollama serve --enable-computer-use` を通じて同じネイティブ OS ドライバを利用できます。
- **Connect Agents** にはクライアントの設定例があります。Web UI を無効にするには `--no-ui` を指定します。

## ターミナルでの会話と監視

ターミナルで会話するには `Phollama run /path/to/model.gguf` を実行します。1回だけ質問する場合は `-p "Explain this algorithm."` を追加します。起動中のサーバーを使う場合は、別のターミナルで `Phollama chat` を実行します。`Phollama chat` では `/compact [off|low|medium|high]` で過去のターンを要約してコンテキストを解放し、`/clear` で会話をリセットし、`/exit` で終了します。

```sh
# ターミナル 1
Phollama serve /path/to/model.gguf --tui
```

```sh
# ターミナル 2
Phollama chat
```

既存のサーバーを監視するには `Phollama top` を実行します（`--tui` の概要ペインは最大 8 並列スロットを表示します）。矢印キーで表示を切り替え、`c` でプレフィックスキャッシュをクリア、`x` で生成をキャンセル、`q` で監視を終了します。

## クライアントとの接続

`Phollama doctor` はハードウェアを調べ、メモリ容量に合うカタログモデルを提案します。`Phollama connect` は Claude Code、Codex CLI、OpenCode、Cursor、Cline、Aider、OpenClaw、Ollama 互換クライアントの接続設定を表示します。詳しくは[コーディングツールの設定](../CODING_AGENTS.md)を参照してください。

```sh
Phollama doctor --json
Phollama connect
Phollama connect codex --url http://127.0.0.1:11435
```

| クライアントまたは用途 | エンドポイント |
| --- | --- |
| OpenAI 互換クライアント | `/v1/chat/completions`、`/v1/responses` |
| Anthropic 互換クライアント | `/v1/messages`、`/v1/messages/count_tokens` |
| Ollama クライアント | `/api/chat` と `/api/tags`（`serve --ollama-compat` が必要） |
| モデル管理 | `GET /v1/models`、`GET /v1/catalog`、`POST /v1/models/pull`、`POST /v1/models/fusion`、`POST /v1/models/fusion/delete` |
| ツール・スキル・MCP | `GET /v1/tools`、`POST /v1/tools/execute`、`GET /v1/mcp/servers`、`POST /v1/mcp/servers`、`GET /v1/skills`、`POST /v1/skills/match` |
| セッション・ワークスペース・画像 | `GET/POST /v1/sessions`、`GET/DELETE /v1/sessions/<id>`、`POST /v1/sessions/<id>/branch`、`POST /v1/compact`（別名 `/v1/sessions/compact`）、`GET /v1/workspace/files`、`GET /v1/workspace/file`、`POST /v1/images/generations`、`GET /v1/artifacts/<name>` |
| ライブ制御と KV API | `GET /v1/requests/active`、`POST /v1/interject`、`POST /v1/cancel`、`GET/POST /v1/engine/config`、`GET /v1/kv/daemon`、`POST /v1/kv/compress`、`/v1/kv/branches*` |
| 監視 | `GET /ready`、`GET /metrics`、`GET /v1/telemetry` |

## CLI ワークフローコマンド

```sh
Phollama plan qwen3.6:35b-a3b --tier compact --json
Phollama setup --family qwen3.6:35b-a3b --tier compact --save-profile daily --yes
Phollama serve --profile daily --daemon --log-file ~/.phollama/logs/server.log
Phollama status --json
Phollama stop
Phollama bench --model /path/to/model.gguf --json --save base.json
Phollama bench compare base.json candidate.json
Phollama mcp-server --url http://127.0.0.1:11435
```

## リモート SSH 接続とデタッチ継続セッション

デスクトップアプリ / Web UI（上部バーの **Local / SSH** 切替ボタン）や CLI から、SSH 経由で **Linux** / **macOS** / **Windows (OpenSSH Server)** のリモート PC に接続し、リモート側の Phollama を操作できます。

- **自動ブートストラップ（sudo 不要）**: リモート PC に Phollama が未導入または古いバージョンの場合、同一 OS/アーキテクチャであればローカルバイナリを SSH 経由で転送し、異なる OS/アーキテクチャであれば SHA-256 検証付きインストーラーで `~/.phollama/bin/Phollama`（Windows は `%LOCALAPPDATA%\Phollama\bin\Phollama.exe`）へ自動導入します。
- **切断耐性のあるバックグラウンド実行と再接続**: 推論と複数ステップのツール実行はリモート側の `Phollama serve --daemon` 上で `POST /v1/sessions/<id>/runs` により実行され、`GET /v1/sessions/<id>/events` でストリーミングされます。SSH トンネル切断、アプリ終了、クライアント PC の電源オフでもリモート側は停止せず、再接続すると保存済み状態や実行中ストリームにそのまま復帰できます。
- **CLI コマンド**:
  ```sh
  Phollama remote add gpu-box alice@192.168.1.50 --workdir /home/alice/project
  Phollama remote connect gpu-box
  Phollama chat --remote gpu-box --resume
  Phollama top --remote gpu-box
  Phollama connect claude-code --remote gpu-box
  Phollama remote disconnect gpu-box   # リモートのデーモンと実行中セッションを維持
  Phollama remote stop gpu-box         # リモートのデーモンを明示的に停止
  ```
  `Phollama chat` では `/sessions`、`/attach [id|latest]`、`/new`、`/approve`、`/deny`、`/detach` が使えます。

## ネットワーク公開とセキュリティ

既定の待ち受け先は `127.0.0.1` です。LAN に公開する場合は `--access lan` を指定します。`--api-key` を省略すると、起動時に API キーが生成されます。クライアントは `Authorization: Bearer <key>` または `x-api-key` ヘッダーでキーを送ります。特定のブラウザオリジンを許可するには `--cors-origin` を使います。詳しくは[セキュリティ](../../SECURITY.md)を参照してください。
