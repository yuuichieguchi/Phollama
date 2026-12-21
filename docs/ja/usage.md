[English](../en/usage.md) · [日本語](usage.md) · [简体中文](../zh-CN/usage.md) | [README](../../README.ja.md) | [ドキュメント一覧](README.md)

# 使い方

## チャットとモデルの管理

[クイックスタート](../../README.ja.md#クイックスタート)の手順でサーバーを起動し、ブラウザで [http://127.0.0.1:11435/](http://127.0.0.1:11435/) を開きます。サーバーを停止するには、起動したターミナルで Ctrl+C を押します。

- **Chat** では応答をストリーミング表示し、会話履歴をブラウザに保存できます。512 KB までのファイル添付、推論パネルの展開、HTML・SVG・JavaScript のサンドボックス付きプレビューにも対応しています。
- **Models** ではローカルのハードウェア情報、メモリに収まるかどうかの目安、ダウンロードの進捗を確認できます。ダウンロードにはネット接続と libcurl 対応ビルドが必要です。
- **Arena** では2つのモデルに同じ質問を送り、回答を左右に並べて比較できます。`Phollama serve --model ./a.gguf --model ./b.gguf` で両方を登録し、Arena で選択します。
- **Fusion**（Model Fusion Studio）では、オンザフライ重みマージ（`linear` / `slerp`）、ロジット合成 / Proxy Tuning、`Think Relay`、`Mixture-of-Agents` の各方式で複数モデルを組み合わせて対話できます。詳しくは[モデルの合体（Model Fusion）](model-fusion.md)を参照してください。
- **Thinking Budget** で推論に使うトークン数を調整できます。Answer Room は最終回答用のトークンを確保します。監視パネルにはメモリ使用量、アクティブなスロット、キャッシュの利用状況、ドラフトトークンの採用率が表示されます。
- **Connect Agents** にはクライアントの設定例があります。Web UI を無効にするには `--no-ui` を指定します。

## ターミナルでの会話と監視

ターミナルで会話するには `Phollama run /path/to/model.gguf` を実行します。1回だけ質問する場合は `-p "Explain this algorithm."` を追加します。起動中のサーバーを使う場合は、別のターミナルで `Phollama chat` を実行します。`/clear` で会話をリセットし、`/exit` で終了します。

```sh
# ターミナル 1
Phollama serve /path/to/model.gguf --tui
```

```sh
# ターミナル 2
Phollama chat
```

既存のサーバーを監視するには `Phollama top` を実行します。矢印キーで表示を切り替え、`c` でプレフィックスキャッシュをクリア、`x` で生成をキャンセル、`q` で監視を終了します。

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
| ツールと MCP | `GET /v1/tools`、`POST /v1/tools/execute`、`GET /v1/mcp/servers`、`POST /v1/mcp/servers` |
| ライブ制御と KV API | `GET /v1/requests/active`、`POST /v1/interject`、`POST /v1/cancel`、`GET /v1/kv/daemon`、`POST /v1/kv/compress`、`/v1/kv/branches*` |
| 監視 | `GET /ready`、`GET /metrics`、`GET /v1/telemetry` |

## ネットワーク公開とセキュリティ

既定の待ち受け先は `127.0.0.1` です。LAN に公開する場合は `--access lan` を指定します。`--api-key` を省略すると、起動時に API キーが生成されます。クライアントは `Authorization: Bearer <key>` または `x-api-key` ヘッダーでキーを送ります。特定のブラウザオリジンを許可するには `--cors-origin` を使います。詳しくは[セキュリティ](../../SECURITY.md)を参照してください。
