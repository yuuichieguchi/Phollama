[English](../en/platforms.md) · [日本語](platforms.md) · [简体中文](../zh-CN/platforms.md) | [README](../../README.ja.md) | [ドキュメント一覧](README.md)

# その他の環境と更新

## Desktop App

Desktop App を入れる場合は、[インストール](../../README.ja.md#インストール)のコマンドに `PHOLLAMA_INSTALL_DESKTOP=1`（macOS / Linux）または `$env:PHOLLAMA_INSTALL_DESKTOP='1'`（Windows）を付けて実行してください（全 OS とも Desktop App とあわせて `Phollama` CLI も `PATH` から利用できるようになります）。オフライン環境などの手動取得用に [GitHub Releases](https://github.com/yuuichieguchi/Phollama/releases/latest) にも各インストーラーを添付しています:

- **macOS（Apple Silicon）**: `Phollama-v<VER>-macos-arm64.dmg`（`WKWebView`）。公式リリースは Apple Developer ID Application 証明書（Hardened Runtime 有効）で署名し、Apple Notary Service で公証・ステープル済みです。`install.sh` が DMG をマウントして `Phollama.app` を `Applications` に直接配置し、`Phollama` CLI のシンボリックリンクも作成します。メニューバーの `Phollama -> Check for Updates...` で最新リリースを確認でき、`Phollama -> About Phollama` から GitHub リンクを開けます。
- **Windows（x86-64）**: `Phollama-v<VER>-windows-x64-setup.exe`（`WebView2`、未導入時はブラウザフォールバック）。NVIDIA CUDA 12 ランタイム DLL 同梱（ドライバのみ）で自動 CPU フォールバックに対応します。`install.ps1` がインストール先をユーザー `PATH` に追加します。
- **Linux（x86-64・aarch64）**: `Phollama-v<VER>-linux-x86_64.AppImage` および `Phollama-v<VER>-linux-aarch64.AppImage`（`GTK3` + `WebKitGTK`）。NVIDIA CUDA 12 ランタイムライブラリ同梱（ドライバのみ）で自動 CPU フォールバックに対応します。`curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | PHOLLAMA_INSTALL_DESKTOP=1 sh` を実行すると x86-64 では NVIDIA CUDA / AMD ROCm HIP / Intel Arc SYCL、aarch64 では NVIDIA CUDA を自動判別して対応エンジンと AppImage を同時導入し、`AppRun` が `PATH` 上の同一バージョン `Phollama` を自動利用します。

メンテナー向けの macOS パッケージ作成手順:

```sh
# Keychain の Developer ID Application を自動検出し、APPLE_API_KEY / APPLE_API_KEY_ID / APPLE_API_ISSUER があれば公証・ステープル
./scripts/package-desktop-macos.sh --notarize

# 公式リリース（--skip-notarize 未指定時は Developer ID 署名と Apple 公証を必須チェック）
./scripts/release.sh <version> --publish
```

Apple Developer ID を持たないコントリビューターは、ローカルビルド時に `./scripts/package-desktop-macos.sh --adhoc` を指定できます。

## Apple Silicon macOS・Linux x86-64

[インストール](../../README.ja.md#インストール)のコマンドを使います。`PATH` の更新を促すメッセージが表示された場合は、Phollama を起動する前にそのコマンドを実行してください。`PHOLLAMA_VERSION` または `PHOLLAMA_INSTALL_DIR` を設定すると、取得するリリースやインストール先を変更できます。

新しいバージョンがあるかどうかは `Phollama update --check` で確認し、`Phollama update` で更新します（Apple Silicon macOS とビルド済みの Linux x86_64 CUDA で利用できます）。更新後は、起動中のサーバーを再起動して新しい実行ファイルを使ってください。

Linux x86_64 のビルド済み CUDA 12 パッケージには `libcudart.so.12`、`libcublas.so.12`、`libcublasLt.so.12` が同梱されているため、必要なのは CUDA 12 対応の NVIDIA ドライバのみです（CUDA Toolkit は不要です）。`install.sh` は実行ファイルを `${INSTALL_DIR}` に、ランタイムライブラリを同階層の `lib/phollama/` ディレクトリに配置します（`bin` 以外のディレクトリでは `${INSTALL_DIR}/lib/` に配置します）。

## Windows x86-64

[インストール](../../README.ja.md#インストール)の PowerShell コマンドを使います。NVIDIA GPU ドライバが検出され、リリースに CUDA 12 パッケージ（`phollama-windows-x86_64-cuda.zip`、ドライバのみで CUDA Toolkit 不要）が含まれている場合は、[install.ps1](../../install.ps1) が自動的にそれを選択し、そうでなければ CPU 版をインストールします。`$env:PHOLLAMA_BACKEND = 'cuda'` または `'cpu'` を設定すると明示的に指定できます。更新するときは、Phollama を終了してからインストーラーを再実行してください。

CPU 版や CUDA 版の実行ファイルをソースからビルドするには、[Windows 版のビルドとテスト](../WINDOWS.md)を参照してください。

## Linux・macOS でのソースビルド

Git、Make、CMake 3.20 以降、C++20 対応コンパイラ、libcurl の開発用ファイルを用意します。llama.cpp を含めるため、サブモジュールごとクローンします。

```sh
git clone --recursive https://github.com/yuuichieguchi/Phollama.git
cd Phollama
make -j
make test
./build/Phollama --version
```

Linux で NVIDIA CUDA 向けにビルドする場合（CUDA Toolkit が必要）は、`CUDA=1` を指定します。

```sh
make CUDA=1 -j
```

AMD ROCm/HIP、Intel Arc SYCL（Level Zero）、Vulkan のソースビルドは次の通りです。

```sh
make HIP=1 -j
make SYCL=1 -j
make VULKAN=1 -j
```

Linux 向けの補助スクリプトは `scripts/build-linux-hip.sh`、`scripts/package-linux-hip.sh`、`scripts/build-linux-sycl.sh`、`scripts/package-linux-sycl.sh`、CI ワークフローは `.github/workflows/linux-hip.yml`、`.github/workflows/linux-sycl.yml`、`.github/workflows/linux-arm64-cuda.yml` にあります。Linux では CMake 設定時に `liburing` を自動検出し、任意の `io_uring` バッチ読み込みを有効化します（未対応時は `pread` にフォールバック）。

PHOTON のみのビルドには `make photon-only` と `make test-photon-only` を使います。

## Docker

サブモジュールを含めて取得したリポジトリで、モデルを `~/.phollama/models`（または `PHOLLAMA_MODELS`）に置き、`docker compose up --build -d` を実行します。[Compose 設定](../../docker-compose.yml)はそのディレクトリを `/models` にマウントし、ホストのループバックインターフェースでポート 11435 を公開します。
