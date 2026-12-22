[English](../en/platforms.md) · [日本語](../ja/platforms.md) · [简体中文](platforms.md) | [README](../../README.zh-CN.md) | [文档索引](README.md)

# 更新与其他平台

## Desktop App

安装 Desktop App 时，请使用[安装](../../README.zh-CN.md#安装)中的命令并传入 `PHOLLAMA_INSTALL_DESKTOP=1`（macOS / Linux）或 `$env:PHOLLAMA_INSTALL_DESKTOP='1'`（Windows）；三个平台均会同时将 `Phollama` CLI 加入 `PATH`。如需离线或手动下载，各安装包也会附带在 [GitHub Releases](https://github.com/yuuichieguchi/Phollama/releases/latest)：

- **macOS（Apple Silicon）**：`Phollama-v<VER>-macos-arm64.dmg`（`WKWebView`）。官方版本使用 Apple Developer ID Application 证书（启用 Hardened Runtime）签名，并经过 Apple Notary Service 公证与票据装订（staple）。`install.sh` 会自动挂载 DMG 并将 `Phollama.app` 安装到 `Applications`，同时创建 `Phollama` CLI 软链接。可通过菜单栏 `Phollama -> Check for Updates...` 检查更新，通过 `Phollama -> About Phollama` 打开 GitHub 链接。
- **Windows（x86-64）**：`Phollama-v<VER>-windows-x64-setup.exe`（`WebView2`，未安装时回退到浏览器）。内置 NVIDIA CUDA 12 运行时 DLL（仅需驱动）并支持自动回退到 CPU。`install.ps1` 会将安装目录添加到用户 `PATH`。
- **Linux（x86-64 与 aarch64）**：`Phollama-v<VER>-linux-x86_64.AppImage` 与 `Phollama-v<VER>-linux-aarch64.AppImage`（`GTK3` + `WebKitGTK`）。内置 NVIDIA CUDA 12 运行时库（仅需驱动）并支持自动回退到 CPU。运行 `curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | PHOLLAMA_INSTALL_DESKTOP=1 sh` 会在 x86-64 上自动检测 NVIDIA CUDA / AMD ROCm HIP / Intel Arc SYCL（或在 aarch64 上选择 NVIDIA CUDA），同时安装对应宿主引擎与 AppImage（`AppRun` 会自动优先调用 `PATH` 中同版本的 `Phollama`）。

维护者打包 macOS 发布版本：

```sh
# 自动检测钥匙串中的 Developer ID Application；配置 APPLE_API_KEY / APPLE_API_KEY_ID / APPLE_API_ISSUER 时自动公证并装订
./scripts/package-desktop-macos.sh --notarize

# 正式发布（除非显式传入 --skip-notarize，否则强制校验 Developer ID 签名与 Apple 公证）
./scripts/release.sh <version> --publish
```

没有 Apple Developer ID 的贡献者在本地打包时可使用 `./scripts/package-desktop-macos.sh --adhoc`。

## Apple Silicon macOS 与 Linux x86-64

使用[安装](../../README.zh-CN.md#安装)中的命令。如果安装程序提示需要更新 `PATH`，请在启动 Phollama 之前先执行它给出的命令。设置 `PHOLLAMA_VERSION` 或 `PHOLLAMA_INSTALL_DIR` 可覆盖要安装的版本或安装目录。

运行 `Phollama update --check` 检查新版本，运行 `Phollama update` 进行安装（支持 Apple Silicon macOS 和预编译的 Linux x86_64 CUDA 版）。请重启正在运行的服务器以使用新的可执行文件。

在 Linux x86_64 上，预编译的 CUDA 12 压缩包已内置 `libcudart.so.12`、`libcublas.so.12` 和 `libcublasLt.so.12`，因此只需要兼容 CUDA 12 的 NVIDIA 驱动（无需 CUDA Toolkit）。`install.sh` 会将可执行文件放入 `${INSTALL_DIR}`，并将运行时库放入同级的 `lib/phollama/` 目录（对于非 `bin` 目录，则放入 `${INSTALL_DIR}/lib/`）。

## Windows x86-64

使用[安装](../../README.zh-CN.md#安装)中的 PowerShell 命令。检测到 NVIDIA GPU 驱动且发布包含 CUDA 12 包（`phollama-windows-x86_64-cuda.zip`，仅需驱动，无需 CUDA Toolkit）时，[install.ps1](../../install.ps1) 会自动选择该包，否则安装 CPU 版本。可设置 `$env:PHOLLAMA_BACKEND = 'cuda'` 或 `'cpu'` 来手动指定。更新时请先关闭 Phollama，再重新运行安装程序。

如需从源码构建 CPU 或 CUDA 可执行文件，请参见 [Windows 构建与测试](../WINDOWS.md)。

## Linux 与 macOS 源码构建

请先安装 Git、Make、CMake 3.20 或更高版本、支持 C++20 的编译器和 libcurl 开发文件。克隆时需包含子模块，以获取 llama.cpp。

```sh
git clone --recursive https://github.com/yuuichieguchi/Phollama.git
cd Phollama
make -j
make test
./build/Phollama --version
```

在 Linux 上构建 NVIDIA CUDA 版本（需要 CUDA Toolkit）时，请传入 `CUDA=1`：

```sh
make CUDA=1 -j
```

AMD ROCm/HIP、Intel Arc SYCL（Level Zero）与 Vulkan 源码构建：

```sh
make HIP=1 -j
make SYCL=1 -j
make VULKAN=1 -j
```

Linux 打包与构建脚本位于 `scripts/build-linux-hip.sh`、`scripts/package-linux-hip.sh`、`scripts/build-linux-sycl.sh` 和 `scripts/package-linux-sycl.sh`，CI 工作流位于 `.github/workflows/linux-hip.yml`、`.github/workflows/linux-sycl.yml` 和 `.github/workflows/linux-arm64-cuda.yml`。在 Linux 上，CMake 配置阶段会自动检测 `liburing`，以启用可选的 `io_uring` 批量文件读取（不可用时回退到 `pread`）。

如需仅构建 PHOTON，请使用 `make photon-only` 和 `make test-photon-only`。

## Docker

在包含子模块的仓库中，将模型放入 `~/.phollama/models`（或设置 `PHOLLAMA_MODELS`），然后运行 `docker compose up --build -d`。[Compose 配置](../../docker-compose.yml)会将该目录挂载到 `/models`，并在主机的回环接口上发布 11435 端口。
