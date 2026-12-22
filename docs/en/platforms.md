[English](platforms.md) · [日本語](../ja/platforms.md) · [简体中文](../zh-CN/platforms.md) | [README](../../README.md) | [Docs Index](README.md)

# Updating and other platforms

## Desktop App

Use the [Installation](../../README.md#installation) command with `PHOLLAMA_INSTALL_DESKTOP=1` (macOS / Linux) or `$env:PHOLLAMA_INSTALL_DESKTOP='1'` (Windows) to install the Desktop App together with `Phollama` CLI on `PATH`. For offline or manual downloads, installers are also attached to [GitHub Releases](https://github.com/yuuichieguchi/Phollama/releases/latest):

- **macOS (Apple Silicon)**: `Phollama-v<VER>-macos-arm64.dmg` (`WKWebView`). Official releases are signed with an Apple Developer ID Application certificate (hardened runtime) and notarized/stapled by Apple Notary Service. `install.sh` mounts the DMG, installs `Phollama.app` directly into `Applications`, and links `Phollama` CLI into your bin directory. Use `Phollama -> Check for Updates...` in the menu bar to check for newer releases, and `Phollama -> About Phollama` for the GitHub link.
- **Windows (x86-64)**: `Phollama-v<VER>-windows-x64-setup.exe` (`WebView2` with browser fallback). Built with NVIDIA CUDA 12 runtime DLLs (driver-only) and automatic CPU fallback. `install.ps1` adds the installed directory to your user `PATH` so `Phollama` CLI works in terminals.
- **Linux (x86-64 & aarch64)**: `Phollama-v<VER>-linux-x86_64.AppImage` and `Phollama-v<VER>-linux-aarch64.AppImage` (`GTK3` + `WebKitGTK`). Built with NVIDIA CUDA 12 runtime libraries (driver-only) and automatic CPU fallback. Running `curl -fsSL https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.sh | PHOLLAMA_INSTALL_DESKTOP=1 sh` auto-detects NVIDIA CUDA / AMD ROCm HIP / Intel Arc SYCL (on x86-64) or NVIDIA CUDA (on aarch64), installs the matching host engine, and installs the AppImage (whose `AppRun` automatically prefers a matching host `Phollama` binary on `PATH`).

For maintainers packaging macOS releases:

```sh
# Auto-detects Developer ID Application in Keychain and notarizes when APPLE_API_KEY, APPLE_API_KEY_ID, and APPLE_API_ISSUER are set
./scripts/package-desktop-macos.sh --notarize

# Full release publish (enforces Developer ID signing and notarization unless --skip-notarize is passed)
./scripts/release.sh <version> --publish
```

Contributors without an Apple Developer ID can pass `--adhoc` to `./scripts/package-desktop-macos.sh` for local packaging.

## Apple Silicon macOS & Linux x86-64

Use the [Installation](../../README.md#installation) command. If it prints an instruction to update `PATH`, run that command before starting Phollama. Set `PHOLLAMA_VERSION` or `PHOLLAMA_INSTALL_DIR` to override the release or installation directory.

Run `Phollama update --check` to check for a new version and `Phollama update` to install it (supported on Apple Silicon macOS and prebuilt Linux x86_64 CUDA). Restart running servers to use the new executable.

On Linux x86_64, the prebuilt CUDA 12 archive bundles `libcudart.so.12`, `libcublas.so.12`, and `libcublasLt.so.12`, so only a CUDA 12 compatible NVIDIA driver is required (no CUDA Toolkit). `install.sh` places the binary in `${INSTALL_DIR}` and the runtime libraries in the sibling `lib/phollama/` directory (or `${INSTALL_DIR}/lib/` for non-`bin` directories).

## Windows x86-64

Use the [Installation](../../README.md#installation) PowerShell command. When an NVIDIA GPU driver is detected and the release includes the CUDA 12 package (`phollama-windows-x86_64-cuda.zip`, driver-only, no CUDA Toolkit required), `install.ps1` selects it automatically; otherwise it installs the CPU package. Set `$env:PHOLLAMA_BACKEND = 'cuda'` or `'cpu'` to override, and close Phollama before rerunning the installer to update.

See [Windows build and testing](../WINDOWS.md) to build CPU or CUDA executables from source.

## Linux and macOS source builds

Install Git, Make, CMake 3.20 or newer, a C++20 compiler and the libcurl development files. Clone with submodules to include llama.cpp.

```sh
git clone --recursive https://github.com/yuuichieguchi/Phollama.git
cd Phollama
make -j
make test
./build/Phollama --version
```

For NVIDIA CUDA builds on Linux (requires CUDA Toolkit), pass `CUDA=1`:

```sh
make CUDA=1 -j
```

For AMD ROCm/HIP, Intel Arc SYCL (Level Zero), or Vulkan builds from source:

```sh
make HIP=1 -j
make SYCL=1 -j
make VULKAN=1 -j
```

Packaged Linux helper scripts are available in `scripts/build-linux-hip.sh`, `scripts/package-linux-hip.sh`, `scripts/build-linux-sycl.sh`, and `scripts/package-linux-sycl.sh`, alongside CI workflows in `.github/workflows/linux-hip.yml`, `.github/workflows/linux-sycl.yml`, and `.github/workflows/linux-arm64-cuda.yml`. On Linux, `liburing` is detected automatically at CMake configure time to enable optional `io_uring` batched file reads (with `pread` fallback).

For a PHOTON-only build, use `make photon-only` and `make test-photon-only`.

## Docker

From a recursive checkout, put models in `~/.phollama/models` (or set `PHOLLAMA_MODELS`) and run `docker compose up --build -d`. The [Compose configuration](../../docker-compose.yml) mounts that directory at `/models` and publishes port 11435 on the host loopback interface.
