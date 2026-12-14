# Windows x86-64

The Windows package contains a native x86-64 CPU executable built with LLVM-MinGW (UCRT), llama.cpp, PHOTON and static libcurl with Schannel. Use a recent Windows 10 or 11 system. The build does not include Metal, CUDA, HIP or Vulkan. The source build and the published releases have separate availability.

## Install a published package

The v0.7.0 release shipped only a macOS executable. Check [Releases](https://github.com/yuuichieguchi/Phollama/releases) for both `phollama-windows-x86_64.zip` and `phollama-windows-x86_64.zip.sha256` on the same release. From PowerShell, run

```powershell
irm https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.ps1 | iex
```

The installer checks the SHA-256 hash and executable version before copying `Phollama.exe` to `%LOCALAPPDATA%\Phollama\bin` and adding it to your user PATH. Set `$env:PHOLLAMA_VERSION` to a release tag to select a specific version. Close the running program and rerun the installer to update.

```powershell
Phollama pull hf://Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF:Q4_K_M --out .\qwen-coder.gguf
Phollama serve .\qwen-coder.gguf --port 11435
```

Open [the Web UI](http://127.0.0.1:11435/) or run `Phollama chat` in a second terminal. Use Windows Terminal for interactive sessions.

## Build and release

Cross-compile and package the Windows x86-64 executable directly on macOS using a recursive checkout with CMake, Ninja, curl and tar:

```sh
./scripts/build-windows.sh
./scripts/package-windows.sh
```

`scripts/build-windows.sh` uses `x86_64-w64-mingw32-clang` if already on `PATH` (or under `build/win-tools/`), and otherwise downloads and SHA-256-verifies the [LLVM-MinGW UCRT toolchain](https://github.com/mstorsjo/llvm-mingw/releases/tag/20261202) automatically into the local cache.

To create a full release from macOS, run:

```sh
./scripts/release.sh <version> --publish
```

`scripts/release.sh` builds and tests the macOS arm64 binary, cross-compiles and packages the Windows x86-64 binary locally, uploads and verifies all 4 assets (`Phollama-v<version>-darwin-arm64.tar.gz`, `SHA256SUMS.txt`, `phollama-windows-x86_64.zip`, `phollama-windows-x86_64.zip.sha256`) on a draft GitHub Release, pushes `main` and the release tag atomically, and publishes the release in one step—rolling back automatically if any step fails. The macOS installer continues to use `SHA256SUMS.txt`.

### Optional manual smoke test on Windows

If you have a Windows machine available, copy the two `dist/phollama-windows-x86_64.zip*` files to `dist` in the same checkout on Windows and run `pwsh -NoProfile -File tests/windows.ps1` with port 11435 free (not required for releases). The installation test uses local release files and restores the user PATH on exit. It checks rejection of incomplete or corrupted packages, installation, version, hardware diagnostics, PHOTON model creation, local pull, Web UI, readiness and an HTTP completion.
