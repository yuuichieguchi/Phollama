# Windows x86-64

Windows x86-64 provides two prebuilt packages:

- **CUDA 12 (`phollama-windows-x86_64-cuda.zip`)**: Built with MSVC, llama.cpp CUDA 12, PHOTON, and static libcurl (Schannel). Bundles `cudart64_12.dll`, `cublas64_12.dll`, and `cublasLt64_12.dll`, so only a CUDA 12 compatible NVIDIA driver is required (no CUDA Toolkit).
- **CPU (`phollama-windows-x86_64.zip`)**: Cross-compiled on macOS with LLVM-MinGW (UCRT), llama.cpp, PHOTON, and static libcurl (Schannel).

Use a recent Windows 10 or 11 system.

## Install a published package

Published packages are attached to [Releases](https://github.com/yuuichieguchi/Phollama/releases). From PowerShell, run:

```powershell
irm https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/install.ps1 | iex
```

`install.ps1` automatically selects the CUDA 12 package when an NVIDIA GPU driver (`nvidia-smi` or `nvcuda.dll`) is detected and the release includes `phollama-windows-x86_64-cuda.zip`, otherwise it installs the CPU package. Set `$env:PHOLLAMA_BACKEND = 'cuda'` or `'cpu'` to override.

The installer checks the SHA-256 hash and executable version before copying `Phollama.exe` (and bundled CUDA DLLs for CUDA installs) to `%LOCALAPPDATA%\Phollama\bin` and adding it to your user PATH. Set `$env:PHOLLAMA_VERSION` to a release tag to select a specific version. Close the running program and rerun the installer to update.

```powershell
Phollama pull qwen2.5-coder:0.5b
Phollama serve --port 11435
```

Open [the Web UI](http://127.0.0.1:11435/) or run `Phollama chat` in a second terminal. Use Windows Terminal for interactive sessions.

## Build and release

Cross-compile and package the Windows x86-64 executable directly on macOS using a recursive checkout with CMake, Ninja, curl and tar:

```sh
./scripts/build-windows.sh
./scripts/package-windows.sh
```

`scripts/build-windows.sh` uses `x86_64-w64-mingw32-clang` if already on `PATH` (or under `build/win-tools/`), and otherwise downloads and SHA-256-verifies the [LLVM-MinGW UCRT toolchain](https://github.com/mstorsjo/llvm-mingw/releases/tag/20261202) automatically into the local cache.

### Windows x86-64 CUDA build (native Windows with MSVC + CUDA Toolkit)

From an **x64 Native Tools Command Prompt for VS 2022** with CUDA 12 Toolkit, CMake, and Ninja installed:

```powershell
pwsh -NoProfile -File scripts/build-windows-cuda.ps1
pwsh -NoProfile -File scripts/package-windows-cuda.ps1
```

This builds static libcurl (Schannel) and portable `Phollama.exe` (with `GGML_CUDA_NO_VMM=ON` so CPU-only startup still works without `nvcuda.dll`), stages `cudart64_12.dll`, `cublas64_12.dll`, and `cublasLt64_12.dll`, and writes `dist/phollama-windows-x86_64-cuda.zip` and `.sha256`.

### Full release from macOS

To create a full release from macOS, run:

```sh
./scripts/release.sh <version> --publish
```

`scripts/release.sh` builds and tests the macOS arm64 binary, cross-compiles and packages the Windows x86-64 CPU binary locally, dispatches `.github/workflows/linux-cuda.yml` and `.github/workflows/windows-cuda.yml` to build and verify the Linux and Windows CUDA 12 packages, uploads and verifies all 8 assets on a draft GitHub Release, pushes `main` and the release tag atomically, and publishes the release in one step (rolling back automatically if any step fails). Use `--skip-linux-cuda` / `--skip-windows-cuda` or `PHOLLAMA_LINUX_CUDA_DIR` / `PHOLLAMA_WINDOWS_CUDA_DIR` to override. The macOS installer continues to use `SHA256SUMS.txt`.

### Optional manual smoke test on Windows

If you have a Windows machine available, copy the two `dist/phollama-windows-x86_64.zip*` files to `dist` in the same checkout on Windows and run `pwsh -NoProfile -File tests/windows.ps1` with port 11435 free (not required for releases). The installation test uses local release files and restores the user PATH on exit. It checks rejection of incomplete or corrupted packages, installation, version, hardware diagnostics, PHOTON model creation, local pull, Web UI, readiness and an HTTP completion.
