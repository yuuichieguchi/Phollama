#!/bin/sh
set -eu

REPO="yuuichieguchi/Phollama"

OS="$(uname -s)"
ARCH="$(uname -m)"

PLATFORM=""
case "${OS}:${ARCH}" in
    Darwin:arm64)
        PLATFORM="darwin-arm64"
        ;;
    Linux:x86_64)
        PLATFORM="linux-x86_64-cuda"
        ;;
    *)
        echo "Prebuilt binaries are published for:" >&2
        echo "  - macOS Apple Silicon (Darwin arm64)" >&2
        echo "  - Linux x86_64 (NVIDIA CUDA 12)" >&2
        echo "  - Windows x86_64 (CPU) via install.ps1" >&2
        echo "Detected: ${OS} ${ARCH}. Please build from source:" >&2
        echo "  git clone --recursive https://github.com/${REPO}.git && cd Phollama && make -j" >&2
        exit 1
        ;;
esac

RAW_VER="${1:-${PHOLLAMA_VERSION:-}}"
if [ -n "$RAW_VER" ]; then
    case "$RAW_VER" in
        v*) TAG="$RAW_VER" ;;
        *)  TAG="v${RAW_VER}" ;;
    esac
else
    TAG="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
        | sed -n 's/.*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' \
        | head -n 1)"
    if [ -z "$TAG" ]; then
        echo "Error: failed to resolve latest release tag from GitHub." >&2
        exit 1
    fi
fi

PKG="Phollama-${TAG}-${PLATFORM}.tar.gz"
if [ "$PLATFORM" = "darwin-arm64" ]; then
    SUMS="SHA256SUMS.txt"
else
    SUMS="${PKG}.sha256"
fi

BASE_URL="${PHOLLAMA_DOWNLOAD_BASE_URL:-https://github.com/${REPO}/releases/download/${TAG}}"
while [ "${BASE_URL%/}" != "$BASE_URL" ]; do
    BASE_URL="${BASE_URL%/}"
done

if [ -n "${PHOLLAMA_INSTALL_DIR:-}" ]; then
    INSTALL_DIR="$PHOLLAMA_INSTALL_DIR"
elif [ -d "/usr/local/bin" ] && [ -w "/usr/local/bin" ]; then
    INSTALL_DIR="/usr/local/bin"
elif [ -d "/opt/homebrew/bin" ] && [ -w "/opt/homebrew/bin" ]; then
    INSTALL_DIR="/opt/homebrew/bin"
else
    INSTALL_DIR="${HOME}/.local/bin"
fi

while [ "${INSTALL_DIR%/}" != "$INSTALL_DIR" ] && [ "$INSTALL_DIR" != "/" ]; do
    INSTALL_DIR="${INSTALL_DIR%/}"
done

TMP_DIR="$(mktemp -d)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

echo "Installing Phollama ${TAG} (${OS} ${ARCH}, ${PLATFORM})..."
curl -fsSL "${BASE_URL}/${PKG}" -o "${TMP_DIR}/${PKG}"
curl -fsSL "${BASE_URL}/${SUMS}" -o "${TMP_DIR}/${SUMS}"

if command -v sha256sum >/dev/null 2>&1; then
    (cd "$TMP_DIR" && sha256sum -c "$SUMS")
elif command -v shasum >/dev/null 2>&1; then
    (cd "$TMP_DIR" && shasum -a 256 -c "$SUMS")
else
    echo "Error: neither sha256sum nor shasum is available to verify checksum." >&2
    exit 1
fi

tar -xzf "${TMP_DIR}/${PKG}" -C "$TMP_DIR"

mkdir -p "$INSTALL_DIR"

if [ -d "${TMP_DIR}/lib" ]; then
    case "$INSTALL_DIR" in
        /bin)  LIB_DIR="/lib/phollama" ;;
        */bin) LIB_DIR="$(dirname "$INSTALL_DIR")/lib/phollama" ;;
        *)     LIB_DIR="${INSTALL_DIR}/lib" ;;
    esac
    mkdir -p "$LIB_DIR"
    for so_file in "${TMP_DIR}/lib/"*.so*; do
        if [ -f "$so_file" ]; then
            install -m 644 "$so_file" "${LIB_DIR}/$(basename "$so_file")"
        fi
    done
    echo "Installed runtime libraries: ${LIB_DIR}"
fi

install -m 755 "${TMP_DIR}/Phollama" "${INSTALL_DIR}/Phollama"

echo "Installed: ${INSTALL_DIR}/Phollama"
"${INSTALL_DIR}/Phollama" --version

if [ "$PLATFORM" = "linux-x86_64-cuda" ] && ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "Note: nvidia-smi was not found. Install a CUDA 12 compatible NVIDIA driver for GPU acceleration."
fi

case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        echo "Add ${INSTALL_DIR} to your PATH:"
        echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
        ;;
esac
