#!/bin/sh
set -eu

REPO="yuuichieguchi/Phollama"

OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "$OS" != "Darwin" ] || [ "$ARCH" != "arm64" ]; then
    echo "Prebuilt binaries are currently published for macOS Apple Silicon (Darwin arm64)." >&2
    echo "Detected: ${OS} ${ARCH}. Please build from source:" >&2
    echo "  git clone --recursive https://github.com/${REPO}.git && cd Phollama && make -j" >&2
    exit 1
fi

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

PKG="Phollama-${TAG}-darwin-arm64.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"

if [ -n "${PHOLLAMA_INSTALL_DIR:-}" ]; then
    INSTALL_DIR="$PHOLLAMA_INSTALL_DIR"
elif [ -d "/usr/local/bin" ] && [ -w "/usr/local/bin" ]; then
    INSTALL_DIR="/usr/local/bin"
elif [ -d "/opt/homebrew/bin" ] && [ -w "/opt/homebrew/bin" ]; then
    INSTALL_DIR="/opt/homebrew/bin"
else
    INSTALL_DIR="${HOME}/.local/bin"
fi

TMP_DIR="$(mktemp -d)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

echo "Installing Phollama ${TAG} (${OS} ${ARCH})..."
curl -fsSL "${BASE_URL}/${PKG}" -o "${TMP_DIR}/${PKG}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"

(cd "$TMP_DIR" && shasum -a 256 -c SHA256SUMS.txt)
tar -xzf "${TMP_DIR}/${PKG}" -C "$TMP_DIR"

mkdir -p "$INSTALL_DIR"
install -m 755 "${TMP_DIR}/Phollama" "${INSTALL_DIR}/Phollama"

echo "Installed: ${INSTALL_DIR}/Phollama"
"${INSTALL_DIR}/Phollama" --version

case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        echo "Add ${INSTALL_DIR} to your PATH:"
        echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
        ;;
esac
