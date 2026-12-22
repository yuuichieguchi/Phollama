#!/bin/sh
set -eu

REPO="yuuichieguchi/Phollama"

OS="$(uname -s)"
ARCH="$(uname -m)"
REQ_BACKEND="${PHOLLAMA_BACKEND:-auto}"
REQ_DESKTOP="${PHOLLAMA_INSTALL_DESKTOP:-0}"
SYS_PCI_DIR="${PHOLLAMA_SYS_PCI_DIR:-/sys/bus/pci/devices}"
DEV_DIR="${PHOLLAMA_DEV_DIR:-/dev}"

detect_linux_x86_64_backend() {
    case "$REQ_BACKEND" in
        cuda|hip|sycl)
            printf '%s\n' "$REQ_BACKEND"
            return 0
            ;;
        auto) ;;
        *)
            echo "Error: invalid PHOLLAMA_BACKEND '${REQ_BACKEND}' (expected auto, cuda, hip, or sycl)." >&2
            return 1
            ;;
    esac

    if command -v nvidia-smi >/dev/null 2>&1 || [ -e "${DEV_DIR}/nvidia0" ]; then
        printf 'cuda\n'
        return 0
    fi
    if command -v rocminfo >/dev/null 2>&1 || command -v rocm-smi >/dev/null 2>&1 || [ -e "${DEV_DIR}/kfd" ]; then
        printf 'hip\n'
        return 0
    fi
    if command -v sycl-ls >/dev/null 2>&1; then
        printf 'sycl\n'
        return 0
    fi

    if [ -d "$SYS_PCI_DIR" ]; then
        for vfile in "${SYS_PCI_DIR}"/*/vendor; do
            [ -r "$vfile" ] || continue
            vendor="$(cat "$vfile" 2>/dev/null || true)"
            case "$vendor" in
                0x10de|0x10DE) printf 'cuda\n'; return 0 ;;
                0x1002) printf 'hip\n'; return 0 ;;
                0x8086)
                    cfile="$(dirname "$vfile")/class"
                    cls="$(cat "$cfile" 2>/dev/null || true)"
                    case "$cls" in
                        0x0300*|0x0302*|0x0380*) printf 'sycl\n'; return 0 ;;
                    esac
                    ;;
            esac
        done
    fi

    # Default fallback on Linux x86_64
    printf 'cuda\n'
}

PLATFORM=""
BACKEND=""
case "${OS}:${ARCH}" in
    Darwin:arm64)
        PLATFORM="darwin-arm64"
        BACKEND="metal"
        ;;
    Linux:x86_64)
        BACKEND="$(detect_linux_x86_64_backend)"
        PLATFORM="linux-x86_64-${BACKEND}"
        ;;
    Linux:aarch64|Linux:arm64)
        PLATFORM="linux-aarch64-cuda"
        BACKEND="cuda"
        ;;
    *)
        echo "Prebuilt binaries are published for:" >&2
        echo "  - macOS Apple Silicon (Darwin arm64, Metal)" >&2
        echo "  - Linux x86_64 (NVIDIA CUDA 12, AMD ROCm HIP, Intel Arc SYCL)" >&2
        echo "  - Linux aarch64 (NVIDIA CUDA 12)" >&2
        echo "  - Windows x86_64 (CPU/CUDA) via install.ps1" >&2
        echo "Detected: ${OS} ${ARCH}. Please build from source:" >&2
        echo "  git clone --recursive https://github.com/${REPO}.git && cd Phollama && make -j" >&2
        exit 1
        ;;
esac

if [ "${PHOLLAMA_DRY_RUN:-0}" = "1" ]; then
    printf 'PLATFORM=%s\nBACKEND=%s\nDESKTOP=%s\n' "$PLATFORM" "$BACKEND" "$REQ_DESKTOP"
    exit 0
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

BASE_URL="${PHOLLAMA_DOWNLOAD_BASE_URL:-https://github.com/${REPO}/releases/download/${TAG}}"
while [ "${BASE_URL%/}" != "$BASE_URL" ]; do
    BASE_URL="${BASE_URL%/}"
done

TMP_DIR="$(mktemp -d)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

verify_checksum() {
    sums_file="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        (cd "$TMP_DIR" && sha256sum -c "$sums_file")
    elif command -v shasum >/dev/null 2>&1; then
        (cd "$TMP_DIR" && shasum -a 256 -c "$sums_file")
    else
        echo "Error: neither sha256sum nor shasum is available to verify checksum." >&2
        exit 1
    fi
}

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

if [ "$REQ_DESKTOP" = "1" ] && [ "${OS}:${ARCH}" = "Darwin:arm64" ]; then
    PKG="Phollama-${TAG}-macos-arm64.dmg"
    SUMS="${PKG}.sha256"
    echo "Downloading Phollama Desktop ${TAG} (${PKG})..."
    curl -fsSL "${BASE_URL}/${PKG}" -o "${TMP_DIR}/${PKG}"
    curl -fsSL "${BASE_URL}/${SUMS}" -o "${TMP_DIR}/${SUMS}"
    verify_checksum "$SUMS"

    if [ -n "${PHOLLAMA_DESKTOP_OUT:-}" ]; then
        mkdir -p "$(dirname "$PHOLLAMA_DESKTOP_OUT")"
        cp "${TMP_DIR}/${PKG}" "$PHOLLAMA_DESKTOP_OUT"
        echo "Saved Desktop installer: ${PHOLLAMA_DESKTOP_OUT}"
        exit 0
    fi

    APPS_DIR="/Applications"
    if [ ! -w "$APPS_DIR" ]; then
        APPS_DIR="${HOME}/Applications"
        mkdir -p "$APPS_DIR"
    fi
    MNT_DIR="${TMP_DIR}/mnt"
    mkdir -p "$MNT_DIR"
    hdiutil attach "${TMP_DIR}/${PKG}" -nobrowse -readonly -mountpoint "$MNT_DIR" >/dev/null
    rm -rf "${APPS_DIR}/Phollama.app"
    ditto "${MNT_DIR}/Phollama.app" "${APPS_DIR}/Phollama.app"
    hdiutil detach "$MNT_DIR" >/dev/null 2>&1 || hdiutil detach -force "$MNT_DIR" >/dev/null 2>&1 || true

    mkdir -p "$INSTALL_DIR"
    ln -sf "${APPS_DIR}/Phollama.app/Contents/MacOS/Phollama" "${INSTALL_DIR}/Phollama"
    echo "Installed Phollama Desktop: ${APPS_DIR}/Phollama.app"
    echo "Linked CLI: ${INSTALL_DIR}/Phollama -> ${APPS_DIR}/Phollama.app/Contents/MacOS/Phollama"
    case ":${PATH}:" in
        *":${INSTALL_DIR}:"*) ;;
        *)
            echo "Add ${INSTALL_DIR} to your PATH:"
            echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
            ;;
    esac
    exit 0
fi

APPIMG_ARCH=""
if [ "$REQ_DESKTOP" = "1" ]; then
    case "${OS}:${ARCH}" in
        Linux:x86_64) APPIMG_ARCH="x86_64" ;;
        Linux:aarch64|Linux:arm64) APPIMG_ARCH="aarch64" ;;
        *)
            echo "Error: Desktop App installer not available for ${OS} ${ARCH}." >&2
            exit 1
            ;;
    esac
fi

PKG="Phollama-${TAG}-${PLATFORM}.tar.gz"
if [ "$PLATFORM" = "darwin-arm64" ]; then
    SUMS="SHA256SUMS.txt"
else
    SUMS="${PKG}.sha256"
fi

echo "Installing Phollama ${TAG} (${OS} ${ARCH}, ${PLATFORM})..."
curl -fsSL "${BASE_URL}/${PKG}" -o "${TMP_DIR}/${PKG}"
curl -fsSL "${BASE_URL}/${SUMS}" -o "${TMP_DIR}/${SUMS}"
verify_checksum "$SUMS"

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

if [ "$REQ_DESKTOP" = "1" ] && [ -n "$APPIMG_ARCH" ]; then
    APPIMG="Phollama-${TAG}-linux-${APPIMG_ARCH}.AppImage"
    APPIMG_SUMS="${APPIMG}.sha256"
    DEST="${PHOLLAMA_DESKTOP_OUT:-${INSTALL_DIR}/${APPIMG}}"
    echo "Downloading Phollama Desktop ${TAG} (${APPIMG})..."
    curl -fsSL "${BASE_URL}/${APPIMG}" -o "${TMP_DIR}/${APPIMG}"
    curl -fsSL "${BASE_URL}/${APPIMG_SUMS}" -o "${TMP_DIR}/${APPIMG_SUMS}"
    verify_checksum "$APPIMG_SUMS"
    mkdir -p "$(dirname "$DEST")"
    install -m 755 "${TMP_DIR}/${APPIMG}" "$DEST"
    ln -sf "$DEST" "${INSTALL_DIR}/PhollamaDesktop"
    echo "Installed Phollama Desktop: ${DEST}"
    echo "Run 'PhollamaDesktop' (automatically uses your installed ${BACKEND} engine at ${INSTALL_DIR}/Phollama)."
fi

if [ "$BACKEND" = "cuda" ] && ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "Note: nvidia-smi was not found. Install a CUDA 12 compatible NVIDIA driver for GPU acceleration."
elif [ "$BACKEND" = "hip" ] && ! command -v rocminfo >/dev/null 2>&1 && ! command -v rocm-smi >/dev/null 2>&1; then
    echo "Note: ROCm tools were not found. Install AMD ROCm 6.x drivers for GPU acceleration."
elif [ "$BACKEND" = "sycl" ] && ! command -v sycl-ls >/dev/null 2>&1; then
    echo "Note: sycl-ls was not found. Install Intel Level Zero / oneAPI runtime for Arc GPU acceleration."
fi

case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        echo "Add ${INSTALL_DIR} to your PATH:"
        echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
        ;;
esac
