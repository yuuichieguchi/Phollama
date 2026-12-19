#!/usr/bin/env bash
# Package portable Linux CUDA Phollama binary and bundled CUDA 12 runtime libraries.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

BUILD_DIR="${PHOLLAMA_LINUX_BUILD_DIR:-build/linux-cuda}"
ARCH_OVERRIDE=""
VERSION_ARG=""

usage() {
    cat <<'EOF'
Usage: scripts/package-linux-cuda.sh [version] [options]

Options:
  --build-dir <dir>      CMake build directory (default: build/linux-cuda)
  --arch <x86_64|aarch64> Override detected binary architecture
  -h, --help             Show this help message
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --build-dir)
            BUILD_DIR="${2:?Missing value for --build-dir}"
            shift 2
            ;;
        --arch)
            ARCH_OVERRIDE="${2:?Missing value for --arch}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "ERROR: Unknown option '$1'" >&2
            usage >&2
            exit 1
            ;;
        *)
            if [ -z "${VERSION_ARG}" ]; then
                VERSION_ARG="$1"
                shift
            else
                echo "ERROR: Unexpected argument '$1'" >&2
                usage >&2
                exit 1
            fi
            ;;
    esac
done

if [ -n "${VERSION_ARG}" ]; then
    RAW_VER="${VERSION_ARG}"
else
    RAW_VER="$(tr -d ' \t\r\n' < VERSION)"
fi
VER="${RAW_VER#v}"
TAG="v${VER}"

BIN_PATH="${BUILD_DIR}/Phollama"
LIB_DIR="${BUILD_DIR}/lib"

for req_file in \
    "${BIN_PATH}" \
    "${LIB_DIR}/libcudart.so.12" \
    "${LIB_DIR}/libcublas.so.12" \
    "${LIB_DIR}/libcublasLt.so.12" \
    README.md \
    LICENSE \
    CHANGELOG.md \
    third_party/llama.cpp/LICENSE; do
    test -s "${req_file}" || { echo "ERROR: Missing required file: ${req_file}" >&2; exit 1; }
done

ARCH="${ARCH_OVERRIDE}"
if [ -z "${ARCH}" ]; then
    FILE_INFO="$(file "${BIN_PATH}")"
    if printf '%s\n' "${FILE_INFO}" | grep -qE 'x86-64|x86_64'; then
        ARCH="x86_64"
    elif printf '%s\n' "${FILE_INFO}" | grep -qE 'ARM aarch64|aarch64'; then
        ARCH="aarch64"
    else
        echo "ERROR: Could not detect Linux binary architecture from: ${FILE_INFO}" >&2
        exit 1
    fi
fi

PKG="Phollama-${TAG}-linux-${ARCH}-cuda.tar.gz"
SUMS="${PKG}.sha256"

mkdir -p dist
rm -f "dist/${PKG}" "dist/${SUMS}"

STAGE_DIR="$(mktemp -d)"
TEST_DIR=""
cleanup() {
    rm -rf "${STAGE_DIR}"
    if [ -n "${TEST_DIR}" ]; then
        rm -rf "${TEST_DIR}"
    fi
}
trap cleanup EXIT

mkdir -p "${STAGE_DIR}/lib"
cp "${BIN_PATH}" "${STAGE_DIR}/Phollama"
chmod 755 "${STAGE_DIR}/Phollama"
cp "${LIB_DIR}/libcudart.so.12" "${STAGE_DIR}/lib/libcudart.so.12"
cp "${LIB_DIR}/libcublas.so.12" "${STAGE_DIR}/lib/libcublas.so.12"
cp "${LIB_DIR}/libcublasLt.so.12" "${STAGE_DIR}/lib/libcublasLt.so.12"
chmod 644 "${STAGE_DIR}/lib/"*.so*
cp README.md LICENSE CHANGELOG.md "${STAGE_DIR}/"
cp third_party/llama.cpp/LICENSE "${STAGE_DIR}/LICENSE-llama.cpp"

echo "==> Creating dist/${PKG}..."
tar -C "${STAGE_DIR}" -czf "dist/${PKG}" \
    Phollama \
    lib/libcudart.so.12 \
    lib/libcublas.so.12 \
    lib/libcublasLt.so.12 \
    README.md \
    LICENSE \
    CHANGELOG.md \
    LICENSE-llama.cpp

if command -v sha256sum >/dev/null 2>&1; then
    (cd dist && sha256sum "${PKG}" > "${SUMS}" && sha256sum -c "${SUMS}")
else
    (cd dist && shasum -a 256 "${PKG}" > "${SUMS}" && shasum -a 256 -c "${SUMS}")
fi

HOST_OS="$(uname -s)"
HOST_ARCH="$(uname -m)"
if [ "${HOST_OS}" = "Linux" ] && [ "${HOST_ARCH}" = "${ARCH}" ]; then
    echo "==> Verifying self-contained archive execution..."
    TEST_DIR="$(mktemp -d)"
    tar -xzf "dist/${PKG}" -C "${TEST_DIR}"
    env -u LD_LIBRARY_PATH "${TEST_DIR}/Phollama" --version
fi

echo "==> Packaged dist/${PKG} and dist/${SUMS}"
