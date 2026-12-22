#!/usr/bin/env bash
# Package portable Linux aarch64 CUDA Phollama archive (flat layout matching package-linux-cuda.sh).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

RAW_VER="${1:-$(tr -d ' \t\r\n' < VERSION)}"
VER="${RAW_VER#v}"
TAG="v${VER}"
BUILD_DIR="${PHOLLAMA_ARM64_CUDA_BUILD_DIR:-build/linux-arm64-cuda}"
BIN_PATH="${BUILD_DIR}/Phollama"
PKG="Phollama-${TAG}-linux-aarch64-cuda.tar.gz"
SUMS="${PKG}.sha256"

for req_file in "${BIN_PATH}" LICENSE CHANGELOG.md third_party/llama.cpp/LICENSE; do
    test -s "${req_file}" || { echo "ERROR: Missing required file: ${req_file}" >&2; exit 1; }
done

mkdir -p dist
rm -f "dist/${PKG}" "dist/${SUMS}"

STAGE_DIR="$(mktemp -d)"
cleanup() { rm -rf "${STAGE_DIR}"; }
trap cleanup EXIT

cp "${BIN_PATH}" "${STAGE_DIR}/Phollama"
chmod 755 "${STAGE_DIR}/Phollama"
cp LICENSE CHANGELOG.md "${STAGE_DIR}/"
cp third_party/llama.cpp/LICENSE "${STAGE_DIR}/LICENSE-llama.cpp"

ENTRIES=(Phollama LICENSE CHANGELOG.md LICENSE-llama.cpp)
if [ -d "${BUILD_DIR}/lib" ] && ls "${BUILD_DIR}/lib/"*.so* >/dev/null 2>&1; then
    mkdir -p "${STAGE_DIR}/lib"
    cp -a "${BUILD_DIR}/lib/"*.so* "${STAGE_DIR}/lib/"
    ENTRIES+=(lib)
fi

tar -C "${STAGE_DIR}" -czf "dist/${PKG}" "${ENTRIES[@]}"
if command -v sha256sum >/dev/null 2>&1; then
    (cd dist && sha256sum "${PKG}" > "${SUMS}" && sha256sum -c "${SUMS}")
else
    (cd dist && shasum -a 256 "${PKG}" > "${SUMS}" && shasum -a 256 -c "${SUMS}")
fi
echo "Packaged dist/${PKG}"
