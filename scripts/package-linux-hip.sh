#!/usr/bin/env bash
# Package portable Linux AMD ROCm/HIP Phollama archive.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

VER="$(tr -d '[:space:]' < VERSION)"
BUILD_DIR="${PHOLLAMA_HIP_BUILD_DIR:-build/linux-hip}"
OUT_DIR="dist"
STAGE="${OUT_DIR}/Phollama-v${VER}-linux-x86_64-hip"
ARCHIVE="${OUT_DIR}/Phollama-v${VER}-linux-x86_64-hip.tar.gz"

mkdir -p "${STAGE}/bin"
cp "${BUILD_DIR}/Phollama" "${STAGE}/bin/Phollama"
chmod +x "${STAGE}/bin/Phollama"
tar -C "${OUT_DIR}" -czf "${ARCHIVE}" "Phollama-v${VER}-linux-x86_64-hip"
rm -rf "${STAGE}"
sha256sum "${ARCHIVE}" > "${ARCHIVE}.sha256" 2>/dev/null || shasum -a 256 "${ARCHIVE}" > "${ARCHIVE}.sha256"
echo "Packaged ${ARCHIVE}"
