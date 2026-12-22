#!/usr/bin/env bash
# Build portable Linux AMD ROCm/HIP Phollama binary.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

BUILD_DIR="${PHOLLAMA_HIP_BUILD_DIR:-build/linux-hip}"
JOBS="${PHOLLAMA_JOBS:-$(nproc 2>/dev/null || echo 4)}"
AMDGPU_TARGETS="${AMDGPU_TARGETS:-gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1103;gfx1151;gfx1200;gfx1201}"

cmake -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPHOLLAMA_ENABLE_LLAMACPP=ON \
  -DPHOLLAMA_ENABLE_CURL=ON \
  -DPHOLLAMA_ENABLE_MTMD=ON \
  -DPHOLLAMA_ENABLE_HIP=ON \
  -DPHOLLAMA_PORTABLE_BUILD=ON \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DAMDGPU_TARGETS="${AMDGPU_TARGETS}"

cmake --build "${BUILD_DIR}" --target Phollama -j "${JOBS}"
echo "Built Linux HIP binary at ${BUILD_DIR}/Phollama (targets: ${AMDGPU_TARGETS})"
