#!/usr/bin/env bash
# Build portable Linux Intel Arc SYCL / Level Zero Phollama binary.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

BUILD_DIR="${PHOLLAMA_SYCL_BUILD_DIR:-build/linux-sycl}"
JOBS="${PHOLLAMA_JOBS:-$(nproc 2>/dev/null || echo 4)}"
SYCL_ARCH="${PHOLLAMA_SYCL_DEVICE_ARCH:-}"

EXTRA=()
if [ -n "${SYCL_ARCH}" ]; then
  EXTRA+=("-DPHOLLAMA_SYCL_DEVICE_ARCH=${SYCL_ARCH}")
fi

cmake -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icpx \
  -DPHOLLAMA_ENABLE_LLAMACPP=ON \
  -DPHOLLAMA_ENABLE_CURL=ON \
  -DPHOLLAMA_ENABLE_MTMD=ON \
  -DPHOLLAMA_ENABLE_SYCL=ON \
  -DGGML_SYCL_DNN=ON \
  -DPHOLLAMA_PORTABLE_BUILD=ON \
  "${EXTRA[@]}"

cmake --build "${BUILD_DIR}" --target Phollama -j "${JOBS}"
echo "Built Linux SYCL binary at ${BUILD_DIR}/Phollama"
