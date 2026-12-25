#!/usr/bin/env bash
# Build portable Linux Intel Arc SYCL / Level Zero Phollama binary.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

BUILD_DIR="${PHOLLAMA_SYCL_BUILD_DIR:-build/linux-sycl}"
JOBS="${PHOLLAMA_JOBS:-$(nproc 2>/dev/null || echo 4)}"
SYCL_ARCH="${PHOLLAMA_SYCL_DEVICE_ARCH:-}"

CMAKE_ARGS=(
  -B "${BUILD_DIR}"
  -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_C_COMPILER=icx
  -DCMAKE_CXX_COMPILER=icpx
  -DPHOLLAMA_ENABLE_LLAMACPP=ON
  -DPHOLLAMA_ENABLE_CURL=ON
  -DPHOLLAMA_ENABLE_MTMD=ON
  -DPHOLLAMA_ENABLE_SYCL=ON
  -DGGML_SYCL_DNN=ON
  -DPHOLLAMA_PORTABLE_BUILD=ON
)
if [ -n "${SYCL_ARCH}" ]; then
  CMAKE_ARGS+=("-DPHOLLAMA_SYCL_DEVICE_ARCH=${SYCL_ARCH}")
fi

HAVE_CCACHE=0
if command -v ccache >/dev/null 2>&1; then
  HAVE_CCACHE=1
  export CCACHE_BASEDIR="${ROOT_DIR}"
  export CCACHE_NOHASHDIR=1
  export CCACHE_SLOPPINESS="time_macros,include_file_mtime,include_file_ctime"
  CMAKE_ARGS+=(
    -DCMAKE_C_COMPILER_LAUNCHER=ccache
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
  )
  echo "==> ccache enabled (base=${ROOT_DIR})"
fi

cmake "${CMAKE_ARGS[@]}"
cmake --build "${BUILD_DIR}" --target Phollama -j "${JOBS}"

if [ "${HAVE_CCACHE}" -eq 1 ]; then
  echo "==> ccache stats:"
  ccache -s || true
fi
echo "Built Linux SYCL binary at ${BUILD_DIR}/Phollama"
