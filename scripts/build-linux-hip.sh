#!/usr/bin/env bash
# Build portable Linux AMD ROCm/HIP Phollama binary.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

BUILD_DIR="${PHOLLAMA_HIP_BUILD_DIR:-build/linux-hip}"
JOBS="${PHOLLAMA_JOBS:-$(nproc 2>/dev/null || echo 4)}"
AMDGPU_TARGETS="${AMDGPU_TARGETS:-gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1103;gfx1151;gfx1200;gfx1201}"

CMAKE_ARGS=(
  -B "${BUILD_DIR}"
  -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
  -DPHOLLAMA_ENABLE_LLAMACPP=ON
  -DPHOLLAMA_ENABLE_CURL=ON
  -DPHOLLAMA_ENABLE_MTMD=ON
  -DPHOLLAMA_ENABLE_HIP=ON
  -DPHOLLAMA_PORTABLE_BUILD=ON
  -DCMAKE_PREFIX_PATH=/opt/rocm
  "-DAMDGPU_TARGETS=${AMDGPU_TARGETS}"
)

HAVE_CCACHE=0
if command -v ccache >/dev/null 2>&1; then
  HAVE_CCACHE=1
  export CCACHE_BASEDIR="${ROOT_DIR}"
  export CCACHE_NOHASHDIR=1
  export CCACHE_SLOPPINESS="time_macros,include_file_mtime,include_file_ctime"
  CMAKE_ARGS+=(
    -DCMAKE_C_COMPILER_LAUNCHER=ccache
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
    -DCMAKE_HIP_COMPILER_LAUNCHER=ccache
  )
  echo "==> ccache enabled (base=${ROOT_DIR})"
fi

echo "==> Configuring portable Linux HIP build in ${BUILD_DIR} (targets=${AMDGPU_TARGETS})..."
cmake "${CMAKE_ARGS[@]}"

echo "==> Building phollama_core (fail-fast C++ check, -j${JOBS})..."
cmake --build "${BUILD_DIR}" --target phollama_core -j "${JOBS}"

echo "==> Building Phollama (-j${JOBS})..."
cmake --build "${BUILD_DIR}" --target Phollama -j "${JOBS}"

if [ "${HAVE_CCACHE}" -eq 1 ]; then
  echo "==> ccache stats:"
  ccache -s || true
fi

echo "==> Checking version output..."
"${BUILD_DIR}/Phollama" --version
echo "Built Linux HIP binary at ${BUILD_DIR}/Phollama (targets: ${AMDGPU_TARGETS})"
