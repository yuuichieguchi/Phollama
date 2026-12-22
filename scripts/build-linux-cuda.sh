#!/usr/bin/env bash
# Build portable Linux CUDA Phollama binary (native Linux or via Docker on macOS).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

DOCKER_MODE=0
DOCKER_ARCH="amd64"
CUDA_IMAGE="${PHOLLAMA_CUDA_IMAGE:-nvidia/cuda:12.8.1-devel-ubuntu22.04}"
BUILD_DIR="${PHOLLAMA_LINUX_BUILD_DIR:-build/linux-cuda}"
JOBS=""
CUDA_ARCHS="${PHOLLAMA_CUDA_ARCHITECTURES:-}"
SKIP_TESTS=0
BUILD_DESKTOP="${PHOLLAMA_BUILD_DESKTOP:-OFF}"

usage() {
    cat <<'EOF'
Usage: scripts/build-linux-cuda.sh [options]

Options:
  --docker               Run the build inside a Docker container
  --arch <amd64|arm64>   Target Docker platform architecture (default: amd64)
  --image <image>        CUDA devel Docker image (default: nvidia/cuda:12.8.1-devel-ubuntu22.04)
  --build-dir <dir>      CMake build directory (default: build/linux-cuda)
  --jobs <N>             Parallel build jobs (default: nproc on Linux, 3 in Docker)
  --cuda-archs <archs>   Override CMAKE_CUDA_ARCHITECTURES (default: portable ggml-cuda set)
  --skip-tests           Skip running test_all after building
  -h, --help             Show this help message
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --docker)
            DOCKER_MODE=1
            shift
            ;;
        --arch)
            DOCKER_ARCH="${2:?Missing value for --arch}"
            shift 2
            ;;
        --image)
            CUDA_IMAGE="${2:?Missing value for --image}"
            shift 2
            ;;
        --build-dir)
            BUILD_DIR="${2:?Missing value for --build-dir}"
            shift 2
            ;;
        --jobs)
            JOBS="${2:?Missing value for --jobs}"
            shift 2
            ;;
        --cuda-archs)
            CUDA_ARCHS="${2:?Missing value for --cuda-archs}"
            shift 2
            ;;
        --skip-tests)
            SKIP_TESTS=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option '$1'" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [ "${DOCKER_MODE}" -eq 1 ]; then
    command -v docker >/dev/null 2>&1 || { echo "ERROR: docker not found on PATH." >&2; exit 1; }
    case "${DOCKER_ARCH}" in
        amd64|arm64) ;;
        *) echo "ERROR: Invalid --arch '${DOCKER_ARCH}' (expected amd64 or arm64)." >&2; exit 1 ;;
    esac
    if [ -z "${JOBS}" ]; then
        JOBS=3
    fi

    INNER_ARGS=("--build-dir" "${BUILD_DIR}" "--jobs" "${JOBS}")
    if [ -n "${CUDA_ARCHS}" ]; then
        INNER_ARGS+=("--cuda-archs" "${CUDA_ARCHS}")
    fi
    if [ "${SKIP_TESTS}" -eq 1 ]; then
        INNER_ARGS+=("--skip-tests")
    fi

    echo "==> Running Linux CUDA build in Docker (${CUDA_IMAGE}, linux/${DOCKER_ARCH}, -j${JOBS})..."
    docker run --rm \
        --platform "linux/${DOCKER_ARCH}" \
        -v "${ROOT_DIR}:/src" \
        -w /src \
        "${CUDA_IMAGE}" \
        bash -lc '
            set -euo pipefail
            export DEBIAN_FRONTEND=noninteractive
            apt-get update -qq
            apt-get install -y --no-install-recommends \
                build-essential cmake ninja-build git libcurl4-openssl-dev file binutils ca-certificates python3 >/dev/null
            git config --global --add safe.directory "*"
            ./scripts/build-linux-cuda.sh "$@"
        ' _ "${INNER_ARGS[@]}"
    exit 0
fi

if [ "$(uname -s)" != "Linux" ]; then
    echo "ERROR: Native CUDA build requires Linux (pass --docker to build in a container)." >&2
    exit 1
fi

for req in cmake ninja file readelf; do
    command -v "${req}" >/dev/null 2>&1 || { echo "ERROR: Required tool '${req}' not found on PATH." >&2; exit 1; }
done

test -f third_party/llama.cpp/CMakeLists.txt || {
    echo "ERROR: third_party/llama.cpp submodule is not initialized." >&2
    exit 1
}

CUDA_ROOT="${CUDA_HOME:-${CUDA_PATH:-/usr/local/cuda}}"
CUDA_LIB_DIR=""
for cand in "${CUDA_ROOT}/lib64" "${CUDA_ROOT}/lib" "${CUDA_ROOT}/targets/x86_64-linux/lib" "${CUDA_ROOT}/targets/sbsa-linux/lib"; do
    if [ -e "${cand}/libcudart.so.12" ] && [ -e "${cand}/libcublas.so.12" ] && [ -e "${cand}/libcublasLt.so.12" ]; then
        CUDA_LIB_DIR="${cand}"
        break
    fi
done
if [ -z "${CUDA_LIB_DIR}" ]; then
    echo "ERROR: Could not find CUDA 12 runtime libraries (libcudart.so.12, libcublas.so.12, libcublasLt.so.12)." >&2
    exit 1
fi

if [ -z "${JOBS}" ]; then
    JOBS="$(nproc 2>/dev/null || echo 4)"
fi

if [ -z "${CUDA_ARCHS}" ]; then
    CUDA_VER_RAW="$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p' | head -n 1 || true)"
    CUDA_MAJOR="${CUDA_VER_RAW%%.*}"
    CUDA_MINOR="${CUDA_VER_RAW#*.}"
    if [ -n "${CUDA_MAJOR}" ] && [ -n "${CUDA_MINOR}" ] && \
       { [ "${CUDA_MAJOR}" -gt 12 ] || { [ "${CUDA_MAJOR}" -eq 12 ] && [ "${CUDA_MINOR}" -ge 8 ]; }; }; then
        CUDA_ARCHS="75-virtual;80-virtual;86-real;89-real;120a-real"
    else
        CUDA_ARCHS="75-virtual;80-virtual;86-real;89-real"
    fi
fi

CMAKE_ARGS=(
    -B "${BUILD_DIR}"
    -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    -DPHOLLAMA_ENABLE_LLAMACPP=ON
    -DPHOLLAMA_ENABLE_CURL=ON
    -DPHOLLAMA_ENABLE_CUDA=ON
    -DPHOLLAMA_PORTABLE_BUILD=ON
    "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS}"
)
if [ "${BUILD_DESKTOP}" = "ON" ]; then
    CMAKE_ARGS+=(-DPHOLLAMA_BUILD_DESKTOP=ON)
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
        -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
    )
    echo "==> ccache enabled (base=${ROOT_DIR})"
fi

echo "==> Configuring portable Linux CUDA build in ${BUILD_DIR} (archs=${CUDA_ARCHS})..."
cmake "${CMAKE_ARGS[@]}"

echo "==> Building phollama_core and llama (fail-fast C++ check, -j${JOBS})..."
cmake --build "${BUILD_DIR}" --target phollama_core llama -j "${JOBS}"

echo "==> Building Phollama and phollama_tests (-j${JOBS})..."
cmake --build "${BUILD_DIR}" --target Phollama phollama_tests -j "${JOBS}"

if [ "${HAVE_CCACHE}" -eq 1 ]; then
    echo "==> ccache stats:"
    ccache -s || true
fi

BIN_PATH="${BUILD_DIR}/Phollama"
TEST_PATH="${BUILD_DIR}/test_all"
LIB_OUT="${BUILD_DIR}/lib"

echo "==> Staging bundled CUDA 12 runtime libraries from ${CUDA_LIB_DIR}..."
rm -rf "${LIB_OUT}"
mkdir -p "${LIB_OUT}"
cp -L "${CUDA_LIB_DIR}/libcudart.so.12" "${LIB_OUT}/libcudart.so.12"
cp -L "${CUDA_LIB_DIR}/libcublas.so.12" "${LIB_OUT}/libcublas.so.12"
cp -L "${CUDA_LIB_DIR}/libcublasLt.so.12" "${LIB_OUT}/libcublasLt.so.12"
chmod 644 "${LIB_OUT}/"*.so*

echo "==> Verifying ELF dynamic dependencies and RPATH..."
READELF_OUT="$(readelf -d "${BIN_PATH}")"
printf '%s\n' "${READELF_OUT}" | grep -E "NEEDED|RPATH|RUNPATH" || true

if printf '%s\n' "${READELF_OUT}" | grep -qE "NEEDED.*libcuda\.so\.1"; then
    echo "ERROR: ${BIN_PATH} must not have a direct DT_NEEDED dependency on libcuda.so.1." >&2
    exit 1
fi
if printf '%s\n' "${READELF_OUT}" | grep -qE "NEEDED.*libicuuc\.so"; then
    echo "ERROR: ${BIN_PATH} must not have a direct DT_NEEDED dependency on libicuuc.so." >&2
    exit 1
fi
if printf '%s\n' "${READELF_OUT}" | grep -qE "NEEDED.*libnccl\.so"; then
    echo "ERROR: ${BIN_PATH} must not have a direct DT_NEEDED dependency on libnccl.so." >&2
    exit 1
fi
if ! printf '%s\n' "${READELF_OUT}" | grep -qE "(RPATH|RUNPATH).*\\\$ORIGIN/lib"; then
    echo "ERROR: ${BIN_PATH} is missing \$ORIGIN/lib in RPATH/RUNPATH." >&2
    exit 1
fi

echo "==> Checking version output with LD_LIBRARY_PATH unset..."
env -u LD_LIBRARY_PATH "${BIN_PATH}" --version

if [ "${SKIP_TESTS}" -eq 0 ]; then
    echo "==> Running full test suite with LD_LIBRARY_PATH unset..."
    env -u LD_LIBRARY_PATH "${TEST_PATH}" "${BIN_PATH}"
fi

echo "==> Linux CUDA build complete: ${BIN_PATH}"
