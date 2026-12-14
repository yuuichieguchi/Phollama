#!/usr/bin/env bash
# Cross-compile on macOS with LLVM-MinGW (UCRT), Ninja and CMake.
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
cd "$(dirname "$0")/.."

for req in cmake ninja curl tar shasum; do
    command -v "$req" >/dev/null 2>&1 || { echo "ERROR: Required tool '$req' not found on PATH." >&2; exit 1; }
done

llvm_ver="20261202"
llvm_name="llvm-mingw-${llvm_ver}-ucrt-macos-universal"
llvm_sha256="cbf33e0d169989c45f250c01e22f6db85471def1c53474a9b408419de2f2e4fa"
cache_dir="${XDG_CACHE_HOME:-$HOME/.cache}/phollama"

if ! command -v x86_64-w64-mingw32-clang >/dev/null 2>&1; then
    for cand in \
        "$PWD/build/win-tools/${llvm_name}/bin" \
        "$PWD/build/win-tools/llvm/bin" \
        "${cache_dir}/${llvm_name}/bin"; do
        if [[ -x "${cand}/x86_64-w64-mingw32-clang" ]]; then
            export PATH="${cand}:$PATH"
            break
        fi
    done
fi

if ! command -v x86_64-w64-mingw32-clang >/dev/null 2>&1; then
    mkdir -p "$cache_dir"
    llvm_archive="${cache_dir}/${llvm_name}.tar.xz"
    if [[ ! -f "$llvm_archive" ]]; then
        echo "==> Downloading ${llvm_name}.tar.xz..."
        curl -fsSL --retry 3 "https://github.com/mstorsjo/llvm-mingw/releases/download/${llvm_ver}/${llvm_name}.tar.xz" -o "${llvm_archive}.part"
        mv "${llvm_archive}.part" "$llvm_archive"
    fi
    echo "${llvm_sha256}  ${llvm_archive}" | shasum -a 256 -c -
    extract_tmp=$(mktemp -d "${cache_dir}/extract.XXXXXX")
    trap 'rm -rf "$extract_tmp"' EXIT
    tar -xf "$llvm_archive" -C "$extract_tmp"
    rm -rf "${cache_dir}/${llvm_name}"
    mv "${extract_tmp}/${llvm_name}" "${cache_dir}/${llvm_name}"
    rm -rf "$extract_tmp"
    trap - EXIT
    export PATH="${cache_dir}/${llvm_name}/bin:$PATH"
fi

command -v x86_64-w64-mingw32-clang >/dev/null 2>&1 || { echo "ERROR: x86_64-w64-mingw32-clang not found." >&2; exit 1; }

root="$PWD/build/windows"
mkdir -p "$root"
compiler_dir=$(dirname "$(command -v x86_64-w64-mingw32-clang)")
cp "$compiler_dir/../LICENSE.TXT" "$root/LICENSE-LLVM"
test -f third_party/llama.cpp/CMakeLists.txt || { echo 'Initialize the llama.cpp submodule first.' >&2; exit 1; }
toolchain=(-G Ninja -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_SYSTEM_PROCESSOR=x86_64
    -DCMAKE_C_COMPILER=x86_64-w64-mingw32-clang -DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-clang++
    -DCMAKE_RC_COMPILER=x86_64-w64-mingw32-windres -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_EXE_LINKER_FLAGS=-static -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF)
version=8.24.0
archive="$root/curl-$version.tar.xz"
cached_curl="$cache_dir/curl-$version.tar.xz"
if [[ ! -f "$archive" ]]; then
    if [[ -f "$cached_curl" ]]; then
        cp "$cached_curl" "$archive.part"
        mv "$archive.part" "$archive"
    else
        curl -fsSL --retry 3 "https://curl.se/download/curl-$version.tar.xz" -o "$archive.part"
        mv "$archive.part" "$archive"
    fi
fi
echo "fc2186817a3966cc99567da5d7284bcd5ed0538d654a634f666ebeeeebe4b174  $archive" | shasum -a 256 -c -
if [[ ! -d "$root/curl-$version" ]]; then tar -xf "$archive" -C "$root"; fi
jobs="$(sysctl -n hw.ncpu 2>/dev/null || echo 6)"
cmake -S "$root/curl-$version" -B "$root/curl-build" "${toolchain[@]}" \
    -DCMAKE_INSTALL_PREFIX="$root/deps" -DBUILD_SHARED_LIBS=OFF -DBUILD_CURL_EXE=OFF \
    -DBUILD_TESTING=OFF -DCURL_USE_SCHANNEL=ON -DCURL_USE_OPENSSL=OFF -DCURL_DISABLE_LDAP=ON \
    -DCURL_DISABLE_LDAPS=ON -DCURL_USE_LIBPSL=OFF -DCURL_USE_LIBSSH2=OFF -DCURL_ZLIB=OFF \
    -DCURL_BROTLI=OFF -DCURL_ZSTD=OFF -DUSE_NGHTTP2=OFF -DCURL_USE_LIBIDN2=OFF \
    -DCMAKE_DISABLE_FIND_PACKAGE_PkgConfig=ON -DBUILD_LIBCURL_DOCS=OFF -DBUILD_MISC_DOCS=OFF
cmake --build "$root/curl-build" --target install --parallel "$jobs"
cp "$root/curl-$version/COPYING" "$root/LICENSE-curl"
cmake -S . -B "$root/app" "${toolchain[@]}" -DCURL_DIR="$root/deps/lib/cmake/CURL" \
    -DCMAKE_PREFIX_PATH="$root/deps" -DCMAKE_REQUIRE_FIND_PACKAGE_CURL=ON
cmake --build "$root/app" --target Phollama --parallel "$jobs"
