#!/usr/bin/env bash
# Cross-compile on macOS with LLVM-MinGW (UCRT), Ninja and CMake.
set -euo pipefail
cd "$(dirname "$0")/.."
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
if [[ ! -f "$archive" ]]; then
    curl -fsSL --retry 3 "https://curl.se/download/curl-$version.tar.xz" -o "$archive.part"
    mv "$archive.part" "$archive"
fi
echo "fc2186817a3966cc99567da5d7284bcd5ed0538d654a634f666ebeeeebe4b174  $archive" | shasum -a 256 -c -
if [[ ! -d "$root/curl-$version" ]]; then tar -xf "$archive" -C "$root"; fi
cmake -S "$root/curl-$version" -B "$root/curl-build" "${toolchain[@]}" \
    -DCMAKE_INSTALL_PREFIX="$root/deps" -DBUILD_SHARED_LIBS=OFF -DBUILD_CURL_EXE=OFF \
    -DBUILD_TESTING=OFF -DCURL_USE_SCHANNEL=ON -DCURL_USE_OPENSSL=OFF -DCURL_DISABLE_LDAP=ON \
    -DCURL_DISABLE_LDAPS=ON -DCURL_USE_LIBPSL=OFF -DCURL_USE_LIBSSH2=OFF -DCURL_ZLIB=OFF \
    -DCURL_BROTLI=OFF -DCURL_ZSTD=OFF -DUSE_NGHTTP2=OFF -DCURL_USE_LIBIDN2=OFF \
    -DCMAKE_DISABLE_FIND_PACKAGE_PkgConfig=ON -DBUILD_LIBCURL_DOCS=OFF -DBUILD_MISC_DOCS=OFF
cmake --build "$root/curl-build" --target install --parallel 6
cp "$root/curl-$version/COPYING" "$root/LICENSE-curl"
cmake -S . -B "$root/app" "${toolchain[@]}" -DCURL_DIR="$root/deps/lib/cmake/CURL" \
    -DCMAKE_PREFIX_PATH="$root/deps" -DCMAKE_REQUIRE_FIND_PACKAGE_CURL=ON
cmake --build "$root/app" --target Phollama --parallel 6
