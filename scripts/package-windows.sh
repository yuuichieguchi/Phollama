#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
cd "$(dirname "$0")/.."

command -v cmake >/dev/null 2>&1 || { echo "ERROR: cmake not found on PATH." >&2; exit 1; }

for req_file in \
    build/windows/app/Phollama.exe \
    README.md \
    LICENSE \
    third_party/llama.cpp/LICENSE \
    build/windows/LICENSE-curl \
    build/windows/LICENSE-LLVM; do
    test -f "$req_file" || { echo "ERROR: Missing required file: $req_file" >&2; exit 1; }
done

mkdir -p dist
archive=phollama-windows-x86_64.zip
out="$PWD/dist"
rm -f "$out/$archive" "$out/$archive.sha256"

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cp build/windows/app/Phollama.exe README.md LICENSE "$stage/"
cp third_party/llama.cpp/LICENSE "$stage/LICENSE-llama.cpp"
cp build/windows/LICENSE-{curl,LLVM} "$stage/"
(cd "$stage" && cmake -E tar cf "$out/$archive" --format=zip -- Phollama.exe README.md LICENSE LICENSE-llama.cpp LICENSE-curl LICENSE-LLVM)
(cd dist && cmake -E sha256sum "$archive" > "$archive.sha256")
