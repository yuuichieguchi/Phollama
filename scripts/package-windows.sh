#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cp build/windows/app/Phollama.exe README.md LICENSE "$stage/"
cp third_party/llama.cpp/LICENSE "$stage/LICENSE-llama.cpp"
cp build/windows/LICENSE-{curl,LLVM} "$stage/"
archive=phollama-windows-x86_64.zip
out="$PWD/dist"
(cd "$stage" && cmake -E tar cf "$out/$archive" --format=zip -- Phollama.exe README.md LICENSE LICENSE-llama.cpp LICENSE-curl LICENSE-LLVM)
(cd dist && cmake -E sha256sum "$archive" > "$archive.sha256")
