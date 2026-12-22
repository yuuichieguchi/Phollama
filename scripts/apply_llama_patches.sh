#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="${1:-$ROOT_DIR/third_party/llama.cpp}"
PATCH_FILE="${2:-$ROOT_DIR/patches/llama.cpp-mlx-native.patch}"
DST_DIR="${3:-$ROOT_DIR/build/_patched_llama.cpp}"

if [[ ! -d "$SRC_DIR" || ! -f "$PATCH_FILE" ]]; then
    exit 0
fi

SRC_HEAD="nogit"
if [[ -e "$SRC_DIR/.git" ]] && git -C "$SRC_DIR" rev-parse HEAD >/dev/null 2>&1; then
    SRC_HEAD="$(git -C "$SRC_DIR" rev-parse HEAD)"
fi

if command -v shasum >/dev/null 2>&1; then
    PATCH_SHA="$(shasum -a 256 "$PATCH_FILE" | awk '{print $1}')"
elif command -v sha256sum >/dev/null 2>&1; then
    PATCH_SHA="$(sha256sum "$PATCH_FILE" | awk '{print $1}')"
else
    PATCH_SHA="$(cksum "$PATCH_FILE" | awk '{print $1}')"
fi

STAMP="${SRC_HEAD}:${PATCH_SHA}"
STAMP_FILE="$DST_DIR/.phollama_patch_stamp"

if [[ -f "$DST_DIR/CMakeLists.txt" && -f "$STAMP_FILE" ]] && [[ "$(cat "$STAMP_FILE")" == "$STAMP" ]]; then
    exit 0
fi

DST_PARENT="$(dirname "$DST_DIR")"
mkdir -p "$DST_PARENT"
TMP_DIR="${DST_DIR}.tmp.$$"
rm -rf "$TMP_DIR"
mkdir -p "$TMP_DIR"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Phollama: preparing patched llama.cpp in $DST_DIR"
if [[ "$SRC_HEAD" != "nogit" ]]; then
    git -C "$SRC_DIR" archive HEAD | tar -x -C "$TMP_DIR"
else
    rsync -a --exclude='.git' "$SRC_DIR/" "$TMP_DIR/"
fi

# Prevent git from discovering Phollama's parent .git when applying the patch outside any git tree
GIT_CEILING_DIRECTORIES="$DST_PARENT" git -C "$TMP_DIR" apply "$PATCH_FILE"

printf '%s\n' "$STAMP" > "$TMP_DIR/.phollama_patch_stamp"
rm -rf "$DST_DIR"
mv "$TMP_DIR" "$DST_DIR"
trap - EXIT
