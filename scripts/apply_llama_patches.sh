#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${1:-$ROOT_DIR/third_party/llama.cpp}"
PATCH_FILE="${2:-$ROOT_DIR/patches/llama.cpp-mlx-native.patch}"

if [[ ! -d "$LLAMA_DIR" || ! -f "$PATCH_FILE" ]]; then
    exit 0
fi

# Already applied cleanly?
if git -C "$LLAMA_DIR" apply --reverse --check "$PATCH_FILE" >/dev/null 2>&1; then
    exit 0
fi

# Can apply cleanly onto unpatched tree?
if git -C "$LLAMA_DIR" apply --check "$PATCH_FILE" >/dev/null 2>&1; then
    echo "Phollama: applying $(basename "$PATCH_FILE") to $LLAMA_DIR"
    git -C "$LLAMA_DIR" apply "$PATCH_FILE"
    exit 0
fi

# Fallback: if mlx.metal already matches the patch and modified files already match, warn & fail cleanly
echo "ERROR: failed to verify or apply $(basename "$PATCH_FILE") in $LLAMA_DIR" >&2
exit 1
