#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

BIN_PATH="${PHOLLAMA_BIN:-${ROOT_DIR}/build/Phollama}"
MODEL_PATH="${PHOLLAMA_MODEL:-/Volumes/AI/models/manifests/registry.ollama.ai/library/qwen4/35b-a3b}"
PORT="${PHOLLAMA_DEMO_PORT:-11437}"

REC_JSON="${ROOT_DIR}/dist/demo/recording-v0.6.0.json"
MP4_OUT="${ROOT_DIR}/dist/demo/phollama-v0.6.0.mp4"
GIF_OUT="${ROOT_DIR}/dist/demo/phollama-v0.6.0.gif"
README_GIF="${ROOT_DIR}/assets/phollama-demo.gif"

RENDER_ONLY=0
if [ "${1:-}" = "--render-only" ]; then
    RENDER_ONLY=1
    if [ -n "${2:-}" ]; then
        REC_JSON="$2"
    fi
elif [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
    echo "Usage: $0 [--render-only <recording.json>]"
    exit 0
fi

mkdir -p "${ROOT_DIR}/dist/demo"

if [ "${RENDER_ONLY}" -eq 0 ]; then
    python3 "${ROOT_DIR}/scripts/demo/record.py" \
        --bin "${BIN_PATH}" \
        --model "${MODEL_PATH}" \
        --port "${PORT}" \
        --out "${REC_JSON}"
fi

node "${ROOT_DIR}/scripts/demo/render.mjs" \
    --recording "${REC_JSON}" \
    --mp4 "${MP4_OUT}" \
    --gif "${GIF_OUT}" \
    --update-readme-gif "${README_GIF}"
