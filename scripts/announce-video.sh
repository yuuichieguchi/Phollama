#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

CONFIG_PATH="${ROOT_DIR}/scripts/announce/v0.8.0.json"
OUT_PATH=""
FPS=""

EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: scripts/announce-video.sh [scenario.json] [options]

Render a stylized 1080p MP4 release-announcement video staged as a Human <-> AI
conversation inside Phollama's Embedded Web UI (separate from scripts/demo-video.sh).

Options:
  --config <path>   Scenario JSON (default: scripts/announce/v0.8.0.json)
  --out <path>      Output MP4 path (default: config "output" or dist/announce/...)
  --fps <int>       Frame rate override (default: config "fps" or 30)
  --no-camera       Disable dynamic pan-and-zoom camera (keep static 1.0x view)
  -h, --help        Show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --config)
            CONFIG_PATH="$2"
            shift 2
            ;;
        --out)
            OUT_PATH="$2"
            shift 2
            ;;
        --fps)
            FPS="$2"
            shift 2
            ;;
        --no-camera)
            EXTRA_ARGS+=(--no-camera)
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "ERROR: Unknown option '$1'" >&2
            usage >&2
            exit 1
            ;;
        *)
            CONFIG_PATH="$1"
            shift
            ;;
    esac
done

CMD=(node "${ROOT_DIR}/scripts/announce/render-webui-chat.mjs" --config "${CONFIG_PATH}")
if [ -n "${OUT_PATH}" ]; then
    CMD+=(--out "${OUT_PATH}")
fi
if [ -n "${FPS}" ]; then
    CMD+=(--fps "${FPS}")
fi
if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
    CMD+=("${EXTRA_ARGS[@]}")
fi

exec "${CMD[@]}"
