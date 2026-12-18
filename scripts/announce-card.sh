#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

CONFIG_PATH=""
OUT_GIF=""
OUT_MP4=""
FPS=""
DURATION=""
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: scripts/announce-card.sh [card.json] [options]

Render a reusable, JSON-driven 864x1080 release-summary card GIF (plus companion MP4)
for X / SNS release announcements (separate from scripts/demo-video.sh).

Example for future updates (with v0.8.2 baseline comparison pre-seeded):
  cp scripts/announce/card-template.json scripts/announce/card-v0.8.3.json
  ./scripts/announce-card.sh scripts/announce/card-v0.8.3.json

Options:
  --config <path>     Card JSON config (default: latest scripts/announce/card-v*.json)
  --out-gif <path>    Output GIF path (default: config "outputGif")
  --out-mp4 <path>    Output MP4 path (default: config "outputMp4")
  --fps <int>         Frame rate override (default: config "fps" or 20)
  --duration <sec>    Duration override in seconds (default: config "durationSec" or 11.0)
  --no-mp4            Skip companion MP4 output
  -h, --help          Show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --config)
            CONFIG_PATH="$2"
            shift 2
            ;;
        --out-gif)
            OUT_GIF="$2"
            shift 2
            ;;
        --out-mp4)
            OUT_MP4="$2"
            shift 2
            ;;
        --fps)
            FPS="$2"
            shift 2
            ;;
        --duration)
            DURATION="$2"
            shift 2
            ;;
        --no-mp4)
            EXTRA_ARGS+=(--no-mp4)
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

CMD=(node "${ROOT_DIR}/scripts/announce/render-release-card.mjs")
if [ -n "${CONFIG_PATH}" ]; then
    CMD+=(--config "${CONFIG_PATH}")
fi
if [ -n "${OUT_GIF}" ]; then
    CMD+=(--out-gif "${OUT_GIF}")
fi
if [ -n "${OUT_MP4}" ]; then
    CMD+=(--out-mp4 "${OUT_MP4}")
fi
if [ -n "${FPS}" ]; then
    CMD+=(--fps "${FPS}")
fi
if [ -n "${DURATION}" ]; then
    CMD+=(--duration "${DURATION}")
fi
if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
    CMD+=("${EXTRA_ARGS[@]}")
fi

exec "${CMD[@]}"
