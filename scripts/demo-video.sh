#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

DEFAULT_VER="0.6.0"
if [ -f "${ROOT_DIR}/VERSION" ]; then
    DEFAULT_VER="$(tr -d ' \t\r\n' < "${ROOT_DIR}/VERSION")"
    DEFAULT_VER="${DEFAULT_VER#v}"
fi

VER="${DEFAULT_VER}"
CONFIG_PATH="${ROOT_DIR}/scripts/demo/config.json"
BIN_PATH="${PHOLLAMA_BIN:-${ROOT_DIR}/build/Phollama}"
LEFT_BIN_PATH="${PHOLLAMA_LEFT_BIN:-}"
MODEL_PATH="${PHOLLAMA_MODEL:-}"
EXTRA_MODELS=()
MODEL_LABEL=""
PORT="${PHOLLAMA_DEMO_PORT:-11437}"
MODE="tui"
SERVE_ARGS=""
COMPARE_SERVE_ARGS=""
COMPARE_LEFT_LABEL=""
COMPARE_RIGHT_LABEL=""
FUSION_TOUR=0
COMPUTER_USE_TOUR=0
REMOTE_TOUR=0
REMOTE_NAME="${PHOLLAMA_DEMO_REMOTE_NAME:-colab-linux}"
REMOTE_HOST="${PHOLLAMA_DEMO_REMOTE_HOST:-colab-host}"
REMOTE_SSH_CONFIG="${PHOLLAMA_DEMO_SSH_CONFIG:-/tmp/phollama_colab_ssh_config}"
PROMPTS=()
RENDER_ONLY=0
CUSTOM_REC_JSON=""
NO_README_GIF=0
NO_SUMMARY=0
DISABLE_TOOLS=0

usage() {
    cat <<'EOF'
Usage: scripts/demo-video.sh [options]

Record a 1.0x real-time split-pane Phollama (serve --tui + chat) session and render
1080p MP4 (for X/SNS announcements) + palette-optimized README GIF.

Options:
  --mode <tui|webui>         Demo mode: tui (default) or webui (Embedded Web UI)
  --webui                    Alias for --mode webui
  --version <ver>            Version label (default: contents of VERSION)
  --config <path>            Config JSON (default: scripts/demo/config.json)
  --bin <path>               Phollama binary (default: ./build/Phollama or $PHOLLAMA_BIN)
  --left-bin <path>          Left-side Phollama binary for side-by-side comparison (optional)
  --model <path>             Model path/manifest override (or $PHOLLAMA_MODEL)
  --extra-model <path>       Additional model path to register (repeatable, e.g. for --fusion-tour)
  --model-label <str>        Display model name in titlebar & summary card
  --port <port>              Server port (default: 11437 or $PHOLLAMA_DEMO_PORT)
  --serve-args "<args>"      Extra serve flags override (e.g. "--fast --moe-quant q2_k")
  --fusion-tour              Record 5-mode Embedded Web UI Model Fusion Studio tour (1.0x real-time)
  --computer-use-tour        Record 4-scene Embedded Web UI Computer Use walkthrough (1.0x real-time)
  --remote-tour              Record 4-scene Remote SSH detached session walkthrough (1.0x real-time)
  --remote-name <name>       Remote host display alias for --remote-tour (default: colab-linux)
  --remote-host <host>       Remote SSH target for --remote-tour (default: colab-host)
  --ssh-config <path>        SSH config file path for --remote-tour
  --compare-serve-args "<s>" Record side-by-side Web UI comparison (left flags vs --serve-args right flags)
  --compare-left-label <s>   Left pane label for side-by-side Web UI comparison
  --compare-right-label <s>  Right pane label for side-by-side Web UI comparison
  --prompt <text>            Prompt to type (repeatable; overrides config prompts)
  --render-only [<json>]     Re-render MP4/GIF from existing recording JSON without recording
  --no-readme-gif            Write MP4/GIF to dist/demo/ only (do not overwrite assets/phollama-demo.gif)
  --no-summary               Omit trailing benchmark summary card
  --disable-tools            Disable all Web UI tools before recording (avoids ~1k-tok tool schema prefill)
  -h, --help                 Show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --mode)
            MODE="$2"
            shift 2
            ;;
        --webui)
            MODE="webui"
            shift
            ;;
        --version)
            VER="${2#v}"
            shift 2
            ;;
        --config)
            CONFIG_PATH="$2"
            shift 2
            ;;
        --bin)
            BIN_PATH="$2"
            shift 2
            ;;
        --left-bin)
            LEFT_BIN_PATH="$2"
            shift 2
            ;;
        --model)
            MODEL_PATH="$2"
            shift 2
            ;;
        --extra-model)
            EXTRA_MODELS+=("$2")
            shift 2
            ;;
        --model-label)
            MODEL_LABEL="$2"
            shift 2
            ;;
        --port)
            PORT="$2"
            shift 2
            ;;
        --serve-args)
            SERVE_ARGS="$2"
            shift 2
            ;;
        --fusion-tour)
            FUSION_TOUR=1
            MODE="webui"
            shift
            ;;
        --computer-use-tour)
            COMPUTER_USE_TOUR=1
            MODE="webui"
            shift
            ;;
        --remote-tour)
            REMOTE_TOUR=1
            MODE="webui"
            shift
            ;;
        --remote-name)
            REMOTE_NAME="$2"
            shift 2
            ;;
        --remote-host)
            REMOTE_HOST="$2"
            shift 2
            ;;
        --ssh-config)
            REMOTE_SSH_CONFIG="$2"
            shift 2
            ;;
        --compare-serve-args)
            COMPARE_SERVE_ARGS="$2"
            shift 2
            ;;
        --compare-left-label)
            COMPARE_LEFT_LABEL="$2"
            shift 2
            ;;
        --compare-right-label)
            COMPARE_RIGHT_LABEL="$2"
            shift 2
            ;;
        --prompt)
            PROMPTS+=("$2")
            shift 2
            ;;
        --render-only)
            RENDER_ONLY=1
            if [ $# -gt 1 ] && [[ "$2" != -* ]]; then
                CUSTOM_REC_JSON="$2"
                shift 2
            else
                shift
            fi
            ;;
        --no-readme-gif)
            NO_README_GIF=1
            shift
            ;;
        --no-summary)
            NO_SUMMARY=1
            shift
            ;;
        --disable-tools)
            DISABLE_TOOLS=1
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

if [ "${MODE}" = "webui" ]; then
    if [ "${FUSION_TOUR}" -eq 1 ]; then
        REC_JSON="${CUSTOM_REC_JSON:-${ROOT_DIR}/dist/demo/recording-v${VER}-fusion-webui.json}"
        FRAMES_DIR="${ROOT_DIR}/dist/demo/frames-v${VER}-fusion-webui"
        MP4_OUT="${ROOT_DIR}/dist/demo/phollama-v${VER}-fusion-webui.mp4"
        GIF_OUT="${ROOT_DIR}/dist/demo/phollama-v${VER}-fusion-webui.gif"
    elif [ "${COMPUTER_USE_TOUR}" -eq 1 ]; then
        REC_JSON="${CUSTOM_REC_JSON:-${ROOT_DIR}/dist/demo/recording-v${VER}-computer-use-webui.json}"
        FRAMES_DIR="${ROOT_DIR}/dist/demo/frames-v${VER}-computer-use-webui"
        MP4_OUT="${ROOT_DIR}/dist/demo/phollama-v${VER}-computer-use-webui.mp4"
        GIF_OUT="${ROOT_DIR}/dist/demo/phollama-v${VER}-computer-use-webui.gif"
    elif [ "${REMOTE_TOUR}" -eq 1 ]; then
        REC_JSON="${CUSTOM_REC_JSON:-${ROOT_DIR}/dist/demo/recording-v${VER}-remote-webui.json}"
        FRAMES_DIR="${ROOT_DIR}/dist/demo/frames-v${VER}-remote-webui"
        MP4_OUT="${ROOT_DIR}/dist/demo/phollama-v${VER}-remote-webui.mp4"
        GIF_OUT="${ROOT_DIR}/dist/demo/phollama-v${VER}-remote-webui.gif"
    else
        REC_JSON="${CUSTOM_REC_JSON:-${ROOT_DIR}/dist/demo/recording-v${VER}-webui.json}"
        FRAMES_DIR="${ROOT_DIR}/dist/demo/frames-v${VER}-webui"
        MP4_OUT="${ROOT_DIR}/dist/demo/phollama-v${VER}-webui.mp4"
        GIF_OUT="${ROOT_DIR}/dist/demo/phollama-v${VER}-webui.gif"
    fi
    README_GIF="${ROOT_DIR}/assets/phollama-demo.gif"

    mkdir -p "${ROOT_DIR}/dist/demo"

    WEBUI_CMD=(
        node "${ROOT_DIR}/scripts/demo/webui.mjs"
        --config "${CONFIG_PATH}"
        --bin "${BIN_PATH}"
        --port "${PORT}"
        --version "${VER}"
        --out "${REC_JSON}"
        --frames-dir "${FRAMES_DIR}"
        --mp4 "${MP4_OUT}"
        --gif "${GIF_OUT}"
    )
    if [ -n "${LEFT_BIN_PATH}" ]; then
        WEBUI_CMD+=(--left-bin "${LEFT_BIN_PATH}")
    fi
    if [ -n "${MODEL_PATH}" ]; then
        WEBUI_CMD+=(--model "${MODEL_PATH}")
    fi
    if [ "${#EXTRA_MODELS[@]}" -gt 0 ]; then
        for em in "${EXTRA_MODELS[@]}"; do
            WEBUI_CMD+=(--extra-model "${em}")
        done
    fi
    if [ -n "${MODEL_LABEL}" ]; then
        WEBUI_CMD+=(--model-label "${MODEL_LABEL}")
    fi
    if [ -n "${SERVE_ARGS}" ]; then
        WEBUI_CMD+=(--serve-args "${SERVE_ARGS}")
    fi
    if [ "${FUSION_TOUR}" -eq 1 ]; then
        WEBUI_CMD+=(--fusion-tour)
    fi
    if [ "${COMPUTER_USE_TOUR}" -eq 1 ]; then
        WEBUI_CMD+=(--computer-use-tour)
    fi
    if [ "${REMOTE_TOUR}" -eq 1 ]; then
        WEBUI_CMD+=(--remote-tour --remote-name "${REMOTE_NAME}" --remote-host "${REMOTE_HOST}" --ssh-config "${REMOTE_SSH_CONFIG}")
    fi
    if [ -n "${COMPARE_SERVE_ARGS}" ]; then
        WEBUI_CMD+=(--compare-serve-args "${COMPARE_SERVE_ARGS}")
    fi
    if [ -n "${COMPARE_LEFT_LABEL}" ]; then
        WEBUI_CMD+=(--compare-left-label "${COMPARE_LEFT_LABEL}")
    fi
    if [ -n "${COMPARE_RIGHT_LABEL}" ]; then
        WEBUI_CMD+=(--compare-right-label "${COMPARE_RIGHT_LABEL}")
    fi
    if [ "${RENDER_ONLY}" -eq 1 ]; then
        WEBUI_CMD+=(--render-only)
    fi
    if [ "${NO_README_GIF}" -eq 0 ]; then
        WEBUI_CMD+=(--update-readme-gif "${README_GIF}")
    fi
    if [ "${NO_SUMMARY}" -eq 1 ]; then
        WEBUI_CMD+=(--no-summary)
    fi
    if [ "${DISABLE_TOOLS}" -eq 1 ]; then
        WEBUI_CMD+=(--disable-tools)
    fi

    "${WEBUI_CMD[@]}"
    exit 0
fi

if [ "${MODE}" != "tui" ]; then
    echo "ERROR: Unknown --mode '${MODE}' (expected tui or webui)" >&2
    exit 1
fi

REC_JSON="${CUSTOM_REC_JSON:-${ROOT_DIR}/dist/demo/recording-v${VER}.json}"
MP4_OUT="${ROOT_DIR}/dist/demo/phollama-v${VER}.mp4"
GIF_OUT="${ROOT_DIR}/dist/demo/phollama-v${VER}.gif"
README_GIF="${ROOT_DIR}/assets/phollama-demo.gif"

mkdir -p "${ROOT_DIR}/dist/demo"

if [ "${RENDER_ONLY}" -eq 0 ]; then
    REC_CMD=(
        python3 "${ROOT_DIR}/scripts/demo/record.py"
        --config "${CONFIG_PATH}"
        --bin "${BIN_PATH}"
        --port "${PORT}"
        --version "${VER}"
        --out "${REC_JSON}"
    )
    if [ -n "${MODEL_PATH}" ]; then
        REC_CMD+=(--model "${MODEL_PATH}")
    fi
    if [ -n "${MODEL_LABEL}" ]; then
        REC_CMD+=(--model-label "${MODEL_LABEL}")
    fi
    if [ -n "${SERVE_ARGS}" ]; then
        REC_CMD+=(--serve-args "${SERVE_ARGS}")
    fi
    if [ "${#PROMPTS[@]}" -gt 0 ]; then
        for p in "${PROMPTS[@]}"; do
            REC_CMD+=(--prompt "${p}")
        done
    fi
    "${REC_CMD[@]}"
fi

RENDER_CMD=(
    node "${ROOT_DIR}/scripts/demo/render.mjs"
    --recording "${REC_JSON}"
    --config "${CONFIG_PATH}"
    --version "${VER}"
    --mp4 "${MP4_OUT}"
    --gif "${GIF_OUT}"
)
if [ "${NO_README_GIF}" -eq 0 ]; then
    RENDER_CMD+=(--update-readme-gif "${README_GIF}")
fi
if [ "${NO_SUMMARY}" -eq 1 ]; then
    RENDER_CMD+=(--no-summary)
fi

"${RENDER_CMD[@]}"
