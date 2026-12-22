#!/usr/bin/env bash
# Package native macOS arm64 Phollama.app and Phollama-v<VER>-macos-arm64.dmg (+ .sha256).
# Supports Developer ID Application signing, hardened runtime, Apple notarization,
# stapling, and Gatekeeper verification (auto-detected from Keychain and env vars).
#
# Usage:
#   ./scripts/package-desktop-macos.sh [--notarize | --no-notarize] [--adhoc] [--export-signed-cli <path>]
#
# Environment variables:
#   PHOLLAMA_SIGN_IDENTITY / SIGN_IDENTITY  Developer ID identity (auto-detected if unset)
#   APPLE_API_KEY                           Path to App Store Connect .p8 API key file
#   APPLE_API_KEY_ID                        App Store Connect API Key ID
#   APPLE_API_ISSUER                        App Store Connect API Issuer ID
#   PHOLLAMA_BUILD_DIR                      CMake build directory (default: build)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

NOTARIZE_MODE="auto"
FORCE_ADHOC=0
EXPORT_CLI_PATH=""

while [ $# -gt 0 ]; do
    case "$1" in
        --notarize)
            NOTARIZE_MODE="always"
            shift
            ;;
        --no-notarize)
            NOTARIZE_MODE="never"
            shift
            ;;
        --adhoc)
            FORCE_ADHOC=1
            shift
            ;;
        --export-signed-cli)
            if [ $# -lt 2 ] || [ -z "$2" ]; then
                echo "ERROR: --export-signed-cli requires a destination path." >&2
                exit 1
            fi
            EXPORT_CLI_PATH="$2"
            shift 2
            ;;
        *)
            echo "ERROR: Unknown option '$1'" >&2
            echo "Usage: $0 [--notarize | --no-notarize] [--adhoc] [--export-signed-cli <path>]" >&2
            exit 1
            ;;
    esac
done

if [ "${FORCE_ADHOC}" -eq 1 ] && [ "${NOTARIZE_MODE}" = "always" ]; then
    echo "ERROR: --adhoc and --notarize cannot be combined." >&2
    exit 1
fi

VER="$(tr -d ' \t\r\n' < VERSION)"
TAG="v${VER}"
BUILD_DIR="${PHOLLAMA_BUILD_DIR:-build}"
OUT_DIR="dist"
STAGE_DIR="${OUT_DIR}/desktop-macos-stage"
APP_BUNDLE="${STAGE_DIR}/Phollama.app"
APP_ZIP="${OUT_DIR}/Phollama-${TAG}-macos-arm64-notarize.zip"
DMG_NAME="Phollama-${TAG}-macos-arm64.dmg"
DMG_PATH="${OUT_DIR}/${DMG_NAME}"
SUMS_PATH="${DMG_PATH}.sha256"
ENTITLEMENTS="desktop/packaging/macos/Phollama.entitlements"
VERIFY_MNT=""

cleanup() {
    local rc=$?
    set +e
    if [ -n "${VERIFY_MNT}" ] && [ -d "${VERIFY_MNT}" ]; then
        hdiutil detach "${VERIFY_MNT}" >/dev/null 2>&1 || hdiutil detach -force "${VERIFY_MNT}" >/dev/null 2>&1 || true
        rmdir "${VERIFY_MNT}" >/dev/null 2>&1 || true
    fi
    rm -f "${APP_ZIP}"
    rm -rf "${STAGE_DIR}"
    exit "${rc}"
}
trap cleanup EXIT

test -x "${BUILD_DIR}/Phollama" || { echo "ERROR: ${BUILD_DIR}/Phollama missing (build first)." >&2; exit 1; }
test -d "${BUILD_DIR}/PhollamaDesktop.app" || { echo "ERROR: ${BUILD_DIR}/PhollamaDesktop.app missing (build with -DPHOLLAMA_BUILD_DESKTOP=ON)." >&2; exit 1; }
test -f "${ENTITLEMENTS}" || { echo "ERROR: ${ENTITLEMENTS} missing." >&2; exit 1; }

# Resolve code signing identity.
SIGN_IDENTITY="${PHOLLAMA_SIGN_IDENTITY:-${SIGN_IDENTITY:-}}"
if [ "${FORCE_ADHOC}" -eq 1 ]; then
    SIGN_IDENTITY="-"
elif [ -z "${SIGN_IDENTITY}" ]; then
    DETECTED_ID="$(security find-identity -v -p codesigning 2>/dev/null | sed -n 's/.*"\(Developer ID Application: [^"]*\)".*/\1/p' | head -n 1 || true)"
    if [ -n "${DETECTED_ID}" ]; then
        SIGN_IDENTITY="${DETECTED_ID}"
    fi
fi

if [ -z "${SIGN_IDENTITY}" ]; then
    if [ "${NOTARIZE_MODE}" = "always" ]; then
        echo "ERROR: No Developer ID Application identity found in Keychain (required for --notarize)." >&2
        exit 1
    fi
    echo "WARNING: No Developer ID Application identity found; falling back to ad-hoc signing." >&2
    SIGN_IDENTITY="-"
fi

# Resolve notarization mode.
HAVE_NOTARY_CREDS=0
if [ -n "${APPLE_API_KEY:-}" ] && [ -n "${APPLE_API_KEY_ID:-}" ] && [ -n "${APPLE_API_ISSUER:-}" ]; then
    if [ -f "${APPLE_API_KEY}" ]; then
        HAVE_NOTARY_CREDS=1
    fi
fi

DO_NOTARIZE=0
case "${NOTARIZE_MODE}" in
    always)
        if [ "${SIGN_IDENTITY}" = "-" ]; then
            echo "ERROR: Cannot notarize an ad-hoc signed app." >&2
            exit 1
        fi
        : "${APPLE_API_KEY:?APPLE_API_KEY is not set (required for --notarize)}"
        : "${APPLE_API_KEY_ID:?APPLE_API_KEY_ID is not set (required for --notarize)}"
        : "${APPLE_API_ISSUER:?APPLE_API_ISSUER is not set (required for --notarize)}"
        if [ ! -f "${APPLE_API_KEY}" ]; then
            echo "ERROR: APPLE_API_KEY file not found: ${APPLE_API_KEY}" >&2
            exit 1
        fi
        DO_NOTARIZE=1
        ;;
    never)
        DO_NOTARIZE=0
        ;;
    auto)
        if [ "${SIGN_IDENTITY}" != "-" ] && [ "${HAVE_NOTARY_CREDS}" -eq 1 ]; then
            DO_NOTARIZE=1
        fi
        ;;
esac

echo "==> Signing identity: ${SIGN_IDENTITY}"
echo "==> Notarization enabled: $([ "${DO_NOTARIZE}" -eq 1 ] && echo "yes" || echo "no")"

python3 desktop/assets/generate_icons.py desktop/assets

rm -rf "${STAGE_DIR}" "${APP_ZIP}" "${DMG_PATH}" "${SUMS_PATH}"
mkdir -p "${STAGE_DIR}"
cp -R "${BUILD_DIR}/PhollamaDesktop.app" "${APP_BUNDLE}"
mkdir -p "${APP_BUNDLE}/Contents/MacOS" "${APP_BUNDLE}/Contents/Resources"
rm -f "${APP_BUNDLE}/Contents/MacOS/Phollama"
cp "${BUILD_DIR}/Phollama" "${APP_BUNDLE}/Contents/MacOS/Phollama"
chmod 755 "${APP_BUNDLE}/Contents/MacOS/Phollama" "${APP_BUNDLE}/Contents/MacOS/PhollamaDesktop"
if [ -f desktop/assets/phollama.icns ]; then
    cp desktop/assets/phollama.icns "${APP_BUNDLE}/Contents/Resources/phollama.icns"
fi
cp LICENSE CHANGELOG.md "${APP_BUNDLE}/Contents/Resources/"

# Clear extended attributes (FinderInfo/quarantine) before signing.
xattr -cr "${APP_BUNDLE}"

# Inside-out code signing (never use --deep when signing).
if [ "${SIGN_IDENTITY}" != "-" ]; then
    echo "==> Signing inner Phollama CLI binary (hardened runtime)..."
    codesign --force --sign "${SIGN_IDENTITY}" --timestamp --options runtime \
        "${APP_BUNDLE}/Contents/MacOS/Phollama"

    echo "==> Signing outer Phollama.app bundle (hardened runtime + entitlements)..."
    codesign --force --sign "${SIGN_IDENTITY}" --timestamp --options runtime \
        --entitlements "${ENTITLEMENTS}" "${APP_BUNDLE}"
else
    echo "==> Ad-hoc signing inner Phollama CLI binary..."
    codesign --force --sign - "${APP_BUNDLE}/Contents/MacOS/Phollama"
    echo "==> Ad-hoc signing outer Phollama.app bundle..."
    codesign --force --sign - "${APP_BUNDLE}"
fi

echo "==> Verifying Phollama.app code signature..."
codesign --verify --deep --strict --verbose=2 "${APP_BUNDLE}"

if [ "${DO_NOTARIZE}" -eq 1 ]; then
    echo "==> Creating notarization archive ${APP_ZIP}..."
    ditto -c -k --keepParent "${APP_BUNDLE}" "${APP_ZIP}"

    echo "==> Submitting Phollama.app to Apple Notary Service..."
    xcrun notarytool submit "${APP_ZIP}" \
        --key "${APPLE_API_KEY}" \
        --key-id "${APPLE_API_KEY_ID}" \
        --issuer "${APPLE_API_ISSUER}" \
        --wait
    rm -f "${APP_ZIP}"

    echo "==> Stapling and validating Phollama.app..."
    xcrun stapler staple "${APP_BUNDLE}"
    codesign --verify --deep --strict "${APP_BUNDLE}"
    xcrun stapler validate "${APP_BUNDLE}"
    spctl --assess --type exec --verbose=4 "${APP_BUNDLE}"
fi

if [ -n "${EXPORT_CLI_PATH}" ]; then
    mkdir -p "$(dirname "${EXPORT_CLI_PATH}")"
    rm -f "${EXPORT_CLI_PATH}"
    cp -p "${APP_BUNDLE}/Contents/MacOS/Phollama" "${EXPORT_CLI_PATH}"
    echo "==> Exported signed CLI binary to ${EXPORT_CLI_PATH}"
fi

ln -s /Applications "${STAGE_DIR}/Applications"

echo "==> Creating ${DMG_PATH}..."
hdiutil create -volname "Phollama ${TAG}" -srcfolder "${STAGE_DIR}" -ov -format UDZO "${DMG_PATH}" >/dev/null

if [ "${SIGN_IDENTITY}" != "-" ]; then
    echo "==> Signing ${DMG_PATH}..."
    codesign --force --sign "${SIGN_IDENTITY}" --timestamp "${DMG_PATH}"
    codesign --verify --verbose=2 "${DMG_PATH}"
fi

if [ "${DO_NOTARIZE}" -eq 1 ]; then
    echo "==> Submitting ${DMG_PATH} to Apple Notary Service..."
    xcrun notarytool submit "${DMG_PATH}" \
        --key "${APPLE_API_KEY}" \
        --key-id "${APPLE_API_KEY_ID}" \
        --issuer "${APPLE_API_ISSUER}" \
        --wait

    echo "==> Stapling and validating ${DMG_PATH}..."
    xcrun stapler staple "${DMG_PATH}"
    xcrun stapler validate "${DMG_PATH}"
    spctl --assess --type open --context context:primary-signature --verbose=4 "${DMG_PATH}"

    VERIFY_MNT="$(mktemp -d "${TMPDIR:-/tmp}/phollama-dmg-verify.XXXXXX")"
    echo "==> Verifying Phollama.app inside stapled DMG..."
    hdiutil attach "${DMG_PATH}" -nobrowse -readonly -mountpoint "${VERIFY_MNT}" >/dev/null
    codesign --verify --deep --strict "${VERIFY_MNT}/Phollama.app"
    xcrun stapler validate "${VERIFY_MNT}/Phollama.app"
    spctl --assess --type exec --verbose=4 "${VERIFY_MNT}/Phollama.app"
    hdiutil detach "${VERIFY_MNT}" >/dev/null
    rmdir "${VERIFY_MNT}" >/dev/null 2>&1 || true
    VERIFY_MNT=""
fi

rm -rf "${STAGE_DIR}"

(cd "${OUT_DIR}" && shasum -a 256 "${DMG_NAME}" > "${DMG_NAME}.sha256" && shasum -a 256 -c "${DMG_NAME}.sha256")
echo "Packaged ${DMG_PATH}"
