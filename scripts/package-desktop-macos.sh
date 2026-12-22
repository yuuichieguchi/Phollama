#!/usr/bin/env bash
# Package native macOS arm64 Phollama.app and Phollama-v<VER>-macos-arm64.dmg (+ .sha256).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

VER="$(tr -d ' \t\r\n' < VERSION)"
TAG="v${VER}"
BUILD_DIR="${PHOLLAMA_BUILD_DIR:-build}"
OUT_DIR="dist"
STAGE_DIR="${OUT_DIR}/desktop-macos-stage"
APP_BUNDLE="${STAGE_DIR}/Phollama.app"
DMG_NAME="Phollama-${TAG}-macos-arm64.dmg"
DMG_PATH="${OUT_DIR}/${DMG_NAME}"
SUMS_PATH="${DMG_PATH}.sha256"

test -x "${BUILD_DIR}/Phollama" || { echo "ERROR: ${BUILD_DIR}/Phollama missing (build first)." >&2; exit 1; }
test -d "${BUILD_DIR}/PhollamaDesktop.app" || { echo "ERROR: ${BUILD_DIR}/PhollamaDesktop.app missing (build with -DPHOLLAMA_BUILD_DESKTOP=ON)." >&2; exit 1; }

python3 desktop/assets/generate_icons.py desktop/assets

rm -rf "${STAGE_DIR}" "${DMG_PATH}" "${SUMS_PATH}"
mkdir -p "${STAGE_DIR}"
cp -R "${BUILD_DIR}/PhollamaDesktop.app" "${APP_BUNDLE}"
mkdir -p "${APP_BUNDLE}/Contents/MacOS" "${APP_BUNDLE}/Contents/Resources"
cp "${BUILD_DIR}/Phollama" "${APP_BUNDLE}/Contents/MacOS/Phollama"
chmod 755 "${APP_BUNDLE}/Contents/MacOS/Phollama" "${APP_BUNDLE}/Contents/MacOS/PhollamaDesktop"
if [ -f desktop/assets/phollama.icns ]; then
    cp desktop/assets/phollama.icns "${APP_BUNDLE}/Contents/Resources/phollama.icns"
fi
cp LICENSE CHANGELOG.md "${APP_BUNDLE}/Contents/Resources/"

# Ad-hoc code sign inner CLI binary then outer app bundle.
codesign --force --sign - "${APP_BUNDLE}/Contents/MacOS/Phollama"
codesign --force --deep --sign - "${APP_BUNDLE}"

ln -s /Applications "${STAGE_DIR}/Applications"

echo "==> Creating ${DMG_PATH}..."
hdiutil create -volname "Phollama ${TAG}" -srcfolder "${STAGE_DIR}" -ov -format UDZO "${DMG_PATH}" >/dev/null
rm -rf "${STAGE_DIR}"

(cd "${OUT_DIR}" && shasum -a 256 "${DMG_NAME}" > "${DMG_NAME}.sha256" && shasum -a 256 -c "${DMG_NAME}.sha256")
echo "Packaged ${DMG_PATH}"
