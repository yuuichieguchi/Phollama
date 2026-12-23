#!/usr/bin/env bash
# Package native Linux x86_64 Phollama-v<VER>-linux-x86_64.AppImage (+ .sha256).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

VER="$(tr -d ' \t\r\n' < VERSION)"
TAG="v${VER}"
BUILD_DIR="${PHOLLAMA_BUILD_DIR:-build/desktop-linux}"
OUT_DIR="dist"
APPDIR="${OUT_DIR}/Phollama.AppDir"

test -x "${BUILD_DIR}/Phollama" || { echo "ERROR: ${BUILD_DIR}/Phollama missing (build first)." >&2; exit 1; }
test -x "${BUILD_DIR}/PhollamaDesktop" || { echo "ERROR: ${BUILD_DIR}/PhollamaDesktop missing (build with GTK3+WebKitGTK)." >&2; exit 1; }

APPIMG_ARCH="${PHOLLAMA_APPIMAGE_ARCH:-}"
if [ -z "${APPIMG_ARCH}" ]; then
    BIN_INFO="$(file "${BUILD_DIR}/Phollama" 2>/dev/null || true)"
    if printf '%s\n' "${BIN_INFO}" | grep -qE 'ARM aarch64|aarch64'; then
        APPIMG_ARCH="aarch64"
    else
        APPIMG_ARCH="x86_64"
    fi
fi

APPIMAGE_NAME="Phollama-${TAG}-linux-${APPIMG_ARCH}.AppImage"
APPIMAGE_PATH="${OUT_DIR}/${APPIMAGE_NAME}"
SUMS_PATH="${APPIMAGE_PATH}.sha256"

python3 desktop/assets/generate_icons.py desktop/assets

rm -rf "${APPDIR}" "${APPIMAGE_PATH}" "${SUMS_PATH}"
mkdir -p "${APPDIR}/usr/bin" "${APPDIR}/usr/share/applications" "${APPDIR}/usr/share/icons/hicolor/256x256/apps"
cp "${BUILD_DIR}/Phollama" "${APPDIR}/usr/bin/Phollama"
cp "${BUILD_DIR}/PhollamaDesktop" "${APPDIR}/usr/bin/PhollamaDesktop"
chmod 755 "${APPDIR}/usr/bin/Phollama" "${APPDIR}/usr/bin/PhollamaDesktop"
if [ -d "${BUILD_DIR}/lib" ]; then
    mkdir -p "${APPDIR}/usr/bin/lib"
    cp -a "${BUILD_DIR}/lib/"*.so* "${APPDIR}/usr/bin/lib/" 2>/dev/null || true
fi
cp desktop/packaging/linux/phollama.desktop "${APPDIR}/phollama.desktop"
cp desktop/packaging/linux/phollama.desktop "${APPDIR}/usr/share/applications/phollama.desktop"
cp desktop/assets/phollama.png "${APPDIR}/phollama.png"
cp desktop/assets/phollama.png "${APPDIR}/usr/share/icons/hicolor/256x256/apps/phollama.png"
ln -sf phollama.png "${APPDIR}/.DirIcon"

cat > "${APPDIR}/AppRun" <<EOF
#!/bin/sh
SELF_DIR="\$(dirname "\$(readlink -f "\$0")")"
EXPECTED_TAG="${TAG}"
if [ -z "\${PHOLLAMA_BIN:-}" ]; then
    HOST_BIN="\$(command -v Phollama 2>/dev/null || true)"
    if [ -n "\${HOST_BIN}" ] && [ -x "\${HOST_BIN}" ] && [ "\${HOST_BIN}" != "\${SELF_DIR}/usr/bin/Phollama" ]; then
        HOST_VER="\$("\${HOST_BIN}" --version 2>/dev/null || true)"
        case "\${HOST_VER}" in
            *"\${EXPECTED_TAG}"*) export PHOLLAMA_BIN="\${HOST_BIN}" ;;
        esac
    fi
fi
export PATH="\${SELF_DIR}/usr/bin:\${PATH}"
exec "\${SELF_DIR}/usr/bin/PhollamaDesktop" "\$@"
EOF
chmod 755 "${APPDIR}/AppRun"

APPIMAGETOOL="${APPIMAGETOOL:-}"
if [ -z "${APPIMAGETOOL}" ]; then
    if command -v appimagetool >/dev/null 2>&1; then
        APPIMAGETOOL="$(command -v appimagetool)"
    else
        APPIMAGETOOL="${OUT_DIR}/appimagetool-${APPIMG_ARCH}.AppImage"
        if [ ! -x "${APPIMAGETOOL}" ]; then
            echo "==> Downloading appimagetool (${APPIMG_ARCH})..."
            curl -fsSL "https://github.com/AppImage/AppImageKit/releases/download/continuous/appimagetool-${APPIMG_ARCH}.AppImage" -o "${APPIMAGETOOL}"
            chmod 755 "${APPIMAGETOOL}"
        fi
    fi
fi

ARCH="${APPIMG_ARCH}" APPIMAGE_EXTRACT_AND_RUN=1 "${APPIMAGETOOL}" -n "${APPDIR}" "${APPIMAGE_PATH}"
rm -rf "${APPDIR}"
chmod 755 "${APPIMAGE_PATH}"

if command -v sha256sum >/dev/null 2>&1; then
    (cd "${OUT_DIR}" && sha256sum "${APPIMAGE_NAME}" > "${APPIMAGE_NAME}.sha256" && sha256sum -c "${APPIMAGE_NAME}.sha256")
else
    (cd "${OUT_DIR}" && shasum -a 256 "${APPIMAGE_NAME}" > "${APPIMAGE_NAME}.sha256" && shasum -a 256 -c "${APPIMAGE_NAME}.sha256")
fi
echo "Packaged ${APPIMAGE_PATH}"
