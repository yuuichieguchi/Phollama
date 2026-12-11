#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [ $# -lt 1 ]; then
    echo "Usage: $0 <version> [--package-only | --publish]"
    echo "Example: $0 0.3.0 --publish"
    exit 1
fi

RAW_VER="$1"
VER="${RAW_VER#v}"
TAG="v${VER}"
MODE="${2:---package-only}"

FILE_VER="$(tr -d ' \t\r\n' < VERSION)"
if [ "${FILE_VER}" != "${VER}" ]; then
    echo "ERROR: VERSION file contains '${FILE_VER}', expected '${VER}'" >&2
    exit 1
fi

echo "==> Building & testing Phollama ${TAG}..."
make -j
make test
./build/Phollama --version

echo "==> Packaging dist/Phollama-${TAG}-darwin-arm64.tar.gz..."
rm -rf dist/stage
mkdir -p dist/stage
PKG="Phollama-${TAG}-darwin-arm64.tar.gz"
cp build/Phollama README.md LICENSE CHANGELOG.md dist/stage/
tar -C dist/stage -czf "dist/${PKG}" Phollama README.md LICENSE CHANGELOG.md
rm -rf dist/stage
(cd dist && shasum -a 256 "${PKG}" > SHA256SUMS.txt)

awk -v ver="${VER}" '
  $0 ~ "^## \\[" ver "\\]" { in_sec=1; next }
  in_sec && /^## \[/ { exit }
  in_sec { print }
' CHANGELOG.md > dist/RELEASE_NOTES.md

if [ ! -s dist/RELEASE_NOTES.md ]; then
    echo "Phollama ${TAG}" > dist/RELEASE_NOTES.md
fi

echo "==> Packaged:"
cat dist/SHA256SUMS.txt

if [ "${MODE}" = "--package-only" ]; then
    exit 0
fi

if [ "${MODE}" != "--publish" ]; then
    echo "ERROR: Unknown option '${MODE}' (expected --package-only or --publish)" >&2
    exit 1
fi

if [ -n "$(git status --porcelain)" ]; then
    echo "ERROR: Working tree is dirty; commit changes before --publish." >&2
    exit 1
fi

if ! git rev-parse -q --verify "refs/tags/${TAG}" >/dev/null; then
    git tag -a "${TAG}" -m "Phollama ${TAG}"
fi

git push origin main
git push origin "${TAG}"

if gh release view "${TAG}" >/dev/null 2>&1; then
    gh release upload "${TAG}" "dist/${PKG}" "dist/SHA256SUMS.txt" --clobber
    gh release edit "${TAG}" --title "Phollama ${TAG}" --notes-file dist/RELEASE_NOTES.md
else
    gh release create "${TAG}" \
        "dist/${PKG}" "dist/SHA256SUMS.txt" \
        --title "Phollama ${TAG}" \
        --notes-file dist/RELEASE_NOTES.md
fi

echo "==> Published GitHub Release ${TAG}!"
