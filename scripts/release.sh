#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "Usage: $0 <version> [--package-only | --publish]" >&2
    echo "Example: $0 0.7.2 --publish" >&2
    exit 1
fi

RAW_VER="$1"
VER="${RAW_VER#v}"
TAG="v${VER}"
MODE="${2:---package-only}"

if ! [[ "${VER}" =~ ^[0-9]+\.[0-9]+\.[0-9]+([+-][A-Za-z0-9._-]+)?$ ]]; then
    echo "ERROR: Invalid version '${RAW_VER}' (expected X.Y.Z, optionally prefixed with v)" >&2
    exit 1
fi

if [ "${MODE}" != "--package-only" ] && [ "${MODE}" != "--publish" ]; then
    echo "ERROR: Unknown option '${MODE}' (expected --package-only or --publish)" >&2
    exit 1
fi

MAC_PKG="Phollama-${TAG}-darwin-arm64.tar.gz"
MAC_SUMS="SHA256SUMS.txt"
WIN_PKG="phollama-windows-x86_64.zip"
WIN_SUMS="phollama-windows-x86_64.zip.sha256"

PUBLISHED=0
BUMPED=0
CREATED_COMMIT=0
CREATED_TAG=0
PUSHED_REFS=0
DRAFT_RELEASE_ID=""
TMP_CL=""
REPO=""
ORIG_HEAD=""
CLEANUP_RAN=0

cleanup() {
    local rc=$?
    if [ "${CLEANUP_RAN}" -eq 1 ]; then
        exit "${rc}"
    fi
    CLEANUP_RAN=1
    set +e

    if [ -n "${TMP_CL}" ]; then
        rm -f "${TMP_CL}"
    fi
    rm -rf dist/stage

    if [ "${MODE}" = "--publish" ] && [ "${PUBLISHED}" -ne 1 ]; then
        echo "==> Release did not complete (exit ${rc}); rolling back..." >&2
        if [ -n "${DRAFT_RELEASE_ID}" ] && [ -n "${REPO}" ]; then
            echo "==> Deleting draft GitHub release ${DRAFT_RELEASE_ID}..." >&2
            gh api -X DELETE "repos/${REPO}/releases/${DRAFT_RELEASE_ID}" >/dev/null 2>&1 \
                || echo "WARNING: Failed to delete draft release ${DRAFT_RELEASE_ID}." >&2
        fi
        if [ "${PUSHED_REFS}" -eq 1 ]; then
            echo "==> Deleting pushed remote tag ${TAG}..." >&2
            git push origin ":refs/tags/${TAG}" >/dev/null 2>&1 \
                || echo "WARNING: Failed to delete remote tag ${TAG}." >&2
            echo "WARNING: Commit on origin/main was already pushed and was NOT force-reverted." >&2
        fi
        if [ "${CREATED_TAG}" -eq 1 ]; then
            git tag -d "${TAG}" >/dev/null 2>&1 \
                || echo "WARNING: Failed to delete local tag ${TAG}." >&2
        fi
        if [ "${CREATED_COMMIT}" -eq 1 ] && [ "${PUSHED_REFS}" -eq 0 ] && [ -n "${ORIG_HEAD}" ]; then
            git reset --hard "${ORIG_HEAD}" >/dev/null 2>&1 \
                || echo "WARNING: Failed to reset HEAD to ${ORIG_HEAD}." >&2
        elif [ "${BUMPED}" -eq 1 ] && [ "${PUSHED_REFS}" -eq 0 ]; then
            git checkout -- VERSION CHANGELOG.md >/dev/null 2>&1 \
                || echo "WARNING: Failed to restore VERSION and CHANGELOG.md." >&2
        fi
    fi

    exit "${rc}"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for req in make cmake ninja shasum tar file unzip awk grep; do
    command -v "${req}" >/dev/null 2>&1 || { echo "ERROR: Required tool '${req}' not found on PATH." >&2; exit 1; }
done

FILE_VER="$(tr -d ' \t\r\n' < VERSION)"

if [ "${MODE}" = "--publish" ]; then
    echo "==> Running preflight checks for ${TAG}..."
    for req in gh jq git stat; do
        command -v "${req}" >/dev/null 2>&1 || { echo "ERROR: Required tool '${req}' not found on PATH." >&2; exit 1; }
    done

    if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
        echo "ERROR: Working tree is dirty; commit changes before --publish." >&2
        exit 1
    fi

    CURRENT_BRANCH="$(git symbolic-ref --short HEAD 2>/dev/null || true)"
    if [ "${CURRENT_BRANCH}" != "main" ]; then
        echo "ERROR: Releases must be run from 'main' (current branch: '${CURRENT_BRANCH:-detached}')." >&2
        exit 1
    fi

    if ! gh auth status >/dev/null 2>&1; then
        echo "ERROR: GitHub CLI is not authenticated (run 'gh auth login')." >&2
        exit 1
    fi

    REPO="$(gh repo view --json nameWithOwner -q .nameWithOwner)"
    if [ -z "${REPO}" ]; then
        echo "ERROR: Failed to resolve GitHub repository." >&2
        exit 1
    fi

    git fetch origin main --tags
    if ! git merge-base --is-ancestor origin/main HEAD; then
        echo "ERROR: Local main is behind origin/main; pull/rebase before releasing." >&2
        exit 1
    fi

    if git rev-parse -q --verify "refs/tags/${TAG}" >/dev/null; then
        echo "ERROR: Local tag '${TAG}' already exists." >&2
        exit 1
    fi

    if [ -n "$(git ls-remote --tags origin "refs/tags/${TAG}")" ]; then
        echo "ERROR: Remote tag '${TAG}' already exists on origin." >&2
        exit 1
    fi

    EXISTING_RELEASES="$(gh api --paginate "repos/${REPO}/releases" --jq ".[] | select(.tag_name == \"${TAG}\") | \"\(.id) (draft=\(.draft))\"")"
    if [ -n "${EXISTING_RELEASES}" ]; then
        echo "ERROR: GitHub Release(s) for '${TAG}' already exist: ${EXISTING_RELEASES}" >&2
        exit 1
    fi

    ORIG_HEAD="$(git rev-parse HEAD)"

    if ! grep -qE "^## \[${VER//./\\.}\]" CHANGELOG.md; then
        PREV_TAG="$(git describe --tags --abbrev=0 2>/dev/null || true)"
        if [ -n "${PREV_TAG}" ]; then
            COMMITS="$(git log "${PREV_TAG}..HEAD" --no-merges --pretty=format:"- %s")"
        else
            COMMITS="$(git log -n 20 --no-merges --pretty=format:"- %s")"
        fi
        if [ -z "${COMMITS}" ]; then
            COMMITS="- Release ${TAG}"
        fi

        TODAY="$(date +%Y-%m-%d)"
        TMP_CL="$(mktemp ./CHANGELOG.md.XXXXXX)"
        # macOS awk rejects literal newlines in -v assignments.
        COMMITS="$COMMITS" awk -v ver="${VER}" -v dt="${TODAY}" '
            BEGIN { commits = ENVIRON["COMMITS"] }
            !inserted && /^## \[/ {
                print "## [" ver "] - " dt
                print ""
                print "### Changes"
                print commits
                print ""
                inserted=1
            }
            { print }
            END {
                if (!inserted) {
                    print ""
                    print "## [" ver "] - " dt
                    print ""
                    print "### Changes"
                    print commits
                }
            }
        ' CHANGELOG.md > "${TMP_CL}"
        chmod 644 "${TMP_CL}"
        mv "${TMP_CL}" CHANGELOG.md
        TMP_CL=""
        BUMPED=1
    fi

    if [ "${FILE_VER}" != "${VER}" ]; then
        printf '%s\n' "${VER}" > VERSION
        BUMPED=1
    fi

    if [ "${BUMPED}" -eq 1 ] && [ -n "$(git status --porcelain VERSION CHANGELOG.md)" ]; then
        echo "==> Bumping VERSION & CHANGELOG.md to ${TAG}..."
        git add VERSION CHANGELOG.md
        git commit -m "chore(release): bump version to ${TAG}"
        CREATED_COMMIT=1
    fi
elif [ "${FILE_VER}" != "${VER}" ]; then
    echo "NOTE: VERSION is '${FILE_VER}' (use --publish to auto-bump to '${VER}'); packaging '${FILE_VER}'." >&2
fi

COMMIT_SHA="$(git rev-parse --short HEAD)"
FULL_SHA="$(git rev-parse HEAD)"

rm -rf dist/stage "dist/${MAC_PKG}" "dist/${MAC_SUMS}" "dist/${WIN_PKG}" "dist/${WIN_SUMS}" dist/RELEASE_NOTES.md
mkdir -p dist/stage

echo "==> Building & testing macOS arm64 Phollama ${TAG} (${COMMIT_SHA})..."
make -j
make test
MAC_VER_OUT="$(./build/Phollama --version)"
echo "macOS binary version: ${MAC_VER_OUT}"
if [ "${MODE}" = "--publish" ]; then
    EXPECTED_MAC_VER="Phollama ${TAG} (${COMMIT_SHA})"
    if [ "${MAC_VER_OUT}" != "${EXPECTED_MAC_VER}" ]; then
        echo "ERROR: macOS binary version mismatch: got '${MAC_VER_OUT}', expected '${EXPECTED_MAC_VER}'" >&2
        exit 1
    fi
fi

echo "==> Packaging dist/${MAC_PKG}..."
cp build/Phollama README.md LICENSE CHANGELOG.md dist/stage/
tar -C dist/stage -czf "dist/${MAC_PKG}" Phollama README.md LICENSE CHANGELOG.md
rm -rf dist/stage
(cd dist && shasum -a 256 "${MAC_PKG}" > "${MAC_SUMS}")
(cd dist && shasum -a 256 -c "${MAC_SUMS}")

echo "==> Cross-compiling Windows x86-64 Phollama ${TAG} (${COMMIT_SHA})..."
./scripts/build-windows.sh

test -s build/windows/app/Phollama.exe || { echo "ERROR: build/windows/app/Phollama.exe is missing or empty." >&2; exit 1; }
WIN_FILE_INFO="$(file build/windows/app/Phollama.exe)"
echo "Windows binary format: ${WIN_FILE_INFO}"
if ! printf '%s\n' "${WIN_FILE_INFO}" | grep -qE 'PE32\+.*x86-64'; then
    echo "ERROR: Expected PE32+ x86-64 Windows executable." >&2
    exit 1
fi

if [ "${MODE}" = "--publish" ]; then
    LC_ALL=C grep -aFq "${VER}" build/windows/app/Phollama.exe \
        || { echo "ERROR: Windows binary does not embed version '${VER}'." >&2; exit 1; }
    LC_ALL=C grep -aFq "${COMMIT_SHA}" build/windows/app/Phollama.exe \
        || { echo "ERROR: Windows binary does not embed git SHA '${COMMIT_SHA}'." >&2; exit 1; }
fi

echo "==> Packaging dist/${WIN_PKG}..."
./scripts/package-windows.sh
(cd dist && shasum -a 256 -c "${WIN_SUMS}")
if ! grep -qE '^[0-9a-f]{64}  phollama-windows-x86_64\.zip$' "dist/${WIN_SUMS}"; then
    echo "ERROR: Invalid checksum format in dist/${WIN_SUMS}" >&2
    exit 1
fi

WIN_ZIP_LIST="$(unzip -Z1 "dist/${WIN_PKG}")"
for expected_entry in Phollama.exe README.md LICENSE LICENSE-llama.cpp LICENSE-curl LICENSE-LLVM; do
    if ! printf '%s\n' "${WIN_ZIP_LIST}" | grep -Fxq "${expected_entry}"; then
        echo "ERROR: Missing '${expected_entry}' in dist/${WIN_PKG}" >&2
        exit 1
    fi
done

awk -v ver="${VER}" '
  $0 ~ "^## \\[" ver "\\]" { in_sec=1; next }
  in_sec && /^## \[/ { exit }
  in_sec { print }
' CHANGELOG.md > dist/RELEASE_NOTES.md

if [ ! -s dist/RELEASE_NOTES.md ]; then
    echo "Phollama ${TAG}" > dist/RELEASE_NOTES.md
fi

for asset in "${MAC_PKG}" "${MAC_SUMS}" "${WIN_PKG}" "${WIN_SUMS}"; do
    if [ ! -s "dist/${asset}" ]; then
        echo "ERROR: Expected release artifact 'dist/${asset}' is missing or empty." >&2
        exit 1
    fi
done

echo "==> All 4 release artifacts verified locally:"
cat "dist/${MAC_SUMS}"
cat "dist/${WIN_SUMS}"

if [ "${MODE}" = "--package-only" ]; then
    echo "==> Package-only build complete for ${TAG}."
    exit 0
fi

echo "==> Creating draft GitHub Release ${TAG}..."
DRAFT_RELEASE_ID="$(jq -n \
    --arg tag "${TAG}" \
    --arg name "Phollama ${TAG}" \
    --rawfile body dist/RELEASE_NOTES.md \
    '{tag_name: $tag, name: $name, body: $body, draft: true, prerelease: false}' \
  | gh api -X POST "repos/${REPO}/releases" --input - --jq '.id')"

if ! [[ "${DRAFT_RELEASE_ID}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: Failed to create draft release (got id='${DRAFT_RELEASE_ID}')." >&2
    exit 1
fi

for asset in "${MAC_PKG}" "${MAC_SUMS}" "${WIN_PKG}" "${WIN_SUMS}"; do
    echo "==> Uploading ${asset} to draft release ${DRAFT_RELEASE_ID}..."
    gh api -X POST \
        "https://uploads.github.com/repos/${REPO}/releases/${DRAFT_RELEASE_ID}/assets?name=${asset}" \
        -H "Content-Type: application/octet-stream" \
        --input "dist/${asset}" \
        --jq '.id' >/dev/null
done

echo "==> Verifying uploaded draft release assets..."
ASSETS_JSON="$(gh api "repos/${REPO}/releases/${DRAFT_RELEASE_ID}/assets")"
ASSET_COUNT="$(printf '%s\n' "${ASSETS_JSON}" | jq 'length')"
if [ "${ASSET_COUNT}" -ne 4 ]; then
    echo "ERROR: Expected 4 assets on draft release ${DRAFT_RELEASE_ID}, found ${ASSET_COUNT}." >&2
    exit 1
fi

for asset in "${MAC_PKG}" "${MAC_SUMS}" "${WIN_PKG}" "${WIN_SUMS}"; do
    LOCAL_SIZE="$(stat -f%z "dist/${asset}")"
    REMOTE_INFO="$(printf '%s\n' "${ASSETS_JSON}" | jq -r --arg name "${asset}" '.[] | select(.name == $name) | "\(.state)\t\(.size)"')"
    if [ "${REMOTE_INFO}" != "uploaded	${LOCAL_SIZE}" ]; then
        echo "ERROR: Asset verification failed for '${asset}': got '${REMOTE_INFO}', expected 'uploaded	${LOCAL_SIZE}'." >&2
        exit 1
    fi
done

echo "==> Creating tag ${TAG} and pushing atomically..."
git tag -a "${TAG}" -m "Phollama ${TAG}"
CREATED_TAG=1
git push --atomic origin main "refs/tags/${TAG}"
PUSHED_REFS=1

echo "==> Publishing GitHub Release ${TAG}..."
RELEASE_URL=""
for attempt in 1 2 3; do
    if RELEASE_URL="$(gh api -X PATCH "repos/${REPO}/releases/${DRAFT_RELEASE_ID}" \
        -f tag_name="${TAG}" \
        -f target_commitish="${FULL_SHA}" \
        -F draft=false \
        --jq '.html_url')"; then
        break
    fi
    if [ "${attempt}" -eq 3 ]; then
        echo "ERROR: Failed to publish draft release ${DRAFT_RELEASE_ID} after 3 attempts." >&2
        exit 1
    fi
    sleep 2
done

PUBLISHED=1
echo "==> Published GitHub Release ${TAG}: ${RELEASE_URL}"
