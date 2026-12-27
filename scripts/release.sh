#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [ $# -lt 1 ]; then
    echo "Usage: $0 <version> [--package-only | --publish] [--skip-linux-cuda] [--skip-windows-cuda] [--skip-linux-hip] [--skip-linux-sycl] [--skip-linux-arm64-cuda] [--skip-desktop] [--skip-notarize] [--skip-linux-preflight]" >&2
    echo "Example: $0 0.7.2 --publish" >&2
    exit 1
fi

RAW_VER="$1"
VER="${RAW_VER#v}"
TAG="v${VER}"
MODE="--package-only"
SKIP_LINUX_CUDA=0
SKIP_WINDOWS_CUDA=0
SKIP_LINUX_HIP=0
SKIP_LINUX_SYCL=0
SKIP_LINUX_ARM64_CUDA=0
SKIP_DESKTOP=0
SKIP_NOTARIZE=0
SKIP_LINUX_PREFLIGHT=0
shift
while [ $# -gt 0 ]; do
    case "$1" in
        --package-only|--publish)
            MODE="$1"
            shift
            ;;
        --skip-linux-cuda)
            SKIP_LINUX_CUDA=1
            shift
            ;;
        --skip-windows-cuda)
            SKIP_WINDOWS_CUDA=1
            shift
            ;;
        --skip-linux-hip)
            SKIP_LINUX_HIP=1
            shift
            ;;
        --skip-linux-sycl)
            SKIP_LINUX_SYCL=1
            shift
            ;;
        --skip-linux-arm64-cuda)
            SKIP_LINUX_ARM64_CUDA=1
            shift
            ;;
        --skip-desktop)
            SKIP_DESKTOP=1
            shift
            ;;
        --skip-notarize)
            SKIP_NOTARIZE=1
            shift
            ;;
        --skip-linux-preflight)
            SKIP_LINUX_PREFLIGHT=1
            shift
            ;;
        *)
            echo "ERROR: Unknown option '$1'" >&2
            exit 1
            ;;
    esac
done

if ! [[ "${VER}" =~ ^[0-9]+\.[0-9]+\.[0-9]+([+-][A-Za-z0-9._-]+)?$ ]]; then
    echo "ERROR: Invalid version '${RAW_VER}' (expected X.Y.Z, optionally prefixed with v)" >&2
    exit 1
fi

MAC_PKG="Phollama-${TAG}-darwin-arm64.tar.gz"
MAC_SUMS="SHA256SUMS.txt"
WIN_PKG="phollama-windows-x86_64.zip"
WIN_SUMS="phollama-windows-x86_64.zip.sha256"
WIN_CUDA_PKG="phollama-windows-x86_64-cuda.zip"
WIN_CUDA_SUMS="${WIN_CUDA_PKG}.sha256"
LINUX_PKG="Phollama-${TAG}-linux-x86_64-cuda.tar.gz"
LINUX_SUMS="${LINUX_PKG}.sha256"
LINUX_ARM64_CUDA_PKG="Phollama-${TAG}-linux-aarch64-cuda.tar.gz"
LINUX_ARM64_CUDA_SUMS="${LINUX_ARM64_CUDA_PKG}.sha256"
LINUX_HIP_PKG="Phollama-${TAG}-linux-x86_64-hip.tar.gz"
LINUX_HIP_SUMS="${LINUX_HIP_PKG}.sha256"
LINUX_SYCL_PKG="Phollama-${TAG}-linux-x86_64-sycl.tar.gz"
LINUX_SYCL_SUMS="${LINUX_SYCL_PKG}.sha256"
MAC_DMG="Phollama-${TAG}-macos-arm64.dmg"
MAC_DMG_SUMS="${MAC_DMG}.sha256"
LINUX_APPIMAGE="Phollama-${TAG}-linux-x86_64.AppImage"
LINUX_APPIMAGE_SUMS="${LINUX_APPIMAGE}.sha256"
LINUX_ARM64_APPIMAGE="Phollama-${TAG}-linux-aarch64.AppImage"
LINUX_ARM64_APPIMAGE_SUMS="${LINUX_ARM64_APPIMAGE}.sha256"
WIN_SETUP_EXE="Phollama-${TAG}-windows-x64-setup.exe"
WIN_SETUP_SUMS="${WIN_SETUP_EXE}.sha256"
HAVE_LINUX_CUDA=0
HAVE_WINDOWS_CUDA=0
HAVE_MAC_DMG=0

PUBLISHED=0
BUMPED=0
CREATED_COMMIT=0
CREATED_TAG=0
PUSHED_REFS=0
RELEASE_BRANCH=""
PUSHED_RELEASE_BRANCH=0
ACTIVE_CI_RUNS=()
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
    set +u

    if [ -n "${TMP_CL}" ]; then
        rm -f "${TMP_CL}"
    fi
    rm -rf dist/stage

    if [ "${MODE}" = "--publish" ] && [ "${PUBLISHED}" -ne 1 ]; then
        echo "==> Release did not complete (exit ${rc}); rolling back..." >&2
        if [ "${#ACTIVE_CI_RUNS[@]}" -gt 0 ]; then
            for entry in "${ACTIVE_CI_RUNS[@]}"; do
                local rid="${entry%%:*}"
                local label="${entry#*:}"
                echo "==> Cancelling active CI run ${rid} (${label})..." >&2
                gh run cancel "${rid}" >/dev/null 2>&1 || true
            done
        fi
        if [ -n "${DRAFT_RELEASE_ID}" ] && [ -n "${REPO}" ]; then
            echo "==> Deleting draft GitHub release ${DRAFT_RELEASE_ID}..." >&2
            gh api -X DELETE "repos/${REPO}/releases/${DRAFT_RELEASE_ID}" >/dev/null 2>&1 \
                || echo "WARNING: Failed to delete draft release ${DRAFT_RELEASE_ID}." >&2
        fi
        if [ "${PUSHED_RELEASE_BRANCH}" -eq 1 ] && [ -n "${RELEASE_BRANCH}" ]; then
            echo "==> Resetting persistent staging branch ${RELEASE_BRANCH} to origin/main..." >&2
            git push --force origin "${ORIG_HEAD:-refs/remotes/origin/main}:refs/heads/${RELEASE_BRANCH}" >/dev/null 2>&1 \
                || echo "WARNING: Failed to reset remote staging branch ${RELEASE_BRANCH}." >&2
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

    if [ "${SKIP_DESKTOP}" -eq 0 ]; then
        for req in codesign xcrun security spctl ditto hdiutil; do
            command -v "${req}" >/dev/null 2>&1 || { echo "ERROR: Required macOS signing tool '${req}' not found on PATH." >&2; exit 1; }
        done
        RESOLVED_SIGN_ID="${PHOLLAMA_SIGN_IDENTITY:-${SIGN_IDENTITY:-}}"
        if [ -z "${RESOLVED_SIGN_ID}" ]; then
            RESOLVED_SIGN_ID="$(security find-identity -v -p codesigning 2>/dev/null | sed -n 's/.*"\(Developer ID Application: [^"]*\)".*/\1/p' | head -n 1 || true)"
        fi
        if [ -z "${RESOLVED_SIGN_ID}" ]; then
            echo "ERROR: No Developer ID Application identity found in Keychain (required for macOS release publish)." >&2
            exit 1
        fi
        echo "==> Using macOS signing identity: ${RESOLVED_SIGN_ID}"
        if [ "${SKIP_NOTARIZE}" -eq 0 ]; then
            : "${APPLE_API_KEY:?APPLE_API_KEY is not set (required for macOS notarization; pass --skip-notarize to opt out)}"
            : "${APPLE_API_KEY_ID:?APPLE_API_KEY_ID is not set (required for macOS notarization; pass --skip-notarize to opt out)}"
            : "${APPLE_API_ISSUER:?APPLE_API_ISSUER is not set (required for macOS notarization; pass --skip-notarize to opt out)}"
            if [ ! -f "${APPLE_API_KEY}" ]; then
                echo "ERROR: APPLE_API_KEY file not found: ${APPLE_API_KEY}" >&2
                exit 1
            fi
        fi
    fi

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

rm -rf dist/stage \
    "dist/${MAC_PKG}" "dist/${MAC_SUMS}" \
    "dist/${MAC_DMG}" "dist/${MAC_DMG_SUMS}" \
    "dist/${WIN_PKG}" "dist/${WIN_SUMS}" \
    "dist/${WIN_CUDA_PKG}" "dist/${WIN_CUDA_SUMS}" \
    "dist/${LINUX_PKG}" "dist/${LINUX_SUMS}" \
    "dist/${LINUX_HIP_PKG}" "dist/${LINUX_HIP_SUMS}" \
    "dist/${LINUX_SYCL_PKG}" "dist/${LINUX_SYCL_SUMS}" \
    "dist/${LINUX_ARM64_CUDA_PKG}" "dist/${LINUX_ARM64_CUDA_SUMS}" \
    "dist/${LINUX_APPIMAGE}" "dist/${LINUX_APPIMAGE_SUMS}" \
    "dist/${LINUX_ARM64_APPIMAGE}" "dist/${LINUX_ARM64_APPIMAGE_SUMS}" \
    "dist/${WIN_SETUP_EXE}" "dist/${WIN_SETUP_SUMS}" \
    dist/RELEASE_NOTES.md
mkdir -p dist/stage

echo "==> Building & testing macOS arm64 Phollama ${TAG} (${COMMIT_SHA})..."
if [ "${SKIP_DESKTOP}" -eq 0 ]; then
    CMAKE_EXTRA_ARGS="${CMAKE_EXTRA_ARGS:-} -DPHOLLAMA_BUILD_DESKTOP=ON" make -j
else
    make -j
fi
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

if [ "${SKIP_DESKTOP}" -eq 0 ]; then
    if [ ! -d build/PhollamaDesktop.app ]; then
        echo "ERROR: build/PhollamaDesktop.app is missing after build (pass --skip-desktop to omit desktop packaging)." >&2
        exit 1
    fi
    echo "==> Packaging macOS Desktop app dist/${MAC_DMG}..."
    chmod +x scripts/package-desktop-macos.sh
    DESKTOP_PKG_ARGS=(--export-signed-cli dist/stage/Phollama)
    if [ "${SKIP_NOTARIZE}" -eq 1 ]; then
        DESKTOP_PKG_ARGS+=(--no-notarize)
    elif [ "${MODE}" = "--publish" ]; then
        DESKTOP_PKG_ARGS+=(--notarize)
    fi
    ./scripts/package-desktop-macos.sh "${DESKTOP_PKG_ARGS[@]}"
    HAVE_MAC_DMG=1
else
    cp build/Phollama dist/stage/Phollama
    SIGN_ID_CLI="${PHOLLAMA_SIGN_IDENTITY:-${SIGN_IDENTITY:-}}"
    if [ -z "${SIGN_ID_CLI}" ]; then
        SIGN_ID_CLI="$(security find-identity -v -p codesigning 2>/dev/null | sed -n 's/.*"\(Developer ID Application: [^"]*\)".*/\1/p' | head -n 1 || true)"
    fi
    if [ -n "${SIGN_ID_CLI}" ]; then
        codesign --force --sign "${SIGN_ID_CLI}" --timestamp --options runtime dist/stage/Phollama
    fi
fi

echo "==> Packaging dist/${MAC_PKG}..."
cp LICENSE CHANGELOG.md dist/stage/
tar -C dist/stage -czf "dist/${MAC_PKG}" Phollama LICENSE CHANGELOG.md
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
for expected_entry in Phollama.exe LICENSE LICENSE-llama.cpp LICENSE-curl LICENSE-LLVM; do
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

if [ "${SKIP_LINUX_CUDA}" -eq 0 ] && [ -n "${PHOLLAMA_LINUX_CUDA_DIR:-}" ]; then
    echo "==> Using prebuilt Linux x86-64 CUDA artifacts from ${PHOLLAMA_LINUX_CUDA_DIR}..."
    cp "${PHOLLAMA_LINUX_CUDA_DIR}/${LINUX_PKG}" "dist/${LINUX_PKG}"
    cp "${PHOLLAMA_LINUX_CUDA_DIR}/${LINUX_SUMS}" "dist/${LINUX_SUMS}"
    HAVE_LINUX_CUDA=1
fi

if [ "${SKIP_WINDOWS_CUDA}" -eq 0 ] && [ -n "${PHOLLAMA_WINDOWS_CUDA_DIR:-}" ]; then
    echo "==> Using prebuilt Windows x86-64 CUDA artifacts from ${PHOLLAMA_WINDOWS_CUDA_DIR}..."
    cp "${PHOLLAMA_WINDOWS_CUDA_DIR}/${WIN_CUDA_PKG}" "dist/${WIN_CUDA_PKG}"
    cp "${PHOLLAMA_WINDOWS_CUDA_DIR}/${WIN_CUDA_SUMS}" "dist/${WIN_CUDA_SUMS}"
    HAVE_WINDOWS_CUDA=1
fi

verify_linux_cuda_artifact() {
    echo "==> Verifying dist/${LINUX_PKG}..."
    test -s "dist/${LINUX_PKG}" || { echo "ERROR: dist/${LINUX_PKG} is missing or empty." >&2; exit 1; }
    test -s "dist/${LINUX_SUMS}" || { echo "ERROR: dist/${LINUX_SUMS} is missing or empty." >&2; exit 1; }
    (cd dist && shasum -a 256 -c "${LINUX_SUMS}")
    if ! grep -qE "^[0-9a-f]{64}  ${LINUX_PKG//./\\.}\$" "dist/${LINUX_SUMS}"; then
        echo "ERROR: Invalid checksum format in dist/${LINUX_SUMS}" >&2
        exit 1
    fi

    local linux_list
    linux_list="$(tar -tzf "dist/${LINUX_PKG}")"
    for expected_entry in \
        Phollama \
        lib/libcudart.so.12 \
        lib/libcublas.so.12 \
        lib/libcublasLt.so.12 \
        LICENSE \
        CHANGELOG.md \
        LICENSE-llama.cpp; do
        if ! printf '%s\n' "${linux_list}" | grep -Fxq "${expected_entry}"; then
            echo "ERROR: Missing '${expected_entry}' in dist/${LINUX_PKG}" >&2
            exit 1
        fi
    done

    local verify_dir
    verify_dir="$(mktemp -d)"
    tar -xzf "dist/${LINUX_PKG}" -C "${verify_dir}" Phollama
    local linux_info
    linux_info="$(file "${verify_dir}/Phollama")"
    echo "Linux CUDA binary format: ${linux_info}"
    if ! printf '%s\n' "${linux_info}" | grep -qE 'ELF 64-bit LSB.*x86-64'; then
        rm -rf "${verify_dir}"
        echo "ERROR: Expected ELF 64-bit LSB x86-64 Linux executable." >&2
        exit 1
    fi
    if [ "${MODE}" = "--publish" ]; then
        if ! LC_ALL=C grep -aFq "${VER}" "${verify_dir}/Phollama"; then
            rm -rf "${verify_dir}"
            echo "ERROR: Linux CUDA binary does not embed version '${VER}'." >&2
            exit 1
        fi
        if ! LC_ALL=C grep -aFq "${COMMIT_SHA}" "${verify_dir}/Phollama"; then
            rm -rf "${verify_dir}"
            echo "ERROR: Linux CUDA binary does not embed git SHA '${COMMIT_SHA}'." >&2
            exit 1
        fi
    fi
    rm -rf "${verify_dir}"
}

verify_windows_cuda_artifact() {
    echo "==> Verifying dist/${WIN_CUDA_PKG}..."
    test -s "dist/${WIN_CUDA_PKG}" || { echo "ERROR: dist/${WIN_CUDA_PKG} is missing or empty." >&2; exit 1; }
    test -s "dist/${WIN_CUDA_SUMS}" || { echo "ERROR: dist/${WIN_CUDA_SUMS} is missing or empty." >&2; exit 1; }
    (cd dist && shasum -a 256 -c "${WIN_CUDA_SUMS}")
    if ! grep -qE "^[0-9a-f]{64}  ${WIN_CUDA_PKG//./\\.}\$" "dist/${WIN_CUDA_SUMS}"; then
        echo "ERROR: Invalid checksum format in dist/${WIN_CUDA_SUMS}" >&2
        exit 1
    fi

    local win_cuda_list
    win_cuda_list="$(unzip -Z1 "dist/${WIN_CUDA_PKG}")"
    for expected_entry in \
        Phollama.exe \
        cudart64_12.dll \
        cublas64_12.dll \
        cublasLt64_12.dll \
        LICENSE \
        CHANGELOG.md \
        LICENSE-llama.cpp \
        LICENSE-curl; do
        if ! printf '%s\n' "${win_cuda_list}" | grep -Fxq "${expected_entry}"; then
            echo "ERROR: Missing '${expected_entry}' in dist/${WIN_CUDA_PKG}" >&2
            exit 1
        fi
    done

    local verify_dir
    verify_dir="$(mktemp -d)"
    unzip -q "dist/${WIN_CUDA_PKG}" Phollama.exe -d "${verify_dir}"
    local win_info
    win_info="$(file "${verify_dir}/Phollama.exe")"
    echo "Windows CUDA binary format: ${win_info}"
    if ! printf '%s\n' "${win_info}" | grep -qE 'PE32\+.*x86-64'; then
        rm -rf "${verify_dir}"
        echo "ERROR: Expected PE32+ x86-64 Windows CUDA executable." >&2
        exit 1
    fi
    if [ "${MODE}" = "--publish" ]; then
        if ! LC_ALL=C grep -aFq "${VER}" "${verify_dir}/Phollama.exe"; then
            rm -rf "${verify_dir}"
            echo "ERROR: Windows CUDA binary does not embed version '${VER}'." >&2
            exit 1
        fi
        if ! LC_ALL=C grep -aFq "${COMMIT_SHA}" "${verify_dir}/Phollama.exe"; then
            rm -rf "${verify_dir}"
            echo "ERROR: Windows CUDA binary does not embed git SHA '${COMMIT_SHA}'." >&2
            exit 1
        fi
    fi
    rm -rf "${verify_dir}"
}

if [ "${HAVE_LINUX_CUDA}" -eq 1 ]; then
    verify_linux_cuda_artifact
fi
if [ "${HAVE_WINDOWS_CUDA}" -eq 1 ]; then
    verify_windows_cuda_artifact
fi

if [ "${MODE}" = "--package-only" ]; then
    echo "==> Verified local release artifacts:"
    cat "dist/${MAC_SUMS}"
    if [ "${HAVE_MAC_DMG}" -eq 1 ]; then
        cat "dist/${MAC_DMG_SUMS}"
    fi
    cat "dist/${WIN_SUMS}"
    if [ "${HAVE_LINUX_CUDA}" -eq 1 ]; then
        cat "dist/${LINUX_SUMS}"
    elif [ "${SKIP_LINUX_CUDA}" -eq 0 ]; then
        echo "NOTE: Linux x86-64 CUDA was not packaged locally. To build it in Docker:"
        echo "  ./scripts/build-linux-cuda.sh --docker --arch amd64 && ./scripts/package-linux-cuda.sh"
    fi
    if [ "${HAVE_WINDOWS_CUDA}" -eq 1 ]; then
        cat "dist/${WIN_CUDA_SUMS}"
    elif [ "${SKIP_WINDOWS_CUDA}" -eq 0 ]; then
        echo "NOTE: Windows x86-64 CUDA is built on Windows via scripts/build-windows-cuda.ps1 or .github/workflows/windows-cuda.yml."
    fi
    echo "==> Package-only build complete for ${TAG}."
    exit 0
fi

NEED_LINUX_CI=0
NEED_WIN_CUDA_CI=0
NEED_LINUX_HIP_CI=0
NEED_LINUX_SYCL_CI=0
NEED_LINUX_ARM64_CUDA_CI=0
NEED_DESKTOP_LINUX_CI=0
NEED_DESKTOP_WIN_CI=0
if [ "${SKIP_LINUX_CUDA}" -eq 0 ] && [ "${HAVE_LINUX_CUDA}" -eq 0 ]; then NEED_LINUX_CI=1; fi
if [ "${SKIP_WINDOWS_CUDA}" -eq 0 ] && [ "${HAVE_WINDOWS_CUDA}" -eq 0 ]; then NEED_WIN_CUDA_CI=1; fi
if [ "${SKIP_LINUX_HIP}" -eq 0 ]; then NEED_LINUX_HIP_CI=1; fi
if [ "${SKIP_LINUX_SYCL}" -eq 0 ]; then NEED_LINUX_SYCL_CI=1; fi
if [ "${SKIP_LINUX_ARM64_CUDA}" -eq 0 ]; then NEED_LINUX_ARM64_CUDA_CI=1; fi
# When linux-cuda.yml / windows-cuda.yml run, they build and upload CUDA-enabled
# Desktop installers directly. Only dispatch standalone CPU desktop workflows if
# the corresponding CUDA CI workflow is not running.
if [ "${SKIP_DESKTOP}" -eq 0 ] && [ "${NEED_LINUX_CI}" -eq 0 ]; then
    NEED_DESKTOP_LINUX_CI=1
fi
if [ "${SKIP_DESKTOP}" -eq 0 ] && [ "${NEED_WIN_CUDA_CI}" -eq 0 ]; then
    NEED_DESKTOP_WIN_CI=1
fi

LOCAL_ASSETS=("${MAC_PKG}" "${MAC_SUMS}" "${WIN_PKG}" "${WIN_SUMS}")
EXPECTED_ASSETS=("${MAC_PKG}" "${MAC_SUMS}" "${WIN_PKG}" "${WIN_SUMS}")
if [ "${HAVE_MAC_DMG}" -eq 1 ]; then
    LOCAL_ASSETS+=("${MAC_DMG}" "${MAC_DMG_SUMS}")
    EXPECTED_ASSETS+=("${MAC_DMG}" "${MAC_DMG_SUMS}")
fi
if [ "${HAVE_LINUX_CUDA}" -eq 1 ]; then
    LOCAL_ASSETS+=("${LINUX_PKG}" "${LINUX_SUMS}")
fi
if [ "${HAVE_LINUX_CUDA}" -eq 1 ] || [ "${NEED_LINUX_CI}" -eq 1 ]; then
    EXPECTED_ASSETS+=("${LINUX_PKG}" "${LINUX_SUMS}")
fi
if [ "${HAVE_WINDOWS_CUDA}" -eq 1 ]; then
    LOCAL_ASSETS+=("${WIN_CUDA_PKG}" "${WIN_CUDA_SUMS}")
fi
if [ "${HAVE_WINDOWS_CUDA}" -eq 1 ] || [ "${NEED_WIN_CUDA_CI}" -eq 1 ]; then
    EXPECTED_ASSETS+=("${WIN_CUDA_PKG}" "${WIN_CUDA_SUMS}")
fi
if [ "${NEED_LINUX_HIP_CI}" -eq 1 ]; then
    EXPECTED_ASSETS+=("${LINUX_HIP_PKG}" "${LINUX_HIP_SUMS}")
fi
if [ "${NEED_LINUX_SYCL_CI}" -eq 1 ]; then
    EXPECTED_ASSETS+=("${LINUX_SYCL_PKG}" "${LINUX_SYCL_SUMS}")
fi
if [ "${NEED_LINUX_ARM64_CUDA_CI}" -eq 1 ]; then
    EXPECTED_ASSETS+=("${LINUX_ARM64_CUDA_PKG}" "${LINUX_ARM64_CUDA_SUMS}")
fi
if [ "${SKIP_DESKTOP}" -eq 0 ]; then
    EXPECTED_ASSETS+=("${LINUX_APPIMAGE}" "${LINUX_APPIMAGE_SUMS}")
    EXPECTED_ASSETS+=("${WIN_SETUP_EXE}" "${WIN_SETUP_SUMS}")
    if [ "${NEED_LINUX_ARM64_CUDA_CI}" -eq 1 ]; then
        EXPECTED_ASSETS+=("${LINUX_ARM64_APPIMAGE}" "${LINUX_ARM64_APPIMAGE_SUMS}")
    fi
fi

dispatch_workflow() {
    local wf="$1"
    shift
    local attempt
    for attempt in 1 2 3; do
        if gh workflow run "${wf}" --ref "${RELEASE_BRANCH}" "$@"; then
            return 0
        fi
        if [ "${attempt}" -lt 3 ]; then
            echo "WARNING: Dispatch attempt ${attempt}/3 for ${wf} failed; retrying in 3s..." >&2
            sleep 3
        fi
    done
    echo "ERROR: Failed to dispatch ${wf} on ${RELEASE_BRANCH} after 3 attempts." >&2
    return 1
}

find_workflow_run() {
    local wf="$1"
    local since_time="${2:-${DISPATCH_TIME}}"
    local found=""
    for _ in $(seq 1 30); do
        found="$(gh run list --workflow="${wf}" --branch "${RELEASE_BRANCH}" --event workflow_dispatch --limit 10 \
            --json databaseId,headSha,createdAt \
            --jq "[.[] | select(.headSha == \"${FULL_SHA}\" and .createdAt >= \"${since_time}\")][0].databaseId // empty")"
        if [ -n "${found}" ]; then
            printf '%s\n' "${found}"
            return 0
        fi
        sleep 3
    done
    return 1
}

watch_all_workflow_runs() {
    local entries=("$@")
    local count="${#entries[@]}"
    if [ "${count}" -eq 0 ]; then
        return 0
    fi

    local ids=()
    local labels=()
    local done_flags=()
    local fail_counts=()
    local max_failures=10
    local entry rid label info status conclusion i remaining

    for entry in "${entries[@]}"; do
        ids+=("${entry%%:*}")
        labels+=("${entry#*:}")
        done_flags+=(0)
        fail_counts+=(0)
    done

    echo "==> Watching ${count} GitHub Actions runs in parallel (fail-fast)..."
    for ((i = 0; i < count; i++)); do
        echo "    [${labels[$i]}] run ${ids[$i]}: https://github.com/${REPO}/actions/runs/${ids[$i]}"
    done

    while true; do
        remaining=0
        for ((i = 0; i < count; i++)); do
            if [ "${done_flags[$i]}" -eq 1 ]; then
                continue
            fi
            rid="${ids[$i]}"
            label="${labels[$i]}"
            if info="$(gh run view "${rid}" --json status,conclusion 2>&1)"; then
                fail_counts[$i]=0
                status="$(printf '%s\n' "${info}" | jq -r '.status // ""')"
                conclusion="$(printf '%s\n' "${info}" | jq -r '.conclusion // ""')"
                if [ "${status}" = "completed" ]; then
                    done_flags[$i]=1
                    if [ "${conclusion}" = "success" ]; then
                        echo "==> [${label}] run ${rid} completed successfully."
                    else
                        echo "ERROR: [${label}] run ${rid} finished with conclusion='${conclusion}': https://github.com/${REPO}/actions/runs/${rid}" >&2
                        for ((j = 0; j < count; j++)); do
                            if [ "${done_flags[$j]}" -eq 0 ]; then
                                echo "    Cancelling sibling run ${ids[$j]} (${labels[$j]})..." >&2
                                gh run cancel "${ids[$j]}" >/dev/null 2>&1 || true
                            fi
                        done
                        return 1
                    fi
                else
                    remaining=$((remaining + 1))
                    echo "    [${label}] run ${rid} status=${status}..."
                fi
            else
                fail_counts[$i]=$((fail_counts[$i] + 1))
                echo "WARNING: Transient error polling ${label} run ${rid} (${fail_counts[$i]}/${max_failures}): ${info}" >&2
                if [ "${fail_counts[$i]}" -ge "${max_failures}" ]; then
                    echo "ERROR: Giving up polling ${label} run ${rid} after ${max_failures} consecutive errors." >&2
                    return 1
                fi
                remaining=$((remaining + 1))
            fi
        done
        if [ "${remaining}" -eq 0 ]; then
            echo "==> All ${count} GitHub Actions runs completed successfully."
            return 0
        fi
        sleep 20
    done
}

if [ "${NEED_LINUX_CI}" -eq 1 ] || [ "${NEED_WIN_CUDA_CI}" -eq 1 ] || [ "${NEED_LINUX_HIP_CI}" -eq 1 ] || [ "${NEED_LINUX_SYCL_CI}" -eq 1 ] || [ "${NEED_LINUX_ARM64_CUDA_CI}" -eq 1 ] || [ "${NEED_DESKTOP_LINUX_CI}" -eq 1 ] || [ "${NEED_DESKTOP_WIN_CI}" -eq 1 ]; then
    RELEASE_BRANCH="release/staging"
    echo "==> Pushing persistent staging branch ${RELEASE_BRANCH} (leaving origin/main untouched) for ${COMMIT_SHA}..."
    git push --force origin "HEAD:refs/heads/${RELEASE_BRANCH}"
    PUSHED_RELEASE_BRANCH=1

    if [ "${SKIP_LINUX_PREFLIGHT}" -eq 0 ]; then
        PREFLIGHT_DISPATCH_TIME="$(date -u -v-30S +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "==> Running fast Linux GCC preflight gate (linux-ci.yml) on ${RELEASE_BRANCH} before GPU builds..."
        dispatch_workflow linux-ci.yml -f expected_sha="${FULL_SHA}"
        PREFLIGHT_RUN_ID="$(find_workflow_run linux-ci.yml "${PREFLIGHT_DISPATCH_TIME}")" || {
            echo "ERROR: Could not locate dispatched linux-ci.yml run for ${FULL_SHA}." >&2
            exit 1
        }
        ACTIVE_CI_RUNS=("${PREFLIGHT_RUN_ID}:linux-ci.yml")
        watch_all_workflow_runs "${ACTIVE_CI_RUNS[@]}"
        ACTIVE_CI_RUNS=()
        echo "==> Linux GCC preflight passed; proceeding to draft release and GPU builds."
    fi
fi

echo "==> Creating draft GitHub Release ${TAG}..."
DRAFT_RELEASE_ID="$(jq -n \
    --arg tag "${TAG}" \
    --arg target "${FULL_SHA}" \
    --arg name "Phollama ${TAG}" \
    --rawfile body dist/RELEASE_NOTES.md \
    '{tag_name: $tag, target_commitish: $target, name: $name, body: $body, draft: true, prerelease: false}' \
  | gh api -X POST "repos/${REPO}/releases" --input - --jq '.id')"

if ! [[ "${DRAFT_RELEASE_ID}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: Failed to create draft release (got id='${DRAFT_RELEASE_ID}')." >&2
    exit 1
fi

LINUX_RUN_ID=""
WIN_CUDA_RUN_ID=""
LINUX_HIP_RUN_ID=""
LINUX_SYCL_RUN_ID=""
LINUX_ARM64_CUDA_RUN_ID=""
DESKTOP_LINUX_RUN_ID=""
DESKTOP_WIN_RUN_ID=""
if [ "${NEED_LINUX_CI}" -eq 1 ] || [ "${NEED_WIN_CUDA_CI}" -eq 1 ] || [ "${NEED_LINUX_HIP_CI}" -eq 1 ] || [ "${NEED_LINUX_SYCL_CI}" -eq 1 ] || [ "${NEED_LINUX_ARM64_CUDA_CI}" -eq 1 ] || [ "${NEED_DESKTOP_LINUX_CI}" -eq 1 ] || [ "${NEED_DESKTOP_WIN_CI}" -eq 1 ]; then
    DISPATCH_TIME="$(date -u -v-30S +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u +%Y-%m-%dT%H:%M:%SZ)"

    if [ "${NEED_LINUX_CI}" -eq 1 ]; then
        echo "==> Dispatching linux-cuda.yml workflow on ${RELEASE_BRANCH} (direct upload to draft release ${DRAFT_RELEASE_ID})..."
        dispatch_workflow linux-cuda.yml \
            -f release_id="${DRAFT_RELEASE_ID}" \
            -f release_tag="${TAG}" \
            -f expected_sha="${FULL_SHA}"
    fi
    if [ "${NEED_WIN_CUDA_CI}" -eq 1 ]; then
        echo "==> Dispatching windows-cuda.yml workflow on ${RELEASE_BRANCH} (direct upload to draft release ${DRAFT_RELEASE_ID})..."
        dispatch_workflow windows-cuda.yml \
            -f release_id="${DRAFT_RELEASE_ID}" \
            -f release_tag="${TAG}" \
            -f expected_sha="${FULL_SHA}"
    fi
    if [ "${NEED_LINUX_HIP_CI}" -eq 1 ]; then
        echo "==> Dispatching linux-hip.yml workflow on ${RELEASE_BRANCH} (direct upload to draft release ${DRAFT_RELEASE_ID})..."
        dispatch_workflow linux-hip.yml \
            -f release_id="${DRAFT_RELEASE_ID}" -f release_tag="${TAG}" -f expected_sha="${FULL_SHA}"
    fi
    if [ "${NEED_LINUX_SYCL_CI}" -eq 1 ]; then
        echo "==> Dispatching linux-sycl.yml workflow on ${RELEASE_BRANCH} (direct upload to draft release ${DRAFT_RELEASE_ID})..."
        dispatch_workflow linux-sycl.yml \
            -f release_id="${DRAFT_RELEASE_ID}" -f release_tag="${TAG}" -f expected_sha="${FULL_SHA}"
    fi
    if [ "${NEED_LINUX_ARM64_CUDA_CI}" -eq 1 ]; then
        echo "==> Dispatching linux-arm64-cuda.yml workflow on ${RELEASE_BRANCH} (direct upload to draft release ${DRAFT_RELEASE_ID})..."
        dispatch_workflow linux-arm64-cuda.yml \
            -f release_id="${DRAFT_RELEASE_ID}" -f release_tag="${TAG}" -f expected_sha="${FULL_SHA}"
    fi
    if [ "${NEED_DESKTOP_LINUX_CI}" -eq 1 ]; then
        echo "==> Dispatching desktop-linux.yml workflow on ${RELEASE_BRANCH} (direct upload to draft release ${DRAFT_RELEASE_ID})..."
        dispatch_workflow desktop-linux.yml \
            -f release_id="${DRAFT_RELEASE_ID}" -f release_tag="${TAG}" -f expected_sha="${FULL_SHA}"
    fi
    if [ "${NEED_DESKTOP_WIN_CI}" -eq 1 ]; then
        echo "==> Dispatching desktop-windows.yml workflow on ${RELEASE_BRANCH} (direct upload to draft release ${DRAFT_RELEASE_ID})..."
        dispatch_workflow desktop-windows.yml \
            -f release_id="${DRAFT_RELEASE_ID}" -f release_tag="${TAG}" -f expected_sha="${FULL_SHA}"
    fi

    if [ "${NEED_LINUX_CI}" -eq 1 ]; then
        LINUX_RUN_ID="$(find_workflow_run linux-cuda.yml)" || {
            echo "ERROR: Could not locate dispatched linux-cuda.yml run for ${FULL_SHA}." >&2
            exit 1
        }
        ACTIVE_CI_RUNS+=("${LINUX_RUN_ID}:linux-cuda.yml")
    fi
    if [ "${NEED_WIN_CUDA_CI}" -eq 1 ]; then
        WIN_CUDA_RUN_ID="$(find_workflow_run windows-cuda.yml)" || {
            echo "ERROR: Could not locate dispatched windows-cuda.yml run for ${FULL_SHA}." >&2
            exit 1
        }
        ACTIVE_CI_RUNS+=("${WIN_CUDA_RUN_ID}:windows-cuda.yml")
    fi
    if [ "${NEED_LINUX_HIP_CI}" -eq 1 ]; then
        LINUX_HIP_RUN_ID="$(find_workflow_run linux-hip.yml)" || { echo "ERROR: Could not locate linux-hip.yml run." >&2; exit 1; }
        ACTIVE_CI_RUNS+=("${LINUX_HIP_RUN_ID}:linux-hip.yml")
    fi
    if [ "${NEED_LINUX_SYCL_CI}" -eq 1 ]; then
        LINUX_SYCL_RUN_ID="$(find_workflow_run linux-sycl.yml)" || { echo "ERROR: Could not locate linux-sycl.yml run." >&2; exit 1; }
        ACTIVE_CI_RUNS+=("${LINUX_SYCL_RUN_ID}:linux-sycl.yml")
    fi
    if [ "${NEED_LINUX_ARM64_CUDA_CI}" -eq 1 ]; then
        LINUX_ARM64_CUDA_RUN_ID="$(find_workflow_run linux-arm64-cuda.yml)" || { echo "ERROR: Could not locate linux-arm64-cuda.yml run." >&2; exit 1; }
        ACTIVE_CI_RUNS+=("${LINUX_ARM64_CUDA_RUN_ID}:linux-arm64-cuda.yml")
    fi
    if [ "${NEED_DESKTOP_LINUX_CI}" -eq 1 ]; then
        DESKTOP_LINUX_RUN_ID="$(find_workflow_run desktop-linux.yml)" || { echo "ERROR: Could not locate desktop-linux.yml run." >&2; exit 1; }
        ACTIVE_CI_RUNS+=("${DESKTOP_LINUX_RUN_ID}:desktop-linux.yml")
    fi
    if [ "${NEED_DESKTOP_WIN_CI}" -eq 1 ]; then
        DESKTOP_WIN_RUN_ID="$(find_workflow_run desktop-windows.yml)" || { echo "ERROR: Could not locate desktop-windows.yml run." >&2; exit 1; }
        ACTIVE_CI_RUNS+=("${DESKTOP_WIN_RUN_ID}:desktop-windows.yml")
    fi
fi

for asset in "${LOCAL_ASSETS[@]}"; do
    LOCAL_SIZE="$(stat -f%z "dist/${asset}")"
    UPLOAD_OK=0
    for attempt in 1 2 3; do
        EXISTING_IDS="$(gh api "repos/${REPO}/releases/${DRAFT_RELEASE_ID}/assets?per_page=100" \
            --jq ".[] | select(.name == \"${asset}\") | .id" || true)"
        for eid in ${EXISTING_IDS}; do
            gh api -X DELETE "repos/${REPO}/releases/assets/${eid}" >/dev/null 2>&1 || true
        done
        echo "==> Uploading ${asset} (${LOCAL_SIZE} bytes) to draft release ${DRAFT_RELEASE_ID} (attempt ${attempt}/3)..."
        REMOTE_INFO="$(gh api -X POST \
            "https://uploads.github.com/repos/${REPO}/releases/${DRAFT_RELEASE_ID}/assets?name=${asset}" \
            -H "Content-Type: application/octet-stream" \
            --input "dist/${asset}" \
            --jq '"\(.state):\(.size)"' || true)"
        if [ "${REMOTE_INFO}" = "uploaded:${LOCAL_SIZE}" ]; then
            UPLOAD_OK=1
            break
        fi
        echo "WARNING: Upload attempt ${attempt} for '${asset}' returned '${REMOTE_INFO}'; retrying..." >&2
        sleep 3
    done
    if [ "${UPLOAD_OK}" -ne 1 ]; then
        echo "ERROR: Failed to upload '${asset}' to draft release ${DRAFT_RELEASE_ID} after 3 attempts." >&2
        exit 1
    fi
done

if [ "${#ACTIVE_CI_RUNS[@]}" -gt 0 ]; then
    watch_all_workflow_runs "${ACTIVE_CI_RUNS[@]}"
fi

echo "==> Verifying all ${#EXPECTED_ASSETS[@]} uploaded draft release assets..."
ASSETS_JSON="$(gh api --paginate "repos/${REPO}/releases/${DRAFT_RELEASE_ID}/assets?per_page=100" | jq -s 'add // []')"
ASSET_COUNT="$(printf '%s\n' "${ASSETS_JSON}" | jq 'length')"
if [ "${ASSET_COUNT}" -ne "${#EXPECTED_ASSETS[@]}" ]; then
    echo "ERROR: Expected ${#EXPECTED_ASSETS[@]} assets on draft release ${DRAFT_RELEASE_ID}, found ${ASSET_COUNT}." >&2
    exit 1
fi

for asset in "${LOCAL_ASSETS[@]}"; do
    LOCAL_SIZE="$(stat -f%z "dist/${asset}")"
    REMOTE_INFO="$(printf '%s\n' "${ASSETS_JSON}" | jq -r --arg name "${asset}" '.[] | select(.name == $name) | "\(.state):\(.size)"')"
    if [ "${REMOTE_INFO}" != "uploaded:${LOCAL_SIZE}" ]; then
        echo "ERROR: Asset verification failed for '${asset}': got '${REMOTE_INFO}', expected 'uploaded:${LOCAL_SIZE}'." >&2
        exit 1
    fi
done

verify_ci_uploaded_pair() {
    local pkg_name="$1"
    local sums_name="$2"
    local pkg_info sums_info sums_id expected_hash remote_digest

    pkg_info="$(printf '%s\n' "${ASSETS_JSON}" | jq -r --arg name "${pkg_name}" '.[] | select(.name == $name) | "\(.state):\(.size)"')"
    if [[ ! "${pkg_info}" =~ ^uploaded:([0-9]+)$ ]] || [ "${BASH_REMATCH[1]}" -le 0 ]; then
        echo "ERROR: CI-uploaded asset verification failed for '${pkg_name}': got '${pkg_info}'." >&2
        exit 1
    fi

    sums_info="$(printf '%s\n' "${ASSETS_JSON}" | jq -r --arg name "${sums_name}" '.[] | select(.name == $name) | "\(.state):\(.size):\(.id)"')"
    if [[ ! "${sums_info}" =~ ^uploaded:([0-9]+):([0-9]+)$ ]] || [ "${BASH_REMATCH[1]}" -le 0 ]; then
        echo "ERROR: CI-uploaded asset verification failed for '${sums_name}': got '${sums_info}'." >&2
        exit 1
    fi
    sums_id="${BASH_REMATCH[2]}"

    gh api -H "Accept: application/octet-stream" "repos/${REPO}/releases/assets/${sums_id}" > "dist/${sums_name}"
    if ! grep -qE "^[0-9a-f]{64}  ${pkg_name//./\\.}\$" "dist/${sums_name}"; then
        echo "ERROR: Invalid checksum format in downloaded dist/${sums_name}" >&2
        exit 1
    fi

    expected_hash="$(awk '{print $1}' "dist/${sums_name}")"
    remote_digest="$(printf '%s\n' "${ASSETS_JSON}" | jq -r --arg name "${pkg_name}" '.[] | select(.name == $name) | (.digest // "")')"
    if [ -n "${remote_digest}" ] && [ "${remote_digest}" != "null" ]; then
        if [ "${remote_digest}" != "sha256:${expected_hash}" ]; then
            echo "ERROR: Digest mismatch for '${pkg_name}': remote '${remote_digest}' vs checksum 'sha256:${expected_hash}'." >&2
            exit 1
        fi
    fi
}

if [ "${NEED_LINUX_CI}" -eq 1 ]; then
    verify_ci_uploaded_pair "${LINUX_PKG}" "${LINUX_SUMS}"
fi
if [ "${NEED_WIN_CUDA_CI}" -eq 1 ]; then
    verify_ci_uploaded_pair "${WIN_CUDA_PKG}" "${WIN_CUDA_SUMS}"
fi
if [ "${NEED_LINUX_HIP_CI}" -eq 1 ]; then verify_ci_uploaded_pair "${LINUX_HIP_PKG}" "${LINUX_HIP_SUMS}"; fi
if [ "${NEED_LINUX_SYCL_CI}" -eq 1 ]; then verify_ci_uploaded_pair "${LINUX_SYCL_PKG}" "${LINUX_SYCL_SUMS}"; fi
if [ "${NEED_LINUX_ARM64_CUDA_CI}" -eq 1 ]; then verify_ci_uploaded_pair "${LINUX_ARM64_CUDA_PKG}" "${LINUX_ARM64_CUDA_SUMS}"; fi
if [ "${SKIP_DESKTOP}" -eq 0 ]; then
    verify_ci_uploaded_pair "${LINUX_APPIMAGE}" "${LINUX_APPIMAGE_SUMS}"
    verify_ci_uploaded_pair "${WIN_SETUP_EXE}" "${WIN_SETUP_SUMS}"
    if [ "${NEED_LINUX_ARM64_CUDA_CI}" -eq 1 ]; then
        verify_ci_uploaded_pair "${LINUX_ARM64_APPIMAGE}" "${LINUX_ARM64_APPIMAGE_SUMS}"
    fi
fi

echo "==> All ${#EXPECTED_ASSETS[@]} release artifacts verified:"
cat "dist/${MAC_SUMS}"
if [ "${HAVE_MAC_DMG}" -eq 1 ] && [ -s "dist/${MAC_DMG_SUMS}" ]; then
    cat "dist/${MAC_DMG_SUMS}"
fi
cat "dist/${WIN_SUMS}"
if [ "${HAVE_LINUX_CUDA}" -eq 1 ] || [ "${NEED_LINUX_CI}" -eq 1 ]; then
    cat "dist/${LINUX_SUMS}"
fi
if [ "${HAVE_WINDOWS_CUDA}" -eq 1 ] || [ "${NEED_WIN_CUDA_CI}" -eq 1 ]; then
    cat "dist/${WIN_CUDA_SUMS}"
fi
for extra_sums in \
    "${LINUX_HIP_SUMS}" \
    "${LINUX_SYCL_SUMS}" \
    "${LINUX_ARM64_CUDA_SUMS}" \
    "${LINUX_APPIMAGE_SUMS}" \
    "${LINUX_ARM64_APPIMAGE_SUMS}" \
    "${WIN_SETUP_SUMS}"; do
    if [ -s "dist/${extra_sums}" ]; then
        cat "dist/${extra_sums}"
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
# Keep release/staging so GitHub Actions caches persist across releases; it already matches the newly pushed main HEAD.
PUSHED_RELEASE_BRANCH=0
echo "==> Published GitHub Release ${TAG}: ${RELEASE_URL}"
