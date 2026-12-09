#!/usr/bin/env bash
set -euo pipefail

export COPYFILE_DISABLE=1

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT_DIR"

APP_VERSION=$(awk -F'"' '/^version = / {print $2; exit}' "$ROOT_DIR/zigma-ui/Cargo.toml")
TAG="v${APP_VERSION:-0.1.0}"
SKIP_BUILD=0
PUBLISH=0
DRAFT=0

while [ $# -gt 0 ]; do
    case "$1" in
        --tag)
            TAG="$2"
            shift 2
            ;;
        --skip-build)
            SKIP_BUILD=1
            shift
            ;;
        --publish)
            PUBLISH=1
            shift
            ;;
        --draft)
            PUBLISH=1
            DRAFT=1
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--tag v0.1.0] [--skip-build] [--publish|--draft]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

ARCH=$(uname -m)
case "$ARCH" in
    arm64|aarch64) ARCH_LABEL="arm64" ;;
    x86_64) ARCH_LABEL="x86_64" ;;
    *) ARCH_LABEL="$ARCH" ;;
esac

if [ "$SKIP_BUILD" -eq 1 ]; then
    "$ROOT_DIR/scripts/bundle-macos-app.sh" --release --skip-build
else
    CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" "$ROOT_DIR/scripts/bundle-macos-app.sh" --release
fi

DIST_DIR="$ROOT_DIR/dist"
mkdir -p "$DIST_DIR"

DMG_NAME="Zigma-${TAG}-macos-${ARCH_LABEL}.dmg"
DMG_PATH="$DIST_DIR/$DMG_NAME"
CLI_TAR_NAME="zigma-cli-${TAG}-macos-${ARCH_LABEL}.tar.xz"
CLI_TAR_PATH="$DIST_DIR/$CLI_TAR_NAME"
CHECKSUMS_PATH="$DIST_DIR/SHA256SUMS-${TAG}.txt"

STAGE_DIR=$(mktemp -d "${TMPDIR:-/tmp}/zigma-dmg-stage.XXXXXX")
trap 'rm -rf "$STAGE_DIR"' EXIT

cp -R "$ROOT_DIR/Zigma.app" "$STAGE_DIR/Zigma.app"
ln -s /Applications "$STAGE_DIR/Applications"

rm -f "$DMG_PATH"
echo "Creating LZMA-compressed DMG: $DMG_PATH"
hdiutil create \
    -volname "Zigma ${TAG}" \
    -srcfolder "$STAGE_DIR" \
    -ov \
    -format ULFO \
    "$DMG_PATH" >/dev/null

# Also package standalone stripped CLI binary.
CLI_STAGE=$(mktemp -d "${TMPDIR:-/tmp}/zigma-cli-stage.XXXXXX")
cp "$ROOT_DIR/Zigma.app/Contents/MacOS/zigma-cli" "$CLI_STAGE/zigma-cli"
rm -f "$CLI_TAR_PATH"
tar -cJf "$CLI_TAR_PATH" -C "$CLI_STAGE" zigma-cli
rm -rf "$CLI_STAGE"

(
    cd "$DIST_DIR"
    shasum -a 256 "$DMG_NAME" "$CLI_TAR_NAME" > "$(basename "$CHECKSUMS_PATH")"
)

echo "=== Release Artifacts ==="
ls -lh "$DMG_PATH" "$CLI_TAR_PATH" "$CHECKSUMS_PATH"
cat "$CHECKSUMS_PATH"

if [ "$PUBLISH" -eq 1 ]; then
    if ! command -v gh >/dev/null 2>&1; then
        echo "gh CLI not found; install with: brew install gh" >&2
        exit 1
    fi

    NOTES=$(cat <<EOF
## Zigma ${TAG} (macOS ${ARCH_LABEL})

### Assets
- **\`${DMG_NAME}\`**: Zigma Desktop (\`Zigma.app\`) with bundled \`zigma-cli\`. Open the DMG and drag **Zigma.app** to **Applications**.
- **\`${CLI_TAR_NAME}\`**: Standalone headless \`zigma-cli\` binary.
- **\`$(basename "$CHECKSUMS_PATH")\`**: SHA-256 checksums.

### First-Launch Note (Ad-Hoc Signed Build)
Because this build is ad-hoc signed (no paid Apple Developer ID certificate yet), macOS Gatekeeper may block the first launch. After dragging \`Zigma.app\` into \`/Applications\`, run:
\`\`\`bash
xattr -dr com.apple.quarantine /Applications/Zigma.app
codesign --force --deep --sign - --preserve-metadata=entitlements /Applications/Zigma.app
\`\`\`
EOF
)

    GH_ARGS=(release create "$TAG" "$DMG_PATH" "$CLI_TAR_PATH" "$CHECKSUMS_PATH" --title "Zigma ${TAG}" --notes "$NOTES")
    if [ "$DRAFT" -eq 1 ]; then
        GH_ARGS+=(--draft)
    fi

    echo "Publishing GitHub release ${TAG}..."
    gh "${GH_ARGS[@]}"
fi
