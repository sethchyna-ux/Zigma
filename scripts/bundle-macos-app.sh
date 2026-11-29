#!/usr/bin/env bash
set -euo pipefail

# Do not carry macOS Finder/resource-fork sidecars into the generated bundle.
export COPYFILE_DISABLE=1

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT_DIR"

PROFILE="release"
SKIP_BUILD=0

for arg in "$@"; do
    case "$arg" in
        --debug)
            PROFILE="debug"
            ;;
        --release)
            PROFILE="release"
            ;;
        --skip-build)
            SKIP_BUILD=1
            ;;
        -h|--help)
            echo "Usage: $0 [--release|--debug] [--skip-build]"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

if [ "$SKIP_BUILD" -eq 0 ]; then
    if [ "$PROFILE" = "release" ]; then
        cargo build --release -p zigma-ui -p zigma-cli
    else
        cargo build -p zigma-ui -p zigma-cli
    fi
fi

TARGET_DIR="$ROOT_DIR/target/$PROFILE"
UI_BIN="$TARGET_DIR/zigma-ui"
CLI_BIN="$TARGET_DIR/zigma-cli"

if [ ! -f "$UI_BIN" ]; then
    echo "Missing binary: $UI_BIN (run without --skip-build)" >&2
    exit 1
fi
if [ ! -f "$CLI_BIN" ]; then
    echo "Missing binary: $CLI_BIN (run without --skip-build)" >&2
    exit 1
fi

APP_DIR="$ROOT_DIR/Zigma.app"
MACOS_DIR="$APP_DIR/Contents/MacOS"
RESOURCES_DIR="$APP_DIR/Contents/Resources"
CLIP_DIR="$RESOURCES_DIR/assets/clip_tokenizer"
INFO_PLIST="$ROOT_DIR/zigma-ui/Info.plist"

if [ ! -f "$INFO_PLIST" ]; then
    echo "Missing bundle metadata: $INFO_PLIST" >&2
    exit 1
fi

# The app bundle is a generated artifact. Recreate it so stale resources and
# AppleDouble metadata files cannot survive into a new signed bundle.
rm -rf "$APP_DIR"

mkdir -p "$MACOS_DIR" "$CLIP_DIR"

cp "$INFO_PLIST" "$APP_DIR/Contents/Info.plist"

cp "$UI_BIN" "$MACOS_DIR/Zigma"
cp "$UI_BIN" "$MACOS_DIR/zigma-ui"
cp "$CLI_BIN" "$MACOS_DIR/zigma-cli"
chmod +x "$MACOS_DIR/Zigma" "$MACOS_DIR/zigma-ui" "$MACOS_DIR/zigma-cli"

if [ -f "$ROOT_DIR/assets/clip_tokenizer/vocab.json" ]; then
    cp "$ROOT_DIR/assets/clip_tokenizer/vocab.json" "$CLIP_DIR/vocab.json"
fi
if [ -f "$ROOT_DIR/assets/clip_tokenizer/merges.txt" ]; then
    cp "$ROOT_DIR/assets/clip_tokenizer/merges.txt" "$CLIP_DIR/merges.txt"
fi
if [ -f "$ROOT_DIR/zigma-ui/icons/icon.icns" ]; then
    cp "$ROOT_DIR/zigma-ui/icons/icon.icns" "$RESOURCES_DIR/icon.icns"
fi

MOUNT_FS=$(mount | awk -v path="$ROOT_DIR" '
    $3 ~ /^\/Volumes\// && index(path, $3 "/") == 1 {
        fs = $4
        gsub(/[(),]/, "", fs)
        if (length($3) > best_len) {
            best_len = length($3)
            best_fs = fs
        }
    }
    END { print best_fs }
')

if [ "$(uname -s)" = "Darwin" ] && command -v codesign >/dev/null 2>&1 && [ "$MOUNT_FS" != "exfat" ]; then
    codesign --force --deep --sign - "$APP_DIR" >/dev/null 2>&1 || true
elif [ "$MOUNT_FS" = "exfat" ]; then
    echo "Skipping ad-hoc signing: exFAT cannot preserve macOS code-signing metadata."
fi

# Signing can create resource-fork sidecars on some mounted filesystems too.
# They are not part of the signed bundle and must not ship with it.
find "$APP_DIR" -name '._*' -type f -delete

echo "Bundled $APP_DIR from target/$PROFILE."
