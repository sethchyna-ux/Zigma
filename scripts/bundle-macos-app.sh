#!/usr/bin/env bash
set -euo pipefail

export COPYFILE_DISABLE=1

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT_DIR"

PROFILE="release"
SKIP_BUILD=0
FORCE=0

while [ $# -gt 0 ]; do
    case "$1" in
        --debug)
            PROFILE="debug"
            shift
            ;;
        --release)
            PROFILE="release"
            shift
            ;;
        --skip-build)
            SKIP_BUILD=1
            shift
            ;;
        --force)
            FORCE=1
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--release|--debug] [--skip-build] [--force]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

if [ "$FORCE" -eq 0 ] && [ "$SKIP_BUILD" -eq 0 ] && [ "$PROFILE" = "release" ] && [ -f ".zigma/metal_training.lock" ]; then
    LOCK_PID=$(sed -n 's/.*"pid"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p' ".zigma/metal_training.lock" | head -n 1)
    if [ -n "$LOCK_PID" ] && kill -0 "$LOCK_PID" 2>/dev/null; then
        echo "Refusing release LTO bundle while Metal training (PID $LOCK_PID) holds .zigma/metal_training.lock." >&2
        echo "Pause training first, or pass --force if you are sure you have sufficient unified memory." >&2
        exit 1
    fi
fi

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

rm -rf "$APP_DIR"

mkdir -p "$MACOS_DIR" "$CLIP_DIR"

cp "$INFO_PLIST" "$APP_DIR/Contents/Info.plist"
APP_VERSION=$(awk -F'"' '/^version = / {print $2; exit}' "$ROOT_DIR/zigma-ui/Cargo.toml")
GIT_SHA=$(git -C "$ROOT_DIR" rev-parse --short=7 HEAD 2>/dev/null || echo "dev")
if [ -n "$APP_VERSION" ] && [ -x /usr/libexec/PlistBuddy ]; then
    /usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $APP_VERSION" "$APP_DIR/Contents/Info.plist" >/dev/null 2>&1 || true
    /usr/libexec/PlistBuddy -c "Set :CFBundleVersion ${APP_VERSION}+${GIT_SHA}" "$APP_DIR/Contents/Info.plist" >/dev/null 2>&1 || true
fi

cp "$UI_BIN" "$MACOS_DIR/Zigma"
ln -sf "Zigma" "$MACOS_DIR/zigma-ui"
cp "$CLI_BIN" "$MACOS_DIR/zigma-cli"
chmod +x "$MACOS_DIR/Zigma" "$MACOS_DIR/zigma-cli"

if [ "$PROFILE" = "release" ] && [ "$(uname -s)" = "Darwin" ] && [ -x /usr/bin/strip ]; then
    # Explicitly invoke Apple's Mach-O strip; GNU binutils strip on PATH corrupts Mach-O load commands.
    /usr/bin/strip -x "$MACOS_DIR/Zigma" "$MACOS_DIR/zigma-cli" 2>/dev/null || true
fi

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

find "$APP_DIR" -name '._*' -type f -delete

echo "Bundled $APP_DIR from target/$PROFILE."
