#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT_DIR"

export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"
export ANDROID_HOME="${ANDROID_HOME:-/opt/homebrew/share/android-commandlinetools}"
export ANDROID_NDK_HOME="${ANDROID_NDK_HOME:-$ANDROID_HOME/ndk/27.2.12479018}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}"
export ZIGMA_DISABLE_ZIG=1

echo "[1/3] Cross-compiling libzigma_node_android.so (arm64-v8a)..."
mkdir -p android/zigma-node-app/app/src/main/jniLibs
cargo ndk -t arm64-v8a --platform 29 \
    -o android/zigma-node-app/app/src/main/jniLibs \
    build -p zigma-node-android --release

echo "[2/3] Building Android APK..."
cd android/zigma-node-app
gradle assembleDebug

APK="$ROOT_DIR/android/zigma-node-app/app/build/outputs/apk/debug/app-debug.apk"
echo "[3/3] APK built: $APK"
if [[ "${1:-}" == "--install" ]]; then
    adb install -r "$APK"
    adb forward tcp:50052 tcp:50051
    echo "Installed on device and forwarded tcp:50052 -> tcp:50051"
fi
