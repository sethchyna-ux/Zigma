#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT_DIR"

UI_BIN=""
for candidate in \
    "$ROOT_DIR/target/release/zigma-ui" \
    "$ROOT_DIR/target/debug/zigma-ui"; do
    if [ -x "$candidate" ]; then
        UI_BIN="$candidate"
        break
    fi
done

if [ -z "$UI_BIN" ]; then
    echo "Missing zigma-ui binary. Build with: cargo build --release -p zigma-ui" >&2
    exit 1
fi

exec "$UI_BIN" --node-gui "$@"
