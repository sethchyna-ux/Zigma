#!/bin/sh
set -eu

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT_DIR"

export ZIGMA_WORKSPACE_DIR="${ZIGMA_WORKSPACE_DIR:-$ROOT_DIR}"

if [ -z "${ZIGMA_CLI_BIN:-}" ]; then
    if [ -x "$ROOT_DIR/target/release/zigma-cli" ]; then
        ZIGMA_CLI_BIN="$ROOT_DIR/target/release/zigma-cli"
    else
        ZIGMA_CLI_BIN="$ROOT_DIR/target/debug/zigma-cli"
    fi
fi
export ZIGMA_CLI_BIN

if [ -x "$ROOT_DIR/target/release/zircon-ui" ]; then
    exec "$ROOT_DIR/target/release/zircon-ui" "$@"
elif [ -x "$ROOT_DIR/target/debug/zircon-ui" ]; then
    exec "$ROOT_DIR/target/debug/zircon-ui" "$@"
fi

cargo build -p zircon-ui
exec "$ROOT_DIR/target/debug/zircon-ui" "$@"
