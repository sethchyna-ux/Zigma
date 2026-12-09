#!/usr/bin/env bash
# Launch Zigma macOS Metal Worker (zigma-node) for Arch Linux Coordinator <-> Mac Worker pipelines.
#
# Usage:
#   ./scripts/start-mac-worker.sh [--listen 0.0.0.0:50051] [--node-id mac-worker-metal] [--build] [extra zigma-node args...]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LISTEN_ADDR="${ZIGMA_WORKER_LISTEN:-0.0.0.0:50051}"
NODE_ID="${ZIGMA_NODE_ID:-mac-worker-metal}"
FORCE_BUILD=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --listen)
      LISTEN_ADDR="$2"
      shift 2
      ;;
    --node-id)
      NODE_ID="$2"
      shift 2
      ;;
    --build)
      FORCE_BUILD=1
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

export ZIGMA_WORKSPACE_DIR="${ZIGMA_WORKSPACE_DIR:-$ROOT_DIR}"

# Load shared bearer token without printing it.
if [[ -z "${ZIGMA_RPC_TOKEN:-}" ]]; then
  if [[ -f "$HOME/.zigma/rpc_token" ]]; then
    ZIGMA_RPC_TOKEN="$(tr -d '\r\n' < "$HOME/.zigma/rpc_token")"
    export ZIGMA_RPC_TOKEN
  elif [[ -f "$ROOT_DIR/.zigma/rpc_token" ]]; then
    ZIGMA_RPC_TOKEN="$(tr -d '\r\n' < "$ROOT_DIR/.zigma/rpc_token")"
    export ZIGMA_RPC_TOKEN
  fi
fi

NODE_BIN="$ROOT_DIR/target/release/zigma-node"
if [[ "$FORCE_BUILD" -eq 1 || ! -x "$NODE_BIN" ]]; then
  if [[ -x "$ROOT_DIR/target/debug/zigma-node" && "$FORCE_BUILD" -eq 0 ]]; then
    NODE_BIN="$ROOT_DIR/target/debug/zigma-node"
  else
    echo "[ZIGMA] Building zigma-node (native Metal compiled automatically on macOS)..."
    CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" cargo build --release -p zigma-node --manifest-path "$ROOT_DIR/Cargo.toml"
    NODE_BIN="$ROOT_DIR/target/release/zigma-node"
  fi
fi

ALLOWED_DIRS="${ZIGMA_ALLOWED_MODEL_DIRS:-$ROOT_DIR/models:$ROOT_DIR/checkpoints}"

echo "[ZIGMA] Starting macOS Metal worker: node_id=$NODE_ID listen=$LISTEN_ADDR"
exec "$NODE_BIN" \
  --worker \
  --listen "$LISTEN_ADDR" \
  --node-id "$NODE_ID" \
  --allowed-model-dir "$ALLOWED_DIRS" \
  "${EXTRA_ARGS[@]}"
