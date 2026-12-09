#!/usr/bin/env bash
# Build and launch Zigma Coordinator (zigma-cli / zigma-ui) on Arch Linux (NVIDIA CUDA)
# paired with the Apple Silicon Mac Metal worker over the direct 10.77.0.x link.
#
# Usage:
#   ./scripts/start-arch-coordinator.sh build [--with-candle-cuda]
#   ./scripts/start-arch-coordinator.sh ui [extra zigma-ui args...]
#   ./scripts/start-arch-coordinator.sh probe [worker_url]
#   ./scripts/start-arch-coordinator.sh smoke [worker_url]
#   ./scripts/start-arch-coordinator.sh train [extra zigma-cli args...]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKER_URL="${ZIGMA_WORKER_ENDPOINT:-http://10.77.0.3:50051}"
export ZIGMA_WORKSPACE_DIR="${ZIGMA_WORKSPACE_DIR:-$ROOT_DIR}"
export ZIGMA_WORKER_ENDPOINT="$WORKER_URL"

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

MODE="${1:-help}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$MODE" in
  build)
    FEATURES="native-cuda"
    if [[ "${1:-}" == "--with-candle-cuda" ]]; then
      FEATURES="native-cuda,cuda"
      shift
    fi
    echo "[ZIGMA] Building Arch Linux coordinator binaries (zigma-cli, zigma-ui) with --features $FEATURES..."
    cargo build --release -p zigma-cli -p zigma-ui --features "$FEATURES" --manifest-path "$ROOT_DIR/Cargo.toml" "$@"
    echo "[ZIGMA] Built:"
    echo "  - $ROOT_DIR/target/release/zigma-cli"
    echo "  - $ROOT_DIR/target/release/zigma-ui"
    ;;

  ui)
    UI_BIN="$ROOT_DIR/target/release/zigma-ui"
    if [[ ! -x "$UI_BIN" ]]; then
      echo "[ZIGMA] Release zigma-ui not found; building with --features native-cuda..."
      cargo build --release -p zigma-cli -p zigma-ui --features native-cuda --manifest-path "$ROOT_DIR/Cargo.toml"
    fi
    exec "$UI_BIN" "$@"
    ;;

  probe)
    TARGET="${1:-$WORKER_URL}"
    CLI_BIN="$ROOT_DIR/target/release/zigma-cli"
    [[ -x "$CLI_BIN" ]] || CLI_BIN="$ROOT_DIR/target/debug/zigma-cli"
    exec "$CLI_BIN" --agent-status --worker "$TARGET"
    ;;

  smoke)
    TARGET="${1:-$WORKER_URL}"
    CLI_BIN="$ROOT_DIR/target/release/zigma-cli"
    [[ -x "$CLI_BIN" ]] || CLI_BIN="$ROOT_DIR/target/debug/zigma-cli"
    TMP_CKPT="$(mktemp -d /tmp/zigma_arch_coord_smoke.XXXXXX)"
    echo "[ZIGMA] Running 3-step micro distributed smoke test: Arch native-cuda (Stage 1) <-> Mac Metal ($TARGET, Stage 2)"
    "$CLI_BIN" \
      --train \
      --training-backend native-cuda \
      --worker "$TARGET" \
      --worker-backend auto \
      --boundary-dtype fp16 \
      --model-size micro \
      --num-layers 4 \
      --stage-split-layer 2 \
      --seq-len 64 \
      --batch-size 2 \
      --micro-batches 2 \
      --steps 3 \
      --checkpoint-interval 3 \
      --checkpoint-dir "$TMP_CKPT" \
      --data "$ROOT_DIR/corpus.txt"
    echo "[ZIGMA] Smoke test passed! Cleaning up $TMP_CKPT"
    rm -rf "$TMP_CKPT"
    ;;

  train)
    CLI_BIN="$ROOT_DIR/target/release/zigma-cli"
    [[ -x "$CLI_BIN" ]] || CLI_BIN="$ROOT_DIR/target/debug/zigma-cli"
    exec "$CLI_BIN" \
      --train \
      --training-backend native-cuda \
      --worker "$WORKER_URL" \
      --worker-backend auto \
      --boundary-dtype fp16 \
      "$@"
    ;;

  *)
    cat <<'EOF'
Usage: ./scripts/start-arch-coordinator.sh <command> [args...]

Commands:
  build [--with-candle-cuda]   Build zigma-cli and zigma-ui on Arch with --features native-cuda
  ui [args...]                 Launch Zigma Desktop UI configured for Mac worker (10.77.0.3:50051)
  probe [worker_url]           Check connectivity to the Mac Metal worker
  smoke [worker_url]           Run a 3-step micro distributed smoke test (Arch CUDA <-> Mac Metal)
  train [zigma-cli args...]    Launch distributed training with Arch native-cuda + Mac Metal worker

Environment:
  ZIGMA_WORKER_ENDPOINT        Override Mac worker URL (default: http://10.77.0.3:50051)
  ZIGMA_RPC_TOKEN              Bearer token (auto-loaded from ~/.zigma/rpc_token if unset)
EOF
    ;;
esac
