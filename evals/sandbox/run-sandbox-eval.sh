#!/usr/bin/env bash
# ==============================================================================
# Zigma Ephemeral Sandbox Evaluation Runner
# Executes Golden Trajectories and deterministic assertion harnesses in an isolated container
# ==============================================================================

set -euo pipefail

IMAGE_NAME="zigma-eval-sandbox:latest"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "[Zigma Eval Sandbox] Preparing isolated evaluation environment..."

if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    echo "[Zigma Eval Sandbox] Building ephemeral container image '${IMAGE_NAME}'..."
    docker build -t "$IMAGE_NAME" -f "${REPO_ROOT}/evals/sandbox/Dockerfile" "$REPO_ROOT"

    echo "[Zigma Eval Sandbox] Running behavioral evaluation in sandboxed container..."
    docker run --rm \
        --network none \
        --read-only \
        --tmpfs /tmp:rw,noexec,nosuid \
        -v "${REPO_ROOT}:/workspace:ro" \
        "$IMAGE_NAME"
else
    echo "[Zigma Eval Sandbox] Docker not detected in environment. Running native evaluation harness..."
    cd "$REPO_ROOT"
    cargo test -p zigma-core --test behavioral_validation_test
fi

echo "[Zigma Eval Sandbox] Behavioral evaluation run completed successfully."
