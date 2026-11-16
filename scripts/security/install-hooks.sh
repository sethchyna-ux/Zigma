#!/usr/bin/env bash
# ==============================================================================
# Zigma Git Hooks Installer
# Configures core.hooksPath to enforce Day-Zero pre-commit secret scanning
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
HOOKS_DIR="${REPO_ROOT}/.githooks"

echo "[Zigma Setup] Configuring git hooks directory: ${HOOKS_DIR}..."

git config core.hooksPath .githooks
chmod +x "${HOOKS_DIR}/pre-commit" "${REPO_ROOT}/scripts/security/scan-secrets.sh"

echo "[Zigma Setup] Pre-commit secret scanning hooks successfully installed."
echo "[Zigma Setup] All commits will now be validated against Day-Zero security policies."
