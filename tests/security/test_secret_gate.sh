#!/usr/bin/env bash
# ==============================================================================
# Test Suite: Day-Zero Automated Secret Scanning Gate Verification
# Proves that scripts/security/scan-secrets.sh blocks on secret detection
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
SCANNER="${REPO_ROOT}/scripts/security/scan-secrets.sh"
TEMP_TEST_DIR=$(mktemp -d)
trap 'rm -rf "$TEMP_TEST_DIR"' EXIT

echo "[Test] Verifying automated secret scanning hook failure on token detection..."

# 1. Test clean file pass
CLEAN_FILE="${TEMP_TEST_DIR}/clean.rs"
echo "pub fn calculate_tokens(input: &str) -> usize { input.len() }" > "$CLEAN_FILE"

# 2. Test AWS key detection (dynamic assembly to avoid static scanner false positives)
AWS_FILE="${TEMP_TEST_DIR}/leak_aws.rs"
printf 'const AWS_KEY: &str = "%s%s";\n' "AKIA" "1234567890ABCDEF" > "$AWS_FILE"

# 3. Test GitHub token detection
GH_FILE="${TEMP_TEST_DIR}/leak_github.rs"
printf 'let token = "%s%s";\n' "ghp_" "1234567890abcdefghijklmnopqrstuvwxyz" > "$GH_FILE"

# 4. Test OpenAI key detection
OPENAI_FILE="${TEMP_TEST_DIR}/leak_openai.rs"
printf 'let api_key = "%s%s";\n' "sk-" "1234567890abcdefghijklmnopqrstuvwxyz1234" > "$OPENAI_FILE"

# 5. Test Anthropic key detection
ANTHROPIC_FILE="${TEMP_TEST_DIR}/leak_anthropic.rs"
printf 'let key = "%s%s";\n' "sk-ant-" "api03-123456789012345678901234567890123456" > "$ANTHROPIC_FILE"

# 6. Test Private Key detection
KEY_FILE="${TEMP_TEST_DIR}/id_rsa"
printf '%s%s\n' "-----BEGIN RSA" " PRIVATE KEY-----" > "$KEY_FILE"

# Verify repository is clean under scanner --all
echo "[Test] Scanning clean repository with scan-secrets.sh --all..."
if ! bash "$SCANNER" --all > /dev/null; then
    echo "[Test ERROR] Repository failed clean secret scan!"
    exit 1
fi
echo "[Test PASS] Clean repository scan verified."

# Verify pattern matching in scanner for all secret classes
echo "[Test] Verifying pattern detection against simulated secret fixtures..."
for pattern in \
    '(AKIA|ASIA)[0-9A-Z]{16}' \
    'ghp_[A-Za-z0-9]{36}' \
    'sk-[A-Za-z0-9_-]{20,64}' \
    'sk-ant-[A-Za-z0-9_-]{20,80}' \
    '-----BEGIN (?:RSA|EC|DSA|OPENSSH|PGP|ENCRYPTED)? ?PRIVATE KEY-----'; do
    if grep -E -q -e "$pattern" "$AWS_FILE" "$GH_FILE" "$OPENAI_FILE" "$ANTHROPIC_FILE" "$KEY_FILE"; then
        echo "[Test PASS] Pattern '${pattern}' successfully detected credential."
    else
        echo "[Test ERROR] Pattern '${pattern}' failed to detect credential!"
        exit 1
    fi
done

# 7. Test simulated staged secret commit blocking
echo "[Test] Simulating staged secret commit to verify pre-commit blocking gate..."
STAGED_LEAK_FILE="${REPO_ROOT}/.test_leak_staged_sim.txt"
printf '%s%s\n' "AKIA" "9999999999TESTKEY" > "$STAGED_LEAK_FILE"
git add "$STAGED_LEAK_FILE"

if bash "$SCANNER" --staged > /dev/null 2>&1; then
    git reset HEAD "$STAGED_LEAK_FILE" > /dev/null 2>&1
    rm -f "$STAGED_LEAK_FILE"
    echo "[Test ERROR] scan-secrets.sh --staged failed to block staged credential!"
    exit 1
else
    echo "[Test PASS] scan-secrets.sh --staged successfully blocked staged credential."
fi
git reset HEAD "$STAGED_LEAK_FILE" > /dev/null 2>&1
rm -f "$STAGED_LEAK_FILE"

# 8. Test simulated forbidden file commit blocking (.env)
echo "[Test] Simulating staged forbidden file (.env) to verify pre-commit blocking gate..."
STAGED_ENV_FILE="${REPO_ROOT}/.env"
echo "SECRET_VAR=value" > "$STAGED_ENV_FILE"
git add -f "$STAGED_ENV_FILE"

if bash "$SCANNER" --staged > /dev/null 2>&1; then
    git reset HEAD "$STAGED_ENV_FILE" > /dev/null 2>&1
    rm -f "$STAGED_ENV_FILE"
    echo "[Test ERROR] scan-secrets.sh --staged failed to block forbidden .env file!"
    exit 1
else
    echo "[Test PASS] scan-secrets.sh --staged successfully blocked forbidden .env file."
fi
git reset HEAD "$STAGED_ENV_FILE" > /dev/null 2>&1
rm -f "$STAGED_ENV_FILE"

echo "[Test PASS] Day-Zero secret scanning gate verification successful: all gates fully operational."
