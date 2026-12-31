#!/usr/bin/env bash
# ==============================================================================
# Test Suite: Day-Zero Automated Secret Scanning Gate Verification
# Exercises scripts/security/scan-secrets.sh in an isolated temp git repo.
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd))"
SCANNER="${REPO_ROOT}/scripts/security/scan-secrets.sh"
TEMP_TEST_DIR=$(mktemp -d)
trap 'rm -rf "$TEMP_TEST_DIR"' EXIT

ISOLATED_REPO="${TEMP_TEST_DIR}/repo"
mkdir -p "$ISOLATED_REPO"
git -C "$ISOLATED_REPO" init -q
git -C "$ISOLATED_REPO" config user.email "security-test@zigma.local"
git -C "$ISOLATED_REPO" config user.name "Zigma Security Gate Test"

echo "[Test] Verifying automated secret scanning gate inside isolated repo..."

# 1. Clean staged file must pass --staged and --all
CLEAN_FILE="${ISOLATED_REPO}/clean.rs"
echo "pub fn calculate_tokens(input: &str) -> usize { input.len() }" > "$CLEAN_FILE"
git -C "$ISOLATED_REPO" add clean.rs
if ! (cd "$ISOLATED_REPO" && bash "$SCANNER" --staged >/dev/null); then
    echo "[Test ERROR] Clean staged file unexpectedly blocked!"
    exit 1
fi
if ! (cd "$ISOLATED_REPO" && bash "$SCANNER" --all >/dev/null); then
    echo "[Test ERROR] Clean repository failed scan-secrets.sh --all!"
    exit 1
fi
echo "[Test PASS] Clean staged & --all scans verified."

assert_staged_blocked() {
    local rel_path="$1"
    local label="$2"
    git -C "$ISOLATED_REPO" add -f "$rel_path"
    if (cd "$ISOLATED_REPO" && bash "$SCANNER" --staged >/dev/null 2>&1); then
        echo "[Test ERROR] scan-secrets.sh --staged failed to block ${label}!"
        exit 1
    fi
    echo "[Test PASS] scan-secrets.sh --staged blocked ${label}."
    git -C "$ISOLATED_REPO" reset -q HEAD -- "$rel_path"
    rm -f "${ISOLATED_REPO}/${rel_path}"
}

# 2. AWS Access Key
printf 'const AWS_KEY: &str = "%s%s";\n' "AKIA" "1234567890ABCDEF" > "${ISOLATED_REPO}/leak_aws.rs"
assert_staged_blocked "leak_aws.rs" "AWS access key"

# 3. GitHub token
printf 'let token = "%s%s";\n' "ghp_" "1234567890abcdefghijklmnopqrstuvwxyz" > "${ISOLATED_REPO}/leak_github.rs"
assert_staged_blocked "leak_github.rs" "GitHub token"

# 4. OpenAI key
printf 'let api_key = "%s%s";\n' "sk-" "1234567890abcdefghijklmnopqrstuvwxyz1234" > "${ISOLATED_REPO}/leak_openai.rs"
assert_staged_blocked "leak_openai.rs" "OpenAI key"

# 5. Anthropic key
printf 'let key = "%s%s";\n' "sk-ant-" "api03-123456789012345678901234567890123456" > "${ISOLATED_REPO}/leak_anthropic.rs"
assert_staged_blocked "leak_anthropic.rs" "Anthropic key"

# 6. PEM private key
printf '%s%s\n' "-----BEGIN RSA" " PRIVATE KEY-----" > "${ISOLATED_REPO}/leak_key.txt"
assert_staged_blocked "leak_key.txt" "PEM private key"

# 7. DB URL containing 's' in username and password (catches POSIX ERE bracket bug)
printf 'DATABASE_URL="%s%s"\n' "postgres://user:pass123" "@db.example.com/app" > "${ISOLATED_REPO}/leak_db.txt"
assert_staged_blocked "leak_db.txt" "Database URL with 's' credentials"

# 8. Case-insensitive generic credential assignment
printf '%s="%s%s"\n' "API_KEY" "abcdEFGH12345678" "901234567890" > "${ISOLATED_REPO}/leak_ci.txt"
assert_staged_blocked "leak_ci.txt" "Case-insensitive API_KEY assignment"

# 9. Forbidden .env file in isolated repo (never touching workspace REPO_ROOT/.env)
echo "SECRET_VAR=value" > "${ISOLATED_REPO}/.env"
assert_staged_blocked ".env" "forbidden .env file"

# 10. Forbidden .env inside an ignored fixture directory must still be blocked
mkdir -p "${ISOLATED_REPO}/tests/fixtures"
echo "SECRET_VAR=value" > "${ISOLATED_REPO}/tests/fixtures/.env"
assert_staged_blocked "tests/fixtures/.env" "forbidden .env file inside tests/fixtures/"

# 11. Scanner output must redact matched secret values (never leak secrets into CI logs)
CANARY_SECRET="AKIA9988776655443322"
printf 'const LEAK: &str = "%s";\n' "$CANARY_SECRET" > "${ISOLATED_REPO}/leak_redaction.rs"
git -C "$ISOLATED_REPO" add -f leak_redaction.rs
SCAN_OUT=$(cd "$ISOLATED_REPO" && bash "$SCANNER" --staged 2>&1 || true)
if printf '%s' "$SCAN_OUT" | grep -q "$CANARY_SECRET"; then
    echo "[Test ERROR] scan-secrets.sh leaked raw secret value into output!"
    exit 1
fi
echo "[Test PASS] scan-secrets.sh redacted matched secret value from output."
git -C "$ISOLATED_REPO" reset -q HEAD -- leak_redaction.rs
rm -f "${ISOLATED_REPO}/leak_redaction.rs"

echo "[Test PASS] Day-Zero secret scanning gate verification successful: all gates fully operational."
