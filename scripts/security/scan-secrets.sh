#!/usr/bin/env bash
# ==============================================================================
# Zigma Day-Zero Security Gate: Automated Secret Scanner
# Compliant with Level 1-2 ADLC Governance & NIST AI RMF
#
# Usage:
#   ./scripts/security/scan-secrets.sh --staged   # Scans git staged diffs (pre-commit)
#   ./scripts/security/scan-secrets.sh --all      # Scans all tracked repo files (CI)
# ==============================================================================

set -euo pipefail

# ANSI Color Codes for terminal ergonomics
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
BOLD='\033[1m'
NC='\033[0m' # No Color

MODE="${1:---staged}"

echo -e "${BLUE}${BOLD}[Zigma Security]${NC} Initializing automated secret scanning gate (Mode: ${MODE})..."

# Secret Signature Patterns (Regex)
PATTERNS=(
    # AWS Access Keys
    '(AKIA|ASIA)[0-9A-Z]{16}'
    # GitHub Tokens
    'ghp_[A-Za-z0-9]{36}'
    'github_pat_[A-Za-z0-9_]{82}'
    'gho_[A-Za-z0-9]{36}'
    'ghs_[A-Za-z0-9]{36}'
    # OpenAI API Keys
    'sk-[A-Za-z0-9_-]{20,64}'
    # Anthropic API Keys
    'sk-ant-[A-Za-z0-9_-]{20,80}'
    # HuggingFace Tokens
    'hf_[A-Za-z0-9]{34,64}'
    # Slack Tokens
    'xox[baprs]-[0-9A-Za-z]{10,48}'
    # Cryptographic Private Keys
    '-----BEGIN (?:RSA|EC|DSA|OPENSSH|PGP|ENCRYPTED)? ?PRIVATE KEY-----'
    # Generic High-Entropy API key assignments
    '(?i)(?:api_key|client_secret|auth_token|access_token|private_token)\s*[:=]\s*["'\''][A-Za-z0-9+/=_-]{24,}["'\'']'
    # Database Connection URIs with Passwords
    '[a-zA-Z][a-zA-Z0-9+.-]*://[^:\s]+:[^@\s]+@[a-zA-Z0-9.-]+'
)

# Forbidden Filenames (e.g., raw credential files)
FORBIDDEN_FILES=(
    '\.env$'
    '\.env\.local$'
    '\.env\.production$'
    'id_rsa$'
    'id_ecdsa$'
    'id_ed25519$'
    '.*\.pem$'
    '.*\.key$'
    '.*\.pfx$'
    '.*\.p12$'
)

VIOLATIONS_FOUND=0

# Helper to check forbidden filenames
check_forbidden_files() {
    local file="$1"
    for forbidden in "${FORBIDDEN_FILES[@]}"; do
        if echo "$file" | grep -E -q "$forbidden"; then
            echo -e "${RED}${BOLD}[BLOCKED FILE]${NC} Forbidden credential/env file committed: ${file}"
            VIOLATIONS_FOUND=$((VIOLATIONS_FOUND + 1))
        fi
    done
}

# Helper to scan a single file content
scan_file_content() {
    local file="$1"
    # Skip non-existent files or directories or binary files
    if [ ! -f "$file" ]; then
        return
    fi

    # Ignore git internal, target dirs, node_modules, mock test fixtures, media files, evals
    if [[ "$file" =~ \.git/ ]] || [[ "$file" =~ target/ ]] || [[ "$file" =~ \.agentsroom/ ]] || \
       [[ "$file" =~ \.png$ ]] || [[ "$file" =~ \.m4a$ ]] || [[ "$file" =~ \.mp4$ ]] || \
       [[ "$file" =~ \.icns$ ]] || [[ "$file" =~ Zircon\.app/ ]] || \
       [[ "$file" =~ Cargo\.lock$ ]] || [[ "$file" =~ tests/fixtures/ ]] || \
       [[ "$file" =~ evals/ ]] || \
       [[ "$file" =~ tests/security/test_secret_gate\.sh ]]; then
        return
    fi

    for pattern in "${PATTERNS[@]}"; do
        # Use grep with line numbers and -e to prevent pattern leading dash interpretation
        local matches
        if matches=$(grep -n -E -e "$pattern" "$file" 2>/dev/null || true); then
            if [ -n "$matches" ]; then
                echo -e "${RED}${BOLD}[SECRET DETECTED]${NC} File: ${file}"
                while IFS= read -r match_line; do
                    local line_no
                    line_no=$(echo "$match_line" | cut -d':' -f1)
                    local content
                    content=$(echo "$match_line" | cut -d':' -f2- | head -c 120)
                    echo -e "  Line ${line_no}: ${YELLOW}${content}...${NC}"
                done <<< "$matches"
                VIOLATIONS_FOUND=$((VIOLATIONS_FOUND + 1))
            fi
        fi
    done
}

# Scan staged changes for pre-commit
scan_staged() {
    echo -e "${BLUE}Scanning staged git index for secret signatures...${NC}"
    
    # Get staged files
    local staged_files
    staged_files=$(git diff --cached --name-only --diff-filter=ACM || true)

    if [ -z "$staged_files" ]; then
        echo -e "${GREEN}No staged changes detected. Gate passed.${NC}"
        return 0
    fi

    while IFS= read -r file; do
        if [ -n "$file" ]; then
            # Skip ignored files in staged mode as well
            if [[ "$file" =~ \.git/ ]] || [[ "$file" =~ target/ ]] || [[ "$file" =~ \.agentsroom/ ]] || \
               [[ "$file" =~ \.png$ ]] || [[ "$file" =~ \.m4a$ ]] || [[ "$file" =~ \.mp4$ ]] || \
               [[ "$file" =~ \.icns$ ]] || [[ "$file" =~ Zircon\.app/ ]] || \
               [[ "$file" =~ Cargo\.lock$ ]] || [[ "$file" =~ tests/fixtures/ ]] || \
               [[ "$file" =~ evals/ ]] || \
               [[ "$file" =~ tests/security/test_secret_gate\.sh ]]; then
                continue
            fi

            check_forbidden_files "$file"
            
            # Scan staged content additions specifically
            for pattern in "${PATTERNS[@]}"; do
                local diff_matches
                diff_matches=$(git diff --cached -U0 "$file" | grep '^[+]' | grep -v '^[+][+][+]' | grep -n -E -e "$pattern" || true)
                if [ -n "$diff_matches" ]; then
                    echo -e "${RED}${BOLD}[SECRET DETECTED IN STAGED DIFF]${NC} File: ${file}"
                    echo -e "  ${YELLOW}${diff_matches}${NC}"
                    VIOLATIONS_FOUND=$((VIOLATIONS_FOUND + 1))
                fi
            done
        fi
    done <<< "$staged_files"
}

# Scan entire repository for CI
scan_all() {
    echo -e "${BLUE}Scanning all tracked files in repository for secret signatures...${NC}"
    local tracked_files
    tracked_files=$(git ls-files || true)

    while IFS= read -r file; do
        if [ -n "$file" ]; then
            check_forbidden_files "$file"
            scan_file_content "$file"
        fi
    done <<< "$tracked_files"
}

case "$MODE" in
    --staged)
        scan_staged
        ;;
    --all)
        scan_all
        ;;
    *)
        echo -e "${RED}Unknown mode: ${MODE}. Expected --staged or --all.${NC}"
        exit 1
        ;;
esac

echo "------------------------------------------------------------"
if [ "$VIOLATIONS_FOUND" -gt 0 ]; then
    echo -e "${RED}${BOLD}[FAIL] Day-Zero Security Policy Violation!${NC}"
    echo -e "${RED}Detected ${VIOLATIONS_FOUND} secret or credential leak(s).${NC}"
    echo -e "Remediation:"
    echo -e "  1. Never commit raw API keys, private tokens, passwords, or .env files."
    echo -e "  2. Use secure environment variable resolution or secret vaults."
    echo -e "  3. Remove the secret from staged index: git reset HEAD <file> and scrub the key."
    exit 1
else
    echo -e "${GREEN}${BOLD}[PASS] Day-Zero Security Gate Verified: 0 secrets detected.${NC}"
    exit 0
fi
