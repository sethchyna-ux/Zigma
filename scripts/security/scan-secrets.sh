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

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
BOLD='\033[1m'
NC='\033[0m' # No Color

MODE="${1:---staged}"

echo -e "${BLUE}${BOLD}[Zigma Security]${NC} Initializing automated secret scanning gate (Mode: ${MODE})..."

# Case-sensitive portable POSIX ERE patterns
PATTERNS=(
    # AWS Access Keys
    '(AKIA|ASIA)[0-9A-Z]{16}'
    # GitHub Tokens (classic, OAuth, user-to-server, server-to-server, refresh, fine-grained)
    'gh[pousr]_[A-Za-z0-9]{36}'
    'github_pat_[A-Za-z0-9_]{82}'
    # OpenAI API Keys (including long sk-proj- keys)
    'sk-(proj-)?[A-Za-z0-9_-]{20,200}'
    # Anthropic API Keys (including long sk-ant-api03- keys)
    'sk-ant-[A-Za-z0-9_-]{20,200}'
    # HuggingFace Tokens
    'hf_[A-Za-z0-9]{34,64}'
    # Slack Tokens (multi-segment with hyphens)
    'xox[baprs]-[0-9A-Za-z-]{10,80}'
    # Google Cloud / Firebase API Keys
    'AIza[0-9A-Za-z_-]{35}'
    # JSON Web Tokens (3-segment eyJ...)
    'eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}'
    # Cryptographic Private Keys
    '-----BEGIN ((RSA|EC|DSA|OPENSSH|PGP|ENCRYPTED) )?PRIVATE KEY-----'
    # Database Connection URIs with Passwords (POSIX ERE compliant)
    '[a-zA-Z][a-zA-Z0-9+.-]*://[^:[:space:]/]+:[^@[:space:]]+@[a-zA-Z0-9.-]+'
)

# Case-insensitive portable POSIX ERE patterns
CI_PATTERNS=(
    '(api_key|client_secret|auth_token|access_token|private_token|zigma_rpc_token)[[:space:]]*[:=][[:space:]]*["'\''][A-Za-z0-9+/=_-]{24,}["'\'']'
)

FORBIDDEN_FILES=(
    '(^|/)\.env$'
    '(^|/)\.env\.local$'
    '(^|/)\.env\.production$'
    '(^|/)id_rsa$'
    '(^|/)id_ecdsa$'
    '(^|/)id_ed25519$'
    '.*\.pem$'
    '.*\.key$'
    '.*\.pfx$'
    '.*\.p12$'
    '(^|/)rpc_token$'
)

VIOLATIONS_FOUND=0
PORTABILITY_WARNINGS=0

is_ignored_path() {
    local file="$1"
    if [[ "$file" =~ \.git/ ]] || [[ "$file" =~ target/ ]] || [[ "$file" =~ \.agentsroom/ ]] || \
       [[ "$file" =~ \.png$ ]] || [[ "$file" =~ \.jpg$ ]] || [[ "$file" =~ \.jpeg$ ]] || \
       [[ "$file" =~ \.m4a$ ]] || [[ "$file" =~ \.mp4$ ]] || [[ "$file" =~ \.icns$ ]] || \
       [[ "$file" =~ \.safetensors$ ]] || [[ "$file" =~ (^|/)\._ ]] || \
       [[ "$file" =~ (Zigma|Zircon)\.app/Contents/MacOS/ ]] || [[ "$file" =~ Cargo\.lock$ ]] || \
       [[ "$file" =~ tests/fixtures/ ]] || [[ "$file" =~ evals/ ]] || \
       [[ "$file" =~ tests/security/test_secret_gate\.sh$ ]]; then
        return 0
    fi
    return 1
}

is_portability_allowlisted() {
    local file="$1"
    if [[ "$file" =~ ^docs/ ]] || [[ "$file" =~ ^tests/ ]] || \
       [[ "$file" =~ \.gitleaks\.toml$ ]] || [[ "$file" =~ scripts/security/scan-secrets\.sh$ ]]; then
        return 0
    fi
    return 1
}

check_portability_paths() {
    local file="$1"
    local staged_mode="${2:-0}"
    if is_portability_allowlisted "$file"; then
        return
    fi
    local home_path_pattern='(/Users/|/home/)[A-Za-z0-9._-]+/'
    local matches
    if [ "$staged_mode" = "1" ]; then
        matches=$(git diff --cached -U0 "$file" | grep '^[+]' | grep -v '^[+][+][+]' | grep -n -E -e "$home_path_pattern" || true)
    else
        matches=$(grep -n -E -e "$home_path_pattern" "$file" 2>/dev/null || true)
    fi
    if [ -n "$matches" ]; then
        echo -e "${YELLOW}${BOLD}[PORTABILITY WARNING]${NC} Hardcoded home path in ${file}:"
        while IFS= read -r match_line; do
            echo -e "  ${YELLOW}${match_line:0:120}${NC}"
        done <<< "$matches"
        PORTABILITY_WARNINGS=$((PORTABILITY_WARNINGS + 1))
    fi
}

check_forbidden_files() {
    local file="$1"
    for forbidden in "${FORBIDDEN_FILES[@]}"; do
        if printf '%s\n' "$file" | grep -E -q "$forbidden"; then
            echo -e "${RED}${BOLD}[BLOCKED FILE]${NC} Forbidden credential/env file committed: ${file}"
            VIOLATIONS_FOUND=$((VIOLATIONS_FOUND + 1))
        fi
    done
}

run_pattern_grep() {
    local file="$1"
    local insensitive="$2"
    shift 2
    local -a grep_flags=(-n -E)
    local rule_prefix="CS"
    if [ "$insensitive" = "1" ]; then
        grep_flags+=(-i)
        rule_prefix="CI"
    fi

    local rule_idx=0
    for pattern in "$@"; do
        rule_idx=$((rule_idx + 1))
        local matches
        if matches=$(grep "${grep_flags[@]}" -e "$pattern" "$file" 2>/dev/null || true); then
            if [ -n "$matches" ]; then
                echo -e "${RED}${BOLD}[SECRET DETECTED]${NC} File: ${file} (rule ${rule_prefix}-${rule_idx})"
                while IFS= read -r match_line; do
                    local line_no
                    line_no=$(printf '%s\n' "$match_line" | cut -d':' -f1)
                    # Never echo matched secret values to stdout or CI logs.
                    echo -e "  Line ${line_no}: ${YELLOW}[REDACTED]${NC}"
                done <<< "$matches"
                VIOLATIONS_FOUND=$((VIOLATIONS_FOUND + 1))
            fi
        fi
    done
}

scan_file_content() {
    local file="$1"
    if [ ! -f "$file" ] || is_ignored_path "$file"; then
        return
    fi

    run_pattern_grep "$file" 0 "${PATTERNS[@]}"
    run_pattern_grep "$file" 1 "${CI_PATTERNS[@]}"
    check_portability_paths "$file" 0
}

run_diff_grep() {
    local file="$1"
    local insensitive="$2"
    shift 2
    local -a grep_flags=(-n -E)
    local rule_prefix="CS"
    if [ "$insensitive" = "1" ]; then
        grep_flags+=(-i)
        rule_prefix="CI"
    fi

    local rule_idx=0
    for pattern in "$@"; do
        rule_idx=$((rule_idx + 1))
        local diff_matches
        diff_matches=$(git diff --cached -U0 "$file" | grep '^[+]' | grep -v '^[+][+][+]' | grep "${grep_flags[@]}" -e "$pattern" || true)
        if [ -n "$diff_matches" ]; then
            local match_count
            match_count=$(printf '%s\n' "$diff_matches" | wc -l | tr -d ' ')
            # Never echo raw secret values from staged diffs to terminal or CI logs.
            echo -e "${RED}${BOLD}[SECRET DETECTED IN STAGED DIFF]${NC} File: ${file} (rule ${rule_prefix}-${rule_idx}, ${match_count} added line(s) [REDACTED])"
            VIOLATIONS_FOUND=$((VIOLATIONS_FOUND + 1))
        fi
    done
}

scan_staged() {
    echo -e "${BLUE}Scanning staged git index for secret signatures...${NC}"
    local staged_files
    staged_files=$(git diff --cached --name-only --diff-filter=ACM || true)

    if [ -z "$staged_files" ]; then
        echo -e "${GREEN}No staged changes detected. Gate passed.${NC}"
        return 0
    fi

    while IFS= read -r file; do
        if [ -n "$file" ] && [ -f "$file" ]; then
            # Always enforce forbidden credential filenames even under ignored paths.
            check_forbidden_files "$file"
            if is_ignored_path "$file"; then
                continue
            fi
            run_diff_grep "$file" 0 "${PATTERNS[@]}"
            run_diff_grep "$file" 1 "${CI_PATTERNS[@]}"
            check_portability_paths "$file" 1
        fi
    done <<< "$staged_files"
}

scan_all() {
    echo -e "${BLUE}Scanning all repository files for secret signatures...${NC}"
    local files_list
    if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        files_list=$(git ls-files || true)
    else
        files_list=$(find . -type f | sed 's|^\./||' || true)
    fi

    while IFS= read -r file; do
        if [ -n "$file" ] && [ -f "$file" ]; then
            # Always enforce forbidden credential filenames even under ignored paths.
            check_forbidden_files "$file"
            if is_ignored_path "$file"; then
                continue
            fi
            scan_file_content "$file"
        fi
    done <<< "$files_list"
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
    if [ "$PORTABILITY_WARNINGS" -gt 0 ]; then
        echo -e "${YELLOW}${BOLD}[WARN] Detected ${PORTABILITY_WARNINGS} portability warning(s) for hardcoded user home paths.${NC}"
    fi
    echo -e "${GREEN}${BOLD}[PASS] Day-Zero Security Gate Verified: 0 secrets detected.${NC}"
    exit 0
fi
