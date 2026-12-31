# Security Policy

## Supported Versions

Security updates are applied to the active `main` development branch and the latest tagged release of Zigma.

| Branch / Release | Supported |
| ---------------- | --------- |
| `main` (HEAD)    | Yes       |
| Latest release   | Yes       |
| Older snapshots  | No        |

## Security Architecture & Operational Requirements

When operating Zigma across coordinator and remote worker nodes (`zigma-cli`, `zigma-ui`, `zigma-node`, `zigma-node-android`):

- **RPC Authentication:** Always configure a strong shared `ZIGMA_RPC_TOKEN` (or `--rpc-token` / `.zigma/rpc_token` with `0600` permissions) for non-loopback distributed training and inference workers. Never pass tokens in committed files, screenshots, or logs.
- **Transport Security:** Use TLS/mTLS (`--tls-cert` / `--tls-key` / `--tls-ca`) or an authenticated private tunnel (e.g. WireGuard) when connecting coordinators to remote `zigma-node` workers over untrusted networks.
- **MCP & Agent Guardrails:** All external tool calls and outbound payloads pass through `zigma-governance` (`SecretGuardrail`, `PrivacyFilter`, and fail-closed HITL approvals). Keep `ZIGMA_ALLOW_UNSAFE_*` overrides disabled outside controlled tests.
- **Pre-Commit & CI Secret Gate:** Run `./scripts/security/scan-secrets.sh --staged` (pre-commit) and `./scripts/security/scan-secrets.sh --all` (CI) to block accidental commits of credentials, private keys, or `.env` files.

## Reporting a Vulnerability

Do **not** open a public GitHub issue for security vulnerabilities.

1. Use GitHub Security Advisories (**Security -> Advisories -> Report a vulnerability**) on this repository to submit a private report.
2. Include the affected crate/component (`zigma-core`, `zigma-node`, `zigma-governance`, `zigma-ui`, etc.), reproduction steps or proof-of-concept, and any known impact or mitigation.
3. Maintainers aim to acknowledge private reports within **72 hours**, provide a triage update within **7 days**, and coordinate a fix before public disclosure.
