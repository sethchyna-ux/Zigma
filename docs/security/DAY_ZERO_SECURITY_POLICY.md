# Day-Zero Security Policies & Governance Guardrails (ADLC Level 1–2)

## 1. Executive Summary & Regulatory Authority

In accordance with Zigma's **Agentic Development Lifecycle (ADLC)** and enterprise governance standards (aligned with **NIST AI RMF**, **ISO 42001**, and the **EU AI Act**), this document establishes mandatory **Day-Zero Security Policies** and automated enforcement gates.

AI-driven development acceleration must not compromise platform security, credential privacy, or auditability. Operating at **Level 1 (Assisted Coding)** and **Level 2 (Automated Guardrails & Mandatory CI Gates)** requires structural isolation between deterministic security policies and non-deterministic agentic code generation.

---

## 2. Core Security Policies

### Policy 1: Absolute Prohibition of Raw Secrets in Prompt Templates & Context Layers
* **Zero Raw Secrets Rule:** No API keys, secret access tokens, private keys, database passwords, OAuth secrets, or high-entropy credential tokens may be embedded, hardcoded, or dynamically resolved into prompt templates, system instructions, RAG context chunks, or agent memory stores.
* **Separation of Intent & Credentials:** Prompts and context buffers are strictly for instruction logic and domain context. External API access must be resolved at execution boundaries using standard environment variables or dedicated secret managers (e.g., Vault, AWS Secrets Manager, 1Password CLI), never inline in prompts.
* **Context Scrubbing & Redaction:** All dynamic text ingested into model context or logged into audit trails ("black box" flight recorders) must pass through the `SecretGuardrail` engine to sanitize and mask sensitive data patterns (`[REDACTED_API_KEY]`, `[REDACTED_SECRET]`).

### Policy 2: Automated Secret Scanning on Pre-Commit & CI
* **Local Developer Gate:** Every developer and agent environment must enforce the local pre-commit hook (`.githooks/pre-commit`). Commits containing unencrypted private keys, tokens, or credential signatures are rejected prior to object hashing.
* **Continuous Integration Gate:** The CI pipeline runs multi-engine secret scanning (`gitleaks` and repository scanner `scripts/security/scan-secrets.sh`) against full git trees and PR diffs. Any detected secret immediately aborts the build with exit code 1.

### Policy 3: Mandatory Human Peer Review Sign-Off on AI-Generated Code (HITL Gate)
* **Automated Attribution:** All pull requests containing commits authored, co-authored, or assisted by AI agents are automatically tagged with the `ai-generated` label by `.github/workflows/pr-ai-governance.yml`.
* **Human-in-the-Loop (HITL) Gate:** Merging of any AI-labeled pull request requires explicit peer review sign-off by a verified human engineer. Autonomous self-merges, automated bot approvals, and peer sign-offs from other AI agents are strictly blocked by the branch protection check `ai-governance/human-sign-off`.
* **Supervision Burden & Quality Metrics:** Reviewers must maintain an **Escalation Quality** $\ge 95\%$ and verify that AI code satisfies safety, architectural boundaries, and test pass rates.

### Policy 4: Mandatory SAST & SCA Gates in CI (Blocking on High/Critical)
* **Static Application Security Testing (SAST):**
  * Strict `cargo clippy -- -D warnings -D clippy::correctness -D clippy::suspicious -D clippy::perf`.
  * SAST static analysis scanners checking for memory safety violations, unchecked array accesses, and common vulnerability vectors.
  * Builds fail on any un-remediated high or critical vulnerability findings.
* **Software Composition Analysis (SCA):**
  * Automated dependency supply chain verification via `cargo-deny` (`deny.toml`) and `cargo-audit`.
  * Mandatory enforcement:
    * `[advisories] vulnerability = "deny"`: Immediate build failure if any crate has an unpatched security advisory.
    * `[sources] unknown-registry = "deny"`: Enforcing authentic package sources.
    * License compliance: Only approved open-source licenses permitted (MIT, Apache-2.0, BSD-3-Clause, ISC).

### Policy 5: Prompt & Context Isolation
* Prompt templates, tool manifests, retrieval schemas, and agent context memory are managed as version-controlled **Infrastructure-as-Code (IaC)**.
* Explicit architectural demarcation separates system instructions, retrieval augmentations, and untrusted user inputs to defend against direct and indirect prompt injection attacks.

---

## 3. Enforcement Matrix & Responsibilities

| Enforcement Layer | Mechanism | Blocking Condition | Remediation SLA |
| :--- | :--- | :--- | :--- |
| **Local Commit** | `.githooks/pre-commit` | Any detected secret or raw key in staged diff | Immediate (pre-commit block) |
| **Pull Request** | GitHub Actions Labeler | AI code detected without `ai-generated` tag | Immediate |
| **Merge Gate** | `ai-governance/human-sign-off` | Absence of human reviewer approval on AI PR | Mandatory before merge |
| **CI Secret Gate** | Gitleaks & `scan-secrets.sh` | Secrets detected in commit history or PR | Zero-tolerance build fail |
| **CI SCA Gate** | `cargo-deny check advisories` | Any High/Critical RUSTSEC vulnerability | Immediate patch/upgrade |
| **CI SAST Gate** | `cargo clippy` & security linter | Linter errors, unsafe patterns, security warnings | Zero warnings allowed |
| **Runtime Guardrail**| `zigma_core::security::SecretGuardrail` | Raw secret detected in prompt/context | Runtime error returned |

---

## 4. Secret Patterns Scanned

The automated scanners and runtime guardrails recognize signatures including but not limited to:
1. **Cloud & Platform Keys:** AWS (`AKIA...`, `ASIA...`), Google Cloud API Keys, Azure secrets.
2. **AI Provider Keys:** OpenAI API keys (`sk-...`), Anthropic API keys (`sk-ant-...`), HuggingFace tokens (`hf_...`).
3. **VCS & Developer Tokens:** GitHub PATs (`ghp_...`, `gho_...`, `github_pat_...`), GitLab tokens, Slack/Discord bot tokens (`xoxb-...`).
4. **Cryptographic Material:** PEM/PKCS8 private keys (`-----BEGIN RSA/EC/OPENSSH/PRIVATE KEY-----`).
5. **Session & Auth Credentials:** JSON Web Tokens (JWT, `eyJ...`), Basic/Bearer auth tokens, database connection URIs with embedded passwords (`postgres://user:pass@...`).
