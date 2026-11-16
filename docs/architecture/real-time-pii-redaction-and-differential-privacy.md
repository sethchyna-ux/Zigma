# Real-Time PII Redaction & Differential Privacy Pipeline

## 1. Overview & Regulatory Rationale

Level 3 ADLC governance mandates data privacy protections prior to dispatching prompts or context chunks to model inference runtimes or external agent peers. Unsanitized retrieval pipelines risk leaking **Personally Identifiable Information (PII)**, HIPAA protected health information, financial payment details, or high-entropy tokens.

The `PrivacyFilter` pipeline (`zigma-core::security::privacy`) enforces:
1. **Zero-Overhead Pattern Matching:** High-throughput regex heuristics covering emails, US SSNs, phone numbers, and IP addresses.
2. **Luhn Algorithm Checksumming:** Validates 13-19 digit card numbers to eliminate false positive redactions on non-financial numeric IDs.
3. **Shannon Entropy Scoring:** Evaluates character randomness ($H \ge 3.8$ bits/char) to catch unclassified raw API tokens and keys.
4. **Configurable Sanitization:** Supports both standardized redaction (`[REDACTED_EMAIL]`) and deterministic session-scoped pseudonymization (`[EMAIL_USER_1]`).
5. **Differential Privacy ($\epsilon, \delta$ Accounting):** Applies calibrated Laplace noise to numerical outputs and dense vector embeddings to resist membership inference attacks, backed by a per-tenant privacy budget circuit breaker.

---

## 2. Architecture & Processing Flow

```mermaid
flowchart TD
    Raw["Raw Prompt / Retrieval Context"] --> Filter["PrivacyFilter Pipeline"]

    subgraph DetectionLayer ["Parallel Detection & Verification"]
        RegEx["PII Heuristics (Email, SSN, Phone, IP)"]
        Luhn["Luhn Algorithm (Credit Cards)"]
        Entropy["Shannon Entropy Scanner (H >= 3.8)"]
        Guardrail["SecretGuardrail (API / Cloud Keys)"]
    end

    Filter --> DetectionLayer
    DetectionLayer --> Budget{"Privacy Budget Check (epsilon, delta)"}

    Budget -- Budget Available --> Action["Sanitization Action"]
    Budget -- Budget Depleted --> Trip["Trip PrivacyBudgetExhausted Error"]

    subgraph OutputStrategies ["Configurable Sanitization Strategies"]
        Action --> Redact["Redact: [REDACTED_TYPE]"]
        Action --> Pseudo["Pseudonymize: [TYPE_USER_N]"]
        Action --> DP["Differential Privacy: Add Laplace Noise"]
    end
```

---

## 3. Differential Privacy Laplace Mechanism

For numeric vector embeddings and aggregations, Laplace noise is drawn from:
$$X \sim \text{Laplace}\left(0, \frac{\Delta f}{\epsilon}\right)$$
where $\Delta f$ is the sensitivity of the metric and $\epsilon$ is the privacy loss parameter charged to the tenant's privacy ledger. If cumulative $\epsilon$ exceeds `max_epsilon`, the filter blocks subsequent dispatches to protect private training or context data.

