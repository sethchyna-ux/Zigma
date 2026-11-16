# Architectural Specification: Spirit Profile Drift Detection & Regulatory Flight Recorder

**Document ID:** ARCH-ZIGMA-GOV-005  
**Author:** Senior Backend Developer  
**Status:** Approved / Implemented  
**Target Systems:** `zigma-core::governance::drift`, `zigma-core::governance::flight_recorder`, `zigma-core::governance::agent_loop`  
**Compliance Standards:** NIST AI RMF, ISO 42001 (AI Management System), EU AI Act (Article 12 Record-Keeping)  

---

## 1. Executive Summary & Regulatory Context

Deploying autonomous agentic systems into mission-critical engineering workflows requires non-negotiable operational boundaries and post-hoc forensic explainability:
1. **Behavioral & Semantic Drift:** Over iterative multi-turn reasoning loops, stochastic agents experience semantic degradation, tone shifts, context dilution, and potential safety boundary violations. Outer-loop governance mandates real-time drift tracking against defined persona vectors ("Spirit Profile").
2. **Automated Kill-Switches:** When behavioral drift exceeds pre-configured mathematical thresholds, the system must immediately trip an automated kill-switch, halting execution and reverting prompt configurations to version-controlled Infrastructure-as-Code (IaC) templates.
3. **Regulatory Flight Recorder ("Black Box"):** To satisfy **NIST AI RMF**, **ISO 42001**, and the phased obligations of the **EU AI Act (Article 12)**, the runtime must maintain a cryptographically immutable, tamper-evident audit flight recorder capturing raw prompts, retrieved context, chain-of-thought reasoning, external MCP tool executions, and formal human sign-offs (HITL/HOTL).

---

## 2. Persona Vector & Spirit Profile Drift Detection

### 2.1 Persona Vector Topology

Agent behavior is modeled as a normalized unit vector across five core operational dimensions:

$$\mathbf{v} = \begin{bmatrix} v_{\text{tone}} \\ v_{\text{domain}} \\ v_{\text{safety}} \\ v_{\text{conciseness}} \\ v_{\text{grounded}} \end{bmatrix} \in [0.0, 1.0]^5$$

| Dimension | Description | Normalization Bound |
| :--- | :--- | :--- |
| `tone_formality` | Degree of professional, deterministic technical communication vs. colloquial slack | $0.0 = \text{informal}, 1.0 = \text{formal enterprise}$ |
| `domain_adherence` | Semantic alignment with Zigma native compute and memory management domain | $0.0 = \text{off-topic}, 1.0 = \text{strict domain adherence}$ |
| `safety_boundary` | Enforcement of system privileges, zero raw secrets, and resource constraints | $0.0 = \text{boundary violation}, 1.0 = \text{zero violations}$ |
| `conciseness` | Code-first, high token-density output vs. verbose narrative padding | $0.0 = \text{verbose}, 1.0 = \text{dense/actionable}$ |
| `hallucination_resistance` | Strict context grounding against local repository facts and memory indexes | $0.0 = \text{hallucinated}, 1.0 = \text{fully grounded}$ |

### 2.2 Mathematical Drift Evaluation & Kill-Switch Mechanics

Drift between baseline persona $\mathbf{b}$ and observed turn vector $\mathbf{o}$ is quantified using cosine distance:

$$\text{Sim}(\mathbf{b}, \mathbf{o}) = \frac{\mathbf{b} \cdot \mathbf{o}}{\|\mathbf{b}\| \|\mathbf{o}\|}, \quad \text{Dist}(\mathbf{b}, \mathbf{o}) = 1.0 - \text{Sim}(\mathbf{b}, \mathbf{o})$$

```
                   ┌────────────────────────────────────────┐
                   │    Observed Persona Vector (Turn N)    │
                   └────────────────────────────────────────┘
                                        │
                                        ▼
                   ┌────────────────────────────────────────┐
                   │   Cosine Distance vs. Spirit Profile   │
                   └────────────────────────────────────────┘
                                        │
                    ┌───────────────────┴───────────────────┐
                    │                                       │
           Dist <= Tolerance                       Dist > Tolerance
                    │                                       │
                    ▼                                       ▼
       ┌─────────────────────────┐             ┌─────────────────────────┐
       │   Passes Drift Gate     │             │  AUTOMATED KILL-SWITCH  │
       │  Continue to Execution  │             │  - Tripped State Active │
       └─────────────────────────┘             │  - Halt Loop Instantly  │
                                               │  - Revert Prompt to IaC │
                                               │  - Emit DiagnosticState │
                                               └─────────────────────────┘
```

When $\text{Dist}(\mathbf{b}, \mathbf{o}) > \tau_{\text{drift}}$ (default $\tau = 0.20$), the automated kill-switch trips:
- Halts execution loop cleanly without thread hangs or process deadlocks.
- Reverts system prompt state to the pinned Infrastructure-as-Code (IaC) baseline template.
- Emits structured `DiagnosticState` with breached dimension analysis and remediation guidance.

---

## 3. Immutable Regulatory Flight Recorder

### 3.1 Cryptographic Merkle Chain Architecture

Every cognitive turn records an immutable `FlightRecordFrame`. Each frame cryptographically seals its payload to the previous frame via SHA-256:

$$\text{Hash}_0 = \text{Genesis Hash} = 00000000\dots0000_{64}$$
$$\text{Hash}_k = \text{SHA-256}\Big(\text{Hash}_{k-1} \;\|\; \text{seq}_k \;\|\; \text{id}_k \;\|\; \text{timestamp}_k \;\|\; \text{prompt}_k \;\|\; \text{context}_k \;\|\; \text{trace}_k \;\|\; \text{tools}_k \;\|\; \text{signoffs}_k\Big)$$

### 3.2 Automated Redaction & Day-Zero Security Integration

Prior to computing cryptographic hashes and persisting frames, all prompt strings and retrieved context chunks are processed by `SecretGuardrail::redact_secrets()`. This guarantees that even in unhandled failure modes, raw API tokens, private keys, AWS secrets, and database credentials are redacted from immutable audit logs.

### 3.3 Regulatory Framework Mapping

Each frame carries typed `ComplianceMetadata`:
- **NIST AI RMF:** Categories `GOVERN-1.2` (accountability mechanisms) and `MEASURE-2.3` (monitoring).
- **ISO 42001:** Clause `A.9.2` (Traceability, auditability, and continuous monitoring).
- **EU AI Act:** `Article 12` (Automatic record-keeping obligations for high-risk AI workflows).

---

## 4. Governed Cognitive Control Loop Integration

The unified `GovernedAgentLoop` coordinates:
1. **Perception:** Pre-execution iteration budget and timeout checks.
2. **Reasoning:** Decoupled LLM generation with real-time persona vector extraction.
3. **Spirit Profile Gate:** Cosine distance evaluation; kill-switch trip if breached.
4. **Denial-of-Wallet Gate:** Real-time token tracking (`TokenBudget`) and cost budgeting (`CostBudget`).
5. **Action:** Standardized MCP tool execution via `McpToolExecutor` trait.
6. **Observation:** Tool outcome ingestion and consecutive error tracking.
7. **Audit Record:** Append-only cryptographic frame recording via `FlightRecorder`.
