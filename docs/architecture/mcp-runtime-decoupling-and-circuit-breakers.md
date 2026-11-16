# Architectural Specification: MCP Runtime Decoupling and Denial-of-Wallet Circuit Breakers

**Document ID:** ARCH-ZIGMA-GOV-004  
**Author:** Senior Backend Developer  
**Status:** Implemented / Verified  
**Target Systems:** `zigma-core::mcp`, `zigma-core::governance`  
**Compliance Standards:** ADLC Level 2-3 Operational Governance, NIST AI RMF, ISO 42001, EU AI Act  

---

## 1. Executive Summary & Context

Under unconstrained agentic architectures, recursive reasoning loops and tight tool coupling create severe operational vulnerabilities:
1. **Toolchain Sprawl & Vendor Lock-In:** Embedding proprietary tool execution code directly into LLM prompts or reasoning pipelines tightly couples the reasoning engine to specific operational APIs, preventing modular orchestration.
2. **Denial-of-Wallet (DoW) & Runaway Loops:** Stochastic agent reasoning frequently falls into non-terminating recursive loops (e.g., oscillating between failed tool retries or circular clarifications), burning through hundreds of thousands of tokens and triggering runaway API invoices.
3. **Unbounded Process Freezes:** Traditional synchronous execution paradigms risk blocking async event loops when tool endpoints fail, hang, or time out.

This specification details the architecture implemented in `zigma-core` to resolve these vulnerabilities:
- **Standardized MCP Decoupling (`zigma_core::mcp`):** Tool integration is fully decoupled from LLM reasoning through the **Model Context Protocol (MCP)** JSON-RPC 2.0 interface. Tool manifests, execution dispatch, and schema validation are abstracted via `McpToolExecutor` and `DecoupledMcpRuntime`.
- **Denial-of-Wallet Dynamic Circuit Breakers (`zigma_core::governance::circuit_breaker`):** Real-time tracking of token usage (`TokenBudget`), financial expenditure (`CostBudget`), hard iteration caps (`IterationBudget`), and consecutive error thresholds.
- **Fail-Safe Diagnostics & Audit Trail (`zigma_core::governance::diagnostics`):** When thresholds are breached, the circuit breaker trips cleanly, halting the loop, emitting structured `DiagnosticState` records for regulatory compliance (NIST AI RMF / ISO 42001), and returning a safe fallback state without process deadlocks or thread hangs.

---

## 2. Architecture & System Flow

```
                      ┌──────────────────────────────────────┐
                      │          Agent Task Request          │
                      └──────────────────────────────────────┘
                                          │
                                          ▼
                      ┌──────────────────────────────────────┐
                      │    GovernedAgentLoop::run() Cycle     │
                      └──────────────────────────────────────┘
                                          │
                  ┌───────────────────────┴───────────────────────┐
                  ▼                                               ▼
     ┌─────────────────────────┐                     ┌─────────────────────────┐
     │  Iteration Budget Check │ ── Exceeded ──────► │   Circuit Breaker Trip  │
     └─────────────────────────┘                     │  - Halts Loop Instantly │
                  │ Normal (<= Cap)                  │  - Emits DiagnosticState│
                  ▼                                  │  - Returns Safe Fallback│
     ┌─────────────────────────┐                     └─────────────────────────┘
     │ Decoupled LLM Reasoning │                                  ▲
     └─────────────────────────┘                                  │
                  │                                               │
                  ▼                                               │
     ┌─────────────────────────┐                                  │
     │ Real-Time Token Budget  │ ── Exceeded ─────────────────────┤
     │      & Cost Check       │                                  │
     └─────────────────────────┘                                  │
                  │ Normal (<= Limit)                             │
                  ▼                                               │
     ┌─────────────────────────┐                                  │
     │ MCP Tool Dispatch Gate  │                                  │
     │ (Standardized Protocol) │                                  │
     └─────────────────────────┘                                  │
                  │                                               │
                  ▼                                               │
     ┌─────────────────────────┐                                  │
     │ Decoupled Tool Exec     │ ── Failures >= Threshold ────────┘
     │ (McpToolExecutor Trait) │
     └─────────────────────────┘
                  │ Success
                  ▼
     ┌─────────────────────────┐
     │ Observation Ingestion & │
     │ Loop Recurrence         │
     └─────────────────────────┘
```

---

## 3. Core Component Design

### 3.1 Model Context Protocol (MCP) Decoupling (`zigma_core::mcp`)

- **Standard Types (`protocol.rs`):**
  - `McpToolDefinition`: Explicit name, description, and JSON schema `inputSchema`.
  - `McpToolCall`: Normalized invocation arguments.
  - `McpToolResult`: Typed content payload (`McpContent::Text`, `McpContent::Image`, `McpContent::Resource`) with explicit `is_error` status.
  - `McpError`: Standardized JSON-RPC 2.0 error codes (`MethodNotFound`, `InvalidParams`, `ToolExecutionError`, `CircuitBreakerTripped`).

- **Decoupled Tool Execution (`runtime.rs`):**
  - `McpToolExecutor`: Async trait declaring `list_tools()` and `execute_tool()`.
  - `InMemoryMcpRegistry`: High-performance, concurrent in-memory tool dispatcher storing tool closures.
  - `DecoupledMcpRuntime`: Orchestrates multiple heterogeneous MCP executors (in-process, stdio, HTTP/SSE) under a unified interface.

### 3.2 Denial-of-Wallet Safeguards (`zigma_core::governance::budget`)

- **`TokenBudget`:**
  - Tracks prompt, completion, and total tokens in real time.
  - Enforces configurable upper ceilings (`max_tokens`, `max_prompt_tokens`, `max_completion_tokens`).
- **`IterationBudget`:**
  - Enforces strict hard caps on Cognitive Control Loop iterations ($N \le \text{hard\_cap}$).
  - Guaranteed termination of recursive runaway loops.
- **`CostBudget`:**
  - Real-time calculation of inference costs in micro-USD ($10^{-6}\text{ USD}$) based on prompt/completion token rate cards.

### 3.3 Dynamic Circuit Breakers (`zigma_core::governance::circuit_breaker`)

- **State Machine:**
  - `Closed`: Normal evaluation. Metrics tracked continuously.
  - `HalfOpen`: Single-probe execution state following manual or automated reset.
  - `Tripped`: Active trip state. All incoming execution attempts are rejected immediately with structured `DiagnosticState`.
- **Trip Conditions:**
  - `TokenBudgetExhausted`: Total token consumption exceeds allocation.
  - `IterationCapExceeded`: Maximum reasoning cycles reached.
  - `CostBudgetExhausted`: Maximum financial cost ceiling breached.
  - `ConsecutiveFailures`: Downstream tools or models fail $K$ times consecutively (default: 3).
  - `ExecutionTimeout`: Wall-clock execution time exceeds allowed duration.

### 3.4 Regulatory Flight Recorder & Diagnostics (`zigma_core::governance::diagnostics`)

- **`DiagnosticState`:**
  - `audit_event_id`: Unique UUID for regulatory traceability.
  - `timestamp_millis`: Unix epoch timestamp.
  - `trip_reason`: Explicit diagnostic cause string.
  - `loop_phase`: Exact phase where trip occurred (`Perception`, `Reasoning`, `Action`, `Observation`).
  - `tokens_consumed`, `iterations_executed`, `consecutive_failures`.
  - `fallback_payload`: Pre-calculated safe degradation response.
  - `recovery_recommendation`: Actionable guidance for system recovery or task decomposition.

---

## 4. Verification & Behavioral Test Suite

The implementation is verified via `zigma-core/tests/mcp_circuit_breaker_test.rs`:

| Test Case | Scenario Verified | Result |
| :--- | :--- | :--- |
| `test_mcp_decoupled_tool_registration_and_execution` | Decoupled tool definition, registration, execution, and error handling | **PASS** |
| `test_token_budget_enforcement` | Token usage tracking and breach detection | **PASS** |
| `test_iteration_hard_cap_enforcement` | Hard iteration cap limits and rejection of exceeding turns | **PASS** |
| `test_circuit_breaker_trips_on_token_exhaustion` | Dynamic breaker transition to `Tripped` on token overrun | **PASS** |
| `test_circuit_breaker_trips_on_iteration_cap` | Dynamic breaker transition to `Tripped` on iteration overrun | **PASS** |
| `test_circuit_breaker_consecutive_failure_threshold` | Breaker trips upon exceeding consecutive failure count | **PASS** |
| `test_governed_agent_loop_terminates_runaway_denial_of_wallet_loop` | Non-terminating recursive reasoning engine forced to halt cleanly | **PASS** |
