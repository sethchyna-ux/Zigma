use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};
use thiserror::Error;

use crate::governance::budget::{BudgetError, CostBudget, IterationBudget, TokenBudget};
use crate::governance::diagnostics::DiagnosticState;

#[derive(Debug, Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CircuitBreakerError {
    #[error("Circuit breaker is TRIPPED: {reason}")]
    Tripped {
        reason: String,
        diagnostic: DiagnosticState,
    },
    #[error("Budget constraint violation: {0}")]
    BudgetViolation(#[from] BudgetError),
    #[error("Loop execution timed out after {elapsed_ms}ms (limit: {limit_ms}ms)")]
    ExecutionTimeout { elapsed_ms: u64, limit_ms: u64 },
    #[error("Consecutive failure threshold exceeded: {failures} consecutive failures (threshold: {threshold})")]
    ConsecutiveFailuresExceeded { failures: u32, threshold: u32 },
}

/// Dynamic circuit breaker states
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CircuitBreakerState {
    /// Normal operation: tracking metrics, enforcing thresholds.
    Closed,
    /// Probing state: permits single test execution after intervention.
    HalfOpen { probe_count: u32 },
    /// Tripped state: terminates execution, emits diagnostics, prevents Denial of Wallet.
    Tripped {
        reason: String,
        diagnostic: DiagnosticState,
    },
}

/// Configuration settings for the Denial-of-Wallet circuit breaker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircuitBreakerConfig {
    pub task_id: String,
    pub max_iterations: u32,
    pub max_tokens: Option<u64>,
    pub max_cost_micros: Option<u64>,
    pub prompt_cost_micro_per_1k: u64,
    pub completion_cost_micro_per_1k: u64,
    pub consecutive_failure_threshold: u32,
    pub execution_timeout: Option<Duration>,
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self {
            task_id: "default-task".into(),
            max_iterations: 25,
            max_tokens: Some(50_000),
            max_cost_micros: Some(500_000), // $0.50 default cap
            prompt_cost_micro_per_1k: 3_000,
            completion_cost_micro_per_1k: 15_000,
            consecutive_failure_threshold: 3,
            execution_timeout: Some(Duration::from_secs(120)),
        }
    }
}

/// Dynamic Circuit Breaker preventing Denial of Wallet and runaway agentic execution.
pub struct DenialOfWalletCircuitBreaker {
    config: CircuitBreakerConfig,
    state: CircuitBreakerState,
    iteration_budget: IterationBudget,
    token_budget: TokenBudget,
    cost_budget: CostBudget,
    consecutive_failures: u32,
    start_time: Instant,
}

impl DenialOfWalletCircuitBreaker {
    pub fn new(config: CircuitBreakerConfig) -> Self {
        let iteration_budget = IterationBudget::new(config.max_iterations);
        let token_budget = TokenBudget::new(config.max_tokens);
        let cost_budget = CostBudget::new(
            config.prompt_cost_micro_per_1k,
            config.completion_cost_micro_per_1k,
            config.max_cost_micros,
        );

        Self {
            config,
            state: CircuitBreakerState::Closed,
            iteration_budget,
            token_budget,
            cost_budget,
            consecutive_failures: 0,
            start_time: Instant::now(),
        }
    }

    pub fn state(&self) -> &CircuitBreakerState {
        &self.state
    }

    pub fn is_tripped(&self) -> bool {
        matches!(self.state, CircuitBreakerState::Tripped { .. })
    }

    /// Pre-execution gate checking if the breaker is already tripped or timeout elapsed.
    pub fn check_pre_execution(&mut self, current_phase: &str) -> Result<(), CircuitBreakerError> {
        if let CircuitBreakerState::Tripped { reason, diagnostic } = &self.state {
            return Err(CircuitBreakerError::Tripped {
                reason: reason.clone(),
                diagnostic: diagnostic.clone(),
            });
        }

        // Check overall timeout
        if let Some(timeout) = self.config.execution_timeout {
            let elapsed = self.start_time.elapsed();
            if elapsed > timeout {
                return Err(self.trip(
                    format!("Execution time limit of {}s exceeded", timeout.as_secs()),
                    current_phase,
                    "Task execution timeout",
                    "Increase execution_timeout parameter or optimize reasoning steps",
                ));
            }
        }

        // Check token budget
        if let Err(err) = self.token_budget.check_limits() {
            return Err(self.trip(
                format!("Token budget exceeded: {}", err),
                current_phase,
                "Token budget exhausted",
                "Increase max_tokens budget or condense agent system prompts",
            ));
        }

        Ok(())
    }

    /// Record a completed loop iteration and verify against the hard iteration cap.
    pub fn record_iteration(&mut self, current_phase: &str) -> Result<u32, CircuitBreakerError> {
        self.check_pre_execution(current_phase)?;

        match self.iteration_budget.increment() {
            Ok(iter) => Ok(iter),
            Err(err) => Err(self.trip(
                format!("Hard iteration cap exceeded: {}", err),
                current_phase,
                "Iteration limit breached",
                "Terminate runaway recursive reasoning loop; inspect agent exit criteria",
            )),
        }
    }

    /// Record real-time token consumption and verify limits.
    pub fn record_tokens(
        &mut self,
        prompt: u64,
        completion: u64,
        current_phase: &str,
    ) -> Result<(), CircuitBreakerError> {
        self.check_pre_execution(current_phase)?;

        if let Err(err) = self.token_budget.record_usage(prompt, completion) {
            return Err(self.trip(
                format!("Token limit exceeded: {}", err),
                current_phase,
                "Denial-of-Wallet token cap breached",
                "Halt reasoning loop and verify context window density",
            ));
        }

        if let Err(err) = self.cost_budget.record_tokens(prompt, completion) {
            return Err(self.trip(
                format!("Cost ceiling exceeded: {}", err),
                current_phase,
                "Denial-of-Wallet financial cap breached",
                "Review model rate card and task cost constraints",
            ));
        }

        Ok(())
    }

    /// Record execution error and check consecutive failure threshold.
    pub fn record_failure(
        &mut self,
        err_msg: &str,
        current_phase: &str,
    ) -> Result<(), CircuitBreakerError> {
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        tracing::warn!(
            failures = self.consecutive_failures,
            threshold = self.config.consecutive_failure_threshold,
            error = %err_msg,
            "Agent loop recorded execution failure"
        );

        if self.consecutive_failures >= self.config.consecutive_failure_threshold {
            return Err(self.trip(
                format!(
                    "Consecutive failure threshold ({}) reached with error: {}",
                    self.config.consecutive_failure_threshold, err_msg
                ),
                current_phase,
                "Consecutive execution errors threshold breached",
                "Verify downstream MCP tool server availability and model responsiveness",
            ));
        }

        Ok(())
    }

    /// Reset consecutive failure counter after a successful turn.
    pub fn record_success(&mut self) {
        self.consecutive_failures = 0;
        if let CircuitBreakerState::HalfOpen { .. } = self.state {
            self.state = CircuitBreakerState::Closed;
            tracing::info!(task_id = %self.config.task_id, "Circuit breaker recovered to Closed state");
        }
    }

    /// Trip the circuit breaker: emit diagnostics, update state, and return error without hanging.
    pub fn trip(
        &mut self,
        reason: String,
        loop_phase: &str,
        fallback_payload: &str,
        recovery_recommendation: &str,
    ) -> CircuitBreakerError {
        let diagnostic = DiagnosticState::new(
            &self.config.task_id,
            &reason,
            loop_phase,
            self.token_budget.total_tokens,
            self.iteration_budget.current_iteration,
            self.consecutive_failures,
            fallback_payload,
            recovery_recommendation,
        );

        diagnostic.emit_audit_log();

        self.state = CircuitBreakerState::Tripped {
            reason: reason.clone(),
            diagnostic: diagnostic.clone(),
        };

        CircuitBreakerError::Tripped { reason, diagnostic }
    }

    /// Reset the circuit breaker to closed state.
    pub fn reset(&mut self) {
        self.state = CircuitBreakerState::Closed;
        self.consecutive_failures = 0;
        self.start_time = Instant::now();
        tracing::info!(task_id = %self.config.task_id, "Circuit breaker reset to Closed");
    }

    pub fn total_tokens(&self) -> u64 {
        self.token_budget.total_tokens
    }

    pub fn current_iteration(&self) -> u32 {
        self.iteration_budget.current_iteration
    }
}
