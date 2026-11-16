use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

/// Immutable diagnostic record emitted whenever a circuit breaker trips or a safety constraint fires.
/// Satisfies NIST AI RMF, ISO 42001, and EU AI Act audit requirements.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DiagnosticState {
    pub audit_event_id: String,
    pub task_id: String,
    pub trip_reason: String,
    pub timestamp_millis: u64,
    pub loop_phase: String,
    pub tokens_consumed: u64,
    pub iterations_executed: u32,
    pub consecutive_failures: u32,
    pub fallback_payload: String,
    pub recovery_recommendation: String,
}

impl DiagnosticState {
    pub fn new(
        task_id: impl Into<String>,
        trip_reason: impl Into<String>,
        loop_phase: impl Into<String>,
        tokens_consumed: u64,
        iterations_executed: u32,
        consecutive_failures: u32,
        fallback_payload: impl Into<String>,
        recovery_recommendation: impl Into<String>,
    ) -> Self {
        let timestamp_millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        Self {
            audit_event_id: format!("audit-cb-{}", Uuid::new_v4()),
            task_id: task_id.into(),
            trip_reason: trip_reason.into(),
            timestamp_millis,
            loop_phase: loop_phase.into(),
            tokens_consumed,
            iterations_executed,
            consecutive_failures,
            fallback_payload: fallback_payload.into(),
            recovery_recommendation: recovery_recommendation.into(),
        }
    }

    /// Emits structured tracing log for ingestion by observability pipelines.
    pub fn emit_audit_log(&self) {
        tracing::error!(
            audit_event_id = %self.audit_event_id,
            task_id = %self.task_id,
            trip_reason = %self.trip_reason,
            tokens_consumed = %self.tokens_consumed,
            iterations_executed = %self.iterations_executed,
            loop_phase = %self.loop_phase,
            recovery_recommendation = %self.recovery_recommendation,
            "CIRCUIT_BREAKER_TRIPPED: Denial-of-Wallet safeguard terminated execution loop"
        );
    }
}
