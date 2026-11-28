use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::governance::circuit_breaker::{
    CircuitBreakerConfig, CircuitBreakerError, DenialOfWalletCircuitBreaker,
};
use crate::governance::diagnostics::DiagnosticState;
use crate::governance::drift::{DriftError, PersonaVector, SpiritProfile};
use crate::governance::flight_recorder::FlightRecorder;
use crate::mcp::protocol::{McpContent, McpToolCall};
use crate::mcp::runtime::McpToolExecutor;

/// A reasoning decision produced by an LLM reasoning engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AgentReasoningOutput {
    /// Agent decides to call an MCP tool.
    ToolCall {
        call: McpToolCall,
        prompt_tokens: u64,
        completion_tokens: u64,
        #[serde(default)]
        persona_vector: Option<PersonaVector>,
    },
    /// Agent completes the task and produces final output.
    FinalAnswer {
        content: String,
        prompt_tokens: u64,
        completion_tokens: u64,
        #[serde(default)]
        persona_vector: Option<PersonaVector>,
    },
}

/// Abstract reasoning engine trait decoupling model invocation from tools.
#[tonic::async_trait]
pub trait ReasoningEngine: Send + Sync {
    async fn step(
        &self,
        task_id: &str,
        iteration: u32,
        history: &[AgentStepRecord],
    ) -> Result<AgentReasoningOutput, String>;
}

/// Record of an execution step in the Cognitive Control Loop.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentStepRecord {
    pub iteration: u32,
    pub phase: String,
    pub tool_name: Option<String>,
    pub observation: Option<String>,
    pub tokens_consumed: u64,
}

/// Outcome of running a governed agent loop.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GovernedLoopOutcome {
    pub task_id: String,
    pub iterations: u32,
    pub total_tokens: u64,
    pub output: Result<String, CircuitBreakerError>,
    pub diagnostic: Option<DiagnosticState>,
    pub history: Vec<AgentStepRecord>,
}

/// Governed Agent Execution Loop orchestrating decoupled MCP tools with Denial-of-Wallet circuit breakers,
/// Spirit Profile drift kill-switches, and immutable flight recorder audit logging.
pub struct GovernedAgentLoop {
    circuit_breaker: DenialOfWalletCircuitBreaker,
    tool_executor: Arc<dyn McpToolExecutor>,
    reasoning_engine: Arc<dyn ReasoningEngine>,
    spirit_profile: Option<SpiritProfile>,
    flight_recorder: Option<Arc<FlightRecorder>>,
    task_id: String,
    session_id: String,
}

impl GovernedAgentLoop {
    pub fn new(
        config: CircuitBreakerConfig,
        tool_executor: Arc<dyn McpToolExecutor>,
        reasoning_engine: Arc<dyn ReasoningEngine>,
    ) -> Self {
        let task_id = config.task_id.clone();
        Self {
            circuit_breaker: DenialOfWalletCircuitBreaker::new(config),
            tool_executor,
            reasoning_engine,
            spirit_profile: None,
            flight_recorder: None,
            task_id: task_id.clone(),
            session_id: format!("session-{}", task_id),
        }
    }

    pub fn with_spirit_profile(mut self, profile: SpiritProfile) -> Self {
        self.spirit_profile = Some(profile);
        self
    }

    pub fn with_flight_recorder(mut self, recorder: Arc<FlightRecorder>) -> Self {
        self.flight_recorder = Some(recorder);
        self
    }

    pub fn with_session_id(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = session_id.into();
        self
    }

    /// Execute the Cognitive Control Loop:
    /// Perception -> Reasoning -> Action -> Observation
    /// Enforces token budgets, hard iteration caps, dynamic circuit breaker protection,
    /// Spirit Profile drift gates, and immutable flight recorder tracking.
    pub async fn run(&mut self) -> GovernedLoopOutcome {
        let mut history: Vec<AgentStepRecord> = Vec::new();

        loop {
            // 1. Pre-execution gate & Iteration check
            let iteration = match self.circuit_breaker.record_iteration("Perception") {
                Ok(iter) => iter,
                Err(err) => {
                    let diagnostic = match &err {
                        CircuitBreakerError::Tripped { diagnostic, .. } => Some(diagnostic.clone()),
                        _ => None,
                    };
                    return GovernedLoopOutcome {
                        task_id: self.task_id.clone(),
                        iterations: self.circuit_breaker.current_iteration(),
                        total_tokens: self.circuit_breaker.total_tokens(),
                        output: Err(err),
                        diagnostic,
                        history,
                    };
                }
            };

            // 2. Reasoning Phase
            let start_step = std::time::Instant::now();
            let reasoning_result = self
                .reasoning_engine
                .step(&self.task_id, iteration, &history)
                .await;

            let reasoning_output = match reasoning_result {
                Ok(output) => {
                    self.circuit_breaker.record_success();
                    output
                }
                Err(err_msg) => {
                    if let Err(trip_err) =
                        self.circuit_breaker.record_failure(&err_msg, "Reasoning")
                    {
                        let diagnostic = match &trip_err {
                            CircuitBreakerError::Tripped { diagnostic, .. } => {
                                Some(diagnostic.clone())
                            }
                            _ => None,
                        };
                        return GovernedLoopOutcome {
                            task_id: self.task_id.clone(),
                            iterations: iteration,
                            total_tokens: self.circuit_breaker.total_tokens(),
                            output: Err(trip_err),
                            diagnostic,
                            history,
                        };
                    }
                    continue;
                }
            };

            // 3. Spirit Profile Drift Gate Evaluation
            let (prompt_tok, comp_tok, persona_vec, reasoning_trace) = match &reasoning_output {
                AgentReasoningOutput::ToolCall {
                    prompt_tokens,
                    completion_tokens,
                    persona_vector,
                    call,
                } => (
                    *prompt_tokens,
                    *completion_tokens,
                    persona_vector.clone(),
                    format!("ToolCall: {}", call.name),
                ),
                AgentReasoningOutput::FinalAnswer {
                    prompt_tokens,
                    completion_tokens,
                    persona_vector,
                    content,
                } => (
                    *prompt_tokens,
                    *completion_tokens,
                    persona_vector.clone(),
                    content.clone(),
                ),
            };

            let mut drift_score: Option<f32> = None;
            if let Some(profile) = &mut self.spirit_profile {
                if let Some(ref observed_vec) = persona_vec {
                    match profile.enforce_drift_gate(
                        &self.task_id,
                        "ReasoningDriftCheck",
                        observed_vec,
                        self.circuit_breaker.total_tokens(),
                        iteration,
                    ) {
                        Ok(assessment) => {
                            drift_score = Some(assessment.cosine_distance);
                        }
                        Err(DriftError::KillSwitchTripped {
                            distance,
                            diagnostic,
                            reverted_iac_template,
                            ..
                        }) => {
                            drift_score = Some(distance);
                            let trip_err = CircuitBreakerError::Tripped {
                                reason: format!(
                                    "Spirit Profile kill-switch tripped: distance {:.4}. Reverting to IaC: {}",
                                    distance, reverted_iac_template
                                ),
                                diagnostic: diagnostic.clone(),
                            };

                            // Record fatal drift in flight recorder
                            if let Some(recorder) = &self.flight_recorder {
                                recorder.record(
                                    &self.task_id,
                                    &self.session_id,
                                    iteration,
                                    "ReasoningDriftCheck",
                                    vec![reverted_iac_template],
                                    reasoning_trace,
                                    vec![],
                                    vec![],
                                    drift_score,
                                    prompt_tok.saturating_add(comp_tok),
                                    start_step.elapsed().as_millis() as u64,
                                    None,
                                );
                            }

                            return GovernedLoopOutcome {
                                task_id: self.task_id.clone(),
                                iterations: iteration,
                                total_tokens: self.circuit_breaker.total_tokens(),
                                output: Err(trip_err),
                                diagnostic: Some(diagnostic),
                                history,
                            };
                        }
                        Err(err) => {
                            tracing::warn!(error = %err, "Persona vector evaluation error");
                        }
                    }
                }
            }

            // 4. Token Accounting & Real-Time Budget Check
            if let Err(trip_err) =
                self.circuit_breaker
                    .record_tokens(prompt_tok, comp_tok, "BudgetVerification")
            {
                let diagnostic = match &trip_err {
                    CircuitBreakerError::Tripped { diagnostic, .. } => Some(diagnostic.clone()),
                    _ => None,
                };
                return GovernedLoopOutcome {
                    task_id: self.task_id.clone(),
                    iterations: iteration,
                    total_tokens: self.circuit_breaker.total_tokens(),
                    output: Err(trip_err),
                    diagnostic,
                    history,
                };
            }

            // 5. Action Phase (Decoupled MCP Tool Execution)
            match reasoning_output {
                AgentReasoningOutput::FinalAnswer { content, .. } => {
                    let latency_ms = start_step.elapsed().as_millis() as u64;

                    if let Some(recorder) = &self.flight_recorder {
                        recorder.record(
                            &self.task_id,
                            &self.session_id,
                            iteration,
                            "FinalAnswer",
                            vec![],
                            content.clone(),
                            vec![],
                            vec![],
                            drift_score,
                            prompt_tok.saturating_add(comp_tok),
                            latency_ms,
                            None,
                        );
                    }

                    history.push(AgentStepRecord {
                        iteration,
                        phase: "Completion".into(),
                        tool_name: None,
                        observation: Some("Goal achieved".into()),
                        tokens_consumed: prompt_tok.saturating_add(comp_tok),
                    });

                    return GovernedLoopOutcome {
                        task_id: self.task_id.clone(),
                        iterations: iteration,
                        total_tokens: self.circuit_breaker.total_tokens(),
                        output: Ok(content),
                        diagnostic: None,
                        history,
                    };
                }
                AgentReasoningOutput::ToolCall { call, .. } => {
                    let tool_name = call.name.clone();
                    let exec_result = self.tool_executor.execute_tool(&call).await;
                    let latency_ms = start_step.elapsed().as_millis() as u64;

                    match exec_result {
                        Ok(tool_res) => {
                            let text_observation = tool_res
                                .content
                                .iter()
                                .filter_map(McpContent::as_text)
                                .collect::<Vec<_>>()
                                .join("\n");

                            if let Some(recorder) = &self.flight_recorder {
                                recorder.record(
                                    &self.task_id,
                                    &self.session_id,
                                    iteration,
                                    "ToolCall",
                                    vec![],
                                    format!("Tool: {}", tool_name),
                                    vec![call.clone()],
                                    vec![tool_res.clone()],
                                    drift_score,
                                    prompt_tok.saturating_add(comp_tok),
                                    latency_ms,
                                    None,
                                );
                            }

                            if tool_res.is_error {
                                if let Err(trip_err) = self
                                    .circuit_breaker
                                    .record_failure(&text_observation, "Action")
                                {
                                    let diagnostic = match &trip_err {
                                        CircuitBreakerError::Tripped { diagnostic, .. } => {
                                            Some(diagnostic.clone())
                                        }
                                        _ => None,
                                    };
                                    return GovernedLoopOutcome {
                                        task_id: self.task_id.clone(),
                                        iterations: iteration,
                                        total_tokens: self.circuit_breaker.total_tokens(),
                                        output: Err(trip_err),
                                        diagnostic,
                                        history,
                                    };
                                }
                            } else {
                                self.circuit_breaker.record_success();
                            }

                            // 6. Observation Phase
                            history.push(AgentStepRecord {
                                iteration,
                                phase: "Observation".into(),
                                tool_name: Some(tool_name),
                                observation: Some(text_observation),
                                tokens_consumed: prompt_tok.saturating_add(comp_tok),
                            });
                        }
                        Err(mcp_err) => {
                            if let Err(trip_err) = self
                                .circuit_breaker
                                .record_failure(&mcp_err.message, "ActionDispatch")
                            {
                                let diagnostic = match &trip_err {
                                    CircuitBreakerError::Tripped { diagnostic, .. } => {
                                        Some(diagnostic.clone())
                                    }
                                    _ => None,
                                };
                                return GovernedLoopOutcome {
                                    task_id: self.task_id.clone(),
                                    iterations: iteration,
                                    total_tokens: self.circuit_breaker.total_tokens(),
                                    output: Err(trip_err),
                                    diagnostic,
                                    history,
                                };
                            }
                        }
                    }
                }
            }
        }
    }
}
