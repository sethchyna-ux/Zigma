use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::Arc;

use crate::governance::circuit_breaker::{
    CircuitBreakerConfig, CircuitBreakerError, DenialOfWalletCircuitBreaker,
};
use crate::governance::diagnostics::DiagnosticState;
use crate::governance::drift::{DriftError, PersonaVector, SpiritProfile};
use crate::governance::flight_recorder::FlightRecorder;
use crate::mcp::protocol::{parse_namespaced_tool_id, McpContent, McpToolCall, McpToolResult};
use crate::mcp::runtime::McpToolExecutor;
use crate::mcp::skills::SkillSchema;
use crate::security::guardrail::SecretGuardrail;
use crate::security::privacy::{MaskingStrategy, PrivacyFilter};
use crate::security::tenant::TenantContext;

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
#[async_trait::async_trait]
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
    active_skill: Option<SkillSchema>,
    tenant: Option<TenantContext>,
    require_approval: bool,
    approved_tools: HashSet<String>,
    guardrail: SecretGuardrail,
    privacy: PrivacyFilter,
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
            active_skill: None,
            tenant: None,
            require_approval: false,
            approved_tools: HashSet::new(),
            guardrail: SecretGuardrail::new(),
            privacy: PrivacyFilter::new(10.0, 1e-5),
            task_id: task_id.clone(),
            session_id: format!("session-{}", task_id),
        }
    }

    /// Binds an active skill schema whose `allowed_tools` / `allowed_mcp_servers` govern calls.
    pub fn with_active_skill(mut self, skill: SkillSchema) -> Self {
        self.active_skill = Some(skill);
        self
    }

    /// Binds a tenant context verified before every tool invocation.
    pub fn with_tenant(mut self, tenant: TenantContext) -> Self {
        self.tenant = Some(tenant);
        self
    }

    /// Enables HITL approval gating: tools requiring approval are denied unless explicitly listed.
    pub fn with_approval_policy(
        mut self,
        require_approval: bool,
        approved_tools: HashSet<String>,
    ) -> Self {
        self.require_approval = require_approval;
        self.approved_tools = approved_tools;
        self
    }

    fn redact_text(&self, raw: &str) -> String {
        let no_secrets = self.guardrail.redact_secrets(raw);
        self.privacy
            .redact_text(&no_secrets, &MaskingStrategy::Redact)
            .sanitized_text
    }

    fn redact_json(&self, val: &serde_json::Value) -> serde_json::Value {
        match val {
            serde_json::Value::String(s) => serde_json::Value::String(self.redact_text(s)),
            serde_json::Value::Array(arr) => {
                serde_json::Value::Array(arr.iter().map(|v| self.redact_json(v)).collect())
            }
            serde_json::Value::Object(map) => serde_json::Value::Object(
                map.iter()
                    .map(|(k, v)| (k.clone(), self.redact_json(v)))
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    fn tool_lineage(&self, tool_name: &str) -> Vec<String> {
        let mut tags = vec![format!("tool={tool_name}")];
        if let Some((srv, _)) = parse_namespaced_tool_id(tool_name) {
            tags.push(format!("mcp_server={srv}"));
        }
        if let Some(ref skill) = self.active_skill {
            tags.push(format!("skill={}@{}", skill.id, skill.version));
        }
        if let Some(ref tenant) = self.tenant {
            tags.push(format!("tenant={}", tenant.tenant_id));
        }
        tags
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
                Ok(output) => output,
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
                    self.circuit_breaker.record_success();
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
                    let lineage = self.tool_lineage(&tool_name);
                    let redacted_call = McpToolCall {
                        name: tool_name.clone(),
                        arguments: self.redact_json(&call.arguments),
                        meta: call.meta.clone(),
                    };

                    // Pre-execution governance gates (tenant, skill allowlist, HITL approval)
                    let denial: Option<String> = if let Some(ref tenant) = self.tenant {
                        tenant.assert_active().err().map(|e| e.to_string())
                    } else {
                        None
                    }
                    .or_else(|| {
                        self.active_skill.as_ref().and_then(|skill| {
                            (!skill.permits_tool(&tool_name)).then(|| {
                                format!("Tool '{tool_name}' denied by active skill '{}'", skill.id)
                            })
                        })
                    });

                    let denial = if denial.is_none() && self.require_approval {
                        if self.approved_tools.contains(&tool_name) {
                            None
                        } else {
                            match self.tool_executor.list_tools().await {
                                Ok(defs) => match defs.iter().find(|d| d.name == tool_name) {
                                    Some(d) => d.requires_approval().then(|| {
                                        format!(
                                            "Tool '{tool_name}' requires explicit human approval"
                                        )
                                    }),
                                    None => Some(format!(
                                        "Tool '{tool_name}' not found in tool catalog; denied fail-closed while approval is required"
                                    )),
                                },
                                Err(err) => Some(format!(
                                    "Tool '{tool_name}' denied fail-closed: failed listing tool metadata ({err})"
                                )),
                            }
                        }
                    } else {
                        denial
                    };

                    let exec_result = if let Some(reason) = denial {
                        Ok(McpToolResult::error(reason))
                    } else {
                        self.tool_executor.execute_tool(&call).await
                    };
                    let latency_ms = start_step.elapsed().as_millis() as u64;

                    match exec_result {
                        Ok(tool_res) => {
                            let sanitized_content: Vec<McpContent> = tool_res
                                .content
                                .into_iter()
                                .map(|c| match c {
                                    McpContent::Text { text } => McpContent::Text {
                                        text: self.redact_text(&text),
                                    },
                                    McpContent::Resource { uri, text, blob } => {
                                        McpContent::Resource {
                                            uri: self.redact_text(&uri),
                                            text: text.map(|t| self.redact_text(&t)),
                                            blob,
                                        }
                                    }
                                    other => other,
                                })
                                .collect();
                            let sanitized_res = McpToolResult {
                                content: sanitized_content,
                                is_error: tool_res.is_error,
                            };
                            let text_observation = sanitized_res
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
                                    lineage,
                                    format!("Tool: {}", tool_name),
                                    vec![redacted_call],
                                    vec![sanitized_res],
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
