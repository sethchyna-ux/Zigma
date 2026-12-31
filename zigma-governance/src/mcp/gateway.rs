//! Governed MCP execution gateway.
//!
//! Routes every MCP tool invocation through:
//! 1. Tenant isolation check (`TenantContext::assert_active`)
//! 2. Optional active-skill allowlist (`allowed_tools` / `allowed_mcp_servers`)
//! 3. Tool input JSON Schema validation
//! 4. Permission policy gate (mutating, network-egress, secret-touching, and untrusted calls
//!    are NEVER auto-approved)
//! 5. Denial-of-Wallet circuit breaker & iteration accounting
//! 6. Secret (`SecretGuardrail`) + PII (`PrivacyFilter`) redaction on args & results
//! 7. Tamper-evident `FlightRecorder` audit logging

use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::governance::circuit_breaker::{CircuitBreakerConfig, DenialOfWalletCircuitBreaker};
use crate::governance::flight_recorder::{FlightRecorder, ToolExecutionLog};
use crate::mcp::protocol::{
    validate_json_against_schema, McpContent, McpError, McpErrorCode, McpToolCall,
    McpToolDefinition, McpToolResult,
};
use crate::mcp::runtime::McpToolExecutor;
use crate::mcp::skills::SkillSchema;
use crate::security::guardrail::SecretGuardrail;
use crate::security::privacy::{MaskingStrategy, PrivacyFilter};
use crate::security::tenant::TenantContext;

/// Outcome of the caller-supplied permission check for a single MCP tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpPermissionOutcome {
    Allow,
    Deny(String),
}

/// Optional authorization hook executed before any tool call runs.
pub type McpPermissionFn =
    Arc<dyn Fn(&McpToolDefinition, &McpToolCall) -> McpPermissionOutcome + Send + Sync>;

/// Per-call governance context passed into [`GovernedMcpGateway::execute_governed`].
pub struct GovernedCallContext<'a> {
    pub tenant: &'a TenantContext,
    pub task_id: &'a str,
    pub session_id: &'a str,
    pub active_skill: Option<&'a SkillSchema>,
    /// Set `true` only after an explicit human confirmation for this specific call.
    pub explicitly_approved: bool,
}

/// Security-enforcing wrapper around any [`McpToolExecutor`].
pub struct GovernedMcpGateway {
    inner: Arc<dyn McpToolExecutor>,
    breaker: Mutex<DenialOfWalletCircuitBreaker>,
    guardrail: SecretGuardrail,
    privacy: PrivacyFilter,
    flight_recorder: Option<Arc<FlightRecorder>>,
    permission_hook: Option<McpPermissionFn>,
}

impl GovernedMcpGateway {
    pub fn new(inner: Arc<dyn McpToolExecutor>, breaker_config: CircuitBreakerConfig) -> Self {
        Self {
            inner,
            breaker: Mutex::new(DenialOfWalletCircuitBreaker::new(breaker_config)),
            guardrail: SecretGuardrail::new(),
            privacy: PrivacyFilter::new(10.0, 1e-5),
            flight_recorder: None,
            permission_hook: None,
        }
    }

    pub fn with_flight_recorder(mut self, recorder: Arc<FlightRecorder>) -> Self {
        self.flight_recorder = Some(recorder);
        self
    }

    pub fn with_permission_hook(mut self, hook: McpPermissionFn) -> Self {
        self.permission_hook = Some(hook);
        self
    }

    pub async fn list_tools(&self) -> Result<Vec<McpToolDefinition>, McpError> {
        self.inner.list_tools().await
    }

    /// Redacts both secrets (`SecretGuardrail`) and PII (`PrivacyFilter`) from arbitrary text,
    /// preserving Zigma's own `<untrusted_mcp_data source="...">` envelope tag when present.
    pub fn redact_text(&self, raw: &str) -> String {
        if let Some(after_prefix) = raw.strip_prefix("<untrusted_mcp_data ") {
            if let Some(open_end) = after_prefix.find(">\n") {
                if let Some(body) =
                    after_prefix[open_end + 2..].strip_suffix("\n</untrusted_mcp_data>")
                {
                    let header = &raw[.."<untrusted_mcp_data ".len() + open_end + 2];
                    let no_secrets = self.guardrail.redact_secrets(body);
                    let clean_body = self
                        .privacy
                        .redact_text(&no_secrets, &MaskingStrategy::Redact)
                        .sanitized_text;
                    return format!("{header}{clean_body}\n</untrusted_mcp_data>");
                }
            }
        }
        let no_secrets = self.guardrail.redact_secrets(raw);
        self.privacy
            .redact_text(&no_secrets, &MaskingStrategy::Redact)
            .sanitized_text
    }

    /// Recursively redacts secrets and PII from JSON arguments/metadata.
    pub fn redact_json(&self, value: &serde_json::Value) -> serde_json::Value {
        match value {
            serde_json::Value::String(s) => serde_json::Value::String(self.redact_text(s)),
            serde_json::Value::Array(items) => {
                serde_json::Value::Array(items.iter().map(|v| self.redact_json(v)).collect())
            }
            serde_json::Value::Object(map) => serde_json::Value::Object(
                map.iter()
                    .map(|(k, v)| (k.clone(), self.redact_json(v)))
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    /// Executes an MCP tool call with all governance, isolation, redaction, and audit gates enforced.
    pub async fn execute_governed(
        &self,
        ctx: &GovernedCallContext<'_>,
        call: &McpToolCall,
    ) -> Result<McpToolResult, McpError> {
        let start = Instant::now();
        let redacted_args = self.redact_json(&call.arguments);

        // 1. Tenant isolation check
        if let Err(err) = ctx.tenant.assert_active() {
            let mcp_err = McpError::new(McpErrorCode::TenantViolation, err.to_string());
            self.audit(
                ctx,
                &call.name,
                redacted_args,
                &mcp_err.message,
                start,
                false,
            );
            return Err(mcp_err);
        }

        // 2. Active skill allowlist check
        if let Some(skill) = ctx.active_skill {
            if !skill.permits_tool(&call.name) {
                let mcp_err = McpError::new(
                    McpErrorCode::PermissionDenied,
                    format!(
                        "Tool '{}' is not permitted by active skill '{}'",
                        call.name, skill.id
                    ),
                );
                self.audit(
                    ctx,
                    &call.name,
                    redacted_args,
                    &mcp_err.message,
                    start,
                    false,
                );
                return Err(mcp_err);
            }
        }

        // 3. Circuit breaker pre-execution check & iteration accounting
        {
            let mut breaker = self.breaker.lock().map_err(|_| {
                McpError::new(
                    McpErrorCode::InternalError,
                    "Circuit breaker mutex poisoned",
                )
            })?;
            if let Err(err) = breaker.record_iteration("McpToolCall") {
                let mcp_err = McpError::new(McpErrorCode::CircuitBreakerTripped, err.to_string());
                self.audit(
                    ctx,
                    &call.name,
                    redacted_args,
                    &mcp_err.message,
                    start,
                    false,
                );
                return Err(mcp_err);
            }
        }

        // 4. Discover tool definition
        let tools = match self.inner.list_tools().await {
            Ok(t) => t,
            Err(err) => {
                self.record_failure(&err.message);
                self.audit(ctx, &call.name, redacted_args, &err.message, start, false);
                return Err(err);
            }
        };
        let Some(def) = tools.iter().find(|t| t.name == call.name) else {
            let mcp_err = McpError::new(
                McpErrorCode::MethodNotFound,
                format!("Tool '{}' not found", call.name),
            );
            self.record_failure(&mcp_err.message);
            self.audit(
                ctx,
                &call.name,
                redacted_args,
                &mcp_err.message,
                start,
                false,
            );
            return Err(mcp_err);
        };

        // 5. JSON Schema validation on tool arguments
        if let Err(schema_err) = validate_json_against_schema(&call.arguments, &def.input_schema) {
            let mcp_err = McpError::new(
                McpErrorCode::SchemaValidationFailed,
                format!("Invalid arguments for '{}': {schema_err}", call.name),
            );
            self.audit(
                ctx,
                &call.name,
                redacted_args,
                &mcp_err.message,
                start,
                false,
            );
            return Err(mcp_err);
        }

        // 6. Permission gate (never auto-approve mutating, network, secret, or untrusted tools)
        if def.requires_approval() && !ctx.explicitly_approved {
            let mcp_err = McpError::new(
                McpErrorCode::PermissionDenied,
                format!(
                    "Tool '{}' requires explicit user approval before execution",
                    call.name
                ),
            );
            self.audit(
                ctx,
                &call.name,
                redacted_args,
                &mcp_err.message,
                start,
                false,
            );
            return Err(mcp_err);
        }
        if let Some(ref hook) = self.permission_hook {
            if let McpPermissionOutcome::Deny(reason) = hook(def, call) {
                let mcp_err = McpError::new(McpErrorCode::PermissionDenied, reason);
                self.audit(
                    ctx,
                    &call.name,
                    redacted_args,
                    &mcp_err.message,
                    start,
                    false,
                );
                return Err(mcp_err);
            }
        }

        // 7. Execute tool
        let raw_result = match self.inner.execute_tool(call).await {
            Ok(r) => r,
            Err(err) => {
                self.record_failure(&err.message);
                self.audit(ctx, &call.name, redacted_args, &err.message, start, false);
                return Err(err);
            }
        };

        // 8. Update circuit breaker success/failure state
        if raw_result.is_error {
            self.record_failure("tool returned isError=true");
        } else if let Ok(mut breaker) = self.breaker.lock() {
            breaker.record_success();
        }

        // 9. Redact secrets + PII from returned content before returning or auditing
        let sanitized_content: Vec<McpContent> = raw_result
            .content
            .into_iter()
            .map(|c| match c {
                McpContent::Text { text } => McpContent::Text {
                    text: self.redact_text(&text),
                },
                McpContent::Resource { uri, text, blob } => McpContent::Resource {
                    uri: self.redact_text(&uri),
                    text: text.map(|t| self.redact_text(&t)),
                    blob,
                },
                other => other,
            })
            .collect();

        let summary_text = sanitized_content
            .iter()
            .filter_map(McpContent::as_text)
            .collect::<Vec<_>>()
            .join("\n");

        self.audit(
            ctx,
            &call.name,
            redacted_args,
            &summary_text,
            start,
            !raw_result.is_error,
        );

        Ok(McpToolResult {
            content: sanitized_content,
            is_error: raw_result.is_error,
        })
    }

    fn record_failure(&self, reason: &str) {
        if let Ok(mut breaker) = self.breaker.lock() {
            let _ = breaker.record_failure(reason, "McpToolCall");
        }
    }

    fn audit(
        &self,
        ctx: &GovernedCallContext<'_>,
        tool_name: &str,
        redacted_args: serde_json::Value,
        redacted_result: &str,
        start: Instant,
        success: bool,
    ) {
        let Some(ref recorder) = self.flight_recorder else {
            return;
        };
        let duration_ms = start.elapsed().as_millis() as u64;
        let log = ToolExecutionLog {
            tool_name: self.redact_text(tool_name),
            sanitized_arguments: redacted_args,
            sanitized_result: self.redact_text(redacted_result),
            execution_duration_ms: duration_ms,
            success,
        };
        let _ = recorder.record_turn(
            ctx.task_id,
            ctx.tenant.tenant_id.as_str(),
            ctx.session_id,
            "McpToolCall",
            &[],
            &format!("MCP call: {tool_name} (ok={success})"),
            vec![log],
            Vec::new(),
            None,
        );
    }
}
