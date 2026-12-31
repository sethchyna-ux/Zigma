use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Role of a single message in a Zigma Agent conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentRole {
    User,
    Assistant,
    Tool,
}

/// One message turn (or tool invocation/result) in an Agent chat session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentMessage {
    pub role: AgentRole,
    pub content: String,
    #[serde(default)]
    pub tool_name: Option<String>,
    #[serde(default)]
    pub is_error: bool,
    #[serde(default)]
    pub timestamp_ms: i64,
    #[serde(default)]
    pub episode_id: Option<String>,
    #[serde(default)]
    pub feedback: Option<i8>,
}

/// A persisted multi-turn conversation with the Zigma Agent.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AgentChatSession {
    pub id: String,
    pub title: String,
    pub system_prompt: String,
    pub messages: Vec<AgentMessage>,
    pub updated_at_ms: i64,
}

impl AgentChatSession {
    pub fn new(title: impl Into<String>, system_prompt: impl Into<String>) -> Self {
        let now = now_ms();
        Self {
            id: format!("chat_{now}"),
            title: title.into(),
            system_prompt: system_prompt.into(),
            messages: Vec::new(),
            updated_at_ms: now,
        }
    }
}

/// Persistent collection of Zigma Agent chats stored in `.zigma/agent_chats.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AgentChatStore {
    pub sessions: Vec<AgentChatSession>,
}

impl AgentChatStore {
    pub fn default_path() -> PathBuf {
        PathBuf::from(".zigma/agent_chats.json")
    }

    pub fn load_default() -> Self {
        let path = Self::default_path();
        if let Ok(raw) = std::fs::read_to_string(&path) {
            if let Ok(store) = serde_json::from_str::<Self>(&raw) {
                if !store.sessions.is_empty() {
                    return store;
                }
            }
        }
        Self {
            sessions: vec![AgentChatSession::new(
                "Zigma Assistant",
                default_system_prompt("engineer"),
            )],
        }
    }

    pub fn save_default(&self) {
        let path = Self::default_path();
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(&path, json);
        }
    }
}

pub fn default_system_prompt(persona: &str) -> String {
    match persona {
        "director" => "You are Zigma's Visual & Video Director. Help the user craft crisp photographic and cinematic prompts, choose optimal samplers (dpmpp_2m + karras, flow_match_euler for LTX-Video 2B), and push prompts directly into Image Studio using the `open_in_image_studio` tool when requested.".into(),
        "trainer" => "You are Zigma's ML Training & Dataset Coach. Analyze training loss curves, inspect datasets and labeled tokenizers, recommend batch sizes, learning rates, and LoRA ranks for Apple M4 Metal and NVIDIA CUDA workers using your Zigma MCP tools.".into(),
        _ => "You are Zigma Agent, an integrated Rust/ML Systems Engineer inside Zigma Studio. You help the user chat, debug, inspect local models/GGUFs/checkpoints/datasets/tokenizers, analyze training runs, and drive Image Studio & LTX-Video workflows. Be concise, accurate, and use your Zigma tools whenever real workspace state is needed.".into(),
    }
}

/// Scans `models/` and `checkpoints/` for local LLM files (`.gguf`, `.safetensors`, `.zigma`).
pub fn scan_local_agent_models() -> Vec<String> {
    let mut found = Vec::new();
    for dir in ["models", "checkpoints"] {
        let root = Path::new(dir);
        if !root.is_dir() {
            continue;
        }
        collect_models_recursive(root, 0, &mut found);
    }
    found.sort();
    found.dedup();
    found
}

fn collect_models_recursive(dir: &Path, depth: usize, out: &mut Vec<String>) {
    if depth > 2 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_models_recursive(&path, depth + 1, out);
        } else if path.is_file() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(ext.as_str(), "gguf" | "zigma")
                || (ext == "safetensors"
                    && zigma_core::inference::model_loader::is_llm_safetensors(&path))
            {
                out.push(path.display().to_string());
            }
        }
    }
}

/// Pending Tier-2 / Tier-3 action awaiting explicit user approval, scoped to an optional run ID
/// so it is automatically invalidated if that run finishes, fails, or is cancelled.
#[derive(Debug, Clone)]
pub struct PendingAgentApproval {
    pub action: zigma_core::agent::AgentAction,
    pub target_run_id: Option<String>,
}

/// Compact UI snapshot of the latest FlightRecorder audit frame for scheduled tasks.
#[derive(Debug, Clone)]
pub struct FlightRecordOutcomeSummary {
    pub sequence_number: u64,
    pub record_id: String,
    pub timestamp_utc: String,
    pub task_id: String,
    pub phase: String,
    pub reasoning: String,
    pub tool_name: String,
    pub sanitized_result: String,
    pub duration_ms: u64,
    pub success: bool,
    pub chain_verified: bool,
    pub total_frames: usize,
}

/// Lifecycle state for an interactive external MCP tool approval card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpApprovalStatus {
    Pending,
    Running,
    Failed(String),
}

/// Pending external MCP tool call awaiting explicit user approval in the Agent view.
/// Arguments shown in the UI are pre-redacted through `SecretGuardrail` + `PrivacyFilter`.
#[derive(Debug, Clone)]
pub struct PendingMcpApproval {
    pub id: u64,
    pub server_name: String,
    pub tool_id: String,
    pub risk_tier: zigma_core::mcp::skills::SkillRiskTier,
    pub annotations: zigma_core::mcp::McpToolAnnotations,
    pub redacted_args_summary: String,
    pub arguments_json: String,
    pub attempt_count: u32,
    pub max_attempts: u32,
    pub status: McpApprovalStatus,
}

impl PendingMcpApproval {
    pub fn can_retry(&self) -> bool {
        matches!(self.status, McpApprovalStatus::Failed(_))
            && self.attempt_count < self.max_attempts
    }

    /// Builds an approval card snapshot with arguments pre-redacted via
    /// `SecretGuardrail` + `PrivacyFilter`.
    pub fn snapshot_redacted(
        id: u64,
        server_name: impl Into<String>,
        tool_id: impl Into<String>,
        risk_tier: zigma_core::mcp::skills::SkillRiskTier,
        annotations: zigma_core::mcp::McpToolAnnotations,
        arguments_json: String,
    ) -> Self {
        let guardrail = zigma_core::security::SecretGuardrail::new();
        let privacy = zigma_core::security::PrivacyFilter::new(10.0, 1e-5);
        let no_secrets = guardrail.redact_secrets(&arguments_json);
        let redacted = privacy
            .redact_text(&no_secrets, &zigma_core::security::MaskingStrategy::Redact)
            .sanitized_text;
        let summary: String = redacted.chars().take(240).collect();
        Self {
            id,
            server_name: server_name.into(),
            tool_id: tool_id.into(),
            risk_tier,
            annotations,
            redacted_args_summary: summary,
            arguments_json,
            attempt_count: 0,
            max_attempts: 2,
            status: McpApprovalStatus::Pending,
        }
    }
}

/// UI state for the integrated Zigma Agent chat surface.
#[derive(Debug, Clone)]
pub struct AgentChatState {
    pub store: AgentChatStore,
    pub active_session_idx: usize,
    /// Monotonic counter incremented on every new turn, cancellation, chat switch, or clear
    /// so stale background events from older turns are safely ignored.
    pub active_turn_id: u64,
    /// Monotonic counter for watchdog snapshot requests to drop out-of-order reports.
    pub active_watchdog_req_id: u64,
    /// `"local"` (GGUF / Safetensors / .zigma) or `"openai_compat"` (Ollama / LM Studio / Cloud API)
    pub backend_mode: String,
    pub local_model_path: String,
    pub local_tokenizer_path: String,
    pub remote_node_endpoint: String,
    pub remote_model_name: String,
    pub api_base_url: String,
    pub api_model: String,
    pub api_key: String,
    pub persona: String,
    pub tools_enabled: bool,
    pub temperature: String,
    pub max_tokens: String,
    pub composer_input: String,
    pub composer_history: Vec<String>,
    pub composer_history_idx: Option<usize>,
    pub composer_draft: String,
    pub is_generating: bool,
    pub streaming_buffer: String,
    pub status_line: String,
    pub discovered_models: Vec<String>,
    pub attached_context_markdown: String,
    pub attach_active_context: bool,
    pub watchdog_alerts: Vec<zigma_core::agent::WatchdogAlert>,
    pub escalation_report: Option<zigma_core::agent::FailureEscalationReport>,
    pub failure_detector: zigma_core::agent::RepeatedFailureDetector,
    pub permission_gate: zigma_core::agent::PermissionGate,
    pub pending_approval: Option<PendingAgentApproval>,
    pub pending_mcp_approvals: Vec<PendingMcpApproval>,
    pub next_mcp_approval_id: u64,
    pub auto_learn_enabled: bool,
    pub learning_stats: zigma_core::agent::ContinuousLearningStats,
    pub last_sft_export_note: String,
    pub skills: Vec<crate::agent_skills::AgentSkillSummary>,
    pub new_skill_name: String,
    pub new_skill_desc: String,
    pub skills_status: Option<String>,
    pub schedule_store: crate::agent_scheduler::AgentScheduleStore,
    pub last_schedule_poll_ms: i64,
    pub pending_scheduled_prompts: std::collections::VecDeque<(String, String)>,
    pub new_sched_name: String,
    pub new_sched_mode: String,
    pub new_sched_value: String,
    pub new_sched_prompt: String,
    pub sched_status: Option<String>,
    /// SQLite-backed recurring & time-windowed maintenance tasks from `zigma-db`.
    pub db_scheduled_tasks: Vec<zigma_core::db::ScheduledTaskRow>,
    pub db_schedules_loaded: bool,
    pub db_schedules_busy: bool,
    pub db_schedule_note: Option<String>,
    pub show_maintenance_panel: bool,
    pub latest_flight_record: Option<FlightRecordOutcomeSummary>,
    pub night_shift_start_hour: u8,
    pub night_shift_end_hour: u8,
    pub night_shift_poll_mins: u16,
}

impl Default for AgentChatState {
    fn default() -> Self {
        let store = AgentChatStore::load_default();
        let discovered = scan_local_agent_models();
        // Prefer quantized cora_qwen GGUF (~1.8 GB, fast on 16 GiB M4), then cora_qwen.safetensors,
        // over Qwen-Image VL encoders.
        let default_model = discovered
            .iter()
            .find(|p| {
                let low = p.to_ascii_lowercase();
                low.contains("cora_qwen") && low.ends_with(".gguf")
            })
            .or_else(|| {
                discovered
                    .iter()
                    .find(|p| p.to_ascii_lowercase().contains("cora_qwen"))
            })
            .or_else(|| {
                discovered
                    .iter()
                    .find(|p| !p.to_ascii_lowercase().contains("qwen-image"))
            })
            .or_else(|| discovered.first())
            .cloned()
            .unwrap_or_default();
        let default_backend = if default_model.is_empty() {
            "openai_compat".to_string()
        } else {
            "local".to_string()
        };
        Self {
            store,
            active_session_idx: 0,
            active_turn_id: 0,
            active_watchdog_req_id: 0,
            backend_mode: default_backend,
            local_model_path: default_model,
            local_tokenizer_path: String::new(),
            remote_node_endpoint: "http://192.168.1.9:50051".into(),
            remote_model_name: "cora_qwen_q4_k_m.gguf".into(),
            api_base_url: "http://127.0.0.1:11434/v1".into(),
            api_model: "qwen2.5:7b".into(),
            api_key: String::new(),
            persona: "engineer".into(),
            tools_enabled: true,
            temperature: "0.70".into(),
            max_tokens: "512".into(),
            composer_input: String::new(),
            composer_history: Vec::new(),
            composer_history_idx: None,
            composer_draft: String::new(),
            is_generating: false,
            streaming_buffer: String::new(),
            status_line:
                "Ready — chat with Zigma Agent or ask it to inspect models, runs & workflows."
                    .into(),
            discovered_models: discovered,
            attached_context_markdown: String::new(),
            attach_active_context: true,
            skills: crate::agent_skills::discover_skills(
                &std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            ),
            new_skill_name: String::new(),
            new_skill_desc: String::new(),
            skills_status: None,
            schedule_store: crate::agent_scheduler::AgentScheduleStore::load_default(),
            last_schedule_poll_ms: 0,
            pending_scheduled_prompts: std::collections::VecDeque::new(),
            new_sched_name: String::new(),
            new_sched_mode: "every".into(),
            new_sched_value: "60".into(),
            new_sched_prompt: String::new(),
            sched_status: None,
            db_scheduled_tasks: Vec::new(),
            db_schedules_loaded: false,
            db_schedules_busy: false,
            db_schedule_note: None,
            show_maintenance_panel: false,
            latest_flight_record: None,
            night_shift_start_hour: 22,
            night_shift_end_hour: 6,
            night_shift_poll_mins: 15,
            watchdog_alerts: Vec::new(),
            escalation_report: None,
            failure_detector: zigma_core::agent::RepeatedFailureDetector::new(2),
            permission_gate: zigma_core::agent::PermissionGate::default(),
            pending_approval: None,
            pending_mcp_approvals: Vec::new(),
            next_mcp_approval_id: 1,
            auto_learn_enabled: true,
            learning_stats: zigma_core::agent::ContinuousLearningEngine::open_default().stats(),
            last_sft_export_note: String::new(),
        }
    }
}

impl AgentChatState {
    pub fn active_session(&self) -> Option<&AgentChatSession> {
        self.store.sessions.get(self.active_session_idx)
    }

    pub fn record_composer_history(&mut self, entry: &str) {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.composer_history.last().map(String::as_str) != Some(trimmed) {
            self.composer_history.push(trimmed.to_string());
            if self.composer_history.len() > 50 {
                let excess = self.composer_history.len() - 50;
                self.composer_history.drain(0..excess);
            }
        }
        self.composer_history_idx = None;
        self.composer_draft.clear();
    }

    /// Navigates composer input history (`delta = -1` for older / Up, `+1` for newer / Down).
    pub fn navigate_composer_history(&mut self, delta: isize) -> bool {
        if self.composer_history.is_empty() {
            return false;
        }
        match (self.composer_history_idx, delta) {
            (None, d) if d < 0 => {
                self.composer_draft = self.composer_input.clone();
                let idx = self.composer_history.len() - 1;
                self.composer_history_idx = Some(idx);
                self.composer_input = self.composer_history[idx].clone();
                true
            }
            (Some(idx), d) if d < 0 => {
                if idx > 0 {
                    let next = idx - 1;
                    self.composer_history_idx = Some(next);
                    self.composer_input = self.composer_history[next].clone();
                }
                true
            }
            (Some(idx), d) if d > 0 => {
                if idx + 1 < self.composer_history.len() {
                    let next = idx + 1;
                    self.composer_history_idx = Some(next);
                    self.composer_input = self.composer_history[next].clone();
                } else {
                    self.composer_history_idx = None;
                    self.composer_input = std::mem::take(&mut self.composer_draft);
                }
                true
            }
            _ => false,
        }
    }

    pub fn active_session_mut(&mut self) -> Option<&mut AgentChatSession> {
        self.store.sessions.get_mut(self.active_session_idx)
    }

    /// Allocates a fresh monotonic turn ID and clears streaming state.
    pub fn next_turn_id(&mut self) -> u64 {
        self.active_turn_id = self.active_turn_id.wrapping_add(1);
        self.active_turn_id
    }

    /// Allocates a fresh monotonic watchdog request ID.
    pub fn next_watchdog_req_id(&mut self) -> u64 {
        self.active_watchdog_req_id = self.active_watchdog_req_id.wrapping_add(1);
        self.active_watchdog_req_id
    }

    /// Atomically claims and removes the pending approval if present.
    pub fn take_pending_approval(&mut self) -> Option<PendingAgentApproval> {
        self.pending_approval.take()
    }

    /// Invalidates any pending approval bound to `run_id` (or all run-bound approvals when `run_id` is `None`).
    pub fn invalidate_pending_approval(&mut self, run_id: Option<&str>) {
        let should_clear = match (&self.pending_approval, run_id) {
            (Some(pending), Some(target)) => pending.target_run_id.as_deref() == Some(target),
            (Some(pending), None) => pending.target_run_id.is_some(),
            (None, _) => false,
        };
        if should_clear {
            self.pending_approval = None;
        }
    }
    /// Enqueues an interactive approval card for an external MCP call with pre-redacted args.
    #[cfg(test)]
    pub fn queue_mcp_approval(
        &mut self,
        server_name: impl Into<String>,
        tool_id: impl Into<String>,
        risk_tier: zigma_core::mcp::skills::SkillRiskTier,
        annotations: zigma_core::mcp::McpToolAnnotations,
        arguments_json: String,
    ) -> u64 {
        let id = self.next_mcp_approval_id;
        self.next_mcp_approval_id = self.next_mcp_approval_id.wrapping_add(1).max(1);
        self.pending_mcp_approvals
            .push(PendingMcpApproval::snapshot_redacted(
                id,
                server_name,
                tool_id,
                risk_tier,
                annotations,
                arguments_json,
            ));
        id
    }

    /// Atomically transitions a `Pending` approval card to `Running` (approve-once).
    pub fn claim_mcp_approval(&mut self, id: u64) -> Option<PendingMcpApproval> {
        let card = self.pending_mcp_approvals.iter_mut().find(|c| c.id == id)?;
        if card.status != McpApprovalStatus::Pending || card.attempt_count >= card.max_attempts {
            return None;
        }
        card.attempt_count = card.attempt_count.saturating_add(1);
        card.status = McpApprovalStatus::Running;
        Some(card.clone())
    }

    /// Removes a pending/failed MCP approval card when denied by the user.
    pub fn deny_mcp_approval(&mut self, id: u64) -> bool {
        let before = self.pending_mcp_approvals.len();
        self.pending_mcp_approvals.retain(|c| c.id != id);
        self.pending_mcp_approvals.len() != before
    }

    /// Records a failure on an in-flight MCP approval card so the user may perform a scoped retry.
    pub fn mark_mcp_approval_failed(&mut self, id: u64, error: String) {
        if let Some(card) = self.pending_mcp_approvals.iter_mut().find(|c| c.id == id) {
            card.status = McpApprovalStatus::Failed(error);
        }
    }

    /// Clears an MCP approval card once execution succeeds.
    pub fn complete_mcp_approval(&mut self, id: u64) {
        self.pending_mcp_approvals.retain(|c| c.id != id);
    }

    /// Re-arms a failed card back to `Pending` only if retries remain (requires fresh click to run).
    pub fn retry_mcp_approval(&mut self, id: u64) -> bool {
        let Some(card) = self.pending_mcp_approvals.iter_mut().find(|c| c.id == id) else {
            return false;
        };
        if !card.can_retry() {
            return false;
        }
        card.status = McpApprovalStatus::Pending;
        true
    }
}

pub fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approval_claim_is_atomic_and_invalidates_on_run_completion() {
        let mut st = AgentChatState::default();
        let t1 = st.next_turn_id();
        let t2 = st.next_turn_id();
        assert!(t2 > t1);

        st.pending_approval = Some(PendingAgentApproval {
            action: zigma_core::agent::AgentAction::RunCargoVerify {
                subcommand: "check".into(),
            },
            target_run_id: Some("run_42".into()),
        });
        // Unrelated run does not invalidate
        st.invalidate_pending_approval(Some("run_99"));
        assert!(st.pending_approval.is_some());
        // Matching run invalidates
        st.invalidate_pending_approval(Some("run_42"));
        assert!(st.pending_approval.is_none());

        // Atomic take only yields once
        st.pending_approval = Some(PendingAgentApproval {
            action: zigma_core::agent::AgentAction::RunCargoVerify {
                subcommand: "test".into(),
            },
            target_run_id: None,
        });
        assert!(st.take_pending_approval().is_some());
        assert!(st.take_pending_approval().is_none());
    }

    #[test]
    fn mcp_approval_card_supports_approve_once_deny_and_scoped_retry_cap() {
        let mut st = AgentChatState::default();
        let fake_key = format!("sk-proj-{}", "aB1cD2eF3gH4iJ5kL6mN7oP8qR");
        let id = st.queue_mcp_approval(
            "ext",
            "mcp.ext.write_note",
            zigma_core::mcp::skills::SkillRiskTier::Mutating,
            zigma_core::mcp::McpToolAnnotations {
                untrusted: true,
                destructive_hint: Some(true),
                ..Default::default()
            },
            format!("{{\"email\":\"alice@example.com\",\"key\":\"{fake_key}\"}}"),
        );
        let card = &st.pending_mcp_approvals[0];
        assert!(!card.redacted_args_summary.contains("alice@example.com"));
        assert!(!card.redacted_args_summary.contains(&fake_key));

        // Atomic approve-once claim
        assert!(st.claim_mcp_approval(id).is_some());
        assert!(st.claim_mcp_approval(id).is_none());

        // Failure allows 1 scoped retry (max_attempts=2)
        st.mark_mcp_approval_failed(id, "timeout".into());
        assert!(st.retry_mcp_approval(id));
        assert!(st.claim_mcp_approval(id).is_some());

        // Second failure exhausts retry cap
        st.mark_mcp_approval_failed(id, "still failing".into());
        assert!(!st.retry_mcp_approval(id));
        assert!(st.deny_mcp_approval(id));
        assert!(st.pending_mcp_approvals.is_empty());
    }
}
