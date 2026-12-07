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
#[derive(Debug, Clone, Serialize, Deserialize)]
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
    pub auto_learn_enabled: bool,
    pub learning_stats: zigma_core::agent::ContinuousLearningStats,
    pub last_sft_export_note: String,
    pub skills: Vec<crate::agent_skills::AgentSkillSummary>,
    pub new_skill_name: String,
    pub new_skill_desc: String,
    pub skills_status: Option<String>,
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
            watchdog_alerts: Vec::new(),
            escalation_report: None,
            failure_detector: zigma_core::agent::RepeatedFailureDetector::new(2),
            permission_gate: zigma_core::agent::PermissionGate::default(),
            pending_approval: None,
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
}
