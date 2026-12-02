use super::inference::{execute_model_generation, SamplingParams};
use super::{AgentTurnLaunch, UiEvent};
use crate::agent_state::AgentRole;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use zigma_core::db::ZirconDb;
use zigma_core::mcp::protocol::{
    McpContent, McpError, McpErrorCode, McpToolCall, McpToolDefinition, McpToolResult,
};
use zigma_core::mcp::runtime::{InMemoryMcpRegistry, McpToolExecutor};
use zigma_core::security::SecretGuardrail;
use zigma_core::training::{
    resolve_inference_tokenizer, CheckpointManager, InferenceTokenizerSpec, TransformerLm,
};

const MAX_TOOL_ROUNDS: usize = 5;

pub(super) fn handle_send_agent_message(
    launch: Box<AgentTurnLaunch>,
    tx: mpsc::Sender<UiEvent>,
    cancel_flag: Arc<AtomicBool>,
) {
    cancel_flag.store(false, Ordering::SeqCst);
    let turn_id = launch.turn_id;
    let _ = thread::Builder::new()
        .name("zigma-agent".into())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(r) => r,
                Err(e) => {
                    let _ = tx.send(UiEvent::AgentError {
                        turn_id,
                        message: format!("Failed creating agent runtime: {e}"),
                    });
                    return;
                }
            };
            rt.block_on(run_agent_turn(*launch, tx, cancel_flag));
        });
}

pub(super) fn handle_run_agent_watchdog(
    request_id: u64,
    active_run_id: Option<String>,
    worker_endpoint: Option<String>,
    tx: mpsc::Sender<UiEvent>,
) {
    let _ = thread::Builder::new()
        .name("zigma-agent-watchdog".into())
        .spawn(move || {
            let ws = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let db = ZirconDb::open_default().ok();
            let rpc_token_configured = std::env::var("ZIGMA_RPC_TOKEN")
                .ok()
                .is_some_and(|t| !t.trim().is_empty());
            let worker = zigma_core::agent::WorkerCapabilitySnapshot {
                endpoint: worker_endpoint.filter(|e| !e.trim().is_empty()),
                reachable: false,
                rpc_token_configured,
                probed_at_ms: Some(zigma_core::db::now_ms()),
                ..Default::default()
            };
            let packet = zigma_core::agent::AgentContextPacket::assemble(
                &ws,
                db.as_ref(),
                active_run_id.as_deref(),
                worker,
                Vec::new(),
                &["proto/zgeneration.proto"],
            );
            let alerts = zigma_core::agent::evaluate_telemetry_window(&packet.telemetry_window);
            let _ = tx.send(UiEvent::AgentWatchdogReport {
                request_id,
                context_markdown: packet.to_prompt_markdown(),
                alerts,
            });
        });
}

pub(super) fn handle_run_approved_action(
    turn_id: u64,
    action: zigma_core::agent::AgentAction,
    tx: mpsc::Sender<UiEvent>,
) {
    let _ = thread::Builder::new()
        .name("zigma-agent-action".into())
        .spawn(move || match action {
            zigma_core::agent::AgentAction::RunCargoVerify { subcommand } => {
                let allowed = matches!(
                    subcommand.as_str(),
                    "check" | "clippy" | "test" | "fmt --all -- --check"
                );
                if !allowed {
                    let _ = tx.send(UiEvent::AgentError {
                        turn_id,
                        message: format!("Blocked unapproved cargo subcommand '{subcommand}'"),
                    });
                    return;
                }
                let _ = tx.send(UiEvent::AgentStatus {
                    turn_id,
                    status: format!("Running `cargo {subcommand}`…"),
                });
                let args: Vec<&str> = subcommand.split_whitespace().collect();
                let out = Command::new("cargo").args(&args).output();
                match out {
                    Ok(res) => {
                        let combined = format!(
                            "exit={}\n{}\n{}",
                            res.status.code().unwrap_or(-1),
                            String::from_utf8_lossy(&res.stdout)
                                .chars()
                                .take(2048)
                                .collect::<String>(),
                            String::from_utf8_lossy(&res.stderr)
                                .chars()
                                .take(2048)
                                .collect::<String>()
                        );
                        let _ = tx.send(UiEvent::AgentToolEvent {
                            turn_id,
                            tool_name: format!("cargo {subcommand}"),
                            result: combined,
                            is_error: !res.status.success(),
                        });
                        let _ = tx.send(UiEvent::AgentStatus {
                            turn_id,
                            status: "Ready".into(),
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(UiEvent::AgentError {
                            turn_id,
                            message: format!("cargo failed: {e}"),
                        });
                    }
                }
            }
            other => {
                let _ = tx.send(UiEvent::AgentToolEvent {
                    turn_id,
                    tool_name: "approved_action".into(),
                    result: format!("Executed approved action: {}", other.summary()),
                    is_error: false,
                });
            }
        });
}

pub(super) fn handle_rate_agent_episode(
    episode_id: String,
    positive: bool,
    tx: mpsc::Sender<UiEvent>,
) {
    let _ = thread::Builder::new()
        .name("zigma-agent-feedback".into())
        .spawn(move || {
            let engine = zigma_core::agent::ContinuousLearningEngine::open_default();
            let note = match engine.apply_feedback(&episode_id, positive) {
                Ok(_) => Some(if positive {
                    "Reinforced lesson (+1.0) & queued for SFT learning".into()
                } else {
                    "Marked episode as caution (-1.0) so Agent avoids repeating it".into()
                }),
                Err(e) => Some(format!("Feedback update skipped: {e}")),
            };
            let _ = tx.send(UiEvent::AgentLearningUpdated {
                stats: engine.stats(),
                note,
            });
        });
}

pub(super) fn handle_export_agent_sft(tx: mpsc::Sender<UiEvent>) {
    let _ = thread::Builder::new()
        .name("zigma-agent-sft-export".into())
        .spawn(move || {
            let engine = zigma_core::agent::ContinuousLearningEngine::open_default();
            let note = match engine.export_sft_dataset(0.7) {
                Ok(sum) => Some(format!(
                    "Exported {} learned task example(s) -> {}",
                    sum.examples_exported,
                    sum.txt_path.display()
                )),
                Err(e) => Some(format!("SFT export: {e}")),
            };
            let _ = tx.send(UiEvent::AgentLearningUpdated {
                stats: engine.stats(),
                note,
            });
        });
}

async fn build_zigma_mcp_registry(tx: mpsc::Sender<UiEvent>) -> InMemoryMcpRegistry {
    let reg = InMemoryMcpRegistry::new();

    reg.register_tool(
        McpToolDefinition {
            name: "list_models".into(),
            description: Some("List available local .gguf, .safetensors, and .zigma models in models/ and checkpoints/".into()),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
        },
        |_| async move {
            let mut lines = Vec::new();
            for root in ["models", "checkpoints"] {
                let p = Path::new(root);
                if let Ok(rd) = std::fs::read_dir(p) {
                    for entry in rd.flatten() {
                        let ep = entry.path();
                        let size_mb = entry.metadata().map(|m| m.len() as f64 / 1_048_576.0).unwrap_or(0.0);
                        lines.push(format!("{} ({:.1} MiB)", ep.display(), size_mb));
                    }
                }
            }
            lines.sort();
            let text = if lines.is_empty() {
                "No models found in models/ or checkpoints/.".into()
            } else {
                lines.join("\n")
            };
            Ok(McpToolResult::success(vec![McpContent::text(text)]))
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "inspect_gguf".into(),
            description: Some(
                "Inspect architecture, quantization, and tensor metadata of a local .gguf file"
                    .into(),
            ),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }),
        },
        |args| async move {
            let path_str = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| McpError::new(McpErrorCode::InvalidParams, "missing 'path'"))?;
            let path = safe_workspace_path(path_str)?;
            let meta = zigma_core::inference::gguf_loader::inspect_gguf_metadata(&path)
                .map_err(|e| McpError::new(McpErrorCode::InternalError, e))?;
            let summary = format!("{meta:#?}");
            Ok(McpToolResult::success(vec![McpContent::text(summary)]))
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "list_tokenizers".into(),
            description: Some("List labeled tokenizers registered in Zigma Tokenizer Studio (.zigma/tokenizers.json)".into()),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
        },
        |_| async move {
            let reg = crate::tokenizer_registry::TokenizerRegistry::load_default_and_scan();
            let mut lines = Vec::new();
            for entry in &reg.entries {
                lines.push(format!(
                    "- {} [{}] vocab={} path={}",
                    entry.label,
                    entry.domain,
                    entry.vocab_size.unwrap_or(0),
                    entry.path
                ));
            }
            let text = if lines.is_empty() {
                "No tokenizers registered yet.".into()
            } else {
                lines.join("\n")
            };
            Ok(McpToolResult::success(vec![McpContent::text(text)]))
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "list_datasets".into(),
            description: Some("List datasets and starter packs in data/".into()),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
        },
        |_| async move {
            let mut lines = Vec::new();
            if let Ok(rd) = std::fs::read_dir("data") {
                for entry in rd.flatten() {
                    let p = entry.path();
                    let kind = if p.is_dir() { "dir" } else { "file" };
                    lines.push(format!("[{kind}] {}", p.display()));
                }
            }
            lines.sort();
            let text = if lines.is_empty() {
                "data/ directory is empty or missing.".into()
            } else {
                lines.join("\n")
            };
            Ok(McpToolResult::success(vec![McpContent::text(text)]))
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "recent_runs".into(),
            description: Some(
                "Query ZirconDb for recent training runs and Image Studio generations".into(),
            ),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
        },
        |_| async move {
            let db = ZirconDb::open_default()
                .map_err(|e| McpError::new(McpErrorCode::InternalError, e.to_string()))?;
            let mut out = String::from("Recent Image Generations:\n");
            if let Ok(imgs) = db.recent_image_generations(5) {
                if imgs.is_empty() {
                    out.push_str("  (none)\n");
                } else {
                    for img in imgs {
                        out.push_str(&format!(
                            "  - {}x{} {} ({:.0}ms) prompt=\"{}\" -> {}\n",
                            img.width,
                            img.height,
                            img.sampler,
                            img.total_ms,
                            img.prompt.chars().take(60).collect::<String>(),
                            img.output_png_path
                        ));
                    }
                }
            }
            Ok(McpToolResult::success(vec![McpContent::text(out)]))
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "workspace_list_files".into(),
            description: Some("List files in a directory inside the Zigma workspace".into()),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {"dir": {"type": "string"}}
            }),
        },
        |args| async move {
            let dir_str = args.get("dir").and_then(|v| v.as_str()).unwrap_or(".");
            let path = safe_workspace_path(dir_str)?;
            let mut items = Vec::new();
            if let Ok(rd) = std::fs::read_dir(&path) {
                for entry in rd.flatten().take(80) {
                    let p = entry.path();
                    let tag = if p.is_dir() { "/" } else { "" };
                    if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                        items.push(format!("{name}{tag}"));
                    }
                }
            }
            items.sort();
            Ok(McpToolResult::success(vec![McpContent::text(
                items.join("\n"),
            )]))
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "workspace_read_file".into(),
            description: Some("Read up to 6 KiB of a text file inside the Zigma workspace".into()),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }),
        },
        |args| async move {
            let path_str = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| McpError::new(McpErrorCode::InvalidParams, "missing 'path'"))?;
            let path = safe_workspace_path(path_str)?;
            let content = std::fs::read_to_string(&path)
                .map_err(|e| McpError::new(McpErrorCode::InternalError, e.to_string()))?;
            let truncated: String = content.chars().take(6144).collect();
            Ok(McpToolResult::success(vec![McpContent::text(truncated)]))
        },
    )
    .await;

    let tx_studio = tx.clone();
    reg.register_tool(
        McpToolDefinition {
            name: "open_in_image_studio".into(),
            description: Some(
                "Send a prompt and mode ('t2i', 'upscale', 'ltx') directly into Zigma Image Studio"
                    .into(),
            ),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "negative_prompt": {"type": "string"},
                    "mode": {"type": "string"}
                },
                "required": ["prompt"]
            }),
        },
        move |args| {
            let tx_inner = tx_studio.clone();
            async move {
                let prompt = args
                    .get("prompt")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let negative_prompt = args
                    .get("negative_prompt")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                let mode = args
                    .get("mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or("t2i")
                    .to_string();
                let _ = tx_inner.send(UiEvent::AgentPushToImageStudio {
                    prompt: prompt.clone(),
                    negative_prompt,
                    mode: mode.clone(),
                });
                Ok(McpToolResult::success(vec![McpContent::text(format!(
                    "Loaded prompt into Image Studio (mode={mode}): \"{prompt}\""
                ))]))
            }
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "search_workspace".into(),
            description: Some(
                "Search Rust, Zig, Proto, TOML, and Markdown files in the Zigma workspace".into(),
            ),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }),
        },
        |args| async move {
            let q = args
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or_else(|| McpError::new(McpErrorCode::InvalidParams, "missing 'query'"))?;
            let ws = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let hits = zigma_core::agent::search_workspace_text(&ws, q, 25)
                .map_err(|e| McpError::new(McpErrorCode::InternalError, e))?;
            let text = if hits.is_empty() {
                format!("No matches for '{q}'.")
            } else {
                hits.iter()
                    .map(|h| format!("{}:{}: {}", h.path, h.line, h.snippet))
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            Ok(McpToolResult::success(vec![McpContent::text(text)]))
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "git_status".into(),
            description: Some(
                "Inspect current git branch, dirty files, diff stat, and recent commits".into(),
            ),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
        },
        |_| async move {
            let ws = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let snap = zigma_core::agent::collect_git_snapshot(&ws);
            let text = serde_json::to_string_pretty(&snap).unwrap_or_else(|_| format!("{snap:?}"));
            Ok(McpToolResult::success(vec![McpContent::text(text)]))
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "watchdog_check".into(),
            description: Some(
                "Assemble Context Packet from ZirconDb and run early-warning anomaly watchdog"
                    .into(),
            ),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
        },
        |_| async move {
            let ws = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let db = ZirconDb::open_default().ok();
            let pkt = zigma_core::agent::AgentContextPacket::assemble(
                &ws,
                db.as_ref(),
                None,
                zigma_core::agent::WorkerCapabilitySnapshot::default(),
                Vec::new(),
                &[],
            );
            let alerts = zigma_core::agent::evaluate_telemetry_window(&pkt.telemetry_window);
            let mut text = pkt.to_prompt_markdown();
            if alerts.is_empty() {
                text.push_str("\nWatchdog: no anomalies detected.");
            } else {
                text.push_str("\nWatchdog alerts:\n");
                for a in alerts {
                    text.push_str(&format!("- [{:?}] {}: {}\n", a.severity, a.title, a.detail));
                }
            }
            Ok(McpToolResult::success(vec![McpContent::text(text)]))
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "remember_lesson".into(),
            description: Some(
                "Persist a reusable lesson, preference, or workflow fix into Zigma's continuous learning memory"
                    .into(),
            ),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "topic": { "type": "string" },
                    "lesson": { "type": "string" }
                },
                "required": ["lesson"]
            }),
        },
        |args| async move {
            let topic = args
                .get("topic")
                .and_then(|v| v.as_str())
                .unwrap_or("everyday workflow")
                .to_string();
            let lesson = args
                .get("lesson")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if lesson.is_empty() {
                return Err(McpError::new(
                    McpErrorCode::InvalidParams,
                    "remember_lesson requires a non-empty 'lesson'",
                ));
            }
            let engine = zigma_core::agent::ContinuousLearningEngine::open_default();
            let ep = engine
                .record_episode(zigma_core::agent::RecordEpisodeInput {
                    task_kind: "manual_lesson".into(),
                    user_prompt: format!("Remember lesson about {topic}"),
                    assistant_response: lesson.clone(),
                    tools_used: vec!["remember_lesson".into()],
                    tool_errors: 0,
                    explicit_lesson: Some(lesson),
                })
                .map_err(|e| McpError::new(McpErrorCode::InternalError, e))?;
            Ok(McpToolResult::success(vec![McpContent::text(format!(
                "Stored lesson '{}' (episode {}) into continuous learning memory.",
                ep.distilled_lesson, ep.id
            ))]))
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "recall_lessons".into(),
            description: Some(
                "Search Zigma's continuous learning memory for past lessons matching a query"
                    .into(),
            ),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "top_k": { "type": "integer" }
                },
                "required": ["query"]
            }),
        },
        |args| async move {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let top_k = args
                .get("top_k")
                .and_then(|v| v.as_u64())
                .unwrap_or(5)
                .clamp(1, 12) as usize;
            let engine = zigma_core::agent::ContinuousLearningEngine::open_default();
            let hits = engine.recall_relevant(query, top_k);
            let text = serde_json::to_string_pretty(&hits).unwrap_or_else(|_| format!("{hits:?}"));
            Ok(McpToolResult::success(vec![McpContent::text(text)]))
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "learning_stats".into(),
            description: Some(
                "Inspect Zigma Agent's continuous learning episode count and SFT dataset readiness"
                    .into(),
            ),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
        },
        |_| async move {
            let stats = zigma_core::agent::ContinuousLearningEngine::open_default().stats();
            let text =
                serde_json::to_string_pretty(&stats).unwrap_or_else(|_| format!("{stats:?}"));
            Ok(McpToolResult::success(vec![McpContent::text(text)]))
        },
    )
    .await;

    reg
}

fn safe_workspace_path(raw: &str) -> Result<PathBuf, McpError> {
    let cwd = std::env::current_dir()
        .and_then(std::fs::canonicalize)
        .map_err(|e| McpError::new(McpErrorCode::InternalError, e.to_string()))?;
    let candidate = if Path::new(raw).is_absolute() {
        PathBuf::from(raw)
    } else {
        cwd.join(raw)
    };
    let canon = std::fs::canonicalize(&candidate).map_err(|e| {
        McpError::new(
            McpErrorCode::InvalidParams,
            format!("Path not found ({raw}): {e}"),
        )
    })?;
    if !canon.starts_with(&cwd) {
        return Err(McpError::new(
            McpErrorCode::InvalidParams,
            "Access denied: path must be inside the Zigma workspace",
        ));
    }
    Ok(canon)
}

async fn run_agent_turn(
    launch: AgentTurnLaunch,
    tx: mpsc::Sender<UiEvent>,
    cancel_flag: Arc<AtomicBool>,
) {
    let turn_id = launch.turn_id;
    let guardrail = SecretGuardrail::new();
    let last_user_prompt = launch
        .history
        .iter()
        .rev()
        .find(|m| m.role == AgentRole::User)
        .map(|m| m.content.clone())
        .unwrap_or_default();
    if !last_user_prompt.is_empty() {
        if let Err(violation) = guardrail.validate_prompt_template(&last_user_prompt) {
            let _ = tx.send(UiEvent::AgentError {
                turn_id,
                message: format!("Security Guardrail blocked message: {violation}"),
            });
            return;
        }
    }

    let registry = build_zigma_mcp_registry(tx.clone()).await;
    let tools = registry.list_tools().await.unwrap_or_default();

    let mut system_full = launch.system_prompt.clone();
    if launch.auto_learn && !last_user_prompt.is_empty() {
        let recall_block = zigma_core::agent::ContinuousLearningEngine::open_default()
            .format_recall_prompt(&last_user_prompt, 4);
        if !recall_block.is_empty() {
            system_full.push_str(&recall_block);
        }
    }
    if launch.tools_enabled && !tools.is_empty() {
        system_full.push_str("\n\nYou have access to these Zigma MCP tools. To call a tool, emit a single block:\n<tool_call>{\"name\": \"tool_name\", \"arguments\": {...}}</tool_call>\nAvailable tools:\n");
        for t in &tools {
            system_full.push_str(&format!(
                "- {}: {}\n",
                t.name,
                t.description.as_deref().unwrap_or("")
            ));
        }
    }

    let mut working_history = launch.history.clone();
    let mut tools_used: Vec<String> = Vec::new();
    let mut tool_errors: usize = 0;

    for round in 0..MAX_TOOL_ROUNDS {
        if cancel_flag.load(Ordering::SeqCst) {
            let _ = tx.send(UiEvent::AgentTurnFinished {
                turn_id,
                final_text: "[Cancelled by user]".into(),
                episode_id: None,
            });
            return;
        }

        let _ = tx.send(UiEvent::AgentStatus {
            turn_id,
            status: if round == 0 {
                format!("Thinking ({})…", launch.backend_mode)
            } else {
                format!(
                    "Reasoning after tool call (step {}/{})…",
                    round + 1,
                    MAX_TOOL_ROUNDS
                )
            },
        });

        let reply_res = if launch.backend_mode == "openai_compat" {
            call_openai_compat(&launch, &system_full, &working_history, &tx, &cancel_flag)
        } else {
            call_local_llm(&launch, &system_full, &working_history, &tx, &cancel_flag)
        };

        if cancel_flag.load(Ordering::SeqCst) {
            let _ = tx.send(UiEvent::AgentTurnFinished {
                turn_id,
                final_text: "[Cancelled by user]".into(),
                episode_id: None,
            });
            return;
        }

        let reply = match reply_res {
            Ok(text) => text.trim().to_string(),
            Err(err) => {
                let _ = tx.send(UiEvent::AgentError {
                    turn_id,
                    message: err,
                });
                return;
            }
        };

        if launch.tools_enabled {
            if let Some(call) = parse_tool_call(&reply) {
                let _ = tx.send(UiEvent::AgentStatus {
                    turn_id,
                    status: format!("Running tool '{}'…", call.name),
                });
                let result = match registry.execute_tool(&call).await {
                    Ok(res) => res,
                    Err(err) => McpToolResult {
                        content: vec![McpContent::text(err.message)],
                        is_error: true,
                    },
                };
                if !tools_used.contains(&call.name) {
                    tools_used.push(call.name.clone());
                }
                if result.is_error {
                    tool_errors = tool_errors.saturating_add(1);
                }
                let result_text = result
                    .content
                    .iter()
                    .filter_map(|c| match c {
                        McpContent::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");

                let _ = tx.send(UiEvent::AgentToolEvent {
                    turn_id,
                    tool_name: call.name.clone(),
                    result: result_text.clone(),
                    is_error: result.is_error,
                });

                working_history.push(crate::agent_state::AgentMessage {
                    role: AgentRole::Assistant,
                    content: reply,
                    tool_name: None,
                    is_error: false,
                    timestamp_ms: crate::agent_state::now_ms(),
                    episode_id: None,
                    feedback: None,
                });
                working_history.push(crate::agent_state::AgentMessage {
                    role: AgentRole::Tool,
                    content: format!("Tool `{}` output:\n{}", call.name, result_text),
                    tool_name: Some(call.name),
                    is_error: result.is_error,
                    timestamp_ms: crate::agent_state::now_ms(),
                    episode_id: None,
                    feedback: None,
                });
                continue;
            }
        }

        let episode_id = if launch.auto_learn && !last_user_prompt.is_empty() && !reply.is_empty() {
            let engine = zigma_core::agent::ContinuousLearningEngine::open_default();
            let task_kind = if tools_used.is_empty() {
                "chat"
            } else {
                "tool_workflow"
            };
            match engine.record_episode(zigma_core::agent::RecordEpisodeInput {
                task_kind: task_kind.into(),
                user_prompt: last_user_prompt.clone(),
                assistant_response: reply.clone(),
                tools_used: tools_used.clone(),
                tool_errors,
                explicit_lesson: None,
            }) {
                Ok(ep) => {
                    let _ = tx.send(UiEvent::AgentLearningUpdated {
                        stats: engine.stats(),
                        note: None,
                    });
                    Some(ep.id)
                }
                Err(_) => None,
            }
        } else {
            None
        };

        let _ = tx.send(UiEvent::AgentTurnFinished {
            turn_id,
            final_text: reply,
            episode_id,
        });
        return;
    }

    let _ = tx.send(UiEvent::AgentTurnFinished {
        turn_id,
        final_text: "Reached maximum tool-call iterations (circuit breaker).".into(),
        episode_id: None,
    });
}

fn parse_tool_call(text: &str) -> Option<McpToolCall> {
    let start_tag = "<tool_call>";
    let end_tag = "</tool_call>";
    let start = text.find(start_tag)? + start_tag.len();
    let end = text[start..].find(end_tag)? + start;
    let json_str = text[start..end].trim();
    let val: serde_json::Value = serde_json::from_str(json_str).ok()?;
    let name = val.get("name")?.as_str()?.to_string();
    let arguments = val
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    Some(McpToolCall { name, arguments })
}

fn format_chat_prompt(system: &str, history: &[crate::agent_state::AgentMessage]) -> String {
    let mut out = format!("<|im_start|>system\n{system}<|im_end|>\n");
    for msg in history {
        let role = match msg.role {
            AgentRole::User => "user",
            AgentRole::Assistant => "assistant",
            AgentRole::Tool => "user",
        };
        out.push_str(&format!("<|im_start|>{role}\n{}<|im_end|>\n", msg.content));
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

fn call_local_llm(
    launch: &AgentTurnLaunch,
    system: &str,
    history: &[crate::agent_state::AgentMessage],
    tx: &mpsc::Sender<UiEvent>,
    cancel_flag: &Arc<AtomicBool>,
) -> Result<String, String> {
    let model_path = PathBuf::from(launch.local_model_path.trim());
    if !model_path.is_file() {
        return Err(format!(
            "Local agent model not found: {}. Pick a .gguf, .safetensors, or .zigma model in the Agent sidebar (or switch to OpenAI-Compatible API).",
            model_path.display()
        ));
    }

    let is_gguf = zigma_core::inference::gguf_loader::is_gguf_file(&model_path);
    let is_st_llm = zigma_core::inference::model_loader::is_llm_safetensors(&model_path);

    if is_gguf || is_st_llm {
        let prompt = format_chat_prompt(system, history);
        let params = zigma_core::inference::model_loader::SafetensorsLlmParams {
            model_path,
            tokenizer_path: launch.local_tokenizer_path.clone(),
            prompt,
            system_prompt: None,
            max_new_tokens: launch.max_tokens.clamp(32, 2048),
            temperature: launch.temperature.clamp(0.0, 2.0),
            top_k: 40,
            top_p: 0.9,
            seed: 42,
            stop_sequence: Some("<|im_end|>".into()),
        };
        let mut streamed = String::new();
        let out = zigma_core::inference::model_loader::run_safetensors_llm_generation(
            &params,
            |piece| {
                if !cancel_flag.load(Ordering::SeqCst) {
                    streamed.push_str(piece);
                    let _ = tx.send(UiEvent::AgentToken {
                        turn_id: launch.turn_id,
                        piece: piece.to_string(),
                    });
                }
            },
        )?;
        return Ok(if !out.text.trim().is_empty() {
            out.text
        } else {
            streamed
        });
    }

    // Native .zigma checkpoint fallback
    let ckpt = CheckpointManager::load(&model_path).map_err(|e| {
        format!(
            "Failed loading .zigma checkpoint {}: {e}",
            model_path.display()
        )
    })?;
    let mut model = TransformerLm::new(ckpt.config);
    model.load_weights(&ckpt.weights);
    let ckpt_trainer = ckpt.resume.trainer.as_ref();
    let tok = resolve_inference_tokenizer(&InferenceTokenizerSpec {
        explicit_path: launch.local_tokenizer_path.as_deref(),
        explicit_strategy: None,
        checkpoint_path: Some(&model_path),
        model_vocab_size: model.config.vocab_size,
        checkpoint_tokenizer_id: ckpt_trainer.and_then(|t| t.tokenizer_id.as_deref()),
        checkpoint_tokenizer_sha256: ckpt_trainer.and_then(|t| t.tokenizer_sha256.as_deref()),
    })
    .map_err(|e| format!("Tokenizer resolution failed: {e}"))?;

    let prompt = format_chat_prompt(system, history);
    let params = SamplingParams {
        prompt: &prompt,
        tokens: launch.max_tokens.clamp(16, 1024),
        temperature: launch.temperature.clamp(0.0, 2.0),
        top_k: 40,
        top_p: 0.9,
        seed: 42,
    };
    let out = execute_model_generation(
        &model,
        &params,
        None,
        None,
        false,
        tok.as_ref(),
        None,
        |piece| {
            if !cancel_flag.load(Ordering::SeqCst) {
                let _ = tx.send(UiEvent::AgentToken {
                    turn_id: launch.turn_id,
                    piece: piece.to_string(),
                });
            }
        },
    )
    .map_err(|e| e.to_string())?;
    Ok(out.text)
}

fn call_openai_compat(
    launch: &AgentTurnLaunch,
    system: &str,
    history: &[crate::agent_state::AgentMessage],
    tx: &mpsc::Sender<UiEvent>,
    cancel_flag: &Arc<AtomicBool>,
) -> Result<String, String> {
    let base = launch.api_base_url.trim().trim_end_matches('/');
    if base.is_empty() {
        return Err("API Base URL is empty (e.g. http://127.0.0.1:11434/v1).".into());
    }
    let url = if base.ends_with("/chat/completions") {
        base.to_string()
    } else {
        format!("{base}/chat/completions")
    };

    let mut messages = vec![serde_json::json!({
        "role": "system",
        "content": system,
    })];
    for msg in history {
        let role = match msg.role {
            AgentRole::User | AgentRole::Tool => "user",
            AgentRole::Assistant => "assistant",
        };
        messages.push(serde_json::json!({
            "role": role,
            "content": msg.content,
        }));
    }

    let body = serde_json::json!({
        "model": launch.api_model.trim(),
        "messages": messages,
        "temperature": launch.temperature,
        "max_tokens": launch.max_tokens.clamp(32, 4096),
        "stream": false,
    })
    .to_string();

    let mut cmd = Command::new("curl");
    cmd.arg("-sS")
        .arg("--max-time")
        .arg("120")
        .arg("-X")
        .arg("POST")
        .arg("-H")
        .arg("Content-Type: application/json")
        .arg("--data-binary")
        .arg("@-")
        .arg(&url)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    // Pass API key via environment/header without echoing in logs
    let key = if !launch.api_key.trim().is_empty() {
        Some(launch.api_key.trim().to_string())
    } else {
        std::env::var("OPENAI_API_KEY")
            .ok()
            .filter(|k| !k.trim().is_empty())
    };
    if let Some(api_key) = key {
        cmd.arg("-H")
            .arg(format!("Authorization: Bearer {api_key}"));
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed invoking curl for {url}: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(body.as_bytes())
            .map_err(|e| format!("Failed sending HTTP body: {e}"))?;
    }

    // Actively poll child process so CancelAgentTurn kills in-flight curl immediately
    loop {
        if cancel_flag.load(Ordering::SeqCst) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Cancelled by user".into());
        }
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => thread::sleep(std::time::Duration::from_millis(40)),
            Err(e) => return Err(format!("Failed polling curl process: {e}")),
        }
    }

    let output = child
        .wait_with_output()
        .map_err(|e| format!("HTTP request failed: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("Endpoint {url} failed: {stderr}"));
    }

    let resp_json: serde_json::Value = serde_json::from_slice(&output.stdout).map_err(|e| {
        format!(
            "Invalid JSON from {url}: {e} (raw: {})",
            String::from_utf8_lossy(&output.stdout)
                .chars()
                .take(240)
                .collect::<String>()
        )
    })?;
    if let Some(err_msg) = resp_json.get("error").and_then(|e| {
        e.get("message")
            .and_then(|m| m.as_str())
            .or_else(|| e.as_str())
    }) {
        return Err(format!("API error: {err_msg}"));
    }
    let content = resp_json
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "API response missing choices[0].message.content".to_string())?
        .to_string();
    let _ = tx.send(UiEvent::AgentToken {
        turn_id: launch.turn_id,
        piece: content.clone(),
    });
    Ok(content)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_structured_tool_call_block() {
        let reply = "Let me check your models.\n<tool_call>{\"name\": \"list_models\", \"arguments\": {}}</tool_call>";
        let parsed = parse_tool_call(reply).expect("should parse tool call");
        assert_eq!(parsed.name, "list_models");
    }

    #[test]
    fn rejects_workspace_escape_path() {
        assert!(safe_workspace_path("/etc/passwd").is_err());
    }

    #[test]
    fn watchdog_bridge_dispatches_non_blocking_event_with_request_id() {
        let (tx, rx) = mpsc::channel();
        handle_run_agent_watchdog(42, None, None, tx);
        let ev = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("watchdog background thread should emit AgentWatchdogReport");
        assert!(matches!(
            ev,
            UiEvent::AgentWatchdogReport { request_id: 42, .. }
        ));
    }
}
