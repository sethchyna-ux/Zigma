use super::inference::{execute_model_generation, SamplingParams};
use super::{AgentTurnLaunch, UiEvent};
use crate::agent_state::AgentRole;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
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

pub(super) fn build_cargo_command() -> Command {
    let mut path_entries: Vec<PathBuf> = Vec::new();
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        path_entries.push(home.join(".cargo/bin"));
    }
    path_entries.push(PathBuf::from("/opt/homebrew/opt/rustup/bin"));
    path_entries.push(PathBuf::from("/opt/homebrew/bin"));
    path_entries.push(PathBuf::from("/usr/local/bin"));

    let cargo_bin = path_entries
        .iter()
        .map(|d| d.join("cargo"))
        .find(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("cargo"));

    let mut cmd = Command::new(cargo_bin);
    let existing_path = std::env::var_os("PATH").unwrap_or_default();
    let mut joined: Vec<PathBuf> = path_entries;
    joined.extend(std::env::split_paths(&existing_path));
    if let Ok(new_path) = std::env::join_paths(joined) {
        cmd.env("PATH", new_path);
    }
    if std::env::var_os("CARGO_BUILD_JOBS").is_none() {
        cmd.env("CARGO_BUILD_JOBS", "4");
    }
    if let Some(ws) = std::env::var_os("ZIGMA_WORKSPACE_DIR") {
        if !ws.is_empty() {
            cmd.current_dir(ws);
        }
    }
    cmd
}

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
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                rt.block_on(run_agent_turn(*launch, tx.clone(), cancel_flag));
            }));
            if let Err(payload) = res {
                let msg = payload
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_string())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "unknown panic in agent worker".to_string());
                let _ = tx.send(UiEvent::AgentError {
                    turn_id,
                    message: format!("Agent runtime error: {msg}"),
                });
            }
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
            let rpc_token_configured = crate::rpc_token::is_configured();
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
                let out = build_cargo_command().args(&args).output();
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
                    result: format!(
                        "Approved action '{}' has no executor implemented yet; no changes were made.",
                        other.summary()
                    ),
                    is_error: true,
                });
            }
        });
}

pub(super) fn handle_discover_mcp_tools(turn_id: u64, tx: mpsc::Sender<UiEvent>) {
    let _ = thread::Builder::new()
        .name("zigma-mcp-discover".into())
        .spawn(move || {
            let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            else {
                let _ = tx.send(UiEvent::AgentError {
                    turn_id,
                    message: "Failed creating runtime for MCP discovery".into(),
                });
                return;
            };
            rt.block_on(async move {
                use zigma_core::mcp::{McpClientManager, McpWorkspaceConfig};
                let cfg_path = PathBuf::from(".zigma/mcp.json");
                let cfg = match McpWorkspaceConfig::load_from_path(&cfg_path) {
                    Ok(c) => c,
                    Err(err) => {
                        let _ = tx.send(UiEvent::AgentToolEvent {
                            turn_id,
                            tool_name: "mcp_discover".into(),
                            result: err,
                            is_error: true,
                        });
                        return;
                    }
                };
                let (mgr, errs) = McpClientManager::connect_from_config(&cfg, None).await;
                let mut lines = Vec::new();
                for name in mgr.server_names() {
                    let tlabel = mgr.transport_label(&name).unwrap_or("unknown");
                    if let Some(exec) = mgr.get_executor(&name) {
                        match exec.list_tools().await {
                            Ok(tools) => {
                                lines.push(format!(
                                    "[{tlabel}] {name}: {} tool(s): {}",
                                    tools.len(),
                                    tools
                                        .iter()
                                        .map(|t| t.name.as_str())
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                ));
                            }
                            Err(e) => {
                                lines.push(format!("[{tlabel}] {name}: tools/list failed: {e}"));
                            }
                        }
                    }
                }
                for (name, err) in errs {
                    lines.push(format!("[error] {name}: connect failed: {err}"));
                }
                mgr.shutdown_all().await;
                let result = if lines.is_empty() {
                    "No enabled MCP servers in .zigma/mcp.json.".to_string()
                } else {
                    lines.join("\n")
                };
                let _ = tx.send(UiEvent::AgentToolEvent {
                    turn_id,
                    tool_name: "mcp_discover".into(),
                    result,
                    is_error: false,
                });
            });
        });
}

pub(super) fn handle_execute_approved_mcp_call(
    approval_id: u64,
    turn_id: u64,
    server_name: String,
    tool_id: String,
    arguments_json: String,
    tx: mpsc::Sender<UiEvent>,
) {
    let _ = thread::Builder::new()
        .name("zigma-mcp-call".into())
        .spawn(move || {
            let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            else {
                let _ = tx.send(UiEvent::McpCallFinished {
                    approval_id,
                    turn_id,
                    tool_id,
                    result: "Failed creating runtime for MCP tool execution".into(),
                    is_error: true,
                });
                return;
            };
            rt.block_on(async move {
                use zigma_core::governance::{CircuitBreakerConfig, FlightRecorder};
                use zigma_core::mcp::{
                    GovernedCallContext, GovernedMcpGateway, McpClientManager, McpContent,
                    McpToolCall, McpWorkspaceConfig,
                };
                use zigma_core::security::{IsolationBoundary, SessionId, TenantContext, TenantId};

                let arguments: serde_json::Value = match serde_json::from_str(&arguments_json) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = tx.send(UiEvent::McpCallFinished {
                            approval_id,
                            turn_id,
                            tool_id,
                            result: format!("Invalid MCP tool arguments JSON: {e}"),
                            is_error: true,
                        });
                        return;
                    }
                };
                let cfg = match McpWorkspaceConfig::load_from_path(Path::new(".zigma/mcp.json")) {
                    Ok(c) => c,
                    Err(err) => {
                        let _ = tx.send(UiEvent::McpCallFinished {
                            approval_id,
                            turn_id,
                            tool_id,
                            result: err,
                            is_error: true,
                        });
                        return;
                    }
                };
                let Some(entry) = cfg
                    .servers
                    .iter()
                    .find(|s| s.name == server_name && s.enabled)
                else {
                    let _ = tx.send(UiEvent::McpCallFinished {
                        approval_id,
                        turn_id,
                        tool_id,
                        result: format!(
                            "Enabled MCP server '{server_name}' not found in .zigma/mcp.json"
                        ),
                        is_error: true,
                    });
                    return;
                };

                let tenant = TenantContext::new(
                    TenantId::new("ui-local"),
                    SessionId::random(),
                    IsolationBoundary::SharedProcessIsolatedMemory,
                );
                let audit_path = PathBuf::from(".zigma/audit/mcp_flight_recorder.jsonl");
                if let Some(parent) = audit_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let recorder = FlightRecorder::from_file(&audit_path).ok().map(Arc::new);
                let breaker_cfg = CircuitBreakerConfig {
                    task_id: format!("ui-mcp-{approval_id}"),
                    max_iterations: 2,
                    ..Default::default()
                };
                let call = McpToolCall {
                    name: tool_id.clone(),
                    arguments,
                    meta: None,
                };
                let ctx = GovernedCallContext {
                    tenant: &tenant,
                    task_id: "ui-mcp",
                    session_id: tenant.session_id.as_str(),
                    active_skill: None,
                    // Only reached after explicit UI Approve-Once button click.
                    explicitly_approved: true,
                };

                let mut mgr = McpClientManager::new();
                let outcome = match mgr.connect_entry(entry, None).await {
                    Ok(()) => match mgr.get_executor(&entry.name) {
                        Some(exec) => {
                            let mut gw = GovernedMcpGateway::new(exec, breaker_cfg);
                            if let Some(rec) = recorder {
                                gw = gw.with_flight_recorder(rec);
                            }
                            let res = gw.execute_governed(&ctx, &call).await;
                            mgr.shutdown_all().await;
                            res
                        }
                        None => Err(zigma_core::mcp::McpError::new(
                            zigma_core::mcp::McpErrorCode::TransportError,
                            format!("MCP client '{}' unavailable", entry.name),
                        )),
                    },
                    Err(e) => Err(e),
                };

                match outcome {
                    Ok(res) => {
                        let text = res
                            .content
                            .iter()
                            .filter_map(McpContent::as_text)
                            .collect::<Vec<_>>()
                            .join("\n");
                        let _ = tx.send(UiEvent::McpCallFinished {
                            approval_id,
                            turn_id,
                            tool_id,
                            result: text,
                            is_error: res.is_error,
                        });
                    }
                    Err(err) => {
                        let _ = tx.send(UiEvent::McpCallFinished {
                            approval_id,
                            turn_id,
                            tool_id,
                            result: err.to_string(),
                            is_error: true,
                        });
                    }
                }
            });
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

fn scheduler_workspace_root() -> PathBuf {
    crate::bridge::workspace_root()
}

fn scheduler_flight_recorder_path(workspace_root: &Path) -> PathBuf {
    workspace_root.join(".zigma/audit/scheduler_flight_recorder.jsonl")
}

/// Shared process-wide `SchedulerRunner` & dispatch mutex so background ticks, manual Run Now,
/// and Cora MCP tools all share one FlightRecorder hash-chain and persistent circuit breakers.
fn shared_ui_scheduler_runner() -> (
    PathBuf,
    Arc<zigma_core::scheduler::SchedulerRunner>,
    &'static Mutex<()>,
) {
    static RUNNER: OnceLock<(PathBuf, Arc<zigma_core::scheduler::SchedulerRunner>)> =
        OnceLock::new();
    static DISPATCH_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    let (ws, runner) = RUNNER.get_or_init(|| {
        let ws = scheduler_workspace_root();
        let cfg = zigma_core::scheduler::SchedulerRunnerConfig::for_workspace(ws.clone());
        let audit_path = scheduler_flight_recorder_path(&ws);
        if let Some(parent) = audit_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let recorder = zigma_core::governance::FlightRecorder::from_file(&audit_path)
            .unwrap_or_else(|_| zigma_core::governance::FlightRecorder::in_memory());
        let runner = Arc::new(zigma_core::scheduler::SchedulerRunner::new(
            cfg,
            Arc::new(recorder),
        ));
        (ws, runner)
    });
    let lock = DISPATCH_LOCK.get_or_init(|| Mutex::new(()));
    (ws.clone(), Arc::clone(runner), lock)
}

fn open_ui_scheduler_runner(_workspace_root: &Path) -> Arc<zigma_core::scheduler::SchedulerRunner> {
    shared_ui_scheduler_runner().1
}

/// Polls SQLite for any due scheduled tasks and executes them on a non-blocking background thread.
/// Uses `try_lock` so overlapping ticks or manual `Run Now` executions never stack up.
pub(super) fn tick_db_scheduler_if_due(tx: &mpsc::Sender<UiEvent>) {
    let tx = tx.clone();
    let _ = thread::Builder::new()
        .name("zigma-sched-tick".into())
        .spawn(move || {
            let (ws, runner, lock) = shared_ui_scheduler_runner();
            let Ok(_guard) = lock.try_lock() else {
                return;
            };
            let now = zigma_core::db::now_ms();
            let Ok(summaries) = runner.tick_once(now) else {
                return;
            };
            if summaries.is_empty() {
                return;
            }
            let db_path = ws.join(".zigma/zircon.db");
            let tasks = zigma_core::db::ZirconDb::open(&db_path)
                .and_then(|db| db.list_scheduled_tasks())
                .unwrap_or_default();
            if let Some(last) = summaries.into_iter().last() {
                let flight_record = read_latest_flight_record(&ws, Some(&last.task_id))
                    .or_else(|| read_latest_flight_record(&ws, None));
                let _ = tx.send(UiEvent::DbScheduledTaskRunFinished {
                    summary: Box::new(last),
                    tasks,
                    flight_record,
                });
                let stats = runner.learning_engine().stats();
                let _ = tx.send(UiEvent::AgentLearningUpdated { stats, note: None });
            }
        });
}

fn read_latest_flight_record(
    workspace_root: &Path,
    filter_task_id: Option<&str>,
) -> Option<crate::agent_state::FlightRecordOutcomeSummary> {
    let audit_path = scheduler_flight_recorder_path(workspace_root);
    let recorder = zigma_core::governance::FlightRecorder::from_file(&audit_path).ok()?;
    let chain_verified = recorder.verify_integrity().unwrap_or(false);
    let total_frames = recorder.len();
    if total_frames == 0 {
        return None;
    }
    for seq in (0..total_frames).rev() {
        let Some(frame) = recorder.get_frame(seq) else {
            continue;
        };
        if let Some(tid) = filter_task_id {
            if frame.task_id != tid {
                continue;
            }
        }
        let first_tool = frame.tool_executions.first();
        return Some(crate::agent_state::FlightRecordOutcomeSummary {
            sequence_number: frame.sequence_number,
            record_id: frame.record_id,
            timestamp_utc: frame.timestamp_utc,
            task_id: frame.task_id,
            phase: frame.phase,
            reasoning: frame.reasoning,
            tool_name: first_tool
                .map(|t| t.tool_name.clone())
                .unwrap_or_else(|| "scheduler".into()),
            sanitized_result: first_tool
                .map(|t| t.sanitized_result.clone())
                .unwrap_or_default(),
            duration_ms: first_tool.map(|t| t.execution_duration_ms).unwrap_or(0),
            success: first_tool.map(|t| t.success).unwrap_or(true),
            chain_verified,
            total_frames,
        });
    }
    None
}

pub(super) fn handle_load_db_scheduled_tasks(tx: mpsc::Sender<UiEvent>) {
    let _ = thread::Builder::new()
        .name("zigma-sched-load".into())
        .spawn(move || {
            let ws = scheduler_workspace_root();
            let db_path = ws.join(".zigma/zircon.db");
            let (tasks, note) = match zigma_core::db::ZirconDb::open(&db_path) {
                Ok(db) => match db.list_scheduled_tasks() {
                    Ok(rows) => (rows, None),
                    Err(e) => (Vec::new(), Some(format!("Failed loading schedules: {e}"))),
                },
                Err(e) => (Vec::new(), Some(format!("Failed opening ZirconDb: {e}"))),
            };
            let flight_record = read_latest_flight_record(&ws, None);
            let _ = tx.send(UiEvent::DbScheduledTasksLoaded {
                tasks,
                flight_record,
                note,
            });
        });
}

pub(super) fn handle_seed_default_scheduled_tasks(tx: mpsc::Sender<UiEvent>) {
    let _ = thread::Builder::new()
        .name("zigma-sched-seed".into())
        .spawn(move || {
            let ws = scheduler_workspace_root();
            let runner = open_ui_scheduler_runner(&ws);
            let now = zigma_core::db::now_ms();
            let note = match runner.seed_default_tasks(now) {
                Ok(seeded) => Some(format!(
                    "Seeded {} default Zigma maintenance preset(s).",
                    seeded.len()
                )),
                Err(e) => Some(format!("Seed defaults failed: {e}")),
            };
            let db_path = ws.join(".zigma/zircon.db");
            let tasks = zigma_core::db::ZirconDb::open(&db_path)
                .and_then(|db| db.list_scheduled_tasks())
                .unwrap_or_default();
            let flight_record = read_latest_flight_record(&ws, None);
            let _ = tx.send(UiEvent::DbScheduledTasksLoaded {
                tasks,
                flight_record,
                note,
            });
        });
}

pub(super) fn handle_toggle_db_scheduled_task(
    task_id: String,
    enabled: bool,
    tx: mpsc::Sender<UiEvent>,
) {
    let _ = thread::Builder::new()
        .name("zigma-sched-toggle".into())
        .spawn(move || {
            let ws = scheduler_workspace_root();
            let db_path = ws.join(".zigma/zircon.db");
            let now = zigma_core::db::now_ms();
            let note;
            let tasks = match zigma_core::db::ZirconDb::open(&db_path) {
                Ok(db) => {
                    if let Ok(Some(existing)) = db.get_scheduled_task(&task_id) {
                        let next_run = if enabled && existing.next_run_at <= now {
                            zigma_core::scheduler::ScheduleSpec::parse(&existing.cron_or_interval)
                                .ok()
                                .and_then(|s| s.next_run_after(now).ok())
                        } else {
                            None
                        };
                        match db.set_scheduled_task_enabled(&task_id, enabled, next_run) {
                            Ok(_) => {
                                note = Some(format!(
                                    "Task '{}' {}.",
                                    existing.name,
                                    if enabled { "enabled" } else { "paused" }
                                ));
                            }
                            Err(e) => note = Some(format!("Toggle failed: {e}")),
                        }
                    } else {
                        note = Some(format!("Scheduled task '{task_id}' not found."));
                    }
                    db.list_scheduled_tasks().unwrap_or_default()
                }
                Err(e) => {
                    note = Some(format!("Failed opening ZirconDb: {e}"));
                    Vec::new()
                }
            };
            let flight_record = read_latest_flight_record(&ws, None);
            let _ = tx.send(UiEvent::DbScheduledTasksLoaded {
                tasks,
                flight_record,
                note,
            });
        });
}

pub(super) fn handle_run_db_scheduled_task_now(task_id: String, tx: mpsc::Sender<UiEvent>) {
    let _ = thread::Builder::new()
        .name("zigma-sched-run-now".into())
        .spawn(move || {
            let (ws, runner, lock) = shared_ui_scheduler_runner();
            let _guard = lock.lock();
            let now = zigma_core::db::now_ms();
            let db_path = ws.join(".zigma/zircon.db");
            match runner.run_task_now(&task_id, now) {
                Ok(summary) => {
                    let tasks = zigma_core::db::ZirconDb::open(&db_path)
                        .and_then(|db| db.list_scheduled_tasks())
                        .unwrap_or_default();
                    let flight_record = read_latest_flight_record(&ws, Some(&task_id))
                        .or_else(|| read_latest_flight_record(&ws, None));
                    let _ = tx.send(UiEvent::DbScheduledTaskRunFinished {
                        summary: Box::new(summary),
                        tasks,
                        flight_record,
                    });
                    let stats = runner.learning_engine().stats();
                    let _ = tx.send(UiEvent::AgentLearningUpdated { stats, note: None });
                }
                Err(e) => {
                    let tasks = zigma_core::db::ZirconDb::open(&db_path)
                        .and_then(|db| db.list_scheduled_tasks())
                        .unwrap_or_default();
                    let flight_record = read_latest_flight_record(&ws, None);
                    let _ = tx.send(UiEvent::DbScheduledTasksLoaded {
                        tasks,
                        flight_record,
                        note: Some(format!("Run Now failed for '{task_id}': {e}")),
                    });
                }
            }
        });
}

pub(super) fn handle_update_scheduled_task_window(
    task_id: String,
    start_hour: u8,
    end_hour: u8,
    poll_minutes: u16,
    tx: mpsc::Sender<UiEvent>,
) {
    let _ = thread::Builder::new()
        .name("zigma-sched-window".into())
        .spawn(move || {
            let ws = scheduler_workspace_root();
            let db_path = ws.join(".zigma/zircon.db");
            let now = zigma_core::db::now_ms();
            let sh = start_hour.min(23);
            let eh = end_hour.min(23);
            let pm = poll_minutes.clamp(1, 240);
            let expr = format!("window:{sh:02}:00-{eh:02}:00@{pm}m");

            let note = match zigma_core::scheduler::ScheduleSpec::parse(&expr) {
                Ok(spec) => {
                    let next_run = spec.next_run_after(now).unwrap_or(now + 900_000);
                    match zigma_core::db::ZirconDb::open(&db_path) {
                        Ok(db) => match db.get_scheduled_task(&task_id) {
                            Ok(Some(mut row)) => {
                                row.cron_or_interval = expr.clone();
                                row.next_run_at = next_run;
                                row.last_status =
                                    Some(format!("window updated ({sh:02}:00-{eh:02}:00 UTC)"));
                                match db.upsert_scheduled_task(&row) {
                                    Ok(()) => Some(format!(
                                        "Updated '{}' maintenance window -> {expr}.",
                                        row.name
                                    )),
                                    Err(e) => Some(format!("Failed saving window: {e}")),
                                }
                            }
                            Ok(None) => {
                                let runner = open_ui_scheduler_runner(&ws);
                                match runner.register_task(
                                    task_id,
                                    "Nightly Pausable Training Window",
                                    zigma_core::scheduler::ScheduledPresetKind::NightShiftTrainingWindow,
                                    expr.clone(),
                                    r#"{"checkpoint_dir":"checkpoints"}"#,
                                    100_000,
                                    now,
                                ) {
                                    Ok(_) => Some(format!(
                                        "Created Night-Shift Training Window ({expr})."
                                    )),
                                    Err(e) => Some(format!("Failed creating window task: {e}")),
                                }
                            }
                            Err(e) => Some(format!("DB error: {e}")),
                        },
                        Err(e) => Some(format!("Failed opening ZirconDb: {e}")),
                    }
                }
                Err(e) => Some(format!("Invalid window ({sh:02}:00-{eh:02}:00): {e}")),
            };

            let tasks = zigma_core::db::ZirconDb::open(&db_path)
                .and_then(|db| db.list_scheduled_tasks())
                .unwrap_or_default();
            let flight_record = read_latest_flight_record(&ws, None);
            let _ = tx.send(UiEvent::DbScheduledTasksLoaded {
                tasks,
                flight_record,
                note,
            });
        });
}

pub(super) fn handle_inspect_latest_flight_record(
    task_id: Option<String>,
    tx: mpsc::Sender<UiEvent>,
) {
    let _ = thread::Builder::new()
        .name("zigma-sched-flight".into())
        .spawn(move || {
            let ws = scheduler_workspace_root();
            let flight_record = read_latest_flight_record(&ws, task_id.as_deref());
            let note = match (&flight_record, &task_id) {
                (Some(rec), _) => Some(format!(
                    "FlightRecorder frame #{} ({}) chain_verified={}",
                    rec.sequence_number, rec.task_id, rec.chain_verified
                )),
                (None, Some(tid)) => Some(format!(
                    "No FlightRecorder frames recorded yet for task '{tid}'."
                )),
                (None, None) => Some(
                    "No scheduler FlightRecorder frames recorded yet. Click Run Now on any task."
                        .into(),
                ),
            };
            let _ = tx.send(UiEvent::DbFlightRecordInspected {
                flight_record,
                note,
            });
        });
}

/// Total number of Zigma MCP tools registered by `build_zigma_mcp_registry`.
pub const ZIGMA_MCP_TOOL_COUNT: usize = 33;

async fn build_zigma_mcp_registry(tx: mpsc::Sender<UiEvent>) -> InMemoryMcpRegistry {
    let reg = InMemoryMcpRegistry::new();

    reg.register_tool(
        McpToolDefinition {
            name: "list_models".into(),
            description: Some("List available local .gguf, .safetensors, and .zigma models in models/ and checkpoints/".into()),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
            annotations: None,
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
            annotations: None,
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
            annotations: None,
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
            annotations: None,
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
                "Query Zigma telemetry DB for recent training runs and Image Studio generations"
                    .into(),
            ),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
            annotations: None,
        },
        |_| async move {
            let db = ZirconDb::open_default()
                .map_err(|e| McpError::new(McpErrorCode::InternalError, e.to_string()))?;
            let mut out = String::from("Recent Training Runs:\n");
            if let Ok(runs) = db.list_recent_runs(5) {
                if runs.is_empty() {
                    out.push_str("  (none)\n");
                } else {
                    for (run, step_count) in runs {
                        out.push_str(&format!(
                            "  - {} [{}] preset={} backend={} steps={}/{} ckpt={}\n",
                            run.run_id,
                            run.status,
                            run.preset,
                            run.backend,
                            step_count,
                            run.max_steps,
                            run.checkpoint_dir
                        ));
                    }
                }
            }
            out.push_str("Recent Image Generations:\n");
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
            annotations: None,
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
            annotations: None,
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
            annotations: None,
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
            name: "get_training_config".into(),
            description: Some(
                "Read the current Training Studio configuration (mode, model, data, checkpoint, lr, steps, distributed/VLM fields).".into(),
            ),
            input_schema: serde_json::json!({"type":"object","properties":{}}),
            annotations: None,
        },
        |_| async move {
            let (cfg, running, attached) = read_training_snapshot();
            let text = serde_json::to_string_pretty(&serde_json::json!({
                "training_running": running,
                "attached_run": attached,
                "config": cfg
            })).unwrap_or_else(|_| "{}".into());
            Ok(McpToolResult::success(vec![McpContent::text(text)]))
        },
    )
    .await;

    let tx_train2 = tx.clone();
    reg.register_tool(
        McpToolDefinition {
            name: "set_training_config".into(),
            description: Some(
                "Set one or more Training Studio fields before starting. Keys: data,val_data,vision_data,val_vision_data,checkpoint_dir,resume,warm_start,execution_plan,worker,tokenizer_path,vision_checkpoint,clip_vision_model,model_size,backend,training_mode,tokenizer,split_mode,gradient_checkpointing,boundary_dtype,amp,worker_backend,learning_rate,grad_clip,steps,interval,keep,seq_len,batch_size,micro_batches,eval_interval,eval_steps,d_model,layers,heads,d_ff,vocab_size,seed,vision_lr,llm_lr,vision_image_size,vision_patch_size,vision_dim,vision_layers,vision_heads,stage_split_layer,tensor_split,distributed,freeze_llm.".into(),
            ),
            input_schema: serde_json::json!({
                "type":"object",
                "properties":{"fields":{"type":"object","description":"Map of field name to string/bool/number value"}},
                "required":["fields"]
            }),
            annotations: None,
        },
        move |args| {
            let tx_inner = tx_train2.clone();
            async move {
                let Some(fields) = args.get("fields").and_then(|v| v.as_object()) else {
                    return Ok(McpToolResult::error("Missing 'fields' object"));
                };
                let mut applied = Vec::new();
                for (k, v) in fields {
                    let val = match v {
                        serde_json::Value::String(s) => s.clone(),
                        serde_json::Value::Bool(b) => if *b { "true".into() } else { "false".into() },
                        serde_json::Value::Number(n) => n.to_string(),
                        _ => continue,
                    };
                    let _ = tx_inner.send(UiEvent::AgentSetTrainingField { field: k.clone(), value: val });
                    applied.push(k.clone());
                }
                Ok(McpToolResult::success(vec![McpContent::text(format!(
                    "Applied training config fields: {}. (UI state updated; call start_training when ready.)",
                    if applied.is_empty() { "(none)".into() } else { applied.join(", ") }
                ))]))
            }
        },
    )
    .await;

    let tx_train3 = tx.clone();
    reg.register_tool(
        McpToolDefinition {
            name: "start_training".into(),
            description: Some(
                "Start a training run using the current Training Studio config. action: 'start' (fresh), 'resume' (exact resume from training.resume), or 'warm_start' (from training.warm_start). Only call after the user has clearly asked to start/resume training; set confirm=true.".into(),
            ),
            input_schema: serde_json::json!({
                "type":"object",
                "properties":{
                    "action":{"type":"string","enum":["start","resume","warm_start"]},
                    "confirm":{"type":"boolean","description":"Must be true to actually start. If false/omitted, returns a dry-run."}
                },
                "required":["action"]
            }),
            annotations: None,
        },
        move |args| {
            let tx_inner = tx_train3.clone();
            async move {
                let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("start").to_string();
                let confirm = args.get("confirm").and_then(|v| v.as_bool()).unwrap_or(false);
                if !matches!(action.as_str(), "start" | "resume" | "warm_start") {
                    return Ok(McpToolResult::error("action must be start|resume|warm_start"));
                }
                if !confirm {
                    return Ok(McpToolResult::success(vec![McpContent::text(format!(
                        "DRY RUN: would start training (action='{action}'). Ask the user to confirm, then call start_training again with confirm=true."
                    ))]));
                }
                let _ = tx_inner.send(UiEvent::AgentControlTraining { action: action.clone() });
                Ok(McpToolResult::success(vec![McpContent::text(format!(
                    "Requested training action '{action}'. Check Agent status / Training view for result."
                ))]))
            }
        },
    )
    .await;

    let tx_train4 = tx.clone();
    reg.register_tool(
        McpToolDefinition {
            name: "pause_training".into(),
            description: Some("Pause the active/attached training run and save checkpoint. Only call when the user asked to pause; set confirm=true.".into()),
            input_schema: serde_json::json!({
                "type":"object",
                "properties":{"confirm":{"type":"boolean","description":"Must be true to actually pause."}}
            }),
            annotations: None,
        },
        move |args| {
            let tx_inner = tx_train4.clone();
            async move {
                let confirm = args.get("confirm").and_then(|v| v.as_bool()).unwrap_or(false);
                if !confirm {
                    return Ok(McpToolResult::success(vec![McpContent::text(
                        "DRY RUN: would pause training. Ask the user to confirm, then call pause_training with confirm=true.".to_string(),
                    )]));
                }
                let _ = tx_inner.send(UiEvent::AgentControlTraining { action: "pause".into() });
                Ok(McpToolResult::success(vec![McpContent::text(
                    "Requested pause_training. Check Agent status / Training view.".to_string(),
                )]))
            }
        },
    )
    .await;

    let tx_nav = tx.clone();
    reg.register_tool(
        McpToolDefinition {
            name: "navigate_ui".into(),
            description: Some("Switch the Zigma Studio view. view: agent|voice|training|nodes|tunnel|checkpoints|model_export|datasets|tokenizers|inference|image_studio|planner|security".into()),
            input_schema: serde_json::json!({"type":"object","properties":{"view":{"type":"string"}},"required":["view"]}),
            annotations: None,
        },
        move |args| {
            let tx_inner = tx_nav.clone();
            async move {
                let view = args.get("view").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if !matches!(
                    view.as_str(),
                    "agent"
                        | "voice"
                        | "training"
                        | "nodes"
                        | "tunnel"
                        | "checkpoints"
                        | "model_export"
                        | "datasets"
                        | "tokenizers"
                        | "inference"
                        | "image_studio"
                        | "planner"
                        | "security"
                ) {
                    return Ok(McpToolResult::error(format!(
                        "Unknown view '{view}'. Valid views: agent, voice, training, nodes, tunnel, checkpoints, model_export, datasets, tokenizers, inference, image_studio, planner, security"
                    )));
                }
                let _ = tx_inner.send(UiEvent::AgentNavigate { view: view.clone() });
                Ok(McpToolResult::success(vec![McpContent::text(format!("Navigated to {view}."))]))
            }
        },
    )
    .await;

    let tx_act = tx.clone();
    reg.register_tool(
        McpToolDefinition {
            name: "invoke_ui_action".into(),
            description: Some("Invoke a Zigma Studio action. Actions: probe_hardware, scan_checkpoints{dir?}, scan_datasets{dir?}, load_image_history, load_security_audits, scan_secrets{path?}, verify_security_audit_ledger, run_kernel_probe, run_cubecl_probe, run_deterministic_suite, clear_diffusion_cache, probe_voice_env, run_watchdog, export_agent_sft, kill_all_cli_runs, flush_stale_runs, scan_external_runs, detach_external_run, stop_worker_host, start_worker_host{listen?}, probe_node{endpoint}, load_latest_db_run{preset?}, inspect_checkpoint_for_export{path}, planner_load{path}, tokenize_dataset{input,output,tokenizer_path?,vocab_size?,worker_endpoint?}, validate_dataset{path,vocab_size?}, save_persisted_state. Privileged actions (kill_all_cli_runs, start_worker_host, stop_worker_host, detach_external_run, tokenize_dataset) require confirm=true.".into()),
            input_schema: serde_json::json!({
                "type":"object",
                "properties":{
                    "action":{"type":"string"},
                    "params":{"type":"object"},
                    "confirm":{"type":"boolean","description":"Required (true) for privileged/destructive actions"}
                },
                "required":["action"]
            }),
            annotations: None,
        },
        move |args| {
            let tx_inner = tx_act.clone();
            async move {
                let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let params = args.get("params").cloned().unwrap_or_else(|| serde_json::json!({}));
                let known_action = matches!(
                    action.as_str(),
                    "probe_hardware"
                        | "scan_checkpoints"
                        | "scan_datasets"
                        | "load_image_history"
                        | "load_security_audits"
                        | "scan_secrets"
                        | "verify_security_audit_ledger"
                        | "run_kernel_probe"
                        | "run_cubecl_probe"
                        | "run_deterministic_suite"
                        | "clear_diffusion_cache"
                        | "probe_voice_env"
                        | "run_watchdog"
                        | "export_agent_sft"
                        | "kill_all_cli_runs"
                        | "flush_stale_runs"
                        | "scan_external_runs"
                        | "detach_external_run"
                        | "stop_worker_host"
                        | "start_worker_host"
                        | "probe_node"
                        | "load_latest_db_run"
                        | "inspect_checkpoint_for_export"
                        | "planner_load"
                        | "tokenize_dataset"
                        | "validate_dataset"
                        | "save_persisted_state"
                );
                if !known_action {
                    return Ok(McpToolResult::error(format!("Unknown action '{action}'.")));
                }
                let requires_confirm = matches!(
                    action.as_str(),
                    "kill_all_cli_runs"
                        | "start_worker_host"
                        | "stop_worker_host"
                        | "detach_external_run"
                        | "tokenize_dataset"
                );
                let confirmed = args
                    .get("confirm")
                    .and_then(|v| v.as_bool())
                    .or_else(|| params.get("confirm").and_then(|v| v.as_bool()))
                    .unwrap_or(false);
                if requires_confirm && !confirmed {
                    return Ok(McpToolResult::success(vec![McpContent::text(format!(
                        "DRY RUN: action '{action}' is privileged/destructive. Ask the user to confirm, then call invoke_ui_action with confirm=true."
                    ))]));
                }
                let _ = tx_inner.send(UiEvent::AgentInvokeAction { action: action.clone(), params });
                Ok(McpToolResult::success(vec![McpContent::text(format!("Invoked action '{action}'. Check Agent status/logs for result."))]))
            }
        },
    )
    .await;

    let tx_set = tx.clone();
    reg.register_tool(
        McpToolDefinition {
            name: "set_ui_field".into(),
            description: Some("Set a Zigma Studio UI field. section: training|inference|image_studio|model_export|planner|agent|settings. field/value follow the section's state (e.g. training.data, inference.prompt, image_studio.model_path, settings.worker_endpoint). Disabling security gates requires confirm=true.".into()),
            input_schema: serde_json::json!({
                "type":"object",
                "properties":{
                    "section":{"type":"string"},
                    "field":{"type":"string"},
                    "value":{},
                    "confirm":{"type":"boolean"}
                },
                "required":["section","field","value"]
            }),
            annotations: None,
        },
        move |args| {
            let tx_inner = tx_set.clone();
            async move {
                let section = args.get("section").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let field = args.get("field").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let value = args.get("value").cloned().unwrap_or(serde_json::Value::Null);
                if !matches!(
                    section.as_str(),
                    "training"
                        | "inference"
                        | "image_studio"
                        | "model_export"
                        | "planner"
                        | "agent"
                        | "settings"
                ) {
                    return Ok(McpToolResult::error(format!(
                        "Unknown section '{section}'. Valid sections: training, inference, image_studio, model_export, planner, agent, settings"
                    )));
                }
                if section == "agent" && field == "api_key" {
                    return Ok(McpToolResult::error(
                        "Refusing to set agent.api_key via MCP tool; configure API keys in the UI or environment.",
                    ));
                }
                if section == "settings"
                    && matches!(
                        field.as_str(),
                        "preflight_security_gate" | "circuit_breaker_enabled"
                    )
                    && value.as_bool() == Some(false)
                {
                    let confirmed = args.get("confirm").and_then(|v| v.as_bool()).unwrap_or(false);
                    if !confirmed {
                        return Ok(McpToolResult::success(vec![McpContent::text(format!(
                            "DRY RUN: disabling settings.{field} requires confirm=true after user confirmation."
                        ))]));
                    }
                }
                let _ = tx_inner.send(UiEvent::AgentSetUiField { section: section.clone(), field: field.clone(), value });
                Ok(McpToolResult::success(vec![McpContent::text(format!("Requested set {section}.{field}."))]))
            }
        },
    )
    .await;

    let tx_state = tx.clone();
    reg.register_tool(
        McpToolDefinition {
            name: "get_ui_state".into(),
            description: Some("Read current Zigma Studio UI state snapshot (training/inference/image_studio/model_export/planner/agent/settings + runtime flags). Use to understand what the program is configured to do.".into()),
            input_schema: serde_json::json!({"type":"object","properties":{"section":{"type":"string","description":"optional: training|inference|image_studio|model_export|planner|agent|settings|all"}}}),
            annotations: None,
        },
        move |args| {
            let _ = tx_state.clone();
            async move {
                let section = args.get("section").and_then(|v| v.as_str()).unwrap_or("all");
                let (cfg, running, attached) = read_training_snapshot();
                let mut root = serde_json::json!({
                    "training_config": cfg,
                    "training_running_lock_or_db": running,
                    "attached_run_hint": attached,
                });
                // also include full persisted ui state if present
                if let Ok(raw) = std::fs::read_to_string(".zigma/zigma_ui_state.json") {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                        root["persisted_ui_state"] = v;
                    }
                }
                let out = if section == "all" {
                    root
                } else if let Some(found) = root
                    .get(section)
                    .or_else(|| root.get("persisted_ui_state").and_then(|p| p.get(section)))
                {
                    found.clone()
                } else if let Some(persisted) = root.get("persisted_ui_state").and_then(|v| v.as_object()) {
                    // PersistedWorkspaceState stores flat top-level fields; project the requested
                    // logical section cleanly instead of returning a missing-section error.
                    let pick = |prefixes: &[&str], exact: &[&str]| -> serde_json::Value {
                        let mut m = serde_json::Map::new();
                        for (k, v) in persisted {
                            if exact.contains(&k.as_str())
                                || prefixes.iter().any(|p| k.starts_with(p))
                            {
                                m.insert(k.clone(), v.clone());
                            }
                        }
                        serde_json::Value::Object(m)
                    };
                    match section {
                        "training" => {
                            let mut obj = pick(
                                &["training_", "stage_", "lora_", "vlm_", "audio_", "byte_patch_"],
                                &[
                                    "worker_endpoint",
                                    "checkpoints_dir",
                                    "datasets_dir",
                                    "model_size",
                                    "backend",
                                    "split_mode",
                                    "ema_alpha",
                                    "plot_log_y",
                                ],
                            );
                            if let Some(m) = obj.as_object_mut() {
                                m.insert("runtime_training_config".into(), root["training_config"].clone());
                            }
                            obj
                        }
                        "inference" => pick(&["inference_"], &[]),
                        "image_studio" => pick(&["image_", "studio_", "ltx_", "scratch_"], &[]),
                        "model_export" => pick(&["model_export_", "export_"], &[]),
                        "planner" => pick(&["planner_"], &["cluster_nodes"]),
                        "agent" => pick(&["agent_"], &[]),
                        "settings" => pick(
                            &[],
                            &[
                                "worker_endpoint",
                                "checkpoints_dir",
                                "datasets_dir",
                                "circuit_breaker_enabled",
                                "preflight_security_gate",
                                "cluster_nodes",
                            ],
                        ),
                        _ => {
                            return Ok(McpToolResult::error(format!(
                                "Section '{section}' not found in UI state snapshot."
                            )));
                        }
                    }
                } else {
                    return Ok(McpToolResult::error(format!(
                        "Section '{section}' not found in UI state snapshot."
                    )));
                };
                let text = serde_json::to_string_pretty(&out).unwrap_or_else(|_| "{}".into());
                // keep bounded
                let trimmed: String = text.chars().take(12000).collect();
                Ok(McpToolResult::success(vec![McpContent::text(trimmed)]))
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
            annotations: None,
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
            name: "list_skills".into(),
            description: Some(
                "List all discovered SKILL.md procedural skills (progressive disclosure catalog)"
                    .into(),
            ),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
            annotations: None,
        },
        |_| async move {
            let ws = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let skills = crate::agent_skills::discover_skills(&ws);
            if skills.is_empty() {
                return Ok(McpToolResult::success(vec![McpContent::text(
                    "No SKILL.md skills found in .zigma/skills/ or ~/.zigma/skills/.",
                )]));
            }
            let mut out = String::new();
            for s in skills {
                let sc = if s.scripts.is_empty() {
                    String::new()
                } else {
                    format!(" [scripts: {}]", s.scripts.join(", "))
                };
                out.push_str(&format!(
                    "- {} ({}): {}{}\n",
                    s.name, s.source, s.description, sc
                ));
            }
            Ok(McpToolResult::success(vec![McpContent::text(out)]))
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "load_skill".into(),
            description: Some(
                "Load the full SKILL.md procedure and bundled scripts for a specific skill by name (progressive disclosure)"
                    .into(),
            ),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "Skill name from <available_skills>" }
                },
                "required": ["name"]
            }),
            annotations: None,
        },
        |args| async move {
            let req_name = args
                .get("name")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .unwrap_or("");
            if req_name.is_empty() {
                return Ok(McpToolResult::error("Missing required argument `name`"));
            }
            let ws = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let skills = crate::agent_skills::discover_skills(&ws);
            let Some(skill) = skills
                .iter()
                .find(|s| s.name.eq_ignore_ascii_case(req_name))
            else {
                let avail: Vec<&str> = skills.iter().map(|s| s.name.as_str()).collect();
                return Ok(McpToolResult::error(format!(
                    "Skill '{req_name}' not found. Available: {}",
                    avail.join(", ")
                )));
            };
            match crate::agent_skills::load_skill_full(skill) {
                Ok(body) => Ok(McpToolResult::success(vec![McpContent::text(body)])),
                Err(e) => Ok(McpToolResult::error(e)),
            }
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "run_skill_script".into(),
            description: Some(
                "Execute a bundled script inside a skill's scripts/ directory with optional args"
                    .into(),
            ),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "skill": { "type": "string" },
                    "script": { "type": "string" },
                    "args": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["skill", "script"]
            }),
            annotations: None,
        },
        |args| async move {
            let skill_name = args
                .get("skill")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .unwrap_or("");
            let script_name = args
                .get("script")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .unwrap_or("");
            if skill_name.is_empty()
                || script_name.is_empty()
                || script_name.contains('/')
                || script_name.contains('\\')
                || script_name.contains("..")
            {
                return Ok(McpToolResult::error(
                    "Invalid skill or script filename (must be a plain filename inside scripts/)",
                ));
            }
            let ws = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let skills = crate::agent_skills::discover_skills(&ws);
            let Some(skill) = skills
                .iter()
                .find(|s| s.name.eq_ignore_ascii_case(skill_name))
            else {
                return Ok(McpToolResult::error(format!(
                    "Skill '{skill_name}' not found"
                )));
            };
            let script_path = skill.skill_dir.join("scripts").join(script_name);
            if !script_path.is_file() {
                return Ok(McpToolResult::error(format!(
                    "Script '{}' not found in {}",
                    script_name,
                    skill.skill_dir.join("scripts").display()
                )));
            }
            let confirmed = args
                .get("confirm")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let extra_args: Vec<String> = args
                .get("args")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            if !confirmed {
                return Ok(McpToolResult::success(vec![McpContent::text(format!(
                    "DRY RUN: executing skill script '{}' (args: {:?}) requires confirm=true after explicit user confirmation.",
                    script_path.display(),
                    extra_args
                ))]));
            }
            let mut cmd = if script_name.ends_with(".py") {
                let mut c = tokio::process::Command::new("python3");
                c.arg(&script_path);
                c
            } else {
                let mut c = tokio::process::Command::new("/bin/bash");
                c.arg(&script_path);
                c
            };
            cmd.args(&extra_args);
            match tokio::time::timeout(std::time::Duration::from_secs(30), cmd.output()).await {
                Ok(Ok(out)) => {
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    let text = format!(
                        "exit={}\nstdout:\n{}\nstderr:\n{}",
                        out.status,
                        stdout.chars().take(4000).collect::<String>(),
                        stderr.chars().take(2000).collect::<String>()
                    );
                    Ok(McpToolResult::success(vec![McpContent::text(text)]))
                }
                Ok(Err(e)) => Ok(McpToolResult::error(format!("Failed running script: {e}"))),
                Err(_) => Ok(McpToolResult::error("Skill script timed out after 30s")),
            }
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "training_status".into(),
            description: Some(
                "Inspect active Zigma training runs, latest step, loss, val_loss, and tok/s from .zigma/runs/*.metrics.jsonl"
                    .into(),
            ),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
            annotations: None,
        },
        |_| async move {
            let runs_dir = PathBuf::from(".zigma/runs");
            let mut newest: Option<(std::time::SystemTime, PathBuf)> = None;
            if let Ok(entries) = std::fs::read_dir(&runs_dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.extension().is_some_and(|e| e == "jsonl") {
                        if let Ok(m) = entry.metadata().and_then(|md| md.modified()) {
                            if newest.as_ref().is_none_or(|(t, _)| m > *t) {
                                newest = Some((m, p));
                            }
                        }
                    }
                }
            }
            let Some((_, path)) = newest else {
                return Ok(McpToolResult::success(vec![McpContent::text(
                    "No .zigma/runs/*.metrics.jsonl telemetry files found.",
                )]));
            };
            let content = std::fs::read_to_string(&path).unwrap_or_default();
            let tail: Vec<&str> = content
                .lines()
                .rev()
                .filter(|l| !l.trim().is_empty())
                .take(5)
                .collect();
            let mut out = format!("Latest telemetry file: {}\n", path.display());
            for line in tail.into_iter().rev() {
                out.push_str(line);
                out.push('\n');
            }
            Ok(McpToolResult::success(vec![McpContent::text(out)]))
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "probe_cluster_nodes".into(),
            description: Some(
                "Probe all configured Zigma cluster nodes (Arch CUDA, Pixel 10 Pro, Pixel 8a) and report live status, backend, step, and RTT"
                    .into(),
            ),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
            annotations: None,
        },
        |_| async move {
            let mut endpoints: Vec<(String, String)> = Vec::new();
            if let Ok(raw) = std::fs::read_to_string(".zigma/zigma_ui_state.json") {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                    if let Some(arr) = v.get("cluster_nodes").and_then(|c| c.as_array()) {
                        for item in arr {
                            let label = item
                                .get("label")
                                .and_then(|s| s.as_str())
                                .unwrap_or("Node")
                                .to_string();
                            let ep = item
                                .get("endpoint")
                                .and_then(|s| s.as_str())
                                .unwrap_or("")
                                .trim()
                                .to_string();
                            if !ep.is_empty() {
                                endpoints.push((label, ep));
                            }
                        }
                    }
                }
            }
            if endpoints.is_empty() {
                endpoints.push(("Arch Linux GTX 1070".into(), "http://10.77.0.2:50051".into()));
            }
            let auth_token = crate::rpc_token::get();
            let mut report = String::new();
            for (label, ep) in endpoints {
                let start = std::time::Instant::now();
                let res = tokio::time::timeout(std::time::Duration::from_secs(2), async {
                    let mut client =
                        zigma_core::training::distributed::DistributedCoordinatorClient::connect_with_token(
                            ep.clone(),
                            auth_token.clone(),
                        )
                        .await
                        .map_err(|e| e.to_string())?;
                    client.probe_worker().await.map_err(|e| e.to_string())
                })
                .await;
                let rtt_ms = start.elapsed().as_secs_f64() * 1000.0;
                match res {
                    Ok(Ok(p)) => {
                        report.push_str(&format!(
                            "- ONLINE  | {label} ({ep}) | node_id={} | backend={} | active={} | step={} | {:.1} ms\n",
                            p.node_id, p.backend, p.session_active, p.step, rtt_ms
                        ));
                    }
                    Ok(Err(e)) => {
                        report.push_str(&format!("- OFFLINE | {label} ({ep}) | {e}\n"));
                    }
                    Err(_) => {
                        report.push_str(&format!("- TIMEOUT | {label} ({ep}) | >2000ms\n"));
                    }
                }
            }
            Ok(McpToolResult::success(vec![McpContent::text(report)]))
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "list_checkpoints".into(),
            description: Some(
                "List saved Zigma training checkpoint directories and their latest step folders"
                    .into(),
            ),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
            annotations: None,
        },
        |_| async move {
            let root = PathBuf::from("checkpoints");
            let mut lines = Vec::new();
            if let Ok(entries) = std::fs::read_dir(&root) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_dir() {
                        let name = p
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("?")
                            .to_string();
                        let mut steps: Vec<String> = std::fs::read_dir(&p)
                            .ok()
                            .into_iter()
                            .flatten()
                            .flatten()
                            .filter_map(|e| e.file_name().into_string().ok())
                            .filter(|n| n.starts_with("step_"))
                            .collect();
                        steps.sort();
                        let latest = steps
                            .last()
                            .cloned()
                            .unwrap_or_else(|| "(no step_* dirs)".into());
                        lines.push(format!(
                            "- checkpoints/{name} -> latest: {latest} ({} saved)",
                            steps.len()
                        ));
                    }
                }
            }
            lines.sort();
            let text = if lines.is_empty() {
                "No checkpoint directories found under checkpoints/.".into()
            } else {
                lines.join("\n")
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
            annotations: None,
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
                "Assemble Context Packet from Zigma telemetry DB and run early-warning anomaly watchdog"
                    .into(),
            ),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
            annotations: None,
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
            annotations: None,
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
                    skills_used: Vec::new(),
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
            annotations: None,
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
            annotations: None,
        },
        |_| async move {
            let stats = zigma_core::agent::ContinuousLearningEngine::open_default().stats();
            let text =
                serde_json::to_string_pretty(&stats).unwrap_or_else(|_| format!("{stats:?}"));
            Ok(McpToolResult::success(vec![McpContent::text(text)]))
        },
    )
    .await;

    let tx_sched_add = tx.clone();
    reg.register_tool(
        McpToolDefinition {
            name: "schedule_task".into(),
            description: Some("Schedule a one-shot timer (delay_seconds), recurring interval (every_seconds), 5-field UTC cron job (cron), or SQLite maintenance preset (preset + cadence, e.g. cluster_probe_and_plan, governance_drift_audit, night_shift_training_window, dataset_hygiene_and_pii_scrub, golden_trajectory_eval).".into()),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "Short task name" },
                    "preset": { "type": "string", "description": "Optional SQLite SchedulerRunner preset (cluster_probe_and_plan, governance_drift_audit, night_shift_training_window, dataset_hygiene_and_pii_scrub, golden_trajectory_eval, custom_prompt)" },
                    "cadence": { "type": "string", "description": "Schedule expression for SQLite preset (e.g. 'every:15m', '0 * * * *', 'window:22:00-06:00@15m')" },
                    "task_id": { "type": "string", "description": "Optional stable task_id for SQLite preset upsert" },
                    "payload": { "type": "object", "description": "Optional JSON payload for SQLite preset" },
                    "budget_limit": { "type": "integer", "description": "Optional token budget cap for SQLite preset (default 50000)" },
                    "delay_seconds": { "type": "integer", "description": "One-shot delay in seconds from now" },
                    "every_seconds": { "type": "integer", "description": "Recurring interval in seconds" },
                    "cron": { "type": "string", "description": "5-field UTC cron expression (e.g. '*/5 * * * *')" },
                    "prompt": { "type": "string", "description": "Prompt to send to Zigma Agent when triggered" },
                    "ui_action": { "type": "string", "description": "Optional Zigma Studio UI action instead of prompt (e.g. probe_hardware, run_watchdog, scan_checkpoints)" },
                    "ui_params": { "type": "object", "description": "Optional params for ui_action" },
                    "max_runs": { "type": "integer", "description": "Optional max executions for recurring schedules" }
                },
                "required": ["name"]
            }),
            annotations: None,
        },
        move |args| {
            let tx_inner = tx_sched_add.clone();
            async move {
                use crate::agent_scheduler::{AgentScheduleStore, ScheduleKind, ScheduledAction};

                let name = args
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .unwrap_or("")
                    .to_string();
                let now = crate::agent_state::now_ms();

                // If `preset` is provided, register directly into SQLite `SchedulerRunner`.
                if let Some(preset_raw) = args
                    .get("preset")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let preset = match zigma_core::scheduler::ScheduledPresetKind::parse(preset_raw)
                    {
                        Ok(p) => p,
                        Err(e) => return Ok(McpToolResult::error(e.to_string())),
                    };
                    let cadence = args
                        .get("cadence")
                        .and_then(|v| v.as_str())
                        .or_else(|| args.get("cron").and_then(|v| v.as_str()))
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned)
                        .or_else(|| {
                            args.get("every_seconds")
                                .and_then(|v| v.as_u64())
                                .map(|s| format!("every:{s}s"))
                        })
                        .unwrap_or_else(|| "every:15m".to_string());
                    let task_id = args
                        .get("task_id")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned)
                        .unwrap_or_else(|| format!("sched_{}_{}", preset.as_str(), now % 100_000));
                    let payload_str = if let Some(p) = args.get("payload") {
                        p.to_string()
                    } else if let Some(prompt) = args.get("prompt").and_then(|v| v.as_str()) {
                        serde_json::json!({ "prompt": prompt }).to_string()
                    } else {
                        "{}".to_string()
                    };
                    let budget = args
                        .get("budget_limit")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(50_000);
                    let (ws, runner, _lock) = shared_ui_scheduler_runner();
                    return match runner.register_task(
                        task_id,
                        if name.is_empty() {
                            preset.as_str().replace('_', " ")
                        } else {
                            name
                        },
                        preset,
                        cadence,
                        payload_str,
                        budget,
                        now,
                    ) {
                        Ok(row) => {
                            let db_path = ws.join(".zigma/zircon.db");
                            let tasks = zigma_core::db::ZirconDb::open(&db_path)
                                .and_then(|db| db.list_scheduled_tasks())
                                .unwrap_or_default();
                            let flight_record = read_latest_flight_record(&ws, None);
                            let _ = tx_inner.send(UiEvent::DbScheduledTasksLoaded {
                                tasks,
                                flight_record,
                                note: Some(format!("Scheduled '{}' ({}).", row.name, row.task_id)),
                            });
                            Ok(McpToolResult::success(vec![McpContent::text(format!(
                                "Registered SQLite scheduled task '{}' (id={}, preset={}, cadence={}, next_run={}).",
                                row.name,
                                row.task_id,
                                row.preset_kind,
                                row.cron_or_interval,
                                zigma_core::scheduler::format_utc_timestamp_ms(row.next_run_at)
                            ))]))
                        }
                        Err(e) => Ok(McpToolResult::error(e.to_string())),
                    };
                }

                let kind = if let Some(delay) = args.get("delay_seconds").and_then(|v| v.as_u64()) {
                    if delay == 0 {
                        return Ok(McpToolResult::error("delay_seconds must be >= 1."));
                    }
                    let delta_ms = i64::try_from(delay).unwrap_or(86_400).saturating_mul(1_000);
                    ScheduleKind::OneShot {
                        fire_at_ms: now.saturating_add(delta_ms),
                    }
                } else if let Some(every) = args.get("every_seconds").and_then(|v| v.as_u64()) {
                    ScheduleKind::Interval { every_seconds: every }
                } else if let Some(expr) = args.get("cron").and_then(|v| v.as_str()) {
                    ScheduleKind::Cron {
                        expr: expr.trim().to_string(),
                    }
                } else {
                    return Ok(McpToolResult::error(
                        "Specify exactly one of delay_seconds, every_seconds, or cron.",
                    ));
                };

                let action = if let Some(act) = args
                    .get("ui_action")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let params = args
                        .get("ui_params")
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({}));
                    ScheduledAction::UiAction {
                        action: act.to_string(),
                        params,
                    }
                } else if let Some(prompt) = args
                    .get("prompt")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    ScheduledAction::AgentPrompt {
                        prompt: prompt.to_string(),
                    }
                } else {
                    return Ok(McpToolResult::error(
                        "Specify either `prompt` or `ui_action`.",
                    ));
                };

                let max_runs = args
                    .get("max_runs")
                    .and_then(|v| v.as_u64())
                    .and_then(|v| u32::try_from(v).ok());

                let mut store = AgentScheduleStore::load_default();
                match store.add_task(name, kind, action, max_runs, now) {
                    Ok(task) => {
                        if let Err(e) = store.save_to_path(&AgentScheduleStore::default_path()) {
                            return Ok(McpToolResult::error(e));
                        }
                        let _ = tx_inner.send(UiEvent::AgentSchedulesUpdated);
                        let in_sec = (task.next_fire_ms - now).max(0) / 1_000;
                        Ok(McpToolResult::success(vec![McpContent::text(format!(
                            "Scheduled '{}' (id={}, {}, next fire in {}s, {}).",
                            task.name,
                            task.id,
                            task.kind_summary(),
                            in_sec,
                            task.action_summary()
                        ))]))
                    }
                    Err(e) => Ok(McpToolResult::error(e)),
                }
            }
        },
    )
    .await;

    reg.register_tool(
        McpToolDefinition {
            name: "list_scheduled_tasks".into(),
            description: Some("List all persisted SQLite maintenance schedules AND agent prompt schedules, including status, next run times, and last outcomes.".into()),
            input_schema: serde_json::json!({"type": "object", "properties": {}}),
            annotations: None,
        },
        |_| async move {
            let mut sections = Vec::new();
            let ws = scheduler_workspace_root();
            let db_path = ws.join(".zigma/zircon.db");
            if let Ok(db) = zigma_core::db::ZirconDb::open(&db_path) {
                if let Ok(rows) = db.list_scheduled_tasks() {
                    if !rows.is_empty() {
                        let mut db_lines = vec!["SQLite Maintenance Schedules (auto-ticked every 15s):".to_string()];
                        for r in &rows {
                            let state = if r.enabled { "enabled" } else { "paused" };
                            let next = zigma_core::scheduler::format_utc_timestamp_ms(r.next_run_at);
                            let last = r.last_status.as_deref().unwrap_or("never_run");
                            db_lines.push(format!(
                                "- [{}] '{}' | preset={} | {} | {} | next={} | last={}",
                                r.task_id, r.name, r.preset_kind, r.cron_or_interval, state, next, last
                            ));
                        }
                        sections.push(db_lines.join("\n"));
                    }
                }
            }

            let store = crate::agent_scheduler::AgentScheduleStore::load_default();
            if !store.tasks.is_empty() {
                let now = crate::agent_state::now_ms();
                let mut lines = vec!["Agent Prompt Schedules:".to_string()];
                for t in &store.tasks {
                    let state_str = if !t.enabled {
                        "paused/done".to_string()
                    } else {
                        let rem = (t.next_fire_ms - now).max(0) / 1_000;
                        format!("active (next in {rem}s)")
                    };
                    lines.push(format!(
                        "- [{}] '{}' | {} | {} | runs={} | {}",
                        t.id,
                        t.name,
                        t.kind_summary(),
                        state_str,
                        t.run_count,
                        t.action_summary()
                    ));
                }
                sections.push(lines.join("\n"));
            }

            if sections.is_empty() {
                return Ok(McpToolResult::success(vec![McpContent::text(
                    "No scheduled tasks.",
                )]));
            }
            Ok(McpToolResult::success(vec![McpContent::text(
                sections.join("\n\n"),
            )]))
        },
    )
    .await;

    let tx_sched_run = tx.clone();
    reg.register_tool(
        McpToolDefinition {
            name: "run_scheduled_task_now".into(),
            description: Some("Immediately execute a SQLite scheduled maintenance task by `task_id` through governance budget, circuit-breaker, and FlightRecorder gates.".into()),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "task_id": { "type": "string", "description": "Task id from list_scheduled_tasks (e.g. default_cluster_probe, default_governance_audit, default_night_shift_training, default_dataset_hygiene, default_golden_eval)" }
                },
                "required": ["task_id"]
            }),
            annotations: None,
        },
        move |args| {
            let tx_inner = tx_sched_run.clone();
            async move {
                let task_id = args
                    .get("task_id")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .unwrap_or("")
                    .to_string();
                if task_id.is_empty() {
                    return Ok(McpToolResult::error("Missing required argument `task_id`."));
                }
                let (ws, runner, lock) = shared_ui_scheduler_runner();
                let res = tokio::task::spawn_blocking(move || {
                    let _guard = lock.lock();
                    let now = zigma_core::db::now_ms();
                    runner.run_task_now(&task_id, now).map_err(|e| e.to_string())
                })
                .await;
                match res {
                    Ok(Ok(summary)) => {
                        let db_path = ws.join(".zigma/zircon.db");
                        let tasks = zigma_core::db::ZirconDb::open(&db_path)
                            .and_then(|db| db.list_scheduled_tasks())
                            .unwrap_or_default();
                        let flight_record = read_latest_flight_record(&ws, Some(&summary.task_id))
                            .or_else(|| read_latest_flight_record(&ws, None));
                        let json = serde_json::to_string_pretty(&summary).unwrap_or_default();
                        let _ = tx_inner.send(UiEvent::DbScheduledTaskRunFinished {
                            summary: Box::new(summary),
                            tasks,
                            flight_record,
                        });
                        Ok(McpToolResult::success(vec![McpContent::text(json)]))
                    }
                    Ok(Err(e)) => Ok(McpToolResult::error(e)),
                    Err(e) => Ok(McpToolResult::error(format!("Scheduler task join failed: {e}"))),
                }
            }
        },
    )
    .await;

    let tx_sched_cancel = tx.clone();
    reg.register_tool(
        McpToolDefinition {
            name: "cancel_scheduled_task".into(),
            description: Some("Cancel and remove a scheduled task by `id` (or 'all' to clear all).".into()),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Task id from list_scheduled_tasks, or 'all'" }
                },
                "required": ["id"]
            }),
            annotations: None,
        },
        move |args| {
            let tx_inner = tx_sched_cancel.clone();
            async move {
                let id = args.get("id").and_then(|v| v.as_str()).map(str::trim).unwrap_or("");
                if id.is_empty() {
                    return Ok(McpToolResult::error("Missing required argument `id`."));
                }
                let mut store = crate::agent_scheduler::AgentScheduleStore::load_default();
                let removed = store.remove_task(id);
                if removed == 0 {
                    return Ok(McpToolResult::error(format!("No scheduled task matching '{id}'.")));
                }
                if let Err(e) = store.save_to_path(&crate::agent_scheduler::AgentScheduleStore::default_path()) {
                    return Ok(McpToolResult::error(e));
                }
                let _ = tx_inner.send(UiEvent::AgentSchedulesUpdated);
                Ok(McpToolResult::success(vec![McpContent::text(format!(
                    "Removed {removed} scheduled task(s)."
                ))]))
            }
        },
    )
    .await;

    let tx_sched_toggle = tx.clone();
    reg.register_tool(
        McpToolDefinition {
            name: "toggle_scheduled_task".into(),
            description: Some("Pause or resume a scheduled task by `id`.".into()),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string" },
                    "enabled": { "type": "boolean" }
                },
                "required": ["id", "enabled"]
            }),
            annotations: None,
        },
        move |args| {
            let tx_inner = tx_sched_toggle.clone();
            async move {
                let id = args
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .unwrap_or("");
                let enabled = args
                    .get("enabled")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let now = crate::agent_state::now_ms();
                let mut store = crate::agent_scheduler::AgentScheduleStore::load_default();
                match store.set_enabled(id, enabled, now) {
                    Ok(true) => {
                        if let Err(e) = store.save_to_path(
                            &crate::agent_scheduler::AgentScheduleStore::default_path(),
                        ) {
                            return Ok(McpToolResult::error(e));
                        }
                        let _ = tx_inner.send(UiEvent::AgentSchedulesUpdated);
                        Ok(McpToolResult::success(vec![McpContent::text(format!(
                            "Task '{id}' is now {}.",
                            if enabled { "enabled" } else { "paused" }
                        ))]))
                    }
                    Ok(false) => Ok(McpToolResult::error(format!(
                        "No scheduled task matching '{id}'."
                    ))),
                    Err(e) => Ok(McpToolResult::error(e)),
                }
            }
        },
    )
    .await;

    reg
}

fn read_training_snapshot() -> (serde_json::Value, bool, Option<String>) {
    let mut cfg = serde_json::json!({});
    let mut running = false;
    let mut attached: Option<String> = None;
    // Best-effort: read persisted UI training form
    if let Ok(raw) = std::fs::read_to_string(".zigma/zigma_ui_state.json") {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(t) = v.get("training") {
                cfg = t.clone();
            }
        }
    }
    // Metal training lock indicates active metal training
    if let Ok(raw) = std::fs::read_to_string(".zigma/metal_training.lock") {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            running = true;
            attached = v
                .get("run_label")
                .and_then(|x| x.as_str())
                .map(|s| s.to_string());
        }
    }
    // Also check recent running runs in zircon db
    if let Ok(db) = zigma_core::db::ZirconDb::open_default() {
        if let Ok(runs) = db.list_recent_runs(5) {
            for (r, _) in runs {
                if r.status == "running" {
                    running = true;
                    if attached.is_none() {
                        attached = Some(r.run_id.clone());
                    }
                    break;
                }
            }
        }
    }
    (cfg, running, attached)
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
    let mut tools = registry.list_tools().await.unwrap_or_default();
    if launch.tools_enabled {
        let mcp_cfg_path = Path::new(".zigma/mcp.json");
        if let Ok(cfg) = zigma_core::mcp::McpWorkspaceConfig::load_from_path(mcp_cfg_path) {
            if cfg.servers.iter().any(|s| s.enabled) {
                let (mgr, _errs) =
                    zigma_core::mcp::McpClientManager::connect_from_config(&cfg, None).await;
                for srv_name in mgr.server_names() {
                    if let Some(exec) = mgr.get_executor(&srv_name) {
                        if let Ok(ext_tools) = exec.list_tools().await {
                            tools.extend(ext_tools);
                        }
                    }
                }
                mgr.shutdown_all().await;
            }
        }
    }

    let mut system_full = launch.system_prompt.clone();
    if launch.auto_learn && !last_user_prompt.is_empty() {
        let recall_block = zigma_core::agent::ContinuousLearningEngine::open_default()
            .format_recall_prompt(&last_user_prompt, 4);
        if !recall_block.is_empty() {
            system_full.push_str(&recall_block);
        }
    }
    if launch.tools_enabled && !tools.is_empty() {
        system_full.push_str(
            "\n\nTools: Only call a tool when the user asks for live workspace data; otherwise answer directly in natural language.\n\
             If a skill in <available_skills> matches the task, call load_skill({\"name\": \"<skill>\"}) first to read its procedure.\n\
             Format: <tool_call>{\"name\": \"list_models\", \"arguments\": {}}</tool_call>\n\
             Available tools:\n",
        );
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
        } else if launch.backend_mode == "remote_node" {
            call_remote_node_llm(&launch, &system_full, &working_history, &tx, &cancel_flag).await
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
            let known_names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
            if let Some(call) = parse_tool_call_with_known(&reply, &known_names) {
                if let Some((server_name, raw_tool)) =
                    zigma_core::mcp::parse_namespaced_tool_id(&call.name)
                {
                    let lower = raw_tool.to_ascii_lowercase();
                    let touches_secrets = ["secret", "token", "key", "password", "auth"]
                        .iter()
                        .any(|kw| lower.contains(kw));
                    let network_egress = ["http", "fetch", "curl", "net", "upload", "download"]
                        .iter()
                        .any(|kw| lower.contains(kw));
                    let mutating = [
                        "write",
                        "delete",
                        "remove",
                        "drop",
                        "exec",
                        "shell",
                        "kill",
                        "modify",
                        "overwrite",
                        "update",
                        "create",
                    ]
                    .iter()
                    .any(|kw| lower.contains(kw));
                    let risk_tier = if touches_secrets {
                        zigma_core::mcp::skills::SkillRiskTier::Privileged
                    } else if mutating || network_egress {
                        zigma_core::mcp::skills::SkillRiskTier::Mutating
                    } else {
                        zigma_core::mcp::skills::SkillRiskTier::ReadOnly
                    };
                    let annotations = zigma_core::mcp::McpToolAnnotations {
                        title: None,
                        read_only_hint: Some(!mutating && !network_egress && !touches_secrets),
                        destructive_hint: Some(mutating),
                        idempotent_hint: None,
                        open_world_hint: Some(network_egress),
                        // External MCP calls are always treated as untrusted and never auto-approved.
                        untrusted: true,
                        network_egress,
                        touches_secrets,
                    };
                    let args_json =
                        serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".into());
                    let card = crate::agent_state::PendingMcpApproval::snapshot_redacted(
                        0,
                        server_name.to_string(),
                        call.name.clone(),
                        risk_tier,
                        annotations,
                        args_json,
                    );
                    let _ = tx.send(UiEvent::McpApprovalRequested(Box::new(card)));
                    let _ = tx.send(UiEvent::AgentStatus {
                        turn_id,
                        status: format!(
                            "Awaiting explicit approval for external MCP call '{}'",
                            call.name
                        ),
                    });
                    let _ = tx.send(UiEvent::AgentTurnFinished {
                        turn_id,
                        final_text: format!(
                            "Proposed external MCP call `{}` — please review the approval card and choose **Approve Once** or **Deny**.",
                            call.name
                        ),
                        episode_id: None,
                    });
                    return;
                }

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
                skills_used: tools_used
                    .iter()
                    .filter(|t| t.contains("skill"))
                    .cloned()
                    .collect(),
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

#[cfg(test)]
fn parse_tool_call(text: &str) -> Option<McpToolCall> {
    parse_tool_call_with_known(text, &[])
}

fn parse_tool_call_with_known(text: &str, known_tools: &[&str]) -> Option<McpToolCall> {
    let start_tag = "<tool_call>";
    let end_tag = "</tool_call>";
    if let Some(s) = text.find(start_tag) {
        let start = s + start_tag.len();
        if let Some(rel_end) = text[start..].find(end_tag) {
            let json_str = text[start..start + rel_end].trim();
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(json_str) {
                if let Some(name) = val.get("name").and_then(|v| v.as_str()) {
                    let arguments = val
                        .get("arguments")
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({}));
                    return Some(McpToolCall {
                        name: name.to_string(),
                        arguments,
                        meta: None,
                    });
                }
            }
        }
    }
    // Fallback for smaller 3B models that emit raw JSON or a bare zero-arg tool name
    let trimmed = text.trim().trim_matches('`').trim();
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            if let Some(name) = val.get("name").and_then(|v| v.as_str()) {
                if known_tools.is_empty()
                    || known_tools.contains(&name)
                    || zigma_core::mcp::parse_namespaced_tool_id(name).is_some()
                {
                    let arguments = val
                        .get("arguments")
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({}));
                    return Some(McpToolCall {
                        name: name.to_string(),
                        arguments,
                        meta: None,
                    });
                }
            }
        }
    }
    if known_tools.contains(&trimmed) {
        return Some(McpToolCall {
            name: trimmed.to_string(),
            arguments: serde_json::json!({}),
            meta: None,
        });
    }
    None
}

fn format_chat_prompt(system: &str, history: &[crate::agent_state::AgentMessage]) -> String {
    // Keep a bounded sliding window of recent non-error turns (~6000 chars ≈ 1500 tokens)
    // so long saved chats or old error messages never stall local 3B prefill on 16 GiB M4.
    const MAX_HISTORY_CHARS: usize = 6000;
    const MAX_MSG_CHARS: usize = 1600;

    let mut selected: Vec<(&str, String)> = Vec::new();
    let mut used_chars = 0usize;
    for msg in history.iter().rev() {
        if msg.is_error {
            continue;
        }
        let role = match msg.role {
            AgentRole::User => "user",
            AgentRole::Assistant => "assistant",
            AgentRole::Tool => "user",
        };
        let content = if msg.content.chars().count() > MAX_MSG_CHARS {
            let truncated: String = msg.content.chars().take(MAX_MSG_CHARS).collect();
            format!("{truncated}… [truncated]")
        } else {
            msg.content.clone()
        };
        if !selected.is_empty() && used_chars + content.len() > MAX_HISTORY_CHARS {
            break;
        }
        used_chars += content.len();
        selected.push((role, content));
    }
    selected.reverse();

    let mut out = format!("<|im_start|>system\n{system}<|im_end|>\n");
    for (role, content) in selected {
        out.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

async fn call_remote_node_llm(
    launch: &AgentTurnLaunch,
    system: &str,
    history: &[crate::agent_state::AgentMessage],
    tx: &mpsc::Sender<UiEvent>,
    cancel_flag: &Arc<AtomicBool>,
) -> Result<String, String> {
    let endpoint = launch.remote_node_endpoint.trim();
    if endpoint.is_empty() {
        return Err("Remote node endpoint is empty (e.g. http://127.0.0.1:50052)".into());
    }
    let model_name = launch.remote_model_name.trim();
    if model_name.is_empty() {
        return Err("Remote model filename is empty (e.g. cora_qwen_q4_k_m.gguf)".into());
    }
    let _ = tx.send(UiEvent::AgentStatus {
        turn_id: launch.turn_id,
        status: format!("Streaming '{model_name}' from {endpoint}…"),
    });
    let prompt = format_chat_prompt(system, history);
    let mut client =
        zigma_core::training::distributed::DistributedCoordinatorClient::connect_with_token(
            endpoint.to_string(),
            crate::rpc_token::get(),
        )
        .await
        .map_err(|e| format!("Failed connecting to remote node {endpoint}: {e}"))?;
    let payload = zigma_core::zgeneration::GenerateTextRequest {
        model_path: model_name.to_string(),
        tokenizer_path: launch
            .local_tokenizer_path
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string(),
        prompt,
        system_prompt: String::new(),
        max_new_tokens: launch.max_tokens.clamp(32, 2048) as u32,
        temperature: launch.temperature.clamp(0.0, 2.0),
        top_k: 40,
        top_p: 0.9,
        seed: 42,
        stop_sequence: "<|im_end|>".into(),
        repeat_penalty: 1.12,
        repeat_last_n: 64,
    };

    match client.generate_text_stream(payload.clone()).await {
        Ok(mut stream) => {
            let mut full = String::new();
            while let Some(ev) = stream
                .message()
                .await
                .map_err(|e| format!("Remote stream error on {endpoint}: {e}"))?
            {
                if cancel_flag.load(Ordering::SeqCst) {
                    break;
                }
                if !ev.token.is_empty() {
                    full.push_str(&ev.token);
                    let _ = tx.send(UiEvent::AgentToken {
                        turn_id: launch.turn_id,
                        piece: ev.token,
                    });
                }
                if ev.done {
                    let _ = tx.send(UiEvent::AgentStatus {
                        turn_id: launch.turn_id,
                        status: format!(
                            "Remote node ({}) — {} tok @ {:.1} tok/s",
                            ev.device_label, ev.tokens_generated, ev.tok_per_sec
                        ),
                    });
                    break;
                }
            }
            Ok(full)
        }
        Err(_) => {
            // Backward-compatible fallback for older workers without GenerateTextStream
            let resp = client
                .generate_text(payload)
                .await
                .map_err(|e| format!("Remote GenerateText on {endpoint} failed: {e}"))?;
            let _ = tx.send(UiEvent::AgentStatus {
                turn_id: launch.turn_id,
                status: format!(
                    "Remote node ({}) — {} tok @ {:.1} tok/s",
                    resp.device_label, resp.tokens_generated, resp.tok_per_sec
                ),
            });
            let _ = tx.send(UiEvent::AgentToken {
                turn_id: launch.turn_id,
                piece: resp.text.clone(),
            });
            Ok(resp.text)
        }
    }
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
            repeat_penalty: 1.12,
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

    if model_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
    {
        return Err(format!(
            "{} is not a supported LLM .safetensors checkpoint (e.g. it is an image diffusion/LoRA model or partial shard). Pick a text LLM (.gguf, Qwen/Llama .safetensors, or .zigma checkpoint).",
            model_path.display()
        ));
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
        repeat_penalty: 1.1,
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

    // Pass API key via curl `-K -` stdin config so it never appears in process argv (`ps aux`).
    let key = if !launch.api_key.trim().is_empty() {
        Some(launch.api_key.trim().to_string())
    } else {
        std::env::var("OPENAI_API_KEY")
            .ok()
            .filter(|k| !k.trim().is_empty())
    };
    let curl_config = build_curl_stdin_config(key.as_deref(), &body)?;

    let mut cmd = Command::new("curl");
    cmd.arg("-sS")
        .arg("--max-time")
        .arg("120")
        .arg("-X")
        .arg("POST")
        .arg("-H")
        .arg("Content-Type: application/json")
        .arg("-K")
        .arg("-")
        .arg("--")
        .arg(&url);

    let output = run_command_with_stdin_and_cancel(
        cmd,
        curl_config.into_bytes(),
        cancel_flag,
        &format!("curl for {url}"),
    )?;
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

fn escape_curl_config_quoted(value: &str) -> Result<String, String> {
    if value.contains('\0') {
        return Err("curl config value contains NUL byte".into());
    }
    let mut out = String::with_capacity(value.len() + 8);
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str(r"\\"),
            '"' => out.push_str(r#"\""#),
            '\n' => out.push_str(r"\n"),
            '\r' => out.push_str(r"\r"),
            '\t' => out.push_str(r"\t"),
            '\x0b' => out.push_str(r"\v"),
            other => out.push(other),
        }
    }
    Ok(out)
}

fn build_curl_stdin_config(api_key: Option<&str>, body: &str) -> Result<String, String> {
    let mut cfg = String::with_capacity(body.len() + 128);
    if let Some(raw_key) = api_key {
        let trimmed = raw_key.trim();
        if !trimmed.is_empty() {
            if trimmed
                .chars()
                .any(|c| matches!(c, '\r' | '\n' | '\0') || c.is_control())
            {
                return Err("API key contains invalid control characters (CR/LF/NUL)".into());
            }
            let escaped_key = escape_curl_config_quoted(trimmed)?;
            cfg.push_str("header = \"Authorization: Bearer ");
            cfg.push_str(&escaped_key);
            cfg.push_str("\"\n");
        }
    }
    let escaped_body = escape_curl_config_quoted(body)?;
    cfg.push_str("data-raw = \"");
    cfg.push_str(&escaped_body);
    cfg.push_str("\"\n");
    Ok(cfg)
}

fn run_command_with_stdin_and_cancel(
    mut cmd: Command,
    stdin_bytes: Vec<u8>,
    cancel_flag: &AtomicBool,
    label: &str,
) -> Result<std::process::Output, String> {
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed invoking {label}: {e}"))?;

    // Drain stdout and stderr on dedicated reader threads concurrently so responses
    // larger than the OS pipe buffer (~64 KiB) can never deadlock the child process.
    let stdout_handle = match child.stdout.take() {
        Some(mut pipe) => match thread::Builder::new()
            .name("zigma-http-stdout".into())
            .spawn(move || {
                let mut buf = Vec::new();
                pipe.read_to_end(&mut buf).map(|_| buf)
            }) {
            Ok(h) => Some(h),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("Failed spawning stdout reader for {label}: {e}"));
            }
        },
        None => None,
    };

    let stderr_handle = match child.stderr.take() {
        Some(mut pipe) => match thread::Builder::new()
            .name("zigma-http-stderr".into())
            .spawn(move || {
                let mut buf = Vec::new();
                pipe.read_to_end(&mut buf).map(|_| buf)
            }) {
            Ok(h) => Some(h),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(h) = stdout_handle {
                    let _ = h.join();
                }
                return Err(format!("Failed spawning stderr reader for {label}: {e}"));
            }
        },
        None => None,
    };

    // Write stdin config/payload on a dedicated thread and close stdin immediately
    // after writing so cancellation remains responsive even on large payloads.
    let stdin_handle = match child.stdin.take() {
        Some(mut pipe) => match thread::Builder::new()
            .name("zigma-http-stdin".into())
            .spawn(move || {
                let res = pipe.write_all(&stdin_bytes);
                drop(pipe);
                res
            }) {
            Ok(h) => Some(h),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(h) = stdout_handle {
                    let _ = h.join();
                }
                if let Some(h) = stderr_handle {
                    let _ = h.join();
                }
                return Err(format!("Failed spawning stdin writer for {label}: {e}"));
            }
        },
        None => None,
    };

    // Actively poll child process so CancelAgentTurn kills in-flight requests immediately.
    let status = loop {
        if cancel_flag.load(Ordering::SeqCst) {
            let _ = child.kill();
            let _ = child.wait();
            if let Some(h) = stdin_handle {
                let _ = h.join();
            }
            if let Some(h) = stdout_handle {
                let _ = h.join();
            }
            if let Some(h) = stderr_handle {
                let _ = h.join();
            }
            return Err("Cancelled by user".into());
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => thread::sleep(std::time::Duration::from_millis(40)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(h) = stdin_handle {
                    let _ = h.join();
                }
                if let Some(h) = stdout_handle {
                    let _ = h.join();
                }
                if let Some(h) = stderr_handle {
                    let _ = h.join();
                }
                return Err(format!("Failed polling {label}: {e}"));
            }
        }
    };

    let stdin_result = match stdin_handle {
        Some(h) => Some(
            h.join()
                .map_err(|_| format!("stdin writer thread panicked for {label}"))?,
        ),
        None => None,
    };
    let stdout = match stdout_handle {
        Some(h) => h
            .join()
            .map_err(|_| format!("stdout reader thread panicked for {label}"))?
            .map_err(|e| format!("Failed reading stdout from {label}: {e}"))?,
        None => Vec::new(),
    };
    let stderr = match stderr_handle {
        Some(h) => h
            .join()
            .map_err(|_| format!("stderr reader thread panicked for {label}"))?
            .map_err(|e| format!("Failed reading stderr from {label}: {e}"))?,
        None => Vec::new(),
    };

    // If the child succeeded, surface any unexpected stdin write error; if the child
    // failed, let the caller inspect stderr for the actual diagnostic.
    if status.success() {
        if let Some(Err(e)) = stdin_result {
            return Err(format!("Failed sending stdin to {label}: {e}"));
        }
    }

    Ok(std::process::Output {
        status,
        stdout,
        stderr,
    })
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

    #[test]
    fn curl_stdin_config_escapes_quotes_and_backslashes() {
        let cfg = build_curl_stdin_config(
            Some(r#"sk-test"quote\slash"#),
            r#"{"msg":"hello\n\"world\"\\ok"}"#,
        )
        .expect("valid curl config");
        assert_eq!(
            cfg,
            "header = \"Authorization: Bearer sk-test\\\"quote\\\\slash\"\n\
             data-raw = \"{\\\"msg\\\":\\\"hello\\\\n\\\\\\\"world\\\\\\\"\\\\\\\\ok\\\"}\"\n"
        );
    }

    #[test]
    fn curl_stdin_config_omits_auth_header_when_key_blank() {
        let cfg_none = build_curl_stdin_config(None, "{}").expect("no key");
        assert!(!cfg_none.contains("Authorization"));
        assert_eq!(cfg_none, "data-raw = \"{}\"\n");

        let cfg_blank = build_curl_stdin_config(Some("   \t  "), "{}").expect("blank key");
        assert!(!cfg_blank.contains("Authorization"));
        assert_eq!(cfg_blank, "data-raw = \"{}\"\n");
    }

    #[test]
    fn curl_stdin_config_rejects_header_injection_and_nul() {
        assert!(build_curl_stdin_config(Some("sk-abc\r\nX-Evil: 1"), "{}").is_err());
        assert!(build_curl_stdin_config(Some("sk-abc\nheader = \"X-Evil: 1\""), "{}").is_err());
        assert!(build_curl_stdin_config(Some("sk-abc\rX-Evil: 1"), "{}").is_err());
        assert!(build_curl_stdin_config(Some("sk-abc\0def"), "{}").is_err());
        assert!(build_curl_stdin_config(Some("sk-valid"), "bad\0body").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn command_runner_drains_large_pipes_without_deadlock() {
        // 256 KiB exceeds the macOS/Linux default 64 KiB pipe buffer by 4x.
        let payload = vec![b'A'; 256 * 1024];
        let cancel = AtomicBool::new(false);
        let cmd = Command::new("/bin/cat");
        let output = run_command_with_stdin_and_cancel(cmd, payload.clone(), &cancel, "cat")
            .expect("large pipe roundtrip should complete without deadlock");
        assert!(output.status.success());
        assert_eq!(output.stdout.len(), payload.len());
        assert_eq!(output.stdout, payload);
    }

    #[cfg(unix)]
    #[test]
    fn command_runner_honors_cancel_flag() {
        let cancel = AtomicBool::new(true);
        let mut cmd = Command::new("/bin/sleep");
        cmd.arg("30");
        let err = run_command_with_stdin_and_cancel(cmd, Vec::new(), &cancel, "sleep")
            .expect_err("pre-cancelled command should abort immediately");
        assert!(err.contains("Cancelled"));
    }
}
