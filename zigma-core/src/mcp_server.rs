//! Read-first Zigma MCP Server (`stdio` transport).
//!
//! Exposes read-only Zigma diagnostics, run manifests, workspace/git lineage, checkpoint
//! metadata (including byte-patch codec settings), eval/watchdog probe summaries, and
//! dataset hygiene stats. Mutating operations are never registered on the default server.
//!
//! All outbound payloads are sanitized through [`SecretGuardrail`] and [`PrivacyFilter`],
//! and file path arguments are constrained to the configured workspace root via
//! [`safe_workspace_path`].

use std::path::{Path, PathBuf};

use crate::agent::{
    collect_git_snapshot, evaluate_telemetry_window, run_preflight_check, safe_workspace_path,
    AgentContextPacket, PreflightConfig, WorkerCapabilitySnapshot,
};
use crate::db::ZirconDb;
use crate::mcp::protocol::{
    validate_json_against_schema, McpContent, McpError, McpErrorCode, McpImplementationInfo,
    McpPromptDefinition, McpResourceContents, McpResourceDefinition, McpToolAnnotations,
    McpToolCall, McpToolDefinition, McpToolResult,
};
use crate::mcp::stdio::McpServerHandler;
use crate::security::{MaskingStrategy, PrivacyFilter, SecretGuardrail};
use crate::training::{discover_runs, BinaryDatasetMeta, CheckpointManager, RunRegistryWriter};

/// Read-only Zigma MCP server handler.
pub struct ZigmaReadOnlyMcpServer {
    workspace_root: PathBuf,
    run_dir: PathBuf,
    guardrail: SecretGuardrail,
    privacy: PrivacyFilter,
}

impl ZigmaReadOnlyMcpServer {
    pub fn new(workspace_root: PathBuf) -> Self {
        let run_dir = RunRegistryWriter::default_run_dir();
        let resolved_run_dir = if run_dir.is_absolute() {
            run_dir
        } else {
            workspace_root.join(run_dir)
        };
        Self {
            workspace_root,
            run_dir: resolved_run_dir,
            guardrail: SecretGuardrail::new(),
            privacy: PrivacyFilter::new(10.0, 1e-5),
        }
    }

    pub fn with_run_dir(mut self, run_dir: PathBuf) -> Self {
        self.run_dir = run_dir;
        self
    }

    fn open_db(&self) -> Option<ZirconDb> {
        let db_path = self.workspace_root.join(".zigma").join("zircon.db");
        if db_path.exists() {
            ZirconDb::open(&db_path).ok()
        } else {
            None
        }
    }

    fn redact(&self, raw: &str) -> String {
        let no_secrets = self.guardrail.redact_secrets(raw);
        self.privacy
            .redact_text(&no_secrets, &MaskingStrategy::Redact)
            .sanitized_text
    }

    fn json_result(&self, value: &serde_json::Value) -> McpToolResult {
        let raw = serde_json::to_string_pretty(value).unwrap_or_else(|_| "{}".to_string());
        McpToolResult::success(vec![McpContent::text(self.redact(&raw))])
    }

    fn ro_annotations() -> McpToolAnnotations {
        McpToolAnnotations {
            read_only_hint: Some(true),
            destructive_hint: Some(false),
            idempotent_hint: Some(true),
            open_world_hint: Some(false),
            untrusted: false,
            network_egress: false,
            touches_secrets: false,
            title: None,
        }
    }

    fn tool_definitions(&self) -> Vec<McpToolDefinition> {
        let ro = Self::ro_annotations();
        vec![
            McpToolDefinition::new(
                "zigma_list_runs",
                "List Zigma run manifests from .zigma/runs and recent ZirconDb runs (read-only).",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "limit": { "type": "integer", "minimum": 1, "maximum": 100 }
                    },
                    "additionalProperties": false
                }),
            )
            .with_annotations(ro.clone()),
            McpToolDefinition::new(
                "zigma_run_summary",
                "Return manifest, latest telemetry window summary, and watchdog alerts for a run_id.",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "run_id": { "type": "string", "minLength": 1 }
                    },
                    "additionalProperties": false
                }),
            )
            .with_annotations(ro.clone()),
            McpToolDefinition::new(
                "zigma_build_lineage",
                "Return structured build/git lineage metadata for the current workspace and optional run manifest.",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "run_id": { "type": "string" }
                    },
                    "additionalProperties": false
                }),
            )
            .with_annotations(ro.clone()),
            McpToolDefinition::new(
                "zigma_checkpoint_metadata",
                "Read checkpoint metadata (including byte-patch codec/patcher/denoise config) without loading weights.",
                serde_json::json!({
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": { "type": "string", "minLength": 1 }
                    },
                    "additionalProperties": false
                }),
            )
            .with_annotations(ro.clone()),
            McpToolDefinition::new(
                "zigma_eval_probe_summary",
                "Run CPU-only preflight and telemetry watchdog probe summary (never allocates GPU/Metal graphs).",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "run_id": { "type": "string" },
                        "run_kind": { "type": "string" }
                    },
                    "additionalProperties": false
                }),
            )
            .with_annotations(ro.clone()),
            McpToolDefinition::new(
                "zigma_dataset_hygiene",
                "Inspect dataset directory for raw text, .bin corpora, and .meta.json sidecar / byte-patch validity.",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "dir": { "type": "string" }
                    },
                    "additionalProperties": false
                }),
            )
            .with_annotations(ro),
        ]
    }

    fn handle_list_runs(&self, args: &serde_json::Value) -> McpToolResult {
        let limit = args
            .get("limit")
            .and_then(|v| v.as_u64())
            .unwrap_or(20)
            .clamp(1, 100) as usize;
        let manifests: Vec<serde_json::Value> = discover_runs(std::slice::from_ref(&self.run_dir))
            .into_iter()
            .take(limit)
            .map(|(path, m, alive)| {
                serde_json::json!({
                    "manifest_path": path.display().to_string(),
                    "run_id": m.run_id,
                    "pid": m.pid,
                    "alive": alive,
                    "status": m.status,
                    "current_step": m.current_step,
                    "max_steps": m.max_steps,
                    "checkpoint_dir": m.checkpoint_dir,
                    "input_codec": m.input_codec,
                    "failure_reason": m.failure_reason,
                })
            })
            .collect();

        let db_runs: Vec<serde_json::Value> = self
            .open_db()
            .and_then(|db| db.list_recent_runs(limit).ok())
            .unwrap_or_default()
            .into_iter()
            .map(|(r, step_count)| {
                serde_json::json!({
                    "run_id": r.run_id,
                    "status": r.status,
                    "preset": r.preset,
                    "backend": r.backend,
                    "split_mode": r.split_mode,
                    "recorded_steps": step_count,
                    "max_steps": r.max_steps,
                    "checkpoint_dir": r.checkpoint_dir,
                })
            })
            .collect();

        self.json_result(&serde_json::json!({
            "run_dir": self.run_dir.display().to_string(),
            "manifests": manifests,
            "zircon_db_runs": db_runs,
        }))
    }

    fn handle_run_summary(&self, args: &serde_json::Value) -> McpToolResult {
        let run_id = args.get("run_id").and_then(|v| v.as_str());
        let db = self.open_db();
        let packet = AgentContextPacket::assemble(
            &self.workspace_root,
            db.as_ref(),
            run_id,
            WorkerCapabilitySnapshot::default(),
            Vec::new(),
            &[],
        );
        let alerts = evaluate_telemetry_window(&packet.telemetry_window);
        self.json_result(&serde_json::json!({
            "active_run": packet.active_run,
            "telemetry_summary": packet.telemetry_summary,
            "alerts": alerts,
        }))
    }

    fn handle_build_lineage(&self, args: &serde_json::Value) -> McpToolResult {
        let run_id = args.get("run_id").and_then(|v| v.as_str());
        let git = collect_git_snapshot(&self.workspace_root);
        let manifests = discover_runs(std::slice::from_ref(&self.run_dir));
        let selected = run_id
            .and_then(|rid| manifests.iter().find(|(_, m, _)| m.run_id == rid))
            .or_else(|| manifests.first());
        let manifest_lineage = selected.map(|(path, m, alive)| {
            serde_json::json!({
                "manifest_path": path.display().to_string(),
                "run_id": m.run_id,
                "alive": alive,
                "status": m.status,
                "checkpoint_dir": m.checkpoint_dir,
                "input_codec": m.input_codec,
                "plan_path": m.plan_path,
            })
        });
        self.json_result(&serde_json::json!({
            "schema_version": 1,
            "lineage_available": true,
            "build_lineage_artifact": serde_json::Value::Null,
            "note": "No dedicated BuildLineage artifact struct exists yet; reporting live git + run manifest lineage.",
            "workspace_root": self.workspace_root.display().to_string(),
            "git": {
                "branch": git.branch,
                "dirty_files": git.status_short.len(),
                "status_short": git.status_short,
                "recent_commits": git.recent_commits,
            },
            "run_manifest": manifest_lineage,
        }))
    }

    fn handle_checkpoint_metadata(
        &self,
        args: &serde_json::Value,
    ) -> Result<McpToolResult, McpError> {
        let raw_path = args
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| McpError::new(McpErrorCode::InvalidParams, "Missing 'path'"))?;
        let resolved = safe_workspace_path(&self.workspace_root, raw_path)
            .map_err(|e| McpError::new(McpErrorCode::PermissionDenied, e))?;
        let target = CheckpointManager::resolve_checkpoint_file(&resolved)
            .unwrap_or_else(|_| resolved.clone());
        let meta = CheckpointManager::load_metadata(&target).map_err(|e| {
            McpError::new(
                McpErrorCode::ToolExecutionError,
                format!(
                    "Failed reading checkpoint metadata '{}': {e}",
                    target.display()
                ),
            )
        })?;
        let byte_mode = meta.byte_mode();
        Ok(self.json_result(&serde_json::json!({
            "path": target.display().to_string(),
            "step": meta.step,
            "config": meta.config,
            "has_worker": meta.has_worker,
            "byte_mode": byte_mode,
            "byte_mode_summary": byte_mode.summary(),
        })))
    }

    fn handle_eval_probe_summary(&self, args: &serde_json::Value) -> McpToolResult {
        let run_id = args.get("run_id").and_then(|v| v.as_str());
        let run_kind = args
            .get("run_kind")
            .and_then(|v| v.as_str())
            .unwrap_or("text");
        let pf = run_preflight_check(&PreflightConfig {
            run_kind: run_kind.to_string(),
            model_path: None,
            dataset_path: None,
            output_path: None,
            is_sdxl: false,
            base_storage_f16: false,
            allow_cuda_sdxl: false,
            learning_rate: 3e-4,
            grad_clip_norm: 1.0,
            micro_batches: 1,
            resolution: None,
            worker: None,
        });
        let db = self.open_db();
        let packet = AgentContextPacket::assemble(
            &self.workspace_root,
            db.as_ref(),
            run_id,
            WorkerCapabilitySnapshot::default(),
            Vec::new(),
            &[],
        );
        let alerts = evaluate_telemetry_window(&packet.telemetry_window);
        self.json_result(&serde_json::json!({
            "preflight_passed": pf.passed,
            "preflight_alerts": pf.alerts,
            "watchdog_alert_count": alerts.len(),
            "watchdog_alerts": alerts,
            "telemetry_summary": packet.telemetry_summary,
        }))
    }

    fn handle_dataset_hygiene(&self, args: &serde_json::Value) -> Result<McpToolResult, McpError> {
        let rel = args.get("dir").and_then(|v| v.as_str()).unwrap_or("data");
        let dir = safe_workspace_path(&self.workspace_root, rel)
            .map_err(|e| McpError::new(McpErrorCode::PermissionDenied, e))?;
        let report = collect_dataset_hygiene(&dir);
        Ok(self.json_result(&report))
    }
}

fn collect_dataset_hygiene(dir: &Path) -> serde_json::Value {
    let mut text_files = 0usize;
    let mut bin_files = 0usize;
    let mut bin_with_sidecar = 0usize;
    let mut byte_patch_compatible = 0usize;
    let mut sidecar_errors: Vec<String> = Vec::new();
    let mut total_bytes = 0u64;

    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if let Ok(meta) = entry.metadata() {
                total_bytes = total_bytes.saturating_add(meta.len());
            }
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            match ext.as_str() {
                "txt" | "jsonl" | "md" => text_files += 1,
                "bin" => {
                    bin_files += 1;
                    match BinaryDatasetMeta::load_for(&path) {
                        Ok(Some(sidecar)) => {
                            bin_with_sidecar += 1;
                            if sidecar.validate_for_byte_patch().is_ok() {
                                byte_patch_compatible += 1;
                            }
                        }
                        Ok(None) => {}
                        Err(err) => {
                            sidecar_errors.push(format!("{}: {err}", path.display()));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    serde_json::json!({
        "directory": dir.display().to_string(),
        "exists": dir.is_dir(),
        "total_bytes": total_bytes,
        "raw_text_files": text_files,
        "bin_files": bin_files,
        "bin_with_sidecar": bin_with_sidecar,
        "byte_patch_compatible_bins": byte_patch_compatible,
        "sidecar_errors": sidecar_errors,
    })
}

/// Adapter exposing [`ZigmaReadOnlyMcpServer`] as a [`crate::mcp::McpToolExecutor`]
/// so local CLI/UI callers can route built-in tools through [`crate::mcp::GovernedMcpGateway`].
pub struct ReadOnlyMcpExecutor(pub std::sync::Arc<ZigmaReadOnlyMcpServer>);

#[tonic::async_trait]
impl crate::mcp::McpToolExecutor for ReadOnlyMcpExecutor {
    async fn list_tools(&self) -> Result<Vec<McpToolDefinition>, McpError> {
        self.0.list_tools().await
    }

    async fn execute_tool(&self, call: &McpToolCall) -> Result<McpToolResult, McpError> {
        self.0.call_tool(call).await
    }
}

#[tonic::async_trait]
impl McpServerHandler for ZigmaReadOnlyMcpServer {
    fn server_info(&self) -> McpImplementationInfo {
        McpImplementationInfo {
            name: "zigma-mcp-server".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }

    fn instructions(&self) -> Option<String> {
        Some(
            "Read-only Zigma workspace MCP server exposing run manifests, git/build lineage, \
             checkpoint metadata, preflight/watchdog probes, and dataset hygiene stats."
                .to_string(),
        )
    }

    async fn list_tools(&self) -> Result<Vec<McpToolDefinition>, McpError> {
        Ok(self.tool_definitions())
    }

    async fn call_tool(&self, call: &McpToolCall) -> Result<McpToolResult, McpError> {
        let defs = self.tool_definitions();
        let Some(def) = defs.iter().find(|d| d.name == call.name) else {
            return Err(McpError::new(
                McpErrorCode::MethodNotFound,
                format!(
                    "Read-only Zigma MCP server does not expose tool '{}'",
                    call.name
                ),
            ));
        };
        if let Err(err) = validate_json_against_schema(&call.arguments, &def.input_schema) {
            return Err(McpError::new(McpErrorCode::SchemaValidationFailed, err));
        }

        match call.name.as_str() {
            "zigma_list_runs" => Ok(self.handle_list_runs(&call.arguments)),
            "zigma_run_summary" => Ok(self.handle_run_summary(&call.arguments)),
            "zigma_build_lineage" => Ok(self.handle_build_lineage(&call.arguments)),
            "zigma_checkpoint_metadata" => self.handle_checkpoint_metadata(&call.arguments),
            "zigma_eval_probe_summary" => Ok(self.handle_eval_probe_summary(&call.arguments)),
            "zigma_dataset_hygiene" => self.handle_dataset_hygiene(&call.arguments),
            other => Err(McpError::new(
                McpErrorCode::MethodNotFound,
                format!("Unknown tool '{other}'"),
            )),
        }
    }

    async fn list_resources(&self) -> Result<Vec<McpResourceDefinition>, McpError> {
        Ok(vec![
            McpResourceDefinition {
                uri: "zigma://runs/manifests".to_string(),
                name: "Run Manifests".to_string(),
                description: Some("Discovered run manifests from .zigma/runs".to_string()),
                mime_type: Some("application/json".to_string()),
            },
            McpResourceDefinition {
                uri: "zigma://lineage/current".to_string(),
                name: "Current Workspace Lineage".to_string(),
                description: Some("Live git and latest run manifest lineage".to_string()),
                mime_type: Some("application/json".to_string()),
            },
            McpResourceDefinition {
                uri: "zigma://workspace/context".to_string(),
                name: "Workspace Context".to_string(),
                description: Some("Compact markdown context snapshot".to_string()),
                mime_type: Some("text/markdown".to_string()),
            },
        ])
    }

    async fn read_resource(&self, uri: &str) -> Result<Vec<McpResourceContents>, McpError> {
        match uri {
            "zigma://runs/manifests" => {
                let res = self.handle_list_runs(&serde_json::json!({ "limit": 50 }));
                let text = res
                    .content
                    .first()
                    .and_then(McpContent::as_text)
                    .unwrap_or("{}")
                    .to_string();
                Ok(vec![McpResourceContents {
                    uri: uri.to_string(),
                    mime_type: Some("application/json".to_string()),
                    text: Some(text),
                    blob: None,
                }])
            }
            "zigma://lineage/current" => {
                let res = self.handle_build_lineage(&serde_json::json!({}));
                let text = res
                    .content
                    .first()
                    .and_then(McpContent::as_text)
                    .unwrap_or("{}")
                    .to_string();
                Ok(vec![McpResourceContents {
                    uri: uri.to_string(),
                    mime_type: Some("application/json".to_string()),
                    text: Some(text),
                    blob: None,
                }])
            }
            "zigma://workspace/context" => {
                let db = self.open_db();
                let packet = AgentContextPacket::assemble(
                    &self.workspace_root,
                    db.as_ref(),
                    None,
                    WorkerCapabilitySnapshot::default(),
                    Vec::new(),
                    &[],
                );
                Ok(vec![McpResourceContents {
                    uri: uri.to_string(),
                    mime_type: Some("text/markdown".to_string()),
                    text: Some(self.redact(&packet.to_prompt_markdown())),
                    blob: None,
                }])
            }
            _ => Err(McpError::new(
                McpErrorCode::MethodNotFound,
                format!("Resource '{uri}' not found"),
            )),
        }
    }

    async fn list_prompts(&self) -> Result<Vec<McpPromptDefinition>, McpError> {
        Ok(vec![McpPromptDefinition {
            name: "diagnose_run".to_string(),
            description: Some(
                "Inspect latest run manifest, watchdog alerts, and build lineage before acting."
                    .to_string(),
            ),
            arguments: Vec::new(),
        }])
    }
}
