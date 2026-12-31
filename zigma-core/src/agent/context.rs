//! Workspace, Git, Proto/Zig, and `ZirconDb` telemetry introspection + Context Packet builder.

use crate::db::{MetricPoint, RunRow, ZirconDb};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Bounded workspace file snippet included in a Context Packet.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FileSnippet {
    pub path: String,
    pub bytes_read: usize,
    pub truncated: bool,
    pub content: String,
}

/// A single bounded text/symbol search hit inside the workspace.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SearchHit {
    pub path: String,
    pub line: usize,
    pub snippet: String,
}

/// Git repository status snapshot.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct GitSnapshot {
    pub branch: String,
    pub status_short: Vec<String>,
    pub diff_stat: String,
    pub recent_commits: Vec<String>,
}

/// Summary of `proto/zgeneration.proto` RPCs and `zigma-core/zig/kernels.zig` exports.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct KeySpecsSnapshot {
    pub proto_rpcs: Vec<String>,
    pub zig_exports: Vec<String>,
}

/// Aggregated statistics over a live telemetry window.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct TelemetryWindowSummary {
    pub sample_count: usize,
    pub first_step: u64,
    pub latest_step: u64,
    pub latest_loss: Option<f64>,
    pub min_loss: Option<f64>,
    pub max_loss: Option<f64>,
    pub latest_val_loss: Option<f64>,
    pub latest_lr: f64,
    pub latest_grad_norm: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub avg_step_ms: Option<f64>,
    pub max_step_ms: Option<f64>,
    pub avg_rpc_ms: Option<f64>,
    pub latest_vram_gib: Option<f64>,
    pub non_finite_count: usize,
    pub non_finite_steps: Vec<u64>,
}

/// Worker capability and security configuration snapshot.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct WorkerCapabilitySnapshot {
    pub endpoint: Option<String>,
    pub reachable: bool,
    pub arch: Option<String>,
    pub native_bf16: Option<bool>,
    pub vram_mib: Option<u64>,
    pub free_vram_mib: Option<u64>,
    pub rpc_token_configured: bool,
    pub allowed_model_dir_configured: bool,
    /// Unix epoch milliseconds when this worker capability snapshot was probed.
    pub probed_at_ms: Option<i64>,
    pub notes: Vec<String>,
}

/// Structured Context Packet passed to interactive chat and watchdog loops.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AgentContextPacket {
    pub generated_at_ms: i64,
    pub workspace_root: String,
    pub active_run: Option<RunRow>,
    pub recent_runs: Vec<(RunRow, u64)>,
    pub telemetry_window: Vec<MetricPoint>,
    pub telemetry_summary: Option<TelemetryWindowSummary>,
    pub worker: WorkerCapabilitySnapshot,
    pub git: GitSnapshot,
    pub key_specs: KeySpecsSnapshot,
    pub recent_errors: Vec<String>,
    pub relevant_files: Vec<FileSnippet>,
}

/// Canonicalizes `rel_or_abs` and guarantees it stays within `workspace_root`.
///
/// - Resolves symlinks via `std::fs::canonicalize` so symlinks inside the workspace cannot escape.
/// - Handles non-existent target files cleanly by canonicalizing the nearest existing ancestor
///   directory and appending remaining normal path components (rejecting `..` traversal).
/// - Preserves exact case sensitivity on both case-sensitive APFS and Linux filesystems.
pub fn safe_workspace_path(workspace_root: &Path, rel_or_abs: &str) -> Result<PathBuf, String> {
    let trimmed = rel_or_abs.trim();
    if trimmed.is_empty() {
        return Err("Workspace path cannot be empty".into());
    }
    let root = std::fs::canonicalize(workspace_root)
        .map_err(|e| format!("Failed canonicalizing workspace root: {e}"))?;
    let raw_path = Path::new(trimmed);
    let candidate = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else {
        root.join(raw_path)
    };

    // Fast path: target exists on disk (resolves all symlinks directly)
    if let Ok(canon) = std::fs::canonicalize(&candidate) {
        if !canon.starts_with(&root) {
            return Err(format!(
                "Access denied: path '{rel_or_abs}' escapes workspace root"
            ));
        }
        return Ok(canon);
    }

    // Non-existent target: walk up to nearest existing ancestor, canonicalize it,
    // verify containment, and validate every remaining trailing component (no `..`).
    let mut existing_ancestor = candidate.as_path();
    let mut trailing: Vec<std::ffi::OsString> = Vec::new();
    while !existing_ancestor.exists() {
        match existing_ancestor.file_name() {
            Some(name) => {
                if name == ".." {
                    return Err(format!(
                        "Access denied: parent traversal '..' in non-existent path '{rel_or_abs}'"
                    ));
                }
                trailing.push(name.to_os_string());
            }
            None => {
                return Err(format!(
                    "Workspace path has no existing ancestor: '{rel_or_abs}'"
                ));
            }
        }
        existing_ancestor = existing_ancestor
            .parent()
            .ok_or_else(|| format!("Workspace path has no existing parent: '{rel_or_abs}'"))?;
    }

    let canon_ancestor = std::fs::canonicalize(existing_ancestor)
        .map_err(|e| format!("Failed canonicalizing ancestor of '{rel_or_abs}': {e}"))?;
    if !canon_ancestor.starts_with(&root) {
        return Err(format!(
            "Access denied: path '{rel_or_abs}' escapes workspace root"
        ));
    }

    // Also reject any raw `..` component anywhere in the original path when target doesn't exist
    if raw_path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(format!(
            "Access denied: parent traversal '..' in non-existent path '{rel_or_abs}'"
        ));
    }

    let mut resolved = canon_ancestor;
    for comp in trailing.into_iter().rev() {
        resolved.push(comp);
    }
    if !resolved.starts_with(&root) {
        return Err(format!(
            "Access denied: path '{rel_or_abs}' escapes workspace root"
        ));
    }
    Ok(resolved)
}

/// Safely reads up to `max_bytes` of a UTF-8 file inside `workspace_root`.
pub fn read_workspace_file(
    workspace_root: &Path,
    rel_path: &str,
    max_bytes: usize,
) -> Result<FileSnippet, String> {
    let canon = safe_workspace_path(workspace_root, rel_path)?;
    if !canon.is_file() {
        return Err(format!(
            "Workspace file not found or not a regular file: {}",
            canon.display()
        ));
    }
    use std::io::Read;
    let file = std::fs::File::open(&canon)
        .map_err(|e| format!("Failed opening {}: {e}", canon.display()))?;
    let mut raw = Vec::new();
    file.take(max_bytes.saturating_add(1) as u64)
        .read_to_end(&mut raw)
        .map_err(|e| format!("Failed reading {}: {e}", canon.display()))?;
    let truncated = raw.len() > max_bytes;
    let slice = if truncated {
        raw.get(..max_bytes).unwrap_or(&raw)
    } else {
        &raw
    };
    let content = String::from_utf8_lossy(slice).to_string();
    Ok(FileSnippet {
        path: rel_path.to_string(),
        bytes_read: slice.len(),
        truncated,
        content,
    })
}

/// Searches source files (`.rs`, `.zig`, `.proto`, `.toml`, `.md`) inside `workspace_root` for `query`.
pub fn search_workspace_text(
    workspace_root: &Path,
    query: &str,
    max_hits: usize,
) -> Result<Vec<SearchHit>, String> {
    let q = query.trim();
    if q.is_empty() {
        return Ok(Vec::new());
    }
    let root = std::fs::canonicalize(workspace_root)
        .map_err(|e| format!("Failed canonicalizing workspace root: {e}"))?;
    let q_lower = q.to_ascii_lowercase();
    let mut hits = Vec::new();
    search_dir_recursive(&root, &root, &q_lower, max_hits.max(1), 0, &mut hits);
    Ok(hits)
}

fn search_dir_recursive(
    root: &Path,
    dir: &Path,
    q_lower: &str,
    max_hits: usize,
    depth: usize,
    hits: &mut Vec<SearchHit>,
) {
    if depth > 6 || hits.len() >= max_hits {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        if hits.len() >= max_hits {
            break;
        }
        let path = entry.path();
        // Verify canonical path stays inside workspace root (blocks symlink escapes!)
        let Ok(canon) = std::fs::canonicalize(&path) else {
            continue;
        };
        if !canon.starts_with(root) {
            continue;
        }
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if path.is_dir() {
            if matches!(
                name_str.as_ref(),
                "target" | ".git" | ".zigma" | "node_modules" | "models" | "checkpoints" | "data"
            ) {
                continue;
            }
            search_dir_recursive(root, &path, q_lower, max_hits, depth + 1, hits);
        } else if path.is_file() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !matches!(ext.as_str(), "rs" | "zig" | "proto" | "toml" | "md") {
                continue;
            }
            if entry.metadata().map(|m| m.len()).unwrap_or(u64::MAX) > 512 * 1024 {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let rel = path
                .strip_prefix(root)
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| path.display().to_string());
            for (idx, line) in text.lines().enumerate() {
                if line.to_ascii_lowercase().contains(q_lower) {
                    hits.push(SearchHit {
                        path: rel.clone(),
                        line: idx + 1,
                        snippet: line.trim().chars().take(160).collect(),
                    });
                    if hits.len() >= max_hits {
                        break;
                    }
                }
            }
        }
    }
}

/// Collects a read-only Git status, diff stat, and recent commit log snapshot.
pub fn collect_git_snapshot(workspace_root: &Path) -> GitSnapshot {
    let run_git = |args: &[&str]| -> String {
        Command::new("git")
            .args(args)
            .current_dir(workspace_root)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default()
    };

    let branch = run_git(&["rev-parse", "--abbrev-ref", "HEAD"]);
    let status_short = run_git(&["status", "--short"])
        .lines()
        .take(40)
        .map(str::to_string)
        .collect();
    let diff_stat = run_git(&["diff", "--stat"]);
    let recent_commits = run_git(&["log", "-n", "5", "--oneline"])
        .lines()
        .map(str::to_string)
        .collect();

    GitSnapshot {
        branch,
        status_short,
        diff_stat,
        recent_commits,
    }
}

/// Inspects `proto/zgeneration.proto` RPC declarations and `zigma-core/zig/kernels.zig` export functions.
pub fn inspect_key_specs(workspace_root: &Path) -> KeySpecsSnapshot {
    let mut proto_rpcs = Vec::new();
    if let Ok(proto) = std::fs::read_to_string(workspace_root.join("proto/zgeneration.proto")) {
        for line in proto.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("rpc ") {
                proto_rpcs.push(trimmed.to_string());
            }
        }
    }

    let mut zig_exports = Vec::new();
    if let Ok(zig) = std::fs::read_to_string(workspace_root.join("zigma-core/zig/kernels.zig")) {
        for line in zig.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("pub export fn ") || trimmed.starts_with("export fn ") {
                zig_exports.push(trimmed.to_string());
            }
        }
    }

    KeySpecsSnapshot {
        proto_rpcs,
        zig_exports,
    }
}

/// Computes summary statistics over a non-empty `MetricPoint` window.
/// Safely excludes non-finite floats (`NaN` / `±Inf`) from JSON-serialized fields while
/// explicitly recording `non_finite_count` and `non_finite_steps`.
pub fn summarize_telemetry(points: &[MetricPoint]) -> Option<TelemetryWindowSummary> {
    let first = points.first()?;
    let latest = points.last()?;

    let mut min_loss = f64::INFINITY;
    let mut max_loss = f64::NEG_INFINITY;
    let mut latest_loss = None;
    let mut max_grad_norm: Option<f64> = None;
    let mut latest_grad_norm: Option<f64> = None;
    let mut sum_step_ms = 0.0f64;
    let mut step_ms_count = 0usize;
    let mut max_step_ms: Option<f64> = None;
    let mut sum_rpc_ms = 0.0f64;
    let mut rpc_ms_count = 0usize;
    let mut latest_val_loss = None;
    let mut latest_vram_gib = None;
    let mut non_finite_count = 0usize;
    let mut non_finite_steps = Vec::new();

    for p in points {
        let mut step_non_finite = false;
        if p.train_loss.is_finite() {
            latest_loss = Some(p.train_loss);
            if p.train_loss < min_loss {
                min_loss = p.train_loss;
            }
            if p.train_loss > max_loss {
                max_loss = p.train_loss;
            }
        } else {
            step_non_finite = true;
        }

        if p.grad_norm.is_finite() {
            if p.grad_norm > 0.0 {
                latest_grad_norm = Some(p.grad_norm);
                max_grad_norm = Some(max_grad_norm.map_or(p.grad_norm, |m| m.max(p.grad_norm)));
            }
        } else {
            step_non_finite = true;
        }

        if p.step_ms.is_finite() && p.step_ms > 0.0 {
            sum_step_ms += p.step_ms;
            step_ms_count += 1;
            max_step_ms = Some(max_step_ms.map_or(p.step_ms, |m| m.max(p.step_ms)));
        }

        if p.rpc_ms.is_finite() && p.rpc_ms > 0.0 {
            sum_rpc_ms += p.rpc_ms;
            rpc_ms_count += 1;
        }

        if let Some(v) = p.val_loss {
            if v.is_finite() {
                latest_val_loss = Some(v);
            } else {
                step_non_finite = true;
            }
        }
        if let Some(v) = p.vram_gib.filter(|v| v.is_finite()) {
            latest_vram_gib = Some(v);
        }

        if step_non_finite {
            non_finite_count += 1;
            if non_finite_steps.len() < 16 {
                non_finite_steps.push(p.step);
            }
        }
    }

    Some(TelemetryWindowSummary {
        sample_count: points.len(),
        first_step: first.step,
        latest_step: latest.step,
        latest_loss,
        min_loss: min_loss.is_finite().then_some(min_loss),
        max_loss: max_loss.is_finite().then_some(max_loss),
        latest_val_loss,
        latest_lr: if latest.lr.is_finite() {
            latest.lr
        } else {
            0.0
        },
        latest_grad_norm,
        max_grad_norm,
        avg_step_ms: (step_ms_count > 0).then(|| sum_step_ms / step_ms_count as f64),
        max_step_ms,
        avg_rpc_ms: (rpc_ms_count > 0).then(|| sum_rpc_ms / rpc_ms_count as f64),
        latest_vram_gib,
        non_finite_count,
        non_finite_steps,
    })
}

/// Parses the tail of a `.metrics.jsonl` file into `MetricPoint`s.
/// Safely skips truncated/mid-write trailing lines and handles sparse eval-only records
/// (where `train_loss` may be omitted) without injecting spurious `NaN`s.
pub fn read_metrics_jsonl_tail(path: &Path, max_lines: usize) -> Vec<MetricPoint> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    let start = lines.len().saturating_sub(max_lines.max(1));
    let mut out = Vec::new();
    for line in lines.get(start..).unwrap_or(&[]) {
        let trimmed = line.trim();
        // Fast-skip truncated / mid-write lines that don't close their JSON object
        if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
            continue;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            continue;
        };
        let Some(obj) = val.as_object() else {
            continue;
        };
        let parse_opt_f64 = |key: &str| -> Option<f64> {
            obj.get(key).and_then(|v| {
                v.as_f64().or_else(|| {
                    v.as_str()
                        .and_then(|s| match s.to_ascii_lowercase().as_str() {
                            "nan" => Some(f64::NAN),
                            "inf" | "+inf" | "infinity" => Some(f64::INFINITY),
                            "-inf" | "-infinity" => Some(f64::NEG_INFINITY),
                            _ => s.parse::<f64>().ok(),
                        })
                })
            })
        };

        let step = obj.get("step").and_then(|v| v.as_u64()).unwrap_or(0);
        let val_loss = parse_opt_f64("val_loss");
        let train_loss_opt = parse_opt_f64("train_loss").or_else(|| parse_opt_f64("loss"));
        // If this is a sparse eval-only line (no train_loss, has val_loss), carry forward
        // the previous finite train_loss or 0.0 instead of injecting a false NaN!
        let train_loss = match train_loss_opt {
            Some(v) => v,
            None if val_loss.is_some() => out
                .last()
                .map(|prev: &MetricPoint| prev.train_loss)
                .filter(|v| v.is_finite())
                .unwrap_or(0.0),
            None => continue,
        };
        let tokens_seen = obj.get("tokens_seen").and_then(|v| v.as_u64()).unwrap_or(0);
        let tok_per_sec = parse_opt_f64("tok_per_sec")
            .or_else(|| parse_opt_f64("tokens_per_sec"))
            .unwrap_or(0.0);
        let step_ms = parse_opt_f64("step_ms")
            .or_else(|| parse_opt_f64("step_time_ms"))
            .unwrap_or(0.0);
        let lr = parse_opt_f64("lr")
            .or_else(|| parse_opt_f64("learning_rate"))
            .unwrap_or(0.0);
        let grad_norm = parse_opt_f64("grad_norm").unwrap_or(0.0);
        let boundary_kib = parse_opt_f64("boundary_kib").unwrap_or(0.0);
        let rpc_ms = parse_opt_f64("rpc_ms").unwrap_or(0.0);
        let vram_gib = parse_opt_f64("vram_gib");
        out.push(MetricPoint {
            step,
            tokens_seen,
            train_loss,
            val_loss,
            tok_per_sec,
            step_ms,
            lr,
            grad_norm,
            boundary_kib,
            rpc_ms,
            vram_gib,
        });
    }
    out
}

impl AgentContextPacket {
    /// Assembles a structured Context Packet from `ZirconDb`, Git, workspace specs, worker status, and recent errors.
    pub fn assemble(
        workspace_root: &Path,
        db: Option<&ZirconDb>,
        active_run_id: Option<&str>,
        worker: WorkerCapabilitySnapshot,
        recent_errors: Vec<String>,
        relevant_file_paths: &[&str],
    ) -> Self {
        let mut recent_runs = Vec::new();
        let mut active_run = None;
        let mut telemetry_window = Vec::new();

        if let Some(db) = db {
            if let Ok(runs) = db.list_recent_runs(10) {
                if let Some(target_id) = active_run_id {
                    active_run = runs
                        .iter()
                        .find(|(r, _)| r.run_id == target_id)
                        .map(|(r, _)| r.clone());
                }
                if active_run.is_none() {
                    active_run = runs
                        .iter()
                        .find(|(r, _)| r.status == "running")
                        .or_else(|| runs.first())
                        .map(|(r, _)| r.clone());
                }
                recent_runs = runs;
            }
            if let Some(ref run) = active_run {
                if let Ok(metrics) = db.fetch_metrics_since(&run.run_id, 0) {
                    let start = metrics.len().saturating_sub(64);
                    telemetry_window = metrics.get(start..).unwrap_or(&[]).to_vec();
                }
            }
        }

        let telemetry_summary = summarize_telemetry(&telemetry_window);
        let git = collect_git_snapshot(workspace_root);
        let key_specs = inspect_key_specs(workspace_root);
        let mut relevant_files = Vec::new();
        for &rel in relevant_file_paths.iter().take(6) {
            if let Ok(snippet) = read_workspace_file(workspace_root, rel, 4096) {
                relevant_files.push(snippet);
            }
        }

        Self {
            generated_at_ms: crate::db::now_ms(),
            workspace_root: workspace_root.display().to_string(),
            active_run,
            recent_runs,
            telemetry_window,
            telemetry_summary,
            worker,
            git,
            key_specs,
            recent_errors,
            relevant_files,
        }
    }

    /// Renders a compact markdown summary suitable for injecting into an Agent chat turn or CLI report.
    pub fn to_prompt_markdown(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "### Zigma Context Packet (branch: `{}`)\n",
            if self.git.branch.is_empty() {
                "unknown"
            } else {
                &self.git.branch
            }
        ));
        if let Some(ref run) = self.active_run {
            out.push_str(&format!(
                "- **Active/Latest Run:** `{}` | preset=`{}` | status=`{}` | backend=`{}` | split=`{}` | max_steps={}\n",
                run.run_id, run.preset, run.status, run.backend, run.split_mode, run.max_steps
            ));
        }
        if let Some(ref sum) = self.telemetry_summary {
            let loss_str = sum
                .latest_loss
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "NON-FINITE".into());
            let min_str = sum
                .min_loss
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "n/a".into());
            let max_str = sum
                .max_loss
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "n/a".into());
            let grad_str = sum
                .latest_grad_norm
                .map(|v| format!("{v:.3}"))
                .unwrap_or_else(|| "n/a".into());
            let step_str = sum
                .avg_step_ms
                .map(|v| format!("{v:.1}ms"))
                .unwrap_or_else(|| "n/a".into());
            out.push_str(&format!(
                "- **Telemetry ({} pts, steps {}..{}):** loss={loss_str} (min {min_str}, max {max_str}) | grad_norm={grad_str} | lr={:.2e} | avg_step={step_str}",
                sum.sample_count, sum.first_step, sum.latest_step, sum.latest_lr
            ));
            if sum.non_finite_count > 0 {
                out.push_str(&format!(
                    " | **NON-FINITE: {} step(s) {:?}**",
                    sum.non_finite_count, sum.non_finite_steps
                ));
            }
            out.push('\n');
        }
        if let Some(ref ep) = self.worker.endpoint {
            let age_desc = match self.worker.probed_at_ms {
                Some(ts) => {
                    let age_s = (self.generated_at_ms - ts).max(0) / 1000;
                    format!("probed {age_s}s ago")
                }
                None => "unprobed".into(),
            };
            out.push_str(&format!(
                "- **Worker:** `{ep}` ({age_desc}) | reachable={} | arch={} | bf16={:?} | vram={:?} MiB | rpc_token={}\n",
                self.worker.reachable,
                self.worker.arch.as_deref().unwrap_or("unknown"),
                self.worker.native_bf16,
                self.worker.vram_mib,
                self.worker.rpc_token_configured
            ));
        }
        if !self.git.status_short.is_empty() {
            out.push_str(&format!(
                "- **Git dirty files:** {}\n",
                self.git.status_short.len()
            ));
        }
        if !self.recent_errors.is_empty() {
            out.push_str("- **Recent Errors:**\n");
            for err in self.recent_errors.iter().take(5) {
                out.push_str(&format!("  - {err}\n"));
            }
        }
        out
    }

    /// Serializes the Context Packet to strict valid JSON, sanitizing any non-finite floats
    /// (`NaN`/`±Inf`) in `telemetry_window` to `0.0` while preserving `telemetry_summary.non_finite_count`
    /// and `telemetry_summary.non_finite_steps` so downstream JSON parsers never choke on `NaN`.
    pub fn to_safe_json_pretty(&self) -> Result<String, String> {
        let mut sanitized = self.clone();
        for p in &mut sanitized.telemetry_window {
            if !p.train_loss.is_finite() {
                p.train_loss = 0.0;
            }
            if p.val_loss.is_some_and(|v| !v.is_finite()) {
                p.val_loss = None;
            }
            if !p.grad_norm.is_finite() {
                p.grad_norm = 0.0;
            }
            if !p.step_ms.is_finite() {
                p.step_ms = 0.0;
            }
            if !p.lr.is_finite() {
                p.lr = 0.0;
            }
            if !p.tok_per_sec.is_finite() {
                p.tok_per_sec = 0.0;
            }
            if !p.rpc_ms.is_finite() {
                p.rpc_ms = 0.0;
            }
            if !p.boundary_kib.is_finite() {
                p.boundary_kib = 0.0;
            }
            if p.vram_gib.is_some_and(|v| !v.is_finite()) {
                p.vram_gib = None;
            }
        }
        serde_json::to_string_pretty(&sanitized)
            .map_err(|e| format!("Failed serializing Context Packet JSON: {e}"))
    }
}
