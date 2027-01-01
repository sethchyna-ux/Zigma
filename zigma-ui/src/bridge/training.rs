use super::paths::{cli_path, resolve_workspace_path, workspace_root};
use super::security_probes::run_preflight_security_gate;
use super::{PlanLaunch, TrainingLaunch, UiEvent};
use crate::state::{AttachedProcess, DiscoveredRun};
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use zigma_core::compute::{
    GpuDevice, InterconnectLink, InterconnectTopology, InterconnectType, LoraAdapter,
    LoraApplyMode, ModelSpec, MultiGpuPlanner, SplitMode, WgpuEngine,
};
use zigma_core::db::ZirconDb;
use zigma_core::training::{discover_runs, is_pid_alive, TelemetryRecord};

pub(super) fn handle_load_latest_db_run(preset: String, tx: &mpsc::Sender<UiEvent>) {
    let Ok(db) = ZirconDb::open_default() else {
        let _ = tx.send(UiEvent::Error("Could not open .zigma/zircon.db".into()));
        return;
    };
    let Ok(rows) = db.list_recent_runs(50) else {
        return;
    };
    let Some((run, _)) = rows.into_iter().find(|(r, _)| r.preset == preset) else {
        let _ = tx.send(UiEvent::TrainingLine(format!(
            "[ZirconDb] No recorded runs for preset '{preset}'"
        )));
        return;
    };
    let Ok(points) = db.fetch_metrics_since(&run.run_id, 0) else {
        return;
    };
    if preset == "image_lora" {
        let curve: Vec<[f64; 2]> = points
            .into_iter()
            .map(|p| [p.step as f64, p.train_loss])
            .collect();
        let _ = tx.send(UiEvent::ImageLoraHistoryLoaded(curve));
    } else {
        let _ = tx.send(UiEvent::TelemetryBatch {
            run_id: run.run_id,
            points,
        });
    }
}

pub(super) fn handle_attach_external_run(
    run: DiscoveredRun,
    attached_slot: &Arc<Mutex<Option<AttachedProcess>>>,
    tx: &mpsc::Sender<UiEvent>,
) {
    let mut proc_state = AttachedProcess {
        pid: run.pid,
        run_id: run.run_id.clone(),
        is_external: true,
        cmdline: run.argv.clone(),
        log_offset: 0,
        last_seen_step: 0,
        telemetry_jsonl: run.telemetry_jsonl.clone(),
        db_path: run.db_path.clone(),
    };
    let db = ZirconDb::open_default().ok();
    if !poll_attached_run_db(&mut proc_state, db.as_ref(), tx) {
        tail_attached_run(&mut proc_state, tx);
    }
    if let Ok(mut guard) = attached_slot.lock() {
        *guard = Some(proc_state.clone());
    }
    let _ = tx.send(UiEvent::ExternalRunAttached(proc_state));
}

pub(super) fn handle_kill_all_cli_runs(
    child_slot: &Arc<Mutex<Option<Child>>>,
    attached_slot: &Arc<Mutex<Option<AttachedProcess>>>,
    tx: &mpsc::Sender<UiEvent>,
) {
    if let Ok(mut slot) = child_slot.lock() {
        if let Some(mut child) = slot.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    let db = ZirconDb::open_default().ok();
    let runs = scan_all_external_runs(db.as_ref());
    for run in &runs {
        if run.is_alive {
            #[cfg(unix)]
            {
                let _ = super::send_unix_signal(run.pid, libc::SIGTERM);
            }
        }
    }
    if let Ok(mut guard) = attached_slot.lock() {
        if let Some(attached) = guard.take() {
            #[cfg(unix)]
            {
                let _ = super::send_unix_signal(attached.pid, libc::SIGTERM);
            }
        }
    }
    let _ = tx.send(UiEvent::ExternalRunDetached);
    let _ = tx.send(UiEvent::TrainingFinished("Killed by user".into()));
    let _ = tx.send(UiEvent::ExternalRunsUpdated(scan_all_external_runs(
        db.as_ref(),
    )));
}

pub(super) fn handle_flush_stale_runs(
    attached_slot: &Arc<Mutex<Option<AttachedProcess>>>,
    tx: &mpsc::Sender<UiEvent>,
) {
    let db = ZirconDb::open_default().ok();
    let live_runs = scan_all_external_runs(db.as_ref());
    if let Ok(mut guard) = attached_slot.lock() {
        if guard
            .as_ref()
            .is_some_and(|proc_state| !is_pid_alive(proc_state.pid))
        {
            *guard = None;
            let _ = tx.send(UiEvent::ExternalRunDetached);
        }
    }
    let _ = tx.send(UiEvent::ExternalRunsUpdated(live_runs));
}

pub(super) fn handle_start_training(
    mut launch: Box<TrainingLaunch>,
    preflight_gate: bool,
    tx: mpsc::Sender<UiEvent>,
    child_slot: Arc<Mutex<Option<Child>>>,
) {
    if preflight_gate {
        match run_preflight_security_gate(&launch, &tx) {
            Ok(verified_hash) => {
                if launch.expected_data_sha256.is_none() {
                    launch.expected_data_sha256 = verified_hash;
                }
            }
            Err(reason) => {
                let _ = tx.send(UiEvent::Error(reason.clone()));
                let _ = tx.send(UiEvent::TrainingFinished(reason));
                return;
            }
        }
    }
    run_cli(*launch, tx, child_slot);
}

pub(super) fn handle_load_plan(path: PathBuf, tx: &mpsc::Sender<UiEvent>) {
    if path.as_os_str().is_empty() {
        let _ = tx.send(UiEvent::Error(
            "Select or enter a plan JSON path first.".into(),
        ));
    } else {
        let resolved = if path.is_file() {
            path
        } else {
            resolve_workspace_path(&path)
        };
        match std::fs::read(&resolved) {
            Ok(bytes) => {
                if let Ok(plan) =
                    serde_json::from_slice::<zigma_core::compute::MultiGpuExecutionPlan>(&bytes)
                {
                    let _ = tx.send(UiEvent::Planner {
                        report: format!(
                            "Loaded executable plan from {}\n\n{}",
                            resolved.display(),
                            plan
                        ),
                        plan: Box::new(Some(plan)),
                        source_path: Some(resolved),
                    });
                } else if let Ok(input) =
                    serde_json::from_slice::<zigma_core::compute::PlanningInput>(&bytes)
                {
                    match input.to_execution_plan() {
                        Ok(plan) => {
                            let _ = tx.send(UiEvent::Planner {
                                report: format!(
                                    "Generated executable plan from planning specification {}\n\n{}",
                                    resolved.display(),
                                    plan
                                ),
                                plan: Box::new(Some(plan)),
                                source_path: Some(resolved),
                            });
                        }
                        Err(plan_err) => {
                            let _ = tx.send(UiEvent::Error(format!(
                                "compute plan from {}: {plan_err}",
                                resolved.display()
                            )));
                        }
                    }
                } else {
                    let serde_err = serde_json::from_slice::<
                        zigma_core::compute::MultiGpuExecutionPlan,
                    >(&bytes)
                    .err()
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "unknown syntax error".into());
                    let _ = tx.send(UiEvent::Error(format!(
                        "load planner JSON {}: {serde_err} (generate a plan first with '▶ Run live planner & save')",
                        resolved.display()
                    )));
                }
            }
            Err(error) => {
                let _ = tx.send(UiEvent::Error(format!(
                    "read planner JSON {}: {error}",
                    resolved.display()
                )));
            }
        }
    }
}

pub(super) fn handle_save_plan(
    path: PathBuf,
    plan: Box<zigma_core::compute::MultiGpuExecutionPlan>,
    tx: &mpsc::Sender<UiEvent>,
) {
    if path.as_os_str().is_empty() {
        let _ = tx.send(UiEvent::Error(
            "Select or enter a destination plan JSON path first.".into(),
        ));
    } else {
        let resolved = resolve_workspace_path(&path);
        let write_res = serde_json::to_vec_pretty(&plan)
            .map_err(|e| e.to_string())
            .and_then(|bytes| {
                if let Some(parent) = resolved.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                }
                std::fs::write(&resolved, bytes).map_err(|e| e.to_string())
            });
        match write_res {
            Ok(()) => {
                let _ = tx.send(UiEvent::Planner {
                    report: format!(
                        "Executable plan saved to {}\n\n{}",
                        resolved.display(),
                        plan
                    ),
                    plan: Box::new(Some(*plan)),
                    source_path: Some(resolved),
                });
            }
            Err(error) => {
                let _ = tx.send(UiEvent::Error(format!(
                    "save planner JSON {}: {error}",
                    resolved.display()
                )));
            }
        }
    }
}

pub(super) fn external_run_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(env_dir) = std::env::var_os("ZIGMA_RUN_DIR") {
        if !env_dir.is_empty() {
            dirs.push(PathBuf::from(env_dir));
        }
    }
    dirs.push(PathBuf::from(".zigma/runs"));
    dirs.push(PathBuf::from("runs"));
    if let Some(ws) = std::env::var_os("ZIGMA_WORKSPACE_DIR") {
        if !ws.is_empty() {
            let ws_path = PathBuf::from(ws);
            dirs.push(ws_path.join(".zigma/runs"));
            dirs.push(ws_path.join("runs"));
        }
    }
    let ws_root = workspace_root();
    dirs.push(ws_root.join(".zigma/runs"));
    dirs.push(ws_root.join("runs"));
    for env_var in ["HOME", "USERPROFILE"] {
        if let Some(home) = std::env::var_os(env_var) {
            if !home.is_empty() {
                let home_path = PathBuf::from(home);
                dirs.push(home_path.join("Zigma/.zigma/runs"));
                dirs.push(home_path.join("Zigma/runs"));
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    dirs.retain(|d| {
        if !d.is_dir() {
            return false;
        }
        let canon = std::fs::canonicalize(d).unwrap_or_else(|_| d.clone());
        seen.insert(canon)
    });
    dirs
}

pub(super) fn external_db_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    paths.push(ZirconDb::default_db_path());
    paths.push(PathBuf::from(".zigma/zircon.db"));
    if let Some(ws) = std::env::var_os("ZIGMA_WORKSPACE_DIR") {
        paths.push(PathBuf::from(ws).join(".zigma/zircon.db"));
    }
    if let Some(home) = std::env::var_os("HOME") {
        paths.push(PathBuf::from(home).join("Zigma/.zigma/zircon.db"));
    }
    let mut seen = std::collections::HashSet::new();
    paths.retain(|path| {
        if !path.is_file() {
            return false;
        }
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
        seen.insert(canon)
    });
    paths
}

pub(super) fn scan_all_external_runs(persistent_db: Option<&ZirconDb>) -> Vec<DiscoveredRun> {
    let mut seen_run_ids = std::collections::HashSet::new();
    let mut discovered = Vec::new();

    for db_path in external_db_paths() {
        let same_as_persistent = persistent_db.is_some_and(|db| {
            std::fs::canonicalize(db.path()).ok() == std::fs::canonicalize(&db_path).ok()
        });
        let opened;
        let db_ref = if same_as_persistent {
            persistent_db
        } else {
            opened = ZirconDb::open(&db_path).ok();
            opened.as_ref()
        };
        let Some(db) = db_ref else {
            continue;
        };
        let Ok(rows) = db.list_recent_runs(25) else {
            continue;
        };
        for (row, latest_step) in rows {
            let alive = is_pid_alive(row.pid);
            if !alive {
                if row.status == "running" || row.status == "starting" {
                    let _ = db.update_run_status(&row.run_id, "stopped");
                }
                let sock = format!("/tmp/zigma_ctrl_{}.sock", row.pid);
                let _ = std::fs::remove_file(&sock);
                continue;
            }
            if !seen_run_ids.insert(row.run_id.clone()) {
                continue;
            }
            let argv: Vec<String> = serde_json::from_str(&row.argv_json).unwrap_or_default();
            discovered.push(DiscoveredRun {
                manifest_path: db_path.clone(),
                pid: row.pid,
                run_id: row.run_id,
                started_at_unix_ms: row.started_at_ms.max(0) as u64,
                argv,
                checkpoint_dir: row.checkpoint_dir,
                plan_path: row.plan_path,
                telemetry_jsonl: PathBuf::new(),
                control_sock: format!("/tmp/zigma_ctrl_{}.sock", row.pid),
                status: row.status,
                max_steps: row.max_steps as usize,
                current_step: latest_step as usize,
                is_alive: true,
                db_path: Some(db_path.clone()),
                failure_reason: None,
                recovery_checkpoint: None,
            });
        }
    }

    for run in scan_external_runs() {
        if !run.is_alive && run.status != "Tripped" && run.status != "Aborted" {
            let _ = std::fs::remove_file(&run.manifest_path);
            let _ = std::fs::remove_file(&run.control_sock);
            continue;
        }
        if !run.is_alive {
            let _ = std::fs::remove_file(&run.control_sock);
        }
        if seen_run_ids.insert(run.run_id.clone()) {
            discovered.push(run);
        }
    }

    discovered.sort_by(|left, right| {
        right
            .is_alive
            .cmp(&left.is_alive)
            .then_with(|| right.started_at_unix_ms.cmp(&left.started_at_unix_ms))
    });
    discovered
}

pub(super) fn poll_attached_run_db(
    proc_state: &mut AttachedProcess,
    persistent_db: Option<&ZirconDb>,
    tx: &mpsc::Sender<UiEvent>,
) -> bool {
    let Some(ref db_path) = proc_state.db_path else {
        return false;
    };
    let same_as_persistent = persistent_db.is_some_and(|db| {
        std::fs::canonicalize(db.path()).ok() == std::fs::canonicalize(db_path).ok()
    });
    let opened;
    let db_ref = if same_as_persistent {
        persistent_db
    } else {
        opened = ZirconDb::open(db_path).ok();
        opened.as_ref()
    };
    let Some(db) = db_ref else {
        return true;
    };
    if let Ok(points) = db.fetch_metrics_since(&proc_state.run_id, proc_state.last_seen_step) {
        if let Some(last) = points.last() {
            proc_state.last_seen_step = last.step;
        }
        if !points.is_empty() {
            let _ = tx.send(UiEvent::TelemetryBatch {
                run_id: proc_state.run_id.clone(),
                points,
            });
        }
    }
    true
}

pub(super) fn scan_external_runs() -> Vec<DiscoveredRun> {
    let mut runs: Vec<DiscoveredRun> = discover_runs(&external_run_dirs())
        .into_iter()
        .map(|(manifest_path, manifest, is_alive)| DiscoveredRun {
            manifest_path,
            pid: manifest.pid,
            run_id: manifest.run_id,
            started_at_unix_ms: manifest.started_at_unix_ms,
            argv: manifest.argv,
            checkpoint_dir: manifest.checkpoint_dir,
            plan_path: manifest.plan_path,
            telemetry_jsonl: PathBuf::from(manifest.telemetry_jsonl),
            control_sock: manifest.control_sock,
            status: manifest.status,
            max_steps: manifest.max_steps,
            current_step: manifest.current_step,
            is_alive,
            db_path: None,
            failure_reason: manifest.failure_reason,
            recovery_checkpoint: manifest.recovery_checkpoint,
        })
        .collect();

    // Also discover Scratch DiT runs that emit `.zigma/runs/scratch_dit_<pid>.metrics.jsonl`.
    for dir in external_run_dirs() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some(rest) = name
                .strip_prefix("scratch_dit_")
                .and_then(|s| s.strip_suffix(".metrics.jsonl"))
            else {
                continue;
            };
            let Ok(pid) = rest.parse::<u32>() else {
                continue;
            };
            if runs.iter().any(|r| r.pid == pid) {
                continue;
            }
            let is_alive = is_pid_alive(pid);
            let mut current_step = 0usize;
            let mut max_steps = 0usize;
            let mut started_at_unix_ms = 0u64;
            if let Ok(raw) = std::fs::read_to_string(&path) {
                if let Some(last) = raw.lines().rev().find(|l| !l.trim().is_empty()) {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(last) {
                        current_step = v.get("step").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                        max_steps =
                            v.get("max_steps").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                        started_at_unix_ms =
                            v.get("timestamp_ms").and_then(|x| x.as_u64()).unwrap_or(0);
                    }
                }
            }
            let status = if is_alive {
                "running".to_string()
            } else if max_steps > 0 && current_step >= max_steps {
                "completed".to_string()
            } else {
                "exited".to_string()
            };
            runs.push(DiscoveredRun {
                manifest_path: path.clone(),
                pid,
                run_id: format!("scratch_dit_{pid}"),
                started_at_unix_ms,
                argv: vec!["zigma-cli --train-image-scratch".into()],
                checkpoint_dir: "checkpoints/zigma_image_scratch_v1_resumed3".into(),
                plan_path: None,
                telemetry_jsonl: path,
                control_sock: String::new(),
                status,
                max_steps,
                current_step,
                is_alive,
                db_path: None,
                failure_reason: None,
                recovery_checkpoint: None,
            });
        }
    }

    runs
}

pub(super) fn tail_attached_run(proc_state: &mut AttachedProcess, tx: &mpsc::Sender<UiEvent>) {
    let Ok(file) = std::fs::File::open(&proc_state.telemetry_jsonl) else {
        return;
    };
    let Ok(metadata) = file.metadata() else {
        return;
    };
    if metadata.len() < proc_state.log_offset {
        proc_state.log_offset = 0;
    }
    let mut reader = BufReader::new(file);
    if reader.seek(SeekFrom::Start(proc_state.log_offset)).is_err() {
        return;
    }
    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(bytes) => {
                if !line.ends_with('\n') {
                    // Wait for newline flush on partial writes.
                    break;
                }
                proc_state.log_offset = proc_state.log_offset.saturating_add(bytes as u64);
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(record) = serde_json::from_str::<TelemetryRecord>(trimmed) {
                    let _ = tx.send(UiEvent::TelemetryStep(record));
                }
            }
            Err(_) => break,
        }
    }
}

pub(super) fn signal_external_pause(pid: u32) -> Result<(), String> {
    #[cfg(unix)]
    {
        let _ = super::validate_signal_pid(pid)?;
        if !is_pid_alive(pid) {
            return Err("process is no longer running".into());
        }
        super::send_unix_signal(pid, libc::SIGINT)
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        Err("signal forwarding is only supported on Unix hosts".into())
    }
}

pub(super) fn run_planner(req: PlanLaunch, tx: mpsc::Sender<UiEvent>) {
    std::thread::spawn(move || {
        let adapters = pollster::block_on(WgpuEngine::adapter_names());
        let coordinator_name = adapters
            .first()
            .cloned()
            .unwrap_or_else(|| "Local Coordinator GPU".to_string());
        if req.worker_adapter.trim().is_empty() {
            let _ = tx.send(UiEvent::Error(
                "planner: worker adapter identity is required".into(),
            ));
            return;
        }
        if req.heads == 0
            || req.kv_heads == 0
            || req.kv_heads > req.heads
            || !req.hidden.is_multiple_of(req.heads)
            || req.vocab_size == 0
        {
            let _ = tx.send(UiEvent::Error(format!(
                "invalid planner geometry: heads={} kv_heads={} hidden={} vocab_size={}",
                req.heads, req.kv_heads, req.hidden, req.vocab_size
            )));
            return;
        }
        let mib = 1024 * 1024;
        let coord_unified = cfg!(target_os = "macos")
            || coordinator_name.to_ascii_lowercase().contains("apple");
        let worker_unified = req.worker_adapter.to_ascii_lowercase().contains("apple")
            || req.worker_adapter.to_ascii_lowercase().contains("unified");
        let devices = vec![
            GpuDevice::new(
                0,
                &coordinator_name,
                req.coordinator_vram_mib.saturating_mul(mib),
                req.coordinator_free_mib.saturating_mul(mib),
            )
            .with_unified_memory(coord_unified),
            GpuDevice::new(
                1,
                req.worker_adapter,
                req.worker_vram_mib.saturating_mul(mib),
                req.worker_free_mib.saturating_mul(mib),
            )
            .with_unified_memory(worker_unified),
        ];
        // Token embeddings + LM head + final RMSNorm (in FP32 = 4 bytes/param).
        let lm_head_bytes = (req.vocab_size as u64)
            .saturating_mul(req.hidden as u64)
            .saturating_mul(4);
        let non_layer_weights_bytes = ((2u64
            .saturating_mul(req.vocab_size as u64)
            .saturating_mul(req.hidden as u64))
        .saturating_add(req.hidden as u64))
        .saturating_mul(4);
        let spec = ModelSpec::new_transformer(
            req.model,
            req.layers,
            req.hidden,
            req.ff,
            req.heads,
            req.kv_heads,
            4.0,
            non_layer_weights_bytes,
        )
        .with_vocab_size(req.vocab_size)
        .with_lm_head_bytes(lm_head_bytes)
        .with_workload(zigma_core::compute::WorkloadProfile::training_adamw_fp32(
            false,
            2,
            req.lora_rank > 0,
        ));
        let mut topology =
            InterconnectTopology::homogeneous_mesh(&[0, 1], InterconnectType::HostBridge);
        let link = InterconnectLink::new(0, 1, InterconnectType::HostBridge)
            .with_bandwidth(req.link_bandwidth_gbps)
            .with_latency_us(req.link_latency_us)
            .with_p2p(req.link_p2p);
        topology.insert_link(link);
        topology.insert_link(
            InterconnectLink::new(1, 0, InterconnectType::HostBridge)
                .with_bandwidth(req.link_bandwidth_gbps)
                .with_latency_us(req.link_latency_us)
                .with_p2p(req.link_p2p),
        );
        let lora_adapter = (req.lora_rank > 0).then(|| {
            LoraAdapter::new(
                "zircon-planner-lora",
                req.lora_rank,
                req.lora_alpha,
                req.lora_targets
                    .split(',')
                    .map(str::trim)
                    .filter(|target| !target.is_empty())
                    .map(str::to_owned)
                    .collect(),
            )
        });
        let requested_lora_mode = match req.lora_mode.as_str() {
            "immediately" => Some(LoraApplyMode::Immediately),
            "runtime" => Some(LoraApplyMode::Runtime),
            _ => None,
        };
        let tensor_split_slice = req.tensor_split.as_deref();
        let stage_split_layer = if req.split_mode == SplitMode::Layer {
            req.stage_split_layer
        } else {
            None
        };
        match MultiGpuPlanner::plan_with_layer_split(
            req.split_mode,
            &devices,
            &topology,
            &spec,
            req.batch,
            req.seq,
            tensor_split_slice,
            lora_adapter.as_ref(),
            requested_lora_mode,
            stage_split_layer,
        ) {
            Ok(plan) => {
                let mut report = plan.to_string();
                let mut saved_path: Option<PathBuf> = None;
                let mut save_error: Option<String> = None;
                if let Some(raw_path) = req.output {
                    let resolved = resolve_workspace_path(&raw_path);
                    let write_res = serde_json::to_vec_pretty(&plan)
                        .map_err(|error| error.to_string())
                        .and_then(|bytes| {
                            if let Some(parent) = resolved.parent() {
                                if !parent.as_os_str().is_empty() {
                                    std::fs::create_dir_all(parent)
                                        .map_err(|error| error.to_string())?;
                                }
                            }
                            std::fs::write(&resolved, bytes).map_err(|error| error.to_string())
                        });
                    match write_res {
                        Ok(()) => {
                            report.push_str(&format!(
                                "\n\nExecutable plan saved to {}",
                                resolved.display()
                            ));
                            saved_path = Some(resolved);
                        }
                        Err(error) => {
                            report.push_str(&format!(
                                "\n\nFailed to save executable plan to {}: {error}",
                                resolved.display()
                            ));
                            save_error =
                                Some(format!("save planner JSON {}: {error}", resolved.display()));
                        }
                    }
                }
                if let Some(err) = save_error {
                    let _ = tx.send(UiEvent::Error(err));
                }
                let _ = tx.send(UiEvent::Planner {
                    report,
                    plan: Box::new(Some(plan)),
                    source_path: saved_path,
                });
            }
            Err(error) => {
                let _ = tx.send(UiEvent::Error(format!("planner: {error}")));
            }
        }
    });
}

pub(super) fn request_graceful_pause(child: &mut Child) {
    #[cfg(unix)]
    {
        // zigma-cli traps SIGINT and commits an atomic checkpoint before exit.
        let _ = super::send_unix_signal(child.id(), libc::SIGINT);
    }
    #[cfg(not(unix))]
    {
        let _ = child.kill();
    }
}

pub(super) fn run_cli(
    launch: TrainingLaunch,
    tx: mpsc::Sender<UiEvent>,
    child_slot: Arc<Mutex<Option<Child>>>,
) {
    let ws = workspace_root();
    let cli = cli_path();
    let mut command = Command::new(&cli);
    command.current_dir(&ws);
    crate::rpc_token::apply_to_command(&mut command);
    if launch.training_mode == "vlm" {
        command.arg("--train-vision");
        if let Some(ref vdata) = launch.vision_data {
            command.arg("--vision-data").arg(vdata);
        }
        if let Some(ref val_vdata) = launch.val_vision_data {
            command.arg("--val-vision-data").arg(val_vdata);
        }
        if let Some(ref vckpt) = launch.vision_checkpoint {
            command.arg("--vision-checkpoint").arg(vckpt);
        }
        if let Some(ref clip_path) = launch.clip_vision_model {
            command.arg("--clip-vision-model").arg(clip_path);
        }
        if launch.freeze_llm {
            command.arg("--freeze-llm");
        }
        if let Some(vlr) = launch.vision_lr {
            command.arg("--vision-lr").arg(format!("{vlr}"));
        }
        if let Some(llr) = launch.llm_lr {
            command.arg("--llm-lr").arg(format!("{llr}"));
        }
        command
            .arg("--vision-image-size")
            .arg(launch.vision_image_size.to_string())
            .arg("--vision-patch-size")
            .arg(launch.vision_patch_size.to_string())
            .arg("--vision-dim")
            .arg(launch.vision_dim.to_string())
            .arg("--vision-layers")
            .arg(launch.vision_layers.to_string())
            .arg("--vision-heads")
            .arg(launch.vision_heads.to_string());
    } else {
        command.arg("--train");
        if let Some(data) = launch.data {
            command.arg("--data").arg(data);
        }
        if let Some(val_data) = launch.val_data {
            command.arg("--val-data").arg(val_data);
        }
    }
    command
        .arg("--training-backend")
        .arg(&launch.backend)
        .arg("--tokenizer")
        .arg(&launch.tokenizer)
        .arg("--split-mode")
        .arg(&launch.split_mode);
    if launch.resume.is_none() {
        command.arg("--model-size").arg(&launch.model_size);
    }
    if let Some(stage_split) = launch.stage_split_layer {
        command
            .arg("--stage-split-layer")
            .arg(stage_split.to_string());
    }
    if let Some(ref tensor_split) = launch.tensor_split {
        command.arg("--tensor-split").arg(tensor_split);
    }
    command
        .arg("--seq-len")
        .arg(launch.seq_len.to_string())
        .arg("--batch-size")
        .arg(launch.batch_size.to_string())
        .arg("--micro-batches")
        .arg(launch.micro_batches.to_string())
        .arg("--learning-rate")
        .arg(format!("{}", launch.learning_rate))
        .arg("--grad-clip")
        .arg(format!("{}", launch.grad_clip))
        .arg("--eval-interval")
        .arg(launch.eval_interval.to_string())
        .arg("--eval-steps")
        .arg(launch.eval_steps.to_string())
        .arg("--steps")
        .arg(launch.steps.to_string())
        .arg("--checkpoint-interval")
        .arg(launch.interval.to_string())
        .arg("--keep-checkpoints")
        .arg(launch.keep.to_string())
        .arg("--checkpoint-dir")
        .arg(&launch.checkpoint_dir)
        .arg("--seed")
        .arg(launch.seed.to_string());
    if launch.resume.is_some() && launch.allow_resume_overrides {
        command.arg("--allow-resume-overrides");
    }
    if launch.tokenizer == "byte-patch" {
        command
            .arg("--patch-layout")
            .arg(&launch.patch_layout)
            .arg("--patch-stride")
            .arg(launch.patch_stride.to_string())
            .arg("--patch-utf8-safe")
            .arg(launch.patch_utf8_safe.to_string())
            .arg("--denoise")
            .arg(&launch.denoise_mode)
            .arg("--denoise-mask-ratio")
            .arg(launch.denoise_mask_ratio.to_string())
            .arg("--denoise-swap-prob")
            .arg(launch.denoise_swap_prob.to_string())
            .arg("--denoise-drop-prob")
            .arg(launch.denoise_drop_prob.to_string())
            .arg("--denoise-typo-prob")
            .arg(launch.denoise_typo_prob.to_string())
            .arg("--denoise-latent-sigma")
            .arg(launch.denoise_latent_sigma.to_string())
            .arg("--denoise-latent-dropout")
            .arg(launch.denoise_latent_dropout.to_string());
    }
    if launch.loss_spike_multiplier > 0.0 {
        command
            .arg("--loss-spike-multiplier")
            .arg(launch.loss_spike_multiplier.to_string());
    }
    if !launch.auto_snapshot_on_failure {
        command.arg("--no-auto-snapshot-on-failure");
    }
    let effective_vocab_size = if launch.resume.is_none() {
        if let Some(ref tok_path) = launch.tokenizer_path {
            let cfg = zigma_core::training::TokenizerConfig::new(
                zigma_core::training::TokenizerKind::Auto,
                Some(tok_path.clone()),
            );
            match zigma_core::training::ModularTokenizer::load(cfg) {
                Ok(tok) => {
                    let actual = zigma_core::training::Tokenizer::vocab_size(&tok);
                    if actual > 0 && actual != launch.vocab_size {
                        let _ = tx.send(UiEvent::TrainingLine(format!(
                            "[ZIGMA GUARDRAIL] Auto-synced vocab_size {} -> {} to match {}",
                            launch.vocab_size,
                            actual,
                            tok_path.display()
                        )));
                        actual
                    } else {
                        launch.vocab_size
                    }
                }
                Err(_) => launch.vocab_size,
            }
        } else {
            launch.vocab_size
        }
    } else {
        launch.vocab_size
    };
    if launch.resume.is_none() {
        command
            .arg("--d-model")
            .arg(launch.d_model.to_string())
            .arg("--num-layers")
            .arg(launch.layers.to_string())
            .arg("--num-heads")
            .arg(launch.heads.to_string())
            .arg("--d-ff")
            .arg(launch.d_ff.to_string())
            .arg("--vocab-size")
            .arg(effective_vocab_size.to_string());
    }
    if let Some(tokenizer_path) = launch.tokenizer_path {
        command.arg("--tokenizer-path").arg(tokenizer_path);
    }
    let ckpt_mode = match launch.gradient_checkpointing.trim() {
        "on" => "on",
        "off" => "off",
        _ => "auto",
    };
    let amp_mode = match launch.amp.trim() {
        "fp16" => "fp16",
        _ => "fp32",
    };
    let worker_backend = match launch.worker_backend.trim() {
        "native-cuda" => "native-cuda",
        "metal" => "metal",
        "wgpu" => "wgpu",
        "cuda" => "cuda",
        "cpu" => "cpu",
        _ => "auto",
    };
    command
        .arg("--gradient-checkpointing")
        .arg(ckpt_mode)
        .arg("--amp")
        .arg(amp_mode)
        .arg("--worker-backend")
        .arg(worker_backend);
    if let Some(expected_sha) = launch.expected_data_sha256 {
        command.arg("--expected-data-sha256").arg(expected_sha);
    }
    if let Some(plan) = launch.execution_plan {
        command.arg("--from-plan").arg(plan);
    }
    if launch.resume.is_none() {
        if let Some(lora_patches) = launch.lora_patches {
            command.arg("--lora-patches").arg(lora_patches);
        }
    }
    if let Some(worker) = launch.worker {
        let boundary_dtype = match launch.boundary_dtype.trim() {
            "f32" => "f32",
            "fp16" | "f16" => "fp16",
            "int8" | "q8" => "int8",
            _ => "bf16",
        };
        command
            .arg("--arch-worker")
            .arg(worker)
            .arg("--boundary-dtype")
            .arg(boundary_dtype);
    }
    if let Some(resume) = launch.resume {
        command.arg("--resume").arg(resume);
    }
    if let Some(warm_start) = launch.warm_start {
        command.arg("--warm-start").arg(warm_start);
    }
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    match command.spawn() {
        Ok(mut child) => {
            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            if let Ok(mut slot) = child_slot.lock() {
                *slot = Some(child);
            }
            let stderr_tx = tx.clone();
            let stderr_handle = stderr.map(|pipe| {
                std::thread::spawn(move || -> Vec<String> {
                    let mut tail = std::collections::VecDeque::with_capacity(10);
                    for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                        if tail.len() == 10 {
                            tail.pop_front();
                        }
                        tail.push_back(line.clone());
                        let _ = stderr_tx.send(UiEvent::TrainingLine(format!("[stderr] {line}")));
                    }
                    tail.into_iter().collect()
                })
            });
            if let Some(stdout) = stdout {
                for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                    let _ = tx.send(UiEvent::TrainingLine(line));
                }
            }
            let stderr_tail = stderr_handle
                .and_then(|handle| handle.join().ok())
                .unwrap_or_default();
            let status = if let Ok(mut slot) = child_slot.lock() {
                slot.take().and_then(|mut child| child.wait().ok())
            } else {
                None
            };
            if let Some(exit) = status {
                if !exit.success() {
                    let detail = if stderr_tail.is_empty() {
                        format!("training process exited with {exit}")
                    } else {
                        format!(
                            "training process exited with {exit}: {}",
                            stderr_tail.join(" | ")
                        )
                    };
                    let _ = tx.send(UiEvent::Error(detail));
                }
            }
            let _ = tx.send(UiEvent::TrainingFinished(
                status
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "training ended".into()),
            ));
        }
        Err(error) => {
            let _ = tx.send(UiEvent::Error(format!(
                "start training (cli: '{}', dir: '{}'): {error}",
                cli.display(),
                ws.display()
            )));
            let _ = tx.send(UiEvent::TrainingFinished("failed to spawn".into()));
        }
    }
}
