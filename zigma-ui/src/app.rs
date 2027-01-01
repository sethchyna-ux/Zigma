use crate::bridge::{Bridge, BridgeCommand, UiEvent};
use crate::profiles::{draw_global_profile_bar, AppProfileStore};
use crate::state::{DiscoveredRun, PersistedWorkspaceState, UiState, View};
use crate::theme::{self, palette};
use crate::ui_kit::{self, CardTone};
use crate::views;
use eframe::egui::{self, Margin, RichText, Stroke};
use std::path::PathBuf;

/// Fast, allocation-free content fingerprint `(len, fnv1a_hash)` for UI image/shader buffers.
/// Avoids `(Vec::as_ptr(), len)` pointer-reuse ABA cache collisions when buffers are replaced.
pub(crate) fn bytes_fingerprint(bytes: &[u8]) -> (usize, u64) {
    let len = bytes.len();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325 ^ (len as u64);
    let mix = |h: &mut u64, slice: &[u8]| {
        for &b in slice {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    if len <= 1024 {
        mix(&mut hash, bytes);
    } else {
        mix(&mut hash, &bytes[..256]);
        mix(&mut hash, &bytes[len - 256..]);
        let stride = ((len - 512) / 64).max(8);
        let mut pos = 256;
        while pos + 8 <= len - 256 {
            mix(&mut hash, &bytes[pos..pos + 8]);
            pos += stride;
        }
    }
    (len, hash)
}

pub struct ZigmaApp {
    pub state: UiState,
    pub bridge: Bridge,
    pub profile_store: AppProfileStore,
    pub selected_discovered_run_idx: usize,
    pub logo_texture: Option<egui::TextureHandle>,
    pub studio_preview_texture: Option<egui::TextureHandle>,
    studio_preview_loaded_key: Option<(usize, u64)>,
    studio_prev_split_texture: Option<egui::TextureHandle>,
    studio_prev_split_loaded_key: Option<(usize, u64)>,
    studio_video_textures: Vec<Option<egui::TextureHandle>>,
    studio_video_loaded_rev: u64,
    theme_applied: bool,
    pub inference_image_texture: Option<egui::TextureHandle>,
    pub inference_image_loaded_key: Option<(String, usize, u64)>,
    pub lora_preview_texture: Option<egui::TextureHandle>,
    lora_preview_loaded_key: Option<(usize, u64)>,
    pub sysmon: crate::sysmon::SysMonitor,
    pub worker_stats: Option<crate::bridge::WorkerStatsSnapshot>,
    pub worker_stats_endpoint: String,
    pub worker_stats_last_poll: Option<std::time::Instant>,
}

impl ZigmaApp {
    pub fn new() -> Self {
        let bridge = Bridge::new();
        let mut state = UiState::default();
        state.apply_persisted(PersistedWorkspaceState::load());
        let profile_store = AppProfileStore::load();
        if let Some(ref last) = profile_store.last_used {
            last.apply_to_state(&mut state, &bridge);
        }
        state.probe_in_flight = true;
        bridge.send(BridgeCommand::ProbeHardware);
        bridge.send(BridgeCommand::ProbeNode(state.worker_endpoint.clone()));
        bridge.send(BridgeCommand::ScanExternalRuns);
        bridge.send(BridgeCommand::LoadSecurityAudits);
        bridge.send(BridgeCommand::LoadDbScheduledTasks);
        bridge.send(BridgeCommand::LoadImageHistory);
        bridge.send(BridgeCommand::ScanDatasets(PathBuf::from(
            state.datasets_dir.trim(),
        )));
        bridge.send(BridgeCommand::SetCheckpointWatchDir {
            dir: PathBuf::from(state.checkpoints_dir.trim()),
            auto_watch: state.auto_watch_checkpoints,
        });
        Self {
            state,
            bridge,
            profile_store,
            selected_discovered_run_idx: 0,
            logo_texture: None,
            studio_preview_texture: None,
            studio_preview_loaded_key: None,
            studio_prev_split_texture: None,
            studio_prev_split_loaded_key: None,
            studio_video_textures: Vec::new(),
            studio_video_loaded_rev: 0,
            theme_applied: false,
            inference_image_texture: None,
            inference_image_loaded_key: None,
            lora_preview_texture: None,
            lora_preview_loaded_key: None,
            sysmon: crate::sysmon::SysMonitor::spawn(),
            worker_stats: None,
            worker_stats_endpoint: String::new(),
            worker_stats_last_poll: None,
        }
    }

    fn attach_run(&mut self, run: DiscoveredRun) {
        self.state.loss_points.clear();
        self.state.validation_points.clear();
        self.state.training_log.clear();
        self.state.rolling_tok_per_sec.clear();
        self.state.circuit_breaker_triggered = None;
        self.state.current_step = run.current_step;
        self.state.target_steps = run.max_steps;
        let _ = self.state.hydrate_from_argv(&run.argv);
        if self.state.training.execution_plan.trim().is_empty() {
            if let Some(ref plan_path) = run.plan_path {
                self.state.training.execution_plan = plan_path.clone();
            }
        }
        if !run.checkpoint_dir.trim().is_empty() {
            self.state.checkpoints_dir = run.checkpoint_dir.clone();
            self.state.record_recent_checkpoint_dir(&run.checkpoint_dir);
            self.bridge.send(BridgeCommand::SetCheckpointWatchDir {
                dir: PathBuf::from(run.checkpoint_dir.trim()),
                auto_watch: self.state.auto_watch_checkpoints,
            });
        }
        self.bridge.send(BridgeCommand::AttachExternalRun(run));
        self.state.view = View::Training;
    }

    fn apply_events(&mut self) {
        // Always drain inbound live tunnel events regardless of active tab so the channel stays bounded.
        self.state.tunnel_bridge.poll_remote_events();
        for event in self.bridge.drain() {
            match event {
                UiEvent::Hardware(value) => self.state.hardware = value,
                UiEvent::Worker(value) => {
                    if value.contains("session=") || value.contains("TCP reachable") {
                        let ep = self.state.worker_endpoint.clone();
                        self.state.record_recent_worker_endpoint(&ep);
                        self.state.to_persisted().save();
                    }
                    self.state.worker_status = value;
                    if self.state.training.worker.trim().is_empty()
                        && !self.state.worker_endpoint.trim().is_empty()
                    {
                        self.state.training.worker = self.state.worker_endpoint.clone();
                        self.state.training.distributed = true;
                    }
                }
                UiEvent::ProbeFinished => self.state.probe_in_flight = false,
                UiEvent::WorkerHostStatus(status) => {
                    self.state.worker_host_status = status;
                }
                UiEvent::ExternalRunsUpdated(runs) => {
                    self.state.discovered_cli_runs = runs;
                    if self.selected_discovered_run_idx >= self.state.discovered_cli_runs.len() {
                        self.selected_discovered_run_idx = 0;
                    }
                }
                UiEvent::ExternalRunAttached(proc_state) => {
                    self.state.training_log.push(format!(
                        "[SYNC] Attached to external CLI PID {} ({})",
                        proc_state.pid, proc_state.run_id
                    ));
                    self.state.attached_process = Some(proc_state);
                }
                UiEvent::ExternalRunDetached => {
                    self.state.attached_process = None;
                    self.state
                        .training_log
                        .push("[SYNC] Detached from external CLI run.".into());
                }
                UiEvent::TelemetryStep(rec) => {
                    self.ingest_synced_step(SyncedStep {
                        step: rec.step,
                        max_steps: rec.max_steps,
                        train_loss: rec.train_loss,
                        val_loss: rec.val_loss,
                        tok_per_sec: rec.tok_per_sec,
                        step_time_ms: rec.step_time_ms,
                        learning_rate: rec.learning_rate,
                        gradient_norm: rec.gradient_norm,
                        boundary_kib: rec.boundary_kib,
                        rpc_ms: rec.rpc_ms,
                        vram_bytes: rec.vram_bytes.filter(|&bytes| bytes > 0),
                    });
                }
                UiEvent::TelemetryBatch { run_id, points } => {
                    let max_steps = self
                        .state
                        .discovered_cli_runs
                        .iter()
                        .find(|r| r.run_id == run_id)
                        .map(|r| r.max_steps)
                        .unwrap_or(self.state.target_steps);
                    if let Some(ref mut proc_state) = self.state.attached_process {
                        if proc_state.run_id == run_id {
                            if let Some(last) = points.last() {
                                proc_state.last_seen_step = last.step;
                            }
                        }
                    }
                    for pt in points {
                        self.ingest_synced_step(SyncedStep {
                            step: pt.step as usize,
                            max_steps,
                            train_loss: Some(pt.train_loss as f32),
                            val_loss: pt.val_loss.map(|v| v as f32),
                            tok_per_sec: pt.tok_per_sec,
                            step_time_ms: pt.step_ms,
                            learning_rate: pt.lr,
                            gradient_norm: pt.grad_norm,
                            boundary_kib: pt.boundary_kib,
                            rpc_ms: pt.rpc_ms,
                            vram_bytes: pt
                                .vram_gib
                                .filter(|v| v.is_finite() && *v > 0.0)
                                .map(|v| (v * 1024.0 * 1024.0 * 1024.0) as u64),
                        });
                    }
                }
                UiEvent::Checkpoints(value) => {
                    self.state.worker_snapshot_status = value
                        .iter()
                        .rev()
                        .find_map(|checkpoint| {
                            checkpoint.worker_snapshot_hash.as_ref().map(|hash| {
                                format!(
                                    "step {} acknowledged · ZGS2 {}",
                                    checkpoint.step,
                                    hash.chars().take(16).collect::<String>()
                                )
                            })
                        })
                        .unwrap_or_else(|| "No checkpoint snapshot observed".into());
                    let prev_selected = self
                        .state
                        .selected_checkpoint
                        .and_then(|idx| self.state.checkpoints.get(idx))
                        .map(|c| c.path.clone());
                    let prev_compare = self
                        .state
                        .compare_checkpoint
                        .and_then(|idx| self.state.checkpoints.get(idx))
                        .map(|c| c.path.clone());
                    self.state.checkpoints = value;
                    self.state.selected_checkpoint = prev_selected
                        .and_then(|p| self.state.checkpoints.iter().position(|c| c.path == p));
                    self.state.compare_checkpoint = prev_compare
                        .and_then(|p| self.state.checkpoints.iter().position(|c| c.path == p));
                }
                UiEvent::Datasets(list) => {
                    self.state.datasets = list;
                    self.state.dataset_busy = false;
                }
                UiEvent::DatasetOperationProgress {
                    task,
                    current,
                    total,
                } => {
                    self.state.dataset_busy = true;
                    self.state.dataset_progress = (current, total);
                    self.state.dataset_status_msg =
                        Some(format!("{task} progress: {current}/{total} bytes"));
                }
                UiEvent::DatasetOperationFinished(msg) => {
                    self.state.dataset_busy = false;
                    self.state.dataset_progress = (0, 0);
                    self.state.dataset_status_msg = Some(msg);
                    self.trigger_completion_signal(
                        View::Datasets,
                        "Dataset Ready",
                        [90, 200, 250],
                        false,
                    );
                }
                UiEvent::DatasetOperationError(err) => {
                    self.state.dataset_busy = false;
                    self.state.dataset_progress = (0, 0);
                    self.state.dataset_status_msg = Some(format!("Error: {err}"));
                    self.state.last_error = Some(err);
                    self.trigger_completion_signal(
                        View::Datasets,
                        "Dataset Error",
                        [245, 95, 95],
                        true,
                    );
                }
                UiEvent::Fingerprint { path, hash } => {
                    self.state.dataset_fingerprint = hash.clone();
                    if let Some(dataset) = self
                        .state
                        .datasets
                        .iter_mut()
                        .find(|dataset| dataset.path == path)
                    {
                        dataset.sha256 = Some(hash.clone());
                    }
                    self.state.checkpoint_verification =
                        "Dataset fingerprint calculated; select a checkpoint to verify.".into();
                }
                UiEvent::TrainingLine(value) => {
                    if let Some(breaker_msg) = value.trim_start().strip_prefix("[CIRCUIT BREAKER]")
                    {
                        let msg = breaker_msg.trim().to_string();
                        self.state.circuit_breaker_triggered = Some(msg.clone());
                        self.state.last_error = Some(msg);
                        let ckpt_dir = self.state.checkpoints_dir.trim();
                        if !ckpt_dir.is_empty() {
                            self.bridge
                                .send(BridgeCommand::ScanCheckpoints(PathBuf::from(ckpt_dir)));
                        }
                    }
                    if let Some((step, loss)) = parse_loss(&value) {
                        self.state.current_step = step;
                        if let Some(msg) = self.state.check_circuit_breaker(step, loss) {
                            self.push_training_log(format!("[CIRCUIT BREAKER] {msg}"));
                            self.state.last_error = Some(msg);
                            self.trigger_circuit_breaker_pause();
                        }
                        self.state.loss_points.push([step as f64, loss as f64]);
                    }
                    if let Some((step, loss)) = parse_eval(&value) {
                        self.state
                            .validation_points
                            .push([step as f64, loss as f64]);
                    }
                    if let Some(metrics) = parse_telemetry(&value) {
                        self.state.tokens_per_second = metrics.0;
                        self.state.record_tok_per_sec(metrics.0);
                        self.state.step_time_ms = metrics.1;
                        self.state.learning_rate = metrics.2;
                        self.state.gradient_norm = metrics.3;
                    }
                    if let Some((boundary_kib, rpc_ms)) = parse_pipeline_telemetry(&value) {
                        self.state.boundary_kib = boundary_kib;
                        self.state.rpc_ms = rpc_ms;
                    }
                    self.push_training_log(value);
                }
                UiEvent::TrainingFinished(value) => {
                    self.state.training_running = false;
                    self.push_training_log(format!("Training process finished: {value}"));
                    self.trigger_completion_signal(
                        View::Training,
                        "Training Done",
                        [70, 235, 130],
                        false,
                    );
                }
                UiEvent::TerminalOutput { text, is_stderr } => {
                    self.state
                        .terminal_lines
                        .push_back(crate::state::TerminalLine {
                            text,
                            is_stderr,
                            is_command: false,
                            timestamp: String::new(),
                        });
                    if self.state.terminal_lines.len() > 10_000 {
                        self.state.terminal_lines.pop_front();
                    }
                    if self.state.terminal_auto_scroll {
                        self.state.terminal_scroll_to_bottom = true;
                    }
                }
                UiEvent::TerminalAltScreen(screen) => {
                    self.state.terminal_alt_screen = screen;
                }
                UiEvent::TerminalProcessFinished { exit_code } => {
                    self.state.terminal_is_running = false;
                    self.state.terminal_alt_screen = None;
                    let msg = match exit_code {
                        Some(0) => "[Process exited successfully with code 0]".to_string(),
                        Some(code) => format!("[Process exited with error code {code}]"),
                        None => "[Process terminated]".to_string(),
                    };
                    self.state
                        .terminal_lines
                        .push_back(crate::state::TerminalLine {
                            text: msg,
                            is_stderr: exit_code.unwrap_or(0) != 0,
                            is_command: false,
                            timestamp: String::new(),
                        });
                    if self.state.terminal_auto_scroll {
                        self.state.terminal_scroll_to_bottom = true;
                    }
                }
                UiEvent::TerminalCwdChanged(cwd) => {
                    self.state.terminal_cwd = cwd;
                }
                UiEvent::Generation(value) => self.state.inference_output.push_str(&value),
                UiEvent::TokenSamples(samples) => self.state.inference_token_heatmap = samples,
                UiEvent::GenerationFinished => self.state.inference_running = false,
                UiEvent::ModelCacheCleared(msg) => {
                    if self.state.inference_output.is_empty() {
                        self.state.inference_output = format!("[CACHE] {msg}\n");
                    } else {
                        if !self.state.inference_output.ends_with('\n') {
                            self.state.inference_output.push('\n');
                        }
                        self.state
                            .inference_output
                            .push_str(&format!("[CACHE] {msg}\n"));
                    }
                }
                UiEvent::ArenaReport(report) => self.state.arena_report = Some(*report),
                UiEvent::KernelReport(value) => self.state.inference_kernel_report = value,
                UiEvent::WorkerStats { endpoint, snapshot } => {
                    if endpoint
                        .trim()
                        .eq_ignore_ascii_case(self.state.worker_endpoint.trim())
                    {
                        if snapshot.is_some() {
                            self.state.tunnel_bridge.record_rpc_traffic(&endpoint, 64, 256);
                        }
                        self.worker_stats = snapshot;
                    }
                }
                UiEvent::ClusterNodeProbed {
                    endpoint,
                    online,
                    node_id,
                    backend,
                    session_active,
                    step,
                    rtt_ms,
                    detail,
                    vram_bytes,
                    vram_used_bytes,
                    gpu_arch,
                    supports_native_bf16,
                    ram_total_bytes,
                } => {
                    let mut matched = false;
                    for node in self.state.cluster_nodes.iter_mut() {
                        if node.endpoint.trim().eq_ignore_ascii_case(endpoint.trim()) {
                            matched = true;
                            node.probing = false;
                            node.online = Some(online);
                            node.node_id = node_id.clone();
                            node.backend = backend.clone();
                            node.session_active = session_active;
                            node.step = step;
                            node.rtt_ms = rtt_ms;
                            node.status_detail = detail.clone();
                            node.vram_bytes = vram_bytes;
                            node.vram_used_bytes = vram_used_bytes;
                            node.gpu_arch = gpu_arch.clone();
                            node.supports_native_bf16 = supports_native_bf16;
                            node.ram_total_bytes = ram_total_bytes;
                        }
                    }
                    if matched {
                        self.state.tunnel_bridge.record_rpc_traffic(
                            &endpoint,
                            128,
                            if online { 256 } else { 0 },
                        );
                    }
                }
                UiEvent::Planner {
                    report,
                    plan,
                    source_path,
                } => {
                    self.state.planner_error = None;
                    self.state.planner_output = report;
                    if let Some(ref loaded) = *plan {
                        self.state
                            .hydrate_planner_from_plan(loaded, source_path.as_deref());
                        self.state.planner_plan = Some(loaded.clone());
                        if self.state.apply_loaded_plan_to_training {
                            self.state.apply_loaded_plan_to_training = false;
                            views::planner::apply_plan_to_training_studio(&mut self.state);
                        } else {
                            self.state.planner_applied_status = Some(match source_path.as_deref() {
                                Some(p) => format!("Plan ready ({}) — click '⚡ Apply Plan to Training Studio' to apply.", p.display()),
                                None => "Plan ready — click '⚡ Apply Plan to Training Studio' to apply.".into(),
                            });
                            self.state.to_persisted().save();
                        }
                    } else {
                        self.state.planner_plan = None;
                        self.state.apply_loaded_plan_to_training = false;
                    }
                }
                UiEvent::Security(value) => self.state.security_output = value,
                UiEvent::SecurityAudits(rows) => self.state.security_audit_history = rows,
                UiEvent::ImageNodeProgress {
                    node_id,
                    step,
                    total_steps,
                    ms_per_step,
                    status,
                    expanded_prompt,
                    preview_png,
                } => {
                    self.state.image_studio.active_execution_node = node_id;
                    self.state.image_studio.current_step = step;
                    self.state.image_studio.total_steps = total_steps;
                    self.state.image_studio.ms_per_step = ms_per_step;
                    self.state.image_studio.status_line = status;
                    if let Some(exp) = expanded_prompt {
                        self.state.image_studio.expanded_prompt = exp;
                    }
                    if let Some(png) = preview_png {
                        // Stream intermediate denoising previews separately so `latest_png_bytes`
                        // preserves the previous completed render for Split-Wipe "Before".
                        self.state.image_studio.live_preview_png_bytes = Some(png);
                    }
                }
                UiEvent::ImageNodeLifecycle {
                    node_id,
                    state,
                    elapsed_ms,
                } => {
                    self.state
                        .image_studio
                        .node_lifecycle
                        .insert(node_id, state);
                    if let Some(ms) = elapsed_ms {
                        if let Some(node) = self
                            .state
                            .image_studio
                            .nodes
                            .iter_mut()
                            .find(|n| n.id == node_id)
                        {
                            node.last_ms = Some(ms);
                        }
                    }
                }
                UiEvent::ImageCacheTelemetry {
                    hits,
                    misses,
                    used_bytes,
                    entries,
                } => {
                    self.state.image_studio.cache_hits = hits;
                    self.state.image_studio.cache_misses = misses;
                    self.state.image_studio.cache_used_mb = used_bytes as f64 / (1024.0 * 1024.0);
                    self.state.image_studio.cache_entries = entries;
                }
                UiEvent::ImageWorkflowFinished {
                    row,
                    png_bytes,
                    video_frames_png,
                    node_timings,
                    batch_done,
                } => {
                    if batch_done {
                        self.state.image_studio.is_generating = false;
                        self.state.image_studio.active_execution_node = None;
                    }
                    self.state.image_studio.current_step = self.state.image_studio.total_steps;
                    self.state.image_studio.status_line = format!(
                        "Completed in {:.0} ms ({:.1} ms/step) -> {}",
                        row.total_ms, row.ms_per_step, row.output_png_path
                    );
                    for (nid, ms) in node_timings {
                        if let Some(node) = self
                            .state
                            .image_studio
                            .nodes
                            .iter_mut()
                            .find(|n| n.id == nid)
                        {
                            node.last_ms = Some(ms);
                        }
                    }
                    self.state.image_studio.latest_output_path = Some(row.output_png_path.clone());
                    self.state.image_studio.live_preview_png_bytes = None;
                    if let Some(prev) = self.state.image_studio.latest_png_bytes.take() {
                        self.state.image_studio.previous_png_bytes = Some(prev);
                    }
                    self.state.image_studio.latest_png_bytes = Some(png_bytes);
                    self.state.image_studio.video_frames_png = video_frames_png;
                    self.state.image_studio.video_frames_rev =
                        self.state.image_studio.video_frames_rev.wrapping_add(1);
                    self.state.image_studio.active_video_frame_idx = 0;
                    self.state.image_studio.last_frame_tick_ms = zigma_core::db::now_ms();
                    self.state.image_studio.video_playing =
                        !self.state.image_studio.video_frames_png.is_empty();
                    self.state.image_studio.history.insert(0, *row);
                    self.state.image_studio.history.truncate(50);
                    if batch_done {
                        self.trigger_completion_signal(
                            View::ImageStudio,
                            "Image Ready",
                            [70, 235, 130],
                            false,
                        );
                    }
                }
                UiEvent::ImageHistoryLoaded(rows) => {
                    self.state.image_studio.history = rows;
                }
                UiEvent::ImageLoraProgress {
                    step,
                    total_steps,
                    loss,
                    lr,
                    status,
                    preview_png,
                    preview_step,
                } => {
                    let lt = &mut self.state.image_studio.lora_trainer;
                    lt.current_step = step;
                    if total_steps > 0 {
                        lt.total_steps = total_steps;
                    }
                    if let Some(loss_val) = loss {
                        lt.loss_points.push([step as f64, f64::from(loss_val)]);
                    }
                    if let Some(lr_val) = lr {
                        lt.current_lr = lr_val;
                    }
                    lt.status_line = status;
                    if let Some(png) = preview_png {
                        lt.preview_png_bytes = Some(png);
                        lt.preview_step = preview_step;
                        self.lora_preview_texture = None;
                    }
                }
                UiEvent::ImageLoraFinished {
                    output_path,
                    steps_completed,
                    final_loss,
                    lora_layers,
                    device_label,
                } => {
                    let auto_reload = self.state.image_studio.lora_trainer.auto_hot_reload_lora;
                    {
                        let lt = &mut self.state.image_studio.lora_trainer;
                        lt.is_training = false;
                        lt.current_step = steps_completed;
                        lt.finished_lora_path = Some(output_path.clone());
                        lt.status_line = format!(
                            "Finished {steps_completed} steps on {device_label} ({lora_layers} LoRA layers, final loss {final_loss:.4}) -> {output_path}"
                        );
                    }
                    if auto_reload {
                        let mut dummy_bypassed = Vec::new();
                        let _ = crate::state::load_lora_into_patcher(
                            &mut self.state,
                            &output_path,
                            &mut dummy_bypassed,
                        );
                    }
                    self.trigger_completion_signal(
                        View::ImageStudio,
                        "LoRA Ready",
                        [70, 235, 130],
                        false,
                    );
                }
                UiEvent::ImageLoraError(err) => {
                    let lt = &mut self.state.image_studio.lora_trainer;
                    lt.is_training = false;
                    lt.status_line = format!("LoRA error: {err}");
                    self.state.last_error = Some(err);
                    self.trigger_completion_signal(
                        View::ImageStudio,
                        "LoRA Error",
                        [245, 95, 95],
                        true,
                    );
                }
                UiEvent::ImageLoraHistoryLoaded(curve) => {
                    let lt = &mut self.state.image_studio.lora_trainer;
                    lt.loss_points = curve;
                    lt.status_line = format!(
                        "Loaded {} point(s) from ZirconDb image_lora run.",
                        lt.loss_points.len()
                    );
                }
                UiEvent::ScratchDitFinished {
                    final_loss,
                    best_val_loss,
                    checkpoint,
                } => {
                    let sd = &mut self.state.image_studio.scratch_dit;
                    sd.is_training = false;
                    sd.gen_checkpoint_dir = checkpoint.display().to_string();
                    sd.status_line = format!(
                        "Scratch DiT finished: final_loss={final_loss:.4}, best_val={best_val_loss:?} -> {}",
                        checkpoint.display()
                    );
                    if let Ok(bytes) = std::fs::read(checkpoint.join("preview.png")) {
                        sd.preview_png_bytes = Some(bytes);
                    }
                    self.trigger_completion_signal(
                        View::ImageStudio,
                        "Scratch DiT Done",
                        [235, 130, 245],
                        false,
                    );
                }
                UiEvent::ScratchDitImageReady { path, png_bytes } => {
                    let sd = &mut self.state.image_studio.scratch_dit;
                    sd.is_generating = false;
                    sd.preview_png_bytes = Some(png_bytes);
                    sd.status_line = format!("Generated {}", path.display());
                    self.trigger_completion_signal(
                        View::ImageStudio,
                        "Scratch Image Ready",
                        [70, 235, 130],
                        false,
                    );
                }
                UiEvent::ScratchDitError(err) => {
                    let sd = &mut self.state.image_studio.scratch_dit;
                    sd.is_training = false;
                    sd.is_generating = false;
                    sd.status_line = format!("Error: {err}");
                    self.state.last_error = Some(err);
                    self.trigger_completion_signal(
                        View::ImageStudio,
                        "Scratch DiT Error",
                        [245, 95, 95],
                        true,
                    );
                }
                UiEvent::AgentToken { turn_id, piece } => {
                    if turn_id == self.state.agent.active_turn_id {
                        self.state.agent.streaming_buffer.push_str(&piece);
                    }
                }
                UiEvent::AgentStatus { turn_id, status } => {
                    if turn_id == self.state.agent.active_turn_id {
                        self.state.agent.status_line = status;
                    }
                }
                UiEvent::McpApprovalRequested(mut card) => {
                    let id = self.state.agent.next_mcp_approval_id;
                    self.state.agent.next_mcp_approval_id = id.wrapping_add(1).max(1);
                    card.id = id;
                    self.state.agent.pending_mcp_approvals.push(*card);
                }
                UiEvent::McpCallFinished {
                    approval_id,
                    turn_id,
                    tool_id,
                    result,
                    is_error,
                } => {
                    if is_error {
                        self.state
                            .agent
                            .mark_mcp_approval_failed(approval_id, result.clone());
                    } else {
                        self.state.agent.complete_mcp_approval(approval_id);
                    }
                    if turn_id == self.state.agent.active_turn_id {
                        if let Some(sess) = self.state.agent.active_session_mut() {
                            sess.messages.push(crate::agent_state::AgentMessage {
                                role: crate::agent_state::AgentRole::Tool,
                                content: result,
                                tool_name: Some(tool_id),
                                is_error,
                                timestamp_ms: crate::agent_state::now_ms(),
                                episode_id: None,
                                feedback: None,
                            });
                            sess.updated_at_ms = crate::agent_state::now_ms();
                        }
                        self.state.agent.store.save_default();
                    }
                }
                UiEvent::AgentToolEvent {
                    turn_id,
                    tool_name,
                    result,
                    is_error,
                } => {
                    if turn_id != self.state.agent.active_turn_id {
                        continue;
                    }
                    self.state.agent.streaming_buffer.clear();
                    if let Some(sess) = self.state.agent.active_session_mut() {
                        sess.messages.push(crate::agent_state::AgentMessage {
                            role: crate::agent_state::AgentRole::Tool,
                            content: result,
                            tool_name: Some(tool_name),
                            is_error,
                            timestamp_ms: crate::agent_state::now_ms(),
                            episode_id: None,
                            feedback: None,
                        });
                        sess.updated_at_ms = crate::agent_state::now_ms();
                    }
                    self.state.agent.store.save_default();
                }
                UiEvent::AgentPushToImageStudio {
                    prompt,
                    negative_prompt,
                    mode,
                } => {
                    self.state.image_studio.prompt = prompt;
                    if let Some(neg) = negative_prompt {
                        self.state.image_studio.negative_prompt = neg;
                    }
                    if matches!(mode.as_str(), "t2i" | "upscale" | "ltx" | "t2v" | "i2v") {
                        self.state.image_studio.workflow_mode = mode;
                    }
                    self.state.agent.status_line =
                        "Pushed prompt to Image Studio — switch to Image Studio to run!".into();
                }
                UiEvent::AgentControlTraining { action } => match action.as_str() {
                    "start" => {
                        if self.state.training_running || self.state.attached_process.is_some() {
                            self.state.agent.status_line =
                                "Training already running/attached; pause first.".into();
                        } else {
                            crate::views::training::start_training_public(
                                &mut self.state,
                                &self.bridge,
                                false,
                                false,
                            );
                            self.state.agent.status_line =
                                "Training start requested by Agent.".into();
                        }
                    }
                    "pause" => {
                        let can_pause_external = self
                            .state
                            .attached_process
                            .as_ref()
                            .filter(|_| !self.state.attach_read_only)
                            .map(|p| p.pid);
                        if self.state.training_running {
                            self.bridge
                                .send(crate::bridge::BridgeCommand::PauseTraining);
                            self.state.agent.status_line = "Pause requested by Agent.".into();
                        } else if let Some(pid) = can_pause_external {
                            self.bridge
                                .send(crate::bridge::BridgeCommand::PauseExternalRun(pid));
                            self.state.agent.status_line =
                                "Pause requested for attached run by Agent.".into();
                        } else {
                            self.state.agent.status_line = "No running training to pause.".into();
                        }
                    }
                    "resume" => {
                        if self.state.training_running || self.state.attached_process.is_some() {
                            self.state.agent.status_line =
                                "Training already running/attached.".into();
                        } else if !self.state.training.resume.trim().is_empty() {
                            crate::views::training::start_training_public(
                                &mut self.state,
                                &self.bridge,
                                true,
                                false,
                            );
                            self.state.agent.status_line =
                                "Exact resume requested by Agent.".into();
                        } else {
                            self.state.agent.status_line =
                                "No resume checkpoint path set (set training.resume first).".into();
                        }
                    }
                    "warm_start" => {
                        if self.state.training_running || self.state.attached_process.is_some() {
                            self.state.agent.status_line =
                                "Training already running/attached.".into();
                        } else if !self.state.training.warm_start.trim().is_empty() {
                            crate::views::training::start_training_public(
                                &mut self.state,
                                &self.bridge,
                                false,
                                true,
                            );
                            self.state.agent.status_line = "Warm start requested by Agent.".into();
                        } else {
                            self.state.agent.status_line =
                                "No warm_start checkpoint path set.".into();
                        }
                    }
                    other => {
                        self.state.agent.status_line = format!("Unknown training action: {other}");
                    }
                },
                UiEvent::AgentSetTrainingField { field, value } => {
                    let v = value.trim();
                    let ok = match field.as_str() {
                        "data" => {
                            self.state.training.data = value;
                            true
                        }
                        "val_data" => {
                            self.state.training.val_data = value;
                            true
                        }
                        "vision_data" => {
                            self.state.training.vision_data = value;
                            true
                        }
                        "val_vision_data" => {
                            self.state.training.val_vision_data = value;
                            true
                        }
                        "checkpoint_dir" => {
                            self.state.training.checkpoint_dir = value;
                            true
                        }
                        "resume" => {
                            self.state.training.resume = value;
                            true
                        }
                        "warm_start" => {
                            self.state.training.warm_start = value;
                            true
                        }
                        "execution_plan" => {
                            self.state.training.execution_plan = value;
                            true
                        }
                        "worker" => {
                            self.state.training.worker = value;
                            true
                        }
                        "tokenizer_path" => {
                            self.state.training.tokenizer_path = value;
                            true
                        }
                        "vision_checkpoint" => {
                            self.state.training.vision_checkpoint = value;
                            true
                        }
                        "clip_vision_model" => {
                            self.state.training.clip_vision_model = value;
                            true
                        }
                        "model_size" => {
                            self.state.training.model_size = value;
                            true
                        }
                        "backend" => {
                            self.state.training.backend = value;
                            true
                        }
                        "training_mode" => {
                            self.state.training.training_mode = value;
                            true
                        }
                        "tokenizer" => {
                            self.state.training.tokenizer = value;
                            true
                        }
                        "split_mode" => {
                            self.state.training.split_mode = value;
                            true
                        }
                        "gradient_checkpointing" => {
                            self.state.training.gradient_checkpointing = value;
                            true
                        }
                        "boundary_dtype" => {
                            self.state.training.boundary_dtype = value;
                            true
                        }
                        "amp" => {
                            self.state.training.amp = value;
                            true
                        }
                        "worker_backend" => {
                            self.state.training.worker_backend = value;
                            true
                        }
                        "learning_rate" => {
                            self.state.training.learning_rate = value;
                            true
                        }
                        "grad_clip" => {
                            self.state.training.grad_clip = value;
                            true
                        }
                        "steps" => {
                            self.state.training.steps = value;
                            true
                        }
                        "interval" => {
                            self.state.training.interval = value;
                            true
                        }
                        "keep" => {
                            self.state.training.keep = value;
                            true
                        }
                        "seq_len" => {
                            self.state.training.seq_len = value;
                            true
                        }
                        "batch_size" => {
                            self.state.training.batch_size = value;
                            true
                        }
                        "micro_batches" => {
                            self.state.training.micro_batches = value;
                            true
                        }
                        "eval_interval" => {
                            self.state.training.eval_interval = value;
                            true
                        }
                        "eval_steps" => {
                            self.state.training.eval_steps = value;
                            true
                        }
                        "d_model" => {
                            self.state.training.d_model = value;
                            true
                        }
                        "layers" => {
                            self.state.training.layers = value;
                            true
                        }
                        "heads" => {
                            self.state.training.heads = value;
                            true
                        }
                        "d_ff" => {
                            self.state.training.d_ff = value;
                            true
                        }
                        "vocab_size" => {
                            self.state.training.vocab_size = value;
                            true
                        }
                        "seed" => {
                            self.state.training.seed = value;
                            true
                        }
                        "vision_lr" => {
                            self.state.training.vision_lr = value;
                            true
                        }
                        "llm_lr" => {
                            self.state.training.llm_lr = value;
                            true
                        }
                        "vision_image_size" => {
                            self.state.training.vision_image_size = value;
                            true
                        }
                        "vision_patch_size" => {
                            self.state.training.vision_patch_size = value;
                            true
                        }
                        "vision_dim" => {
                            self.state.training.vision_dim = value;
                            true
                        }
                        "vision_layers" => {
                            self.state.training.vision_layers = value;
                            true
                        }
                        "vision_heads" => {
                            self.state.training.vision_heads = value;
                            true
                        }
                        "stage_split_layer" => {
                            self.state.training.stage_split_layer = value;
                            true
                        }
                        "tensor_split" => {
                            self.state.training.tensor_split = value;
                            true
                        }
                        "distributed" => {
                            self.state.training.distributed =
                                matches!(v, "1" | "true" | "yes" | "on");
                            true
                        }
                        "freeze_llm" => {
                            self.state.training.freeze_llm =
                                matches!(v, "1" | "true" | "yes" | "on");
                            true
                        }
                        _ => false,
                    };
                    if ok {
                        self.state.to_persisted().save();
                        self.state.agent.status_line = format!("Set training.{field}.");
                    } else {
                        self.state.agent.status_line =
                            format!("Unknown/unsupported training field: {field}");
                    }
                }
                UiEvent::AgentNavigate { view } => {
                    let target = match view.as_str() {
                        "agent" => Some(crate::state::View::Agent),
                        "voice" => Some(crate::state::View::Voice),
                        "training" => Some(crate::state::View::Training),
                        "nodes" => Some(crate::state::View::Nodes),
                        "tunnel" => Some(crate::state::View::TunnelLinker),
                        "checkpoints" => Some(crate::state::View::Checkpoints),
                        "model_export" => Some(crate::state::View::ModelExport),
                        "datasets" => Some(crate::state::View::Datasets),
                        "tokenizers" => Some(crate::state::View::Tokenizers),
                        "inference" => Some(crate::state::View::Inference),
                        "image_studio" => Some(crate::state::View::ImageStudio),
                        "planner" => Some(crate::state::View::Planner),
                        "security" => Some(crate::state::View::Security),
                        _ => None,
                    };
                    if let Some(vv) = target {
                        self.state.view = vv;
                        self.state.agent.status_line = format!("Navigated to {}.", vv.label());
                    } else {
                        self.state.agent.status_line = format!("Unknown view: {view}");
                    }
                }
                UiEvent::AgentInvokeAction { action, params } => {
                    if let Err(e) = self.handle_agent_invoke_action(&action, params) {
                        self.state.agent.status_line = format!("Agent action error: {e}");
                    }
                }
                UiEvent::AgentSetUiField {
                    section,
                    field,
                    value,
                } => match self.apply_agent_ui_field(&section, &field, &value) {
                    Ok(()) => {
                        self.state.to_persisted().save();
                        self.state.agent.status_line = format!("Set {section}.{field}.");
                    }
                    Err(e) => {
                        self.state.agent.status_line = format!("Set field error: {e}");
                    }
                },
                UiEvent::AgentTurnFinished {
                    turn_id,
                    final_text,
                    episode_id,
                } => {
                    if turn_id != self.state.agent.active_turn_id {
                        continue;
                    }
                    self.state.agent.is_generating = false;
                    let text = if final_text.trim().is_empty() {
                        std::mem::take(&mut self.state.agent.streaming_buffer)
                    } else {
                        self.state.agent.streaming_buffer.clear();
                        final_text
                    };
                    if let Some(sess) = self.state.agent.active_session_mut() {
                        sess.messages.push(crate::agent_state::AgentMessage {
                            role: crate::agent_state::AgentRole::Assistant,
                            content: text,
                            tool_name: None,
                            is_error: false,
                            timestamp_ms: crate::agent_state::now_ms(),
                            episode_id,
                            feedback: None,
                        });
                        sess.updated_at_ms = crate::agent_state::now_ms();
                    }
                    self.state.agent.status_line = "Ready".into();
                    self.state
                        .agent
                        .failure_detector
                        .record_success("agent_turn");
                    self.state.agent.escalation_report = None;
                    self.state.agent.store.save_default();
                    self.trigger_completion_signal(
                        View::Agent,
                        "Agent Replied",
                        [90, 200, 250],
                        false,
                    );
                    if let Some((sched_name, sched_prompt)) =
                        self.state.agent.pending_scheduled_prompts.pop_front()
                    {
                        let msg = format!("⏰ [Scheduled: {sched_name}] {sched_prompt}");
                        crate::views::agent::dispatch_agent_prompt(
                            &mut self.state,
                            &self.bridge,
                            msg,
                            "",
                        );
                    }
                }
                UiEvent::AgentSchedulesUpdated => {
                    self.state.agent.schedule_store =
                        crate::agent_scheduler::AgentScheduleStore::load_default();
                }
                UiEvent::DbScheduledTasksLoaded {
                    tasks,
                    flight_record,
                    note,
                } => {
                    sync_night_shift_controls(&mut self.state.agent, &tasks);
                    self.state.agent.db_scheduled_tasks = tasks;
                    self.state.agent.db_schedules_loaded = true;
                    self.state.agent.db_schedules_busy = false;
                    if flight_record.is_some() {
                        self.state.agent.latest_flight_record = flight_record;
                    }
                    if let Some(msg) = note {
                        self.state.agent.db_schedule_note = Some(msg.clone());
                        self.state.agent.status_line = msg;
                    }
                }
                UiEvent::DbScheduledTaskRunFinished {
                    summary,
                    tasks,
                    flight_record,
                } => {
                    sync_night_shift_controls(&mut self.state.agent, &tasks);
                    self.state.agent.db_scheduled_tasks = tasks;
                    self.state.agent.db_schedules_loaded = true;
                    self.state.agent.db_schedules_busy = false;
                    if flight_record.is_some() {
                        self.state.agent.latest_flight_record = flight_record;
                    }
                    let msg = format!(
                        "Run Now '{}' -> {:?} ({}, {} ms)",
                        summary.name, summary.outcome, summary.status_label, summary.duration_ms
                    );
                    self.state.agent.db_schedule_note = Some(msg.clone());
                    self.state.agent.status_line = msg;
                }
                UiEvent::DbFlightRecordInspected {
                    flight_record,
                    note,
                } => {
                    self.state.agent.db_schedules_busy = false;
                    self.state.agent.latest_flight_record = flight_record;
                    if let Some(msg) = note {
                        self.state.agent.db_schedule_note = Some(msg.clone());
                        self.state.agent.status_line = msg;
                    }
                }
                UiEvent::AgentLearningUpdated { stats, note } => {
                    self.state.agent.learning_stats = stats;
                    if let Some(msg) = note {
                        self.state.agent.last_sft_export_note = msg.clone();
                        self.state.agent.status_line = msg;
                    }
                }
                UiEvent::AgentWatchdogReport {
                    request_id,
                    context_markdown,
                    alerts,
                } => {
                    if request_id != self.state.agent.active_watchdog_req_id {
                        continue;
                    }
                    self.state.agent.attached_context_markdown = context_markdown;
                    let alert_count = alerts.len();
                    self.state.agent.watchdog_alerts = alerts;
                    self.state.agent.status_line = if alert_count == 0 {
                        "Watchdog: telemetry & context healthy".into()
                    } else {
                        format!("Watchdog: {alert_count} alert(s) detected")
                    };
                }
                UiEvent::AgentError { turn_id, message } => {
                    if turn_id != self.state.agent.active_turn_id {
                        continue;
                    }
                    self.state.agent.is_generating = false;
                    self.state.agent.streaming_buffer.clear();
                    self.state.agent.status_line = format!("Agent error: {message}");
                    if let Some(report) = self.state.agent.failure_detector.record_failure(
                        "agent_turn",
                        &message,
                        None,
                    ) {
                        self.state.agent.escalation_report = Some(report);
                    }
                    if let Some(sess) = self.state.agent.active_session_mut() {
                        sess.messages.push(crate::agent_state::AgentMessage {
                            role: crate::agent_state::AgentRole::Tool,
                            content: message.clone(),
                            tool_name: Some("error".into()),
                            is_error: true,
                            timestamp_ms: crate::agent_state::now_ms(),
                            episode_id: None,
                            feedback: None,
                        });
                        sess.updated_at_ms = crate::agent_state::now_ms();
                    }
                    self.state.agent.store.save_default();
                    self.state.last_error = Some(message);
                }
                UiEvent::ModelExportPreview(preview) => {
                    self.state.model_export.is_inspecting = false;
                    self.state.model_export.status_line = format!(
                        "Ready to export step {} ({:.2}M params)",
                        preview.step,
                        preview.param_count as f64 / 1_000_000.0
                    );
                    self.state.model_export.preview = Some(*preview);
                }
                UiEvent::ModelExportFinished(summary) => {
                    self.state.model_export.is_exporting = false;
                    self.state.model_export.status_line = format!(
                        "Exported {} ({:.2} MiB) in {:.0} ms!",
                        summary.model_file_path.display(),
                        summary.output_bytes as f64 / (1024.0 * 1024.0),
                        summary.elapsed_ms
                    );
                    self.state.model_export.history.push(*summary);
                    self.state.agent.discovered_models =
                        crate::agent_state::scan_local_agent_models();
                    self.trigger_completion_signal(
                        View::ModelExport,
                        "Export Complete",
                        [145, 210, 110],
                        false,
                    );
                }
                UiEvent::ModelExportError(err) => {
                    self.state.model_export.is_inspecting = false;
                    self.state.model_export.is_exporting = false;
                    self.state.model_export.status_line = format!("Export error: {err}");
                    self.state.last_error = Some(err);
                    self.trigger_completion_signal(
                        View::ModelExport,
                        "Export Error",
                        [245, 95, 95],
                        true,
                    );
                }
                UiEvent::VoiceEnvProbed {
                    ffmpeg_available,
                    whisper_available,
                    mic_devices,
                    voices,
                    detected_whisper_model,
                } => {
                    self.state.voice.ffmpeg_available = ffmpeg_available;
                    self.state.voice.whisper_available = whisper_available;
                    if !mic_devices.is_empty() {
                        // Prefer built-in / non-virtual microphone by default.
                        let preferred_idx = mic_devices
                            .iter()
                            .find(|d| !d.name.to_ascii_lowercase().contains("virtual"))
                            .map(|d| d.index)
                            .unwrap_or(mic_devices[0].index);
                        if !mic_devices
                            .iter()
                            .any(|d| d.index == self.state.voice.selected_mic_index)
                            || self.state.voice.mic_devices.is_empty()
                        {
                            self.state.voice.selected_mic_index = preferred_idx;
                        }
                        self.state.voice.mic_devices = mic_devices;
                    }
                    if !voices.is_empty() {
                        if !voices.contains(&self.state.voice.selected_voice) {
                            self.state.voice.selected_voice = voices[0].clone();
                        }
                        self.state.voice.available_voices = voices;
                    }
                    if let Some(model_path) = detected_whisper_model {
                        self.state.voice.whisper_model_path = model_path.display().to_string();
                    }
                    self.state.voice.status_line = format!(
                        "Audio ready ({} mics, {} voices)",
                        self.state.voice.mic_devices.len(),
                        self.state.voice.available_voices.len()
                    );
                }
                UiEvent::VoiceWhisperDownloaded(path) => {
                    self.state.voice.downloading_whisper = false;
                    self.state.voice.whisper_model_path = path.display().to_string();
                    self.state.voice.status_line =
                        format!("Whisper model ready: {}", path.display());
                    self.state.voice.error_line = None;
                }
                UiEvent::VoiceRecordingStarted(wav_path) => {
                    self.state.voice.is_recording = true;
                    self.state.voice.active_recording_path = Some(wav_path);
                    self.state.voice.status_line =
                        "🔴 Recording… speak now, then click Stop & Send to Cora".into();
                }
                UiEvent::VoiceUserTurn {
                    text,
                    audio_path,
                    waveform,
                    duration_secs,
                    stt_ms,
                } => {
                    if !waveform.is_empty() {
                        self.state.voice.last_waveform = waveform.clone();
                    }
                    let meta = if stt_ms > 0.0 {
                        format!("Whisper STT {:.0}ms", stt_ms)
                    } else {
                        "Typed".into()
                    };
                    self.state.voice.turns.push(crate::voice_state::VoiceTurn {
                        is_user: true,
                        text,
                        audio_path,
                        waveform,
                        duration_secs,
                        meta,
                    });
                }
                UiEvent::VoiceLlmToken(tok) => {
                    self.state.voice.streaming_reply.push_str(&tok);
                }
                UiEvent::VoiceAssistantTurn {
                    text,
                    audio_path,
                    waveform,
                    duration_secs,
                    meta,
                } => {
                    self.state.voice.is_processing = false;
                    self.state.voice.streaming_reply.clear();
                    if !waveform.is_empty() {
                        self.state.voice.last_waveform = waveform.clone();
                    }
                    self.state.voice.turns.push(crate::voice_state::VoiceTurn {
                        is_user: false,
                        text,
                        audio_path,
                        waveform,
                        duration_secs,
                        meta: meta.clone(),
                    });
                    self.state.voice.status_line = format!("Cora replied ({meta})");
                }
                UiEvent::VoiceTtsReady {
                    text,
                    audio_path,
                    waveform,
                    duration_secs,
                    tts_ms,
                } => {
                    if !waveform.is_empty() {
                        self.state.voice.last_waveform = waveform.clone();
                    }
                    self.state.voice.turns.push(crate::voice_state::VoiceTurn {
                        is_user: false,
                        text,
                        audio_path: Some(audio_path.clone()),
                        waveform,
                        duration_secs,
                        meta: format!("TTS {:.0}ms · {}", tts_ms, audio_path.display()),
                    });
                    self.state.voice.status_line = format!(
                        "Synthesized ({:.1}s) -> {}",
                        duration_secs,
                        audio_path.display()
                    );
                }
                UiEvent::VoiceReferenceReady {
                    wav_path,
                    waveform,
                    duration_secs,
                } => {
                    self.state.voice.is_recording = false;
                    self.state.voice.is_recording_reference = false;
                    self.state.voice.reference_wav_path = wav_path.display().to_string();
                    if !waveform.is_empty() {
                        self.state.voice.last_waveform = waveform;
                    }
                    self.state.voice.status_line = format!(
                        "Reference voice clip captured ({:.1}s) -> {}",
                        duration_secs,
                        wav_path.display()
                    );
                }
                UiEvent::VoiceTranscribeFinished {
                    output_path,
                    segments,
                    preview,
                } => {
                    self.state.voice.transcribe_busy = false;
                    self.state.voice.transcribe_preview = preview;
                    self.state.voice.status_line = format!(
                        "Transcribed {segments} segment(s) -> {}",
                        output_path.display()
                    );
                }
                UiEvent::VoicePlaybackStarted => {
                    self.state.voice.is_speaking = true;
                }
                UiEvent::VoicePlaybackFinished => {
                    self.state.voice.is_speaking = false;
                }
                UiEvent::VoiceStatus(msg) => {
                    self.state.voice.status_line = msg;
                }
                UiEvent::VoiceError(err) => {
                    self.state.voice.is_recording = false;
                    self.state.voice.is_recording_reference = false;
                    self.state.voice.is_processing = false;
                    self.state.voice.is_speaking = false;
                    self.state.voice.transcribe_busy = false;
                    self.state.voice.downloading_whisper = false;
                    self.state.voice.streaming_reply.clear();
                    self.state.voice.error_line = Some(err.clone());
                    self.state.voice.status_line = "Voice error".into();
                }
                UiEvent::Error(value) => {
                    self.state.agent.invalidate_pending_approval(None);
                    let lower = value.to_ascii_lowercase();
                    if lower.contains("planner")
                        || lower.contains("plan json")
                        || lower.contains("compute plan")
                    {
                        self.state.planner_error = Some(value.clone());
                        self.state.planner_applied_status = None;
                        self.state.apply_loaded_plan_to_training = false;
                    }
                    if self.state.image_studio.is_generating {
                        self.state.image_studio.is_generating = false;
                        self.state.image_studio.active_execution_node = None;
                        self.state.image_studio.status_line = format!("Error: {value}");
                    }
                    self.state.last_error = Some(value.clone());
                    self.push_training_log(value);
                }
            }
        }
    }

    fn push_training_log(&mut self, line: String) {
        if self.state.training_log.len() >= 2000 {
            self.state.training_log.drain(0..200);
        }
        self.state.training_log.push(line);
    }

    fn trigger_circuit_breaker_pause(&self) {
        if self.state.training_running {
            self.bridge.send(BridgeCommand::PauseTraining);
        } else if let Some(ref proc_state) = self.state.attached_process {
            if !self.state.attach_read_only {
                self.bridge
                    .send(BridgeCommand::PauseExternalRun(proc_state.pid));
            }
        }
    }

    fn ingest_synced_step(&mut self, data: SyncedStep) {
        self.state.current_step = data.step;
        if data.max_steps > 0 {
            self.state.target_steps = data.max_steps;
        }
        self.state.tokens_per_second = data.tok_per_sec;
        self.state.record_tok_per_sec(data.tok_per_sec);
        self.state.step_time_ms = data.step_time_ms;
        self.state.learning_rate = data.learning_rate;
        self.state.gradient_norm = data.gradient_norm;
        self.state.boundary_kib = data.boundary_kib;
        self.state.rpc_ms = data.rpc_ms;
        self.state.live_vram_bytes = data.vram_bytes;
        if data.boundary_kib > 0.0 {
            let ep = self.state.worker_endpoint.clone();
            self.state.tunnel_bridge.record_pipeline_step_traffic(
                &ep,
                data.boundary_kib,
                data.rpc_ms,
            );
        }

        if let Some(loss) = data.train_loss {
            if let Some(msg) = self.state.check_circuit_breaker(data.step, loss) {
                self.push_training_log(format!("[CIRCUIT BREAKER] {msg}"));
                self.state.last_error = Some(msg);
                self.trigger_circuit_breaker_pause();
            }
            if self
                .state
                .loss_points
                .last()
                .is_none_or(|last| (last[0] as usize) != data.step)
            {
                self.state.loss_points.push([data.step as f64, loss as f64]);
            }
        }
        if let Some(val_loss) = data.val_loss {
            if self
                .state
                .validation_points
                .last()
                .is_none_or(|last| (last[0] as usize) != data.step)
            {
                self.state
                    .validation_points
                    .push([data.step as f64, val_loss as f64]);
            }
        }
        if data.step == 1 || data.step.is_multiple_of(10) || data.val_loss.is_some() {
            let loss_txt = data
                .train_loss
                .map(|l| format!("{l:.4}"))
                .unwrap_or_else(|| "n/a".into());
            self.push_training_log(format!(
                "[SYNC {:05}/{}] loss: {} | {:.1} tok/s | {:.1} ms | grad {:.4}",
                data.step,
                data.max_steps,
                loss_txt,
                data.tok_per_sec,
                data.step_time_ms,
                data.gradient_norm
            ));
        }
    }

    fn handle_agent_invoke_action(
        &mut self,
        action: &str,
        params: serde_json::Value,
    ) -> Result<(), String> {
        use crate::bridge::BridgeCommand;
        let p = &params;
        let s = |k: &str| p.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
        let _b = |k: &str, d: bool| p.get(k).and_then(|v| v.as_bool()).unwrap_or(d);
        let u = |k: &str, d: usize| p.get(k).and_then(|v| v.as_u64()).unwrap_or(d as u64) as usize;
        match action {
            "probe_hardware" => {
                self.bridge.send(BridgeCommand::ProbeHardware);
                self.state.agent.status_line = "Probing hardware…".into();
            }
            "scan_checkpoints" => {
                let dir = s("dir");
                let dir = if dir.trim().is_empty() {
                    std::path::PathBuf::from(self.state.training.checkpoint_dir.clone())
                } else {
                    std::path::PathBuf::from(dir)
                };
                self.bridge.send(BridgeCommand::ScanCheckpoints(dir));
                self.state.agent.status_line = "Scanning checkpoints…".into();
            }
            "scan_datasets" => {
                let dir = s("dir");
                let dir = if dir.trim().is_empty() {
                    std::path::PathBuf::from(".")
                } else {
                    std::path::PathBuf::from(dir)
                };
                self.bridge.send(BridgeCommand::ScanDatasets(dir));
                self.state.agent.status_line = "Scanning datasets…".into();
            }
            "load_image_history" => {
                self.bridge.send(BridgeCommand::LoadImageHistory);
                self.state.agent.status_line = "Loading image history…".into();
            }
            "load_security_audits" => {
                self.bridge.send(BridgeCommand::LoadSecurityAudits);
                self.state.agent.status_line = "Loading security audits…".into();
            }
            "scan_secrets" => {
                let pth = std::path::PathBuf::from(if s("path").is_empty() {
                    ".".into()
                } else {
                    s("path")
                });
                self.bridge.send(BridgeCommand::ScanSecrets(pth));
                self.state.agent.status_line = "Scanning secrets…".into();
            }
            "verify_security_audit_ledger" => {
                self.bridge.send(BridgeCommand::VerifySecurityAuditLedger);
                self.state.agent.status_line = "Verifying audit ledger…".into();
            }
            "run_kernel_probe" => {
                self.bridge.send(BridgeCommand::RunKernelProbe);
                self.state.agent.status_line = "Running kernel probe…".into();
            }
            "run_cubecl_probe" => {
                self.bridge.send(BridgeCommand::RunCubeclProbe);
                self.state.agent.status_line = "Running CubeCL probe…".into();
            }
            "run_deterministic_suite" => {
                self.bridge.send(BridgeCommand::RunDeterministicSuite);
                self.state.agent.status_line = "Running deterministic suite…".into();
            }
            "clear_diffusion_cache" => {
                self.bridge.send(BridgeCommand::ClearDiffusionCache);
                self.state.agent.status_line = "Clearing diffusion cache…".into();
            }
            "probe_voice_env" => {
                self.bridge.send(BridgeCommand::ProbeVoiceEnv);
                self.state.agent.status_line = "Probing voice env…".into();
            }
            "run_watchdog" => {
                let request_id = self.state.agent.next_watchdog_req_id();
                let run_id = self
                    .state
                    .attached_process
                    .as_ref()
                    .map(|p| p.run_id.clone());
                let worker = (!self.state.worker_endpoint.trim().is_empty())
                    .then(|| self.state.worker_endpoint.trim().to_string());
                self.bridge.send(BridgeCommand::RunAgentWatchdog {
                    request_id,
                    active_run_id: run_id,
                    worker_endpoint: worker,
                });
                self.state.agent.status_line = "Running watchdog…".into();
            }
            "export_agent_sft" => {
                self.bridge.send(BridgeCommand::ExportAgentSftDataset);
                self.state.agent.status_line = "Exporting agent SFT…".into();
            }
            "kill_all_cli_runs" => {
                self.bridge.send(BridgeCommand::KillAllCliRuns);
                self.state.training_running = false;
                self.state.attached_process = None;
                self.state.agent.status_line = "Killed CLI runs.".into();
            }
            "flush_stale_runs" => {
                self.bridge.send(BridgeCommand::FlushStaleRuns);
                self.state.agent.status_line = "Flushing stale runs…".into();
            }
            "scan_external_runs" => {
                self.bridge.send(BridgeCommand::ScanExternalRuns);
                self.state.agent.status_line = "Scanning external runs…".into();
            }
            "detach_external_run" => {
                self.bridge.send(BridgeCommand::DetachExternalRun);
                self.state.agent.status_line = "Detach requested.".into();
            }
            "stop_worker_host" => {
                self.bridge.send(BridgeCommand::StopWorkerHost);
                self.state.agent.status_line = "Stopping worker host…".into();
            }
            "start_worker_host" => {
                let listen = if s("listen").is_empty() {
                    "0.0.0.0:50051".into()
                } else {
                    s("listen")
                };
                self.bridge.send(BridgeCommand::StartWorkerHost { listen });
                self.state.agent.status_line = "Starting worker host…".into();
            }
            "probe_node" => {
                let ep = s("endpoint");
                if ep.is_empty() {
                    return Err("endpoint required".into());
                }
                self.bridge.send(BridgeCommand::ProbeNode(ep));
                self.state.agent.status_line = "Probing node…".into();
            }
            "load_latest_db_run" => {
                let preset = if s("preset").is_empty() {
                    "vlm".into()
                } else {
                    s("preset")
                };
                self.bridge.send(BridgeCommand::LoadLatestDbRun { preset });
                self.state.agent.status_line = "Loading latest DB run…".into();
            }
            "inspect_checkpoint_for_export" => {
                let path = s("path");
                if path.is_empty() {
                    return Err("path required".into());
                }
                self.bridge.send(BridgeCommand::InspectCheckpointForExport(
                    std::path::PathBuf::from(path),
                ));
                self.state.agent.status_line = "Inspecting checkpoint…".into();
            }
            "planner_load" => {
                let path = s("path");
                if path.is_empty() {
                    return Err("path required".into());
                }
                self.bridge
                    .send(BridgeCommand::LoadPlan(std::path::PathBuf::from(path)));
                self.state.agent.status_line = "Loading plan…".into();
            }
            "tokenize_dataset" => {
                let input = s("input");
                let output = s("output");
                if input.is_empty() || output.is_empty() {
                    return Err("input and output required".into());
                }
                self.bridge.send(BridgeCommand::TokenizeDataset {
                    input: std::path::PathBuf::from(input),
                    output: std::path::PathBuf::from(output),
                    tokenizer_path: if s("tokenizer_path").is_empty() {
                        None
                    } else {
                        Some(std::path::PathBuf::from(s("tokenizer_path")))
                    },
                    vocab_size: u("vocab_size", 8192),
                    worker_endpoint: if s("worker_endpoint").is_empty() {
                        None
                    } else {
                        Some(s("worker_endpoint"))
                    },
                });
                self.state.agent.status_line = "Tokenizing dataset…".into();
            }
            "validate_dataset" => {
                let path = s("path");
                if path.is_empty() {
                    return Err("path required".into());
                }
                self.bridge.send(BridgeCommand::ValidateDataset {
                    path: std::path::PathBuf::from(path),
                    vocab_size: u("vocab_size", 8192),
                });
                self.state.agent.status_line = "Validating dataset…".into();
            }
            "save_persisted_state" => {
                self.state.to_persisted().save();
                self.state.agent.status_line = "Saved UI state.".into();
            }
            _ => return Err(format!("unknown action: {action}")),
        }
        Ok(())
    }

    fn apply_agent_ui_field(
        &mut self,
        section: &str,
        field: &str,
        value: &serde_json::Value,
    ) -> Result<(), String> {
        let vs = match value {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Bool(b) => {
                if *b {
                    "true".into()
                } else {
                    "false".into()
                }
            }
            serde_json::Value::Number(n) => n.to_string(),
            _ => return Err("value must be string/bool/number".into()),
        };
        let vb = match value {
            serde_json::Value::Bool(b) => *b,
            serde_json::Value::String(s) => matches!(s.as_str(), "1" | "true" | "yes" | "on"),
            _ => false,
        };
        match section {
            "training" => {
                let t = &mut self.state.training;
                match field {
                    "data"=>t.data=vs, "val_data"=>t.val_data=vs, "vision_data"=>t.vision_data=vs, "val_vision_data"=>t.val_vision_data=vs,
                    "checkpoint_dir"=>t.checkpoint_dir=vs, "resume"=>t.resume=vs, "warm_start"=>t.warm_start=vs, "execution_plan"=>t.execution_plan=vs,
                    "worker"=>t.worker=vs, "tokenizer_path"=>t.tokenizer_path=vs, "vision_checkpoint"=>t.vision_checkpoint=vs, "clip_vision_model"=>t.clip_vision_model=vs,
                    "model_size"=>t.model_size=vs, "backend"=>t.backend=vs, "training_mode"=>t.training_mode=vs, "tokenizer"=>t.tokenizer=vs,
                    "split_mode"=>t.split_mode=vs, "gradient_checkpointing"=>t.gradient_checkpointing=vs, "boundary_dtype"=>t.boundary_dtype=vs, "amp"=>t.amp=vs,
                    "worker_backend"=>t.worker_backend=vs, "learning_rate"=>t.learning_rate=vs, "grad_clip"=>t.grad_clip=vs, "steps"=>t.steps=vs, "interval"=>t.interval=vs,
                    "keep"=>t.keep=vs, "seq_len"=>t.seq_len=vs, "batch_size"=>t.batch_size=vs, "micro_batches"=>t.micro_batches=vs, "eval_interval"=>t.eval_interval=vs,
                    "eval_steps"=>t.eval_steps=vs, "d_model"=>t.d_model=vs, "layers"=>t.layers=vs, "heads"=>t.heads=vs, "d_ff"=>t.d_ff=vs, "vocab_size"=>t.vocab_size=vs,
                    "seed"=>t.seed=vs, "vision_lr"=>t.vision_lr=vs, "llm_lr"=>t.llm_lr=vs, "vision_image_size"=>t.vision_image_size=vs, "vision_patch_size"=>t.vision_patch_size=vs,
                    "vision_dim"=>t.vision_dim=vs, "vision_layers"=>t.vision_layers=vs, "vision_heads"=>t.vision_heads=vs, "stage_split_layer"=>t.stage_split_layer=vs,
                    "tensor_split"=>t.tensor_split=vs, "expected_data_sha256"=>t.expected_data_sha256=vs,
                    "distributed"=>t.distributed=vb, "freeze_llm"=>t.freeze_llm=vb,
                    _=>return Err(format!("unknown training field: {field}")),
                }
            }
            "inference" => {
                let i = &mut self.state;
                match field {
                    "inference_prompt"|"prompt"=>i.inference_prompt=vs,
                    "inference_checkpoint"|"checkpoint"=>i.inference_checkpoint=vs,
                    "inference_tokenizer_path"|"tokenizer_path"=>i.inference_tokenizer_path=vs,
                    "inference_image_path"|"image_path"=>i.inference_image_path=vs,
                    "inference_vision_checkpoint"|"vision_checkpoint"=>i.inference_vision_checkpoint=vs,
                    "inference_worker_endpoint"|"remote_worker_endpoint"=>i.inference_worker_endpoint=vs,
                    "inference_tokens"|"max_tokens"=>i.inference_tokens=vs,
                    "inference_temperature"|"temperature"=>i.inference_temperature=vs,
                    "inference_top_k"|"top_k"=>i.inference_top_k=vs,
                    "inference_top_p"|"top_p"=>i.inference_top_p=vs,
                    "inference_repeat_penalty"|"repeat_penalty"=>i.inference_repeat_penalty=vs,
                    "inference_seed"|"seed"=>i.inference_seed=vs,
                    "inference_stop_sequence"|"stop_sequence"=>i.inference_stop_sequence=vs,
                    "inference_kernel_backend"|"kernel_backend"=>i.inference_kernel_backend=vs,
                    "inference_compare_kernels"=>i.inference_compare_kernels=vb,
                    "inference_stop_on_double_newline"=>i.inference_stop_on_double_newline=vb,
                    _=>return Err(format!("unknown inference field: {field}")),
                }
            }
            "image_studio" => {
                let s0 = &mut self.state.image_studio;
                match field {
                    "prompt"=>s0.prompt=vs,
                    "negative_prompt"=>s0.negative_prompt=vs,
                    "workflow_mode"=>s0.workflow_mode=vs,
                    "seed"=>s0.seed=vs,
                    "width"=>s0.width=vs,
                    "height"=>s0.height=vs,
                    "steps"=>s0.steps=vs,
                    "cfg_scale"=>s0.cfg_scale=vs,
                    "sampler"=>s0.sampler=vs,
                    "scheduler"=>s0.scheduler=vs,
                    _=>return Err(format!("unknown image_studio field: {field} (supported: prompt,negative_prompt,workflow_mode,seed,width,height,steps,cfg_scale,sampler,scheduler)")),
                }
            }
            "model_export" => {
                let m = &mut self.state.model_export;
                match field {
                    "checkpoint_path"=>m.checkpoint_path=vs, "model_name"=>m.model_name=vs, "output_path"=>m.output_path=vs, "tokenizer_path"=>m.tokenizer_path=vs,
                    "overwrite"=>m.overwrite=vb,
                    "format"=> {
                        m.format = match vs.as_str() {
                            "gguf_f32" => zigma_core::inference::model_exporter::ExportFormat::GgufF32,
                            "gguf_q8_0" => zigma_core::inference::model_exporter::ExportFormat::GgufQ8_0,
                            "safetensors_f16" => zigma_core::inference::model_exporter::ExportFormat::SafetensorsF16,
                            "safetensors_f32" => zigma_core::inference::model_exporter::ExportFormat::SafetensorsF32,
                            _=>return Err("unknown format (gguf_f32|gguf_q8_0|safetensors_f16|safetensors_f32)".into()),
                        };
                    }
                    _=>return Err(format!("unknown model_export field: {field}")),
                }
            }
            "planner" => {
                let p0 = &mut self.state;
                match field {
                    "planner_model"=>p0.planner_model=vs, "planner_split_mode"=>p0.planner_split_mode=vs, "planner_split_layer"=>p0.planner_split_layer=vs,
                    "planner_tensor_split"=>p0.planner_tensor_split=vs, "planner_layers"=>p0.planner_layers=vs, "planner_heads"=>p0.planner_heads=vs,
                    "planner_kv_heads"=>p0.planner_kv_heads=vs, "planner_hidden"=>p0.planner_hidden=vs, "planner_ff"=>p0.planner_ff=vs,
                    "planner_vocab_size"=>p0.planner_vocab_size=vs, "planner_batch"=>p0.planner_batch=vs, "planner_seq"=>p0.planner_seq=vs,
                    "planner_coordinator_vram"=>p0.planner_coordinator_vram=vs, "planner_coordinator_free"=>p0.planner_coordinator_free=vs,
                    "planner_worker_vram"=>p0.planner_worker_vram=vs, "planner_worker_free"=>p0.planner_worker_free=vs,
                    "planner_worker_adapter"=>p0.planner_worker_adapter=vs, "planner_link_bandwidth"=>p0.planner_link_bandwidth=vs,
                    "planner_link_latency"=>p0.planner_link_latency=vs, "planner_link_p2p"=>p0.planner_link_p2p=vb,
                    "planner_lora_rank"=>p0.planner_lora_rank=vs, "planner_lora_alpha"=>p0.planner_lora_alpha=vs, "planner_lora_targets"=>p0.planner_lora_targets=vs,
                    "planner_lora_mode"=>p0.planner_lora_mode=vs, "planner_plan_path"=>p0.planner_plan_path=vs, "planner_output"=>p0.planner_output=vs,
                    _=>return Err(format!("unknown planner field: {field}")),
                }
            }
            "agent" => {
                let a = &mut self.state.agent;
                match field {
                    "persona"=>a.persona=vs, "backend_mode"=>a.backend_mode=vs, "local_model_path"=>a.local_model_path=vs, "local_tokenizer_path"=>a.local_tokenizer_path=vs,
                    "remote_node_endpoint"=>a.remote_node_endpoint=vs, "remote_model_name"=>a.remote_model_name=vs, "api_base_url"=>a.api_base_url=vs, "api_model"=>a.api_model=vs,
                    "api_key"=>a.api_key=vs, "temperature"=>a.temperature=vs, "max_tokens"=>a.max_tokens=vs,
                    "tools_enabled"=>a.tools_enabled=vb, "attach_active_context"=>a.attach_active_context=vb, "auto_learn_enabled"=>a.auto_learn_enabled=vb,
                    _=>return Err(format!("unknown agent field: {field}")),
                }
            }
            "settings" => {
                match field {
                    "checkpoint_dir"=>self.state.training.checkpoint_dir = vs,
                    "worker_endpoint"=>self.state.worker_endpoint = vs,
                    "preflight_security_gate"=>self.state.preflight_security_gate = vb,
                    "circuit_breaker_enabled"=>self.state.circuit_breaker_enabled = vb,
                    "attach_read_only"=>self.state.attach_read_only = vb,
                    _=>return Err(format!("unknown settings field: {field}")),
                }
            }
            _ => return Err(format!("unknown section: {section} (use training|inference|image_studio|model_export|planner|agent|settings)")),
        }
        Ok(())
    }

    fn trigger_completion_signal(&mut self, view: View, label: &str, rgb: [u8; 3], is_error: bool) {
        let pref = self.state.notification_config.pref_for(view);
        if !pref.enabled {
            return;
        }
        let final_label = if !is_error && !pref.custom_label.trim().is_empty() {
            pref.custom_label.trim().to_string()
        } else {
            label.to_string()
        };
        let final_rgb = if is_error { rgb } else { pref.color };
        let now = zigma_core::db::now_ms();
        self.state.completion_signal = Some((final_label.clone(), final_rgb, now));
        self.state.tab_notifications.insert(
            view,
            crate::state::TabNotification {
                view,
                label: final_label,
                rgb: final_rgb,
                is_error,
                triggered_at_ms: now,
            },
        );
        if self.state.completion_sound_enabled {
            #[cfg(target_os = "macos")]
            {
                let tab_sound = pref.sound_name.trim();
                if !tab_sound.eq_ignore_ascii_case("Mute") {
                    let sound_name = if is_error {
                        "Basso"
                    } else if !tab_sound.is_empty() && !tab_sound.eq_ignore_ascii_case("Default") {
                        tab_sound
                    } else if self.state.notification_config.sound_name.trim().is_empty() {
                        "Glass"
                    } else {
                        self.state.notification_config.sound_name.trim()
                    };
                    let sound = format!("/System/Library/Sounds/{sound_name}.aiff");
                    // Run `status()` on a detached thread so the child is reaped and never leaks zombies.
                    let _ = std::thread::Builder::new()
                        .name("zigma-afplay".into())
                        .spawn(move || {
                            let _ = std::process::Command::new("afplay").arg(sound).status();
                        });
                }
            }
            #[cfg(not(target_os = "macos"))]
            let _ = is_error;
        }
    }

    fn active_display_notification(&self) -> Option<crate::state::TabNotification> {
        if let Some(cur) = self.state.tab_notifications.get(&self.state.view) {
            return Some(cur.clone());
        }
        self.state
            .tab_notifications
            .values()
            .max_by_key(|n| n.triggered_at_ms)
            .cloned()
    }

    fn draw_completion_beacon(&mut self, ui: &mut egui::Ui) {
        let is_busy = self.state.training_running
            || self.state.image_studio.is_generating
            || self.state.image_studio.lora_trainer.is_training
            || self.state.dataset_busy
            || self.state.agent.is_generating;

        let t = ui.input(|i| i.time);
        let pulse = if self.state.notification_config.pulse_animation {
            ((t * 4.0).sin() as f32 * 0.5 + 0.5).clamp(0.0, 1.0)
        } else {
            0.7
        };
        let is_compact =
            self.state.notification_config.size == crate::state::NotificationSize::Compact;
        let orb_box = if is_compact { 18.0 } else { 26.0 };
        let orb_r = if is_compact { 5.0 } else { 7.5 };
        let halo_r = if is_compact { 8.5 } else { 12.5 };
        let font_size = if is_compact { 12.0 } else { 14.5 };

        if let Some(notif) = self.active_display_notification() {
            let rgb = notif.rgb;
            let accent = egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
            let fill = egui::Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], 32);
            let total_alerts = self.state.tab_notifications.len();

            egui::Frame::new()
                .fill(fill)
                .stroke(egui::Stroke::new(1.5, accent))
                .corner_radius(egui::CornerRadius::same(8))
                .inner_margin(egui::Margin::symmetric(
                    if is_compact { 6 } else { 10 },
                    if is_compact { 2 } else { 4 },
                ))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let (rect, resp) = ui.allocate_exact_size(
                            egui::vec2(orb_box, orb_box),
                            egui::Sense::click(),
                        );
                        let center = rect.center();
                        let halo_alpha = (70.0 + pulse * 140.0) as u8;
                        ui.painter().circle_filled(
                            center,
                            halo_r,
                            egui::Color32::from_rgba_unmultiplied(
                                rgb[0], rgb[1], rgb[2], halo_alpha,
                            ),
                        );
                        ui.painter().circle_filled(center, orb_r, accent);

                        let err_prefix = if notif.is_error { "⚠ " } else { "" };
                        let title_text = if total_alerts > 1 {
                            format!(
                                "{err_prefix}[{}] {}  (+{})",
                                notif.view.label(),
                                notif.label,
                                total_alerts - 1
                            )
                        } else {
                            format!("{err_prefix}[{}] {}", notif.view.label(), notif.label)
                        };
                        let jump_btn = ui
                            .button(
                                RichText::new(title_text)
                                    .size(font_size)
                                    .strong()
                                    .color(accent),
                            )
                            .on_hover_text("Click to jump to this tab");
                        if jump_btn.clicked() {
                            self.state.view = notif.view;
                        }
                        if ui
                            .button(RichText::new("×").size(font_size).strong().color(accent))
                            .on_hover_text("Clear this tab notification")
                            .clicked()
                            || resp.clicked()
                        {
                            self.state.tab_notifications.remove(&notif.view);
                            if self.state.tab_notifications.is_empty() {
                                self.state.completion_signal = None;
                            }
                        }
                        if total_alerts > 1
                            && ui
                                .small_button("Clear All")
                                .on_hover_text("Clear all tab notifications")
                                .clicked()
                        {
                            self.state.tab_notifications.clear();
                            self.state.completion_signal = None;
                        }
                    });
                });
            if self.state.notification_config.pulse_animation {
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_millis(120));
            }
        } else if self.state.notification_config.always_visible {
            let (bg, border, fg, status_text) = if is_busy {
                (
                    egui::Color32::from_rgba_unmultiplied(250, 185, 60, 24),
                    egui::Color32::from_rgb(250, 185, 60),
                    egui::Color32::from_rgb(250, 200, 95),
                    "Working…",
                )
            } else {
                (
                    palette::BG_CARD_RAISED,
                    palette::BORDER_STRONG,
                    palette::TEXT_SECONDARY,
                    "Notifications Ready",
                )
            };
            egui::Frame::new()
                .fill(bg)
                .stroke(egui::Stroke::new(1.0, border))
                .corner_radius(egui::CornerRadius::same(8))
                .inner_margin(egui::Margin::symmetric(
                    if is_compact { 6 } else { 10 },
                    if is_compact { 2 } else { 4 },
                ))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let (rect, _) = ui.allocate_exact_size(
                            egui::vec2(orb_box, orb_box),
                            egui::Sense::hover(),
                        );
                        let center = rect.center();
                        if is_busy {
                            let halo_alpha = (55.0 + pulse * 105.0) as u8;
                            ui.painter().circle_filled(
                                center,
                                halo_r * 0.85,
                                egui::Color32::from_rgba_unmultiplied(250, 185, 60, halo_alpha),
                            );
                            ui.painter().circle_filled(center, orb_r * 0.85, border);
                            if self.state.notification_config.pulse_animation {
                                ui.ctx()
                                    .request_repaint_after(std::time::Duration::from_millis(120));
                            }
                        } else {
                            ui.painter().circle_filled(
                                center,
                                orb_r * 0.75,
                                egui::Color32::from_rgb(85, 100, 118),
                            );
                        }
                        ui.label(
                            RichText::new(status_text)
                                .size(font_size - 0.5)
                                .strong()
                                .color(fg),
                        );
                    });
                });
        }

        let sound_icon = if self.state.completion_sound_enabled {
            "🔔"
        } else {
            "🔕"
        };
        if ui
            .button(RichText::new(sound_icon).size(font_size))
            .on_hover_text(if self.state.completion_sound_enabled {
                "Completion chime ON (click to mute)"
            } else {
                "Completion chime MUTED (click to unmute)"
            })
            .clicked()
        {
            self.state.completion_sound_enabled = !self.state.completion_sound_enabled;
            self.state.to_persisted().save();
        }
        if ui
            .button(RichText::new("🎛").size(font_size))
            .on_hover_text("Customize notifications, size & per-tab colors")
            .clicked()
        {
            self.state.notification_settings_open = !self.state.notification_settings_open;
        }
    }

    fn draw_notification_customizer_window(&mut self, ctx: &egui::Context) {
        if !self.state.notification_settings_open {
            return;
        }
        let mut open = self.state.notification_settings_open;
        let mut changed = false;
        let mut test_view: Option<View> = None;

        egui::Window::new("🔔 Notification Customizer")
            .open(&mut open)
            .resizable(true)
            .default_width(640.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Size:").strong());
                    for sz in [
                        crate::state::NotificationSize::Compact,
                        crate::state::NotificationSize::Large,
                        crate::state::NotificationSize::Banner,
                    ] {
                        if ui
                            .selectable_value(
                                &mut self.state.notification_config.size,
                                sz,
                                sz.label(),
                            )
                            .changed()
                        {
                            changed = true;
                        }
                    }
                });

                ui.horizontal_wrapped(|ui| {
                    changed |= ui
                        .checkbox(
                            &mut self.state.notification_config.always_visible,
                            "Always visible",
                        )
                        .changed();
                    changed |= ui
                        .checkbox(
                            &mut self.state.notification_config.show_tab_badges,
                            "Per-tab badges",
                        )
                        .changed();
                    changed |= ui
                        .checkbox(
                            &mut self.state.notification_config.pulse_animation,
                            "Pulse animation",
                        )
                        .changed();
                    changed |= ui
                        .checkbox(
                            &mut self.state.notification_config.auto_clear_on_visit,
                            "Auto-clear on tab visit",
                        )
                        .changed();
                    changed |= ui
                        .checkbox(&mut self.state.completion_sound_enabled, "Sound")
                        .changed();
                });

                ui.horizontal(|ui| {
                    ui.label("Default Sound:");
                    egui::ComboBox::from_id_salt("notif_sound_select")
                        .selected_text(&self.state.notification_config.sound_name)
                        .show_ui(ui, |ui| {
                            for name in [
                                "Glass",
                                "Ping",
                                "Hero",
                                "Submarine",
                                "Funk",
                                "Pop",
                                "Purr",
                                "Tink",
                                "Blow",
                                "Bottle",
                                "Frog",
                                "Morse",
                                "Sosumi",
                            ] {
                                if ui
                                    .selectable_value(
                                        &mut self.state.notification_config.sound_name,
                                        name.to_string(),
                                        name,
                                    )
                                    .changed()
                                {
                                    changed = true;
                                }
                            }
                        });
                    if ui.button("Clear Active Alerts").clicked() {
                        self.state.tab_notifications.clear();
                        self.state.completion_signal = None;
                    }
                });

                ui.separator();
                ui.label(RichText::new("Per-Tab Notification Settings").strong());
                egui::ScrollArea::vertical()
                    .max_height(280.0)
                    .show(ui, |ui| {
                        egui::Grid::new("notif_per_tab_grid")
                            .num_columns(5)
                            .spacing([8.0, 6.0])
                            .show(ui, |ui| {
                                for view in View::ALL {
                                    let pref = self.state.notification_config.pref_mut(view);
                                    changed |=
                                        ui.checkbox(&mut pref.enabled, view.label()).changed();
                                    changed |= ui.color_edit_button_srgb(&mut pref.color).changed();
                                    changed |= ui
                                        .add(
                                            egui::TextEdit::singleline(&mut pref.custom_label)
                                                .desired_width(130.0)
                                                .hint_text("Default label"),
                                        )
                                        .changed();
                                    egui::ComboBox::from_id_salt(("notif_tab_sound", view.key()))
                                        .width(96.0)
                                        .selected_text(if pref.sound_name.trim().is_empty() {
                                            "Default"
                                        } else {
                                            pref.sound_name.as_str()
                                        })
                                        .show_ui(ui, |ui| {
                                            for sname in [
                                                "Default",
                                                "Mute",
                                                "Glass",
                                                "Ping",
                                                "Hero",
                                                "Submarine",
                                                "Funk",
                                                "Pop",
                                                "Purr",
                                                "Tink",
                                                "Blow",
                                                "Bottle",
                                                "Frog",
                                                "Morse",
                                                "Sosumi",
                                            ] {
                                                if ui
                                                    .selectable_value(
                                                        &mut pref.sound_name,
                                                        sname.to_string(),
                                                        sname,
                                                    )
                                                    .changed()
                                                {
                                                    changed = true;
                                                }
                                            }
                                        });
                                    if ui.small_button("🔔 Test").clicked() {
                                        test_view = Some(view);
                                    }
                                    ui.end_row();
                                }
                            });
                    });
            });

        self.state.notification_settings_open = open;
        if changed {
            self.state.to_persisted().save();
        }
        if let Some(v) = test_view {
            let msg = format!("{} Ready", v.label());
            let rgb = self.state.notification_config.pref_for(v).color;
            self.trigger_completion_signal(v, &msg, rgb, false);
        }
    }

    fn tick_agent_scheduler(&mut self, ctx: &egui::Context) {
        if !self.state.agent.schedule_store.has_enabled_tasks() {
            return;
        }
        let now = crate::agent_state::now_ms();
        if now - self.state.agent.last_schedule_poll_ms >= 1_000 {
            self.state.agent.last_schedule_poll_ms = now;
            let due = self.state.agent.schedule_store.poll_due_tasks(now);
            if !due.is_empty() {
                self.state.agent.schedule_store.save_default();
                for task in due {
                    match task.action {
                        crate::agent_scheduler::ScheduledAction::UiAction { action, params } => {
                            if let Err(e) = self.handle_agent_invoke_action(&action, params) {
                                self.state.agent.status_line =
                                    format!("Scheduled action '{}' error: {e}", task.name);
                            } else {
                                self.state.agent.status_line =
                                    format!("⏰ Ran scheduled action '{}'.", task.name);
                            }
                        }
                        crate::agent_scheduler::ScheduledAction::AgentPrompt { prompt } => {
                            if self.state.agent.is_generating {
                                self.state
                                    .agent
                                    .pending_scheduled_prompts
                                    .push_back((task.name, prompt));
                            } else {
                                let msg = format!("⏰ [Scheduled: {}] {prompt}", task.name);
                                crate::views::agent::dispatch_agent_prompt(
                                    &mut self.state,
                                    &self.bridge,
                                    msg,
                                    "",
                                );
                            }
                        }
                    }
                }
            }
        }
        // Wake up near the next due prompt task instead of forcing 1-second repaints while idle.
        if let Some(earliest_next) = self
            .state
            .agent
            .schedule_store
            .tasks
            .iter()
            .filter(|t| t.enabled)
            .map(|t| t.next_fire_ms)
            .min()
        {
            let wait_ms = (earliest_next - now).clamp(1_000, 30_000) as u64;
            ctx.request_repaint_after(std::time::Duration::from_millis(wait_ms));
        }
    }
}

struct SyncedStep {
    step: usize,
    max_steps: usize,
    train_loss: Option<f32>,
    val_loss: Option<f32>,
    tok_per_sec: f64,
    step_time_ms: f64,
    learning_rate: f64,
    gradient_norm: f64,
    boundary_kib: f64,
    rpc_ms: f64,
    vram_bytes: Option<u64>,
}

impl Drop for ZigmaApp {
    fn drop(&mut self) {
        self.state.to_persisted().save();
        self.profile_store.save_last_used(&self.state);
        self.state.tunnel_bridge.disconnect_live_grpc();
        self.bridge.shutdown();
    }
}

impl eframe::App for ZigmaApp {
    fn ui(&mut self, root_ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = root_ui.ctx().clone();
        if !self.theme_applied {
            theme::apply(&ctx);
            self.theme_applied = true;
        }
        #[cfg(target_os = "macos")]
        match crate::macos_menu::take_action() {
            Some(1) => egui::gui_zoom::zoom_in(&ctx),
            Some(2) => egui::gui_zoom::zoom_out(&ctx),
            Some(3) => ctx.set_zoom_factor(1.0),
            _ => {}
        }
        self.apply_events();
        self.tick_agent_scheduler(&ctx);

        if self.logo_texture.is_none() {
            if let Ok(img) = image::load_from_memory(include_bytes!("../assets/zigma_logo.png")) {
                let rgba = img.to_rgba8();
                let (w, h) = rgba.dimensions();
                let color_image = egui::ColorImage::from_rgba_unmultiplied(
                    [w as usize, h as usize],
                    &rgba.into_raw(),
                );
                self.logo_texture =
                    Some(ctx.load_texture("zigma_logo", color_image, egui::TextureOptions::LINEAR));
            }
        }

        // Sync cached video-frame GPU texture slots with `video_frames_rev` (evicts immediately
        // when video frames are cleared or replaced).
        if self.studio_video_loaded_rev != self.state.image_studio.video_frames_rev
            || self.studio_video_textures.len() != self.state.image_studio.video_frames_png.len()
        {
            self.studio_video_loaded_rev = self.state.image_studio.video_frames_rev;
            self.studio_video_textures =
                vec![None; self.state.image_studio.video_frames_png.len()];
        }

        // Advance looping video playback in Image Studio viewport (reuses cached GPU textures;
        // zero per-frame PNG clones, decodes, or texture recreate/drop churn after loop 1).
        if self.state.view == View::ImageStudio
            && self.state.image_studio.video_playing
            && self.state.image_studio.video_frames_png.len() > 1
            && !self.state.image_studio.is_generating
        {
            let fps = self
                .state
                .image_studio
                .fps
                .parse::<u64>()
                .unwrap_or(12)
                .clamp(1, 60);
            let frame_interval_ms = (1000 / fps).max(16) as i64;
            let now = zigma_core::db::now_ms();
            if now - self.state.image_studio.last_frame_tick_ms >= frame_interval_ms {
                self.state.image_studio.last_frame_tick_ms = now;
                self.state.image_studio.active_video_frame_idx =
                    (self.state.image_studio.active_video_frame_idx + 1)
                        % self.state.image_studio.video_frames_png.len();
            }
            ctx.request_repaint_after(std::time::Duration::from_millis(frame_interval_ms as u64));
        }

        // Lazily decode the active video frame into its cached GPU texture when showing video.
        let showing_video_frame = self.state.image_studio.live_preview_png_bytes.is_none()
            && !self.state.image_studio.video_frames_png.is_empty();
        if showing_video_frame {
            let idx = self
                .state
                .image_studio
                .active_video_frame_idx
                .min(self.state.image_studio.video_frames_png.len().saturating_sub(1));
            self.state.image_studio.active_video_frame_idx = idx;
            if self.studio_video_textures.get(idx).is_some_and(Option::is_none) {
                if let Some(png_bytes) = self.state.image_studio.video_frames_png.get(idx) {
                    if let Ok(img) = image::load_from_memory(png_bytes) {
                        let rgba = img.to_rgba8();
                        let (w, h) = rgba.dimensions();
                        let color_image = egui::ColorImage::from_rgba_unmultiplied(
                            [w as usize, h as usize],
                            &rgba.into_raw(),
                        );
                        self.studio_video_textures[idx] = Some(ctx.load_texture(
                            format!("studio_video_frame_{idx}"),
                            color_image,
                            egui::TextureOptions::LINEAR,
                        ));
                    }
                }
            }
        } else {
            let active_png = self
                .state
                .image_studio
                .live_preview_png_bytes
                .as_deref()
                .or(self.state.image_studio.latest_png_bytes.as_deref());
            let desired_studio_key = active_png.map(bytes_fingerprint);
            if self.studio_preview_loaded_key != desired_studio_key
                || (desired_studio_key.is_some() && self.studio_preview_texture.is_none())
            {
                self.studio_preview_loaded_key = desired_studio_key;
                if let Some(png_bytes) = active_png {
                    if let Ok(img) = image::load_from_memory(png_bytes) {
                        let rgba = img.to_rgba8();
                        let (w, h) = rgba.dimensions();
                        let color_image = egui::ColorImage::from_rgba_unmultiplied(
                            [w as usize, h as usize],
                            &rgba.into_raw(),
                        );
                        if let Some(ref mut tex) = self.studio_preview_texture {
                            tex.set(color_image, egui::TextureOptions::LINEAR);
                        } else {
                            self.studio_preview_texture = Some(ctx.load_texture(
                                "studio_preview",
                                color_image,
                                egui::TextureOptions::LINEAR,
                            ));
                        }
                    }
                } else {
                    self.studio_preview_texture = None;
                }
            }
        }

        // Cache Split-Wipe "Before" texture only while Split-Wipe is enabled (zero per-frame PNG decode).
        let desired_split_key = if self.state.view == View::ImageStudio
            && self.state.image_studio.viewport_split_compare
        {
            self.state
                .image_studio
                .previous_png_bytes
                .as_deref()
                .map(bytes_fingerprint)
        } else {
            None
        };
        if self.studio_prev_split_loaded_key != desired_split_key {
            self.studio_prev_split_loaded_key = desired_split_key;
            if desired_split_key.is_some() {
                if let Some(prev_bytes) = self.state.image_studio.previous_png_bytes.as_deref() {
                    if let Ok(img) = image::load_from_memory(prev_bytes) {
                        let rgba = img.to_rgba8();
                        let (w, h) = rgba.dimensions();
                        let color_image = egui::ColorImage::from_rgba_unmultiplied(
                            [w as usize, h as usize],
                            &rgba.into_raw(),
                        );
                        if let Some(ref mut tex) = self.studio_prev_split_texture {
                            tex.set(color_image, egui::TextureOptions::LINEAR);
                        } else {
                            self.studio_prev_split_texture = Some(ctx.load_texture(
                                "zigma_viewport_prev_split",
                                color_image,
                                egui::TextureOptions::LINEAR,
                            ));
                        }
                    }
                }
            } else {
                self.studio_prev_split_texture = None;
            }
        }

        let desired_inf_key = self
            .state
            .inference_image_preview_bytes
            .as_deref()
            .map(|b| {
                let (len, hash) = bytes_fingerprint(b);
                (self.state.inference_image_path.clone(), len, hash)
            });
        if self.inference_image_loaded_key != desired_inf_key {
            self.inference_image_loaded_key = desired_inf_key;
            self.inference_image_texture = self
                .state
                .inference_image_preview_bytes
                .as_ref()
                .and_then(|bytes| image::load_from_memory(bytes).ok())
                .map(|img| {
                    let rgba = img.to_rgba8();
                    let (w, h) = rgba.dimensions();
                    let color_image = egui::ColorImage::from_rgba_unmultiplied(
                        [w as usize, h as usize],
                        &rgba.into_raw(),
                    );
                    ctx.load_texture(
                        "inference_attached_image",
                        color_image,
                        egui::TextureOptions::LINEAR,
                    )
                });
        }

        let desired_lora_key = self
            .state
            .image_studio
            .lora_trainer
            .preview_png_bytes
            .as_deref()
            .map(bytes_fingerprint);
        if self.lora_preview_loaded_key != desired_lora_key {
            self.lora_preview_loaded_key = desired_lora_key;
            if let Some(png_bytes) = self
                .state
                .image_studio
                .lora_trainer
                .preview_png_bytes
                .as_deref()
            {
                if let Ok(img) = image::load_from_memory(png_bytes) {
                    let rgba = img.to_rgba8();
                    let (w, h) = rgba.dimensions();
                    let color_image = egui::ColorImage::from_rgba_unmultiplied(
                        [w as usize, h as usize],
                        &rgba.into_raw(),
                    );
                    if let Some(ref mut tex) = self.lora_preview_texture {
                        tex.set(color_image, egui::TextureOptions::LINEAR);
                    } else {
                        self.lora_preview_texture = Some(ctx.load_texture(
                            "lora_preview",
                            color_image,
                            egui::TextureOptions::LINEAR,
                        ));
                    }
                }
            } else {
                // Drop previous run's preview immediately when cleared at start of a new LoRA run.
                self.lora_preview_texture = None;
            }
        }

        let is_active = self.state.training_running
            || self.state.attached_process.is_some()
            || self.state.inference_running
            || self.state.image_studio.is_generating
            || self.state.image_studio.lora_trainer.is_training
            || self.state.agent.is_generating
            || self.state.model_export.is_exporting
            || self.state.model_export.is_inspecting
            || self.state.probe_in_flight
            || self.state.terminal_is_running;
        let (focused, minimized) = ctx.input(|i| {
            (
                i.focused,
                i.viewport().minimized.unwrap_or(false),
            )
        });
        let repaint_ms = if is_active {
            100
        } else if minimized {
            10_000
        } else if focused {
            2_000
        } else {
            5_000
        };
        ctx.request_repaint_after(std::time::Duration::from_millis(repaint_ms));

        let endpoint = self.state.worker_endpoint.trim().to_string();
        // Clear stale stats immediately if the user switched or cleared the active worker.
        if endpoint.is_empty()
            || self.worker_stats_endpoint != endpoint
        {
            self.worker_stats = None;
            self.worker_stats_endpoint = endpoint.clone();
            self.worker_stats_last_poll = None;
        }
        let poll_interval = if is_active {
            std::time::Duration::from_secs(3)
        } else if focused {
            std::time::Duration::from_secs(5)
        } else {
            std::time::Duration::from_secs(15)
        };
        let due = self
            .worker_stats_last_poll
            .map(|t| t.elapsed() >= poll_interval)
            .unwrap_or(true);
        if due && !minimized && !endpoint.is_empty() {
            self.worker_stats_last_poll = Some(std::time::Instant::now());
            self.bridge.send(BridgeCommand::PollWorkerStats(endpoint));
        }

        let sys = self.sysmon.snapshot();
        ctx.data_mut(|d| {
            d.insert_temp(
                egui::Id::unique("zigma_sysmon_vram_bytes"),
                (sys.vram_used_bytes, sys.vram_total_bytes),
            );
        });

        let runtime_drawer_id = egui::Id::unique("runtime_controls_open");
        let mut runtime_controls_open = ctx
            .data(|d| d.get_temp::<bool>(runtime_drawer_id))
            .unwrap_or(false);

        let adapter_ok = !self.state.hardware.contains("pending")
            && !self.state.hardware.contains("unavailable");
        let adapter_err = self.state.hardware.contains("unavailable");
        let worker_ok = self.state.worker_status.contains("session=");
        let worker_err = self.state.worker_status.starts_with("unreachable")
            || self.state.worker_status.contains("failed");
        let alive_count = self
            .state
            .discovered_cli_runs
            .iter()
            .filter(|run| run.is_alive)
            .count();
        let rpc_secured = crate::rpc_token::is_configured()
            || self
                .state
                .worker_endpoint
                .trim_start()
                .starts_with("https://");

        // -----------------------------------------------------------------
        // TIER 1 & TIER 2: TOP BRAND HEADER + ILLUMINATED HORIZONTAL NAV BAR
        // -----------------------------------------------------------------
        egui::Panel::top("studio_chrome")
            .frame(
                egui::Frame::new()
                    .fill(palette::BG_HEADER)
                    .stroke(Stroke::new(1.0, palette::BORDER_SUBTLE))
                    .inner_margin(Margin::symmetric(14, 8)),
            )
            .show(root_ui, |ui| {
                views::fill_available_width(ui);

                // Tier 1: Zigma Emblem + Active Surface Title + Right Telemetry Pills
                ui.horizontal(|ui| {
                    ui_kit::draw_brand_emblem(ui, 24.0);
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!(
                            "ZIGMA STUDIO  ·  {}",
                            self.state.view.label().to_uppercase()
                        ))
                        .size(15.0)
                        .strong()
                        .color(palette::TEXT_PRIMARY),
                    );
                    ui.add_space(8.0);
                    self.draw_completion_beacon(ui);

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let drawer_label = if runtime_controls_open {
                            "⚙ Runtime ▾"
                        } else {
                            "⚙ Runtime ▸"
                        };
                        if ui
                            .button(
                                RichText::new(drawer_label)
                                    .size(11.5)
                                    .strong()
                                    .color(if runtime_controls_open {
                                        palette::CYAN
                                    } else {
                                        palette::TEXT_SECONDARY
                                    }),
                            )
                            .on_hover_text(
                                "Expand Worker Endpoint, CLI Run Sync, and Workspace Profiles",
                            )
                            .clicked()
                        {
                            runtime_controls_open = !runtime_controls_open;
                            ctx.data_mut(|d| {
                                d.insert_temp(runtime_drawer_id, runtime_controls_open)
                            });
                        }

                        if rpc_secured {
                            let is_tls = self
                                .state
                                .worker_endpoint
                                .trim_start()
                                .starts_with("https://");
                            let (pill_label, hover) = if is_tls {
                                ("🛡 RPC TLS + AUTH", "TLS transport active for worker RPC")
                            } else {
                                (
                                    "🔑 RPC BEARER AUTH (HTTP)",
                                    "Bearer RPC token configured over HTTP (enable TLS/mTLS for encrypted transport)",
                                )
                            };
                            ui_kit::status_pill(ui, pill_label, CardTone::EmeraldSecure)
                                .on_hover_text(hover);
                        } else {
                            ui_kit::status_pill(ui, "⚠ RPC AUTH UNSET", CardTone::AmberWarn)
                                .on_hover_text(
                                    "Configure ZIGMA_RPC_TOKEN before exposing non-loopback workers",
                                );
                        }

                        let worker_pill_tone = if worker_ok {
                            CardTone::CyanNode
                        } else if worker_err {
                            CardTone::CoralDanger
                        } else {
                            CardTone::Neutral
                        };
                        let worker_pill_label = if worker_ok {
                            "WORKER: LINKED"
                        } else if worker_err {
                            "WORKER: OFFLINE"
                        } else {
                            "WORKER: LOCAL"
                        };
                        ui_kit::status_pill(ui, worker_pill_label, worker_pill_tone)
                            .on_hover_text(&self.state.worker_status);

                        let gpu_pill_tone = if adapter_err {
                            CardTone::AmberWarn
                        } else {
                            let _ = adapter_ok;
                            CardTone::Neutral
                        };
                        ui_kit::status_pill(
                            ui,
                            if adapter_err {
                                "GPU: UNAVAILABLE"
                            } else {
                                "GPU: READY"
                            },
                            gpu_pill_tone,
                        )
                        .on_hover_text(&self.state.hardware);

                        if alive_count > 0 {
                            ui_kit::status_pill(
                                ui,
                                &format!("CLI RUNS: {alive_count} LIVE"),
                                CardTone::EmeraldSecure,
                            );
                        }
                    });
                });

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(3.0);

                // Tier 2: Scrollable Horizontal Illuminated Studio Navigation Strip
                egui::ScrollArea::horizontal()
                    .id_salt("studio_top_nav_tabs")
                    .scroll_bar_visibility(
                        egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded,
                    )
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            let tabs: &[(View, &str, &str, &str)] = &[
                                (
                                    View::Nodes,
                                    "🖧",
                                    "Compute Nodes",
                                    "Cluster topology, Linux CUDA & Android Tensor workers",
                                ),
                                (
                                    View::Agent,
                                    "🤖",
                                    "Agent Studio",
                                    "Zigma Agent chat with decoupled MCP tools",
                                ),
                                (
                                    View::TunnelLinker,
                                    "🔗",
                                    "Tunnel & Linker",
                                    "Bi-directional duplex node tunnel & external program linker",
                                ),
                                (
                                    View::Datasets,
                                    "🗄",
                                    "Datasets",
                                    "Corpus scanner, binary shard tokenizer & train/val splitter",
                                ),
                                (
                                    View::Training,
                                    "⚡",
                                    "Distributed Training",
                                    "Pausable local & heterogeneous multi-GPU pipeline training",
                                ),
                                (
                                    View::Voice,
                                    "🎙",
                                    "Voice Studio",
                                    "Talk to Cora with Whisper STT & neural voice cloning",
                                ),
                                (
                                    View::ImageStudio,
                                    "🎨",
                                    "Image Studio",
                                    "Node-graph diffusion, video & LoRA trainer",
                                ),
                                (
                                    View::Inference,
                                    "🧪",
                                    "Inference / WGSL",
                                    "Text/vision generation, A/B model arena & WGSL kernel lab",
                                ),
                                (
                                    View::Checkpoints,
                                    "💾",
                                    "Checkpoints",
                                    "Inspect, diff, verify & resume atomic ZGS2 snapshots",
                                ),
                                (
                                    View::Tokenizers,
                                    "🏷",
                                    "Tokenizers",
                                    "Modular BPE / HuggingFace tokenizer creator & registry",
                                ),
                                (
                                    View::ModelExport,
                                    "📦",
                                    "Model Export",
                                    "Export checkpoints to GGUF, HF Safetensors, or clean .zigma",
                                ),
                                (
                                    View::Planner,
                                    "📐",
                                    "Compute Planner",
                                    "Auto-fit VRAM budgeting, layer split & tensor parallelism",
                                ),
                                (
                                    View::Security,
                                    "🛡",
                                    "Security",
                                    "SecretGuardrail, PII DP redaction, envelopes & HMAC ledger",
                                ),
                            ];

                            let t = ui.input(|i| i.time);
                            let pulse = if self.state.notification_config.pulse_animation {
                                ((t * 4.0).sin() as f32 * 0.5 + 0.5).clamp(0.0, 1.0)
                            } else {
                                0.7
                            };
                            for &(view, icon, label, tip) in tabs {
                                let selected = self.state.view == view;
                                let badge_rgb = if self.state.notification_config.show_tab_badges {
                                    self.state.tab_notifications.get(&view).map(|n| n.rgb)
                                } else {
                                    None
                                };
                                let resp = ui_kit::nav_tab_with_badge(
                                    ui, selected, icon, label, badge_rgb, pulse,
                                )
                                .on_hover_text(tip);
                                if resp.clicked() {
                                    self.state.view = view;
                                    if self.state.notification_config.auto_clear_on_visit {
                                        self.state.tab_notifications.remove(&view);
                                    }
                                }
                            }
                        });
                    });

                if self.state.notification_config.size
                    == crate::state::NotificationSize::Banner
                {
                    if let Some(notif) = self.active_display_notification() {
                        let [r, g, b] = notif.rgb;
                        let accent = egui::Color32::from_rgb(r, g, b);
                        ui.add_space(4.0);
                        egui::Frame::new()
                            .fill(egui::Color32::from_rgba_unmultiplied(r, g, b, 36))
                            .stroke(egui::Stroke::new(2.0, accent))
                            .corner_radius(egui::CornerRadius::same(8))
                            .inner_margin(egui::Margin::symmetric(14, 8))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "🔔 [{}]  {}",
                                            notif.view.label().to_uppercase(),
                                            notif.label
                                        ))
                                        .size(16.0)
                                        .strong()
                                        .color(accent),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.button(RichText::new("Dismiss ×").strong()).clicked() {
                                                self.state.tab_notifications.remove(&notif.view);
                                                if self.state.tab_notifications.is_empty() {
                                                    self.state.completion_signal = None;
                                                }
                                            }
                                            if ui.button("Open Tab").clicked() {
                                                self.state.view = notif.view;
                                            }
                                        },
                                    );
                                });
                            });
                    }
                }

                // Collapsible Runtime, CLI Attach & Global Profile Drawer
                if runtime_controls_open {
                    ui.add_space(6.0);
                    ui_kit::section_card(
                        ui,
                        "Runtime Endpoints, CLI Process Sync & Workspace Profiles",
                        CardTone::Neutral,
                        |ui| {
                            ui.horizontal_wrapped(|ui| {
                                status_dot(
                                    ui,
                                    if adapter_ok {
                                        palette::EMERALD
                                    } else if adapter_err {
                                        palette::AMBER
                                    } else {
                                        palette::TEXT_MUTED
                                    },
                                    false,
                                );
                                ui.label(format!("Adapter: {}", self.state.hardware));
                                if ui
                                    .button("Refresh hardware")
                                    .on_hover_text(
                                        "Re-probe local Metal/Vulkan GPU adapters and compute capabilities",
                                    )
                                    .clicked()
                                {
                                    self.state.probe_in_flight = true;
                                    self.bridge.send(BridgeCommand::ProbeHardware);
                                }
                                ui.separator();
                                status_dot(
                                    ui,
                                    if worker_ok {
                                        palette::EMERALD
                                    } else if worker_err {
                                        palette::AMBER
                                    } else {
                                        palette::TEXT_MUTED
                                    },
                                    self.state.training_running,
                                );
                                ui.label(format!("Worker: {}", self.state.worker_status));
                                ui.label(format!(
                                    "Snapshot: {}",
                                    self.state.worker_snapshot_status
                                ));
                                if ui
                                    .add(
                                        egui::TextEdit::singleline(
                                            &mut self.state.worker_endpoint,
                                        )
                                        .desired_width(185.0),
                                    )
                                    .on_hover_text(
                                        "Remote gRPC worker endpoint (e.g. http://10.77.0.2:50051)",
                                    )
                                    .changed()
                                {
                                    self.state.to_persisted().save();
                                }
                                if !self.state.recent_worker_endpoints.is_empty() {
                                    egui::ComboBox::from_id_salt("recent-worker-ips")
                                        .selected_text("Recent IPs")
                                        .width(95.0)
                                        .show_ui(ui, |ui| {
                                            for saved_ep in
                                                self.state.recent_worker_endpoints.clone()
                                            {
                                                if ui
                                                    .selectable_label(
                                                        self.state.worker_endpoint == saved_ep,
                                                        &saved_ep,
                                                    )
                                                    .clicked()
                                                {
                                                    self.state.worker_endpoint = saved_ep.clone();
                                                    self.state.training.worker = saved_ep.clone();
                                                    self.state
                                                        .record_recent_worker_endpoint(&saved_ep);
                                                    self.state.to_persisted().save();
                                                    self.state.probe_in_flight = true;
                                                    self.bridge
                                                        .send(BridgeCommand::ProbeNode(saved_ep));
                                                }
                                            }
                                        })
                                        .response
                                        .on_hover_text("Pick a recently probed worker IP/port");
                                }
                                if ui
                                    .button("Probe node")
                                    .on_hover_text(
                                        "Check TCP/gRPC connectivity and active session status on the remote worker",
                                    )
                                    .clicked()
                                {
                                    let ep = self.state.worker_endpoint.trim().to_string();
                                    self.state.record_recent_worker_endpoint(&ep);
                                    self.state.to_persisted().save();
                                    self.state.probe_in_flight = true;
                                    self.bridge.send(BridgeCommand::ProbeNode(ep));
                                }
                            });

                            ui.separator();

                            ui.horizontal_wrapped(|ui| {
                                let session_color =
                                    if alive_count > 0 || self.state.attached_process.is_some() {
                                        palette::EMERALD
                                    } else {
                                        palette::TEXT_MUTED
                                    };
                                status_dot(ui, session_color, alive_count > 0);
                                ui.colored_label(
                                    session_color,
                                    format!("Active CLI Sessions ({alive_count})"),
                                );

                                if self.state.discovered_cli_runs.is_empty() {
                                    ui.label(
                                        RichText::new("No .zigma/runs manifests discovered")
                                            .color(palette::TEXT_MUTED),
                                    );
                                } else {
                                    let selected_label = self
                                        .state
                                        .discovered_cli_runs
                                        .get(self.selected_discovered_run_idx)
                                        .map(|run| {
                                            format!(
                                                "{} PID {} · {}/{} ({})",
                                                if run.is_alive { "[LIVE]" } else { "[EXIT]" },
                                                run.pid,
                                                run.current_step,
                                                run.max_steps,
                                                run.status
                                            )
                                        })
                                        .unwrap_or_else(|| "Select run".into());
                                    let hovered_run = self
                                        .state
                                        .discovered_cli_runs
                                        .get(self.selected_discovered_run_idx)
                                        .cloned();
                                    let combo_resp =
                                        egui::ComboBox::from_id_salt("discovered-cli-runs")
                                            .width(225.0)
                                            .selected_text(selected_label)
                                            .show_ui(ui, |ui| {
                                                for (idx, run) in self
                                                    .state
                                                    .discovered_cli_runs
                                                    .iter()
                                                    .enumerate()
                                                {
                                                    let label = format!(
                                                        "{} PID {} · {} · step {}/{}",
                                                        if run.is_alive {
                                                            "[LIVE]"
                                                        } else {
                                                            "[EXIT]"
                                                        },
                                                        run.pid,
                                                        run.status,
                                                        run.current_step,
                                                        run.max_steps
                                                    );
                                                    ui.selectable_value(
                                                        &mut self.selected_discovered_run_idx,
                                                        idx,
                                                        label,
                                                    );
                                                }
                                            });
                                    if let Some(run) = hovered_run {
                                        combo_resp.response.on_hover_ui(|ui| {
                                            ui.small(format!(
                                                "Manifest: {}",
                                                run.manifest_path.display()
                                            ));
                                            ui.small(format!(
                                                "Started (unix ms): {}",
                                                run.started_at_unix_ms
                                            ));
                                            ui.small(format!(
                                                "Plan: {}",
                                                run.plan_path.as_deref().unwrap_or("none")
                                            ));
                                            ui.small(format!(
                                                "Control sock: {}",
                                                run.control_sock
                                            ));
                                            if let Some(ref reason) = run.failure_reason {
                                                ui.small(format!("Failure: {reason}"));
                                            }
                                            if let Some(ref recovery) = run.recovery_checkpoint {
                                                ui.small(format!("Recovery: {recovery}"));
                                            }
                                        });
                                    }
                                    if ui
                                        .button("Attach / Sync")
                                        .on_hover_text(
                                            "Attach to the selected CLI training run and stream live telemetry",
                                        )
                                        .clicked()
                                    {
                                        if let Some(run) = self
                                            .state
                                            .discovered_cli_runs
                                            .get(self.selected_discovered_run_idx)
                                            .cloned()
                                        {
                                            self.attach_run(run);
                                        }
                                    }
                                }

                                if self.state.attached_process.is_some()
                                    && ui
                                        .button("Detach")
                                        .on_hover_text(
                                            "Detach UI telemetry stream from the external CLI process",
                                        )
                                        .clicked()
                                {
                                    self.bridge.send(BridgeCommand::DetachExternalRun);
                                }
                                ui.checkbox(&mut self.state.attach_read_only, "Read-only")
                                    .on_hover_text(
                                        "Prevents sending SIGINT/pause signals to attached CLI runs",
                                    );
                                if ui.button("Scan runs").clicked() {
                                    self.bridge.send(BridgeCommand::ScanExternalRuns);
                                }
                                if ui.button("🧹 Flush Stale").clicked() {
                                    self.bridge.send(BridgeCommand::FlushStaleRuns);
                                }
                                if ui
                                    .button(RichText::new("🛑 Kill CLI").color(palette::CORAL))
                                    .on_hover_text(
                                        "Force-terminate any running zigma-cli training processes and detach",
                                    )
                                    .clicked()
                                {
                                    self.state.training_running = false;
                                    self.state.attached_process = None;
                                    self.bridge.send(BridgeCommand::KillAllCliRuns);
                                }
                                ui.separator();
                                ui.small(if is_active { "100ms" } else { "1s" });
                            });

                            ui.separator();
                            draw_global_profile_bar(
                                ui,
                                &mut self.state,
                                &self.bridge,
                                &mut self.profile_store,
                            );
                        },
                    );
                }
            });

        // -----------------------------------------------------------------
        // TIER 3: PERSISTENT TELEMETRY FOOTER + COLLAPSIBLE CONSOLE DRAWER
        // -----------------------------------------------------------------
        let collapse_id = egui::Id::unique("zigma_bottom_drawer_collapsed");
        let mut is_collapsed = ctx
            .data(|d| d.get_temp::<bool>(collapse_id))
            .unwrap_or(true);

        let bottom_frame = egui::Frame::new()
            .fill(palette::BG_HEADER)
            .stroke(Stroke::new(1.0, palette::BORDER_SUBTLE))
            .inner_margin(Margin::symmetric(12, 5));

        let bottom_panel = if is_collapsed {
            egui::Panel::bottom("bottom_console")
                .frame(bottom_frame)
                .resizable(false)
                .exact_size(30.0)
        } else {
            egui::Panel::bottom("bottom_console")
                .frame(bottom_frame)
                .resizable(true)
                .min_size(120.0)
                .default_size(235.0)
        };

        bottom_panel.show(root_ui, |ui| {
            views::fill_available_width(ui);
            ui.horizontal(|ui| {
                if ui
                    .small_button(if is_collapsed {
                        "▲ Console"
                    } else {
                        "▼ Hide Console"
                    })
                    .on_hover_text("Collapse or expand the bottom Terminal & CLI Sync drawer")
                    .clicked()
                {
                    is_collapsed = !is_collapsed;
                    ui.ctx()
                        .data_mut(|d| d.insert_temp(collapse_id, is_collapsed));
                }

                let term_label = if self.state.terminal_is_running {
                    RichText::new("📟 Terminal ●")
                        .color(palette::AMBER)
                        .strong()
                } else {
                    RichText::new("📟 Terminal").strong()
                };
                if ui
                    .selectable_value(
                        &mut self.state.bottom_drawer_tab,
                        crate::state::BottomDrawerTab::Terminal,
                        term_label,
                    )
                    .on_hover_text("Integrated interactive shell & engine console")
                    .clicked()
                    && is_collapsed
                {
                    is_collapsed = false;
                    ui.ctx().data_mut(|d| d.insert_temp(collapse_id, false));
                }
                if ui
                    .selectable_value(
                        &mut self.state.bottom_drawer_tab,
                        crate::state::BottomDrawerTab::CliSync,
                        RichText::new("📋 CLI Sync").strong(),
                    )
                    .on_hover_text(
                        "Copy equivalent zigma-cli command or paste CLI flags to hydrate the UI",
                    )
                    .clicked()
                    && is_collapsed
                {
                    is_collapsed = false;
                    ui.ctx().data_mut(|d| d.insert_temp(collapse_id, false));
                }

                if let Some(ref attached) = self.state.attached_process {
                    ui_kit::status_pill(
                        ui,
                        &format!("SYNCED PID {}", attached.pid),
                        CardTone::EmeraldSecure,
                    );
                }
                if let Some(err) = self.state.last_error.clone() {
                    let short_err: String = err.chars().take(64).collect();
                    if ui
                        .small_button(
                            RichText::new(format!("⚠ {short_err}  ✕")).color(palette::CORAL),
                        )
                        .on_hover_text(&err)
                        .clicked()
                    {
                        self.state.last_error = None;
                    }
                }

                // Right-aligned live CPU / RAM / GPU / Remote Worker / Zoom / Version telemetry strip
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let version_short = format!(
                        "v{} · {}",
                        env!("CARGO_PKG_VERSION"),
                        env!("ZIGMA_GIT_SHA")
                    );
                    let version_full = format!(
                        "Zigma v{} ({} · {} · {})",
                        env!("CARGO_PKG_VERSION"),
                        env!("ZIGMA_GIT_SHA"),
                        env!("ZIGMA_BUILD_DATE"),
                        env!("ZIGMA_BUILD_PROFILE")
                    );
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(&version_short)
                                    .monospace()
                                    .size(11.0)
                                    .color(palette::TEXT_MUTED),
                            )
                            .frame(false),
                        )
                        .on_hover_text(format!("{version_full}\nClick to copy build version"))
                        .clicked()
                    {
                        ctx.copy_text(version_full);
                    }
                    ui.separator();
                    ui.label(
                        RichText::new(format!("{:.0}%", ctx.zoom_factor() * 100.0))
                            .monospace()
                            .size(10.5)
                            .color(palette::TEXT_MUTED),
                    );
                    ui.separator();

                    if let Some(w) = &self.worker_stats {
                        let w_gpu = w
                            .gpu
                            .map(|(u, used, total)| {
                                format!(
                                    " · GPU {u:.0}% {}/{} GiB",
                                    crate::sysmon::fmt_gib(used),
                                    crate::sysmon::fmt_gib(total)
                                )
                            })
                            .unwrap_or_default();
                        ui.label(
                            RichText::new(format!(
                                "⛭ {} {:.0}% CPU · {}/{} GiB{w_gpu}",
                                w.node_id,
                                w.cpu_percent,
                                crate::sysmon::fmt_gib(w.ram_used_bytes),
                                crate::sysmon::fmt_gib(w.ram_total_bytes)
                            ))
                            .monospace()
                            .size(11.0)
                            .color(palette::CYAN),
                        )
                        .on_hover_text("Remote worker resource usage (reported via ProbeWorker)");
                        ui.separator();
                    }

                    if let Some(gpu) = sys.gpu_percent {
                        let vram_str = match (sys.vram_used_bytes, sys.vram_total_bytes) {
                            (Some(u), Some(t)) => format!(
                                " ({}/{} GiB)",
                                crate::sysmon::fmt_gib(u),
                                crate::sysmon::fmt_gib(t)
                            ),
                            (Some(u), None) => {
                                format!(" ({} GiB)", crate::sysmon::fmt_gib(u))
                            }
                            _ => String::new(),
                        };
                        ui.label(
                            RichText::new(format!("GPU {gpu:>2.0}%{vram_str}"))
                                .monospace()
                                .size(11.0)
                                .color(palette::TEXT_SECONDARY),
                        )
                        .on_hover_text(format!(
                            "{} (local). Apple GPUs use unified memory, so VRAM is the GPU's share of system RAM.",
                            sys.gpu_name
                        ));
                        ui.separator();
                    }

                    ui.label(
                        RichText::new(format!(
                            "Host RAM {}/{} GiB",
                            crate::sysmon::fmt_gib(sys.ram_used_bytes),
                            crate::sysmon::fmt_gib(sys.ram_total_bytes)
                        ))
                        .monospace()
                        .size(11.0)
                        .color(palette::TEXT_SECONDARY),
                    )
                    .on_hover_text(format!(
                        "Host system RAM: {}/{} GiB\nZigma app footprint: {}\n(Includes unified Metal/display buffers on macOS)",
                        crate::sysmon::fmt_gib(sys.ram_used_bytes),
                        crate::sysmon::fmt_gib(sys.ram_total_bytes),
                        crate::sysmon::fmt_mem(sys.process_mem_bytes),
                    ));
                    ui.separator();

                    ui.label(
                        RichText::new(format!("Host CPU {:>2.0}%", sys.cpu_percent))
                            .monospace()
                            .size(11.0)
                            .color(palette::TEXT_SECONDARY),
                    )
                    .on_hover_text(format!(
                        "Host system CPU: {:.1}%\nZigma app CPU: {:.1}%",
                        sys.cpu_percent, sys.process_cpu_percent,
                    ));
                });
            });

            if !is_collapsed {
                ui.add_space(4.0);
                ui.separator();
                ui.add_space(4.0);
                match self.state.bottom_drawer_tab {
                    crate::state::BottomDrawerTab::Terminal => {
                        views::terminal::draw_compact_drawer(ui, &mut self.state, &self.bridge);
                    }
                    crate::state::BottomDrawerTab::CliSync => {
                        let command = command_line(&self.state);
                        ui_kit::console_well(ui, Some(palette::BORDER_SUBTLE), |ui| {
                            ui.horizontal(|ui| {
                                if ui.button("📋 Copy CLI Command").clicked() {
                                    ui.ctx().copy_text(command.clone());
                                }
                                if ui.button("💾 Save Workspace Defaults").clicked() {
                                    self.state.to_persisted().save();
                                    self.state.cli_parse_status = Some(
                                        "Saved workspace settings to .zigma/zigma_ui_state.json"
                                            .into(),
                                    );
                                }
                                if crate::rpc_token::is_configured() {
                                    ui.small(
                                        "🔒 RPC token omitted from preview (loaded from ZIGMA_RPC_TOKEN / .zigma/rpc_token)",
                                    );
                                }
                            });
                            ui.label(
                                RichText::new(&command)
                                    .monospace()
                                    .size(11.5)
                                    .color(palette::CYAN),
                            );
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.label("Hydrate UI from CLI:");
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.state.cli_paste_buffer)
                                        .desired_width(520.0)
                                        .hint_text(
                                            "zigma-cli --train --model-size 50m --training-backend wgpu ...",
                                        ),
                                );
                                if ui.button("Apply to Studio").clicked() {
                                    let input = self.state.cli_paste_buffer.clone();
                                    match self.state.hydrate_from_command_str(&input) {
                                        Ok(count) => {
                                            self.state.cli_parse_status = Some(format!(
                                                "Hydrated {count} flags into Training Studio & Planner."
                                            ));
                                            self.bridge.send(
                                                BridgeCommand::SetCheckpointWatchDir {
                                                    dir: PathBuf::from(
                                                        self.state.checkpoints_dir.trim(),
                                                    ),
                                                    auto_watch: self.state.auto_watch_checkpoints,
                                                },
                                            );
                                            self.state.to_persisted().save();
                                            self.state.view = View::Training;
                                        }
                                        Err(err) => {
                                            self.state.cli_parse_status =
                                                Some(format!("Parse error: {err}"));
                                        }
                                    }
                                }
                            });
                            if let Some(ref status) = self.state.cli_parse_status {
                                ui.small(status);
                            }
                        });
                    }
                }
            }
        });

        // -----------------------------------------------------------------
        // CENTRAL STUDIO SURFACE CANVAS (#0B0E14)
        // -----------------------------------------------------------------
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(palette::BG_ABYSS)
                    .inner_margin(Margin::same(12)),
            )
            .show(root_ui, |ui| {
                views::fill_available_width(ui);
                match self.state.view {
                    View::Agent => views::agent::draw(ui, &mut self.state, &self.bridge),
                    View::Voice => views::voice::draw(ui, &mut self.state, &self.bridge),
                    View::Training => views::training::draw(ui, &mut self.state, &self.bridge),
                    View::Nodes => views::nodes::draw(ui, &mut self.state, &self.bridge),
                    View::TunnelLinker => views::tunnel::draw(
                        ui,
                        &mut self.state,
                        &self.bridge,
                        &sys,
                        self.worker_stats.as_ref(),
                    ),
                    View::Checkpoints => {
                        views::checkpoints::draw(ui, &mut self.state, &self.bridge)
                    }
                    View::ModelExport => {
                        views::model_export::draw(ui, &mut self.state, &self.bridge)
                    }
                    View::Datasets => views::datasets::draw(ui, &mut self.state, &self.bridge),
                    View::Tokenizers => views::tokenizers::draw(ui, &mut self.state, &self.bridge),
                    View::Inference => views::inference::draw(
                        ui,
                        &mut self.state,
                        &self.bridge,
                        self.inference_image_texture.as_ref(),
                    ),
                    View::ImageStudio => {
                        let active_studio_tex = if showing_video_frame {
                            self.studio_video_textures
                                .get(self.state.image_studio.active_video_frame_idx)
                                .and_then(Option::as_ref)
                                .or(self.studio_preview_texture.as_ref())
                        } else {
                            self.studio_preview_texture.as_ref()
                        };
                        views::image_studio::draw(
                            ui,
                            &mut self.state,
                            &self.bridge,
                            active_studio_tex,
                            self.studio_prev_split_texture.as_ref(),
                            self.lora_preview_texture.as_ref(),
                        )
                    }
                    View::Planner => views::planner::draw(ui, &mut self.state, &self.bridge),
                    View::Security => views::security::draw(ui, &mut self.state, &self.bridge),
                }
            });
        self.draw_notification_customizer_window(&ctx);
    }
}

pub fn status_dot(ui: &mut egui::Ui, color: egui::Color32, pulse_ring: bool) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(12.0, 14.0), egui::Sense::hover());
    let center = rect.center();
    if pulse_ring {
        let ring_color = egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 55);
        ui.painter().circle_filled(center, 6.0, ring_color);
    }
    ui.painter().circle_filled(center, 3.8, color);
}

fn parse_loss(line: &str) -> Option<(usize, f32)> {
    let step_start = line
        .find("[STEP ")
        .map(|i| i + 6)
        .or_else(|| line.find("[VLM STEP ").map(|i| i + 10))?;
    let step_end = line[step_start..].find('/')? + step_start;
    let step = line[step_start..step_end].trim().parse().ok()?;
    let loss_start = line.find("loss:")? + 5;
    let loss_token = line[loss_start..].split_whitespace().next()?;
    let loss = loss_token.parse().ok()?;
    Some((step, loss))
}

fn parse_eval(line: &str) -> Option<(usize, f32)> {
    let (step_start, loss_label) = if let Some(i) = line.find("[EVAL step ") {
        (i + 11, "validation loss:")
    } else {
        let i = line.find("[VLM EVAL step ")?;
        (i + 15, "val_loss:")
    };
    let step_end = line[step_start..].find(']')? + step_start;
    let step = line[step_start..step_end].trim().parse().ok()?;
    let loss_start = line.find(loss_label)? + loss_label.len();
    let loss = line[loss_start..].split_whitespace().next()?.parse().ok()?;
    Some((step, loss))
}

fn parse_telemetry(line: &str) -> Option<(f64, f64, f64, f64)> {
    let tokens = line.split('|').map(str::trim).collect::<Vec<_>>();
    if tokens.len() < 5 || !tokens[0].starts_with("[STEP ") {
        return None;
    }
    let parse_metric = |prefix: &str, value: &str| {
        value
            .strip_prefix(prefix)
            .and_then(|value| value.split_whitespace().next())
            .and_then(|value| value.parse::<f64>().ok())
    };
    Some((
        parse_metric("", tokens[1])?,
        parse_metric("", tokens[2])?,
        parse_metric("lr ", tokens[3])?,
        parse_metric("grad ", tokens[4])?,
    ))
}

fn parse_pipeline_telemetry(line: &str) -> Option<(f64, f64)> {
    let mut boundary = None;
    let mut rpc = None;
    for field in line.split('|').map(str::trim) {
        if let Some(value) = field.strip_prefix("boundary ") {
            boundary = value
                .split_whitespace()
                .next()
                .and_then(|value| value.parse::<f64>().ok());
        } else if let Some(value) = field.strip_prefix("rpc ") {
            rpc = value
                .split_whitespace()
                .next()
                .and_then(|value| value.parse::<f64>().ok());
        }
    }
    boundary.zip(rpc)
}

fn sync_night_shift_controls(
    agent: &mut crate::agent_state::AgentChatState,
    tasks: &[zigma_core::db::ScheduledTaskRow],
) {
    if let Some(night) = tasks
        .iter()
        .find(|t| t.preset_kind == "night_shift_training_window")
    {
        if let Ok(zigma_core::scheduler::ScheduleSpec::Window(win)) =
            zigma_core::scheduler::ScheduleSpec::parse(&night.cron_or_interval)
        {
            agent.night_shift_start_hour = (win.start_minute / 60).min(23) as u8;
            agent.night_shift_end_hour = (win.end_minute / 60).min(23) as u8;
            agent.night_shift_poll_mins = ((win.poll_interval_ms / 60_000).clamp(1, 240)) as u16;
        }
    }
}

fn command_line(state: &UiState) -> String {
    let t = &state.training;
    let lr = if t.learning_rate.trim().is_empty() {
        "3e-4"
    } else {
        t.learning_rate.trim()
    };
    let grad_clip = if t.grad_clip.trim().is_empty() {
        "0"
    } else {
        t.grad_clip.trim()
    };
    let mode_flag = if t.training_mode == "vlm" {
        "--train-vision"
    } else {
        "--train"
    };
    let mut command = format!(
        "cargo run -p zigma-cli -- {mode_flag} --training-backend {} --model-size {} --tokenizer {} --vocab-size {} --split-mode {} --seq-len {} --batch-size {} --micro-batches {} --learning-rate {} --grad-clip {} --steps {} --checkpoint-interval {} --keep-checkpoints {} --eval-interval {} --eval-steps {} --checkpoint-dir {}",
        t.backend,
        t.model_size,
        t.tokenizer,
        t.vocab_size,
        t.split_mode,
        t.seq_len,
        t.batch_size,
        t.micro_batches,
        lr,
        grad_clip,
        t.steps,
        t.interval,
        t.keep,
        t.eval_interval,
        t.eval_steps,
        t.checkpoint_dir
    );
    if t.model_size == "custom" {
        command.push_str(&format!(
            " --d-model {} --num-layers {} --num-heads {} --d-ff {}",
            t.d_model.trim(),
            t.layers.trim(),
            t.heads.trim(),
            t.d_ff.trim()
        ));
    }
    if !t.tokenizer_path.trim().is_empty() {
        command.push_str(&format!(" --tokenizer-path {}", t.tokenizer_path));
    }
    if t.training_mode == "vlm" {
        if !t.vision_data.trim().is_empty() {
            command.push_str(&format!(" --vision-data {}", t.vision_data.trim()));
        }
        if !t.val_vision_data.trim().is_empty() {
            command.push_str(&format!(" --val-vision-data {}", t.val_vision_data.trim()));
        }
        if !t.vision_checkpoint.trim().is_empty() {
            command.push_str(&format!(
                " --vision-checkpoint {}",
                t.vision_checkpoint.trim()
            ));
        }
        if !t.clip_vision_model.trim().is_empty() {
            command.push_str(&format!(
                " --clip-vision-model {}",
                t.clip_vision_model.trim()
            ));
        }
        if t.freeze_llm {
            command.push_str(" --freeze-llm");
        }
        if !t.vision_lr.trim().is_empty() {
            command.push_str(&format!(" --vision-lr {}", t.vision_lr.trim()));
        }
        if !t.llm_lr.trim().is_empty() {
            command.push_str(&format!(" --llm-lr {}", t.llm_lr.trim()));
        }
        command.push_str(&format!(
            " --vision-image-size {} --vision-patch-size {} --vision-dim {} --vision-layers {} --vision-heads {}",
            t.vision_image_size.trim(),
            t.vision_patch_size.trim(),
            t.vision_dim.trim(),
            t.vision_layers.trim(),
            t.vision_heads.trim(),
        ));
    } else {
        if !t.data.trim().is_empty() {
            command.push_str(&format!(" --data {}", t.data));
        }
        if !t.val_data.trim().is_empty() {
            command.push_str(&format!(" --val-data {}", t.val_data));
        }
    }
    if !t.execution_plan.trim().is_empty() {
        command.push_str(&format!(" --from-plan {}", t.execution_plan));
    }
    if !t.lora_patches.trim().is_empty() && t.resume.trim().is_empty() {
        command.push_str(&format!(" --lora-patches {}", t.lora_patches.trim()));
    }
    if t.distributed {
        if t.split_mode == "layer" && !t.stage_split_layer.trim().is_empty() {
            command.push_str(&format!(
                " --stage-split-layer {}",
                t.stage_split_layer.trim()
            ));
        } else if t.split_mode == "row" && !t.tensor_split.trim().is_empty() {
            command.push_str(&format!(" --tensor-split {}", t.tensor_split.trim()));
        }
        if !t.worker.trim().is_empty() {
            command.push_str(&format!(" --arch-worker {}", t.worker.trim()));
            let boundary_dtype = match t.boundary_dtype.trim() {
                "f32" => "f32",
                "fp16" | "f16" => "fp16",
                "int8" | "q8" => "int8",
                _ => "bf16",
            };
            command.push_str(&format!(" --boundary-dtype {boundary_dtype}"));
        }
    }
    if !t.resume.trim().is_empty() {
        command.push_str(&format!(" --resume {}", t.resume));
    }
    if !t.warm_start.trim().is_empty() {
        command.push_str(&format!(" --warm-start {}", t.warm_start));
    }
    if !t.expected_data_sha256.trim().is_empty() {
        command.push_str(&format!(
            " --expected-data-sha256 {}",
            t.expected_data_sha256.trim()
        ));
    }
    command
}

#[cfg(test)]
mod tests {
    use super::{command_line, parse_eval, parse_loss, parse_pipeline_telemetry, parse_telemetry};
    use crate::state::UiState;

    #[test]
    fn parses_training_and_validation_telemetry_separately() {
        assert_eq!(
            parse_loss("[STEP 00012/100] loss: 1.2345"),
            Some((12, 1.2345))
        );
        assert_eq!(
            parse_loss("[STEP 00012/100] loss: 1.2345 | 512.0 tok/s | 8.0 ms"),
            Some((12, 1.2345))
        );
        assert_eq!(
            parse_eval("[EVAL step 00012] validation loss: 1.5678 perplexity: 4.796"),
            Some((12, 1.5678))
        );
        assert_eq!(
            parse_loss("[EVAL step 00012] validation loss: 1.5678"),
            None
        );
        assert_eq!(
            parse_telemetry(
                "[STEP 00012/100] loss: 1.2345 | 512.0 tok/s | 8.0 ms | lr 3.000e-4 | grad 0.2500"
            ),
            Some((512.0, 8.0, 3.0e-4, 0.25))
        );
        assert_eq!(
            parse_pipeline_telemetry(
                "[STEP 00012/100] loss: 1.2345 | 512.0 tok/s | 8.0 ms | lr 3.000e-4 | grad 0.2500 | boundary 16.0 KiB | rpc 2.5 ms"
            ),
            Some((16.0, 2.5))
        );
    }

    #[test]
    fn command_drawer_honors_explicit_topology_toggle() {
        let mut state = UiState::default();
        state.training.worker = "http://127.0.0.1:50051".into();
        state.training.vocab_size = "50257".into();
        state.training.split_mode = "row".into();
        state.training.execution_plan = "./plan.json".into();
        state.training.tokenizer_path = "./tokenizer.json".into();
        assert!(command_line(&state).contains("--vocab-size 50257"));
        assert!(command_line(&state).contains("--split-mode row"));
        assert!(command_line(&state).contains("--from-plan ./plan.json"));
        assert!(command_line(&state).contains("--tokenizer-path ./tokenizer.json"));
        assert!(!command_line(&state).contains("--arch-worker"));
        state.training.distributed = true;
        assert!(command_line(&state).contains("--tensor-split 1,1"));
        assert!(command_line(&state).contains("--arch-worker http://127.0.0.1:50051"));
        assert!(command_line(&state).contains("--boundary-dtype bf16"));
        assert!(command_line(&state).contains("--learning-rate 3e-4"));
        assert!(command_line(&state).contains("--grad-clip 1.0"));

        state.training.split_mode = "layer".into();
        state.training.stage_split_layer = "3".into();
        assert!(command_line(&state).contains("--stage-split-layer 3"));

        state.training.model_size = "custom".into();
        state.training.d_model = "512".into();
        state.training.layers = "12".into();
        state.training.heads = "8".into();
        state.training.d_ff = "2048".into();
        let custom_cmd = command_line(&state);
        assert!(custom_cmd.contains("--d-model 512"));
        assert!(custom_cmd.contains("--num-layers 12"));
        assert!(custom_cmd.contains("--num-heads 8"));
        assert!(custom_cmd.contains("--d-ff 2048"));
    }

    #[test]
    fn command_line_never_includes_rpc_token() {
        let prev = crate::rpc_token::get();
        let secret = "zigma-test-secret-rpc-token-9f8e7d";
        crate::rpc_token::set(secret);

        let mut state = UiState::default();
        state.training.distributed = true;
        state.training.worker = "http://10.77.0.2:50051".into();
        state.training.boundary_dtype = "bf16".into();

        let cmd = command_line(&state);
        assert!(cmd.contains("--arch-worker http://10.77.0.2:50051"));
        assert!(
            !cmd.contains("--rpc-token"),
            "CLI preview must never emit --rpc-token flag: {cmd}"
        );
        assert!(
            !cmd.contains(secret),
            "CLI preview must never contain plaintext RPC token: {cmd}"
        );

        match prev {
            Some(tok) => crate::rpc_token::set(&tok),
            None => crate::rpc_token::clear(),
        }
    }

    #[test]
    fn loads_embedded_zigma_assets() {
        let logo_bytes = include_bytes!("../assets/zigma_logo.png");
        let icon_bytes = include_bytes!("../assets/zigma_icon.png");
        let logo_img = image::load_from_memory(logo_bytes).expect("decode logo");
        assert_eq!(logo_img.width(), 1024);
        let icon_img = image::load_from_memory(icon_bytes).expect("decode icon");
        assert_eq!(icon_img.width(), 1024);
    }

    #[test]
    fn parses_vlm_telemetry_and_commands_and_wires_lora_patcher() {
        assert_eq!(
            parse_loss("[VLM STEP 00004/20] loss: 1.8765 | 120.0 tok/s"),
            Some((4, 1.8765))
        );
        assert_eq!(
            parse_eval("[VLM EVAL step 00004] val_loss: 1.9123"),
            Some((4, 1.9123))
        );

        let mut state = UiState::default();
        state.training.training_mode = "vlm".into();
        state.training.vision_data = "./data/vlm".into();
        state.training.clip_vision_model =
            "./models/vision/clip-vit-base-patch16/vision_model.safetensors".into();
        state.training.freeze_llm = true;
        state.training.vision_lr = "1e-4".into();
        state.training.distributed = true;
        state.training.worker = "http://10.0.0.2:50051".into();
        state.training.boundary_dtype = "fp16".into();

        let cmd = command_line(&state);
        assert!(cmd.contains("--train-vision"));
        assert!(cmd.contains("--vision-data ./data/vlm"));
        assert!(cmd.contains(
            "--clip-vision-model ./models/vision/clip-vit-base-patch16/vision_model.safetensors"
        ));
        assert!(cmd.contains("--vocab-size 256"));
        assert!(cmd.contains("--freeze-llm"));
        assert!(cmd.contains("--vision-lr 1e-4"));
        assert!(cmd.contains("--boundary-dtype fp16"));

        let mut hydrated = UiState::default();
        let argv = vec![
            "zigma-cli".to_string(),
            "--train-vision".to_string(),
            "--vision-data".to_string(),
            "./data/vlm_cap".to_string(),
            "--clip-vision-model".to_string(),
            "./models/vision/clip-vit-base-patch16/vision_model.safetensors".to_string(),
            "--freeze-llm".to_string(),
            "--worker".to_string(),
            "http://192.168.1.9:50051".to_string(),
            "--boundary-dtype".to_string(),
            "fp16".to_string(),
        ];
        hydrated.hydrate_from_argv(&argv).expect("hydrate vlm argv");
        assert_eq!(hydrated.training.training_mode, "vlm");
        assert_eq!(hydrated.training.vision_data, "./data/vlm_cap");
        assert_eq!(
            hydrated.training.clip_vision_model,
            "./models/vision/clip-vit-base-patch16/vision_model.safetensors"
        );
        assert!(hydrated.training.freeze_llm);
        assert_eq!(hydrated.training.worker, "http://192.168.1.9:50051");
        assert_eq!(hydrated.training.boundary_dtype, "fp16");

        let mut studio_state = UiState::default();
        let existing_id = studio_state
            .image_studio
            .nodes
            .iter()
            .find(|n| n.kind == crate::state::StudioNodeKind::LoraPatcher)
            .map(|n| n.id)
            .expect("default graph has LoraPatcher");
        let mut bypassed = vec![existing_id];
        let injected_id = crate::state::load_lora_into_patcher(
            &mut studio_state,
            "models/my_lora.safetensors",
            &mut bypassed,
        )
        .expect("inject into existing LoraPatcher");
        assert_eq!(injected_id, existing_id);
        assert!(!bypassed.contains(&existing_id));
        assert_eq!(
            studio_state.image_studio.lora_path,
            "models/my_lora.safetensors"
        );

        // Remove LoraPatcher and verify load_lora_into_patcher creates and wires one cleanly.
        studio_state
            .image_studio
            .nodes
            .retain(|n| n.kind != crate::state::StudioNodeKind::LoraPatcher);
        studio_state
            .image_studio
            .edges
            .retain(|e| e.from_node != existing_id && e.to_node != existing_id);
        let spawned_id = crate::state::load_lora_into_patcher(
            &mut studio_state,
            "models/spawned_lora.safetensors",
            &mut bypassed,
        )
        .expect("spawn and wire LoraPatcher");
        let compiled = crate::image_graph::compile_image_graph(
            &studio_state.image_studio.nodes,
            &studio_state.image_studio.edges,
            &bypassed,
        )
        .expect("compile graph after spawning LoraPatcher");
        assert_eq!(compiled.lora_node_id, Some(spawned_id));
        assert_eq!(
            studio_state.image_studio.lora_path,
            "models/spawned_lora.safetensors"
        );
    }
}
