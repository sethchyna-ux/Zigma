use crate::state::{
    checkpoint_dir_signature, ArenaComparisonReport, AttachedProcess, CheckpointInfo,
    DiscoveredRun, TokenSampleTelemetry,
};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use zigma_core::compute::{
    GpuAdapterSummary, GpuDevice, GpuModelSession, InterconnectLink, InterconnectTopology,
    InterconnectType, LoraAdapter, LoraApplyMode, ModelSpec, MultiGpuPlanner, SplitMode,
    WgpuEngine,
};
use zigma_core::db::{CheckpointRow, MetricPoint, SecurityAuditRow, ZirconDb};
use zigma_core::security::privacy::{MaskingStrategy, PrivacyFilter};
use zigma_core::security::tenant::TenantId;
use zigma_core::security::{AuditSigner, SecretGuardrail};
use zigma_core::training::{
    discover_runs, is_pid_alive, resolve_converter_tokenizer, resolve_inference_tokenizer,
    BinaryDatasetMeta, CheckpointManager, CorpusBpeTokenizer, DistributedCoordinatorClient,
    InferenceTokenizerSpec, ModelKvCache, TelemetryRecord, Tokenizer, TransformerConfig,
    TransformerLm,
};

#[derive(Debug, Clone)]
pub struct TrainingLaunch {
    pub model_size: String,
    pub backend: String,
    pub boundary_dtype: String,
    pub learning_rate: f64,
    pub allow_resume_overrides: bool,
    pub tokenizer: String,
    pub tokenizer_path: Option<PathBuf>,
    pub data: Option<PathBuf>,
    pub execution_plan: Option<PathBuf>,
    pub split_mode: String,
    pub stage_split_layer: Option<usize>,
    pub tensor_split: Option<String>,
    pub checkpoint_dir: PathBuf,
    pub worker: Option<String>,
    pub steps: usize,
    pub interval: usize,
    pub keep: usize,
    pub seq_len: usize,
    pub batch_size: usize,
    pub micro_batches: usize,
    pub val_data: Option<PathBuf>,
    pub eval_interval: usize,
    pub eval_steps: usize,
    pub d_model: usize,
    pub layers: usize,
    pub heads: usize,
    pub d_ff: usize,
    pub vocab_size: usize,
    pub seed: u64,
    pub auto_snapshot_on_failure: bool,
    pub loss_spike_multiplier: f64,
    pub resume: Option<PathBuf>,
    pub warm_start: Option<PathBuf>,
    pub expected_data_sha256: Option<String>,
}

#[derive(Debug, Clone)]
pub struct GenerationLaunch {
    pub checkpoint: PathBuf,
    pub tokenizer_path: Option<PathBuf>,
    pub prompt: String,
    pub tokens: usize,
    pub custom: bool,
    pub compare_kernels: bool,
    pub kernel_tile: u32,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub stop_sequence: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ArenaLaunch {
    pub mode: String,
    pub checkpoint_a: PathBuf,
    pub checkpoint_b: Option<PathBuf>,
    pub tokenizer_path: Option<PathBuf>,
    pub prompt: String,
    pub tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

#[derive(Debug, Clone)]
pub struct PlanLaunch {
    pub model: String,
    pub split_mode: SplitMode,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub hidden: usize,
    pub ff: usize,
    pub vocab_size: usize,
    pub batch: usize,
    pub seq: usize,
    pub coordinator_vram_mib: u64,
    pub coordinator_free_mib: u64,
    pub worker_vram_mib: u64,
    pub worker_free_mib: u64,
    pub worker_adapter: String,
    pub link_bandwidth_gbps: f64,
    pub link_latency_us: f64,
    pub link_p2p: bool,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub lora_targets: String,
    pub lora_mode: String,
    pub stage_split_layer: Option<usize>,
    pub tensor_split: Option<Vec<f64>>,
    pub output: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub enum BridgeCommand {
    ProbeHardware,
    ProbeNode(String),
    ScanExternalRuns,
    AttachExternalRun(DiscoveredRun),
    DetachExternalRun,
    PauseExternalRun(u32),
    KillAllCliRuns,
    FlushStaleRuns,
    LoadSecurityAudits,
    SetCheckpointWatchDir {
        dir: PathBuf,
        auto_watch: bool,
    },
    ScanCheckpoints(PathBuf),
    DeleteCheckpoint {
        dir: PathBuf,
        checkpoint: PathBuf,
    },
    Fingerprint(PathBuf),
    StartTraining {
        launch: Box<TrainingLaunch>,
        preflight_gate: bool,
    },
    PauseTraining,
    Generate(GenerationLaunch),
    RunArenaComparison(ArenaLaunch),
    Plan(Box<PlanLaunch>),
    LoadPlan(PathBuf),
    SavePlan {
        path: PathBuf,
        plan: Box<zigma_core::compute::MultiGpuExecutionPlan>,
    },
    ScanSecrets(PathBuf),
    ScanSecretText(String),
    RedactPii {
        text: String,
        tenant: String,
    },
    ApplyLaplaceDp {
        tenant: String,
        vector: Vec<f32>,
        epsilon: f64,
        sensitivity: f64,
    },
    ResetDpBudget {
        tenant: String,
    },
    VerifySecurityAuditLedger,
    VerifyAuditSignature {
        payload: String,
        key: String,
        signature: String,
    },
    VerifyEnvelope {
        envelope_json: String,
        key_id: String,
        key_hex: String,
    },
    InspectCheckpoint(PathBuf),
    RunCubeclProbe,
    RunKernelProbe,
    RunDeterministicSuite,
    ScanDatasets(PathBuf),
    TokenizeDataset {
        input: PathBuf,
        output: PathBuf,
        tokenizer_path: Option<PathBuf>,
        vocab_size: usize,
    },
    SplitDataset {
        input: PathBuf,
        train_output: PathBuf,
        val_output: PathBuf,
        val_fraction: f64,
    },
    SplitParagraphs {
        input: PathBuf,
        destination: PathBuf,
        val_fraction: f64,
    },
    ExtractJsonl {
        input: PathBuf,
        output: PathBuf,
    },
    ValidateDataset {
        path: PathBuf,
        vocab_size: usize,
    },
    BuildBpe8kDataset {
        train_input: PathBuf,
        train_output: PathBuf,
        val_input: Option<PathBuf>,
        val_output: Option<PathBuf>,
        tokenizer_path: PathBuf,
        vocab_size: usize,
    },
    RunTerminalCommand {
        command: String,
        cwd: PathBuf,
    },
    SendTerminalInput(String),
    InterruptTerminalProcess,
    QueueImageWorkflow(Box<ImageWorkflowLaunch>),
    CancelImageWorkflow,
    LoadImageHistory,
}

#[derive(Debug, Clone)]
pub struct ImageWorkflowLaunch {
    pub prompt: String,
    pub negative_prompt: String,
    pub model_path: String,
    pub i2v_source_image_path: Option<PathBuf>,
    pub lora_path: Option<String>,
    pub lora_scale: f32,
    pub use_llm_expander: bool,
    pub llm_checkpoint: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub cfg_scale: f32,
    pub sampler: String,
    pub scheduler: String,
    pub seed: u64,
    pub num_frames: u32,
    pub fps: u32,
    pub motion_scale: f32,
    pub camera_motion: String,
    pub i2v_noise_aug: f32,
    pub backend: String,
    pub worker_endpoint: Option<String>,
    pub workflow_json: String,
    pub batch_count: usize,
    pub compiled: crate::image_graph::CompiledImageGraph,
}

#[derive(Debug, Clone)]
pub enum UiEvent {
    Hardware(String),
    Worker(String),
    ProbeFinished,
    ExternalRunsUpdated(Vec<DiscoveredRun>),
    ExternalRunAttached(AttachedProcess),
    ExternalRunDetached,
    TelemetryStep(TelemetryRecord),
    TelemetryBatch {
        run_id: String,
        points: Vec<MetricPoint>,
    },
    Checkpoints(Vec<CheckpointInfo>),
    Datasets(Vec<zigma_core::training::dataset::DatasetMetadata>),
    DatasetOperationProgress {
        task: String,
        current: usize,
        total: usize,
    },
    DatasetOperationFinished(String),
    DatasetOperationError(String),
    TerminalOutput {
        text: String,
        is_stderr: bool,
    },
    TerminalProcessFinished {
        exit_code: Option<i32>,
    },
    TerminalCwdChanged(PathBuf),
    Fingerprint(String),
    TrainingLine(String),
    TrainingFinished(String),
    Generation(String),
    TokenSamples(Vec<TokenSampleTelemetry>),
    GenerationFinished,
    ArenaReport(Box<ArenaComparisonReport>),
    Planner {
        report: String,
        plan: Box<Option<zigma_core::compute::MultiGpuExecutionPlan>>,
        source_path: Option<PathBuf>,
    },
    Security(String),
    SecurityAudits(Vec<SecurityAuditRow>),
    KernelReport(String),
    ImageNodeProgress {
        node_id: Option<usize>,
        step: usize,
        total_steps: usize,
        ms_per_step: f64,
        status: String,
        expanded_prompt: Option<String>,
        preview_png: Option<Vec<u8>>,
    },
    ImageWorkflowFinished {
        row: Box<zigma_core::db::ImageGenerationRow>,
        png_bytes: Vec<u8>,
        video_frames_png: Vec<Vec<u8>>,
        node_timings: Vec<(usize, f64)>,
        batch_done: bool,
    },
    ImageHistoryLoaded(Vec<zigma_core::db::ImageGenerationRow>),
    Error(String),
}

pub struct TerminalChildProcess {
    child: Child,
    stdin: Option<std::process::ChildStdin>,
}

struct BridgeContext {
    tx: mpsc::Sender<UiEvent>,
    child_slot: Arc<Mutex<Option<Child>>>,
    terminal_slot: Arc<Mutex<Option<TerminalChildProcess>>>,
    attached_slot: Arc<Mutex<Option<AttachedProcess>>>,
    checkpoint_watch: Arc<Mutex<(PathBuf, bool, u64)>>,
    image_cancel: Arc<AtomicBool>,
}

pub struct Bridge {
    commands: mpsc::Sender<BridgeCommand>,
    events: mpsc::Receiver<UiEvent>,
    image_cancel: Arc<AtomicBool>,
}

impl Bridge {
    pub fn new() -> Self {
        let (commands, command_rx) = mpsc::channel();
        let (event_tx, events) = mpsc::channel();
        let child: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
        let terminal_proc: Arc<Mutex<Option<TerminalChildProcess>>> = Arc::new(Mutex::new(None));
        let attached: Arc<Mutex<Option<AttachedProcess>>> = Arc::new(Mutex::new(None));
        let checkpoint_watch = Arc::new(Mutex::new((PathBuf::from("./checkpoints"), true, 0u64)));
        let image_cancel = Arc::new(AtomicBool::new(false));

        let watcher_tx = event_tx.clone();
        let watcher_attached = Arc::clone(&attached);
        let watcher_ckpt = Arc::clone(&checkpoint_watch);
        if let Err(err) = thread::Builder::new()
            .name("zircon-watcher".into())
            .spawn(move || watcher_loop(watcher_tx, watcher_attached, watcher_ckpt))
        {
            let _ = event_tx.send(UiEvent::Error(format!("watcher thread failed: {err}")));
        }

        let cmd_tx = event_tx.clone();
        let child_clone = Arc::clone(&child);
        let term_clone = Arc::clone(&terminal_proc);
        let attached_clone = Arc::clone(&attached);
        let watch_clone = Arc::clone(&checkpoint_watch);
        let cancel_clone = Arc::clone(&image_cancel);
        if let Err(err) = thread::Builder::new()
            .name("zircon-bridge".into())
            .spawn(move || {
                while let Ok(command) = command_rx.recv() {
                    let ctx = BridgeContext {
                        tx: cmd_tx.clone(),
                        child_slot: Arc::clone(&child_clone),
                        terminal_slot: Arc::clone(&term_clone),
                        attached_slot: Arc::clone(&attached_clone),
                        checkpoint_watch: Arc::clone(&watch_clone),
                        image_cancel: Arc::clone(&cancel_clone),
                    };
                    thread::spawn(move || handle_command(command, ctx));
                }
            })
        {
            let _ = event_tx.send(UiEvent::Error(format!("bridge thread failed: {err}")));
        }

        Self {
            commands,
            events,
            image_cancel,
        }
    }

    pub fn send(&self, command: BridgeCommand) {
        if matches!(command, BridgeCommand::CancelImageWorkflow) {
            self.image_cancel.store(true, Ordering::SeqCst);
            return;
        }
        let _ = self.commands.send(command);
    }

    pub fn drain(&self) -> Vec<UiEvent> {
        self.events.try_iter().collect()
    }
}

fn watcher_loop(
    tx: mpsc::Sender<UiEvent>,
    attached_slot: Arc<Mutex<Option<AttachedProcess>>>,
    checkpoint_watch: Arc<Mutex<(PathBuf, bool, u64)>>,
) {
    let persistent_db = ZirconDb::open_default().ok();
    let mut tick = 0u64;
    loop {
        let runs = scan_all_external_runs(persistent_db.as_ref());
        let _ = tx.send(UiEvent::ExternalRunsUpdated(runs));

        if let Ok(mut guard) = attached_slot.lock() {
            let mut should_detach = false;
            if let Some(ref mut proc_state) = *guard {
                if !poll_attached_run_db(proc_state, persistent_db.as_ref(), &tx) {
                    tail_attached_run(proc_state, &tx);
                }
                if !is_pid_alive(proc_state.pid) {
                    should_detach = true;
                }
            }
            if should_detach {
                *guard = None;
                let _ = tx.send(UiEvent::ExternalRunDetached);
            }
        }

        if tick.is_multiple_of(2) {
            let scan_target = checkpoint_watch.lock().ok().and_then(|mut guard| {
                let (ref dir, auto_watch, ref mut last_sig) = *guard;
                if !auto_watch {
                    return None;
                }
                let sig = checkpoint_dir_signature(dir);
                if sig != *last_sig {
                    *last_sig = sig;
                    Some(dir.clone())
                } else {
                    None
                }
            });
            if let Some(dir) = scan_target {
                if dir.is_dir() {
                    if let Ok(items) = scan_checkpoints(&dir) {
                        let _ = tx.send(UiEvent::Checkpoints(items));
                    }
                }
            }
        }

        tick = tick.wrapping_add(1);
        thread::sleep(Duration::from_millis(1000));
    }
}

fn handle_command(command: BridgeCommand, ctx: BridgeContext) {
    let tx = ctx.tx;
    match command {
        BridgeCommand::ProbeHardware => {
            let total_ram_gib = system_total_ram_gib();
            let result = pollster::block_on(WgpuEngine::new())
                .map(|engine| format_adapter_summary(&engine.adapter_info, total_ram_gib))
                .or_else(|error| {
                    let adapters = pollster::block_on(WgpuEngine::adapter_names());
                    if adapters.is_empty() {
                        Err(error.to_string())
                    } else {
                        Ok(format!(
                            "{} (adapter enumeration; engine unavailable: {})",
                            adapters.join(", "),
                            error
                        ))
                    }
                });
            match result {
                Ok(value) => {
                    let _ = tx.send(UiEvent::Hardware(value));
                }
                Err(error) => {
                    let _ = tx.send(UiEvent::Error(format!("hardware probe: {error}")));
                }
            }
            let _ = tx.send(UiEvent::ProbeFinished);
        }
        BridgeCommand::ProbeNode(endpoint) => {
            let target = endpoint
                .trim_start_matches("http://")
                .trim_start_matches("https://")
                .to_string();
            let started = Instant::now();
            let link_class = endpoint_link_class(&target);
            let result = target
                .to_socket_addrs()
                .ok()
                .and_then(|mut addrs| addrs.next())
                .and_then(|addr| TcpStream::connect_timeout(&addr, Duration::from_secs(3)).ok());
            let message = match result {
                Some(_) => match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|error| error.to_string())
                    .and_then(|runtime| {
                        runtime.block_on(async {
                            let mut client =
                                DistributedCoordinatorClient::connect(endpoint.clone())
                                    .await
                                    .map_err(|error| error.to_string())?;
                            client
                                .probe_worker()
                                .await
                                .map_err(|error| error.to_string())
                        })
                    }) {
                    Ok(info) => format!(
                        "{} ({}) | session={} step={} | {:.1} ms TCP, endpoint {}",
                        info.node_id,
                        info.backend,
                        if info.session_active {
                            "active"
                        } else {
                            "idle"
                        },
                        info.step,
                        started.elapsed().as_secs_f64() * 1000.0,
                        endpoint
                    ),
                    Err(error) => format!(
                        "TCP reachable ({:.1} ms), gRPC probe failed: {error}",
                        started.elapsed().as_secs_f64() * 1000.0
                    ),
                },
                None => format!("unreachable: {endpoint}"),
            };
            let _ = tx.send(UiEvent::Worker(format!("{message} | link: {link_class}")));
            let _ = tx.send(UiEvent::ProbeFinished);
        }
        BridgeCommand::ScanExternalRuns => {
            let db = ZirconDb::open_default().ok();
            let _ = tx.send(UiEvent::ExternalRunsUpdated(scan_all_external_runs(
                db.as_ref(),
            )));
        }
        BridgeCommand::AttachExternalRun(run) => {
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
            if !poll_attached_run_db(&mut proc_state, db.as_ref(), &tx) {
                tail_attached_run(&mut proc_state, &tx);
            }
            if let Ok(mut guard) = ctx.attached_slot.lock() {
                *guard = Some(proc_state.clone());
            }
            let _ = tx.send(UiEvent::ExternalRunAttached(proc_state));
        }
        BridgeCommand::LoadSecurityAudits => {
            if let Ok(db) = ZirconDb::open_default() {
                if let Ok(rows) = db.recent_security_audits(30) {
                    let _ = tx.send(UiEvent::SecurityAudits(rows));
                }
            }
        }
        BridgeCommand::DetachExternalRun => {
            if let Ok(mut guard) = ctx.attached_slot.lock() {
                *guard = None;
            }
            let _ = tx.send(UiEvent::ExternalRunDetached);
        }
        BridgeCommand::PauseExternalRun(pid) => {
            if let Err(err) = signal_external_pause(pid) {
                let _ = tx.send(UiEvent::Error(format!("pause PID {pid}: {err}")));
            }
        }
        BridgeCommand::KillAllCliRuns => {
            if let Ok(mut slot) = ctx.child_slot.lock() {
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
                    unsafe {
                        let _ = libc::kill(run.pid as libc::pid_t, libc::SIGTERM);
                    }
                }
            }
            #[cfg(unix)]
            {
                let _ = Command::new("pkill")
                    .args(["-f", "zigma-cli.*--train"])
                    .status();
            }
            if let Ok(mut guard) = ctx.attached_slot.lock() {
                *guard = None;
            }
            let _ = tx.send(UiEvent::ExternalRunDetached);
            let _ = tx.send(UiEvent::TrainingFinished("Killed by user".into()));
            let _ = tx.send(UiEvent::ExternalRunsUpdated(scan_all_external_runs(
                db.as_ref(),
            )));
        }
        BridgeCommand::FlushStaleRuns => {
            let db = ZirconDb::open_default().ok();
            let live_runs = scan_all_external_runs(db.as_ref());
            if let Ok(mut guard) = ctx.attached_slot.lock() {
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
        BridgeCommand::SetCheckpointWatchDir { dir, auto_watch } => {
            if let Ok(mut guard) = ctx.checkpoint_watch.lock() {
                *guard = (dir.clone(), auto_watch, u64::MAX);
            }
            if dir.is_dir() {
                if let Ok(items) = scan_checkpoints(&dir) {
                    let _ = tx.send(UiEvent::Checkpoints(items));
                }
            }
        }
        BridgeCommand::ScanCheckpoints(dir) => match scan_checkpoints(&dir) {
            Ok(items) => {
                let _ = tx.send(UiEvent::Checkpoints(items));
            }
            Err(error) => {
                let _ = tx.send(UiEvent::Error(format!("checkpoint scan: {error}")));
            }
        },
        BridgeCommand::DeleteCheckpoint { dir, checkpoint } => {
            match delete_checkpoint(&dir, &checkpoint) {
                Ok(()) => match scan_checkpoints(&dir) {
                    Ok(items) => {
                        let _ = tx.send(UiEvent::Checkpoints(items));
                    }
                    Err(error) => {
                        let _ = tx.send(UiEvent::Error(format!("checkpoint rescan: {error}")));
                    }
                },
                Err(error) => {
                    let _ = tx.send(UiEvent::Error(format!("checkpoint delete: {error}")));
                }
            }
        }
        BridgeCommand::Fingerprint(path) => match fingerprint(&path) {
            Ok(hash) => {
                let _ = tx.send(UiEvent::Fingerprint(hash));
            }
            Err(error) => {
                let _ = tx.send(UiEvent::Error(format!("dataset fingerprint: {error}")));
            }
        },
        BridgeCommand::StartTraining {
            mut launch,
            preflight_gate,
        } => {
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
            run_cli(*launch, tx, ctx.child_slot);
        }
        BridgeCommand::PauseTraining => {
            if let Ok(mut slot) = ctx.child_slot.lock() {
                if let Some(child) = slot.as_mut() {
                    request_graceful_pause(child);
                }
            }
        }
        BridgeCommand::Generate(launch) => run_generation(launch, tx),
        BridgeCommand::RunArenaComparison(launch) => run_arena_comparison(launch, tx),
        BridgeCommand::Plan(plan_req) => run_planner(*plan_req, tx),
        BridgeCommand::ScanSecrets(path) => {
            if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("bin"))
            {
                let _ = tx.send(UiEvent::Security(format!(
                    "{} is a u16 token binary (.bin); SecretGuardrail regex scanning applies to source .txt/.jsonl corpora before tokenization.",
                    path.display()
                )));
            } else {
                match std::fs::read_to_string(&path) {
                    Ok(text) => scan_secret_text(text, tx),
                    Err(error) => {
                        let _ = tx.send(UiEvent::Error(format!("security scan: {error}")));
                    }
                }
            }
        }
        BridgeCommand::ScanSecretText(text) => scan_secret_text(text, tx),
        BridgeCommand::RedactPii { text, tenant } => redact_pii_text(text, tenant, tx),
        BridgeCommand::ApplyLaplaceDp {
            tenant,
            vector,
            epsilon,
            sensitivity,
        } => apply_laplace_dp(tenant, vector, epsilon, sensitivity, tx),
        BridgeCommand::ResetDpBudget { tenant } => reset_dp_budget(tenant, tx),
        BridgeCommand::VerifySecurityAuditLedger => verify_security_audit_ledger(tx),
        BridgeCommand::VerifyAuditSignature {
            payload,
            key,
            signature,
        } => verify_audit_signature(payload, key, signature, tx),
        BridgeCommand::VerifyEnvelope {
            envelope_json,
            key_id,
            key_hex,
        } => verify_envelope(envelope_json, key_id, key_hex, tx),
        BridgeCommand::InspectCheckpoint(path) => inspect_checkpoint(path, tx),
        BridgeCommand::LoadPlan(path) => {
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
                        if let Ok(plan) = serde_json::from_slice::<
                            zigma_core::compute::MultiGpuExecutionPlan,
                        >(&bytes)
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
                                "load planner JSON {}: {serde_err}",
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
        BridgeCommand::SavePlan { path, plan } => {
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
        BridgeCommand::RunCubeclProbe => run_cubecl_probe(tx),
        BridgeCommand::RunKernelProbe => run_kernel_probe(tx),
        BridgeCommand::RunDeterministicSuite => run_deterministic_suite(tx),
        BridgeCommand::ScanDatasets(dir) => {
            let datasets = zigma_core::training::dataset::DatasetManager::scan_directory(&dir);
            let _ = tx.send(UiEvent::Datasets(datasets));
        }
        BridgeCommand::TokenizeDataset {
            input,
            output,
            tokenizer_path,
            vocab_size,
        } => {
            let outcome = (|| -> Result<String, String> {
                let tokenizer =
                    resolve_converter_tokenizer(tokenizer_path.as_deref(), None, Some(vocab_size))?;
                if vocab_size < tokenizer.vocab_size() {
                    return Err(format!(
                        "Configured vocab_size ({vocab_size}) is smaller than tokenizer '{}' vocabulary ({})",
                        tokenizer.identity(),
                        tokenizer.vocab_size()
                    ));
                }
                let tx_prog = tx.clone();
                let stats = zigma_core::training::dataset::DatasetManager::tokenize_to_bin(
                    &input,
                    &output,
                    tokenizer.as_ref(),
                    move |curr, tot| {
                        let _ = tx_prog.send(UiEvent::DatasetOperationProgress {
                            task: "Tokenizing".into(),
                            current: curr,
                            total: tot,
                        });
                    },
                )
                .map_err(|err| err.to_string())?;
                let skipped_note = if stats.skipped_lines > 0 {
                    format!(", skipped {} lines", stats.skipped_lines)
                } else {
                    String::new()
                };
                Ok(format!(
                    "Tokenized {} tokens via {} ({:.2}s, {:.0} tok/s{skipped_note}) -> {}",
                    stats.total_tokens,
                    tokenizer.identity(),
                    stats.duration_ms as f64 / 1000.0,
                    stats.tok_per_sec,
                    output.display()
                ))
            })();
            match outcome {
                Ok(msg) => {
                    let _ = tx.send(UiEvent::DatasetOperationFinished(msg));
                    if let Some(parent) = output.parent() {
                        let datasets =
                            zigma_core::training::dataset::DatasetManager::scan_directory(parent);
                        let _ = tx.send(UiEvent::Datasets(datasets));
                    }
                }
                Err(err) => {
                    let _ = tx.send(UiEvent::DatasetOperationError(format!(
                        "Tokenize failed: {err}"
                    )));
                }
            }
        }
        BridgeCommand::SplitDataset {
            input,
            train_output,
            val_output,
            val_fraction,
        } => {
            match zigma_core::training::dataset::DatasetManager::split_corpus(
                &input,
                &train_output,
                &val_output,
                1.0 - val_fraction,
            ) {
                Ok(stats) => {
                    let msg = format!(
                        "Split dataset: {} train records ({:.1} KB), {} val records ({:.1} KB)",
                        stats.train_records,
                        stats.train_bytes as f64 / 1024.0,
                        stats.val_records,
                        stats.val_bytes as f64 / 1024.0
                    );
                    let _ = tx.send(UiEvent::DatasetOperationFinished(msg));
                    if let Some(parent) = train_output.parent() {
                        let datasets =
                            zigma_core::training::dataset::DatasetManager::scan_directory(parent);
                        let _ = tx.send(UiEvent::Datasets(datasets));
                    }
                }
                Err(err) => {
                    let _ = tx.send(UiEvent::DatasetOperationError(format!(
                        "Split failed: {err}"
                    )));
                }
            }
        }
        BridgeCommand::SplitParagraphs {
            input,
            destination,
            val_fraction,
        } => {
            match zigma_core::training::dataset::DatasetManager::split_corpus_paragraphs(
                &input,
                &destination,
                val_fraction,
            ) {
                Ok(stats) => {
                    let msg = format!(
                        "Paragraph split complete: {} unique paragraphs ({} duplicates deduped). Train: {} paragraphs ({:.1} KB), Val: {} paragraphs ({:.1} KB) -> manifest.json",
                        stats.unique_paragraphs,
                        stats.duplicate_paragraphs,
                        stats.train_paragraphs,
                        stats.train_bytes as f64 / 1024.0,
                        stats.val_paragraphs,
                        stats.val_bytes as f64 / 1024.0
                    );
                    let _ = tx.send(UiEvent::DatasetOperationFinished(msg));
                    let datasets =
                        zigma_core::training::dataset::DatasetManager::scan_directory(&destination);
                    let _ = tx.send(UiEvent::Datasets(datasets));
                }
                Err(err) => {
                    let _ = tx.send(UiEvent::DatasetOperationError(format!(
                        "Paragraph split failed: {err}"
                    )));
                }
            }
        }
        BridgeCommand::ExtractJsonl { input, output } => {
            match zigma_core::training::dataset::DatasetManager::extract_jsonl_to_text(
                &input, &output,
            ) {
                Ok(stats) => {
                    let msg = format!(
                        "Extracted {} records ({:.1} KB clean text, {} skipped) -> {}",
                        stats.records_extracted,
                        stats.output_bytes as f64 / 1024.0,
                        stats.lines_skipped,
                        output.display()
                    );
                    let _ = tx.send(UiEvent::DatasetOperationFinished(msg));
                    if let Some(parent) = output.parent() {
                        let datasets =
                            zigma_core::training::dataset::DatasetManager::scan_directory(parent);
                        let _ = tx.send(UiEvent::Datasets(datasets));
                    }
                }
                Err(err) => {
                    let _ = tx.send(UiEvent::DatasetOperationError(format!(
                        "Extract failed: {err}"
                    )));
                }
            }
        }
        BridgeCommand::ValidateDataset { path, vocab_size } => {
            match zigma_core::training::dataset::DatasetManager::validate_binary(&path, vocab_size)
            {
                Ok(stats) => {
                    if stats.is_valid {
                        let msg = format!(
                            "Binary dataset verified: {} tokens, IDs [min={}, max={}], vocab bound {}",
                            stats.total_tokens, stats.min_token, stats.max_token, stats.vocab_size
                        );
                        let _ = tx.send(UiEvent::DatasetOperationFinished(msg));
                    } else {
                        let err = stats
                            .error
                            .unwrap_or_else(|| "Unknown validation error".into());
                        let _ = tx.send(UiEvent::DatasetOperationError(err));
                    }
                }
                Err(err) => {
                    let _ = tx.send(UiEvent::DatasetOperationError(format!(
                        "Validation read error: {err}"
                    )));
                }
            }
        }
        BridgeCommand::BuildBpe8kDataset {
            train_input,
            train_output,
            val_input,
            val_output,
            tokenizer_path,
            vocab_size,
        } => {
            let outcome = (|| -> Result<String, String> {
                if !train_input.is_file() {
                    return Err(format!(
                        "Training corpus not found: {}",
                        train_input.display()
                    ));
                }
                if let Some(parent) = tokenizer_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent).map_err(|e| {
                            format!(
                                "Failed to create tokenizer directory {}: {e}",
                                parent.display()
                            )
                        })?;
                    }
                }
                let _ = tx.send(UiEvent::DatasetOperationProgress {
                    task: format!("Training BPE-{vocab_size} tokenizer"),
                    current: 0,
                    total: 1,
                });
                let corpus_tok = CorpusBpeTokenizer::train(&train_input, vocab_size)?;
                corpus_tok.save(&tokenizer_path)?;
                let tokenizer = resolve_converter_tokenizer(
                    Some(&tokenizer_path),
                    Some("bpe"),
                    Some(vocab_size),
                )?;

                let tx_prog = tx.clone();
                let train_stats = zigma_core::training::dataset::DatasetManager::tokenize_to_bin(
                    &train_input,
                    &train_output,
                    tokenizer.as_ref(),
                    move |curr, tot| {
                        let _ = tx_prog.send(UiEvent::DatasetOperationProgress {
                            task: "Tokenizing train.bin".into(),
                            current: curr,
                            total: tot,
                        });
                    },
                )
                .map_err(|e| format!("Tokenize train.bin failed: {e}"))?;

                let mut summary = format!(
                    "Trained {} (vocab={}) -> {} & built train.bin ({} tokens{})",
                    tokenizer.identity(),
                    tokenizer.vocab_size(),
                    tokenizer_path.display(),
                    train_stats.total_tokens,
                    if train_stats.skipped_lines > 0 {
                        format!(", skipped {} lines", train_stats.skipped_lines)
                    } else {
                        String::new()
                    }
                );
                if let (Some(v_in), Some(v_out)) = (val_input, val_output) {
                    if v_in.is_file() {
                        let tx_val = tx.clone();
                        let val_stats =
                            zigma_core::training::dataset::DatasetManager::tokenize_to_bin(
                                &v_in,
                                &v_out,
                                tokenizer.as_ref(),
                                move |curr, tot| {
                                    let _ = tx_val.send(UiEvent::DatasetOperationProgress {
                                        task: "Tokenizing val.bin".into(),
                                        current: curr,
                                        total: tot,
                                    });
                                },
                            )
                            .map_err(|e| format!("Tokenize val.bin failed: {e}"))?;
                        summary
                            .push_str(&format!(" + val.bin ({} tokens)", val_stats.total_tokens));
                    }
                }
                Ok(summary)
            })();
            match outcome {
                Ok(summary) => {
                    let _ = tx.send(UiEvent::DatasetOperationFinished(summary));
                    if let Some(parent) = train_output.parent() {
                        let datasets =
                            zigma_core::training::dataset::DatasetManager::scan_directory(parent);
                        let _ = tx.send(UiEvent::Datasets(datasets));
                    }
                }
                Err(err) => {
                    let _ = tx.send(UiEvent::DatasetOperationError(err));
                }
            }
        }
        BridgeCommand::RunTerminalCommand { command, cwd } => {
            run_terminal_command(command, cwd, tx, ctx.terminal_slot);
        }
        BridgeCommand::SendTerminalInput(input) => {
            if let Ok(mut slot) = ctx.terminal_slot.lock() {
                if let Some(proc) = slot.as_mut() {
                    if let Some(stdin) = proc.stdin.as_mut() {
                        use std::io::Write;
                        let _ = stdin.write_all(input.as_bytes());
                        let _ = stdin.flush();
                    }
                }
            }
        }
        BridgeCommand::InterruptTerminalProcess => {
            if let Ok(mut slot) = ctx.terminal_slot.lock() {
                if let Some(proc) = slot.as_mut() {
                    #[cfg(unix)]
                    unsafe {
                        let _ = libc::kill(proc.child.id() as libc::pid_t, libc::SIGINT);
                    }
                    #[cfg(not(unix))]
                    {
                        let _ = proc.child.kill();
                    }
                }
            }
        }
        BridgeCommand::LoadImageHistory => {
            if let Ok(db) = ZirconDb::open_default() {
                if let Ok(rows) = db.recent_image_generations(24) {
                    let _ = tx.send(UiEvent::ImageHistoryLoaded(rows));
                }
            }
        }
        BridgeCommand::QueueImageWorkflow(launch) => {
            ctx.image_cancel.store(false, Ordering::SeqCst);
            let tx_clone = tx.clone();
            let cancel_flag = Arc::clone(&ctx.image_cancel);
            let _ = thread::Builder::new()
                .name("zigma-image-gen".into())
                .spawn(move || {
                    let total_batch = launch.batch_count.clamp(1, 4);
                    let base_seed = launch.seed;
                    for b_idx in 0..total_batch {
                        if b_idx > 0 && cancel_flag.load(Ordering::SeqCst) {
                            break;
                        }
                        let mut item = (*launch).clone();
                        item.seed = base_seed.wrapping_add(b_idx as u64);
                        let batch_done = b_idx + 1 == total_batch;
                        let ok = run_image_workflow(
                            item,
                            tx_clone.clone(),
                            Arc::clone(&cancel_flag),
                            batch_done,
                        );
                        if !ok {
                            break;
                        }
                    }
                });
        }
        BridgeCommand::CancelImageWorkflow => {
            ctx.image_cancel.store(true, Ordering::SeqCst);
        }
    }
}

fn run_terminal_command(
    command_str: String,
    cwd: PathBuf,
    tx: mpsc::Sender<UiEvent>,
    terminal_slot: Arc<Mutex<Option<TerminalChildProcess>>>,
) {
    let trimmed = command_str.trim();
    if trimmed.is_empty() {
        let _ = tx.send(UiEvent::TerminalProcessFinished { exit_code: Some(0) });
        return;
    }

    // Built-in cd command handling
    if trimmed.starts_with("cd ") || trimmed == "cd" {
        let target = if trimmed == "cd" {
            std::env::var("HOME").unwrap_or_else(|_| ".".into())
        } else {
            trimmed[3..].trim().to_string()
        };
        let target_clean = target.trim_matches(|c| c == '\'' || c == '"');
        let new_path = if target_clean.starts_with('/') {
            PathBuf::from(target_clean)
        } else if target_clean == "~" || target_clean.starts_with("~/") {
            if let Ok(home) = std::env::var("HOME") {
                if target_clean == "~" {
                    PathBuf::from(home)
                } else {
                    PathBuf::from(home).join(&target_clean[2..])
                }
            } else {
                PathBuf::from(target_clean)
            }
        } else {
            cwd.join(target_clean)
        };

        if new_path.is_dir() {
            let canonical = new_path.canonicalize().unwrap_or(new_path);
            let _ = tx.send(UiEvent::TerminalOutput {
                text: format!("Changed directory to {}", canonical.display()),
                is_stderr: false,
            });
            let _ = tx.send(UiEvent::TerminalCwdChanged(canonical));
            let _ = tx.send(UiEvent::TerminalProcessFinished { exit_code: Some(0) });
        } else {
            let _ = tx.send(UiEvent::TerminalOutput {
                text: format!("cd: no such file or directory: {}", target_clean),
                is_stderr: true,
            });
            let _ = tx.send(UiEvent::TerminalProcessFinished { exit_code: Some(1) });
        }
        return;
    }

    let (shell, arg) = if cfg!(windows) {
        ("cmd.exe", "/C")
    } else {
        let sh = std::env::var("SHELL").unwrap_or_else(|_| "/bin/zsh".into());
        (sh.leak() as &str, "-c")
    };

    let mut cmd = Command::new(shell);
    cmd.arg(arg)
        .arg(&command_str)
        .current_dir(&cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    match cmd.spawn() {
        Ok(mut child) => {
            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            let stdin = child.stdin.take();

            if let Ok(mut slot) = terminal_slot.lock() {
                *slot = Some(TerminalChildProcess { child, stdin });
            }

            let tx_out = tx.clone();
            if let Some(stdout) = stdout {
                thread::Builder::new()
                    .name("term-stdout".into())
                    .spawn(move || {
                        let reader = BufReader::new(stdout);
                        for line in reader.lines().map_while(Result::ok) {
                            let _ = tx_out.send(UiEvent::TerminalOutput {
                                text: line,
                                is_stderr: false,
                            });
                        }
                    })
                    .ok();
            }

            let tx_err = tx.clone();
            if let Some(stderr) = stderr {
                thread::Builder::new()
                    .name("term-stderr".into())
                    .spawn(move || {
                        let reader = BufReader::new(stderr);
                        for line in reader.lines().map_while(Result::ok) {
                            let _ = tx_err.send(UiEvent::TerminalOutput {
                                text: line,
                                is_stderr: true,
                            });
                        }
                    })
                    .ok();
            }

            let slot_clone = Arc::clone(&terminal_slot);
            thread::Builder::new()
                .name("term-wait".into())
                .spawn(move || {
                    let mut exit_code = None;
                    loop {
                        thread::sleep(std::time::Duration::from_millis(50));
                        let mut is_done = false;
                        if let Ok(mut slot) = slot_clone.lock() {
                            if let Some(proc) = slot.as_mut() {
                                match proc.child.try_wait() {
                                    Ok(Some(status)) => {
                                        exit_code = status.code();
                                        is_done = true;
                                    }
                                    Ok(None) => {}
                                    Err(_) => {
                                        is_done = true;
                                    }
                                }
                            } else {
                                is_done = true;
                            }
                            if is_done {
                                *slot = None;
                                break;
                            }
                        }
                    }
                    let _ = tx.send(UiEvent::TerminalProcessFinished { exit_code });
                })
                .ok();
        }
        Err(err) => {
            let _ = tx.send(UiEvent::TerminalOutput {
                text: format!("Failed to spawn process: {err}"),
                is_stderr: true,
            });
            let _ = tx.send(UiEvent::TerminalProcessFinished {
                exit_code: Some(127),
            });
        }
    }
}

fn external_run_dirs() -> Vec<PathBuf> {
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

fn external_db_paths() -> Vec<PathBuf> {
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

fn scan_all_external_runs(persistent_db: Option<&ZirconDb>) -> Vec<DiscoveredRun> {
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
        if !run.is_alive && run.status != "Tripped" {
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

fn poll_attached_run_db(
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

struct SecurityAuditEvent<'a> {
    tenant: &'a str,
    action_type: &'a str,
    target_ref: &'a str,
    verdict: &'a str,
    dp_epsilon: f64,
    details_json: &'a str,
}

fn encode_hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn parse_audit_key_text(raw: &str) -> Option<Vec<u8>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() == 64 {
        if let Ok(decoded) = decode_hex(trimmed) {
            return Some(decoded);
        }
    }
    Some(trimmed.as_bytes().to_vec())
}

fn resolve_audit_signing_key(db: &ZirconDb) -> Result<Vec<u8>, String> {
    if let Ok(env_key) = std::env::var("ZIGMA_AUDIT_HMAC_KEY") {
        if !env_key.trim().is_empty() {
            return Ok(env_key.into_bytes());
        }
    }
    let key_path = db
        .path()
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .join("audit.key");
    if key_path.is_file() {
        let contents = std::fs::read_to_string(&key_path)
            .map_err(|e| format!("read audit key {}: {e}", key_path.display()))?;
        if let Some(parsed) = parse_audit_key_text(&contents) {
            return Ok(parsed);
        }
    }
    if let Some(parent) = key_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create audit key dir {}: {e}", parent.display()))?;
    }
    let key_bytes = AuditSigner::generate_key_bytes();
    let encoded = format!("{}\n", encode_hex(&key_bytes));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    match opts.open(&key_path) {
        Ok(mut file) => {
            use std::io::Write;
            file.write_all(encoded.as_bytes())
                .and_then(|()| file.sync_all())
                .map_err(|e| format!("write audit key {}: {e}", key_path.display()))?;
            Ok(key_bytes.to_vec())
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            let contents = std::fs::read_to_string(&key_path)
                .map_err(|e| format!("read audit key {}: {e}", key_path.display()))?;
            parse_audit_key_text(&contents)
                .ok_or_else(|| format!("audit key {} exists but is empty", key_path.display()))
        }
        Err(err) => Err(format!("create audit key {}: {err}", key_path.display())),
    }
}

fn record_security_audit_and_emit(tx: &mpsc::Sender<UiEvent>, event: SecurityAuditEvent<'_>) {
    if let Ok(db) = ZirconDb::open_default() {
        let signing_key = resolve_audit_signing_key(&db).ok();
        let _ = db.record_security_audit_signed(
            event.tenant,
            event.action_type,
            event.target_ref,
            event.verdict,
            event.dp_epsilon,
            signing_key.as_deref(),
            event.details_json,
        );
        if let Ok(rows) = db.recent_security_audits(30) {
            let _ = tx.send(UiEvent::SecurityAudits(rows));
        }
    }
}

fn verify_security_audit_ledger(tx: mpsc::Sender<UiEvent>) {
    let outcome = (|| -> Result<String, String> {
        let db = ZirconDb::open_default().map_err(|e| format!("open audit db: {e}"))?;
        let key = resolve_audit_signing_key(&db)?;
        let report = db
            .verify_security_audit_chain(Some(&key))
            .map_err(|e| format!("verify audit chain: {e}"))?;
        if !report.tampered_row_ids.is_empty() {
            return Err(format!(
                "Audit ledger TAMPERING detected on {} row(s): {:?} (verified hash={}/{}, hmac={}, unsigned={}, legacy={})",
                report.tampered_row_ids.len(),
                report.tampered_row_ids,
                report.verified_hash_rows,
                report.total_rows,
                report.verified_hmac_rows,
                report.unsigned_rows,
                report.legacy_unchained_rows
            ));
        }
        Ok(format!(
            "Audit ledger verification PASSED: total_rows={} verified_hash={} verified_hmac={} unsigned={} legacy_unchained={}",
            report.total_rows,
            report.verified_hash_rows,
            report.verified_hmac_rows,
            report.unsigned_rows,
            report.legacy_unchained_rows
        ))
    })();
    match outcome {
        Ok(summary) => {
            let _ = tx.send(UiEvent::Security(summary));
        }
        Err(err) => {
            let _ = tx.send(UiEvent::Error(err));
        }
    }
}

fn scan_external_runs() -> Vec<DiscoveredRun> {
    discover_runs(&external_run_dirs())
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
        .collect()
}

fn tail_attached_run(proc_state: &mut AttachedProcess, tx: &mpsc::Sender<UiEvent>) {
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

fn signal_external_pause(pid: u32) -> Result<(), String> {
    if !is_pid_alive(pid) {
        return Err("process is no longer running".into());
    }
    #[cfg(unix)]
    {
        let native_pid =
            libc::pid_t::try_from(pid).map_err(|_| "PID exceeds platform pid_t".to_string())?;
        let rc = unsafe { libc::kill(native_pid, libc::SIGINT) };
        if rc == 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error().to_string())
        }
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        Err("signal forwarding is only supported on Unix hosts".into())
    }
}

fn normalize_sha256_digest(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    let hex_part = trimmed
        .strip_prefix("sha256:")
        .or_else(|| trimmed.strip_prefix("SHA256:"))
        .unwrap_or(trimmed);
    if hex_part.len() != 64 || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "Invalid expected SHA-256 '{trimmed}': expected 64 hex digits (optional 'sha256:' prefix)"
        ));
    }
    Ok(format!("sha256:{}", hex_part.to_ascii_lowercase()))
}

fn run_preflight_security_gate(
    launch: &TrainingLaunch,
    tx: &mpsc::Sender<UiEvent>,
) -> Result<Option<String>, String> {
    let Some(data_path) = launch.data.as_ref() else {
        let _ = tx.send(UiEvent::Security(
            "Pre-flight gate passed: synthetic token stream selected (no dataset file).".into(),
        ));
        return Ok(None);
    };
    let hash = fingerprint(data_path).map_err(|err| format!("pre-flight fingerprint: {err}"))?;
    let _ = tx.send(UiEvent::Fingerprint(hash.clone()));

    if let Some(ref raw_expected) = launch.expected_data_sha256 {
        let expected_norm = normalize_sha256_digest(raw_expected)?;
        if hash != expected_norm {
            record_security_audit_and_emit(
                tx,
                SecurityAuditEvent {
                    tenant: "zircon-ui",
                    action_type: "preflight_gate",
                    target_ref: &data_path.display().to_string(),
                    verdict: "VIOLATION",
                    dp_epsilon: 0.0,
                    details_json: &serde_json::json!({
                        "expected_sha256": expected_norm,
                        "actual_sha256": hash,
                    })
                    .to_string(),
                },
            );
            return Err(format!(
                "Pre-flight gate blocked launch: SHA-256 mismatch for {} (expected {}, got {})",
                data_path.display(),
                expected_norm,
                hash
            ));
        }
    }

    let is_bin = data_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("bin"));
    if is_bin {
        let meta = std::fs::metadata(data_path)
            .map_err(|err| format!("pre-flight dataset stat: {err}"))?;
        let bytes_len = meta.len();
        if !bytes_len.is_multiple_of(2) {
            return Err(format!(
                "Pre-flight gate blocked launch: binary dataset {} has odd byte count ({bytes_len})",
                data_path.display()
            ));
        }
        let sidecar = BinaryDatasetMeta::load_for(data_path)
            .map_err(|err| format!("pre-flight binary metadata check: {err}"))?;
        if let Some(ref meta_info) = sidecar {
            if meta_info.bin_sha256 != hash {
                record_security_audit_and_emit(
                    tx,
                    SecurityAuditEvent {
                        tenant: "zircon-ui",
                        action_type: "preflight_gate",
                        target_ref: &data_path.display().to_string(),
                        verdict: "VIOLATION",
                        dp_epsilon: 0.0,
                        details_json: &serde_json::json!({
                            "sidecar_sha256": meta_info.bin_sha256,
                            "actual_sha256": hash,
                        })
                        .to_string(),
                    },
                );
                return Err(format!(
                    "Pre-flight gate blocked launch: {} does not match sidecar .bin.meta.json SHA-256",
                    data_path.display()
                ));
            }
        }
        let sidecar_note = sidecar
            .as_ref()
            .map(|m| {
                format!(
                    "Sidecar tokenizer: {} (vocab={}). ",
                    m.tokenizer_id, m.vocab_size
                )
            })
            .unwrap_or_default();
        let report = format!(
            "Pre-flight security gate PASSED (binary SHA-256 verified) for {}\nFingerprint: {hash}\n{sidecar_note}u16 token binary ({} tokens); scan source text/JSONL before tokenization for secret regex checks.",
            data_path.display(),
            bytes_len / 2
        );
        record_security_audit_and_emit(
            tx,
            SecurityAuditEvent {
                tenant: "zircon-ui",
                action_type: "preflight_gate",
                target_ref: &data_path.display().to_string(),
                verdict: "PASS",
                dp_epsilon: 0.0,
                details_json: &serde_json::json!({
                    "fingerprint": hash,
                    "bytes": bytes_len,
                    "format": "bin_u16",
                    "sidecar_verified": sidecar.is_some(),
                })
                .to_string(),
            },
        );
        let _ = tx.send(UiEvent::Security(report));
        return Ok(Some(hash));
    }

    let mut file =
        std::fs::File::open(data_path).map_err(|err| format!("pre-flight dataset open: {err}"))?;
    let guardrail = SecretGuardrail::new();
    const CHUNK_BYTES: usize = 2 * 1024 * 1024;
    const OVERLAP_BYTES: usize = 512;
    let mut raw = vec![0u8; OVERLAP_BYTES + CHUNK_BYTES];
    let mut carry_len = 0usize;
    let mut window_base = 0usize;
    let mut bytes_scanned = 0u64;
    let mut findings = Vec::new();
    loop {
        let n = file
            .read(&mut raw[carry_len..])
            .map_err(|err| format!("pre-flight dataset read: {err}"))?;
        if n == 0 {
            break;
        }
        bytes_scanned += n as u64;
        let total_window = carry_len + n;
        let text = String::from_utf8_lossy(&raw[..total_window]);
        let detected = guardrail.detect_secrets(&text);
        if !detected.is_empty() {
            findings = detected
                .into_iter()
                .map(|mut finding| {
                    finding.start = finding.start.saturating_add(window_base);
                    finding.end = finding.end.saturating_add(window_base);
                    finding
                })
                .collect();
            break;
        }
        let keep = total_window.min(OVERLAP_BYTES);
        let drop_prefix = total_window - keep;
        raw.copy_within(drop_prefix..total_window, 0);
        carry_len = keep;
        window_base = window_base.saturating_add(drop_prefix);
    }
    if findings.is_empty() {
        let report = format!(
            "Pre-flight security gate PASSED for {}\nFingerprint: {hash}\nScanned {bytes_scanned} bytes: 0 credential patterns detected.",
            data_path.display()
        );
        record_security_audit_and_emit(
            tx,
            SecurityAuditEvent {
                tenant: "zircon-ui",
                action_type: "preflight_gate",
                target_ref: &data_path.display().to_string(),
                verdict: "PASS",
                dp_epsilon: 0.0,
                details_json: &serde_json::json!({
                    "fingerprint": hash,
                    "bytes": bytes_scanned,
                    "findings": 0
                })
                .to_string(),
            },
        );
        let _ = tx.send(UiEvent::Security(report));
        Ok(Some(hash))
    } else {
        let summary = findings
            .iter()
            .take(10)
            .map(|finding| {
                format!(
                    "- {} at {}..{} ({})",
                    finding.kind, finding.start, finding.end, finding.preview
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let report = format!(
            "Pre-flight security gate BLOCKED training for {}\nFingerprint: {hash}\nDetected {} secret findings (scanned {bytes_scanned} bytes):\n{summary}",
            data_path.display(),
            findings.len()
        );
        record_security_audit_and_emit(
            tx,
            SecurityAuditEvent {
                tenant: "zircon-ui",
                action_type: "preflight_gate",
                target_ref: &data_path.display().to_string(),
                verdict: "VIOLATION",
                dp_epsilon: 0.0,
                details_json: &serde_json::json!({
                    "fingerprint": hash,
                    "findings": findings.len()
                })
                .to_string(),
            },
        );
        let _ = tx.send(UiEvent::Security(report));
        Err(format!(
            "Pre-flight gate blocked launch: {} secret pattern(s) found in {}",
            findings.len(),
            data_path.display()
        ))
    }
}

fn run_planner(req: PlanLaunch, tx: mpsc::Sender<UiEvent>) {
    let adapters = pollster::block_on(WgpuEngine::adapter_names());
    if adapters.is_empty() {
        let _ = tx.send(UiEvent::Error(
            "planner requires a discovered coordinator WGPU adapter".into(),
        ));
        return;
    }
    if req.worker_adapter.trim().is_empty() {
        let _ = tx.send(UiEvent::Error("worker adapter identity is required".into()));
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
    let devices = vec![
        GpuDevice::new(
            0,
            &adapters[0],
            req.coordinator_vram_mib.saturating_mul(mib),
            req.coordinator_free_mib.saturating_mul(mib),
        ),
        GpuDevice::new(
            1,
            req.worker_adapter,
            req.worker_vram_mib.saturating_mul(mib),
            req.worker_free_mib.saturating_mul(mib),
        ),
    ];
    // Token embeddings + LM head + final RMSNorm (in FP32 = 4 bytes/param).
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
    .with_vocab_size(req.vocab_size);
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
}

fn system_total_ram_gib() -> Option<f64> {
    #[cfg(unix)]
    {
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let total_pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
        if page_size > 0 && total_pages > 0 {
            let gib = 1024_f64 * 1024.0 * 1024.0;
            return Some((page_size as f64 * total_pages as f64) / gib);
        }
    }
    None
}

pub fn format_adapter_summary(info: &GpuAdapterSummary, total_ram_gib: Option<f64>) -> String {
    let is_apple_unified = info.backend == "Metal" && info.device_type == "IntegratedGpu";
    if is_apple_unified {
        match total_ram_gib {
            Some(ram) => {
                // Metal recommended max working set on Apple Silicon is ~75% of Unified RAM.
                let metal_working_set_gib = ram * 0.75;
                format!(
                    "{} | Metal (Unified GPU) | Unified RAM: {:.1} GiB total (~{:.1} GiB Metal budget)",
                    info.name, ram, metal_working_set_gib
                )
            }
            None => format!(
                "{} | Metal (Unified GPU) | Unified RAM telemetry unavailable",
                info.name
            ),
        }
    } else {
        let ram_text = total_ram_gib
            .map(|ram| format!("System RAM: {:.1} GiB", ram))
            .unwrap_or_else(|| "System RAM telemetry unavailable".into());
        format!(
            "{} | {} | {} | PCI {:04x}:{:04x} | {}",
            info.name, info.backend, info.device_type, info.vendor, info.device, ram_text
        )
    }
}

fn request_graceful_pause(child: &mut Child) {
    #[cfg(unix)]
    {
        // zigma-cli traps SIGINT and commits an atomic checkpoint before exit.
        unsafe {
            let _ = libc::kill(child.id() as libc::pid_t, libc::SIGINT);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = child.kill();
    }
}

fn run_cubecl_probe(tx: mpsc::Sender<UiEvent>) {
    match Command::new(cli_path()).arg("--cubecl-probe").output() {
        Ok(output) => {
            let mut report = String::from_utf8_lossy(&output.stdout).to_string();
            if !output.status.success() {
                report.push_str(&String::from_utf8_lossy(&output.stderr));
            }
            record_security_audit_and_emit(
                &tx,
                SecurityAuditEvent {
                    tenant: "zircon-ui",
                    action_type: "cubecl_probe",
                    target_ref: "wgpu",
                    verdict: if output.status.success() {
                        "PASS"
                    } else {
                        "VIOLATION"
                    },
                    dp_epsilon: 0.0,
                    details_json: &serde_json::json!({ "success": output.status.success() })
                        .to_string(),
                },
            );
            let _ = tx.send(UiEvent::Security(report));
        }
        Err(error) => {
            let _ = tx.send(UiEvent::Error(format!("CubeCL probe: {error}")));
        }
    }
    let _ = tx.send(UiEvent::ProbeFinished);
}

fn run_kernel_probe(tx: mpsc::Sender<UiEvent>) {
    match Command::new(cli_path())
        .args(["--cubecl-probe", "--dump-wgsl"])
        .output()
    {
        Ok(output) => {
            let mut report = String::from_utf8_lossy(&output.stdout).to_string();
            if !output.status.success() {
                report.push_str(&String::from_utf8_lossy(&output.stderr));
            }
            let _ = tx.send(UiEvent::KernelReport(report));
        }
        Err(error) => {
            let _ = tx.send(UiEvent::Error(format!("kernel parity probe: {error}")));
        }
    }
    let _ = tx.send(UiEvent::ProbeFinished);
}

fn run_deterministic_suite(tx: mpsc::Sender<UiEvent>) {
    let mut command = Command::new("cargo");
    command
        .args([
            "test",
            "-p",
            "zigma-core",
            "--test",
            "correct_training",
            "--test",
            "pausable_training_test",
            "--",
            "--nocapture",
        ])
        .current_dir(
            std::env::var_os("ZIGMA_WORKSPACE_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(".")),
        );
    match command.output() {
        Ok(output) => {
            let mut report = String::from_utf8_lossy(&output.stdout).to_string();
            if !output.status.success() {
                report.push_str(&String::from_utf8_lossy(&output.stderr));
            }
            record_security_audit_and_emit(
                &tx,
                SecurityAuditEvent {
                    tenant: "zircon-ui",
                    action_type: "det_suite",
                    target_ref: "correct_training+pausable_training_test",
                    verdict: if output.status.success() {
                        "PASS"
                    } else {
                        "VIOLATION"
                    },
                    dp_epsilon: 0.0,
                    details_json: &serde_json::json!({ "success": output.status.success() })
                        .to_string(),
                },
            );
            let _ = tx.send(UiEvent::Security(format!(
                "Deterministic suite {}\n{}",
                if output.status.success() {
                    "passed"
                } else {
                    "failed"
                },
                report
            )));
        }
        Err(error) => {
            let _ = tx.send(UiEvent::Error(format!("deterministic suite: {error}")));
        }
    }
    let _ = tx.send(UiEvent::ProbeFinished);
}

fn endpoint_link_class(endpoint: &str) -> &'static str {
    let host = endpoint
        .rsplit_once(':')
        .map(|(host, _)| host)
        .unwrap_or(endpoint)
        .trim_matches(['[', ']']);
    if host.starts_with("169.254.") {
        "link-local/direct Ethernet"
    } else if host.starts_with("10.")
        || host.starts_with("192.168.")
        || (host.starts_with("172.")
            && host
                .split('.')
                .nth(1)
                .and_then(|part| part.parse::<u8>().ok())
                .is_some_and(|octet| (16..=31).contains(&octet)))
    {
        "RFC1918/private network"
    } else {
        "non-private endpoint"
    }
}

fn scan_secret_text(text: String, tx: mpsc::Sender<UiEvent>) {
    let guardrail = SecretGuardrail::new();
    let findings = guardrail.detect_secrets(&text);
    let target_hash = format!("sha256:{:x}", Sha256::digest(text.as_bytes()));
    let (verdict, report) = if findings.is_empty() {
        ("PASS", "No credential patterns detected.".to_string())
    } else {
        let msg = findings
            .iter()
            .map(|finding| {
                format!(
                    "{} at {}..{} ({})",
                    finding.kind, finding.start, finding.end, finding.preview
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        ("VIOLATION", msg)
    };
    record_security_audit_and_emit(
        &tx,
        SecurityAuditEvent {
            tenant: "zircon-ui",
            action_type: "secret_scan",
            target_ref: &target_hash,
            verdict,
            dp_epsilon: 0.0,
            details_json: &serde_json::json!({
                "findings": findings.len(),
                "bytes": text.len()
            })
            .to_string(),
        },
    );
    let _ = tx.send(UiEvent::Security(report));
}

fn redact_pii_text(text: String, tenant_id: String, tx: mpsc::Sender<UiEvent>) {
    let filter = PrivacyFilter::default();
    let target_hash = format!("sha256:{:x}", Sha256::digest(text.as_bytes()));
    let report = filter.redact_text(&text, &MaskingStrategy::Redact);
    let found_count = report.detected_pii.len();
    let mut output = format!(
        "Deterministic PII redaction detected {} items (no DP noise applied).\n\nSanitized text:\n{}",
        found_count, report.sanitized_text
    );
    if !report.detected_pii.is_empty() {
        output.push_str("\n\nFindings:");
        for finding in report.detected_pii {
            output.push_str(&format!(
                "\n- {} at {}..{}",
                finding.kind, finding.start, finding.end
            ));
        }
    }
    record_security_audit_and_emit(
        &tx,
        SecurityAuditEvent {
            tenant: if tenant_id.trim().is_empty() {
                "zircon-ui"
            } else {
                tenant_id.trim()
            },
            action_type: "pii_redact",
            target_ref: &target_hash,
            verdict: if found_count > 0 { "REDACTED" } else { "PASS" },
            dp_epsilon: 0.0,
            details_json: &serde_json::json!({
                "redacted_items": found_count,
                "mode": "deterministic_redaction"
            })
            .to_string(),
        },
    );
    let _ = tx.send(UiEvent::Security(output));
}

fn apply_laplace_dp(
    tenant_id: String,
    vector: Vec<f32>,
    epsilon: f64,
    sensitivity: f64,
    tx: mpsc::Sender<UiEvent>,
) {
    let tenant_name = tenant_id.trim();
    if tenant_name.is_empty() {
        let _ = tx.send(UiEvent::Error(
            "Laplace DP: tenant name must not be empty".into(),
        ));
        return;
    }
    if !epsilon.is_finite() || epsilon <= 0.0 || !sensitivity.is_finite() || sensitivity < 0.0 {
        let _ = tx.send(UiEvent::Error(
            "Laplace DP: epsilon must be > 0 and sensitivity >= 0".into(),
        ));
        return;
    }
    if vector.is_empty() || vector.iter().any(|v| !v.is_finite()) {
        let _ = tx.send(UiEvent::Error(
            "Laplace DP: vector must be non-empty and finite".into(),
        ));
        return;
    }

    let result = (|| -> Result<(String, f64, f64, f64), String> {
        let db = ZirconDb::open_default().map_err(|e| format!("open DP budget db: {e}"))?;
        let budget_row = db.consume_dp_budget(tenant_name, epsilon, 0.0, 5.0, 1e-5)?;
        let tenant = TenantId::new(tenant_name);
        let filter =
            PrivacyFilter::new(budget_row.max_epsilon + 1e-12, budget_row.max_delta + 1e-12);
        filter.budget_manager().hydrate_budget(
            &tenant,
            budget_row.max_epsilon + 1e-12,
            (budget_row.consumed_epsilon - epsilon).max(0.0),
            budget_row.max_delta + 1e-12,
            budget_row.consumed_delta,
        );
        let noisy = filter
            .add_laplace_noise_to_vector(&tenant, &vector, epsilon, sensitivity)
            .map_err(|e| e.to_string())?;
        let formatted: Vec<String> = noisy.iter().map(|v| format!("{v:.6}")).collect();
        let report = format!(
            "Applied calibrated ({epsilon:.4}, 0)-Laplace DP noise (scale={:.6}) to {}-dim vector for tenant '{tenant_name}'.\nRemaining persisted budget: {:.4} / {:.4} epsilon\n\nPerturbed vector:\n[{}]",
            sensitivity / epsilon,
            vector.len(),
            budget_row.remaining_epsilon(),
            budget_row.max_epsilon,
            formatted.join(", ")
        );
        Ok((
            report,
            budget_row.remaining_epsilon(),
            budget_row.max_epsilon,
            noisy.len() as f64,
        ))
    })();

    match result {
        Ok((report, remaining_eps, max_eps, dims)) => {
            record_security_audit_and_emit(
                &tx,
                SecurityAuditEvent {
                    tenant: tenant_name,
                    action_type: "dp_laplace",
                    target_ref: &format!("vector:len={}", dims as usize),
                    verdict: "PASS",
                    dp_epsilon: epsilon,
                    details_json: &serde_json::json!({
                        "sensitivity": sensitivity,
                        "noise_scale": sensitivity / epsilon,
                        "remaining_epsilon": remaining_eps,
                        "max_epsilon": max_eps,
                    })
                    .to_string(),
                },
            );
            let _ = tx.send(UiEvent::Security(report));
        }
        Err(error) => {
            record_security_audit_and_emit(
                &tx,
                SecurityAuditEvent {
                    tenant: tenant_name,
                    action_type: "dp_laplace",
                    target_ref: &format!("vector:len={}", vector.len()),
                    verdict: "VIOLATION",
                    dp_epsilon: 0.0,
                    details_json: &serde_json::json!({ "error": error }).to_string(),
                },
            );
            let _ = tx.send(UiEvent::Error(format!("Laplace DP: {error}")));
        }
    }
}

fn reset_dp_budget(tenant_id: String, tx: mpsc::Sender<UiEvent>) {
    let tenant_name = tenant_id.trim();
    if tenant_name.is_empty() {
        let _ = tx.send(UiEvent::Error(
            "DP budget reset: tenant name must not be empty".into(),
        ));
        return;
    }
    match ZirconDb::open_default()
        .map_err(|e| e.to_string())
        .and_then(|db| {
            db.reset_dp_budget(tenant_name, 5.0, 1e-5)
                .map_err(|e| e.to_string())
        }) {
        Ok(row) => {
            record_security_audit_and_emit(
                &tx,
                SecurityAuditEvent {
                    tenant: tenant_name,
                    action_type: "dp_budget_reset",
                    target_ref: tenant_name,
                    verdict: "PASS",
                    dp_epsilon: 0.0,
                    details_json: &serde_json::json!({
                        "max_epsilon": row.max_epsilon,
                        "remaining_epsilon": row.remaining_epsilon()
                    })
                    .to_string(),
                },
            );
            let _ = tx.send(UiEvent::Security(format!(
                "Reset persisted DP budget for tenant '{tenant_name}' to {:.4} epsilon / {:.1e} delta.",
                row.max_epsilon, row.max_delta
            )));
        }
        Err(err) => {
            let _ = tx.send(UiEvent::Error(format!("DP budget reset: {err}")));
        }
    }
}

fn inspect_checkpoint(path: PathBuf, tx: mpsc::Sender<UiEvent>) {
    match CheckpointManager::verify_integrity(&path) {
        Ok(report) => {
            let topology = if report.has_worker {
                "distributed pipeline stage worker"
            } else {
                "local coordinator-only"
            };
            let verdict = if report.verified_ok {
                "PASS"
            } else {
                "VIOLATION"
            };
            let text = format!(
                "Checkpoint audit ({verdict}): {}\nstep={} format_version={} timestamp={}\nparameters={}\ndataset_identity={}\nworker_snapshot={} topology={}\ntensors_file={}\nexpected_sha256={}\nactual_sha256={}\nintegrity={}\n",
                report.path.display(),
                report.step,
                report.version,
                if report.timestamp_utc.is_empty() {
                    "recorded"
                } else {
                    &report.timestamp_utc
                },
                report.parameters,
                report.dataset_identity.as_deref().unwrap_or("not recorded"),
                report
                    .worker_snapshot_hash
                    .as_deref()
                    .unwrap_or("not recorded"),
                topology,
                report.tensors_file.as_deref().unwrap_or("inline JSON"),
                report
                    .expected_tensors_sha256
                    .as_deref()
                    .unwrap_or("not recorded"),
                report
                    .actual_tensors_sha256
                    .as_deref()
                    .unwrap_or("not computed"),
                report.verification_detail,
            );
            if let Ok(db) = ZirconDb::open_default() {
                if let Ok(meta) = CheckpointManager::load_metadata(&path) {
                    let info = CheckpointInfo {
                        path: path.clone(),
                        step: meta.step,
                        loss: meta.loss,
                        validation_loss: meta.validation_loss,
                        timestamp: meta.timestamp_utc,
                        version: meta.version,
                        dataset_identity: meta.dataset_identity,
                        dataset_cursor: meta.dataset_cursor,
                        parameters: meta.config.parameter_count(),
                        has_worker: meta.has_worker,
                        worker_snapshot_hash: meta.worker_snapshot_hash,
                        execution_plan_hash: meta.execution_plan_hash,
                        optimizer_tensors: if meta.has_worker { 2 } else { 0 },
                        bytes: report.bytes,
                        verified_ok: report.verified_ok,
                        verification_detail: Some(report.verification_detail.clone()),
                    };
                    upsert_checkpoint_cache(&db, &info);
                }
            }
            record_security_audit_and_emit(
                &tx,
                SecurityAuditEvent {
                    tenant: "zircon-ui",
                    action_type: "ckpt_audit",
                    target_ref: &path.display().to_string(),
                    verdict,
                    dp_epsilon: 0.0,
                    details_json: &serde_json::json!({
                        "step": report.step,
                        "parameters": report.parameters,
                        "topology": topology,
                        "verified_ok": report.verified_ok,
                        "verification_detail": report.verification_detail,
                        "expected_tensors_sha256": report.expected_tensors_sha256,
                        "actual_tensors_sha256": report.actual_tensors_sha256,
                        "worker_snapshot_hash": report.worker_snapshot_hash,
                    })
                    .to_string(),
                },
            );
            if !report.verified_ok {
                let _ = tx.send(UiEvent::Error(format!(
                    "checkpoint audit FAILED {}: {}",
                    path.display(),
                    report.verification_detail
                )));
            }
            let _ = tx.send(UiEvent::Security(text));
        }
        Err(error) => {
            record_security_audit_and_emit(
                &tx,
                SecurityAuditEvent {
                    tenant: "zircon-ui",
                    action_type: "ckpt_audit",
                    target_ref: &path.display().to_string(),
                    verdict: "VIOLATION",
                    dp_epsilon: 0.0,
                    details_json: &serde_json::json!({ "error": error.to_string() }).to_string(),
                },
            );
            let _ = tx.send(UiEvent::Error(format!(
                "checkpoint audit {}: {error}",
                path.display()
            )));
        }
    }
}

fn verify_audit_signature(
    payload: String,
    key: String,
    signature: String,
    tx: mpsc::Sender<UiEvent>,
) {
    let signer = zigma_core::security::crypto::AuditSigner::new(key.as_bytes());
    let (verdict, report) = match signer.verify(payload.as_bytes(), signature.trim()) {
        Ok(()) => ("PASS", "Audit signature: VALID (HMAC-SHA256)".to_string()),
        Err(error) => ("VIOLATION", format!("Audit signature: INVALID ({error})")),
    };
    let target_hash = format!("sha256:{:x}", Sha256::digest(payload.as_bytes()));
    record_security_audit_and_emit(
        &tx,
        SecurityAuditEvent {
            tenant: "zircon-ui",
            action_type: "hmac_verify",
            target_ref: &target_hash,
            verdict,
            dp_epsilon: 0.0,
            details_json: &serde_json::json!({
                "valid": verdict == "PASS",
                "inspected_signature": signature.trim(),
            })
            .to_string(),
        },
    );
    let _ = tx.send(UiEvent::Security(report));
}

fn verify_envelope(
    envelope_json: String,
    key_id: String,
    key_hex: String,
    tx: mpsc::Sender<UiEvent>,
) {
    let result = (|| -> Result<(String, String), String> {
        let envelope: zigma_core::security::crypto::EncryptedEnvelope =
            serde_json::from_str(&envelope_json)
                .map_err(|error| format!("invalid envelope JSON: {error}"))?;
        let key_bytes =
            decode_hex(&key_hex).map_err(|error| format!("invalid KEK hex: {error}"))?;
        let root =
            zigma_core::security::crypto::RootKeyEncryptionKey::from_bytes(&key_id, &key_bytes)
                .map_err(|error| format!("invalid KEK: {error}"))?;
        let encryptor = zigma_core::security::crypto::EnvelopeEncryptor::new(root);
        let plaintext = encryptor
            .decrypt(&envelope)
            .map_err(|error| format!("envelope authentication failed: {error}"))?;
        Ok((
            envelope.tenant_id.clone(),
            format!(
                "Encrypted envelope: VALID (tenant {}, {} plaintext bytes)",
                envelope.tenant_id,
                plaintext.len()
            ),
        ))
    })();
    let (tenant, verdict, report) = match result {
        Ok((tenant, msg)) => (tenant, "PASS", msg),
        Err(error) => (
            "zircon-ui".into(),
            "VIOLATION",
            format!("Encrypted envelope: INVALID ({error})"),
        ),
    };
    record_security_audit_and_emit(
        &tx,
        SecurityAuditEvent {
            tenant: &tenant,
            action_type: "envelope_verify",
            target_ref: &key_id,
            verdict,
            dp_epsilon: 0.0,
            details_json: &serde_json::json!({
                "kek_id": key_id,
                "valid": verdict == "PASS"
            })
            .to_string(),
        },
    );
    let _ = tx.send(UiEvent::Security(report));
}

fn decode_hex(value: &str) -> Result<Vec<u8>, String> {
    let value = value.trim();
    if !value.is_ascii() {
        return Err("invalid non-ASCII hex character".into());
    }
    if !value.len().is_multiple_of(2) {
        return Err("hex key must have an even number of digits".into());
    }
    (0..value.len())
        .step_by(2)
        .map(|offset| {
            u8::from_str_radix(&value[offset..offset + 2], 16)
                .map_err(|_| format!("invalid hex at byte {offset}"))
        })
        .collect()
}

fn extract_json_string(source: &str, key: &str) -> Option<String> {
    let pos = source.find(key)?;
    let mut after = source[pos + key.len()..].trim_start();
    if let Some(rest) = after.strip_prefix(':') {
        after = rest.trim_start();
    }
    let rest = after.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => {
                    out.push('\\');
                    out.push(other);
                }
            },
            other => out.push(other),
        }
    }
    None
}

fn parse_checkpoint_metadata_fast(
    path: &Path,
    db: Option<&ZirconDb>,
    cached_rows: Option<&std::collections::HashMap<String, zigma_core::db::CheckpointRow>>,
) -> Result<CheckpointInfo, Box<dyn std::error::Error + Send + Sync>> {
    let checkpoint_file = if path.is_file() {
        path.to_path_buf()
    } else {
        path.join("checkpoint.json")
    };
    let meta = std::fs::metadata(&checkpoint_file)?;
    let mut bytes = meta.len();

    if bytes <= 512 * 1024 {
        if let Ok(ckpt_meta) = CheckpointManager::load_metadata(&checkpoint_file) {
            let report = CheckpointManager::verify_integrity(&checkpoint_file).ok();
            if let Some(ref rep) = report {
                bytes = rep.bytes;
            } else if let (Some(rel), Some(parent)) =
                (ckpt_meta.tensors_file.as_deref(), checkpoint_file.parent())
            {
                if let Ok(bin_meta) = std::fs::metadata(parent.join(rel)) {
                    bytes = bytes.saturating_add(bin_meta.len());
                }
            }
            let (verified_ok, verification_detail) = match report {
                Some(rep) => (rep.verified_ok, Some(rep.verification_detail)),
                None => (
                    false,
                    Some("Failed to verify binary tensor sidecar integrity".into()),
                ),
            };
            let info = CheckpointInfo {
                path: path.to_path_buf(),
                step: ckpt_meta.step,
                loss: ckpt_meta.loss,
                validation_loss: ckpt_meta.validation_loss,
                timestamp: ckpt_meta.timestamp_utc,
                version: ckpt_meta.version,
                dataset_identity: ckpt_meta.dataset_identity,
                dataset_cursor: ckpt_meta.dataset_cursor,
                parameters: ckpt_meta.config.parameter_count(),
                has_worker: ckpt_meta.has_worker,
                worker_snapshot_hash: ckpt_meta.worker_snapshot_hash,
                execution_plan_hash: ckpt_meta.execution_plan_hash,
                optimizer_tensors: if ckpt_meta.has_worker { 2 } else { 0 },
                bytes,
                verified_ok,
                verification_detail,
            };
            if let Some(db) = db {
                upsert_checkpoint_cache(db, &info);
            }
            return Ok(info);
        }
    }

    let p_str = path.display().to_string();
    if let Some(row) = cached_rows.and_then(|rows| rows.get(&p_str)) {
        let has_worker = row.zgs2_shards != "local";
        let worker_snapshot_hash = if has_worker && row.zgs2_shards != "worker" {
            Some(row.zgs2_shards.clone())
        } else {
            None
        };
        let execution_plan_hash = if row.plan_hash != "none" {
            Some(row.plan_hash.clone())
        } else {
            None
        };
        let dataset_identity = if row.dataset_sha256 != "none" {
            Some(row.dataset_sha256.clone())
        } else {
            None
        };
        return Ok(CheckpointInfo {
            path: path.to_path_buf(),
            step: row.step as usize,
            loss: row.train_loss as f32,
            validation_loss: row.val_loss.map(|v| v as f32),
            timestamp: String::new(),
            version: 2,
            dataset_identity,
            dataset_cursor: 0,
            parameters: 0,
            has_worker,
            worker_snapshot_hash,
            execution_plan_hash,
            optimizer_tensors: if has_worker { 2 } else { 0 },
            bytes,
            verified_ok: false,
            verification_detail: Some(
                "Large legacy JSON checkpoint was not re-hashed during scan; run Audit to verify"
                    .into(),
            ),
        });
    }

    let mut file = std::fs::File::open(&checkpoint_file)?;
    use std::io::{Read, Seek, SeekFrom};

    let head_len = 65536.min(bytes as usize);
    let mut head_buf = vec![0u8; head_len];
    file.read_exact(&mut head_buf)?;
    let head = String::from_utf8_lossy(&head_buf);

    let tail_len = 65536.min(bytes as usize);
    let mut tail_buf = vec![0u8; tail_len];
    if bytes > tail_len as u64 {
        file.seek(SeekFrom::End(-(tail_len as i64)))?;
        file.read_exact(&mut tail_buf)?;
    } else {
        tail_buf = head_buf.clone();
    }
    let tail = String::from_utf8_lossy(&tail_buf);

    let mut step = 0usize;
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        if let Some(num_str) = name.strip_prefix("step_") {
            if let Ok(parsed) = num_str.parse::<usize>() {
                step = parsed;
            }
        }
    }
    if step == 0 {
        if let Some(pos) = head.find("\"step\":") {
            let after = &head[pos + 7..];
            let num: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
            step = num.parse().unwrap_or(0);
        }
    }

    let mut version = 2u32;
    if let Some(pos) = head.find("\"version\":") {
        let after = &head[pos + 10..];
        let num: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
        version = num.parse().unwrap_or(2);
    }

    let dataset_identity = extract_json_string(&head, "\"dataset_identity\":");
    let worker_snapshot_hash = extract_json_string(&head, "\"worker_snapshot_hash\":");
    let execution_plan_hash = extract_json_string(&head, "\"execution_plan_hash\":");
    let has_worker = head.contains("\"worker\":") || worker_snapshot_hash.is_some();

    let timestamp = extract_json_string(&tail, "\"timestamp_utc\":")
        .or_else(|| extract_json_string(&head, "\"timestamp_utc\":"))
        .unwrap_or_default();

    let mut parameters = 0usize;
    if let Some(pos) = head.find("\"config\":") {
        let after = &head[pos + 9..];
        if let Some(end) = after.find('}') {
            let config_json = &after[..=end];
            if let Ok(cfg) = serde_json::from_str::<TransformerConfig>(config_json) {
                parameters = cfg.parameter_count();
            }
        }
    }

    let mut loss = 0.0f32;
    let mut validation_loss: Option<f32> = None;

    file.seek(SeekFrom::Start(0))?;
    let mut chunk = vec![0u8; 8 * 1024 * 1024]; // 8 MB SIMD scan buffer
    let mut overlap = 0usize;
    while let Ok(n) = file.read(&mut chunk[overlap..]) {
        let total = overlap + n;
        if total == 0 {
            break;
        }
        let slice = &chunk[..total];
        if let Some(pos) = memchr::memmem::find(slice, b"\"loss\":") {
            let sub = String::from_utf8_lossy(&slice[pos..pos + 200.min(slice.len() - pos)]);
            if let Some(l_pos) = sub.find("\"loss\":") {
                let after = sub[l_pos + 7..].trim_start();
                let num_str: String = after
                    .chars()
                    .take_while(|c| {
                        c.is_ascii_digit() || *c == '.' || *c == '-' || *c == 'e' || *c == 'E'
                    })
                    .collect();
                if let Ok(parsed) = num_str.parse::<f32>() {
                    loss = parsed;
                }
            }
            if let Some(v_pos) = sub.find("\"validation_loss\":") {
                let after = sub[v_pos + 18..].trim_start();
                if !after.starts_with("null") {
                    let num_str: String = after
                        .chars()
                        .take_while(|c| {
                            c.is_ascii_digit() || *c == '.' || *c == '-' || *c == 'e' || *c == 'E'
                        })
                        .collect();
                    if let Ok(parsed) = num_str.parse::<f32>() {
                        validation_loss = Some(parsed);
                    }
                }
            }
            break;
        }
        if n == 0 {
            break;
        }
        overlap = 32.min(total);
        chunk.copy_within(total - overlap..total, 0);
    }

    let info = CheckpointInfo {
        path: path.to_path_buf(),
        step,
        loss,
        validation_loss,
        timestamp,
        version,
        dataset_identity,
        dataset_cursor: 0,
        parameters,
        has_worker,
        worker_snapshot_hash,
        execution_plan_hash,
        optimizer_tensors: if has_worker { 2 } else { 0 },
        bytes,
        verified_ok: false,
        verification_detail: Some(
            "Legacy JSON metadata scan did not verify full tensor payload; run Audit to verify"
                .into(),
        ),
    };

    if let Some(db) = db {
        upsert_checkpoint_cache(db, &info);
    }

    Ok(info)
}

fn upsert_checkpoint_cache(db: &ZirconDb, info: &CheckpointInfo) {
    let _ = db.upsert_checkpoint(&CheckpointRow {
        checkpoint_path: info.path.display().to_string(),
        run_id: None,
        step: info.step as u64,
        train_loss: f64::from(info.loss),
        val_loss: info.validation_loss.map(f64::from),
        dataset_sha256: info
            .dataset_identity
            .clone()
            .unwrap_or_else(|| "none".into()),
        plan_hash: info
            .execution_plan_hash
            .clone()
            .unwrap_or_else(|| "none".into()),
        zgs2_shards: if info.has_worker {
            info.worker_snapshot_hash
                .clone()
                .unwrap_or_else(|| "worker".into())
        } else {
            "local".into()
        },
        verified_ok: info.verified_ok,
        created_at_ms: 0,
    });
}

fn scan_checkpoints(
    dir: &Path,
) -> Result<Vec<CheckpointInfo>, Box<dyn std::error::Error + Send + Sync>> {
    let mut output = Vec::new();
    let mut paths = Vec::new();

    let target_dir = if !dir.exists() {
        if let Some(parent) = dir.parent() {
            if parent.is_dir() {
                parent.to_path_buf()
            } else {
                dir.to_path_buf()
            }
        } else {
            dir.to_path_buf()
        }
    } else {
        dir.to_path_buf()
    };

    if target_dir.is_file()
        && target_dir.file_name() == Some(std::ffi::OsStr::new("checkpoint.json"))
    {
        if let Some(parent) = target_dir.parent() {
            paths.push(parent.to_path_buf());
            if let Some(grandparent) = parent.parent() {
                collect_checkpoint_dirs(grandparent, 0, &mut paths);
            }
        }
    } else if target_dir.join("checkpoint.json").is_file() {
        paths.push(target_dir.clone());
        if let Some(parent) = target_dir.parent() {
            collect_checkpoint_dirs(parent, 0, &mut paths);
        }
    } else if let Ok(manager) = CheckpointManager::new(&target_dir) {
        if let Ok(listed) = manager.list() {
            paths = listed;
        }
    }

    if paths.is_empty() && target_dir.is_dir() {
        collect_checkpoint_dirs(&target_dir, 0, &mut paths);
    }

    let mut seen = std::collections::HashSet::new();
    paths.retain(|p| {
        let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        seen.insert(canon)
    });

    let db = ZirconDb::open_default().ok();
    let cached_rows = db
        .as_ref()
        .and_then(|conn| conn.list_cached_checkpoints(500).ok())
        .map(|rows| {
            rows.into_iter()
                .map(|row| (row.checkpoint_path.clone(), row))
                .collect::<std::collections::HashMap<_, _>>()
        });
    for path in paths {
        if let Ok(info) = parse_checkpoint_metadata_fast(&path, db.as_ref(), cached_rows.as_ref()) {
            output.push(info);
        }
    }
    output.sort_by_key(|item| item.step);
    Ok(output)
}

fn collect_checkpoint_dirs(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 4 {
        return;
    }
    if dir.join("checkpoint.json").is_file() {
        out.push(dir.to_path_buf());
        return;
    }
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_checkpoint_dirs(&p, depth + 1, out);
            }
        }
    }
}

fn delete_checkpoint(dir: &PathBuf, checkpoint: &PathBuf) -> Result<(), String> {
    let root = std::fs::canonicalize(dir).map_err(|e| e.to_string())?;
    let target = std::fs::canonicalize(checkpoint).map_err(|e| e.to_string())?;
    if target.parent() != Some(root.as_path()) {
        return Err("refusing to delete a path outside the checkpoint directory".into());
    }
    let manager = CheckpointManager::new(&root).map_err(|e| e.to_string())?;
    let checkpoints = manager.list().map_err(|e| e.to_string())?;
    let latest = checkpoints
        .last()
        .ok_or_else(|| "checkpoint directory is empty".to_string())?;
    if std::fs::canonicalize(latest).ok().as_ref() == Some(&target) {
        return Err("refusing to delete the latest published checkpoint".into());
    }
    if !target.is_dir() || !target.join("checkpoint.json").is_file() {
        return Err("target is not a checkpoint directory".into());
    }
    std::fs::remove_dir_all(target).map_err(|e| e.to_string())
}

fn fingerprint(path: &Path) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

fn workspace_root() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for rel in ["../../..", "../../../.."] {
                let ws = dir.join(rel);
                if ws.join("Cargo.toml").is_file() {
                    if let Ok(canon) = std::fs::canonicalize(&ws) {
                        return canon;
                    }
                }
            }
        }
    }
    if let Some(ws) = std::env::var_os("ZIGMA_WORKSPACE_DIR") {
        let p = PathBuf::from(ws);
        if p.join("Cargo.toml").is_file() {
            return p;
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let p = PathBuf::from(home).join("Zigma");
        if p.join("Cargo.toml").is_file() {
            return p;
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn resolve_workspace_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        workspace_root().join(path)
    }
}

fn cli_path() -> PathBuf {
    if let Some(explicit) = std::env::var_os("ZIGMA_CLI_BIN") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return p;
        }
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("zigma-cli");
            if candidate.is_file() {
                candidates.push(candidate);
            }
            for rel in [
                "../../../target/release/zigma-cli",
                "../../../target/debug/zigma-cli",
                "../../../../target/release/zigma-cli",
                "../../../../target/debug/zigma-cli",
            ] {
                let bundle_rel = dir.join(rel);
                if bundle_rel.is_file() {
                    candidates.push(bundle_rel);
                }
            }
        }
    }
    for base in [
        std::env::var_os("ZIGMA_WORKSPACE_DIR").map(PathBuf::from),
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Zigma")),
    ]
    .into_iter()
    .flatten()
    {
        let rel = base.join("target/release/zigma-cli");
        if rel.is_file() {
            candidates.push(rel);
        }
        let deb = base.join("target/debug/zigma-cli");
        if deb.is_file() {
            candidates.push(deb);
        }
    }
    let release = PathBuf::from("target/release/zigma-cli");
    if release.is_file() {
        candidates.push(release);
    }
    let debug = PathBuf::from("target/debug/zigma-cli");
    if debug.is_file() {
        candidates.push(debug);
    }
    // Prefer the most recently built binary so workspace rebuilds are used even when launched from Zigma.app
    if let Some(newest) = candidates.into_iter().max_by_key(|p| {
        std::fs::metadata(p)
            .and_then(|m| m.modified())
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH)
    }) {
        return newest;
    }
    if let Some(home) = std::env::var_os("HOME") {
        let cargo_bin = PathBuf::from(home).join(".cargo/bin/zigma-cli");
        if cargo_bin.is_file() {
            return cargo_bin;
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join("zigma-cli");
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    let release = PathBuf::from("target/release/zigma-cli");
    if release.is_file() {
        return release;
    }
    PathBuf::from("target/debug/zigma-cli")
}

fn run_cli(
    launch: TrainingLaunch,
    tx: mpsc::Sender<UiEvent>,
    child_slot: Arc<Mutex<Option<Child>>>,
) {
    let ws = workspace_root();
    let cli = cli_path();
    let mut command = Command::new(&cli);
    command.current_dir(&ws);
    command
        .arg("--train")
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
    if launch.loss_spike_multiplier > 0.0 {
        command
            .arg("--loss-spike-multiplier")
            .arg(launch.loss_spike_multiplier.to_string());
    }
    if !launch.auto_snapshot_on_failure {
        command.arg("--no-auto-snapshot-on-failure");
    }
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
            .arg(launch.vocab_size.to_string());
    }
    if let Some(tokenizer_path) = launch.tokenizer_path {
        command.arg("--tokenizer-path").arg(tokenizer_path);
    }
    if let Some(data) = launch.data {
        command.arg("--data").arg(data);
    }
    if let Some(expected_sha) = launch.expected_data_sha256 {
        command.arg("--expected-data-sha256").arg(expected_sha);
    }
    if let Some(plan) = launch.execution_plan {
        command.arg("--from-plan").arg(plan);
    }
    if let Some(val_data) = launch.val_data {
        command.arg("--val-data").arg(val_data);
    }
    if let Some(worker) = launch.worker {
        let boundary_dtype = if launch.boundary_dtype.trim() == "f32" {
            "f32"
        } else {
            "bf16"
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

struct SeededRng {
    state: u64,
}

impl SeededRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_f32(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

struct SampledStep {
    token_id: u32,
    telemetry: TokenSampleTelemetry,
}

struct SequenceRunOutcome {
    text: String,
    token_ids: Vec<u32>,
    prefill_logits: Vec<f32>,
    ttft_ms: f64,
    prefill_tok_per_sec: f64,
    tpot_ms: f64,
    tok_per_sec: f64,
    stop_reason: Option<String>,
    samples: Vec<TokenSampleTelemetry>,
}

struct CachedInferenceState {
    checkpoint_path: PathBuf,
    file_len: u64,
    modified_ns: u128,
    gemm_tile: u32,
    checkpoint_tokenizer_id: Option<String>,
    checkpoint_tokenizer_sha256: Option<String>,
    model: Arc<TransformerLm>,
    gpu: Option<Arc<WgpuEngine>>,
    session: Option<GpuModelSession>,
}

static INFERENCE_SESSION_CACHE: std::sync::OnceLock<Mutex<Option<CachedInferenceState>>> =
    std::sync::OnceLock::new();

fn file_stamp(path: &Path) -> (u64, u128) {
    let target = if path.is_file() {
        path.to_path_buf()
    } else {
        path.join("checkpoint.json")
    };
    let Ok(meta) = std::fs::metadata(target) else {
        return (0, 0);
    };
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    (meta.len(), mtime)
}

fn sample_with_telemetry(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut SeededRng,
    decode_token: &dyn Fn(u32) -> String,
) -> SampledStep {
    if logits.is_empty() {
        return SampledStep {
            token_id: 0,
            telemetry: TokenSampleTelemetry {
                token_id: 0,
                text: String::new(),
                probability: 1.0,
                entropy: 0.0,
                top_candidates: Vec::new(),
            },
        };
    }

    let max_raw = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut full_probs = Vec::with_capacity(logits.len());
    let mut exp_sum = 0.0f32;
    for &logit in logits {
        let val = if logit.is_finite() {
            (logit - max_raw).exp()
        } else {
            0.0
        };
        exp_sum += val;
        full_probs.push(val);
    }
    let inv_exp = if exp_sum > 0.0 { 1.0 / exp_sum } else { 0.0 };
    let mut entropy = 0.0f32;
    for prob in &mut full_probs {
        *prob *= inv_exp;
        if *prob > 1e-12 {
            entropy -= *prob * prob.ln();
        }
    }

    let mut ranked: Vec<(usize, f32)> = full_probs.iter().copied().enumerate().collect();
    let keep_top = ranked.len().min(5);
    if keep_top > 0 {
        if ranked.len() > keep_top {
            ranked.select_nth_unstable_by(keep_top - 1, |a, b| b.1.total_cmp(&a.1));
            ranked.truncate(keep_top);
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    }
    let top_candidates = ranked
        .iter()
        .map(|&(id, prob)| (decode_token(id as u32), prob))
        .collect();

    let chosen_id = if temperature <= 0.001 {
        ranked.first().map(|&(id, _)| id as u32).unwrap_or(0)
    } else {
        let mut candidates: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i, l / temperature))
            .collect();
        if top_k > 0 && top_k < candidates.len() {
            candidates.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
            candidates.truncate(top_k);
        }
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        let max_scaled = candidates.first().map(|c| c.1).unwrap_or(0.0);
        let mut sum_scaled = 0.0f32;
        for (_, logit) in &mut candidates {
            *logit = (*logit - max_scaled).exp();
            sum_scaled += *logit;
        }
        let inv_scaled = if sum_scaled > 0.0 {
            1.0 / sum_scaled
        } else {
            0.0
        };
        for (_, prob) in &mut candidates {
            *prob *= inv_scaled;
        }
        if top_p > 0.0 && top_p < 1.0 {
            let mut cumulative = 0.0f32;
            let mut cutoff = candidates.len();
            for (idx, &(_, prob)) in candidates.iter().enumerate() {
                cumulative += prob;
                if cumulative >= top_p {
                    cutoff = idx + 1;
                    break;
                }
            }
            candidates.truncate(cutoff);
            let sub_sum: f32 = candidates.iter().map(|(_, p)| *p).sum();
            if sub_sum > 0.0 {
                let inv_sub = 1.0 / sub_sum;
                for (_, prob) in &mut candidates {
                    *prob *= inv_sub;
                }
            }
        }
        let mut r = rng.next_f32();
        let mut selected = candidates.first().map(|c| c.0 as u32).unwrap_or(0);
        for &(tok, prob) in &candidates {
            if r <= prob {
                selected = tok as u32;
                break;
            }
            r -= prob;
        }
        selected
    };

    let chosen_prob = full_probs.get(chosen_id as usize).copied().unwrap_or(0.0);
    let token_text = decode_token(chosen_id);
    SampledStep {
        token_id: chosen_id,
        telemetry: TokenSampleTelemetry {
            token_id: chosen_id,
            text: token_text,
            probability: chosen_prob,
            entropy,
            top_candidates,
        },
    }
}

struct SamplingParams<'a> {
    prompt: &'a str,
    tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
}

#[allow(clippy::too_many_arguments)]
fn execute_model_generation<F: FnMut(&str)>(
    model: &TransformerLm,
    params: &SamplingParams<'_>,
    mut session: Option<&mut GpuModelSession>,
    fallback_gpu: Option<&WgpuEngine>,
    compare_cpu: bool,
    tokenizer: &dyn Tokenizer,
    stop_sequence: Option<&str>,
    mut on_chunk: F,
) -> Result<SequenceRunOutcome, String> {
    let encode_prompt = |text: &str| -> Result<Vec<u32>, String> {
        let mut ids = tokenizer.encode_checked(text)?;
        if ids.is_empty() {
            ids.push(0);
        }
        Ok(ids)
    };
    let decode_one = |id: u32| -> String { tokenizer.decode(&[id]) };

    let prompt_tokens = encode_prompt(params.prompt)?;
    let mut cache = if session.is_none() || compare_cpu {
        Some(ModelKvCache::new(
            model.config.num_layers,
            model.config.max_seq_len,
            model.config.d_model,
        ))
    } else {
        None
    };
    let mut rng = SeededRng::new(params.seed);

    let prefill_start = Instant::now();
    let last_logits = if let Some(ref mut gpu_sess) = session {
        let gpu_logits =
            pollster::block_on(gpu_sess.prefill(&prompt_tokens)).map_err(|err| err.to_string())?;
        if compare_cpu {
            if let Some(ref mut cpu_cache) = cache {
                let mut cpu_logits = Vec::new();
                for (pos, &tok) in prompt_tokens.iter().enumerate() {
                    cpu_logits = model.forward_one_token(tok, pos, cpu_cache);
                }
                let max_diff = gpu_logits
                    .iter()
                    .zip(&cpu_logits)
                    .map(|(g, c)| (g - c).abs())
                    .fold(0.0f32, f32::max);
                if !max_diff.is_finite() || max_diff > 1e-2 {
                    return Err(format!(
                        "GPU WGSL prefill diverged from CPU reference (max_abs_diff = {max_diff:.4e})"
                    ));
                }
            }
        }
        gpu_logits
    } else {
        let mut logits = vec![0.0; model.config.vocab_size];
        let c = cache
            .as_mut()
            .ok_or_else(|| "missing KV cache for non-session execution".to_string())?;
        for (pos, &tok) in prompt_tokens.iter().enumerate() {
            logits = if let Some(engine) = fallback_gpu {
                pollster::block_on(model.forward_one_token_gpu(tok, pos, c, engine))
                    .map_err(|err| err.to_string())?
            } else {
                model.forward_one_token(tok, pos, c)
            };
        }
        logits
    };
    let prefill_logits = last_logits.clone();
    let first_sample = sample_with_telemetry(
        &last_logits,
        params.temperature,
        params.top_k,
        params.top_p,
        &mut rng,
        &decode_one,
    );
    let ttft_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
    let prefill_tok_per_sec = prompt_tokens.len() as f64 / (ttft_ms / 1000.0).max(1e-6);

    let mut generated_ids = Vec::with_capacity(params.tokens);
    let mut samples = Vec::with_capacity(params.tokens);
    let mut generated_text = String::new();
    let stop_seq = stop_sequence.filter(|s| !s.is_empty());
    let mut stop_reason = None;
    let mut hit_stop = false;
    if params.tokens > 0 {
        on_chunk(&first_sample.telemetry.text);
        if let Some(stop) = stop_seq {
            generated_text.push_str(&first_sample.telemetry.text);
            if generated_text.contains(stop) {
                hit_stop = true;
                stop_reason = Some(format!("stopped on {stop:?} after 1 token"));
            }
        }
        generated_ids.push(first_sample.token_id);
        samples.push(first_sample.telemetry);
    }

    let decode_start = Instant::now();
    if !hit_stop {
        for step in 1..params.tokens {
            let prev_tok = *generated_ids.last().unwrap_or(&0);
            let pos = prompt_tokens.len() + step - 1;
            let step_logits = if let Some(ref mut gpu_sess) = session {
                let gpu_logits = pollster::block_on(gpu_sess.decode_token(prev_tok))
                    .map_err(|err| err.to_string())?;
                if compare_cpu {
                    if let Some(ref mut cpu_cache) = cache {
                        let cpu_logits = model.forward_one_token(prev_tok, pos, cpu_cache);
                        let max_diff = gpu_logits
                            .iter()
                            .zip(&cpu_logits)
                            .map(|(g, c)| (g - c).abs())
                            .fold(0.0f32, f32::max);
                        if !max_diff.is_finite() || max_diff > 1e-2 {
                            return Err(format!(
                                "GPU decode step {step} diverged from CPU reference (max_abs_diff = {max_diff:.4e})"
                            ));
                        }
                    }
                }
                gpu_logits
            } else {
                let c = cache
                    .as_mut()
                    .ok_or_else(|| "missing KV cache for non-session execution".to_string())?;
                if let Some(engine) = fallback_gpu {
                    pollster::block_on(model.forward_one_token_gpu(prev_tok, pos, c, engine))
                        .map_err(|err| err.to_string())?
                } else {
                    model.forward_one_token(prev_tok, pos, c)
                }
            };
            let sampled = sample_with_telemetry(
                &step_logits,
                params.temperature,
                params.top_k,
                params.top_p,
                &mut rng,
                &decode_one,
            );
            on_chunk(&sampled.telemetry.text);
            generated_ids.push(sampled.token_id);
            let emitted_text = sampled.telemetry.text.clone();
            samples.push(sampled.telemetry);
            if let Some(stop) = stop_seq {
                generated_text.push_str(&emitted_text);
                if generated_text.contains(stop) {
                    stop_reason = Some(format!(
                        "stopped on {stop:?} after {} tokens",
                        generated_ids.len()
                    ));
                    break;
                }
            }
        }
    }
    let decode_elapsed_secs = decode_start.elapsed().as_secs_f64();
    let decode_elapsed_ms = decode_elapsed_secs * 1000.0;
    let total_elapsed_secs = prefill_start.elapsed().as_secs_f64().max(1e-6);
    let decode_steps = generated_ids.len().saturating_sub(1);
    let tpot_ms = if decode_steps > 0 {
        decode_elapsed_ms / decode_steps as f64
    } else {
        0.0
    };
    let tok_per_sec = if decode_steps > 0 && decode_elapsed_secs > 1e-6 {
        decode_steps as f64 / decode_elapsed_secs
    } else {
        generated_ids.len() as f64 / total_elapsed_secs
    };
    let mut full = prompt_tokens;
    full.extend_from_slice(&generated_ids);
    let text = tokenizer.decode(&full);

    Ok(SequenceRunOutcome {
        text,
        token_ids: generated_ids,
        prefill_logits,
        ttft_ms,
        prefill_tok_per_sec,
        tpot_ms,
        tok_per_sec,
        stop_reason,
        samples,
    })
}

fn run_generation(launch: GenerationLaunch, tx: mpsc::Sender<UiEvent>) {
    let is_safetensors = launch
        .checkpoint
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"));
    if is_safetensors {
        let result = (|| -> Result<(), String> {
            let _ = tx.send(UiEvent::Generation(format!(
                "=== Generation (Candle Safetensors LLM Engine: {}, seed {}) ===\nUser: {}\n\nCora: ",
                launch.checkpoint.display(),
                launch.seed,
                launch.prompt
            )));
            let llm_params = zigma_core::inference::model_loader::SafetensorsLlmParams {
                model_path: launch.checkpoint.clone(),
                tokenizer_path: launch.tokenizer_path.clone(),
                prompt: launch.prompt.clone(),
                system_prompt: None,
                max_new_tokens: launch.tokens,
                temperature: launch.temperature,
                top_k: launch.top_k,
                top_p: launch.top_p,
                seed: launch.seed,
                stop_sequence: launch.stop_sequence.clone(),
            };
            let outcome = zigma_core::inference::model_loader::run_safetensors_llm_generation(
                &llm_params,
                |chunk| {
                    let _ = tx.send(UiEvent::Generation(chunk.to_string()));
                },
            )?;
            let stop_note = outcome
                .stop_reason
                .as_deref()
                .map(|r| format!(" | {r}"))
                .unwrap_or_default();
            let _ = tx.send(UiEvent::Generation(format!(
                "\n\n[{} on {} | TTFT {:.1} ms ({:.0} tok/s prefill) | TPOT {:.2} ms/tok | {:.1} tok/s{stop_note}]\n",
                outcome.model_label,
                outcome.device_label,
                outcome.ttft_ms,
                outcome.prefill_tok_per_sec,
                outcome.tpot_ms,
                outcome.tok_per_sec
            )));
            let ui_samples: Vec<TokenSampleTelemetry> = outcome
                .samples
                .into_iter()
                .map(|s| TokenSampleTelemetry {
                    token_id: s.token_id,
                    text: s.text,
                    probability: s.probability,
                    entropy: s.entropy,
                    top_candidates: s.top_candidates,
                })
                .collect();
            let _ = tx.send(UiEvent::TokenSamples(ui_samples));
            if let Ok(db) = ZirconDb::open_default() {
                let prompt_hash = format!("sha256:{:x}", Sha256::digest(launch.prompt.as_bytes()));
                let _ = db.record_inference_benchmark(
                    &launch.checkpoint.display().to_string(),
                    0,
                    &outcome.device_label,
                    &prompt_hash,
                    outcome.ttft_ms,
                    outcome.tok_per_sec,
                    0.0,
                );
            }
            Ok(())
        })();
        if let Err(error) = result {
            let _ = tx.send(UiEvent::Error(format!("generation: {error}")));
        }
        let _ = tx.send(UiEvent::GenerationFinished);
        return;
    }

    let result = (|| -> Result<(), String> {
        let (file_len, modified_ns) = file_stamp(&launch.checkpoint);
        let cache_mutex = INFERENCE_SESSION_CACHE.get_or_init(|| Mutex::new(None));
        let mut cached = cache_mutex
            .lock()
            .ok()
            .and_then(|mut guard| guard.take())
            .filter(|c| {
                c.checkpoint_path == launch.checkpoint
                    && c.file_len == file_len
                    && c.modified_ns == modified_ns
            });

        let mut state = match cached.take() {
            Some(existing) => existing,
            None => {
                let ckpt =
                    CheckpointManager::load(&launch.checkpoint).map_err(|e| e.to_string())?;
                let mut model = TransformerLm::new(ckpt.config);
                model.load_weights(&ckpt.weights);
                let ckpt_trainer = ckpt.resume.trainer.as_ref();
                CachedInferenceState {
                    checkpoint_path: launch.checkpoint.clone(),
                    file_len,
                    modified_ns,
                    gemm_tile: launch.kernel_tile,
                    checkpoint_tokenizer_id: ckpt_trainer.and_then(|t| t.tokenizer_id.clone()),
                    checkpoint_tokenizer_sha256: ckpt_trainer
                        .and_then(|t| t.tokenizer_sha256.clone()),
                    model: Arc::new(model),
                    gpu: None,
                    session: None,
                }
            }
        };

        let mut fallback_gpu = None;
        if launch.custom {
            if let Some(gpu_arc) = state.gpu.as_mut() {
                if let Some(engine) = Arc::get_mut(gpu_arc) {
                    engine.gemm_tile = launch.kernel_tile;
                    engine.compare_kernels = launch.compare_kernels;
                }
            } else {
                let mut engine =
                    pollster::block_on(WgpuEngine::new()).map_err(|err| err.to_string())?;
                engine.gemm_tile = launch.kernel_tile;
                engine.compare_kernels = launch.compare_kernels;
                state.gpu = Some(Arc::new(engine));
            }
            if let Some(ref gpu) = state.gpu {
                let head_dim = state.model.config.d_model / state.model.config.num_heads.max(1);
                if head_dim <= 256 && head_dim.is_multiple_of(2) {
                    if state.session.is_none() || state.gemm_tile != launch.kernel_tile {
                        state.session = Some(
                            GpuModelSession::from_engine(gpu, &state.model, launch.kernel_tile)
                                .map_err(|e| e.to_string())?,
                        );
                        state.gemm_tile = launch.kernel_tile;
                    }
                } else {
                    fallback_gpu = Some(Arc::clone(gpu));
                }
            }
        }

        let actual_tile = state
            .session
            .as_ref()
            .map(|s| s.gemm_tile())
            .unwrap_or(launch.kernel_tile);
        let backend_banner = if let Some(gpu) = state.gpu.as_ref().filter(|_| launch.custom) {
            format!(
                "{} ({})",
                gpu.adapter_info.name,
                if launch.compare_kernels {
                    "unified custom WGSL + CPU parity check"
                } else {
                    "unified custom WGSL (single-submit GPU session)"
                }
            )
        } else {
            "CPU SIMD KV-cache".into()
        };

        let tokenizer = resolve_inference_tokenizer(&InferenceTokenizerSpec {
            explicit_path: launch.tokenizer_path.as_deref(),
            explicit_strategy: None,
            checkpoint_path: Some(&launch.checkpoint),
            model_vocab_size: state.model.config.vocab_size,
            checkpoint_tokenizer_id: state.checkpoint_tokenizer_id.as_deref(),
            checkpoint_tokenizer_sha256: state.checkpoint_tokenizer_sha256.as_deref(),
        })?;

        let attn_info = state
            .session
            .as_ref()
            .filter(|_| launch.custom)
            .map(|s| format!(", Attn WG {}", s.attn_workgroup_size()))
            .unwrap_or_default();
        let _ = tx.send(UiEvent::Generation(format!(
            "=== Generation ({backend_banner}, GEMM tile {actual_tile}x{actual_tile}{attn_info}, seed {}) ===\n{}",
            launch.seed,
            launch.prompt
        )));

        let params = SamplingParams {
            prompt: &launch.prompt,
            tokens: launch.tokens,
            temperature: launch.temperature,
            top_k: launch.top_k,
            top_p: launch.top_p,
            seed: launch.seed,
        };
        let active_session = if launch.custom {
            state.session.as_mut()
        } else {
            None
        };
        let outcome = execute_model_generation(
            &state.model,
            &params,
            active_session,
            fallback_gpu.as_deref(),
            launch.compare_kernels,
            tokenizer.as_ref(),
            launch.stop_sequence.as_deref(),
            |chunk| {
                let _ = tx.send(UiEvent::Generation(chunk.to_string()));
            },
        )?;

        let stop_note = outcome
            .stop_reason
            .as_deref()
            .map(|r| format!(" | {r}"))
            .unwrap_or_default();
        let _ = tx.send(UiEvent::Generation(format!(
            "\n\n[TTFT {:.1} ms ({:.0} tok/s prefill) | TPOT {:.2} ms/tok | {:.1} tok/s{stop_note}]\n",
            outcome.ttft_ms,
            outcome.prefill_tok_per_sec,
            outcome.tpot_ms,
            outcome.tok_per_sec
        )));
        if let Ok(db) = ZirconDb::open_default() {
            let prompt_hash = format!("sha256:{:x}", Sha256::digest(launch.prompt.as_bytes()));
            let backend_label = if let Some(g) = state.gpu.as_ref().filter(|_| launch.custom) {
                format!(
                    "{} (Unified WGSL {}x{})",
                    g.adapter_info.name, actual_tile, actual_tile
                )
            } else {
                "CPU SIMD KV-cache".into()
            };
            let _ = db.record_inference_benchmark(
                &launch.checkpoint.display().to_string(),
                if launch.custom { actual_tile } else { 0 },
                &backend_label,
                &prompt_hash,
                outcome.ttft_ms,
                outcome.tok_per_sec,
                0.0,
            );
        }
        let _ = tx.send(UiEvent::TokenSamples(outcome.samples));
        if let Ok(mut guard) = cache_mutex.lock() {
            *guard = Some(state);
        }
        Ok(())
    })();

    if let Err(error) = result {
        let _ = tx.send(UiEvent::Error(format!("generation: {error}")));
    }
    let _ = tx.send(UiEvent::GenerationFinished);
}

fn run_arena_comparison(launch: ArenaLaunch, tx: mpsc::Sender<UiEvent>) {
    let result = (|| -> Result<ArenaComparisonReport, String> {
        let ckpt_a = CheckpointManager::load(&launch.checkpoint_a).map_err(|e| e.to_string())?;
        let mut model_a = TransformerLm::new(ckpt_a.config);
        model_a.load_weights(&ckpt_a.weights);

        let params = SamplingParams {
            prompt: &launch.prompt,
            tokens: launch.tokens,
            temperature: launch.temperature,
            top_k: launch.top_k,
            top_p: launch.top_p,
            seed: launch.seed,
        };

        let ckpt_a_trainer = ckpt_a.resume.trainer.as_ref();
        let tok_a = resolve_inference_tokenizer(&InferenceTokenizerSpec {
            explicit_path: launch.tokenizer_path.as_deref(),
            explicit_strategy: None,
            checkpoint_path: Some(&launch.checkpoint_a),
            model_vocab_size: model_a.config.vocab_size,
            checkpoint_tokenizer_id: ckpt_a_trainer.and_then(|t| t.tokenizer_id.as_deref()),
            checkpoint_tokenizer_sha256: ckpt_a_trainer.and_then(|t| t.tokenizer_sha256.as_deref()),
        })?;

        let (label_a, label_b, outcome_a, outcome_b) = if launch.mode == "checkpoint_a_vs_b" {
            let path_b = launch
                .checkpoint_b
                .as_ref()
                .ok_or_else(|| "Select Checkpoint B for A/B comparison".to_string())?;
            let ckpt_b = CheckpointManager::load(path_b).map_err(|e| e.to_string())?;
            let mut model_b = TransformerLm::new(ckpt_b.config);
            model_b.load_weights(&ckpt_b.weights);
            let ckpt_b_trainer = ckpt_b.resume.trainer.as_ref();
            let tok_b = resolve_inference_tokenizer(&InferenceTokenizerSpec {
                explicit_path: launch.tokenizer_path.as_deref(),
                explicit_strategy: None,
                checkpoint_path: Some(path_b),
                model_vocab_size: model_b.config.vocab_size,
                checkpoint_tokenizer_id: ckpt_b_trainer.and_then(|t| t.tokenizer_id.as_deref()),
                checkpoint_tokenizer_sha256: ckpt_b_trainer
                    .and_then(|t| t.tokenizer_sha256.as_deref()),
            })?;
            let gpu_opt = pollster::block_on(WgpuEngine::new()).ok();
            let mut sess_a = gpu_opt
                .as_ref()
                .and_then(|g| GpuModelSession::from_engine(g, &model_a, 16).ok());
            let mut sess_b = gpu_opt
                .as_ref()
                .and_then(|g| GpuModelSession::from_engine(g, &model_b, 16).ok());
            let fallback_a = if sess_a.is_none() {
                gpu_opt.as_ref()
            } else {
                None
            };
            let out_a = execute_model_generation(
                &model_a,
                &params,
                sess_a.as_mut(),
                fallback_a,
                false,
                tok_a.as_ref(),
                None,
                |_| {},
            )?;
            let fallback_b = if sess_b.is_none() {
                gpu_opt.as_ref()
            } else {
                None
            };
            let out_b = execute_model_generation(
                &model_b,
                &params,
                sess_b.as_mut(),
                fallback_b,
                false,
                tok_b.as_ref(),
                None,
                |_| {},
            )?;
            (
                format!("Ckpt A (step {})", ckpt_a.step),
                format!("Ckpt B (step {})", ckpt_b.step),
                out_a,
                out_b,
            )
        } else {
            let gpu = pollster::block_on(WgpuEngine::new()).ok();
            let mut sess_16 = gpu
                .as_ref()
                .and_then(|g| GpuModelSession::from_engine(g, &model_a, 16).ok());
            let mut sess_32 = gpu
                .as_ref()
                .and_then(|g| GpuModelSession::from_engine(g, &model_a, 32).ok());
            let label_a = if let Some(ref s) = sess_16 {
                format!(
                    "WGSL Session (GEMM {}x{}, Attn WG {})",
                    s.gemm_tile(),
                    s.gemm_tile(),
                    s.attn_workgroup_size()
                )
            } else if gpu.is_some() {
                "WGSL Fallback (GEMM 16x16)".into()
            } else {
                "CPU SIMD KV-cache".into()
            };
            let label_b = if let Some(ref s) = sess_32 {
                format!(
                    "WGSL Session (GEMM {}x{}, Attn WG {})",
                    s.gemm_tile(),
                    s.gemm_tile(),
                    s.attn_workgroup_size()
                )
            } else if gpu.is_some() {
                "WGSL Fallback (GEMM 32x32)".into()
            } else {
                "CPU SIMD KV-cache".into()
            };
            let fallback_16 = if sess_16.is_none() {
                gpu.as_ref()
            } else {
                None
            };
            let out_a = execute_model_generation(
                &model_a,
                &params,
                sess_16.as_mut(),
                fallback_16,
                false,
                tok_a.as_ref(),
                None,
                |_| {},
            )?;
            let fallback_32 = if sess_32.is_none() {
                gpu.as_ref()
            } else {
                None
            };
            let out_b = execute_model_generation(
                &model_a,
                &params,
                sess_32.as_mut(),
                fallback_32,
                false,
                tok_a.as_ref(),
                None,
                |_| {},
            )?;
            (label_a, label_b, out_a, out_b)
        };

        let logit_max_abs_diff = if outcome_a.prefill_logits.len() == outcome_b.prefill_logits.len()
        {
            outcome_a
                .prefill_logits
                .iter()
                .zip(&outcome_b.prefill_logits)
                .map(|(a, b)| f64::from((a - b).abs()))
                .fold(0.0f64, f64::max)
        } else {
            f64::NAN
        };

        let paired = outcome_a
            .token_ids
            .len()
            .min(outcome_b.token_ids.len())
            .max(1);
        let matches = outcome_a
            .token_ids
            .iter()
            .zip(&outcome_b.token_ids)
            .filter(|(a, b)| a == b)
            .count();
        let exact_token_match_pct = (matches as f64 / paired as f64) * 100.0;

        Ok(ArenaComparisonReport {
            label_a,
            label_b,
            output_a: outcome_a.text,
            output_b: outcome_b.text,
            ttft_ms_a: outcome_a.ttft_ms,
            ttft_ms_b: outcome_b.ttft_ms,
            tpot_ms_a: outcome_a.tpot_ms,
            tpot_ms_b: outcome_b.tpot_ms,
            tok_per_sec_a: outcome_a.tok_per_sec,
            tok_per_sec_b: outcome_b.tok_per_sec,
            logit_max_abs_diff,
            exact_token_match_pct,
            tokens_a: outcome_a.samples,
            tokens_b: outcome_b.samples,
        })
    })();

    match result {
        Ok(report) => {
            if let Ok(db) = ZirconDb::open_default() {
                let prompt_hash = format!("sha256:{:x}", Sha256::digest(launch.prompt.as_bytes()));
                let _ = db.record_inference_benchmark(
                    &launch.checkpoint_a.display().to_string(),
                    if launch.mode == "tile_16_vs_32" {
                        32
                    } else {
                        16
                    },
                    &format!("{} vs {}", report.label_a, report.label_b),
                    &prompt_hash,
                    report.ttft_ms_b,
                    report.tok_per_sec_b,
                    if report.logit_max_abs_diff.is_finite() {
                        report.logit_max_abs_diff
                    } else {
                        0.0
                    },
                );
            }
            let _ = tx.send(UiEvent::ArenaReport(Box::new(report)));
        }
        Err(error) => {
            let _ = tx.send(UiEvent::Error(format!("A/B Arena: {error}")));
        }
    }
    let _ = tx.send(UiEvent::GenerationFinished);
}

fn run_image_workflow(
    launch: ImageWorkflowLaunch,
    tx: mpsc::Sender<UiEvent>,
    cancel_flag: Arc<AtomicBool>,
    batch_done: bool,
) -> bool {
    let started = Instant::now();
    let guardrail = SecretGuardrail::new();
    if let Err(violation) = guardrail.validate_prompt_template(&launch.prompt) {
        let _ = tx.send(UiEvent::Error(format!(
            "Day-Zero Security Guardrail blocked prompt: {violation}"
        )));
        return false;
    }

    let compiled = launch.compiled.clone();
    let mut node_timings: Vec<(usize, f64)> = Vec::new();
    let mut record_node_timing = |node_id: usize, ms: f64| {
        if let Some((_, existing)) = node_timings.iter_mut().find(|(id, _)| *id == node_id) {
            *existing += ms;
        } else {
            node_timings.push((node_id, ms));
        }
    };

    // Optional Zigma / Cora LLM Prompt Expander node (only when wired & active in graph)
    let mut final_prompt = launch.prompt.clone();
    let mut prompt_was_expanded = false;
    let model_is_cora_llm = zigma_core::inference::model_loader::is_llm_safetensors(Path::new(
        launch.model_path.trim(),
    ));
    let effective_llm_ckpt = if model_is_cora_llm {
        Some(PathBuf::from(launch.model_path.trim()))
    } else {
        launch.llm_checkpoint.clone()
    };
    if let Some(llm_node_id) = compiled.llm_expander_node_id {
        if launch.use_llm_expander {
            let t_llm = Instant::now();
            let _ = tx.send(UiEvent::ImageNodeProgress {
                node_id: Some(llm_node_id),
                step: 0,
                total_steps: launch.steps,
                ms_per_step: 0.0,
                status: "Expanding prompt with Cora / Zigma LLM checkpoint...".into(),
                expanded_prompt: None,
                preview_png: None,
            });
            if let Some(ref ckpt_path) = effective_llm_ckpt {
                if zigma_core::inference::model_loader::is_llm_safetensors(ckpt_path) {
                    let director_sys = "You are Cora's Visual Photography Director. Convert the user's idea into a single comma-separated 35mm photography prompt featuring Cora (18yo female, neon purple hair, hazel eyes, East Tennessee cyberpunk systems engineer, playful knowing smirk), describing her pose, outfit, setting, and lighting. Output ONLY comma-separated visual tags.";
                    let llm_params = zigma_core::inference::model_loader::SafetensorsLlmParams {
                        model_path: ckpt_path.clone(),
                        tokenizer_path: None,
                        prompt: format!("Scene idea: {}\nVisual photography tags:", launch.prompt),
                        system_prompt: Some(director_sys.to_string()),
                        max_new_tokens: 48,
                        temperature: 0.7,
                        top_k: 40,
                        top_p: 0.9,
                        seed: launch.seed,
                        stop_sequence: Some("\n".to_string()),
                    };
                    if let Ok(out) =
                        zigma_core::inference::model_loader::run_safetensors_llm_generation(
                            &llm_params,
                            |_| {},
                        )
                    {
                        let cleaned = out.text.trim();
                        if !cleaned.is_empty() {
                            final_prompt = format!(
                                "cora persona, {cleaned}, candid raw 35mm photography, volumetric lighting, sharp focus"
                            );
                        }
                    }
                } else if let Ok(ckpt) = CheckpointManager::load(ckpt_path) {
                    let mut model = TransformerLm::new(ckpt.config);
                    model.load_weights(&ckpt.weights);
                    let ckpt_trainer = ckpt.resume.trainer.as_ref();
                    if let Ok(tok) = resolve_inference_tokenizer(&InferenceTokenizerSpec {
                        explicit_path: None,
                        explicit_strategy: None,
                        checkpoint_path: Some(ckpt_path),
                        model_vocab_size: model.config.vocab_size,
                        checkpoint_tokenizer_id: ckpt_trainer
                            .and_then(|t| t.tokenizer_id.as_deref()),
                        checkpoint_tokenizer_sha256: ckpt_trainer
                            .and_then(|t| t.tokenizer_sha256.as_deref()),
                    }) {
                        let params = SamplingParams {
                            prompt: &launch.prompt,
                            tokens: 18,
                            temperature: 0.7,
                            top_k: 30,
                            top_p: 0.9,
                            seed: launch.seed,
                        };
                        if let Ok(out) = execute_model_generation(
                            &model,
                            &params,
                            None,
                            None,
                            false,
                            tok.as_ref(),
                            None,
                            |_| {},
                        ) {
                            final_prompt = format!(
                                "{}, volumetric lighting, ultra-detailed, sharp focus",
                                out.text.trim()
                            );
                        }
                    }
                }
            }
            if final_prompt == launch.prompt {
                final_prompt = format!(
                    "{}, volumetric lighting, subsurface scattering, 8k masterwork",
                    launch.prompt.trim()
                );
            }
            prompt_was_expanded = true;
            record_node_timing(llm_node_id, t_llm.elapsed().as_secs_f64() * 1000.0);
        }
    }

    let total_steps = launch.steps.max(1);
    let t_sampler = Instant::now();
    let (base_rgba, sampler_ms, device_label) = if compiled.i2v_anchor_mode {
        let Some(ref anchor_path) = launch.i2v_source_image_path else {
            let _ = tx.send(UiEvent::Error(
                "LoadI2vImage node is active but no anchor image path was supplied".into(),
            ));
            return false;
        };
        let t_anchor = Instant::now();
        let anchor_rgba = match image::open(anchor_path) {
            Ok(img) => img.to_rgba8(),
            Err(err) => {
                let _ = tx.send(UiEvent::Error(format!(
                    "Failed to open I2V source image {}: {err}",
                    anchor_path.display()
                )));
                return false;
            }
        };
        let anchor_ms = t_anchor.elapsed().as_secs_f64() * 1000.0;
        record_node_timing(compiled.latent_node_id, anchor_ms);
        let _ = tx.send(UiEvent::ImageNodeProgress {
            node_id: Some(compiled.latent_node_id),
            step: total_steps,
            total_steps,
            ms_per_step: anchor_ms / total_steps as f64,
            status: format!(
                "Loaded 2D motion anchor ({}x{}) — skipping diffusion and applying {} bilinear camera frames...",
                anchor_rgba.width(),
                anchor_rgba.height(),
                launch.num_frames.clamp(4, 64)
            ),
            expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
            preview_png: None,
        });
        (anchor_rgba, anchor_ms.max(0.01), "2D-Anchor".to_string())
    } else {
        let mut model_file = PathBuf::from(launch.model_path.trim());
        if zigma_core::inference::model_loader::is_llm_safetensors(&model_file) {
            let mut sd_fallbacks = Vec::new();
            if let Some(explicit) = std::env::var_os("ZIGMA_DEFAULT_SD_MODEL") {
                if !explicit.is_empty() {
                    sd_fallbacks.push(PathBuf::from(explicit));
                }
            }
            sd_fallbacks.push(PathBuf::from(
                "models/CyberRealistic_FINAL_FP16.safetensors",
            ));
            if let Some(ws) = std::env::var_os("ZIGMA_WORKSPACE_DIR") {
                if !ws.is_empty() {
                    sd_fallbacks.push(
                        PathBuf::from(ws).join("models/CyberRealistic_FINAL_FP16.safetensors"),
                    );
                }
            }
            for env_var in ["HOME", "USERPROFILE"] {
                if let Some(home) = std::env::var_os(env_var) {
                    if !home.is_empty() {
                        sd_fallbacks.push(
                            PathBuf::from(home)
                                .join("Zigma/models/CyberRealistic_FINAL_FP16.safetensors"),
                        );
                    }
                }
            }
            for sd_fallback in sd_fallbacks {
                if sd_fallback.is_file() {
                    model_file = sd_fallback;
                    break;
                }
            }
        }
        if !model_file.is_file() {
            let _ = tx.send(UiEvent::Error(format!(
                "Model checkpoint not found: {}. Use Browse… to pick a .safetensors SD checkpoint.",
                model_file.display()
            )));
            return false;
        }

        let sd_params = zigma_core::inference::sd_pipeline::SdGenerationParams {
            model_path: model_file,
            lora_path: compiled
                .lora_node_id
                .and(launch.lora_path.as_ref())
                .map(PathBuf::from),
            lora_scale: launch.lora_scale,
            prompt: final_prompt.clone(),
            negative_prompt: launch.negative_prompt.clone(),
            width: launch.width as usize,
            height: launch.height as usize,
            steps: total_steps,
            cfg_scale: f64::from(launch.cfg_scale),
            sampler: launch.sampler.clone(),
            scheduler: launch.scheduler.clone(),
            seed: launch.seed,
            cancel_flag: Some(Arc::clone(&cancel_flag)),
            worker_endpoint: launch.worker_endpoint.clone(),
        };

        let stage_to_node =
            |stage: zigma_core::inference::sd_pipeline::SdPipelineStage| -> Option<usize> {
                use zigma_core::inference::sd_pipeline::SdPipelineStage;
                match stage {
                    SdPipelineStage::CheckpointLoad | SdPipelineStage::UnetLoad => {
                        compiled.checkpoint_node_id
                    }
                    SdPipelineStage::LoraApply => compiled.lora_node_id,
                    SdPipelineStage::ClipPositive => compiled.clip_pos_node_id,
                    SdPipelineStage::ClipNegative => compiled.clip_neg_node_id,
                    SdPipelineStage::LatentInit => Some(compiled.latent_node_id),
                    SdPipelineStage::Denoise => Some(compiled.sampler_node_id),
                    SdPipelineStage::VaeDecode => Some(compiled.vae_node_id),
                }
            };

        let mut step_times = Vec::new();
        let mut active_device_banner = launch.backend.clone();
        let sd_out =
            match zigma_core::inference::sd_pipeline::run_safetensors_sd_pipeline_with_events(
                &sd_params,
                |event| {
                    use zigma_core::inference::sd_pipeline::SdPipelineEvent;
                    match event {
                        SdPipelineEvent::StageStarted { stage, status } => {
                            let _ = tx.send(UiEvent::ImageNodeProgress {
                                node_id: stage_to_node(stage),
                                step: 0,
                                total_steps,
                                ms_per_step: 0.0,
                                status,
                                expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                                preview_png: None,
                            });
                        }
                        SdPipelineEvent::StageCompleted { stage, elapsed_ms } => {
                            if let Some(nid) = stage_to_node(stage) {
                                record_node_timing(nid, elapsed_ms);
                            }
                        }
                        SdPipelineEvent::DenoiseStep {
                            step,
                            total_steps: tot,
                            step_ms,
                            preview,
                        } => {
                            step_times.push(step_ms);
                            let preview_png = preview.and_then(|buf| {
                                let preview_w = (launch.width / 4).clamp(128, 320);
                                let preview_h = (launch.height / 4).clamp(128, 320);
                                let img =
                                    image::RgbaImage::from_raw(buf.width, buf.height, buf.rgba)?;
                                let resized = image::imageops::resize(
                                    &img,
                                    preview_w,
                                    preview_h,
                                    image::imageops::FilterType::Triangle,
                                );
                                let mut bytes = Vec::new();
                                let encoder = image::codecs::png::PngEncoder::new(&mut bytes);
                                image::ImageEncoder::write_image(
                                    encoder,
                                    resized.as_raw(),
                                    preview_w,
                                    preview_h,
                                    image::ExtendedColorType::Rgba8,
                                )
                                .ok()?;
                                Some(bytes)
                            });
                            let _ = tx.send(UiEvent::ImageNodeProgress {
                                node_id: Some(compiled.sampler_node_id),
                                step,
                                total_steps: tot,
                                ms_per_step: step_ms,
                                status: format!(
                                    "KSampler ({} / {}) on {} — step {}/{} ({:.1} ms/step)",
                                    launch.sampler,
                                    launch.scheduler,
                                    active_device_banner,
                                    step,
                                    tot,
                                    step_ms
                                ),
                                expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                                preview_png,
                            });
                        }
                        SdPipelineEvent::RemoteFallback {
                            reason,
                            device_label,
                        } => {
                            active_device_banner = device_label;
                            let _ = tx.send(UiEvent::ImageNodeProgress {
                                node_id: Some(compiled.sampler_node_id),
                                step: step_times.len(),
                                total_steps,
                                ms_per_step: 0.0,
                                status: format!(
                                    "Worker fallback -> {active_device_banner}: {reason}"
                                ),
                                expanded_prompt: prompt_was_expanded.then(|| final_prompt.clone()),
                                preview_png: None,
                            });
                        }
                    }
                },
            ) {
                Ok(out) => out,
                Err(err) => {
                    let _ = tx.send(UiEvent::Error(format!(
                        "Stable Diffusion pipeline error: {err}"
                    )));
                    return false;
                }
            };

        let ms = if step_times.is_empty() {
            t_sampler.elapsed().as_secs_f64() * 1000.0
        } else {
            step_times.iter().sum::<f64>()
        };
        let Some(rgba) =
            image::RgbaImage::from_raw(sd_out.image.width, sd_out.image.height, sd_out.image.rgba)
        else {
            let _ = tx.send(UiEvent::Error(
                "Failed to construct RGBA buffer from SD output".into(),
            ));
            return false;
        };
        (rgba, ms, sd_out.device_label)
    };

    let t_encode = Instant::now();
    let mut final_png = Vec::new();
    let encoder = image::codecs::png::PngEncoder::new(&mut final_png);
    if let Err(err) = image::ImageEncoder::write_image(
        encoder,
        base_rgba.as_raw(),
        base_rgba.width(),
        base_rgba.height(),
        image::ExtendedColorType::Rgba8,
    ) {
        let _ = tx.send(UiEvent::Error(format!("Failed to encode final PNG: {err}")));
        return false;
    }

    let is_video = compiled.export_2d_camera_motion;
    let out_dir = PathBuf::from(".zigma/outputs");
    if compiled.save_to_disk {
        if let Err(err) = std::fs::create_dir_all(&out_dir) {
            let _ = tx.send(UiEvent::Error(format!(
                "Failed to create output directory {}: {err}",
                out_dir.display()
            )));
            return false;
        }
    }
    let prefix = if is_video { "vid" } else { "img" };
    let job_id = format!(
        "{prefix}_{}_{}",
        zigma_core::db::now_ms(),
        launch.seed % 10000
    );
    let (out_path_display, video_frames_png) = if is_video {
        let gif_path = out_dir.join(format!("{job_id}.gif"));
        let frames = build_temporal_video_frames_and_gif(
            &base_rgba,
            launch.num_frames,
            launch.fps,
            launch.motion_scale,
            launch.i2v_noise_aug,
            &launch.camera_motion,
            launch.seed,
            compiled.save_to_disk.then_some(gif_path.as_path()),
        );
        if compiled.save_to_disk {
            let mp4_path = out_dir.join(format!("{job_id}.mp4"));
            let _ = std::process::Command::new("ffmpeg")
                .args([
                    "-y",
                    "-i",
                    &gif_path.to_string_lossy(),
                    "-movflags",
                    "faststart",
                    "-pix_fmt",
                    "yuv420p",
                    "-vf",
                    "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    &mp4_path.to_string_lossy(),
                ])
                .output();
        }
        if let Some(first_frame) = frames.first() {
            final_png = first_frame.clone();
        }
        let path_str = if compiled.save_to_disk {
            gif_path.display().to_string()
        } else {
            "(preview only — save node bypassed)".into()
        };
        (path_str, frames)
    } else if compiled.save_to_disk {
        let png_path = out_dir.join(format!("{job_id}.png"));
        if let Err(err) = std::fs::write(&png_path, &final_png) {
            let _ = tx.send(UiEvent::Error(format!(
                "Failed to save PNG {}: {err}",
                png_path.display()
            )));
            return false;
        }
        (png_path.display().to_string(), Vec::new())
    } else {
        ("(preview only — save node bypassed)".into(), Vec::new())
    };
    record_node_timing(
        compiled.output_node_id,
        t_encode.elapsed().as_secs_f64() * 1000.0,
    );

    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let ms_per_step = sampler_ms / total_steps as f64;

    let row = zigma_core::db::ImageGenerationRow {
        job_id,
        prompt: launch.prompt,
        expanded_prompt: if prompt_was_expanded {
            final_prompt
        } else {
            String::new()
        },
        negative_prompt: launch.negative_prompt,
        model_path: launch.model_path,
        lora_path: compiled.lora_node_id.and(launch.lora_path),
        lora_scale: f64::from(launch.lora_scale),
        width: base_rgba.width(),
        height: base_rgba.height(),
        steps: total_steps as u32,
        cfg_scale: f64::from(launch.cfg_scale),
        seed: launch.seed,
        sampler: format!("{}_{}", launch.sampler, launch.scheduler),
        backend: device_label,
        total_ms,
        ms_per_step,
        output_png_path: out_path_display,
        workflow_json: launch.workflow_json,
        created_at_ms: zigma_core::db::now_ms(),
    };

    if compiled.save_to_disk {
        if let Ok(db) = ZirconDb::open_default() {
            let _ = db.insert_image_generation(&row);
        }
    }

    let _ = tx.send(UiEvent::ImageWorkflowFinished {
        row: Box::new(row),
        png_bytes: final_png,
        video_frames_png,
        node_timings,
        batch_done,
    });
    true
}

/// Generates an N-frame coherent 2D camera pan/zoom sequence from a base image using bilinear
/// sampling and saves an animated `.gif` when `out_gif_path` is provided.
#[allow(clippy::too_many_arguments)]
fn build_temporal_video_frames_and_gif(
    base_rgba: &image::RgbaImage,
    num_frames: u32,
    fps: u32,
    motion_scale: f32,
    i2v_noise_aug: f32,
    camera_motion: &str,
    seed: u64,
    out_gif_path: Option<&std::path::Path>,
) -> Vec<Vec<u8>> {
    use image::codecs::gif::{GifEncoder, Repeat};
    use image::codecs::png::PngEncoder;
    use image::{Delay, Frame, ImageEncoder};

    let (w, h) = base_rgba.dimensions();
    let total_f = num_frames.clamp(4, 64);
    let mut frames_png = Vec::with_capacity(total_f as usize);
    let mut gif_frames = Vec::with_capacity(total_f as usize);
    let delay_ms = (1000 / fps.max(1)).max(20);

    for f_idx in 0..total_f {
        let t = f_idx as f32 / (total_f.max(1) as f32);
        let phase = t * std::f32::consts::TAU;
        let mut frame_img = image::RgbaImage::new(w, h);

        let (zoom, pan_x, pan_y) = match camera_motion {
            "zoom_in" => (1.0 + 0.14 * t * motion_scale, 0.0, -0.02 * t * motion_scale),
            "pan_left" => (1.06, -0.08 * (t - 0.5) * motion_scale, 0.0),
            "pan_right" => (1.06, 0.08 * (t - 0.5) * motion_scale, 0.0),
            "orbit" => (
                1.08,
                0.045 * phase.sin() * motion_scale,
                0.025 * phase.cos() * motion_scale,
            ),
            _ => (1.0 + 0.04 * (phase * 0.5).sin() * motion_scale, 0.0, 0.0),
        };

        for y in 0..h {
            let yn = (y as f32 / h.max(1) as f32) - 0.5;
            for x in 0..w {
                let xn = (x as f32 / w.max(1) as f32) - 0.5;

                let ripple_x = if yn > 0.05 {
                    (yn * 28.0 + phase).sin() * 0.0045 * motion_scale
                } else {
                    (yn * 10.0 + phase).cos() * 0.0015 * motion_scale
                };
                let ripple_y = if yn > 0.05 {
                    (xn * 24.0 - phase).cos() * 0.0035 * motion_scale
                } else {
                    0.0
                };

                let src_xf = ((xn / zoom) + pan_x + ripple_x + 0.5) * (w.saturating_sub(1) as f32);
                let src_yf = ((yn / zoom) + pan_y + ripple_y + 0.5) * (h.saturating_sub(1) as f32);

                let px =
                    bilinear_sample_rgba(base_rgba, src_xf, src_yf, phase, i2v_noise_aug, seed);
                frame_img.put_pixel(x, y, px);
            }
        }

        let mut png_buf = Vec::new();
        let encoder = PngEncoder::new(&mut png_buf);
        let _ = encoder.write_image(frame_img.as_raw(), w, h, image::ExtendedColorType::Rgba8);
        frames_png.push(png_buf);

        if out_gif_path.is_some() {
            let delay = Delay::from_numer_denom_ms(delay_ms, 1);
            gif_frames.push(Frame::from_parts(frame_img, 0, 0, delay));
        }
    }

    if let Some(gif_path) = out_gif_path {
        if let Ok(file) = std::fs::File::create(gif_path) {
            let mut gif_enc = GifEncoder::new_with_speed(file, 10);
            let _ = gif_enc.set_repeat(Repeat::Infinite);
            let _ = gif_enc.encode_frames(gif_frames);
        }
    }

    frames_png
}

fn bilinear_sample_rgba(
    img: &image::RgbaImage,
    x: f32,
    y: f32,
    phase: f32,
    i2v_noise_aug: f32,
    _seed: u64,
) -> image::Rgba<u8> {
    let (w, h) = img.dimensions();
    let x_clamped = x.clamp(0.0, (w.saturating_sub(1)) as f32);
    let y_clamped = y.clamp(0.0, (h.saturating_sub(1)) as f32);

    let x0 = x_clamped.floor() as u32;
    let y0 = y_clamped.floor() as u32;
    let x1 = (x0 + 1).min(w.saturating_sub(1));
    let y1 = (y0 + 1).min(h.saturating_sub(1));

    let fx = x_clamped - x0 as f32;
    let fy = y_clamped - y0 as f32;

    let p00 = img.get_pixel(x0, y0).0;
    let p10 = img.get_pixel(x1, y0).0;
    let p01 = img.get_pixel(x0, y1).0;
    let p11 = img.get_pixel(x1, y1).0;

    let shimmer_amp = (0.015 + 0.05 * i2v_noise_aug).clamp(0.005, 0.08);
    let shimmer = 1.0 + shimmer_amp * (phase + (x_clamped + y_clamped) * 0.03).sin();
    let mut out = [0u8; 4];
    for c in 0..3 {
        let top = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
        let bot = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
        let val = (top * (1.0 - fy) + bot * fy) * shimmer;
        out[c] = val.clamp(0.0, 255.0) as u8;
    }
    out[3] = 255;
    image::Rgba(out)
}

#[cfg(test)]
mod tests {
    use super::format_adapter_summary;
    use zigma_core::compute::GpuAdapterSummary;

    #[test]
    fn formats_apple_silicon_unified_gpu_without_zero_pci_noise() {
        let apple = GpuAdapterSummary {
            name: "Apple M4".into(),
            vendor: 0,
            device: 0,
            device_type: "IntegratedGpu".into(),
            driver: String::new(),
            backend: "Metal".into(),
        };
        let summary = format_adapter_summary(&apple, Some(16.0));
        assert!(summary.contains("Apple M4 | Metal (Unified GPU)"));
        assert!(summary.contains("16.0 GiB total (~12.0 GiB Metal budget)"));
        assert!(!summary.contains("0x0000"));
    }

    #[test]
    fn formats_discrete_gpu_with_pci_ids() {
        let nvidia = GpuAdapterSummary {
            name: "NVIDIA GeForce GTX 1070".into(),
            vendor: 0x10de,
            device: 0x1b81,
            device_type: "DiscreteGpu".into(),
            driver: "NVIDIA".into(),
            backend: "Vulkan".into(),
        };
        let summary = format_adapter_summary(&nvidia, Some(32.0));
        assert!(summary.contains("PCI 10de:1b81"));
        assert!(summary.contains("System RAM: 32.0 GiB"));
    }

    #[test]
    fn scans_real_or_mock_checkpoint_metadata_without_deserializing_weights() {
        if let Some(real_dir) = std::env::var_os("ZIGMA_TEST_CHECKPOINT_DIR")
            .map(std::path::PathBuf::from)
            .filter(|d| d.is_dir())
        {
            let scanned = super::scan_checkpoints(&real_dir).expect("scan checkpoints");
            assert!(!scanned.is_empty(), "Expected to discover real checkpoints");
            for ckpt in &scanned {
                assert!(ckpt.step >= 1500);
                assert!(ckpt.loss > 0.0);
                assert!(ckpt.bytes > 1_000_000);
            }
        } else {
            let temp_dir = std::env::temp_dir().join(format!(
                "zigma-ui-scan-{}-{}",
                std::process::id(),
                zigma_core::db::now_ms()
            ));
            let manager = zigma_core::training::CheckpointManager::new(&temp_dir).expect("mgr");
            let mut weights = std::collections::HashMap::new();
            weights.insert("token_embeddings".to_string(), vec![0.25f32; 16]);
            let ckpt = zigma_core::training::TrainingCheckpoint {
                resume: Default::default(),
                step: 1500,
                epoch: 1,
                loss: 2.5,
                validation_loss: None,
                learning_rate: 1e-3,
                dataset_cursor: 0,
                config: zigma_core::training::TransformerConfig::micro_config(),
                weights,
                optimizer_m: std::collections::HashMap::new(),
                optimizer_v: std::collections::HashMap::new(),
                timestamp_utc: "2026-11-19T00:00:00Z".into(),
            };
            manager.save(&ckpt).expect("save mock ckpt");
            let scanned = super::scan_checkpoints(&temp_dir).expect("scan mock checkpoints");
            assert_eq!(scanned.len(), 1);
            assert_eq!(scanned[0].step, 1500);
            assert!((scanned[0].loss - 2.5).abs() < 1e-4);
            assert!(scanned[0].verified_ok);

            // Flip 1 tensor byte inside the .zbin sidecar and verify scan & cache reflect failure.
            let step_dir = temp_dir.join("step_00001500");
            let meta = zigma_core::training::CheckpointManager::load_metadata(&step_dir)
                .expect("load metadata");
            let zbin_path = step_dir.join(meta.tensors_file.expect("tensors file"));
            let mut raw = std::fs::read(&zbin_path).expect("read .zbin");
            let last = raw.len() - 1;
            raw[last] ^= 0x01;
            std::fs::write(&zbin_path, raw).expect("write tampered .zbin");

            let tampered = super::scan_checkpoints(&temp_dir).expect("rescan tampered");
            assert_eq!(tampered.len(), 1);
            assert!(!tampered[0].verified_ok);
            assert!(tampered[0]
                .verification_detail
                .as_deref()
                .is_some_and(|d| d.contains("SHA-256 mismatch")));

            if let Ok(db) = zigma_core::db::ZirconDb::open_workspace(&temp_dir) {
                super::upsert_checkpoint_cache(&db, &tampered[0]);
                let cached = db.list_cached_checkpoints(10).expect("list cached");
                assert_eq!(cached.len(), 1);
                assert!(!cached[0].verified_ok);
            }
            let _ = std::fs::remove_dir_all(&temp_dir);
        }
    }

    #[test]
    fn extract_json_string_handles_null_and_escapes() {
        let src = r#"{"execution_plan_hash": null, "next_key": "value", "escaped": "a\"b\\c"}"#;
        assert_eq!(
            super::extract_json_string(src, "\"execution_plan_hash\":"),
            None
        );
        assert_eq!(
            super::extract_json_string(src, "\"next_key\":").as_deref(),
            Some("value")
        );
        assert_eq!(
            super::extract_json_string(src, "\"escaped\":").as_deref(),
            Some(r#"a"b\c"#)
        );
    }

    #[test]
    fn decode_hex_rejects_multibyte_utf8_without_panic() {
        assert!(super::decode_hex("aéa").is_err());
        assert!(super::decode_hex("🔑").is_err());
    }
}
