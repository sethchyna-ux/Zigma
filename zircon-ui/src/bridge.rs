use crate::state::{
    checkpoint_dir_signature, ArenaComparisonReport, AttachedProcess, CheckpointInfo,
    DiscoveredRun, TokenSampleTelemetry,
};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use zigma_core::compute::{
    cubecl::portable_kernels, GpuAdapterSummary, GpuDevice, InterconnectLink, InterconnectTopology,
    InterconnectType, LoraAdapter, LoraApplyMode, ModelSpec, MultiGpuPlanner, SplitMode,
    WgpuEngine,
};
use zigma_core::security::privacy::{MaskingStrategy, PrivacyFilter};
use zigma_core::security::tenant::TenantId;
use zigma_core::security::SecretGuardrail;
use zigma_core::training::{
    discover_runs, is_pid_alive, BpeTokenizer, ByteTokenizer, CheckpointManager,
    DistributedCoordinatorClient, ModelKvCache, TelemetryRecord, Tokenizer, TransformerLm,
};

#[derive(Debug, Clone)]
pub struct TrainingLaunch {
    pub model_size: String,
    pub backend: String,
    pub tokenizer: String,
    pub data: Option<PathBuf>,
    pub execution_plan: Option<PathBuf>,
    pub split_mode: String,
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
    pub resume: Option<PathBuf>,
    pub warm_start: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct GenerationLaunch {
    pub checkpoint: PathBuf,
    pub prompt: String,
    pub tokens: usize,
    pub custom: bool,
    pub attention_tile: u32,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

#[derive(Debug, Clone)]
pub struct ArenaLaunch {
    pub mode: String,
    pub checkpoint_a: PathBuf,
    pub checkpoint_b: Option<PathBuf>,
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
    pub hidden: usize,
    pub ff: usize,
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
    ScanSecrets(PathBuf),
    ScanSecretText(String),
    RedactPii {
        text: String,
        tenant: String,
        epsilon: f64,
    },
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
    Checkpoints(Vec<CheckpointInfo>),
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
    },
    Security(String),
    KernelReport(String),
    Error(String),
}

struct BridgeContext {
    tx: mpsc::Sender<UiEvent>,
    child_slot: Arc<Mutex<Option<Child>>>,
    attached_slot: Arc<Mutex<Option<AttachedProcess>>>,
    checkpoint_watch: Arc<Mutex<(PathBuf, bool, u64)>>,
}

pub struct Bridge {
    commands: mpsc::Sender<BridgeCommand>,
    events: mpsc::Receiver<UiEvent>,
}

impl Bridge {
    pub fn new() -> Self {
        let (commands, command_rx) = mpsc::channel();
        let (event_tx, events) = mpsc::channel();
        let child: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
        let attached: Arc<Mutex<Option<AttachedProcess>>> = Arc::new(Mutex::new(None));
        let checkpoint_watch = Arc::new(Mutex::new((PathBuf::from("./checkpoints"), true, 0u64)));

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
        if let Err(err) = thread::Builder::new()
            .name("zircon-bridge".into())
            .spawn(move || {
                while let Ok(command) = command_rx.recv() {
                    let ctx = BridgeContext {
                        tx: cmd_tx.clone(),
                        child_slot: Arc::clone(&child),
                        attached_slot: Arc::clone(&attached),
                        checkpoint_watch: Arc::clone(&checkpoint_watch),
                    };
                    thread::spawn(move || handle_command(command, ctx));
                }
            })
        {
            let _ = event_tx.send(UiEvent::Error(format!("bridge thread failed: {err}")));
        }

        Self { commands, events }
    }

    pub fn send(&self, command: BridgeCommand) {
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
    let mut tick = 0u64;
    loop {
        let runs = scan_external_runs();
        let _ = tx.send(UiEvent::ExternalRunsUpdated(runs));

        if let Ok(mut guard) = attached_slot.lock() {
            if let Some(ref mut proc_state) = *guard {
                tail_attached_run(proc_state, &tx);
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
                Some(_) => match pollster::block_on(async {
                    let mut client =
                        DistributedCoordinatorClient::connect(endpoint.clone()).await?;
                    client.probe_worker().await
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
            let _ = tx.send(UiEvent::ExternalRunsUpdated(scan_external_runs()));
        }
        BridgeCommand::AttachExternalRun(run) => {
            let mut proc_state = AttachedProcess {
                pid: run.pid,
                run_id: run.run_id.clone(),
                is_external: true,
                cmdline: run.argv.clone(),
                log_offset: 0,
                telemetry_jsonl: run.telemetry_jsonl.clone(),
            };
            tail_attached_run(&mut proc_state, &tx);
            if let Ok(mut guard) = ctx.attached_slot.lock() {
                *guard = Some(proc_state.clone());
            }
            let _ = tx.send(UiEvent::ExternalRunAttached(proc_state));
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
            launch,
            preflight_gate,
        } => {
            if preflight_gate {
                if let Err(reason) = run_preflight_security_gate(&launch, &tx) {
                    let _ = tx.send(UiEvent::Error(reason.clone()));
                    let _ = tx.send(UiEvent::TrainingFinished(reason));
                    return;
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
        BridgeCommand::ScanSecrets(path) => match std::fs::read_to_string(&path) {
            Ok(text) => scan_secret_text(text, tx),
            Err(error) => {
                let _ = tx.send(UiEvent::Error(format!("security scan: {error}")));
            }
        },
        BridgeCommand::ScanSecretText(text) => scan_secret_text(text, tx),
        BridgeCommand::RedactPii {
            text,
            tenant,
            epsilon,
        } => redact_pii_text_with_budget(text, tenant, epsilon, tx),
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
        BridgeCommand::LoadPlan(path) => match std::fs::read(&path) {
            Ok(bytes) => {
                match serde_json::from_slice::<zigma_core::compute::MultiGpuExecutionPlan>(&bytes) {
                    Ok(plan) => {
                        let _ = tx.send(UiEvent::Planner {
                            report: format!(
                                "Loaded executable plan from {}\n\n{}",
                                path.display(),
                                plan
                            ),
                            plan: Box::new(Some(plan)),
                        });
                    }
                    Err(error) => {
                        let _ = tx.send(UiEvent::Error(format!(
                            "load planner JSON {}: {error}",
                            path.display()
                        )));
                    }
                }
            }
            Err(error) => {
                let _ = tx.send(UiEvent::Error(format!(
                    "read planner JSON {}: {error}",
                    path.display()
                )));
            }
        },
        BridgeCommand::RunCubeclProbe => run_cubecl_probe(tx),
        BridgeCommand::RunKernelProbe => run_kernel_probe(tx),
        BridgeCommand::RunDeterministicSuite => run_deterministic_suite(tx),
    }
}

fn external_run_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(env_dir) = std::env::var_os("ZIGMA_RUN_DIR") {
        dirs.push(PathBuf::from(env_dir));
    }
    dirs.push(PathBuf::from(".zigma/runs"));
    if let Some(ws) = std::env::var_os("ZIGMA_WORKSPACE_DIR") {
        dirs.push(PathBuf::from(ws).join(".zigma/runs"));
    }
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(home).join("Zigma/.zigma/runs"));
    }
    dirs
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

fn run_preflight_security_gate(
    launch: &TrainingLaunch,
    tx: &mpsc::Sender<UiEvent>,
) -> Result<(), String> {
    let Some(data_path) = launch.data.as_ref() else {
        let _ = tx.send(UiEvent::Security(
            "Pre-flight gate passed: synthetic token stream selected (no dataset file).".into(),
        ));
        return Ok(());
    };
    let hash = fingerprint(data_path).map_err(|err| format!("pre-flight fingerprint: {err}"))?;
    let _ = tx.send(UiEvent::Fingerprint(hash.clone()));

    let file =
        std::fs::File::open(data_path).map_err(|err| format!("pre-flight dataset open: {err}"))?;
    let mut buf = Vec::new();
    let max_scan_bytes = 4 * 1024 * 1024;
    file.take(max_scan_bytes)
        .read_to_end(&mut buf)
        .map_err(|err| format!("pre-flight dataset read: {err}"))?;
    let text = String::from_utf8_lossy(&buf);
    let guardrail = SecretGuardrail::new();
    let findings = guardrail.detect_secrets(&text);
    if findings.is_empty() {
        let _ = tx.send(UiEvent::Security(format!(
            "Pre-flight security gate PASSED for {}\nFingerprint: {hash}\nScanned {} bytes: 0 credential patterns detected.",
            data_path.display(),
            buf.len()
        )));
        Ok(())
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
            "Pre-flight security gate BLOCKED training for {}\nFingerprint: {hash}\nDetected {} secret findings:\n{summary}",
            data_path.display(),
            findings.len()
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
    let spec = ModelSpec::new_transformer(
        req.model,
        req.layers,
        req.hidden,
        req.ff,
        12,
        12,
        4.0,
        256 * req.hidden as u64,
    );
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
    match MultiGpuPlanner::plan(
        req.split_mode,
        &devices,
        &topology,
        &spec,
        req.batch,
        req.seq,
        None,
        lora_adapter.as_ref(),
        requested_lora_mode,
    ) {
        Ok(plan) => {
            let mut report = plan.to_string();
            if let Some(path) = req.output {
                match serde_json::to_vec_pretty(&plan)
                    .map_err(|error| error.to_string())
                    .and_then(|bytes| {
                        std::fs::write(&path, bytes).map_err(|error| error.to_string())
                    }) {
                    Ok(()) => {
                        report.push_str(&format!("\n\nExecutable plan saved to {}", path.display()))
                    }
                    Err(error) => {
                        report.push_str(&format!("\n\nFailed to save executable plan: {error}"))
                    }
                }
            }
            let _ = tx.send(UiEvent::Planner {
                report,
                plan: Box::new(Some(plan)),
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
    let report = if findings.is_empty() {
        "No credential patterns detected.".to_string()
    } else {
        findings
            .into_iter()
            .map(|finding| {
                format!(
                    "{} at {}..{} ({})",
                    finding.kind, finding.start, finding.end, finding.preview
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let _ = tx.send(UiEvent::Security(report));
}

fn redact_pii_text_with_budget(
    text: String,
    tenant_id: String,
    epsilon_cost: f64,
    tx: mpsc::Sender<UiEvent>,
) {
    let filter = PrivacyFilter::default();
    let tenant = TenantId::new(tenant_id);
    match filter.sanitize(
        &tenant,
        &text,
        &MaskingStrategy::Redact,
        epsilon_cost.max(0.0),
    ) {
        Ok(report) => {
            let mut output = format!(
                "Detected {} PII/credential items.\n\nSanitized text:\n{}",
                report.detected_pii.len(),
                report.sanitized_text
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
            let _ = tx.send(UiEvent::Security(output));
        }
        Err(error) => {
            let _ = tx.send(UiEvent::Error(format!("PII redaction: {error}")));
        }
    }
}

fn inspect_checkpoint(path: PathBuf, tx: mpsc::Sender<UiEvent>) {
    match CheckpointManager::load(&path) {
        Ok(checkpoint) => {
            let topology = checkpoint
                .resume
                .worker
                .as_ref()
                .map(|snapshot| {
                    format!(
                        "distributed layers {}..{}",
                        snapshot.start_layer, snapshot.end_layer
                    )
                })
                .unwrap_or_else(|| "local coordinator-only".into());
            let report = format!(
                "Checkpoint audit: {}\nstep={} format_version={} timestamp={}\nmodel_layers={} parameters={}\ndataset_path={} dataset_identity={} cursor={}\noptimizer_m_tensors={} optimizer_v_tensors={}\nworker_snapshot={} topology={}\n",
                path.display(),
                checkpoint.step,
                checkpoint.resume.version,
                checkpoint.timestamp_utc,
                checkpoint.config.num_layers,
                checkpoint.config.parameter_count(),
                checkpoint.resume.dataset_path.as_deref().unwrap_or("not recorded"),
                checkpoint
                    .resume
                    .dataset_identity
                    .as_deref()
                    .unwrap_or("not recorded"),
                checkpoint.dataset_cursor,
                checkpoint.optimizer_m.len(),
                checkpoint.optimizer_v.len(),
                checkpoint
                    .resume
                    .worker_snapshot_hash
                    .as_deref()
                    .unwrap_or("not recorded"),
                topology
            );
            let _ = tx.send(UiEvent::Security(report));
        }
        Err(error) => {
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
    let report = match signer.verify(payload.as_bytes(), signature.trim()) {
        Ok(()) => "Audit signature: VALID (HMAC-SHA256)".to_string(),
        Err(error) => format!("Audit signature: INVALID ({error})"),
    };
    let _ = tx.send(UiEvent::Security(report));
}

fn verify_envelope(
    envelope_json: String,
    key_id: String,
    key_hex: String,
    tx: mpsc::Sender<UiEvent>,
) {
    let result = (|| -> Result<String, String> {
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
        Ok(format!(
            "Encrypted envelope: VALID (tenant {}, {} plaintext bytes)",
            envelope.tenant_id,
            plaintext.len()
        ))
    })();
    let report = result.unwrap_or_else(|error| format!("Encrypted envelope: INVALID ({error})"));
    let _ = tx.send(UiEvent::Security(report));
}

fn decode_hex(value: &str) -> Result<Vec<u8>, String> {
    let value = value.trim();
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

fn scan_checkpoints(
    dir: &PathBuf,
) -> Result<Vec<CheckpointInfo>, Box<dyn std::error::Error + Send + Sync>> {
    let manager = CheckpointManager::new(dir)?;
    let mut output = Vec::new();
    for path in manager.list()? {
        let checkpoint_path = path.join("checkpoint.json");
        let bytes = std::fs::metadata(&checkpoint_path)?.len();
        let checkpoint = CheckpointManager::load(&checkpoint_path)?;
        output.push(CheckpointInfo {
            path,
            step: checkpoint.step,
            loss: checkpoint.loss,
            validation_loss: checkpoint.validation_loss,
            timestamp: checkpoint.timestamp_utc,
            version: checkpoint.resume.version,
            dataset_identity: checkpoint.resume.dataset_identity,
            dataset_cursor: checkpoint.dataset_cursor,
            parameters: checkpoint.config.parameter_count(),
            has_worker: checkpoint.resume.worker.is_some(),
            worker_snapshot_hash: checkpoint.resume.worker_snapshot_hash,
            execution_plan_hash: checkpoint.resume.execution_plan_hash,
            optimizer_tensors: checkpoint.optimizer_m.len() + checkpoint.optimizer_v.len(),
            bytes,
        });
    }
    output.sort_by_key(|item| item.step);
    Ok(output)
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

fn cli_path() -> PathBuf {
    if let Some(explicit) = std::env::var_os("ZIGMA_CLI_BIN") {
        return PathBuf::from(explicit);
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
    let mut command = Command::new(cli_path());
    command
        .arg("--train")
        .arg("--training-backend")
        .arg(&launch.backend)
        .arg("--model-size")
        .arg(&launch.model_size)
        .arg("--tokenizer")
        .arg(&launch.tokenizer)
        .arg("--split-mode")
        .arg(&launch.split_mode)
        .arg("--seq-len")
        .arg(launch.seq_len.to_string())
        .arg("--batch-size")
        .arg(launch.batch_size.to_string())
        .arg("--micro-batches")
        .arg(launch.micro_batches.to_string())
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
        .arg(launch.seed.to_string())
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
    if let Some(data) = launch.data {
        command.arg("--data").arg(data);
    }
    if let Some(plan) = launch.execution_plan {
        command.arg("--from-plan").arg(plan);
    }
    if let Some(val_data) = launch.val_data {
        command.arg("--val-data").arg(val_data);
    }
    if let Some(worker) = launch.worker {
        command.arg("--arch-worker").arg(worker);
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
            if let Ok(mut slot) = child_slot.lock() {
                *slot = Some(child);
            }
            if let Some(stdout) = stdout {
                for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                    let _ = tx.send(UiEvent::TrainingLine(line));
                }
            }
            let status = if let Ok(mut slot) = child_slot.lock() {
                slot.take().and_then(|mut child| child.wait().ok())
            } else {
                None
            };
            let _ = tx.send(UiEvent::TrainingFinished(
                status
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "training ended".into()),
            ));
        }
        Err(error) => {
            let _ = tx.send(UiEvent::Error(format!("start training: {error}")));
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
    tpot_ms: f64,
    tok_per_sec: f64,
    samples: Vec<TokenSampleTelemetry>,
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
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top_candidates = ranked
        .iter()
        .take(5)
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
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        if top_k > 0 && top_k < candidates.len() {
            candidates.truncate(top_k);
        }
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

fn execute_model_generation<F: FnMut(&str)>(
    model: &TransformerLm,
    params: &SamplingParams<'_>,
    gpu: Option<&WgpuEngine>,
    mut on_chunk: F,
) -> Result<SequenceRunOutcome, String> {
    let bpe = if model.config.vocab_size == 50257 {
        Some(BpeTokenizer::new_gpt2().map_err(|err| err.to_string())?)
    } else {
        None
    };
    let byte_tok = ByteTokenizer;

    let encode_prompt = |text: &str| -> Vec<u32> {
        let mut ids = if let Some(ref bpe_tok) = bpe {
            bpe_tok.encode(text)
        } else {
            byte_tok.encode(text)
        };
        if ids.is_empty() {
            ids.push(0);
        }
        ids
    };
    let decode_one = |id: u32| -> String {
        if let Some(ref bpe_tok) = bpe {
            bpe_tok.decode(&[id])
        } else {
            byte_tok.decode(&[id])
        }
    };

    let prompt_tokens = encode_prompt(params.prompt);
    let mut cache = ModelKvCache::new(
        model.config.num_layers,
        model.config.max_seq_len,
        model.config.d_model,
    );
    let mut rng = SeededRng::new(params.seed);

    let prefill_start = Instant::now();
    let mut last_logits = vec![0.0; model.config.vocab_size];
    for (pos, &tok) in prompt_tokens.iter().enumerate() {
        last_logits = if let Some(engine) = gpu {
            pollster::block_on(model.forward_one_token_gpu(tok, pos, &mut cache, engine))
                .map_err(|err| err.to_string())?
        } else {
            model.forward_one_token(tok, pos, &mut cache)
        };
    }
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

    let mut generated_ids = Vec::with_capacity(params.tokens);
    let mut samples = Vec::with_capacity(params.tokens);
    if params.tokens > 0 {
        on_chunk(&first_sample.telemetry.text);
        generated_ids.push(first_sample.token_id);
        samples.push(first_sample.telemetry);
    }

    let decode_start = Instant::now();
    for step in 1..params.tokens {
        let prev_tok = *generated_ids.last().unwrap_or(&0);
        let pos = prompt_tokens.len() + step - 1;
        last_logits = if let Some(engine) = gpu {
            pollster::block_on(model.forward_one_token_gpu(prev_tok, pos, &mut cache, engine))
                .map_err(|err| err.to_string())?
        } else {
            model.forward_one_token(prev_tok, pos, &mut cache)
        };
        let sampled = sample_with_telemetry(
            &last_logits,
            params.temperature,
            params.top_k,
            params.top_p,
            &mut rng,
            &decode_one,
        );
        on_chunk(&sampled.telemetry.text);
        generated_ids.push(sampled.token_id);
        samples.push(sampled.telemetry);
    }
    let decode_elapsed_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
    let total_elapsed_secs = prefill_start.elapsed().as_secs_f64().max(1e-6);
    let decode_steps = generated_ids.len().saturating_sub(1);
    let tpot_ms = if decode_steps > 0 {
        decode_elapsed_ms / decode_steps as f64
    } else {
        0.0
    };
    let tok_per_sec = generated_ids.len() as f64 / total_elapsed_secs;
    let text = if let Some(ref bpe_tok) = bpe {
        let mut full = prompt_tokens.clone();
        full.extend_from_slice(&generated_ids);
        bpe_tok.decode(&full)
    } else {
        let mut full = prompt_tokens.clone();
        full.extend_from_slice(&generated_ids);
        byte_tok.decode(&full)
    };

    Ok(SequenceRunOutcome {
        text,
        token_ids: generated_ids,
        prefill_logits,
        ttft_ms,
        tpot_ms,
        tok_per_sec,
        samples,
    })
}

fn run_generation(launch: GenerationLaunch, tx: mpsc::Sender<UiEvent>) {
    let result = (|| -> Result<(), String> {
        let ckpt = CheckpointManager::load(&launch.checkpoint).map_err(|e| e.to_string())?;
        let mut model = TransformerLm::new(ckpt.config);
        model.load_weights(&ckpt.weights);

        let gpu_opt = match pollster::block_on(WgpuEngine::new()) {
            Ok(mut engine) => {
                engine.custom_kernels = launch.custom;
                engine.compare_kernels = launch.custom;
                Some(engine)
            }
            Err(err) => {
                if launch.custom {
                    return Err(format!("Custom WGSL inference requires a GPU: {err}"));
                }
                None
            }
        };

        let _ = tx.send(UiEvent::Generation(format!(
            "=== Generation ({}, tile {}x{}, seed {}) ===\n{}",
            gpu_opt
                .as_ref()
                .map(|g| format!(
                    "{} ({})",
                    g.adapter_info.name,
                    if launch.custom { "custom WGSL" } else { "WGPU" }
                ))
                .unwrap_or_else(|| "CPU SIMD KV-cache".into()),
            launch.attention_tile,
            launch.attention_tile,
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
        let outcome = execute_model_generation(&model, &params, gpu_opt.as_ref(), |chunk| {
            let _ = tx.send(UiEvent::Generation(chunk.to_string()));
        })?;

        let _ = tx.send(UiEvent::Generation(format!(
            "\n\n[TTFT {:.1} ms | TPOT {:.2} ms/tok | {:.1} tok/s]\n",
            outcome.ttft_ms, outcome.tpot_ms, outcome.tok_per_sec
        )));
        let _ = tx.send(UiEvent::TokenSamples(outcome.samples));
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

        let (label_a, label_b, outcome_a, outcome_b) = if launch.mode == "checkpoint_a_vs_b" {
            let path_b = launch
                .checkpoint_b
                .as_ref()
                .ok_or_else(|| "Select Checkpoint B for A/B comparison".to_string())?;
            let ckpt_b = CheckpointManager::load(path_b).map_err(|e| e.to_string())?;
            let mut model_b = TransformerLm::new(ckpt_b.config);
            model_b.load_weights(&ckpt_b.weights);
            let gpu_opt = pollster::block_on(WgpuEngine::new()).ok();
            let out_a = execute_model_generation(&model_a, &params, gpu_opt.as_ref(), |_| {})?;
            let out_b = execute_model_generation(&model_b, &params, gpu_opt.as_ref(), |_| {})?;
            (
                format!("Ckpt A (step {})", ckpt_a.step),
                format!("Ckpt B (step {})", ckpt_b.step),
                out_a,
                out_b,
            )
        } else {
            let gpu_standard = pollster::block_on(WgpuEngine::new()).ok();
            let gpu_custom = pollster::block_on(WgpuEngine::new()).ok().map(|mut eng| {
                eng.custom_kernels = true;
                eng.compare_kernels = false;
                eng
            });
            let mut tile_note_a = String::new();
            let mut tile_note_b = String::new();
            if let Some(ref gpu) = gpu_standard {
                let seq = 16usize;
                let dim = model_a.config.d_model / model_a.config.num_heads.max(1);
                let q = vec![0.05f32; seq * dim.max(4)];
                let k = vec![0.04f32; seq * dim.max(4)];
                let t16 = Instant::now();
                let _ = pollster::block_on(portable_kernels::flash_attention_scores_tiled(
                    gpu,
                    &q,
                    &k,
                    seq,
                    dim.max(4),
                    16,
                ));
                tile_note_a = format!(
                    " (tile 16x16 {:.2} ms)",
                    t16.elapsed().as_secs_f64() * 1000.0
                );
                let t32 = Instant::now();
                let _ = pollster::block_on(portable_kernels::flash_attention_scores_tiled(
                    gpu,
                    &q,
                    &k,
                    seq,
                    dim.max(4),
                    32,
                ));
                tile_note_b = format!(
                    " (tile 32x32 {:.2} ms)",
                    t32.elapsed().as_secs_f64() * 1000.0
                );
            }
            let out_a = execute_model_generation(&model_a, &params, gpu_standard.as_ref(), |_| {})?;
            let out_b = execute_model_generation(&model_a, &params, gpu_custom.as_ref(), |_| {})?;
            (
                format!("Standard KV{tile_note_a}"),
                format!("Custom WGSL{tile_note_b}"),
                out_a,
                out_b,
            )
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
            let _ = tx.send(UiEvent::ArenaReport(Box::new(report)));
        }
        Err(error) => {
            let _ = tx.send(UiEvent::Error(format!("A/B Arena: {error}")));
        }
    }
    let _ = tx.send(UiEvent::GenerationFinished);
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
}
