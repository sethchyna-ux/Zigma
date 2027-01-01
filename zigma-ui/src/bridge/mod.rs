mod agent;
mod checkpoints;
mod datasets;
mod image_lora;
pub mod image_scratch;
mod image_workflow;
pub(crate) use image_workflow::{build_draft_launch, stage_image_to_lora_dataset};
mod inference;
mod paths;
pub(crate) use paths::workspace_root;
mod probes;
mod security_probes;
mod terminal;
mod terminal_vt;
#[cfg(test)]
mod tests;
mod training;
pub mod tunnel;
mod voice;
mod worker_host;

pub use agent::ZIGMA_MCP_TOOL_COUNT;
#[allow(unused_imports)]
pub use probes::format_adapter_summary;
pub use voice::{VoiceTranscribeFileRequest, VoiceTurnRequest};

use crate::state::{
    checkpoint_dir_signature, ArenaComparisonReport, AttachedProcess, CheckpointInfo,
    DiscoveredRun, TokenSampleTelemetry,
};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::process::Child;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;
use zigma_core::compute::SplitMode;
use zigma_core::db::{MetricPoint, SecurityAuditRow, ZirconDb};
use zigma_core::training::{is_pid_alive, TelemetryRecord};

#[derive(Debug, Clone)]
pub struct TrainingLaunch {
    pub training_mode: String,
    pub model_size: String,
    pub backend: String,
    pub boundary_dtype: String,
    pub learning_rate: f64,
    pub grad_clip: f64,
    pub allow_resume_overrides: bool,
    pub tokenizer: String,
    pub tokenizer_path: Option<PathBuf>,
    pub denoise_mode: String,
    pub denoise_mask_ratio: f64,
    pub patch_layout: String,
    pub denoise_swap_prob: f64,
    pub denoise_drop_prob: f64,
    pub denoise_typo_prob: f64,
    pub denoise_latent_sigma: f64,
    pub denoise_latent_dropout: f64,
    pub patch_stride: usize,
    pub patch_utf8_safe: bool,
    pub data: Option<PathBuf>,
    pub execution_plan: Option<PathBuf>,
    pub lora_patches: Option<PathBuf>,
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
    pub vision_data: Option<PathBuf>,
    pub val_vision_data: Option<PathBuf>,
    pub vision_checkpoint: Option<PathBuf>,
    pub clip_vision_model: Option<PathBuf>,
    pub freeze_llm: bool,
    pub vision_lr: Option<f64>,
    pub llm_lr: Option<f64>,
    pub vision_image_size: usize,
    pub vision_patch_size: usize,
    pub vision_dim: usize,
    pub vision_layers: usize,
    pub vision_heads: usize,
    pub gradient_checkpointing: String,
    pub amp: String,
    pub worker_backend: String,
}

#[derive(Debug, Clone)]
pub struct ImageLoraLaunch {
    pub is_video: bool,
    pub motion_module_path: Option<PathBuf>,
    pub video_train_target: String,
    pub num_frames: usize,
    pub frame_stride: usize,
    pub model_path: PathBuf,
    pub image_dir: PathBuf,
    pub output_path: PathBuf,
    pub default_caption: String,
    pub resolution: usize,
    pub micro_batches: usize,
    pub steps: usize,
    pub learning_rate: f64,
    pub grad_clip_norm: f64,
    pub warmup_steps: usize,
    pub rank: usize,
    pub alpha: f32,
    pub min_snr_gamma: Option<f64>,
    pub base_storage_f16: bool,
    pub allow_cuda_sdxl: bool,
    pub preview_interval: usize,
    pub preview_prompt: Option<String>,
    pub worker_endpoint: Option<String>,
    pub seed: u64,
}

#[derive(Debug, Clone)]
pub struct GenerationLaunch {
    pub checkpoint: PathBuf,
    pub tokenizer_path: Option<PathBuf>,
    pub image_path: Option<PathBuf>,
    pub vision_checkpoint: Option<PathBuf>,
    pub prompt: String,
    pub tokens: usize,
    pub custom: bool,
    pub compare_kernels: bool,
    pub kernel_tile: u32,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
    pub stop_sequence: Option<String>,
    pub worker_endpoint: Option<String>,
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
    pub repeat_penalty: f32,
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
    PollWorkerStats(String),
    ProbeClusterNode {
        endpoint: String,
    },
    StartWorkerHost {
        listen: String,
    },
    StopWorkerHost,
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
    ImportDataset {
        source: PathBuf,
        catalog_dir: PathBuf,
        label: String,
        tokenizer_strategy: String,
        tokenizer_path: Option<PathBuf>,
    },
    TokenizeDataset {
        input: PathBuf,
        output: PathBuf,
        tokenizer_path: Option<PathBuf>,
        vocab_size: usize,
        worker_endpoint: Option<String>,
    },
    TrainTokenizer {
        input: PathBuf,
        output: PathBuf,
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
    ClearDiffusionCache,
    ClearInferenceCache,
    LoadImageHistory,
    StartImageLoraTraining(Box<ImageLoraLaunch>),
    CancelImageLoraTraining,
    StartScratchDitTrain(Box<image_scratch::ScratchDitTrainLaunch>),
    StopScratchDitTrain,
    GenerateScratchDitImage(Box<image_scratch::ScratchDitGenLaunch>),
    SendAgentMessage(Box<AgentTurnLaunch>),
    CancelAgentTurn,
    RunAgentWatchdog {
        request_id: u64,
        active_run_id: Option<String>,
        worker_endpoint: Option<String>,
    },
    RunApprovedAgentAction {
        turn_id: u64,
        action: zigma_core::agent::AgentAction,
    },
    DiscoverMcpTools {
        turn_id: u64,
    },
    ExecuteApprovedMcpCall {
        approval_id: u64,
        turn_id: u64,
        server_name: String,
        tool_id: String,
        arguments_json: String,
    },
    RateAgentEpisode {
        episode_id: String,
        positive: bool,
    },
    ExportAgentSftDataset,
    LoadDbScheduledTasks,
    SeedDefaultScheduledTasks,
    ToggleDbScheduledTask {
        task_id: String,
        enabled: bool,
    },
    RunDbScheduledTaskNow {
        task_id: String,
    },
    UpdateScheduledTaskWindow {
        task_id: String,
        start_hour: u8,
        end_hour: u8,
        poll_minutes: u16,
    },
    InspectLatestFlightRecord {
        task_id: Option<String>,
    },
    InspectCheckpointForExport(PathBuf),
    ExportCheckpointToModel(Box<zigma_core::inference::model_exporter::ModelExportRequest>),
    LoadLatestDbRun {
        preset: String,
    },
    ProbeVoiceEnv,
    DownloadWhisperModel(PathBuf),
    VoiceStartRecording {
        mic_index: usize,
    },
    VoiceSubmitTurn(Box<VoiceTurnRequest>),
    VoiceSpeakOnly {
        text: String,
        tts_backend: crate::voice_state::VoiceTtsBackend,
        tts_worker_endpoint: String,
        voice: String,
        rate_wpm: u32,
        speed: f32,
        exaggeration: f32,
        cfg_weight: f32,
        reference_wav: Option<PathBuf>,
        reference_text: String,
        export_path: Option<PathBuf>,
    },
    VoiceStopReferenceRecording(PathBuf),
    VoiceTranscribeFile(Box<VoiceTranscribeFileRequest>),
    VoicePlayAudio(PathBuf),
    VoiceStopAudio,
}

#[derive(Debug, Clone)]
pub struct ImageWorkflowLaunch {
    pub workflow_mode: String,
    pub prompt: String,
    pub negative_prompt: String,
    pub model_path: String,
    pub ltx_t5_path: Option<PathBuf>,
    pub ltx_vae_path: Option<PathBuf>,
    pub ltx_stg_scale: f64,
    pub motion_module_path: Option<PathBuf>,
    pub i2v_source_image_path: Option<PathBuf>,
    pub lora_path: Option<String>,
    pub lora_scale: f32,
    pub extra_loras: Vec<(PathBuf, f32)>,
    pub init_image_path: Option<PathBuf>,
    pub inpaint_mask: Option<(u32, u32, Vec<u8>)>,
    pub control_image_path: Option<PathBuf>,
    pub control_mode: String,
    pub control_strength: f32,
    pub denoise: f32,
    pub temperature: f32,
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
    pub node_digests: std::collections::HashMap<usize, String>,
    pub is_draft: bool,
}

#[derive(Debug, Clone)]
pub struct AgentTurnLaunch {
    pub turn_id: u64,
    pub backend_mode: String,
    pub local_model_path: String,
    pub local_tokenizer_path: Option<PathBuf>,
    pub remote_node_endpoint: String,
    pub remote_model_name: String,
    pub api_base_url: String,
    pub api_model: String,
    pub api_key: String,
    pub system_prompt: String,
    pub history: Vec<crate::agent_state::AgentMessage>,
    pub tools_enabled: bool,
    pub auto_learn: bool,
    pub temperature: f32,
    pub max_tokens: usize,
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
    TerminalAltScreen(Option<Vec<String>>),
    TerminalProcessFinished {
        exit_code: Option<i32>,
    },
    TerminalCwdChanged(PathBuf),
    Fingerprint {
        path: PathBuf,
        hash: String,
    },
    TrainingLine(String),
    TrainingFinished(String),
    Generation(String),
    TokenSamples(Vec<TokenSampleTelemetry>),
    GenerationFinished,
    ModelCacheCleared(String),
    ArenaReport(Box<ArenaComparisonReport>),
    Planner {
        report: String,
        plan: Box<Option<zigma_core::compute::MultiGpuExecutionPlan>>,
        source_path: Option<PathBuf>,
    },
    Security(String),
    SecurityAudits(Vec<SecurityAuditRow>),
    KernelReport(String),
    ClusterNodeProbed {
        endpoint: String,
        online: bool,
        node_id: String,
        backend: String,
        session_active: bool,
        step: u64,
        rtt_ms: Option<f64>,
        detail: String,
        vram_bytes: u64,
        vram_used_bytes: u64,
        gpu_arch: String,
        supports_native_bf16: bool,
        ram_total_bytes: u64,
    },
    WorkerHostStatus(String),
    WorkerStats {
        endpoint: String,
        snapshot: Option<WorkerStatsSnapshot>,
    },
    ImageNodeProgress {
        node_id: Option<usize>,
        step: usize,
        total_steps: usize,
        ms_per_step: f64,
        status: String,
        expanded_prompt: Option<String>,
        preview_png: Option<Vec<u8>>,
    },
    ImageNodeLifecycle {
        node_id: usize,
        state: crate::image_graph::NodeLifecycleState,
        elapsed_ms: Option<f64>,
    },
    ImageCacheTelemetry {
        hits: u64,
        misses: u64,
        used_bytes: usize,
        entries: usize,
    },
    ImageWorkflowFinished {
        row: Box<zigma_core::db::ImageGenerationRow>,
        png_bytes: Vec<u8>,
        video_frames_png: Vec<Vec<u8>>,
        node_timings: Vec<(usize, f64)>,
        batch_done: bool,
    },
    ImageHistoryLoaded(Vec<zigma_core::db::ImageGenerationRow>),
    ImageLoraProgress {
        step: usize,
        total_steps: usize,
        loss: Option<f32>,
        lr: Option<f64>,
        status: String,
        preview_png: Option<Vec<u8>>,
        preview_step: Option<usize>,
    },
    ImageLoraFinished {
        output_path: String,
        steps_completed: usize,
        final_loss: f32,
        lora_layers: usize,
        device_label: String,
    },
    ImageLoraError(String),
    ImageLoraHistoryLoaded(Vec<[f64; 2]>),
    ScratchDitFinished {
        final_loss: f32,
        best_val_loss: Option<f32>,
        checkpoint: PathBuf,
    },
    ScratchDitImageReady {
        path: PathBuf,
        png_bytes: Vec<u8>,
    },
    ScratchDitError(String),
    AgentToken {
        turn_id: u64,
        piece: String,
    },
    AgentStatus {
        turn_id: u64,
        status: String,
    },
    AgentToolEvent {
        turn_id: u64,
        tool_name: String,
        result: String,
        is_error: bool,
    },
    McpApprovalRequested(Box<crate::agent_state::PendingMcpApproval>),
    McpCallFinished {
        approval_id: u64,
        turn_id: u64,
        tool_id: String,
        result: String,
        is_error: bool,
    },
    AgentPushToImageStudio {
        prompt: String,
        negative_prompt: Option<String>,
        mode: String,
    },
    AgentControlTraining {
        action: String,
    },
    AgentSetTrainingField {
        field: String,
        value: String,
    },
    AgentNavigate {
        view: String,
    },
    AgentInvokeAction {
        action: String,
        params: serde_json::Value,
    },
    AgentSetUiField {
        section: String,
        field: String,
        value: serde_json::Value,
    },
    AgentSchedulesUpdated,
    DbScheduledTasksLoaded {
        tasks: Vec<zigma_core::db::ScheduledTaskRow>,
        flight_record: Option<crate::agent_state::FlightRecordOutcomeSummary>,
        note: Option<String>,
    },
    DbScheduledTaskRunFinished {
        summary: Box<zigma_core::scheduler::TaskExecutionSummary>,
        tasks: Vec<zigma_core::db::ScheduledTaskRow>,
        flight_record: Option<crate::agent_state::FlightRecordOutcomeSummary>,
    },
    DbFlightRecordInspected {
        flight_record: Option<crate::agent_state::FlightRecordOutcomeSummary>,
        note: Option<String>,
    },
    AgentTurnFinished {
        turn_id: u64,
        final_text: String,
        episode_id: Option<String>,
    },
    AgentLearningUpdated {
        stats: zigma_core::agent::ContinuousLearningStats,
        note: Option<String>,
    },
    AgentWatchdogReport {
        request_id: u64,
        context_markdown: String,
        alerts: Vec<zigma_core::agent::WatchdogAlert>,
    },
    AgentError {
        turn_id: u64,
        message: String,
    },
    ModelExportPreview(Box<zigma_core::inference::model_exporter::CheckpointExportPreview>),
    ModelExportFinished(Box<zigma_core::inference::model_exporter::ModelExportSummary>),
    ModelExportError(String),
    VoiceEnvProbed {
        ffmpeg_available: bool,
        whisper_available: bool,
        mic_devices: Vec<crate::voice_state::AudioInputDevice>,
        voices: Vec<String>,
        detected_whisper_model: Option<PathBuf>,
    },
    VoiceWhisperDownloaded(PathBuf),
    VoiceRecordingStarted(PathBuf),
    VoiceUserTurn {
        text: String,
        audio_path: Option<PathBuf>,
        waveform: Vec<f32>,
        duration_secs: f32,
        stt_ms: f64,
    },
    VoiceLlmToken(String),
    VoiceAssistantTurn {
        text: String,
        audio_path: Option<PathBuf>,
        waveform: Vec<f32>,
        duration_secs: f32,
        meta: String,
    },
    VoiceTtsReady {
        text: String,
        audio_path: PathBuf,
        waveform: Vec<f32>,
        duration_secs: f32,
        tts_ms: f64,
    },
    VoiceReferenceReady {
        wav_path: PathBuf,
        waveform: Vec<f32>,
        duration_secs: f32,
    },
    VoiceTranscribeFinished {
        output_path: PathBuf,
        segments: usize,
        preview: String,
    },
    VoicePlaybackStarted,
    VoicePlaybackFinished,
    VoiceStatus(String),
    VoiceError(String),
    Error(String),
}

pub struct TerminalChildProcess {
    pub(super) child: Child,
    pub(super) stdin: Option<Box<dyn std::io::Write + Send>>,
    pub(super) is_pty: bool,
}

struct BridgeContext {
    tx: mpsc::Sender<UiEvent>,
    child_slot: Arc<Mutex<Option<Child>>>,
    terminal_slot: Arc<Mutex<Option<TerminalChildProcess>>>,
    attached_slot: Arc<Mutex<Option<AttachedProcess>>>,
    checkpoint_watch: Arc<Mutex<(PathBuf, bool, u64)>>,
    image_cancel: Arc<Mutex<Arc<AtomicBool>>>,
    pending_image_cancels: Arc<Mutex<VecDeque<Arc<AtomicBool>>>>,
    lora_cancel: Arc<AtomicBool>,
    scratch_dit_cancel: Arc<Mutex<Arc<AtomicBool>>>,
    pending_scratch_cancels: Arc<Mutex<VecDeque<Arc<AtomicBool>>>>,
    agent_cancel: Arc<AtomicBool>,
    voice_record_slot: Arc<Mutex<Option<Child>>>,
    voice_play_slot: Arc<Mutex<Option<Child>>>,
}

pub struct Bridge {
    commands: mpsc::Sender<BridgeCommand>,
    events: mpsc::Receiver<UiEvent>,
    child_slot: Arc<Mutex<Option<Child>>>,
    terminal_slot: Arc<Mutex<Option<TerminalChildProcess>>>,
    voice_record_slot: Arc<Mutex<Option<Child>>>,
    voice_play_slot: Arc<Mutex<Option<Child>>>,
    shutdown_flag: Arc<AtomicBool>,
    image_cancel: Arc<Mutex<Arc<AtomicBool>>>,
    pending_image_cancels: Arc<Mutex<VecDeque<Arc<AtomicBool>>>>,
    lora_cancel: Arc<AtomicBool>,
    scratch_dit_cancel: Arc<Mutex<Arc<AtomicBool>>>,
    pending_scratch_cancels: Arc<Mutex<VecDeque<Arc<AtomicBool>>>>,
    agent_cancel: Arc<AtomicBool>,
}

impl Bridge {
    pub fn new() -> Self {
        let (commands, command_rx) = mpsc::channel();
        let (event_tx, events) = mpsc::channel();
        let child: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
        let terminal_proc: Arc<Mutex<Option<TerminalChildProcess>>> = Arc::new(Mutex::new(None));
        let attached: Arc<Mutex<Option<AttachedProcess>>> = Arc::new(Mutex::new(None));
        let checkpoint_watch = Arc::new(Mutex::new((PathBuf::from("./checkpoints"), true, 0u64)));
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let image_cancel = Arc::new(Mutex::new(Arc::new(AtomicBool::new(false))));
        let pending_image_cancels = Arc::new(Mutex::new(VecDeque::new()));
        let lora_cancel = Arc::new(AtomicBool::new(false));
        let scratch_dit_cancel = Arc::new(Mutex::new(Arc::new(AtomicBool::new(false))));
        let pending_scratch_cancels = Arc::new(Mutex::new(VecDeque::new()));
        let agent_cancel = Arc::new(AtomicBool::new(false));
        let voice_record_slot: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
        let voice_play_slot: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));

        let watcher_tx = event_tx.clone();
        let watcher_attached = Arc::clone(&attached);
        let watcher_ckpt = Arc::clone(&checkpoint_watch);
        let watcher_shutdown = Arc::clone(&shutdown_flag);
        if let Err(err) = thread::Builder::new()
            .name("zircon-watcher".into())
            .spawn(move || watcher_loop(watcher_tx, watcher_attached, watcher_ckpt, watcher_shutdown))
        {
            let _ = event_tx.send(UiEvent::Error(format!("watcher thread failed: {err}")));
        }

        let cmd_tx = event_tx.clone();
        let child_clone = Arc::clone(&child);
        let term_clone = Arc::clone(&terminal_proc);
        let attached_clone = Arc::clone(&attached);
        let watch_clone = Arc::clone(&checkpoint_watch);
        let cancel_clone = Arc::clone(&image_cancel);
        let pending_img_clone = Arc::clone(&pending_image_cancels);
        let lora_cancel_clone = Arc::clone(&lora_cancel);
        let scratch_dit_cancel_clone = Arc::clone(&scratch_dit_cancel);
        let pending_scratch_clone = Arc::clone(&pending_scratch_cancels);
        let agent_cancel_clone = Arc::clone(&agent_cancel);
        let voice_rec_clone = Arc::clone(&voice_record_slot);
        let voice_play_clone = Arc::clone(&voice_play_slot);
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
                        pending_image_cancels: Arc::clone(&pending_img_clone),
                        lora_cancel: Arc::clone(&lora_cancel_clone),
                        scratch_dit_cancel: Arc::clone(&scratch_dit_cancel_clone),
                        pending_scratch_cancels: Arc::clone(&pending_scratch_clone),
                        agent_cancel: Arc::clone(&agent_cancel_clone),
                        voice_record_slot: Arc::clone(&voice_rec_clone),
                        voice_play_slot: Arc::clone(&voice_play_clone),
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
            child_slot: child,
            terminal_slot: terminal_proc,
            voice_record_slot,
            voice_play_slot,
            shutdown_flag,
            image_cancel,
            pending_image_cancels,
            lora_cancel,
            scratch_dit_cancel,
            pending_scratch_cancels,
            agent_cancel,
        }
    }

    /// Gracefully terminates all background workers, child CLI/terminal/voice processes,
    /// and the in-app worker host on application exit.
    pub fn shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::SeqCst);
        self.lora_cancel.store(true, Ordering::SeqCst);
        self.agent_cancel.store(true, Ordering::SeqCst);
        if let Ok(guard) = self.image_cancel.lock() {
            guard.store(true, Ordering::SeqCst);
        }
        if let Ok(guard) = self.scratch_dit_cancel.lock() {
            guard.store(true, Ordering::SeqCst);
        }
        if let Ok(mut slot) = self.child_slot.lock() {
            if let Some(mut child) = slot.take() {
                training::request_graceful_pause(&mut child);
                let deadline = std::time::Instant::now() + Duration::from_millis(800);
                let mut exited = false;
                while std::time::Instant::now() < deadline {
                    if matches!(child.try_wait(), Ok(Some(_))) {
                        exited = true;
                        break;
                    }
                    thread::sleep(Duration::from_millis(25));
                }
                if !exited {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        }
        if let Ok(mut slot) = self.terminal_slot.lock() {
            if let Some(mut proc) = slot.take() {
                let _ = proc.child.kill();
                let _ = proc.child.wait();
            }
        }
        for child_slot in [&self.voice_record_slot, &self.voice_play_slot] {
            if let Ok(mut slot) = child_slot.lock() {
                if let Some(mut child) = slot.take() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        }
        worker_host::stop_blocking();
    }

    pub fn send(&self, command: BridgeCommand) {
        if matches!(command, BridgeCommand::CancelImageWorkflow) {
            let guard = match self.image_cancel.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.store(true, Ordering::SeqCst);
            return;
        }
        if matches!(command, BridgeCommand::QueueImageWorkflow(_)) {
            // Allocate the new run's cancel token synchronously on `send()` so any subsequent
            // `CancelImageWorkflow` cancels it immediately even while still queued in `commands`.
            let fresh = Arc::new(AtomicBool::new(false));
            {
                let mut guard = match self.image_cancel.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                guard.store(true, Ordering::SeqCst);
                *guard = Arc::clone(&fresh);
            }
            {
                let mut pending = match self.pending_image_cancels.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                pending.push_back(fresh);
            }
            let _ = self.commands.send(command);
            return;
        }
        if matches!(command, BridgeCommand::CancelImageLoraTraining) {
            self.lora_cancel.store(true, Ordering::SeqCst);
            return;
        }
        if matches!(command, BridgeCommand::StopScratchDitTrain) {
            let guard = match self.scratch_dit_cancel.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.store(true, Ordering::SeqCst);
            return;
        }
        if matches!(command, BridgeCommand::StartScratchDitTrain(_)) {
            let fresh = Arc::new(AtomicBool::new(false));
            {
                let mut guard = match self.scratch_dit_cancel.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                guard.store(true, Ordering::SeqCst);
                *guard = Arc::clone(&fresh);
            }
            {
                let mut pending = match self.pending_scratch_cancels.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                pending.push_back(fresh);
            }
            let _ = self.commands.send(command);
            return;
        }
        if matches!(command, BridgeCommand::CancelAgentTurn) {
            self.agent_cancel.store(true, Ordering::SeqCst);
            return;
        }
        let _ = self.commands.send(command);
    }

    pub fn drain(&self) -> Vec<UiEvent> {
        self.events.try_iter().collect()
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn watcher_loop(
    tx: mpsc::Sender<UiEvent>,
    attached_slot: Arc<Mutex<Option<AttachedProcess>>>,
    checkpoint_watch: Arc<Mutex<(PathBuf, bool, u64)>>,
    shutdown_flag: Arc<AtomicBool>,
) {
    let persistent_db = ZirconDb::open_default().ok();
    let mut tick = 0u64;
    let mut last_runs: Option<Vec<DiscoveredRun>> = None;
    let mut last_has_alive = false;
    while !shutdown_flag.load(Ordering::SeqCst) {
        let has_attached = attached_slot
            .lock()
            .ok()
            .is_some_and(|guard| guard.is_some());

        // Poll every 1s when a run is attached or alive; throttle to every 5s when idle
        // to avoid scanning `.zigma/runs` and SQLite continuously while nothing is running.
        if has_attached || last_has_alive || tick.is_multiple_of(5) {
            let runs = training::scan_all_external_runs(persistent_db.as_ref());
            last_has_alive = runs.iter().any(|r| r.is_alive);
            if last_runs.as_ref() != Some(&runs) {
                last_runs = Some(runs.clone());
                let _ = tx.send(UiEvent::ExternalRunsUpdated(runs));
            }
        }

        if let Ok(mut guard) = attached_slot.lock() {
            let mut should_detach = false;
            if let Some(ref mut proc_state) = *guard {
                if !training::poll_attached_run_db(proc_state, persistent_db.as_ref(), &tx) {
                    training::tail_attached_run(proc_state, &tx);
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
                    if let Ok(items) = checkpoints::scan_checkpoints(&dir) {
                        let _ = tx.send(UiEvent::Checkpoints(items));
                    }
                }
            }
        }

        // Tick the SQLite SchedulerRunner automatically every 15s (plus shortly after startup)
        // so Maintenance Windows and recurring governance/eval jobs fire without manual clicks.
        if tick == 3 || (tick > 3 && tick.is_multiple_of(15)) {
            agent::tick_db_scheduler_if_due(&tx);
        }

        tick = tick.wrapping_add(1);
        thread::sleep(Duration::from_millis(1000));
    }
}

fn handle_command(command: BridgeCommand, ctx: BridgeContext) {
    let tx = ctx.tx;
    match command {
        BridgeCommand::ProbeHardware => probes::handle_probe_hardware(tx),
        BridgeCommand::ProbeNode(endpoint) => probes::handle_probe_node(endpoint, tx),
        BridgeCommand::PollWorkerStats(endpoint) => probes::handle_poll_worker_stats(endpoint, tx),
        BridgeCommand::ProbeClusterNode { endpoint } => {
            probes::handle_probe_cluster_node(endpoint, tx)
        }
        BridgeCommand::StartWorkerHost { listen } => worker_host::start(listen, tx),
        BridgeCommand::StopWorkerHost => worker_host::stop(tx),
        BridgeCommand::ScanExternalRuns => {
            let db = ZirconDb::open_default().ok();
            let _ = tx.send(UiEvent::ExternalRunsUpdated(
                training::scan_all_external_runs(db.as_ref()),
            ));
        }
        BridgeCommand::AttachExternalRun(run) => {
            training::handle_attach_external_run(run, &ctx.attached_slot, &tx);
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
            if let Err(err) = training::signal_external_pause(pid) {
                let _ = tx.send(UiEvent::Error(format!("pause PID {pid}: {err}")));
            }
        }
        BridgeCommand::KillAllCliRuns => {
            training::handle_kill_all_cli_runs(&ctx.child_slot, &ctx.attached_slot, &tx);
        }
        BridgeCommand::FlushStaleRuns => {
            training::handle_flush_stale_runs(&ctx.attached_slot, &tx);
        }
        BridgeCommand::SetCheckpointWatchDir { dir, auto_watch } => {
            if let Ok(mut guard) = ctx.checkpoint_watch.lock() {
                *guard = (dir.clone(), auto_watch, u64::MAX);
            }
            if dir.is_dir() {
                if let Ok(items) = checkpoints::scan_checkpoints(&dir) {
                    let _ = tx.send(UiEvent::Checkpoints(items));
                }
            }
        }
        BridgeCommand::ScanCheckpoints(dir) => match checkpoints::scan_checkpoints(&dir) {
            Ok(items) => {
                let _ = tx.send(UiEvent::Checkpoints(items));
            }
            Err(error) => {
                let _ = tx.send(UiEvent::Error(format!("checkpoint scan: {error}")));
            }
        },
        BridgeCommand::DeleteCheckpoint { dir, checkpoint } => {
            match checkpoints::delete_checkpoint(&dir, &checkpoint) {
                Ok(()) => match checkpoints::scan_checkpoints(&dir) {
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
        BridgeCommand::Fingerprint(path) => match paths::fingerprint(&path) {
            Ok(hash) => {
                let _ = tx.send(UiEvent::Fingerprint { path, hash });
            }
            Err(error) => {
                let _ = tx.send(UiEvent::Error(format!("dataset fingerprint: {error}")));
            }
        },
        BridgeCommand::StartTraining {
            launch,
            preflight_gate,
        } => {
            training::handle_start_training(launch, preflight_gate, tx, ctx.child_slot);
        }
        BridgeCommand::PauseTraining => {
            if let Ok(mut slot) = ctx.child_slot.lock() {
                if let Some(child) = slot.as_mut() {
                    training::request_graceful_pause(child);
                }
            }
        }
        BridgeCommand::Generate(launch) => inference::run_generation(launch, tx),
        BridgeCommand::RunArenaComparison(launch) => inference::run_arena_comparison(launch, tx),
        BridgeCommand::Plan(plan_req) => training::run_planner(*plan_req, tx),
        BridgeCommand::ScanSecrets(path) => security_probes::handle_scan_secrets(path, tx),
        BridgeCommand::ScanSecretText(text) => security_probes::scan_secret_text(text, tx),
        BridgeCommand::RedactPii { text, tenant } => {
            security_probes::redact_pii_text(text, tenant, tx)
        }
        BridgeCommand::ApplyLaplaceDp {
            tenant,
            vector,
            epsilon,
            sensitivity,
        } => security_probes::apply_laplace_dp(tenant, vector, epsilon, sensitivity, tx),
        BridgeCommand::ResetDpBudget { tenant } => security_probes::reset_dp_budget(tenant, tx),
        BridgeCommand::VerifySecurityAuditLedger => {
            security_probes::verify_security_audit_ledger(tx)
        }
        BridgeCommand::VerifyAuditSignature {
            payload,
            key,
            signature,
        } => checkpoints::verify_audit_signature(payload, key, signature, tx),
        BridgeCommand::VerifyEnvelope {
            envelope_json,
            key_id,
            key_hex,
        } => checkpoints::verify_envelope(envelope_json, key_id, key_hex, tx),
        BridgeCommand::InspectCheckpoint(path) => checkpoints::inspect_checkpoint(path, tx),
        BridgeCommand::LoadPlan(path) => training::handle_load_plan(path, &tx),
        BridgeCommand::SavePlan { path, plan } => training::handle_save_plan(path, plan, &tx),
        BridgeCommand::RunCubeclProbe => probes::run_cubecl_probe(tx),
        BridgeCommand::RunKernelProbe => probes::run_kernel_probe(tx),
        BridgeCommand::RunDeterministicSuite => probes::run_deterministic_suite(tx),
        BridgeCommand::ScanDatasets(dir) => datasets::handle_scan_datasets(dir, &tx),
        BridgeCommand::ImportDataset {
            source,
            catalog_dir,
            label,
            tokenizer_strategy,
            tokenizer_path,
        } => datasets::handle_import_dataset(
            source,
            catalog_dir,
            label,
            tokenizer_strategy,
            tokenizer_path,
            tx,
        ),
        BridgeCommand::TokenizeDataset {
            input,
            output,
            tokenizer_path,
            vocab_size,
            worker_endpoint,
        } => datasets::handle_tokenize_dataset(
            input,
            output,
            tokenizer_path,
            vocab_size,
            worker_endpoint,
            tx,
        ),
        BridgeCommand::TrainTokenizer {
            input,
            output,
            vocab_size,
        } => datasets::handle_train_tokenizer(input, output, vocab_size, tx),
        BridgeCommand::SplitDataset {
            input,
            train_output,
            val_output,
            val_fraction,
        } => datasets::handle_split_dataset(input, train_output, val_output, val_fraction, &tx),
        BridgeCommand::SplitParagraphs {
            input,
            destination,
            val_fraction,
        } => datasets::handle_split_paragraphs(input, destination, val_fraction, &tx),
        BridgeCommand::ExtractJsonl { input, output } => {
            datasets::handle_extract_jsonl(input, output, tx)
        }
        BridgeCommand::ValidateDataset { path, vocab_size } => {
            datasets::handle_validate_dataset(path, vocab_size, &tx)
        }
        BridgeCommand::BuildBpe8kDataset {
            train_input,
            train_output,
            val_input,
            val_output,
            tokenizer_path,
            vocab_size,
        } => datasets::handle_build_bpe_8k_dataset(
            train_input,
            train_output,
            val_input,
            val_output,
            tokenizer_path,
            vocab_size,
            tx,
        ),
        BridgeCommand::RunTerminalCommand { command, cwd } => {
            terminal::run_terminal_command(command, cwd, tx, ctx.terminal_slot);
        }
        BridgeCommand::SendTerminalInput(input) => {
            terminal::handle_send_terminal_input(input, &ctx.terminal_slot);
        }
        BridgeCommand::InterruptTerminalProcess => {
            terminal::handle_interrupt_terminal_process(&ctx.terminal_slot);
        }
        BridgeCommand::LoadImageHistory => {
            if let Ok(db) = ZirconDb::open_default() {
                if let Ok(rows) = db.recent_image_generations(24) {
                    let _ = tx.send(UiEvent::ImageHistoryLoaded(rows));
                }
            }
        }
        BridgeCommand::QueueImageWorkflow(launch) => {
            let fresh_cancel = {
                let mut pending = match ctx.pending_image_cancels.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                pending.pop_front()
            }
            .unwrap_or_else(|| {
                let fresh = Arc::new(AtomicBool::new(false));
                let mut guard = match ctx.image_cancel.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                guard.store(true, Ordering::SeqCst);
                *guard = Arc::clone(&fresh);
                fresh
            });
            if fresh_cancel.load(Ordering::SeqCst) {
                return;
            }
            image_workflow::handle_queue_image_workflow(launch, tx, fresh_cancel);
        }
        BridgeCommand::CancelImageWorkflow => {
            let guard = match ctx.image_cancel.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.store(true, Ordering::SeqCst);
        }
        BridgeCommand::ClearDiffusionCache => {
            let freed_sd = zigma_core::inference::sd_pipeline::clear_sd_model_cache();
            let freed_gguf = zigma_core::inference::gguf_loader::clear_gguf_model_cache();
            let freed_qwen = zigma_core::inference::model_loader::clear_qwen2_model_cache();
            let freed_inf = inference::clear_inference_session_cache();
            let cleared_artifacts = image_workflow::clear_workflow_artifact_cache();
            let stats = image_workflow::workflow_artifact_cache_stats();
            let _ = tx.send(UiEvent::ImageCacheTelemetry {
                hits: stats.hits,
                misses: stats.misses,
                used_bytes: stats.used_bytes,
                entries: stats.entries,
            });
            let mut freed_parts: Vec<&'static str> = Vec::new();
            if freed_sd {
                freed_parts.push("diffusion");
            }
            if freed_gguf {
                freed_parts.push("GGUF LLM");
            }
            if freed_qwen {
                freed_parts.push("Qwen2 LLM");
            }
            if freed_inf {
                freed_parts.push("checkpoint session");
            }
            let msg = if !freed_parts.is_empty() || cleared_artifacts > 0 {
                let models_desc = if freed_parts.is_empty() {
                    "no resident model weights".to_string()
                } else {
                    format!("resident {} weights", freed_parts.join(" + "))
                };
                format!(
                    "Freed {models_desc} and cleared {cleared_artifacts} dirty-hash graph artifact(s)."
                )
            } else {
                "Diffusion, LLM, and graph artifact caches were already empty.".to_string()
            };
            let _ = tx.send(UiEvent::ImageNodeProgress {
                node_id: None,
                step: 0,
                total_steps: 1,
                ms_per_step: 0.0,
                status: msg,
                expanded_prompt: None,
                preview_png: None,
            });
        }
        BridgeCommand::ClearInferenceCache => {
            let freed_gguf = zigma_core::inference::gguf_loader::clear_gguf_model_cache();
            let freed_qwen = zigma_core::inference::model_loader::clear_qwen2_model_cache();
            let freed_inf = inference::clear_inference_session_cache();
            let mut freed_parts: Vec<&'static str> = Vec::new();
            if freed_gguf {
                freed_parts.push("GGUF LLM");
            }
            if freed_qwen {
                freed_parts.push("Qwen2 LLM");
            }
            if freed_inf {
                freed_parts.push("checkpoint session");
            }
            let msg = if freed_parts.is_empty() {
                "Inference model caches were already empty.".to_string()
            } else {
                format!("Freed cached {} weights from memory.", freed_parts.join(" + "))
            };
            let _ = tx.send(UiEvent::ModelCacheCleared(msg));
        }
        BridgeCommand::StartImageLoraTraining(launch) => {
            image_lora::handle_start_image_lora(launch, tx, ctx.lora_cancel);
        }
        BridgeCommand::CancelImageLoraTraining => {
            ctx.lora_cancel.store(true, Ordering::SeqCst);
        }
        BridgeCommand::StartScratchDitTrain(launch) => {
            let fresh_cancel = {
                let mut pending = match ctx.pending_scratch_cancels.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                pending.pop_front()
            }
            .unwrap_or_else(|| {
                let fresh = Arc::new(AtomicBool::new(false));
                let mut guard = match ctx.scratch_dit_cancel.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                guard.store(true, Ordering::SeqCst);
                *guard = Arc::clone(&fresh);
                fresh
            });
            if fresh_cancel.load(Ordering::SeqCst) {
                return;
            }
            image_scratch::handle_start_scratch_dit(launch, tx, fresh_cancel);
        }
        BridgeCommand::StopScratchDitTrain => {
            let guard = match ctx.scratch_dit_cancel.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.store(true, Ordering::SeqCst);
        }
        BridgeCommand::GenerateScratchDitImage(launch) => {
            image_scratch::handle_generate_scratch_dit(launch, tx);
        }
        BridgeCommand::SendAgentMessage(launch) => {
            agent::handle_send_agent_message(launch, tx, ctx.agent_cancel);
        }
        BridgeCommand::CancelAgentTurn => {
            ctx.agent_cancel.store(true, Ordering::SeqCst);
        }
        BridgeCommand::RunAgentWatchdog {
            request_id,
            active_run_id,
            worker_endpoint,
        } => {
            agent::handle_run_agent_watchdog(request_id, active_run_id, worker_endpoint, tx);
        }
        BridgeCommand::RunApprovedAgentAction { turn_id, action } => {
            agent::handle_run_approved_action(turn_id, action, tx);
        }
        BridgeCommand::DiscoverMcpTools { turn_id } => {
            agent::handle_discover_mcp_tools(turn_id, tx);
        }
        BridgeCommand::ExecuteApprovedMcpCall {
            approval_id,
            turn_id,
            server_name,
            tool_id,
            arguments_json,
        } => {
            agent::handle_execute_approved_mcp_call(
                approval_id,
                turn_id,
                server_name,
                tool_id,
                arguments_json,
                tx,
            );
        }
        BridgeCommand::RateAgentEpisode {
            episode_id,
            positive,
        } => {
            agent::handle_rate_agent_episode(episode_id, positive, tx);
        }
        BridgeCommand::ExportAgentSftDataset => {
            agent::handle_export_agent_sft(tx);
        }
        BridgeCommand::LoadDbScheduledTasks => {
            agent::handle_load_db_scheduled_tasks(tx);
        }
        BridgeCommand::SeedDefaultScheduledTasks => {
            agent::handle_seed_default_scheduled_tasks(tx);
        }
        BridgeCommand::ToggleDbScheduledTask { task_id, enabled } => {
            agent::handle_toggle_db_scheduled_task(task_id, enabled, tx);
        }
        BridgeCommand::RunDbScheduledTaskNow { task_id } => {
            agent::handle_run_db_scheduled_task_now(task_id, tx);
        }
        BridgeCommand::UpdateScheduledTaskWindow {
            task_id,
            start_hour,
            end_hour,
            poll_minutes,
        } => {
            agent::handle_update_scheduled_task_window(
                task_id,
                start_hour,
                end_hour,
                poll_minutes,
                tx,
            );
        }
        BridgeCommand::InspectLatestFlightRecord { task_id } => {
            agent::handle_inspect_latest_flight_record(task_id, tx);
        }
        BridgeCommand::InspectCheckpointForExport(path) => {
            match zigma_core::inference::model_exporter::inspect_checkpoint_for_export(&path) {
                Ok(preview) => {
                    let _ = tx.send(UiEvent::ModelExportPreview(Box::new(preview)));
                }
                Err(err) => {
                    let _ = tx.send(UiEvent::ModelExportError(err));
                }
            }
        }
        BridgeCommand::ExportCheckpointToModel(req) => {
            match zigma_core::inference::model_exporter::export_checkpoint_to_model(&req) {
                Ok(summary) => {
                    let _ = tx.send(UiEvent::ModelExportFinished(Box::new(summary)));
                }
                Err(err) => {
                    let _ = tx.send(UiEvent::ModelExportError(err));
                }
            }
        }
        BridgeCommand::LoadLatestDbRun { preset } => {
            training::handle_load_latest_db_run(preset, &tx);
        }
        BridgeCommand::ProbeVoiceEnv => {
            voice::handle_probe_voice_env(tx);
        }
        BridgeCommand::DownloadWhisperModel(dest) => {
            voice::handle_download_whisper_model(dest, tx);
        }
        BridgeCommand::VoiceStartRecording { mic_index } => {
            voice::handle_start_recording(mic_index, ctx.voice_record_slot, tx);
        }
        BridgeCommand::VoiceSubmitTurn(req) => {
            voice::handle_voice_turn(*req, ctx.voice_record_slot, ctx.voice_play_slot, tx);
        }
        BridgeCommand::VoiceSpeakOnly {
            text,
            tts_backend,
            tts_worker_endpoint,
            voice,
            rate_wpm,
            speed,
            exaggeration,
            cfg_weight,
            reference_wav,
            reference_text,
            export_path,
        } => {
            voice::handle_speak_only(
                text,
                tts_backend,
                tts_worker_endpoint,
                voice,
                rate_wpm,
                speed,
                exaggeration,
                cfg_weight,
                reference_wav,
                reference_text,
                export_path,
                ctx.voice_play_slot,
                tx,
            );
        }
        BridgeCommand::VoiceStopReferenceRecording(wav_path) => {
            voice::handle_stop_reference_recording(wav_path, ctx.voice_record_slot, tx);
        }
        BridgeCommand::VoiceTranscribeFile(req) => {
            voice::handle_transcribe_file(*req, tx);
        }
        BridgeCommand::VoicePlayAudio(wav_path) => {
            voice::handle_play_audio(wav_path, ctx.voice_play_slot, tx);
        }
        BridgeCommand::VoiceStopAudio => {
            voice::handle_stop_audio(&ctx.voice_play_slot, &tx);
        }
    }
}

/// Live resource stats reported by a remote worker via `ProbeWorker`.
#[derive(Debug, Clone)]
pub struct WorkerStatsSnapshot {
    pub node_id: String,
    pub cpu_percent: f32,
    pub ram_used_bytes: u64,
    pub ram_total_bytes: u64,
    /// `(util %, vram used bytes, vram total bytes)` when the worker reports a GPU.
    pub gpu: Option<(f32, u64, u64)>,
}

/// Validates a `u32` process ID before passing it to `libc::kill`.
/// Rejects `0` (which would signal the entire process group) and values exceeding `libc::pid_t::MAX`
/// (which could wrap to `-1` and signal all user processes or negative PGIDs).
#[cfg(unix)]
pub(super) fn validate_signal_pid(pid: u32) -> Result<libc::pid_t, String> {
    if pid == 0 {
        return Err("refusing to signal PID 0 (process group)".into());
    }
    let native_pid = libc::pid_t::try_from(pid)
        .map_err(|_| format!("refusing to signal PID {pid}: exceeds platform pid_t"))?;
    if native_pid <= 0 {
        return Err(format!("refusing to signal non-positive PID {native_pid}"));
    }
    Ok(native_pid)
}

/// Sends a Unix signal to a strictly validated single process ID (`1..=pid_t::MAX`).
#[cfg(unix)]
pub(super) fn send_unix_signal(pid: u32, signal: libc::c_int) -> Result<(), String> {
    let native_pid = validate_signal_pid(pid)?;
    // SAFETY: `native_pid` is strictly positive (`1..=pid_t::MAX`), targeting only one process.
    let rc = unsafe { libc::kill(native_pid, signal) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error().to_string())
    }
}
