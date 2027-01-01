use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use zigma_core::compute::MultiGpuExecutionPlan;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum View {
    Agent,
    Voice,
    Training,
    Nodes,
    TunnelLinker,
    Checkpoints,
    ModelExport,
    Datasets,
    Tokenizers,
    Inference,
    ImageStudio,
    Planner,
    Security,
}

impl View {
    pub const ALL: [Self; 13] = [
        Self::Nodes,
        Self::Agent,
        Self::TunnelLinker,
        Self::Datasets,
        Self::Training,
        Self::Voice,
        Self::ImageStudio,
        Self::Inference,
        Self::Checkpoints,
        Self::Tokenizers,
        Self::ModelExport,
        Self::Planner,
        Self::Security,
    ];

    pub fn key(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::Voice => "voice",
            Self::Training => "training",
            Self::Nodes => "nodes",
            Self::TunnelLinker => "tunnel_linker",
            Self::Checkpoints => "checkpoints",
            Self::ModelExport => "model_export",
            Self::Datasets => "datasets",
            Self::Tokenizers => "tokenizers",
            Self::Inference => "inference",
            Self::ImageStudio => "image_studio",
            Self::Planner => "planner",
            Self::Security => "security",
        }
    }

    pub fn default_notification_color(self) -> [u8; 3] {
        match self {
            Self::Agent => [90, 200, 250],
            Self::Voice => [180, 140, 255],
            Self::Training => [70, 235, 130],
            Self::Nodes => [80, 215, 225],
            Self::TunnelLinker => [110, 185, 255],
            Self::Checkpoints => [120, 230, 175],
            Self::ModelExport => [145, 210, 110],
            Self::Datasets => [95, 205, 245],
            Self::Tokenizers => [245, 195, 85],
            Self::Inference => [130, 235, 195],
            Self::ImageStudio => [235, 130, 245],
            Self::Planner => [175, 155, 255],
            Self::Security => [250, 175, 75],
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Agent => "Agent Chat",
            Self::Voice => "Voice Studio",
            Self::Training => "Training",
            Self::Nodes => "Nodes",
            Self::TunnelLinker => "Tunnel & Linker",
            Self::Checkpoints => "Checkpoints",
            Self::ModelExport => "Model Export",
            Self::Datasets => "Datasets",
            Self::Tokenizers => "Tokenizers",
            Self::Inference => "Inference",
            Self::ImageStudio => "Image Studio",
            Self::Planner => "Planner",
            Self::Security => "Security",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelExportState {
    pub checkpoint_path: String,
    pub model_name: String,
    pub format: zigma_core::inference::model_exporter::ExportFormat,
    pub output_path: String,
    pub tokenizer_path: String,
    pub overwrite: bool,
    pub is_exporting: bool,
    pub is_inspecting: bool,
    pub status_line: String,
    pub preview: Option<zigma_core::inference::model_exporter::CheckpointExportPreview>,
    pub history: Vec<zigma_core::inference::model_exporter::ModelExportSummary>,
}

impl Default for ModelExportState {
    fn default() -> Self {
        Self {
            checkpoint_path: String::new(),
            model_name: "zigma-custom".into(),
            format: zigma_core::inference::model_exporter::ExportFormat::GgufQ8_0,
            output_path: "models/zigma-custom.gguf".into(),
            tokenizer_path: String::new(),
            overwrite: false,
            is_exporting: false,
            is_inspecting: false,
            status_line:
                "Select a .zigma checkpoint to inspect and convert into a standalone model.".into(),
            preview: None,
            history: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TokenizerStudioState {
    pub registry: crate::tokenizer_registry::TokenizerRegistry,
    pub creator_label: String,
    pub creator_domain: String,
    pub creator_notes: String,
    pub creator_corpus_path: String,
    pub creator_vocab_size: String,
    pub creator_output_path: String,
    pub pending_created_entry: Option<(String, String, String, String)>,
    pub filter_domain: String,
    pub search_query: String,
    pub selected_path: Option<String>,
    pub test_prompt: String,
    pub status_line: String,
}

impl Default for TokenizerStudioState {
    fn default() -> Self {
        Self {
            registry: crate::tokenizer_registry::TokenizerRegistry::load_default_and_scan(),
            creator_label: String::new(),
            creator_domain: "general".into(),
            creator_notes: String::new(),
            creator_corpus_path: String::new(),
            creator_vocab_size: "8192".into(),
            creator_output_path: String::new(),
            pending_created_entry: None,
            filter_domain: "all".into(),
            search_query: String::new(),
            selected_path: None,
            test_prompt: "Hello Zigma! Tokenize this sample sentence.".into(),
            status_line: String::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BottomDrawerTab {
    Terminal,
    CliSync,
}

#[derive(Debug, Clone)]
pub struct TerminalLine {
    pub text: String,
    pub is_stderr: bool,
    pub is_command: bool,
    pub timestamp: String,
}

#[derive(Debug, Clone)]
pub struct CheckpointInfo {
    pub path: PathBuf,
    pub step: usize,
    pub loss: f32,
    pub validation_loss: Option<f32>,
    pub timestamp: String,
    pub version: u32,
    pub dataset_identity: Option<String>,
    pub dataset_cursor: u64,
    pub parameters: usize,
    pub has_worker: bool,
    pub worker_snapshot_hash: Option<String>,
    pub execution_plan_hash: Option<String>,
    pub optimizer_tensors: usize,
    pub bytes: u64,
    pub verified_ok: bool,
    pub verification_detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredRun {
    pub manifest_path: PathBuf,
    pub pid: u32,
    pub run_id: String,
    pub started_at_unix_ms: u64,
    pub argv: Vec<String>,
    pub checkpoint_dir: String,
    pub plan_path: Option<String>,
    pub telemetry_jsonl: PathBuf,
    pub control_sock: String,
    pub status: String,
    pub max_steps: usize,
    pub current_step: usize,
    pub is_alive: bool,
    pub db_path: Option<PathBuf>,
    pub failure_reason: Option<String>,
    pub recovery_checkpoint: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AttachedProcess {
    pub pid: u32,
    pub run_id: String,
    pub is_external: bool,
    pub cmdline: Vec<String>,
    pub log_offset: u64,
    pub last_seen_step: u64,
    pub telemetry_jsonl: PathBuf,
    pub db_path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct TokenSampleTelemetry {
    pub token_id: u32,
    pub text: String,
    pub probability: f32,
    pub entropy: f32,
    pub top_candidates: Vec<(String, f32)>,
}

#[derive(Debug, Clone)]
pub struct ArenaComparisonReport {
    pub label_a: String,
    pub label_b: String,
    pub output_a: String,
    pub output_b: String,
    pub ttft_ms_a: f64,
    pub ttft_ms_b: f64,
    pub tpot_ms_a: f64,
    pub tpot_ms_b: f64,
    pub tok_per_sec_a: f64,
    pub tok_per_sec_b: f64,
    pub logit_max_abs_diff: f64,
    pub exact_token_match_pct: f64,
    pub tokens_a: Vec<TokenSampleTelemetry>,
    pub tokens_b: Vec<TokenSampleTelemetry>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ClusterNodeEntry {
    pub label: String,
    pub endpoint: String,
    #[serde(default = "default_cluster_node_role")]
    pub role: String,
    #[serde(skip)]
    pub online: Option<bool>,
    #[serde(skip)]
    pub node_id: String,
    #[serde(skip)]
    pub backend: String,
    #[serde(skip)]
    pub session_active: bool,
    #[serde(skip)]
    pub step: u64,
    #[serde(skip)]
    pub rtt_ms: Option<f64>,
    #[serde(skip)]
    pub status_detail: String,
    #[serde(skip)]
    pub probing: bool,
    #[serde(skip)]
    pub vram_bytes: u64,
    #[serde(skip)]
    pub vram_used_bytes: u64,
    #[serde(skip)]
    pub gpu_arch: String,
    #[serde(skip)]
    pub supports_native_bf16: bool,
    #[serde(skip)]
    pub ram_total_bytes: u64,
}

impl ClusterNodeEntry {
    pub fn new(
        label: impl Into<String>,
        endpoint: impl Into<String>,
        role: impl Into<String>,
    ) -> Self {
        Self {
            label: label.into(),
            endpoint: endpoint.into(),
            role: role.into(),
            online: None,
            node_id: String::new(),
            backend: String::new(),
            session_active: false,
            step: 0,
            rtt_ms: None,
            status_detail: "Not checked".into(),
            probing: false,
            vram_bytes: 0,
            vram_used_bytes: 0,
            gpu_arch: String::new(),
            supports_native_bf16: false,
            ram_total_bytes: 0,
        }
    }
}

fn default_cluster_node_role() -> String {
    "Compute Worker".into()
}

pub fn default_cluster_nodes() -> Vec<ClusterNodeEntry> {
    vec![
        ClusterNodeEntry::new(
            "Arch Linux GTX 1070",
            "http://10.77.0.2:50051",
            "CUDA Worker (sm_61)",
        ),
        ClusterNodeEntry::new(
            "Pixel 10 Pro (USB)",
            "http://127.0.0.1:50052",
            "Android Tensor G5",
        ),
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PersistedWorkspaceState {
    pub worker_endpoint: String,
    #[serde(default = "default_recent_worker_endpoints")]
    pub recent_worker_endpoints: Vec<String>,
    #[serde(default = "default_cluster_nodes")]
    pub cluster_nodes: Vec<ClusterNodeEntry>,
    pub checkpoints_dir: String,
    #[serde(default = "default_datasets_dir")]
    pub datasets_dir: String,
    pub recent_checkpoint_dirs: Vec<String>,
    pub model_size: String,
    pub backend: String,
    #[serde(default = "default_boundary_dtype")]
    pub boundary_dtype: String,
    #[serde(default = "default_learning_rate")]
    pub learning_rate: String,
    #[serde(default = "default_grad_clip")]
    pub grad_clip: String,
    pub split_mode: String,
    #[serde(default = "default_stage_split_layer")]
    pub stage_split_layer: String,
    #[serde(default = "default_tensor_split")]
    pub tensor_split: String,
    #[serde(default)]
    pub planner_plan_path: String,
    #[serde(default)]
    pub execution_plan: String,
    #[serde(default)]
    pub lora_patches: String,
    pub ema_alpha: f32,
    pub plot_log_y: bool,
    #[serde(default)]
    pub lock_x_to_max_steps: bool,
    pub circuit_breaker_enabled: bool,
    pub preflight_security_gate: bool,
    #[serde(default = "default_inference_worker_endpoint")]
    pub inference_worker_endpoint: String,
    #[serde(default)]
    pub clip_vision_model: String,
    #[serde(default)]
    pub tunnel: crate::bridge::tunnel::PersistedTunnelState,
    #[serde(default)]
    pub notification_config: NotificationConfig,
    #[serde(default = "default_true")]
    pub completion_sound_enabled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum NotificationSize {
    Compact,
    #[default]
    Large,
    Banner,
}

impl NotificationSize {
    pub fn label(self) -> &'static str {
        match self {
            Self::Compact => "Compact",
            Self::Large => "Large",
            Self::Banner => "Extra-Large Banner",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TabNotificationPref {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub color: [u8; 3],
    #[serde(default)]
    pub custom_label: String,
    #[serde(default = "default_tab_sound")]
    pub sound_name: String,
}

fn default_tab_sound() -> String {
    "Default".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NotificationConfig {
    #[serde(default)]
    pub size: NotificationSize,
    #[serde(default = "default_true")]
    pub always_visible: bool,
    #[serde(default = "default_true")]
    pub show_tab_badges: bool,
    #[serde(default = "default_true")]
    pub pulse_animation: bool,
    #[serde(default = "default_sound_name")]
    pub sound_name: String,
    #[serde(default)]
    pub auto_clear_on_visit: bool,
    #[serde(default)]
    pub per_tab: std::collections::BTreeMap<String, TabNotificationPref>,
}

fn default_sound_name() -> String {
    "Glass".into()
}

impl Default for NotificationConfig {
    fn default() -> Self {
        Self {
            size: NotificationSize::Large,
            always_visible: true,
            show_tab_badges: true,
            pulse_animation: true,
            sound_name: default_sound_name(),
            auto_clear_on_visit: false,
            per_tab: std::collections::BTreeMap::new(),
        }
    }
}

impl NotificationConfig {
    pub fn pref_for(&self, view: View) -> TabNotificationPref {
        self.per_tab
            .get(view.key())
            .cloned()
            .unwrap_or_else(|| TabNotificationPref {
                enabled: true,
                color: view.default_notification_color(),
                custom_label: String::new(),
                sound_name: default_tab_sound(),
            })
    }

    pub fn pref_mut(&mut self, view: View) -> &mut TabNotificationPref {
        self.per_tab
            .entry(view.key().to_string())
            .or_insert_with(|| TabNotificationPref {
                enabled: true,
                color: view.default_notification_color(),
                custom_label: String::new(),
                sound_name: default_tab_sound(),
            })
    }
}

#[derive(Debug, Clone)]
pub struct TabNotification {
    pub view: View,
    pub label: String,
    pub rgb: [u8; 3],
    pub is_error: bool,
    pub triggered_at_ms: i64,
}

fn default_inference_worker_endpoint() -> String {
    "http://127.0.0.1:50052".into()
}

fn default_worker_endpoint() -> String {
    std::env::var("ZIGMA_WORKER_ENDPOINT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "http://127.0.0.1:50051".into())
}

fn default_recent_worker_endpoints() -> Vec<String> {
    let primary = default_worker_endpoint();
    let mut eps = vec![primary];
    for ep in [
        "http://10.77.0.2:50051".to_string(),
        "http://127.0.0.1:50051".to_string(),
    ] {
        if !eps.contains(&ep) {
            eps.push(ep);
        }
    }
    eps
}

fn default_datasets_dir() -> String {
    "./data".into()
}

fn default_stage_split_layer() -> String {
    "1".into()
}

fn default_boundary_dtype() -> String {
    "bf16".into()
}

fn default_learning_rate() -> String {
    "3e-4".into()
}

fn default_grad_clip() -> String {
    "1.0".into()
}

pub fn format_grad_clip(clip: f64) -> String {
    if !clip.is_finite() || clip < 0.0 {
        return default_grad_clip();
    }
    if clip == 0.0 {
        return "0".into();
    }
    format!("{clip}")
}

pub fn format_learning_rate(lr: f64) -> String {
    if !lr.is_finite() || lr <= 0.0 {
        return default_learning_rate();
    }
    if !(0.01..100.0).contains(&lr) {
        let sci = format!("{lr:.4e}");
        if let Some((mantissa, exp)) = sci.split_once('e') {
            let trimmed = mantissa.trim_end_matches('0').trim_end_matches('.');
            return format!("{trimmed}e{exp}");
        }
        sci
    } else {
        format!("{lr}")
    }
}

fn default_tensor_split() -> String {
    "1,1".into()
}

impl Default for PersistedWorkspaceState {
    fn default() -> Self {
        Self {
            worker_endpoint: default_worker_endpoint(),
            recent_worker_endpoints: default_recent_worker_endpoints(),
            cluster_nodes: default_cluster_nodes(),
            checkpoints_dir: "./checkpoints".into(),
            datasets_dir: "./data".into(),
            recent_checkpoint_dirs: Vec::new(),
            model_size: "micro".into(),
            backend: "cpu".into(),
            boundary_dtype: default_boundary_dtype(),
            learning_rate: default_learning_rate(),
            grad_clip: default_grad_clip(),
            split_mode: "layer".into(),
            stage_split_layer: "1".into(),
            tensor_split: "1,1".into(),
            planner_plan_path: "./zigma-execution-plan.json".into(),
            execution_plan: String::new(),
            lora_patches: String::new(),
            ema_alpha: 0.6,
            plot_log_y: false,
            lock_x_to_max_steps: false,
            circuit_breaker_enabled: true,
            preflight_security_gate: false,
            inference_worker_endpoint: default_inference_worker_endpoint(),
            clip_vision_model: String::new(),
            tunnel: crate::bridge::tunnel::PersistedTunnelState::default(),
            notification_config: NotificationConfig::default(),
            completion_sound_enabled: true,
        }
    }
}

impl PersistedWorkspaceState {
    fn state_path() -> PathBuf {
        std::env::var_os("ZIGMA_UI_STATE_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(".zigma/zigma_ui_state.json"))
    }

    pub fn load() -> Self {
        let path = Self::state_path();
        let bytes = std::fs::read(&path).or_else(|_| std::fs::read(".zigma/zircon_ui_state.json"));
        let Ok(bytes) = bytes else {
            return Self::default();
        };
        serde_json::from_slice(&bytes).unwrap_or_default()
    }

    pub fn save(&self) {
        let path = Self::state_path();
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(bytes) = serde_json::to_vec_pretty(self) {
            let _ = std::fs::write(path, bytes);
        }
    }
}

fn default_training_mode() -> String {
    "text".into()
}

fn default_denoise_mode() -> String {
    "off".into()
}

fn default_denoise_mask_ratio() -> String {
    "0.15".into()
}

fn default_patch_stride() -> String {
    "4".into()
}

fn default_denoise_swap_prob() -> String {
    "0.05".into()
}

fn default_denoise_drop_prob() -> String {
    "0.05".into()
}

fn default_denoise_typo_prob() -> String {
    "0.05".into()
}

fn default_denoise_latent_sigma() -> String {
    "0.1".into()
}

fn default_denoise_latent_dropout() -> String {
    "0.0".into()
}

fn default_patch_layout() -> String {
    "byte-grid".into()
}

fn default_true() -> bool {
    true
}

fn default_vision_image_size() -> String {
    "112".into()
}

fn default_vision_patch_size() -> String {
    "16".into()
}

fn default_vision_dim() -> String {
    "256".into()
}

fn default_vision_layers() -> String {
    "4".into()
}

fn default_vision_heads() -> String {
    "4".into()
}

fn default_gradient_checkpointing() -> String {
    "auto".into()
}

fn default_amp_mode() -> String {
    if cfg!(target_os = "macos") {
        "fp16".into()
    } else {
        "fp32".into()
    }
}

fn default_worker_backend() -> String {
    "auto".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainingForm {
    #[serde(default = "default_training_mode")]
    pub training_mode: String,
    pub model_size: String,
    pub backend: String,
    pub boundary_dtype: String,
    pub learning_rate: String,
    #[serde(default = "default_grad_clip")]
    pub grad_clip: String,
    pub tokenizer: String,
    pub tokenizer_path: String,
    #[serde(default = "default_denoise_mode")]
    pub denoise_mode: String,
    #[serde(default = "default_denoise_mask_ratio")]
    pub denoise_mask_ratio: String,
    #[serde(default = "default_denoise_swap_prob")]
    pub denoise_swap_prob: String,
    #[serde(default = "default_denoise_drop_prob")]
    pub denoise_drop_prob: String,
    #[serde(default = "default_denoise_typo_prob")]
    pub denoise_typo_prob: String,
    #[serde(default = "default_denoise_latent_sigma")]
    pub denoise_latent_sigma: String,
    #[serde(default = "default_denoise_latent_dropout")]
    pub denoise_latent_dropout: String,
    #[serde(default = "default_patch_stride")]
    pub patch_stride: String,
    #[serde(default = "default_patch_layout")]
    pub patch_layout: String,
    #[serde(default = "default_true")]
    pub patch_utf8_safe: bool,
    pub distributed: bool,
    pub split_mode: String,
    pub stage_split_layer: String,
    pub tensor_split: String,
    pub execution_plan: String,
    #[serde(default)]
    pub lora_patches: String,
    pub data: String,
    pub checkpoint_dir: String,
    pub worker: String,
    pub steps: String,
    pub interval: String,
    pub keep: String,
    pub seq_len: String,
    pub batch_size: String,
    pub micro_batches: String,
    pub val_data: String,
    pub eval_interval: String,
    pub eval_steps: String,
    pub d_model: String,
    pub layers: String,
    pub heads: String,
    pub d_ff: String,
    pub vocab_size: String,
    pub seed: String,
    pub resume: String,
    pub warm_start: String,
    pub expected_data_sha256: String,
    #[serde(default)]
    pub vision_data: String,
    #[serde(default)]
    pub val_vision_data: String,
    #[serde(default)]
    pub vision_checkpoint: String,
    #[serde(default)]
    pub clip_vision_model: String,
    #[serde(default = "default_true")]
    pub freeze_llm: bool,
    #[serde(default)]
    pub vision_lr: String,
    #[serde(default)]
    pub llm_lr: String,
    #[serde(default = "default_vision_image_size")]
    pub vision_image_size: String,
    #[serde(default = "default_vision_patch_size")]
    pub vision_patch_size: String,
    #[serde(default = "default_vision_dim")]
    pub vision_dim: String,
    #[serde(default = "default_vision_layers")]
    pub vision_layers: String,
    #[serde(default = "default_vision_heads")]
    pub vision_heads: String,
    #[serde(default = "default_gradient_checkpointing")]
    pub gradient_checkpointing: String,
    #[serde(default = "default_amp_mode")]
    pub amp: String,
    #[serde(default = "default_worker_backend")]
    pub worker_backend: String,
}

impl Default for TrainingForm {
    fn default() -> Self {
        Self {
            training_mode: default_training_mode(),
            model_size: "micro".into(),
            backend: "cpu".into(),
            boundary_dtype: default_boundary_dtype(),
            learning_rate: default_learning_rate(),
            grad_clip: default_grad_clip(),
            tokenizer: "byte".into(),
            tokenizer_path: String::new(),
            denoise_mode: default_denoise_mode(),
            denoise_mask_ratio: default_denoise_mask_ratio(),
            denoise_swap_prob: default_denoise_swap_prob(),
            denoise_drop_prob: default_denoise_drop_prob(),
            denoise_typo_prob: default_denoise_typo_prob(),
            denoise_latent_sigma: default_denoise_latent_sigma(),
            denoise_latent_dropout: default_denoise_latent_dropout(),
            patch_stride: default_patch_stride(),
            patch_layout: default_patch_layout(),
            patch_utf8_safe: true,
            distributed: false,
            split_mode: "layer".into(),
            stage_split_layer: "1".into(),
            tensor_split: "1,1".into(),
            execution_plan: String::new(),
            lora_patches: String::new(),
            data: String::new(),
            checkpoint_dir: "./checkpoints/zigma".into(),
            worker: String::new(),
            steps: "100".into(),
            interval: "20".into(),
            keep: "3".into(),
            seq_len: "64".into(),
            batch_size: "4".into(),
            micro_batches: "1".into(),
            val_data: String::new(),
            eval_interval: "0".into(),
            eval_steps: "10".into(),
            d_model: "64".into(),
            layers: "2".into(),
            heads: "2".into(),
            d_ff: "160".into(),
            // Byte tokenization requires the full 256-value byte vocabulary.
            // Keep the fresh UI state valid for both text and VLM launches.
            vocab_size: "256".into(),
            seed: "42".into(),
            resume: String::new(),
            warm_start: String::new(),
            expected_data_sha256: String::new(),
            vision_data: String::new(),
            val_vision_data: String::new(),
            vision_checkpoint: String::new(),
            clip_vision_model: String::new(),
            freeze_llm: true,
            vision_lr: String::new(),
            llm_lr: String::new(),
            vision_image_size: default_vision_image_size(),
            vision_patch_size: default_vision_patch_size(),
            vision_dim: default_vision_dim(),
            vision_layers: default_vision_layers(),
            vision_heads: default_vision_heads(),
            gradient_checkpointing: default_gradient_checkpointing(),
            amp: default_amp_mode(),
            worker_backend: default_worker_backend(),
        }
    }
}

impl TrainingForm {
    /// Applies a named architecture preset (`micro`, `default`, `15m`, `15m-bpe`, `50m`).
    pub fn apply_preset(&mut self, preset: &str) {
        let values = match preset {
            "micro" => (64, 2, 2, 160, 128, 64),
            "fast-300ms" => (256, 4, 4, 680, 256, 128),
            "default" => (256, 4, 4, 680, 256, 256),
            "15m" => (384, 8, 6, 1024, 256, 128),
            "15m-bpe" => (128, 6, 4, 340, 50257, 256),
            "50m" => (512, 12, 8, 2048, 256, 512),
            _ => {
                self.model_size = preset.into();
                return;
            }
        };
        self.d_model = values.0.to_string();
        self.layers = values.1.to_string();
        self.heads = values.2.to_string();
        self.d_ff = values.3.to_string();
        self.vocab_size = values.4.to_string();
        self.seq_len = values.5.to_string();
        self.stage_split_layer = (values.1 / 2).max(1).to_string();
        if preset == "15m-bpe" {
            self.tokenizer = "bpe".into();
        }
        self.model_size = preset.into();
    }
}

#[derive(Debug, Clone)]
pub struct UiState {
    pub view: View,
    pub hardware: String,
    pub worker_status: String,
    pub worker_host_listen: String,
    pub worker_host_status: String,
    pub worker_snapshot_status: String,
    pub worker_endpoint: String,
    pub recent_worker_endpoints: Vec<String>,
    pub cluster_nodes: Vec<ClusterNodeEntry>,
    pub new_node_label: String,
    pub new_node_endpoint: String,
    pub new_node_role: String,
    pub probe_in_flight: bool,
    pub discovered_cli_runs: Vec<DiscoveredRun>,
    pub attached_process: Option<AttachedProcess>,
    pub attach_read_only: bool,
    pub cli_paste_buffer: String,
    pub cli_parse_status: Option<String>,
    pub training: TrainingForm,
    pub training_running: bool,
    pub training_log: Vec<String>,
    pub loss_points: Vec<[f64; 2]>,
    pub validation_points: Vec<[f64; 2]>,
    pub cached_plot_key: Option<(usize, usize, u32, usize, bool)>,
    pub cached_raw_plot: Vec<[f64; 2]>,
    pub cached_ema_plot: Vec<[f64; 2]>,
    pub cached_val_plot: Vec<[f64; 2]>,
    pub current_step: usize,
    pub target_steps: usize,
    pub rolling_tok_per_sec: VecDeque<f64>,
    pub ema_alpha: f32,
    pub plot_log_y: bool,
    pub lock_x_to_max_steps: bool,
    pub lttb_max_points: usize,
    pub circuit_breaker_enabled: bool,
    pub circuit_breaker_triggered: Option<String>,
    pub preflight_security_gate: bool,
    pub live_vram_bytes: Option<u64>,
    pub tokens_per_second: f64,
    pub step_time_ms: f64,
    pub learning_rate: f64,
    pub gradient_norm: f64,
    pub boundary_kib: f64,
    pub rpc_ms: f64,
    pub checkpoints_dir: String,
    pub recent_checkpoint_dirs: Vec<String>,
    pub checkpoints: Vec<CheckpointInfo>,
    pub selected_checkpoint: Option<usize>,
    pub compare_checkpoint: Option<usize>,
    pub auto_watch_checkpoints: bool,
    pub dataset_fingerprint: String,
    pub checkpoint_verification: String,
    pub datasets_dir: String,
    pub datasets: Vec<zigma_core::training::dataset::DatasetMetadata>,
    pub selected_dataset_idx: Option<usize>,
    pub dataset_active_tab: usize,
    pub dataset_filter: String,
    pub dataset_status_msg: Option<String>,
    pub dataset_busy: bool,
    pub dataset_progress: (usize, usize),
    pub dataset_preview_text: String,
    pub dataset_import_source: String,
    pub dataset_import_label: String,
    pub dataset_import_tokenizer: String,
    pub dataset_import_tokenizer_path: String,
    pub dataset_target_vocab_size: String,
    pub dataset_tokenizer_path: String,
    pub dataset_tokenizer_worker: String,
    pub tokenizer_studio: TokenizerStudioState,
    pub model_export: ModelExportState,
    pub agent: crate::agent_state::AgentChatState,
    pub voice: crate::voice_state::VoiceStudioState,
    pub tunnel_bridge: crate::bridge::tunnel::TunnelUiBridge,
    pub dataset_split_ratio: String,
    pub dataset_bin_output_path: String,
    pub dataset_split_train_path: String,
    pub dataset_split_val_path: String,
    pub dataset_split_mode: String,
    pub dataset_split_dest_dir: String,
    pub dataset_jsonl_output_path: String,
    pub inference_running: bool,
    pub inference_checkpoint: String,
    pub inference_tokenizer_path: String,
    pub inference_image_path: String,
    pub inference_vision_checkpoint: String,
    pub inference_image_preview_bytes: Option<Vec<u8>>,
    pub inference_prompt: String,
    pub inference_output: String,
    pub inference_custom: bool,
    pub inference_kernel_backend: String,
    pub inference_worker_endpoint: String,
    pub inference_compare_kernels: bool,
    pub inference_kernel_tile: String,
    pub inference_show_shader_viewer: bool,
    pub inference_selected_shader: String,
    pub inference_tokens: String,
    pub inference_temperature: String,
    pub inference_top_k: String,
    pub inference_top_p: String,
    pub inference_repeat_penalty: String,
    pub inference_seed: String,
    pub inference_stop_on_double_newline: bool,
    pub inference_stop_sequence: String,
    pub inference_kernel_report: String,
    pub inference_token_heatmap: Vec<TokenSampleTelemetry>,
    pub arena_mode: String,
    pub arena_checkpoint_b: String,
    pub arena_report: Option<ArenaComparisonReport>,
    pub planner_model: String,
    pub planner_split_mode: String,
    pub planner_split_layer: String,
    pub planner_tensor_split: String,
    pub planner_layers: String,
    pub planner_heads: String,
    pub planner_kv_heads: String,
    pub planner_hidden: String,
    pub planner_ff: String,
    pub planner_vocab_size: String,
    pub planner_batch: String,
    pub planner_seq: String,
    pub planner_coordinator_vram: String,
    pub planner_coordinator_free: String,
    pub planner_worker_vram: String,
    pub planner_worker_free: String,
    pub planner_worker_adapter: String,
    pub planner_link_bandwidth: String,
    pub planner_link_latency: String,
    pub planner_link_p2p: bool,
    pub planner_lora_rank: String,
    pub planner_lora_alpha: String,
    pub planner_lora_targets: String,
    pub planner_lora_mode: String,
    pub planner_plan_path: String,
    pub planner_output: String,
    pub planner_plan: Option<MultiGpuExecutionPlan>,
    pub planner_applied_status: Option<String>,
    pub planner_error: Option<String>,
    pub apply_loaded_plan_to_training: bool,
    pub security_input: String,
    pub security_audit_payload: String,
    pub security_tenant: String,
    pub security_epsilon: String,
    pub security_dp_sensitivity: String,
    pub security_dp_vector: String,
    pub security_audit_key: String,
    pub security_audit_signature: String,
    pub security_envelope_json: String,
    pub security_envelope_key_id: String,
    pub security_envelope_key_hex: String,
    pub security_output: String,
    pub security_audit_history: Vec<zigma_core::db::SecurityAuditRow>,
    pub terminal_lines: VecDeque<TerminalLine>,
    pub terminal_alt_screen: Option<Vec<String>>,
    pub terminal_input: String,
    pub terminal_history: Vec<String>,
    pub terminal_history_index: Option<usize>,
    pub terminal_is_running: bool,
    pub terminal_cwd: PathBuf,
    pub terminal_auto_scroll: bool,
    pub terminal_scroll_to_bottom: bool,
    pub bottom_drawer_tab: BottomDrawerTab,
    pub image_studio: ImageStudioState,
    pub last_error: Option<String>,
    /// Active completion notification beacon `(label, [r, g, b], triggered_at_ms)`.
    pub completion_signal: Option<(String, [u8; 3], i64)>,
    /// Per-tab completion/error notifications keyed by `View`.
    pub tab_notifications: std::collections::HashMap<View, TabNotification>,
    /// Customizable notification size, badges, sound, and per-tab preferences.
    pub notification_config: NotificationConfig,
    /// Whether the notification customizer window is open.
    pub notification_settings_open: bool,
    /// Whether to play a non-blocking audible chime when image/training/LoRA tasks finish.
    pub completion_sound_enabled: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            view: View::Training,
            hardware: "Probe pending".into(),
            worker_status: "Not checked".into(),
            worker_host_listen: "127.0.0.1:50051".into(),
            worker_host_status: "Worker service stopped".into(),
            worker_snapshot_status: "No checkpoint snapshot observed".into(),
            worker_endpoint: default_worker_endpoint(),
            recent_worker_endpoints: default_recent_worker_endpoints(),
            cluster_nodes: default_cluster_nodes(),
            new_node_label: String::new(),
            new_node_endpoint: String::new(),
            new_node_role: "Android / Linux Worker".into(),
            probe_in_flight: false,
            discovered_cli_runs: Vec::new(),
            attached_process: None,
            attach_read_only: false,
            cli_paste_buffer: String::new(),
            cli_parse_status: None,
            training: TrainingForm::default(),
            training_running: false,
            training_log: Vec::new(),
            loss_points: Vec::new(),
            validation_points: Vec::new(),
            cached_plot_key: None,
            cached_raw_plot: Vec::new(),
            cached_ema_plot: Vec::new(),
            cached_val_plot: Vec::new(),
            current_step: 0,
            target_steps: 100,
            rolling_tok_per_sec: VecDeque::with_capacity(50),
            ema_alpha: 0.6,
            plot_log_y: false,
            lock_x_to_max_steps: false,
            lttb_max_points: 500,
            circuit_breaker_enabled: true,
            circuit_breaker_triggered: None,
            preflight_security_gate: false,
            live_vram_bytes: None,
            tokens_per_second: 0.0,
            step_time_ms: 0.0,
            learning_rate: 0.0,
            gradient_norm: 0.0,
            boundary_kib: 0.0,
            rpc_ms: 0.0,
            checkpoints_dir: "./checkpoints".into(),
            recent_checkpoint_dirs: Vec::new(),
            checkpoints: Vec::new(),
            selected_checkpoint: None,
            compare_checkpoint: None,
            auto_watch_checkpoints: true,
            dataset_fingerprint: String::new(),
            checkpoint_verification: "No checkpoint selected".into(),
            datasets_dir: "./data".into(),
            datasets: Vec::new(),
            selected_dataset_idx: None,
            dataset_active_tab: 0,
            dataset_filter: String::new(),
            dataset_status_msg: None,
            dataset_busy: false,
            dataset_progress: (0, 0),
            dataset_preview_text: String::new(),
            dataset_import_source: String::new(),
            dataset_import_label: String::new(),
            dataset_import_tokenizer: "byte".into(),
            dataset_import_tokenizer_path: String::new(),
            dataset_target_vocab_size: "50257".into(),
            dataset_tokenizer_path: String::new(),
            dataset_tokenizer_worker: String::new(),
            tokenizer_studio: TokenizerStudioState::default(),
            model_export: ModelExportState::default(),
            agent: crate::agent_state::AgentChatState::default(),
            voice: crate::voice_state::VoiceStudioState::default(),
            tunnel_bridge: crate::bridge::tunnel::TunnelUiBridge::new(),
            dataset_split_ratio: "0.95".into(),
            dataset_bin_output_path: String::new(),
            dataset_split_train_path: String::new(),
            dataset_split_val_path: String::new(),
            dataset_split_mode: "paragraphs".into(),
            dataset_split_dest_dir: String::new(),
            dataset_jsonl_output_path: String::new(),
            inference_running: false,
            inference_checkpoint: String::new(),
            inference_tokenizer_path: String::new(),
            inference_image_path: String::new(),
            inference_vision_checkpoint: String::new(),
            inference_image_preview_bytes: None,
            inference_prompt: "In the beginning".into(),
            inference_output: String::new(),
            inference_custom: true,
            inference_kernel_backend: "custom".into(),
            inference_worker_endpoint: default_inference_worker_endpoint(),
            inference_compare_kernels: false,
            inference_kernel_tile: "16".into(),
            inference_show_shader_viewer: false,
            inference_selected_shader: "gemv_decode_64".into(),
            inference_tokens: "50".into(),
            inference_temperature: "0.8".into(),
            inference_top_k: "40".into(),
            inference_top_p: "0.95".into(),
            inference_repeat_penalty: default_inference_repeat_penalty(),
            inference_seed: "42".into(),
            inference_stop_on_double_newline: false,
            inference_stop_sequence: r"\n\n".into(),
            inference_kernel_report: "No kernel parity run yet".into(),
            inference_token_heatmap: Vec::new(),
            arena_mode: "tile_16_vs_32".into(),
            arena_checkpoint_b: String::new(),
            arena_report: None,
            planner_model: "114m-custom".into(),
            planner_split_mode: "layer".into(),
            planner_split_layer: "6".into(),
            planner_tensor_split: "1,1".into(),
            planner_layers: "12".into(),
            planner_heads: "12".into(),
            planner_kv_heads: "12".into(),
            planner_hidden: "768".into(),
            planner_ff: "3072".into(),
            planner_vocab_size: "8192".into(),
            planner_batch: "8".into(),
            planner_seq: "768".into(),
            planner_coordinator_vram: "8192".into(),
            planner_coordinator_free: "7168".into(),
            planner_worker_vram: "8192".into(),
            planner_worker_free: "6144".into(),
            planner_worker_adapter: "remote worker adapter".into(),
            planner_link_bandwidth: "0.06".into(),
            planner_link_latency: "5000".into(),
            planner_link_p2p: false,
            planner_lora_rank: "0".into(),
            planner_lora_alpha: "16".into(),
            planner_lora_targets: "q_proj,v_proj".into(),
            planner_lora_mode: "runtime".into(),
            planner_plan_path: "./zigma-execution-plan.json".into(),
            planner_output: String::new(),
            planner_plan: None,
            planner_applied_status: None,
            planner_error: None,
            apply_loaded_plan_to_training: false,
            security_input: String::new(),
            security_audit_payload: String::new(),
            security_tenant: "zigma-ui".into(),
            security_epsilon: "1.0".into(),
            security_dp_sensitivity: "0.1".into(),
            security_dp_vector: "1.0, 2.0, 3.0, 4.0".into(),
            security_audit_key: String::new(),
            security_audit_signature: String::new(),
            security_envelope_json: String::new(),
            security_envelope_key_id: String::new(),
            security_envelope_key_hex: String::new(),
            security_output: String::new(),
            security_audit_history: Vec::new(),
            terminal_lines: {
                let mut q = VecDeque::new();
                q.push_back(TerminalLine {
                    text: "Zigma Interactive Shell & Engine Console (zsh / bash)".into(),
                    is_stderr: false,
                    is_command: false,
                    timestamp: String::new(),
                });
                q.push_back(TerminalLine {
                    text: "Type any shell command (zigma-cli, cargo, ssh, python) or use presets above.".into(),
                    is_stderr: false,
                    is_command: false,
                    timestamp: String::new(),
                });
                q
            },
            terminal_alt_screen: None,
            terminal_input: String::new(),
            terminal_history: Vec::new(),
            terminal_history_index: None,
            terminal_is_running: false,
            terminal_cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            terminal_auto_scroll: true,
            terminal_scroll_to_bottom: false,
            bottom_drawer_tab: BottomDrawerTab::Terminal,
            image_studio: ImageStudioState::default(),
            last_error: None,
            completion_signal: None,
            tab_notifications: std::collections::HashMap::new(),
            notification_config: NotificationConfig::default(),
            notification_settings_open: false,
            completion_sound_enabled: true,
        }
    }
}

impl UiState {
    pub fn apply_persisted(&mut self, persisted: PersistedWorkspaceState) {
        if !persisted.recent_worker_endpoints.is_empty() {
            self.recent_worker_endpoints = persisted.recent_worker_endpoints;
        }
        if !persisted.cluster_nodes.is_empty() {
            self.cluster_nodes = persisted.cluster_nodes;
        }
        if !persisted.worker_endpoint.trim().is_empty() {
            self.worker_endpoint = persisted.worker_endpoint.clone();
            self.record_recent_worker_endpoint(&persisted.worker_endpoint);
            self.training.worker = self.worker_endpoint.clone();
        }
        if !persisted.checkpoints_dir.trim().is_empty() {
            self.checkpoints_dir = persisted.checkpoints_dir;
        }
        if !persisted.datasets_dir.trim().is_empty() {
            self.datasets_dir = persisted.datasets_dir;
        }
        self.recent_checkpoint_dirs = persisted.recent_checkpoint_dirs;
        if !persisted.model_size.trim().is_empty() {
            self.training.apply_preset(&persisted.model_size);
        }
        if !persisted.backend.trim().is_empty() {
            self.training.backend = persisted.backend;
        }
        if !persisted.boundary_dtype.trim().is_empty() {
            self.training.boundary_dtype = persisted.boundary_dtype;
        }
        if !persisted.learning_rate.trim().is_empty() {
            self.training.learning_rate = persisted.learning_rate;
        }
        if !persisted.grad_clip.trim().is_empty() {
            self.training.grad_clip = persisted.grad_clip;
        }
        if !persisted.split_mode.trim().is_empty() {
            self.training.split_mode = persisted.split_mode;
        }
        if !persisted.stage_split_layer.trim().is_empty() {
            self.training.stage_split_layer = persisted.stage_split_layer;
        }
        if !persisted.tensor_split.trim().is_empty() {
            self.training.tensor_split = persisted.tensor_split;
        }
        if !persisted.planner_plan_path.trim().is_empty() {
            self.planner_plan_path = persisted.planner_plan_path;
        }
        if !persisted.execution_plan.trim().is_empty() {
            self.training.execution_plan = persisted.execution_plan;
        }
        if !persisted.lora_patches.trim().is_empty() {
            self.training.lora_patches = persisted.lora_patches;
        }
        self.ema_alpha = persisted.ema_alpha.clamp(0.0, 0.99);
        self.plot_log_y = persisted.plot_log_y;
        self.lock_x_to_max_steps = persisted.lock_x_to_max_steps;
        self.circuit_breaker_enabled = persisted.circuit_breaker_enabled;
        self.preflight_security_gate = persisted.preflight_security_gate;
        if !persisted.inference_worker_endpoint.trim().is_empty() {
            self.inference_worker_endpoint = persisted.inference_worker_endpoint;
        }
        self.training.clip_vision_model = persisted.clip_vision_model;
        self.tunnel_bridge.apply_persisted(persisted.tunnel);
        self.tunnel_bridge
            .sync_from_cluster_nodes(&self.cluster_nodes, &self.worker_endpoint);
        self.notification_config = persisted.notification_config;
        self.completion_sound_enabled = persisted.completion_sound_enabled;
    }

    pub fn to_persisted(&self) -> PersistedWorkspaceState {
        PersistedWorkspaceState {
            worker_endpoint: self.worker_endpoint.clone(),
            recent_worker_endpoints: self.recent_worker_endpoints.clone(),
            cluster_nodes: self.cluster_nodes.clone(),
            checkpoints_dir: self.checkpoints_dir.clone(),
            datasets_dir: self.datasets_dir.clone(),
            recent_checkpoint_dirs: self.recent_checkpoint_dirs.clone(),
            model_size: self.training.model_size.clone(),
            backend: self.training.backend.clone(),
            boundary_dtype: self.training.boundary_dtype.clone(),
            learning_rate: self.training.learning_rate.clone(),
            grad_clip: self.training.grad_clip.clone(),
            split_mode: self.training.split_mode.clone(),
            stage_split_layer: self.training.stage_split_layer.clone(),
            tensor_split: self.training.tensor_split.clone(),
            planner_plan_path: self.planner_plan_path.clone(),
            execution_plan: self.training.execution_plan.clone(),
            lora_patches: self.training.lora_patches.clone(),
            ema_alpha: self.ema_alpha,
            plot_log_y: self.plot_log_y,
            lock_x_to_max_steps: self.lock_x_to_max_steps,
            circuit_breaker_enabled: self.circuit_breaker_enabled,
            preflight_security_gate: self.preflight_security_gate,
            inference_worker_endpoint: self.inference_worker_endpoint.clone(),
            clip_vision_model: self.training.clip_vision_model.clone(),
            tunnel: self.tunnel_bridge.to_persisted(),
            notification_config: self.notification_config.clone(),
            completion_sound_enabled: self.completion_sound_enabled,
        }
    }

    pub fn record_recent_worker_endpoint(&mut self, endpoint: &str) {
        let trimmed = endpoint.trim();
        if trimmed.is_empty() {
            return;
        }
        self.recent_worker_endpoints.retain(|item| item != trimmed);
        self.recent_worker_endpoints.insert(0, trimmed.to_string());
        self.recent_worker_endpoints.truncate(10);
    }

    pub fn record_recent_checkpoint_dir(&mut self, dir: &str) {
        let trimmed = dir.trim();
        if trimmed.is_empty() {
            return;
        }
        self.recent_checkpoint_dirs.retain(|item| item != trimmed);
        self.recent_checkpoint_dirs.insert(0, trimmed.to_string());
        self.recent_checkpoint_dirs.truncate(8);
    }

    pub fn record_tok_per_sec(&mut self, tok_per_sec: f64) {
        if !tok_per_sec.is_finite() || tok_per_sec <= 0.0 {
            return;
        }
        if self.rolling_tok_per_sec.len() >= 50 {
            self.rolling_tok_per_sec.pop_front();
        }
        self.rolling_tok_per_sec.push_back(tok_per_sec);
    }

    pub fn rolling_avg_tok_per_sec(&self) -> f64 {
        // Drop the very first warmup step of the session (shader compile / initial RPC handshake)
        // when multiple samples are available, and compute over a 20-step rolling window.
        let steady_samples: Vec<f64> = self
            .rolling_tok_per_sec
            .iter()
            .skip(if self.rolling_tok_per_sec.len() > 1 {
                1
            } else {
                0
            })
            .rev()
            .take(20)
            .copied()
            .filter(|&tps| tps > 0.0 && tps.is_finite())
            .collect();

        if !steady_samples.is_empty() {
            let sum: f64 = steady_samples.iter().sum();
            sum / steady_samples.len() as f64
        } else {
            self.tokens_per_second
        }
    }

    /// Parses a full CLI command string and populates `TrainingForm` and related fields.
    pub fn hydrate_from_command_str(&mut self, command: &str) -> Result<usize, String> {
        let words = parse_shell_words(command);
        if words.is_empty() {
            return Err("CLI command input is empty".into());
        }
        self.hydrate_from_argv(&words)
    }

    /// Resolves `checkpoint.json` or `tensors.zbin` (or a `step_XXXXXXXX` directory) and
    /// auto-populates the `TrainingForm` architecture, sequence length, steps, and checkpoint dir.
    pub fn populate_from_checkpoint_path(&mut self, raw_path: &str, is_exact_resume: bool) -> bool {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            return false;
        }
        let Ok(resolved) =
            zigma_core::training::CheckpointManager::resolve_checkpoint_file(Path::new(trimmed))
        else {
            return false;
        };
        let resolved_str = resolved.display().to_string();
        if is_exact_resume {
            self.training.resume = resolved_str;
            self.training.warm_start.clear();
        } else {
            self.training.warm_start = resolved_str;
            self.training.resume.clear();
        }
        let Ok(meta) = zigma_core::training::CheckpointManager::load_metadata(&resolved) else {
            return false;
        };
        self.training.model_size = "custom".into();
        self.training.d_model = meta.config.d_model.to_string();
        self.training.layers = meta.config.num_layers.to_string();
        self.training.heads = meta.config.num_heads.to_string();
        self.training.d_ff = meta.config.d_ff.to_string();
        self.training.vocab_size = meta.config.vocab_size.to_string();
        self.training.distributed = meta.has_worker;
        if meta.has_worker && self.training.worker.trim().is_empty() {
            self.training.worker = self.worker_endpoint.clone();
        }
        if let Some(trainer) = meta.trainer {
            if !trainer.backend.trim().is_empty() {
                self.training.backend = trainer.backend;
            }
            self.training.learning_rate = format_learning_rate(trainer.learning_rate);
            self.training.grad_clip = format_grad_clip(trainer.grad_clip_norm);
            self.training.seq_len = if trainer.seq_len > 0 {
                trainer.seq_len
            } else {
                meta.config.max_seq_len
            }
            .to_string();
            self.training.batch_size = trainer.batch_size.max(1).to_string();
            if trainer.max_steps > 0 {
                self.training.steps = trainer.max_steps.to_string();
                self.target_steps = trainer.max_steps;
            }
            if trainer.checkpoint_interval_steps > 0 {
                self.training.interval = trainer.checkpoint_interval_steps.to_string();
            }
            self.training.keep = trainer.keep_checkpoints.to_string();
            self.training.micro_batches = trainer.gradient_accumulation_steps.max(1).to_string();
        } else {
            self.training.seq_len = meta.config.max_seq_len.to_string();
        }
        if let Some(ref data_path) = meta.dataset_path {
            if Path::new(data_path).exists() && self.training.data != *data_path {
                self.training.data = data_path.clone();
                self.training.expected_data_sha256.clear();
            }
        }
        if let Some(step_dir) = resolved.parent() {
            if step_dir
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("step_"))
            {
                if let Some(base_ckpt_dir) = step_dir.parent() {
                    let dir_str = base_ckpt_dir.display().to_string();
                    self.training.checkpoint_dir = dir_str.clone();
                    self.checkpoints_dir = dir_str.clone();
                    self.record_recent_checkpoint_dir(&dir_str);
                }
            }
        }
        self.current_step = meta.step;
        true
    }

    /// Populates Compute Planner fields from a loaded or newly generated execution plan.
    pub fn hydrate_planner_from_plan(
        &mut self,
        plan: &MultiGpuExecutionPlan,
        source_path: Option<&Path>,
    ) {
        if let Some(path) = source_path {
            self.planner_plan_path = path.display().to_string();
        }
        if !plan.model_name.trim().is_empty() {
            self.planner_model = plan.model_name.clone();
        }
        self.planner_split_mode = match plan.split_mode {
            zigma_core::compute::SplitMode::Layer => "layer".into(),
            zigma_core::compute::SplitMode::Row => "row".into(),
        };
        if let Some(split_layer) = plan.planned_layer_split() {
            self.planner_split_layer = split_layer.to_string();
        }
        if let Some(fractions) = plan.planned_tensor_split() {
            self.planner_tensor_split = fractions
                .iter()
                .map(|f| f.to_string())
                .collect::<Vec<_>>()
                .join(",");
        }
        if let Some(ref spec) = plan.model_spec {
            self.planner_layers = spec.num_layers.to_string();
            self.planner_heads = spec.num_attention_heads.to_string();
            self.planner_kv_heads = spec.num_kv_heads.to_string();
            self.planner_hidden = spec.hidden_dim.to_string();
            self.planner_ff = spec.intermediate_dim.to_string();
            if let Some(vocab_size) = spec.vocab_size {
                self.planner_vocab_size = vocab_size.to_string();
            }
        } else if let Some(max_end) = plan
            .memory_plan
            .devices
            .iter()
            .filter_map(|d| d.assigned_layer_range.map(|(_, end)| end))
            .max()
        {
            self.planner_layers = max_end.saturating_add(1).to_string();
        }
        if let Some(batch) = plan.batch_size {
            self.planner_batch = batch.to_string();
        }
        if let Some(seq) = plan.seq_len {
            self.planner_seq = seq.to_string();
        }
        let mib = 1024 * 1024;
        if let Some(coord) = plan.memory_plan.devices.first() {
            let free_mib = coord.available_free_bytes / mib;
            if free_mib > 0 {
                self.planner_coordinator_free = free_mib.to_string();
                if self
                    .planner_coordinator_vram
                    .trim()
                    .parse::<u64>()
                    .is_ok_and(|total| total < free_mib)
                {
                    self.planner_coordinator_vram = free_mib.to_string();
                }
            }
        }
        if let Some(worker) = plan.memory_plan.devices.get(1) {
            let free_mib = worker.available_free_bytes / mib;
            if free_mib > 0 {
                self.planner_worker_free = free_mib.to_string();
                if self
                    .planner_worker_vram
                    .trim()
                    .parse::<u64>()
                    .is_ok_and(|total| total < free_mib)
                {
                    self.planner_worker_vram = free_mib.to_string();
                }
            }
            if !worker.device_name.trim().is_empty() {
                self.planner_worker_adapter = worker.device_name.clone();
            }
        }
        if let Some(link) = plan.topology.links.values().next() {
            self.planner_link_bandwidth = format!("{}", link.bandwidth_gbps);
            self.planner_link_latency = format!("{}", link.latency_us);
            self.planner_link_p2p = link.p2p_supported;
        }
        if let Some(ref lp) = plan.lora_plan {
            self.planner_lora_mode = match lp.requested_mode {
                zigma_core::compute::LoraApplyMode::Immediately => "immediately".into(),
                zigma_core::compute::LoraApplyMode::Runtime => "runtime".into(),
            };
            if lp.rank > 0 {
                self.planner_lora_rank = lp.rank.to_string();
            }
            if lp.alpha.is_finite() && lp.alpha > 0.0 {
                self.planner_lora_alpha = format!("{}", lp.alpha);
            }
            if !lp.target_modules.is_empty() {
                self.planner_lora_targets = lp.target_modules.join(",");
            }
        } else {
            self.planner_lora_rank = "0".into();
        }
    }

    /// Hydrates `TrainingForm`, planner inputs, and worker/checkpoint fields from an argv vector.
    pub fn hydrate_from_argv(&mut self, argv: &[String]) -> Result<usize, String> {
        if argv.is_empty() {
            return Err("argv slice is empty".into());
        }

        let mut model_size: Option<String> = None;
        let mut overrides: Vec<(&'static str, String)> = Vec::new();
        let mut applied_flags = 0usize;

        let mut index = 0usize;
        while index < argv.len() {
            let token = argv[index].as_str();
            if token == "--" || token == "train" || token == "cargo" || token == "run" {
                index += 1;
                continue;
            }
            if !token.starts_with("--") {
                index += 1;
                continue;
            }

            let (flag, inline_val) = match token.split_once('=') {
                Some((key, val)) => (key, Some(val.to_string())),
                None => (token, None),
            };

            let take_val = |idx: &mut usize| -> Result<String, String> {
                if let Some(val) = inline_val.clone() {
                    return Ok(val);
                }
                let next_idx = *idx + 1;
                if next_idx >= argv.len() {
                    return Err(format!("missing value for flag {flag}"));
                }
                *idx += 1;
                Ok(argv[next_idx].clone())
            };

            match flag {
                "--train" => {
                    self.training.training_mode = "text".into();
                    applied_flags += 1;
                }
                "--train-vision" => {
                    self.training.training_mode = "vlm".into();
                    applied_flags += 1;
                }
                "--vision-data" => {
                    self.training.vision_data = take_val(&mut index)?;
                    self.training.training_mode = "vlm".into();
                    applied_flags += 1;
                }
                "--val-vision-data" => {
                    self.training.val_vision_data = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--vision-checkpoint" => {
                    self.training.vision_checkpoint = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--clip-vision-model" => {
                    self.training.clip_vision_model = take_val(&mut index)?;
                    self.training.training_mode = "vlm".into();
                    applied_flags += 1;
                }
                "--freeze-llm" => {
                    self.training.freeze_llm = true;
                    applied_flags += 1;
                }
                "--vision-lr" => {
                    self.training.vision_lr = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--llm-lr" => {
                    self.training.llm_lr = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--vision-image-size" => {
                    self.training.vision_image_size = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--vision-patch-size" => {
                    self.training.vision_patch_size = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--vision-dim" => {
                    self.training.vision_dim = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--vision-layers" => {
                    self.training.vision_layers = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--vision-heads" => {
                    self.training.vision_heads = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--training-backend" | "--backend" => {
                    let value = take_val(&mut index)?;
                    self.training.backend = value;
                    applied_flags += 1;
                }
                "--worker-backend" => {
                    let value = take_val(&mut index)?.trim().to_ascii_lowercase();
                    if matches!(
                        value.as_str(),
                        "auto" | "native-cuda" | "metal" | "cuda" | "wgpu" | "cpu"
                    ) {
                        self.training.worker_backend = value;
                    }
                    applied_flags += 1;
                }
                "--learning-rate" | "--lr" => {
                    let value = take_val(&mut index)?;
                    self.training.learning_rate = value;
                    applied_flags += 1;
                }
                "--grad-clip" => {
                    let value = take_val(&mut index)?;
                    self.training.grad_clip = value;
                    applied_flags += 1;
                }
                "--boundary-dtype" => {
                    let value = take_val(&mut index)?.trim().to_ascii_lowercase();
                    if matches!(value.as_str(), "bf16" | "fp16" | "int8" | "f32") {
                        self.training.boundary_dtype = value;
                    }
                    applied_flags += 1;
                }
                "--model-size" | "--preset" => {
                    let value = take_val(&mut index)?;
                    model_size = Some(value);
                    applied_flags += 1;
                }
                "--tokenizer" => {
                    let value = take_val(&mut index)?;
                    self.training.tokenizer = value;
                    applied_flags += 1;
                }
                "--denoise" => {
                    self.training.denoise_mode = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--denoise-mask-ratio" => {
                    self.training.denoise_mask_ratio = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--denoise-swap-prob" => {
                    self.training.denoise_swap_prob = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--denoise-drop-prob" => {
                    self.training.denoise_drop_prob = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--denoise-typo-prob" => {
                    self.training.denoise_typo_prob = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--denoise-latent-sigma" => {
                    self.training.denoise_latent_sigma = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--denoise-latent-dropout" => {
                    self.training.denoise_latent_dropout = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--patch-stride" => {
                    self.training.patch_stride = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--patch-layout" => {
                    self.training.patch_layout = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--patch-utf8-safe" => {
                    self.training.patch_utf8_safe =
                        take_val(&mut index)?.parse::<bool>().unwrap_or(true);
                    applied_flags += 1;
                }
                "--tokenizer-path" => {
                    let value = take_val(&mut index)?;
                    self.training.tokenizer_path = value.clone();
                    self.inference_tokenizer_path = value;
                    applied_flags += 1;
                }
                "--split-mode" => {
                    let value = take_val(&mut index)?;
                    self.training.split_mode = value.clone();
                    self.planner_split_mode = value;
                    applied_flags += 1;
                }
                "--stage-split-layer" | "--split-layer" => {
                    let value = take_val(&mut index)?;
                    self.training.stage_split_layer = value.clone();
                    self.planner_split_layer = value;
                    applied_flags += 1;
                }
                "--tensor-split" => {
                    let value = take_val(&mut index)?;
                    self.training.tensor_split = value.clone();
                    self.planner_tensor_split = value;
                    applied_flags += 1;
                }
                "--from-plan" => {
                    let value = take_val(&mut index)?;
                    self.training.execution_plan = value.clone();
                    self.planner_plan_path = value;
                    applied_flags += 1;
                }
                "--lora-patches" => {
                    self.training.lora_patches = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--data" => {
                    self.training.data = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--val-data" => {
                    self.training.val_data = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--checkpoint-dir" => {
                    let value = take_val(&mut index)?;
                    self.training.checkpoint_dir = value.clone();
                    self.checkpoints_dir = value.clone();
                    self.record_recent_checkpoint_dir(&value);
                    applied_flags += 1;
                }
                "--arch-worker" | "--worker" => {
                    let value = take_val(&mut index)?;
                    self.training.distributed = true;
                    self.training.worker = value.clone();
                    self.worker_endpoint = value;
                    applied_flags += 1;
                }
                "--rpc-token" | "--auth-token" => {
                    let value = take_val(&mut index)?;
                    crate::rpc_token::set(&value);
                    applied_flags += 1;
                }
                "--resume" => {
                    self.training.resume = take_val(&mut index)?;
                    self.training.warm_start.clear();
                    applied_flags += 1;
                }
                "--warm-start" => {
                    self.training.warm_start = take_val(&mut index)?;
                    self.training.resume.clear();
                    applied_flags += 1;
                }
                "--expected-data-sha256" => {
                    self.training.expected_data_sha256 = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--steps" => {
                    let value = take_val(&mut index)?;
                    if let Ok(parsed) = value.parse::<usize>() {
                        self.target_steps = parsed;
                    }
                    self.training.steps = value;
                    applied_flags += 1;
                }
                "--checkpoint-interval" => {
                    self.training.interval = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--keep-checkpoints" => {
                    self.training.keep = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--eval-interval" => {
                    self.training.eval_interval = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--eval-steps" => {
                    self.training.eval_steps = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--batch-size" => {
                    let value = take_val(&mut index)?;
                    self.training.batch_size = value.clone();
                    self.planner_batch = value;
                    applied_flags += 1;
                }
                "--micro-batches" => {
                    self.training.micro_batches = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--seed" => {
                    self.training.seed = take_val(&mut index)?;
                    applied_flags += 1;
                }
                "--seq-len" => {
                    overrides.push(("seq_len", take_val(&mut index)?));
                    applied_flags += 1;
                }
                "--vocab-size" => {
                    overrides.push(("vocab_size", take_val(&mut index)?));
                    applied_flags += 1;
                }
                "--d-model" => {
                    overrides.push(("d_model", take_val(&mut index)?));
                    applied_flags += 1;
                }
                "--num-layers" => {
                    overrides.push(("layers", take_val(&mut index)?));
                    applied_flags += 1;
                }
                "--num-heads" => {
                    overrides.push(("heads", take_val(&mut index)?));
                    applied_flags += 1;
                }
                "--d-ff" => {
                    overrides.push(("d_ff", take_val(&mut index)?));
                    applied_flags += 1;
                }
                _ => {}
            }
            index += 1;
        }

        if applied_flags == 0 {
            return Err("no recognized zigma-cli training flags found".into());
        }

        if let Some(preset) = model_size {
            self.training.apply_preset(&preset);
        }

        for (key, value) in overrides {
            match key {
                "seq_len" => {
                    self.training.seq_len = value.clone();
                    self.planner_seq = value;
                }
                "vocab_size" => {
                    self.training.vocab_size = value.clone();
                    self.planner_vocab_size = value;
                }
                "d_model" => {
                    self.training.d_model = value.clone();
                    self.planner_hidden = value;
                }
                "layers" => {
                    self.training.layers = value.clone();
                    self.planner_layers = value;
                }
                "heads" => {
                    self.training.heads = value.clone();
                    self.planner_heads = value.clone();
                    self.planner_kv_heads = value;
                }
                "d_ff" => {
                    self.training.d_ff = value.clone();
                    self.planner_ff = value;
                }
                _ => {}
            }
        }

        if self.training.worker.trim().is_empty() && self.training.distributed {
            self.training.worker = self.worker_endpoint.clone();
        }
        Ok(applied_flags)
    }

    /// Evaluates whether the NaN / 3× loss-spike circuit breaker should halt training.
    pub fn check_circuit_breaker(&mut self, step: usize, loss: f32) -> Option<String> {
        if !self.circuit_breaker_enabled {
            return None;
        }
        if !loss.is_finite() {
            let msg = format!("Circuit breaker tripped at step {step}: non-finite loss ({loss})");
            self.circuit_breaker_triggered = Some(msg.clone());
            return Some(msg);
        }
        let sample_count = self.loss_points.len();
        if sample_count >= 5 {
            let window_start = sample_count.saturating_sub(20);
            let window = &self.loss_points[window_start..sample_count];
            let avg = window.iter().map(|pt| pt[1]).sum::<f64>() / window.len() as f64;
            if avg.is_finite() && avg > 0.0 && f64::from(loss) > 3.0 * avg {
                let msg = format!(
                    "Circuit breaker tripped at step {step}: loss {loss:.4} exceeded 3x moving avg ({avg:.4})"
                );
                self.circuit_breaker_triggered = Some(msg.clone());
                return Some(msg);
            }
        }
        None
    }
}

/// Splits a shell command string into argv tokens, handling quotes and line-continuation backslashes.
pub fn parse_shell_words(input: &str) -> Vec<String> {
    let normalized = input.replace("\\\n", " ").replace("\\\r\n", " ");
    let mut words = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut has_token = false;

    for ch in normalized.chars() {
        if escaped {
            current.push(ch);
            escaped = false;
            has_token = true;
            continue;
        }
        match ch {
            '\\' if !in_single => {
                escaped = true;
                has_token = true;
            }
            '\'' if !in_double => {
                in_single = !in_single;
                has_token = true;
            }
            '"' if !in_single => {
                in_double = !in_double;
                has_token = true;
            }
            c if c.is_whitespace() && !in_single && !in_double => {
                if has_token {
                    words.push(std::mem::take(&mut current));
                    has_token = false;
                }
            }
            other => {
                current.push(other);
                has_token = true;
            }
        }
    }
    if has_token {
        words.push(current);
    }
    words
}

/// Computes an Exponential Moving Average over a `[step, value]` series (`alpha` in `[0.0, 0.99]`).
pub fn compute_ema(points: &[[f64; 2]], alpha: f32) -> Vec<[f64; 2]> {
    if points.is_empty() {
        return Vec::new();
    }
    let smoothing = f64::from(alpha.clamp(0.0, 0.99));
    let weight = 1.0 - smoothing;
    let mut out = Vec::with_capacity(points.len());
    let mut ema = points[0][1];
    out.push([points[0][0], ema]);
    for &[x, y] in &points[1..] {
        if y.is_finite() {
            ema = smoothing * ema + weight * y;
        }
        out.push([x, ema]);
    }
    out
}

/// Downsamples a sorted `[x, y]` series to at most `threshold` points using Largest-Triangle-Three-Buckets.
pub fn lttb_downsample(points: &[[f64; 2]], threshold: usize) -> Vec<[f64; 2]> {
    if threshold == 0 {
        return Vec::new();
    }
    if points.len() <= threshold || threshold < 3 {
        return points.to_vec();
    }

    let mut sampled = Vec::with_capacity(threshold);
    sampled.push(points[0]);

    let every = (points.len() - 2) as f64 / (threshold - 2) as f64;
    let mut a = 0usize;

    for bucket in 0..(threshold - 2) {
        let avg_range_start =
            (((bucket + 1) as f64 * every).floor() as usize + 1).min(points.len());
        let avg_range_end = (((bucket + 2) as f64 * every).floor() as usize + 1).min(points.len());
        let (avg_x, avg_y) = if avg_range_start < avg_range_end {
            let count = (avg_range_end - avg_range_start) as f64;
            let (sx, sy) = points[avg_range_start..avg_range_end]
                .iter()
                .fold((0.0, 0.0), |acc, pt| (acc.0 + pt[0], acc.1 + pt[1]));
            (sx / count, sy / count)
        } else {
            let last = points[points.len() - 1];
            (last[0], last[1])
        };

        let range_offs = ((bucket as f64 * every).floor() as usize + 1).min(points.len() - 1);
        let range_to = (((bucket + 1) as f64 * every).floor() as usize + 1).min(points.len());

        let [ax, ay] = points[a];
        let mut max_area = -1.0f64;
        let mut next_a = range_offs;
        for (idx, &[px, py]) in points[range_offs..range_to].iter().enumerate() {
            let area = ((ax - avg_x) * (py - ay) - (ax - px) * (avg_y - ay)).abs() * 0.5;
            if area > max_area {
                max_area = area;
                next_a = range_offs + idx;
            }
        }
        sampled.push(points[next_a]);
        a = next_a;
    }

    sampled.push(points[points.len() - 1]);
    sampled
}

/// Computes a lightweight directory signature from checkpoint subpaths and mtimes.
pub fn checkpoint_dir_signature(dir: &Path) -> u64 {
    let mut names = Vec::new();
    let mut hash: u64 = 14_695_981_039_346_656_037;

    // Direct checkpoint file or step folder
    let direct_ckpt = if dir.is_file() {
        Some(dir.to_path_buf())
    } else if dir.join("checkpoint.json").is_file() {
        Some(dir.join("checkpoint.json"))
    } else {
        None
    };

    if let Some(direct) = direct_ckpt {
        if let Ok(meta) = std::fs::metadata(&direct) {
            let mtime = meta
                .modified()
                .ok()
                .and_then(|ts| ts.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|dur| dur.as_nanos() as u64)
                .unwrap_or(0);
            names.push((direct.display().to_string(), meta.len(), mtime));
        }
    }

    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let ckpt = path.join("checkpoint.json");
            if let Ok(meta) = std::fs::metadata(&ckpt) {
                let mtime = meta
                    .modified()
                    .ok()
                    .and_then(|ts| ts.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|dur| dur.as_nanos() as u64)
                    .unwrap_or(0);
                names.push((
                    entry.file_name().to_string_lossy().into_owned(),
                    meta.len(),
                    mtime,
                ));
            }
        }
    }

    names.sort_by(|left, right| left.0.cmp(&right.0));
    for (name, len, mtime) in names {
        for byte in name.as_bytes() {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(1_099_511_628_211);
        }
        hash ^= len;
        hash = hash.wrapping_mul(1_099_511_628_211);
        hash ^= mtime;
        hash = hash.wrapping_mul(1_099_511_628_211);
    }
    hash
}

/// Parses a comma-separated list of positive finite float fractions (e.g. "1,1" or "3,1" or "0.75,0.25").
pub fn parse_tensor_split(input: &str) -> Option<Vec<f64>> {
    let parts: Vec<f64> = input
        .split(',')
        .filter_map(|s| s.trim().parse::<f64>().ok())
        .collect();
    if parts.len() >= 2 && parts.iter().all(|&v| v.is_finite() && v > 0.0) {
        Some(parts)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PortType {
    Model,
    Clip,
    Vae,
    Conditioning,
    Latent,
    Image,
    Mask,
    PromptText,
    MotionCtrl,
    MotionModule,
    VideoFrames,
    LoraStack,
    Float,
    Int,
    Bool,
    Text,
    Json,
}

impl PortType {
    /// Returns `true` when an output of type `self` can legally wire into an input of type `target`.
    pub fn is_compatible_with(self, target: PortType) -> bool {
        if self == target {
            return true;
        }
        matches!(
            (self, target),
            (PortType::Text, PortType::PromptText)
                | (PortType::PromptText, PortType::Text)
                | (PortType::MotionModule, PortType::MotionCtrl)
                | (PortType::MotionCtrl, PortType::MotionModule)
                | (PortType::Int, PortType::Float)
                | (PortType::Float, PortType::Int)
        )
    }

    pub fn short_label(self) -> &'static str {
        match self {
            PortType::Model => "MODEL",
            PortType::Clip => "CLIP",
            PortType::Vae => "VAE",
            PortType::Conditioning => "COND",
            PortType::Latent => "LATENT",
            PortType::Image => "IMAGE",
            PortType::Mask => "MASK",
            PortType::PromptText | PortType::Text => "TEXT",
            PortType::MotionCtrl | PortType::MotionModule => "MOTION",
            PortType::VideoFrames => "FRAMES",
            PortType::LoraStack => "LORA",
            PortType::Float => "FLOAT",
            PortType::Int => "INT",
            PortType::Bool => "BOOL",
            PortType::Json => "JSON",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StudioNodeKind {
    CheckpointLoader,
    LoraPatcher,
    ZigmaLlmExpander,
    ClipTextEncodePos,
    ClipTextEncodeNeg,
    EmptyLatentImage,
    LoadI2vImage,
    MotionModuleLoader,
    KSampler,
    VaeDecode,
    SavePreviewImage,
    VideoCombineSave,
    FloatConstant,
    IntConstant,
    MathExpression,
    CurveMapper,
    XyParamSweep,
    CompoundSubgraph,
    CustomWgsl,
    LtxDitLoader,
    LtxI2vSampler,
    LtxVaeDecode,
    StageToLoraDataset,
    McpToolNode,
}

impl StudioNodeKind {
    pub fn is_utility(self) -> bool {
        matches!(
            self,
            StudioNodeKind::FloatConstant
                | StudioNodeKind::IntConstant
                | StudioNodeKind::MathExpression
                | StudioNodeKind::CurveMapper
                | StudioNodeKind::XyParamSweep
        )
    }

    pub fn supports_inline_thumbnail(self) -> bool {
        matches!(
            self,
            StudioNodeKind::VaeDecode
                | StudioNodeKind::SavePreviewImage
                | StudioNodeKind::VideoCombineSave
                | StudioNodeKind::LoadI2vImage
                | StudioNodeKind::KSampler
                | StudioNodeKind::CustomWgsl
                | StudioNodeKind::LtxVaeDecode
                | StudioNodeKind::StageToLoraDataset
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphPort {
    pub name: String,
    pub port_type: PortType,
    #[serde(default)]
    pub param_key: Option<String>,
}

impl GraphPort {
    pub fn static_port(name: impl Into<String>, port_type: PortType) -> Self {
        Self {
            name: name.into(),
            port_type,
            param_key: None,
        }
    }

    pub fn promoted_param(key: impl Into<String>, port_type: PortType) -> Self {
        let key_str = key.into();
        Self {
            name: key_str.clone(),
            port_type,
            param_key: Some(key_str),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudioNode {
    pub id: usize,
    pub title: String,
    pub kind: StudioNodeKind,
    pub pos: [f32; 2],
    pub size: [f32; 2],
    pub placement_badge: String,
    pub inputs: Vec<GraphPort>,
    pub outputs: Vec<GraphPort>,
    pub last_ms: Option<f64>,
    #[serde(default)]
    pub exec_mode: crate::image_graph::NodeExecMode,
    #[serde(default)]
    pub custom_color: Option<[u8; 3]>,
    #[serde(default)]
    pub target_device: String,
    #[serde(default)]
    pub params: Vec<crate::image_graph::ParamSpec>,
    #[serde(default)]
    pub show_thumbnail: bool,
    #[serde(default)]
    pub subgraph: Option<crate::image_graph::CompoundSubgraphData>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphEdge {
    pub from_node: usize,
    pub from_output: usize,
    pub to_node: usize,
    pub to_input: usize,
    pub port_type: PortType,
}

#[derive(Debug, Clone)]
pub struct ImageLoraTrainerState {
    pub mode: String, // "image" or "video"
    pub model_path: String,
    pub motion_module_path: String,
    pub video_train_target: String, // "motion-lora", "joint-lora", "temporal-adapter"
    pub num_frames: String,
    pub frame_stride: String,
    pub image_dir: String,
    pub output_path: String,
    pub default_caption: String,
    pub resolution: String,
    pub rank: String,
    pub alpha: String,
    pub steps: String,
    pub micro_batches: String,
    pub learning_rate: String,
    pub min_snr_gamma: String,
    pub preview_interval: String,
    pub preview_prompt: String,
    pub base_storage_f16: bool,
    pub allow_cuda_sdxl: bool,
    pub execution_target: String,
    pub worker_endpoint: String,
    pub is_training: bool,
    pub current_step: usize,
    pub total_steps: usize,
    pub current_lr: f64,
    pub status_line: String,
    pub loss_points: Vec<[f64; 2]>,
    pub preview_png_bytes: Option<Vec<u8>>,
    pub preview_step: Option<usize>,
    pub finished_lora_path: Option<String>,
    pub auto_hot_reload_lora: bool,
}

impl Default for ImageLoraTrainerState {
    fn default() -> Self {
        Self {
            mode: "image".into(),
            model_path: "models/CyberRealistic_FINAL_FP16.safetensors".into(),
            motion_module_path: String::new(),
            video_train_target: "motion-lora".into(),
            num_frames: "8".into(),
            frame_stride: "2".into(),
            image_dir: "data/images".into(),
            output_path: "models/trained_image_lora.safetensors".into(),
            default_caption: "photo".into(),
            resolution: "512".into(),
            rank: "8".into(),
            alpha: "8.0".into(),
            steps: "200".into(),
            micro_batches: "1".into(),
            learning_rate: "1e-4".into(),
            min_snr_gamma: "5.0".into(),
            preview_interval: "50".into(),
            preview_prompt: "studio portrait, soft lighting".into(),
            base_storage_f16: false,
            allow_cuda_sdxl: false,
            execution_target: "local".into(),
            worker_endpoint: String::new(),
            is_training: false,
            current_step: 0,
            total_steps: 200,
            current_lr: 1e-4,
            status_line: "Ready to train Kohya SD 1.5 / SDXL LoRA adapter".into(),
            loss_points: Vec::new(),
            preview_png_bytes: None,
            preview_step: None,
            finished_lora_path: None,
            auto_hot_reload_lora: true,
        }
    }
}

/// Colored regional bounding box for spatial prompt conditioning in Image Studio viewport.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RegionalConditioningBox {
    pub label: String,
    pub prompt: String,
    /// Normalized `[x0, y0, x1, y1]` in `0.0..=1.0`.
    pub rect_norm: [f32; 4],
    pub color: [u8; 3],
}

impl Default for RegionalConditioningBox {
    fn default() -> Self {
        Self {
            label: "Region 1".into(),
            prompt: String::new(),
            rect_norm: [0.15, 0.15, 0.65, 0.65],
            color: [90, 210, 255],
        }
    }
}

#[derive(Debug, Clone)]
pub struct ScratchDitUiState {
    pub data_dir: String,
    pub val_dir: String,
    pub tokenizer_path: String,
    pub checkpoint_dir: String,
    pub warm_start: String,
    pub image_size: String,
    pub patch_size: String,
    pub dim: String,
    pub layers: String,
    pub heads: String,
    pub text_layers: String,
    pub latent_channels: String,
    pub vae_downsample: String,
    pub vae_steps: String,
    pub vae_path: String,
    pub steps: String,
    pub batch_size: String,
    pub learning_rate: String,
    pub grad_clip: String,
    pub caption_dropout: String,
    pub eval_interval: String,
    pub checkpoint_interval: String,
    pub prefer_metal: bool,
    pub dist_mode: String,
    pub worker_endpoint: String,
    pub split_layer: String,
    pub gen_checkpoint_dir: String,
    pub gen_prompt: String,
    pub gen_steps: String,
    pub gen_cfg_scale: String,
    pub gen_seed: String,
    pub gen_out_path: String,
    pub is_training: bool,
    pub is_generating: bool,
    pub status_line: String,
    pub preview_png_bytes: Option<Vec<u8>>,
    pub live_cli_summary: String,
    pub live_last_poll_ms: i64,
    pub live_preview_path: Option<PathBuf>,
}

impl Default for ScratchDitUiState {
    fn default() -> Self {
        Self {
            data_dir: "data/vision_v1/train".into(),
            val_dir: "data/vision_v1/val".into(),
            tokenizer_path: "data/master_v3/tokenizer-zigma-z2.json".into(),
            checkpoint_dir: "checkpoints/zigma_image_scratch".into(),
            warm_start: String::new(),
            image_size: "128".into(),
            patch_size: "2".into(),
            dim: "384".into(),
            layers: "12".into(),
            heads: "6".into(),
            text_layers: "4".into(),
            latent_channels: "8".into(),
            vae_downsample: "4".into(),
            vae_steps: "800".into(),
            vae_path: String::new(),
            steps: "5000".into(),
            batch_size: "4".into(),
            learning_rate: "2e-4".into(),
            grad_clip: "1.0".into(),
            caption_dropout: "0.10".into(),
            eval_interval: "250".into(),
            checkpoint_interval: "500".into(),
            prefer_metal: true,
            dist_mode: "local".into(),
            worker_endpoint: "http://127.0.0.1:50051".into(),
            split_layer: "6".into(),
            gen_checkpoint_dir: "checkpoints/zigma_image_scratch/step_00000500".into(),
            gen_prompt:
                "cinematic portrait photo in warm golden hour light, sharp focus, natural textures"
                    .into(),
            gen_steps: "30".into(),
            gen_cfg_scale: "3.5".into(),
            gen_seed: "42".into(),
            gen_out_path: "scratch_dit_output.png".into(),
            is_training: false,
            is_generating: false,
            status_line:
                "Ready — train a native Flow-Matching DiT from scratch (no SDXL, no LoRA).".into(),
            preview_png_bytes: None,
            live_cli_summary: String::new(),
            live_last_poll_ms: 0,
            live_preview_path: None,
        }
    }
}

/// Clamps deserialized or user-configured inpaint mask dimensions to a safe non-zero range
/// so corrupted profiles cannot underflow (`0 - 1`) or trigger multi-GiB allocations.
pub fn sanitize_inpaint_mask_size(size: (u32, u32)) -> (u32, u32) {
    let w = if size.0 == 0 {
        128
    } else {
        size.0.clamp(16, 1024)
    };
    let h = if size.1 == 0 {
        128
    } else {
        size.1.clamp(16, 1024)
    };
    (w, h)
}

#[derive(Debug, Clone)]
pub struct ImageStudioState {
    pub active_tab: String,
    pub lora_trainer: ImageLoraTrainerState,
    pub scratch_dit: ScratchDitUiState,
    pub nodes: Vec<StudioNode>,
    pub edges: Vec<GraphEdge>,
    pub selected_node: Option<usize>,
    pub dragging_link_from: Option<(usize, usize, PortType)>,
    pub canvas_pan: [f32; 2],
    pub canvas_zoom: f32,
    pub needs_auto_fit: bool,
    pub diffusion_engine_mode: String,
    pub active_execution_node: Option<usize>,
    pub pipeline_preset: String,
    pub model_path: String,
    pub lora_path: String,
    pub lora_scale: String,
    pub lora_mode: String,
    /// Additional stacked LoRA adapters `(path, scale_str)` applied after `lora_path`.
    pub extra_loras: Vec<(String, String)>,
    pub use_llm_expander: bool,
    pub llm_checkpoint: String,
    pub prompt: String,
    pub expanded_prompt: String,
    pub negative_prompt: String,
    pub width: String,
    pub height: String,
    pub steps: String,
    pub cfg_scale: String,
    pub sampler: String,
    pub scheduler: String,
    pub denoise: String,
    pub temperature: String,
    pub seed: String,
    pub execution_target: String,
    pub auto_fit_enabled: bool,
    pub is_generating: bool,
    pub current_step: usize,
    pub total_steps: usize,
    pub ms_per_step: f64,
    pub status_line: String,
    /// Last completed render PNG (preserved during generation so Split-Wipe "Before" captures it).
    pub latest_png_bytes: Option<Vec<u8>>,
    /// Ephemeral intermediate denoising preview PNG shown while `is_generating == true`.
    pub live_preview_png_bytes: Option<Vec<u8>>,
    pub latest_output_path: Option<String>,
    pub history: Vec<zigma_core::db::ImageGenerationRow>,
    // --- Video Generation (T2V / I2V) State ---
    pub workflow_mode: String,   // "t2i", "upscale", "t2v", "i2v", or "ltx"
    pub init_image_path: String, // Source PNG/JPG for Img2Img / High-Res Upscale
    pub upscale_factor: String,  // "2.0" default
    pub ltx_t5_path: String,     // Optional T5-XXL GGUF encoder for LTX-Video 2B
    pub ltx_vae_path: String,    // Optional separate LTX 3D Causal VAE .safetensors
    pub ltx_stg_scale: String,   // Spatiotemporal Guidance scale ("1.0" default)
    pub viewport_zoom: f32,      // 0.0 = Fit, 1.0 = 100%, 2.0 = 200%
    pub graph_undo_stack: Vec<(Vec<StudioNode>, Vec<GraphEdge>)>,
    pub graph_redo_stack: Vec<(Vec<StudioNode>, Vec<GraphEdge>)>,
    pub motion_module_path: String, // e.g. "models/mm_sd_v15_v2.safetensors"
    pub i2v_source_image_path: String, // Source PNG for Image-to-Video
    pub num_frames: String,         // "16" default
    pub fps: String,                // "12" default
    pub motion_scale: String,       // "1.05" default
    pub camera_motion: String, // "none", "zoom_in", "pan_left", "pan_right", "orbit", "subtle_breathe"
    pub i2v_noise_aug: String, // "0.18" default
    pub video_frames_png: Vec<Vec<u8>>, // Decoded PNG frames for live looping playback
    pub video_frames_rev: u64,          // Monotonic revision bumped when `video_frames_png` changes
    pub video_playing: bool,
    pub active_video_frame_idx: usize,
    pub last_frame_tick_ms: i64,
    // --- Inpainting Mask Canvas State ---
    pub inpaint_mode: bool,
    pub inpaint_brush_radius: f32,
    pub inpaint_brush_hardness: f32,
    pub inpaint_erase: bool,
    pub inpaint_mask_size: (u32, u32),
    pub inpaint_mask: Vec<u8>,
    pub inpaint_mask_rev: u64,
    // --- Phase 5: Split Wipe, Outpaint & Regional Conditioning ---
    pub previous_png_bytes: Option<Vec<u8>>,
    pub viewport_split_compare: bool,
    pub viewport_split_ratio: f32,
    pub outpaint_pad: [u32; 4], // [left, right, top, bottom]
    pub regional_boxes: Vec<RegionalConditioningBox>,
    // --- ControlNet / Reference Conditioning State ---
    pub control_image_path: String,
    pub control_mode: String, // "canny", "softedge", "depth", "reference"
    pub control_strength: String, // "0.65" default
    // --- Phase 2: Dirty-Hash Cache, Per-Node Telemetry & Fast-Draft Preview ---
    pub node_lifecycle: std::collections::HashMap<usize, crate::image_graph::NodeLifecycleState>,
    pub node_vram_mib: std::collections::HashMap<usize, f64>,
    pub total_estimated_vram_mib: f64,
    pub vram_plan_warning: Option<String>,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_used_mb: f64,
    pub cache_entries: usize,
    pub vram_fits_local: bool,
    pub draft_mode_on_drag: bool,
    pub draft_pending_full_pass: bool,
    pub draft_active_pass: bool,
    pub last_draft_dispatch_ms: i64,
    // --- Phase 3: Multi-Select, Compound Subgraph Drill-In & Form-Mode Workbench ---
    pub selected_nodes: Vec<usize>,
    pub subgraph_nav_stack: Vec<usize>,
    pub simple_form_mode: bool,
    // --- Phase 6: Natural-Language Agent Graph Co-Pilot ---
    pub copilot_prompt: String,
    pub copilot_last_summary: String,
}

impl Default for ImageStudioState {
    fn default() -> Self {
        let mut model_candidates: Vec<PathBuf> = Vec::new();
        if let Some(dir) = std::env::var_os("ZIGMA_MODELS_DIR") {
            let base = PathBuf::from(dir);
            model_candidates.push(base.join("sdxl_base_1.0.safetensors"));
            model_candidates.push(base.join("sd_v1_5.safetensors"));
        }
        model_candidates.push(PathBuf::from("models/sdxl_base_1.0.safetensors"));
        model_candidates.push(PathBuf::from("checkpoints/sdxl_base_1.0.safetensors"));
        let default_model = model_candidates
            .into_iter()
            .find(|p| p.is_file())
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "models/sdxl_base_1.0.safetensors".to_string());

        Self {
            active_tab: "graph".into(),
            lora_trainer: ImageLoraTrainerState {
                model_path: default_model.clone(),
                ..Default::default()
            },
            scratch_dit: ScratchDitUiState::default(),
            nodes: default_comfy_graph_nodes(),
            edges: default_comfy_graph_edges(),
            selected_node: Some(6),
            dragging_link_from: None,
            canvas_pan: [0.0, 0.0],
            canvas_zoom: 1.0,
            needs_auto_fit: true,
            diffusion_engine_mode: "safetensors-candle".into(),
            active_execution_node: None,
            pipeline_preset: "SD 1.5 512x512".into(),
            model_path: default_model,
            lora_path: String::new(),
            lora_scale: "0.85".into(),
            lora_mode: "runtime".into(),
            extra_loras: Vec::new(),
            use_llm_expander: false,
            llm_checkpoint: String::new(),
            prompt: "cinematic alpine lake at golden hour, volumetric lighting, ultra-detailed"
                .into(),
            expanded_prompt: String::new(),
            negative_prompt: "blurry, low quality, deformed, watermark, oversaturated, artifacts"
                .into(),
            width: "512".into(),
            height: "512".into(),
            steps: "20".into(),
            cfg_scale: "7.0".into(),
            sampler: "dpmpp_2m".into(),
            scheduler: "karras".into(),
            denoise: "1.00".into(),
            temperature: "0.70".into(),
            seed: "42".into(),
            execution_target: "split-auto-fit".into(),
            auto_fit_enabled: true,
            is_generating: false,
            current_step: 0,
            total_steps: 20,
            ms_per_step: 0.0,
            status_line: "Graph ready — 9 nodes linked (execution target is capability-selected)"
                .into(),
            latest_png_bytes: None,
            live_preview_png_bytes: None,
            latest_output_path: None,
            history: Vec::new(),
            workflow_mode: "t2i".into(),
            init_image_path: String::new(),
            upscale_factor: "2.0".into(),
            ltx_t5_path: String::new(),
            ltx_vae_path: String::new(),
            ltx_stg_scale: "1.0".into(),
            viewport_zoom: 0.0,
            graph_undo_stack: Vec::new(),
            graph_redo_stack: Vec::new(),
            motion_module_path: String::new(),
            i2v_source_image_path: String::new(),
            num_frames: "16".into(),
            fps: "12".into(),
            motion_scale: "1.05".into(),
            camera_motion: "zoom_in".into(),
            i2v_noise_aug: "0.18".into(),
            video_frames_png: Vec::new(),
            video_frames_rev: 0,
            video_playing: true,
            active_video_frame_idx: 0,
            last_frame_tick_ms: 0,
            inpaint_mode: false,
            inpaint_brush_radius: 0.06,
            inpaint_brush_hardness: 0.85,
            inpaint_erase: false,
            inpaint_mask_size: (128, 128),
            inpaint_mask: Vec::new(),
            inpaint_mask_rev: 0,
            previous_png_bytes: None,
            viewport_split_compare: false,
            viewport_split_ratio: 0.5,
            outpaint_pad: [0, 0, 0, 0],
            regional_boxes: Vec::new(),
            control_image_path: String::new(),
            control_mode: "canny".into(),
            control_strength: "0.65".into(),
            node_lifecycle: std::collections::HashMap::new(),
            node_vram_mib: std::collections::HashMap::new(),
            total_estimated_vram_mib: 0.0,
            vram_plan_warning: None,
            cache_hits: 0,
            cache_misses: 0,
            cache_used_mb: 0.0,
            cache_entries: 0,
            vram_fits_local: true,
            draft_mode_on_drag: false,
            draft_pending_full_pass: false,
            draft_active_pass: false,
            last_draft_dispatch_ms: 0,
            selected_nodes: Vec::new(),
            subgraph_nav_stack: Vec::new(),
            simple_form_mode: false,
            copilot_prompt: String::new(),
            copilot_last_summary: String::new(),
        }
    }
}

pub fn default_comfy_graph_nodes() -> Vec<StudioNode> {
    let mut nodes = vec![
        StudioNode {
            id: 0,
            title: "Load Safetensors Checkpoint".into(),
            kind: StudioNodeKind::CheckpointLoader,
            pos: [20.0, 26.0],
            size: [228.0, 118.0],
            placement_badge: "VRAM Tier 1 (Auto-Fit)".into(),
            inputs: vec![],
            outputs: vec![
                GraphPort::static_port("MODEL", PortType::Model),
                GraphPort::static_port("CLIP", PortType::Clip),
                GraphPort::static_port("VAE", PortType::Vae),
            ],
            last_ms: None,
            exec_mode: crate::image_graph::NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: Vec::new(),
            show_thumbnail: false,
            subgraph: None,
        },
        StudioNode {
            id: 1,
            title: "LoRA Adapter Patcher".into(),
            kind: StudioNodeKind::LoraPatcher,
            pos: [285.0, 20.0],
            size: [215.0, 110.0],
            placement_badge: "Dynamic / Static".into(),
            inputs: vec![
                GraphPort::static_port("model", PortType::Model),
                GraphPort::static_port("clip", PortType::Clip),
            ],
            outputs: vec![
                GraphPort::static_port("MODEL", PortType::Model),
                GraphPort::static_port("CLIP", PortType::Clip),
            ],
            last_ms: None,
            exec_mode: crate::image_graph::NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: Vec::new(),
            show_thumbnail: false,
            subgraph: None,
        },
        StudioNode {
            id: 2,
            title: "Zigma LLM Prompt Expander".into(),
            kind: StudioNodeKind::ZigmaLlmExpander,
            pos: [20.0, 175.0],
            size: [228.0, 108.0],
            placement_badge: "Prompt expansion (local or remote)".into(),
            inputs: vec![],
            outputs: vec![GraphPort::static_port("STRING", PortType::PromptText)],
            last_ms: None,
            exec_mode: crate::image_graph::NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: Vec::new(),
            show_thumbnail: false,
            subgraph: None,
        },
        StudioNode {
            id: 3,
            title: "CLIP Text Encode (+)".into(),
            kind: StudioNodeKind::ClipTextEncodePos,
            pos: [285.0, 152.0],
            size: [215.0, 105.0],
            placement_badge: "Conditioning stage (planned by target)".into(),
            inputs: vec![
                GraphPort::static_port("clip", PortType::Clip),
                GraphPort::static_port("text", PortType::PromptText),
            ],
            outputs: vec![GraphPort::static_port(
                "CONDITIONING",
                PortType::Conditioning,
            )],
            last_ms: None,
            exec_mode: crate::image_graph::NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: Vec::new(),
            show_thumbnail: false,
            subgraph: None,
        },
        StudioNode {
            id: 4,
            title: "CLIP Text Encode (-)".into(),
            kind: StudioNodeKind::ClipTextEncodeNeg,
            pos: [285.0, 276.0],
            size: [215.0, 96.0],
            placement_badge: "Conditioning stage (planned by target)".into(),
            inputs: vec![GraphPort::static_port("clip", PortType::Clip)],
            outputs: vec![GraphPort::static_port(
                "CONDITIONING",
                PortType::Conditioning,
            )],
            last_ms: None,
            exec_mode: crate::image_graph::NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: Vec::new(),
            show_thumbnail: false,
            subgraph: None,
        },
        StudioNode {
            id: 5,
            title: "Empty Latent Image".into(),
            kind: StudioNodeKind::EmptyLatentImage,
            pos: [285.0, 390.0],
            size: [215.0, 92.0],
            placement_badge: "1024x1024 [4,128,128]".into(),
            inputs: vec![],
            outputs: vec![GraphPort::static_port("LATENT", PortType::Latent)],
            last_ms: None,
            exec_mode: crate::image_graph::NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: Vec::new(),
            show_thumbnail: false,
            subgraph: None,
        },
        StudioNode {
            id: 6,
            title: "KSampler (CubeCL / WGPU)".into(),
            kind: StudioNodeKind::KSampler,
            pos: [540.0, 125.0],
            size: [230.0, 175.0],
            placement_badge: "Auto-fit execution stage".into(),
            inputs: vec![
                GraphPort::static_port("model", PortType::Model),
                GraphPort::static_port("positive", PortType::Conditioning),
                GraphPort::static_port("negative", PortType::Conditioning),
                GraphPort::static_port("latent_image", PortType::Latent),
            ],
            outputs: vec![GraphPort::static_port("LATENT", PortType::Latent)],
            last_ms: None,
            exec_mode: crate::image_graph::NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: Vec::new(),
            show_thumbnail: false,
            subgraph: None,
        },
        StudioNode {
            id: 7,
            title: "VAE Decode (Tiled FP32)".into(),
            kind: StudioNodeKind::VaeDecode,
            pos: [805.0, 135.0],
            size: [205.0, 105.0],
            placement_badge: "Tiled decode (planned by target)".into(),
            inputs: vec![
                GraphPort::static_port("samples", PortType::Latent),
                GraphPort::static_port("vae", PortType::Vae),
            ],
            outputs: vec![GraphPort::static_port("IMAGE", PortType::Image)],
            last_ms: None,
            exec_mode: crate::image_graph::NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: Vec::new(),
            show_thumbnail: false,
            subgraph: None,
        },
        StudioNode {
            id: 8,
            title: "Preview & SQLite Save".into(),
            kind: StudioNodeKind::SavePreviewImage,
            pos: [805.0, 275.0],
            size: [205.0, 96.0],
            placement_badge: ".zigma/outputs/*.png".into(),
            inputs: vec![GraphPort::static_port("images", PortType::Image)],
            outputs: vec![],
            last_ms: None,
            exec_mode: crate::image_graph::NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: Vec::new(),
            show_thumbnail: false,
            subgraph: None,
        },
    ];
    for node in &mut nodes {
        crate::image_graph::ensure_default_params(node);
    }
    nodes
}

pub fn default_comfy_graph_edges() -> Vec<GraphEdge> {
    vec![
        GraphEdge {
            from_node: 0,
            from_output: 0,
            to_node: 1,
            to_input: 0,
            port_type: PortType::Model,
        },
        GraphEdge {
            from_node: 0,
            from_output: 1,
            to_node: 1,
            to_input: 1,
            port_type: PortType::Clip,
        },
        GraphEdge {
            from_node: 1,
            from_output: 0,
            to_node: 6,
            to_input: 0,
            port_type: PortType::Model,
        },
        GraphEdge {
            from_node: 1,
            from_output: 1,
            to_node: 3,
            to_input: 0,
            port_type: PortType::Clip,
        },
        GraphEdge {
            from_node: 1,
            from_output: 1,
            to_node: 4,
            to_input: 0,
            port_type: PortType::Clip,
        },
        GraphEdge {
            from_node: 2,
            from_output: 0,
            to_node: 3,
            to_input: 1,
            port_type: PortType::PromptText,
        },
        GraphEdge {
            from_node: 3,
            from_output: 0,
            to_node: 6,
            to_input: 1,
            port_type: PortType::Conditioning,
        },
        GraphEdge {
            from_node: 4,
            from_output: 0,
            to_node: 6,
            to_input: 2,
            port_type: PortType::Conditioning,
        },
        GraphEdge {
            from_node: 5,
            from_output: 0,
            to_node: 6,
            to_input: 3,
            port_type: PortType::Latent,
        },
        GraphEdge {
            from_node: 6,
            from_output: 0,
            to_node: 7,
            to_input: 0,
            port_type: PortType::Latent,
        },
        GraphEdge {
            from_node: 0,
            from_output: 2,
            to_node: 7,
            to_input: 1,
            port_type: PortType::Vae,
        },
        GraphEdge {
            from_node: 7,
            from_output: 0,
            to_node: 8,
            to_input: 0,
            port_type: PortType::Image,
        },
    ]
}

pub fn default_comfy_video_graph_nodes(is_i2v: bool) -> Vec<StudioNode> {
    let mut nodes = default_comfy_graph_nodes();

    if is_i2v {
        if let Some(latent_node) = nodes.iter_mut().find(|n| n.id == 5) {
            latent_node.title = "Load Source Image (2D Motion Anchor)".into();
            latent_node.kind = StudioNodeKind::LoadI2vImage;
            latent_node.placement_badge = "Skips diffusion -> 2D pan/zoom".into();
        }
    } else if let Some(latent_node) = nodes.iter_mut().find(|n| n.id == 5) {
        latent_node.title = "Empty Video Latent (2D Motion Keyframe)".into();
        latent_node.placement_badge = "Single keyframe + 2D pan/zoom".into();
    }

    if let Some(save_node) = nodes.iter_mut().find(|n| n.id == 8) {
        save_node.title = "2D Camera Motion Export (GIF / MP4)".into();
        save_node.kind = StudioNodeKind::VideoCombineSave;
        save_node.placement_badge = "Bilinear pan/zoom post-process".into();
        save_node.params = crate::image_graph::default_params_for_kind(save_node.kind);
    }

    nodes
}

pub fn default_comfy_video_graph_edges() -> Vec<GraphEdge> {
    default_comfy_graph_edges()
}

/// Neural Video (T2V or I2V) graph with `MotionModuleLoader` wired between `LoraPatcher` and `KSampler`.
pub fn default_neural_video_graph_nodes(is_i2v: bool) -> Vec<StudioNode> {
    let mut nodes = default_comfy_graph_nodes();
    if is_i2v {
        if let Some(latent_node) = nodes.iter_mut().find(|n| n.id == 5) {
            latent_node.title = "Load Source Image (Neural I2V)".into();
            latent_node.kind = StudioNodeKind::LoadI2vImage;
            latent_node.placement_badge = "Latent Frame-0 Anchor".into();
            latent_node.params = crate::image_graph::default_params_for_kind(latent_node.kind);
        }
    } else if let Some(latent_node) = nodes.iter_mut().find(|n| n.id == 5) {
        latent_node.title = "Empty Video Latent (5D)".into();
        latent_node.placement_badge = "Correlated Temporal Noise".into();
    }
    if let Some(save_node) = nodes.iter_mut().find(|n| n.id == 8) {
        save_node.title = "Neural Video Save (GIF / MP4)".into();
        save_node.kind = StudioNodeKind::VideoCombineSave;
        save_node.placement_badge = "3D UNet Spatiotemporal".into();
        save_node.params = crate::image_graph::default_params_for_kind(save_node.kind);
    }
    nodes.push(StudioNode {
        id: 9,
        title: "AnimateDiff Motion Module".into(),
        kind: StudioNodeKind::MotionModuleLoader,
        pos: [520.0, 20.0],
        size: [210.0, 96.0],
        placement_badge: "1D Temporal Attention".into(),
        inputs: vec![GraphPort::static_port("MODEL", PortType::Model)],
        outputs: vec![GraphPort::static_port("MODEL", PortType::Model)],
        last_ms: None,
        exec_mode: crate::image_graph::NodeExecMode::Active,
        custom_color: None,
        target_device: String::new(),
        params: crate::image_graph::default_params_for_kind(StudioNodeKind::MotionModuleLoader),
        show_thumbnail: false,
        subgraph: None,
    });
    nodes
}

pub fn default_neural_video_graph_edges() -> Vec<GraphEdge> {
    let mut edges = default_comfy_graph_edges();
    // Rewire LoraPatcher(1) -> MotionModuleLoader(9) -> KSampler(6)
    for e in &mut edges {
        if e.from_node == 1 && e.to_node == 6 && e.port_type == PortType::Model {
            e.to_node = 9;
            e.to_input = 0;
        }
    }
    edges.push(GraphEdge {
        from_node: 9,
        from_output: 0,
        to_node: 6,
        to_input: 0,
        port_type: PortType::Model,
    });
    edges
}

/// High-Resolution Image Upscaling & Img2Img Refinement graph.
pub fn default_upscale_graph_nodes() -> Vec<StudioNode> {
    let mut nodes = default_comfy_graph_nodes();
    if let Some(latent_node) = nodes.iter_mut().find(|n| n.id == 5) {
        latent_node.title = "Upscale Source + VAE Encode".into();
        latent_node.placement_badge = "Lanczos3 -> Latent Refine".into();
    }
    if let Some(sampler_node) = nodes.iter_mut().find(|n| n.id == 6) {
        sampler_node.title = "Hi-Res KSampler (Img2Img)".into();
        sampler_node.placement_badge = "Denoise 0.35 Detail Pass".into();
    }
    if let Some(save_node) = nodes.iter_mut().find(|n| n.id == 8) {
        save_node.title = "Save Upscaled PNG".into();
        save_node.placement_badge = "2x / 4x Hi-Res Output".into();
    }
    nodes
}

pub fn default_upscale_graph_edges() -> Vec<GraphEdge> {
    default_comfy_graph_edges()
}

/// Native LTX-Video 2B (3D-RoPE Rectified-Flow DiT + T5-XXL GGUF + 3D Causal VAE) graph.
pub fn default_ltx_video_graph_nodes(is_i2v: bool) -> Vec<StudioNode> {
    let mut nodes = default_comfy_graph_nodes();
    if let Some(ckpt) = nodes.iter_mut().find(|n| n.id == 0) {
        ckpt.title = "LTX-Video 2B DiT Loader".into();
        ckpt.placement_badge = ".safetensors / .gguf".into();
    }
    if let Some(pos) = nodes.iter_mut().find(|n| n.id == 3) {
        pos.title = "T5-XXL GGUF Encode (+)".into();
        pos.placement_badge = "Drop after encode".into();
    }
    if let Some(neg) = nodes.iter_mut().find(|n| n.id == 4) {
        neg.title = "T5-XXL GGUF Encode (-)".into();
        neg.placement_badge = "CFG + STG".into();
    }
    if let Some(latent) = nodes.iter_mut().find(|n| n.id == 5) {
        if is_i2v {
            latent.title = "LTX I2V Frame-0 Anchor".into();
            latent.placement_badge = "128ch 32x32x8 Latent".into();
        } else {
            latent.title = "LTX 5D Video Latent".into();
            latent.placement_badge = "128ch 32x32x8 Latent".into();
        }
    }
    if let Some(sampler) = nodes.iter_mut().find(|n| n.id == 6) {
        sampler.title = "LTX Flow-Match Sampler".into();
        sampler.placement_badge = "3D-RoPE + STG".into();
    }
    if let Some(vae) = nodes.iter_mut().find(|n| n.id == 7) {
        vae.title = "LTX 3D Causal VAE Decode".into();
        vae.placement_badge = "8x Temporal / 32x Spatial".into();
    }
    if let Some(save) = nodes.iter_mut().find(|n| n.id == 8) {
        save.title = "LTX Video Save (GIF / MP4)".into();
        save.kind = StudioNodeKind::VideoCombineSave;
        save.placement_badge = "24 FPS Native Video".into();
    }
    nodes
}

pub fn default_ltx_video_graph_edges() -> Vec<GraphEdge> {
    default_comfy_graph_edges()
}

/// Injects a trained `.safetensors` LoRA path into the Image Studio graph's `LoraPatcher` node,
/// creating and wiring one if absent, unbypassing it if disabled, and focusing the node graph.
pub fn load_lora_into_patcher(
    state: &mut UiState,
    lora_path: &str,
    bypassed_nodes: &mut Vec<usize>,
) -> Result<usize, String> {
    let trimmed = lora_path.trim();
    if trimmed.is_empty() {
        return Err("LoRA artifact path is empty".into());
    }
    state.image_studio.lora_path = trimmed.to_string();

    let existing_id = state
        .image_studio
        .nodes
        .iter()
        .find(|n| n.kind == StudioNodeKind::LoraPatcher)
        .map(|n| n.id);

    let lora_id = if let Some(id) = existing_id {
        id
    } else {
        let next_id = state
            .image_studio
            .nodes
            .iter()
            .map(|n| n.id)
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        state.image_studio.nodes.push(StudioNode {
            id: next_id,
            title: "LoRA Adapter Patcher".into(),
            kind: StudioNodeKind::LoraPatcher,
            pos: [285.0, 20.0],
            size: [215.0, 110.0],
            placement_badge: "Dynamic / Static".into(),
            inputs: vec![
                GraphPort::static_port("model", PortType::Model),
                GraphPort::static_port("clip", PortType::Clip),
            ],
            outputs: vec![
                GraphPort::static_port("MODEL", PortType::Model),
                GraphPort::static_port("CLIP", PortType::Clip),
            ],
            last_ms: None,
            exec_mode: crate::image_graph::NodeExecMode::Active,
            custom_color: None,
            target_device: String::new(),
            params: crate::image_graph::default_params_for_kind(StudioNodeKind::LoraPatcher),
            show_thumbnail: false,
            subgraph: None,
        });
        if let Some(ckpt_id) = state
            .image_studio
            .nodes
            .iter()
            .find(|n| n.kind == StudioNodeKind::CheckpointLoader)
            .map(|n| n.id)
        {
            if let Some(sampler_id) = state
                .image_studio
                .nodes
                .iter()
                .find(|n| n.kind == StudioNodeKind::KSampler)
                .map(|n| n.id)
            {
                state
                    .image_studio
                    .edges
                    .retain(|e| !(e.to_node == sampler_id && e.to_input == 0));
                state.image_studio.edges.push(GraphEdge {
                    from_node: ckpt_id,
                    from_output: 0,
                    to_node: next_id,
                    to_input: 0,
                    port_type: PortType::Model,
                });
                state.image_studio.edges.push(GraphEdge {
                    from_node: next_id,
                    from_output: 0,
                    to_node: sampler_id,
                    to_input: 0,
                    port_type: PortType::Model,
                });
            }
            let clip_neg_id = state
                .image_studio
                .nodes
                .iter()
                .find(|n| n.kind == StudioNodeKind::ClipTextEncodeNeg)
                .map(|n| n.id);
            let clip_pos_id = state
                .image_studio
                .nodes
                .iter()
                .find(|n| n.kind == StudioNodeKind::ClipTextEncodePos)
                .map(|n| n.id);
            if clip_pos_id.is_some() || clip_neg_id.is_some() {
                state.image_studio.edges.push(GraphEdge {
                    from_node: ckpt_id,
                    from_output: 1,
                    to_node: next_id,
                    to_input: 1,
                    port_type: PortType::Clip,
                });
            }
            for target_clip_id in [clip_pos_id, clip_neg_id].into_iter().flatten() {
                state
                    .image_studio
                    .edges
                    .retain(|e| !(e.to_node == target_clip_id && e.to_input == 0));
                state.image_studio.edges.push(GraphEdge {
                    from_node: next_id,
                    from_output: 1,
                    to_node: target_clip_id,
                    to_input: 0,
                    port_type: PortType::Clip,
                });
            }
        }
        next_id
    };

    bypassed_nodes.retain(|&id| id != lora_id);
    state.image_studio.selected_node = Some(lora_id);
    state.image_studio.active_tab = "graph".into();
    let short_name = Path::new(trimmed)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(trimmed);
    state.image_studio.status_line =
        format!("Loaded LoRA '{short_name}' into LoraPatcher #{lora_id}");
    Ok(lora_id)
}

fn default_inference_repeat_penalty() -> String {
    "1.12".into()
}

#[cfg(test)]
mod tests {
    use super::{compute_ema, lttb_downsample, parse_shell_words, parse_tensor_split, UiState};

    #[test]
    fn hydrates_training_state_from_cli_command_string() {
        let mut state = UiState::default();
        let cmd = r#"cargo run -p zigma-cli -- --train --training-backend wgpu --boundary-dtype f32 --learning-rate 1e-4 --grad-clip 0.5 --model-size 50m --tokenizer-path ./tok.json --seq-len 128 --batch-size 8 --steps 10000 --checkpoint-dir "/tmp/zigma/checkpoints/run 1" --arch-worker http://127.0.0.1:50051"#;
        let parsed = state.hydrate_from_command_str(cmd).expect("parse cmd");
        assert!(parsed >= 10);
        assert_eq!(state.training.backend, "wgpu");
        assert_eq!(state.training.boundary_dtype, "f32");
        assert_eq!(state.training.learning_rate, "1e-4");
        assert_eq!(state.training.grad_clip, "0.5");
        assert_eq!(state.training.model_size, "50m");
        assert_eq!(state.training.tokenizer_path, "./tok.json");
        assert_eq!(state.inference_tokenizer_path, "./tok.json");
        assert_eq!(state.training.seq_len, "128");
        assert_eq!(state.training.batch_size, "8");
        assert_eq!(state.training.steps, "10000");
        assert_eq!(state.training.d_model, "512");
        assert_eq!(state.training.layers, "12");
        assert!(state.training.distributed);
        assert_eq!(state.training.worker, "http://127.0.0.1:50051");
        assert_eq!(
            state.training.checkpoint_dir,
            "/tmp/zigma/checkpoints/run 1"
        );

        let cmd_alias = r#"zigma-cli --train --lr 5e-5"#;
        state
            .hydrate_from_command_str(cmd_alias)
            .expect("parse lr alias");
        assert_eq!(state.training.learning_rate, "5e-5");
    }

    #[test]
    fn hydrates_planner_form_from_execution_plan() {
        use zigma_core::compute::{
            GpuDevice, InterconnectTopology, ModelSpec, MultiGpuPlanner, SplitMode,
        };
        let devices = vec![
            GpuDevice::new(0, "M4", 16 * 1024 * 1024 * 1024, 12 * 1024 * 1024 * 1024),
            GpuDevice::new(
                1,
                "GTX 1070",
                8 * 1024 * 1024 * 1024,
                7 * 1024 * 1024 * 1024,
            ),
        ];
        let topology = InterconnectTopology::homogeneous_mesh(
            &[0, 1],
            zigma_core::compute::InterconnectType::HostBridge,
        );
        let spec = ModelSpec::new_transformer("50m-test", 12, 512, 2048, 8, 8, 4.0, 1024)
            .with_vocab_size(8192);
        let lora = zigma_core::compute::LoraAdapter::new(
            "test-lora",
            16,
            32.0,
            vec!["q_proj".into(), "v_proj".into()],
        );
        let plan = MultiGpuPlanner::plan_with_layer_split(
            SplitMode::Layer,
            &devices,
            &topology,
            &spec,
            4,
            256,
            None,
            Some(&lora),
            None,
            Some(5),
        )
        .expect("build plan");

        let mut state = UiState::default();
        let src = std::path::Path::new("/tmp/plans/test_plan.json");
        state.hydrate_planner_from_plan(&plan, Some(src));
        assert_eq!(state.planner_plan_path, "/tmp/plans/test_plan.json");
        assert_eq!(state.planner_model, "50m-test");
        assert_eq!(state.planner_split_mode, "layer");
        assert_eq!(state.planner_split_layer, "5");
        assert_eq!(state.planner_layers, "12");
        assert_eq!(state.planner_heads, "8");
        assert_eq!(state.planner_kv_heads, "8");
        assert_eq!(state.planner_hidden, "512");
        assert_eq!(state.planner_ff, "2048");
        assert_eq!(state.planner_vocab_size, "8192");
        assert_eq!(state.planner_batch, "4");
        assert_eq!(state.planner_seq, "256");
        assert_eq!(state.planner_lora_rank, "16");
        assert_eq!(state.planner_lora_alpha, "32");
        assert_eq!(state.planner_lora_targets, "q_proj,v_proj");

        // Legacy plan without `model_spec` derives layer count from inclusive `assigned_layer_range` end + 1.
        let mut legacy_plan = plan.clone();
        legacy_plan.model_spec = None;
        let mut legacy_state = UiState::default();
        legacy_state.hydrate_planner_from_plan(&legacy_plan, None);
        assert_eq!(legacy_state.planner_layers, "12");
    }

    #[test]
    fn hydrates_byte_patch_training_flags_with_legacy_defaults() {
        let mut state = UiState::default();
        let cmd = r#"zigma-cli --train --tokenizer byte-patch --patch-layout byte-grid --patch-stride 6 --patch-utf8-safe false --denoise noisy-byte --denoise-mask-ratio 0.2"#;
        let parsed = state
            .hydrate_from_command_str(cmd)
            .expect("parse byte-patch");
        assert!(parsed >= 5);
        assert_eq!(state.training.tokenizer, "byte-patch");
        assert_eq!(state.training.patch_layout, "byte-grid");
        assert_eq!(state.training.patch_stride, "6");
        assert!(!state.training.patch_utf8_safe);
        assert_eq!(state.training.denoise_mode, "noisy-byte");
        assert_eq!(state.training.denoise_mask_ratio, "0.2");

        // Legacy persisted TrainingForm JSON without byte-patch fields still parses.
        let legacy: super::TrainingForm =
            serde_json::from_str("{\"tokenizer\":\"byte\"}").expect("legacy form");
        assert_eq!(legacy.patch_layout, "byte-grid");
        assert_eq!(legacy.patch_stride, "4");
        assert!(legacy.patch_utf8_safe);
        assert_eq!(legacy.denoise_mode, "off");
        assert_eq!(legacy.denoise_mask_ratio, "0.15");

        let mut pooled = UiState::default();
        pooled
            .hydrate_from_command_str(
                "zigma-cli --train --tokenizer byte-patch --patch-layout patch-pooled",
            )
            .expect("parse pooled");
        assert_eq!(pooled.training.patch_layout, "patch-pooled");
    }

    #[test]
    fn hydrates_split_mode_and_stage_split_layer() {
        let mut state = UiState::default();
        let cmd =
            r#"zigma-cli --train --split-mode layer --stage-split-layer 4 --tensor-split 3,1"#;
        let parsed = state.hydrate_from_command_str(cmd).expect("parse split");
        assert!(parsed >= 3);
        assert_eq!(state.training.split_mode, "layer");
        assert_eq!(state.training.stage_split_layer, "4");
        assert_eq!(state.training.tensor_split, "3,1");
        assert_eq!(state.planner_split_mode, "layer");
        assert_eq!(state.planner_split_layer, "4");
        assert_eq!(state.planner_tensor_split, "3,1");
    }

    #[test]
    fn parses_tensor_split_proportions() {
        assert_eq!(parse_tensor_split("1,1"), Some(vec![1.0, 1.0]));
        assert_eq!(parse_tensor_split("3, 1"), Some(vec![3.0, 1.0]));
        assert_eq!(parse_tensor_split("0.75, 0.25"), Some(vec![0.75, 0.25]));
        assert_eq!(parse_tensor_split("1"), None);
        assert_eq!(parse_tensor_split("0, 1"), None);
        assert_eq!(parse_tensor_split("-1, 2"), None);
    }

    #[test]
    fn computes_ema_and_lttb_downsampling() {
        let points: Vec<[f64; 2]> = (0..1000)
            .map(|i| [i as f64, (i as f64 * 0.1).sin()])
            .collect();
        let ema = compute_ema(&points, 0.8);
        assert_eq!(ema.len(), points.len());

        let sampled = lttb_downsample(&points, 100);
        assert_eq!(sampled.len(), 100);
        assert_eq!(sampled[0], points[0]);
        assert_eq!(sampled[99], points[999]);
    }

    #[test]
    fn splits_shell_words_with_quotes_and_line_continuations() {
        let words =
            parse_shell_words("zigma-cli --train \\\n --prompt 'hello world' --data \"a b.txt\"");
        assert_eq!(
            words,
            vec![
                "zigma-cli",
                "--train",
                "--prompt",
                "hello world",
                "--data",
                "a b.txt"
            ]
        );
    }

    #[test]
    fn trips_circuit_breaker_on_nan_and_loss_spike() {
        let mut state = UiState::default();
        for step in 1..=6 {
            assert!(state.check_circuit_breaker(step, 1.0).is_none());
            state.loss_points.push([step as f64, 1.0]);
        }
        assert!(state.check_circuit_breaker(7, 2.5).is_none());
        let spike = state.check_circuit_breaker(8, 3.5);
        assert!(spike.is_some());
        assert!(state.circuit_breaker_triggered.is_some());

        let mut nan_state = UiState::default();
        assert!(nan_state.check_circuit_breaker(1, f32::NAN).is_some());
    }

    #[test]
    fn rolling_avg_skips_initial_warmup_step_outlier() {
        let mut state = UiState::default();
        state.record_tok_per_sec(44.0); // Warmup step outlier (shader compile + handshake)
        assert_eq!(state.rolling_avg_tok_per_sec(), 44.0); // Single sample fallback

        state.record_tok_per_sec(600.0);
        state.record_tok_per_sec(610.0);
        state.record_tok_per_sec(590.0);
        // Should drop the 44.0 and average 600, 610, 590 = 600.0
        assert_eq!(state.rolling_avg_tok_per_sec(), 600.0);
    }

    #[test]
    fn sanitizes_corrupted_inpaint_mask_dimensions() {
        assert_eq!(super::sanitize_inpaint_mask_size((0, 0)), (128, 128));
        assert_eq!(super::sanitize_inpaint_mask_size((4, 99_999)), (16, 1024));
        assert_eq!(super::sanitize_inpaint_mask_size((256, 512)), (256, 512));
    }
}
