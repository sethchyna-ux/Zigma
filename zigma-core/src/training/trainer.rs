use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::training::byte_patch::ByteModeConfig;
use crate::training::checkpoint::{CheckpointError, CheckpointManager, TrainingCheckpoint};
use crate::training::dataset::TokenStream;
use crate::training::denoise::ByteBatchPlan;
use crate::training::lineage::BuildLineage;
use crate::training::model::TransformerLm;

/// Exact-resume snapshot format version for legacy/default (BPE/AdamW) state.
pub const RESUME_FORMAT_VERSION_DEFAULT: u32 = 2;
/// Exact-resume snapshot extension version for opt-in byte-patch state.
pub const RESUME_FORMAT_VERSION_BYTE_PATCH: u32 = 3;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainerConfig {
    #[serde(default = "default_backend")]
    pub backend: String,
    pub learning_rate: f64,
    pub weight_decay: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub max_steps: usize,
    pub checkpoint_interval_steps: usize,
    pub seq_len: usize,
    #[serde(default = "default_gradient_accumulation_steps")]
    pub gradient_accumulation_steps: usize,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    #[serde(default)]
    pub grad_clip_norm: f64,
    #[serde(default = "default_keep_checkpoints")]
    pub keep_checkpoints: usize,
    #[serde(default)]
    pub tokenizer_sha256: Option<String>,
    #[serde(default)]
    pub tokenizer_id: Option<String>,
    #[serde(default = "default_auto_snapshot_on_failure")]
    pub auto_snapshot_on_failure: bool,
    #[serde(default)]
    pub loss_spike_multiplier: f64,
    #[serde(default)]
    pub amp_fp16: bool,
    /// Persisted learning-rate schedule (`"constant"` or `"cosine"`), warmup steps, and floor LR.
    #[serde(default = "default_lr_schedule", skip_serializing_if = "is_default_lr_schedule")]
    pub lr_schedule: String,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub warmup_steps: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_lr: Option<f64>,
    /// Opt-in tokenizer-free byte-patch codec, layout, patcher and denoising settings.
    /// The default (legacy BPE path) is omitted from serialized checkpoints.
    #[serde(default, skip_serializing_if = "ByteModeConfig::is_default")]
    pub byte_patch: ByteModeConfig,
    /// Optional build/git provenance captured at compile time or explicitly overridden.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_lineage: Option<BuildLineage>,
}

fn default_backend() -> String {
    "cpu".into()
}

fn default_gradient_accumulation_steps() -> usize {
    1
}

fn default_batch_size() -> usize {
    1
}

fn default_keep_checkpoints() -> usize {
    3
}

fn default_auto_snapshot_on_failure() -> bool {
    true
}

fn default_lr_schedule() -> String {
    "constant".into()
}

fn is_default_lr_schedule(s: &str) -> bool {
    s.is_empty() || s == "constant"
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            backend: default_backend(),
            learning_rate: 3e-4,
            weight_decay: 0.01,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            max_steps: 1000,
            checkpoint_interval_steps: 100,
            seq_len: 64,
            gradient_accumulation_steps: 1,
            batch_size: default_batch_size(),
            grad_clip_norm: 0.0,
            keep_checkpoints: default_keep_checkpoints(),
            tokenizer_sha256: None,
            tokenizer_id: None,
            auto_snapshot_on_failure: default_auto_snapshot_on_failure(),
            loss_spike_multiplier: 0.0,
            amp_fp16: false,
            lr_schedule: default_lr_schedule(),
            warmup_steps: 0,
            min_lr: None,
            byte_patch: ByteModeConfig::default(),
            build_lineage: None,
        }
    }
}

/// Controls which saved checkpoint parameters may be overridden on exact resume.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResumeOverridePolicy {
    pub allow_backend_change: bool,
    pub allow_batch_geometry_change: bool,
    pub allow_seq_len_change: bool,
    pub allow_optimizer_hparam_change: bool,
}

impl ResumeOverridePolicy {
    pub fn exact() -> Self {
        Self {
            allow_backend_change: true,
            allow_batch_geometry_change: false,
            allow_seq_len_change: false,
            allow_optimizer_hparam_change: false,
        }
    }

    pub fn allow_all_safe() -> Self {
        Self {
            allow_backend_change: true,
            allow_batch_geometry_change: true,
            allow_seq_len_change: true,
            allow_optimizer_hparam_change: true,
        }
    }
}

impl Default for ResumeOverridePolicy {
    fn default() -> Self {
        Self::exact()
    }
}

/// Single configuration field updated under an explicit resume override policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigOverrideRecord {
    pub field: &'static str,
    pub saved: String,
    pub effective: String,
}

/// Effective-configuration audit report produced when resuming from a checkpoint.
#[derive(Debug, Clone)]
pub struct ResumeReport {
    pub checkpoint_step: usize,
    pub dataset_cursor: u64,
    pub effective_config: TrainerConfig,
    pub preserved_fields: Vec<&'static str>,
    pub applied_overrides: Vec<ConfigOverrideRecord>,
}

/// Classification of a runtime-detected numerical instability or loss spike.
#[derive(Debug, Clone, PartialEq)]
pub enum FailureKind {
    NonFiniteLoss,
    NonFiniteGradient,
    LossSpike {
        loss: f32,
        moving_avg: f64,
        multiplier: f64,
    },
}

/// Status emitted when the training loop concludes or halts.
#[derive(Debug, Clone)]
pub enum TrainExitStatus {
    Completed {
        final_step: usize,
        final_loss: f32,
    },
    Paused {
        checkpoint_path: PathBuf,
        step: usize,
        loss: f32,
    },
    Tripped {
        kind: FailureKind,
        reason: String,
        step: usize,
        last_good_loss: f32,
        recovery_checkpoint: Option<PathBuf>,
    },
    Aborted(String),
}

/// Rolling EMA loss tracker and spike detector for training loops.
#[derive(Debug, Clone)]
pub struct LossTracker {
    history: VecDeque<f64>,
    window_size: usize,
    min_samples: usize,
    spike_multiplier: f64,
}

impl LossTracker {
    pub fn new(window_size: usize, spike_multiplier: f64) -> Self {
        Self {
            history: VecDeque::with_capacity(window_size),
            window_size,
            min_samples: 5,
            spike_multiplier,
        }
    }

    pub fn moving_average(&self) -> Option<f64> {
        if self.history.len() < self.min_samples {
            return None;
        }
        let sum: f64 = self.history.iter().sum();
        let avg = sum / self.history.len() as f64;
        if avg.is_finite() && avg > 0.0 {
            Some(avg)
        } else {
            None
        }
    }

    /// Checks whether the candidate loss trips the circuit breaker due to NaN/Inf
    /// or exceeding `spike_multiplier * moving_average`.
    /// Returns `Ok(())` if healthy, or `Err(FailureKind)` if tripped.
    pub fn check_and_update(&mut self, candidate_loss: f32) -> Result<(), FailureKind> {
        if !candidate_loss.is_finite() {
            return Err(FailureKind::NonFiniteLoss);
        }
        let loss_f64 = f64::from(candidate_loss);
        if self.spike_multiplier > 0.0 && self.spike_multiplier.is_finite() {
            if let Some(avg) = self.moving_average() {
                if loss_f64 > self.spike_multiplier * avg {
                    return Err(FailureKind::LossSpike {
                        loss: candidate_loss,
                        moving_avg: avg,
                        multiplier: self.spike_multiplier,
                    });
                }
            }
        }
        if self.history.len() >= self.window_size {
            self.history.pop_front();
        }
        self.history.push_back(loss_f64);
        Ok(())
    }
}

/// Per-step metrics emitted by the training loop for CLI and UI telemetry.
#[derive(Debug, Clone, Copy)]
pub struct TrainingTelemetry {
    pub step: usize,
    pub loss: f32,
    pub validation_loss: Option<f32>,
    pub step_time_ms: f64,
    pub tokens_per_second: f64,
    pub learning_rate: f64,
    pub gradient_norm: f64,
}

/// End-to-end training orchestrator with AdamW optimizer and pausable checkpointing.
#[derive(Clone)]
pub struct Trainer {
    pub model: TransformerLm,
    pub dataset_identity: Option<String>,
    pub dataset_path: Option<String>,
    pub worker_snapshot: Option<super::checkpoint::WorkerSnapshot>,
    pub worker_snapshot_hash: Option<String>,
    pub execution_plan_hash: Option<String>,
    pub config: TrainerConfig,
    pub last_loss: f32,
    pub step: usize,
    pub epoch: usize,
    pub initial_dataset_cursor: u64,
    pub optimizer_m: HashMap<String, Vec<f32>>,
    pub optimizer_v: HashMap<String, Vec<f32>>,
    pub checkpoint_manager: CheckpointManager,
    pub pause_flag: Arc<AtomicBool>,
    /// Most recent held-out loss, populated by `train_with_validation`.
    pub validation_loss: Option<f32>,
}

impl Trainer {
    pub fn new<P: AsRef<Path>>(
        model: TransformerLm,
        config: TrainerConfig,
        checkpoint_dir: P,
    ) -> Result<Self, CheckpointError> {
        model
            .config
            .validate()
            .map_err(CheckpointError::CorruptedCheckpoint)?;
        config
            .byte_patch
            .validate_runtime(model.config.vocab_size, &config.backend)
            .map_err(|e| {
                CheckpointError::CorruptedCheckpoint(format!(
                    "Invalid byte-patch configuration: {e}"
                ))
            })?;
        let checkpoint_manager = CheckpointManager::new(checkpoint_dir)?;
        let pause_flag = Arc::new(AtomicBool::new(false));

        Ok(Self {
            model,
            dataset_identity: None,
            dataset_path: None,
            worker_snapshot: None,
            worker_snapshot_hash: None,
            execution_plan_hash: None,
            config,
            last_loss: 0.0,
            step: 0,
            epoch: 0,
            initial_dataset_cursor: 0,
            optimizer_m: HashMap::new(),
            optimizer_v: HashMap::new(),
            checkpoint_manager,
            pause_flag,
            validation_loss: None,
        })
    }

    /// Creates a trainer initialized from a previously saved checkpoint using the exact resume policy.
    pub fn resume_from<P: AsRef<Path>>(
        checkpoint_path: P,
        config: TrainerConfig,
        checkpoint_dir: P,
    ) -> Result<Self, CheckpointError> {
        let (trainer, _) = Self::resume_from_with_policy(
            checkpoint_path,
            config,
            checkpoint_dir,
            ResumeOverridePolicy::exact(),
        )?;
        Ok(trainer)
    }

    /// Creates a trainer initialized from a previously saved checkpoint under an explicit override policy,
    /// returning both the restored trainer and an effective-configuration report.
    pub fn resume_from_with_policy<P: AsRef<Path>>(
        checkpoint_path: P,
        config: TrainerConfig,
        checkpoint_dir: P,
        policy: ResumeOverridePolicy,
    ) -> Result<(Self, ResumeReport), CheckpointError> {
        let ckpt = CheckpointManager::load(checkpoint_path)?;
        Self::resume_from_loaded_with_policy(ckpt, config, checkpoint_dir, policy)
    }

    /// Creates a trainer initialized from an already-loaded checkpoint snapshot using the exact resume policy.
    pub fn resume_from_loaded<P: AsRef<Path>>(
        ckpt: TrainingCheckpoint,
        config: TrainerConfig,
        checkpoint_dir: P,
    ) -> Result<Self, CheckpointError> {
        let (trainer, _) = Self::resume_from_loaded_with_policy(
            ckpt,
            config,
            checkpoint_dir,
            ResumeOverridePolicy::exact(),
        )?;
        Ok(trainer)
    }

    /// Creates a trainer initialized from an already-loaded checkpoint snapshot under an explicit
    /// override policy, returning the restored trainer and an effective-configuration report.
    pub fn resume_from_loaded_with_policy<P: AsRef<Path>>(
        ckpt: TrainingCheckpoint,
        config: TrainerConfig,
        checkpoint_dir: P,
        policy: ResumeOverridePolicy,
    ) -> Result<(Self, ResumeReport), CheckpointError> {
        if !matches!(
            ckpt.resume.version,
            RESUME_FORMAT_VERSION_DEFAULT | RESUME_FORMAT_VERSION_BYTE_PATCH
        ) {
            return Err(CheckpointError::CorruptedCheckpoint(
                "Legacy checkpoint supports inference or weights-only warm start, not exact resume"
                    .into(),
            ));
        }
        let mut restored = ckpt.resume.trainer.clone().ok_or_else(|| {
            CheckpointError::CorruptedCheckpoint("Missing optimizer configuration".into())
        })?;
        config
            .byte_patch
            .validate_runtime(ckpt.config.vocab_size, &config.backend)
            .map_err(CheckpointError::ResumeConfigMismatch)?;
        if config.build_lineage.is_some() {
            restored.build_lineage = config.build_lineage.clone();
        }
        if ckpt.resume.version == RESUME_FORMAT_VERSION_DEFAULT && !restored.byte_patch.is_default()
        {
            return Err(CheckpointError::CorruptedCheckpoint(
                "Legacy resume format v2 cannot carry byte-patch settings; resave with this build or use --warm-start"
                    .into(),
            ));
        }

        if config.max_steps < ckpt.step {
            return Err(CheckpointError::ResumeConfigMismatch(format!(
                "requested max_steps ({}) is less than checkpoint step ({})",
                config.max_steps, ckpt.step
            )));
        }
        if config.checkpoint_interval_steps == 0 {
            return Err(CheckpointError::ResumeConfigMismatch(
                "checkpoint_interval_steps must be positive".into(),
            ));
        }
        if !config.loss_spike_multiplier.is_finite() || config.loss_spike_multiplier < 0.0 {
            return Err(CheckpointError::ResumeConfigMismatch(format!(
                "loss_spike_multiplier ({}) must be finite and non-negative",
                config.loss_spike_multiplier
            )));
        }

        // Bidirectional tokenizer compatibility check before training continues.
        match (&restored.tokenizer_sha256, &config.tokenizer_sha256) {
            (Some(saved), Some(req)) if saved != req => {
                return Err(CheckpointError::ResumeConfigMismatch(
                    "Resume tokenizer artifact differs from checkpoint (provide matching --tokenizer-path)"
                        .into(),
                ));
            }
            (Some(_), None) => {
                return Err(CheckpointError::ResumeConfigMismatch(
                    "Checkpoint was trained with an explicit tokenizer artifact (--tokenizer-path); pass the matching --tokenizer-path"
                        .into(),
                ));
            }
            (None, Some(_)) => {
                return Err(CheckpointError::ResumeConfigMismatch(
                    "Checkpoint was not trained with an explicit tokenizer artifact; omit --tokenizer-path or use --warm-start"
                        .into(),
                ));
            }
            _ => {}
        }
        match (&restored.tokenizer_id, &config.tokenizer_id) {
            (Some(saved), Some(req)) if saved != req => {
                return Err(CheckpointError::ResumeConfigMismatch(format!(
                    "Resume tokenizer identity '{req}' differs from checkpoint tokenizer '{saved}'"
                )));
            }
            (Some(saved), None) => {
                return Err(CheckpointError::ResumeConfigMismatch(format!(
                    "Checkpoint requires tokenizer '{saved}'; provide matching --tokenizer / --tokenizer-path"
                )));
            }
            (None, Some(req)) if restored.tokenizer_sha256.is_none() => {
                if ckpt.config.vocab_size == 50257 && !req.starts_with("gpt2-bpe:") {
                    return Err(CheckpointError::ResumeConfigMismatch(format!(
                        "Legacy 50257-vocab checkpoint expects GPT-2 BPE tokenizer, got '{req}'"
                    )));
                }
                if ckpt.config.vocab_size == 256 && !req.starts_with("byte:") {
                    return Err(CheckpointError::ResumeConfigMismatch(format!(
                        "Legacy 256-vocab checkpoint expects byte tokenizer, got '{req}'"
                    )));
                }
                restored.tokenizer_id = Some(req.clone());
            }
            (None, Some(req)) => {
                restored.tokenizer_id = Some(req.clone());
            }
            (Some(_), Some(_)) | (None, None) => {}
        }

        // Input codec and patcher geometry define the token stream itself: never silently
        // resume across them (use --warm-start to change representation).
        if restored.byte_patch.codec != config.byte_patch.codec {
            return Err(CheckpointError::ResumeConfigMismatch(format!(
                "Checkpoint input codec is '{}' but resume requested '{}' (pass --tokenizer {} or use --warm-start)",
                restored.byte_patch.codec, config.byte_patch.codec, restored.byte_patch.codec
            )));
        }
        if restored.byte_patch.layout != config.byte_patch.layout {
            return Err(CheckpointError::ResumeConfigMismatch(format!(
                "Checkpoint layout {:?} differs from requested {:?}; use --warm-start to change byte-patch layout",
                restored.byte_patch.layout, config.byte_patch.layout
            )));
        }
        if restored.byte_patch.patcher != config.byte_patch.patcher {
            return Err(CheckpointError::ResumeConfigMismatch(format!(
                "Checkpoint patcher/patch sizing {:?} differs from requested {:?}; use --warm-start to change patching",
                restored.byte_patch.patcher, config.byte_patch.patcher
            )));
        }

        let mut mismatches: Vec<String> = Vec::new();
        let mut preserved_fields: Vec<&'static str> = Vec::new();
        let mut applied_overrides: Vec<ConfigOverrideRecord> = Vec::new();

        // Operational controls (always overridable on resume).
        restored.max_steps = config.max_steps;
        restored.checkpoint_interval_steps = config.checkpoint_interval_steps;
        restored.keep_checkpoints = config.keep_checkpoints;
        restored.auto_snapshot_on_failure = config.auto_snapshot_on_failure;
        restored.loss_spike_multiplier = config.loss_spike_multiplier;

        // 1. Execution backend
        if config.backend != restored.backend {
            if !policy.allow_backend_change {
                mismatches.push(format!(
                    "backend: saved='{}', requested='{}'",
                    restored.backend, config.backend
                ));
            } else if !matches!(
                config.backend.as_str(),
                "cpu" | "wgpu" | "metal" | "native-cuda"
            ) {
                mismatches.push(format!("backend: unknown backend '{}'", config.backend));
            } else {
                applied_overrides.push(ConfigOverrideRecord {
                    field: "backend",
                    saved: restored.backend.clone(),
                    effective: config.backend.clone(),
                });
                restored.backend = config.backend.clone();
            }
        } else {
            preserved_fields.push("backend");
        }

        // 2. Batch geometry (batch_size, gradient_accumulation_steps)
        let saved_bs = restored.batch_size.max(1);
        let req_bs = config.batch_size.max(1);
        if req_bs != saved_bs {
            if !policy.allow_batch_geometry_change {
                mismatches.push(format!("batch_size: saved={saved_bs}, requested={req_bs}"));
            } else {
                applied_overrides.push(ConfigOverrideRecord {
                    field: "batch_size",
                    saved: saved_bs.to_string(),
                    effective: req_bs.to_string(),
                });
                restored.batch_size = req_bs;
            }
        } else {
            restored.batch_size = saved_bs;
            preserved_fields.push("batch_size");
        }

        let saved_acc = restored.gradient_accumulation_steps.max(1);
        let req_acc = config.gradient_accumulation_steps.max(1);
        if req_acc != saved_acc {
            if !policy.allow_batch_geometry_change {
                mismatches.push(format!(
                    "gradient_accumulation_steps: saved={saved_acc}, requested={req_acc}"
                ));
            } else {
                applied_overrides.push(ConfigOverrideRecord {
                    field: "gradient_accumulation_steps",
                    saved: saved_acc.to_string(),
                    effective: req_acc.to_string(),
                });
                restored.gradient_accumulation_steps = req_acc;
            }
        } else {
            restored.gradient_accumulation_steps = saved_acc;
            preserved_fields.push("gradient_accumulation_steps");
        }

        // 3. Sequence length
        if config.seq_len != restored.seq_len {
            if !policy.allow_seq_len_change {
                mismatches.push(format!(
                    "seq_len: saved={}, requested={}",
                    restored.seq_len, config.seq_len
                ));
            } else if config.seq_len == 0 || config.seq_len > ckpt.config.max_seq_len {
                mismatches.push(format!(
                    "seq_len: requested={} outside model range 1..={}",
                    config.seq_len, ckpt.config.max_seq_len
                ));
            } else {
                applied_overrides.push(ConfigOverrideRecord {
                    field: "seq_len",
                    saved: restored.seq_len.to_string(),
                    effective: config.seq_len.to_string(),
                });
                restored.seq_len = config.seq_len;
            }
        } else {
            preserved_fields.push("seq_len");
        }

        // 4. Optimizer hyperparameters (grad_clip_norm, learning_rate, weight_decay, beta1, beta2, eps)
        let floats_differ = |a: f64, b: f64| -> bool {
            a.is_nan() != b.is_nan() || (a.is_finite() && b.is_finite() && (a - b).abs() > 1e-12)
        };

        if floats_differ(config.grad_clip_norm, restored.grad_clip_norm) {
            if !policy.allow_optimizer_hparam_change {
                mismatches.push(format!(
                    "grad_clip_norm: saved={}, requested={}",
                    restored.grad_clip_norm, config.grad_clip_norm
                ));
            } else if !config.grad_clip_norm.is_finite() || config.grad_clip_norm < 0.0 {
                mismatches.push(format!(
                    "grad_clip_norm: requested={} must be finite and non-negative",
                    config.grad_clip_norm
                ));
            } else {
                applied_overrides.push(ConfigOverrideRecord {
                    field: "grad_clip_norm",
                    saved: restored.grad_clip_norm.to_string(),
                    effective: config.grad_clip_norm.to_string(),
                });
                restored.grad_clip_norm = config.grad_clip_norm;
            }
        } else {
            preserved_fields.push("grad_clip_norm");
        }

        if floats_differ(config.learning_rate, restored.learning_rate) {
            if !policy.allow_optimizer_hparam_change {
                mismatches.push(format!(
                    "learning_rate: saved={}, requested={}",
                    restored.learning_rate, config.learning_rate
                ));
            } else if !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
                mismatches.push(format!(
                    "learning_rate: requested={} must be finite and positive",
                    config.learning_rate
                ));
            } else {
                applied_overrides.push(ConfigOverrideRecord {
                    field: "learning_rate",
                    saved: restored.learning_rate.to_string(),
                    effective: config.learning_rate.to_string(),
                });
                restored.learning_rate = config.learning_rate;
            }
        } else {
            preserved_fields.push("learning_rate");
        }

        if floats_differ(config.weight_decay, restored.weight_decay) {
            if !policy.allow_optimizer_hparam_change {
                mismatches.push(format!(
                    "weight_decay: saved={}, requested={}",
                    restored.weight_decay, config.weight_decay
                ));
            } else if !config.weight_decay.is_finite() || config.weight_decay < 0.0 {
                mismatches.push(format!(
                    "weight_decay: requested={} must be finite and non-negative",
                    config.weight_decay
                ));
            } else {
                applied_overrides.push(ConfigOverrideRecord {
                    field: "weight_decay",
                    saved: restored.weight_decay.to_string(),
                    effective: config.weight_decay.to_string(),
                });
                restored.weight_decay = config.weight_decay;
            }
        } else {
            preserved_fields.push("weight_decay");
        }

        if floats_differ(config.beta1, restored.beta1) {
            if !policy.allow_optimizer_hparam_change {
                mismatches.push(format!(
                    "beta1: saved={}, requested={}",
                    restored.beta1, config.beta1
                ));
            } else if !config.beta1.is_finite() || !(0.0..1.0).contains(&config.beta1) {
                mismatches.push(format!(
                    "beta1: requested={} must lie in (0, 1)",
                    config.beta1
                ));
            } else {
                applied_overrides.push(ConfigOverrideRecord {
                    field: "beta1",
                    saved: restored.beta1.to_string(),
                    effective: config.beta1.to_string(),
                });
                restored.beta1 = config.beta1;
            }
        } else {
            preserved_fields.push("beta1");
        }

        if floats_differ(config.beta2, restored.beta2) {
            if !policy.allow_optimizer_hparam_change {
                mismatches.push(format!(
                    "beta2: saved={}, requested={}",
                    restored.beta2, config.beta2
                ));
            } else if !config.beta2.is_finite() || !(0.0..1.0).contains(&config.beta2) {
                mismatches.push(format!(
                    "beta2: requested={} must lie in (0, 1)",
                    config.beta2
                ));
            } else {
                applied_overrides.push(ConfigOverrideRecord {
                    field: "beta2",
                    saved: restored.beta2.to_string(),
                    effective: config.beta2.to_string(),
                });
                restored.beta2 = config.beta2;
            }
        } else {
            preserved_fields.push("beta2");
        }

        if floats_differ(config.eps, restored.eps) {
            if !policy.allow_optimizer_hparam_change {
                mismatches.push(format!(
                    "eps: saved={}, requested={}",
                    restored.eps, config.eps
                ));
            } else if !config.eps.is_finite() || config.eps <= 0.0 {
                mismatches.push(format!(
                    "eps: requested={} must be finite and positive",
                    config.eps
                ));
            } else {
                applied_overrides.push(ConfigOverrideRecord {
                    field: "eps",
                    saved: restored.eps.to_string(),
                    effective: config.eps.to_string(),
                });
                restored.eps = config.eps;
            }
        } else {
            preserved_fields.push("eps");
        }

        if restored.byte_patch.denoise != config.byte_patch.denoise {
            if !policy.allow_optimizer_hparam_change {
                mismatches.push(format!(
                    "denoise: saved={:?}, requested={:?}",
                    restored.byte_patch.denoise, config.byte_patch.denoise
                ));
            } else {
                applied_overrides.push(ConfigOverrideRecord {
                    field: "denoise",
                    saved: restored.byte_patch.denoise.mode.to_string(),
                    effective: config.byte_patch.denoise.mode.to_string(),
                });
                restored.byte_patch.denoise = config.byte_patch.denoise.clone();
            }
        } else {
            preserved_fields.push("denoise");
        }
        if let Err(e) = restored
            .byte_patch
            .validate_runtime(ckpt.config.vocab_size, &restored.backend)
        {
            mismatches.push(format!("byte-patch: {e}"));
        }

        if !mismatches.is_empty() {
            return Err(CheckpointError::ResumeConfigMismatch(format!(
                "{} (pass --allow-resume-overrides or --warm-start)",
                mismatches.join("; ")
            )));
        }

        let config = restored;
        if let Some(worker) = &ckpt.resume.worker {
            if worker.version != 2 || worker.step != ckpt.step || worker.config != ckpt.config {
                return Err(CheckpointError::CorruptedCheckpoint(
                    "Mismatched distributed snapshot".into(),
                ));
            }
            if let Some(expected_hash) = ckpt.resume.worker_snapshot_hash.as_deref() {
                let actual_hash = super::distributed::hash_snapshot(worker)
                    .map_err(CheckpointError::CorruptedCheckpoint)?;
                if actual_hash != expected_hash {
                    return Err(CheckpointError::CorruptedCheckpoint(
                        "Worker snapshot manifest hash mismatch".into(),
                    ));
                }
            }
        }
        let mut model = TransformerLm::new(ckpt.config);
        let expected = model.export_weights();
        if expected.len() != ckpt.weights.len()
            || expected.iter().any(|(n, w)| {
                ckpt.weights
                    .get(n)
                    .is_none_or(|v| v.len() != w.len() || v.iter().any(|x| !x.is_finite()))
            })
        {
            return Err(CheckpointError::CorruptedCheckpoint(
                "Malformed model weights".into(),
            ));
        }
        if ckpt.step > 0 {
            for name in ckpt.optimizer_m.keys().chain(ckpt.optimizer_v.keys()) {
                if expected.get(name).is_none_or(|w| {
                    ckpt.optimizer_m
                        .get(name)
                        .is_none_or(|v| v.len() != w.len() || v.iter().any(|x| !x.is_finite()))
                        || ckpt
                            .optimizer_v
                            .get(name)
                            .is_none_or(|v| v.len() != w.len() || v.iter().any(|x| !x.is_finite()))
                }) {
                    return Err(CheckpointError::CorruptedCheckpoint(
                        "Malformed optimizer state".into(),
                    ));
                }
            }
            if ckpt.resume.worker.is_none()
                && (ckpt.optimizer_m.len() != expected.len()
                    || ckpt.optimizer_v.len() != expected.len())
            {
                return Err(CheckpointError::CorruptedCheckpoint(
                    "Incomplete optimizer state".into(),
                ));
            }
        }

        model.load_weights(&ckpt.weights);

        let checkpoint_manager = CheckpointManager::new(checkpoint_dir)?;
        let pause_flag = Arc::new(AtomicBool::new(false));

        let report = ResumeReport {
            checkpoint_step: ckpt.step,
            dataset_cursor: ckpt.dataset_cursor,
            effective_config: config.clone(),
            preserved_fields,
            applied_overrides,
        };

        let trainer = Self {
            model,
            config,
            dataset_identity: ckpt.resume.dataset_identity,
            dataset_path: ckpt.resume.dataset_path,
            worker_snapshot: ckpt.resume.worker,
            worker_snapshot_hash: ckpt.resume.worker_snapshot_hash,
            execution_plan_hash: ckpt.resume.execution_plan_hash,
            last_loss: ckpt.loss,
            step: ckpt.step,
            epoch: ckpt.epoch,
            initial_dataset_cursor: ckpt.dataset_cursor,
            optimizer_m: ckpt.optimizer_m,
            optimizer_v: ckpt.optimizer_v,
            checkpoint_manager,
            pause_flag,
            validation_loss: ckpt.validation_loss,
        };
        Ok((trainer, report))
    }

    /// Triggers an asynchronous pause signal. The trainer will finish its active step,
    /// write an immutable checkpoint snapshot to disk, and gracefully exit.
    pub fn request_pause(&self) {
        self.pause_flag.store(true, Ordering::SeqCst);
    }

    /// Executes the training loop across a token stream.
    pub fn train<S: TokenStream>(&mut self, dataset: &mut S) -> TrainExitStatus {
        self.train_with_validation::<S, dyn TokenStream>(dataset, None, 0, 0)
    }

    /// Executes training and periodically evaluates a separate deterministic stream.
    /// Validation never mutates model or optimizer state and is performed on the
    /// reference CPU model so it remains independent of the training backend.
    pub fn train_with_validation<S, V>(
        &mut self,
        dataset: &mut S,
        validation: Option<&mut V>,
        eval_interval: usize,
        eval_steps: usize,
    ) -> TrainExitStatus
    where
        S: TokenStream,
        V: TokenStream + ?Sized,
    {
        self.train_with_validation_and_telemetry(
            dataset,
            validation,
            eval_interval,
            eval_steps,
            |_| {},
        )
    }

    /// Executes training while invoking `on_step` after each optimizer update.
    pub fn train_with_validation_and_telemetry<S, V, F>(
        &mut self,
        dataset: &mut S,
        mut validation: Option<&mut V>,
        eval_interval: usize,
        eval_steps: usize,
        mut on_step: F,
    ) -> TrainExitStatus
    where
        S: TokenStream,
        V: TokenStream + ?Sized,
        F: FnMut(TrainingTelemetry),
    {
        if self.worker_snapshot.is_some() {
            return TrainExitStatus::Aborted("Distributed checkpoints require --arch-worker; use a weights-only warm start to change training topology".into());
        }
        if self.config.seq_len == 0 || self.config.checkpoint_interval_steps == 0 {
            return TrainExitStatus::Aborted(
                "Sequence length and checkpoint interval must be positive".into(),
            );
        }
        let mut last_loss = self.last_loss;

        let identity = dataset.identity();
        if self
            .dataset_identity
            .as_ref()
            .is_some_and(|saved| saved != &identity)
        {
            return TrainExitStatus::Aborted("Dataset differs from checkpoint".into());
        }
        self.dataset_identity = Some(identity);
        if self.dataset_path.is_none() {
            self.dataset_path = dataset
                .source_path()
                .map(|path| path.to_string_lossy().into_owned());
        }
        // If resuming
        // and the dataset is at position 0, seek to the recorded checkpoint offset
        if self.initial_dataset_cursor > 0 && dataset.cursor() == 0 {
            if let Err(e) = dataset.seek(self.initial_dataset_cursor) {
                return TrainExitStatus::Aborted(format!(
                    "Failed to seek dataset to checkpoint cursor {}: {e}",
                    self.initial_dataset_cursor
                ));
            }
        }

        let mut last_saved: Option<(usize, PathBuf)> = None;
        let mut loss_history: VecDeque<f64> = VecDeque::with_capacity(20);

        if let Err(e) = self
            .config
            .byte_patch
            .validate_backend(&self.config.backend)
        {
            return TrainExitStatus::Aborted(e);
        }
        let byte_plan =
            match ByteBatchPlan::new(&self.config.byte_patch, self.model.config.vocab_size) {
                Ok(plan) => plan,
                Err(e) => {
                    return TrainExitStatus::Aborted(format!(
                        "Invalid byte-patch configuration: {e}"
                    ));
                }
            };

        if matches!(self.config.backend.as_str(), "metal" | "native-cuda") {
            return self.train_native_gpu_with_validation_and_telemetry(
                dataset,
                validation,
                eval_interval,
                eval_steps,
                on_step,
            );
        }

        while self.step < self.config.max_steps {
            let step_started = Instant::now();
            let step_start_cursor = dataset.cursor();
            // Check if pause signal was received
            if self.pause_flag.load(Ordering::SeqCst) {
                let ckpt_path = self.save_state(step_start_cursor, last_loss);
                return match ckpt_path {
                    Ok(path) => TrainExitStatus::Paused {
                        checkpoint_path: path,
                        step: self.step,
                        loss: last_loss,
                    },
                    Err(e) => {
                        TrainExitStatus::Aborted(format!("Failed to save pause checkpoint: {e}"))
                    }
                };
            }

            let accumulation_steps = self.config.gradient_accumulation_steps.max(1);
            let batch_size = self.config.batch_size.max(1);
            let mut accumulated_gradients = HashMap::new();
            let mut accumulated_loss = 0.0f32;
            let device = match self.config.backend.as_str() {
                "cpu" => burn::tensor::Device::flex(),
                "wgpu" => burn::tensor::Device::wgpu(Default::default()),
                _ => return TrainExitStatus::Aborted("Unknown training backend".into()),
            };
            let mut weights = self.model.export_weights();
            let mut tripped_non_finite: Option<(FailureKind, String)> = None;
            {
                let graph = match crate::training::autodiff::DifferentiableModel::new(
                    &self.model.config,
                    &weights,
                    device.clone(),
                ) {
                    Ok(g) => g,
                    Err(e) => return TrainExitStatus::Aborted(e),
                };
                for micro in 0..accumulation_steps {
                    let mut batch_inputs = Vec::with_capacity(batch_size * self.config.seq_len);
                    let mut batch_targets = Vec::with_capacity(batch_size * self.config.seq_len);
                    // Only populated when a byte-patch denoising objective is active.
                    let mut batch_masked: Vec<i64> = Vec::new();
                    let mut latent_scale: Vec<f32> = Vec::new();
                    let mut latent_add: Vec<f32> = Vec::new();
                    for seq in 0..batch_size {
                        let seq_cursor = dataset.cursor();
                        let (inputs, targets) = match dataset.next_batch(self.config.seq_len) {
                            Ok(batch) => batch,
                            Err(e) => return TrainExitStatus::Aborted(e.to_string()),
                        };
                        if let Err(e) = crate::training::autodiff::validate_batch(
                            &self.model.config,
                            &inputs,
                            &targets,
                        ) {
                            return TrainExitStatus::Aborted(e);
                        }
                        if let Some(plan) = byte_plan.as_ref() {
                            let prepared = match plan.prepare_sequence(
                                seq_cursor,
                                self.step as u64,
                                (micro * batch_size + seq) as u64,
                                &inputs,
                                &targets,
                                self.model.config.d_model,
                            ) {
                                Ok(p) => p,
                                Err(e) => {
                                    return TrainExitStatus::Aborted(format!(
                                        "byte-patch denoising failed: {e}"
                                    ));
                                }
                            };
                            batch_inputs.extend_from_slice(&prepared.inputs);
                            batch_masked.extend_from_slice(&prepared.targets);
                            if let Some(latent) = prepared.latent {
                                latent_scale.extend(latent.scale);
                                latent_add.extend(latent.add);
                            }
                        } else {
                            batch_inputs.extend_from_slice(&inputs);
                            batch_targets.extend_from_slice(&targets);
                        }
                    }
                    let mut embedded = graph.embeddings(&batch_inputs);
                    if !latent_scale.is_empty() {
                        let rows = batch_inputs.len();
                        let d_model = self.model.config.d_model;
                        embedded = embedded * graph.tensor(&latent_scale, rows, d_model)
                            + graph.tensor(&latent_add, rows, d_model);
                    }
                    let hidden = graph.layers_batched(
                        embedded,
                        batch_size,
                        self.config.seq_len,
                        0,
                        self.model.config.num_layers,
                    );
                    let logits = graph.head(hidden);
                    let loss = if byte_plan.is_some() {
                        match graph.loss_masked(logits, &batch_masked) {
                            Ok(loss) => loss,
                            Err(e) => return TrainExitStatus::Aborted(e),
                        }
                    } else {
                        graph.loss(logits, &batch_targets)
                    };
                    let loss_value = {
                        let loss_probe = loss.clone();
                        match crate::training::autodiff::values(loss_probe) {
                            Ok(v) => match v.first().copied() {
                                Some(val) => val,
                                None => {
                                    return TrainExitStatus::Aborted("Missing scalar loss".into());
                                }
                            },
                            Err(e) => return TrainExitStatus::Aborted(e),
                        }
                    };
                    if !loss_value.is_finite() {
                        tripped_non_finite = Some((
                            FailureKind::NonFiniteLoss,
                            format!(
                                "Runtime guard tripped at step {}: non-finite loss ({loss_value})",
                                self.step + 1
                            ),
                        ));
                        break;
                    }
                    let gradients = match graph.gradients(loss) {
                        Ok(g) => g,
                        Err(e) => return TrainExitStatus::Aborted(e),
                    };

                    accumulated_loss += loss_value;
                    for (name, gradient) in gradients {
                        let entry = accumulated_gradients
                            .entry(name)
                            .or_insert_with(|| vec![0.0; gradient.len()]);
                        for (sum, value) in entry.iter_mut().zip(gradient) {
                            *sum += value;
                        }
                    }
                }
                drop(graph);
            }
            if let Some((kind, reason)) = tripped_non_finite {
                return self.trip_with_last_good_snapshot(
                    kind,
                    reason,
                    step_start_cursor,
                    last_saved.as_ref(),
                );
            }

            let candidate_loss = accumulated_loss / accumulation_steps as f32;
            if !candidate_loss.is_finite() {
                return self.trip_with_last_good_snapshot(
                    FailureKind::NonFiniteLoss,
                    format!(
                        "Runtime guard tripped at step {}: non-finite accumulated loss ({candidate_loss})",
                        self.step + 1
                    ),
                    step_start_cursor,
                    last_saved.as_ref(),
                );
            }

            for gradient in accumulated_gradients.values_mut() {
                for value in gradient {
                    *value /= accumulation_steps as f32;
                }
            }

            if !crate::training::autodiff::check_gradients_finite(&accumulated_gradients) {
                return self.trip_with_last_good_snapshot(
                    FailureKind::NonFiniteGradient,
                    format!(
                        "Runtime guard tripped at step {}: non-finite gradient detected before optimizer update",
                        self.step + 1
                    ),
                    step_start_cursor,
                    last_saved.as_ref(),
                );
            }

            if self.config.loss_spike_multiplier > 0.0
                && self.config.loss_spike_multiplier.is_finite()
                && loss_history.len() >= 5
            {
                let avg = loss_history.iter().sum::<f64>() / loss_history.len() as f64;
                if avg.is_finite()
                    && avg > 0.0
                    && f64::from(candidate_loss) > self.config.loss_spike_multiplier * avg
                {
                    let reason = format!(
                        "Runtime guard tripped at step {}: loss {candidate_loss:.4} exceeded {:.2}x moving avg ({avg:.4})",
                        self.step + 1,
                        self.config.loss_spike_multiplier
                    );
                    return self.trip_with_last_good_snapshot(
                        FailureKind::LossSpike {
                            loss: candidate_loss,
                            moving_avg: avg,
                            multiplier: self.config.loss_spike_multiplier,
                        },
                        reason,
                        step_start_cursor,
                        last_saved.as_ref(),
                    );
                }
            }

            let gradient_norm = crate::training::autodiff::clip_grad_norm(
                &mut accumulated_gradients,
                self.config.grad_clip_norm,
            );
            if !gradient_norm.is_finite() {
                return self.trip_with_last_good_snapshot(
                    FailureKind::NonFiniteGradient,
                    format!(
                        "Runtime guard tripped at step {}: non-finite gradient norm ({gradient_norm})",
                        self.step + 1
                    ),
                    step_start_cursor,
                    last_saved.as_ref(),
                );
            }
            if let Err(e) = crate::training::autodiff::adamw(
                &mut weights,
                &accumulated_gradients,
                &mut self.optimizer_m,
                &mut self.optimizer_v,
                &self.config,
                self.step,
            ) {
                return self.trip_with_last_good_snapshot(
                    FailureKind::NonFiniteGradient,
                    format!(
                        "Runtime guard tripped at step {}: optimizer validation failed: {e}",
                        self.step + 1
                    ),
                    step_start_cursor,
                    last_saved.as_ref(),
                );
            }
            self.model.load_weights(&weights);

            last_loss = candidate_loss;
            self.last_loss = last_loss;
            self.step += 1;
            if loss_history.len() >= 20 {
                loss_history.pop_front();
            }
            loss_history.push_back(f64::from(last_loss));

            let elapsed = step_started.elapsed().as_secs_f64();

            // Validation cadence is independent from checkpoint cadence.  A caller may
            // request frequent held-out measurements while retaining fewer, less frequent
            // durable snapshots; coupling the two silently skipped evaluations whenever the
            // intervals did not share a common step.
            let mut step_validation_loss = None;
            if let Some(validation_stream) = validation.as_deref_mut() {
                if eval_interval > 0 && self.step.is_multiple_of(eval_interval) {
                    match self.evaluate(validation_stream, eval_steps) {
                        Ok(loss) => {
                            self.validation_loss = Some(loss);
                            step_validation_loss = Some(loss);
                        }
                        Err(e) => return TrainExitStatus::Aborted(e),
                    }
                }
            }

            on_step(TrainingTelemetry {
                step: self.step,
                loss: last_loss,
                validation_loss: step_validation_loss,
                step_time_ms: elapsed * 1000.0,
                tokens_per_second: if elapsed > 0.0 {
                    (accumulation_steps * batch_size * self.config.seq_len) as f64 / elapsed
                } else {
                    0.0
                },
                learning_rate: self.config.learning_rate,
                gradient_norm,
            });

            // Periodic checkpoint save
            if self
                .step
                .is_multiple_of(self.config.checkpoint_interval_steps)
            {
                match self.save_state(dataset.cursor(), last_loss) {
                    Ok(path) => last_saved = Some((self.step, path)),
                    Err(e) => return TrainExitStatus::Aborted(e.to_string()),
                }
                // Memory hygiene: prune cached allocator scratch buffers at checkpoint intervals
                if self.config.backend == "wgpu" {
                    let dev = burn::tensor::Device::wgpu(Default::default());
                    let _ = dev.sync();
                    dev.memory_cleanup();
                }
            }
        }

        // Save final checkpoint snapshot upon loop completion unless this exact step
        // was already persisted by the periodic checkpoint interval.
        if !last_saved
            .as_ref()
            .is_some_and(|(saved_step, saved_path)| *saved_step == self.step && saved_path.exists())
        {
            if let Err(e) = self.save_state(dataset.cursor(), last_loss) {
                return TrainExitStatus::Aborted(e.to_string());
            }
        }

        TrainExitStatus::Completed {
            final_step: self.step,
            final_loss: last_loss,
        }
    }

    /// Device-resident native GPU training loop (Apple Metal/MPS or NVIDIA CUDA/cuBLAS
    /// with fused FlashAttention-2 forward & backward kernels).
    fn train_native_gpu_with_validation_and_telemetry<S, V, F>(
        &mut self,
        dataset: &mut S,
        mut validation: Option<&mut V>,
        eval_interval: usize,
        eval_steps: usize,
        mut on_step: F,
    ) -> TrainExitStatus
    where
        S: TokenStream,
        V: TokenStream + ?Sized,
        F: FnMut(TrainingTelemetry),
    {
        let requested = self.config.backend.as_str();
        let compiled = crate::training::native_stage::compiled_native_backend_name();
        if !crate::training::native_stage::is_native_gpu_compiled() || requested != compiled {
            return TrainExitStatus::Aborted(format!(
                "Requested native backend '{requested}' is not compiled in this binary (available native backend: '{compiled}')"
            ));
        }

        if let Err(e) = self
            .config
            .byte_patch
            .validate_backend(&self.config.backend)
        {
            return TrainExitStatus::Aborted(e);
        }
        let byte_plan =
            match ByteBatchPlan::new(&self.config.byte_patch, self.model.config.vocab_size) {
                Ok(plan) => plan,
                Err(e) => {
                    return TrainExitStatus::Aborted(format!(
                        "Invalid byte-patch configuration: {e}"
                    ));
                }
            };
        if byte_plan
            .as_ref()
            .is_some_and(|plan| !plan.supports_native_backend())
        {
            return TrainExitStatus::Aborted(format!(
                "--denoise {} perturbs device-resident embeddings and is only supported on the cpu/wgpu training backends",
                self.config.byte_patch.denoise.mode
            ));
        }

        let initial_weights = self.model.export_weights();
        let accumulation_steps = self.config.gradient_accumulation_steps.max(1);
        let batch_size = self.config.batch_size.max(1);
        let total_micro_seqs = accumulation_steps.saturating_mul(batch_size);
        let mut native = match crate::training::NativeResidentStage::new_for_stage_with_batch(
            &self.model.config,
            &initial_weights,
            &self.optimizer_m,
            &self.optimizer_v,
            0..self.model.config.num_layers,
            true,
            true,
            self.config.amp_fp16,
            1,
            batch_size,
        ) {
            Ok(stage) => stage,
            Err(e) => return TrainExitStatus::Aborted(e),
        };
        tracing::info!(
            device = %native.device_info(),
            allocated_mib = native.allocated_bytes() / (1024 * 1024),
            batch_size,
            "Initialized native GPU local training stage"
        );

        let sync_to_host = |native: &crate::training::NativeResidentStage,
                            model: &mut TransformerLm,
                            opt_m: &mut HashMap<String, Vec<f32>>,
                            opt_v: &mut HashMap<String, Vec<f32>>|
         -> Result<(), String> {
            let w = native.export_weights()?;
            model.load_weights(&w);
            let (m, v) = native.export_optimizer_state()?;
            *opt_m = m;
            *opt_v = v;
            Ok(())
        };

        let mut last_loss = self.last_loss;
        let mut last_saved: Option<(usize, PathBuf)> = None;
        let mut loss_history: VecDeque<f64> = VecDeque::with_capacity(20);

        while self.step < self.config.max_steps {
            let step_started = Instant::now();
            let step_start_cursor = dataset.cursor();
            if self.pause_flag.load(Ordering::SeqCst) {
                if !native.host_synced {
                    if let Err(e) = sync_to_host(
                        &native,
                        &mut self.model,
                        &mut self.optimizer_m,
                        &mut self.optimizer_v,
                    ) {
                        return TrainExitStatus::Aborted(format!(
                            "Failed syncing native GPU state before pause: {e}"
                        ));
                    }
                    native.host_synced = true;
                }
                return match self.save_state(step_start_cursor, last_loss) {
                    Ok(path) => TrainExitStatus::Paused {
                        checkpoint_path: path,
                        step: self.step,
                        loss: last_loss,
                    },
                    Err(e) => {
                        TrainExitStatus::Aborted(format!("Failed to save pause checkpoint: {e}"))
                    }
                };
            }

            let mut accumulated_loss = 0.0f32;
            let mut tripped_non_finite: Option<(FailureKind, String)> = None;

            for micro in 0..accumulation_steps {
                let mut batch_inputs = Vec::with_capacity(batch_size * self.config.seq_len);
                let mut batch_masked = Vec::with_capacity(batch_size * self.config.seq_len);
                for seq in 0..batch_size {
                    let seq_cursor = dataset.cursor();
                    let (inputs, targets) = match dataset.next_batch(self.config.seq_len) {
                        Ok(batch) => batch,
                        Err(e) => return TrainExitStatus::Aborted(e.to_string()),
                    };
                    if let Err(e) = crate::training::autodiff::validate_batch(
                        &self.model.config,
                        &inputs,
                        &targets,
                    ) {
                        return TrainExitStatus::Aborted(e);
                    }
                    if let Some(plan) = byte_plan.as_ref() {
                        let prepared = match plan.prepare_sequence(
                            seq_cursor,
                            self.step as u64,
                            (micro * batch_size + seq) as u64,
                            &inputs,
                            &targets,
                            self.model.config.d_model,
                        ) {
                            Ok(p) => p,
                            Err(e) => {
                                return TrainExitStatus::Aborted(format!(
                                    "byte-patch denoising failed: {e}"
                                ));
                            }
                        };
                        batch_inputs.extend_from_slice(&prepared.inputs);
                        batch_masked.extend_from_slice(&prepared.targets);
                    } else {
                        batch_inputs.extend_from_slice(&inputs);
                        batch_masked.extend(targets.into_iter().map(i64::from));
                    }
                }
                let loss_value = match native.forward_backward_full_tokens_batched(
                    &batch_inputs,
                    &batch_masked,
                    batch_size,
                    self.config.seq_len,
                    0,
                    None,
                    true,
                ) {
                    Ok(v) => v,
                    Err(e) => return TrainExitStatus::Aborted(e),
                };
                if !loss_value.is_finite() {
                    tripped_non_finite = Some((
                        FailureKind::NonFiniteLoss,
                        format!(
                            "Runtime guard tripped at step {}: non-finite loss ({loss_value})",
                            self.step + 1
                        ),
                    ));
                    break;
                }
                accumulated_loss += loss_value;
            }

            if let Some((kind, reason)) = tripped_non_finite {
                native.clear_pending_gradients();
                if !native.host_synced {
                    let _ = sync_to_host(
                        &native,
                        &mut self.model,
                        &mut self.optimizer_m,
                        &mut self.optimizer_v,
                    );
                    native.host_synced = true;
                }
                return self.trip_with_last_good_snapshot(
                    kind,
                    reason,
                    step_start_cursor,
                    last_saved.as_ref(),
                );
            }

            let candidate_loss = accumulated_loss / accumulation_steps as f32;
            if !candidate_loss.is_finite() {
                native.clear_pending_gradients();
                if !native.host_synced {
                    let _ = sync_to_host(
                        &native,
                        &mut self.model,
                        &mut self.optimizer_m,
                        &mut self.optimizer_v,
                    );
                    native.host_synced = true;
                }
                return self.trip_with_last_good_snapshot(
                    FailureKind::NonFiniteLoss,
                    format!(
                        "Runtime guard tripped at step {}: non-finite accumulated loss ({candidate_loss})",
                        self.step + 1
                    ),
                    step_start_cursor,
                    last_saved.as_ref(),
                );
            }

            if accumulation_steps > 1 {
                if let Err(e) = native.average_pending_gradients(accumulation_steps as f32) {
                    return TrainExitStatus::Aborted(e);
                }
            }

            let (grads_finite, norm_sq) = match native.pending_grad_norm_sq_checked() {
                Ok(pair) => pair,
                Err(e) => return TrainExitStatus::Aborted(e),
            };
            let gradient_norm = norm_sq.sqrt();
            if !grads_finite || !gradient_norm.is_finite() {
                native.clear_pending_gradients();
                if !native.host_synced {
                    let _ = sync_to_host(
                        &native,
                        &mut self.model,
                        &mut self.optimizer_m,
                        &mut self.optimizer_v,
                    );
                    native.host_synced = true;
                }
                return self.trip_with_last_good_snapshot(
                    FailureKind::NonFiniteGradient,
                    format!(
                        "Runtime guard tripped at step {}: non-finite gradient detected before optimizer update",
                        self.step + 1
                    ),
                    step_start_cursor,
                    last_saved.as_ref(),
                );
            }

            if self.config.loss_spike_multiplier > 0.0
                && self.config.loss_spike_multiplier.is_finite()
                && loss_history.len() >= 5
            {
                let avg = loss_history.iter().sum::<f64>() / loss_history.len() as f64;
                if avg.is_finite()
                    && avg > 0.0
                    && f64::from(candidate_loss) > self.config.loss_spike_multiplier * avg
                {
                    native.clear_pending_gradients();
                    if !native.host_synced {
                        let _ = sync_to_host(
                            &native,
                            &mut self.model,
                            &mut self.optimizer_m,
                            &mut self.optimizer_v,
                        );
                        native.host_synced = true;
                    }
                    let reason = format!(
                        "Runtime guard tripped at step {}: loss {candidate_loss:.4} exceeded {:.2}x moving avg ({avg:.4})",
                        self.step + 1,
                        self.config.loss_spike_multiplier
                    );
                    return self.trip_with_last_good_snapshot(
                        FailureKind::LossSpike {
                            loss: candidate_loss,
                            moving_avg: avg,
                            multiplier: self.config.loss_spike_multiplier,
                        },
                        reason,
                        step_start_cursor,
                        last_saved.as_ref(),
                    );
                }
            }

            let clip_scale = crate::training::autodiff::compute_grad_clip_scale(
                gradient_norm,
                self.config.grad_clip_norm,
            );
            if let Err(e) = native.adamw_step(&self.config, self.step, clip_scale) {
                return TrainExitStatus::Aborted(e);
            }

            last_loss = candidate_loss;
            self.last_loss = last_loss;
            self.step += 1;
            if loss_history.len() >= 20 {
                loss_history.pop_front();
            }
            loss_history.push_back(f64::from(last_loss));

            let elapsed = step_started.elapsed().as_secs_f64();

            let mut step_validation_loss = None;
            if let Some(validation_stream) = validation.as_deref_mut() {
                if eval_interval > 0 && self.step.is_multiple_of(eval_interval) {
                    if let Err(e) = sync_to_host(
                        &native,
                        &mut self.model,
                        &mut self.optimizer_m,
                        &mut self.optimizer_v,
                    ) {
                        return TrainExitStatus::Aborted(e);
                    }
                    native.host_synced = true;
                    match self.evaluate(validation_stream, eval_steps) {
                        Ok(loss) => {
                            self.validation_loss = Some(loss);
                            step_validation_loss = Some(loss);
                        }
                        Err(e) => return TrainExitStatus::Aborted(e),
                    }
                }
            }

            on_step(TrainingTelemetry {
                step: self.step,
                loss: last_loss,
                validation_loss: step_validation_loss,
                step_time_ms: elapsed * 1000.0,
                tokens_per_second: if elapsed > 0.0 {
                    (total_micro_seqs * self.config.seq_len) as f64 / elapsed
                } else {
                    0.0
                },
                learning_rate: self.config.learning_rate,
                gradient_norm,
            });

            if self
                .step
                .is_multiple_of(self.config.checkpoint_interval_steps)
            {
                if !native.host_synced {
                    if let Err(e) = sync_to_host(
                        &native,
                        &mut self.model,
                        &mut self.optimizer_m,
                        &mut self.optimizer_v,
                    ) {
                        return TrainExitStatus::Aborted(e);
                    }
                    native.host_synced = true;
                }
                match self.save_state(dataset.cursor(), last_loss) {
                    Ok(path) => last_saved = Some((self.step, path)),
                    Err(e) => return TrainExitStatus::Aborted(e.to_string()),
                }
            }
        }

        if !native.host_synced {
            if let Err(e) = sync_to_host(
                &native,
                &mut self.model,
                &mut self.optimizer_m,
                &mut self.optimizer_v,
            ) {
                return TrainExitStatus::Aborted(e);
            }
            native.host_synced = true;
        }
        if !last_saved
            .as_ref()
            .is_some_and(|(saved_step, saved_path)| *saved_step == self.step && saved_path.exists())
        {
            if let Err(e) = self.save_state(dataset.cursor(), last_loss) {
                return TrainExitStatus::Aborted(e.to_string());
            }
        }

        TrainExitStatus::Completed {
            final_step: self.step,
            final_loss: last_loss,
        }
    }

    /// Computes mean next-token cross-entropy over at most `steps` batches.
    pub fn evaluate<S: TokenStream + ?Sized>(
        &self,
        dataset: &mut S,
        steps: usize,
    ) -> Result<f32, String> {
        if steps == 0 {
            return Err("evaluation steps must be positive".into());
        }
        let saved_cursor = dataset.cursor();
        let result = (|| {
            let mut total = 0.0f32;
            for _ in 0..steps {
                let (inputs, targets) = dataset
                    .next_batch(self.config.seq_len)
                    .map_err(|e| format!("validation stream error: {e}"))?;
                crate::training::autodiff::validate_batch(&self.model.config, &inputs, &targets)?;
                let logits = self.model.forward(&inputs);
                total += self.model.compute_loss_and_grad(&logits, &targets).0;
            }
            Ok(total / steps as f32)
        })();
        dataset
            .seek(saved_cursor)
            .map_err(|e| format!("failed to restore validation cursor: {e}"))?;
        result
    }

    pub fn is_state_finite(&self) -> bool {
        self.last_loss.is_finite()
            && self
                .model
                .export_weights()
                .values()
                .all(|v| crate::compute::zig_kernels::check_finite_f32(v))
            && self
                .optimizer_m
                .values()
                .all(|v| crate::compute::zig_kernels::check_finite_f32(v))
            && self
                .optimizer_v
                .values()
                .all(|v| crate::compute::zig_kernels::check_finite_f32(v))
    }

    fn trip_with_last_good_snapshot(
        &self,
        kind: FailureKind,
        reason: String,
        step_start_cursor: u64,
        last_saved: Option<&(usize, PathBuf)>,
    ) -> TrainExitStatus {
        let recovery_checkpoint = if !self.config.auto_snapshot_on_failure {
            None
        } else if !self.is_state_finite() {
            return TrainExitStatus::Aborted(format!(
                "{reason}; refusing to save corrupt non-finite in-memory state"
            ));
        } else if let Some((saved_step, saved_path)) = last_saved
            .filter(|(saved_step, saved_path)| *saved_step == self.step && saved_path.is_file())
        {
            let _ = saved_step;
            Some(saved_path.clone())
        } else {
            match self.save_state(step_start_cursor, self.last_loss) {
                Ok(path) => Some(path),
                Err(e) => {
                    return TrainExitStatus::Aborted(format!(
                        "{reason}; failed to save recovery snapshot: {e}"
                    ));
                }
            }
        };

        TrainExitStatus::Tripped {
            kind,
            reason,
            step: self.step,
            last_good_loss: self.last_loss,
            recovery_checkpoint,
        }
    }

    /// Returns the root checkpoint directory managed by this trainer.
    pub fn checkpoint_base_dir(&self) -> &Path {
        self.checkpoint_manager.base_dir()
    }

    /// Persists the active trainer state into a checkpoint and prunes older snapshots using `keep_checkpoints`.
    pub fn save_state(&self, dataset_cursor: u64, loss: f32) -> Result<PathBuf, CheckpointError> {
        self.save_state_with_retention(dataset_cursor, loss, self.config.keep_checkpoints)
    }

    /// Persists the active trainer state into a checkpoint with customizable retention.
    pub fn save_state_with_retention(
        &self,
        dataset_cursor: u64,
        loss: f32,
        keep_count: usize,
    ) -> Result<PathBuf, CheckpointError> {
        #[cfg(test)]
        tests::record_test_save();
        let weights = self.model.borrowed_weights();
        let timestamp_utc = chrono::Utc::now().to_rfc3339();
        let resume_version = if self.config.byte_patch.is_default() {
            RESUME_FORMAT_VERSION_DEFAULT
        } else {
            RESUME_FORMAT_VERSION_BYTE_PATCH
        };
        let borrowed = super::checkpoint::BorrowedCheckpoint {
            version: resume_version,
            trainer: Some(&self.config),
            dataset_identity: self.dataset_identity.as_deref(),
            dataset_path: self.dataset_path.as_deref(),
            worker_snapshot_hash: self.worker_snapshot_hash.as_deref(),
            execution_plan_hash: self.execution_plan_hash.as_deref(),
            worker: self.worker_snapshot.as_ref(),
            step: self.step,
            epoch: self.epoch,
            loss,
            validation_loss: self.validation_loss,
            learning_rate: self.config.learning_rate,
            dataset_cursor,
            config: &self.model.config,
            weights: &weights,
            optimizer_m: &self.optimizer_m,
            optimizer_v: &self.optimizer_v,
            timestamp_utc: &timestamp_utc,
            extensions: Default::default(),
        };

        self.checkpoint_manager
            .save_borrowed_with_retention(&borrowed, keep_count)
    }

    /// Persists the active trainer state into a checkpoint while streaming a pre-encoded worker
    /// snapshot directly from `worker_snapshot_file` without cloning weights or re-encoding the
    /// worker payload.
    pub fn save_state_with_worker_file(
        &self,
        dataset_cursor: u64,
        loss: f32,
        keep_count: usize,
        worker_snapshot_file: &Path,
    ) -> Result<PathBuf, CheckpointError> {
        #[cfg(test)]
        tests::record_test_save();
        let weights = self.model.borrowed_weights();
        let timestamp_utc = chrono::Utc::now().to_rfc3339();
        let resume_version = if self.config.byte_patch.is_default() {
            RESUME_FORMAT_VERSION_DEFAULT
        } else {
            RESUME_FORMAT_VERSION_BYTE_PATCH
        };
        let borrowed = super::checkpoint::BorrowedCheckpoint {
            version: resume_version,
            trainer: Some(&self.config),
            dataset_identity: self.dataset_identity.as_deref(),
            dataset_path: self.dataset_path.as_deref(),
            worker_snapshot_hash: self.worker_snapshot_hash.as_deref(),
            execution_plan_hash: self.execution_plan_hash.as_deref(),
            worker: None,
            step: self.step,
            epoch: self.epoch,
            loss,
            validation_loss: self.validation_loss,
            learning_rate: self.config.learning_rate,
            dataset_cursor,
            config: &self.model.config,
            weights: &weights,
            optimizer_m: &self.optimizer_m,
            optimizer_v: &self.optimizer_v,
            timestamp_utc: &timestamp_utc,
            extensions: Default::default(),
        };

        self.checkpoint_manager
            .save_borrowed_with_worker_file_and_retention(
                &borrowed,
                worker_snapshot_file,
                keep_count,
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::dataset::{DatasetError, SyntheticTokenDataset};
    use crate::training::model::TransformerConfig;
    use std::cell::Cell;

    thread_local! {
        static TEST_SAVE_CALLS: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn record_test_save() {
        TEST_SAVE_CALLS.with(|c| c.set(c.get() + 1));
    }

    fn reset_test_save_calls() -> usize {
        TEST_SAVE_CALLS.with(|c| c.replace(0))
    }

    fn take_test_save_calls() -> usize {
        TEST_SAVE_CALLS.with(|c| c.replace(0))
    }

    #[test]
    fn test_trainer_executes_and_pauses_gracefully() {
        let temp_dir = std::env::temp_dir().join(format!("test_trainer_{}", uuid::Uuid::new_v4()));

        let cfg = TransformerConfig::micro_config();
        let model = TransformerLm::new(cfg);

        let train_cfg = TrainerConfig {
            learning_rate: 1e-3,
            max_steps: 20,
            checkpoint_interval_steps: 5,
            seq_len: 16,
            ..Default::default()
        };

        let mut trainer = Trainer::new(model, train_cfg, &temp_dir).expect("Create trainer");
        let mut dataset = SyntheticTokenDataset::new(500, 128);

        // Signal pause after step 3
        trainer.request_pause();

        let status = trainer.train(&mut dataset);
        match status {
            TrainExitStatus::Paused {
                checkpoint_path,
                step,
                ..
            } => {
                assert!(checkpoint_path.exists());
                assert_eq!(step, 0); // Paused before step execution
            }
            other => panic!("Expected Paused status, got {:?}", other),
        }

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn validation_runs_on_its_own_cadence() {
        let temp_dir = std::env::temp_dir().join(format!(
            "test_trainer_validation_cadence_{}",
            uuid::Uuid::new_v4()
        ));
        let cfg = TransformerConfig::micro_config();
        let train_cfg = TrainerConfig {
            learning_rate: 1e-3,
            max_steps: 3,
            checkpoint_interval_steps: 3,
            seq_len: 8,
            ..Default::default()
        };
        let mut trainer =
            Trainer::new(TransformerLm::new(cfg), train_cfg, &temp_dir).expect("create trainer");
        let mut train = SyntheticTokenDataset::new(512, 128);
        let mut validation = SyntheticTokenDataset::new(512, 128);

        let status = trainer.train_with_validation(&mut train, Some(&mut validation), 1, 1);
        assert!(matches!(
            status,
            TrainExitStatus::Completed { final_step: 3, .. }
        ));
        assert!(trainer.validation_loss.is_some());

        let latest = CheckpointManager::new(&temp_dir)
            .expect("checkpoint manager")
            .list()
            .expect("checkpoint list")
            .pop()
            .expect("latest checkpoint");
        let checkpoint =
            CheckpointManager::load(latest.join("checkpoint.json")).expect("load checkpoint");
        assert!(checkpoint.validation_loss.is_some());
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn learnable_corpus_reduces_training_and_validation_loss() {
        let temp_dir = std::env::temp_dir().join(format!(
            "test_trainer_learning_probe_{}",
            uuid::Uuid::new_v4()
        ));
        let cfg = TransformerConfig {
            vocab_size: 8,
            d_model: 16,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            d_ff: 32,
            max_seq_len: 8,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        };
        let train_cfg = TrainerConfig {
            learning_rate: 1e-2,
            max_steps: 40,
            checkpoint_interval_steps: 40,
            seq_len: 8,
            batch_size: 1,
            ..Default::default()
        };
        let mut trainer = Trainer::new(TransformerLm::new_seeded(cfg, 7), train_cfg, &temp_dir)
            .expect("create trainer");
        let mut train = SyntheticTokenDataset::new(10_000, 8);
        let mut validation = SyntheticTokenDataset::new(10_000, 8);
        let mut train_losses = Vec::new();
        let mut validation_losses = Vec::new();

        let status = trainer.train_with_validation_and_telemetry(
            &mut train,
            Some(&mut validation),
            5,
            4,
            |telemetry| {
                train_losses.push(telemetry.loss);
                if let Some(loss) = telemetry.validation_loss {
                    validation_losses.push(loss);
                }
            },
        );

        assert!(matches!(
            status,
            TrainExitStatus::Completed { final_step: 40, .. }
        ));
        assert_eq!(train_losses.len(), 40);
        assert_eq!(validation_losses.len(), 8);
        assert!(train_losses
            .last()
            .is_some_and(|loss| *loss < train_losses[0] * 0.25));
        assert!(validation_losses
            .last()
            .is_some_and(|loss| *loss < validation_losses[0] * 0.25));
        assert!(trainer.is_state_finite());

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn resume_policy_exact_rejects_and_allow_all_safe_reports_overrides() {
        let dir = std::env::temp_dir().join(format!("test_resume_policy_{}", uuid::Uuid::new_v4()));
        let cfg = TransformerConfig::micro_config();
        let save_cfg = TrainerConfig {
            learning_rate: 1e-3,
            max_steps: 2,
            checkpoint_interval_steps: 2,
            seq_len: 8,
            batch_size: 2,
            gradient_accumulation_steps: 1,
            grad_clip_norm: 0.5,
            tokenizer_id: Some("byte:v1:256".into()),
            ..Default::default()
        };
        let mut trainer =
            Trainer::new(TransformerLm::new_seeded(cfg, 5), save_cfg.clone(), &dir).unwrap();
        let mut ds = SyntheticTokenDataset::new(256, 128);
        assert!(matches!(
            trainer.train(&mut ds),
            TrainExitStatus::Completed { final_step: 2, .. }
        ));
        let ckpt_path = dir.join("step_00000002/checkpoint.json");

        // Exact policy rejects batch_size, seq_len, and grad_clip_norm changes.
        let mut bad_bs = save_cfg.clone();
        bad_bs.max_steps = 4;
        bad_bs.batch_size = 4;
        assert!(matches!(
            Trainer::resume_from_with_policy(
                &ckpt_path,
                bad_bs,
                &dir,
                ResumeOverridePolicy::exact()
            ),
            Err(CheckpointError::ResumeConfigMismatch(_))
        ));

        let mut bad_seq = save_cfg.clone();
        bad_seq.max_steps = 4;
        bad_seq.seq_len = 4;
        assert!(matches!(
            Trainer::resume_from_with_policy(
                &ckpt_path,
                bad_seq,
                &dir,
                ResumeOverridePolicy::exact()
            ),
            Err(CheckpointError::ResumeConfigMismatch(_))
        ));

        let mut bad_clip = save_cfg.clone();
        bad_clip.max_steps = 4;
        bad_clip.grad_clip_norm = 0.25;
        assert!(matches!(
            Trainer::resume_from_with_policy(
                &ckpt_path,
                bad_clip,
                &dir,
                ResumeOverridePolicy::exact()
            ),
            Err(CheckpointError::ResumeConfigMismatch(_))
        ));

        let mut bad_tok = save_cfg.clone();
        bad_tok.max_steps = 4;
        bad_tok.tokenizer_id = Some("gpt2-bpe:v1:50257".into());
        assert!(matches!(
            Trainer::resume_from_with_policy(
                &ckpt_path,
                bad_tok,
                &dir,
                ResumeOverridePolicy::allow_all_safe()
            ),
            Err(CheckpointError::ResumeConfigMismatch(_))
        ));

        // allow_all_safe applies explicit safe overrides and emits ResumeReport.
        let override_cfg = TrainerConfig {
            learning_rate: 1e-3,
            max_steps: 4,
            checkpoint_interval_steps: 2,
            seq_len: 4,
            batch_size: 4,
            gradient_accumulation_steps: 2,
            grad_clip_norm: 0.25,
            tokenizer_id: Some("byte:v1:256".into()),
            ..Default::default()
        };
        let (resumed, report) = Trainer::resume_from_with_policy(
            &ckpt_path,
            override_cfg,
            &dir,
            ResumeOverridePolicy::allow_all_safe(),
        )
        .expect("allow_all_safe resume");
        assert_eq!(report.checkpoint_step, 2);
        assert_eq!(resumed.config.batch_size, 4);
        assert_eq!(resumed.config.gradient_accumulation_steps, 2);
        assert_eq!(resumed.config.seq_len, 4);
        assert!((resumed.config.grad_clip_norm - 0.25).abs() < 1e-12);
        let override_fields: Vec<&str> = report.applied_overrides.iter().map(|r| r.field).collect();
        assert!(override_fields.contains(&"batch_size"));
        assert!(override_fields.contains(&"gradient_accumulation_steps"));
        assert!(override_fields.contains(&"seq_len"));
        assert!(override_fields.contains(&"grad_clip_norm"));
        assert!(report.preserved_fields.contains(&"backend"));
        assert!(report.preserved_fields.contains(&"learning_rate"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn skips_duplicate_final_save_when_max_steps_matches_checkpoint_interval() {
        let dir = std::env::temp_dir().join(format!("test_no_dup_save_{}", uuid::Uuid::new_v4()));
        let cfg = TransformerConfig::micro_config();
        let train_cfg = TrainerConfig {
            learning_rate: 1e-3,
            max_steps: 2,
            checkpoint_interval_steps: 2,
            seq_len: 8,
            ..Default::default()
        };
        let mut trainer = Trainer::new(TransformerLm::new_seeded(cfg, 3), train_cfg, &dir).unwrap();
        let mut ds = SyntheticTokenDataset::new(256, 128);

        let _ = reset_test_save_calls();
        let status = trainer.train(&mut ds);
        let saves = take_test_save_calls();
        assert!(matches!(
            status,
            TrainExitStatus::Completed { final_step: 2, .. }
        ));
        assert_eq!(
            saves, 1,
            "final step coinciding with checkpoint_interval_steps must save once"
        );
        let step2_dir = dir.join("step_00000002");
        let tensor_blobs = std::fs::read_dir(&step2_dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with("tensors-") && n.ends_with(".zbin"))
            })
            .count();
        assert_eq!(tensor_blobs, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn local_nan_guard_trips_and_saves_resumable_snapshot_at_step_start_cursor() {
        let dir = std::env::temp_dir().join(format!("test_nan_trip_{}", uuid::Uuid::new_v4()));
        let cfg = TransformerConfig::micro_config();
        let train_cfg = TrainerConfig {
            learning_rate: 1e-3,
            max_steps: 1,
            checkpoint_interval_steps: 10,
            seq_len: 4,
            batch_size: 1,
            auto_snapshot_on_failure: true,
            ..Default::default()
        };
        let mut trainer = Trainer::new(TransformerLm::new_seeded(cfg, 7), train_cfg, &dir).unwrap();
        let mut ds = SyntheticTokenDataset::new(256, 128);
        assert!(matches!(
            trainer.train(&mut ds),
            TrainExitStatus::Completed { final_step: 1, .. }
        ));
        let cursor_before_bad_step = ds.cursor();
        assert!(cursor_before_bad_step > 0);

        // Scale finite parameters so forward/backward overflows f32 into non-finite loss/grads
        // while keeping pre-step model weights finite for safe recovery snapshot creation.
        let mut huge_weights = trainer.model.export_weights();
        for tensor in huge_weights.values_mut() {
            for v in tensor {
                *v *= 1e20;
            }
        }
        trainer.model.load_weights(&huge_weights);
        trainer.config.max_steps = 3;

        let status = trainer.train(&mut ds);
        let recovery_path = match status {
            TrainExitStatus::Tripped {
                kind,
                step,
                recovery_checkpoint,
                ..
            } => {
                assert!(matches!(
                    kind,
                    FailureKind::NonFiniteLoss | FailureKind::NonFiniteGradient
                ));
                assert_eq!(step, 1);
                recovery_checkpoint.expect("recovery snapshot must be saved")
            }
            other => panic!("expected Tripped, got {other:?}"),
        };

        let restored_cfg = TrainerConfig {
            learning_rate: 1e-3,
            max_steps: 3,
            checkpoint_interval_steps: 10,
            seq_len: 4,
            batch_size: 1,
            auto_snapshot_on_failure: true,
            ..Default::default()
        };
        let (resumed, report) = Trainer::resume_from_with_policy(
            &recovery_path,
            restored_cfg,
            &dir,
            ResumeOverridePolicy::exact(),
        )
        .expect("resume recovery snapshot");
        assert_eq!(resumed.step, 1);
        assert_eq!(report.dataset_cursor, cursor_before_bad_step);
        assert!(resumed.is_state_finite());

        let _ = std::fs::remove_dir_all(&dir);
    }

    struct SpikeStream {
        step_idx: usize,
        cursor: u64,
    }

    impl TokenStream for SpikeStream {
        fn next_batch(&mut self, seq_len: usize) -> Result<(Vec<u32>, Vec<u32>), DatasetError> {
            let token = if self.step_idx < 6 { 0 } else { 7 };
            self.step_idx += 1;
            self.cursor += seq_len as u64;
            Ok((vec![token; seq_len], vec![token; seq_len]))
        }

        fn cursor(&self) -> u64 {
            self.cursor
        }

        fn seek(&mut self, cursor: u64) -> Result<(), DatasetError> {
            self.cursor = cursor;
            Ok(())
        }

        fn identity(&self) -> String {
            "spike-stream:v1".into()
        }
    }

    #[test]
    fn loss_spike_breaker_trips_at_three_x_moving_average() {
        let dir = std::env::temp_dir().join(format!("test_loss_spike_{}", uuid::Uuid::new_v4()));
        let mut cfg = TransformerConfig::micro_config();
        cfg.vocab_size = 16;
        let train_cfg = TrainerConfig {
            learning_rate: 0.1,
            max_steps: 10,
            checkpoint_interval_steps: 10,
            seq_len: 4,
            batch_size: 1,
            auto_snapshot_on_failure: true,
            loss_spike_multiplier: 3.0,
            ..Default::default()
        };
        let mut trainer = Trainer::new(TransformerLm::new_seeded(cfg, 1), train_cfg, &dir).unwrap();
        let mut ds = SpikeStream {
            step_idx: 0,
            cursor: 0,
        };

        let status = trainer.train(&mut ds);
        match status {
            TrainExitStatus::Tripped {
                kind:
                    FailureKind::LossSpike {
                        loss,
                        moving_avg,
                        multiplier,
                    },
                step,
                recovery_checkpoint,
                ..
            } => {
                assert!(step >= 5);
                assert!((multiplier - 3.0).abs() < 1e-12);
                assert!(f64::from(loss) > 3.0 * moving_avg);
                assert!(recovery_checkpoint.is_some_and(|p| p.is_file()));
            }
            other => panic!("expected LossSpike Tripped, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn byte_grid_denoising_trains_and_exact_resume_enforces_layout_patcher_and_denoise() {
        use crate::training::byte_patch::{
            ByteModeConfig, InputCodec, PatcherConfig, PatcherKind, SequenceLayout,
        };
        use crate::training::denoise::{DenoiseConfig, DenoiseMode};

        let dir =
            std::env::temp_dir().join(format!("test_byte_grid_resume_{}", uuid::Uuid::new_v4()));
        let cfg = TransformerConfig {
            vocab_size: crate::training::BYTE_PATCH_VOCAB_SIZE,
            d_model: 32,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            d_ff: 64,
            max_seq_len: 16,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        };
        let patcher = PatcherConfig {
            kind: PatcherKind::FixedStride,
            stride: 4,
            utf8_safe: true,
            ..Default::default()
        };
        let denoise = DenoiseConfig {
            mode: DenoiseMode::BlockByte,
            mask_ratio: 0.25,
            seed: 77,
            ..Default::default()
        };
        let byte_patch = ByteModeConfig {
            codec: InputCodec::BytePatch,
            layout: Some(SequenceLayout::ByteGrid),
            patcher: patcher.clone(),
            denoise: denoise.clone(),
        };
        let lineage = crate::training::lineage::BuildLineage {
            git_sha: Some("abc1234".into()),
            git_dirty: Some(false),
            build_date: Some("2026-12-19".into()),
            build_profile: Some("test".into()),
        };
        let base_cfg = TrainerConfig {
            learning_rate: 1e-3,
            max_steps: 2,
            checkpoint_interval_steps: 2,
            seq_len: 8,
            batch_size: 1,
            grad_clip_norm: 1.0,
            tokenizer_id: Some(crate::training::BYTE_PATCH_IDENTITY.into()),
            byte_patch: byte_patch.clone(),
            build_lineage: Some(lineage.clone()),
            ..Default::default()
        };
        let mut trainer = Trainer::new(TransformerLm::new_seeded(cfg, 11), base_cfg.clone(), &dir)
            .expect("create byte-grid trainer");
        assert_eq!(
            trainer.config.byte_patch.layout,
            Some(SequenceLayout::ByteGrid)
        );
        assert_eq!(trainer.checkpoint_manager.base_dir(), dir.as_path());

        let mut dataset = SyntheticTokenDataset::new(2048, 261);
        let status = trainer.train(&mut dataset);
        let completed_loss = match status {
            TrainExitStatus::Completed {
                final_step,
                final_loss,
            } => {
                assert_eq!(final_step, 2);
                assert!(final_loss.is_finite());
                final_loss
            }
            other => panic!("expected completed byte-grid training, got {other:?}"),
        };
        assert!(trainer.is_state_finite());

        let ckpt_path = dir.join("step_00000002/checkpoint.json");
        let meta = CheckpointManager::load_metadata(&ckpt_path).expect("metadata");
        assert_eq!(meta.byte_mode(), byte_patch);
        assert_eq!(meta.byte_layout(), Some(SequenceLayout::ByteGrid));
        assert_eq!(
            meta.trainer.as_ref().and_then(|t| t.byte_patch.layout),
            Some(SequenceLayout::ByteGrid)
        );
        assert_eq!(meta.build_lineage(), Some(&lineage));
        let saved = CheckpointManager::load(&ckpt_path).expect("load checkpoint");
        assert_eq!(saved.resume.version, RESUME_FORMAT_VERSION_BYTE_PATCH);

        // Exact resume preserves byte-patch geometry/denoise and continues training.
        let newer_lineage = crate::training::lineage::BuildLineage {
            git_sha: Some("def5678".into()),
            git_dirty: Some(true),
            ..Default::default()
        };
        let resume_cfg = TrainerConfig {
            max_steps: 4,
            build_lineage: Some(newer_lineage.clone()),
            ..base_cfg.clone()
        };
        let (mut resumed, report) = Trainer::resume_from_with_policy(
            &ckpt_path,
            resume_cfg.clone(),
            &dir,
            ResumeOverridePolicy::exact(),
        )
        .expect("exact byte-grid resume");
        assert_eq!(report.checkpoint_step, 2);
        assert_eq!(report.dataset_cursor, dataset.cursor());
        assert_eq!(resumed.step, 2);
        assert_eq!(resumed.config.byte_patch, byte_patch);
        assert_eq!(resumed.config.build_lineage, Some(newer_lineage));
        assert_eq!(resumed.last_loss, completed_loss);

        let mut continue_ds = SyntheticTokenDataset::new(2048, 261);
        match resumed.train(&mut continue_ds) {
            TrainExitStatus::Completed {
                final_step,
                final_loss,
            } => {
                assert_eq!(final_step, 4);
                assert!(final_loss.is_finite());
            }
            other => panic!("expected resumed byte-grid training to complete, got {other:?}"),
        }

        // Changing layout or patcher geometry is never silently accepted.
        let mut bad_layout = resume_cfg.clone();
        bad_layout.byte_patch.layout = Some(SequenceLayout::PatchPooled);
        assert!(matches!(
            Trainer::resume_from_with_policy(
                &ckpt_path,
                bad_layout,
                &dir,
                ResumeOverridePolicy::exact()
            ),
            Err(CheckpointError::ResumeConfigMismatch(_))
        ));

        let mut bad_patcher = resume_cfg.clone();
        bad_patcher.byte_patch.patcher.stride = 8;
        assert!(matches!(
            Trainer::resume_from_with_policy(
                &ckpt_path,
                bad_patcher,
                &dir,
                ResumeOverridePolicy::exact()
            ),
            Err(CheckpointError::ResumeConfigMismatch(_))
        ));

        // Denoise changes are rejected under exact resume and applied under safe override.
        let mut denoise_override = resume_cfg.clone();
        denoise_override.byte_patch.denoise.mask_ratio = 0.5;
        assert!(matches!(
            Trainer::resume_from_with_policy(
                &ckpt_path,
                denoise_override.clone(),
                &dir,
                ResumeOverridePolicy::exact()
            ),
            Err(CheckpointError::ResumeConfigMismatch(_))
        ));
        let (overridden, report) = Trainer::resume_from_with_policy(
            &ckpt_path,
            denoise_override,
            &dir,
            ResumeOverridePolicy::allow_all_safe(),
        )
        .expect("allow-safe denoise override");
        assert_eq!(overridden.config.byte_patch.denoise.mask_ratio, 0.5);
        assert!(report
            .applied_overrides
            .iter()
            .any(|rec| rec.field == "denoise"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn byte_grid_noisy_byte_denoising_runs_on_byte_stream() {
        use crate::training::byte_patch::{ByteModeConfig, InputCodec, SequenceLayout};
        use crate::training::denoise::{DenoiseConfig, DenoiseMode};

        let dir =
            std::env::temp_dir().join(format!("test_byte_grid_noisy_{}", uuid::Uuid::new_v4()));
        let mut cfg = TransformerConfig::micro_config();
        cfg.vocab_size = crate::training::BYTE_PATCH_VOCAB_SIZE;
        let train_cfg = TrainerConfig {
            learning_rate: 1e-3,
            max_steps: 1,
            checkpoint_interval_steps: 1,
            seq_len: 8,
            batch_size: 1,
            grad_clip_norm: 1.0,
            tokenizer_id: Some(crate::training::BYTE_PATCH_IDENTITY.into()),
            byte_patch: ByteModeConfig {
                codec: InputCodec::BytePatch,
                layout: Some(SequenceLayout::ByteGrid),
                denoise: DenoiseConfig {
                    mode: DenoiseMode::NoisyByte,
                    typo_prob: 0.2,
                    swap_prob: 0.2,
                    drop_prob: 0.2,
                    seed: 5,
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        };
        let mut trainer = Trainer::new(TransformerLm::new_seeded(cfg, 13), train_cfg, &dir)
            .expect("create noisy-byte trainer");
        let mut dataset = SyntheticTokenDataset::new(2048, 261);
        match trainer.train(&mut dataset) {
            TrainExitStatus::Completed {
                final_step,
                final_loss,
            } => {
                assert_eq!(final_step, 1);
                assert!(final_loss.is_finite());
            }
            other => panic!("expected noisy-byte training to complete, got {other:?}"),
        }
        assert!(trainer.is_state_finite());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
