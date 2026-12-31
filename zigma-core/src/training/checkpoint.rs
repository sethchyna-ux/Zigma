use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Component, Path, PathBuf};
use thiserror::Error;

use crate::training::model::TransformerConfig;

#[derive(Debug, Error)]
pub enum CheckpointError {
    #[error("I/O error during checkpoint serialization: {0}")]
    IoError(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    SerializationError(#[from] serde_json::Error),

    #[error("Checkpoint corrupted or missing header: {0}")]
    CorruptedCheckpoint(String),

    #[error("No valid checkpoint found in directory: {0}")]
    NotFound(String),

    #[error("Resume configuration mismatch: {0}")]
    ResumeConfigMismatch(String),

    #[error(
        "Insufficient disk space to persist checkpoint: required {required_bytes} bytes, available {available_bytes} bytes"
    )]
    InsufficientDiskSpace {
        required_bytes: u64,
        available_bytes: u64,
    },
}

/// A complete, standalone training snapshot allowing instant pause and resume.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingCheckpoint {
    #[serde(default)]
    pub resume: ResumeState,
    pub step: usize,
    pub epoch: usize,
    pub loss: f32,
    /// Most recent held-out loss, when validation was enabled.
    #[serde(default)]
    pub validation_loss: Option<f32>,
    pub learning_rate: f64,
    /// Exact byte/token offset in the dataset stream to resume from
    pub dataset_cursor: u64,
    pub config: TransformerConfig,
    /// Model weight parameters
    pub weights: HashMap<String, Vec<f32>>,
    /// AdamW optimizer first moment (m_t)
    pub optimizer_m: HashMap<String, Vec<f32>>,
    /// AdamW optimizer second moment (v_t)
    pub optimizer_v: HashMap<String, Vec<f32>>,
    /// ISO 8601 creation timestamp
    pub timestamp_utc: String,
}

/// Version zero denotes legacy synthetic-gradient state (inference/warm start only).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ResumeState {
    pub version: u32,
    pub trainer: Option<super::trainer::TrainerConfig>,
    pub dataset_identity: Option<String>,
    #[serde(default)]
    pub dataset_path: Option<String>,
    /// SHA-256 digest of the streamed worker snapshot used for this checkpoint.
    #[serde(default)]
    pub worker_snapshot_hash: Option<String>,
    /// SHA-256 digest of the executable plan used for this run, when plan-driven.
    #[serde(default)]
    pub execution_plan_hash: Option<String>,
    pub worker: Option<WorkerSnapshot>,
    /// Explicit averaged-artifact lineage (`model-soup`); absent for single-step checkpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_lineage: Option<super::lineage::ArtifactLineage>,
    /// Per-source exposure/index accounting for deterministic resume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accounting: Option<super::midtraining::TrainingAccounting>,
    /// Dataset mixture hash validated on exact resume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture_hash: Option<String>,
    /// Schedule phase observed at save time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wsd_phase: Option<super::schedule::SchedulePhase>,
    /// Observed replay fraction at save time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_ratio: Option<f64>,
    /// Bounded recent step diagnostics (flight recorder).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flight_recorder: Vec<super::health::FlightEvent>,
}

/// Borrowed subset of optional run-state extensions persisted in `ResumeState`.
#[derive(Debug, Clone, Default)]
pub struct ResumeExtensions {
    pub artifact_lineage: Option<super::lineage::ArtifactLineage>,
    pub accounting: Option<super::midtraining::TrainingAccounting>,
    pub mixture_hash: Option<String>,
    pub wsd_phase: Option<super::schedule::SchedulePhase>,
    pub replay_ratio: Option<f64>,
    pub flight_recorder: Vec<super::health::FlightEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerSnapshot {
    pub version: u32,
    pub step: usize,
    pub start_layer: usize,
    pub end_layer: usize,
    pub config: TransformerConfig,
    pub weights: HashMap<String, Vec<f32>>,
    pub optimizer_m: HashMap<String, Vec<f32>>,
    pub optimizer_v: HashMap<String, Vec<f32>>,
    pub trainer: super::trainer::TrainerConfig,
}

/// Compact metadata extracted from a checkpoint without loading weight tensors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointMetadata {
    pub step: usize,
    pub epoch: usize,
    pub loss: f32,
    #[serde(default)]
    pub validation_loss: Option<f32>,
    pub learning_rate: f64,
    pub dataset_cursor: u64,
    pub config: TransformerConfig,
    pub timestamp_utc: String,
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub trainer: Option<super::trainer::TrainerConfig>,
    #[serde(default)]
    pub dataset_identity: Option<String>,
    #[serde(default)]
    pub dataset_path: Option<String>,
    #[serde(default)]
    pub worker_snapshot_hash: Option<String>,
    #[serde(default)]
    pub execution_plan_hash: Option<String>,
    #[serde(default)]
    pub has_worker: bool,
    #[serde(default)]
    pub tensors_file: Option<String>,
    #[serde(default)]
    pub tensors_sha256: Option<String>,
    /// Averaged-artifact lineage (`kind=model-soup`), absent for single-step checkpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_lineage: Option<super::lineage::ArtifactLineage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accounting: Option<super::midtraining::TrainingAccounting>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wsd_phase: Option<super::schedule::SchedulePhase>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flight_recorder: Vec<super::health::FlightEvent>,
}

/// Result of verifying a checkpoint manifest and its binary tensor payload.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointIntegrityReport {
    pub path: PathBuf,
    pub step: usize,
    pub version: u32,
    pub parameters: usize,
    pub timestamp_utc: String,
    pub dataset_identity: Option<String>,
    pub worker_snapshot_hash: Option<String>,
    pub execution_plan_hash: Option<String>,
    pub has_worker: bool,
    pub tensors_file: Option<String>,
    pub expected_tensors_sha256: Option<String>,
    pub actual_tensors_sha256: Option<String>,
    pub verified_ok: bool,
    pub verification_detail: String,
    pub bytes: u64,
}

/// Borrowed view used to stream a checkpoint to disk without cloning tensor maps.
pub struct BorrowedCheckpoint<'a, W = Vec<f32>> {
    pub version: u32,
    pub trainer: Option<&'a super::trainer::TrainerConfig>,
    pub dataset_identity: Option<&'a str>,
    pub dataset_path: Option<&'a str>,
    pub worker_snapshot_hash: Option<&'a str>,
    pub execution_plan_hash: Option<&'a str>,
    pub worker: Option<&'a WorkerSnapshot>,
    pub step: usize,
    pub epoch: usize,
    pub loss: f32,
    pub validation_loss: Option<f32>,
    pub learning_rate: f64,
    pub dataset_cursor: u64,
    pub config: &'a TransformerConfig,
    pub weights: &'a HashMap<String, W>,
    pub optimizer_m: &'a HashMap<String, Vec<f32>>,
    pub optimizer_v: &'a HashMap<String, Vec<f32>>,
    pub timestamp_utc: &'a str,
    pub extensions: ResumeExtensions,
}

const ZCKP_MAGIC: &[u8; 8] = b"ZCKP0001";
const CHECKPOINT_JSON_FILENAME: &str = "checkpoint.json";
const MANIFEST_FILENAME: &str = "manifest.sha256";
const CHECKPOINT_IO_BUF_BYTES: usize = 4 * 1024 * 1024;
const STREAM_SCRATCH_BYTES: usize = 64 * 1024;
const MAX_MANIFEST_BYTES: u64 = 64 * 1024;
const MAX_TENSOR_NAME_BYTES: usize = 64 * 1024;
/// Minimum binary size per tensor entry: 4-byte name length + 8-byte element count.
const MIN_BINARY_TENSOR_ENTRY_BYTES: u64 = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
pub(crate) enum SaveFailurePoint {
    AfterWriteTempBin,
    AfterRenameGenBin,
    AfterSyncGenBinDir,
    AfterWriteTempJson,
    AfterWriteTempManifest,
    AfterRenameManifest,
}

// ---------------------------------------------------------------------------
// Path, filename, digest, and step-directory security & normalization helpers
// ---------------------------------------------------------------------------

/// Validates that `rel` is a single normal filename within a checkpoint directory,
/// rejecting path separators, parent/current traversal, NUL/control bytes, drive prefixes,
/// and surrounding whitespace.
fn is_safe_relative_filename(rel: &str) -> bool {
    if rel.is_empty()
        || rel.trim() != rel
        || rel.contains('/')
        || rel.contains('\\')
        || rel.contains('\0')
        || rel.contains(':')
        || rel.contains("..")
        || rel.bytes().any(|b| b.is_ascii_control())
    {
        return false;
    }
    let mut components = Path::new(rel).components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

fn is_safe_relative_tensor_name(rel: &str) -> bool {
    is_safe_relative_filename(rel) && rel != CHECKPOINT_JSON_FILENAME && rel != MANIFEST_FILENAME
}

fn is_managed_tensor_filename(name: &str) -> bool {
    name == "tensors.zbin" || (name.starts_with("tensors-") && name.ends_with(".zbin"))
}

fn is_managed_temp_filename(name: &str) -> bool {
    (name.starts_with(".tensors-")
        || name.starts_with(".checkpoint-")
        || name.starts_with(".manifest-"))
        && name.ends_with(".tmp")
}

fn format_generation_tensors_name(tensors_sha256: &str, generation_id: &str) -> String {
    let hex_part = tensors_sha256
        .strip_prefix("sha256:")
        .unwrap_or(tensors_sha256);
    let hash_prefix: String = hex_part.chars().take(16).collect();
    let gen_prefix: String = generation_id.chars().take(8).collect();
    format!("tensors-{hash_prefix}-{gen_prefix}.zbin")
}

fn parse_step_dir_name(path: &Path) -> Option<usize> {
    path.file_name()
        .and_then(|n| n.to_str())
        .and_then(|name| name.strip_prefix("step_"))
        .and_then(|step_str| step_str.parse::<usize>().ok())
}

/// Orders non-`step_` directories first (lexicographically) and `step_<N>` directories
/// numerically so `last()` always selects the highest numeric step even past 8 digits.
fn step_dir_sort_key(path: &Path) -> (bool, usize, PathBuf) {
    match parse_step_dir_name(path) {
        Some(step) => (true, step, path.to_path_buf()),
        None => (false, 0, path.to_path_buf()),
    }
}

/// Validates and normalizes a SHA-256 digest (accepting optional `sha256:` prefix)
/// into 64 lowercase hexadecimal characters.
fn normalize_sha256_hex(raw: &str) -> Result<String, CheckpointError> {
    let trimmed = raw.trim();
    let hex = trimmed.strip_prefix("sha256:").unwrap_or(trimmed);
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(CheckpointError::CorruptedCheckpoint(format!(
            "invalid SHA-256 digest '{raw}'"
        )));
    }
    Ok(hex.to_ascii_lowercase())
}

fn format_prefixed_sha256(hex: &str) -> String {
    format!("sha256:{hex}")
}

/// Normalizes `target_file.parent()` so bare relative paths in CWD (where `Path::parent()`
/// returns `Some("")`) resolve to `"."` instead of failing `fs::canonicalize("")`.
fn checkpoint_parent_dir(target_file: &Path) -> Result<&Path, CheckpointError> {
    let parent = target_file.parent().ok_or_else(|| {
        CheckpointError::CorruptedCheckpoint("checkpoint file has no parent directory".into())
    })?;
    if parent.as_os_str().is_empty() {
        Ok(Path::new("."))
    } else {
        Ok(parent)
    }
}

/// Resolves `filename` directly inside `ckpt_dir`, blocking traversal, NUL bytes,
/// non-regular files, and symlinks that escape `ckpt_dir`.
fn resolve_contained_child_file(
    ckpt_dir: &Path,
    filename: &str,
    label: &str,
) -> Result<PathBuf, CheckpointError> {
    if !is_safe_relative_filename(filename) {
        return Err(CheckpointError::CorruptedCheckpoint(format!(
            "invalid {label} path '{filename}'"
        )));
    }
    let normalized_dir = if ckpt_dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        ckpt_dir
    };
    let child_path = normalized_dir.join(filename);
    let canon_dir = fs::canonicalize(normalized_dir)?;
    let canon_child = fs::canonicalize(&child_path).map_err(|e| {
        CheckpointError::CorruptedCheckpoint(format!(
            "missing or unreadable {label} {}: {e}",
            child_path.display()
        ))
    })?;
    if canon_child.parent() != Some(canon_dir.as_path()) {
        return Err(CheckpointError::CorruptedCheckpoint(format!(
            "{label} '{filename}' escapes checkpoint directory"
        )));
    }
    let meta = fs::metadata(&canon_child)?;
    if !meta.is_file() {
        return Err(CheckpointError::CorruptedCheckpoint(format!(
            "{label} '{filename}' is not a regular file"
        )));
    }
    Ok(canon_child)
}

// ---------------------------------------------------------------------------
// Metadata, config, and tensor shape validation helpers
// ---------------------------------------------------------------------------

/// Validates `TransformerConfig` and computes parameter count with checked arithmetic,
/// preventing divide-by-zero (`num_heads == 0`) or integer overflow on crafted metadata.
fn checked_parameter_count(config: &TransformerConfig) -> Result<usize, CheckpointError> {
    config
        .validate()
        .map_err(CheckpointError::CorruptedCheckpoint)?;
    let head_dim = config
        .d_model
        .checked_div(config.num_heads)
        .ok_or_else(|| {
            CheckpointError::CorruptedCheckpoint("invalid num_heads in checkpoint config".into())
        })?;
    let embedding_params = config
        .vocab_size
        .checked_mul(config.d_model)
        .ok_or_else(|| {
            CheckpointError::CorruptedCheckpoint(
                "checkpoint config embedding parameter count overflow".into(),
            )
        })?;
    let per_layer_norm = config.d_model.checked_mul(2).ok_or_else(|| {
        CheckpointError::CorruptedCheckpoint(
            "checkpoint config norm parameter count overflow".into(),
        )
    })?;
    let q_dim = config.num_heads.checked_mul(head_dim).ok_or_else(|| {
        CheckpointError::CorruptedCheckpoint("checkpoint config q_dim overflow".into())
    })?;
    let kv_dim = config.num_kv_heads.checked_mul(head_dim).ok_or_else(|| {
        CheckpointError::CorruptedCheckpoint("checkpoint config kv_dim overflow".into())
    })?;
    let q_params = config.d_model.checked_mul(q_dim).ok_or_else(|| {
        CheckpointError::CorruptedCheckpoint(
            "checkpoint config attention parameter overflow".into(),
        )
    })?;
    let k_params = config.d_model.checked_mul(kv_dim).ok_or_else(|| {
        CheckpointError::CorruptedCheckpoint(
            "checkpoint config attention parameter overflow".into(),
        )
    })?;
    let v_params = k_params;
    let out_params = q_dim.checked_mul(config.d_model).ok_or_else(|| {
        CheckpointError::CorruptedCheckpoint(
            "checkpoint config attention parameter overflow".into(),
        )
    })?;
    let attn_params = q_params
        .checked_add(k_params)
        .and_then(|v| v.checked_add(v_params))
        .and_then(|v| v.checked_add(out_params))
        .ok_or_else(|| {
            CheckpointError::CorruptedCheckpoint(
                "checkpoint config attention parameter count overflow".into(),
            )
        })?;
    let ffn_single = config.d_model.checked_mul(config.d_ff).ok_or_else(|| {
        CheckpointError::CorruptedCheckpoint(
            "checkpoint config FFN parameter count overflow".into(),
        )
    })?;
    let ffn_params = ffn_single.checked_mul(3).ok_or_else(|| {
        CheckpointError::CorruptedCheckpoint(
            "checkpoint config FFN parameter count overflow".into(),
        )
    })?;
    let per_layer = per_layer_norm
        .checked_add(attn_params)
        .and_then(|v| v.checked_add(ffn_params))
        .ok_or_else(|| {
            CheckpointError::CorruptedCheckpoint(
                "checkpoint config per-layer parameter count overflow".into(),
            )
        })?;
    let layers_total = per_layer.checked_mul(config.num_layers).ok_or_else(|| {
        CheckpointError::CorruptedCheckpoint(
            "checkpoint config total layer parameter overflow".into(),
        )
    })?;
    embedding_params
        .checked_add(layers_total)
        .and_then(|v| v.checked_add(config.d_model))
        .and_then(|v| v.checked_add(embedding_params))
        .ok_or_else(|| {
            CheckpointError::CorruptedCheckpoint(
                "checkpoint config total parameter count overflow".into(),
            )
        })
}

fn validate_checkpoint_metadata(
    config: &TransformerConfig,
    loss: f32,
    validation_loss: Option<f32>,
    learning_rate: f64,
) -> Result<usize, CheckpointError> {
    let parameters = checked_parameter_count(config)?;
    if !loss.is_finite() {
        return Err(CheckpointError::CorruptedCheckpoint(
            "checkpoint loss must be finite".into(),
        ));
    }
    if let Some(val_loss) = validation_loss {
        if !val_loss.is_finite() {
            return Err(CheckpointError::CorruptedCheckpoint(
                "checkpoint validation_loss must be finite".into(),
            ));
        }
    }
    if !learning_rate.is_finite() || learning_rate < 0.0 {
        return Err(CheckpointError::CorruptedCheckpoint(format!(
            "checkpoint learning_rate must be finite and non-negative, got {learning_rate}"
        )));
    }
    Ok(parameters)
}

fn validate_tensor_map_shapes(
    weights: &HashMap<String, Vec<f32>>,
    optimizer_m: &HashMap<String, Vec<f32>>,
    optimizer_v: &HashMap<String, Vec<f32>>,
    scope: &str,
) -> Result<(), CheckpointError> {
    for (map_name, map) in [
        ("weights", weights),
        ("optimizer_m", optimizer_m),
        ("optimizer_v", optimizer_v),
    ] {
        if map.contains_key("") {
            return Err(CheckpointError::CorruptedCheckpoint(format!(
                "{scope} {map_name} contains an empty tensor name"
            )));
        }
    }
    for (name, m_vals) in optimizer_m {
        if let Some(w_vals) = weights.get(name) {
            if m_vals.len() != w_vals.len() {
                return Err(CheckpointError::CorruptedCheckpoint(format!(
                    "{scope} shape mismatch for '{name}': weights has {} elements, optimizer_m has {}",
                    w_vals.len(),
                    m_vals.len()
                )));
            }
        }
        if let Some(v_vals) = optimizer_v.get(name) {
            if m_vals.len() != v_vals.len() {
                return Err(CheckpointError::CorruptedCheckpoint(format!(
                    "{scope} shape mismatch for '{name}': optimizer_m has {} elements, optimizer_v has {}",
                    m_vals.len(),
                    v_vals.len()
                )));
            }
        }
    }
    for (name, v_vals) in optimizer_v {
        if let Some(w_vals) = weights.get(name) {
            if v_vals.len() != w_vals.len() {
                return Err(CheckpointError::CorruptedCheckpoint(format!(
                    "{scope} shape mismatch for '{name}': weights has {} elements, optimizer_v has {}",
                    w_vals.len(),
                    v_vals.len()
                )));
            }
        }
    }
    Ok(())
}

fn validate_worker_snapshot(worker: &WorkerSnapshot) -> Result<(), CheckpointError> {
    checked_parameter_count(&worker.config)?;
    if worker.start_layer > worker.end_layer || worker.end_layer > worker.config.num_layers {
        return Err(CheckpointError::CorruptedCheckpoint(format!(
            "invalid worker layer range {}..{} for num_layers={}",
            worker.start_layer, worker.end_layer, worker.config.num_layers
        )));
    }
    validate_tensor_map_shapes(
        &worker.weights,
        &worker.optimizer_m,
        &worker.optimizer_v,
        "worker snapshot",
    )
}

// ---------------------------------------------------------------------------
// On-disk JSON structs & conversions
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct CompactResumeState<'a> {
    version: u32,
    trainer: Option<&'a super::trainer::TrainerConfig>,
    dataset_identity: Option<&'a str>,
    dataset_path: Option<&'a str>,
    worker_snapshot_hash: Option<&'a str>,
    execution_plan_hash: Option<&'a str>,
    worker: Option<()>,
    #[serde(skip_serializing_if = "Option::is_none")]
    artifact_lineage: Option<&'a super::lineage::ArtifactLineage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    accounting: Option<&'a super::midtraining::TrainingAccounting>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mixture_hash: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    wsd_phase: Option<super::schedule::SchedulePhase>,
    #[serde(skip_serializing_if = "Option::is_none")]
    replay_ratio: Option<f64>,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    flight_recorder: &'a [super::health::FlightEvent],
}

#[derive(Serialize)]
struct CompactCheckpointJson<'a> {
    resume: CompactResumeState<'a>,
    step: usize,
    epoch: usize,
    loss: f32,
    validation_loss: Option<f32>,
    learning_rate: f64,
    dataset_cursor: u64,
    config: &'a TransformerConfig,
    has_worker: bool,
    tensors_file: &'a str,
    tensors_sha256: &'a str,
    timestamp_utc: &'a str,
}

#[derive(Deserialize)]
struct CheckpointDiskFormat {
    #[serde(default)]
    resume: ResumeState,
    step: usize,
    epoch: usize,
    loss: f32,
    #[serde(default)]
    validation_loss: Option<f32>,
    learning_rate: f64,
    dataset_cursor: u64,
    config: TransformerConfig,
    #[serde(default)]
    weights: HashMap<String, Vec<f32>>,
    #[serde(default)]
    optimizer_m: HashMap<String, Vec<f32>>,
    #[serde(default)]
    optimizer_v: HashMap<String, Vec<f32>>,
    #[serde(default)]
    has_worker: bool,
    #[serde(default)]
    tensors_file: Option<String>,
    #[serde(default)]
    tensors_sha256: Option<String>,
    timestamp_utc: String,
}

impl CheckpointMetadata {
    fn from_disk_format(disk: &CheckpointDiskFormat) -> Self {
        Self {
            step: disk.step,
            epoch: disk.epoch,
            loss: disk.loss,
            validation_loss: disk.validation_loss,
            learning_rate: disk.learning_rate,
            dataset_cursor: disk.dataset_cursor,
            config: disk.config.clone(),
            timestamp_utc: disk.timestamp_utc.clone(),
            version: disk.resume.version,
            trainer: disk.resume.trainer.clone(),
            dataset_identity: disk.resume.dataset_identity.clone(),
            dataset_path: disk.resume.dataset_path.clone(),
            worker_snapshot_hash: disk.resume.worker_snapshot_hash.clone(),
            execution_plan_hash: disk.resume.execution_plan_hash.clone(),
            has_worker: disk.has_worker
                || disk.resume.worker.is_some()
                || disk.resume.worker_snapshot_hash.is_some(),
            tensors_file: disk.tensors_file.clone(),
            tensors_sha256: disk.tensors_sha256.clone(),
            artifact_lineage: disk.resume.artifact_lineage.clone(),
            accounting: disk.resume.accounting.clone(),
            mixture_hash: disk.resume.mixture_hash.clone(),
            wsd_phase: disk.resume.wsd_phase,
            replay_ratio: disk.resume.replay_ratio,
            flight_recorder: disk.resume.flight_recorder.clone(),
        }
    }

    /// Input codec, layout, patcher and denoising settings recorded when this checkpoint
    /// was saved. Checkpoints from before the byte-patch path report the legacy default.
    pub fn byte_mode(&self) -> super::byte_patch::ByteModeConfig {
        self.trainer
            .as_ref()
            .map(|t| t.byte_patch.clone())
            .unwrap_or_default()
    }

    /// Explicit layout tag for byte-patch checkpoints (`None` for legacy BPE runs).
    pub fn byte_layout(&self) -> Option<super::byte_patch::SequenceLayout> {
        self.byte_mode().layout
    }

    /// Optional build/git provenance recorded with the trainer configuration.
    pub fn build_lineage(&self) -> Option<&super::lineage::BuildLineage> {
        self.trainer
            .as_ref()
            .and_then(|t| t.build_lineage.as_ref())
            .filter(|lineage| !lineage.is_empty())
    }
}

impl CheckpointIntegrityReport {
    fn from_metadata(
        path: PathBuf,
        meta: CheckpointMetadata,
        parameters: usize,
        actual_tensors_sha256: Option<String>,
        verified_ok: bool,
        verification_detail: String,
        bytes: u64,
    ) -> Self {
        Self {
            path,
            step: meta.step,
            version: meta.version,
            parameters,
            timestamp_utc: meta.timestamp_utc,
            dataset_identity: meta.dataset_identity,
            worker_snapshot_hash: meta.worker_snapshot_hash,
            execution_plan_hash: meta.execution_plan_hash,
            has_worker: meta.has_worker,
            tensors_file: meta.tensors_file,
            expected_tensors_sha256: meta.tensors_sha256,
            actual_tensors_sha256,
            verified_ok,
            verification_detail,
            bytes,
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming SHA-256 reader / writer helpers
// ---------------------------------------------------------------------------

struct HashingWriter<W: Write> {
    inner: W,
    hasher: Sha256,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
        }
    }

    fn flush_inner(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }

    fn into_inner_and_hex(self) -> (W, String) {
        let hex = format!("{:x}", self.hasher.finalize());
        (self.inner, hex)
    }

    fn into_inner_and_digest(self) -> (W, String) {
        let (inner, hex) = self.into_inner_and_hex();
        (inner, format_prefixed_sha256(&hex))
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.hasher.update(&buf[..written]);
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

struct HashingReader<R: Read> {
    inner: R,
    hasher: Sha256,
    bytes_read: u64,
}

impl<R: Read> HashingReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            bytes_read: 0,
        }
    }

    fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    fn drain_and_finalize_hex(mut self) -> Result<(String, u64), CheckpointError> {
        let mut buf = vec![0u8; STREAM_SCRATCH_BYTES];
        let mut drained: u64 = 0;
        loop {
            let n = self.read(&mut buf)?;
            if n == 0 {
                break;
            }
            drained = drained.saturating_add(n as u64);
        }
        Ok((format!("{:x}", self.hasher.finalize()), drained))
    }

    fn drain_whitespace_and_finalize_hex(mut self) -> Result<String, CheckpointError> {
        let mut buf = [0u8; 4096];
        loop {
            let n = self.read(&mut buf)?;
            if n == 0 {
                break;
            }
            if buf[..n].iter().any(|b| !b.is_ascii_whitespace()) {
                return Err(CheckpointError::CorruptedCheckpoint(
                    "unexpected trailing data after checkpoint.json".into(),
                ));
            }
        }
        Ok(format!("{:x}", self.hasher.finalize()))
    }
}

impl<R: Read> Read for HashingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.hasher.update(&buf[..n]);
            self.bytes_read = self.bytes_read.saturating_add(n as u64);
        }
        Ok(n)
    }
}

// ---------------------------------------------------------------------------
// Manifest (`manifest.sha256`) parsing and verification
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ManifestStatus {
    Absent,
    Verified,
}

#[derive(Debug)]
struct ParsedManifest {
    entries: HashMap<String, String>,
}

fn parse_manifest_contents(contents: &str) -> Result<ParsedManifest, CheckpointError> {
    let mut entries = HashMap::new();
    for (idx, raw_line) in contents.lines().enumerate() {
        let line_no = idx + 1;
        if raw_line.trim().is_empty() {
            return Err(CheckpointError::CorruptedCheckpoint(format!(
                "blank or malformed line {line_no} in {MANIFEST_FILENAME}"
            )));
        }
        let Some((raw_digest, rest)) = raw_line.split_once(char::is_whitespace) else {
            return Err(CheckpointError::CorruptedCheckpoint(format!(
                "malformed entry on line {line_no} in {MANIFEST_FILENAME}"
            )));
        };
        let filename = rest.trim_start();
        if filename.is_empty() || filename.chars().any(char::is_whitespace) {
            return Err(CheckpointError::CorruptedCheckpoint(format!(
                "invalid filename on line {line_no} in {MANIFEST_FILENAME}"
            )));
        }
        if !is_safe_relative_filename(filename) {
            return Err(CheckpointError::CorruptedCheckpoint(format!(
                "unsafe filename '{filename}' on line {line_no} in {MANIFEST_FILENAME}"
            )));
        }
        let normalized_hex = normalize_sha256_hex(raw_digest).map_err(|_| {
            CheckpointError::CorruptedCheckpoint(format!(
                "invalid SHA-256 digest on line {line_no} in {MANIFEST_FILENAME}"
            ))
        })?;
        if entries
            .insert(filename.to_string(), normalized_hex)
            .is_some()
        {
            return Err(CheckpointError::CorruptedCheckpoint(format!(
                "duplicate entry '{filename}' in {MANIFEST_FILENAME}"
            )));
        }
    }
    if entries.is_empty() {
        return Err(CheckpointError::CorruptedCheckpoint(format!(
            "{MANIFEST_FILENAME} is empty"
        )));
    }
    Ok(ParsedManifest { entries })
}

fn load_optional_manifest(ckpt_dir: &Path) -> Result<Option<ParsedManifest>, CheckpointError> {
    let normalized_dir = if ckpt_dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        ckpt_dir
    };
    let manifest_path = normalized_dir.join(MANIFEST_FILENAME);
    match fs::symlink_metadata(&manifest_path) {
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(CheckpointError::IoError(err)),
    }

    let canon_manifest =
        resolve_contained_child_file(normalized_dir, MANIFEST_FILENAME, MANIFEST_FILENAME)?;
    let meta = fs::metadata(&canon_manifest)?;
    if meta.len() > MAX_MANIFEST_BYTES {
        return Err(CheckpointError::CorruptedCheckpoint(format!(
            "{MANIFEST_FILENAME} exceeds maximum allowed size ({MAX_MANIFEST_BYTES} bytes)"
        )));
    }
    let raw_bytes = fs::read(&canon_manifest)?;
    let contents = String::from_utf8(raw_bytes).map_err(|_| {
        CheckpointError::CorruptedCheckpoint(format!("{MANIFEST_FILENAME} is not valid UTF-8"))
    })?;
    Ok(Some(parse_manifest_contents(&contents)?))
}

fn verify_manifest_entries(
    manifest: &ParsedManifest,
    actual_json_hex: &str,
    tensors_file: Option<&str>,
    tensors_sha256_hex: Option<&str>,
) -> Result<(), CheckpointError> {
    let Some(expected_json_hex) = manifest.entries.get(CHECKPOINT_JSON_FILENAME) else {
        return Err(CheckpointError::CorruptedCheckpoint(format!(
            "{MANIFEST_FILENAME} is missing required entry '{CHECKPOINT_JSON_FILENAME}'"
        )));
    };
    if expected_json_hex != actual_json_hex {
        return Err(CheckpointError::CorruptedCheckpoint(format!(
            "{MANIFEST_FILENAME} checksum mismatch for {CHECKPOINT_JSON_FILENAME}: expected {expected_json_hex}, actual {actual_json_hex}"
        )));
    }

    let expected_count = if let Some(rel) = tensors_file {
        let Some(manifest_tensor_hex) = manifest.entries.get(rel) else {
            return Err(CheckpointError::CorruptedCheckpoint(format!(
                "{MANIFEST_FILENAME} is missing required tensor entry '{rel}'"
            )));
        };
        if let Some(actual_hex) = tensors_sha256_hex {
            if manifest_tensor_hex != actual_hex {
                return Err(CheckpointError::CorruptedCheckpoint(format!(
                    "{MANIFEST_FILENAME} checksum mismatch for {rel}: expected {manifest_tensor_hex}, actual {actual_hex}"
                )));
            }
        }
        2usize
    } else {
        1usize
    };

    if manifest.entries.len() != expected_count {
        let mut extras: Vec<&str> = manifest
            .entries
            .keys()
            .map(String::as_str)
            .filter(|name| *name != CHECKPOINT_JSON_FILENAME && Some(*name) != tensors_file)
            .collect();
        extras.sort_unstable();
        return Err(CheckpointError::CorruptedCheckpoint(format!(
            "{MANIFEST_FILENAME} contains unexpected entries: {}",
            extras.join(", ")
        )));
    }
    Ok(())
}

fn verify_optional_manifest(
    ckpt_dir: &Path,
    actual_json_hex: &str,
    tensors_file: Option<&str>,
    tensors_sha256_hex: Option<&str>,
) -> Result<ManifestStatus, CheckpointError> {
    let Some(manifest) = load_optional_manifest(ckpt_dir)? else {
        return Ok(ManifestStatus::Absent);
    };
    verify_manifest_entries(&manifest, actual_json_hex, tensors_file, tensors_sha256_hex)?;
    Ok(ManifestStatus::Verified)
}

// ---------------------------------------------------------------------------
// JSON checkpoint reader helper
// ---------------------------------------------------------------------------

struct LoadedDiskJson {
    disk: CheckpointDiskFormat,
    sha256_hex: String,
    file_len: u64,
}

fn read_checkpoint_json(target_file: &Path) -> Result<LoadedDiskJson, CheckpointError> {
    let file = File::open(target_file)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(CheckpointError::CorruptedCheckpoint(format!(
            "checkpoint file {} is not a regular file",
            target_file.display()
        )));
    }
    let file_len = meta.len();
    let mut hashing_reader = HashingReader::new(BufReader::new(file));
    let disk: CheckpointDiskFormat = serde_json::from_reader(&mut hashing_reader)?;
    let sha256_hex = hashing_reader.drain_whitespace_and_finalize_hex()?;
    Ok(LoadedDiskJson {
        disk,
        sha256_hex,
        file_len,
    })
}

// ---------------------------------------------------------------------------
// Binary tensor payload (`ZCKP0001`) writer, loader, and O(1)-memory verifier
// ---------------------------------------------------------------------------

fn write_tensor_map<W: Write, V: AsRef<[f32]>>(
    w: &mut W,
    map: &HashMap<String, V>,
) -> std::io::Result<()> {
    let count = u32::try_from(map.len()).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "tensor map exceeds u32")
    })?;
    w.write_all(&count.to_le_bytes())?;
    let mut entries: Vec<(&String, &[f32])> = map.iter().map(|(k, v)| (k, v.as_ref())).collect();
    entries.sort_by(|a, b| a.0.cmp(b.0));
    for (name, values) in entries {
        let name_bytes = name.as_bytes();
        let name_len = u32::try_from(name_bytes.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "tensor name too long")
        })?;
        w.write_all(&name_len.to_le_bytes())?;
        w.write_all(name_bytes)?;
        let elem_len = u64::try_from(values.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "tensor length overflow")
        })?;
        w.write_all(&elem_len.to_le_bytes())?;
        #[cfg(target_endian = "little")]
        {
            w.write_all(bytemuck::cast_slice(values))?;
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &value in values {
                w.write_all(&value.to_le_bytes())?;
            }
        }
    }
    Ok(())
}

fn copy_file_exact<W: Write>(
    path: &Path,
    expected_len: u64,
    dst: &mut W,
) -> Result<(), CheckpointError> {
    let mut src = File::open(path)?;
    let mut buf = vec![0u8; CHECKPOINT_IO_BUF_BYTES];
    let mut copied: u64 = 0;
    loop {
        let n = src.read(&mut buf)?;
        if n == 0 {
            break;
        }
        dst.write_all(&buf[..n])?;
        copied = copied.saturating_add(n as u64);
    }
    if copied != expected_len {
        return Err(CheckpointError::CorruptedCheckpoint(format!(
            "worker snapshot file size changed during write (expected {expected_len}, copied {copied})"
        )));
    }
    Ok(())
}

fn read_exact_or_truncated<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<(), CheckpointError> {
    r.read_exact(buf).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            CheckpointError::CorruptedCheckpoint("truncated binary tensor payload".into())
        } else {
            CheckpointError::IoError(e)
        }
    })
}

fn read_u32_from_reader<R: Read>(r: &mut R) -> Result<u32, CheckpointError> {
    let mut bytes = [0u8; 4];
    read_exact_or_truncated(r, &mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64_from_reader<R: Read>(r: &mut R) -> Result<u64, CheckpointError> {
    let mut bytes = [0u8; 8];
    read_exact_or_truncated(r, &mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_checked_magic<R: Read>(r: &mut R) -> Result<(), CheckpointError> {
    let mut magic = [0u8; ZCKP_MAGIC.len()];
    read_exact_or_truncated(r, &mut magic).map_err(|e| match e {
        CheckpointError::CorruptedCheckpoint(_) => {
            CheckpointError::CorruptedCheckpoint("Invalid binary checkpoint magic header".into())
        }
        other => other,
    })?;
    if &magic != ZCKP_MAGIC {
        return Err(CheckpointError::CorruptedCheckpoint(
            "Invalid binary checkpoint magic header".into(),
        ));
    }
    Ok(())
}

fn read_tensor_map_count<R: Read>(
    r: &mut HashingReader<R>,
    file_len: u64,
) -> Result<usize, CheckpointError> {
    let count_u32 = read_u32_from_reader(r)?;
    let remaining_after_count = file_len.saturating_sub(r.bytes_read());
    if u64::from(count_u32) > remaining_after_count / MIN_BINARY_TENSOR_ENTRY_BYTES {
        return Err(CheckpointError::CorruptedCheckpoint(
            "invalid tensor count in binary checkpoint".into(),
        ));
    }
    usize::try_from(count_u32).map_err(|_| {
        CheckpointError::CorruptedCheckpoint("tensor count exceeds platform address space".into())
    })
}

/// Reads and validates one binary tensor header: `(name, elem_count_u64, byte_len_u64)`.
fn read_tensor_entry_header<R: Read>(
    r: &mut HashingReader<R>,
    file_len: u64,
) -> Result<(String, u64, u64), CheckpointError> {
    let name_len_u32 = read_u32_from_reader(r)?;
    let name_len = usize::try_from(name_len_u32)
        .map_err(|_| CheckpointError::CorruptedCheckpoint("tensor name length overflow".into()))?;
    if name_len == 0 {
        return Err(CheckpointError::CorruptedCheckpoint(
            "empty tensor name in binary checkpoint".into(),
        ));
    }
    if name_len > MAX_TENSOR_NAME_BYTES {
        return Err(CheckpointError::CorruptedCheckpoint(format!(
            "tensor name exceeds maximum allowed length ({MAX_TENSOR_NAME_BYTES} bytes)"
        )));
    }
    let remaining_for_name = file_len.saturating_sub(r.bytes_read());
    if u64::from(name_len_u32) > remaining_for_name {
        return Err(CheckpointError::CorruptedCheckpoint(
            "truncated binary tensor payload".into(),
        ));
    }
    let mut name_bytes = vec![0u8; name_len];
    read_exact_or_truncated(r, &mut name_bytes)?;
    let name = String::from_utf8(name_bytes)
        .map_err(|_| CheckpointError::CorruptedCheckpoint("invalid UTF-8 tensor name".into()))?;
    let elem_count_u64 = read_u64_from_reader(r)?;
    let byte_len_u64 = elem_count_u64.checked_mul(4).ok_or_else(|| {
        CheckpointError::CorruptedCheckpoint("tensor byte length overflow".into())
    })?;
    let remaining_for_data = file_len.saturating_sub(r.bytes_read());
    if byte_len_u64 > remaining_for_data {
        return Err(CheckpointError::CorruptedCheckpoint(
            "truncated binary tensor payload".into(),
        ));
    }
    Ok((name, elem_count_u64, byte_len_u64))
}

fn read_tensor_map_from_reader<R: Read>(
    r: &mut HashingReader<R>,
    file_len: u64,
) -> Result<HashMap<String, Vec<f32>>, CheckpointError> {
    let count = read_tensor_map_count(r, file_len)?;
    let mut map = HashMap::with_capacity(count);
    for _ in 0..count {
        let (name, elem_count_u64, byte_len_u64) = read_tensor_entry_header(r, file_len)?;
        let elem_count = usize::try_from(elem_count_u64).map_err(|_| {
            CheckpointError::CorruptedCheckpoint("tensor byte length overflow".into())
        })?;
        let mut values = vec![0.0f32; elem_count];
        #[cfg(target_endian = "little")]
        {
            let _ = byte_len_u64;
            let raw: &mut [u8] = bytemuck::cast_slice_mut(&mut values);
            read_exact_or_truncated(r, raw)?;
        }
        #[cfg(not(target_endian = "little"))]
        {
            let byte_len = usize::try_from(byte_len_u64).map_err(|_| {
                CheckpointError::CorruptedCheckpoint("tensor byte length overflow".into())
            })?;
            let mut raw = vec![0u8; byte_len];
            read_exact_or_truncated(r, &mut raw)?;
            for (dst, chunk) in values.iter_mut().zip(raw.chunks_exact(4)) {
                let [b0, b1, b2, b3] = chunk else {
                    return Err(CheckpointError::CorruptedCheckpoint(
                        "misaligned f32 chunk in binary checkpoint".into(),
                    ));
                };
                *dst = f32::from_le_bytes([*b0, *b1, *b2, *b3]);
            }
        }
        if map.insert(name, values).is_some() {
            return Err(CheckpointError::CorruptedCheckpoint(
                "duplicate tensor key in binary checkpoint".into(),
            ));
        }
    }
    Ok(map)
}

fn skip_exact_bytes<R: Read>(
    r: &mut R,
    mut remaining: u64,
    scratch: &mut [u8],
) -> Result<(), CheckpointError> {
    while remaining > 0 {
        let chunk_len =
            usize::try_from(remaining.min(scratch.len() as u64)).unwrap_or(scratch.len());
        read_exact_or_truncated(r, &mut scratch[..chunk_len])?;
        remaining -= chunk_len as u64;
    }
    Ok(())
}

/// Validates a binary tensor map in O(1) memory for `verify_integrity` without allocating floats.
fn skip_tensor_map_from_reader<R: Read>(
    r: &mut HashingReader<R>,
    file_len: u64,
    scratch: &mut [u8],
) -> Result<(), CheckpointError> {
    let count = read_tensor_map_count(r, file_len)?;
    let mut seen = HashSet::with_capacity(count);
    for _ in 0..count {
        let (name, _elem_count_u64, byte_len_u64) = read_tensor_entry_header(r, file_len)?;
        if !seen.insert(name) {
            return Err(CheckpointError::CorruptedCheckpoint(
                "duplicate tensor key in binary checkpoint".into(),
            ));
        }
        skip_exact_bytes(r, byte_len_u64, scratch)?;
    }
    Ok(())
}

struct BinaryPayloadData {
    weights: HashMap<String, Vec<f32>>,
    optimizer_m: HashMap<String, Vec<f32>>,
    optimizer_v: HashMap<String, Vec<f32>>,
    worker: Option<WorkerSnapshot>,
}

fn load_binary_payload(
    tensors_path: &Path,
    expected_sha256_hex: &str,
    expected_has_worker: bool,
) -> Result<(BinaryPayloadData, String), CheckpointError> {
    let bin_file = File::open(tensors_path).map_err(|e| {
        CheckpointError::CorruptedCheckpoint(format!(
            "missing binary tensor file {}: {e}",
            tensors_path.display()
        ))
    })?;
    let bin_meta = bin_file.metadata()?;
    if !bin_meta.is_file() {
        return Err(CheckpointError::CorruptedCheckpoint(format!(
            "binary tensor path {} is not a regular file",
            tensors_path.display()
        )));
    }
    let file_len = bin_meta.len();
    let mut reader =
        HashingReader::new(BufReader::with_capacity(CHECKPOINT_IO_BUF_BYTES, bin_file));

    let parse_result: Result<BinaryPayloadData, CheckpointError> = (|| {
        read_checked_magic(&mut reader)?;
        let weights = read_tensor_map_from_reader(&mut reader, file_len)?;
        let optimizer_m = read_tensor_map_from_reader(&mut reader, file_len)?;
        let optimizer_v = read_tensor_map_from_reader(&mut reader, file_len)?;
        let mut has_worker_buf = [0u8; 1];
        read_exact_or_truncated(&mut reader, &mut has_worker_buf).map_err(|e| match e {
            CheckpointError::CorruptedCheckpoint(_) => {
                CheckpointError::CorruptedCheckpoint("missing worker flag".into())
            }
            other => other,
        })?;
        let worker = match has_worker_buf[0] {
            0 => None,
            1 => {
                let worker_len = read_u64_from_reader(&mut reader)?;
                let remaining = file_len.saturating_sub(reader.bytes_read());
                if worker_len > remaining {
                    return Err(CheckpointError::CorruptedCheckpoint(
                        "truncated binary tensor payload".into(),
                    ));
                }
                let mut limited = (&mut reader).take(worker_len);
                let worker = super::distributed::decode_snapshot_from_reader(&mut limited)
                    .map_err(CheckpointError::CorruptedCheckpoint)?;
                if limited.limit() != 0 {
                    return Err(CheckpointError::CorruptedCheckpoint(
                        "truncated binary tensor payload".into(),
                    ));
                }
                Some(worker)
            }
            other => {
                return Err(CheckpointError::CorruptedCheckpoint(format!(
                    "invalid worker flag {other}"
                )));
            }
        };
        if expected_has_worker && worker.is_none() {
            return Err(CheckpointError::CorruptedCheckpoint(
                "checkpoint metadata declares worker snapshot but binary payload has none".into(),
            ));
        }
        if reader.bytes_read() != file_len {
            return Err(CheckpointError::CorruptedCheckpoint(
                "unexpected trailing bytes in binary checkpoint".into(),
            ));
        }
        Ok(BinaryPayloadData {
            weights,
            optimizer_m,
            optimizer_v,
            worker,
        })
    })();

    let (actual_hex, drained_bytes) = reader.drain_and_finalize_hex()?;
    if actual_hex != expected_sha256_hex {
        return Err(CheckpointError::CorruptedCheckpoint(
            "Binary tensor payload SHA-256 mismatch".into(),
        ));
    }
    let payload = parse_result?;
    if drained_bytes != 0 {
        return Err(CheckpointError::CorruptedCheckpoint(
            "unexpected trailing bytes in binary checkpoint".into(),
        ));
    }
    Ok((payload, actual_hex))
}

struct BinaryVerifyOutcome {
    file_len: u64,
    magic_ok: bool,
    actual_sha256_hex: String,
    framing_result: Result<(), CheckpointError>,
}

/// Streams a binary `.zbin` file in O(1) memory, checking magic header, full SHA-256,
/// and structural framing (tensor counts, UTF-8 names, duplicate keys, bounds, worker flag, EOF).
fn verify_binary_payload_streaming(
    tensors_path: &Path,
    expected_has_worker: bool,
) -> Result<BinaryVerifyOutcome, std::io::Error> {
    let bin_file = File::open(tensors_path)?;
    let file_len = bin_file.metadata()?.len();
    let mut reader = HashingReader::new(BufReader::with_capacity(STREAM_SCRATCH_BYTES, bin_file));

    let mut magic_buf = [0u8; ZCKP_MAGIC.len()];
    let mut magic_read = 0usize;
    while magic_read < ZCKP_MAGIC.len() {
        let n = reader.read(&mut magic_buf[magic_read..])?;
        if n == 0 {
            break;
        }
        magic_read += n;
    }
    let magic_ok = magic_read == ZCKP_MAGIC.len() && &magic_buf == ZCKP_MAGIC;

    let mut framing_result: Result<(), CheckpointError> = if magic_ok {
        let mut scratch = vec![0u8; STREAM_SCRATCH_BYTES];
        (|| {
            skip_tensor_map_from_reader(&mut reader, file_len, &mut scratch)?;
            skip_tensor_map_from_reader(&mut reader, file_len, &mut scratch)?;
            skip_tensor_map_from_reader(&mut reader, file_len, &mut scratch)?;
            let mut has_worker_buf = [0u8; 1];
            read_exact_or_truncated(&mut reader, &mut has_worker_buf).map_err(|e| match e {
                CheckpointError::CorruptedCheckpoint(_) => {
                    CheckpointError::CorruptedCheckpoint("missing worker flag".into())
                }
                other => other,
            })?;
            match has_worker_buf[0] {
                0 => {
                    if expected_has_worker {
                        return Err(CheckpointError::CorruptedCheckpoint(
                            "checkpoint metadata declares worker snapshot but binary payload has none"
                                .into(),
                        ));
                    }
                }
                1 => {
                    let worker_len = read_u64_from_reader(&mut reader)?;
                    let remaining = file_len.saturating_sub(reader.bytes_read());
                    if worker_len > remaining {
                        return Err(CheckpointError::CorruptedCheckpoint(
                            "truncated binary tensor payload".into(),
                        ));
                    }
                    skip_exact_bytes(&mut reader, worker_len, &mut scratch)?;
                }
                other => {
                    return Err(CheckpointError::CorruptedCheckpoint(format!(
                        "invalid worker flag {other}"
                    )));
                }
            }
            if reader.bytes_read() != file_len {
                return Err(CheckpointError::CorruptedCheckpoint(
                    "unexpected trailing bytes in binary checkpoint".into(),
                ));
            }
            Ok(())
        })()
    } else {
        Err(CheckpointError::CorruptedCheckpoint(
            "Invalid binary checkpoint magic header".into(),
        ))
    };

    if let Err(CheckpointError::IoError(io_err)) = framing_result {
        return Err(io_err);
    }

    let (actual_sha256_hex, drained_bytes) = match reader.drain_and_finalize_hex() {
        Ok(ok) => ok,
        Err(CheckpointError::IoError(io_err)) => return Err(io_err),
        Err(other) => {
            return Err(std::io::Error::other(other.to_string()));
        }
    };
    if framing_result.is_ok() && drained_bytes != 0 {
        framing_result = Err(CheckpointError::CorruptedCheckpoint(
            "unexpected trailing bytes in binary checkpoint".into(),
        ));
    }

    Ok(BinaryVerifyOutcome {
        file_len,
        magic_ok,
        actual_sha256_hex,
        framing_result,
    })
}

// ---------------------------------------------------------------------------
// Atomic persistence helpers
// ---------------------------------------------------------------------------

fn estimate_checkpoint_footprint<W: AsRef<[f32]>>(
    ckpt: &BorrowedCheckpoint<'_, W>,
    worker_file: Option<&Path>,
) -> Result<(u64, u64), CheckpointError> {
    let mut estimated_floats: u64 = 0;
    for v in ckpt.weights.values() {
        estimated_floats = estimated_floats.saturating_add(v.as_ref().len() as u64);
    }
    for m in [ckpt.optimizer_m, ckpt.optimizer_v] {
        for v in m.values() {
            estimated_floats = estimated_floats.saturating_add(v.len() as u64);
        }
    }
    let worker_bytes = if let Some(path) = worker_file {
        fs::metadata(path)?.len()
    } else if let Some(worker) = ckpt.worker {
        super::distributed::encoded_snapshot_len(worker)
            .map_err(CheckpointError::CorruptedCheckpoint)?
    } else {
        0
    };
    let estimated_bytes = estimated_floats
        .saturating_mul(4)
        .saturating_add(worker_bytes)
        .saturating_add(1024 * 1024);
    Ok((estimated_bytes, worker_bytes))
}

fn ensure_disk_space_available(dir: &Path, estimated_bytes: u64) -> Result<(), CheckpointError> {
    if let Ok(space) = fs2::available_space(dir) {
        // Require 1.5x buffer so previous checkpoint is not endangered before atomic switch
        let required_headroom = estimated_bytes.saturating_mul(3) / 2;
        if space < required_headroom {
            return Err(CheckpointError::InsufficientDiskSpace {
                required_bytes: required_headroom,
                available_bytes: space,
            });
        }
    }
    Ok(())
}

fn write_binary_tensors_temp<W: AsRef<[f32]>>(
    temp_bin: &Path,
    ckpt: &BorrowedCheckpoint<'_, W>,
    worker_file: Option<&Path>,
    worker_bytes: u64,
) -> Result<String, CheckpointError> {
    let bin_file = File::create(temp_bin)?;
    let mut hashing_writer =
        HashingWriter::new(BufWriter::with_capacity(CHECKPOINT_IO_BUF_BYTES, bin_file));
    hashing_writer.write_all(ZCKP_MAGIC)?;
    write_tensor_map(&mut hashing_writer, ckpt.weights)?;
    write_tensor_map(&mut hashing_writer, ckpt.optimizer_m)?;
    write_tensor_map(&mut hashing_writer, ckpt.optimizer_v)?;
    if let Some(path) = worker_file {
        hashing_writer.write_all(&[1u8])?;
        hashing_writer.write_all(&worker_bytes.to_le_bytes())?;
        copy_file_exact(path, worker_bytes, &mut hashing_writer)?;
    } else if let Some(worker) = ckpt.worker {
        hashing_writer.write_all(&[1u8])?;
        hashing_writer.write_all(&worker_bytes.to_le_bytes())?;
        let written = super::distributed::encode_snapshot_to_writer(&mut hashing_writer, worker)
            .map_err(CheckpointError::CorruptedCheckpoint)?;
        if written != worker_bytes {
            return Err(CheckpointError::CorruptedCheckpoint(format!(
                "worker snapshot byte length mismatch (expected {worker_bytes}, wrote {written})"
            )));
        }
    } else {
        hashing_writer.write_all(&[0u8])?;
    }
    hashing_writer.flush_inner()?;
    let (buf_bin, tensors_sha256) = hashing_writer.into_inner_and_digest();
    let bin_handle = buf_bin
        .into_inner()
        .map_err(std::io::IntoInnerError::into_error)?;
    bin_handle.sync_all()?;
    Ok(tensors_sha256)
}

fn write_compact_json_temp<W: AsRef<[f32]>>(
    temp_json: &Path,
    ckpt: &BorrowedCheckpoint<'_, W>,
    has_worker: bool,
    gen_tensors_name: &str,
    tensors_sha256: &str,
) -> Result<String, CheckpointError> {
    let json_file = File::create(temp_json)?;
    let mut hashing_writer = HashingWriter::new(BufWriter::new(json_file));
    let compact = CompactCheckpointJson {
        resume: CompactResumeState {
            version: ckpt.version,
            trainer: ckpt.trainer,
            dataset_identity: ckpt.dataset_identity,
            dataset_path: ckpt.dataset_path,
            worker_snapshot_hash: ckpt.worker_snapshot_hash,
            execution_plan_hash: ckpt.execution_plan_hash,
            worker: None,
            artifact_lineage: ckpt.extensions.artifact_lineage.as_ref(),
            accounting: ckpt.extensions.accounting.as_ref(),
            mixture_hash: ckpt.extensions.mixture_hash.as_deref(),
            wsd_phase: ckpt.extensions.wsd_phase,
            replay_ratio: ckpt.extensions.replay_ratio,
            flight_recorder: ckpt.extensions.flight_recorder.as_slice(),
        },
        step: ckpt.step,
        epoch: ckpt.epoch,
        loss: ckpt.loss,
        validation_loss: ckpt.validation_loss,
        learning_rate: ckpt.learning_rate,
        dataset_cursor: ckpt.dataset_cursor,
        config: ckpt.config,
        has_worker,
        tensors_file: gen_tensors_name,
        tensors_sha256,
        timestamp_utc: ckpt.timestamp_utc,
    };
    serde_json::to_writer(&mut hashing_writer, &compact)?;
    hashing_writer.flush_inner()?;
    let (buf_json, json_sha_hex) = hashing_writer.into_inner_and_hex();
    let json_handle = buf_json
        .into_inner()
        .map_err(std::io::IntoInnerError::into_error)?;
    json_handle.sync_all()?;
    Ok(json_sha_hex)
}

fn write_manifest_temp(
    temp_manifest: &Path,
    json_sha_hex: &str,
    tensors_sha256: &str,
    gen_tensors_name: &str,
) -> Result<(), CheckpointError> {
    let manifest_str = format!(
        "{json_sha_hex}  {CHECKPOINT_JSON_FILENAME}\n{tensors_sha256}  {gen_tensors_name}\n"
    );
    let mut mf = File::create(temp_manifest)?;
    mf.write_all(manifest_str.as_bytes())?;
    mf.sync_all()?;
    Ok(())
}

fn gc_superseded_artifacts(
    ckpt_dir: &Path,
    active_tensors_name: &str,
    previous_tensors_file: Option<&str>,
) {
    let mut removed_any = false;
    if let Some(prev) = previous_tensors_file {
        if prev != active_tensors_name
            && is_safe_relative_tensor_name(prev)
            && fs::remove_file(ckpt_dir.join(prev)).is_ok()
        {
            removed_any = true;
        }
    }
    if let Ok(entries) = fs::read_dir(ckpt_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let stale_tensor = is_managed_tensor_filename(name) && name != active_tensors_name;
            let stale_temp = is_managed_temp_filename(name);
            if (stale_tensor || stale_temp) && fs::remove_file(&path).is_ok() {
                removed_any = true;
            }
        }
    }
    if removed_any {
        let _ = sync_dir_best_effort(ckpt_dir);
    }
}

fn sync_dir_best_effort(dir: &Path) -> std::io::Result<()> {
    let handle = File::open(dir)?;
    match handle.sync_all() {
        Ok(()) => Ok(()),
        Err(err)
            if matches!(
                err.kind(),
                std::io::ErrorKind::InvalidInput
                    | std::io::ErrorKind::Unsupported
                    | std::io::ErrorKind::PermissionDenied
            ) || err.raw_os_error() == Some(22) =>
        {
            Ok(())
        }
        Err(err) => Err(err),
    }
}

// ---------------------------------------------------------------------------
// CheckpointManager
// ---------------------------------------------------------------------------

/// Checkpoint Manager handling automated disk persistence, listing, and state loading.
#[derive(Debug, Clone)]
pub struct CheckpointManager {
    base_dir: PathBuf,
}

impl CheckpointManager {
    pub fn new<P: AsRef<Path>>(base_dir: P) -> Result<Self, CheckpointError> {
        let path = base_dir.as_ref().to_path_buf();
        if !path.exists() {
            fs::create_dir_all(&path)?;
        }
        Ok(Self { base_dir: path })
    }

    /// Returns the root directory managed by this checkpoint manager.
    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    /// Saves a training checkpoint to a designated step subdirectory using compact binary tensor storage.
    pub fn save(&self, ckpt: &TrainingCheckpoint) -> Result<PathBuf, CheckpointError> {
        self.save_borrowed(&BorrowedCheckpoint {
            version: ckpt.resume.version,
            trainer: ckpt.resume.trainer.as_ref(),
            dataset_identity: ckpt.resume.dataset_identity.as_deref(),
            dataset_path: ckpt.resume.dataset_path.as_deref(),
            worker_snapshot_hash: ckpt.resume.worker_snapshot_hash.as_deref(),
            execution_plan_hash: ckpt.resume.execution_plan_hash.as_deref(),
            worker: ckpt.resume.worker.as_ref(),
            step: ckpt.step,
            epoch: ckpt.epoch,
            loss: ckpt.loss,
            validation_loss: ckpt.validation_loss,
            learning_rate: ckpt.learning_rate,
            dataset_cursor: ckpt.dataset_cursor,
            config: &ckpt.config,
            weights: &ckpt.weights,
            optimizer_m: &ckpt.optimizer_m,
            optimizer_v: &ckpt.optimizer_v,
            timestamp_utc: &ckpt.timestamp_utc,
            extensions: ResumeExtensions {
                artifact_lineage: ckpt.resume.artifact_lineage.clone(),
                accounting: ckpt.resume.accounting.clone(),
                mixture_hash: ckpt.resume.mixture_hash.clone(),
                wsd_phase: ckpt.resume.wsd_phase,
                replay_ratio: ckpt.resume.replay_ratio,
                flight_recorder: ckpt.resume.flight_recorder.clone(),
            },
        })
    }

    /// Saves borrowed checkpoint state as an immutable binary tensor generation +
    /// compact `checkpoint.json` without cloning tensor maps or overwriting live blobs
    /// before manifest publication.
    pub fn save_borrowed<W: AsRef<[f32]>>(
        &self,
        ckpt: &BorrowedCheckpoint<'_, W>,
    ) -> Result<PathBuf, CheckpointError> {
        self.save_borrowed_internal(ckpt, None, &mut |_| Ok(()))
    }

    /// Saves borrowed checkpoint state while streaming a pre-encoded worker snapshot directly
    /// from `worker_file` into the binary tensor generation without re-encoding or buffering it.
    pub fn save_borrowed_with_worker_file<W: AsRef<[f32]>>(
        &self,
        ckpt: &BorrowedCheckpoint<'_, W>,
        worker_file: &Path,
    ) -> Result<PathBuf, CheckpointError> {
        self.save_borrowed_internal(ckpt, Some(worker_file), &mut |_| Ok(()))
    }

    #[cfg(test)]
    pub(crate) fn save_borrowed_with_hook<W: AsRef<[f32]>, F>(
        &self,
        ckpt: &BorrowedCheckpoint<'_, W>,
        mut hook: F,
    ) -> Result<PathBuf, CheckpointError>
    where
        F: FnMut(SaveFailurePoint) -> Result<(), CheckpointError>,
    {
        self.save_borrowed_internal(ckpt, None, &mut hook)
    }

    fn save_borrowed_internal<W: AsRef<[f32]>, F>(
        &self,
        ckpt: &BorrowedCheckpoint<'_, W>,
        worker_file: Option<&Path>,
        hook: &mut F,
    ) -> Result<PathBuf, CheckpointError>
    where
        F: FnMut(SaveFailurePoint) -> Result<(), CheckpointError>,
    {
        // Pre-flight footprint & disk-space checks run before creating a fresh step directory,
        // so early errors never leave empty `step_*` directories behind.
        let (estimated_bytes, worker_bytes) = estimate_checkpoint_footprint(ckpt, worker_file)?;
        let ckpt_dir = self.base_dir.join(format!("step_{:08}", ckpt.step));
        let dir_existed = ckpt_dir.exists();
        let space_check_dir = if dir_existed {
            ckpt_dir.as_path()
        } else {
            self.base_dir.as_path()
        };
        ensure_disk_space_available(space_check_dir, estimated_bytes)?;

        if !dir_existed {
            fs::create_dir_all(&ckpt_dir)?;
        }

        let ckpt_file = ckpt_dir.join(CHECKPOINT_JSON_FILENAME);
        let previous_tensors_file = if ckpt_file.is_file() {
            Self::load_metadata(&ckpt_file)
                .ok()
                .and_then(|meta| meta.tensors_file)
                .filter(|name| is_safe_relative_tensor_name(name))
        } else {
            None
        };

        let temp_bin = ckpt_dir.join(format!(".tensors-{}.tmp", uuid::Uuid::new_v4()));
        let temp_json = ckpt_dir.join(format!(".checkpoint-{}.tmp", uuid::Uuid::new_v4()));
        let temp_manifest = ckpt_dir.join(format!(".manifest-{}.tmp", uuid::Uuid::new_v4()));
        let mut gen_tensors_path: Option<PathBuf> = None;
        let mut checkpoint_published = false;

        let commit_result: Result<(PathBuf, String), CheckpointError> = (|| {
            let tensors_sha256 =
                write_binary_tensors_temp(&temp_bin, ckpt, worker_file, worker_bytes)?;
            hook(SaveFailurePoint::AfterWriteTempBin)?;

            let gen_id = uuid::Uuid::new_v4().simple().to_string();
            let gen_tensors_name = format_generation_tensors_name(&tensors_sha256, &gen_id);
            let target_gen_path = ckpt_dir.join(&gen_tensors_name);
            fs::rename(&temp_bin, &target_gen_path)?;
            gen_tensors_path = Some(target_gen_path);
            hook(SaveFailurePoint::AfterRenameGenBin)?;

            // Ensure the new immutable tensor generation is durable in directory entries
            // before any metadata or manifest references it. Best-effort on filesystems
            // (such as macOS exFAT) that return EINVAL/ENOTSUP for directory fsync.
            sync_dir_best_effort(&ckpt_dir)?;
            if !dir_existed {
                sync_dir_best_effort(&self.base_dir)?;
            }
            hook(SaveFailurePoint::AfterSyncGenBinDir)?;

            let has_worker = worker_file.is_some() || ckpt.worker.is_some();
            let json_sha_hex = write_compact_json_temp(
                &temp_json,
                ckpt,
                has_worker,
                &gen_tensors_name,
                &tensors_sha256,
            )?;
            hook(SaveFailurePoint::AfterWriteTempJson)?;

            // Stage and fsync manifest.sha256 BEFORE renaming checkpoint.json so the
            // publication window between checkpoint.json and manifest.sha256 is minimized
            // and write errors never leave stale manifest.sha256 paired with new JSON.
            write_manifest_temp(
                &temp_manifest,
                &json_sha_hex,
                &tensors_sha256,
                &gen_tensors_name,
            )?;
            hook(SaveFailurePoint::AfterWriteTempManifest)?;

            fs::rename(&temp_json, &ckpt_file)?;
            checkpoint_published = true;

            fs::rename(&temp_manifest, ckpt_dir.join(MANIFEST_FILENAME))?;

            let _ = sync_dir_best_effort(&ckpt_dir);
            let _ = sync_dir_best_effort(&self.base_dir);
            hook(SaveFailurePoint::AfterRenameManifest)?;

            Ok((ckpt_file.clone(), gen_tensors_name))
        })();

        let (published_path, gen_tensors_name) = match commit_result {
            Ok(ok) => ok,
            Err(err) => {
                // Always clean up staged manifest temp file even if error happened after publish.
                let _ = fs::remove_file(&temp_manifest);
                if !checkpoint_published {
                    let _ = fs::remove_file(&temp_json);
                    let _ = fs::remove_file(&temp_bin);
                    if let Some(ref gen_path) = gen_tensors_path {
                        let _ = fs::remove_file(gen_path);
                    }
                    if !dir_existed {
                        let _ = fs::remove_dir(&ckpt_dir);
                    }
                }
                return Err(err);
            }
        };

        // Best-effort post-commit garbage collection of superseded tensor generations and stale temps.
        gc_superseded_artifacts(
            &ckpt_dir,
            &gen_tensors_name,
            previous_tensors_file.as_deref(),
        );

        Ok(published_path)
    }

    /// Saves a checkpoint and prunes older snapshots while preserving recency and
    /// the best held-out validation result seen so far.
    pub fn save_with_retention(
        &self,
        ckpt: &TrainingCheckpoint,
        keep_count: usize,
    ) -> Result<PathBuf, CheckpointError> {
        let saved_file = self.save(ckpt)?;

        if keep_count > 0 {
            self.prune(keep_count)?;
        }

        Ok(saved_file)
    }

    /// Saves borrowed checkpoint state and prunes older snapshots without cloning tensor maps.
    pub fn save_borrowed_with_retention<W: AsRef<[f32]>>(
        &self,
        ckpt: &BorrowedCheckpoint<'_, W>,
        keep_count: usize,
    ) -> Result<PathBuf, CheckpointError> {
        let saved_file = self.save_borrowed(ckpt)?;

        if keep_count > 0 {
            self.prune(keep_count)?;
        }

        Ok(saved_file)
    }

    /// Saves borrowed checkpoint state with a pre-streamed worker snapshot file and prunes older
    /// snapshots without cloning tensor maps or re-encoding the worker snapshot.
    pub fn save_borrowed_with_worker_file_and_retention<W: AsRef<[f32]>>(
        &self,
        ckpt: &BorrowedCheckpoint<'_, W>,
        worker_file: &Path,
        keep_count: usize,
    ) -> Result<PathBuf, CheckpointError> {
        let saved_file = self.save_borrowed_with_worker_file(ckpt, worker_file)?;

        if keep_count > 0 {
            self.prune(keep_count)?;
        }

        Ok(saved_file)
    }

    /// Prunes older checkpoint directories, keeping the most recent `keep_count` plus
    /// the checkpoint with the lowest finite validation loss. A quality checkpoint
    /// may therefore be retained in addition to the recency window.
    pub fn prune(&self, keep_count: usize) -> Result<usize, CheckpointError> {
        // `0` is the public retention value meaning "keep all".
        if keep_count == 0 {
            return Ok(0);
        }
        let entries = fs::read_dir(&self.base_dir)?;
        let mut step_dirs: Vec<(usize, PathBuf, Option<f32>)> = Vec::new();

        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() && path.join(CHECKPOINT_JSON_FILENAME).is_file() {
                if let Some(step) = parse_step_dir_name(&path) {
                    let validation_loss = Self::load_metadata(&path)
                        .ok()
                        .and_then(|metadata| metadata.validation_loss)
                        .filter(|loss| loss.is_finite());
                    step_dirs.push((step, path, validation_loss));
                }
            }
        }

        step_dirs.sort_by_key(|(step, _, _)| *step);

        let mut protected = HashSet::new();
        for (step, _, _) in step_dirs.iter().rev().take(keep_count) {
            protected.insert(*step);
        }
        if let Some((_, best_step, _)) = step_dirs
            .iter()
            .filter_map(|(step, path, loss)| loss.map(|value| (value, *step, path)))
            .min_by(|(left, _, _), (right, _, _)| left.total_cmp(right))
        {
            protected.insert(best_step);
        }

        let mut deleted = 0;
        for (step, path, _) in &step_dirs {
            if !protected.contains(step) {
                fs::remove_dir_all(path)?;
                deleted += 1;
            }
        }

        Ok(deleted)
    }

    pub fn resolve_checkpoint_file(path: &Path) -> Result<PathBuf, CheckpointError> {
        let mut target_file = path.to_path_buf();
        if target_file
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("zbin"))
            || target_file
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| name.eq_ignore_ascii_case("tensors.zbin"))
        {
            target_file = target_file.with_file_name(CHECKPOINT_JSON_FILENAME);
        } else if target_file.is_dir() {
            let direct = target_file.join(CHECKPOINT_JSON_FILENAME);
            if direct.is_file() {
                target_file = direct;
            } else if let Ok(entries) = fs::read_dir(&target_file) {
                let mut steps: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir() && p.join(CHECKPOINT_JSON_FILENAME).is_file())
                    .collect();
                steps.sort_by_key(|p| step_dir_sort_key(p));
                if let Some(latest) = steps.last() {
                    target_file = latest.join(CHECKPOINT_JSON_FILENAME);
                } else {
                    target_file = direct;
                }
            } else {
                target_file = direct;
            }
        }
        if !target_file.is_file() {
            return Err(CheckpointError::NotFound(target_file.display().to_string()));
        }
        Ok(target_file)
    }

    /// Streams and hashes the checkpoint payload (if binary sidecar) or parses legacy JSON,
    /// verifying `manifest.sha256` when present and returning real verification status without
    /// silently assuming validity.
    pub fn verify_integrity<P: AsRef<Path>>(
        path: P,
    ) -> Result<CheckpointIntegrityReport, CheckpointError> {
        let target_file = Self::resolve_checkpoint_file(path.as_ref())?;
        let display_path = path.as_ref().to_path_buf();
        let loaded_json = read_checkpoint_json(&target_file)?;
        let parameters = validate_checkpoint_metadata(
            &loaded_json.disk.config,
            loaded_json.disk.loss,
            loaded_json.disk.validation_loss,
            loaded_json.disk.learning_rate,
        )?;
        let meta = CheckpointMetadata::from_disk_format(&loaded_json.disk);
        let ckpt_dir = checkpoint_parent_dir(&target_file)?;

        if let Some(rel) = meta.tensors_file.clone() {
            if !is_safe_relative_tensor_name(&rel) {
                return Ok(CheckpointIntegrityReport::from_metadata(
                    display_path,
                    meta,
                    parameters,
                    None,
                    false,
                    format!("Unsafe tensor sidecar filename '{rel}'"),
                    loaded_json.file_len,
                ));
            }

            let tensors_path = match resolve_contained_child_file(ckpt_dir, &rel, "tensor sidecar")
            {
                Ok(p) => p,
                Err(err) => {
                    return Ok(CheckpointIntegrityReport::from_metadata(
                        display_path,
                        meta,
                        parameters,
                        None,
                        false,
                        err.to_string(),
                        loaded_json.file_len,
                    ));
                }
            };

            let outcome =
                match verify_binary_payload_streaming(&tensors_path, loaded_json.disk.has_worker) {
                    Ok(outcome) => outcome,
                    Err(err) => {
                        return Ok(CheckpointIntegrityReport::from_metadata(
                            display_path,
                            meta,
                            parameters,
                            None,
                            false,
                            format!(
                                "Failed reading tensor sidecar {}: {err}",
                                tensors_path.display()
                            ),
                            loaded_json.file_len,
                        ));
                    }
                };

            let total_bytes = loaded_json.file_len.saturating_add(outcome.file_len);
            let actual_prefixed = format_prefixed_sha256(&outcome.actual_sha256_hex);

            let (verified_ok, verification_detail) = if !outcome.magic_ok {
                (
                    false,
                    format!("Invalid binary tensor header in {rel} (expected ZCKP0001)"),
                )
            } else {
                match meta.tensors_sha256.as_deref() {
                    None => (
                        false,
                        format!("Manifest for {rel} is missing tensors_sha256 digest"),
                    ),
                    Some(raw_expected) => match normalize_sha256_hex(raw_expected) {
                        Err(_) => (
                            false,
                            format!("Invalid tensors_sha256 digest for {rel}: {raw_expected}"),
                        ),
                        Ok(expected_hex) if expected_hex != outcome.actual_sha256_hex => (
                            false,
                            format!(
                                "SHA-256 mismatch for {rel}: expected {raw_expected}, actual {actual_prefixed}"
                            ),
                        ),
                        Ok(_) => match outcome.framing_result {
                            Err(err) => (
                                false,
                                format!("Corrupted binary tensor payload in {rel}: {err}"),
                            ),
                            Ok(()) => match verify_optional_manifest(
                                ckpt_dir,
                                &loaded_json.sha256_hex,
                                Some(&rel),
                                Some(&outcome.actual_sha256_hex),
                            ) {
                                Ok(ManifestStatus::Verified) => (
                                    true,
                                    format!(
                                        "Verified binary payload SHA-256 ({actual_prefixed}) and {MANIFEST_FILENAME}"
                                    ),
                                ),
                                Ok(ManifestStatus::Absent) => (
                                    true,
                                    format!("Verified binary payload SHA-256 ({actual_prefixed})"),
                                ),
                                Err(err) => (false, format!("Manifest verification failed: {err}")),
                            },
                        },
                    },
                }
            };

            return Ok(CheckpointIntegrityReport::from_metadata(
                display_path,
                meta,
                parameters,
                Some(actual_prefixed),
                verified_ok,
                verification_detail,
                total_bytes,
            ));
        }

        // Legacy inline JSON checkpoint path
        if meta.tensors_sha256.is_some() {
            return Ok(CheckpointIntegrityReport::from_metadata(
                display_path,
                meta,
                parameters,
                None,
                false,
                "Inconsistent checkpoint metadata: tensors_sha256 present without tensors_file"
                    .into(),
                loaded_json.file_len,
            ));
        }
        if let Err(err) = validate_tensor_map_shapes(
            &loaded_json.disk.weights,
            &loaded_json.disk.optimizer_m,
            &loaded_json.disk.optimizer_v,
            "checkpoint",
        ) {
            return Ok(CheckpointIntegrityReport::from_metadata(
                display_path,
                meta,
                parameters,
                None,
                false,
                err.to_string(),
                loaded_json.file_len,
            ));
        }
        if let Some(ref worker) = loaded_json.disk.resume.worker {
            if let Err(err) = validate_worker_snapshot(worker) {
                return Ok(CheckpointIntegrityReport::from_metadata(
                    display_path,
                    meta,
                    parameters,
                    None,
                    false,
                    err.to_string(),
                    loaded_json.file_len,
                ));
            }
        }
        let manifest_status =
            match verify_optional_manifest(ckpt_dir, &loaded_json.sha256_hex, None, None) {
                Ok(status) => status,
                Err(err) => {
                    return Ok(CheckpointIntegrityReport::from_metadata(
                        display_path,
                        meta,
                        parameters,
                        None,
                        false,
                        format!("Manifest verification failed: {err}"),
                        loaded_json.file_len,
                    ));
                }
            };

        let verified_ok = !loaded_json.disk.weights.is_empty();
        let verification_detail = if verified_ok {
            match manifest_status {
                ManifestStatus::Verified => format!(
                    "Legacy inline JSON checkpoint parsed with non-empty weights and verified {MANIFEST_FILENAME}"
                ),
                ManifestStatus::Absent => {
                    "Legacy inline JSON checkpoint parsed with non-empty weights (no binary SHA-256 sidecar)".into()
                }
            }
        } else {
            "Legacy inline JSON checkpoint has empty weights".into()
        };

        Ok(CheckpointIntegrityReport::from_metadata(
            display_path,
            meta,
            parameters,
            None,
            verified_ok,
            verification_detail,
            loaded_json.file_len,
        ))
    }

    /// Reads compact checkpoint metadata without loading weight or optimizer tensors.
    pub fn load_metadata<P: AsRef<Path>>(path: P) -> Result<CheckpointMetadata, CheckpointError> {
        let target_file = Self::resolve_checkpoint_file(path.as_ref())?;
        let loaded_json = read_checkpoint_json(&target_file)?;
        validate_checkpoint_metadata(
            &loaded_json.disk.config,
            loaded_json.disk.loss,
            loaded_json.disk.validation_loss,
            loaded_json.disk.learning_rate,
        )?;
        Ok(CheckpointMetadata::from_disk_format(&loaded_json.disk))
    }

    /// Loads a training checkpoint from a file or directory path (supporting both binary
    /// `tensors-*.zbin`/`tensors.zbin` sidecars and legacy inline JSON), verifying
    /// `manifest.sha256` when present along with SHA-256 checksums, path containment,
    /// binary framing, and metadata/tensor consistency.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<TrainingCheckpoint, CheckpointError> {
        let target_file = Self::resolve_checkpoint_file(path.as_ref())?;
        let loaded_json = read_checkpoint_json(&target_file)?;
        let mut disk = loaded_json.disk;

        validate_checkpoint_metadata(
            &disk.config,
            disk.loss,
            disk.validation_loss,
            disk.learning_rate,
        )?;

        let ckpt_dir = checkpoint_parent_dir(&target_file)?;

        if let Some(rel) = disk.tensors_file.clone() {
            if !is_safe_relative_tensor_name(&rel) {
                return Err(CheckpointError::CorruptedCheckpoint(format!(
                    "invalid tensor sidecar path '{rel}'"
                )));
            }
            let tensors_path = resolve_contained_child_file(ckpt_dir, &rel, "binary tensor file")?;
            let raw_expected_sha = disk.tensors_sha256.as_deref().ok_or_else(|| {
                CheckpointError::CorruptedCheckpoint(format!(
                    "missing tensors_sha256 digest for binary tensor file '{rel}'"
                ))
            })?;
            let expected_sha_hex = normalize_sha256_hex(raw_expected_sha)?;

            // Verify manifest.sha256 (if present) before allocating tensor buffers so tampered
            // metadata or manifest entries fail fast.
            verify_optional_manifest(
                ckpt_dir,
                &loaded_json.sha256_hex,
                Some(&rel),
                Some(&expected_sha_hex),
            )?;

            let (payload, _actual_hex) =
                load_binary_payload(&tensors_path, &expected_sha_hex, disk.has_worker)?;
            disk.weights = payload.weights;
            disk.optimizer_m = payload.optimizer_m;
            disk.optimizer_v = payload.optimizer_v;
            disk.resume.worker = payload.worker;
        } else {
            if disk.tensors_sha256.is_some() {
                return Err(CheckpointError::CorruptedCheckpoint(
                    "checkpoint metadata specifies tensors_sha256 without tensors_file".into(),
                ));
            }
            verify_optional_manifest(ckpt_dir, &loaded_json.sha256_hex, None, None)?;
        }

        validate_tensor_map_shapes(
            &disk.weights,
            &disk.optimizer_m,
            &disk.optimizer_v,
            "checkpoint",
        )?;
        if let Some(ref worker) = disk.resume.worker {
            validate_worker_snapshot(worker)?;
        }

        Ok(TrainingCheckpoint {
            resume: disk.resume,
            step: disk.step,
            epoch: disk.epoch,
            loss: disk.loss,
            validation_loss: disk.validation_loss,
            learning_rate: disk.learning_rate,
            dataset_cursor: disk.dataset_cursor,
            config: disk.config,
            weights: disk.weights,
            optimizer_m: disk.optimizer_m,
            optimizer_v: disk.optimizer_v,
            timestamp_utc: disk.timestamp_utc,
        })
    }

    /// Returns the path of the latest published checkpoint directory without reading tensor weights.
    pub fn latest_dir(&self) -> Result<Option<PathBuf>, CheckpointError> {
        let entries = fs::read_dir(&self.base_dir)?;
        let mut step_dirs: Vec<(usize, PathBuf)> = Vec::new();

        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() && path.join(CHECKPOINT_JSON_FILENAME).is_file() {
                if let Some(step) = parse_step_dir_name(&path) {
                    step_dirs.push((step, path));
                }
            }
        }

        step_dirs.sort_by_key(|(step, _)| *step);
        Ok(step_dirs.pop().map(|(_, path)| path))
    }

    /// Finds and loads the latest training checkpoint in the base directory.
    pub fn latest(&self) -> Result<Option<TrainingCheckpoint>, CheckpointError> {
        if let Some(latest_dir) = self.latest_dir()? {
            Ok(Some(Self::load(latest_dir)?))
        } else {
            Ok(None)
        }
    }

    /// Lists all step directories in chronological order.
    pub fn list(&self) -> Result<Vec<PathBuf>, CheckpointError> {
        let entries = fs::read_dir(&self.base_dir)?;
        let mut paths = Vec::new();
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() && path.join(CHECKPOINT_JSON_FILENAME).is_file() {
                paths.push(path);
            }
        }
        paths.sort_by_key(|p| step_dir_sort_key(p));
        Ok(paths)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(prefix: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("{prefix}_{}", uuid::Uuid::new_v4()));
            fs::create_dir_all(&dir).expect("create temp test dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sample_checkpoint(step: usize) -> TrainingCheckpoint {
        let mut weights = HashMap::new();
        weights.insert("token_embeddings".into(), vec![0.1, -0.2, 0.3, 0.4]);
        let mut optimizer_m = HashMap::new();
        optimizer_m.insert("token_embeddings".into(), vec![0.01, 0.02, 0.03, 0.04]);
        let mut optimizer_v = HashMap::new();
        optimizer_v.insert("token_embeddings".into(), vec![0.001, 0.002, 0.003, 0.004]);

        TrainingCheckpoint {
            resume: ResumeState::default(),
            step,
            epoch: 2,
            loss: 1.425,
            validation_loss: Some(1.5),
            learning_rate: 0.0003,
            dataset_cursor: 4096,
            config: TransformerConfig::micro_config(),
            weights,
            optimizer_m,
            optimizer_v,
            timestamp_utc: "2026-12-13T00:00:00Z".into(),
        }
    }

    /// Writes a custom binary payload `.zbin` and matching `checkpoint.json` + `manifest.sha256`
    /// so structural `.zbin` corruption can be tested even with valid SHA-256 digests.
    fn write_signed_binary_fixture(
        step_dir: &Path,
        zbin_name: &str,
        raw_zbin: &[u8],
        has_worker: bool,
    ) {
        fs::create_dir_all(step_dir).expect("create fixture dir");
        fs::write(step_dir.join(zbin_name), raw_zbin).expect("write fixture zbin");
        let zbin_sha = format!("sha256:{:x}", Sha256::digest(raw_zbin));
        let json_val = serde_json::json!({
            "resume": ResumeState::default(),
            "step": 10,
            "epoch": 1,
            "loss": 1.25,
            "validation_loss": null,
            "learning_rate": 0.001,
            "dataset_cursor": 64,
            "config": TransformerConfig::micro_config(),
            "has_worker": has_worker,
            "tensors_file": zbin_name,
            "tensors_sha256": zbin_sha,
            "timestamp_utc": "2026-12-13T00:00:00Z",
        });
        let json_bytes = serde_json::to_vec(&json_val).expect("serialize fixture json");
        fs::write(step_dir.join(CHECKPOINT_JSON_FILENAME), &json_bytes)
            .expect("write fixture json");
        let json_sha = format!("{:x}", Sha256::digest(&json_bytes));
        let manifest = format!("{json_sha}  {CHECKPOINT_JSON_FILENAME}\n{zbin_sha}  {zbin_name}\n");
        fs::write(step_dir.join(MANIFEST_FILENAME), manifest).expect("write fixture manifest");
    }

    fn build_valid_zbin(
        weights: &HashMap<String, Vec<f32>>,
        m: &HashMap<String, Vec<f32>>,
        v: &HashMap<String, Vec<f32>>,
    ) -> Vec<u8> {
        let mut raw = Vec::new();
        raw.extend_from_slice(ZCKP_MAGIC);
        write_tensor_map(&mut raw, weights).expect("write weights");
        write_tensor_map(&mut raw, m).expect("write m");
        write_tensor_map(&mut raw, v).expect("write v");
        raw.push(0u8);
        raw
    }

    #[test]
    fn byte_patch_settings_round_trip_and_legacy_checkpoints_default() {
        use crate::training::byte_patch::{ByteModeConfig, InputCodec, SequenceLayout};
        use crate::training::denoise::{DenoiseConfig, DenoiseMode};

        let guard = TempDirGuard::new("test_ckpt_byte_patch");
        let manager = CheckpointManager::new(guard.path()).expect("Create manager");

        let mode = ByteModeConfig {
            codec: InputCodec::BytePatch,
            layout: Some(SequenceLayout::ByteGrid),
            denoise: DenoiseConfig {
                mode: DenoiseMode::BlockByte,
                mask_ratio: 0.25,
                seed: 99,
                ..Default::default()
            },
            ..Default::default()
        };
        let lineage = crate::training::lineage::BuildLineage {
            git_sha: Some("abc1234".into()),
            git_dirty: Some(false),
            build_date: Some("2026-12-19".into()),
            build_profile: Some("test".into()),
        };
        let mut ckpt = sample_checkpoint(7);
        ckpt.resume = ResumeState {
            version: 3,
            trainer: Some(super::super::trainer::TrainerConfig {
                byte_patch: mode.clone(),
                build_lineage: Some(lineage.clone()),
                tokenizer_id: Some("byte-patch:v1:261".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let saved = manager.save(&ckpt).expect("save byte-patch checkpoint");
        let meta = CheckpointManager::load_metadata(&saved).expect("metadata");
        assert_eq!(meta.byte_mode(), mode);
        assert_eq!(meta.byte_layout(), Some(SequenceLayout::ByteGrid));
        assert_eq!(meta.build_lineage(), Some(&lineage));
        let loaded = CheckpointManager::load(&saved).expect("load");
        assert_eq!(loaded.resume.version, 3);
        let trainer = loaded.resume.trainer.expect("trainer");
        assert_eq!(trainer.byte_patch, mode);
        assert_eq!(trainer.build_lineage, Some(lineage));

        // Legacy path: default settings are omitted from JSON, and old JSON still parses.
        let legacy = super::super::trainer::TrainerConfig::default();
        let json = serde_json::to_string(&legacy).expect("serialize");
        assert!(
            !json.contains("byte_patch"),
            "default must not change JSON: {json}"
        );
        let parsed: super::super::trainer::TrainerConfig =
            serde_json::from_str(&json).expect("legacy JSON parses");
        assert!(parsed.byte_patch.is_default());
        let plain = CheckpointManager::new(guard.path().join("plain")).expect("manager");
        let plain_path = plain.save(&sample_checkpoint(3)).expect("save legacy");
        let plain_meta = CheckpointManager::load_metadata(&plain_path).expect("metadata");
        assert!(plain_meta.byte_mode().is_default());
    }

    #[test]
    fn test_checkpoint_save_and_resume_roundtrip() {
        let guard = TempDirGuard::new("test_ckpt");
        let manager = CheckpointManager::new(guard.path()).expect("Create manager");

        let cfg = TransformerConfig::micro_config();
        let mut weights = HashMap::new();
        weights.insert("token_embeddings".into(), vec![0.1, -0.2, 0.3]);

        let mut opt_m = HashMap::new();
        opt_m.insert("token_embeddings".into(), vec![0.01, 0.02, 0.03]);

        let mut opt_v = HashMap::new();
        opt_v.insert("token_embeddings".into(), vec![0.001, 0.002, 0.003]);

        let ckpt = TrainingCheckpoint {
            resume: ResumeState::default(),
            step: 450,
            epoch: 2,
            loss: 1.423,
            validation_loss: None,
            learning_rate: 0.0003,
            dataset_cursor: 1048576, // 1 MiB byte cursor
            config: cfg,
            weights,
            optimizer_m: opt_m,
            optimizer_v: opt_v,
            timestamp_utc: "2026-11-10T00:00:00Z".into(),
        };

        let saved_path = manager.save(&ckpt).expect("Save checkpoint");
        assert!(saved_path.exists());

        // Load specific file
        let loaded = CheckpointManager::load(&saved_path).expect("Load checkpoint");
        assert_eq!(loaded.step, 450);
        assert_eq!(loaded.epoch, 2);
        assert_eq!(loaded.dataset_cursor, 1048576);
        assert_eq!(loaded.weights["token_embeddings"], vec![0.1, -0.2, 0.3]);
        assert_eq!(
            loaded.optimizer_m["token_embeddings"],
            vec![0.01, 0.02, 0.03]
        );

        // Load latest
        let latest = manager
            .latest()
            .expect("Load latest")
            .expect("Should find checkpoint");
        assert_eq!(latest.step, 450);
    }

    #[test]
    fn test_checkpoint_retention_and_pruning() {
        let guard = TempDirGuard::new("test_ckpt_prune");
        let manager = CheckpointManager::new(guard.path()).expect("Create manager");
        let cfg = TransformerConfig::micro_config();

        for s in 1..=5 {
            let ckpt = TrainingCheckpoint {
                resume: ResumeState::default(),
                step: s * 100,
                epoch: 1,
                loss: 2.0 - (s as f32 * 0.1),
                validation_loss: None,
                learning_rate: 0.001,
                dataset_cursor: 100,
                config: cfg.clone(),
                weights: HashMap::new(),
                optimizer_m: HashMap::new(),
                optimizer_v: HashMap::new(),
                timestamp_utc: "2026-11-10T00:00:00Z".into(),
            };
            manager
                .save_with_retention(&ckpt, 2)
                .expect("Save with retention");
        }

        let remaining = manager.list().expect("List checkpoints");
        assert_eq!(remaining.len(), 2);
        assert!(remaining[0].ends_with("step_00000400"));
        assert!(remaining[1].ends_with("step_00000500"));
    }

    #[test]
    fn retention_preserves_best_validation_checkpoint() {
        let guard = TempDirGuard::new("test_ckpt_best");
        let manager = CheckpointManager::new(guard.path()).expect("Create manager");
        let cfg = TransformerConfig::micro_config();

        for s in 1..=5 {
            let ckpt = TrainingCheckpoint {
                resume: ResumeState::default(),
                step: s * 100,
                epoch: 1,
                loss: 2.0,
                validation_loss: Some(match s {
                    2 => 0.25,
                    5 => 0.80,
                    _ => 1.0 + s as f32,
                }),
                learning_rate: 0.001,
                dataset_cursor: 100,
                config: cfg.clone(),
                weights: HashMap::new(),
                optimizer_m: HashMap::new(),
                optimizer_v: HashMap::new(),
                timestamp_utc: "2026-11-10T00:00:00Z".into(),
            };
            manager
                .save_with_retention(&ckpt, 2)
                .expect("Save with retention");
        }

        let remaining = manager.list().expect("List checkpoints");
        assert_eq!(remaining.len(), 3);
        assert!(remaining.iter().any(|path| path.ends_with("step_00000200")));
        assert!(remaining.iter().any(|path| path.ends_with("step_00000400")));
        assert!(remaining.iter().any(|path| path.ends_with("step_00000500")));
        assert!(!remaining.iter().any(|path| path.ends_with("step_00000100")));
    }

    #[test]
    fn binary_checkpoint_writes_sidecar_and_loads_metadata_without_tensors() {
        let guard = TempDirGuard::new("test_ckpt_bin_meta");
        let manager = CheckpointManager::new(guard.path()).expect("Create manager");
        let cfg = TransformerConfig::micro_config();

        let mut weights = HashMap::new();
        weights.insert("token_embeddings".into(), vec![0.1, -0.2, 0.3, 0.4]);
        let mut optimizer_m = HashMap::new();
        optimizer_m.insert("token_embeddings".into(), vec![0.01, 0.02, 0.03, 0.04]);
        let mut optimizer_v = HashMap::new();
        optimizer_v.insert("token_embeddings".into(), vec![0.001, 0.002, 0.003, 0.004]);

        let ckpt = TrainingCheckpoint {
            resume: ResumeState::default(),
            step: 75,
            epoch: 3,
            loss: 1.375,
            validation_loss: Some(1.425),
            learning_rate: 0.0005,
            dataset_cursor: 4096,
            config: cfg.clone(),
            weights,
            optimizer_m,
            optimizer_v,
            timestamp_utc: "2026-11-19T00:00:00Z".into(),
        };

        let saved_path = manager.save(&ckpt).expect("Save binary checkpoint");
        let saved_dir = saved_path.parent().expect("checkpoint parent dir");
        let meta = CheckpointManager::load_metadata(saved_dir).expect("Load metadata");
        let tensors_name = meta
            .tensors_file
            .as_deref()
            .expect("expected generation tensor sidecar name");
        assert!(
            is_managed_tensor_filename(tensors_name) && tensors_name != "tensors.zbin",
            "expected unique immutable generation filename, got {tensors_name}"
        );
        let zbin_path = saved_dir.join(tensors_name);
        assert!(zbin_path.is_file(), "expected tensor generation sidecar");
        assert!(
            saved_dir.join(MANIFEST_FILENAME).is_file(),
            "expected manifest.sha256"
        );
        let zbin_bytes = fs::read(&zbin_path).expect("Read tensor sidecar");
        assert!(zbin_bytes.starts_with(ZCKP_MAGIC));
        assert!(zbin_bytes.len() > ZCKP_MAGIC.len());

        let json_text = fs::read_to_string(&saved_path).expect("Read compact JSON");
        assert!(
            !json_text.contains("\"weights\""),
            "compact checkpoint.json should not embed raw tensor arrays"
        );

        assert_eq!(meta.step, 75);
        assert_eq!(meta.epoch, 3);
        assert!((meta.loss - 1.375).abs() < 1e-6);
        assert_eq!(meta.timestamp_utc, "2026-11-19T00:00:00Z");
        assert_eq!(meta.config.vocab_size, cfg.vocab_size);
        assert_eq!(meta.config.d_model, cfg.d_model);
        assert!(!meta.has_worker);
        assert!(meta
            .tensors_sha256
            .as_deref()
            .is_some_and(|s| s.starts_with("sha256:")));
    }

    #[test]
    fn binary_checkpoint_detects_corrupted_tensors_zbin_and_path_traversal() {
        let guard = TempDirGuard::new("test_ckpt_corrupt");
        let manager = CheckpointManager::new(guard.path()).expect("Create manager");
        let cfg = TransformerConfig::micro_config();

        let mut weights = HashMap::new();
        weights.insert("token_embeddings".into(), vec![1.0, 2.0, 3.0]);
        let ckpt = TrainingCheckpoint {
            resume: ResumeState::default(),
            step: 10,
            epoch: 1,
            loss: 2.0,
            validation_loss: None,
            learning_rate: 0.001,
            dataset_cursor: 12,
            config: cfg.clone(),
            weights,
            optimizer_m: HashMap::new(),
            optimizer_v: HashMap::new(),
            timestamp_utc: "2026-11-19T00:00:00Z".into(),
        };

        let saved_path = manager.save(&ckpt).expect("Save checkpoint");
        let saved_dir = saved_path.parent().expect("checkpoint parent dir");
        let meta = CheckpointManager::load_metadata(saved_dir).expect("Load metadata");
        let zbin_path = saved_dir.join(meta.tensors_file.expect("tensors_file"));
        let mut raw = fs::read(&zbin_path).expect("Read tensor sidecar");
        let last = raw.last_mut().expect("non-empty zbin");
        *last ^= 0xff;
        fs::write(&zbin_path, &raw).expect("Write corrupted zbin");

        assert!(matches!(
            CheckpointManager::load(saved_dir),
            Err(CheckpointError::CorruptedCheckpoint(_))
        ));

        // Verify path traversal and reserved filename attempts in tensors_file are rejected.
        for bad_rel in [
            "../escape.zbin",
            "/etc/passwd",
            "nested/tensors.zbin",
            "nested\\tensors.zbin",
            ".",
            "tensors\0.zbin",
            "C:tensors.zbin",
            CHECKPOINT_JSON_FILENAME,
            MANIFEST_FILENAME,
        ] {
            let escape_dir = guard
                .path()
                .join(format!("escape_{}", uuid::Uuid::new_v4()));
            fs::create_dir_all(&escape_dir).expect("Create escape checkpoint dir");
            let traversal_json = serde_json::json!({
                "resume": ResumeState::default(),
                "step": 20,
                "epoch": 1,
                "loss": 1.5,
                "validation_loss": null,
                "learning_rate": 0.001,
                "dataset_cursor": 0,
                "config": cfg.clone(),
                "has_worker": false,
                "tensors_file": bad_rel,
                "tensors_sha256": "sha256:deadbeef",
                "timestamp_utc": "2026-11-19T00:00:00Z",
            });
            fs::write(
                escape_dir.join(CHECKPOINT_JSON_FILENAME),
                serde_json::to_string_pretty(&traversal_json).expect("Serialize JSON"),
            )
            .expect("Write traversal checkpoint.json");

            assert!(
                matches!(
                    CheckpointManager::load(&escape_dir),
                    Err(CheckpointError::CorruptedCheckpoint(_))
                ),
                "load must reject unsafe tensors_file '{bad_rel}'"
            );
            let report = CheckpointManager::verify_integrity(&escape_dir)
                .expect("verify_integrity should return report for unsafe path");
            assert!(
                !report.verified_ok,
                "verify_integrity must flag unsafe tensors_file '{bad_rel}'"
            );
        }
    }

    #[test]
    fn legacy_tensors_zbin_sidecar_still_loads_and_gets_replaced_atomically() {
        let guard = TempDirGuard::new("test_ckpt_legacy_zbin");
        let manager = CheckpointManager::new(guard.path()).expect("Create manager");
        let step_dir = guard.path().join("step_00000010");
        fs::create_dir_all(&step_dir).expect("Create step dir");
        let cfg = TransformerConfig::micro_config();

        let mut weights = HashMap::new();
        weights.insert("token_embeddings".into(), vec![1.0, 2.0, 3.0]);
        let empty: HashMap<String, Vec<f32>> = HashMap::new();
        let raw = build_valid_zbin(&weights, &empty, &empty);
        let sha = format!("sha256:{:x}", Sha256::digest(&raw));
        fs::write(step_dir.join("tensors.zbin"), &raw).expect("Write legacy tensors.zbin");
        let legacy_json = serde_json::json!({
            "resume": ResumeState::default(),
            "step": 10,
            "epoch": 1,
            "loss": 2.0,
            "validation_loss": null,
            "learning_rate": 0.001,
            "dataset_cursor": 8,
            "config": cfg,
            "has_worker": false,
            "tensors_file": "tensors.zbin",
            "tensors_sha256": sha,
            "timestamp_utc": "2026-11-19T00:00:00Z",
        });
        fs::write(
            step_dir.join(CHECKPOINT_JSON_FILENAME),
            serde_json::to_string_pretty(&legacy_json).expect("serialize"),
        )
        .expect("write legacy json");

        let loaded =
            CheckpointManager::load(&step_dir).expect("Load legacy tensors.zbin checkpoint");
        assert_eq!(loaded.weights["token_embeddings"], vec![1.0, 2.0, 3.0]);
        let report = CheckpointManager::verify_integrity(&step_dir).expect("verify legacy zbin");
        assert!(report.verified_ok);

        // Overwrite same step with new weights; legacy tensors.zbin should be GC'd post-commit.
        let mut updated = loaded;
        updated
            .weights
            .insert("token_embeddings".into(), vec![4.0, 5.0, 6.0]);
        manager.save(&updated).expect("Overwrite legacy step");
        assert!(!step_dir.join("tensors.zbin").exists());
        assert!(step_dir.join(MANIFEST_FILENAME).is_file());
        let reloaded = CheckpointManager::load(&step_dir).expect("Load updated checkpoint");
        assert_eq!(reloaded.weights["token_embeddings"], vec![4.0, 5.0, 6.0]);
    }

    #[test]
    fn failure_injection_between_every_persistence_step_preserves_atomic_checkpoint() {
        let guard = TempDirGuard::new("test_ckpt_atomic_inj");
        let manager = CheckpointManager::new(guard.path()).expect("Create manager");
        let cfg = TransformerConfig::micro_config();

        let make_borrowed = |val: f32| {
            let mut weights = HashMap::new();
            weights.insert("token_embeddings".to_string(), vec![val, val + 1.0]);
            let mut m = HashMap::new();
            m.insert("token_embeddings".to_string(), vec![val * 0.1, val * 0.2]);
            let mut v = HashMap::new();
            v.insert("token_embeddings".to_string(), vec![val * 0.01, val * 0.02]);
            (weights, m, v)
        };

        let pre_commit_points = [
            SaveFailurePoint::AfterWriteTempBin,
            SaveFailurePoint::AfterRenameGenBin,
            SaveFailurePoint::AfterSyncGenBinDir,
            SaveFailurePoint::AfterWriteTempJson,
            SaveFailurePoint::AfterWriteTempManifest,
        ];

        // 1. Fresh directory failures before manifest/json rename must not publish a broken checkpoint
        //    and must clean up the fresh step directory completely.
        let (w_fresh, m_fresh, v_fresh) = make_borrowed(1.0);
        for point in pre_commit_points {
            let borrowed = BorrowedCheckpoint {
                version: 2,
                trainer: None,
                dataset_identity: None,
                dataset_path: None,
                worker_snapshot_hash: None,
                execution_plan_hash: None,
                worker: None,
                step: 5,
                epoch: 0,
                loss: 1.5,
                validation_loss: None,
                learning_rate: 1e-3,
                dataset_cursor: 16,
                config: &cfg,
                weights: &w_fresh,
                optimizer_m: &m_fresh,
                optimizer_v: &v_fresh,
                timestamp_utc: "2026-11-20T00:00:00Z",
                extensions: Default::default(),
            };
            let err = manager
                .save_borrowed_with_hook(&borrowed, |p| {
                    if p == point {
                        Err(CheckpointError::IoError(std::io::Error::other(format!(
                            "injected failure at {point:?}"
                        ))))
                    } else {
                        Ok(())
                    }
                })
                .expect_err("expected injected failure");
            assert!(err.to_string().contains("injected failure"));
            assert!(manager.latest().expect("latest").is_none());
            assert!(manager.list().expect("list").is_empty());
            assert!(
                !guard.path().join("step_00000005").exists(),
                "fresh step dir must be removed on pre-commit failure at {point:?}"
            );
        }

        // 2. Publish baseline step 10 with W1.
        let (w1, m1, v1) = make_borrowed(10.0);
        let ckpt_w1 = BorrowedCheckpoint {
            version: 2,
            trainer: None,
            dataset_identity: None,
            dataset_path: None,
            worker_snapshot_hash: None,
            execution_plan_hash: None,
            worker: None,
            step: 10,
            epoch: 1,
            loss: 2.0,
            validation_loss: None,
            learning_rate: 1e-3,
            dataset_cursor: 32,
            config: &cfg,
            weights: &w1,
            optimizer_m: &m1,
            optimizer_v: &v1,
            timestamp_utc: "2026-11-20T00:00:01Z",
            extensions: Default::default(),
        };
        manager.save_borrowed(&ckpt_w1).expect("save baseline W1");
        let step10_dir = guard.path().join("step_00000010");
        let w1_meta = CheckpointManager::load_metadata(&step10_dir).expect("meta W1");
        let w1_gen_file = w1_meta.tensors_file.expect("W1 tensors_file");

        // 3. Inject failures at every pre-commit point while overwriting step 10 with W2.
        //    W1 must remain intact, loadable, and hash/manifest-verified with zero leaked temps.
        let (w2, m2, v2) = make_borrowed(20.0);
        let ckpt_w2 = BorrowedCheckpoint {
            version: 2,
            trainer: None,
            dataset_identity: None,
            dataset_path: None,
            worker_snapshot_hash: None,
            execution_plan_hash: None,
            worker: None,
            step: 10,
            epoch: 1,
            loss: 1.0,
            validation_loss: None,
            learning_rate: 1e-3,
            dataset_cursor: 64,
            config: &cfg,
            weights: &w2,
            optimizer_m: &m2,
            optimizer_v: &v2,
            timestamp_utc: "2026-11-20T00:00:02Z",
            extensions: Default::default(),
        };
        for point in pre_commit_points {
            manager
                .save_borrowed_with_hook(&ckpt_w2, |p| {
                    if p == point {
                        Err(CheckpointError::IoError(std::io::Error::other("crash")))
                    } else {
                        Ok(())
                    }
                })
                .expect_err("expected pre-commit failure");

            let loaded = CheckpointManager::load(&step10_dir).expect("W1 must survive");
            assert_eq!(loaded.weights["token_embeddings"], vec![10.0, 11.0]);
            assert!((loaded.loss - 2.0).abs() < 1e-6);
            assert_eq!(loaded.dataset_cursor, 32);
            let meta = CheckpointManager::load_metadata(&step10_dir).expect("meta W1");
            assert_eq!(meta.tensors_file.as_deref(), Some(w1_gen_file.as_str()));
            let report = CheckpointManager::verify_integrity(&step10_dir).expect("verify W1");
            assert!(
                report.verified_ok,
                "W1 must remain verified after {point:?}"
            );
            let leftover_temps: Vec<String> = fs::read_dir(&step10_dir)
                .expect("read step dir")
                .flatten()
                .filter_map(|e| e.file_name().to_str().map(String::from))
                .filter(|n| n.ends_with(".tmp"))
                .collect();
            assert!(
                leftover_temps.is_empty(),
                "no .tmp files should remain after {point:?}, found {leftover_temps:?}"
            );
        }

        // 4. Failure after manifest rename leaves W2 published and valid.
        manager
            .save_borrowed_with_hook(&ckpt_w2, |p| {
                if p == SaveFailurePoint::AfterRenameManifest {
                    Err(CheckpointError::IoError(std::io::Error::other(
                        "crash post-commit",
                    )))
                } else {
                    Ok(())
                }
            })
            .expect_err("expected post-commit failure");
        let loaded_w2 = CheckpointManager::load(&step10_dir).expect("W2 must be committed");
        assert_eq!(loaded_w2.weights["token_embeddings"], vec![20.0, 21.0]);
        assert!((loaded_w2.loss - 1.0).abs() < 1e-6);
        assert_eq!(loaded_w2.dataset_cursor, 64);

        // 5. Subsequent clean save of step 10 GCs superseded generations.
        let (w3, m3, v3) = make_borrowed(30.0);
        let ckpt_w3 = BorrowedCheckpoint {
            version: 2,
            trainer: None,
            dataset_identity: None,
            dataset_path: None,
            worker_snapshot_hash: None,
            execution_plan_hash: None,
            worker: None,
            step: 10,
            epoch: 1,
            loss: 0.5,
            validation_loss: None,
            learning_rate: 1e-3,
            dataset_cursor: 96,
            config: &cfg,
            weights: &w3,
            optimizer_m: &m3,
            optimizer_v: &v3,
            timestamp_utc: "2026-11-20T00:00:03Z",
            extensions: Default::default(),
        };
        manager.save_borrowed(&ckpt_w3).expect("save clean W3");
        let zbin_files: Vec<String> = fs::read_dir(&step10_dir)
            .expect("read dir")
            .flatten()
            .filter_map(|e| e.file_name().to_str().map(String::from))
            .filter(|n| n.ends_with(".zbin") || n.ends_with(".tmp"))
            .collect();
        assert_eq!(zbin_files.len(), 1);
        let loaded_w3 = CheckpointManager::load(&step10_dir).expect("load W3");
        assert_eq!(loaded_w3.weights["token_embeddings"], vec![30.0, 31.0]);
    }

    #[test]
    fn legacy_monolithic_json_checkpoint_still_loads() {
        let guard = TempDirGuard::new("test_ckpt_legacy");
        let legacy_dir = guard.path().join("step_00000050");
        fs::create_dir_all(&legacy_dir).expect("Create legacy dir");

        let cfg = TransformerConfig::micro_config();
        let mut weights = HashMap::new();
        weights.insert("token_embeddings".into(), vec![0.25, -0.5, 0.75]);
        let mut optimizer_m = HashMap::new();
        optimizer_m.insert("token_embeddings".into(), vec![0.02, 0.04, 0.06]);
        let mut optimizer_v = HashMap::new();
        optimizer_v.insert("token_embeddings".into(), vec![0.002, 0.004, 0.006]);

        let ckpt = TrainingCheckpoint {
            resume: ResumeState::default(),
            step: 50,
            epoch: 2,
            loss: 1.125,
            validation_loss: Some(1.25),
            learning_rate: 0.00025,
            dataset_cursor: 2048,
            config: cfg,
            weights: weights.clone(),
            optimizer_m: optimizer_m.clone(),
            optimizer_v: optimizer_v.clone(),
            timestamp_utc: "2026-11-10T12:34:56Z".into(),
        };

        let json = serde_json::to_string_pretty(&ckpt).expect("Serialize legacy checkpoint");
        fs::write(legacy_dir.join(CHECKPOINT_JSON_FILENAME), json).expect("Write legacy JSON");

        let loaded = CheckpointManager::load(&legacy_dir).expect("Load legacy checkpoint");
        assert_eq!(loaded.step, 50);
        assert_eq!(loaded.epoch, 2);
        assert_eq!(loaded.dataset_cursor, 2048);
        assert_eq!(loaded.weights, weights);
        assert_eq!(loaded.optimizer_m, optimizer_m);
        assert_eq!(loaded.optimizer_v, optimizer_v);

        let meta = CheckpointManager::load_metadata(&legacy_dir).expect("Load legacy metadata");
        assert_eq!(meta.step, 50);
        assert!((meta.loss - 1.125).abs() < 1e-6);
        assert_eq!(meta.timestamp_utc, "2026-11-10T12:34:56Z");
        assert!(meta.tensors_file.is_none());

        let report =
            CheckpointManager::verify_integrity(&legacy_dir).expect("Verify legacy checkpoint");
        assert!(report.verified_ok);
    }

    #[test]
    fn verify_integrity_passes_for_valid_checkpoint_and_fails_on_single_flipped_tensor_byte() {
        let guard = TempDirGuard::new("test_ckpt_verify");
        let manager = CheckpointManager::new(guard.path()).expect("Create manager");

        let cfg = TransformerConfig::micro_config();
        let mut weights = HashMap::new();
        weights.insert("token_embeddings".into(), vec![0.1, -0.2, 0.3, 0.4]);

        let ckpt = TrainingCheckpoint {
            resume: ResumeState::default(),
            step: 7,
            epoch: 1,
            loss: 1.5,
            validation_loss: None,
            learning_rate: 1e-3,
            dataset_cursor: 16,
            config: cfg,
            weights,
            optimizer_m: HashMap::new(),
            optimizer_v: HashMap::new(),
            timestamp_utc: "2026-11-20T00:00:00Z".into(),
        };

        let saved_json = manager.save(&ckpt).expect("save checkpoint");
        let step_dir = saved_json.parent().expect("step dir").to_path_buf();

        let ok_report = CheckpointManager::verify_integrity(&step_dir).expect("verify intact");
        assert!(ok_report.verified_ok);
        assert_eq!(
            ok_report.expected_tensors_sha256,
            ok_report.actual_tensors_sha256
        );

        let tensors_path = step_dir.join(
            ok_report
                .tensors_file
                .as_deref()
                .expect("tensors file recorded"),
        );
        let mut raw = fs::read(&tensors_path).expect("read .zbin");
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        fs::write(&tensors_path, raw).expect("write tampered .zbin");

        let bad_report =
            CheckpointManager::verify_integrity(&step_dir).expect("verify tampered checkpoint");
        assert!(!bad_report.verified_ok);
        assert!(bad_report.verification_detail.contains("SHA-256 mismatch"));
        assert_ne!(
            bad_report.expected_tensors_sha256,
            bad_report.actual_tensors_sha256
        );
    }

    #[test]
    fn worker_file_streaming_save_matches_in_memory_and_roundtrips() {
        let guard = TempDirGuard::new("test_ckpt_worker_stream");
        let mem_dir = guard.path().join("in_memory");
        let file_dir = guard.path().join("from_file");
        let mem_mgr = CheckpointManager::new(&mem_dir).expect("mem manager");
        let file_mgr = CheckpointManager::new(&file_dir).expect("file manager");

        let cfg = TransformerConfig::micro_config();
        let model = crate::training::model::TransformerLm::new(cfg.clone());
        let borrowed_w = model.borrowed_weights();
        let owned_w = model.export_weights();

        let mut worker_weights = HashMap::new();
        worker_weights.insert("layer_1.mlp.w_up".into(), vec![0.5, -1.25, 2.0, 0.75]);
        let mut worker_m = HashMap::new();
        worker_m.insert("layer_1.mlp.w_up".into(), vec![0.01, -0.02, 0.03, 0.04]);
        let mut worker_v = HashMap::new();
        worker_v.insert("layer_1.mlp.w_up".into(), vec![0.001, 0.002, 0.003, 0.004]);

        let worker_snap = WorkerSnapshot {
            version: 2,
            step: 42,
            start_layer: 1,
            end_layer: 2,
            config: cfg.clone(),
            weights: worker_weights.clone(),
            optimizer_m: worker_m.clone(),
            optimizer_v: worker_v.clone(),
            trainer: crate::training::trainer::TrainerConfig::default(),
        };
        let encoded_snap = crate::training::distributed::encode_snapshot(&worker_snap)
            .expect("encode worker snap");
        let snap_hash =
            crate::training::distributed::hash_snapshot(&worker_snap).expect("hash worker snap");
        assert_eq!(
            snap_hash,
            format!("sha256:{:x}", Sha256::digest(&encoded_snap))
        );

        let snap_file = guard.path().join("worker_snap.zgs2");
        fs::write(&snap_file, &encoded_snap).expect("write worker snap file");

        let (hdr, extracted_weights) =
            crate::training::distributed::read_snapshot_header_and_weights_from_file(&snap_file)
                .expect("read header and weights from file");
        assert_eq!(hdr.version, 2);
        assert_eq!(hdr.step, 42);
        assert_eq!(hdr.start_layer, 1);
        assert_eq!(hdr.end_layer, 2);
        assert!(hdr.optimizer_m.is_empty());
        assert!(hdr.optimizer_v.is_empty());
        assert_eq!(extracted_weights, worker_weights);

        let empty_opt: HashMap<String, Vec<f32>> = HashMap::new();
        let ckpt_mem = BorrowedCheckpoint {
            version: 2,
            trainer: None,
            dataset_identity: Some("sha256:abc"),
            dataset_path: None,
            worker_snapshot_hash: Some(&snap_hash),
            execution_plan_hash: None,
            worker: Some(&worker_snap),
            step: 42,
            epoch: 1,
            loss: 1.25,
            validation_loss: Some(1.3),
            learning_rate: 1e-4,
            dataset_cursor: 1024,
            config: &cfg,
            weights: &owned_w,
            optimizer_m: &empty_opt,
            optimizer_v: &empty_opt,
            timestamp_utc: "2026-12-11T00:00:00Z",
            extensions: Default::default(),
        };
        let ckpt_file = BorrowedCheckpoint {
            version: 2,
            trainer: None,
            dataset_identity: Some("sha256:abc"),
            dataset_path: None,
            worker_snapshot_hash: Some(&snap_hash),
            execution_plan_hash: None,
            worker: None,
            step: 42,
            epoch: 1,
            loss: 1.25,
            validation_loss: Some(1.3),
            learning_rate: 1e-4,
            dataset_cursor: 1024,
            config: &cfg,
            weights: &borrowed_w,
            optimizer_m: &empty_opt,
            optimizer_v: &empty_opt,
            timestamp_utc: "2026-12-11T00:00:00Z",
            extensions: Default::default(),
        };

        let p_mem = mem_mgr.save_borrowed(&ckpt_mem).expect("save in-memory");
        let p_file = file_mgr
            .save_borrowed_with_worker_file(&ckpt_file, &snap_file)
            .expect("save from worker file");

        let meta_mem = CheckpointManager::load_metadata(&p_mem).expect("meta mem");
        let meta_file = CheckpointManager::load_metadata(&p_file).expect("meta file");
        assert!(meta_file.has_worker);
        assert_eq!(meta_mem.tensors_sha256, meta_file.tensors_sha256);

        let loaded = CheckpointManager::load(&p_file).expect("stream-load checkpoint");
        assert_eq!(loaded.step, 42);
        assert_eq!(loaded.weights, owned_w);
        let loaded_worker = loaded.resume.worker.expect("worker restored");
        assert_eq!(loaded_worker.step, 42);
        assert_eq!(loaded_worker.weights, worker_weights);
        assert_eq!(loaded_worker.optimizer_m, worker_m);
        assert_eq!(loaded_worker.optimizer_v, worker_v);

        let report = CheckpointManager::verify_integrity(&p_file).expect("verify integrity");
        assert!(report.verified_ok);
    }

    // -----------------------------------------------------------------------
    // Regression tests: manifest.sha256 verification
    // -----------------------------------------------------------------------

    #[test]
    fn manifest_detects_tampered_checkpoint_json_and_tensor_digest_mismatch() {
        let guard = TempDirGuard::new("test_ckpt_manifest_mismatch");
        let manager = CheckpointManager::new(guard.path()).expect("create manager");
        let ckpt = sample_checkpoint(12);
        let saved_json = manager.save(&ckpt).expect("save checkpoint");
        let step_dir = saved_json.parent().expect("step dir");

        // Sanity check intact checkpoint passes both load and verify_integrity.
        assert!(CheckpointManager::load(step_dir).is_ok());
        let ok_report = CheckpointManager::verify_integrity(step_dir).expect("verify intact");
        assert!(ok_report.verified_ok);
        assert!(ok_report.verification_detail.contains(MANIFEST_FILENAME));

        // 1. Tamper checkpoint.json (valid JSON, unchanged .zbin) without updating manifest.sha256.
        let original_json = fs::read(&saved_json).expect("read checkpoint.json");
        let mut json_val: serde_json::Value =
            serde_json::from_slice(&original_json).expect("parse json");
        json_val["step"] = serde_json::json!(999);
        fs::write(
            &saved_json,
            serde_json::to_vec(&json_val).expect("serialize tampered json"),
        )
        .expect("write tampered json");

        let err = CheckpointManager::load(step_dir)
            .expect_err("tampered checkpoint.json must fail manifest verification");
        assert!(
            matches!(err, CheckpointError::CorruptedCheckpoint(ref msg) if msg.contains("checksum mismatch")),
            "unexpected error: {err:?}"
        );
        let report = CheckpointManager::verify_integrity(step_dir).expect("verify tampered json");
        assert!(!report.verified_ok);
        assert!(
            report
                .verification_detail
                .contains("Manifest verification failed"),
            "unexpected detail: {}",
            report.verification_detail
        );

        // Restore checkpoint.json, then tamper tensor digest inside manifest.sha256.
        fs::write(&saved_json, &original_json).expect("restore checkpoint.json");
        let meta = CheckpointManager::load_metadata(step_dir).expect("meta");
        let tensors_name = meta.tensors_file.expect("tensors_file");
        let json_sha = format!("{:x}", Sha256::digest(&original_json));
        let bad_hex = "0".repeat(64);
        fs::write(
            step_dir.join(MANIFEST_FILENAME),
            format!("{json_sha}  {CHECKPOINT_JSON_FILENAME}\nsha256:{bad_hex}  {tensors_name}\n"),
        )
        .expect("write tampered manifest");

        let err = CheckpointManager::load(step_dir)
            .expect_err("mismatched tensor digest in manifest must fail load");
        assert!(
            matches!(err, CheckpointError::CorruptedCheckpoint(ref msg) if msg.contains("checksum mismatch")),
            "unexpected error: {err:?}"
        );
        let report =
            CheckpointManager::verify_integrity(step_dir).expect("verify tampered manifest");
        assert!(!report.verified_ok);
        assert!(report
            .verification_detail
            .contains("Manifest verification failed"));
    }

    #[test]
    fn manifest_rejects_missing_extra_duplicate_malformed_and_traversal_entries() {
        let guard = TempDirGuard::new("test_ckpt_manifest_entries");
        let manager = CheckpointManager::new(guard.path()).expect("create manager");
        let ckpt = sample_checkpoint(25);
        let saved_json = manager.save(&ckpt).expect("save checkpoint");
        let step_dir = saved_json.parent().expect("step dir");

        let json_bytes = fs::read(&saved_json).expect("read json");
        let json_sha = format!("{:x}", Sha256::digest(&json_bytes));
        let meta = CheckpointManager::load_metadata(step_dir).expect("meta");
        let tensors_name = meta.tensors_file.expect("tensors_file");
        let tensors_sha = meta.tensors_sha256.expect("tensors_sha256");
        let valid_hex = "a".repeat(64);

        let bad_manifests = [
            ("empty manifest", String::new()),
            (
                "missing checkpoint.json",
                format!("{tensors_sha}  {tensors_name}\n"),
            ),
            (
                "missing tensor entry",
                format!("{json_sha}  {CHECKPOINT_JSON_FILENAME}\n"),
            ),
            (
                "extra unexpected entry",
                format!(
                    "{json_sha}  {CHECKPOINT_JSON_FILENAME}\n{tensors_sha}  {tensors_name}\n{valid_hex}  rogue.zbin\n"
                ),
            ),
            (
                "duplicate checkpoint.json",
                format!(
                    "{json_sha}  {CHECKPOINT_JSON_FILENAME}\n{json_sha}  {CHECKPOINT_JSON_FILENAME}\n{tensors_sha}  {tensors_name}\n"
                ),
            ),
            (
                "malformed digest",
                format!("not_a_sha  {CHECKPOINT_JSON_FILENAME}\n{tensors_sha}  {tensors_name}\n"),
            ),
            (
                "path traversal in manifest",
                format!(
                    "{json_sha}  {CHECKPOINT_JSON_FILENAME}\n{tensors_sha}  {tensors_name}\n{valid_hex}  ../evil.zbin\n"
                ),
            ),
            (
                "blank line inside manifest",
                format!(
                    "{json_sha}  {CHECKPOINT_JSON_FILENAME}\n\n{tensors_sha}  {tensors_name}\n"
                ),
            ),
            ("unparseable line", "just_one_token\n".to_string()),
        ];

        for (label, content) in bad_manifests {
            fs::write(step_dir.join(MANIFEST_FILENAME), &content).expect("write bad manifest");
            let err =
                CheckpointManager::load(step_dir).expect_err(&format!("load must reject {label}"));
            assert!(
                matches!(err, CheckpointError::CorruptedCheckpoint(_)),
                "{label}: expected CorruptedCheckpoint, got {err:?}"
            );
            let report = CheckpointManager::verify_integrity(step_dir)
                .expect("verify_integrity should report violation");
            assert!(
                !report.verified_ok,
                "{label}: verify_integrity must report verified_ok=false"
            );
        }

        // Case-insensitive hex and optional sha256: prefix on both lines remain accepted.
        let tensors_hex_upper = tensors_sha
            .strip_prefix("sha256:")
            .expect("prefix")
            .to_ascii_uppercase();
        fs::write(
            step_dir.join(MANIFEST_FILENAME),
            format!(
                "sha256:{}  {CHECKPOINT_JSON_FILENAME}\n{}  {tensors_name}\n",
                json_sha.to_ascii_uppercase(),
                tensors_hex_upper
            ),
        )
        .expect("write compatible manifest");
        assert!(CheckpointManager::load(step_dir).is_ok());
        assert!(
            CheckpointManager::verify_integrity(step_dir)
                .expect("verify compatible")
                .verified_ok
        );
    }

    #[test]
    fn manifest_on_legacy_inline_json_verified_when_present() {
        let guard = TempDirGuard::new("test_ckpt_legacy_manifest");
        let step_dir = guard.path().join("step_00000033");
        fs::create_dir_all(&step_dir).expect("create step dir");

        let ckpt = sample_checkpoint(33);
        let json_bytes = serde_json::to_vec_pretty(&ckpt).expect("serialize legacy");
        fs::write(step_dir.join(CHECKPOINT_JSON_FILENAME), &json_bytes).expect("write json");
        let json_sha = format!("{:x}", Sha256::digest(&json_bytes));

        // Valid single-entry manifest passes.
        fs::write(
            step_dir.join(MANIFEST_FILENAME),
            format!("{json_sha}  {CHECKPOINT_JSON_FILENAME}\n"),
        )
        .expect("write manifest");
        assert!(CheckpointManager::load(&step_dir).is_ok());
        assert!(
            CheckpointManager::verify_integrity(&step_dir)
                .expect("verify")
                .verified_ok
        );

        // Extra entry on legacy inline JSON checkpoint is rejected.
        fs::write(
            step_dir.join(MANIFEST_FILENAME),
            format!(
                "{json_sha}  {CHECKPOINT_JSON_FILENAME}\n{}  unexpected.zbin\n",
                "b".repeat(64)
            ),
        )
        .expect("write extra manifest");
        assert!(matches!(
            CheckpointManager::load(&step_dir),
            Err(CheckpointError::CorruptedCheckpoint(_))
        ));
        assert!(
            !CheckpointManager::verify_integrity(&step_dir)
                .expect("verify")
                .verified_ok
        );
    }

    // -----------------------------------------------------------------------
    // Regression tests: symlink escape containment
    // -----------------------------------------------------------------------

    #[cfg(unix)]
    #[test]
    fn symlink_escape_in_tensors_file_or_manifest_is_rejected() {
        use std::os::unix::fs::symlink;

        let guard = TempDirGuard::new("test_ckpt_symlink_escape");
        let outside_file = guard.path().join("outside.zbin");
        let mut weights = HashMap::new();
        weights.insert("w".into(), vec![1.0, 2.0]);
        let empty = HashMap::new();
        let valid_zbin = build_valid_zbin(&weights, &empty, &empty);
        fs::write(&outside_file, &valid_zbin).expect("write outside zbin");
        let zbin_sha = format!("sha256:{:x}", Sha256::digest(&valid_zbin));

        let step_dir = guard.path().join("step_00000001");
        fs::create_dir_all(&step_dir).expect("create step dir");
        symlink(&outside_file, step_dir.join("tensors-escape.zbin")).expect("create symlink");
        let json_val = serde_json::json!({
            "resume": ResumeState::default(),
            "step": 1,
            "epoch": 0,
            "loss": 1.0,
            "validation_loss": null,
            "learning_rate": 0.001,
            "dataset_cursor": 0,
            "config": TransformerConfig::micro_config(),
            "has_worker": false,
            "tensors_file": "tensors-escape.zbin",
            "tensors_sha256": zbin_sha,
            "timestamp_utc": "2026-12-13T00:00:00Z",
        });
        fs::write(
            step_dir.join(CHECKPOINT_JSON_FILENAME),
            serde_json::to_vec(&json_val).expect("serialize"),
        )
        .expect("write json");

        let err = CheckpointManager::load(&step_dir).expect_err("symlink escape must fail load");
        assert!(
            matches!(err, CheckpointError::CorruptedCheckpoint(ref m) if m.contains("escapes")),
            "unexpected error: {err:?}"
        );
        let report = CheckpointManager::verify_integrity(&step_dir).expect("verify symlink escape");
        assert!(!report.verified_ok);
        assert!(report.verification_detail.contains("escapes"));

        // Also test symlinked manifest.sha256 escaping checkpoint directory.
        let step_dir_2 = guard.path().join("step_00000002");
        let manager = CheckpointManager::new(guard.path()).expect("mgr");
        let ckpt = sample_checkpoint(2);
        manager.save(&ckpt).expect("save step 2");
        let real_manifest =
            fs::read_to_string(step_dir_2.join(MANIFEST_FILENAME)).expect("read step 2 manifest");
        let outside_manifest = guard.path().join("outside_manifest.sha256");
        fs::write(&outside_manifest, real_manifest).expect("write outside manifest");
        fs::remove_file(step_dir_2.join(MANIFEST_FILENAME)).expect("remove manifest");
        symlink(&outside_manifest, step_dir_2.join(MANIFEST_FILENAME))
            .expect("symlink outside manifest");

        let err = CheckpointManager::load(&step_dir_2)
            .expect_err("escaping manifest symlink must fail load");
        assert!(
            matches!(err, CheckpointError::CorruptedCheckpoint(ref m) if m.contains("escapes"))
        );
        assert!(
            !CheckpointManager::verify_integrity(&step_dir_2)
                .expect("verify")
                .verified_ok
        );
    }

    // -----------------------------------------------------------------------
    // Regression tests: truncated & structurally corrupted `.zbin` payloads
    // -----------------------------------------------------------------------

    #[test]
    fn zbin_structural_corruptions_rejected_even_with_valid_checksums() {
        let guard = TempDirGuard::new("test_ckpt_zbin_corrupt");
        let mut weights = HashMap::new();
        weights.insert("w".into(), vec![1.0, 2.0]);
        let empty = HashMap::new();
        let valid_zbin = build_valid_zbin(&weights, &empty, &empty);

        // 1. Wrong magic / unknown format version (e.g. ZCKP9999)
        let mut wrong_magic = valid_zbin.clone();
        wrong_magic[..8].copy_from_slice(b"ZCKP9999");

        // 2. Truncated header (< 8 bytes)
        let short_header = b"ZCKP".to_vec();

        // 3. Impossible tensor count (off-by-one boundary: count=1 with only 11 remaining bytes)
        let mut impossible_count = Vec::new();
        impossible_count.extend_from_slice(ZCKP_MAGIC);
        impossible_count.extend_from_slice(&1u32.to_le_bytes());
        impossible_count.extend_from_slice(&[0u8; 11]);

        // 4. Huge u32::MAX tensor count
        let mut huge_count = Vec::new();
        huge_count.extend_from_slice(ZCKP_MAGIC);
        huge_count.extend_from_slice(&u32::MAX.to_le_bytes());
        huge_count.extend_from_slice(&[0u8; 16]);

        // 5. elem_count * 4 u64 overflow
        let mut elem_overflow = Vec::new();
        elem_overflow.extend_from_slice(ZCKP_MAGIC);
        elem_overflow.extend_from_slice(&1u32.to_le_bytes()); // count
        elem_overflow.extend_from_slice(&1u32.to_le_bytes()); // name_len
        elem_overflow.push(b'w');
        elem_overflow.extend_from_slice(&(u64::MAX / 2).to_le_bytes()); // overflows * 4

        // 6. Truncated float payload (claims 10 floats, provides 3 bytes)
        let mut truncated_floats = Vec::new();
        truncated_floats.extend_from_slice(ZCKP_MAGIC);
        truncated_floats.extend_from_slice(&1u32.to_le_bytes());
        truncated_floats.extend_from_slice(&1u32.to_le_bytes());
        truncated_floats.push(b'w');
        truncated_floats.extend_from_slice(&10u64.to_le_bytes());
        truncated_floats.extend_from_slice(&[0u8; 3]);

        // 7. Invalid UTF-8 tensor name
        let mut bad_utf8 = Vec::new();
        bad_utf8.extend_from_slice(ZCKP_MAGIC);
        bad_utf8.extend_from_slice(&1u32.to_le_bytes());
        bad_utf8.extend_from_slice(&2u32.to_le_bytes());
        bad_utf8.extend_from_slice(&[0xff, 0xfe]);
        bad_utf8.extend_from_slice(&0u64.to_le_bytes());
        bad_utf8.extend_from_slice(&0u32.to_le_bytes());
        bad_utf8.extend_from_slice(&0u32.to_le_bytes());
        bad_utf8.push(0u8);

        // 8. Empty tensor name
        let mut empty_name = Vec::new();
        empty_name.extend_from_slice(ZCKP_MAGIC);
        empty_name.extend_from_slice(&1u32.to_le_bytes());
        empty_name.extend_from_slice(&0u32.to_le_bytes());
        empty_name.extend_from_slice(&0u64.to_le_bytes());
        empty_name.extend_from_slice(&0u32.to_le_bytes());
        empty_name.extend_from_slice(&0u32.to_le_bytes());
        empty_name.push(0u8);

        // 9. Duplicate tensor key in the same map
        let mut duplicate_key = Vec::new();
        duplicate_key.extend_from_slice(ZCKP_MAGIC);
        duplicate_key.extend_from_slice(&2u32.to_le_bytes());
        for val in [1.0f32, 2.0f32] {
            duplicate_key.extend_from_slice(&1u32.to_le_bytes());
            duplicate_key.push(b'w');
            duplicate_key.extend_from_slice(&1u64.to_le_bytes());
            duplicate_key.extend_from_slice(&val.to_le_bytes());
        }
        duplicate_key.extend_from_slice(&0u32.to_le_bytes());
        duplicate_key.extend_from_slice(&0u32.to_le_bytes());
        duplicate_key.push(0u8);

        // 10. Invalid worker flag byte (2u8)
        let mut bad_worker_flag = valid_zbin.clone();
        *bad_worker_flag.last_mut().expect("non-empty") = 2u8;

        // 11. Truncated worker payload (has_worker=1, worker_len=100, 4 bytes present)
        let mut truncated_worker = valid_zbin[..valid_zbin.len() - 1].to_vec();
        truncated_worker.push(1u8);
        truncated_worker.extend_from_slice(&100u64.to_le_bytes());
        truncated_worker.extend_from_slice(b"ZGS2");

        // 12. Unexpected trailing bytes
        let mut trailing_bytes = valid_zbin.clone();
        trailing_bytes.extend_from_slice(&[0xde, 0xad]);

        let cases: &[(&str, Vec<u8>, bool)] = &[
            ("wrong_magic", wrong_magic, false),
            ("short_header", short_header, false),
            ("impossible_count", impossible_count, false),
            ("huge_count", huge_count, false),
            ("elem_overflow", elem_overflow, false),
            ("truncated_floats", truncated_floats, false),
            ("bad_utf8", bad_utf8, false),
            ("empty_name", empty_name, false),
            ("duplicate_key", duplicate_key, false),
            ("bad_worker_flag", bad_worker_flag, false),
            ("truncated_worker", truncated_worker, true),
            ("trailing_bytes", trailing_bytes, false),
            // 13. Metadata declares has_worker=true while binary payload says 0
            ("missing_declared_worker", valid_zbin.clone(), true),
        ];

        for (name, bytes, has_worker) in cases {
            let dir = guard.path().join(format!("case_{name}"));
            write_signed_binary_fixture(&dir, "tensors-test.zbin", bytes, *has_worker);

            let err = match CheckpointManager::load(&dir) {
                Err(e) => e,
                Ok(_) => panic!("load must reject zbin case '{name}'"),
            };
            assert!(
                matches!(err, CheckpointError::CorruptedCheckpoint(_)),
                "case '{name}': expected CorruptedCheckpoint, got {err:?}"
            );

            let report = CheckpointManager::verify_integrity(&dir)
                .unwrap_or_else(|e| panic!("verify_integrity should report case '{name}': {e:?}"));
            assert!(
                !report.verified_ok,
                "case '{name}': verify_integrity must set verified_ok=false (detail: {})",
                report.verification_detail
            );
        }
    }

    // -----------------------------------------------------------------------
    // Regression tests: corrupted checkpoint.json, invalid metadata/shapes/dtypes
    // -----------------------------------------------------------------------

    #[test]
    fn corrupted_checkpoint_json_and_invalid_dtypes_are_rejected() {
        let guard = TempDirGuard::new("test_ckpt_bad_json");

        // 1. Truncated JSON
        let trunc_dir = guard.path().join("trunc");
        fs::create_dir_all(&trunc_dir).expect("mkdir");
        fs::write(trunc_dir.join(CHECKPOINT_JSON_FILENAME), b"{\"step\": 1,").expect("write trunc");
        assert!(matches!(
            CheckpointManager::load(&trunc_dir),
            Err(CheckpointError::SerializationError(_))
        ));

        // 2. Wrong JSON field dtypes (tested individually so each field's deserialization error is exercised)
        let bad_dtype_cases = [
            (
                "step_string",
                serde_json::json!({
                    "step": "not_an_integer",
                    "epoch": 1,
                    "loss": 1.0,
                    "learning_rate": 0.001,
                    "dataset_cursor": 0,
                    "config": TransformerConfig::micro_config(),
                    "weights": { "w": [1.0, 2.0] },
                    "timestamp_utc": "2026-12-13T00:00:00Z",
                }),
            ),
            (
                "loss_nan_string",
                serde_json::json!({
                    "step": 1,
                    "epoch": 1,
                    "loss": "NaN",
                    "learning_rate": 0.001,
                    "dataset_cursor": 0,
                    "config": TransformerConfig::micro_config(),
                    "weights": { "w": [1.0, 2.0] },
                    "timestamp_utc": "2026-12-13T00:00:00Z",
                }),
            ),
            (
                "weights_string_elements",
                serde_json::json!({
                    "step": 1,
                    "epoch": 1,
                    "loss": 1.0,
                    "learning_rate": 0.001,
                    "dataset_cursor": 0,
                    "config": TransformerConfig::micro_config(),
                    "weights": { "w": ["not_a_float"] },
                    "timestamp_utc": "2026-12-13T00:00:00Z",
                }),
            ),
        ];
        for (label, bad_dtype_json) in bad_dtype_cases {
            let bad_dtype_dir = guard.path().join(format!("bad_dtype_{label}"));
            fs::create_dir_all(&bad_dtype_dir).expect("mkdir");
            fs::write(
                bad_dtype_dir.join(CHECKPOINT_JSON_FILENAME),
                serde_json::to_vec(&bad_dtype_json).expect("serialize"),
            )
            .expect("write bad dtype json");
            assert!(
                matches!(
                    CheckpointManager::load(&bad_dtype_dir),
                    Err(CheckpointError::SerializationError(_))
                ),
                "bad dtype case '{label}' must fail with SerializationError"
            );
        }

        // 3. Trailing non-whitespace garbage after valid JSON object
        let trailing_dir = guard.path().join("trailing_json");
        fs::create_dir_all(&trailing_dir).expect("mkdir");
        let mut raw = serde_json::to_vec(&sample_checkpoint(1)).expect("serialize");
        raw.extend_from_slice(b"TRAILING_CORRUPTION");
        fs::write(trailing_dir.join(CHECKPOINT_JSON_FILENAME), raw).expect("write trailing");
        assert!(matches!(
            CheckpointManager::load(&trailing_dir),
            Err(CheckpointError::SerializationError(_) | CheckpointError::CorruptedCheckpoint(_))
        ));

        // 4. Missing tensors_sha256 when tensors_file is specified
        let missing_sha_dir = guard.path().join("missing_sha");
        fs::create_dir_all(&missing_sha_dir).expect("mkdir");
        let empty = HashMap::new();
        fs::write(
            missing_sha_dir.join("tensors.zbin"),
            build_valid_zbin(&empty, &empty, &empty),
        )
        .expect("write zbin");
        let missing_sha_json = serde_json::json!({
            "step": 1,
            "epoch": 0,
            "loss": 1.0,
            "learning_rate": 0.001,
            "dataset_cursor": 0,
            "config": TransformerConfig::micro_config(),
            "tensors_file": "tensors.zbin",
            "timestamp_utc": "2026-12-13T00:00:00Z",
        });
        fs::write(
            missing_sha_dir.join(CHECKPOINT_JSON_FILENAME),
            serde_json::to_vec(&missing_sha_json).expect("serialize"),
        )
        .expect("write json");
        assert!(matches!(
            CheckpointManager::load(&missing_sha_dir),
            Err(CheckpointError::CorruptedCheckpoint(_))
        ));
        assert!(
            !CheckpointManager::verify_integrity(&missing_sha_dir)
                .expect("verify")
                .verified_ok
        );

        // 5. Inconsistent tensors_sha256 without tensors_file
        let orphan_sha_dir = guard.path().join("orphan_sha");
        fs::create_dir_all(&orphan_sha_dir).expect("mkdir");
        let orphan_sha_json = serde_json::json!({
            "step": 1,
            "epoch": 0,
            "loss": 1.0,
            "learning_rate": 0.001,
            "dataset_cursor": 0,
            "config": TransformerConfig::micro_config(),
            "tensors_sha256": format!("sha256:{}", "a".repeat(64)),
            "timestamp_utc": "2026-12-13T00:00:00Z",
        });
        fs::write(
            orphan_sha_dir.join(CHECKPOINT_JSON_FILENAME),
            serde_json::to_vec(&orphan_sha_json).expect("serialize"),
        )
        .expect("write json");
        assert!(matches!(
            CheckpointManager::load(&orphan_sha_dir),
            Err(CheckpointError::CorruptedCheckpoint(_))
        ));
        assert!(
            !CheckpointManager::verify_integrity(&orphan_sha_dir)
                .expect("verify")
                .verified_ok
        );

        // 6. Missing .zbin sidecar file referenced by checkpoint.json
        let missing_bin_dir = guard.path().join("missing_bin");
        fs::create_dir_all(&missing_bin_dir).expect("mkdir");
        let missing_bin_json = serde_json::json!({
            "step": 1,
            "epoch": 0,
            "loss": 1.0,
            "learning_rate": 0.001,
            "dataset_cursor": 0,
            "config": TransformerConfig::micro_config(),
            "tensors_file": "tensors-missing.zbin",
            "tensors_sha256": format!("sha256:{}", "a".repeat(64)),
            "timestamp_utc": "2026-12-13T00:00:00Z",
        });
        fs::write(
            missing_bin_dir.join(CHECKPOINT_JSON_FILENAME),
            serde_json::to_vec(&missing_bin_json).expect("serialize"),
        )
        .expect("write json");
        assert!(matches!(
            CheckpointManager::load(&missing_bin_dir),
            Err(CheckpointError::CorruptedCheckpoint(_))
        ));
        assert!(
            !CheckpointManager::verify_integrity(&missing_bin_dir)
                .expect("verify")
                .verified_ok
        );
    }

    #[test]
    fn invalid_config_metadata_and_tensor_shapes_fail_cleanly_without_panicking() {
        let guard = TempDirGuard::new("test_ckpt_invalid_meta");

        let mut zero_heads = TransformerConfig::micro_config();
        zero_heads.num_heads = 0;

        let mut odd_head_dim = TransformerConfig::micro_config();
        odd_head_dim.d_model = 6;
        odd_head_dim.num_heads = 2;
        odd_head_dim.num_kv_heads = 2;

        let mut gqa_mismatch = TransformerConfig::micro_config();
        gqa_mismatch.num_kv_heads = 1;

        let mut overflow_cfg = TransformerConfig::micro_config();
        overflow_cfg.vocab_size = usize::MAX;

        let mut bad_rope = TransformerConfig::micro_config();
        bad_rope.rope_theta = -1.0;

        for (label, cfg) in [
            ("zero_heads", zero_heads),
            ("odd_head_dim", odd_head_dim),
            ("gqa_mismatch", gqa_mismatch),
            ("overflow_params", overflow_cfg),
            ("negative_rope", bad_rope),
        ] {
            let dir = guard.path().join(format!("cfg_{label}"));
            fs::create_dir_all(&dir).expect("mkdir");
            let mut ckpt = sample_checkpoint(1);
            ckpt.config = cfg;
            fs::write(
                dir.join(CHECKPOINT_JSON_FILENAME),
                serde_json::to_vec(&ckpt).expect("serialize"),
            )
            .expect("write json");

            assert!(
                matches!(
                    CheckpointManager::load(&dir),
                    Err(CheckpointError::CorruptedCheckpoint(_))
                ),
                "{label}: load must reject invalid config without panicking"
            );
            assert!(
                matches!(
                    CheckpointManager::load_metadata(&dir),
                    Err(CheckpointError::CorruptedCheckpoint(_))
                ),
                "{label}: load_metadata must reject invalid config without panicking"
            );
            assert!(
                matches!(
                    CheckpointManager::verify_integrity(&dir),
                    Err(CheckpointError::CorruptedCheckpoint(_))
                ),
                "{label}: verify_integrity must reject invalid config without panicking"
            );
        }

        // Negative learning_rate rejected.
        let neg_lr_dir = guard.path().join("neg_lr");
        fs::create_dir_all(&neg_lr_dir).expect("mkdir");
        let mut neg_lr_ckpt = sample_checkpoint(2);
        neg_lr_ckpt.learning_rate = -1e-4;
        fs::write(
            neg_lr_dir.join(CHECKPOINT_JSON_FILENAME),
            serde_json::to_vec(&neg_lr_ckpt).expect("serialize"),
        )
        .expect("write json");
        assert!(matches!(
            CheckpointManager::load(&neg_lr_dir),
            Err(CheckpointError::CorruptedCheckpoint(_))
        ));

        // Shape mismatch between weights and optimizer_m rejected.
        let shape_dir = guard.path().join("shape_mismatch");
        let mut weights = HashMap::new();
        weights.insert("token_embeddings".into(), vec![1.0, 2.0, 3.0]);
        let mut bad_m = HashMap::new();
        bad_m.insert("token_embeddings".into(), vec![0.1, 0.2]); // length 2 != 3
        let empty = HashMap::new();
        let zbin = build_valid_zbin(&weights, &bad_m, &empty);
        write_signed_binary_fixture(&shape_dir, "tensors-shape.zbin", &zbin, false);
        let err = CheckpointManager::load(&shape_dir)
            .expect_err("weights/optimizer_m shape mismatch must fail");
        assert!(
            matches!(err, CheckpointError::CorruptedCheckpoint(ref m) if m.contains("shape mismatch")),
            "unexpected error: {err:?}"
        );

        // Invalid worker layer range (start_layer > end_layer) rejected.
        let worker_dir = guard.path().join("bad_worker_range");
        fs::create_dir_all(&worker_dir).expect("mkdir");
        let mut worker_ckpt = sample_checkpoint(3);
        worker_ckpt.resume.worker = Some(WorkerSnapshot {
            version: 2,
            step: 3,
            start_layer: 2,
            end_layer: 1,
            config: TransformerConfig::micro_config(),
            weights: HashMap::new(),
            optimizer_m: HashMap::new(),
            optimizer_v: HashMap::new(),
            trainer: crate::training::trainer::TrainerConfig::default(),
        });
        fs::write(
            worker_dir.join(CHECKPOINT_JSON_FILENAME),
            serde_json::to_vec(&worker_ckpt).expect("serialize"),
        )
        .expect("write json");
        assert!(matches!(
            CheckpointManager::load(&worker_dir),
            Err(CheckpointError::CorruptedCheckpoint(ref m)) if m.contains("layer range")
        ));
    }

    // -----------------------------------------------------------------------
    // Regression tests: backwards-compatible older metadata & path resolution
    // -----------------------------------------------------------------------

    #[test]
    fn backwards_compatible_minimal_older_checkpoint_json_deserializes() {
        let guard = TempDirGuard::new("test_ckpt_minimal_legacy");
        let step_dir = guard.path().join("step_00000009");
        fs::create_dir_all(&step_dir).expect("mkdir");

        // Omit every #[serde(default)] field (`resume`, `validation_loss`, `has_worker`,
        // `tensors_file`, `tensors_sha256`, `optimizer_m`, `optimizer_v`).
        let older_json = serde_json::json!({
            "step": 9,
            "epoch": 1,
            "loss": 2.25,
            "learning_rate": 0.0005,
            "dataset_cursor": 512,
            "config": TransformerConfig::micro_config(),
            "weights": {
                "token_embeddings": [0.5, -0.5, 1.0]
            },
            "timestamp_utc": "2026-01-01T00:00:00Z"
        });
        fs::write(
            step_dir.join(CHECKPOINT_JSON_FILENAME),
            format!(
                "{}\n",
                serde_json::to_string(&older_json).expect("serialize")
            ),
        )
        .expect("write older json");

        let meta = CheckpointManager::load_metadata(&step_dir).expect("load older metadata");
        assert_eq!(meta.step, 9);
        assert_eq!(meta.version, 0);
        assert!(meta.validation_loss.is_none());
        assert!(meta.dataset_path.is_none());
        assert!(meta.worker_snapshot_hash.is_none());
        assert!(meta.execution_plan_hash.is_none());
        assert!(!meta.has_worker);
        assert!(meta.tensors_file.is_none());

        let loaded = CheckpointManager::load(&step_dir).expect("load older checkpoint");
        assert_eq!(loaded.step, 9);
        assert_eq!(loaded.weights["token_embeddings"], vec![0.5, -0.5, 1.0]);
        assert!(loaded.optimizer_m.is_empty());
        assert!(loaded.optimizer_v.is_empty());
        assert!(loaded.resume.worker.is_none());
    }

    #[test]
    fn path_resolution_supports_zbin_file_and_numeric_step_ordering_past_8_digits() {
        let guard = TempDirGuard::new("test_ckpt_resolve");
        let manager = CheckpointManager::new(guard.path()).expect("create manager");

        // Save step 99_999_999 and step 100_000_000 (9 digits vs 8 digits).
        let ckpt_a = sample_checkpoint(99_999_999);
        let ckpt_b = sample_checkpoint(100_000_000);
        let saved_a = manager.save(&ckpt_a).expect("save step A");
        let saved_b = manager.save(&ckpt_b).expect("save step B");

        // Resolving root directory must pick numeric step 100_000_000, not lexicographical 99_999_999.
        let resolved_root =
            CheckpointManager::resolve_checkpoint_file(guard.path()).expect("resolve root");
        assert_eq!(resolved_root, saved_b);

        // Listing must be in ascending numeric order.
        let listed = manager.list().expect("list");
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0], saved_a.parent().expect("parent a"));
        assert_eq!(listed[1], saved_b.parent().expect("parent b"));

        // Passing the .zbin sidecar path directly resolves to checkpoint.json and loads cleanly.
        let meta_b = CheckpointManager::load_metadata(&saved_b).expect("meta b");
        let zbin_b = saved_b
            .parent()
            .expect("parent b")
            .join(meta_b.tensors_file.expect("zbin name"));
        let loaded_via_zbin = CheckpointManager::load(&zbin_b).expect("load by passing .zbin path");
        assert_eq!(loaded_via_zbin.step, 100_000_000);

        // Non-existent path returns NotFound.
        assert!(matches!(
            CheckpointManager::load(guard.path().join("does_not_exist")),
            Err(CheckpointError::NotFound(_))
        ));
    }

    #[test]
    fn missing_worker_file_aborts_before_creating_empty_step_directory() {
        let guard = TempDirGuard::new("test_ckpt_missing_worker_file");
        let manager = CheckpointManager::new(guard.path()).expect("create manager");
        let cfg = TransformerConfig::micro_config();
        let empty: HashMap<String, Vec<f32>> = HashMap::new();
        let borrowed = BorrowedCheckpoint {
            version: 2,
            trainer: None,
            dataset_identity: None,
            dataset_path: None,
            worker_snapshot_hash: None,
            execution_plan_hash: None,
            worker: None,
            step: 77,
            epoch: 0,
            loss: 1.0,
            validation_loss: None,
            learning_rate: 1e-3,
            dataset_cursor: 0,
            config: &cfg,
            weights: &empty,
            optimizer_m: &empty,
            optimizer_v: &empty,
            timestamp_utc: "2026-12-13T00:00:00Z",
            extensions: Default::default(),
        };
        let missing_worker = guard.path().join("nonexistent.zgs2");
        let err = manager
            .save_borrowed_with_worker_file(&borrowed, &missing_worker)
            .expect_err("missing worker file must fail");
        assert!(matches!(err, CheckpointError::IoError(_)));
        assert!(
            !guard.path().join("step_00000077").exists(),
            "failed pre-flight save must not leave empty step directory"
        );
    }

    #[test]
    fn worker_snapshot_hash_without_embedded_worker_passes_load_and_verify_integrity() {
        let guard = TempDirGuard::new("test_ckpt_worker_hash_no_worker");
        let manager = CheckpointManager::new(guard.path()).expect("create manager");
        let mut ckpt = sample_checkpoint(19);
        ckpt.resume.version = 2;
        ckpt.resume.worker_snapshot_hash = Some(format!("sha256:{}", "c".repeat(64)));
        ckpt.resume.worker = None;

        let saved_json = manager.save(&ckpt).expect("save checkpoint");
        let loaded = CheckpointManager::load(&saved_json).expect("load checkpoint");
        assert!(loaded.resume.worker.is_none());
        assert_eq!(
            loaded.resume.worker_snapshot_hash,
            ckpt.resume.worker_snapshot_hash
        );

        let report = CheckpointManager::verify_integrity(&saved_json)
            .expect("verify_integrity should succeed");
        assert!(
            report.verified_ok,
            "verify_integrity must agree with load() when worker_snapshot_hash is set without embedded worker (detail: {})",
            report.verification_detail
        );
        assert!(report.has_worker);
    }

    #[test]
    fn bare_relative_parent_path_normalizes_to_current_dir_for_containment() {
        // Bare relative filenames have Path::parent() == Some(""), which must normalize to ".".
        assert_eq!(
            checkpoint_parent_dir(Path::new("checkpoint.json")).expect("bare json parent"),
            Path::new(".")
        );
        assert_eq!(
            checkpoint_parent_dir(Path::new("tensors.zbin")).expect("bare zbin parent"),
            Path::new(".")
        );
        assert_eq!(
            checkpoint_parent_dir(Path::new("/tmp/step_00000001/checkpoint.json"))
                .expect("abs parent"),
            Path::new("/tmp/step_00000001")
        );

        // Defensively passing Path::new("") into resolve_contained_child_file must canonicalize
        // "." rather than failing fs::canonicalize("") with IoError(NotFound).
        let missing_err = resolve_contained_child_file(
            Path::new(""),
            "definitely_missing_zigma_ckpt_test.zbin",
            "tensor sidecar",
        )
        .expect_err("missing child in normalized CWD must return CorruptedCheckpoint");
        assert!(
            matches!(missing_err, CheckpointError::CorruptedCheckpoint(ref m) if m.contains("missing or unreadable")),
            "expected CorruptedCheckpoint from child lookup, got {missing_err:?}"
        );

        // If Cargo.toml exists in CWD (true during cargo test), verify containment succeeds
        // with empty parent path and still rejects parent traversal.
        if Path::new("Cargo.toml").is_file() {
            let resolved = resolve_contained_child_file(Path::new(""), "Cargo.toml", "test file")
                .expect("Cargo.toml in CWD should resolve with normalized empty parent");
            let canon_cwd = fs::canonicalize(Path::new(".")).expect("canon cwd");
            assert_eq!(resolved.parent(), Some(canon_cwd.as_path()));
        }
        assert!(matches!(
            resolve_contained_child_file(Path::new(""), "../Cargo.toml", "test file"),
            Err(CheckpointError::CorruptedCheckpoint(_))
        ));
    }
}
