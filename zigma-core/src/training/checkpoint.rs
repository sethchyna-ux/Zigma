use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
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

    #[error("Insufficient disk space to persist checkpoint: required {required_bytes} bytes, available {available_bytes} bytes")]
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
}

const ZCKP_MAGIC: &[u8; 8] = b"ZCKP0001";
const COMPACT_METADATA_MAX_BYTES: u64 = 512 * 1024;
const CHECKPOINT_IO_BUF_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
pub(crate) enum SaveFailurePoint {
    AfterWriteTempBin,
    AfterRenameGenBin,
    AfterSyncGenBinDir,
    AfterWriteTempJson,
    AfterRenameManifest,
}

fn is_safe_relative_tensor_name(rel: &str) -> bool {
    !rel.is_empty() && !rel.contains('/') && !rel.contains('\\') && !rel.contains("..")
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

#[derive(Serialize)]
struct CompactResumeState<'a> {
    version: u32,
    trainer: Option<&'a super::trainer::TrainerConfig>,
    dataset_identity: Option<&'a str>,
    dataset_path: Option<&'a str>,
    worker_snapshot_hash: Option<&'a str>,
    execution_plan_hash: Option<&'a str>,
    worker: Option<()>,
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

    fn into_inner_and_digest(self) -> (W, String) {
        let digest = format!("sha256:{:x}", self.hasher.finalize());
        (self.inner, digest)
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

    fn drain_and_finalize(mut self) -> Result<String, CheckpointError> {
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let n = self.read(&mut buf)?;
            if n == 0 {
                break;
            }
        }
        Ok(format!("sha256:{:x}", self.hasher.finalize()))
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

fn write_tensor_map<W: Write, V: AsRef<[f32]>>(
    w: &mut W,
    map: &HashMap<String, V>,
) -> std::io::Result<()> {
    let count = u32::try_from(map.len()).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "tensor map exceeds u32")
    })?;
    w.write_all(&count.to_le_bytes())?;
    let mut entries: Vec<(&String, &[f32])> =
        map.iter().map(|(k, v)| (k, v.as_ref())).collect();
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

fn read_tensor_map_from_reader<R: Read>(
    r: &mut HashingReader<R>,
    file_len: u64,
) -> Result<HashMap<String, Vec<f32>>, CheckpointError> {
    let count = read_u32_from_reader(r)? as usize;
    let remaining_after_count = file_len.saturating_sub(r.bytes_read());
    if (count as u64) > remaining_after_count / 12 + 1 {
        return Err(CheckpointError::CorruptedCheckpoint(
            "invalid tensor count in binary checkpoint".into(),
        ));
    }
    let mut map = HashMap::with_capacity(count);
    for _ in 0..count {
        let name_len = read_u32_from_reader(r)? as usize;
        let remaining = file_len.saturating_sub(r.bytes_read());
        if (name_len as u64) > remaining {
            return Err(CheckpointError::CorruptedCheckpoint(
                "truncated binary tensor payload".into(),
            ));
        }
        let mut name_bytes = vec![0u8; name_len];
        read_exact_or_truncated(r, &mut name_bytes)?;
        let name = String::from_utf8(name_bytes).map_err(|_| {
            CheckpointError::CorruptedCheckpoint("invalid UTF-8 tensor name".into())
        })?;
        let elem_count_u64 = read_u64_from_reader(r)?;
        let byte_len_u64 = elem_count_u64.checked_mul(4).ok_or_else(|| {
            CheckpointError::CorruptedCheckpoint("tensor byte length overflow".into())
        })?;
        let remaining = file_len.saturating_sub(r.bytes_read());
        if byte_len_u64 > remaining {
            return Err(CheckpointError::CorruptedCheckpoint(
                "truncated binary tensor payload".into(),
            ));
        }
        let elem_count = usize::try_from(elem_count_u64).map_err(|_| {
            CheckpointError::CorruptedCheckpoint("tensor byte length overflow".into())
        })?;
        let mut values = vec![0.0f32; elem_count];
        #[cfg(target_endian = "little")]
        {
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
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        map.insert(name, values);
    }
    Ok(map)
}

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
        let ckpt_dir = self.base_dir.join(format!("step_{:08}", ckpt.step));
        let dir_existed = ckpt_dir.exists();
        if !dir_existed {
            fs::create_dir_all(&ckpt_dir)?;
        }

        // Pre-flight check estimated footprint against available filesystem bytes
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
        if let Ok(space) = fs2::available_space(&ckpt_dir) {
            // Require 1.5x buffer so previous checkpoint is not endangered before atomic switch
            let required_headroom = estimated_bytes.saturating_mul(3) / 2;
            if space < required_headroom {
                return Err(CheckpointError::InsufficientDiskSpace {
                    required_bytes: required_headroom,
                    available_bytes: space,
                });
            }
        }

        let ckpt_file = ckpt_dir.join("checkpoint.json");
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
        let mut gen_tensors_path: Option<PathBuf> = None;
        let mut manifest_renamed = false;

        let commit_result: Result<(PathBuf, String), CheckpointError> = (|| {
            let bin_file = File::create(&temp_bin)?;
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
                let written = super::distributed::encode_snapshot_to_writer(
                    &mut hashing_writer,
                    worker,
                )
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
            drop(bin_handle);

            hook(SaveFailurePoint::AfterWriteTempBin)?;

            let gen_id = uuid::Uuid::new_v4().simple().to_string();
            let gen_tensors_name = format_generation_tensors_name(&tensors_sha256, &gen_id);
            let target_gen_path = ckpt_dir.join(&gen_tensors_name);
            fs::rename(&temp_bin, &target_gen_path)?;
            gen_tensors_path = Some(target_gen_path);

            hook(SaveFailurePoint::AfterRenameGenBin)?;

            // Ensure the new immutable tensor generation is durable in directory entries
            // before any manifest references it.
            File::open(&ckpt_dir)?.sync_all()?;
            if !dir_existed {
                File::open(&self.base_dir)?.sync_all()?;
            }

            hook(SaveFailurePoint::AfterSyncGenBinDir)?;

            let json_file = File::create(&temp_json)?;
            let mut writer = BufWriter::new(json_file);
            let compact = CompactCheckpointJson {
                resume: CompactResumeState {
                    version: ckpt.version,
                    trainer: ckpt.trainer,
                    dataset_identity: ckpt.dataset_identity,
                    dataset_path: ckpt.dataset_path,
                    worker_snapshot_hash: ckpt.worker_snapshot_hash,
                    execution_plan_hash: ckpt.execution_plan_hash,
                    worker: None,
                },
                step: ckpt.step,
                epoch: ckpt.epoch,
                loss: ckpt.loss,
                validation_loss: ckpt.validation_loss,
                learning_rate: ckpt.learning_rate,
                dataset_cursor: ckpt.dataset_cursor,
                config: ckpt.config,
                has_worker: worker_file.is_some() || ckpt.worker.is_some(),
                tensors_file: &gen_tensors_name,
                tensors_sha256: &tensors_sha256,
                timestamp_utc: ckpt.timestamp_utc,
            };
            serde_json::to_writer(&mut writer, &compact)?;
            writer.flush()?;
            let json_handle = writer
                .into_inner()
                .map_err(std::io::IntoInnerError::into_error)?;
            json_handle.sync_all()?;
            drop(json_handle);

            hook(SaveFailurePoint::AfterWriteTempJson)?;

            fs::rename(&temp_json, &ckpt_file)?;
            manifest_renamed = true;

            // Atomically publish manifest.sha256 covering checkpoint.json and tensor file
            let json_bytes = fs::read(&ckpt_file)?;
            let json_sha = format!("{:x}", Sha256::digest(&json_bytes));
            let manifest_str = format!(
                "{}  checkpoint.json\n{}  {}\n",
                json_sha, tensors_sha256, gen_tensors_name
            );
            let temp_manifest = ckpt_dir.join(format!(".manifest-{}.tmp", uuid::Uuid::new_v4()));
            {
                let mut mf = File::create(&temp_manifest)?;
                mf.write_all(manifest_str.as_bytes())?;
                mf.sync_all()?;
            }
            fs::rename(&temp_manifest, ckpt_dir.join("manifest.sha256"))?;

            File::open(&ckpt_dir)?.sync_all()?;
            File::open(&self.base_dir)?.sync_all()?;

            hook(SaveFailurePoint::AfterRenameManifest)?;

            Ok((ckpt_file.clone(), gen_tensors_name))
        })();

        let (published_path, gen_tensors_name) = match commit_result {
            Ok(ok) => ok,
            Err(err) => {
                if !manifest_renamed {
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
        let mut removed_any = false;
        if let Some(prev) = previous_tensors_file {
            if prev != gen_tensors_name
                && is_safe_relative_tensor_name(&prev)
                && fs::remove_file(ckpt_dir.join(&prev)).is_ok()
            {
                removed_any = true;
            }
        }
        if let Ok(entries) = fs::read_dir(&ckpt_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                let stale_tensor = is_managed_tensor_filename(name) && name != gen_tensors_name;
                let stale_temp = is_managed_temp_filename(name);
                if (stale_tensor || stale_temp) && fs::remove_file(&path).is_ok() {
                    removed_any = true;
                }
            }
        }
        if removed_any {
            if let Ok(dir_handle) = File::open(&ckpt_dir) {
                let _ = dir_handle.sync_all();
            }
        }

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
    /// the checkpoint with the lowest finite validation loss.  A quality checkpoint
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
            if path.is_dir() && path.join("checkpoint.json").is_file() {
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    if let Some(step_str) = name.strip_prefix("step_") {
                        if let Ok(step) = step_str.parse::<usize>() {
                            let validation_loss = Self::load_metadata(&path)
                                .ok()
                                .and_then(|metadata| metadata.validation_loss)
                                .filter(|loss| loss.is_finite());
                            step_dirs.push((step, path, validation_loss));
                        }
                    }
                }
            }
        }

        step_dirs.sort_by_key(|(step, _, _)| *step);

        let mut protected = std::collections::HashSet::new();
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
            target_file = target_file.with_file_name("checkpoint.json");
        } else if target_file.is_dir() {
            let direct = target_file.join("checkpoint.json");
            if direct.is_file() {
                target_file = direct;
            } else if let Ok(entries) = fs::read_dir(&target_file) {
                let mut steps: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir() && p.join("checkpoint.json").is_file())
                    .collect();
                steps.sort();
                if let Some(latest) = steps.last() {
                    target_file = latest.join("checkpoint.json");
                } else {
                    target_file = direct;
                }
            } else {
                target_file = direct;
            }
        }
        if !target_file.exists() {
            return Err(CheckpointError::NotFound(target_file.display().to_string()));
        }
        Ok(target_file)
    }

    /// Streams and hashes the checkpoint payload (if binary sidecar) or parses legacy JSON,
    /// returning real verification status without silently assuming validity.
    pub fn verify_integrity<P: AsRef<Path>>(
        path: P,
    ) -> Result<CheckpointIntegrityReport, CheckpointError> {
        let target_file = Self::resolve_checkpoint_file(path.as_ref())?;
        let display_path = path.as_ref().to_path_buf();
        let file_len = fs::metadata(&target_file)?.len();

        if file_len <= COMPACT_METADATA_MAX_BYTES {
            let meta = Self::load_metadata(&target_file)?;
            let mut bytes = file_len;
            if let Some(rel) = meta.tensors_file.clone() {
                if !is_safe_relative_tensor_name(&rel) {
                    return Ok(CheckpointIntegrityReport {
                        path: display_path,
                        step: meta.step,
                        version: meta.version,
                        parameters: meta.config.parameter_count(),
                        timestamp_utc: meta.timestamp_utc,
                        dataset_identity: meta.dataset_identity,
                        worker_snapshot_hash: meta.worker_snapshot_hash,
                        execution_plan_hash: meta.execution_plan_hash,
                        has_worker: meta.has_worker,
                        tensors_file: meta.tensors_file,
                        expected_tensors_sha256: meta.tensors_sha256,
                        actual_tensors_sha256: None,
                        verified_ok: false,
                        verification_detail: format!("Unsafe tensor sidecar filename '{rel}'"),
                        bytes,
                    });
                }
                let ckpt_dir = target_file.parent().ok_or_else(|| {
                    CheckpointError::CorruptedCheckpoint(
                        "checkpoint file has no parent directory".into(),
                    )
                })?;
                let tensors_path = ckpt_dir.join(&rel);
                let mut bin_file = match File::open(&tensors_path) {
                    Ok(f) => f,
                    Err(err) => {
                        return Ok(CheckpointIntegrityReport {
                            path: display_path,
                            step: meta.step,
                            version: meta.version,
                            parameters: meta.config.parameter_count(),
                            timestamp_utc: meta.timestamp_utc,
                            dataset_identity: meta.dataset_identity,
                            worker_snapshot_hash: meta.worker_snapshot_hash,
                            execution_plan_hash: meta.execution_plan_hash,
                            has_worker: meta.has_worker,
                            tensors_file: meta.tensors_file,
                            expected_tensors_sha256: meta.tensors_sha256,
                            actual_tensors_sha256: None,
                            verified_ok: false,
                            verification_detail: format!(
                                "Missing or unreadable tensor sidecar {}: {err}",
                                tensors_path.display()
                            ),
                            bytes,
                        });
                    }
                };
                if let Ok(bin_meta) = bin_file.metadata() {
                    bytes = bytes.saturating_add(bin_meta.len());
                }
                let mut hasher = Sha256::new();
                let mut buf = [0u8; 64 * 1024];
                let mut magic_prefix = [0u8; ZCKP_MAGIC.len()];
                let mut magic_len = 0usize;
                loop {
                    let n = match bin_file.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => n,
                        Err(err) => {
                            return Ok(CheckpointIntegrityReport {
                                path: display_path,
                                step: meta.step,
                                version: meta.version,
                                parameters: meta.config.parameter_count(),
                                timestamp_utc: meta.timestamp_utc,
                                dataset_identity: meta.dataset_identity,
                                worker_snapshot_hash: meta.worker_snapshot_hash,
                                execution_plan_hash: meta.execution_plan_hash,
                                has_worker: meta.has_worker,
                                tensors_file: meta.tensors_file,
                                expected_tensors_sha256: meta.tensors_sha256,
                                actual_tensors_sha256: None,
                                verified_ok: false,
                                verification_detail: format!(
                                    "Failed reading tensor sidecar {}: {err}",
                                    tensors_path.display()
                                ),
                                bytes,
                            });
                        }
                    };
                    if magic_len < ZCKP_MAGIC.len() {
                        let copy_len = (ZCKP_MAGIC.len() - magic_len).min(n);
                        magic_prefix[magic_len..magic_len + copy_len]
                            .copy_from_slice(&buf[..copy_len]);
                        magic_len += copy_len;
                    }
                    hasher.update(&buf[..n]);
                }
                let actual = format!("sha256:{:x}", hasher.finalize());
                let (verified_ok, verification_detail) =
                    if magic_len < ZCKP_MAGIC.len() || &magic_prefix != ZCKP_MAGIC {
                        (
                            false,
                            format!(
                                "Invalid binary tensor header in {} (expected ZCKP0001)",
                                rel
                            ),
                        )
                    } else {
                        match meta.tensors_sha256.as_deref() {
                            Some(expected) if expected == actual => {
                                (true, format!("Verified binary payload SHA-256 ({actual})"))
                            }
                            Some(expected) => (
                                false,
                                format!(
                                    "SHA-256 mismatch for {}: expected {}, actual {}",
                                    rel, expected, actual
                                ),
                            ),
                            None => (
                                false,
                                format!("Manifest for {rel} is missing tensors_sha256 digest"),
                            ),
                        }
                    };
                return Ok(CheckpointIntegrityReport {
                    path: display_path,
                    step: meta.step,
                    version: meta.version,
                    parameters: meta.config.parameter_count(),
                    timestamp_utc: meta.timestamp_utc,
                    dataset_identity: meta.dataset_identity,
                    worker_snapshot_hash: meta.worker_snapshot_hash,
                    execution_plan_hash: meta.execution_plan_hash,
                    has_worker: meta.has_worker,
                    tensors_file: meta.tensors_file,
                    expected_tensors_sha256: meta.tensors_sha256,
                    actual_tensors_sha256: Some(actual),
                    verified_ok,
                    verification_detail,
                    bytes,
                });
            }
        }

        let full = Self::load(&target_file)?;
        let verified_ok = !full.weights.is_empty();
        let verification_detail = if verified_ok {
            "Legacy inline JSON checkpoint parsed with non-empty weights (no binary SHA-256 sidecar)".into()
        } else {
            "Legacy inline JSON checkpoint has empty weights".into()
        };
        Ok(CheckpointIntegrityReport {
            path: display_path,
            step: full.step,
            version: full.resume.version,
            parameters: full.config.parameter_count(),
            timestamp_utc: full.timestamp_utc,
            dataset_identity: full.resume.dataset_identity,
            worker_snapshot_hash: full.resume.worker_snapshot_hash,
            execution_plan_hash: full.resume.execution_plan_hash,
            has_worker: full.resume.worker.is_some(),
            tensors_file: None,
            expected_tensors_sha256: None,
            actual_tensors_sha256: None,
            verified_ok,
            verification_detail,
            bytes: file_len,
        })
    }

    /// Reads compact checkpoint metadata without loading weight or optimizer tensors.
    pub fn load_metadata<P: AsRef<Path>>(path: P) -> Result<CheckpointMetadata, CheckpointError> {
        let target_file = Self::resolve_checkpoint_file(path.as_ref())?;
        let file_len = fs::metadata(&target_file)?.len();
        if file_len > COMPACT_METADATA_MAX_BYTES {
            let full = Self::load(target_file)?;
            return Ok(CheckpointMetadata {
                step: full.step,
                epoch: full.epoch,
                loss: full.loss,
                validation_loss: full.validation_loss,
                learning_rate: full.learning_rate,
                dataset_cursor: full.dataset_cursor,
                config: full.config,
                timestamp_utc: full.timestamp_utc,
                version: full.resume.version,
                trainer: full.resume.trainer,
                dataset_identity: full.resume.dataset_identity,
                dataset_path: full.resume.dataset_path,
                worker_snapshot_hash: full.resume.worker_snapshot_hash,
                execution_plan_hash: full.resume.execution_plan_hash,
                has_worker: full.resume.worker.is_some(),
                tensors_file: None,
                tensors_sha256: None,
            });
        }

        let file = File::open(&target_file)?;
        let reader = BufReader::new(file);
        let disk: CheckpointDiskFormat = serde_json::from_reader(reader)?;
        Ok(CheckpointMetadata {
            step: disk.step,
            epoch: disk.epoch,
            loss: disk.loss,
            validation_loss: disk.validation_loss,
            learning_rate: disk.learning_rate,
            dataset_cursor: disk.dataset_cursor,
            config: disk.config,
            timestamp_utc: disk.timestamp_utc,
            version: disk.resume.version,
            trainer: disk.resume.trainer,
            dataset_identity: disk.resume.dataset_identity,
            dataset_path: disk.resume.dataset_path,
            worker_snapshot_hash: disk.resume.worker_snapshot_hash.clone(),
            execution_plan_hash: disk.resume.execution_plan_hash,
            has_worker: disk.has_worker
                || disk.resume.worker.is_some()
                || disk.resume.worker_snapshot_hash.is_some(),
            tensors_file: disk.tensors_file,
            tensors_sha256: disk.tensors_sha256,
        })
    }

    /// Loads a training checkpoint from a file or directory path (supporting both binary `tensors.zbin` and legacy JSON).
    pub fn load<P: AsRef<Path>>(path: P) -> Result<TrainingCheckpoint, CheckpointError> {
        let target_file = Self::resolve_checkpoint_file(path.as_ref())?;
        let file = File::open(&target_file)?;
        let reader = BufReader::new(file);
        let mut disk: CheckpointDiskFormat = serde_json::from_reader(reader)?;

        if let Some(rel) = disk.tensors_file.as_deref() {
            if rel.is_empty() || rel.contains('/') || rel.contains('\\') || rel.contains("..") {
                return Err(CheckpointError::CorruptedCheckpoint(format!(
                    "invalid tensor sidecar path '{rel}'"
                )));
            }
            let ckpt_dir = target_file.parent().ok_or_else(|| {
                CheckpointError::CorruptedCheckpoint(
                    "checkpoint file has no parent directory".into(),
                )
            })?;
            let tensors_path = ckpt_dir.join(rel);
            let bin_file = File::open(&tensors_path).map_err(|e| {
                CheckpointError::CorruptedCheckpoint(format!(
                    "missing binary tensor file {}: {e}",
                    tensors_path.display()
                ))
            })?;
            let file_len = bin_file.metadata()?.len();
            let mut reader = HashingReader::new(BufReader::with_capacity(
                CHECKPOINT_IO_BUF_BYTES,
                bin_file,
            ));

            let parse_result: Result<(), CheckpointError> = (|| {
                let mut magic = [0u8; ZCKP_MAGIC.len()];
                read_exact_or_truncated(&mut reader, &mut magic).map_err(|e| match e {
                    CheckpointError::CorruptedCheckpoint(_) => {
                        CheckpointError::CorruptedCheckpoint(
                            "Invalid binary checkpoint magic header".into(),
                        )
                    }
                    other => other,
                })?;
                if &magic != ZCKP_MAGIC {
                    return Err(CheckpointError::CorruptedCheckpoint(
                        "Invalid binary checkpoint magic header".into(),
                    ));
                }
                disk.weights = read_tensor_map_from_reader(&mut reader, file_len)?;
                disk.optimizer_m = read_tensor_map_from_reader(&mut reader, file_len)?;
                disk.optimizer_v = read_tensor_map_from_reader(&mut reader, file_len)?;
                let mut has_worker_buf = [0u8; 1];
                read_exact_or_truncated(&mut reader, &mut has_worker_buf).map_err(|e| match e {
                    CheckpointError::CorruptedCheckpoint(_) => {
                        CheckpointError::CorruptedCheckpoint("missing worker flag".into())
                    }
                    other => other,
                })?;
                disk.resume.worker = match has_worker_buf[0] {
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
                        let worker =
                            super::distributed::decode_snapshot_from_reader(&mut limited)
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
                        )))
                    }
                };
                if reader.bytes_read() != file_len {
                    return Err(CheckpointError::CorruptedCheckpoint(
                        "unexpected trailing bytes in binary checkpoint".into(),
                    ));
                }
                Ok(())
            })();

            let actual_hash = reader.drain_and_finalize()?;
            if disk.tensors_sha256.as_deref() != Some(actual_hash.as_str()) {
                return Err(CheckpointError::CorruptedCheckpoint(
                    "Binary tensor payload SHA-256 mismatch".into(),
                ));
            }
            parse_result?;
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
            if path.is_dir() && path.join("checkpoint.json").is_file() {
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    if let Some(step_str) = name.strip_prefix("step_") {
                        if let Ok(step) = step_str.parse::<usize>() {
                            step_dirs.push((step, path));
                        }
                    }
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
            if path.is_dir() && path.join("checkpoint.json").is_file() {
                paths.push(path);
            }
        }
        paths.sort();
        Ok(paths)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_checkpoint_save_and_resume_roundtrip() {
        let temp_dir = std::env::temp_dir().join(format!("test_ckpt_{}", uuid::Uuid::new_v4()));
        let manager = CheckpointManager::new(&temp_dir).expect("Create manager");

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

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_checkpoint_retention_and_pruning() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_ckpt_prune_{}", uuid::Uuid::new_v4()));
        let manager = CheckpointManager::new(&temp_dir).expect("Create manager");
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

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn retention_preserves_best_validation_checkpoint() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_ckpt_best_{}", uuid::Uuid::new_v4()));
        let manager = CheckpointManager::new(&temp_dir).expect("Create manager");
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

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn binary_checkpoint_writes_sidecar_and_loads_metadata_without_tensors() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_ckpt_bin_meta_{}", uuid::Uuid::new_v4()));
        let manager = CheckpointManager::new(&temp_dir).expect("Create manager");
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

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn binary_checkpoint_detects_corrupted_tensors_zbin_and_path_traversal() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_ckpt_corrupt_{}", uuid::Uuid::new_v4()));
        let manager = CheckpointManager::new(&temp_dir).expect("Create manager");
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

        // Verify path traversal attempts in tensors_file are rejected.
        let escape_dir = temp_dir.join("step_00000020");
        fs::create_dir_all(&escape_dir).expect("Create escape checkpoint dir");
        let traversal_json = serde_json::json!({
            "resume": ResumeState::default(),
            "step": 20,
            "epoch": 1,
            "loss": 1.5,
            "validation_loss": null,
            "learning_rate": 0.001,
            "dataset_cursor": 0,
            "config": cfg,
            "has_worker": false,
            "tensors_file": "../escape.zbin",
            "tensors_sha256": "sha256:deadbeef",
            "timestamp_utc": "2026-11-19T00:00:00Z",
        });
        fs::write(
            escape_dir.join("checkpoint.json"),
            serde_json::to_string_pretty(&traversal_json).expect("Serialize JSON"),
        )
        .expect("Write traversal checkpoint.json");

        assert!(matches!(
            CheckpointManager::load(&escape_dir),
            Err(CheckpointError::CorruptedCheckpoint(_))
        ));

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn legacy_tensors_zbin_sidecar_still_loads_and_gets_replaced_atomically() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_ckpt_legacy_zbin_{}", uuid::Uuid::new_v4()));
        let manager = CheckpointManager::new(&temp_dir).expect("Create manager");
        let step_dir = temp_dir.join("step_00000010");
        fs::create_dir_all(&step_dir).expect("Create step dir");
        let cfg = TransformerConfig::micro_config();

        let mut weights = HashMap::new();
        weights.insert("token_embeddings".into(), vec![1.0, 2.0, 3.0]);
        let mut raw = Vec::new();
        raw.extend_from_slice(ZCKP_MAGIC);
        write_tensor_map(&mut raw, &weights).unwrap();
        let empty: HashMap<String, Vec<f32>> = HashMap::new();
        write_tensor_map(&mut raw, &empty).unwrap();
        write_tensor_map(&mut raw, &empty).unwrap();
        raw.push(0u8);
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
            "config": cfg.clone(),
            "has_worker": false,
            "tensors_file": "tensors.zbin",
            "tensors_sha256": sha,
            "timestamp_utc": "2026-11-19T00:00:00Z",
        });
        fs::write(
            step_dir.join("checkpoint.json"),
            serde_json::to_string_pretty(&legacy_json).unwrap(),
        )
        .unwrap();

        let loaded =
            CheckpointManager::load(&step_dir).expect("Load legacy tensors.zbin checkpoint");
        assert_eq!(loaded.weights["token_embeddings"], vec![1.0, 2.0, 3.0]);

        // Overwrite same step with new weights; legacy tensors.zbin should be GC'd post-commit.
        let mut updated = loaded;
        updated
            .weights
            .insert("token_embeddings".into(), vec![4.0, 5.0, 6.0]);
        manager.save(&updated).expect("Overwrite legacy step");
        assert!(!step_dir.join("tensors.zbin").exists());
        let reloaded = CheckpointManager::load(&step_dir).expect("Load updated checkpoint");
        assert_eq!(reloaded.weights["token_embeddings"], vec![4.0, 5.0, 6.0]);

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn failure_injection_between_every_persistence_step_preserves_atomic_checkpoint() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_ckpt_atomic_inj_{}", uuid::Uuid::new_v4()));
        let manager = CheckpointManager::new(&temp_dir).expect("Create manager");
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

        // 1. Fresh directory failures before manifest rename must not publish a broken checkpoint.
        let (w_fresh, m_fresh, v_fresh) = make_borrowed(1.0);
        for point in [
            SaveFailurePoint::AfterWriteTempBin,
            SaveFailurePoint::AfterRenameGenBin,
            SaveFailurePoint::AfterSyncGenBinDir,
            SaveFailurePoint::AfterWriteTempJson,
        ] {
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
        };
        manager.save_borrowed(&ckpt_w1).expect("save baseline W1");
        let w1_meta =
            CheckpointManager::load_metadata(temp_dir.join("step_00000010")).expect("meta W1");
        let w1_gen_file = w1_meta.tensors_file.expect("W1 tensors_file");

        // 3. Inject failures at every pre-commit point while overwriting step 10 with W2.
        //    W1 must remain intact, loadable, and hash-verified after every abort.
        let (w2, m2, v2) = make_borrowed(20.0);
        let ckpt_w2 = BorrowedCheckpoint {
            loss: 1.0,
            dataset_cursor: 64,
            weights: &w2,
            optimizer_m: &m2,
            optimizer_v: &v2,
            timestamp_utc: "2026-11-20T00:00:02Z",
            ..ckpt_w1
        };
        for point in [
            SaveFailurePoint::AfterWriteTempBin,
            SaveFailurePoint::AfterRenameGenBin,
            SaveFailurePoint::AfterSyncGenBinDir,
            SaveFailurePoint::AfterWriteTempJson,
        ] {
            manager
                .save_borrowed_with_hook(&ckpt_w2, |p| {
                    if p == point {
                        Err(CheckpointError::IoError(std::io::Error::other("crash")))
                    } else {
                        Ok(())
                    }
                })
                .expect_err("expected pre-commit failure");

            let loaded =
                CheckpointManager::load(temp_dir.join("step_00000010")).expect("W1 must survive");
            assert_eq!(loaded.weights["token_embeddings"], vec![10.0, 11.0]);
            assert!((loaded.loss - 2.0).abs() < 1e-6);
            assert_eq!(loaded.dataset_cursor, 32);
            let meta = CheckpointManager::load_metadata(temp_dir.join("step_00000010")).unwrap();
            assert_eq!(meta.tensors_file.as_deref(), Some(w1_gen_file.as_str()));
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
        let loaded_w2 =
            CheckpointManager::load(temp_dir.join("step_00000010")).expect("W2 must be committed");
        assert_eq!(loaded_w2.weights["token_embeddings"], vec![20.0, 21.0]);
        assert!((loaded_w2.loss - 1.0).abs() < 1e-6);
        assert_eq!(loaded_w2.dataset_cursor, 64);

        // 5. Subsequent clean save of step 10 GCs superseded generations.
        let (w3, m3, v3) = make_borrowed(30.0);
        let ckpt_w3 = BorrowedCheckpoint {
            loss: 0.5,
            dataset_cursor: 96,
            weights: &w3,
            optimizer_m: &m3,
            optimizer_v: &v3,
            timestamp_utc: "2026-11-20T00:00:03Z",
            ..ckpt_w1
        };
        manager.save_borrowed(&ckpt_w3).expect("save clean W3");
        let step_dir = temp_dir.join("step_00000010");
        let zbin_files: Vec<String> = fs::read_dir(&step_dir)
            .unwrap()
            .flatten()
            .filter_map(|e| e.file_name().to_str().map(String::from))
            .filter(|n| n.ends_with(".zbin") || n.ends_with(".tmp"))
            .collect();
        assert_eq!(zbin_files.len(), 1);
        let loaded_w3 = CheckpointManager::load(&step_dir).expect("load W3");
        assert_eq!(loaded_w3.weights["token_embeddings"], vec![30.0, 31.0]);

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn legacy_monolithic_json_checkpoint_still_loads() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_ckpt_legacy_{}", uuid::Uuid::new_v4()));
        let legacy_dir = temp_dir.join("step_00000050");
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
        fs::write(legacy_dir.join("checkpoint.json"), json).expect("Write legacy JSON");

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

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn verify_integrity_passes_for_valid_checkpoint_and_fails_on_single_flipped_tensor_byte() {
        let temp_dir =
            std::env::temp_dir().join(format!("test_ckpt_verify_{}", uuid::Uuid::new_v4()));
        let manager = CheckpointManager::new(&temp_dir).expect("Create manager");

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

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn worker_file_streaming_save_matches_in_memory_and_roundtrips() {
        let temp_dir = std::env::temp_dir().join(format!(
            "test_ckpt_worker_stream_{}",
            uuid::Uuid::new_v4()
        ));
        let mem_dir = temp_dir.join("in_memory");
        let file_dir = temp_dir.join("from_file");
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
        let snap_hash = crate::training::distributed::hash_snapshot(&worker_snap)
            .expect("hash worker snap");
        assert_eq!(
            snap_hash,
            format!("sha256:{:x}", Sha256::digest(&encoded_snap))
        );

        let snap_file = temp_dir.join("worker_snap.zgs2");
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

        let _ = fs::remove_dir_all(&temp_dir);
    }
}
