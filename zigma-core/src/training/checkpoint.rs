use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Write};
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

/// Checkpoint Manager handling automated disk persistence, listing, and state loading.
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

    /// Saves a training checkpoint to a designated step subdirectory using compact serialization.
    pub fn save(&self, ckpt: &TrainingCheckpoint) -> Result<PathBuf, CheckpointError> {
        let ckpt_dir = self.base_dir.join(format!("step_{:08}", ckpt.step));
        if !ckpt_dir.exists() {
            fs::create_dir_all(&ckpt_dir)?;
        }

        let ckpt_file = ckpt_dir.join("checkpoint.json");
        let temp = ckpt_dir.join(format!(".checkpoint-{}.tmp", uuid::Uuid::new_v4()));
        let file = File::create(&temp)?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer(&mut writer, ckpt)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        fs::rename(&temp, &ckpt_file)?;
        File::open(&ckpt_dir)?.sync_all()?;
        File::open(&self.base_dir)?.sync_all()?;

        Ok(ckpt_file)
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
                            let validation_loss = Self::load(&path)
                                .ok()
                                .and_then(|checkpoint| checkpoint.validation_loss)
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

    /// Loads a training checkpoint from a file or directory path.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<TrainingCheckpoint, CheckpointError> {
        let mut target_file = path.as_ref().to_path_buf();
        if target_file.is_dir() {
            target_file = target_file.join("checkpoint.json");
        }

        if !target_file.exists() {
            return Err(CheckpointError::NotFound(target_file.display().to_string()));
        }

        let file = File::open(&target_file)?;
        let reader = BufReader::new(file);
        let ckpt: TrainingCheckpoint = serde_json::from_reader(reader)?;
        Ok(ckpt)
    }

    /// Finds and loads the latest training checkpoint in the base directory.
    pub fn latest(&self) -> Result<Option<TrainingCheckpoint>, CheckpointError> {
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

        if let Some((_, latest_dir)) = step_dirs.last() {
            let ckpt = Self::load(latest_dir)?;
            Ok(Some(ckpt))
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
}
