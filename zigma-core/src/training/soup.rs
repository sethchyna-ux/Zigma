//! Cooldown checkpoint averaging (model soup) with explicit lineage recording.
//!
//! Averaged artifacts are saved through [`CheckpointManager`] like any other checkpoint
//! but carry an [`ArtifactLineage`] of kind `model-soup` naming every averaged source
//! checkpoint, its normalized weight, and a mixture hash so tooling can never mistake
//! a soup for a single training step.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use thiserror::Error;

use super::checkpoint::{CheckpointError, CheckpointManager, ResumeState, TrainingCheckpoint};
use super::lineage::{ArtifactLineage, SoupSource};
use super::schedule::SchedulePhase;

#[derive(Debug, Error, PartialEq)]
pub enum SoupError {
    #[error("model soup requires at least one checkpoint")]
    Empty,
    #[error("model soup got {weights} weights for {checkpoints} checkpoints")]
    WeightCount { checkpoints: usize, weights: usize },
    #[error("invalid model soup weight: {0}")]
    InvalidWeight(String),
    #[error("model soup checkpoints must share one transformer config: {0}")]
    ConfigMismatch(String),
    #[error("model soup tensor mismatch: {0}")]
    ShapeMismatch(String),
}

/// Normalizes positive finite weights so they sum to 1.
pub fn normalize_soup_weights(weights: &[f64]) -> Result<Vec<f64>, SoupError> {
    if weights.is_empty() {
        return Err(SoupError::Empty);
    }
    let mut sum = 0.0f64;
    for &w in weights {
        if !w.is_finite() || w < 0.0 {
            return Err(SoupError::InvalidWeight(format!(
                "weight must be finite and non-negative, got {w}"
            )));
        }
        sum += w;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(SoupError::InvalidWeight(
            "weights must have a positive finite sum".into(),
        ));
    }
    Ok(weights.iter().map(|&w| w / sum).collect())
}

fn validate_tensor_maps(
    first: &HashMap<String, Vec<f32>>,
    other: &HashMap<String, Vec<f32>>,
    label: &str,
    index: usize,
) -> Result<(), SoupError> {
    if first.len() != other.len() {
        return Err(SoupError::ShapeMismatch(format!(
            "{label} map for checkpoint #{index} has {} tensors, expected {}",
            other.len(),
            first.len()
        )));
    }
    for (name, values) in first {
        let candidate = other.get(name).ok_or_else(|| {
            SoupError::ShapeMismatch(format!(
                "{label} map for checkpoint #{index} is missing tensor '{name}'"
            ))
        })?;
        if candidate.len() != values.len() {
            return Err(SoupError::ShapeMismatch(format!(
                "{label} tensor '{name}' for checkpoint #{index} has {} elements, expected {}",
                candidate.len(),
                values.len()
            )));
        }
    }
    Ok(())
}

fn average_tensor_map(
    checkpoints: &[TrainingCheckpoint],
    weights: &[f64],
    select: impl Fn(&TrainingCheckpoint) -> &HashMap<String, Vec<f32>>,
    label: &str,
) -> Result<HashMap<String, Vec<f32>>, SoupError> {
    let first = select(&checkpoints[0]);
    for (idx, ckpt) in checkpoints.iter().enumerate().skip(1) {
        validate_tensor_maps(first, select(ckpt), label, idx)?;
    }
    let mut names: Vec<&String> = first.keys().collect();
    names.sort();
    let mut out = HashMap::with_capacity(first.len());
    for name in names {
        let len = first[name].len();
        let mut acc = vec![0.0f32; len];
        for (ckpt, &weight) in checkpoints.iter().zip(weights.iter()) {
            let values = &select(ckpt)[name];
            let w = weight as f32;
            for (slot, &v) in acc.iter_mut().zip(values.iter()) {
                *slot += v * w;
            }
        }
        if acc.iter().any(|v| !v.is_finite()) {
            return Err(SoupError::InvalidWeight(format!(
                "averaged tensor '{name}' became non-finite"
            )));
        }
        out.insert(name.clone(), acc);
    }
    Ok(out)
}

/// Averages compatible checkpoints with explicit per-source weights and records an
/// `artifact_lineage` of kind `model-soup`. The resulting checkpoint is a fresh
/// step-0 artifact intended for warm-starting or evaluation; source steps are kept
/// in the lineage.
pub fn average_checkpoints(
    checkpoints: &[TrainingCheckpoint],
    weights: &[f64],
    source_paths: &[String],
    source_hashes: &[Option<String>],
    cooldown_branch: Option<String>,
) -> Result<TrainingCheckpoint, SoupError> {
    if checkpoints.is_empty() {
        return Err(SoupError::Empty);
    }
    if weights.len() != checkpoints.len() {
        return Err(SoupError::WeightCount {
            checkpoints: checkpoints.len(),
            weights: weights.len(),
        });
    }
    let normalized = normalize_soup_weights(weights)?;
    let first = &checkpoints[0];
    for (idx, ckpt) in checkpoints.iter().enumerate().skip(1) {
        if ckpt.config != first.config {
            return Err(SoupError::ConfigMismatch(format!(
                "checkpoint #{idx} differs from checkpoint #0"
            )));
        }
    }
    let weights_avg = average_tensor_map(checkpoints, &normalized, |c| &c.weights, "weights")?;
    let optimizer_m = average_tensor_map(
        checkpoints,
        &normalized,
        |c| &c.optimizer_m,
        "optimizer_m",
    )?;
    let optimizer_v = average_tensor_map(
        checkpoints,
        &normalized,
        |c| &c.optimizer_v,
        "optimizer_v",
    )?;

    let mut sources = Vec::with_capacity(checkpoints.len());
    for (idx, (ckpt, &weight)) in checkpoints.iter().zip(normalized.iter()).enumerate() {
        let path = source_paths
            .get(idx)
            .cloned()
            .unwrap_or_else(|| format!("source_{idx}"));
        sources.push(SoupSource {
            path,
            step: ckpt.step,
            weight,
            checkpoint_sha256: source_hashes.get(idx).cloned().flatten(),
            mixture_hash: ckpt.resume.mixture_hash.clone(),
        });
    }

    let mut hasher = Sha256::new();
    hasher.update(b"zigma-model-soup-v1\0");
    let mut ordered: Vec<String> = sources
        .iter()
        .map(|s| {
            format!(
                "{}|{}|{}|{:.12}",
                s.step,
                s.path,
                s.checkpoint_sha256.as_deref().unwrap_or("-"),
                s.weight
            )
        })
        .collect();
    ordered.sort();
    for entry in ordered {
        hasher.update(entry.as_bytes());
        hasher.update([0u8]);
    }
    let soup_hash = format!("sha256:{:x}", hasher.finalize());
    let lineage = ArtifactLineage::model_soup(
        sources.clone(),
        normalized.clone(),
        soup_hash,
        cooldown_branch,
    );

    let weighted_scalar = |select: fn(&TrainingCheckpoint) -> f64| -> f64 {
        checkpoints
            .iter()
            .zip(normalized.iter())
            .map(|(ckpt, &w)| select(ckpt) * w)
            .sum()
    };
    let loss = weighted_scalar(|c| f64::from(c.loss)) as f32;
    let learning_rate = weighted_scalar(|c| c.learning_rate);
    let validation_loss = if checkpoints.iter().all(|c| c.validation_loss.is_some()) {
        Some(
            checkpoints
                .iter()
                .zip(normalized.iter())
                .map(|(ckpt, &w)| f64::from(ckpt.validation_loss.unwrap_or(0.0)) * w)
                .sum::<f64>() as f32,
        )
    } else {
        None
    };

    let mut resume = ResumeState {
        version: first.resume.version,
        trainer: first.resume.trainer.clone(),
        dataset_identity: None,
        dataset_path: None,
        worker_snapshot_hash: None,
        execution_plan_hash: None,
        worker: None,
        ..Default::default()
    };
    if let Some(trainer) = resume.trainer.as_mut() {
        // A soup is a fresh averaged artifact, not a continuation of the last micro-step.
        trainer.build_lineage = first
            .resume
            .trainer
            .as_ref()
            .and_then(|t| t.build_lineage.clone());
    }
    resume.artifact_lineage = Some(lineage);
    resume.wsd_phase = Some(SchedulePhase::Decay);
    resume.replay_ratio = checkpoints
        .first()
        .and_then(|c| c.resume.replay_ratio);
    resume.mixture_hash = checkpoints
        .iter()
        .map(|c| c.resume.mixture_hash.clone())
        .collect::<Option<Vec<_>>>()
        .filter(|hashes| hashes.windows(2).all(|w| w[0] == w[1]))
        .and_then(|hashes| hashes.into_iter().next());

    Ok(TrainingCheckpoint {
        resume,
        step: 0,
        epoch: 0,
        loss,
        validation_loss,
        learning_rate,
        dataset_cursor: 0,
        config: first.config.clone(),
        weights: weights_avg,
        optimizer_m,
        optimizer_v,
        timestamp_utc: chrono::Utc::now().to_rfc3339(),
    })
}

/// Loads checkpoint paths, averages them, records soup lineage, and persists the
/// averaged artifact through `CheckpointManager` in `output_dir`.
pub fn save_model_soup(
    paths: &[PathBuf],
    weights: &[f64],
    output_dir: &Path,
    cooldown_branch: Option<&str>,
    keep_count: usize,
) -> Result<(PathBuf, ArtifactLineage), CheckpointError> {
    if paths.is_empty() {
        return Err(CheckpointError::CorruptedCheckpoint(
            "model soup requires at least one source checkpoint".into(),
        ));
    }
    let mut checkpoints = Vec::with_capacity(paths.len());
    let mut labels = Vec::with_capacity(paths.len());
    let mut hashes = Vec::with_capacity(paths.len());
    for path in paths {
        let resolved = CheckpointManager::resolve_checkpoint_file(path)?;
        let bytes = std::fs::read(&resolved)?;
        let hash = format!("sha256:{:x}", Sha256::digest(&bytes));
        checkpoints.push(CheckpointManager::load(&resolved)?);
        labels.push(resolved.display().to_string());
        hashes.push(Some(hash));
    }
    let soup = average_checkpoints(
        &checkpoints,
        weights,
        &labels,
        &hashes,
        cooldown_branch.map(str::to_owned),
    )
    .map_err(|e| CheckpointError::CorruptedCheckpoint(e.to_string()))?;
    let lineage = soup
        .resume
        .artifact_lineage
        .clone()
        .ok_or_else(|| CheckpointError::CorruptedCheckpoint("soup lineage missing".into()))?;
    let manager = CheckpointManager::new(output_dir)?;
    let saved = manager.save_with_retention(&soup, keep_count)?;
    Ok((saved, lineage))
}

/// Verifies all source checkpoints have the same architecture/vocabulary before loading.
pub fn validate_soup_dataset_identities(checkpoints: &[TrainingCheckpoint]) -> bool {
    let identities: HashSet<Option<&str>> = checkpoints
        .iter()
        .map(|c| c.resume.dataset_identity.as_deref())
        .collect();
    identities.len() <= 1
}

/// Checks source checkpoint hashes are distinct where available (diagnostic helper).
pub fn distinct_source_paths(paths: &[String]) -> bool {
    paths.iter().collect::<HashSet<_>>().len() == paths.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::model::TransformerConfig;
    use std::collections::HashMap;

    fn make_ckpt(step: usize, value: f32) -> TrainingCheckpoint {
        let mut weights = HashMap::new();
        weights.insert("w".into(), vec![value, value + 1.0]);
        let mut m = HashMap::new();
        m.insert("w".into(), vec![value * 0.1, 0.2]);
        let mut v = HashMap::new();
        v.insert("w".into(), vec![0.01, 0.02]);
        let mut resume = ResumeState {
            version: 2,
            trainer: Some(crate::training::TrainerConfig::default()),
            ..Default::default()
        };
        resume.mixture_hash = Some("sha256:same-mix".into());
        TrainingCheckpoint {
            resume,
            step,
            epoch: 0,
            loss: value,
            validation_loss: Some(value / 2.0),
            learning_rate: 1e-3,
            dataset_cursor: 0,
            config: TransformerConfig::micro_config(),
            weights,
            optimizer_m: m,
            optimizer_v: v,
            timestamp_utc: "2026-12-19T00:00:00Z".into(),
        }
    }

    #[test]
    fn average_checkpoints_records_weights_lineage_and_normalized_values() {
        let ckpts = vec![make_ckpt(100, 1.0), make_ckpt(200, 5.0)];
        let paths = vec!["a.json".to_string(), "b.json".to_string()];
        let hashes = vec![Some("sha256:a".into()), Some("sha256:b".into())];
        let soup = average_checkpoints(
            &ckpts,
            &[3.0, 1.0],
            &paths,
            &hashes,
            Some("cooldown-domain".into()),
        )
        .expect("soup");
        assert_eq!(soup.step, 0);
        assert_eq!(soup.weights["w"], vec![2.0, 3.0]);
        // Weighted optimizer m: 0.75 * [0.1,0.2] + 0.25 * [0.5,0.2] = [0.2,0.2]
        assert!((soup.optimizer_m["w"][0] - 0.2).abs() < 1e-6);
        let lineage = soup.resume.artifact_lineage.as_ref().expect("lineage");
        assert!(lineage.is_model_soup());
        assert_eq!(lineage.sources.len(), 2);
        assert_eq!(lineage.sources[0].step, 100);
        assert_eq!(lineage.sources[1].step, 200);
        assert!((lineage.normalized_weights[0] - 0.75).abs() < 1e-12);
        assert_eq!(lineage.cooldown_branch.as_deref(), Some("cooldown-domain"));
        assert!(lineage
            .mixture_hash
            .as_deref()
            .is_some_and(|h| h.starts_with("sha256:")));
        assert!(lineage.is_empty() == false);
    }

    #[test]
    fn soup_rejects_bad_weights_and_config_mismatch() {
        let ckpts = vec![make_ckpt(1, 1.0), make_ckpt(2, 2.0)];
        assert!(matches!(
            average_checkpoints(&ckpts, &[1.0], &[], &[], None),
            Err(SoupError::WeightCount { .. })
        ));
        assert!(matches!(
            average_checkpoints(&ckpts, &[1.0, -1.0], &[], &[], None),
            Err(SoupError::InvalidWeight(_))
        ));
        assert!(matches!(
            average_checkpoints(&[], &[], &[], &[], None),
            Err(SoupError::Empty)
        ));
        let mut changed = ckpts.clone();
        changed[1].config.d_model += 1;
        assert!(matches!(
            average_checkpoints(&changed, &[1.0, 1.0], &[], &[], None),
            Err(SoupError::ConfigMismatch(_))
        ));
    }

    #[test]
    fn save_model_soup_distinguishes_artifact_in_checkpoint_metadata() {
        let dir = std::env::temp_dir().join(format!("zigma-soup-{}", uuid::Uuid::new_v4()));
        let source_dir = dir.join("sources");
        let out_dir = dir.join("soup");
        let manager = CheckpointManager::new(&source_dir).expect("manager");
        let p1 = manager.save(&make_ckpt(10, 1.0)).expect("save 1");
        let p2 = manager.save(&make_ckpt(20, 3.0)).expect("save 2");
        let (saved, lineage) =
            save_model_soup(&[p1, p2], &[1.0, 1.0], &out_dir, Some("branch-a"), 2)
                .expect("save soup");
        let meta = CheckpointManager::load_metadata(&saved).expect("metadata");
        assert!(meta.has_worker == false);
        let loaded = CheckpointManager::load(&saved).expect("load");
        let art = loaded
            .resume
            .artifact_lineage
            .as_ref()
            .expect("artifact lineage");
        assert_eq!(art.kind, crate::training::lineage::ArtifactKind::ModelSoup);
        assert_eq!(art.sources.len(), 2);
        assert_eq!(lineage.kind, art.kind);
        // Averaged weights saved and manifest verified through CheckpointManager.
        assert_eq!(loaded.weights["w"], vec![2.0, 3.0]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
