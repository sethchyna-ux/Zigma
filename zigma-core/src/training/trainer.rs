use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::training::checkpoint::{CheckpointError, CheckpointManager, TrainingCheckpoint};
use crate::training::dataset::TokenStream;
use crate::training::model::TransformerLm;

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
}

fn default_backend() -> String {
    "cpu".into()
}

fn default_gradient_accumulation_steps() -> usize {
    1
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
        }
    }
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
    Aborted(String),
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

    /// Creates a trainer initialized from a previously saved checkpoint.
    pub fn resume_from<P: AsRef<Path>>(
        checkpoint_path: P,
        config: TrainerConfig,
        checkpoint_dir: P,
    ) -> Result<Self, CheckpointError> {
        let ckpt = CheckpointManager::load(checkpoint_path)?;
        if ckpt.resume.version != 2 {
            return Err(CheckpointError::CorruptedCheckpoint(
                "Legacy checkpoint supports inference or weights-only warm start, not exact resume"
                    .into(),
            ));
        }
        let mut restored = ckpt.resume.trainer.clone().ok_or_else(|| {
            CheckpointError::CorruptedCheckpoint("Missing optimizer configuration".into())
        })?;
        restored.max_steps = config.max_steps;
        restored.checkpoint_interval_steps = config.checkpoint_interval_steps;
        restored.backend = config.backend;
        restored.gradient_accumulation_steps = config.gradient_accumulation_steps;
        let config = restored;
        if let Some(worker) = &ckpt.resume.worker {
            if worker.version != 2 || worker.step != ckpt.step || worker.config != ckpt.config {
                return Err(CheckpointError::CorruptedCheckpoint(
                    "Mismatched distributed snapshot".into(),
                ));
            }
            if let Some(expected_hash) = ckpt.resume.worker_snapshot_hash.as_deref() {
                let encoded = super::distributed::encode_snapshot(worker)
                    .map_err(CheckpointError::CorruptedCheckpoint)?;
                let actual_hash = format!("sha256:{:x}", Sha256::digest(encoded));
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

        Ok(Self {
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
            validation_loss: None,
        })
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

        while self.step < self.config.max_steps {
            let step_started = Instant::now();
            // Check if pause signal was received
            if self.pause_flag.load(Ordering::SeqCst) {
                let ckpt_path = self.save_state(dataset.cursor(), last_loss);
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
            let mut accumulated_gradients = HashMap::new();
            let mut accumulated_loss = 0.0f32;
            for _ in 0..accumulation_steps {
                let (inputs, targets) = match dataset.next_batch(self.config.seq_len) {
                    Some(batch) => batch,
                    None => {
                        return TrainExitStatus::Aborted(
                            "Dataset stream exhausted unexpectedly".into(),
                        )
                    }
                };
                if let Err(e) =
                    crate::training::autodiff::validate_batch(&self.model.config, &inputs, &targets)
                {
                    return TrainExitStatus::Aborted(e);
                }
                let device = match self.config.backend.as_str() {
                    "cpu" => burn::tensor::Device::flex(),
                    "wgpu" => burn::tensor::Device::wgpu(Default::default()),
                    _ => return TrainExitStatus::Aborted("Unknown training backend".into()),
                };
                let (loss_value, gradients) = {
                    let graph = match crate::training::autodiff::DifferentiableModel::new(
                        &self.model.config,
                        &self.model.export_weights(),
                        device.clone(),
                    ) {
                        Ok(g) => g,
                        Err(e) => return TrainExitStatus::Aborted(e),
                    };
                    let hidden =
                        graph.layers(graph.embeddings(&inputs), 0, self.model.config.num_layers);
                    let loss = graph.loss(graph.head(hidden), &targets);
                    let loss_value = {
                        let loss_probe = loss.clone();
                        match crate::training::autodiff::values(loss_probe) {
                            Ok(v) => match v.first().copied() {
                                Some(val) => val,
                                None => return TrainExitStatus::Aborted("Missing scalar loss".into()),
                            },
                            Err(e) => return TrainExitStatus::Aborted(e),
                        }
                    };
                    if !loss_value.is_finite() {
                        return TrainExitStatus::Aborted("Non-finite loss".into());
                    }
                    let gradients = match graph.gradients(loss) {
                        Ok(g) => g,
                        Err(e) => return TrainExitStatus::Aborted(e),
                    };
                    drop(graph);
                    (loss_value, gradients)
                };
                let _ = device.sync();
                device.memory_cleanup();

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
            last_loss = accumulated_loss / accumulation_steps as f32;
            let gradient_norm = accumulated_gradients
                .values()
                .flat_map(|values| values.iter())
                .map(|value| f64::from(*value) * f64::from(*value))
                .sum::<f64>()
                .sqrt();
            for gradient in accumulated_gradients.values_mut() {
                for value in gradient {
                    *value /= accumulation_steps as f32;
                }
            }
            let mut weights = self.model.export_weights();
            if let Err(e) = crate::training::autodiff::adamw(
                &mut weights,
                &accumulated_gradients,
                &mut self.optimizer_m,
                &mut self.optimizer_v,
                &self.config,
                self.step,
            ) {
                return TrainExitStatus::Aborted(e);
            }
            self.model.load_weights(&weights);

            self.last_loss = last_loss;
            self.step += 1;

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
                    (accumulation_steps * self.config.seq_len) as f64 / elapsed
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
                if let Err(e) = self.save_state(dataset.cursor(), last_loss) {
                    return TrainExitStatus::Aborted(e.to_string());
                }
            }
        }

        // Save final checkpoint snapshot upon loop completion
        if let Err(e) = self.save_state(dataset.cursor(), last_loss) {
            return TrainExitStatus::Aborted(e.to_string());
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
                    .ok_or_else(|| "validation dataset exhausted unexpectedly".to_string())?;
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

    /// Persists the active trainer state into a checkpoint and prunes older snapshots (keeps latest 3).
    pub fn save_state(&self, dataset_cursor: u64, loss: f32) -> Result<PathBuf, CheckpointError> {
        self.save_state_with_retention(dataset_cursor, loss, 3)
    }

    /// Persists the active trainer state into a checkpoint with customizable retention.
    pub fn save_state_with_retention(
        &self,
        dataset_cursor: u64,
        loss: f32,
        keep_count: usize,
    ) -> Result<PathBuf, CheckpointError> {
        let ckpt = TrainingCheckpoint {
            resume: super::checkpoint::ResumeState {
                version: 2,
                trainer: Some(self.config.clone()),
                dataset_identity: self.dataset_identity.clone(),
                dataset_path: self.dataset_path.clone(),
                worker_snapshot_hash: self.worker_snapshot_hash.clone(),
                execution_plan_hash: self.execution_plan_hash.clone(),
                worker: self.worker_snapshot.clone(),
            },

            step: self.step,
            epoch: self.epoch,
            loss,
            validation_loss: self.validation_loss,
            learning_rate: self.config.learning_rate,
            dataset_cursor,
            config: self.model.config.clone(),
            weights: self.model.export_weights(),
            optimizer_m: self.optimizer_m.clone(),
            optimizer_v: self.optimizer_v.clone(),
            timestamp_utc: chrono::Utc::now().to_rfc3339(),
        };

        self.checkpoint_manager
            .save_with_retention(&ckpt, keep_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::dataset::SyntheticTokenDataset;
    use crate::training::model::TransformerConfig;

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
}
