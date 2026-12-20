//! Replay-guarded mid-training configuration, source exposure accounting and
//! deterministic replay interleaving.
//!
//! The legacy training path never enables these controls (`MidTrainingConfig::default()`
//! is skipped when serialized), so default checkpoints and manifests are unchanged.
//! When configured, per-source token/byte exposure, shard offsets and RNG seeds are
//! persisted in checkpoints and coordinator manifests for deterministic resume.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use super::dataset::{DatasetError, TokenStream};
use super::denoise::SplitMix64;
use super::model::TransformerConfig;
use super::schedule::SchedulePhase;

pub const DEFAULT_REPLAY_SEED: u64 = 1337;
pub const PRIMARY_SOURCE_ID: &str = "primary";
pub const REPLAY_SOURCE_ID: &str = "replay";
/// Maximum number of recent shard offsets retained per source in persisted accounting.
pub const MAX_SHARD_OFFSETS: usize = 64;

fn default_replay_seed() -> u64 {
    DEFAULT_REPLAY_SEED
}

fn is_default_replay_seed(value: &u64) -> bool {
    *value == DEFAULT_REPLAY_SEED
}

fn is_zero_f64(value: &f64) -> bool {
    *value == 0.0
}

/// Staged mid-training controls: context/RoPE hooks and replay coverage floor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MidTrainingConfig {
    /// Optional stage label (for example `long-context` or `domain-specialize`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    /// Optional context extension hook: model `max_seq_len` is raised to at least this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_seq_len: Option<usize>,
    /// Optional RoPE base override applied during mid-training.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_theta: Option<f32>,
    /// Minimum fraction of sampled batches that must come from the replay source.
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub replay_floor_ratio: f64,
    /// Deterministic seed for replay mixing selection.
    #[serde(
        default = "default_replay_seed",
        skip_serializing_if = "is_default_replay_seed"
    )]
    pub replay_seed: u64,
}

impl Default for MidTrainingConfig {
    fn default() -> Self {
        Self {
            stage: None,
            target_seq_len: None,
            rope_theta: None,
            replay_floor_ratio: 0.0,
            replay_seed: DEFAULT_REPLAY_SEED,
        }
    }
}

impl MidTrainingConfig {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// True when any replay floor is configured.
    pub fn replay_guard_active(&self) -> bool {
        self.replay_floor_ratio > 0.0
    }

    pub fn validate(&self) -> Result<(), String> {
        if let Some(stage) = &self.stage {
            if stage.trim().is_empty() {
                return Err("mid-training stage label must not be empty".into());
            }
        }
        if let Some(target) = self.target_seq_len {
            if target == 0 {
                return Err("mid-training target sequence length must be positive".into());
            }
        }
        if let Some(theta) = self.rope_theta {
            if !theta.is_finite() || theta <= 0.0 {
                return Err(format!(
                    "mid-training rope_theta must be finite and positive, got {theta}"
                ));
            }
        }
        if !self.replay_floor_ratio.is_finite()
            || self.replay_floor_ratio < 0.0
            || self.replay_floor_ratio > 1.0
        {
            return Err(format!(
                "replay_floor_ratio must be in [0, 1], got {}",
                self.replay_floor_ratio
            ));
        }
        Ok(())
    }

    /// Applies staged context-length/RoPE hooks to a model configuration before
    /// building the model on warm start or from scratch.
    pub fn apply_model_hooks(&self, config: &mut TransformerConfig) -> Result<(), String> {
        self.validate()?;
        if let Some(target) = self.target_seq_len {
            config.max_seq_len = config.max_seq_len.max(target);
        }
        if let Some(theta) = self.rope_theta {
            config.rope_theta = theta;
        }
        config.validate()
    }
}

/// Identifies one input source for mixture hashing and accounting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SourceDescriptor {
    pub source_id: String,
    pub identity: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
    pub cursor: u64,
}

impl Default for SourceDescriptor {
    fn default() -> Self {
        Self {
            source_id: PRIMARY_SOURCE_ID.into(),
            identity: String::new(),
            source_path: None,
            cursor: 0,
        }
    }
}

/// Replay guarantee/coverage reported by a stream.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ReplayCoverage {
    /// Floor enforced by the stream wrapper itself.
    pub guaranteed_floor: f64,
    /// Observed replay fraction so far.
    pub observed_ratio: f64,
    pub replay_batches: u64,
    pub primary_batches: u64,
}

/// Per-source exposure/chunk accounting persisted for deterministic resume.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SourceExposure {
    pub source_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<String>,
    pub tokens_seen: u64,
    pub batches: u64,
    /// Current stream cursor for this source in native cursor units (tokens/bytes).
    pub cursor: u64,
    /// Span of native cursor units consumed by this source.
    pub cursor_span: u64,
    /// Recent batch-start shard offsets (bounded).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shard_offsets: Vec<u64>,
    pub rng_seed: u64,
    #[serde(default)]
    pub role: SourceRole,
}

impl Default for SourceExposure {
    fn default() -> Self {
        Self {
            source_id: String::new(),
            identity: None,
            tokens_seen: 0,
            batches: 0,
            cursor: 0,
            cursor_span: 0,
            shard_offsets: Vec::new(),
            rng_seed: DEFAULT_REPLAY_SEED,
            role: SourceRole::Primary,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SourceRole {
    #[default]
    Primary,
    Replay,
    Other,
}

/// Aggregated source exposure ledger for a run.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainingAccounting {
    pub tokens_seen: u64,
    pub batches: u64,
    pub replay_tokens: u64,
    pub primary_tokens: u64,
    pub replay_batches: u64,
    pub primary_batches: u64,
    /// Observed replay fraction in `[0, 1]`.
    pub replay_ratio: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<SourceExposure>,
}

impl TrainingAccounting {
    pub fn is_empty(&self) -> bool {
        self.batches == 0 && self.tokens_seen == 0 && self.sources.is_empty()
    }

    fn source_mut(&mut self, source_id: &str, identity: Option<&str>, rng_seed: u64) -> &mut SourceExposure {
        let role = if source_id == REPLAY_SOURCE_ID || source_id.starts_with("replay:") {
            SourceRole::Replay
        } else if source_id == PRIMARY_SOURCE_ID || source_id.starts_with("primary:") {
            SourceRole::Primary
        } else {
            SourceRole::Other
        };
        if let Some(pos) = self.sources.iter().position(|s| s.source_id == source_id) {
            return &mut self.sources[pos];
        }
        self.sources.push(SourceExposure {
            source_id: source_id.to_string(),
            identity: identity.map(str::to_owned),
            rng_seed,
            role,
            ..Default::default()
        });
        let last = self.sources.len() - 1;
        &mut self.sources[last]
    }

    /// Records one consumed batch of `tokens` tokens from `source_id`.
    pub fn record_batch(
        &mut self,
        source_id: &str,
        identity: Option<&str>,
        cursor_start: u64,
        cursor_end: u64,
        tokens: u64,
        rng_seed: u64,
    ) {
        if tokens == 0 {
            return;
        }
        let role = if source_id == REPLAY_SOURCE_ID || source_id.starts_with("replay:") {
            SourceRole::Replay
        } else if source_id == PRIMARY_SOURCE_ID || source_id.starts_with("primary:") {
            SourceRole::Primary
        } else {
            SourceRole::Other
        };
        let source = self.source_mut(source_id, identity, rng_seed);
        source.tokens_seen = source.tokens_seen.saturating_add(tokens);
        source.batches = source.batches.saturating_add(1);
        source.cursor = cursor_end;
        source.cursor_span = source
            .cursor_span
            .saturating_add(cursor_end.saturating_sub(cursor_start));
        source.rng_seed = rng_seed;
        if source.shard_offsets.len() >= MAX_SHARD_OFFSETS {
            source.shard_offsets.remove(0);
        }
        source.shard_offsets.push(cursor_start);

        self.tokens_seen = self.tokens_seen.saturating_add(tokens);
        self.batches = self.batches.saturating_add(1);
        match role {
            SourceRole::Replay => {
                self.replay_tokens = self.replay_tokens.saturating_add(tokens);
                self.replay_batches = self.replay_batches.saturating_add(1);
            }
            SourceRole::Primary | SourceRole::Other => {
                self.primary_tokens = self.primary_tokens.saturating_add(tokens);
                self.primary_batches = self.primary_batches.saturating_add(1);
            }
        }
        let replay_total = self.replay_tokens.saturating_add(self.primary_tokens);
        self.replay_ratio = if replay_total > 0 {
            self.replay_tokens as f64 / replay_total as f64
        } else {
            0.0
        };
    }

    /// Looks up the saved cursor/counters for a source id.
    pub fn source(&self, source_id: &str) -> Option<&SourceExposure> {
        self.sources.iter().find(|s| s.source_id == source_id)
    }
}

/// Deterministic SHA-256 over sorted source descriptors plus the replay floor.
pub fn mixture_hash(descriptors: &[SourceDescriptor], replay_floor_ratio: f64) -> String {
    let mut entries: Vec<String> = descriptors
        .iter()
        .map(|d| {
            format!(
                "{}|{}|{}",
                d.source_id,
                d.identity,
                d.source_path.as_deref().unwrap_or("-")
            )
        })
        .collect();
    entries.sort();
    let mut hasher = Sha256::new();
    hasher.update(b"zigma-mixture-v1\0");
    for entry in entries {
        hasher.update(entry.as_bytes());
        hasher.update([0u8]);
    }
    hasher.update(format!("floor:{replay_floor_ratio:.6}").as_bytes());
    format!("sha256:{:x}", hasher.finalize())
}

#[derive(Debug, Error, PartialEq)]
pub enum MidTrainingError {
    #[error("invalid mid-training configuration: {0}")]
    Config(String),
    #[error("dataset error during replay sampling: {0}")]
    Dataset(String),
}

/// Deterministic replay-guarded wrapper around a primary and replay token stream.
///
/// The wrapper enforces the configured replay floor over every completed batch
/// (a forced replay batch is taken whenever continuing with primary would drop the
/// running replay ratio below the floor) and uses `replay_seed` to add deterministic
/// seeded replay samples above the floor.
pub struct ReplayGuardedStream<P, R> {
    primary: P,
    replay: R,
    floor_ratio: f64,
    seed: u64,
    step_counter: u64,
    replay_batches: u64,
    primary_batches: u64,
    last_source: Option<String>,
}

impl<P: TokenStream, R: TokenStream> ReplayGuardedStream<P, R> {
    pub fn new(primary: P, replay: R, floor_ratio: f64, seed: u64) -> Result<Self, MidTrainingError> {
        if !floor_ratio.is_finite() || !(0.0..=1.0).contains(&floor_ratio) {
            return Err(MidTrainingError::Config(format!(
                "replay_floor_ratio must be in [0, 1], got {floor_ratio}"
            )));
        }
        Ok(Self {
            primary,
            replay,
            floor_ratio,
            seed,
            step_counter: 0,
            replay_batches: 0,
            primary_batches: 0,
            last_source: None,
        })
    }

    pub fn floor_ratio(&self) -> f64 {
        self.floor_ratio
    }

    pub fn primary(&self) -> &P {
        &self.primary
    }

    pub fn primary_mut(&mut self) -> &mut P {
        &mut self.primary
    }

    pub fn replay(&self) -> &R {
        &self.replay
    }

    pub fn replay_mut(&mut self) -> &mut R {
        &mut self.replay
    }

    fn should_choose_replay(&self) -> bool {
        if self.floor_ratio <= 0.0 {
            return false;
        }
        let total_after = self.primary_batches + self.replay_batches + 1;
        // Choosing primary must not push the running ratio below the floor.
        let replay_after_primary = self.replay_batches as f64;
        if replay_after_primary < self.floor_ratio * total_after as f64 {
            return true;
        }
        // Seeded deterministic choice above the floor.
        let mut rng = SplitMix64::new(self.seed ^ self.step_counter.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let draw = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        draw < self.floor_ratio
    }
}

impl<P: TokenStream, R: TokenStream> TokenStream for ReplayGuardedStream<P, R> {
    fn identity(&self) -> String {
        format!(
            "replay-guarded:floor={:.6}:seed={}|primary:{}|replay:{}",
            self.floor_ratio,
            self.seed,
            self.primary.identity(),
            self.replay.identity()
        )
    }

    fn source_path(&self) -> Option<std::path::PathBuf> {
        self.primary.source_path()
    }

    fn cursor(&self) -> u64 {
        self.primary.cursor()
    }

    fn seek(&mut self, cursor: u64) -> Result<(), DatasetError> {
        self.primary.seek(cursor)
    }

    fn next_batch(&mut self, seq_len: usize) -> Result<(Vec<u32>, Vec<u32>), DatasetError> {
        let choose_replay = self.should_choose_replay();
        let batch = if choose_replay {
            self.replay.next_batch(seq_len)?
        } else {
            self.primary.next_batch(seq_len)?
        };
        self.step_counter = self.step_counter.saturating_add(1);
        if choose_replay {
            self.replay_batches = self.replay_batches.saturating_add(1);
            self.last_source = Some(REPLAY_SOURCE_ID.to_string());
        } else {
            self.primary_batches = self.primary_batches.saturating_add(1);
            self.last_source = Some(PRIMARY_SOURCE_ID.to_string());
        }
        Ok(batch)
    }

    fn source_descriptors(&self) -> Vec<SourceDescriptor> {
        vec![
            SourceDescriptor {
                source_id: PRIMARY_SOURCE_ID.into(),
                identity: self.primary.identity(),
                source_path: self
                    .primary
                    .source_path()
                    .map(|p| p.display().to_string()),
                cursor: self.primary.cursor(),
            },
            SourceDescriptor {
                source_id: REPLAY_SOURCE_ID.into(),
                identity: self.replay.identity(),
                source_path: self
                    .replay
                    .source_path()
                    .map(|p| p.display().to_string()),
                cursor: self.replay.cursor(),
            },
        ]
    }

    fn last_batch_source(&self) -> Option<String> {
        self.last_source.clone()
    }

    fn replay_coverage(&self) -> Option<ReplayCoverage> {
        let total = self.primary_batches + self.replay_batches;
        Some(ReplayCoverage {
            guaranteed_floor: self.floor_ratio,
            observed_ratio: if total > 0 {
                self.replay_batches as f64 / total as f64
            } else {
                0.0
            },
            replay_batches: self.replay_batches,
            primary_batches: self.primary_batches,
        })
    }

    fn restore_source_cursors(
        &mut self,
        accounting: &TrainingAccounting,
    ) -> Result<(), DatasetError> {
        let mut restored_any = false;
        if let Some(source) = accounting.source(PRIMARY_SOURCE_ID) {
            self.primary.seek(source.cursor)?;
            self.primary_batches = source.batches;
            restored_any = true;
        }
        if let Some(source) = accounting.source(REPLAY_SOURCE_ID) {
            self.replay.seek(source.cursor)?;
            self.replay_batches = source.batches;
            restored_any = true;
        }
        if restored_any {
            self.step_counter = self.primary_batches.saturating_add(self.replay_batches);
        }
        Ok(())
    }
}

/// Convenience helper describing phase for telemetry/diagnostics.
pub fn phase_label(phase: SchedulePhase) -> &'static str {
    phase.as_str()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::dataset::SyntheticTokenDataset;

    #[test]
    fn mid_training_config_default_is_omitted_and_validates() {
        let cfg = MidTrainingConfig::default();
        assert!(cfg.is_default());
        assert_eq!(serde_json::to_string(&cfg).expect("serialize"), "{}");
        assert!(cfg.validate().is_ok());

        let bad_floor = MidTrainingConfig {
            replay_floor_ratio: 1.5,
            ..Default::default()
        };
        assert!(bad_floor.validate().is_err());
        let bad_theta = MidTrainingConfig {
            rope_theta: Some(0.0),
            ..Default::default()
        };
        assert!(bad_theta.validate().is_err());
    }

    #[test]
    fn mid_training_model_hooks_extend_context_and_rope() {
        let mut cfg = TransformerConfig::micro_config();
        let base_theta = cfg.rope_theta;
        let base_max = cfg.max_seq_len;
        let mid = MidTrainingConfig {
            stage: Some("long-context".into()),
            target_seq_len: Some(base_max * 4),
            rope_theta: Some(500_000.0),
            replay_floor_ratio: 0.25,
            replay_seed: 9,
        };
        mid.apply_model_hooks(&mut cfg).expect("hooks");
        assert_eq!(cfg.max_seq_len, base_max * 4);
        assert_eq!(cfg.rope_theta, 500_000.0);
        assert_ne!(base_theta, cfg.rope_theta);
        let json = serde_json::to_string(&mid).expect("serialize");
        assert!(json.contains("replay_floor_ratio"));
        let parsed: MidTrainingConfig = serde_json::from_str(&json).expect("parse");
        assert_eq!(parsed, mid);
    }

    #[test]
    fn replay_guarded_stream_enforces_floor_and_restores_cursors() {
        let primary = SyntheticTokenDataset::new(10_000, 64);
        let replay = SyntheticTokenDataset::new(5_000, 64);
        let mut stream =
            ReplayGuardedStream::new(primary, replay, 0.25, 77).expect("wrap");
        for _ in 0..40 {
            let (inputs, targets) = stream.next_batch(8).expect("batch");
            assert_eq!(inputs.len(), 8);
            assert_eq!(targets.len(), 8);
        }
        let cov = stream.replay_coverage().expect("coverage");
        assert!(cov.guaranteed_floor >= 0.25 - 1e-12);
        assert!(
            cov.observed_ratio >= 0.25 - 1e-12,
            "observed replay ratio {} below floor",
            cov.observed_ratio
        );
        assert!(cov.replay_batches > 0 && cov.primary_batches > 0);

        let descriptors = stream.source_descriptors();
        assert_eq!(descriptors.len(), 2);
        assert!(mixture_hash(&descriptors, 0.25).starts_with("sha256:"));

        // Rebuild stream, restore persisted exposure and verify deterministic continuation.
        let mut accounting = TrainingAccounting::default();
        let primary_cursor = descriptors[0].cursor;
        let replay_cursor = descriptors[1].cursor;
        assert!(primary_cursor > 0 && replay_cursor > 0);
        accounting.record_batch(
            PRIMARY_SOURCE_ID,
            Some(&descriptors[0].identity),
            0,
            primary_cursor,
            cov.primary_batches * 8,
            77,
        );
        accounting.record_batch(
            REPLAY_SOURCE_ID,
            Some(&descriptors[1].identity),
            0,
            replay_cursor,
            cov.replay_batches * 8,
            77,
        );
        assert!((accounting.replay_ratio - cov.observed_ratio).abs() < 1e-12);

        let mut restored = ReplayGuardedStream::new(
            SyntheticTokenDataset::new(10_000, 64),
            SyntheticTokenDataset::new(5_000, 64),
            0.25,
            77,
        )
        .expect("wrap");
        restored
            .restore_source_cursors(&accounting)
            .expect("restore cursors");
        assert_eq!(restored.primary.cursor(), primary_cursor);
        assert_eq!(restored.replay.cursor(), replay_cursor);
        let (orig_batch, orig_targets) = stream.next_batch(8).expect("orig");
        let (rest_batch, rest_targets) = restored.next_batch(8).expect("restored");
        assert_eq!(orig_batch, rest_batch);
        assert_eq!(orig_targets, rest_targets);
    }

    #[test]
    fn mixture_hash_changes_with_floor_and_sources() {
        let a = SourceDescriptor {
            source_id: "primary".into(),
            identity: "sha256:abc".into(),
            source_path: Some("/tmp/a".into()),
            cursor: 1,
        };
        let b = SourceDescriptor {
            source_id: "replay".into(),
            identity: "sha256:def".into(),
            source_path: Some("/tmp/b".into()),
            cursor: 2,
        };
        let base = mixture_hash(std::slice::from_ref(&a), 0.1);
        let with_replay = mixture_hash(&[a.clone(), b.clone()], 0.1);
        let with_floor = mixture_hash(&[a, b], 0.2);
        assert_ne!(base, with_replay);
        assert_ne!(with_replay, with_floor);
    }
}
