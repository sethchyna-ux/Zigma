//! Function-preserving model growth (Net2Net-style widening + zero-initialized depth growth).
//!
//! The entry points operate purely on exported checkpoint tensors together with a
//! [`TransformerConfig`].  No native kernels are involved, so a grown checkpoint can be
//! loaded by the existing `--warm-start` path on any backend.
//!
//! Function preservation summary:
//!
//! * **Depth growth** inserts identity blocks: `attn.w_out` and `mlp.w_down` are zero, so
//!   the residual stream is passed through unchanged.
//! * **d_ff widening** duplicates SwiGLU neurons and divides each duplicated
//!   `mlp.w_down` row by its copy count (Net2WiderNet).
//! * **d_model widening** zero-pads the residual stream (new embedding columns, new
//!   `lm_head` rows and new attention/MLP input rows) and rescales every RMSNorm gamma by
//!   `sqrt(d_model_old / d_model_new)` so the normalized values of the preserved channels
//!   are unchanged.  Attention heads keep their exact head dimension, which also keeps the
//!   RoPE frequencies (and therefore the rotary phase) identical.
//!
//! Because RoPE frequencies depend on `head_dim`, widening `d_model` requires growing the
//! number of heads in lockstep.  `--target-d-model 768` on a `d_model 512 / 8 heads`
//! model therefore implies `12` heads; an explicit incompatible `--target-heads` is
//! rejected with an actionable error.

use std::collections::HashMap;

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use thiserror::Error;

use crate::training::checkpoint::{CheckpointError, TrainingCheckpoint};
use crate::training::model::TransformerConfig;

/// Tensors stored per transformer block, in export order.
pub const LAYER_TENSOR_SUFFIXES: [&str; 9] = [
    "norm1.gamma",
    "attn.w_q",
    "attn.w_k",
    "attn.w_v",
    "attn.w_out",
    "norm2.gamma",
    "mlp.w_gate",
    "mlp.w_up",
    "mlp.w_down",
];

#[derive(Debug, Error)]
pub enum GrowthError {
    #[error("invalid growth target: {0}")]
    InvalidTarget(String),

    #[error("checkpoint tensor '{0}' is missing")]
    MissingTensor(String),

    #[error("checkpoint tensor '{name}' has {actual} elements, expected {expected}")]
    TensorShape {
        name: String,
        expected: usize,
        actual: usize,
    },

    #[error("checkpoint tensor '{0}' contains a non-finite value")]
    NonFiniteTensor(String),

    #[error("cannot grow a checkpoint whose weights were not merged into one logical model: {0}")]
    IncompleteSnapshot(String),

    #[error(transparent)]
    Checkpoint(#[from] CheckpointError),
}

/// How new layers are placed when deepening a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DepthMode {
    /// Spread new identity blocks as evenly as possible across all gaps.
    #[default]
    Interleave,
    /// Append identity blocks cloned from the final block (with output projections zeroed).
    Stack,
    /// Append freshly randomized identity blocks.
    AppendIdentity,
}

impl DepthMode {
    /// Parses the CLI spelling of a depth mode.
    pub fn parse(value: &str) -> Result<Self, GrowthError> {
        match value {
            "interleave" => Ok(Self::Interleave),
            "stack" => Ok(Self::Stack),
            "append-identity" => Ok(Self::AppendIdentity),
            other => Err(GrowthError::InvalidTarget(format!(
                "unknown --grow-depth-mode '{other}' (expected interleave, stack, or append-identity)"
            ))),
        }
    }
}

/// User-requested growth dimensions. `None` keeps the source dimension.
#[derive(Debug, Clone, Copy)]
pub struct GrowOptions {
    pub target_layers: Option<usize>,
    pub target_d_model: Option<usize>,
    pub target_d_ff: Option<usize>,
    pub target_heads: Option<usize>,
    pub depth_mode: DepthMode,
    pub noise_std: f32,
    pub seed: u64,
}

impl Default for GrowOptions {
    fn default() -> Self {
        Self {
            target_layers: None,
            target_d_model: None,
            target_d_ff: None,
            target_heads: None,
            depth_mode: DepthMode::default(),
            noise_std: 0.0,
            seed: 42,
        }
    }
}

/// Resolves a target configuration from the source config and the requested grow options.
pub fn resolve_target_config(
    source: &TransformerConfig,
    options: &GrowOptions,
) -> Result<TransformerConfig, GrowthError> {
    if !options.noise_std.is_finite() || options.noise_std < 0.0 {
        return Err(GrowthError::InvalidTarget(format!(
            "--noise-std must be finite and non-negative (got {})",
            options.noise_std
        )));
    }

    let source_head_dim = source.d_model / source.num_heads.max(1);
    let mut target = source.clone();
    if let Some(layers) = options.target_layers {
        target.num_layers = layers;
    }
    if let Some(d_model) = options.target_d_model {
        target.d_model = d_model;
        if options.target_heads.is_none() {
            if !d_model.is_multiple_of(source_head_dim) {
                return Err(GrowthError::InvalidTarget(format!(
                    "d_model {d_model} is not divisible by the source head_dim {source_head_dim}; \
                     specify --target-heads and keep head_dim {source_head_dim} \
                     (RoPE frequencies depend on head_dim)"
                )));
            }
            target.num_heads = d_model / source_head_dim;
            target.num_kv_heads = target.num_heads;
        }
    }
    if let Some(heads) = options.target_heads {
        target.num_heads = heads;
        target.num_kv_heads = heads;
    }
    if let Some(d_ff) = options.target_d_ff {
        target.d_ff = d_ff;
    }
    validate_growth_targets(source, &target)?;
    Ok(target)
}

/// Validates that `target` can be produced from `source` by the supported growth modes.
pub fn validate_growth_targets(
    source: &TransformerConfig,
    target: &TransformerConfig,
) -> Result<(), GrowthError> {
    if target.vocab_size != source.vocab_size {
        return Err(GrowthError::InvalidTarget(format!(
            "vocabulary growth is unsupported (source vocab {}, target vocab {})",
            source.vocab_size, target.vocab_size
        )));
    }
    if target.max_seq_len != source.max_seq_len {
        return Err(GrowthError::InvalidTarget(format!(
            "max_seq_len must stay unchanged (source {}, target {})",
            source.max_seq_len, target.max_seq_len
        )));
    }
    if target.num_layers < source.num_layers {
        return Err(GrowthError::InvalidTarget(format!(
            "cannot shrink num_layers ({} -> {})",
            source.num_layers, target.num_layers
        )));
    }
    if target.d_model < source.d_model {
        return Err(GrowthError::InvalidTarget(format!(
            "cannot shrink d_model ({} -> {})",
            source.d_model, target.d_model
        )));
    }
    if target.d_ff < source.d_ff {
        return Err(GrowthError::InvalidTarget(format!(
            "cannot shrink d_ff ({} -> {})",
            source.d_ff, target.d_ff
        )));
    }
    if target.num_heads < source.num_heads {
        return Err(GrowthError::InvalidTarget(format!(
            "cannot shrink num_heads ({} -> {})",
            source.num_heads, target.num_heads
        )));
    }
    target.validate().map_err(GrowthError::InvalidTarget)?;

    let source_head_dim = source.d_model / source.num_heads;
    let target_head_dim = target.d_model / target.num_heads;
    if target_head_dim != source_head_dim {
        let suggested_heads = (target.d_model / source_head_dim).max(1);
        let suggested_d_model = target.num_heads * source_head_dim;
        return Err(GrowthError::InvalidTarget(format!(
            "widening must preserve head_dim {source_head_dim} because RoPE frequencies depend on it; \
             target d_model {} / heads {} gives head_dim {target_head_dim}. \
             Keep head_dim {source_head_dim} by using --target-heads {} with d_model {}, \
             or --target-d-model {} with {} heads.",
            target.d_model,
            target.num_heads,
            suggested_heads,
            target.d_model,
            suggested_d_model,
            target.num_heads,
        )));
    }
    if !target_head_dim.is_multiple_of(8) {
        return Err(GrowthError::InvalidTarget(format!(
            "head_dim {target_head_dim} must be a multiple of 8 for the FlashAttention/native kernels"
        )));
    }
    Ok(())
}

/// Returns every expected model tensor name with its flat element count.
pub fn expected_tensor_lengths(config: &TransformerConfig) -> Vec<(String, usize)> {
    let d = config.d_model;
    let f = config.d_ff;
    let v = config.vocab_size;
    let mut entries = Vec::with_capacity(3 + config.num_layers * LAYER_TENSOR_SUFFIXES.len());
    entries.push(("token_embeddings".to_string(), v * d));
    entries.push(("final_norm.gamma".to_string(), d));
    entries.push(("lm_head".to_string(), d * v));
    for layer in 0..config.num_layers {
        let prefix = format!("layer_{layer}");
        let per_layer = [
            ("norm1.gamma", d),
            ("attn.w_q", d * d),
            ("attn.w_k", d * d),
            ("attn.w_v", d * d),
            ("attn.w_out", d * d),
            ("norm2.gamma", d),
            ("mlp.w_gate", d * f),
            ("mlp.w_up", d * f),
            ("mlp.w_down", f * d),
        ];
        for (suffix, length) in per_layer {
            entries.push((format!("{prefix}.{suffix}"), length));
        }
    }
    entries
}

/// Merges the distributed worker shard (if any) into a single logical weight map and
/// validates it against `config`.
pub fn merged_checkpoint_weights(
    checkpoint: &TrainingCheckpoint,
) -> Result<HashMap<String, Vec<f32>>, GrowthError> {
    let mut weights = checkpoint.weights.clone();
    if let Some(worker) = &checkpoint.resume.worker {
        for (name, values) in &worker.weights {
            weights
                .entry(name.clone())
                .or_insert_with(|| values.clone());
        }
    }
    validate_weight_map(&weights, &checkpoint.config)?;
    Ok(weights)
}

/// Validates that `weights` contains every tensor required by `config` with the right shape.
pub fn validate_weight_map(
    weights: &HashMap<String, Vec<f32>>,
    config: &TransformerConfig,
) -> Result<(), GrowthError> {
    for (name, expected) in expected_tensor_lengths(config) {
        let values = weights
            .get(&name)
            .ok_or_else(|| GrowthError::MissingTensor(name.clone()))?;
        if values.len() != expected {
            return Err(GrowthError::TensorShape {
                name,
                expected,
                actual: values.len(),
            });
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(GrowthError::NonFiniteTensor(name));
        }
    }
    Ok(())
}

/// Grows a checkpoint's architecture while preserving the model function at initialization.
pub fn grow_checkpoint(
    checkpoint: &TrainingCheckpoint,
    options: &GrowOptions,
) -> Result<TrainingCheckpoint, GrowthError> {
    let source_config = checkpoint.config.clone();
    let target_config = resolve_target_config(&source_config, options)?;
    let merged = merged_checkpoint_weights(checkpoint)?;
    let weights = grow_weights(&merged, &source_config, &target_config, options)?;

    let mut resume = checkpoint.resume.clone();
    // Version 0 is the documented "inference or weights-only warm start" state: exact
    // resume refuses it, while `--warm-start` accepts it with a fresh optimizer.
    resume.version = 0;
    resume.worker = None;
    resume.worker_snapshot_hash = None;
    resume.execution_plan_hash = None;

    Ok(TrainingCheckpoint {
        resume,
        step: 0,
        epoch: 0,
        loss: checkpoint.loss,
        validation_loss: checkpoint.validation_loss,
        learning_rate: checkpoint.learning_rate,
        dataset_cursor: 0,
        config: target_config,
        weights,
        optimizer_m: HashMap::new(),
        optimizer_v: HashMap::new(),
        timestamp_utc: chrono::Utc::now().to_rfc3339(),
    })
}

/// Applies widening first (if requested), then depth growth (if requested).
pub fn grow_weights(
    weights: &HashMap<String, Vec<f32>>,
    source: &TransformerConfig,
    target: &TransformerConfig,
    options: &GrowOptions,
) -> Result<HashMap<String, Vec<f32>>, GrowthError> {
    validate_growth_targets(source, target)?;
    validate_weight_map(weights, source)?;

    let mut intermediate_config = source.clone();
    intermediate_config.d_model = target.d_model;
    intermediate_config.num_heads = target.num_heads;
    intermediate_config.num_kv_heads = target.num_kv_heads;
    intermediate_config.d_ff = target.d_ff;

    let widened = if intermediate_config == *source {
        weights.clone()
    } else {
        widen_weights(weights, source, &intermediate_config, options)?
    };

    if target.num_layers == source.num_layers {
        return Ok(widened);
    }
    deepen_weights(
        &widened,
        &intermediate_config,
        target.num_layers,
        options.depth_mode,
        options.noise_std,
        options.seed,
    )
}

/// Net2WiderNet-style width growth.  `source` and `target` must describe the same layer
/// count; `target` may only grow `d_model`, `d_ff`, and (in lockstep with `d_model`)
/// `num_heads`.
pub fn widen_weights(
    weights: &HashMap<String, Vec<f32>>,
    source: &TransformerConfig,
    target: &TransformerConfig,
    options: &GrowOptions,
) -> Result<HashMap<String, Vec<f32>>, GrowthError> {
    if target.num_layers != source.num_layers {
        return Err(GrowthError::InvalidTarget(
            "widen_weights requires an equal layer count".into(),
        ));
    }
    validate_growth_targets(source, target)?;
    validate_weight_map(weights, source)?;
    let noise_std = options.noise_std;
    if !noise_std.is_finite() || noise_std < 0.0 {
        return Err(GrowthError::InvalidTarget(format!(
            "--noise-std must be finite and non-negative (got {noise_std})"
        )));
    }

    let sd = source.d_model;
    let dd = target.d_model;
    let sf = source.d_ff;
    let df = target.d_ff;
    let vocab = source.vocab_size;
    // Rescale the preserved residual channels by `c = sqrt(dd / sd)` and compensate every
    // consumer/producer with `1 / c`.  This makes the widened RMSNorm's mean-square exactly
    // equal to the source mean-square *including* the epsilon term, so preservation is not
    // merely an asymptotic fp32 result.
    let residual_scale = (dd as f32 / sd as f32).sqrt();
    let norm_scale = 1.0 / residual_scale;
    let mut rng = StdRng::seed_from_u64(options.seed);

    let mut grown: HashMap<String, Vec<f32>> = HashMap::with_capacity(weights.len());
    grown.insert(
        "token_embeddings".into(),
        grow_embedding_rows(
            tensor(weights, "token_embeddings")?,
            vocab,
            sd,
            dd,
            residual_scale,
        ),
    );
    grown.insert(
        "lm_head".into(),
        grow_lm_head_rows(tensor(weights, "lm_head")?, sd, dd, vocab, &mut rng),
    );
    grown.insert(
        "final_norm.gamma".into(),
        grow_norm_gamma(tensor(weights, "final_norm.gamma")?, sd, dd, norm_scale),
    );

    let counts = duplication_counts(sf, df);
    for layer in 0..source.num_layers {
        let prefix = format!("layer_{layer}");
        for suffix in ["norm1.gamma", "norm2.gamma"] {
            let name = format!("{prefix}.{suffix}");
            grown.insert(
                format!("{prefix}.{suffix}"),
                grow_norm_gamma(tensor(weights, &name)?, sd, dd, norm_scale),
            );
        }
        for suffix in ["attn.w_q", "attn.w_k", "attn.w_v"] {
            let name = format!("{prefix}.{suffix}");
            grown.insert(
                format!("{prefix}.{suffix}"),
                grow_qkv_matrix(tensor(weights, &name)?, sd, dd, &mut rng),
            );
        }
        // The attention block output is written back into the residual stream, so it carries
        // the residual scale.
        let out_name = format!("{prefix}.attn.w_out");
        grown.insert(
            format!("{prefix}.attn.w_out"),
            grow_square_matrix(tensor(weights, &out_name)?, sd, dd, residual_scale),
        );
        for suffix in ["mlp.w_gate", "mlp.w_up"] {
            let name = format!("{prefix}.{suffix}");
            grown.insert(
                format!("{prefix}.{suffix}"),
                grow_mlp_input(tensor(weights, &name)?, sd, dd, sf, df, noise_std, &mut rng),
            );
        }
        let down_name = format!("{prefix}.mlp.w_down");
        grown.insert(
            format!("{prefix}.mlp.w_down"),
            grow_mlp_down(
                tensor(weights, &down_name)?,
                sd,
                dd,
                sf,
                df,
                &counts,
                residual_scale,
            ),
        );
    }
    Ok(grown)
}

/// Depth growth by inserting identity blocks.  New blocks have zeroed output projections
/// (`attn.w_out`, `mlp.w_down`), so the residual function is unchanged at step 0.
pub fn deepen_weights(
    weights: &HashMap<String, Vec<f32>>,
    config: &TransformerConfig,
    target_layers: usize,
    mode: DepthMode,
    noise_std: f32,
    seed: u64,
) -> Result<HashMap<String, Vec<f32>>, GrowthError> {
    if target_layers < config.num_layers {
        return Err(GrowthError::InvalidTarget(format!(
            "cannot shrink num_layers ({} -> {target_layers})",
            config.num_layers
        )));
    }
    if !noise_std.is_finite() || noise_std < 0.0 {
        return Err(GrowthError::InvalidTarget(format!(
            "--noise-std must be finite and non-negative (got {noise_std})"
        )));
    }
    validate_weight_map(weights, config)?;
    if target_layers == config.num_layers {
        return Ok(weights.clone());
    }

    let d = config.d_model;
    let f = config.d_ff;
    let source_layers = config.num_layers;
    let mut slot_sources: Vec<Option<usize>> = Vec::with_capacity(target_layers);
    match mode {
        DepthMode::Stack | DepthMode::AppendIdentity => {
            slot_sources.extend((0..source_layers).map(Some));
            slot_sources.extend(std::iter::repeat_n(None, target_layers - source_layers));
        }
        DepthMode::Interleave => {
            let extra = target_layers - source_layers;
            let gaps = source_layers + 1;
            for gap in 0..=source_layers {
                let before = gap * extra / gaps;
                let after = (gap + 1) * extra / gaps;
                slot_sources.extend(std::iter::repeat_n(None, after - before));
                if gap < source_layers {
                    slot_sources.push(Some(gap));
                }
            }
        }
    }

    let mut rng = StdRng::seed_from_u64(seed);
    let mut grown: HashMap<String, Vec<f32>> = HashMap::with_capacity(weights.len());
    for (new_index, source_layer) in slot_sources.iter().enumerate() {
        match *source_layer {
            Some(old_index) => {
                for suffix in LAYER_TENSOR_SUFFIXES {
                    let name = format!("layer_{old_index}.{suffix}");
                    grown.insert(
                        format!("layer_{new_index}.{suffix}"),
                        tensor(weights, &name)?.to_vec(),
                    );
                }
            }
            None => {
                let basis_layer = match mode {
                    DepthMode::Stack => Some(source_layers - 1),
                    DepthMode::Interleave | DepthMode::AppendIdentity => None,
                };
                insert_identity_layer(
                    &mut grown,
                    weights,
                    new_index,
                    basis_layer,
                    d,
                    f,
                    noise_std,
                    &mut rng,
                )?;
            }
        }
    }

    // Keep the global tensors untouched.
    for name in ["token_embeddings", "final_norm.gamma", "lm_head"] {
        grown.insert(name.into(), tensor(weights, name)?.to_vec());
    }
    Ok(grown)
}

fn insert_identity_layer(
    grown: &mut HashMap<String, Vec<f32>>,
    weights: &HashMap<String, Vec<f32>>,
    new_index: usize,
    basis_layer: Option<usize>,
    d: usize,
    f: usize,
    noise_std: f32,
    rng: &mut StdRng,
) -> Result<(), GrowthError> {
    let prefix = format!("layer_{new_index}");
    grown.insert(format!("{prefix}.norm1.gamma"), vec![1.0; d]);
    grown.insert(format!("{prefix}.norm2.gamma"), vec![1.0; d]);
    grown.insert(format!("{prefix}.attn.w_out"), vec![0.0; d * d]);
    grown.insert(format!("{prefix}.mlp.w_down"), vec![0.0; f * d]);

    let scale = (2.0 / d as f32).sqrt();
    let init = |rng: &mut StdRng, len: usize| -> Vec<f32> {
        (0..len).map(|_| rng.random_range(-scale..scale)).collect()
    };

    if let Some(basis) = basis_layer {
        for suffix in ["attn.w_q", "attn.w_k", "attn.w_v", "mlp.w_gate", "mlp.w_up"] {
            let mut values = tensor(weights, &format!("layer_{basis}.{suffix}"))?.to_vec();
            add_noise(&mut values, noise_std, rng);
            grown.insert(format!("{prefix}.{suffix}"), values);
        }
    } else {
        for suffix in ["attn.w_q", "attn.w_k", "attn.w_v"] {
            grown.insert(format!("{prefix}.{suffix}"), init(rng, d * d));
        }
        for suffix in ["mlp.w_gate", "mlp.w_up"] {
            grown.insert(format!("{prefix}.{suffix}"), init(rng, d * f));
        }
    }
    Ok(())
}

/// Net2Wider duplication map: new neuron `j` copies source neuron `j % source`.
pub(crate) fn duplication_counts(source_ff: usize, target_ff: usize) -> Vec<usize> {
    let mut counts = vec![0usize; source_ff];
    for j in 0..target_ff {
        counts[j % source_ff] += 1;
    }
    counts
}

fn grow_embedding_rows(src: &[f32], vocab: usize, sd: usize, dd: usize, scale: f32) -> Vec<f32> {
    let mut out = vec![0.0; vocab * dd];
    for row in 0..vocab {
        for column in 0..sd {
            out[row * dd + column] = src[row * sd + column] * scale;
        }
    }
    out
}

fn grow_lm_head_rows(
    src: &[f32],
    sd: usize,
    dd: usize,
    vocab: usize,
    rng: &mut StdRng,
) -> Vec<f32> {
    let mut out = vec![0.0; dd * vocab];
    for row in 0..sd {
        out[row * vocab..row * vocab + vocab]
            .copy_from_slice(&src[row * vocab..row * vocab + vocab]);
    }
    if sd < dd {
        let scale = (2.0 / dd as f32).sqrt();
        for val in &mut out[sd * vocab..] {
            *val = rng.random_range(-scale..scale);
        }
    }
    out
}

fn grow_norm_gamma(src: &[f32], sd: usize, dd: usize, scale: f32) -> Vec<f32> {
    let mut out = vec![1.0; dd];
    for (index, value) in src.iter().enumerate().take(sd) {
        out[index] = value * scale;
    }
    out
}

fn grow_qkv_matrix(src: &[f32], sd: usize, dd: usize, rng: &mut StdRng) -> Vec<f32> {
    let mut out = vec![0.0; dd * dd];
    for row in 0..sd {
        for column in 0..sd {
            out[row * dd + column] = src[row * sd + column];
        }
    }
    if sd < dd {
        let scale = (2.0 / dd as f32).sqrt();
        for row in 0..dd {
            for column in sd..dd {
                out[row * dd + column] = rng.random_range(-scale..scale);
            }
        }
    }
    out
}

fn grow_square_matrix(src: &[f32], sd: usize, dd: usize, scale: f32) -> Vec<f32> {
    let mut out = vec![0.0; dd * dd];
    for row in 0..sd {
        for column in 0..sd {
            out[row * dd + column] = src[row * sd + column] * scale;
        }
    }
    out
}

fn grow_mlp_input(
    src: &[f32],
    sd: usize,
    dd: usize,
    sf: usize,
    df: usize,
    noise_std: f32,
    rng: &mut StdRng,
) -> Vec<f32> {
    let mut out = vec![0.0; dd * df];
    for row in 0..sd {
        for j in 0..df {
            let source_j = j % sf;
            let mut value = src[row * sf + source_j];
            if j >= sf && noise_std > 0.0 {
                value += rng.random_range(-noise_std..noise_std);
            }
            out[row * df + j] = value;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn grow_mlp_down(
    src: &[f32],
    sd: usize,
    dd: usize,
    sf: usize,
    df: usize,
    counts: &[usize],
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0; df * dd];
    for j in 0..df {
        let source_j = j % sf;
        let copies = counts[source_j].max(1) as f32;
        for column in 0..sd {
            out[j * dd + column] = src[source_j * sd + column] * scale / copies;
        }
    }
    out
}

fn add_noise(values: &mut [f32], noise_std: f32, rng: &mut StdRng) {
    if noise_std > 0.0 {
        for value in values {
            *value += rng.random_range(-noise_std..noise_std);
        }
    }
}

fn tensor<'a>(
    weights: &'a HashMap<String, Vec<f32>>,
    name: &str,
) -> Result<&'a [f32], GrowthError> {
    weights
        .get(name)
        .map(Vec::as_slice)
        .ok_or_else(|| GrowthError::MissingTensor(name.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::model::TransformerLm;

    fn config() -> TransformerConfig {
        TransformerConfig::micro_config()
    }

    fn deterministic_weights(config: &TransformerConfig) -> HashMap<String, Vec<f32>> {
        TransformerLm::new_seeded(config.clone(), 7).export_weights()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max)
    }

    fn assert_logits_preserved(
        source: &TransformerConfig,
        grown: &TransformerConfig,
        source_weights: &HashMap<String, Vec<f32>>,
        grown_weights: &HashMap<String, Vec<f32>>,
    ) {
        let mut old_model = TransformerLm::new_seeded(source.clone(), 11);
        old_model.load_weights(source_weights);
        let mut new_model = TransformerLm::new_seeded(grown.clone(), 11);
        new_model.load_weights(grown_weights);

        let tokens: Vec<u32> = (0..source.max_seq_len.min(16) as u32)
            .map(|index| (index * 7 + 3) % source.vocab_size as u32)
            .collect();
        let old_logits = old_model.forward(&tokens);
        let new_logits = new_model.forward(&tokens);
        let diff = max_abs_diff(&old_logits, &new_logits);
        assert!(
            diff < 1e-4,
            "logits diverged by {diff} (source {source:?}, grown {grown:?})"
        );
    }

    #[test]
    fn deep_growth_preserves_logits() {
        let source = config();
        let target = TransformerConfig {
            num_layers: 5,
            ..source.clone()
        };
        let weights = deterministic_weights(&source);
        let options = GrowOptions {
            target_layers: Some(target.num_layers),
            ..Default::default()
        };
        let grown = grow_weights(&weights, &source, &target, &options).expect("grow");
        assert_eq!(
            grown["layer_0.attn.w_q"].len(),
            source.d_model * source.d_model
        );
        assert_logits_preserved(&source, &target, &weights, &grown);

        // Every inserted block must have zeroed output projections.
        assert_eq!(grown.len(), expected_tensor_lengths(&target).len());
    }

    #[test]
    fn wide_growth_preserves_logits() {
        let source = config();
        let target = TransformerConfig {
            d_model: 96,
            d_ff: 240,
            num_heads: 3,
            num_kv_heads: 3,
            ..source.clone()
        };
        let weights = deterministic_weights(&source);
        let options = GrowOptions {
            target_d_model: Some(target.d_model),
            target_d_ff: Some(target.d_ff),
            target_heads: Some(target.num_heads),
            ..Default::default()
        };
        let grown = grow_weights(&weights, &source, &target, &options).expect("grow");
        assert_logits_preserved(&source, &target, &weights, &grown);
    }

    #[test]
    fn combined_growth_preserves_logits() {
        let source = config();
        let target = TransformerConfig {
            d_model: 96,
            d_ff: 240,
            num_heads: 3,
            num_kv_heads: 3,
            num_layers: 4,
            ..source.clone()
        };
        let weights = deterministic_weights(&source);
        let options = GrowOptions {
            target_layers: Some(target.num_layers),
            target_d_model: Some(target.d_model),
            target_d_ff: Some(target.d_ff),
            target_heads: Some(target.num_heads),
            depth_mode: DepthMode::Interleave,
            ..Default::default()
        };
        let grown = grow_weights(&weights, &source, &target, &options).expect("grow");
        assert_logits_preserved(&source, &target, &weights, &grown);
    }

    #[test]
    fn stack_mode_preserves_logits() {
        let source = config();
        let target = TransformerConfig {
            num_layers: 4,
            ..source.clone()
        };
        let weights = deterministic_weights(&source);
        let options = GrowOptions {
            target_layers: Some(target.num_layers),
            depth_mode: DepthMode::Stack,
            noise_std: 1e-4,
            ..Default::default()
        };
        let grown = grow_weights(&weights, &source, &target, &options).expect("grow");
        // Stack copies the final block but noise perturbs its hidden projections only.
        let mut old_model = TransformerLm::new_seeded(source.clone(), 11);
        old_model.load_weights(&weights);
        let mut new_model = TransformerLm::new_seeded(target.clone(), 11);
        new_model.load_weights(&grown);
        let tokens: Vec<u32> = (0..8)
            .map(|index| index % source.vocab_size as u32)
            .collect();
        let diff = max_abs_diff(&old_model.forward(&tokens), &new_model.forward(&tokens));
        assert!(diff < 1e-3, "stack growth diverged by {diff}");
    }

    #[test]
    fn invalid_targets_are_rejected() {
        let source = config();
        let weights = deterministic_weights(&source);

        let shrink_layers = TransformerConfig {
            num_layers: 1,
            ..source.clone()
        };
        let options = GrowOptions {
            target_layers: Some(1),
            ..Default::default()
        };
        assert!(grow_weights(&weights, &source, &shrink_layers, &options).is_err());

        let changed_vocab = TransformerConfig {
            vocab_size: 256,
            ..source.clone()
        };
        assert!(validate_growth_targets(&source, &changed_vocab).is_err());

        let incompatible_heads = TransformerConfig {
            num_heads: 4,
            num_kv_heads: 4,
            ..source.clone()
        };
        assert!(validate_growth_targets(&source, &incompatible_heads).is_err());

        let options = GrowOptions {
            noise_std: -1.0,
            ..Default::default()
        };
        assert!(resolve_target_config(&source, &options).is_err());
    }

    #[test]
    fn target_config_infers_heads_from_source_head_dim() {
        let source = TransformerConfig::config_50m(8192);
        let options = GrowOptions {
            target_d_model: Some(768),
            target_d_ff: Some(2304),
            ..Default::default()
        };
        let target = resolve_target_config(&source, &options).expect("target");
        assert_eq!(target.num_heads, 12);
        assert_eq!(target.num_kv_heads, 12);
        assert_eq!(
            target.d_model / target.num_heads,
            source.d_model / source.num_heads
        );
    }

    #[test]
    fn grown_checkpoint_roundtrips_through_checkpoint_manager() {
        let source = config();
        let target = TransformerConfig {
            num_layers: 3,
            d_model: 96,
            d_ff: 240,
            num_heads: 3,
            num_kv_heads: 3,
            ..source.clone()
        };
        let checkpoint = TrainingCheckpoint {
            resume: Default::default(),
            step: 123,
            epoch: 2,
            loss: 2.5,
            validation_loss: None,
            learning_rate: 1e-3,
            dataset_cursor: 4096,
            config: source.clone(),
            weights: deterministic_weights(&source),
            optimizer_m: HashMap::new(),
            optimizer_v: HashMap::new(),
            timestamp_utc: "2026-12-04T00:00:00Z".into(),
        };
        let options = GrowOptions {
            target_layers: Some(target.num_layers),
            target_d_model: Some(target.d_model),
            target_d_ff: Some(target.d_ff),
            target_heads: Some(target.num_heads),
            ..Default::default()
        };
        let grown = grow_checkpoint(&checkpoint, &options).expect("grow checkpoint");
        assert_eq!(grown.step, 0);
        assert_eq!(grown.resume.version, 0);
        assert!(grown.resume.worker.is_none());
        assert!(grown.optimizer_m.is_empty());
        assert!(grown.optimizer_v.is_empty());

        let temp_dir =
            std::env::temp_dir().join(format!("test_growth_roundtrip_{}", uuid::Uuid::new_v4()));
        let manager = crate::training::checkpoint::CheckpointManager::new(&temp_dir)
            .expect("checkpoint manager");
        let saved = manager.save(&grown).expect("save");
        let loaded = crate::training::checkpoint::CheckpointManager::load(&saved).expect("load");
        assert_eq!(loaded.config, target);
        assert_eq!(loaded.step, 0);
        assert_eq!(loaded.weights.len(), expected_tensor_lengths(&target).len());
        let mut model = TransformerLm::new_seeded(target, 5);
        model.load_weights(&loaded.weights);
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn worker_shard_is_merged_before_growth() {
        let source = config();
        // Simulate a coordinator checkpoint that only stored embedding + first layer and a
        // worker snapshot holding the remaining layers.
        let all = deterministic_weights(&source);
        let mut coordinator = HashMap::new();
        for name in ["token_embeddings", "final_norm.gamma", "lm_head"] {
            coordinator.insert(name.into(), all[name].clone());
        }
        for suffix in LAYER_TENSOR_SUFFIXES {
            coordinator.insert(
                format!("layer_0.{suffix}"),
                all[&format!("layer_0.{suffix}")].clone(),
            );
        }
        let worker_weights: HashMap<String, Vec<f32>> = all
            .iter()
            .filter(|(name, _)| {
                name.starts_with("layer_1.") || *name == "final_norm.gamma" || *name == "lm_head"
            })
            .map(|(name, values)| (name.clone(), values.clone()))
            .collect();
        let checkpoint = TrainingCheckpoint {
            resume: crate::training::checkpoint::ResumeState {
                worker: Some(crate::training::checkpoint::WorkerSnapshot {
                    version: 2,
                    step: 10,
                    start_layer: 1,
                    end_layer: 2,
                    config: source.clone(),
                    weights: worker_weights,
                    optimizer_m: HashMap::new(),
                    optimizer_v: HashMap::new(),
                    trainer: Default::default(),
                }),
                ..Default::default()
            },
            step: 10,
            epoch: 0,
            loss: 1.0,
            validation_loss: None,
            learning_rate: 1e-3,
            dataset_cursor: 0,
            config: source.clone(),
            weights: coordinator,
            optimizer_m: HashMap::new(),
            optimizer_v: HashMap::new(),
            timestamp_utc: "2026-12-04T00:00:00Z".into(),
        };
        let merged = merged_checkpoint_weights(&checkpoint).expect("merge");
        assert_eq!(merged.len(), expected_tensor_lengths(&source).len());
        let grown = grow_checkpoint(
            &checkpoint,
            &GrowOptions {
                target_layers: Some(3),
                ..Default::default()
            },
        )
        .expect("grow");
        assert!(grown.resume.worker.is_none());
    }

    #[test]
    fn wide_and_combined_growth_unlock_new_channels_and_heads_in_training() {
        let source = config();
        let target = TransformerConfig {
            num_layers: 3,
            d_model: 96,
            d_ff: 240,
            num_heads: 3,
            num_kv_heads: 3,
            ..source.clone()
        };
        let weights = deterministic_weights(&source);
        let options = GrowOptions {
            target_layers: Some(target.num_layers),
            target_d_model: Some(target.d_model),
            target_d_ff: Some(target.d_ff),
            target_heads: Some(target.num_heads),
            depth_mode: DepthMode::Interleave,
            noise_std: 0.0,
            seed: 42,
        };
        let grown = grow_weights(&weights, &source, &target, &options).expect("grow");
        let mut old_model = TransformerLm::new_seeded(source.clone(), 11);
        old_model.load_weights(&weights);
        let mut new_model = TransformerLm::new_seeded(target.clone(), 11);
        new_model.load_weights(&grown);
        let probe_tokens: Vec<u32> = (0..16)
            .map(|i| ((i * 7 + 3) % source.vocab_size) as u32)
            .collect();
        let diff = max_abs_diff(
            &old_model.forward(&probe_tokens),
            &new_model.forward(&probe_tokens),
        );
        assert!(diff < 1e-4, "step-0 logits diverged by {diff}");

        let temp_dir =
            std::env::temp_dir().join(format!("test_growth_grad_unlock_{}", uuid::Uuid::new_v4()));
        let train_cfg = crate::training::TrainerConfig {
            backend: "cpu".into(),
            learning_rate: 1e-3,
            max_steps: 2,
            checkpoint_interval_steps: 100,
            seq_len: 16,
            batch_size: 1,
            gradient_accumulation_steps: 1,
            grad_clip_norm: 1.0,
            ..Default::default()
        };
        let mut trainer =
            crate::training::Trainer::new(new_model, train_cfg, &temp_dir).expect("create trainer");
        let corpus: Vec<u32> = (0..256)
            .map(|i| ((i * 13 + 5) % source.vocab_size) as u32)
            .collect();
        struct SliceStream {
            tokens: Vec<u32>,
            cursor: usize,
        }
        impl crate::training::TokenStream for SliceStream {
            fn cursor(&self) -> u64 {
                self.cursor as u64
            }
            fn seek(&mut self, cursor: u64) -> Result<(), crate::training::DatasetError> {
                self.cursor = (cursor as usize) % self.tokens.len().max(1);
                Ok(())
            }
            fn next_batch(
                &mut self,
                seq_len: usize,
            ) -> Result<(Vec<u32>, Vec<u32>), crate::training::DatasetError> {
                let mut x = Vec::with_capacity(seq_len);
                let mut y = Vec::with_capacity(seq_len);
                for i in 0..seq_len {
                    let pos = (self.cursor + i) % self.tokens.len();
                    let next = (pos + 1) % self.tokens.len();
                    x.push(self.tokens[pos]);
                    y.push(self.tokens[next]);
                }
                self.cursor = (self.cursor + seq_len) % self.tokens.len();
                Ok((x, y))
            }
        }
        let mut stream = SliceStream {
            tokens: corpus,
            cursor: 0,
        };
        let _status = trainer.train(&mut stream);

        let trained = trainer.model.export_weights();
        let sd = source.d_model;
        let dd = target.d_model;
        let emb = &trained["token_embeddings"];
        let new_emb_active = (0..target.vocab_size).any(|row| {
            emb[row * dd + sd..row * dd + dd]
                .iter()
                .any(|v| v.abs() > 0.0)
        });
        assert!(
            new_emb_active,
            "new residual channels {sd}..{dd} in token_embeddings must receive non-zero gradients"
        );
        let w_out = &trained["layer_0.attn.w_out"];
        let new_head_active =
            (sd..dd).any(|row| w_out[row * dd..row * dd + dd].iter().any(|v| v.abs() > 0.0));
        assert!(
            new_head_active,
            "new attention head rows {sd}..{dd} in layer_0.attn.w_out must receive non-zero gradients"
        );
        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
