use crate::compute::split_mode::{LoraApplyMode, SplitMode};
use serde::{Deserialize, Serialize};
use std::fmt;
use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
pub enum LoraMathError {
    #[error("LoRA rank must be positive")]
    InvalidRank,
    #[error("base weight length {actual} does not match {rows}x{cols} ({expected})")]
    WeightLength {
        actual: usize,
        rows: usize,
        cols: usize,
        expected: usize,
    },
    #[error("LoRA A length {actual} does not match input_dim x rank ({expected})")]
    ALength { actual: usize, expected: usize },
    #[error("LoRA B length {actual} does not match rank x output_dim ({expected})")]
    BLength { actual: usize, expected: usize },
    #[error("activation length {actual} does not match batch x input_dim ({expected})")]
    ActivationLength { actual: usize, expected: usize },
}

/// Applies `W += (A * B) * scale` in-place, with A laid out `[input, rank]`
/// and B laid out `[rank, output]`. This is the static `--lora-apply-mode
/// immediately` operation used for unsharded tensors.
pub fn apply_static_patch(
    weight: &mut [f32],
    rows: usize,
    cols: usize,
    a: &[f32],
    b: &[f32],
    rank: usize,
    scale: f32,
) -> Result<(), LoraMathError> {
    validate_lora_shapes(weight.len(), rows, cols, a, b, rank)?;
    for row in 0..rows {
        for col in 0..cols {
            let mut delta = 0.0f32;
            for component in 0..rank {
                delta += a[row * rank + component] * b[component * cols + col];
            }
            weight[row * cols + col] += delta * scale;
        }
    }
    Ok(())
}

/// Computes the runtime activation delta `X * A * B * scale`, with X laid out
/// `[batch, input]`. The caller adds the returned matrix to the base projection.
pub fn runtime_activation_delta(
    activations: &[f32],
    batch: usize,
    input_dim: usize,
    output_dim: usize,
    a: &[f32],
    b: &[f32],
    rank: usize,
    scale: f32,
) -> Result<Vec<f32>, LoraMathError> {
    if batch == 0 || input_dim == 0 || output_dim == 0 {
        return Err(LoraMathError::InvalidRank);
    }
    if activations.len() != batch * input_dim {
        return Err(LoraMathError::ActivationLength {
            actual: activations.len(),
            expected: batch * input_dim,
        });
    }
    validate_lora_shapes(input_dim * output_dim, input_dim, output_dim, a, b, rank)?;
    let mut output = vec![0.0f32; batch * output_dim];
    for row in 0..batch {
        for component in 0..rank {
            let mut projected = 0.0f32;
            for input in 0..input_dim {
                projected += activations[row * input_dim + input] * a[input * rank + component];
            }
            for col in 0..output_dim {
                output[row * output_dim + col] +=
                    projected * b[component * output_dim + col] * scale;
            }
        }
    }
    Ok(output)
}

fn validate_lora_shapes(
    weight_len: usize,
    rows: usize,
    cols: usize,
    a: &[f32],
    b: &[f32],
    rank: usize,
) -> Result<(), LoraMathError> {
    if rank == 0 {
        return Err(LoraMathError::InvalidRank);
    }
    if weight_len != rows * cols {
        return Err(LoraMathError::WeightLength {
            actual: weight_len,
            rows,
            cols,
            expected: rows * cols,
        });
    }
    if a.len() != rows * rank {
        return Err(LoraMathError::ALength {
            actual: a.len(),
            expected: rows * rank,
        });
    }
    if b.len() != rank * cols {
        return Err(LoraMathError::BLength {
            actual: b.len(),
            expected: rank * cols,
        });
    }
    Ok(())
}

/// Target tensor classification within the model architecture.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorMetadata {
    pub name: String,
    pub layer_index: Option<usize>,
    pub is_row_split: bool,
    pub shape: Vec<usize>,
}

impl TensorMetadata {
    pub fn new(
        name: impl Into<String>,
        layer_index: Option<usize>,
        is_row_split: bool,
        shape: Vec<usize>,
    ) -> Self {
        Self {
            name: name.into(),
            layer_index,
            is_row_split,
            shape,
        }
    }
}

/// Metadata describing a loaded LoRA adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraAdapter {
    pub name: String,
    pub rank: usize,
    pub alpha: f32,
    pub target_modules: Vec<String>,
}

/// Materialized low-rank weights for one named model tensor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraPatch {
    pub tensor_name: String,
    pub input_dim: usize,
    pub output_dim: usize,
    pub rank: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub scale: f32,
}

impl LoraAdapter {
    pub fn new(
        name: impl Into<String>,
        rank: usize,
        alpha: f32,
        target_modules: Vec<String>,
    ) -> Self {
        Self {
            name: name.into(),
            rank,
            alpha,
            target_modules,
        }
    }

    /// Scaling factor alpha / rank
    pub fn scaling_factor(&self) -> f32 {
        if self.rank == 0 {
            1.0
        } else {
            self.alpha / self.rank as f32
        }
    }

    /// Checks if a given tensor name matches any targeted module
    pub fn targets_tensor(&self, tensor_name: &str) -> bool {
        self.target_modules.iter().any(|m| tensor_name.contains(m))
    }
}

/// Action determined for an individual model tensor targeted by LoRA.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoraTensorAction {
    /// In-place static patching into host/device weight memory buffer before execution.
    PatchedStatically,
    /// Dynamic activation-level forward pass addition (y = xW + x(BA)*scale).
    EvaluatedAtRuntime,
    /// Tensor is row-split and immediate static patching was requested; skipped with warning.
    SkippedWithWarning { reason: String },
}

/// Status report for an individual tensor targeted by LoRA.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoraTensorResolution {
    pub tensor_name: String,
    pub is_row_split: bool,
    pub action: LoraTensorAction,
    pub effective_mode: LoraApplyMode,
}

/// Diagnostic warning emitted during LoRA plan formulation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoraDiagnosticWarning {
    pub tensor_name: String,
    pub message: String,
}

impl fmt::Display for LoraDiagnosticWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[LoRA Warning] {}: {}", self.tensor_name, self.message)
    }
}

/// Resolved LoRA patch groups ready for execution according to a `LoraApplicationPlan`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ResolvedLoraPatches {
    pub static_patches: Vec<LoraPatch>,
    pub runtime_patches: Vec<LoraPatch>,
    pub skipped_warnings: Vec<String>,
}

/// Canonical `(layer_index, tensor_role)` key bridging HuggingFace-style planner tensor
/// names (`model.layers.0.self_attn.q_proj.weight`) and Zigma runtime tensor names
/// (`layer_0.attn.w_q`).
pub fn canonical_lora_tensor_key(name: &str) -> Option<(Option<usize>, &'static str)> {
    if let Some(rest) = name.strip_prefix("layer_") {
        let (idx_str, suffix) = rest.split_once('.')?;
        let layer_idx = idx_str.parse::<usize>().ok()?;
        let role = match suffix {
            "attn.w_q" => "q_proj",
            "attn.w_k" => "k_proj",
            "attn.w_v" => "v_proj",
            "attn.w_out" => "out_proj",
            "mlp.w_gate" => "gate_proj",
            "mlp.w_up" => "up_proj",
            "mlp.w_down" => "down_proj",
            _ => return None,
        };
        return Some((Some(layer_idx), role));
    }
    if let Some(rest) = name.strip_prefix("model.layers.") {
        let (idx_str, suffix) = rest.split_once('.')?;
        let layer_idx = idx_str.parse::<usize>().ok()?;
        let role = match suffix {
            "self_attn.q_proj.weight" | "self_attn.q_proj" => "q_proj",
            "self_attn.k_proj.weight" | "self_attn.k_proj" => "k_proj",
            "self_attn.v_proj.weight" | "self_attn.v_proj" => "v_proj",
            "self_attn.out_proj.weight"
            | "self_attn.o_proj.weight"
            | "self_attn.out_proj"
            | "self_attn.o_proj" => "out_proj",
            "mlp.gate_proj.weight" | "mlp.gate_proj" => "gate_proj",
            "mlp.up_proj.weight" | "mlp.up_proj" => "up_proj",
            "mlp.down_proj.weight" | "mlp.down_proj" => "down_proj",
            _ => return None,
        };
        return Some((Some(layer_idx), role));
    }
    match name {
        "token_embeddings" | "model.embed_tokens.weight" | "embed_tokens" => {
            Some((None, "embed_tokens"))
        }
        "lm_head" | "lm_head.weight" => Some((None, "lm_head")),
        _ => None,
    }
}

/// Comprehensive plan for applying LoRA adapters under the active split mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraApplicationPlan {
    pub requested_mode: LoraApplyMode,
    #[serde(default)]
    pub split_mode: SplitMode,
    pub adapter_name: String,
    #[serde(default)]
    pub rank: usize,
    #[serde(default)]
    pub alpha: f32,
    #[serde(default)]
    pub target_modules: Vec<String>,
    pub scaling_factor: f32,
    pub resolutions: Vec<LoraTensorResolution>,
    pub warnings: Vec<LoraDiagnosticWarning>,
    pub static_patches_count: usize,
    pub runtime_evaluations_count: usize,
    pub skipped_count: usize,
}

impl LoraApplicationPlan {
    /// Formulates a LoRA application plan by evaluating model tensors against the active split mode and LoRA mode.
    ///
    /// Rules:
    /// - Under `--split-mode layer`:
    ///   - `Immediately`: patches all target tensors statically in device memory.
    ///   - `Runtime`: routes target tensors to runtime activation addition.
    /// - Under `--split-mode row`:
    ///   - Direct static patching CANNOT alter row-split tensors.
    ///   - If `LoraApplyMode::Runtime` (default): all row-split tensors are evaluated dynamically at runtime.
    ///   - If `LoraApplyMode::Immediately` is explicitly specified: emits an explicit diagnostic warning
    ///     and skips static patching on row-split tensors (while non-split tensors can still be patched immediately).
    pub fn build(
        adapter: &LoraAdapter,
        model_tensors: &[TensorMetadata],
        split_mode: SplitMode,
        requested_mode: Option<LoraApplyMode>,
    ) -> Self {
        // When not explicitly passed, row split defaults to Runtime, layer split defaults to Immediately
        let effective_default = match split_mode {
            SplitMode::Layer => LoraApplyMode::Immediately,
            SplitMode::Row => LoraApplyMode::Runtime,
        };
        let mode = requested_mode.unwrap_or(effective_default);

        let mut resolutions = Vec::new();
        let mut warnings = Vec::new();
        let mut static_count = 0usize;
        let mut runtime_count = 0usize;
        let mut skipped_count = 0usize;

        for tensor in model_tensors {
            if !adapter.targets_tensor(&tensor.name) {
                continue;
            }

            match (split_mode, mode) {
                (SplitMode::Layer, LoraApplyMode::Immediately) => {
                    resolutions.push(LoraTensorResolution {
                        tensor_name: tensor.name.clone(),
                        is_row_split: false,
                        action: LoraTensorAction::PatchedStatically,
                        effective_mode: LoraApplyMode::Immediately,
                    });
                    static_count += 1;
                }
                (SplitMode::Layer, LoraApplyMode::Runtime) => {
                    resolutions.push(LoraTensorResolution {
                        tensor_name: tensor.name.clone(),
                        is_row_split: false,
                        action: LoraTensorAction::EvaluatedAtRuntime,
                        effective_mode: LoraApplyMode::Runtime,
                    });
                    runtime_count += 1;
                }
                (SplitMode::Row, LoraApplyMode::Runtime) => {
                    // Safe runtime evaluation for row-split tensors
                    resolutions.push(LoraTensorResolution {
                        tensor_name: tensor.name.clone(),
                        is_row_split: tensor.is_row_split,
                        action: LoraTensorAction::EvaluatedAtRuntime,
                        effective_mode: LoraApplyMode::Runtime,
                    });
                    runtime_count += 1;
                }
                (SplitMode::Row, LoraApplyMode::Immediately) => {
                    if tensor.is_row_split {
                        // Sliced weight tensor across GPUs cannot be patched in-place statically
                        let reason = format!(
                            "Direct static patching cannot alter row-split tensor '{}'; skipping in-place modification under --split-mode row.",
                            tensor.name
                        );
                        warnings.push(LoraDiagnosticWarning {
                            tensor_name: tensor.name.clone(),
                            message: reason.clone(),
                        });
                        resolutions.push(LoraTensorResolution {
                            tensor_name: tensor.name.clone(),
                            is_row_split: true,
                            action: LoraTensorAction::SkippedWithWarning { reason },
                            effective_mode: LoraApplyMode::Runtime,
                        });
                        skipped_count += 1;
                    } else {
                        // Non-split tensor (e.g. unpartitioned embedding or norm) can still be patched immediately
                        resolutions.push(LoraTensorResolution {
                            tensor_name: tensor.name.clone(),
                            is_row_split: false,
                            action: LoraTensorAction::PatchedStatically,
                            effective_mode: LoraApplyMode::Immediately,
                        });
                        static_count += 1;
                    }
                }
            }
        }

        Self {
            requested_mode: mode,
            split_mode,
            adapter_name: adapter.name.clone(),
            rank: adapter.rank,
            alpha: adapter.alpha,
            target_modules: adapter.target_modules.clone(),
            scaling_factor: adapter.scaling_factor(),
            resolutions,
            warnings,
            static_patches_count: static_count,
            runtime_evaluations_count: runtime_count,
            skipped_count,
        }
    }

    /// Classifies concrete materialized `LoraPatch` weights according to this plan's
    /// per-tensor resolutions (`PatchedStatically`, `EvaluatedAtRuntime`, or `SkippedWithWarning`).
    /// Fails loudly if a patch targets a tensor not covered by the execution plan.
    pub fn resolve_patches(&self, patches: &[LoraPatch]) -> Result<ResolvedLoraPatches, String> {
        let mut resolved = ResolvedLoraPatches::default();
        for patch in patches {
            let patch_key = canonical_lora_tensor_key(&patch.tensor_name);
            let matching = self.resolutions.iter().find(|res| {
                res.tensor_name == patch.tensor_name
                    || patch_key.is_some()
                        && canonical_lora_tensor_key(&res.tensor_name) == patch_key
            });
            let Some(resolution) = matching else {
                return Err(format!(
                    "LoRA patch '{}' is not covered by execution plan adapter '{}' (targeted resolutions: {})",
                    patch.tensor_name,
                    self.adapter_name,
                    self.resolutions.len()
                ));
            };
            match &resolution.action {
                LoraTensorAction::PatchedStatically => {
                    resolved.static_patches.push(patch.clone());
                }
                LoraTensorAction::EvaluatedAtRuntime => {
                    resolved.runtime_patches.push(patch.clone());
                }
                LoraTensorAction::SkippedWithWarning { reason } => {
                    resolved.skipped_warnings.push(reason.clone());
                }
            }
        }
        Ok(resolved)
    }
}

#[cfg(test)]
mod math_tests {
    use super::*;

    #[test]
    fn static_patch_matches_low_rank_product() {
        let mut weight = vec![1.0; 2 * 3];
        let a = vec![1.0, 2.0, 3.0, 4.0]; // [2, 2]
        let b = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0]; // [2, 3]
        apply_static_patch(&mut weight, 2, 3, &a, &b, 2, 0.5).unwrap();
        assert_eq!(weight, vec![3.25, 4.0, 4.75, 5.75, 7.5, 9.25]);
    }

    #[test]
    fn runtime_delta_matches_static_delta_on_activation() {
        let activations = vec![1.0, 2.0, 3.0, 4.0]; // [2, 2]
        let a = vec![1.0, 0.0, 0.0, 1.0];
        let b = vec![2.0, 3.0, 4.0, 5.0];
        let delta = runtime_activation_delta(&activations, 2, 2, 2, &a, &b, 2, 1.0).unwrap();
        assert_eq!(delta, vec![10.0, 13.0, 22.0, 29.0]);
    }

    #[test]
    fn plan_resolves_static_runtime_and_skipped_patches_across_naming_conventions() {
        let adapter = LoraAdapter::new("style", 2, 4.0, vec!["q_proj".into(), "down_proj".into()]);
        let meta = vec![
            TensorMetadata::new(
                "model.layers.0.self_attn.q_proj.weight",
                Some(0),
                false,
                vec![8, 8],
            ),
            TensorMetadata::new(
                "model.layers.0.mlp.down_proj.weight",
                Some(0),
                true,
                vec![16, 8],
            ),
        ];

        let q_patch = LoraPatch {
            tensor_name: "layer_0.attn.w_q".into(),
            input_dim: 8,
            output_dim: 8,
            rank: 2,
            a: vec![0.1; 16],
            b: vec![0.2; 16],
            scale: 1.0,
        };
        let down_patch = LoraPatch {
            tensor_name: "layer_0.mlp.w_down".into(),
            input_dim: 16,
            output_dim: 8,
            rank: 2,
            a: vec![0.1; 32],
            b: vec![0.2; 16],
            scale: 1.0,
        };

        let layer_plan = LoraApplicationPlan::build(
            &adapter,
            &meta,
            SplitMode::Layer,
            Some(LoraApplyMode::Immediately),
        );
        let res_layer = layer_plan
            .resolve_patches(&[q_patch.clone(), down_patch.clone()])
            .expect("layer plan resolves both");
        assert_eq!(res_layer.static_patches.len(), 2);
        assert!(res_layer.runtime_patches.is_empty());

        let row_runtime_plan = LoraApplicationPlan::build(
            &adapter,
            &meta,
            SplitMode::Row,
            Some(LoraApplyMode::Runtime),
        );
        let res_row_runtime = row_runtime_plan
            .resolve_patches(&[q_patch.clone(), down_patch.clone()])
            .expect("row runtime resolves both");
        assert!(res_row_runtime.static_patches.is_empty());
        assert_eq!(res_row_runtime.runtime_patches.len(), 2);

        let row_imm_plan = LoraApplicationPlan::build(
            &adapter,
            &meta,
            SplitMode::Row,
            Some(LoraApplyMode::Immediately),
        );
        let res_row_imm = row_imm_plan
            .resolve_patches(&[q_patch, down_patch])
            .expect("row immediate handles non-split vs row-split");
        assert_eq!(res_row_imm.static_patches.len(), 1);
        assert_eq!(res_row_imm.skipped_warnings.len(), 1);

        let unmatched = LoraPatch {
            tensor_name: "layer_1.attn.w_q".into(),
            input_dim: 8,
            output_dim: 8,
            rank: 2,
            a: vec![0.1; 16],
            b: vec![0.2; 16],
            scale: 1.0,
        };
        assert!(layer_plan.resolve_patches(&[unmatched]).is_err());
    }
}
