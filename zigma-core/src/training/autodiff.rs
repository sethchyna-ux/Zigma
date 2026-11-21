//! Differentiable implementation of the inference architecture. No custom GPU
//! operations enter this graph without a corresponding backward implementation.
use super::model::TransformerConfig;
use super::trainer::TrainerConfig;
use burn::tensor::{activation, Device, Int, Tensor, TensorData};
use std::collections::HashMap;

pub type Weights = HashMap<String, Vec<f32>>;

pub struct DifferentiableModel {
    pub config: TransformerConfig,
    pub device: Device,
    pub params: HashMap<String, Tensor<2>>,
}

pub fn values<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>, String> {
    t.try_into_data()
        .map_err(|e| format!("Tensor execution/readback failed: {e}"))?
        .try_to_vec::<f32>()
        .map_err(|e| format!("Expected FP32 tensor data: {e}"))
}

impl DifferentiableModel {
    pub fn new(
        config: &TransformerConfig,
        weights: &Weights,
        device: Device,
    ) -> Result<Self, String> {
        Self::new_for_stage(config, weights, device, 0..config.num_layers, true, true)
    }

    pub fn new_for_stage(
        config: &TransformerConfig,
        weights: &Weights,
        device: Device,
        layer_range: std::ops::Range<usize>,
        include_embeddings: bool,
        include_head: bool,
    ) -> Result<Self, String> {
        config.validate()?;
        // Enable balanced gradient checkpointing so Burn does not pin every
        // intermediate layer activation and one-hot logit matrix in VRAM.
        let device = device.autodiff().gradient_checkpointing();
        let mut params = HashMap::new();
        for (name, data) in weights {
            let (rows, cols, keep) = if name == "token_embeddings" {
                (config.vocab_size, config.d_model, include_embeddings)
            } else if name == "lm_head" {
                (config.d_model, config.vocab_size, include_head)
            } else if name == "final_norm.gamma" {
                (1, config.d_model, include_head)
            } else if let Some(layer) = name.strip_prefix("layer_") {
                let (number, suffix) = layer
                    .split_once('.')
                    .ok_or_else(|| format!("Invalid parameter {name}"))?;
                let index: usize = number
                    .parse()
                    .map_err(|_| format!("Invalid layer {name}"))?;
                if index >= config.num_layers {
                    return Err(format!("Out-of-range layer {name}"));
                }
                let in_stage = layer_range.contains(&index);
                match suffix {
                    "norm1.gamma" | "norm2.gamma" => (1, config.d_model, in_stage),
                    "attn.w_q" | "attn.w_k" | "attn.w_v" | "attn.w_out" => {
                        (config.d_model, config.d_model, in_stage)
                    }
                    "mlp.w_gate" | "mlp.w_up" => (config.d_model, config.d_ff, in_stage),
                    "mlp.w_down" => (config.d_ff, config.d_model, in_stage),
                    _ => return Err(format!("Unknown parameter {name}")),
                }
            } else {
                return Err(format!("Unknown parameter {name}"));
            };
            if rows.checked_mul(cols) != Some(data.len()) || data.iter().any(|v| !v.is_finite()) {
                return Err(format!("Invalid parameter {name}"));
            }
            if keep {
                let t = Tensor::from_data(TensorData::new(data.clone(), [rows, cols]), &device)
                    .require_grad();
                params.insert(name.clone(), t);
            }
        }
        Ok(Self {
            config: config.clone(),
            device,
            params,
        })
    }

    fn p(&self, name: &str) -> Tensor<2> {
        self.params[name].clone()
    }
    pub fn tensor(&self, data: &[f32], rows: usize, cols: usize) -> Tensor<2> {
        Tensor::from_data(TensorData::new(data.to_vec(), [rows, cols]), &self.device)
    }
    pub fn embeddings(&self, tokens: &[u32]) -> Tensor<2> {
        let ids = Tensor::<1, Int>::from_data(
            TensorData::new(
                tokens.iter().map(|&t| t as i64).collect::<Vec<_>>(),
                [tokens.len()],
            ),
            &self.device,
        );
        self.p("token_embeddings").select(0, ids)
    }
    fn norm(&self, x: Tensor<2>, name: &str) -> Tensor<2> {
        let inv = ((x.clone() * x.clone()).mean_dim(1) + self.config.rms_norm_eps)
            .sqrt()
            .recip();
        x * inv * self.p(name)
    }
    fn rope_tables(&self, batch_size: usize, seq: usize) -> (Tensor<4>, Tensor<4>) {
        let heads = self.config.num_heads;
        let pairs = self.config.d_model / heads / 2;
        // Keep two trigonometric buffers and two views regardless of model width.
        // Per-column tensors caused fusion kernels to exceed Metal's binding limit.
        let mut cos = Vec::with_capacity(seq * pairs);
        let mut sin = Vec::with_capacity(seq * pairs);
        for pos in 0..seq {
            for pair in 0..pairs {
                let theta = self.config.rope_theta.powf(-(pair as f32) / pairs as f32);
                let (s, c) = (pos as f32 * theta).sin_cos();
                cos.push(c);
                sin.push(s);
            }
        }
        let cos = Tensor::<4>::from_data(TensorData::new(cos, [seq, 1, pairs, 1]), &self.device);
        let sin = Tensor::<4>::from_data(TensorData::new(sin, [seq, 1, pairs, 1]), &self.device);
        if batch_size > 1 {
            (cos.repeat_dim(0, batch_size), sin.repeat_dim(0, batch_size))
        } else {
            (cos, sin)
        }
    }
    fn apply_rope_cached(
        &self,
        x: Tensor<2>,
        total_rows: usize,
        cos: &Tensor<4>,
        sin: &Tensor<4>,
    ) -> Tensor<2> {
        let heads = self.config.num_heads;
        let pairs = self.config.d_model / heads / 2;
        let x = x.reshape([total_rows, heads, pairs, 2]);
        let even = x.clone().slice([0..total_rows, 0..heads, 0..pairs, 0..1]);
        let odd = x.slice([0..total_rows, 0..heads, 0..pairs, 1..2]);
        let rotated_even = even.clone() * cos.clone() - odd.clone() * sin.clone();
        let rotated_odd = even * sin.clone() + odd * cos.clone();
        Tensor::cat(vec![rotated_even, rotated_odd], 3).reshape([total_rows, self.config.d_model])
    }
    pub fn layers(&self, x: Tensor<2>, start: usize, end: usize) -> Tensor<2> {
        let [seq, _dm] = x.dims();
        self.layers_batched(x, 1, seq, start, end)
    }
    pub fn layers_batched(
        &self,
        mut x: Tensor<2>,
        batch_size: usize,
        seq: usize,
        start: usize,
        end: usize,
    ) -> Tensor<2> {
        let [total_rows, dm] = x.dims();
        debug_assert_eq!(total_rows, batch_size * seq);
        let hd = dm / self.config.num_heads;
        let (cos, sin) = self.rope_tables(batch_size, seq);
        let mask_data: Vec<f32> = (0..seq * seq)
            .map(|i| {
                if i % seq > i / seq {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect();
        let mask =
            Tensor::<4>::from_data(TensorData::new(mask_data, [1, 1, seq, seq]), &self.device);
        let scale = (hd as f32).sqrt();
        for layer in start..end {
            let prefix = format!("layer_{layer}");
            let z = self.norm(x.clone(), &format!("{prefix}.norm1.gamma"));
            let q = self.apply_rope_cached(
                z.clone().matmul(self.p(&format!("{prefix}.attn.w_q"))),
                total_rows,
                &cos,
                &sin,
            );
            let k = self.apply_rope_cached(
                z.clone().matmul(self.p(&format!("{prefix}.attn.w_k"))),
                total_rows,
                &cos,
                &sin,
            );
            let v = z.matmul(self.p(&format!("{prefix}.attn.w_v")));
            let q = q
                .reshape([batch_size, seq, self.config.num_heads, hd])
                .swap_dims(1, 2);
            let k = k
                .reshape([batch_size, seq, self.config.num_heads, hd])
                .swap_dims(1, 2);
            let v = v
                .reshape([batch_size, seq, self.config.num_heads, hd])
                .swap_dims(1, 2);
            let scores = q.matmul(k.transpose()) / scale + mask.clone();
            let attention = activation::softmax(scores, 3)
                .matmul(v)
                .swap_dims(1, 2)
                .reshape([total_rows, dm]);
            x = x + attention.matmul(self.p(&format!("{prefix}.attn.w_out")));
            let z = self.norm(x.clone(), &format!("{prefix}.norm2.gamma"));
            let gate = z.clone().matmul(self.p(&format!("{prefix}.mlp.w_gate")));
            let up = z.matmul(self.p(&format!("{prefix}.mlp.w_up")));
            let hidden = gate.clone() * activation::sigmoid(gate) * up;
            x = x + hidden.matmul(self.p(&format!("{prefix}.mlp.w_down")));
        }
        x
    }
    pub fn head(&self, x: Tensor<2>) -> Tensor<2> {
        self.norm(x, "final_norm.gamma").matmul(self.p("lm_head"))
    }
    pub fn loss(&self, logits: Tensor<2>, targets: &[u32]) -> Tensor<1> {
        let ids = Tensor::<1, Int>::from_data(
            TensorData::new(
                targets.iter().map(|&t| t as i64).collect::<Vec<_>>(),
                [targets.len()],
            ),
            &self.device,
        )
        .unsqueeze_dim::<2>(1);
        -activation::log_softmax(logits, 1).gather(1, ids).sum() / targets.len() as f32
    }
    pub fn gradients(&self, loss: Tensor<1>) -> Result<Weights, String> {
        let mut grads = loss.backward();
        let mut result = Weights::with_capacity(self.params.len());
        for (name, tensor) in &self.params {
            if let Some(gradient) = tensor.grad_remove(&mut grads) {
                result.insert(
                    name.clone(),
                    values(gradient).map_err(|e| format!("Gradient {name}: {e}"))?,
                );
            }
        }
        drop(grads);
        Ok(result)
    }
}

impl Drop for DifferentiableModel {
    fn drop(&mut self) {
        // 1. Release all parameter tensor handles first
        self.params.clear();
        // 2. Synchronize pending GPU execution streams and reclaim pooled VRAM pages
        let _ = self.device.sync();
        self.device.memory_cleanup();
    }
}

pub fn validate_batch(
    config: &TransformerConfig,
    tokens: &[u32],
    targets: &[u32],
) -> Result<(), String> {
    if tokens.is_empty()
        || tokens.len() != targets.len()
        || tokens.len() > config.max_seq_len
        || tokens
            .iter()
            .chain(targets)
            .any(|&t| t as usize >= config.vocab_size)
    {
        return Err("Invalid sequence length or out-of-vocabulary token".into());
    }
    Ok(())
}

/// Computes the squared global L2 norm of all gradient tensors in `gradients`.
pub fn grad_norm_sq(gradients: &Weights) -> f64 {
    gradients
        .values()
        .map(|v| crate::compute::zig_kernels::grad_norm_sq_f64(v))
        .sum::<f64>()
}

/// Checks that `gradients` is non-empty and every element and its square are finite.
pub fn check_gradients_finite(gradients: &Weights) -> bool {
    !gradients.is_empty()
        && gradients
            .values()
            .all(|g| crate::compute::zig_kernels::check_grad_sq_finite_f32(g))
}

/// Computes the multiplicative clip scale factor for a pre-clip `global_norm`
/// against `max_norm`. Returns `1.0` when clipping is disabled or not triggered.
pub fn compute_grad_clip_scale(global_norm: f64, max_norm: f64) -> f32 {
    if max_norm > 0.0 && max_norm.is_finite() && global_norm > max_norm && global_norm.is_finite() {
        (max_norm / global_norm) as f32
    } else {
        1.0
    }
}

/// Scales every tensor in `gradients` in-place by `scale`.
pub fn scale_gradients(gradients: &mut Weights, scale: f32) {
    if (scale - 1.0).abs() <= f32::EPSILON {
        return;
    }
    for grad in gradients.values_mut() {
        crate::compute::zig_kernels::scale_f32(grad, scale);
    }
}

/// Validates optimizer configuration, parameter shapes, and buffer finiteness
/// before mutating any weights or optimizer moments.
pub fn validate_adamw_inputs(
    weights: &Weights,
    gradients: &Weights,
    m: &Weights,
    v: &Weights,
    config: &TrainerConfig,
) -> Result<(), String> {
    if gradients.is_empty()
        || config.learning_rate <= 0.0
        || !config.learning_rate.is_finite()
        || !(0.0..1.0).contains(&config.beta1)
        || !(0.0..1.0).contains(&config.beta2)
        || config.eps <= 0.0
        || !config.eps.is_finite()
        || !config.weight_decay.is_finite()
    {
        return Err("Invalid optimizer configuration or empty gradients".into());
    }
    for (name, g) in gradients {
        let w = weights
            .get(name)
            .ok_or_else(|| format!("Unknown parameter {name}"))?;
        if g.len() != w.len()
            || !crate::compute::zig_kernels::check_finite_f32(w)
            || !crate::compute::zig_kernels::check_grad_sq_finite_f32(g)
            || m.get(name).is_some_and(|b| {
                b.len() != w.len() || !crate::compute::zig_kernels::check_finite_f32(b)
            })
            || v.get(name).is_some_and(|b| {
                b.len() != w.len() || !crate::compute::zig_kernels::check_finite_f32(b)
            })
        {
            return Err(format!("Invalid gradient/optimizer buffer for {name}"));
        }
    }
    Ok(())
}

/// One optimizer implementation shared by local and split training. Validate the
/// entire update before changing any weights or optimizer buffers.
pub fn adamw(
    weights: &mut Weights,
    gradients: &Weights,
    m: &mut Weights,
    v: &mut Weights,
    config: &TrainerConfig,
    step: usize,
) -> Result<(), String> {
    validate_adamw_inputs(weights, gradients, m, v, config)?;
    let b1 = config.beta1 as f32;
    let b2 = config.beta2 as f32;
    let one_minus_b1 = 1.0 - b1;
    let one_minus_b2 = 1.0 - b2;
    let inv_c1 = 1.0 / (1.0 - b1.powf((step + 1) as f32));
    let inv_c2 = 1.0 / (1.0 - b2.powf((step + 1) as f32));
    let lr = config.learning_rate as f32;
    let wd = config.weight_decay as f32;
    let eps = config.eps as f32;
    for (name, g) in gradients {
        let Some(w) = weights.get_mut(name) else {
            return Err(format!("Unknown parameter {name}"));
        };
        let ms = m.entry(name.clone()).or_insert_with(|| vec![0.0; w.len()]);
        let vs = v.entry(name.clone()).or_insert_with(|| vec![0.0; w.len()]);
        crate::compute::zig_kernels::adamw_step_f32(
            w,
            g,
            ms,
            vs,
            b1,
            one_minus_b1,
            b2,
            one_minus_b2,
            inv_c1,
            inv_c2,
            lr,
            wd,
            eps,
        );
    }
    Ok(())
}

/// Clips the global L2 norm of `gradients` in-place to at most `max_norm` when
/// `max_norm` is positive and finite. Always returns the pre-clip global L2 norm.
pub fn clip_grad_norm(gradients: &mut Weights, max_norm: f64) -> f64 {
    let norm = grad_norm_sq(gradients).sqrt();
    let scale = compute_grad_clip_scale(norm, max_norm);
    scale_gradients(gradients, scale);
    norm
}
