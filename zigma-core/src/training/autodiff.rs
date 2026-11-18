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
        config.validate()?;
        // Enable balanced gradient checkpointing so Burn does not pin every
        // intermediate layer activation and one-hot logit matrix in VRAM.
        let device = device.autodiff().gradient_checkpointing();
        let mut params = HashMap::new();
        for (name, data) in weights {
            let (rows, cols) = if name == "token_embeddings" {
                (config.vocab_size, config.d_model)
            } else if name == "lm_head" {
                (config.d_model, config.vocab_size)
            } else if name == "final_norm.gamma" {
                (1, config.d_model)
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
                match suffix {
                    "norm1.gamma" | "norm2.gamma" => (1, config.d_model),
                    "attn.w_q" | "attn.w_k" | "attn.w_v" | "attn.w_out" => {
                        (config.d_model, config.d_model)
                    }
                    "mlp.w_gate" | "mlp.w_up" => (config.d_model, config.d_ff),
                    "mlp.w_down" => (config.d_ff, config.d_model),
                    _ => return Err(format!("Unknown parameter {name}")),
                }
            } else {
                return Err(format!("Unknown parameter {name}"));
            };
            if rows.checked_mul(cols) != Some(data.len()) || data.iter().any(|v| !v.is_finite()) {
                return Err(format!("Invalid parameter {name}"));
            }
            let t = Tensor::from_data(TensorData::new(data.clone(), [rows, cols]), &device)
                .require_grad();
            params.insert(name.clone(), t);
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
        let inv = (x.clone().powf_scalar(2.0).mean_dim(1) + self.config.rms_norm_eps)
            .sqrt()
            .recip();
        x * inv * self.p(name)
    }
    fn rope(&self, x: Tensor<2>, seq: usize) -> Tensor<2> {
        let heads = self.config.num_heads;
        let pairs = self.config.d_model / heads / 2;
        // Keep two trigonometric buffers and two views regardless of model width.
        // Per-column tensors caused fusion kernels to exceed Metal's binding limit.
        let mut cos = Vec::with_capacity(seq * pairs);
        let mut sin = Vec::with_capacity(seq * pairs);
        for pos in 0..seq {
            for pair in 0..pairs {
                let theta = self.config.rope_theta.powf(-(pair as f32) / pairs as f32);
                let angle = pos as f32 * theta;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        let cos = Tensor::<4>::from_data(TensorData::new(cos, [seq, 1, pairs, 1]), &self.device);
        let sin = Tensor::<4>::from_data(TensorData::new(sin, [seq, 1, pairs, 1]), &self.device);
        let x = x.reshape([seq, heads, pairs, 2]);
        let even = x.clone().slice([0..seq, 0..heads, 0..pairs, 0..1]);
        let odd = x.slice([0..seq, 0..heads, 0..pairs, 1..2]);
        let rotated_even = even.clone() * cos.clone() - odd.clone() * sin.clone();
        let rotated_odd = even * sin + odd * cos;
        Tensor::cat(vec![rotated_even, rotated_odd], 3).reshape([seq, self.config.d_model])
    }
    pub fn layers(&self, mut x: Tensor<2>, start: usize, end: usize) -> Tensor<2> {
        let [seq, dm] = x.dims();
        let hd = dm / self.config.num_heads;
        let mask: Vec<f32> = (0..seq * seq)
            .map(|i| {
                if i % seq > i / seq {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect();
        for layer in start..end {
            let prefix = format!("layer_{layer}");
            let z = self.norm(x.clone(), &format!("{prefix}.norm1.gamma"));
            let q = self.rope(z.clone().matmul(self.p(&format!("{prefix}.attn.w_q"))), seq);
            let k = self.rope(z.clone().matmul(self.p(&format!("{prefix}.attn.w_k"))), seq);
            let v = z.matmul(self.p(&format!("{prefix}.attn.w_v")));
            // Batched attention also bounds the binding count independently of heads.
            let q = q.reshape([seq, self.config.num_heads, hd]).swap_dims(0, 1);
            let k = k.reshape([seq, self.config.num_heads, hd]).swap_dims(0, 1);
            let v = v.reshape([seq, self.config.num_heads, hd]).swap_dims(0, 1);
            let mask =
                Tensor::<3>::from_data(TensorData::new(mask.clone(), [1, seq, seq]), &self.device);
            let scores = q.matmul(k.transpose()) / (hd as f32).sqrt() + mask;
            let attention = activation::softmax(scores, 2)
                .matmul(v)
                .swap_dims(0, 1)
                .reshape([seq, dm]);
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
        let vocab = self.config.vocab_size;
        let mut onehot = vec![0.0; targets.len() * vocab];
        for (i, &t) in targets.iter().enumerate() {
            onehot[i * vocab + t as usize] = 1.0;
        }
        let labels = self.tensor(&onehot, targets.len(), vocab);
        -(activation::log_softmax(logits, 1) * labels).sum() / targets.len() as f32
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
        let _ = self.device.sync();
        self.device.memory_cleanup();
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
            || g.iter().chain(w).any(|x| !x.is_finite())
            || g.iter().any(|x| !(x * x).is_finite())
            || m.get(name)
                .is_some_and(|b| b.len() != w.len() || b.iter().any(|x| !x.is_finite()))
            || v.get(name)
                .is_some_and(|b| b.len() != w.len() || b.iter().any(|x| !x.is_finite()))
        {
            return Err(format!("Invalid gradient/optimizer buffer for {name}"));
        }
    }
    let b1 = config.beta1 as f32;
    let b2 = config.beta2 as f32;
    let c1 = 1.0 - b1.powf((step + 1) as f32);
    let c2 = 1.0 - b2.powf((step + 1) as f32);
    for (name, g) in gradients {
        let w = weights.get_mut(name).unwrap();
        let ms = m.entry(name.clone()).or_insert_with(|| vec![0.0; w.len()]);
        let vs = v.entry(name.clone()).or_insert_with(|| vec![0.0; w.len()]);
        for i in 0..w.len() {
            ms[i] = b1 * ms[i] + (1.0 - b1) * g[i];
            vs[i] = b2 * vs[i] + (1.0 - b2) * g[i] * g[i];
            w[i] -= config.learning_rate as f32
                * (ms[i] / c1 / ((vs[i] / c2).sqrt() + config.eps as f32)
                    + config.weight_decay as f32 * w[i]);
        }
    }
    Ok(())
}
