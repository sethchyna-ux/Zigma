#![allow(clippy::needless_range_loop)]

use rand::RngCore;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Architectural configuration for the Decoder-Only Autoregressive Transformer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
}

impl Default for TransformerConfig {
    fn default() -> Self {
        // Lightweight, agile configuration suited for local rapid training & edge deployment
        Self {
            vocab_size: 1024,
            d_model: 256,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 4,
            d_ff: 680, // ~8/3 d_model
            max_seq_len: 256,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        }
    }
}

impl TransformerConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size == 0
            || self.d_model == 0
            || self.num_layers == 0
            || self.d_ff == 0
            || self.num_heads == 0
            || self.max_seq_len == 0
            || !self.d_model.is_multiple_of(self.num_heads)
            || !(self.d_model / self.num_heads).is_multiple_of(2)
            || self.num_kv_heads != self.num_heads
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
        {
            return Err("Invalid transformer dimensions/configuration; grouped-query attention is unsupported".into());
        }
        Ok(())
    }

    /// Creates a minimal micro-model for smoke-tests and fast pipeline verification.
    pub fn micro_config() -> Self {
        Self {
            vocab_size: 128,
            d_model: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            d_ff: 160,
            max_seq_len: 64,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        }
    }

    /// Creates a 15-Million parameter model suited for byte or character level tokens.
    /// Deep architecture: 8 layers (4 on Mac, 4 on Arch GPU), d_model 384, d_ff 1024 (~14.4M params).
    pub fn config_15m_char(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            d_model: 384,
            num_layers: 8,
            num_heads: 6,
            num_kv_heads: 6,
            d_ff: 1024,
            max_seq_len: 128,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        }
    }

    /// Creates a 15-Million parameter model suited for GPT-2 BPE subword tokens (vocab 50,257).
    /// Broad architecture: 6 layers (3 on Mac, 3 on Arch GPU), d_model 128, d_ff 340 (~14.0M params).
    pub fn config_15m_bpe() -> Self {
        Self {
            vocab_size: 50257,
            d_model: 128,
            num_layers: 6,
            num_heads: 4,
            num_kv_heads: 4,
            d_ff: 340,
            max_seq_len: 256,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        }
    }

    /// Creates a 50-Million parameter model suited for high-capacity GPU cluster training (6 GB VRAM).
    /// Deep architecture: 12 layers (6 on Mac, 6 on Arch GPU), d_model 512, d_ff 2048, 8 heads (~50.6M params).
    pub fn config_50m(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            d_model: 512,
            num_layers: 12,
            num_heads: 8,
            num_kv_heads: 8,
            d_ff: 2048,
            max_seq_len: 512,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        }
    }

    /// Parameter count calculation.
    pub fn parameter_count(&self) -> usize {
        let embedding_params = self.vocab_size * self.d_model;
        let per_layer_norm = self.d_model * 2;
        let head_dim = self.d_model / self.num_heads;
        let q_params = self.d_model * (self.num_heads * head_dim);
        let k_params = self.d_model * (self.num_kv_heads * head_dim);
        let v_params = self.d_model * (self.num_kv_heads * head_dim);
        let out_params = (self.num_heads * head_dim) * self.d_model;
        let attn_params = q_params + k_params + v_params + out_params;

        // SwiGLU: w_gate, w_up, w_down
        let ffn_params = (self.d_model * self.d_ff) * 2 + (self.d_ff * self.d_model);

        let per_layer = per_layer_norm + attn_params + ffn_params;
        let final_norm = self.d_model;
        let lm_head = self.d_model * self.vocab_size;

        embedding_params + (per_layer * self.num_layers) + final_norm + lm_head
    }
}

/// 2D Matrix parameter tensor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParamMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

/// Computes `out = x * w` for row vector `x: [k]` and row-major `w: [k, n]`.
#[inline]
pub(crate) fn matmul_vec_row_major(x: &[f32], w: &[f32], k: usize, n: usize, out: &mut [f32]) {
    crate::compute::zig_kernels::gemv_row_major_f32(x, w, k, n, out);
}

/// Accumulates `out[d] = sum_j scores[j] * v[j * d_model + head_offset + d]` contiguously across `d`.
#[inline]
fn accumulate_weighted_v(
    scores: &[f32],
    v: &[f32],
    d_model: usize,
    head_offset: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    crate::compute::zig_kernels::accumulate_weighted_v_f32(
        scores,
        v,
        d_model,
        head_offset,
        head_dim,
        out,
    );
}

impl ParamMatrix {
    pub fn new(rows: usize, cols: usize, init_scale: f32) -> Self {
        let size = rows * cols;
        let mut data = Vec::with_capacity(size);

        let mut rng = rand::rngs::StdRng::from_entropy();
        // Kaiming / Xavier uniform initialization
        for _ in 0..size {
            let u = (rng.next_u32() as f32) / (u32::MAX as f32);
            let val = (u * 2.0 - 1.0) * init_scale;
            data.push(val);
        }

        Self { rows, cols, data }
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        let size = rows * cols;
        Self {
            rows,
            cols,
            data: vec![0.0; size],
        }
    }

    pub fn ones(rows: usize, cols: usize) -> Self {
        let size = rows * cols;
        Self {
            rows,
            cols,
            data: vec![1.0; size],
        }
    }
}

/// Root-Mean-Square Normalization (RMSNorm) module.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RmsNorm {
    pub d_model: usize,
    pub eps: f32,
    pub gamma: ParamMatrix,
}

impl RmsNorm {
    pub fn new(d_model: usize, eps: f32) -> Self {
        Self {
            d_model,
            eps,
            gamma: ParamMatrix::ones(1, d_model),
        }
    }

    /// Forward pass normalizing vectors along the hidden dimension.
    pub fn forward(&self, x: &[f32], seq_len: usize) -> Vec<f32> {
        let mut out = vec![0.0; x.len()];
        if seq_len > 0 && self.d_model > 0 {
            crate::compute::zig_kernels::rmsnorm_f32(
                x,
                &self.gamma.data,
                seq_len,
                self.d_model,
                self.eps,
                &mut out,
            );
        }
        out
    }
}

/// SwiGLU Feed-Forward Network layer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwiGluMlp {
    pub d_model: usize,
    pub d_ff: usize,
    pub w_gate: ParamMatrix,
    pub w_up: ParamMatrix,
    pub w_down: ParamMatrix,
}

impl SwiGluMlp {
    pub fn new(d_model: usize, d_ff: usize) -> Self {
        let scale = (2.0 / (d_model as f32)).sqrt();
        Self {
            d_model,
            d_ff,
            w_gate: ParamMatrix::new(d_model, d_ff, scale),
            w_up: ParamMatrix::new(d_model, d_ff, scale),
            w_down: ParamMatrix::new(d_ff, d_model, (2.0 / (d_ff as f32)).sqrt()),
        }
    }

    /// Forward computation: (SiLU(x * w_gate) * (x * w_up)) * w_down
    pub fn forward(&self, x: &[f32], seq_len: usize) -> Vec<f32> {
        let mut out = vec![0.0; seq_len * self.d_model];
        let mut gate = vec![0.0; self.d_ff];
        let mut up = vec![0.0; self.d_ff];
        let mut hidden = vec![0.0; self.d_ff];

        for s in 0..seq_len {
            let in_offset = s * self.d_model;
            let x_vec = &x[in_offset..in_offset + self.d_model];

            matmul_vec_row_major(x_vec, &self.w_gate.data, self.d_model, self.d_ff, &mut gate);
            matmul_vec_row_major(x_vec, &self.w_up.data, self.d_model, self.d_ff, &mut up);
            crate::compute::zig_kernels::swiglu_f32(&gate, &up, &mut hidden);

            let out_offset = s * self.d_model;
            matmul_vec_row_major(
                &hidden,
                &self.w_down.data,
                self.d_ff,
                self.d_model,
                &mut out[out_offset..out_offset + self.d_model],
            );
        }
        out
    }

    pub fn forward_row_parallel(
        &self,
        x: &[f32],
        seq_len: usize,
        shard_fractions: &[f64],
    ) -> Result<Vec<f32>, crate::compute::TensorParallelError> {
        let gate = crate::compute::row_parallel_matmul(
            x,
            &self.w_gate.data,
            seq_len,
            self.d_model,
            self.d_ff,
            shard_fractions,
        )?;
        let up = crate::compute::row_parallel_matmul(
            x,
            &self.w_up.data,
            seq_len,
            self.d_model,
            self.d_ff,
            shard_fractions,
        )?;
        let mut hidden = vec![0.0; seq_len * self.d_ff];
        for index in 0..hidden.len() {
            let silu = gate[index] / (1.0 + (-gate[index]).exp());
            hidden[index] = silu * up[index];
        }
        crate::compute::row_parallel_matmul(
            &hidden,
            &self.w_down.data,
            seq_len,
            self.d_ff,
            self.d_model,
            shard_fractions,
        )
    }
}

/// Causal Self-Attention with Rotary Position Embeddings (RoPE).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CausalAttention {
    pub d_model: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub w_q: ParamMatrix,
    pub w_k: ParamMatrix,
    pub w_v: ParamMatrix,
    pub w_out: ParamMatrix,
    pub rope_theta: f32,
}

impl CausalAttention {
    pub fn new(d_model: usize, num_heads: usize, rope_theta: f32) -> Self {
        let head_dim = d_model / num_heads;
        let scale = (2.0 / (d_model as f32)).sqrt();
        Self {
            d_model,
            num_heads,
            head_dim,
            w_q: ParamMatrix::new(d_model, d_model, scale),
            w_k: ParamMatrix::new(d_model, d_model, scale),
            w_v: ParamMatrix::new(d_model, d_model, scale),
            w_out: ParamMatrix::new(d_model, d_model, scale),
            rope_theta,
        }
    }

    /// Forward pass with causal attention mask (no attending to future tokens).
    pub fn forward(&self, x: &[f32], seq_len: usize) -> Vec<f32> {
        let mut q = vec![0.0; seq_len * self.d_model];
        let mut k = vec![0.0; seq_len * self.d_model];
        let mut v = vec![0.0; seq_len * self.d_model];

        // Linear projections: Q, K, V
        for s in 0..seq_len {
            let offset = s * self.d_model;
            let in_slice = &x[offset..offset + self.d_model];
            matmul_vec_row_major(
                in_slice,
                &self.w_q.data,
                self.d_model,
                self.d_model,
                &mut q[offset..offset + self.d_model],
            );
            matmul_vec_row_major(
                in_slice,
                &self.w_k.data,
                self.d_model,
                self.d_model,
                &mut k[offset..offset + self.d_model],
            );
            matmul_vec_row_major(
                in_slice,
                &self.w_v.data,
                self.d_model,
                self.d_model,
                &mut v[offset..offset + self.d_model],
            );
        }

        // Apply Rotary Position Embeddings (RoPE) to Q and K
        self.apply_rope(&mut q, seq_len);
        self.apply_rope(&mut k, seq_len);

        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let mut attn_out = vec![0.0; seq_len * self.d_model];
        let mut scores = vec![f32::NEG_INFINITY; seq_len];

        // Multi-head scaled dot-product attention
        for h in 0..self.num_heads {
            let head_offset = h * self.head_dim;

            for i in 0..seq_len {
                let qi_offset = i * self.d_model + head_offset;
                let qi = &q[qi_offset..qi_offset + self.head_dim];

                let mut max_score = f32::NEG_INFINITY;

                // Causal constraint: j <= i
                for j in 0..=i {
                    let kj_offset = j * self.d_model + head_offset;
                    let kj = &k[kj_offset..kj_offset + self.head_dim];

                    let mut dot = 0.0;
                    for d in 0..self.head_dim {
                        dot += qi[d] * kj[d];
                    }
                    let score = dot * scale;
                    scores[j] = score;
                    if score > max_score {
                        max_score = score;
                    }
                }

                // Stable softmax over 0..=i
                let mut sum_exp = 0.0;
                for j in 0..=i {
                    scores[j] = (scores[j] - max_score).exp();
                    sum_exp += scores[j];
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                for j in 0..=i {
                    scores[j] *= inv_sum;
                }

                // Weighted sum of V
                let out_offset = i * self.d_model + head_offset;
                accumulate_weighted_v(
                    &scores[..=i],
                    &v,
                    self.d_model,
                    head_offset,
                    self.head_dim,
                    &mut attn_out[out_offset..out_offset + self.head_dim],
                );
            }
        }

        // Output projection
        let mut final_out = vec![0.0; seq_len * self.d_model];
        for s in 0..seq_len {
            let offset = s * self.d_model;
            matmul_vec_row_major(
                &attn_out[offset..offset + self.d_model],
                &self.w_out.data,
                self.d_model,
                self.d_model,
                &mut final_out[offset..offset + self.d_model],
            );
        }

        final_out
    }

    pub fn forward_row_parallel(
        &self,
        x: &[f32],
        seq_len: usize,
        shard_fractions: &[f64],
    ) -> Result<Vec<f32>, crate::compute::TensorParallelError> {
        let mut q = crate::compute::row_parallel_matmul(
            x,
            &self.w_q.data,
            seq_len,
            self.d_model,
            self.d_model,
            shard_fractions,
        )?;
        let mut k = crate::compute::row_parallel_matmul(
            x,
            &self.w_k.data,
            seq_len,
            self.d_model,
            self.d_model,
            shard_fractions,
        )?;
        let v = crate::compute::row_parallel_matmul(
            x,
            &self.w_v.data,
            seq_len,
            self.d_model,
            self.d_model,
            shard_fractions,
        )?;
        self.apply_rope(&mut q, seq_len);
        self.apply_rope(&mut k, seq_len);
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let mut attn_out = vec![0.0; seq_len * self.d_model];
        for h in 0..self.num_heads {
            let head_offset = h * self.head_dim;
            for i in 0..seq_len {
                let qi_offset = i * self.d_model + head_offset;
                let qi = &q[qi_offset..qi_offset + self.head_dim];
                let mut scores = vec![f32::NEG_INFINITY; seq_len];
                let mut max_score = f32::NEG_INFINITY;
                for j in 0..=i {
                    let kj_offset = j * self.d_model + head_offset;
                    let kj = &k[kj_offset..kj_offset + self.head_dim];
                    let score = qi
                        .iter()
                        .zip(kj)
                        .map(|(left, right)| left * right)
                        .sum::<f32>()
                        * scale;
                    scores[j] = score;
                    max_score = max_score.max(score);
                }
                let mut sum_exp = 0.0;
                for score in scores.iter_mut().take(i + 1) {
                    *score = (*score - max_score).exp();
                    sum_exp += *score;
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                for score in scores.iter_mut().take(i + 1) {
                    *score *= inv_sum;
                }
                let out_offset = i * self.d_model + head_offset;
                accumulate_weighted_v(
                    &scores[..=i],
                    &v,
                    self.d_model,
                    head_offset,
                    self.head_dim,
                    &mut attn_out[out_offset..out_offset + self.head_dim],
                );
            }
        }
        crate::compute::row_parallel_matmul(
            &attn_out,
            &self.w_out.data,
            seq_len,
            self.d_model,
            self.d_model,
            shard_fractions,
        )
    }

    fn apply_rope(&self, tensor: &mut [f32], seq_len: usize) {
        let half = self.head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| {
                self.rope_theta
                    .powf(-((2 * i) as f32) / (self.head_dim as f32))
            })
            .collect();
        let mut cos_sin = Vec::with_capacity(half);
        for s in 0..seq_len {
            let pos = s as f32;
            cos_sin.clear();
            for &theta in &inv_freq {
                let (sin, cos) = (pos * theta).sin_cos();
                cos_sin.push((cos, sin));
            }
            for h in 0..self.num_heads {
                let head_offset = s * self.d_model + h * self.head_dim;
                for (i, &(cos, sin)) in cos_sin.iter().enumerate() {
                    let idx0 = head_offset + 2 * i;
                    let idx1 = idx0 + 1;
                    let x0 = tensor[idx0];
                    let x1 = tensor[idx1];
                    tensor[idx0] = x0 * cos - x1 * sin;
                    tensor[idx1] = x0 * sin + x1 * cos;
                }
            }
        }
    }

    /// Applies Rotary Position Embeddings (RoPE) to a single token vector (1 x d_model) at a given position.
    pub fn apply_rope_single_pos(&self, tensor: &mut [f32], pos: usize) {
        let half = self.head_dim / 2;
        let pos_f = pos as f32;
        let cos_sin: Vec<(f32, f32)> = (0..half)
            .map(|i| {
                let theta = self
                    .rope_theta
                    .powf(-((2 * i) as f32) / (self.head_dim as f32));
                let (sin, cos) = (pos_f * theta).sin_cos();
                (cos, sin)
            })
            .collect();
        for h in 0..self.num_heads {
            let head_offset = h * self.head_dim;
            for (i, &(cos, sin)) in cos_sin.iter().enumerate() {
                let idx0 = head_offset + 2 * i;
                let idx1 = idx0 + 1;
                let x0 = tensor[idx0];
                let x1 = tensor[idx1];
                tensor[idx0] = x0 * cos - x1 * sin;
                tensor[idx1] = x0 * sin + x1 * cos;
            }
        }
    }
}

/// A single Transformer block with Pre-RMSNorm and residual connections.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerBlock {
    pub norm1: RmsNorm,
    pub attn: CausalAttention,
    pub norm2: RmsNorm,
    pub mlp: SwiGluMlp,
}

impl TransformerBlock {
    pub fn new(cfg: &TransformerConfig) -> Self {
        Self {
            norm1: RmsNorm::new(cfg.d_model, cfg.rms_norm_eps),
            attn: CausalAttention::new(cfg.d_model, cfg.num_heads, cfg.rope_theta),
            norm2: RmsNorm::new(cfg.d_model, cfg.rms_norm_eps),
            mlp: SwiGluMlp::new(cfg.d_model, cfg.d_ff),
        }
    }

    pub fn forward(&self, x: &[f32], seq_len: usize) -> Vec<f32> {
        // x1 = x + attn(norm1(x))
        let norm1_out = self.norm1.forward(x, seq_len);
        let attn_out = self.attn.forward(&norm1_out, seq_len);
        let mut x1 = vec![0.0; x.len()];
        for i in 0..x.len() {
            x1[i] = x[i] + attn_out[i];
        }

        // x2 = x1 + mlp(norm2(x1))
        let norm2_out = self.norm2.forward(&x1, seq_len);
        let mlp_out = self.mlp.forward(&norm2_out, seq_len);
        let mut x2 = vec![0.0; x.len()];
        for i in 0..x.len() {
            x2[i] = x1[i] + mlp_out[i];
        }

        x2
    }

    pub fn forward_row_parallel(
        &self,
        x: &[f32],
        seq_len: usize,
        shard_fractions: &[f64],
    ) -> Result<Vec<f32>, crate::compute::TensorParallelError> {
        let norm1_out = self.norm1.forward(x, seq_len);
        let attn_out = self
            .attn
            .forward_row_parallel(&norm1_out, seq_len, shard_fractions)?;
        let mut x1 = vec![0.0; x.len()];
        for index in 0..x.len() {
            x1[index] = x[index] + attn_out[index];
        }
        let norm2_out = self.norm2.forward(&x1, seq_len);
        let mlp_out = self
            .mlp
            .forward_row_parallel(&norm2_out, seq_len, shard_fractions)?;
        let mut x2 = vec![0.0; x.len()];
        for index in 0..x.len() {
            x2[index] = x1[index] + mlp_out[index];
        }
        Ok(x2)
    }

    /// Executes the Transformer block with GPU hardware acceleration via WgpuEngine.
    /// Performs QKV, Attention output, RMSNorm 1 & 2, SwiGLU gate/up/down projections on the GPU.
    pub async fn forward_gpu(
        &self,
        x: &[f32],
        seq_len: usize,
        gpu: &crate::compute::WgpuEngine,
    ) -> Result<Vec<f32>, crate::compute::WgpuComputeError> {
        let d_model = self.attn.d_model;
        let d_ff = self.mlp.d_ff;

        // 1. RMSNorm 1 on GPU
        let norm1_out = gpu
            .rmsnorm(x, &self.norm1.gamma.data, seq_len, d_model, self.norm1.eps)
            .await?;

        // 2. Q, K, V linear projections on GPU
        let mut q = gpu
            .matmul(&norm1_out, &self.attn.w_q.data, seq_len, d_model, d_model)
            .await?;
        let mut k = gpu
            .matmul(&norm1_out, &self.attn.w_k.data, seq_len, d_model, d_model)
            .await?;
        let v = gpu
            .matmul(&norm1_out, &self.attn.w_v.data, seq_len, d_model, d_model)
            .await?;

        // 3. Apply RoPE
        self.attn.apply_rope(&mut q, seq_len);
        self.attn.apply_rope(&mut k, seq_len);

        // 4. Scaled Dot-Product Causal Attention
        let scale = 1.0 / (self.attn.head_dim as f32).sqrt();
        let mut attn_out = vec![0.0; seq_len * d_model];

        for h in 0..self.attn.num_heads {
            let head_offset = h * self.attn.head_dim;
            for i in 0..seq_len {
                let qi_offset = i * d_model + head_offset;
                let qi = &q[qi_offset..qi_offset + self.attn.head_dim];

                let mut scores = vec![f32::NEG_INFINITY; seq_len];
                let mut max_score = f32::NEG_INFINITY;
                for j in 0..=i {
                    let kj_offset = j * d_model + head_offset;
                    let kj = &k[kj_offset..kj_offset + self.attn.head_dim];
                    let mut dot = 0.0;
                    for d in 0..self.attn.head_dim {
                        dot += qi[d] * kj[d];
                    }
                    let s = dot * scale;
                    scores[j] = s;
                    if s > max_score {
                        max_score = s;
                    }
                }

                let mut sum_exp = 0.0;
                for j in 0..=i {
                    scores[j] = (scores[j] - max_score).exp();
                    sum_exp += scores[j];
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                for j in 0..=i {
                    scores[j] *= inv_sum;
                }

                let out_offset = i * d_model + head_offset;
                accumulate_weighted_v(
                    &scores[..=i],
                    &v,
                    d_model,
                    head_offset,
                    self.attn.head_dim,
                    &mut attn_out[out_offset..out_offset + self.attn.head_dim],
                );
            }
        }

        // 5. Output projection on GPU
        let final_attn = gpu
            .matmul(&attn_out, &self.attn.w_out.data, seq_len, d_model, d_model)
            .await?;

        // 6. First residual: x1 = x + final_attn
        let mut x1 = vec![0.0; x.len()];
        for i in 0..x.len() {
            x1[i] = x[i] + final_attn[i];
        }

        // 7. RMSNorm 2 on GPU
        let norm2_out = gpu
            .rmsnorm(
                &x1,
                &self.norm2.gamma.data,
                seq_len,
                d_model,
                self.norm2.eps,
            )
            .await?;

        // 8. SwiGLU: w_gate and w_up on GPU
        let gate = gpu
            .matmul(&norm2_out, &self.mlp.w_gate.data, seq_len, d_model, d_ff)
            .await?;
        let up = gpu
            .matmul(&norm2_out, &self.mlp.w_up.data, seq_len, d_model, d_ff)
            .await?;

        let mut hidden = vec![0.0; seq_len * d_ff];
        for i in 0..hidden.len() {
            let g = gate[i];
            let silu = g / (1.0 + (-g).exp());
            hidden[i] = silu * up[i];
        }

        // 9. w_down projection on GPU
        let mlp_out = gpu
            .matmul(&hidden, &self.mlp.w_down.data, seq_len, d_ff, d_model)
            .await?;

        // 10. Second residual: x2 = x1 + mlp_out
        let mut x2 = vec![0.0; x.len()];
        for i in 0..x.len() {
            x2[i] = x1[i] + mlp_out[i];
        }

        Ok(x2)
    }

    /// Forward pass for a single token decoding step utilizing an active layer KV-cache.
    /// Eliminates full-sequence recomputation: O(current_len) attention dot-products
    /// and O(1) FFN computation instead of O(seq_len^2).
    pub fn forward_step(
        &self,
        x: &[f32],
        pos: usize,
        cache: &mut crate::training::kv_cache::LayerKvCache,
    ) -> Vec<f32> {
        let d_model = self.attn.d_model;
        let d_ff = self.mlp.d_ff;

        // 1. RMSNorm 1
        let norm1_out = self.norm1.forward(x, 1);

        // 2. Q, K, V linear projections (1 x d_model)
        let mut q = vec![0.0; d_model];
        let mut k = vec![0.0; d_model];
        let mut v = vec![0.0; d_model];

        matmul_vec_row_major(&norm1_out, &self.attn.w_q.data, d_model, d_model, &mut q);
        matmul_vec_row_major(&norm1_out, &self.attn.w_k.data, d_model, d_model, &mut k);
        matmul_vec_row_major(&norm1_out, &self.attn.w_v.data, d_model, d_model, &mut v);

        // 3. Apply RoPE to current token Q and K
        self.attn.apply_rope_single_pos(&mut q, pos);
        self.attn.apply_rope_single_pos(&mut k, pos);

        // 4. Append K and V into the layer KV-cache
        let active_slot = cache.append(&k, &v);
        let cached_len = active_slot + 1;

        // 5. Scaled Dot-Product Attention against all cached tokens 0..cached_len
        let scale = 1.0 / (self.attn.head_dim as f32).sqrt();
        let mut attn_out = vec![0.0; d_model];
        let mut scores = vec![f32::NEG_INFINITY; cached_len];

        for h in 0..self.attn.num_heads {
            let head_offset = h * self.attn.head_dim;
            let q_head = &q[head_offset..head_offset + self.attn.head_dim];

            let mut max_score = f32::NEG_INFINITY;

            for j in 0..cached_len {
                let kj_offset = j * d_model + head_offset;
                let kj = &cache.k_cache[kj_offset..kj_offset + self.attn.head_dim];

                let mut dot = 0.0;
                for d in 0..self.attn.head_dim {
                    dot += q_head[d] * kj[d];
                }
                let s = dot * scale;
                scores[j] = s;
                if s > max_score {
                    max_score = s;
                }
            }

            let mut sum_exp = 0.0;
            for j in 0..cached_len {
                scores[j] = (scores[j] - max_score).exp();
                sum_exp += scores[j];
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            for j in 0..cached_len {
                scores[j] *= inv_sum;
            }

            accumulate_weighted_v(
                &scores[..cached_len],
                &cache.v_cache,
                d_model,
                head_offset,
                self.attn.head_dim,
                &mut attn_out[head_offset..head_offset + self.attn.head_dim],
            );
        }

        // 6. Output projection
        let mut final_attn = vec![0.0; d_model];
        matmul_vec_row_major(
            &attn_out,
            &self.attn.w_out.data,
            d_model,
            d_model,
            &mut final_attn,
        );

        // 7. Residual connection 1: x1 = x + final_attn
        let mut x1 = vec![0.0; d_model];
        for i in 0..d_model {
            x1[i] = x[i] + final_attn[i];
        }

        // 8. RMSNorm 2
        let norm2_out = self.norm2.forward(&x1, 1);

        // 9. SwiGLU MLP
        let mut gate = vec![0.0; d_ff];
        let mut up = vec![0.0; d_ff];
        matmul_vec_row_major(&norm2_out, &self.mlp.w_gate.data, d_model, d_ff, &mut gate);
        matmul_vec_row_major(&norm2_out, &self.mlp.w_up.data, d_model, d_ff, &mut up);

        let mut hidden = vec![0.0; d_ff];
        for f in 0..d_ff {
            let g = gate[f];
            let silu = g / (1.0 + (-g).exp());
            hidden[f] = silu * up[f];
        }

        let mut mlp_out = vec![0.0; d_model];
        matmul_vec_row_major(&hidden, &self.mlp.w_down.data, d_ff, d_model, &mut mlp_out);

        // 10. Residual connection 2: x2 = x1 + mlp_out
        let mut x2 = vec![0.0; d_model];
        for i in 0..d_model {
            x2[i] = x1[i] + mlp_out[i];
        }

        x2
    }

    /// Forward pass for a single token decoding step utilizing GPU acceleration and an active KV-cache.
    pub async fn forward_step_gpu(
        &self,
        x: &[f32],
        pos: usize,
        cache: &mut crate::training::kv_cache::LayerKvCache,
        gpu: &crate::compute::WgpuEngine,
    ) -> Result<Vec<f32>, crate::compute::WgpuComputeError> {
        let d_model = self.attn.d_model;
        let d_ff = self.mlp.d_ff;

        // 1. RMSNorm 1 on GPU
        let norm1_out = gpu
            .rmsnorm(x, &self.norm1.gamma.data, 1, d_model, self.norm1.eps)
            .await?;

        // 2. Q, K, V linear projections on GPU (1 x d_model)
        let mut q = gpu
            .matmul(&norm1_out, &self.attn.w_q.data, 1, d_model, d_model)
            .await?;
        let mut k = gpu
            .matmul(&norm1_out, &self.attn.w_k.data, 1, d_model, d_model)
            .await?;
        let v = gpu
            .matmul(&norm1_out, &self.attn.w_v.data, 1, d_model, d_model)
            .await?;

        // 3. Apply RoPE to Q and K
        self.attn.apply_rope_single_pos(&mut q, pos);
        self.attn.apply_rope_single_pos(&mut k, pos);

        // 4. Append into KV-Cache
        let active_slot = cache.append(&k, &v);
        let cached_len = active_slot + 1;

        // 5. Scaled dot-product attention over cached tokens
        let scale = 1.0 / (self.attn.head_dim as f32).sqrt();
        let mut attn_out = vec![0.0; d_model];

        for h in 0..self.attn.num_heads {
            let head_offset = h * self.attn.head_dim;
            let q_head = &q[head_offset..head_offset + self.attn.head_dim];

            if self.attn.head_dim <= 256 {
                let mut k_head = Vec::with_capacity(cached_len * self.attn.head_dim);
                let mut v_head = Vec::with_capacity(cached_len * self.attn.head_dim);
                for j in 0..cached_len {
                    let offset = j * d_model + head_offset;
                    k_head.extend_from_slice(&cache.k_cache[offset..offset + self.attn.head_dim]);
                    v_head.extend_from_slice(&cache.v_cache[offset..offset + self.attn.head_dim]);
                }
                let custom = crate::compute::cubecl::portable_kernels::flash_attention_decode(
                    gpu,
                    q_head,
                    &k_head,
                    &v_head,
                    cached_len,
                    self.attn.head_dim,
                    cached_len - 1,
                )
                .await
                .map_err(|error| {
                    crate::compute::WgpuComputeError::DimensionMismatch(error.to_string())
                })?;
                let final_row = custom.as_slice();
                if gpu.compare_kernels {
                    let scale = 1.0 / (self.attn.head_dim as f32).sqrt();
                    let mut scores = Vec::with_capacity(cached_len);
                    for j in 0..cached_len {
                        let offset = j * d_model + head_offset;
                        let dot = q_head
                            .iter()
                            .zip(&cache.k_cache[offset..offset + self.attn.head_dim])
                            .map(|(&query, &key)| query * key)
                            .sum::<f32>();
                        scores.push(dot * scale);
                    }
                    let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let weights: Vec<f32> = scores
                        .iter()
                        .map(|&score| (score - max_score).exp())
                        .collect();
                    let normalizer = weights.iter().sum::<f32>();
                    for (d, &actual) in final_row.iter().enumerate() {
                        let expected = weights
                            .iter()
                            .enumerate()
                            .map(|(j, &weight)| {
                                weight * cache.v_cache[j * d_model + head_offset + d]
                            })
                            .sum::<f32>()
                            / normalizer;
                        if !actual.is_finite()
                            || (actual - expected).abs() > 1e-4 + 1e-3 * expected.abs()
                        {
                            return Err(crate::compute::WgpuComputeError::DimensionMismatch(
                                "custom attention failed CPU comparison".into(),
                            ));
                        }
                    }
                }
                attn_out[head_offset..head_offset + self.attn.head_dim].copy_from_slice(final_row);
                continue;
            }

            let mut scores = vec![f32::NEG_INFINITY; cached_len];
            let mut max_score = f32::NEG_INFINITY;

            for j in 0..cached_len {
                let kj_offset = j * d_model + head_offset;
                let kj = &cache.k_cache[kj_offset..kj_offset + self.attn.head_dim];

                let mut dot = 0.0;
                for d in 0..self.attn.head_dim {
                    dot += q_head[d] * kj[d];
                }
                let s = dot * scale;
                scores[j] = s;
                if s > max_score {
                    max_score = s;
                }
            }

            let mut sum_exp = 0.0;
            for j in 0..cached_len {
                scores[j] = (scores[j] - max_score).exp();
                sum_exp += scores[j];
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            for j in 0..cached_len {
                scores[j] *= inv_sum;
            }

            accumulate_weighted_v(
                &scores[..cached_len],
                &cache.v_cache,
                d_model,
                head_offset,
                self.attn.head_dim,
                &mut attn_out[head_offset..head_offset + self.attn.head_dim],
            );
        }

        // 6. Attention Out projection on GPU
        let final_attn = gpu
            .matmul(&attn_out, &self.attn.w_out.data, 1, d_model, d_model)
            .await?;

        // 7. First residual: x1 = x + final_attn
        let mut x1 = vec![0.0; d_model];
        for i in 0..d_model {
            x1[i] = x[i] + final_attn[i];
        }

        // 8. RMSNorm 2 on GPU
        let norm2_out = gpu
            .rmsnorm(&x1, &self.norm2.gamma.data, 1, d_model, self.norm2.eps)
            .await?;

        // 9. SwiGLU: w_gate and w_up on GPU
        let gate = gpu
            .matmul(&norm2_out, &self.mlp.w_gate.data, 1, d_model, d_ff)
            .await?;
        let up = gpu
            .matmul(&norm2_out, &self.mlp.w_up.data, 1, d_model, d_ff)
            .await?;

        let mut hidden = vec![0.0; d_ff];
        for i in 0..d_ff {
            let g = gate[i];
            let silu = g / (1.0 + (-g).exp());
            hidden[i] = silu * up[i];
        }

        // 10. w_down projection on GPU
        let mlp_out = gpu
            .matmul(&hidden, &self.mlp.w_down.data, 1, d_ff, d_model)
            .await?;

        // 11. Second residual: x2 = x1 + mlp_out
        let mut x2 = vec![0.0; d_model];
        for i in 0..d_model {
            x2[i] = x1[i] + mlp_out[i];
        }

        Ok(x2)
    }
}

/// Full Autoregressive Language Model with Causal Transformer layers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerLm {
    pub config: TransformerConfig,
    pub token_embeddings: ParamMatrix,
    pub layers: Vec<TransformerBlock>,
    pub final_norm: RmsNorm,
    pub lm_head: ParamMatrix,
}

impl TransformerLm {
    /// Initializes a new Transformer model from scratch with randomized weights.
    pub fn new(config: TransformerConfig) -> Self {
        let embed_scale = (2.0 / (config.d_model as f32)).sqrt();
        let token_embeddings = ParamMatrix::new(config.vocab_size, config.d_model, embed_scale);

        let mut layers = Vec::with_capacity(config.num_layers);
        for _ in 0..config.num_layers {
            layers.push(TransformerBlock::new(&config));
        }

        let final_norm = RmsNorm::new(config.d_model, config.rms_norm_eps);
        let lm_head = ParamMatrix::new(config.d_model, config.vocab_size, embed_scale);

        Self {
            config,
            token_embeddings,
            layers,
            final_norm,
            lm_head,
        }
    }

    fn new_zeros(config: TransformerConfig) -> Self {
        let token_embeddings = ParamMatrix::zeros(config.vocab_size, config.d_model);
        let mut layers = Vec::with_capacity(config.num_layers);
        let head_dim = config.d_model / config.num_heads.max(1);
        for _ in 0..config.num_layers {
            layers.push(TransformerBlock {
                norm1: RmsNorm::new(config.d_model, config.rms_norm_eps),
                attn: CausalAttention {
                    d_model: config.d_model,
                    num_heads: config.num_heads,
                    head_dim,
                    w_q: ParamMatrix::zeros(config.d_model, config.d_model),
                    w_k: ParamMatrix::zeros(config.d_model, config.d_model),
                    w_v: ParamMatrix::zeros(config.d_model, config.d_model),
                    w_out: ParamMatrix::zeros(config.d_model, config.d_model),
                    rope_theta: config.rope_theta,
                },
                norm2: RmsNorm::new(config.d_model, config.rms_norm_eps),
                mlp: SwiGluMlp {
                    d_model: config.d_model,
                    d_ff: config.d_ff,
                    w_gate: ParamMatrix::zeros(config.d_model, config.d_ff),
                    w_up: ParamMatrix::zeros(config.d_model, config.d_ff),
                    w_down: ParamMatrix::zeros(config.d_ff, config.d_model),
                },
            });
        }
        let final_norm = RmsNorm::new(config.d_model, config.rms_norm_eps);
        let lm_head = ParamMatrix::zeros(config.d_model, config.vocab_size);
        Self {
            config,
            token_embeddings,
            layers,
            final_norm,
            lm_head,
        }
    }

    pub fn new_seeded(config: TransformerConfig, seed: u64) -> Self {
        use rand::{Rng, SeedableRng};
        let mut model = Self::new_zeros(config);
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let scale = (2.0 / model.config.d_model as f32).sqrt();
        let mut entries: Vec<(String, &mut [f32])> = Vec::with_capacity(3 + model.layers.len() * 7);
        entries.push(("token_embeddings".into(), &mut model.token_embeddings.data));
        entries.push(("lm_head".into(), &mut model.lm_head.data));
        for (i, layer) in model.layers.iter_mut().enumerate() {
            entries.push((format!("layer_{i}.attn.w_q"), &mut layer.attn.w_q.data));
            entries.push((format!("layer_{i}.attn.w_k"), &mut layer.attn.w_k.data));
            entries.push((format!("layer_{i}.attn.w_v"), &mut layer.attn.w_v.data));
            entries.push((format!("layer_{i}.attn.w_out"), &mut layer.attn.w_out.data));
            entries.push((format!("layer_{i}.mlp.w_gate"), &mut layer.mlp.w_gate.data));
            entries.push((format!("layer_{i}.mlp.w_up"), &mut layer.mlp.w_up.data));
            entries.push((format!("layer_{i}.mlp.w_down"), &mut layer.mlp.w_down.data));
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, data) in entries {
            for v in data {
                *v = rng.gen_range(-scale..scale);
            }
        }
        model
    }

    /// Forward pass generating next-token logits for an input sequence of tokens.
    /// Returns a flat vector of shape [seq_len, vocab_size].
    pub fn forward(&self, tokens: &[u32]) -> Vec<f32> {
        let seq_len = tokens.len();
        assert!(
            seq_len <= self.config.max_seq_len,
            "Sequence exceeds max_seq_len"
        );

        // 1. Token Embeddings lookup
        let mut hidden = vec![0.0; seq_len * self.config.d_model];
        for (s, &tok) in tokens.iter().enumerate() {
            let tok_idx = (tok as usize).min(self.config.vocab_size - 1);
            let embed_offset = tok_idx * self.config.d_model;
            let hidden_offset = s * self.config.d_model;
            hidden[hidden_offset..hidden_offset + self.config.d_model].copy_from_slice(
                &self.token_embeddings.data[embed_offset..embed_offset + self.config.d_model],
            );
        }

        // 2. Transformer layers
        for layer in &self.layers {
            hidden = layer.forward(&hidden, seq_len);
        }

        // 3. Final RMSNorm
        let normed = self.final_norm.forward(&hidden, seq_len);

        // 4. LM Head projection: [seq_len, d_model] * [d_model, vocab_size] -> [seq_len, vocab_size]
        let mut logits = vec![0.0; seq_len * self.config.vocab_size];
        for s in 0..seq_len {
            let hidden_offset = s * self.config.d_model;
            let logits_offset = s * self.config.vocab_size;
            matmul_vec_row_major(
                &normed[hidden_offset..hidden_offset + self.config.d_model],
                &self.lm_head.data,
                self.config.d_model,
                self.config.vocab_size,
                &mut logits[logits_offset..logits_offset + self.config.vocab_size],
            );
        }

        logits
    }

    /// Dense-model-equivalent forward pass using row-sharded projections and
    /// all-reduce accumulation at every linear operation.
    pub fn forward_row_parallel(
        &self,
        tokens: &[u32],
        shard_fractions: &[f64],
    ) -> Result<Vec<f32>, crate::compute::TensorParallelError> {
        let seq_len = tokens.len();
        if seq_len > self.config.max_seq_len {
            return Err(crate::compute::TensorParallelError::InvalidDimensions);
        }
        let mut hidden = vec![0.0; seq_len * self.config.d_model];
        for (s, &tok) in tokens.iter().enumerate() {
            let tok_idx = (tok as usize).min(self.config.vocab_size - 1);
            let embed_offset = tok_idx * self.config.d_model;
            let hidden_offset = s * self.config.d_model;
            hidden[hidden_offset..hidden_offset + self.config.d_model].copy_from_slice(
                &self.token_embeddings.data[embed_offset..embed_offset + self.config.d_model],
            );
        }
        for layer in &self.layers {
            hidden = layer.forward_row_parallel(&hidden, seq_len, shard_fractions)?;
        }
        let normed = self.final_norm.forward(&hidden, seq_len);
        crate::compute::row_parallel_matmul(
            &normed,
            &self.lm_head.data,
            seq_len,
            self.config.d_model,
            self.config.vocab_size,
            shard_fractions,
        )
    }

    /// Forward pass that retrieves verified tensors from a page-backed store as
    /// each execution stage needs them. Layer tensors are fetched immediately
    /// before that layer runs; the resulting logits match [`Self::forward`].
    pub fn forward_with_paged_weights(
        &mut self,
        tokens: &[u32],
        store: &crate::compute::PagedTensorStore,
    ) -> Result<Vec<f32>, String> {
        self.load_paged_names(store, &["token_embeddings".into()])?;

        let seq_len = tokens.len();
        if seq_len > self.config.max_seq_len {
            return Err("Sequence exceeds max_seq_len".into());
        }
        let mut hidden = vec![0.0; seq_len * self.config.d_model];
        for (s, &tok) in tokens.iter().enumerate() {
            let tok_idx = (tok as usize).min(self.config.vocab_size - 1);
            let embed_offset = tok_idx * self.config.d_model;
            let hidden_offset = s * self.config.d_model;
            hidden[hidden_offset..hidden_offset + self.config.d_model].copy_from_slice(
                &self.token_embeddings.data[embed_offset..embed_offset + self.config.d_model],
            );
        }

        for index in 0..self.layers.len() {
            let prefix = format!("layer_{index}");
            let names = [
                format!("{prefix}.norm1.gamma"),
                format!("{prefix}.attn.w_q"),
                format!("{prefix}.attn.w_k"),
                format!("{prefix}.attn.w_v"),
                format!("{prefix}.attn.w_out"),
                format!("{prefix}.norm2.gamma"),
                format!("{prefix}.mlp.w_gate"),
                format!("{prefix}.mlp.w_up"),
                format!("{prefix}.mlp.w_down"),
            ];
            self.load_paged_names(store, &names)?;
            hidden = self.layers[index].forward(&hidden, seq_len);
        }

        self.load_paged_names(store, &["final_norm.gamma".into(), "lm_head".into()])?;
        let normed = self.final_norm.forward(&hidden, seq_len);
        let mut logits = vec![0.0; seq_len * self.config.vocab_size];
        for s in 0..seq_len {
            let hidden_offset = s * self.config.d_model;
            let logits_offset = s * self.config.vocab_size;
            matmul_vec_row_major(
                &normed[hidden_offset..hidden_offset + self.config.d_model],
                &self.lm_head.data,
                self.config.d_model,
                self.config.vocab_size,
                &mut logits[logits_offset..logits_offset + self.config.vocab_size],
            );
        }
        Ok(logits)
    }

    fn load_paged_names(
        &mut self,
        store: &crate::compute::PagedTensorStore,
        names: &[String],
    ) -> Result<(), String> {
        let mut map = HashMap::with_capacity(names.len());
        for name in names {
            let values = store
                .read_tensor(name)
                .map_err(|error| format!("paged tensor {name}: {error}"))?;
            map.insert(name.clone(), values);
        }
        self.load_weights(&map);
        Ok(())
    }

    /// Forward pass for a single token using an active model KV-cache on CPU.
    /// Returns next-token logits of length vocab_size.
    pub fn forward_one_token(
        &self,
        token: u32,
        pos: usize,
        cache: &mut crate::training::kv_cache::ModelKvCache,
    ) -> Vec<f32> {
        let tok_idx = (token as usize).min(self.config.vocab_size - 1);
        let embed_offset = tok_idx * self.config.d_model;
        let mut hidden =
            self.token_embeddings.data[embed_offset..embed_offset + self.config.d_model].to_vec();

        for (i, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward_step(&hidden, pos, &mut cache.layers[i]);
        }

        let normed = self.final_norm.forward(&hidden, 1);

        let mut logits = vec![0.0; self.config.vocab_size];
        matmul_vec_row_major(
            &normed,
            &self.lm_head.data,
            self.config.d_model,
            self.config.vocab_size,
            &mut logits,
        );

        logits
    }

    /// Forward pass for a single token using GPU hardware acceleration and an active model KV-cache.
    /// Dispatches linear projections and normalizations directly to the GPU engine.
    /// Returns next-token logits of length vocab_size.
    pub async fn forward_one_token_gpu(
        &self,
        token: u32,
        pos: usize,
        cache: &mut crate::training::kv_cache::ModelKvCache,
        gpu: &crate::compute::WgpuEngine,
    ) -> Result<Vec<f32>, crate::compute::WgpuComputeError> {
        let tok_idx = (token as usize).min(self.config.vocab_size - 1);
        let embed_offset = tok_idx * self.config.d_model;
        let mut hidden =
            self.token_embeddings.data[embed_offset..embed_offset + self.config.d_model].to_vec();

        for (i, layer) in self.layers.iter().enumerate() {
            hidden = layer
                .forward_step_gpu(&hidden, pos, &mut cache.layers[i], gpu)
                .await?;
        }

        let normed = gpu
            .rmsnorm(
                &hidden,
                &self.final_norm.gamma.data,
                1,
                self.config.d_model,
                self.final_norm.eps,
            )
            .await?;
        let logits = gpu
            .matmul(
                &normed,
                &self.lm_head.data,
                1,
                self.config.d_model,
                self.config.vocab_size,
            )
            .await?;

        Ok(logits)
    }

    /// Executes Stage 1 forward pass on the Mac coordinator up to stage_end_layer.
    /// Returns the intermediate activation tensor at the pipeline boundary.
    pub fn forward_stage1(&self, tokens: &[u32], stage_end_layer: usize) -> Vec<f32> {
        let seq_len = tokens.len();
        assert!(
            seq_len <= self.config.max_seq_len,
            "Sequence exceeds max_seq_len"
        );

        let mut hidden = vec![0.0; seq_len * self.config.d_model];
        for (s, &tok) in tokens.iter().enumerate() {
            let tok_idx = (tok as usize).min(self.config.vocab_size - 1);
            let embed_offset = tok_idx * self.config.d_model;
            let hidden_offset = s * self.config.d_model;
            hidden[hidden_offset..hidden_offset + self.config.d_model].copy_from_slice(
                &self.token_embeddings.data[embed_offset..embed_offset + self.config.d_model],
            );
        }

        let num_layers = stage_end_layer.min(self.layers.len());
        for layer in &self.layers[0..num_layers] {
            hidden = layer.forward(&hidden, seq_len);
        }

        hidden
    }

    /// Executes Stage 1 forward pass on the Mac coordinator with GPU acceleration via WgpuEngine.
    pub async fn forward_stage1_gpu(
        &self,
        tokens: &[u32],
        stage_end_layer: usize,
        gpu: &crate::compute::WgpuEngine,
    ) -> Result<Vec<f32>, crate::compute::WgpuComputeError> {
        let seq_len = tokens.len();
        assert!(
            seq_len <= self.config.max_seq_len,
            "Sequence exceeds max_seq_len"
        );

        let mut hidden = vec![0.0; seq_len * self.config.d_model];
        for (s, &tok) in tokens.iter().enumerate() {
            let tok_idx = (tok as usize).min(self.config.vocab_size - 1);
            let embed_offset = tok_idx * self.config.d_model;
            let hidden_offset = s * self.config.d_model;
            hidden[hidden_offset..hidden_offset + self.config.d_model].copy_from_slice(
                &self.token_embeddings.data[embed_offset..embed_offset + self.config.d_model],
            );
        }

        let num_layers = stage_end_layer.min(self.layers.len());
        for layer in &self.layers[0..num_layers] {
            match layer.forward_gpu(&hidden, seq_len, gpu).await {
                Ok(h) => hidden = h,
                Err(e) => return Err(e),
            }
        }

        Ok(hidden)
    }

    /// Executes Stage 1 backward pass and AdamW parameter updates on the Mac coordinator.
    pub fn backward_stage1(
        &mut self,
        _tokens: &[u32],
        d_activations: &[f32],
        stage_end_layer: usize,
        lr: f32,
        wd: f32,
        step: usize,
        m_map: &mut HashMap<String, Vec<f32>>,
        v_map: &mut HashMap<String, Vec<f32>>,
    ) -> Result<(), String> {
        if _tokens.is_empty()
            || _tokens
                .iter()
                .any(|&t| t as usize >= self.config.vocab_size)
            || d_activations.len() != _tokens.len() * self.config.d_model
            || stage_end_layer > self.config.num_layers
        {
            return Err("Invalid stage-one input".into());
        }
        let gradients = {
            let graph = crate::training::autodiff::DifferentiableModel::new(
                &self.config,
                &self.export_weights(),
                burn::tensor::Device::flex(),
            )?;
            let hidden = graph.layers(graph.embeddings(_tokens), 0, stage_end_layer);
            let upstream = graph.tensor(d_activations, _tokens.len(), self.config.d_model);
            let gradients = graph.gradients((hidden * upstream).sum())?;
            drop(graph);
            gradients
        };
        let mut weights = self.export_weights();
        let config = crate::training::trainer::TrainerConfig {
            learning_rate: lr as f64,
            weight_decay: wd as f64,
            ..Default::default()
        };
        crate::training::autodiff::adamw(&mut weights, &gradients, m_map, v_map, &config, step)?;
        self.load_weights(&weights);
        Ok(())
    }

    /// Computes Cross-Entropy Loss for next-token prediction and calculates top-level gradients.
    pub fn compute_loss_and_grad(&self, logits: &[f32], targets: &[u32]) -> (f32, Vec<f32>) {
        let seq_len = targets.len();
        let vocab_size = self.config.vocab_size;
        assert_eq!(logits.len(), seq_len * vocab_size);

        let mut total_loss = 0.0;
        let mut d_logits = vec![0.0; logits.len()];

        for s in 0..seq_len {
            let offset = s * vocab_size;
            let target = (targets[s] as usize).min(vocab_size - 1);

            let row = &logits[offset..offset + vocab_size];
            let max_val = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

            let mut sum_exp = 0.0;
            for &val in row {
                sum_exp += (val - max_val).exp();
            }
            let log_sum_exp = max_val + sum_exp.ln();

            // Cross entropy: -log(p_target) = -(logits[target] - log_sum_exp)
            let loss = log_sum_exp - row[target];
            total_loss += loss;

            // Softmax gradient: p_i - 1(i == target)
            for v in 0..vocab_size {
                let prob = (row[v] - log_sum_exp).exp();
                let indicator = if v == target { 1.0 } else { 0.0 };
                d_logits[offset + v] = (prob - indicator) / (seq_len as f32);
            }
        }

        (total_loss / (seq_len as f32), d_logits)
    }

    /// Exports model weights as a map of flat tensor arrays.
    pub fn export_weights(&self) -> HashMap<String, Vec<f32>> {
        let mut map = HashMap::new();
        map.insert(
            "token_embeddings".into(),
            self.token_embeddings.data.clone(),
        );
        map.insert(
            "final_norm.gamma".into(),
            self.final_norm.gamma.data.clone(),
        );
        map.insert("lm_head".into(), self.lm_head.data.clone());

        for (i, layer) in self.layers.iter().enumerate() {
            map.insert(
                format!("layer_{i}.norm1.gamma"),
                layer.norm1.gamma.data.clone(),
            );
            map.insert(format!("layer_{i}.attn.w_q"), layer.attn.w_q.data.clone());
            map.insert(format!("layer_{i}.attn.w_k"), layer.attn.w_k.data.clone());
            map.insert(format!("layer_{i}.attn.w_v"), layer.attn.w_v.data.clone());
            map.insert(
                format!("layer_{i}.attn.w_out"),
                layer.attn.w_out.data.clone(),
            );
            map.insert(
                format!("layer_{i}.norm2.gamma"),
                layer.norm2.gamma.data.clone(),
            );
            map.insert(
                format!("layer_{i}.mlp.w_gate"),
                layer.mlp.w_gate.data.clone(),
            );
            map.insert(format!("layer_{i}.mlp.w_up"), layer.mlp.w_up.data.clone());
            map.insert(
                format!("layer_{i}.mlp.w_down"),
                layer.mlp.w_down.data.clone(),
            );
        }

        map
    }

    /// Applies materialized LoRA patches to named model tensors before execution.
    ///
    /// The operation is atomic from the model's perspective: all target names and
    /// shapes are validated against an exported snapshot before any weights are
    /// loaded back into the model.
    pub fn apply_lora_patches(
        &mut self,
        patches: &[crate::compute::LoraPatch],
    ) -> Result<(), String> {
        let mut weights = self.export_weights();
        for patch in patches {
            let weight = weights
                .get_mut(&patch.tensor_name)
                .ok_or_else(|| format!("LoRA target tensor not found: {}", patch.tensor_name))?;
            crate::compute::apply_static_patch(
                weight,
                patch.input_dim,
                patch.output_dim,
                &patch.a,
                &patch.b,
                patch.rank,
                patch.scale,
            )
            .map_err(|error| format!("LoRA patch {}: {error}", patch.tensor_name))?;
        }
        self.load_weights(&weights);
        Ok(())
    }

    /// Materializes the current model weights into a verified page-backed store.
    pub fn materialize_paged_weights<P: AsRef<std::path::Path>>(
        &self,
        root: P,
        page_size_bytes: usize,
    ) -> Result<crate::compute::PagedTensorStore, crate::compute::PagedTensorError> {
        crate::compute::PagedTensorStore::materialize(&self.export_weights(), root, page_size_bytes)
    }

    /// Reloads model weights from a page-backed store, verifying every tensor's
    /// page lengths and SHA-256 digest before mutating the model.
    pub fn load_weights_from_pages(
        &mut self,
        store: &crate::compute::PagedTensorStore,
    ) -> Result<(), String> {
        let mut weights = self.export_weights();
        for name in weights.keys().cloned().collect::<Vec<_>>() {
            let values = store
                .read_tensor(&name)
                .map_err(|error| format!("paged tensor {name}: {error}"))?;
            if values.len() != weights[&name].len() {
                return Err(format!(
                    "paged tensor {name} has {} elements, expected {}",
                    values.len(),
                    weights[&name].len()
                ));
            }
            weights.insert(name, values);
        }
        self.load_weights(&weights);
        Ok(())
    }

    /// Loads model weights from a map of tensor arrays.
    pub fn load_weights(&mut self, map: &HashMap<String, Vec<f32>>) {
        if let Some(w) = map.get("token_embeddings") {
            self.token_embeddings.data.copy_from_slice(w);
        }
        if let Some(w) = map.get("final_norm.gamma") {
            self.final_norm.gamma.data.copy_from_slice(w);
        }
        if let Some(w) = map.get("lm_head") {
            self.lm_head.data.copy_from_slice(w);
        }

        for (i, layer) in self.layers.iter_mut().enumerate() {
            if let Some(w) = map.get(&format!("layer_{i}.norm1.gamma")) {
                layer.norm1.gamma.data.copy_from_slice(w);
            }
            if let Some(w) = map.get(&format!("layer_{i}.attn.w_q")) {
                layer.attn.w_q.data.copy_from_slice(w);
            }
            if let Some(w) = map.get(&format!("layer_{i}.attn.w_k")) {
                layer.attn.w_k.data.copy_from_slice(w);
            }
            if let Some(w) = map.get(&format!("layer_{i}.attn.w_v")) {
                layer.attn.w_v.data.copy_from_slice(w);
            }
            if let Some(w) = map.get(&format!("layer_{i}.attn.w_out")) {
                layer.attn.w_out.data.copy_from_slice(w);
            }
            if let Some(w) = map.get(&format!("layer_{i}.norm2.gamma")) {
                layer.norm2.gamma.data.copy_from_slice(w);
            }
            if let Some(w) = map.get(&format!("layer_{i}.mlp.w_gate")) {
                layer.mlp.w_gate.data.copy_from_slice(w);
            }
            if let Some(w) = map.get(&format!("layer_{i}.mlp.w_up")) {
                layer.mlp.w_up.data.copy_from_slice(w);
            }
            if let Some(w) = map.get(&format!("layer_{i}.mlp.w_down")) {
                layer.mlp.w_down.data.copy_from_slice(w);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transformer_config_parameter_counting() {
        let micro = TransformerConfig::micro_config();
        assert!(micro.parameter_count() > 0);
        let default_cfg = TransformerConfig::default();
        assert!(default_cfg.parameter_count() > micro.parameter_count());
    }

    #[test]
    fn test_transformer_forward_pass_and_loss() {
        let cfg = TransformerConfig::micro_config();
        let model = TransformerLm::new(cfg.clone());

        let tokens = vec![12u32, 45, 99, 10];
        let targets = vec![45u32, 99, 10, 88];

        let logits = model.forward(&tokens);
        assert_eq!(logits.len(), tokens.len() * cfg.vocab_size);

        let (loss, d_logits) = model.compute_loss_and_grad(&logits, &targets);
        assert!(loss > 0.0);
        assert!(!loss.is_nan());
        assert_eq!(d_logits.len(), logits.len());
    }

    #[test]
    fn row_parallel_forward_matches_dense_forward() {
        let cfg = TransformerConfig::micro_config();
        let model = TransformerLm::new_seeded(cfg, 23);
        let tokens = vec![12u32, 45, 99, 10];
        let dense = model.forward(&tokens);
        let sharded = model.forward_row_parallel(&tokens, &[0.5, 0.5]).unwrap();
        assert_eq!(sharded.len(), dense.len());
        for (actual, expected) in sharded.iter().zip(dense.iter()) {
            assert!((actual - expected).abs() <= 1e-5, "{actual} != {expected}");
        }
    }

    #[test]
    fn test_weights_export_and_import() {
        let cfg = TransformerConfig::micro_config();
        let mut model1 = TransformerLm::new(cfg.clone());
        let model2 = TransformerLm::new(cfg);

        assert_ne!(
            model1.token_embeddings.data, model2.token_embeddings.data,
            "Independent models have different random inits"
        );

        let exported = model2.export_weights();
        model1.load_weights(&exported);

        assert_eq!(model1.token_embeddings.data, model2.token_embeddings.data);
    }

    #[test]
    fn applies_named_lora_patch_atomically() {
        let cfg = TransformerConfig::micro_config();
        let mut model = TransformerLm::new_seeded(cfg.clone(), 7);
        let before = model.export_weights();
        let patch = crate::compute::LoraPatch {
            tensor_name: "final_norm.gamma".into(),
            input_dim: 1,
            output_dim: cfg.d_model,
            rank: 1,
            a: vec![2.0],
            b: vec![1.0; cfg.d_model],
            scale: 0.25,
        };
        model.apply_lora_patches(&[patch]).unwrap();
        let after = model.export_weights();
        for (before, after) in before["final_norm.gamma"]
            .iter()
            .zip(&after["final_norm.gamma"])
        {
            assert_eq!(*after, *before + 0.5);
        }
    }

    #[test]
    fn materializes_and_reloads_weights_from_pages() {
        let cfg = TransformerConfig::micro_config();
        let model = TransformerLm::new_seeded(cfg.clone(), 11);
        let expected = model.export_weights();
        let root = std::env::temp_dir().join(format!(
            "zigma-model-pages-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = model.materialize_paged_weights(&root, 4096).unwrap();
        let mut restored = TransformerLm::new_seeded(cfg, 99);
        restored.load_weights_from_pages(&store).unwrap();
        assert_eq!(restored.export_weights(), expected);
        let tokens = vec![1, 2, 3, 4];
        let expected_logits = model.forward(&tokens);
        let paged_logits = restored
            .forward_with_paged_weights(&tokens, &store)
            .unwrap();
        assert_eq!(paged_logits, expected_logits);
        std::fs::remove_dir_all(root).unwrap();
    }
}
