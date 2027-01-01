//! Native LTX-Video 2B Rectified-Flow 3D DiT (`LTXVideoTransformer3DModel`).
//!
//! Architecture highlights:
//! - AdaLN-Single global timestep modulation + per-block learned `scale_shift_table`
//! - 3D Fractional Rotary Position Embeddings `(t, y, x)` with FPS-scaled temporal coordinates
//! - QK-RMSNorm on self-attention and cross-attention
//! - Dual weight backend: FP16/BF16/F32 `.safetensors` AND quantized `.gguf` (`Q4_K_M` / `Q8_0`)
//! - Optional Spatiotemporal Guidance (STG) block-skip mask for crisp motion coherence

use candle::quantized::{gguf_file, QMatMul};
use candle::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{Linear, VarBuilder};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// Configuration for `LtxVideoTransformer3DModel` (defaults match LTX-Video 0.9.x 2B).
#[derive(Debug, Clone)]
pub struct LtxDitConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub num_layers: usize,
    pub caption_channels: usize,
    pub cross_attention_dim: usize,
    pub rope_theta: f64,
    pub eps: f64,
}

impl LtxDitConfig {
    /// Standard LTX-Video 0.9.x 2B configuration (`hidden = 2048`, 28 layers, 128 latent channels).
    pub fn ltx_2b() -> Self {
        Self {
            in_channels: 128,
            out_channels: 128,
            num_attention_heads: 32,
            attention_head_dim: 64,
            num_layers: 28,
            caption_channels: 4096,
            cross_attention_dim: 2048,
            rope_theta: 10_000.0,
            eps: 1e-6,
        }
    }

    /// Compact unit-test configuration for fast CPU/GPU mathematical parity verification.
    pub fn tiny_test() -> Self {
        Self {
            in_channels: 16,
            out_channels: 16,
            num_attention_heads: 4,
            attention_head_dim: 12,
            num_layers: 2,
            caption_channels: 32,
            cross_attention_dim: 48,
            rope_theta: 10_000.0,
            eps: 1e-6,
        }
    }

    pub fn hidden_size(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }
}

/// Dual-precision linear layer supporting both dense `.safetensors` and quantized `.gguf` (`QMatMul`).
pub enum LtxLinear {
    Dense(Linear),
    Quantized {
        matmul: QMatMul,
        bias: Option<Tensor>,
    },
}

impl LtxLinear {
    pub fn dense(in_dim: usize, out_dim: usize, bias: bool, vb: VarBuilder) -> Result<Self> {
        let lin = if bias {
            candle_nn::linear(in_dim, out_dim, vb)?
        } else {
            candle_nn::linear_no_bias(in_dim, out_dim, vb)?
        };
        Ok(Self::Dense(lin))
    }

    pub fn quantized(matmul: QMatMul, bias: Option<Tensor>) -> Self {
        Self::Quantized { matmul, bias }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(lin) => lin.forward(x),
            Self::Quantized { matmul, bias } => {
                let orig_dtype = x.dtype();
                let x_f32 = if orig_dtype != DType::F32 {
                    x.to_dtype(DType::F32)?
                } else {
                    x.clone()
                };
                let mut y = matmul.forward(&x_f32)?;
                if let Some(ref b) = bias {
                    let b_f32 = if b.dtype() != DType::F32 {
                        b.to_dtype(DType::F32)?
                    } else {
                        b.clone()
                    };
                    y = y.broadcast_add(&b_f32)?;
                }
                if orig_dtype != DType::F32 {
                    y.to_dtype(orig_dtype)
                } else {
                    Ok(y)
                }
            }
        }
    }
}

/// Parameterized RMSNorm used for QK-Norm and block norms in LTX-Video.
pub struct LtxRmsNorm {
    weight: Tensor,
    eps: f64,
}

impl LtxRmsNorm {
    pub fn load(dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get(dim, "weight")?;
        Ok(Self { weight, eps })
    }

    pub fn from_tensor(weight: Tensor, eps: f64) -> Self {
        Self { weight, eps }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let x_f32 = x.to_dtype(DType::F32)?;
        let mean_sq = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_rms = (mean_sq + self.eps)?.sqrt()?.recip()?;
        let normed = x_f32.broadcast_mul(&inv_rms)?;
        let w_f32 = self.weight.to_dtype(DType::F32)?;
        let out = normed.broadcast_mul(&w_f32)?;
        if orig_dtype != DType::F32 {
            out.to_dtype(orig_dtype)
        } else {
            Ok(out)
        }
    }
}

/// Elementwise LayerNorm without affine parameters (used inside AdaLN-Single blocks).
fn layer_norm_no_affine(x: &Tensor, eps: f64) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let mean = x_f32.mean_keepdim(D::Minus1)?;
    let centered = x_f32.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
    let inv_std = (var + eps)?.sqrt()?.recip()?;
    let out = centered.broadcast_mul(&inv_std)?;
    if orig_dtype != DType::F32 {
        out.to_dtype(orig_dtype)
    } else {
        Ok(out)
    }
}

/// Computes 3D Fractional Rotary Position Embedding `(cos, sin)` tables of shape `[1, 1, N, head_dim]`,
/// where `N = f_lat * h_lat * w_lat`.
///
/// Coordinates are normalized into fractional spatiotemporal space:
/// - `t_coord = frame_idx * (temporal_stride / fps)`
/// - `y_coord = row_idx * spatial_stride`
/// - `x_coord = col_idx * spatial_stride`
pub fn compute_ltx_3d_rope_cos_sin(
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
    head_dim: usize,
    fps: f32,
    rope_theta: f64,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let n_tokens = f_lat * h_lat * w_lat;
    // Split head_dim into 3 even-sized frequency bands for (t, y, x)
    let pairs_total = head_dim / 2;
    let pairs_per_axis = (pairs_total / 3).max(1);
    let pairs_t = pairs_per_axis;
    let pairs_y = pairs_per_axis;
    let pairs_x = pairs_total.saturating_sub(pairs_t + pairs_y);

    let inv_freqs = |num_pairs: usize| -> Vec<f64> {
        if num_pairs == 0 {
            return Vec::new();
        }
        (0..num_pairs)
            .map(|i| 1.0 / rope_theta.powf((2 * i) as f64 / (2 * num_pairs) as f64))
            .collect()
    };
    let freq_t = inv_freqs(pairs_t);
    let freq_y = inv_freqs(pairs_y);
    let freq_x = inv_freqs(pairs_x);

    let fps_scale = 8.0 / f64::from(fps.max(1.0));
    let mut cos_buf = vec![1.0f32; n_tokens * head_dim];
    let mut sin_buf = vec![0.0f32; n_tokens * head_dim];

    let mut tok_idx = 0usize;
    for t in 0..f_lat {
        let t_pos = (t as f64) * fps_scale;
        for y in 0..h_lat {
            let y_pos = y as f64;
            for x in 0..w_lat {
                let x_pos = x as f64;
                let base = tok_idx * head_dim;
                let mut col = 0usize;
                for &ft in &freq_t {
                    let ang = t_pos * ft;
                    let (s, c) = ang.sin_cos();
                    cos_buf[base + col] = c as f32;
                    cos_buf[base + col + 1] = c as f32;
                    sin_buf[base + col] = s as f32;
                    sin_buf[base + col + 1] = s as f32;
                    col += 2;
                }
                for &fy in &freq_y {
                    let ang = y_pos * fy;
                    let (s, c) = ang.sin_cos();
                    cos_buf[base + col] = c as f32;
                    cos_buf[base + col + 1] = c as f32;
                    sin_buf[base + col] = s as f32;
                    sin_buf[base + col + 1] = s as f32;
                    col += 2;
                }
                for &fx in &freq_x {
                    let ang = x_pos * fx;
                    let (s, c) = ang.sin_cos();
                    cos_buf[base + col] = c as f32;
                    cos_buf[base + col + 1] = c as f32;
                    sin_buf[base + col] = s as f32;
                    sin_buf[base + col + 1] = s as f32;
                    col += 2;
                }
                tok_idx += 1;
            }
        }
    }

    let cos = Tensor::from_vec(cos_buf, (1, 1, n_tokens, head_dim), device)?.to_dtype(dtype)?;
    let sin = Tensor::from_vec(sin_buf, (1, 1, n_tokens, head_dim), device)?.to_dtype(dtype)?;
    Ok((cos, sin))
}

/// Applies interleaved pairwise RoPE rotation on `[B, H, N, D]`.
pub fn apply_rope_3d(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (b, h, n, d) = x.dims4()?;
    let pairs = d / 2;
    let reshaped = x.reshape((b, h, n, pairs, 2))?;
    let x0 = reshaped.narrow(4, 0, 1)?;
    let x1 = reshaped.narrow(4, 1, 1)?;
    let neg_x1 = x1.neg()?;
    let rotated = Tensor::cat(&[&neg_x1, &x0], 4)?.reshape((b, h, n, d))?;
    let term1 = x.broadcast_mul(cos)?;
    let term2 = rotated.broadcast_mul(sin)?;
    term1.add(&term2)
}

/// Sinusoidal scalar timestep embedding `[B, dim]`.
fn sinusoidal_timestep_embedding(
    timestep: f64,
    batch: usize,
    dim: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let half = dim / 2;
    let max_period = 10_000.0f64;
    let mut vals = Vec::with_capacity(dim);
    for i in 0..half {
        let freq = (-max_period.ln() * (i as f64) / (half.max(1) as f64)).exp();
        let arg = timestep * freq;
        vals.push(arg.cos() as f32);
    }
    for i in 0..(dim - half) {
        let freq = (-max_period.ln() * (i as f64) / (half.max(1) as f64)).exp();
        let arg = timestep * freq;
        vals.push(arg.sin() as f32);
    }
    let single = Tensor::from_vec(vals, (1, dim), device)?.to_dtype(dtype)?;
    if batch == 1 {
        Ok(single)
    } else {
        single.repeat((batch, 1))
    }
}

/// Helper store for loading LTX-Video DiT layers directly from GGUF `QTensor`s without
/// dequantizing 2D weight matrices into dense FP16/FP32 tensors.
struct GgufTensorStore {
    qtensors: HashMap<String, candle::quantized::QTensor>,
    dtype: DType,
    device: Device,
}

impl GgufTensorStore {
    fn take_tensor(&mut self, key: &str) -> Result<Tensor> {
        let qt = self.qtensors.remove(key).ok_or_else(|| {
            candle::Error::Msg(format!("Missing GGUF tensor '{key}' in LTX checkpoint"))
        })?;
        let t = qt.dequantize(&self.device)?;
        if t.dtype() != self.dtype {
            t.to_dtype(self.dtype)
        } else {
            Ok(t)
        }
    }

    fn take_linear(&mut self, prefix: &str, bias: bool) -> Result<LtxLinear> {
        let w_key = format!("{prefix}.weight");
        let qt = self.qtensors.remove(&w_key).ok_or_else(|| {
            candle::Error::Msg(format!("Missing GGUF weight '{w_key}' in LTX checkpoint"))
        })?;
        let b = if bias {
            let b_key = format!("{prefix}.bias");
            if self.qtensors.contains_key(&b_key) {
                Some(self.take_tensor(&b_key)?)
            } else {
                None
            }
        } else {
            None
        };
        let qmm = QMatMul::from_qtensor(qt)?;
        Ok(LtxLinear::quantized(qmm, b))
    }
}

/// AdaLN-Single timestep conditioning producing 6 global modulation vectors `[B, 6, hidden]`.
pub struct AdaLayerNormSingle {
    linear_1: LtxLinear,
    linear_2: LtxLinear,
    out_proj: LtxLinear,
    hidden_size: usize,
}

impl AdaLayerNormSingle {
    pub fn load(hidden_size: usize, vb: VarBuilder) -> Result<Self> {
        let linear_1 = LtxLinear::dense(
            256,
            hidden_size,
            true,
            vb.pp("emb.timestep_embedder.linear_1"),
        )?;
        let linear_2 = LtxLinear::dense(
            hidden_size,
            hidden_size,
            true,
            vb.pp("emb.timestep_embedder.linear_2"),
        )?;
        let out_proj = LtxLinear::dense(hidden_size, 6 * hidden_size, true, vb.pp("linear"))?;
        Ok(Self {
            linear_1,
            linear_2,
            out_proj,
            hidden_size,
        })
    }

    fn load_gguf(hidden_size: usize, prefix: &str, store: &mut GgufTensorStore) -> Result<Self> {
        let linear_1 = store.take_linear(&format!("{prefix}.emb.timestep_embedder.linear_1"), true)?;
        let linear_2 = store.take_linear(&format!("{prefix}.emb.timestep_embedder.linear_2"), true)?;
        let out_proj = store.take_linear(&format!("{prefix}.linear"), true)?;
        Ok(Self {
            linear_1,
            linear_2,
            out_proj,
            hidden_size,
        })
    }

    pub fn forward(
        &self,
        timestep: f64,
        batch: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let t_emb = sinusoidal_timestep_embedding(timestep, batch, 256, dtype, device)?;
        let h = candle_nn::ops::silu(&self.linear_1.forward(&t_emb)?)?;
        let emb = self.linear_2.forward(&h)?;
        let mod6 = self
            .out_proj
            .forward(&candle_nn::ops::silu(&emb)?)?
            .reshape((batch, 6, self.hidden_size))?;
        Ok((mod6, emb))
    }
}

/// Multi-head attention with QK-RMSNorm and optional 3D RoPE (self-attn) or cross-attn.
pub struct LtxAttention {
    to_q: LtxLinear,
    to_k: LtxLinear,
    to_v: LtxLinear,
    to_out: LtxLinear,
    q_norm: LtxRmsNorm,
    k_norm: LtxRmsNorm,
    num_heads: usize,
    head_dim: usize,
}

impl LtxAttention {
    pub fn load(
        hidden_size: usize,
        context_dim: usize,
        num_heads: usize,
        head_dim: usize,
        eps: f64,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner = num_heads * head_dim;
        Ok(Self {
            to_q: LtxLinear::dense(hidden_size, inner, true, vb.pp("to_q"))?,
            to_k: LtxLinear::dense(context_dim, inner, true, vb.pp("to_k"))?,
            to_v: LtxLinear::dense(context_dim, inner, true, vb.pp("to_v"))?,
            to_out: LtxLinear::dense(inner, hidden_size, true, vb.pp("to_out.0"))?,
            q_norm: LtxRmsNorm::load(inner, eps, vb.pp("norm_q"))?,
            k_norm: LtxRmsNorm::load(inner, eps, vb.pp("norm_k"))?,
            num_heads,
            head_dim,
        })
    }

    fn load_gguf(
        num_heads: usize,
        head_dim: usize,
        eps: f64,
        prefix: &str,
        store: &mut GgufTensorStore,
    ) -> Result<Self> {
        Ok(Self {
            to_q: store.take_linear(&format!("{prefix}.to_q"), true)?,
            to_k: store.take_linear(&format!("{prefix}.to_k"), true)?,
            to_v: store.take_linear(&format!("{prefix}.to_v"), true)?,
            to_out: store.take_linear(&format!("{prefix}.to_out.0"), true)?,
            q_norm: LtxRmsNorm::from_tensor(store.take_tensor(&format!("{prefix}.norm_q.weight"))?, eps),
            k_norm: LtxRmsNorm::from_tensor(store.take_tensor(&format!("{prefix}.norm_k.weight"))?, eps),
            num_heads,
            head_dim,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        context: Option<&Tensor>,
        rope: Option<(&Tensor, &Tensor)>,
    ) -> Result<Tensor> {
        let (b, n_q, _) = x.dims3()?;
        let in_dtype = x.dtype();
        let kv_in = context.unwrap_or(x);
        let (_, n_kv, _) = kv_in.dims3()?;

        let q = self.q_norm.forward(&self.to_q.forward(x)?)?;
        let k = self.k_norm.forward(&self.to_k.forward(kv_in)?)?;
        let v = self.to_v.forward(kv_in)?;

        let mut q = q
            .reshape((b, n_q, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let mut k = k
            .reshape((b, n_kv, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((b, n_kv, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        if let Some((cos, sin)) = rope {
            q = apply_rope_3d(&q, cos, sin)?;
            k = apply_rope_3d(&k, cos, sin)?;
        }

        // Chunked F32 attention prevents multi-GB O(N^2) OOM on 3D video tokens (e.g., 5.78 GB
        // at 1280x768x49f) and avoids FP16 softmax overflow.
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let kt_f32 = (k.transpose(2, 3)?.to_dtype(DType::F32)? * scale)?;
        let v_f32 = v.to_dtype(DType::F32)?;
        let q_chunk = 512usize;
        let attended_f32 = if n_q <= q_chunk {
            let scores = q.to_dtype(DType::F32)?.matmul(&kt_f32)?;
            candle_nn::ops::softmax_last_dim(&scores)?.matmul(&v_f32)?
        } else {
            let mut chunks = Vec::with_capacity(n_q.div_ceil(q_chunk));
            let mut start = 0usize;
            while start < n_q {
                let len = (n_q - start).min(q_chunk);
                let q_slice = q.narrow(2, start, len)?.to_dtype(DType::F32)?;
                let scores = q_slice.matmul(&kt_f32)?;
                let probs = candle_nn::ops::softmax_last_dim(&scores)?;
                chunks.push(probs.matmul(&v_f32)?);
                start += len;
            }
            Tensor::cat(&chunks, 2)?
        };
        let attended = if in_dtype != DType::F32 {
            attended_f32.to_dtype(in_dtype)?
        } else {
            attended_f32
        };
        let ctx = attended
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, n_q, self.num_heads * self.head_dim))?;
        self.to_out.forward(&ctx)
    }
}

/// GELU FeedForward network (`hidden -> 4*hidden -> hidden`).
pub struct LtxFeedForward {
    proj_in: LtxLinear,
    proj_out: LtxLinear,
}

impl LtxFeedForward {
    pub fn load(hidden_size: usize, vb: VarBuilder) -> Result<Self> {
        let inner = hidden_size * 4;
        Ok(Self {
            proj_in: LtxLinear::dense(hidden_size, inner, true, vb.pp("net.0.proj"))?,
            proj_out: LtxLinear::dense(inner, hidden_size, true, vb.pp("net.2"))?,
        })
    }

    fn load_gguf(prefix: &str, store: &mut GgufTensorStore) -> Result<Self> {
        Ok(Self {
            proj_in: store.take_linear(&format!("{prefix}.net.0.proj"), true)?,
            proj_out: store.take_linear(&format!("{prefix}.net.2"), true)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.proj_in.forward(x)?.gelu()?;
        self.proj_out.forward(&h)
    }
}

/// Single LTX-Video 3D Transformer Block with AdaLN-Single + Self-Attn + Cross-Attn + FFN.
pub struct LtxTransformerBlock {
    scale_shift_table: Tensor,
    attn1: LtxAttention,
    attn2: LtxAttention,
    ff: LtxFeedForward,
    eps: f64,
}

impl LtxTransformerBlock {
    pub fn load(cfg: &LtxDitConfig, vb: VarBuilder) -> Result<Self> {
        let hidden = cfg.hidden_size();
        let scale_shift_table = vb.get((6, hidden), "scale_shift_table")?;
        let attn1 = LtxAttention::load(
            hidden,
            hidden,
            cfg.num_attention_heads,
            cfg.attention_head_dim,
            cfg.eps,
            vb.pp("attn1"),
        )?;
        let attn2 = LtxAttention::load(
            hidden,
            cfg.cross_attention_dim,
            cfg.num_attention_heads,
            cfg.attention_head_dim,
            cfg.eps,
            vb.pp("attn2"),
        )?;
        let ff = LtxFeedForward::load(hidden, vb.pp("ff"))?;
        Ok(Self {
            scale_shift_table,
            attn1,
            attn2,
            ff,
            eps: cfg.eps,
        })
    }

    fn load_gguf(cfg: &LtxDitConfig, prefix: &str, store: &mut GgufTensorStore) -> Result<Self> {
        let scale_shift_table = store.take_tensor(&format!("{prefix}.scale_shift_table"))?;
        let attn1 = LtxAttention::load_gguf(
            cfg.num_attention_heads,
            cfg.attention_head_dim,
            cfg.eps,
            &format!("{prefix}.attn1"),
            store,
        )?;
        let attn2 = LtxAttention::load_gguf(
            cfg.num_attention_heads,
            cfg.attention_head_dim,
            cfg.eps,
            &format!("{prefix}.attn2"),
            store,
        )?;
        let ff = LtxFeedForward::load_gguf(&format!("{prefix}.ff"), store)?;
        Ok(Self {
            scale_shift_table,
            attn1,
            attn2,
            ff,
            eps: cfg.eps,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        encoder_hidden_states: &Tensor,
        temb_mod6: &Tensor,
        rope: (&Tensor, &Tensor),
        skip_self_attn: bool,
    ) -> Result<Tensor> {
        // Combine global AdaLN-Single modulation with per-block learned table: [B, 6, H]
        let table = self.scale_shift_table.unsqueeze(0)?;
        let mods = temb_mod6.broadcast_add(&table)?;
        let shift_msa = mods.narrow(1, 0, 1)?;
        let scale_msa = mods.narrow(1, 1, 1)?;
        let gate_msa = mods.narrow(1, 2, 1)?;
        let shift_mlp = mods.narrow(1, 3, 1)?;
        let scale_mlp = mods.narrow(1, 4, 1)?;
        let gate_mlp = mods.narrow(1, 5, 1)?;

        let mut h = x.clone();
        if !skip_self_attn {
            let norm1 = layer_norm_no_affine(&h, self.eps)?;
            let mod1 = norm1
                .broadcast_mul(&(scale_msa + 1.0)?)?
                .broadcast_add(&shift_msa)?;
            let attn_out = self.attn1.forward(&mod1, None, Some(rope))?;
            h = h.add(&attn_out.broadcast_mul(&gate_msa)?)?;
        }

        // Cross-attention with T5 caption embeddings
        let cross_out = self.attn2.forward(&h, Some(encoder_hidden_states), None)?;
        h = h.add(&cross_out)?;

        // Modulated FeedForward
        let norm2 = layer_norm_no_affine(&h, self.eps)?;
        let mod2 = norm2
            .broadcast_mul(&(scale_mlp + 1.0)?)?
            .broadcast_add(&shift_mlp)?;
        let ff_out = self.ff.forward(&mod2)?;
        h.add(&ff_out.broadcast_mul(&gate_mlp)?)
    }
}

/// Full LTX-Video 3D Rectified-Flow DiT (`LTXVideoTransformer3DModel`).
pub struct LtxVideoTransformer3DModel {
    pub config: LtxDitConfig,
    proj_in: LtxLinear,
    caption_proj_1: LtxLinear,
    caption_proj_2: LtxLinear,
    adaln_single: AdaLayerNormSingle,
    blocks: Vec<LtxTransformerBlock>,
    scale_shift_table: Tensor,
    proj_out: LtxLinear,
}

impl LtxVideoTransformer3DModel {
    pub fn load(cfg: LtxDitConfig, vb: VarBuilder) -> Result<Self> {
        let hidden = cfg.hidden_size();
        let proj_in = LtxLinear::dense(cfg.in_channels, hidden, true, vb.pp("proj_in"))?;
        let caption_proj_1 = LtxLinear::dense(
            cfg.caption_channels,
            cfg.cross_attention_dim,
            true,
            vb.pp("caption_projection.linear_1"),
        )?;
        let caption_proj_2 = LtxLinear::dense(
            cfg.cross_attention_dim,
            cfg.cross_attention_dim,
            true,
            vb.pp("caption_projection.linear_2"),
        )?;
        let adaln_single = AdaLayerNormSingle::load(hidden, vb.pp("time_embed"))?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(LtxTransformerBlock::load(
                &cfg,
                vb.pp(format!("transformer_blocks.{i}")),
            )?);
        }

        let scale_shift_table = vb.get((2, hidden), "scale_shift_table")?;
        let proj_out = LtxLinear::dense(hidden, cfg.out_channels, true, vb.pp("proj_out"))?;

        Ok(Self {
            config: cfg,
            proj_in,
            caption_proj_1,
            caption_proj_2,
            adaln_single,
            blocks,
            scale_shift_table,
            proj_out,
        })
    }

    /// Loads an LTX-Video DiT checkpoint from `.safetensors` (stripping optional `model.diffusion_model.` prefix
    /// and skipping unused VAE / text-encoder weights in combined checkpoints).
    pub fn load_from_safetensors(
        path: &Path,
        cfg: LtxDitConfig,
        dtype: DType,
        device: &Device,
    ) -> std::result::Result<Self, String> {
        let mmap = unsafe { candle::safetensors::MmapedSafetensors::new(path) }
            .map_err(|e| format!("Failed opening LTX safetensors {}: {e}", path.display()))?;
        let mut map = HashMap::new();
        let mut loaded = 0usize;
        for (name, _) in mmap.tensors() {
            // Skip VAE and text-encoder tensors bundled in combined LTX checkpoints (~1.6 GB savings).
            if name.starts_with("vae.")
                || name.starts_with("first_stage_model.")
                || name.starts_with("text_encoder.")
                || name.starts_with("cond_stage_model.")
                || name.starts_with("decoder.")
                || name.starts_with("encoder.")
            {
                continue;
            }
            let clean = name
                .strip_prefix("model.diffusion_model.")
                .or_else(|| name.strip_prefix("transformer."))
                .unwrap_or(&name)
                .to_string();
            let t = mmap
                .load(&name, device)
                .and_then(|x| {
                    if x.dtype() != dtype {
                        x.to_dtype(dtype)
                    } else {
                        Ok(x)
                    }
                })
                .map_err(|e| format!("Failed loading tensor {name}: {e}"))?;
            map.insert(clean, t);
            loaded += 1;
            if device.is_metal() && loaded.is_multiple_of(32) {
                let _ = device.synchronize();
            }
        }
        drop(mmap);
        if device.is_metal() {
            let _ = device.synchronize();
        }
        let vb = VarBuilder::from_tensors(map, dtype, device);
        Self::load(cfg, vb).map_err(|e| format!("Failed building LTX DiT from safetensors: {e}"))
    }

    /// Loads an LTX-Video DiT checkpoint from quantized `.gguf` (`Q4_K_M`, `Q8_0`, etc.).
    /// Keeps 2D weight matrices quantized via `LtxLinear::Quantized` (`QMatMul`) instead of
    /// dequantizing the entire 2B model to dense FP16/FP32 (~3×–6× memory reduction).
    pub fn load_from_gguf(
        path: &Path,
        cfg: LtxDitConfig,
        dtype: DType,
        device: &Device,
    ) -> std::result::Result<Self, String> {
        let mut file = std::fs::File::open(path)
            .map_err(|e| format!("Failed opening LTX GGUF {}: {e}", path.display()))?;
        let content = gguf_file::Content::read(&mut file)
            .map_err(|e| format!("Failed parsing LTX GGUF header {}: {e}", path.display()))?;

        let mut qtensors = HashMap::new();
        let names: Vec<String> = content.tensor_infos.keys().cloned().collect();
        for name in names {
            if name.starts_with("vae.")
                || name.starts_with("first_stage_model.")
                || name.starts_with("text_encoder.")
            {
                continue;
            }
            let clean = name
                .strip_prefix("model.diffusion_model.")
                .or_else(|| name.strip_prefix("transformer."))
                .unwrap_or(&name)
                .to_string();
            let qtensor = content
                .tensor(&mut file, &name, device)
                .map_err(|e| format!("Failed reading GGUF tensor {name}: {e}"))?;
            qtensors.insert(clean, qtensor);
        }
        drop(file);

        let hidden = cfg.hidden_size();
        let mut store = GgufTensorStore {
            qtensors,
            dtype,
            device: device.clone(),
        };
        let proj_in = store
            .take_linear("proj_in", true)
            .map_err(|e| format!("Failed loading GGUF proj_in: {e}"))?;
        let caption_proj_1 = store
            .take_linear("caption_projection.linear_1", true)
            .map_err(|e| format!("Failed loading GGUF caption_projection.linear_1: {e}"))?;
        let caption_proj_2 = store
            .take_linear("caption_projection.linear_2", true)
            .map_err(|e| format!("Failed loading GGUF caption_projection.linear_2: {e}"))?;
        let adaln_single = AdaLayerNormSingle::load_gguf(hidden, "time_embed", &mut store)
            .map_err(|e| format!("Failed loading GGUF time_embed: {e}"))?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(
                LtxTransformerBlock::load_gguf(
                    &cfg,
                    &format!("transformer_blocks.{i}"),
                    &mut store,
                )
                .map_err(|e| format!("Failed loading GGUF transformer_blocks.{i}: {e}"))?,
            );
        }
        let scale_shift_table = store
            .take_tensor("scale_shift_table")
            .map_err(|e| format!("Failed loading GGUF scale_shift_table: {e}"))?;
        let proj_out = store
            .take_linear("proj_out", true)
            .map_err(|e| format!("Failed loading GGUF proj_out: {e}"))?;
        drop(store);
        if device.is_metal() {
            let _ = device.synchronize();
        }
        Ok(Self {
            config: cfg,
            proj_in,
            caption_proj_1,
            caption_proj_2,
            adaln_single,
            blocks,
            scale_shift_table,
            proj_out,
        })
    }

    /// Runs a single forward velocity prediction `v_pred` on patchified video tokens.
    ///
    /// - `hidden_states`: `[B, F_lat * H_lat * W_lat, in_channels]`
    /// - `encoder_hidden_states`: `[B, seq_len, caption_channels]` (T5-XXL embeddings)
    /// - `timestep`: scalar sigma / timestep in `[0.0, 1000.0]`
    /// - `skip_self_attn_blocks`: optional block indices skipped during Spatiotemporal Guidance (STG)
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        hidden_states: &Tensor,
        encoder_hidden_states: &Tensor,
        timestep: f64,
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
        fps: f32,
        skip_self_attn_blocks: &[usize],
    ) -> Result<Tensor> {
        let (batch, _n_tok, _) = hidden_states.dims3()?;
        let dtype = hidden_states.dtype();
        let device = hidden_states.device();

        let mut x = self.proj_in.forward(hidden_states)?;
        let cap = self.caption_proj_1.forward(encoder_hidden_states)?.gelu()?;
        let cap = self.caption_proj_2.forward(&cap)?;

        let (temb_mod6, emb) = self.adaln_single.forward(timestep, batch, dtype, device)?;
        let (cos, sin) = compute_ltx_3d_rope_cos_sin(
            f_lat,
            h_lat,
            w_lat,
            self.config.attention_head_dim,
            fps,
            self.config.rope_theta,
            dtype,
            device,
        )?;

        for (idx, block) in self.blocks.iter().enumerate() {
            let skip = skip_self_attn_blocks.contains(&idx);
            x = block.forward(&x, &cap, &temb_mod6, (&cos, &sin), skip)?;
        }

        // Final AdaLN-Single output modulation + projection back to 128 latent channels
        let out_table = self.scale_shift_table.unsqueeze(0)?; // [1, 2, H]
        let emb_exp = emb.unsqueeze(1)?; // [B, 1, H]
        let out_mod = out_table.broadcast_add(&emb_exp)?;
        let shift_out = out_mod.narrow(1, 0, 1)?;
        let scale_out = out_mod.narrow(1, 1, 1)?;
        let x_norm = layer_norm_no_affine(&x, self.config.eps)?;
        let x_final = x_norm
            .broadcast_mul(&(scale_out + 1.0)?)?
            .broadcast_add(&shift_out)?;
        self.proj_out.forward(&x_final)
    }
}

/// Helper to create a zero-initialized `VarBuilder` for shape/parity testing.
pub fn make_test_ltx_dit(cfg: LtxDitConfig, device: &Device) -> Result<LtxVideoTransformer3DModel> {
    let vb = VarBuilder::zeros(DType::F32, device);
    let _ = Arc::new(0usize);
    LtxVideoTransformer3DModel::load(cfg, vb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_3d_preserves_vector_norms_and_varies_with_fps() {
        let dev = Device::Cpu;
        let (cos24, sin24) =
            compute_ltx_3d_rope_cos_sin(2, 4, 4, 12, 24.0, 10_000.0, DType::F32, &dev).unwrap();
        let (cos12, _sin12) =
            compute_ltx_3d_rope_cos_sin(2, 4, 4, 12, 12.0, 10_000.0, DType::F32, &dev).unwrap();
        assert_eq!(cos24.dims(), &[1, 1, 32, 12]);

        // Rotating a vector by RoPE must preserve its L2 norm
        let x = Tensor::ones((1, 2, 32, 12), DType::F32, &dev).unwrap();
        let rot = apply_rope_3d(&x, &cos24, &sin24).unwrap();
        let norm_in: f32 = x.sqr().unwrap().sum_all().unwrap().to_scalar().unwrap();
        let norm_out: f32 = rot.sqr().unwrap().sum_all().unwrap().to_scalar().unwrap();
        assert!((norm_in - norm_out).abs() < 1e-3);

        // Changing FPS must shift temporal RoPE angles on frame 1
        let diff: f32 = (&cos24 - &cos12)
            .unwrap()
            .abs()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar()
            .unwrap();
        assert!(diff > 1e-3, "3D RoPE should respond to FPS scaling");
    }

    #[test]
    fn tiny_ltx_dit_forward_produces_exact_velocity_shape() {
        let dev = Device::Cpu;
        let cfg = LtxDitConfig::tiny_test();
        let model = make_test_ltx_dit(cfg.clone(), &dev).unwrap();
        let x = Tensor::randn(0.0f32, 1.0, (1, 2 * 3 * 4, cfg.in_channels), &dev).unwrap();
        let cap = Tensor::randn(0.0f32, 1.0, (1, 8, cfg.caption_channels), &dev).unwrap();

        let v = model.forward(&x, &cap, 500.0, 2, 3, 4, 24.0, &[]).unwrap();
        assert_eq!(v.dims(), &[1, 24, cfg.out_channels]);

        // STG skip-block path should also run cleanly
        let v_stg = model.forward(&x, &cap, 500.0, 2, 3, 4, 24.0, &[1]).unwrap();
        assert_eq!(v_stg.dims(), &[1, 24, cfg.out_channels]);
    }
}
