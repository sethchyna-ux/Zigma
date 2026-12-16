//! Zero-clone persistent Candle UNet2D with injected `LoraLinear` adapters.
//!
//! Builds the UNet graph once prior to training, keeps frozen base weights detached
//! (supporting optional `F16` base storage with on-the-fly upcasting to `x.dtype()`
//! so Pascal `sm_61` and Metal never hit `DTypeMismatch`), and keeps all `lora_down` /
//! `lora_up` `Var`s strictly in `DType::F32`.

use crate::training::image_lora::unet_key_to_kohya_base;
use candle::{DType, Device, IndexOp, Module, Result as CandleResult, Tensor, Var, D};
use candle_nn as nn;
use candle_nn::VarMap;
use candle_transformers::models::stable_diffusion::{
    embeddings::{TimestepEmbedding, Timesteps},
    resnet::{ResnetBlock2D, ResnetBlock2DConfig},
    unet_2d::{BlockConfig, UNet2DConditionModelConfig},
};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Low-rank adapter layer wrapping a frozen base linear weight `W0` with trainable
/// `F32` `lora_down` `[rank, in_dim]` and `lora_up` `[out_dim, rank]`.
#[derive(Debug, Clone)]
pub struct LoraLinear {
    base_weight: Tensor,
    base_bias: Option<Tensor>,
    lora_down: Var,
    lora_up: Var,
    scale: f64,
    out_dim: usize,
    kohya_base: String,
}

impl LoraLinear {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        base_weight: Tensor,
        base_bias: Option<Tensor>,
        rank: usize,
        alpha: f32,
        kohya_base: String,
        varmap: &VarMap,
        seed: u64,
    ) -> Result<Self, String> {
        if rank == 0 {
            return Err("LoraLinear rank must be at least 1".into());
        }
        let (out_dim, in_dim) = base_weight
            .dims2()
            .map_err(|e| format!("Expected 2D weight for {kohya_base}: {e}"))?;
        let dev = base_weight.device().clone();

        // Always keep trainable LoRA weights strictly in F32.
        let std_dev = 1.0 / (rank as f64).sqrt();
        let mut rng = StdRng::seed_from_u64(seed);
        let mut down_vec = Vec::with_capacity(rank * in_dim);
        // Box-Muller deterministic Kaiming-style init for portable CPU/Metal/CUDA parity.
        while down_vec.len() < rank * in_dim {
            let u1 = rng.random::<f64>().clamp(1e-7, 1.0);
            let u2 = rng.random::<f64>();
            let mag = (-2.0 * u1.ln()).sqrt() * std_dev;
            let theta = 2.0 * std::f64::consts::PI * u2;
            down_vec.push((mag * theta.cos()) as f32);
            if down_vec.len() < rank * in_dim {
                down_vec.push((mag * theta.sin()) as f32);
            }
        }
        let down_t = Tensor::from_vec(down_vec, (rank, in_dim), &dev).map_err(|e| e.to_string())?;
        let up_t = Tensor::zeros((out_dim, rank), DType::F32, &dev).map_err(|e| e.to_string())?;
        let lora_down = Var::from_tensor(&down_t).map_err(|e| e.to_string())?;
        let lora_up = Var::from_tensor(&up_t).map_err(|e| e.to_string())?;

        {
            let mut data = varmap.data().lock().map_err(|e| e.to_string())?;
            data.insert(format!("{kohya_base}.lora_down.weight"), lora_down.clone());
            data.insert(format!("{kohya_base}.lora_up.weight"), lora_up.clone());
        }

        let detached_bias = base_bias.map(|b| b.detach());
        Ok(Self {
            base_weight: base_weight.detach(),
            base_bias: detached_bias,
            lora_down,
            lora_up,
            scale: f64::from(alpha) / rank as f64,
            out_dim,
            kohya_base,
        })
    }

    pub fn base_weight(&self) -> &Tensor {
        &self.base_weight
    }

    pub fn kohya_base(&self) -> &str {
        &self.kohya_base
    }

    pub fn lora_down(&self) -> &Var {
        &self.lora_down
    }

    pub fn lora_up(&self) -> &Var {
        &self.lora_up
    }

    pub fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let dims = xs.dims().to_vec();
        let Some((&in_dim, leading)) = dims.split_last() else {
            return Err(candle::Error::Msg(
                "LoraLinear input tensor cannot be a scalar".into(),
            ));
        };
        let rows: usize = leading.iter().product();
        let xs_2d = xs.contiguous()?.reshape((rows, in_dim))?;

        // Never downcast activations `xs` on Pascal (sm_61); upcast frozen base weight if needed.
        let base_w = if self.base_weight.dtype() != xs_2d.dtype() {
            self.base_weight.to_dtype(xs_2d.dtype())?
        } else {
            self.base_weight.clone()
        };
        let mut out = xs_2d.matmul(&base_w.t()?)?;
        if let Some(ref bias) = self.base_bias {
            let b = if bias.dtype() != out.dtype() {
                bias.to_dtype(out.dtype())?
            } else {
                bias.clone()
            };
            out = out.broadcast_add(&b)?;
        }

        let xs_f32 = if xs_2d.dtype() != DType::F32 {
            xs_2d.to_dtype(DType::F32)?
        } else {
            xs_2d
        };
        let delta_f32 = xs_f32
            .matmul(&self.lora_down.as_tensor().t()?)?
            .matmul(&self.lora_up.as_tensor().t()?)?;
        let delta_f32 = (delta_f32 * self.scale)?;
        let delta = if delta_f32.dtype() != out.dtype() {
            delta_f32.to_dtype(out.dtype())?
        } else {
            delta_f32
        };

        let combined = (out + delta)?;
        let mut out_dims = leading.to_vec();
        out_dims.push(self.out_dim);
        combined.reshape(out_dims)
    }
}

#[derive(Clone)]
struct LoraBuildContext {
    base_weights: Arc<HashMap<String, Tensor>>,
    varmap: VarMap,
    rank: usize,
    alpha: f32,
    base_storage_dtype: DType,
    seed: u64,
    handles: Arc<Mutex<Vec<LoraHandle>>>,
}

#[derive(Debug, Clone)]
pub struct LoraHandle {
    pub unet_key: String,
    pub kohya_base: String,
    pub down: Var,
    pub up: Var,
}

impl LoraBuildContext {
    fn build_lora_linear(
        &self,
        unet_prefix: &str,
        layer_offset: u64,
    ) -> Result<LoraLinear, String> {
        let weight_key = format!("{unet_prefix}.weight");
        let raw_w = self
            .base_weights
            .get(&weight_key)
            .ok_or_else(|| format!("Missing UNet base weight '{weight_key}'"))?;
        let base_w = if raw_w.dtype() != self.base_storage_dtype {
            raw_w
                .to_dtype(self.base_storage_dtype)
                .map_err(|e| format!("Failed casting {weight_key}: {e}"))?
        } else {
            raw_w.clone()
        };
        let bias_key = format!("{unet_prefix}.bias");
        let base_b = match self.base_weights.get(&bias_key) {
            Some(b) => Some(
                b.to_dtype(DType::F32)
                    .map_err(|e| format!("Failed casting {bias_key}: {e}"))?,
            ),
            None => None,
        };
        let kohya_base = unet_key_to_kohya_base(&weight_key);
        let layer_seed = self
            .seed
            .wrapping_add(layer_offset.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let linear = LoraLinear::new(
            base_w,
            base_b,
            self.rank,
            self.alpha,
            kohya_base.clone(),
            &self.varmap,
            layer_seed,
        )?;
        let mut guard = self.handles.lock().map_err(|e| e.to_string())?;
        guard.push(LoraHandle {
            unet_key: weight_key,
            kohya_base,
            down: linear.lora_down().clone(),
            up: linear.lora_up().clone(),
        });
        Ok(linear)
    }
}

#[derive(Debug)]
struct FrozenGeGlu {
    proj: nn::Linear,
}

impl FrozenGeGlu {
    fn new(vs: nn::VarBuilder, dim_in: usize, dim_out: usize) -> CandleResult<Self> {
        let proj = nn::linear(dim_in, dim_out * 2, vs.pp("proj"))?;
        Ok(Self { proj })
    }

    fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let chunks = self.proj.forward(xs)?.chunk(2, D::Minus1)?;
        let (a, b) = match chunks.as_slice() {
            [first, second] => (first, second),
            _ => {
                return Err(candle::Error::Msg(
                    "GeGlu chunk(2) did not yield 2 tensors".into(),
                ))
            }
        };
        a * b.gelu()?
    }
}

#[derive(Debug)]
struct FrozenFeedForward {
    project_in: FrozenGeGlu,
    linear: nn::Linear,
}

impl FrozenFeedForward {
    fn new(vs: nn::VarBuilder, dim: usize, mult: usize) -> CandleResult<Self> {
        let inner_dim = dim * mult;
        let vs = vs.pp("net");
        let project_in = FrozenGeGlu::new(vs.pp("0"), dim, inner_dim)?;
        let linear = nn::linear(inner_dim, dim, vs.pp("2"))?;
        Ok(Self { project_in, linear })
    }

    fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let xs = self.project_in.forward(xs)?;
        self.linear.forward(&xs)
    }
}

#[derive(Debug)]
struct LoraCrossAttention {
    to_q: LoraLinear,
    to_k: LoraLinear,
    to_v: LoraLinear,
    to_out: LoraLinear,
    heads: usize,
    scale: f64,
    slice_size: Option<usize>,
}

impl LoraCrossAttention {
    fn new(
        ctx: &LoraBuildContext,
        prefix: &str,
        heads: usize,
        dim_head: usize,
        slice_size: Option<usize>,
    ) -> Result<Self, String> {
        let handle_idx = ctx.handles.lock().map_err(|e| e.to_string())?.len() as u64;
        let to_q = ctx.build_lora_linear(&format!("{prefix}.to_q"), handle_idx)?;
        let to_k = ctx.build_lora_linear(&format!("{prefix}.to_k"), handle_idx + 1)?;
        let to_v = ctx.build_lora_linear(&format!("{prefix}.to_v"), handle_idx + 2)?;
        let to_out = ctx.build_lora_linear(&format!("{prefix}.to_out.0"), handle_idx + 3)?;
        Ok(Self {
            to_q,
            to_k,
            to_v,
            to_out,
            heads,
            scale: 1.0 / (dim_head as f64).sqrt(),
            slice_size,
        })
    }

    fn reshape_heads_to_batch_dim(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let (batch_size, seq_len, dim) = xs.dims3()?;
        xs.reshape((batch_size, seq_len, self.heads, dim / self.heads))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch_size * self.heads, seq_len, dim / self.heads))
    }

    fn reshape_batch_dim_to_heads(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let (batch_size, seq_len, dim) = xs.dims3()?;
        xs.reshape((batch_size / self.heads, self.heads, seq_len, dim))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch_size / self.heads, seq_len, dim * self.heads))
    }

    fn attention(&self, query: &Tensor, key: &Tensor, value: &Tensor) -> CandleResult<Tensor> {
        let in_dtype = query.dtype();
        let query = query.to_dtype(DType::F32)?;
        let key = key.to_dtype(DType::F32)?;
        let value = value.to_dtype(DType::F32)?;
        let scores = query.matmul(&(key.t()? * self.scale)?)?;
        let probs = nn::ops::softmax_last_dim(&scores)?;
        let xs = probs.matmul(&value)?.to_dtype(in_dtype)?;
        self.reshape_batch_dim_to_heads(&xs)
    }

    fn sliced_attention(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        slice_size: usize,
    ) -> CandleResult<Tensor> {
        let batch_size_attention = query.dim(0)?;
        let ranges = attention_slice_ranges(batch_size_attention, slice_size);
        let mut hidden_states = Vec::with_capacity(ranges.len());
        let in_dtype = query.dtype();
        let query = query.to_dtype(DType::F32)?;
        let key = key.to_dtype(DType::F32)?;
        let value = value.to_dtype(DType::F32)?;

        for (start_idx, end_idx) in ranges {
            let xs = query
                .i(start_idx..end_idx)?
                .matmul(&(key.i(start_idx..end_idx)?.t()? * self.scale)?)?;
            let xs = nn::ops::softmax(&xs, D::Minus1)?.matmul(&value.i(start_idx..end_idx)?)?;
            hidden_states.push(xs);
        }
        let stacked = Tensor::stack(&hidden_states, 0)?.to_dtype(in_dtype)?;
        self.reshape_batch_dim_to_heads(&stacked)
    }

    fn forward(&self, xs: &Tensor, context: Option<&Tensor>) -> CandleResult<Tensor> {
        let query = self.to_q.forward(xs)?;
        let context = context.unwrap_or(xs).contiguous()?;
        let key = self.to_k.forward(&context)?;
        let value = self.to_v.forward(&context)?;
        let query = self.reshape_heads_to_batch_dim(&query)?;
        let key = self.reshape_heads_to_batch_dim(&key)?;
        let value = self.reshape_heads_to_batch_dim(&value)?;
        let dim0 = query.dim(0)?;
        let slice_size = self.slice_size.filter(|&s| s > 0 && dim0 >= s);
        let out = match slice_size {
            None => self.attention(&query, &key, &value)?,
            Some(s) => self.sliced_attention(&query, &key, &value, s)?,
        };
        self.to_out.forward(&out)
    }
}

fn attention_slice_ranges(total: usize, slice_size: usize) -> Vec<(usize, usize)> {
    debug_assert!(slice_size > 0);
    let mut ranges = Vec::with_capacity(total.div_ceil(slice_size));
    let mut start = 0;
    while start < total {
        let end = (start + slice_size).min(total);
        ranges.push((start, end));
        start = end;
    }
    ranges
}

#[derive(Debug)]
struct LoraBasicTransformerBlock {
    attn1: LoraCrossAttention,
    ff: FrozenFeedForward,
    attn2: LoraCrossAttention,
    norm1: nn::LayerNorm,
    norm2: nn::LayerNorm,
    norm3: nn::LayerNorm,
}

impl LoraBasicTransformerBlock {
    fn new(
        vs: &nn::VarBuilder,
        ctx: &LoraBuildContext,
        prefix: &str,
        dim: usize,
        n_heads: usize,
        d_head: usize,
        sliced_attention_size: Option<usize>,
    ) -> Result<Self, String> {
        let attn1 = LoraCrossAttention::new(
            ctx,
            &format!("{prefix}.attn1"),
            n_heads,
            d_head,
            sliced_attention_size,
        )?;
        let ff = FrozenFeedForward::new(vs.pp("ff"), dim, 4)
            .map_err(|e| format!("Failed building {prefix}.ff: {e}"))?;
        let attn2 = LoraCrossAttention::new(
            ctx,
            &format!("{prefix}.attn2"),
            n_heads,
            d_head,
            sliced_attention_size,
        )?;
        let norm1 = nn::layer_norm(dim, 1e-5, vs.pp("norm1"))
            .map_err(|e| format!("Failed building {prefix}.norm1: {e}"))?;
        let norm2 = nn::layer_norm(dim, 1e-5, vs.pp("norm2"))
            .map_err(|e| format!("Failed building {prefix}.norm2: {e}"))?;
        let norm3 = nn::layer_norm(dim, 1e-5, vs.pp("norm3"))
            .map_err(|e| format!("Failed building {prefix}.norm3: {e}"))?;
        Ok(Self {
            attn1,
            ff,
            attn2,
            norm1,
            norm2,
            norm3,
        })
    }

    fn forward(&self, xs: &Tensor, context: Option<&Tensor>) -> CandleResult<Tensor> {
        let xs = (self.attn1.forward(&self.norm1.forward(xs)?, None)? + xs)?;
        let xs = (self.attn2.forward(&self.norm2.forward(&xs)?, context)? + xs)?;
        self.ff.forward(&self.norm3.forward(&xs)?)? + xs
    }
}

#[derive(Debug)]
enum LoraProj {
    Conv2d(nn::Conv2d),
    Linear(nn::Linear),
}

#[derive(Debug)]
struct LoraSpatialTransformer {
    norm: nn::GroupNorm,
    proj_in: LoraProj,
    transformer_blocks: Vec<LoraBasicTransformerBlock>,
    proj_out: LoraProj,
}

impl LoraSpatialTransformer {
    #[allow(clippy::too_many_arguments)]
    fn new(
        vs: nn::VarBuilder,
        ctx: &LoraBuildContext,
        prefix: &str,
        in_channels: usize,
        n_heads: usize,
        d_head: usize,
        depth: usize,
        num_groups: usize,
        sliced_attention_size: Option<usize>,
        use_linear_projection: bool,
    ) -> Result<Self, String> {
        let inner_dim = n_heads * d_head;
        let norm = nn::group_norm(num_groups, in_channels, 1e-6, vs.pp("norm"))
            .map_err(|e| format!("Failed building {prefix}.norm: {e}"))?;
        let proj_in = if use_linear_projection {
            LoraProj::Linear(
                nn::linear(in_channels, inner_dim, vs.pp("proj_in"))
                    .map_err(|e| format!("Failed building {prefix}.proj_in: {e}"))?,
            )
        } else {
            LoraProj::Conv2d(
                nn::conv2d(
                    in_channels,
                    inner_dim,
                    1,
                    Default::default(),
                    vs.pp("proj_in"),
                )
                .map_err(|e| format!("Failed building {prefix}.proj_in: {e}"))?,
            )
        };
        let vs_tb = vs.pp("transformer_blocks");
        let mut transformer_blocks = Vec::with_capacity(depth);
        for idx in 0..depth {
            let block_prefix = format!("{prefix}.transformer_blocks.{idx}");
            transformer_blocks.push(LoraBasicTransformerBlock::new(
                &vs_tb.pp(idx.to_string()),
                ctx,
                &block_prefix,
                inner_dim,
                n_heads,
                d_head,
                sliced_attention_size,
            )?);
        }
        let proj_out = if use_linear_projection {
            LoraProj::Linear(
                nn::linear(inner_dim, in_channels, vs.pp("proj_out"))
                    .map_err(|e| format!("Failed building {prefix}.proj_out: {e}"))?,
            )
        } else {
            LoraProj::Conv2d(
                nn::conv2d(
                    inner_dim,
                    in_channels,
                    1,
                    Default::default(),
                    vs.pp("proj_out"),
                )
                .map_err(|e| format!("Failed building {prefix}.proj_out: {e}"))?,
            )
        };
        Ok(Self {
            norm,
            proj_in,
            transformer_blocks,
            proj_out,
        })
    }

    fn forward(&self, xs: &Tensor, context: Option<&Tensor>) -> CandleResult<Tensor> {
        let (batch, _channel, height, weight) = xs.dims4()?;
        let residual = xs;
        let xs = self.norm.forward(xs)?;
        let (inner_dim, xs) = match &self.proj_in {
            LoraProj::Conv2d(p) => {
                let xs = p.forward(&xs)?;
                let inner_dim = xs.dim(1)?;
                let xs = xs.transpose(1, 2)?.t()?.contiguous()?.reshape((
                    batch,
                    height * weight,
                    inner_dim,
                ))?;
                (inner_dim, xs)
            }
            LoraProj::Linear(p) => {
                let input_dim = xs.dim(1)?;
                let xs = xs.transpose(1, 2)?.t()?.contiguous()?.reshape((
                    batch,
                    height * weight,
                    input_dim,
                ))?;
                let xs = p.forward(&xs)?;
                let projected_dim = xs.dim(2)?;
                (projected_dim, xs)
            }
        };
        let mut xs = xs;
        for block in &self.transformer_blocks {
            xs = block.forward(&xs, context)?;
        }
        let xs = match &self.proj_out {
            LoraProj::Conv2d(p) => p.forward(
                &xs.contiguous()?
                    .reshape((batch, height, weight, inner_dim))?
                    .t()?
                    .transpose(1, 2)?,
            )?,
            LoraProj::Linear(p) => {
                let xs = p.forward(&xs)?;
                let output_dim = xs.dim(2)?;
                xs.contiguous()?
                    .reshape((batch, height, weight, output_dim))?
                    .t()?
                    .transpose(1, 2)?
            }
        };
        xs + residual
    }
}

#[derive(Debug)]
struct FrozenDownsample2D {
    conv: nn::Conv2d,
    padding: usize,
}

impl FrozenDownsample2D {
    fn new(
        vs: nn::VarBuilder,
        in_channels: usize,
        out_channels: usize,
        padding: usize,
    ) -> CandleResult<Self> {
        let cfg = nn::Conv2dConfig {
            stride: 2,
            padding,
            ..Default::default()
        };
        let conv = nn::conv2d(in_channels, out_channels, 3, cfg, vs.pp("conv"))?;
        Ok(Self { conv, padding })
    }

    fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        if self.padding == 0 {
            let xs = xs
                .pad_with_zeros(D::Minus1, 0, 1)?
                .pad_with_zeros(D::Minus2, 0, 1)?;
            self.conv.forward(&xs)
        } else {
            self.conv.forward(xs)
        }
    }
}

#[derive(Debug)]
struct FrozenUpsample2D {
    conv: nn::Conv2d,
}

impl FrozenUpsample2D {
    fn new(vs: nn::VarBuilder, in_channels: usize, out_channels: usize) -> CandleResult<Self> {
        let cfg = nn::Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let conv = nn::conv2d(in_channels, out_channels, 3, cfg, vs.pp("conv"))?;
        Ok(Self { conv })
    }

    fn forward(&self, xs: &Tensor, size: Option<(usize, usize)>) -> CandleResult<Tensor> {
        let xs = match size {
            None => {
                let (_b, _c, h, w) = xs.dims4()?;
                xs.upsample_nearest2d(2 * h, 2 * w)?
            }
            Some((h, w)) => xs.upsample_nearest2d(h, w)?,
        };
        self.conv.forward(&xs)
    }
}

#[derive(Debug)]
struct LoraDownBlock2D {
    resnets: Vec<ResnetBlock2D>,
    downsampler: Option<FrozenDownsample2D>,
}

impl LoraDownBlock2D {
    fn new(
        vs: nn::VarBuilder,
        in_channels: usize,
        out_channels: usize,
        temb_channels: usize,
        config: &UNet2DConditionModelConfig,
        add_downsample: bool,
    ) -> CandleResult<Self> {
        let vs_resnets = vs.pp("resnets");
        let resnet_cfg = ResnetBlock2DConfig {
            out_channels: Some(out_channels),
            eps: config.norm_eps,
            groups: config.norm_num_groups,
            output_scale_factor: 1.0,
            temb_channels: Some(temb_channels),
            ..Default::default()
        };
        let mut resnets = Vec::with_capacity(config.layers_per_block);
        for i in 0..config.layers_per_block {
            let ic = if i == 0 { in_channels } else { out_channels };
            resnets.push(ResnetBlock2D::new(
                vs_resnets.pp(i.to_string()),
                ic,
                resnet_cfg,
            )?);
        }
        let downsampler = if add_downsample {
            Some(FrozenDownsample2D::new(
                vs.pp("downsamplers").pp("0"),
                out_channels,
                out_channels,
                config.downsample_padding,
            )?)
        } else {
            None
        };
        Ok(Self {
            resnets,
            downsampler,
        })
    }

    fn forward(&self, xs: &Tensor, temb: &Tensor) -> CandleResult<(Tensor, Vec<Tensor>)> {
        let mut xs = xs.clone();
        let mut states = Vec::with_capacity(self.resnets.len() + 1);
        for resnet in &self.resnets {
            xs = resnet.forward(&xs, Some(temb))?;
            states.push(xs.clone());
        }
        let xs = match &self.downsampler {
            Some(ds) => {
                let xs = ds.forward(&xs)?;
                states.push(xs.clone());
                xs
            }
            None => xs,
        };
        Ok((xs, states))
    }
}

#[derive(Debug)]
struct LoraCrossAttnDownBlock2D {
    resnets: Vec<ResnetBlock2D>,
    attentions: Vec<LoraSpatialTransformer>,
    downsampler: Option<FrozenDownsample2D>,
}

impl LoraCrossAttnDownBlock2D {
    #[allow(clippy::too_many_arguments)]
    fn new(
        vs: nn::VarBuilder,
        ctx: &LoraBuildContext,
        block_idx: usize,
        in_channels: usize,
        out_channels: usize,
        temb_channels: usize,
        block: BlockConfig,
        depth: usize,
        sliced_attention_size: Option<usize>,
        config: &UNet2DConditionModelConfig,
        add_downsample: bool,
    ) -> Result<Self, String> {
        let down = LoraDownBlock2D::new(
            vs.clone(),
            in_channels,
            out_channels,
            temb_channels,
            config,
            add_downsample,
        )
        .map_err(|e| format!("Failed building down_blocks.{block_idx}: {e}"))?;

        let n_heads = block.attention_head_dim;
        let d_head = out_channels / n_heads;
        let vs_attn = vs.pp("attentions");
        let mut attentions = Vec::with_capacity(config.layers_per_block);
        for i in 0..config.layers_per_block {
            let attn_prefix = format!("down_blocks.{block_idx}.attentions.{i}");
            attentions.push(LoraSpatialTransformer::new(
                vs_attn.pp(i.to_string()),
                ctx,
                &attn_prefix,
                out_channels,
                n_heads,
                d_head,
                depth,
                config.norm_num_groups,
                sliced_attention_size,
                config.use_linear_projection,
            )?);
        }
        Ok(Self {
            resnets: down.resnets,
            attentions,
            downsampler: down.downsampler,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        temb: &Tensor,
        encoder_hidden_states: &Tensor,
    ) -> CandleResult<(Tensor, Vec<Tensor>)> {
        let mut xs = xs.clone();
        let mut states = Vec::with_capacity(self.resnets.len() + 1);
        for (resnet, attn) in self.resnets.iter().zip(self.attentions.iter()) {
            xs = resnet.forward(&xs, Some(temb))?;
            xs = attn.forward(&xs, Some(encoder_hidden_states))?;
            states.push(xs.clone());
        }
        let xs = match &self.downsampler {
            Some(ds) => {
                let xs = ds.forward(&xs)?;
                states.push(xs.clone());
                xs
            }
            None => xs,
        };
        Ok((xs, states))
    }
}

#[derive(Debug)]
struct LoraMidBlock2DCrossAttn {
    resnet0: ResnetBlock2D,
    attn: LoraSpatialTransformer,
    resnet1: ResnetBlock2D,
}

impl LoraMidBlock2DCrossAttn {
    fn new(
        vs: nn::VarBuilder,
        ctx: &LoraBuildContext,
        channels: usize,
        temb_channels: usize,
        n_heads: usize,
        depth: usize,
        config: &UNet2DConditionModelConfig,
    ) -> Result<Self, String> {
        let resnet_cfg = ResnetBlock2DConfig {
            eps: config.norm_eps,
            groups: config.norm_num_groups,
            output_scale_factor: config.mid_block_scale_factor,
            temb_channels: Some(temb_channels),
            ..Default::default()
        };
        let vs_resnets = vs.pp("resnets");
        let resnet0 = ResnetBlock2D::new(vs_resnets.pp("0"), channels, resnet_cfg)
            .map_err(|e| format!("Failed building mid_block.resnets.0: {e}"))?;
        let resnet1 = ResnetBlock2D::new(vs_resnets.pp("1"), channels, resnet_cfg)
            .map_err(|e| format!("Failed building mid_block.resnets.1: {e}"))?;
        let attn = LoraSpatialTransformer::new(
            vs.pp("attentions").pp("0"),
            ctx,
            "mid_block.attentions.0",
            channels,
            n_heads,
            channels / n_heads,
            depth,
            config.norm_num_groups,
            config.sliced_attention_size,
            config.use_linear_projection,
        )?;
        Ok(Self {
            resnet0,
            attn,
            resnet1,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        temb: &Tensor,
        encoder_hidden_states: &Tensor,
    ) -> CandleResult<Tensor> {
        let xs = self.resnet0.forward(xs, Some(temb))?;
        let xs = self.attn.forward(&xs, Some(encoder_hidden_states))?;
        self.resnet1.forward(&xs, Some(temb))
    }
}

#[derive(Debug)]
struct LoraUpBlock2D {
    resnets: Vec<ResnetBlock2D>,
    upsampler: Option<FrozenUpsample2D>,
}

impl LoraUpBlock2D {
    #[allow(clippy::too_many_arguments)]
    fn new(
        vs: nn::VarBuilder,
        in_channels: usize,
        prev_output_channels: usize,
        out_channels: usize,
        temb_channels: usize,
        config: &UNet2DConditionModelConfig,
        add_upsample: bool,
    ) -> CandleResult<Self> {
        let num_layers = config.layers_per_block + 1;
        let vs_resnets = vs.pp("resnets");
        let resnet_cfg = ResnetBlock2DConfig {
            out_channels: Some(out_channels),
            temb_channels: Some(temb_channels),
            eps: config.norm_eps,
            groups: config.norm_num_groups,
            output_scale_factor: 1.0,
            ..Default::default()
        };
        let mut resnets = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let res_skip_channels = if i == num_layers - 1 {
                in_channels
            } else {
                out_channels
            };
            let resnet_in_channels = if i == 0 {
                prev_output_channels
            } else {
                out_channels
            };
            resnets.push(ResnetBlock2D::new(
                vs_resnets.pp(i.to_string()),
                resnet_in_channels + res_skip_channels,
                resnet_cfg,
            )?);
        }
        let upsampler = if add_upsample {
            Some(FrozenUpsample2D::new(
                vs.pp("upsamplers").pp("0"),
                out_channels,
                out_channels,
            )?)
        } else {
            None
        };
        Ok(Self { resnets, upsampler })
    }

    fn forward(
        &self,
        xs: &Tensor,
        res_xs: &[Tensor],
        temb: &Tensor,
        upsample_size: Option<(usize, usize)>,
    ) -> CandleResult<Tensor> {
        let mut xs = xs.clone();
        for (index, resnet) in self.resnets.iter().enumerate() {
            let skip = res_xs
                .get(res_xs.len().saturating_sub(index + 1))
                .ok_or_else(|| candle::Error::Msg("Missing UNet skip residual".into()))?;
            xs = Tensor::cat(&[&xs, skip], 1)?.contiguous()?;
            xs = resnet.forward(&xs, Some(temb))?;
        }
        match &self.upsampler {
            Some(up) => up.forward(&xs, upsample_size),
            None => Ok(xs),
        }
    }
}

#[derive(Debug)]
struct LoraCrossAttnUpBlock2D {
    resnets: Vec<ResnetBlock2D>,
    attentions: Vec<LoraSpatialTransformer>,
    upsampler: Option<FrozenUpsample2D>,
}

impl LoraCrossAttnUpBlock2D {
    #[allow(clippy::too_many_arguments)]
    fn new(
        vs: nn::VarBuilder,
        ctx: &LoraBuildContext,
        block_idx: usize,
        in_channels: usize,
        prev_output_channels: usize,
        out_channels: usize,
        temb_channels: usize,
        block: BlockConfig,
        depth: usize,
        sliced_attention_size: Option<usize>,
        config: &UNet2DConditionModelConfig,
        add_upsample: bool,
    ) -> Result<Self, String> {
        let up = LoraUpBlock2D::new(
            vs.clone(),
            in_channels,
            prev_output_channels,
            out_channels,
            temb_channels,
            config,
            add_upsample,
        )
        .map_err(|e| format!("Failed building up_blocks.{block_idx}: {e}"))?;

        let num_layers = config.layers_per_block + 1;
        let n_heads = block.attention_head_dim;
        let d_head = out_channels / n_heads;
        let vs_attn = vs.pp("attentions");
        let mut attentions = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let attn_prefix = format!("up_blocks.{block_idx}.attentions.{i}");
            attentions.push(LoraSpatialTransformer::new(
                vs_attn.pp(i.to_string()),
                ctx,
                &attn_prefix,
                out_channels,
                n_heads,
                d_head,
                depth,
                config.norm_num_groups,
                sliced_attention_size,
                config.use_linear_projection,
            )?);
        }
        Ok(Self {
            resnets: up.resnets,
            attentions,
            upsampler: up.upsampler,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        res_xs: &[Tensor],
        temb: &Tensor,
        upsample_size: Option<(usize, usize)>,
        encoder_hidden_states: &Tensor,
    ) -> CandleResult<Tensor> {
        let mut xs = xs.clone();
        for (index, (resnet, attn)) in self.resnets.iter().zip(self.attentions.iter()).enumerate() {
            let skip = res_xs
                .get(res_xs.len().saturating_sub(index + 1))
                .ok_or_else(|| candle::Error::Msg("Missing UNet skip residual".into()))?;
            xs = Tensor::cat(&[&xs, skip], 1)?.contiguous()?;
            xs = resnet.forward(&xs, Some(temb))?;
            xs = attn.forward(&xs, Some(encoder_hidden_states))?;
        }
        match &self.upsampler {
            Some(up) => up.forward(&xs, upsample_size),
            None => Ok(xs),
        }
    }
}

#[derive(Debug)]
enum LoraUNetDownBlock {
    Basic(LoraDownBlock2D),
    CrossAttn(LoraCrossAttnDownBlock2D),
}

#[derive(Debug)]
enum LoraUNetUpBlock {
    Basic(LoraUpBlock2D),
    CrossAttn(LoraCrossAttnUpBlock2D),
}

/// Persistent UNet2DConditionModel built once with frozen base weights and trainable `F32`
/// `LoraLinear` adapters injected across `attn1`/`attn2` projections.
#[derive(Debug)]
pub struct LoraUNet2DConditionModel {
    conv_in: nn::Conv2d,
    time_proj: Timesteps,
    time_embedding: TimestepEmbedding,
    add_time_proj: Option<Timesteps>,
    add_embedding: Option<TimestepEmbedding>,
    down_blocks: Vec<LoraUNetDownBlock>,
    mid_block: LoraMidBlock2DCrossAttn,
    up_blocks: Vec<LoraUNetUpBlock>,
    conv_norm_out: nn::GroupNorm,
    conv_out: nn::Conv2d,
    config: UNet2DConditionModelConfig,
    handles: Vec<LoraHandle>,
}

fn slice_opt(configured: Option<usize>, attention_head_dim: usize) -> Option<usize> {
    match configured {
        Some(0) => Some((attention_head_dim / 2).max(1)),
        other => other,
    }
}

impl LoraUNet2DConditionModel {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        base_weights: HashMap<String, Tensor>,
        config: UNet2DConditionModelConfig,
        rank: usize,
        alpha: f32,
        base_storage_dtype: DType,
        seed: u64,
        device: &Device,
        varmap: &VarMap,
    ) -> Result<Self, String> {
        let first_block = config
            .blocks
            .first()
            .ok_or_else(|| "UNet config requires at least one block".to_string())?;
        let last_block = config
            .blocks
            .last()
            .ok_or_else(|| "UNet config requires at least one block".to_string())?;
        let n_blocks = config.blocks.len();
        let b_channels = first_block.out_channels;
        let bl_channels = last_block.out_channels;
        let time_embed_dim = b_channels * 4;
        let has_add_embedding = base_weights.contains_key("add_embedding.linear_1.weight");

        // Keep the explicit storage choice consistent across the complete frozen UNet and
        // partition LoRA attention weights out of the VarBuilder map so we never hold two
        // full copies of UNet weights in VRAM/unified memory during construction.
        let is_lora_attn_key = |key: &str| -> bool {
            (key.contains(".attn1.") || key.contains(".attn2."))
                && (key.ends_with(".to_q.weight")
                    || key.ends_with(".to_k.weight")
                    || key.ends_with(".to_v.weight")
                    || key.ends_with(".to_out.0.weight")
                    || key.ends_with(".to_q.bias")
                    || key.ends_with(".to_k.bias")
                    || key.ends_with(".to_v.bias")
                    || key.ends_with(".to_out.0.bias"))
        };
        let mut frozen_weights: HashMap<String, Tensor> =
            HashMap::with_capacity(base_weights.len());
        let mut lora_base_weights: HashMap<String, Tensor> = HashMap::new();
        for (k, t) in base_weights {
            let det = t.detach();
            if is_lora_attn_key(&k) {
                let target_dtype = if k.ends_with(".bias") {
                    DType::F32
                } else {
                    base_storage_dtype
                };
                let stored = if det.dtype() != target_dtype {
                    det.to_dtype(target_dtype).map_err(|e| e.to_string())?
                } else {
                    det
                };
                lora_base_weights.insert(k, stored);
            } else {
                let stored = if det.dtype() != base_storage_dtype {
                    det.to_dtype(base_storage_dtype)
                        .map_err(|e| e.to_string())?
                } else {
                    det
                };
                frozen_weights.insert(k, stored);
            }
        }

        let vs = nn::VarBuilder::from_tensors(frozen_weights, base_storage_dtype, device);
        let ctx = LoraBuildContext {
            base_weights: Arc::new(lora_base_weights),
            varmap: varmap.clone(),
            rank,
            alpha,
            base_storage_dtype,
            seed,
            handles: Arc::new(Mutex::new(Vec::new())),
        };

        let conv_cfg = nn::Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let conv_in = nn::conv2d(4, b_channels, 3, conv_cfg, vs.pp("conv_in"))
            .map_err(|e| format!("Failed building conv_in: {e}"))?;
        let time_proj = Timesteps::new(b_channels, config.flip_sin_to_cos, config.freq_shift);
        let time_embedding =
            TimestepEmbedding::new(vs.pp("time_embedding"), b_channels, time_embed_dim)
                .map_err(|e| format!("Failed building time_embedding: {e}"))?;

        let (add_time_proj, add_embedding) = if has_add_embedding {
            let add_proj = Timesteps::new(256, config.flip_sin_to_cos, config.freq_shift);
            let add_emb = TimestepEmbedding::new(vs.pp("add_embedding"), 2816, time_embed_dim)
                .map_err(|e| format!("Failed building SDXL add_embedding: {e}"))?;
            (Some(add_proj), Some(add_emb))
        } else {
            (None, None)
        };

        let vs_db = vs.pp("down_blocks");
        let mut down_blocks = Vec::with_capacity(n_blocks);
        for (i, &block) in config.blocks.iter().enumerate() {
            let in_c = if i > 0 {
                config
                    .blocks
                    .get(i - 1)
                    .map(|b| b.out_channels)
                    .unwrap_or(b_channels)
            } else {
                b_channels
            };
            let add_downsample = i < n_blocks - 1;
            let sliced = slice_opt(config.sliced_attention_size, block.attention_head_dim);
            if let Some(depth) = block.use_cross_attn {
                down_blocks.push(LoraUNetDownBlock::CrossAttn(LoraCrossAttnDownBlock2D::new(
                    vs_db.pp(i.to_string()),
                    &ctx,
                    i,
                    in_c,
                    block.out_channels,
                    time_embed_dim,
                    block,
                    depth,
                    sliced,
                    &config,
                    add_downsample,
                )?));
            } else {
                down_blocks.push(LoraUNetDownBlock::Basic(
                    LoraDownBlock2D::new(
                        vs_db.pp(i.to_string()),
                        in_c,
                        block.out_channels,
                        time_embed_dim,
                        &config,
                        add_downsample,
                    )
                    .map_err(|e| format!("Failed building down_blocks.{i}: {e}"))?,
                ));
            }
        }

        let mid_depth = last_block.use_cross_attn.unwrap_or(1);
        let mid_block = LoraMidBlock2DCrossAttn::new(
            vs.pp("mid_block"),
            &ctx,
            bl_channels,
            time_embed_dim,
            last_block.attention_head_dim,
            mid_depth,
            &config,
        )?;

        let vs_ub = vs.pp("up_blocks");
        let mut up_blocks = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            let block = *config
                .blocks
                .get(n_blocks - 1 - i)
                .ok_or_else(|| "UNet up_block index out of range".to_string())?;
            let prev_output_channels = if i > 0 {
                config
                    .blocks
                    .get(n_blocks - i)
                    .map(|b| b.out_channels)
                    .unwrap_or(bl_channels)
            } else {
                bl_channels
            };
            let in_c_idx = if i == n_blocks - 1 {
                0
            } else {
                n_blocks - i - 2
            };
            let in_c = config
                .blocks
                .get(in_c_idx)
                .map(|b| b.out_channels)
                .unwrap_or(b_channels);
            let add_upsample = i < n_blocks - 1;
            let sliced = slice_opt(config.sliced_attention_size, block.attention_head_dim);
            if let Some(depth) = block.use_cross_attn {
                up_blocks.push(LoraUNetUpBlock::CrossAttn(LoraCrossAttnUpBlock2D::new(
                    vs_ub.pp(i.to_string()),
                    &ctx,
                    i,
                    in_c,
                    prev_output_channels,
                    block.out_channels,
                    time_embed_dim,
                    block,
                    depth,
                    sliced,
                    &config,
                    add_upsample,
                )?));
            } else {
                up_blocks.push(LoraUNetUpBlock::Basic(
                    LoraUpBlock2D::new(
                        vs_ub.pp(i.to_string()),
                        in_c,
                        prev_output_channels,
                        block.out_channels,
                        time_embed_dim,
                        &config,
                        add_upsample,
                    )
                    .map_err(|e| format!("Failed building up_blocks.{i}: {e}"))?,
                ));
            }
        }

        let conv_norm_out = nn::group_norm(
            config.norm_num_groups,
            b_channels,
            config.norm_eps,
            vs.pp("conv_norm_out"),
        )
        .map_err(|e| format!("Failed building conv_norm_out: {e}"))?;
        let conv_out = nn::conv2d(b_channels, 4, 3, conv_cfg, vs.pp("conv_out"))
            .map_err(|e| format!("Failed building conv_out: {e}"))?;

        let mut handles = ctx.handles.lock().map_err(|e| e.to_string())?.clone();
        handles.sort_by(|a, b| a.kohya_base.cmp(&b.kohya_base));

        Ok(Self {
            conv_in,
            time_proj,
            time_embedding,
            add_time_proj,
            add_embedding,
            down_blocks,
            mid_block,
            up_blocks,
            conv_norm_out,
            conv_out,
            config,
            handles,
        })
    }

    pub fn is_sdxl(&self) -> bool {
        self.add_embedding.is_some()
    }

    pub fn lora_layer_count(&self) -> usize {
        self.handles.len()
    }

    pub fn handles(&self) -> &[LoraHandle] {
        &self.handles
    }

    pub fn lora_vars(&self) -> Vec<(String, Var)> {
        let mut out = Vec::with_capacity(self.handles.len() * 2);
        for h in &self.handles {
            out.push((format!("{}.lora_down.weight", h.kohya_base), h.down.clone()));
            out.push((format!("{}.lora_up.weight", h.kohya_base), h.up.clone()));
        }
        out
    }

    /// Exports all LoRA tensors + scalar `.alpha` metadata in Kohya `.safetensors` format.
    pub fn export_kohya_tensors(&self, alpha: f32) -> Result<HashMap<String, Tensor>, String> {
        let mut export_map: HashMap<String, Tensor> =
            HashMap::with_capacity(self.handles.len() * 3);
        let alpha_t = Tensor::new(alpha, &Device::Cpu).map_err(|e| e.to_string())?;
        for h in &self.handles {
            export_map.insert(
                format!("{}.lora_down.weight", h.kohya_base),
                h.down
                    .as_tensor()
                    .to_dtype(DType::F32)
                    .and_then(|t| t.to_device(&Device::Cpu))
                    .map_err(|e| e.to_string())?,
            );
            export_map.insert(
                format!("{}.lora_up.weight", h.kohya_base),
                h.up.as_tensor()
                    .to_dtype(DType::F32)
                    .and_then(|t| t.to_device(&Device::Cpu))
                    .map_err(|e| e.to_string())?,
            );
            export_map.insert(format!("{}.alpha", h.kohya_base), alpha_t.clone());
        }
        Ok(export_map)
    }

    pub fn forward(
        &self,
        xs: &Tensor,
        timestep: f64,
        encoder_hidden_states: &Tensor,
        sdxl_cond: Option<(&Tensor, &Tensor)>,
    ) -> CandleResult<Tensor> {
        let (bsize, _channels, height, width) = xs.dims4()?;
        let device = xs.device();
        let n_blocks = self.config.blocks.len();
        let num_upsamplers = n_blocks.saturating_sub(1);
        let default_overall_up_factor = 2usize.pow(num_upsamplers as u32);
        let forward_upsample_size = !height.is_multiple_of(default_overall_up_factor)
            || !width.is_multiple_of(default_overall_up_factor);

        let xs = if self.config.center_input_sample {
            ((xs * 2.0)? - 1.0)?
        } else {
            xs.clone()
        };

        let t_in = (Tensor::ones(bsize, xs.dtype(), device)? * timestep)?;
        let emb = self.time_proj.forward(&t_in)?;
        let mut emb = self.time_embedding.forward(&emb)?;

        if let (Some(add_proj), Some(add_emb)) = (&self.add_time_proj, &self.add_embedding) {
            let (pooled_text_embeds, time_ids) = sdxl_cond.ok_or_else(|| {
                candle::Error::Msg(
                    "SDXL LoraUNet2DConditionModel requires (pooled_text_embeds, time_ids)".into(),
                )
            })?;
            let (tb, tcols) = time_ids.dims2()?;
            if tb != bsize || tcols != 6 {
                return Err(candle::Error::Msg(format!(
                    "Expected SDXL time_ids shape [{bsize}, 6], got [{tb}, {tcols}]"
                )));
            }
            let flat_ids = time_ids.contiguous()?.reshape((bsize * 6,))?;
            let time_feats = add_proj
                .forward(&flat_ids)?
                .contiguous()?
                .reshape((bsize, 6 * 256))?
                .to_dtype(pooled_text_embeds.dtype())?;
            let add_in = Tensor::cat(&[pooled_text_embeds, &time_feats], D::Minus1)?;
            let aug_emb = add_emb.forward(&add_in)?;
            emb = (emb + aug_emb)?;
        }

        let mut xs = self.conv_in.forward(&xs)?;
        let mut down_res_xs = vec![xs.clone()];
        for block in &self.down_blocks {
            let (next_xs, states) = match block {
                LoraUNetDownBlock::Basic(b) => b.forward(&xs, &emb)?,
                LoraUNetDownBlock::CrossAttn(b) => b.forward(&xs, &emb, encoder_hidden_states)?,
            };
            down_res_xs.extend(states);
            xs = next_xs;
        }

        let mut xs = self.mid_block.forward(&xs, &emb, encoder_hidden_states)?;

        let mut upsample_size = None;
        for (i, block) in self.up_blocks.iter().enumerate() {
            let n_resnets = match block {
                LoraUNetUpBlock::Basic(b) => b.resnets.len(),
                LoraUNetUpBlock::CrossAttn(b) => b.resnets.len(),
            };
            if down_res_xs.len() < n_resnets {
                return Err(candle::Error::Msg(
                    "UNet skip-connection stack underflow".into(),
                ));
            }
            let res_xs = down_res_xs.split_off(down_res_xs.len() - n_resnets);
            if i < n_blocks.saturating_sub(1) && forward_upsample_size {
                let last_res = down_res_xs.last().ok_or_else(|| {
                    candle::Error::Msg("Missing upsample reference residual".into())
                })?;
                let (_, _, h, w) = last_res.dims4()?;
                upsample_size = Some((h, w));
            }
            xs = match block {
                LoraUNetUpBlock::Basic(b) => b.forward(&xs, &res_xs, &emb, upsample_size)?,
                LoraUNetUpBlock::CrossAttn(b) => {
                    b.forward(&xs, &res_xs, &emb, upsample_size, encoder_hidden_states)?
                }
            };
        }

        let xs = self.conv_norm_out.forward(&xs)?;
        let xs = nn::ops::silu(&xs)?;
        self.conv_out.forward(&xs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::sd_pipeline::kohya_base_to_unet_weight_key;
    use crate::training::image_lora::unet_key_to_kohya_base;

    #[test]
    fn sliced_attention_preserves_remainder_rows() {
        assert_eq!(attention_slice_ranges(8, 3), vec![(0, 3), (3, 6), (6, 8)]);
        assert_eq!(attention_slice_ranges(8, 8), vec![(0, 8)]);
    }

    #[test]
    fn lora_linear_f32_and_f16_upcast_backward_keep_base_unchanged() {
        let dev = Device::Cpu;
        let orig_f32 = vec![
            0.25f32, -0.5, 0.75, 0.1, -0.2, 0.3, 0.4, -0.6, 0.8, 0.2, -0.1, 0.5,
        ];
        let base_f32 = Tensor::from_vec(orig_f32.clone(), (3, 4), &dev).unwrap();
        let base_f16 = base_f32.to_dtype(DType::F16).unwrap();

        let vm = VarMap::new();
        let lora_a = LoraLinear::new(
            base_f32.clone(),
            None,
            2,
            4.0,
            "lora_unet_test_f32".into(),
            &vm,
            11,
        )
        .unwrap();
        let lora_b =
            LoraLinear::new(base_f16, None, 2, 4.0, "lora_unet_test_f16".into(), &vm, 11).unwrap();

        // lora_down / lora_up must strictly remain F32 even when base storage is F16.
        assert_eq!(lora_b.lora_down().dtype(), DType::F32);
        assert_eq!(lora_b.lora_up().dtype(), DType::F32);

        let x = Tensor::from_vec(
            vec![1.0f32, -0.5, 0.25, 0.75, -1.0, 0.5, 0.5, -0.25],
            (2, 4),
            &dev,
        )
        .unwrap();
        let target = Tensor::zeros((2, 3), DType::F32, &dev).unwrap();

        // Since lora_up starts at zeros, initial forward must closely match base F32 vs upcast F16.
        let y_f32 = lora_a.forward(&x).unwrap();
        let y_f16 = lora_b.forward(&x).unwrap();
        let max_diff = (&y_f32 - &y_f16)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(max_diff < 1e-2, "F16 upcast diff too high: {max_diff}");

        // Backward + Var update mutates lora_up / lora_down while leaving base_weight bitwise identical.
        let before_base_bytes = lora_b
            .base_weight()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        let loss = (&y_f16 - &target)
            .unwrap()
            .sqr()
            .unwrap()
            .mean_all()
            .unwrap();
        let grads = loss.backward().unwrap();
        let g_up = grads.get(lora_b.lora_up()).expect("grad for lora_up");
        let g_up_norm = g_up
            .sqr()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(g_up_norm > 0.0, "expected non-zero gradient on lora_up");

        let next_up = (lora_b.lora_up().as_tensor() - (g_up * 0.1).unwrap()).unwrap();
        lora_b.lora_up().set(&next_up).unwrap();
        let updated_up_sum = lora_b
            .lora_up()
            .as_tensor()
            .abs()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(updated_up_sum > 0.0);

        let after_base_bytes = lora_b
            .base_weight()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert_eq!(before_base_bytes, after_base_bytes);
    }

    #[test]
    fn kohya_keys_roundtrip_for_sd15_and_sdxl_targets() {
        let keys = [
            "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight",
            "down_blocks.1.attentions.1.transformer_blocks.0.attn2.to_k.weight",
            "mid_block.attentions.0.transformer_blocks.0.attn2.to_v.weight",
            "up_blocks.2.attentions.1.transformer_blocks.9.attn2.to_out.0.weight",
            "down_blocks.2.attentions.0.transformer_blocks.9.attn1.to_out.0.weight",
        ];
        for key in keys {
            let kohya = unet_key_to_kohya_base(key);
            let mapped = kohya_base_to_unet_weight_key(&kohya)
                .expect("kohya_base_to_unet_weight_key should map back");
            assert_eq!(mapped, key);
        }
    }
}
