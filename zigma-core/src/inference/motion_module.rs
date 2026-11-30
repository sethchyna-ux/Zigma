//! Spatiotemporal 1D Motion Module (AnimateDiff v2/v3 & Zigma Native Temporal Adapter).
//!
//! Provides zero-scramble 5D<->3D tensor folding (`[B*F, C, H, W] <-> [B*H*W, F, C]`),
//! sinusoidal frame positional encodings, spatial-sliced 1D Temporal Self-Attention,
//! AnimateDiff `.safetensors` key normalization, and Motion LoRA (`lora_unet_*_motion_modules_*`)
//! patching so both pretrained AnimateDiff modules and from-scratch Zigma temporal adapters
//! execute cleanly on Apple M4 Metal, NVIDIA Pascal (`sm_61`), and CPU.

use candle::{DType, Device, Module, Result as CandleResult, Tensor, D};
use candle_nn as nn;
use rand::{rngs::StdRng, RngExt, SeedableRng};
use std::collections::HashMap;
use std::path::Path;

/// Default spatial batch slice size along `B * H * W` when evaluating 1D temporal attention.
/// Keeps intermediate `[slice * heads, F, F]` score tensors under a few MiB on 8 GiB GPUs.
pub const DEFAULT_TEMPORAL_SLICE_SIZE: usize = 512;

/// Folds a 4D frame-batched spatial tensor `[B * F, C, H, W]` into a 3D temporal sequence
/// tensor `[B * H * W, F, C]` without scrambling spatial or frame coordinates.
pub fn fold_spatial_to_temporal(
    xs: &Tensor,
    num_frames: usize,
) -> CandleResult<(Tensor, usize, usize, usize)> {
    if num_frames == 0 {
        return Err(candle::Error::Msg("num_frames must be >= 1".into()));
    }
    let (bf, channels, height, width) = xs.dims4()?;
    if !bf.is_multiple_of(num_frames) {
        return Err(candle::Error::Msg(format!(
            "Batch*Frames dimension ({bf}) is not divisible by num_frames ({num_frames})"
        )));
    }
    let batch = bf / num_frames;
    let spatial = height * width;
    let folded = xs
        .reshape((batch, num_frames, channels, spatial))?
        .permute((0, 3, 1, 2))?
        .contiguous()?
        .reshape((batch * spatial, num_frames, channels))?;
    Ok((folded, batch, height, width))
}

/// Unfolds a 3D temporal sequence tensor `[B * H * W, F, C]` back into `[B * F, C, H, W]`.
pub fn unfold_temporal_to_spatial(
    xs: &Tensor,
    batch: usize,
    num_frames: usize,
    height: usize,
    width: usize,
) -> CandleResult<Tensor> {
    let (_bs, f, channels) = xs.dims3()?;
    if f != num_frames {
        return Err(candle::Error::Msg(format!(
            "Temporal sequence length mismatch: expected {num_frames}, got {f}"
        )));
    }
    let spatial = height * width;
    xs.reshape((batch, spatial, num_frames, channels))?
        .permute((0, 2, 3, 1))?
        .contiguous()?
        .reshape((batch * num_frames, channels, height, width))
}

/// Builds deterministic sinusoidal frame positional encodings `[1, max_frames, channels]` in `dtype`.
pub fn build_sinusoidal_frame_pe(
    max_frames: usize,
    channels: usize,
    dtype: DType,
    device: &Device,
) -> CandleResult<Tensor> {
    let half = channels / 2;
    let mut data = vec![0.0f32; max_frames * channels];
    let ln_10000 = 10_000.0f64.ln();
    for pos in 0..max_frames {
        let row_off = pos * channels;
        for i in 0..half {
            let div_term = (-(2.0 * i as f64 / channels.max(1) as f64) * ln_10000).exp();
            let angle = (pos as f64) * div_term;
            data[row_off + 2 * i] = angle.sin() as f32;
            if 2 * i + 1 < channels {
                data[row_off + 2 * i + 1] = angle.cos() as f32;
            }
        }
    }
    Tensor::from_vec(data, (1, max_frames, channels), device)?.to_dtype(dtype)
}

/// Generates PYoCo correlated video Gaussian noise `[num_frames, channels, height, width]` in `F32`.
///
/// `alpha = 0.0` yields independent per-frame white noise; `alpha = 1.0` mixes equal parts
/// shared anchor noise and per-frame independent innovation so temporal attention learns smooth motion.
pub fn sample_correlated_video_noise(
    num_frames: usize,
    channels: usize,
    height: usize,
    width: usize,
    alpha: f64,
    rng: &mut StdRng,
    device: &Device,
) -> CandleResult<Tensor> {
    let frame_elems = channels * height * width;
    let next_gauss = |count: usize, rng: &mut StdRng| -> Vec<f32> {
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let u1 = rng.random::<f32>().clamp(1e-7, 1.0);
            let u2 = rng.random::<f32>();
            let mag = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f32::consts::PI * u2;
            out.push(mag * theta.cos());
            if out.len() < count {
                out.push(mag * theta.sin());
            }
        }
        out
    };

    let clean_alpha = if alpha.is_finite() && alpha > 0.0 {
        alpha
    } else {
        0.0
    };
    let shared_w = (clean_alpha * clean_alpha / (1.0 + clean_alpha * clean_alpha)).sqrt() as f32;
    let indep_w = (1.0 / (1.0 + clean_alpha * clean_alpha)).sqrt() as f32;

    let shared = if shared_w > 0.0 {
        next_gauss(frame_elems, rng)
    } else {
        vec![0.0f32; frame_elems]
    };

    let mut all = Vec::with_capacity(num_frames * frame_elems);
    for _ in 0..num_frames {
        let indep = next_gauss(frame_elems, rng);
        for idx in 0..frame_elems {
            all.push(shared_w * shared[idx] + indep_w * indep[idx]);
        }
    }
    Tensor::from_vec(all, (num_frames, channels, height, width), device)
}

/// Normalizes raw AnimateDiff v1/v2/v3 or Diffusers motion module tensor names to canonical
/// Zigma UNet motion keys (`{down_blocks.B|mid_block|up_blocks.B}.motion_modules.M.temporal_transformer.*`).
pub fn remap_motion_module_key(raw: &str) -> String {
    let stripped = raw
        .strip_prefix("model.diffusion_model.")
        .or_else(|| raw.strip_prefix("unet."))
        .unwrap_or(raw);
    stripped.to_string()
}

/// Converts a canonical motion module linear weight key into a Kohya-compatible Motion LoRA base name.
pub fn motion_key_to_kohya_base(unet_weight_key: &str) -> String {
    let stem = unet_weight_key
        .strip_suffix(".weight")
        .unwrap_or(unet_weight_key);
    format!("lora_unet_{}", stem.replace('.', "_"))
}

/// Maps a Kohya `lora_unet_*_motion_modules_*` base prefix back to the canonical motion module weight key.
pub fn kohya_base_to_motion_weight_key(base: &str) -> Option<String> {
    if !base.contains("_motion_modules_") {
        return None;
    }
    let rest = base.strip_prefix("lora_unet_")?;
    let mapped = rest
        .replace("mid_block_motion_modules_", "mid_block.motion_modules.")
        .replace("down_blocks_", "down_blocks.")
        .replace("mid_block_", "mid_block.")
        .replace("up_blocks_", "up_blocks.")
        .replace("_motion_modules_", ".motion_modules.")
        .replace("_temporal_transformer_", ".temporal_transformer.")
        .replace("transformer_blocks_", "transformer_blocks.")
        .replace("_attention_blocks_", ".attention_blocks.")
        .replace("_norms_", ".norms.")
        .replace("_ff_norm", ".ff_norm")
        .replace("_ff_net_", ".ff.net.")
        .replace("_proj_in", ".proj_in")
        .replace("_proj_out", ".proj_out")
        .replace("_to_q", ".to_q")
        .replace("_to_k", ".to_k")
        .replace("_to_v", ".to_v")
        .replace("_to_out_0", ".to_out.0")
        .replace(".0_proj", ".0.proj");
    Some(format!("{mapped}.weight"))
}

#[derive(Debug)]
struct TemporalGeGlu {
    proj: nn::Linear,
}

impl TemporalGeGlu {
    fn new(vs: nn::VarBuilder, dim_in: usize, dim_out: usize) -> CandleResult<Self> {
        let proj = nn::linear(dim_in, dim_out * 2, vs.pp("proj"))?;
        Ok(Self { proj })
    }

    fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let chunks = self.proj.forward(xs)?.chunk(2, D::Minus1)?;
        let (a, b) = match chunks.as_slice() {
            [first, second] => (first, second),
            _ => return Err(candle::Error::Msg("TemporalGeGlu chunk(2) failed".into())),
        };
        a * b.gelu()?
    }
}

#[derive(Debug)]
struct TemporalFeedForward {
    project_in: TemporalGeGlu,
    linear: nn::Linear,
}

impl TemporalFeedForward {
    fn new(vs: nn::VarBuilder, dim: usize, mult: usize) -> CandleResult<Self> {
        let inner = dim * mult;
        let net = vs.pp("net");
        let project_in = TemporalGeGlu::new(net.pp("0"), dim, inner)?;
        let linear = nn::linear(inner, dim, net.pp("2"))?;
        Ok(Self { project_in, linear })
    }

    fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let xs = self.project_in.forward(xs)?;
        self.linear.forward(&xs)
    }
}

/// 1D Temporal Self-Attention block operating on `[spatial_batch, num_frames, channels]`.
#[derive(Debug)]
pub struct TemporalSelfAttention {
    to_q: nn::Linear,
    to_k: nn::Linear,
    to_v: nn::Linear,
    to_out: nn::Linear,
    pos_pe: Option<Tensor>,
    heads: usize,
    scale: f64,
    temporal_slice_size: usize,
}

impl TemporalSelfAttention {
    pub fn new(
        vs: nn::VarBuilder,
        channels: usize,
        heads: usize,
        pos_pe: Option<Tensor>,
        temporal_slice_size: usize,
    ) -> CandleResult<Self> {
        let d_head = (channels / heads.max(1)).max(1);
        let to_q = linear_optional_bias(channels, channels, vs.pp("to_q"))?;
        let to_k = linear_optional_bias(channels, channels, vs.pp("to_k"))?;
        let to_v = linear_optional_bias(channels, channels, vs.pp("to_v"))?;
        let to_out = linear_optional_bias(channels, channels, vs.pp("to_out").pp("0"))?;
        Ok(Self {
            to_q,
            to_k,
            to_v,
            to_out,
            pos_pe,
            heads: heads.max(1),
            scale: 1.0 / (d_head as f64).sqrt(),
            temporal_slice_size: temporal_slice_size.max(32),
        })
    }

    fn run_chunk(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let (b_spatial, frames, dim) = xs.dims3()?;
        let in_dtype = xs.dtype();
        let pe = match &self.pos_pe {
            Some(buf) if buf.dim(1)? >= frames => buf.narrow(1, 0, frames)?.to_dtype(in_dtype)?,
            _ => build_sinusoidal_frame_pe(frames, dim, in_dtype, xs.device())?,
        };
        let xs_pe = xs.broadcast_add(&pe)?;

        let q = self.to_q.forward(&xs_pe)?;
        let k = self.to_k.forward(&xs_pe)?;
        let v = self.to_v.forward(&xs_pe)?;

        let d_head = dim / self.heads;
        let q = q
            .reshape((b_spatial, frames, self.heads, d_head))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b_spatial * self.heads, frames, d_head))?
            .to_dtype(DType::F32)?;
        let k = k
            .reshape((b_spatial, frames, self.heads, d_head))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b_spatial * self.heads, frames, d_head))?
            .to_dtype(DType::F32)?;
        let v = v
            .reshape((b_spatial, frames, self.heads, d_head))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b_spatial * self.heads, frames, d_head))?
            .to_dtype(DType::F32)?;

        let scores = q.matmul(&(k.t()? * self.scale)?)?;
        let probs = nn::ops::softmax_last_dim(&scores)?;
        let attended = probs
            .matmul(&v)?
            .to_dtype(in_dtype)?
            .reshape((b_spatial, self.heads, frames, d_head))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b_spatial, frames, dim))?;

        self.to_out.forward(&attended)
    }

    pub fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let total = xs.dim(0)?;
        if total <= self.temporal_slice_size {
            return self.run_chunk(xs);
        }
        let mut chunks = Vec::with_capacity(total.div_ceil(self.temporal_slice_size));
        let mut start = 0;
        while start < total {
            let len = (total - start).min(self.temporal_slice_size);
            let sub = xs.narrow(0, start, len)?;
            chunks.push(self.run_chunk(&sub)?);
            start += len;
        }
        Tensor::cat(&chunks, 0)
    }
}

fn linear_optional_bias(
    in_dim: usize,
    out_dim: usize,
    vs: nn::VarBuilder,
) -> CandleResult<nn::Linear> {
    let w = vs.get((out_dim, in_dim), "weight")?;
    let b = vs.get(out_dim, "bias").ok();
    Ok(nn::Linear::new(w, b))
}

#[derive(Debug)]
pub struct TemporalTransformerBlock {
    attention_blocks: Vec<TemporalSelfAttention>,
    norms: Vec<nn::LayerNorm>,
    ff: TemporalFeedForward,
    ff_norm: nn::LayerNorm,
}

impl TemporalTransformerBlock {
    pub fn new(
        vs: nn::VarBuilder,
        raw_map: &HashMap<String, Tensor>,
        block_prefix: &str,
        channels: usize,
        heads: usize,
        num_attn_blocks: usize,
        temporal_slice_size: usize,
    ) -> CandleResult<Self> {
        let mut attention_blocks = Vec::with_capacity(num_attn_blocks);
        let mut norms = Vec::with_capacity(num_attn_blocks);
        let vs_ab = vs.pp("attention_blocks");
        let vs_norms = vs.pp("norms");
        for idx in 0..num_attn_blocks {
            let pe_key1 = format!("{block_prefix}.attention_blocks.{idx}.pos_encoder.pe");
            let pe_key2 = format!("{block_prefix}.attention_blocks.{idx}.processor.pos_encoder.pe");
            let pos_pe = raw_map
                .get(&pe_key1)
                .or_else(|| raw_map.get(&pe_key2))
                .cloned();
            attention_blocks.push(TemporalSelfAttention::new(
                vs_ab.pp(idx.to_string()),
                channels,
                heads,
                pos_pe,
                temporal_slice_size,
            )?);
            norms.push(nn::layer_norm(
                channels,
                1e-5,
                vs_norms.pp(idx.to_string()),
            )?);
        }
        let ff_norm = nn::layer_norm(channels, 1e-5, vs.pp("ff_norm"))?;
        let ff = TemporalFeedForward::new(vs.pp("ff"), channels, 4)?;
        Ok(Self {
            attention_blocks,
            norms,
            ff,
            ff_norm,
        })
    }

    pub fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let mut hidden = xs.clone();
        for (attn, norm) in self.attention_blocks.iter().zip(self.norms.iter()) {
            let normed = norm.forward(&hidden)?;
            hidden = (attn.forward(&normed)? + hidden)?;
        }
        let ff_out = self.ff.forward(&self.ff_norm.forward(&hidden)?)?;
        ff_out + hidden
    }
}

/// Complete AnimateDiff-compatible `VanillaTemporalModule` (`temporal_transformer`) wrapping
/// `[B * F, C, H, W]` spatial features with residual 1D Temporal Self-Attention across `F` frames.
#[derive(Debug)]
pub struct VanillaTemporalModule {
    norm: nn::GroupNorm,
    proj_in: nn::Linear,
    transformer_blocks: Vec<TemporalTransformerBlock>,
    proj_out: nn::Linear,
    motion_scale: f64,
}

impl VanillaTemporalModule {
    #[allow(clippy::too_many_arguments)]
    pub fn from_tensor_map(
        raw_map: &HashMap<String, Tensor>,
        prefix: &str,
        channels: usize,
        heads: usize,
        temporal_slice_size: usize,
        motion_scale: f64,
        dtype: DType,
        device: &Device,
    ) -> Result<Option<Self>, String> {
        let tt_prefix = format!("{prefix}.temporal_transformer");
        let norm_w_key = format!("{tt_prefix}.norm.weight");
        if !raw_map.contains_key(&norm_w_key) {
            return Ok(None);
        }

        let vs_root = nn::VarBuilder::from_tensors(raw_map.clone(), dtype, device);
        let vs = vs_root.pp(&tt_prefix);

        let norm = nn::group_norm(32, channels, 1e-6, vs.pp("norm"))
            .map_err(|e| format!("Failed building {tt_prefix}.norm: {e}"))?;
        let proj_in =
            linear_or_1x1_conv(raw_map, &format!("{tt_prefix}.proj_in"), channels, channels)
                .map_err(|e| format!("Failed building {tt_prefix}.proj_in: {e}"))?;
        let proj_out = linear_or_1x1_conv(
            raw_map,
            &format!("{tt_prefix}.proj_out"),
            channels,
            channels,
        )
        .map_err(|e| format!("Failed building {tt_prefix}.proj_out: {e}"))?;

        // Detect depth of transformer_blocks (1 in AnimateDiff v1/v2/v3) and attention_blocks (2 in AnimateDiff)
        let mut depth = 0usize;
        while raw_map.contains_key(&format!(
            "{tt_prefix}.transformer_blocks.{depth}.norms.0.weight"
        )) {
            depth += 1;
        }
        let depth = depth.max(1);

        let mut num_ab = 0usize;
        while raw_map.contains_key(&format!(
            "{tt_prefix}.transformer_blocks.0.attention_blocks.{num_ab}.to_q.weight"
        )) {
            num_ab += 1;
        }
        let num_ab = num_ab.max(1);

        let vs_tb = vs.pp("transformer_blocks");
        let mut transformer_blocks = Vec::with_capacity(depth);
        for d in 0..depth {
            let bp = format!("{tt_prefix}.transformer_blocks.{d}");
            let block = TemporalTransformerBlock::new(
                vs_tb.pp(d.to_string()),
                raw_map,
                &bp,
                channels,
                heads,
                num_ab,
                temporal_slice_size,
            )
            .map_err(|e| format!("Failed building {bp}: {e}"))?;
            transformer_blocks.push(block);
        }

        Ok(Some(Self {
            norm,
            proj_in,
            transformer_blocks,
            proj_out,
            motion_scale,
        }))
    }

    /// Initializes a deterministic cold-start `VanillaTemporalModule` with **zero-initialized `proj_out`**
    /// so that at step 0 (before training updates), `forward` acts as an exact identity residual.
    pub fn new_zero_initialized(
        channels: usize,
        heads: usize,
        num_attn_blocks: usize,
        temporal_slice_size: usize,
        motion_scale: f64,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> Result<Self, String> {
        let tensors = build_zero_init_temporal_tensors(
            "init",
            channels,
            num_attn_blocks,
            seed,
            dtype,
            device,
        )?;
        Self::from_tensor_map(
            &tensors,
            "init",
            channels,
            heads,
            temporal_slice_size,
            motion_scale,
            dtype,
            device,
        )?
        .ok_or_else(|| "Failed constructing zero-initialized VanillaTemporalModule".into())
    }

    pub fn forward(&self, xs: &Tensor, num_frames: usize) -> CandleResult<Tensor> {
        if num_frames <= 1 {
            return Ok(xs.clone());
        }
        let residual = xs;
        let normed = self.norm.forward(xs)?;
        let (folded, batch, height, width) = fold_spatial_to_temporal(&normed, num_frames)?;
        let mut hidden = self.proj_in.forward(&folded)?;
        for block in &self.transformer_blocks {
            hidden = block.forward(&hidden)?;
        }
        let projected = self.proj_out.forward(&hidden)?;
        let unfolded = unfold_temporal_to_spatial(&projected, batch, num_frames, height, width)?;
        let scaled = if (self.motion_scale - 1.0).abs() > 1e-6 {
            (unfolded * self.motion_scale)?
        } else {
            unfolded
        };
        residual + scaled
    }
}

fn linear_or_1x1_conv(
    raw_map: &HashMap<String, Tensor>,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
) -> CandleResult<nn::Linear> {
    let w_raw = raw_map
        .get(&format!("{prefix}.weight"))
        .ok_or_else(|| candle::Error::Msg(format!("Missing {prefix}.weight")))?;
    let w = if w_raw.rank() == 4 {
        let (oc, ic, k1, k2) = w_raw.dims4()?;
        if k1 != 1 || k2 != 1 || oc != out_dim || ic != in_dim {
            return Err(candle::Error::Msg(format!(
                "Unexpected 4D weight shape [{oc},{ic},{k1},{k2}] for {prefix}"
            )));
        }
        w_raw.reshape((out_dim, in_dim))?
    } else {
        w_raw.clone()
    };
    let b = raw_map.get(&format!("{prefix}.bias")).cloned();
    Ok(nn::Linear::new(w, b))
}

/// Generates deterministic Kaiming-initialized temporal module tensors under `{prefix}.temporal_transformer.*`
/// with `proj_out.weight` and `proj_out.bias` strictly zeroed.
pub fn build_zero_init_temporal_tensors(
    prefix: &str,
    channels: usize,
    num_attn_blocks: usize,
    seed: u64,
    dtype: DType,
    device: &Device,
) -> Result<HashMap<String, Tensor>, String> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut map = HashMap::new();
    let tt = format!("{prefix}.temporal_transformer");

    let rand_w = |rows: usize, cols: usize, rng: &mut StdRng| -> Result<Tensor, String> {
        let std_dev = (1.0 / cols.max(1) as f64).sqrt();
        let total = rows * cols;
        let mut vals = Vec::with_capacity(total);
        while vals.len() < total {
            let u1 = rng.random::<f64>().clamp(1e-7, 1.0);
            let u2 = rng.random::<f64>();
            let mag = (-2.0 * u1.ln()).sqrt() * std_dev;
            let theta = 2.0 * std::f64::consts::PI * u2;
            vals.push((mag * theta.cos()) as f32);
            if vals.len() < total {
                vals.push((mag * theta.sin()) as f32);
            }
        }
        Tensor::from_vec(vals, (rows, cols), device)
            .and_then(|t| t.to_dtype(dtype))
            .map_err(|e| e.to_string())
    };
    let ones_1d = |n: usize| -> Result<Tensor, String> {
        Tensor::ones(n, dtype, device).map_err(|e| e.to_string())
    };
    let zeros_1d = |n: usize| -> Result<Tensor, String> {
        Tensor::zeros(n, dtype, device).map_err(|e| e.to_string())
    };

    map.insert(format!("{tt}.norm.weight"), ones_1d(channels)?);
    map.insert(format!("{tt}.norm.bias"), zeros_1d(channels)?);
    map.insert(
        format!("{tt}.proj_in.weight"),
        rand_w(channels, channels, &mut rng)?,
    );
    map.insert(format!("{tt}.proj_in.bias"), zeros_1d(channels)?);

    let tb = format!("{tt}.transformer_blocks.0");
    for ab in 0..num_attn_blocks.max(1) {
        map.insert(format!("{tb}.norms.{ab}.weight"), ones_1d(channels)?);
        map.insert(format!("{tb}.norms.{ab}.bias"), zeros_1d(channels)?);
        for proj in ["to_q", "to_k", "to_v"] {
            map.insert(
                format!("{tb}.attention_blocks.{ab}.{proj}.weight"),
                rand_w(channels, channels, &mut rng)?,
            );
        }
        map.insert(
            format!("{tb}.attention_blocks.{ab}.to_out.0.weight"),
            rand_w(channels, channels, &mut rng)?,
        );
        map.insert(
            format!("{tb}.attention_blocks.{ab}.to_out.0.bias"),
            zeros_1d(channels)?,
        );
    }

    let ff_inner = channels * 4;
    map.insert(format!("{tb}.ff_norm.weight"), ones_1d(channels)?);
    map.insert(format!("{tb}.ff_norm.bias"), zeros_1d(channels)?);
    map.insert(
        format!("{tb}.ff.net.0.proj.weight"),
        rand_w(ff_inner * 2, channels, &mut rng)?,
    );
    map.insert(format!("{tb}.ff.net.0.proj.bias"), zeros_1d(ff_inner * 2)?);
    map.insert(
        format!("{tb}.ff.net.2.weight"),
        rand_w(channels, ff_inner, &mut rng)?,
    );
    map.insert(format!("{tb}.ff.net.2.bias"), zeros_1d(channels)?);

    // Zero-initialized output gate guarantees exact identity residual at step 0.
    map.insert(
        format!("{tt}.proj_out.weight"),
        Tensor::zeros((channels, channels), dtype, device).map_err(|e| e.to_string())?,
    );
    map.insert(format!("{tt}.proj_out.bias"), zeros_1d(channels)?);

    Ok(map)
}

/// Loads a Motion Module `.safetensors` file (AnimateDiff v2/v3 or Zigma Temporal Adapter)
/// and applies any optional Motion LoRA deltas onto its weights.
pub fn load_motion_module_tensors(
    motion_path: &Path,
    lora_path: Option<&Path>,
    lora_scale: f32,
    device: &Device,
    dtype: DType,
) -> Result<HashMap<String, Tensor>, String> {
    let mmap =
        unsafe { candle::safetensors::MmapedSafetensors::new(motion_path) }.map_err(|e| {
            format!(
                "Failed to mmap motion module {}: {e}",
                motion_path.display()
            )
        })?;
    let mut map = HashMap::new();
    for (raw_name, _) in mmap.tensors() {
        let tensor = mmap.load(&raw_name, device).map_err(|e| e.to_string())?;
        let casted = if tensor.dtype() != dtype {
            tensor.to_dtype(dtype).map_err(|e| e.to_string())?
        } else {
            tensor
        };
        map.insert(remap_motion_module_key(&raw_name), casted);
    }
    if let Some(lp) = lora_path {
        if lp.is_file() {
            let _ = apply_motion_lora_to_map(lp, lora_scale, &mut map, device, dtype)?;
        }
    }
    Ok(map)
}

/// Applies Kohya Motion LoRA (`lora_unet_*_motion_modules_*`) tensors in-place onto a motion tensor map.
pub fn apply_motion_lora_to_map(
    lora_path: &Path,
    scale: f32,
    motion_map: &mut HashMap<String, Tensor>,
    device: &Device,
    dtype: DType,
) -> Result<usize, String> {
    if scale.abs() < 1e-6 {
        return Ok(0);
    }
    let lora_tensors = candle::safetensors::load(lora_path, device)
        .map_err(|e| format!("Failed to load Motion LoRA {}: {e}", lora_path.display()))?;
    let mut applied = 0usize;
    for key in lora_tensors.keys() {
        let Some(base) = key.strip_suffix(".lora_down.weight") else {
            continue;
        };
        let Some(target_w_key) = kohya_base_to_motion_weight_key(base) else {
            continue;
        };
        let (Some(down), Some(up)) = (
            lora_tensors.get(&format!("{base}.lora_down.weight")),
            lora_tensors.get(&format!("{base}.lora_up.weight")),
        ) else {
            continue;
        };
        if down.rank() != 2 || up.rank() != 2 {
            continue;
        }
        let rank = down.dims()[0].max(1) as f64;
        let alpha = lora_tensors
            .get(&format!("{base}.alpha"))
            .and_then(|t| t.to_dtype(DType::F32).ok())
            .and_then(|t| t.to_scalar::<f32>().ok())
            .map(f64::from)
            .unwrap_or(rank);
        let factor = (alpha / rank) * f64::from(scale);
        let Ok(delta) = up
            .to_dtype(DType::F32)
            .and_then(|u| u.matmul(&down.to_dtype(DType::F32)?))
            .and_then(|d| d * factor)
            .and_then(|d| d.to_dtype(dtype))
        else {
            continue;
        };
        if let Some(orig) = motion_map.get_mut(&target_w_key) {
            if orig.dims() == delta.dims() {
                if let Ok(updated) = orig.broadcast_add(&delta) {
                    *orig = updated;
                    applied += 1;
                }
            }
        }
    }
    Ok(applied)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::IndexOp;

    #[test]
    fn fold_and_unfold_preserve_exact_5d_coordinates() {
        let dev = Device::Cpu;
        let (b, f, c, h, w) = (2usize, 3usize, 4usize, 2usize, 3usize);
        let total = b * f * c * h * w;
        let vals: Vec<f32> = (0..total).map(|i| i as f32).collect();
        let orig = Tensor::from_vec(vals.clone(), (b * f, c, h, w), &dev).unwrap();

        let (folded, out_b, out_h, out_w) = fold_spatial_to_temporal(&orig, f).unwrap();
        assert_eq!((out_b, out_h, out_w), (b, h, w));
        assert_eq!(folded.dims(), &[b * h * w, f, c]);

        // Verify a specific spatial coordinate (b=1, s=(1*3+2)=5, f=2, c=3) matches (bf=1*3+2=5, c=3, h=1, w=2)
        let s_idx = h * w + w + 2;
        let folded_val = folded.i((s_idx, 2, 3)).unwrap().to_scalar::<f32>().unwrap();
        let orig_val = orig
            .i((f + 2, 3, 1, 2))
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(folded_val, orig_val);

        let restored = unfold_temporal_to_spatial(&folded, b, f, h, w).unwrap();
        let restored_vals = restored.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(vals, restored_vals);
    }

    #[test]
    fn zero_initialized_temporal_module_is_exact_identity() {
        let dev = Device::Cpu;
        let tm =
            VanillaTemporalModule::new_zero_initialized(32, 4, 2, 16, 1.0, 42, DType::F32, &dev)
                .unwrap();
        let xs = Tensor::randn(0.0f32, 1.0f32, (4, 32, 6, 6), &dev).unwrap();
        let out = tm.forward(&xs, 4).unwrap();
        let max_diff = (&out - &xs)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            max_diff < 1e-6,
            "Zero-init temporal module must be identity at step 0, got max_diff={max_diff}"
        );
    }

    #[test]
    fn motion_kohya_keys_roundtrip_cleanly() {
        let keys = [
            "down_blocks.0.motion_modules.0.temporal_transformer.transformer_blocks.0.attention_blocks.0.to_q.weight",
            "mid_block.motion_modules.0.temporal_transformer.transformer_blocks.0.attention_blocks.1.to_out.0.weight",
            "up_blocks.2.motion_modules.2.temporal_transformer.proj_out.weight",
        ];
        for key in keys {
            let kohya = motion_key_to_kohya_base(key);
            let mapped = kohya_base_to_motion_weight_key(&kohya).expect("valid motion kohya key");
            assert_eq!(mapped, key);
        }
    }
}
