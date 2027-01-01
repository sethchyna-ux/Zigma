//! Neural Spatiotemporal Video Diffusion Pipeline (T2V & Latent-Anchored I2V).
//!
//! Executes true 5D `[B, 4, F, H/8, W/8]` video latent denoising by interleaving
//! frozen/LoRA-patched 2D Spatial UNet blocks (`[B*F, C, H, W]`) with 1D Temporal
//! Self-Attention `VanillaTemporalModule` blocks (`[B*H*W, F, C]`), followed by
//! VRAM-bounded mini-batch `AutoEncoderKL` frame decoding and GIF/MP4 encoding.

use crate::inference::motion_module::{
    apply_motion_lora_to_map, build_zero_init_temporal_tensors, load_motion_module_tensors,
    sample_correlated_video_noise, VanillaTemporalModule, DEFAULT_TEMPORAL_SLICE_SIZE,
};
use crate::inference::sd_pipeline::{
    apply_lora_to_maps, encode_clip_prompt_chunked, encode_sdxl_clip_prompt_chunked,
    insert_sdxl_clip2_tensor, latent_to_quick_preview, load_clip_tokenizer, prompt_chunk_count,
    remap_sdxl_unet_key, remap_unet_key, remap_vae_key, scale_tensor_f32, sd15_unet_config,
    sdxl_unet_config, select_candle_device, tensor_to_rgba, vae_decode_fp32_auto, SdImageBuffer,
    SdPipelineEvent, SdPipelineStage, SdStageTimings,
};
use candle::{DType, Device, Module, Result as CandleResult, Tensor, D};
use candle_nn as nn;
use candle_nn::VarBuilder;
use candle_transformers::models::stable_diffusion::{
    clip::ClipTextTransformer,
    embeddings::{TimestepEmbedding, Timesteps},
    resnet::{ResnetBlock2D, ResnetBlock2DConfig},
    unet_2d::UNet2DConditionModelConfig,
    vae::{AutoEncoderKL, AutoEncoderKLConfig},
    StableDiffusionConfig,
};
use image::codecs::gif::{GifEncoder, Repeat};
use image::codecs::png::PngEncoder;
use image::{Delay, Frame, ImageEncoder, RgbaImage};
use rand::{rngs::StdRng, SeedableRng};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{atomic::AtomicBool, Arc};

pub struct VideoGenerationParams {
    pub model_path: PathBuf,
    pub motion_module_path: Option<PathBuf>,
    pub lora_path: Option<PathBuf>,
    pub lora_scale: f32,
    pub i2v_source_image: Option<PathBuf>,
    pub i2v_noise_aug: f32,
    pub prompt: String,
    pub negative_prompt: String,
    pub width: usize,
    pub height: usize,
    pub num_frames: usize,
    pub fps: u32,
    pub motion_scale: f32,
    pub temporal_noise_alpha: f64,
    pub steps: usize,
    pub cfg_scale: f64,
    pub sampler: String,
    pub scheduler: String,
    pub seed: u64,
    pub cancel_flag: Option<Arc<AtomicBool>>,
}

pub struct VideoGenerationOutput {
    pub frames: Vec<SdImageBuffer>,
    pub frames_png: Vec<Vec<u8>>,
    pub device_label: String,
    pub architecture: String,
    pub stage_timings: SdStageTimings,
}

#[derive(Debug)]
struct SpatialGeGlu {
    proj: nn::Linear,
}

impl SpatialGeGlu {
    fn new(vs: VarBuilder, dim_in: usize, dim_out: usize) -> CandleResult<Self> {
        Ok(Self {
            proj: nn::linear(dim_in, dim_out * 2, vs.pp("proj"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let chunks = self.proj.forward(xs)?.chunk(2, D::Minus1)?;
        match chunks.as_slice() {
            [a, b] => a * b.gelu()?,
            _ => Err(candle::Error::Msg("SpatialGeGlu chunk(2) failed".into())),
        }
    }
}

#[derive(Debug)]
struct SpatialFeedForward {
    project_in: SpatialGeGlu,
    linear: nn::Linear,
}

impl SpatialFeedForward {
    fn new(vs: VarBuilder, dim: usize, mult: usize) -> CandleResult<Self> {
        let inner = dim * mult;
        let vs = vs.pp("net");
        Ok(Self {
            project_in: SpatialGeGlu::new(vs.pp("0"), dim, inner)?,
            linear: nn::linear(inner, dim, vs.pp("2"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        self.linear.forward(&self.project_in.forward(xs)?)
    }
}

#[derive(Debug)]
struct SpatialCrossAttention {
    to_q: nn::Linear,
    to_k: nn::Linear,
    to_v: nn::Linear,
    to_out: nn::Linear,
    heads: usize,
    scale: f64,
}

impl SpatialCrossAttention {
    fn new(
        vs: VarBuilder,
        query_dim: usize,
        context_dim: usize,
        heads: usize,
        d_head: usize,
    ) -> CandleResult<Self> {
        let inner = heads * d_head;
        let to_q = nn::linear_no_bias(query_dim, inner, vs.pp("to_q"))?;
        let to_k = nn::linear_no_bias(context_dim, inner, vs.pp("to_k"))?;
        let to_v = nn::linear_no_bias(context_dim, inner, vs.pp("to_v"))?;
        let to_out = nn::linear(inner, query_dim, vs.pp("to_out").pp("0"))?;
        Ok(Self {
            to_q,
            to_k,
            to_v,
            to_out,
            heads,
            scale: 1.0 / (d_head as f64).sqrt(),
        })
    }

    fn forward(&self, xs: &Tensor, context: Option<&Tensor>) -> CandleResult<Tensor> {
        let (b, seq_q, _) = xs.dims3()?;
        let ctx = context.unwrap_or(xs);
        let (_, seq_k, _) = ctx.dims3()?;
        let in_dtype = xs.dtype();

        let q = self.to_q.forward(xs)?;
        let k = self.to_k.forward(ctx)?;
        let v = self.to_v.forward(ctx)?;
        let inner = q.dim(2)?;
        let d_head = inner / self.heads;

        let q = q
            .reshape((b, seq_q, self.heads, d_head))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b * self.heads, seq_q, d_head))?
            .to_dtype(DType::F32)?;
        let k = k
            .reshape((b, seq_k, self.heads, d_head))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b * self.heads, seq_k, d_head))?
            .to_dtype(DType::F32)?;
        let v = v
            .reshape((b, seq_k, self.heads, d_head))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b * self.heads, seq_k, d_head))?
            .to_dtype(DType::F32)?;

        // Dynamically bound attention slice width by `seq_q * seq_k` so each F32 attention
        // matrix stays <= ~64 MiB (16M f32 elements). At `seq=4096` this drops peak transient
        // allocation from 4.0 GiB (slice_bh=32) down to 128 MiB (slice_bh=1).
        let total_bh = b * self.heads;
        let matrix_elems = seq_q.saturating_mul(seq_k).max(1);
        let slice_bh = (16_777_216usize / matrix_elems).clamp(1, 32);
        let attended = if total_bh <= slice_bh {
            let scores = q.matmul(&(k.t()? * self.scale)?)?;
            nn::ops::softmax_last_dim(&scores)?.matmul(&v)?
        } else {
            let mut parts = Vec::with_capacity(total_bh.div_ceil(slice_bh));
            let mut start = 0;
            while start < total_bh {
                let len = (total_bh - start).min(slice_bh);
                let qs = q.narrow(0, start, len)?;
                let ks = k.narrow(0, start, len)?;
                let vs = v.narrow(0, start, len)?;
                let sc = qs.matmul(&(ks.t()? * self.scale)?)?;
                parts.push(nn::ops::softmax_last_dim(&sc)?.matmul(&vs)?);
                start += len;
            }
            Tensor::cat(&parts, 0)?
        };

        let out = attended
            .to_dtype(in_dtype)?
            .reshape((b, self.heads, seq_q, d_head))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, seq_q, inner))?;
        self.to_out.forward(&out)
    }
}

#[derive(Debug)]
struct SpatialTransformerBlock {
    attn1: SpatialCrossAttention,
    ff: SpatialFeedForward,
    attn2: SpatialCrossAttention,
    norm1: nn::LayerNorm,
    norm2: nn::LayerNorm,
    norm3: nn::LayerNorm,
}

impl SpatialTransformerBlock {
    fn new(
        vs: VarBuilder,
        dim: usize,
        context_dim: usize,
        heads: usize,
        d_head: usize,
    ) -> CandleResult<Self> {
        Ok(Self {
            attn1: SpatialCrossAttention::new(vs.pp("attn1"), dim, dim, heads, d_head)?,
            ff: SpatialFeedForward::new(vs.pp("ff"), dim, 4)?,
            attn2: SpatialCrossAttention::new(vs.pp("attn2"), dim, context_dim, heads, d_head)?,
            norm1: nn::layer_norm(dim, 1e-5, vs.pp("norm1"))?,
            norm2: nn::layer_norm(dim, 1e-5, vs.pp("norm2"))?,
            norm3: nn::layer_norm(dim, 1e-5, vs.pp("norm3"))?,
        })
    }

    fn forward(&self, xs: &Tensor, context: &Tensor) -> CandleResult<Tensor> {
        let xs = (self.attn1.forward(&self.norm1.forward(xs)?, None)? + xs)?;
        let xs = (self
            .attn2
            .forward(&self.norm2.forward(&xs)?, Some(context))?
            + xs)?;
        self.ff.forward(&self.norm3.forward(&xs)?)? + xs
    }
}

#[derive(Debug)]
enum SpatialProj {
    Conv2d(nn::Conv2d),
    Linear(nn::Linear),
}

#[derive(Debug)]
struct SpatialTransformer2D {
    norm: nn::GroupNorm,
    proj_in: SpatialProj,
    blocks: Vec<SpatialTransformerBlock>,
    proj_out: SpatialProj,
}

impl SpatialTransformer2D {
    #[allow(clippy::too_many_arguments)]
    fn new(
        vs: VarBuilder,
        in_channels: usize,
        context_dim: usize,
        heads: usize,
        d_head: usize,
        depth: usize,
        num_groups: usize,
        use_linear: bool,
    ) -> CandleResult<Self> {
        let inner = heads * d_head;
        let norm = nn::group_norm(num_groups, in_channels, 1e-6, vs.pp("norm"))?;
        let proj_in = if use_linear {
            SpatialProj::Linear(nn::linear(in_channels, inner, vs.pp("proj_in"))?)
        } else {
            SpatialProj::Conv2d(nn::conv2d(
                in_channels,
                inner,
                1,
                Default::default(),
                vs.pp("proj_in"),
            )?)
        };
        let vs_tb = vs.pp("transformer_blocks");
        let mut blocks = Vec::with_capacity(depth);
        for i in 0..depth {
            blocks.push(SpatialTransformerBlock::new(
                vs_tb.pp(i.to_string()),
                inner,
                context_dim,
                heads,
                d_head,
            )?);
        }
        let proj_out = if use_linear {
            SpatialProj::Linear(nn::linear(inner, in_channels, vs.pp("proj_out"))?)
        } else {
            SpatialProj::Conv2d(nn::conv2d(
                inner,
                in_channels,
                1,
                Default::default(),
                vs.pp("proj_out"),
            )?)
        };
        Ok(Self {
            norm,
            proj_in,
            blocks,
            proj_out,
        })
    }

    fn forward(&self, xs: &Tensor, context: &Tensor) -> CandleResult<Tensor> {
        let (b, _c, h, w) = xs.dims4()?;
        let residual = xs;
        let xs = self.norm.forward(xs)?;
        let (inner, mut hidden) = match &self.proj_in {
            SpatialProj::Conv2d(p) => {
                let p_xs = p.forward(&xs)?;
                let inner = p_xs.dim(1)?;
                let flat = p_xs
                    .transpose(1, 2)?
                    .t()?
                    .contiguous()?
                    .reshape((b, h * w, inner))?;
                (inner, flat)
            }
            SpatialProj::Linear(p) => {
                let ic = xs.dim(1)?;
                let flat = xs
                    .transpose(1, 2)?
                    .t()?
                    .contiguous()?
                    .reshape((b, h * w, ic))?;
                let p_xs = p.forward(&flat)?;
                let inner = p_xs.dim(2)?;
                (inner, p_xs)
            }
        };
        for blk in &self.blocks {
            hidden = blk.forward(&hidden, context)?;
        }
        let out = match &self.proj_out {
            SpatialProj::Conv2d(p) => p.forward(
                &hidden
                    .contiguous()?
                    .reshape((b, h, w, inner))?
                    .t()?
                    .transpose(1, 2)?,
            )?,
            SpatialProj::Linear(p) => {
                let p_xs = p.forward(&hidden)?;
                let oc = p_xs.dim(2)?;
                p_xs.contiguous()?
                    .reshape((b, h, w, oc))?
                    .t()?
                    .transpose(1, 2)?
            }
        };
        out + residual
    }
}

#[derive(Debug)]
struct Downsample2D {
    conv: nn::Conv2d,
    padding: usize,
}

impl Downsample2D {
    fn new(vs: VarBuilder, channels: usize, padding: usize) -> CandleResult<Self> {
        let cfg = nn::Conv2dConfig {
            stride: 2,
            padding,
            ..Default::default()
        };
        Ok(Self {
            conv: nn::conv2d(channels, channels, 3, cfg, vs.pp("conv"))?,
            padding,
        })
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
struct Upsample2D {
    conv: nn::Conv2d,
}

impl Upsample2D {
    fn new(vs: VarBuilder, channels: usize) -> CandleResult<Self> {
        let cfg = nn::Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        Ok(Self {
            conv: nn::conv2d(channels, channels, 3, cfg, vs.pp("conv"))?,
        })
    }

    fn forward(&self, xs: &Tensor, size: Option<(usize, usize)>) -> CandleResult<Tensor> {
        let up = match size {
            Some((h, w)) => xs.upsample_nearest2d(h, w)?,
            None => {
                let (_, _, h, w) = xs.dims4()?;
                xs.upsample_nearest2d(2 * h, 2 * w)?
            }
        };
        self.conv.forward(&up)
    }
}

#[derive(Debug)]
struct SpatiotemporalDownBlock {
    resnets: Vec<ResnetBlock2D>,
    attentions: Vec<Option<SpatialTransformer2D>>,
    motions: Vec<Option<VanillaTemporalModule>>,
    downsampler: Option<Downsample2D>,
}

#[derive(Debug)]
struct SpatiotemporalMidBlock {
    resnet0: ResnetBlock2D,
    attn: SpatialTransformer2D,
    motion: Option<VanillaTemporalModule>,
    resnet1: ResnetBlock2D,
}

#[derive(Debug)]
struct SpatiotemporalUpBlock {
    resnets: Vec<ResnetBlock2D>,
    attentions: Vec<Option<SpatialTransformer2D>>,
    motions: Vec<Option<VanillaTemporalModule>>,
    upsampler: Option<Upsample2D>,
}

/// Complete 3D Spatiotemporal UNet interleaving SD 1.5 / SDXL 2D blocks with 1D Temporal Motion Modules.
#[derive(Debug)]
pub struct SpatiotemporalUNet {
    conv_in: nn::Conv2d,
    time_proj: Timesteps,
    time_embedding: TimestepEmbedding,
    add_time_proj: Option<Timesteps>,
    add_embedding: Option<TimestepEmbedding>,
    down_blocks: Vec<SpatiotemporalDownBlock>,
    mid_block: SpatiotemporalMidBlock,
    up_blocks: Vec<SpatiotemporalUpBlock>,
    conv_norm_out: nn::GroupNorm,
    conv_out: nn::Conv2d,
    config: UNet2DConditionModelConfig,
}

impl SpatiotemporalUNet {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        unet_map: HashMap<String, Tensor>,
        motion_map: &HashMap<String, Tensor>,
        config: UNet2DConditionModelConfig,
        motion_scale: f64,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> Result<Self, String> {
        let first_block = config
            .blocks
            .first()
            .ok_or_else(|| "UNet config requires blocks".to_string())?;
        let last_block = config
            .blocks
            .last()
            .ok_or_else(|| "UNet config requires blocks".to_string())?;
        let n_blocks = config.blocks.len();
        let b_channels = first_block.out_channels;
        let bl_channels = last_block.out_channels;
        let time_embed_dim = b_channels * 4;
        let has_add_embedding = unet_map.contains_key("add_embedding.linear_1.weight");

        let vs = VarBuilder::from_tensors(unet_map, dtype, device);
        let conv_cfg = nn::Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let conv_in = nn::conv2d(4, b_channels, 3, conv_cfg, vs.pp("conv_in"))
            .map_err(|e| format!("conv_in: {e}"))?;
        let time_proj = Timesteps::new(b_channels, config.flip_sin_to_cos, config.freq_shift);
        let time_embedding =
            TimestepEmbedding::new(vs.pp("time_embedding"), b_channels, time_embed_dim)
                .map_err(|e| format!("time_embedding: {e}"))?;

        let (add_time_proj, add_embedding) = if has_add_embedding {
            let ap = Timesteps::new(256, config.flip_sin_to_cos, config.freq_shift);
            let ae = TimestepEmbedding::new(vs.pp("add_embedding"), 2816, time_embed_dim)
                .map_err(|e| format!("add_embedding: {e}"))?;
            (Some(ap), Some(ae))
        } else {
            (None, None)
        };

        let build_motion = |prefix: &str,
                            channels: usize,
                            offset: u64|
         -> Result<Option<VanillaTemporalModule>, String> {
            if let Some(loaded) = VanillaTemporalModule::from_tensor_map(
                motion_map,
                prefix,
                channels,
                8,
                DEFAULT_TEMPORAL_SLICE_SIZE,
                motion_scale,
                dtype,
                device,
            )? {
                return Ok(Some(loaded));
            }
            if motion_map.is_empty() {
                // Zero-init temporal module (exact identity unless motion LoRA patches it)
                let seeded = build_zero_init_temporal_tensors(
                    prefix,
                    channels,
                    2,
                    seed.wrapping_add(offset),
                    dtype,
                    device,
                )?;
                return VanillaTemporalModule::from_tensor_map(
                    &seeded,
                    prefix,
                    channels,
                    8,
                    DEFAULT_TEMPORAL_SLICE_SIZE,
                    motion_scale,
                    dtype,
                    device,
                );
            }
            Ok(None)
        };

        let vs_db = vs.pp("down_blocks");
        let mut down_blocks = Vec::with_capacity(n_blocks);
        let mut seed_off = 100u64;
        for (b_idx, &blk) in config.blocks.iter().enumerate() {
            let in_c = if b_idx > 0 {
                config.blocks[b_idx - 1].out_channels
            } else {
                b_channels
            };
            let vs_b = vs_db.pp(b_idx.to_string());
            let resnet_cfg = ResnetBlock2DConfig {
                out_channels: Some(blk.out_channels),
                eps: config.norm_eps,
                groups: config.norm_num_groups,
                temb_channels: Some(time_embed_dim),
                ..Default::default()
            };
            let mut resnets = Vec::with_capacity(config.layers_per_block);
            let mut attentions = Vec::with_capacity(config.layers_per_block);
            let mut motions = Vec::with_capacity(config.layers_per_block);
            for i in 0..config.layers_per_block {
                let ic = if i == 0 { in_c } else { blk.out_channels };
                resnets.push(
                    ResnetBlock2D::new(vs_b.pp("resnets").pp(i.to_string()), ic, resnet_cfg)
                        .map_err(|e| format!("down_blocks.{b_idx}.resnets.{i}: {e}"))?,
                );
                if let Some(depth) = blk.use_cross_attn {
                    let n_heads = blk.attention_head_dim;
                    let d_head = blk.out_channels / n_heads;
                    attentions.push(Some(
                        SpatialTransformer2D::new(
                            vs_b.pp("attentions").pp(i.to_string()),
                            blk.out_channels,
                            config.cross_attention_dim,
                            n_heads,
                            d_head,
                            depth,
                            config.norm_num_groups,
                            config.use_linear_projection,
                        )
                        .map_err(|e| format!("down_blocks.{b_idx}.attentions.{i}: {e}"))?,
                    ));
                } else {
                    attentions.push(None);
                }
                let m_prefix = format!("down_blocks.{b_idx}.motion_modules.{i}");
                motions.push(build_motion(&m_prefix, blk.out_channels, seed_off)?);
                seed_off += 1;
            }
            let downsampler = if b_idx < n_blocks - 1 {
                Some(
                    Downsample2D::new(
                        vs_b.pp("downsamplers").pp("0"),
                        blk.out_channels,
                        config.downsample_padding,
                    )
                    .map_err(|e| format!("down_blocks.{b_idx}.downsampler: {e}"))?,
                )
            } else {
                None
            };
            down_blocks.push(SpatiotemporalDownBlock {
                resnets,
                attentions,
                motions,
                downsampler,
            });
        }

        let mid_resnet_cfg = ResnetBlock2DConfig {
            eps: config.norm_eps,
            groups: config.norm_num_groups,
            output_scale_factor: config.mid_block_scale_factor,
            temb_channels: Some(time_embed_dim),
            ..Default::default()
        };
        let vs_mid = vs.pp("mid_block");
        let mid_n_heads = last_block.attention_head_dim;
        let mid_depth = last_block.use_cross_attn.unwrap_or(1);
        let mid_block = SpatiotemporalMidBlock {
            resnet0: ResnetBlock2D::new(vs_mid.pp("resnets").pp("0"), bl_channels, mid_resnet_cfg)
                .map_err(|e| format!("mid_block.resnets.0: {e}"))?,
            attn: SpatialTransformer2D::new(
                vs_mid.pp("attentions").pp("0"),
                bl_channels,
                config.cross_attention_dim,
                mid_n_heads,
                bl_channels / mid_n_heads,
                mid_depth,
                config.norm_num_groups,
                config.use_linear_projection,
            )
            .map_err(|e| format!("mid_block.attentions.0: {e}"))?,
            motion: build_motion("mid_block.motion_modules.0", bl_channels, seed_off)?,
            resnet1: ResnetBlock2D::new(vs_mid.pp("resnets").pp("1"), bl_channels, mid_resnet_cfg)
                .map_err(|e| format!("mid_block.resnets.1: {e}"))?,
        };
        seed_off += 1;

        let vs_ub = vs.pp("up_blocks");
        let mut up_blocks = Vec::with_capacity(n_blocks);
        let num_up_layers = config.layers_per_block + 1;
        for b_idx in 0..n_blocks {
            let blk = config.blocks[n_blocks - 1 - b_idx];
            let prev_out = if b_idx > 0 {
                config.blocks[n_blocks - b_idx].out_channels
            } else {
                bl_channels
            };
            let in_c_idx = if b_idx == n_blocks - 1 {
                0
            } else {
                n_blocks - b_idx - 2
            };
            let in_c = config.blocks[in_c_idx].out_channels;
            let vs_b = vs_ub.pp(b_idx.to_string());
            let resnet_cfg = ResnetBlock2DConfig {
                out_channels: Some(blk.out_channels),
                temb_channels: Some(time_embed_dim),
                eps: config.norm_eps,
                groups: config.norm_num_groups,
                ..Default::default()
            };
            let mut resnets = Vec::with_capacity(num_up_layers);
            let mut attentions = Vec::with_capacity(num_up_layers);
            let mut motions = Vec::with_capacity(num_up_layers);
            for i in 0..num_up_layers {
                let skip_c = if i == num_up_layers - 1 {
                    in_c
                } else {
                    blk.out_channels
                };
                let r_in = if i == 0 { prev_out } else { blk.out_channels };
                resnets.push(
                    ResnetBlock2D::new(
                        vs_b.pp("resnets").pp(i.to_string()),
                        r_in + skip_c,
                        resnet_cfg,
                    )
                    .map_err(|e| format!("up_blocks.{b_idx}.resnets.{i}: {e}"))?,
                );
                if let Some(depth) = blk.use_cross_attn {
                    let n_heads = blk.attention_head_dim;
                    let d_head = blk.out_channels / n_heads;
                    attentions.push(Some(
                        SpatialTransformer2D::new(
                            vs_b.pp("attentions").pp(i.to_string()),
                            blk.out_channels,
                            config.cross_attention_dim,
                            n_heads,
                            d_head,
                            depth,
                            config.norm_num_groups,
                            config.use_linear_projection,
                        )
                        .map_err(|e| format!("up_blocks.{b_idx}.attentions.{i}: {e}"))?,
                    ));
                } else {
                    attentions.push(None);
                }
                let m_prefix = format!("up_blocks.{b_idx}.motion_modules.{i}");
                motions.push(build_motion(&m_prefix, blk.out_channels, seed_off)?);
                seed_off += 1;
            }
            let upsampler = if b_idx < n_blocks - 1 {
                Some(
                    Upsample2D::new(vs_b.pp("upsamplers").pp("0"), blk.out_channels)
                        .map_err(|e| format!("up_blocks.{b_idx}.upsampler: {e}"))?,
                )
            } else {
                None
            };
            up_blocks.push(SpatiotemporalUpBlock {
                resnets,
                attentions,
                motions,
                upsampler,
            });
        }

        let conv_norm_out = nn::group_norm(
            config.norm_num_groups,
            b_channels,
            config.norm_eps,
            vs.pp("conv_norm_out"),
        )
        .map_err(|e| format!("conv_norm_out: {e}"))?;
        let conv_out = nn::conv2d(b_channels, 4, 3, conv_cfg, vs.pp("conv_out"))
            .map_err(|e| format!("conv_out: {e}"))?;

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
        })
    }

    pub fn is_sdxl(&self) -> bool {
        self.add_embedding.is_some()
    }

    /// Forward pass on `[B * F, 4, H, W]` frame-batched latents with `encoder_hidden_states`
    /// broadcast to `[B * F, seq_len, cross_dim]`.
    pub fn forward(
        &self,
        xs: &Tensor,
        timestep: f64,
        encoder_hidden_states: &Tensor,
        num_frames: usize,
        sdxl_cond: Option<(&Tensor, &Tensor)>,
    ) -> CandleResult<Tensor> {
        let (bf_size, _c, height, width) = xs.dims4()?;
        let device = xs.device();
        let n_blocks = self.config.blocks.len();
        let default_up = 2usize.pow(n_blocks.saturating_sub(1) as u32);
        let forward_upsample_size =
            !height.is_multiple_of(default_up) || !width.is_multiple_of(default_up);

        let t_in = (Tensor::ones(bf_size, xs.dtype(), device)? * timestep)?;
        let emb = self.time_proj.forward(&t_in)?;
        let mut emb = self.time_embedding.forward(&emb)?;

        if let (Some(add_proj), Some(add_emb)) = (&self.add_time_proj, &self.add_embedding) {
            let (pooled, time_ids) = sdxl_cond.ok_or_else(|| {
                candle::Error::Msg("SDXL SpatiotemporalUNet requires SDXL conditioning".into())
            })?;
            let flat_ids = time_ids.contiguous()?.reshape((bf_size * 6,))?;
            let time_feats = add_proj
                .forward(&flat_ids)?
                .contiguous()?
                .reshape((bf_size, 6 * 256))?
                .to_dtype(pooled.dtype())?;
            let add_in = Tensor::cat(&[pooled, &time_feats], D::Minus1)?;
            emb = (emb + add_emb.forward(&add_in)?)?;
        }

        let mut xs = self.conv_in.forward(xs)?;
        let mut down_res = vec![xs.clone()];
        for blk in &self.down_blocks {
            for i in 0..blk.resnets.len() {
                xs = blk.resnets[i].forward(&xs, Some(&emb))?;
                if let Some(ref attn) = blk.attentions[i] {
                    xs = attn.forward(&xs, encoder_hidden_states)?;
                }
                if let Some(ref mm) = blk.motions[i] {
                    xs = mm.forward(&xs, num_frames)?;
                }
                down_res.push(xs.clone());
            }
            if let Some(ref ds) = blk.downsampler {
                xs = ds.forward(&xs)?;
                down_res.push(xs.clone());
            }
        }

        xs = self.mid_block.resnet0.forward(&xs, Some(&emb))?;
        xs = self.mid_block.attn.forward(&xs, encoder_hidden_states)?;
        if let Some(ref mm) = self.mid_block.motion {
            xs = mm.forward(&xs, num_frames)?;
        }
        xs = self.mid_block.resnet1.forward(&xs, Some(&emb))?;

        let mut upsample_size = None;
        for (b_idx, blk) in self.up_blocks.iter().enumerate() {
            let n_res = blk.resnets.len();
            if down_res.len() < n_res {
                return Err(candle::Error::Msg(
                    "SpatiotemporalUNet skip stack underflow".into(),
                ));
            }
            let res_xs = down_res.split_off(down_res.len() - n_res);
            if b_idx < n_blocks.saturating_sub(1) && forward_upsample_size {
                if let Some(last) = down_res.last() {
                    let (_, _, h, w) = last.dims4()?;
                    upsample_size = Some((h, w));
                }
            }
            for i in 0..n_res {
                let skip = &res_xs[n_res - 1 - i];
                xs = Tensor::cat(&[&xs, skip], 1)?.contiguous()?;
                xs = blk.resnets[i].forward(&xs, Some(&emb))?;
                if let Some(ref attn) = blk.attentions[i] {
                    xs = attn.forward(&xs, encoder_hidden_states)?;
                }
                if let Some(ref mm) = blk.motions[i] {
                    xs = mm.forward(&xs, num_frames)?;
                }
            }
            if let Some(ref up) = blk.upsampler {
                xs = up.forward(&xs, upsample_size)?;
            }
        }

        let xs = self.conv_norm_out.forward(&xs)?;
        let xs = nn::ops::silu(&xs)?;
        self.conv_out.forward(&xs)
    }
}

/// Repeats `[1, seq_len, dim]` conditioning along batch axis `num_frames` times -> `[num_frames, seq_len, dim]`.
fn repeat_frames_3d(t: &Tensor, num_frames: usize) -> Result<Tensor, String> {
    let copies: Vec<&Tensor> = (0..num_frames).map(|_| t).collect();
    Tensor::cat(&copies, 0).map_err(|e| e.to_string())
}

/// Encodes an RGB image file via `AutoEncoderKL` into a `[1, 4, H/8, W/8]` scaled latent tensor.
fn encode_i2v_anchor_latent(
    image_path: &Path,
    vae: &AutoEncoderKL,
    width: usize,
    height: usize,
    vae_scale: f32,
    dtype: DType,
    device: &Device,
) -> Result<Tensor, String> {
    let img = image::open(image_path)
        .map_err(|e| format!("Failed opening I2V anchor {}: {e}", image_path.display()))?;
    let resized = img
        .resize_to_fill(
            width as u32,
            height as u32,
            image::imageops::FilterType::Triangle,
        )
        .to_rgb8();
    let raw = resized.as_raw();
    let plane = width * height;
    let mut chw = vec![0.0f32; 3 * plane];
    for idx in 0..plane {
        chw[idx] = (raw[3 * idx] as f32 / 127.5) - 1.0;
        chw[plane + idx] = (raw[3 * idx + 1] as f32 / 127.5) - 1.0;
        chw[2 * plane + idx] = (raw[3 * idx + 2] as f32 / 127.5) - 1.0;
    }
    // Always run I2V VAE encode in F32 (avoiding SDXL FP16 VAE NaN/black-frame overflow),
    // then cast the compact latent back to `dtype`.
    let img_t = Tensor::from_vec(chw, (1, 3, height, width), device).map_err(|e| e.to_string())?;
    let dist = vae
        .encode(&img_t)
        .map_err(|e| format!("VAE encode anchor failed: {e}"))?;
    let lat_z = dist
        .sample()
        .map_err(|e| format!("VAE latent sample error: {e}"))?;
    let lat = scale_tensor_f32(&lat_z, vae_scale)
        .and_then(|t| {
            if t.dtype() != dtype {
                t.to_dtype(dtype).map_err(|e| e.to_string())
            } else {
                Ok(t)
            }
        })
        .map_err(|e| format!("VAE latent sample error: {e}"))?;
    Ok(lat)
}

/// Executes full neural Text-to-Video or Latent Image-to-Video generation.
pub fn run_safetensors_video_pipeline_with_events<F>(
    params: &VideoGenerationParams,
    mut on_event: F,
) -> Result<VideoGenerationOutput, String>
where
    F: FnMut(SdPipelineEvent),
{
    if !params.model_path.is_file() {
        return Err(format!(
            "Model checkpoint not found: {}",
            params.model_path.display()
        ));
    }
    if let Some(ref mm) = params.motion_module_path {
        if !mm.as_os_str().is_empty() && !mm.is_file() {
            return Err(format!(
                "Motion module checkpoint not found: {}",
                mm.display()
            ));
        }
    }
    let num_frames = params.num_frames.clamp(2, 64);
    let width = (params.width / 8).max(32) * 8;
    let height = (params.height / 8).max(32) * 8;
    let lh = height / 8;
    let lw = width / 8;

    // Free any cached SD image pipeline before allocating spatiotemporal 3D UNet weights
    let _ = crate::inference::sd_pipeline::clear_sd_model_cache();

    let mut scheduler = crate::inference::sd_pipeline::build_sd_scheduler_seeded(
        &params.sampler,
        &params.scheduler,
        params.steps,
        params.seed,
    )?;
    let (device, dtype, device_label) = select_candle_device();
    let mut stage_timings = SdStageTimings::default();

    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::CheckpointLoad,
        status: format!(
            "Loading diffusion checkpoint {} for {num_frames}-frame neural video...",
            params.model_path.display()
        ),
    });
    let t_ckpt = std::time::Instant::now();
    let mmap = unsafe { candle::safetensors::MmapedSafetensors::new(&params.model_path) }
        .map_err(|e| format!("Failed to mmap {}: {e}", params.model_path.display()))?;
    let all_names: Vec<String> = mmap.tensors().into_iter().map(|(n, _)| n).collect();
    let is_sdxl = all_names
        .iter()
        .any(|n| n.starts_with("conditioner.embedders.1.") || n.contains("add_embedding"));

    let mut clip_map = HashMap::new();
    let mut clip2_map = HashMap::new();
    let mut clip2_text_projection: Option<Tensor> = None;
    for name in &all_names {
        if let Some(rest) = name
            .strip_prefix("cond_stage_model.transformer.")
            .or_else(|| name.strip_prefix("conditioner.embedders.0.transformer."))
        {
            let t = mmap
                .load(name, &device)
                .and_then(|x| x.to_dtype(dtype))
                .map_err(|e| e.to_string())?;
            clip_map.insert(rest.to_string(), t);
        } else if is_sdxl && name == "conditioner.embedders.1.model.text_projection" {
            let t = mmap
                .load(name, &device)
                .and_then(|x| x.to_dtype(dtype))
                .map_err(|e| e.to_string())?;
            clip2_text_projection = Some(t);
        } else if is_sdxl && name.starts_with("conditioner.embedders.1.model.") {
            let t = mmap
                .load(name, &device)
                .and_then(|x| x.to_dtype(dtype))
                .map_err(|e| e.to_string())?;
            insert_sdxl_clip2_tensor(&mut clip2_map, name, t)?;
        }
    }
    let sd_cfg = if is_sdxl {
        StableDiffusionConfig::sdxl(Some(1), Some(height), Some(width))
    } else {
        StableDiffusionConfig::v1_5(None, Some(height), Some(width))
    };
    stage_timings.checkpoint_load_ms = t_ckpt.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::CheckpointLoad,
        elapsed_ms: stage_timings.checkpoint_load_ms,
    });

    // 1. CLIP Conditioning (equalized chunk counts across pos/neg + true SDXL penultimate -2 & EOS pooled)
    let tokenizer = load_clip_tokenizer()?;
    let target_chunks = prompt_chunk_count(&tokenizer, &params.prompt)?
        .max(prompt_chunk_count(&tokenizer, &params.negative_prompt)?);
    let vs_clip = VarBuilder::from_tensors(clip_map, dtype, &device);
    let clip_model = ClipTextTransformer::new(vs_clip, &sd_cfg.clip)
        .map_err(|e| format!("CLIP init error: {e}"))?;

    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::ClipPositive,
        status: "Encoding positive video prompt...".into(),
    });
    let t_pos = std::time::Instant::now();
    let mut pos_emb = if is_sdxl {
        encode_sdxl_clip_prompt_chunked(
            &tokenizer,
            &clip_model,
            &params.prompt,
            49407,
            target_chunks,
            &device,
        )?
        .0
    } else {
        encode_clip_prompt_chunked(&tokenizer, &clip_model, &params.prompt, target_chunks, &device)?
    };
    stage_timings.clip_pos_ms = t_pos.elapsed().as_secs_f64() * 1000.0;

    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::ClipNegative,
        status: "Encoding negative video prompt...".into(),
    });
    let t_neg = std::time::Instant::now();
    let mut neg_emb = if is_sdxl {
        encode_sdxl_clip_prompt_chunked(
            &tokenizer,
            &clip_model,
            &params.negative_prompt,
            49407,
            target_chunks,
            &device,
        )?
        .0
    } else {
        encode_clip_prompt_chunked(
            &tokenizer,
            &clip_model,
            &params.negative_prompt,
            target_chunks,
            &device,
        )?
    };
    drop(clip_model);
    if device.is_metal() {
        let _ = device.synchronize();
    }
    stage_timings.clip_neg_ms = t_neg.elapsed().as_secs_f64() * 1000.0;

    let mut sdxl_cond_cfg: Option<(Tensor, Tensor)> = None;
    if is_sdxl {
        if let Some(ref clip2_cfg) = sd_cfg.clip2 {
            let vs_clip2 = VarBuilder::from_tensors(clip2_map, dtype, &device);
            let clip2 = ClipTextTransformer::new(vs_clip2, clip2_cfg)
                .map_err(|e| format!("SDXL CLIP2 error: {e}"))?;
            // OpenCLIP-2 uses pad_id=0, penultimate (-2) hidden states, and EOS token pooled projection.
            let (pos2, pos2_eos) = encode_sdxl_clip_prompt_chunked(
                &tokenizer,
                &clip2,
                &params.prompt,
                0,
                target_chunks,
                &device,
            )?;
            let pos_pooled = if let Some(ref proj) = clip2_text_projection {
                pos2_eos
                    .matmul(proj)
                    .map_err(|e| format!("SDXL CLIP2 pos text_projection error: {e}"))?
            } else {
                pos2_eos
            };
            pos_emb = Tensor::cat(&[&pos_emb, &pos2], D::Minus1).map_err(|e| e.to_string())?;
            let (neg2, neg2_eos) = encode_sdxl_clip_prompt_chunked(
                &tokenizer,
                &clip2,
                &params.negative_prompt,
                0,
                target_chunks,
                &device,
            )?;
            let neg_pooled = if let Some(ref proj) = clip2_text_projection {
                neg2_eos
                    .matmul(proj)
                    .map_err(|e| format!("SDXL CLIP2 neg text_projection error: {e}"))?
            } else {
                neg2_eos
            };
            drop(clip2);
            if device.is_metal() {
                let _ = device.synchronize();
            }
            neg_emb = Tensor::cat(&[&neg_emb, &neg2], D::Minus1).map_err(|e| e.to_string())?;

            let neg_pooled_frames = neg_pooled
                .repeat((num_frames, 1))
                .map_err(|e| e.to_string())?;
            let pos_pooled_frames = pos_pooled
                .repeat((num_frames, 1))
                .map_err(|e| e.to_string())?;
            let pooled_cfg = Tensor::cat(&[&neg_pooled_frames, &pos_pooled_frames], 0)
                .map_err(|e| e.to_string())?;
            let time_ids = Tensor::new(
                &[
                    height as f32,
                    width as f32,
                    0.0f32,
                    0.0f32,
                    height as f32,
                    width as f32,
                ],
                &device,
            )
            .and_then(|t| t.unsqueeze(0))
            .and_then(|t| t.repeat((num_frames * 2, 1)))
            .map_err(|e| format!("SDXL video time_ids error: {e}"))?;
            sdxl_cond_cfg = Some((pooled_cfg, time_ids));
        }
    }
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::ClipPositive,
        elapsed_ms: stage_timings.clip_pos_ms,
    });
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::ClipNegative,
        elapsed_ms: stage_timings.clip_neg_ms,
    });

    let pos_frames = repeat_frames_3d(&pos_emb, num_frames)?;
    let neg_frames = repeat_frames_3d(&neg_emb, num_frames)?;
    let text_embeddings_cfg =
        Tensor::cat(&[&neg_frames, &pos_frames], 0).map_err(|e| e.to_string())?;

    // Optional I2V: Pre-encode anchor frame via VAE before loading UNet so VRAM never overlaps
    let vae_scale: f32 = if is_sdxl { 0.13025 } else { 0.18215 };
    let anchor_latent = if let Some(ref i2v_path) = params.i2v_source_image {
        on_event(SdPipelineEvent::StageStarted {
            stage: SdPipelineStage::LatentInit,
            status: format!(
                "Encoding I2V anchor image {} into VAE latent space...",
                i2v_path.display()
            ),
        });
        // Load VAE in F32 for I2V anchor encoding (avoids SDXL FP16 VAE NaN overflow).
        let mut vae_enc_map = HashMap::new();
        for name in &all_names {
            if name.starts_with("first_stage_model.") {
                let t = mmap
                    .load(name, &device)
                    .and_then(|x| x.to_dtype(DType::F32))
                    .map_err(|e| e.to_string())?;
                vae_enc_map.insert(remap_vae_key(name), t);
            }
        }
        let vae_cfg = AutoEncoderKLConfig {
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            latent_channels: 4,
            norm_num_groups: 32,
            use_quant_conv: true,
            use_post_quant_conv: true,
        };
        let vae = AutoEncoderKL::new(
            VarBuilder::from_tensors(vae_enc_map, DType::F32, &device),
            3,
            3,
            vae_cfg,
        )
        .map_err(|e| format!("VAE build error: {e}"))?;
        let z0 =
            encode_i2v_anchor_latent(i2v_path, &vae, width, height, vae_scale, dtype, &device)?;
        drop(vae);
        if device.is_metal() {
            let _ = device.synchronize();
        }
        Some(z0)
    } else {
        None
    };

    // 2. Load Spatial UNet + Motion Module + Optional Spatial/Motion LoRA
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::UnetLoad,
        status: "Building Spatiotemporal 3D UNet & 1D Temporal Motion Module...".into(),
    });
    let t_unet = std::time::Instant::now();
    let mut unet_map = HashMap::new();
    for name in &all_names {
        if name.starts_with("model.diffusion_model.") {
            let mut t = mmap
                .load(name, &device)
                .and_then(|x| x.to_dtype(dtype))
                .map_err(|e| e.to_string())?;
            let mapped = if is_sdxl {
                if (name.ends_with(".proj_in.weight") || name.ends_with(".proj_out.weight"))
                    && t.rank() == 4
                {
                    if let Ok((oc, ic, 1, 1)) = t.dims4() {
                        t = t.reshape((oc, ic)).map_err(|e| e.to_string())?;
                    }
                }
                remap_sdxl_unet_key(name)
            } else {
                remap_unet_key(name)
            };
            unet_map.insert(mapped, t);
        }
    }

    let mut motion_map =
        if let Some(mm_path) = params.motion_module_path.as_ref().filter(|p| p.is_file()) {
            load_motion_module_tensors(
                mm_path,
                params.lora_path.as_deref(),
                params.lora_scale,
                &device,
                dtype,
            )?
        } else {
            HashMap::new()
        };

    let unet_cfg = if is_sdxl {
        sdxl_unet_config(Some(1))
    } else {
        sd15_unet_config()
    };
    let has_motion_source = params.motion_module_path.as_ref().is_some_and(|p| p.is_file())
        || params.lora_path.as_ref().is_some_and(|p| p.is_file());
    // Only seed temporal modules if a motion LoRA/file was provided; otherwise skip allocating
    // 21 zero-output temporal blocks (~834 MB–1.5 GB FP16) that compute an identity no-op.
    if has_motion_source
        && motion_map
            .keys()
            .filter(|k| k.contains(".temporal_transformer."))
            .count()
            == 0
    {
        let mut seeded_motion = HashMap::new();
        let mut seed_idx = 500u64;
        for (b_idx, blk) in unet_cfg.blocks.iter().enumerate() {
            for i in 0..unet_cfg.layers_per_block {
                let p = format!("down_blocks.{b_idx}.motion_modules.{i}");
                seeded_motion.extend(build_zero_init_temporal_tensors(
                    &p,
                    blk.out_channels,
                    2,
                    params.seed.wrapping_add(seed_idx),
                    dtype,
                    &device,
                )?);
                seed_idx += 1;
            }
        }
        if let Some(last) = unet_cfg.blocks.last() {
            seeded_motion.extend(build_zero_init_temporal_tensors(
                "mid_block.motion_modules.0",
                last.out_channels,
                2,
                params.seed.wrapping_add(seed_idx),
                dtype,
                &device,
            )?);
            seed_idx += 1;
        }
        let n_b = unet_cfg.blocks.len();
        for b_idx in 0..n_b {
            let blk = unet_cfg.blocks[n_b - 1 - b_idx];
            for i in 0..(unet_cfg.layers_per_block + 1) {
                let p = format!("up_blocks.{b_idx}.motion_modules.{i}");
                seeded_motion.extend(build_zero_init_temporal_tensors(
                    &p,
                    blk.out_channels,
                    2,
                    params.seed.wrapping_add(seed_idx),
                    dtype,
                    &device,
                )?);
                seed_idx += 1;
            }
        }
        if let Some(mm_path) = params.motion_module_path.as_ref().filter(|p| p.is_file()) {
            let _ = apply_motion_lora_to_map(
                mm_path,
                params.lora_scale,
                &mut seeded_motion,
                &device,
                dtype,
            )?;
        }
        if let Some(lp) = params.lora_path.as_ref().filter(|p| p.is_file()) {
            let _ = apply_motion_lora_to_map(
                lp,
                params.lora_scale,
                &mut seeded_motion,
                &device,
                dtype,
            )?;
        }
        motion_map = seeded_motion;
    }

    if let Some(lp) = params.lora_path.as_ref().filter(|p| p.is_file()) {
        on_event(SdPipelineEvent::StageStarted {
            stage: SdPipelineStage::LoraApply,
            status: format!("Applying spatial/motion LoRA {}...", lp.display()),
        });
        let t_lora = std::time::Instant::now();
        let mut empty_clip = HashMap::new();
        let mut empty_clip2 = HashMap::new();
        let _ = apply_lora_to_maps(
            lp,
            params.lora_scale,
            &mut empty_clip,
            &mut empty_clip2,
            &mut unet_map,
            is_sdxl,
            &device,
            dtype,
        )?;
        let lora_ms = t_lora.elapsed().as_secs_f64() * 1000.0;
        stage_timings.lora_apply_ms = Some(lora_ms);
        on_event(SdPipelineEvent::StageCompleted {
            stage: SdPipelineStage::LoraApply,
            elapsed_ms: lora_ms,
        });
    }

    let unet = SpatiotemporalUNet::build(
        unet_map,
        &motion_map,
        unet_cfg,
        f64::from(params.motion_scale),
        params.seed,
        dtype,
        &device,
    )?;
    drop(motion_map);
    stage_timings.unet_load_ms = t_unet.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::UnetLoad,
        elapsed_ms: stage_timings.unet_load_ms,
    });

    // 3. Initialize Correlated 5D Video Latents `[F, 4, H/8, W/8]`
    let t_lat = std::time::Instant::now();
    let mut rng = StdRng::seed_from_u64(params.seed);
    let init_noise = sample_correlated_video_noise(
        num_frames,
        4,
        lh,
        lw,
        params.temporal_noise_alpha,
        &mut rng,
        &device,
    )
    .map_err(|e| format!("Video noise init error: {e}"))?;
    let mut latents = (&init_noise * scheduler.init_noise_sigma())
        .and_then(|t| t.to_dtype(dtype))
        .map_err(|e| e.to_string())?;

    let timesteps = scheduler.timesteps().to_vec();
    if let Some(ref z0) = anchor_latent {
        if let Some(&first_t) = timesteps.first() {
            let f0_noise = init_noise
                .narrow(0, 0, 1)
                .and_then(|n| n.to_dtype(dtype))
                .map_err(|e| e.to_string())?;
            let noisy_z0 = scheduler
                .add_noise(z0, f0_noise, first_t)
                .map_err(|e| e.to_string())?;
            let rest = latents
                .narrow(0, 1, num_frames - 1)
                .map_err(|e| e.to_string())?;
            latents = Tensor::cat(&[&noisy_z0, &rest], 0).map_err(|e| e.to_string())?;
        }
    }
    stage_timings.latent_init_ms = t_lat.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::LatentInit,
        elapsed_ms: stage_timings.latent_init_ms,
    });

    // 4. Spatiotemporal Denoising Loop
    let total_steps = timesteps.len().max(1);
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::Denoise,
        status: format!(
            "Denoising {num_frames} video frames x {total_steps} steps on {device_label}..."
        ),
    });
    let t_denoise = std::time::Instant::now();
    for (idx, &t) in timesteps.iter().enumerate() {
        if params
            .cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
        {
            return Err("Video generation cancelled by user.".into());
        }
        let step_t0 = std::time::Instant::now();
        let cfg_input = Tensor::cat(&[&latents, &latents], 0).map_err(|e| e.to_string())?;
        let scaled = scheduler
            .scale_model_input(cfg_input, t)
            .map_err(|e| e.to_string())?;
        let noise_pred = unet
            .forward(
                &scaled,
                t as f64,
                &text_embeddings_cfg,
                num_frames,
                sdxl_cond_cfg.as_ref().map(|(p, tid)| (p, tid)),
            )
            .map_err(|e| format!("Spatiotemporal UNet error at step {idx}: {e}"))?;
        let chunks = noise_pred.chunk(2, 0).map_err(|e| e.to_string())?;
        let diff = (&chunks[1] - &chunks[0]).map_err(|e| e.to_string())?;
        let guided = (&chunks[0] + (diff * params.cfg_scale).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;

        latents = scheduler
            .step(&guided, t, &latents)
            .map_err(|e| format!("Scheduler step error: {e}"))?;

        // Latent-anchored I2V: keep Frame 0 pinned to the source image trajectory
        if let Some(ref z0) = anchor_latent {
            let rest = latents
                .narrow(0, 1, num_frames - 1)
                .map_err(|e| e.to_string())?;
            let anchored_f0 = if let Some(&next_t) = timesteps.get(idx + 1) {
                let f0_noise = init_noise
                    .narrow(0, 0, 1)
                    .and_then(|n| n.to_dtype(dtype))
                    .map_err(|e| e.to_string())?;
                let noisy_z0 = scheduler
                    .add_noise(z0, f0_noise, next_t)
                    .map_err(|e| e.to_string())?;
                let aug = f64::from(params.i2v_noise_aug.clamp(0.0, 0.45));
                let cur_f0 = latents.narrow(0, 0, 1).map_err(|e| e.to_string())?;
                ((noisy_z0 * (1.0 - aug)).map_err(|e| e.to_string())?
                    + (cur_f0 * aug).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?
            } else {
                z0.clone()
            };
            latents = Tensor::cat(&[&anchored_f0, &rest], 0).map_err(|e| e.to_string())?;
        }

        let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
        let preview = if idx % 4 == 0 || idx + 1 == total_steps {
            latent_to_quick_preview(&latents).ok()
        } else {
            None
        };
        on_event(SdPipelineEvent::DenoiseStep {
            step: idx + 1,
            total_steps,
            step_ms,
            preview,
        });
    }
    stage_timings.denoise_ms = t_denoise.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::Denoise,
        elapsed_ms: stage_timings.denoise_ms,
    });
    drop(unet);
    if device.is_metal() {
        let _ = device.synchronize();
    }

    // 5. VRAM-Bounded Tiled FP32 VAE Frame Decode
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::VaeDecode,
        status: format!("Decoding {num_frames} frames via tiled FP32 VAE..."),
    });
    let t_vae = std::time::Instant::now();
    let mut vae_map = HashMap::new();
    let mut vae_loaded = 0usize;
    for name in &all_names {
        if name.starts_with("first_stage_model.") {
            let t = mmap
                .load(name, &device)
                .and_then(|x| x.to_dtype(DType::F32))
                .map_err(|e| e.to_string())?;
            vae_map.insert(remap_vae_key(name), t);
            vae_loaded += 1;
            if device.is_metal() && vae_loaded.is_multiple_of(32) {
                let _ = device.synchronize();
            }
        }
    }
    drop(mmap);
    if device.is_metal() {
        let _ = device.synchronize();
    }
    let vae_cfg = AutoEncoderKLConfig {
        block_out_channels: vec![128, 256, 512, 512],
        layers_per_block: 2,
        latent_channels: 4,
        norm_num_groups: 32,
        use_quant_conv: true,
        use_post_quant_conv: true,
    };
    let vae = AutoEncoderKL::new(
        VarBuilder::from_tensors(vae_map, DType::F32, &device),
        3,
        3,
        vae_cfg,
    )
    .map_err(|e| format!("VAE decode init error: {e}"))?;

    let mut frames = Vec::with_capacity(num_frames);
    let mut frames_png = Vec::with_capacity(num_frames);
    for f_idx in 0..num_frames {
        if params
            .cancel_flag
            .as_ref()
            .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::SeqCst))
        {
            return Err("Video generation cancelled by user.".into());
        }
        let single_lat = latents.narrow(0, f_idx, 1).map_err(|e| e.to_string())?;
        let single_lat = scale_tensor_f32(&single_lat, vae_scale.recip())
            .and_then(|t| t.to_dtype(DType::F32).map_err(|e| e.to_string()))?;
        let decoded = vae_decode_fp32_auto(
            &vae,
            &single_lat,
            &device,
            &params.cancel_flag,
            |_, _| {},
        )?;
        let rgba_buf = tensor_to_rgba(&decoded)?;
        if device.is_metal() {
            let _ = device.synchronize();
        }
        let mut png_bytes = Vec::new();
        let encoder = PngEncoder::new(&mut png_bytes);
        encoder
            .write_image(
                &rgba_buf.rgba,
                rgba_buf.width,
                rgba_buf.height,
                image::ExtendedColorType::Rgba8,
            )
            .map_err(|e| format!("PNG frame encode error: {e}"))?;
        frames_png.push(png_bytes);
        frames.push(rgba_buf);
    }
    drop(vae);
    if device.is_metal() {
        let _ = device.synchronize();
    }
    stage_timings.vae_decode_ms = t_vae.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::VaeDecode,
        elapsed_ms: stage_timings.vae_decode_ms,
    });

    Ok(VideoGenerationOutput {
        frames,
        frames_png,
        device_label: device_label.to_string(),
        architecture: if is_sdxl {
            "SDXL + Temporal Motion Module".into()
        } else {
            "SD1.5 + Temporal Motion Module".into()
        },
        stage_timings,
    })
}

/// Encodes RGBA frames into an infinite-looping animated `.gif` and optional H.264 `.mp4` via `ffmpeg`.
pub fn export_video_frames_to_disk(
    frames: &[SdImageBuffer],
    fps: u32,
    out_gif_path: &Path,
    out_mp4_path: Option<&Path>,
) -> Result<(), String> {
    if frames.is_empty() {
        return Err("Cannot export empty video frame sequence".into());
    }
    if let Some(parent) = out_gif_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let delay_ms = (1000 / fps.max(1)).max(20);
    let gif_file = std::fs::File::create(out_gif_path)
        .map_err(|e| format!("Failed creating {}: {e}", out_gif_path.display()))?;
    let mut gif_enc = GifEncoder::new_with_speed(gif_file, 10);
    gif_enc
        .set_repeat(Repeat::Infinite)
        .map_err(|e| e.to_string())?;
    // Stream each frame directly into the GIF encoder instead of cloning all RGBA frames into RAM.
    for buf in frames {
        let img = RgbaImage::from_raw(buf.width, buf.height, buf.rgba.clone())
            .ok_or_else(|| "Invalid RGBA buffer dimensions".to_string())?;
        let delay = Delay::from_numer_denom_ms(delay_ms, 1);
        gif_enc
            .encode_frame(Frame::from_parts(img, 0, 0, delay))
            .map_err(|e| format!("GIF encode error: {e}"))?;
    }
    drop(gif_enc);

    if let Some(mp4_path) = out_mp4_path {
        let _ = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-i",
                &out_gif_path.to_string_lossy(),
                "-movflags",
                "faststart",
                "-pix_fmt",
                "yuv420p",
                "-vf",
                "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                &mp4_path.to_string_lossy(),
            ])
            .output();
    }
    Ok(())
}
