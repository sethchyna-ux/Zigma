//! Differentiable Spatiotemporal Video / Motion LoRA & Temporal Adapter Trainer.
//!
//! Supports three trainable regimes over frozen SD 1.5 / SDXL backbones:
//! - `MotionLora` (`motion-lora`): Injects `F32` `LoraLinear` adapters into 1D Temporal
//!   Motion Modules (`proj_in`, `attention_blocks.*.{to_q,to_k,to_v,to_out.0}`, `proj_out`).
//! - `JointLora` (`joint-lora`): Co-trains spatial 2D UNet LoRA + temporal Motion LoRA.
//! - `TemporalAdapter` (`temporal-adapter`): Trains full AnimateDiff-compatible temporal
//!   transformer blocks (zero-initialized `proj_out` residual gate) on frozen 2D UNets.

use crate::inference::motion_module::{
    build_sinusoidal_frame_pe, build_zero_init_temporal_tensors, fold_spatial_to_temporal,
    load_motion_module_tensors, motion_key_to_kohya_base, sample_correlated_video_noise,
    unfold_temporal_to_spatial, DEFAULT_TEMPORAL_SLICE_SIZE,
};
use crate::inference::sd_pipeline::{
    insert_sdxl_clip2_tensor, load_clip_tokenizer, remap_sdxl_unet_key, remap_unet_key,
    remap_vae_key, sd15_unet_config, sdxl_unet_config,
};
use crate::inference::video_pipeline::{
    export_video_frames_to_disk, run_safetensors_video_pipeline_with_events, VideoGenerationParams,
};
use crate::training::distributed::{pack_weights_bin, unpack_weights_bin};
use crate::training::image_lora::{
    build_sd_alpha_cumprod, dyn_image_to_tensor, encode_clip_penultimate,
    encode_sdxl_clip2_penultimate_and_pooled, min_snr_weight, save_safetensors_atomic,
    scheduled_lr, select_training_device, sha256_file, unet_key_to_kohya_base, LoraAdamW,
};
use crate::training::lora_unet::{LoraHandle, LoraLinear};
use crate::training::video_dataset::{
    collect_video_samples, compute_video_dataset_sha256, load_and_preprocess_video_clip,
};
use crate::training::write_file_atomic;
use candle::{DType, Device, Module, Result as CandleResult, Tensor, Var, D};
use candle_nn as nn;
use candle_nn::{VarBuilder, VarMap};
use candle_transformers::models::stable_diffusion::{
    clip::ClipTextTransformer,
    embeddings::{TimestepEmbedding, Timesteps},
    resnet::{ResnetBlock2D, ResnetBlock2DConfig},
    unet_2d::UNet2DConditionModelConfig,
    vae::{AutoEncoderKL, AutoEncoderKLConfig},
    StableDiffusionConfig,
};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::Instant;

const SD15_VAE_SCALE: f64 = 0.18215;
const SDXL_VAE_SCALE: f64 = 0.13025;
const DDPM_TIMESTEPS: usize = 1000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VideoTrainTarget {
    MotionLora,
    JointLora,
    TemporalAdapter,
}

impl VideoTrainTarget {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "motion-lora" | "motion_lora" | "motion" => Ok(Self::MotionLora),
            "joint-lora" | "joint_lora" | "joint" => Ok(Self::JointLora),
            "temporal-adapter" | "temporal_adapter" | "temporal" | "full-motion" => {
                Ok(Self::TemporalAdapter)
            }
            other => Err(format!(
                "Unsupported --video-train-target '{other}'; expected motion-lora, joint-lora, or temporal-adapter"
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::MotionLora => "motion-lora",
            Self::JointLora => "joint-lora",
            Self::TemporalAdapter => "temporal-adapter",
        }
    }
}

#[derive(Debug, Clone)]
pub struct VideoLoraConfig {
    pub model_path: PathBuf,
    pub motion_module_path: Option<PathBuf>,
    pub video_dir: PathBuf,
    pub output_path: PathBuf,
    pub train_target: VideoTrainTarget,
    pub default_caption: String,
    pub resolution: usize,
    pub num_frames: usize,
    pub frame_stride: usize,
    pub fps: u32,
    pub noise_offset_alpha: f64,
    pub micro_batches: usize,
    pub steps: usize,
    pub learning_rate: f64,
    pub grad_clip_norm: f64,
    pub warmup_steps: usize,
    pub rank: usize,
    pub alpha: f32,
    pub min_snr_gamma: Option<f64>,
    pub caption_dropout: f64,
    pub random_flip: bool,
    pub aspect_bucketing: bool,
    pub base_storage_f16: bool,
    pub resume_lora: Option<PathBuf>,
    pub preview_interval: usize,
    pub preview_prompt: Option<String>,
    pub preview_dir: Option<PathBuf>,
    pub prefer_cuda_sdxl: bool,
    pub seed: u64,
    pub cancel_flag: Option<Arc<AtomicBool>>,
}

impl Default for VideoLoraConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::from("models/CyberRealistic_FINAL_FP16.safetensors"),
            motion_module_path: None,
            video_dir: PathBuf::from("data/videos"),
            output_path: PathBuf::from("models/trained_video_motion_lora.safetensors"),
            train_target: VideoTrainTarget::MotionLora,
            default_caption: "cinematic motion video".to_string(),
            resolution: 256,
            num_frames: 8,
            frame_stride: 2,
            fps: 8,
            noise_offset_alpha: 1.0,
            micro_batches: 1,
            steps: 200,
            learning_rate: 1e-4,
            grad_clip_norm: 1.0,
            warmup_steps: 0,
            rank: 8,
            alpha: 8.0,
            min_snr_gamma: Some(5.0),
            caption_dropout: 0.0,
            random_flip: false,
            aspect_bucketing: true,
            base_storage_f16: true,
            resume_lora: None,
            preview_interval: 0,
            preview_prompt: None,
            preview_dir: None,
            prefer_cuda_sdxl: false,
            seed: 42,
            cancel_flag: None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum VideoLoraEvent {
    Stage {
        status: String,
    },
    DatasetLoaded {
        clip_count: usize,
        num_frames: usize,
    },
    Step {
        step: usize,
        total_steps: usize,
        loss: f32,
        lr: f64,
        step_ms: f64,
        grad_norm: f64,
    },
    Preview {
        step: usize,
        gif_path: PathBuf,
        gif_bytes: Vec<u8>,
        first_frame_png: Vec<u8>,
    },
    Saved {
        output_path: PathBuf,
        tensor_count: usize,
    },
}

#[derive(Debug, Clone)]
pub struct VideoLoraSummary {
    pub output_path: PathBuf,
    pub clip_count: usize,
    pub num_frames: usize,
    pub steps_completed: usize,
    pub final_loss: f32,
    pub trainable_tensors: usize,
    pub train_target: VideoTrainTarget,
    pub device_label: String,
}

#[derive(Debug)]
enum DiffLinear {
    Frozen {
        weight: Tensor,
        bias: Option<Tensor>,
    },
    Lora(LoraLinear),
    FullVar {
        weight: Var,
        bias: Option<Var>,
    },
}

impl DiffLinear {
    fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        match self {
            Self::Lora(l) => l.forward(xs),
            Self::Frozen { weight, bias } => linear_2d_nd(xs, weight, bias.as_ref()),
            Self::FullVar { weight, bias } => {
                let b_t = bias.as_ref().map(|v| v.as_tensor());
                linear_2d_nd(xs, weight.as_tensor(), b_t)
            }
        }
    }
}

fn linear_2d_nd(xs: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> CandleResult<Tensor> {
    let dims = xs.dims().to_vec();
    let Some((&in_dim, leading)) = dims.split_last() else {
        return Err(candle::Error::Msg("Scalar input to linear_2d_nd".into()));
    };
    let rows: usize = leading.iter().product();
    let xs_2d = xs.contiguous()?.reshape((rows, in_dim))?;
    let w = if weight.dtype() != xs_2d.dtype() {
        weight.to_dtype(xs_2d.dtype())?
    } else {
        weight.clone()
    };
    let out_dim = w.dim(0)?;
    let mut out = xs_2d.matmul(&w.t()?)?;
    if let Some(b) = bias {
        let bc = if b.dtype() != out.dtype() {
            b.to_dtype(out.dtype())?
        } else {
            b.clone()
        };
        out = out.broadcast_add(&bc)?;
    }
    let mut out_dims = leading.to_vec();
    out_dims.push(out_dim);
    out.reshape(out_dims)
}

#[derive(Clone)]
struct VideoBuildCtx {
    spatial_weights: Arc<HashMap<String, Tensor>>,
    motion_weights: Arc<HashMap<String, Tensor>>,
    varmap: VarMap,
    target: VideoTrainTarget,
    rank: usize,
    alpha: f32,
    base_storage_dtype: DType,
    seed: u64,
    lora_handles: Arc<Mutex<Vec<LoraHandle>>>,
    full_vars: Arc<Mutex<Vec<(String, Var)>>>,
}

impl VideoBuildCtx {
    fn register_full_var(&self, key: &str, t: &Tensor) -> Result<Var, String> {
        let f32_t = t.to_dtype(DType::F32).map_err(|e| e.to_string())?;
        let var = Var::from_tensor(&f32_t).map_err(|e| e.to_string())?;
        self.varmap
            .data()
            .lock()
            .map_err(|e| e.to_string())?
            .insert(key.to_string(), var.clone());
        self.full_vars
            .lock()
            .map_err(|e| e.to_string())?
            .push((key.to_string(), var.clone()));
        Ok(var)
    }

    fn build_spatial_linear(&self, prefix: &str, offset: u64) -> Result<DiffLinear, String> {
        let w_key = format!("{prefix}.weight");
        let raw_w = self
            .spatial_weights
            .get(&w_key)
            .ok_or_else(|| format!("Missing spatial weight {w_key}"))?;
        let base_w = if raw_w.dtype() != self.base_storage_dtype {
            raw_w
                .to_dtype(self.base_storage_dtype)
                .map_err(|e| e.to_string())?
        } else {
            raw_w.clone()
        };
        let raw_b = self.spatial_weights.get(&format!("{prefix}.bias"));
        if self.target == VideoTrainTarget::JointLora {
            let base_b = match raw_b {
                Some(b) => Some(b.to_dtype(DType::F32).map_err(|e| e.to_string())?),
                None => None,
            };
            let kohya = unet_key_to_kohya_base(&w_key);
            let seed = self
                .seed
                .wrapping_add(offset.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let lora = LoraLinear::new(
                base_w,
                base_b,
                self.rank,
                self.alpha,
                kohya.clone(),
                &self.varmap,
                seed,
            )?;
            self.lora_handles
                .lock()
                .map_err(|e| e.to_string())?
                .push(LoraHandle {
                    unet_key: w_key,
                    kohya_base: kohya,
                    down: lora.lora_down().clone(),
                    up: lora.lora_up().clone(),
                });
            Ok(DiffLinear::Lora(lora))
        } else {
            let bias = match raw_b {
                Some(b) => Some(
                    b.to_dtype(self.base_storage_dtype)
                        .map_err(|e| e.to_string())?
                        .detach(),
                ),
                None => None,
            };
            Ok(DiffLinear::Frozen {
                weight: base_w.detach(),
                bias,
            })
        }
    }

    fn build_motion_linear(&self, prefix: &str, offset: u64) -> Result<DiffLinear, String> {
        let w_key = format!("{prefix}.weight");
        let raw_w = self
            .motion_weights
            .get(&w_key)
            .ok_or_else(|| format!("Missing motion weight {w_key}"))?;
        let w_2d = if raw_w.rank() == 4 {
            let (oc, ic, _, _) = raw_w.dims4().map_err(|e| e.to_string())?;
            raw_w.reshape((oc, ic)).map_err(|e| e.to_string())?
        } else {
            raw_w.clone()
        };
        let b_key = format!("{prefix}.bias");
        let raw_b = self.motion_weights.get(&b_key);

        match self.target {
            VideoTrainTarget::MotionLora | VideoTrainTarget::JointLora => {
                let base_w = if w_2d.dtype() != self.base_storage_dtype {
                    w_2d.to_dtype(self.base_storage_dtype)
                        .map_err(|e| e.to_string())?
                } else {
                    w_2d
                };
                let base_b = match raw_b {
                    Some(b) => Some(b.to_dtype(DType::F32).map_err(|e| e.to_string())?),
                    None => None,
                };
                let kohya = motion_key_to_kohya_base(&w_key);
                let seed = self
                    .seed
                    .wrapping_add(10_000 + offset.wrapping_mul(0xBF58_476D_1CE4_E5B9));
                let lora = LoraLinear::new(
                    base_w,
                    base_b,
                    self.rank,
                    self.alpha,
                    kohya.clone(),
                    &self.varmap,
                    seed,
                )?;
                self.lora_handles
                    .lock()
                    .map_err(|e| e.to_string())?
                    .push(LoraHandle {
                        unet_key: w_key,
                        kohya_base: kohya,
                        down: lora.lora_down().clone(),
                        up: lora.lora_up().clone(),
                    });
                Ok(DiffLinear::Lora(lora))
            }
            VideoTrainTarget::TemporalAdapter => {
                let w_var = self.register_full_var(&w_key, &w_2d)?;
                let b_var = match raw_b {
                    Some(b) => Some(self.register_full_var(&b_key, b)?),
                    None => None,
                };
                Ok(DiffLinear::FullVar {
                    weight: w_var,
                    bias: b_var,
                })
            }
        }
    }
}

#[derive(Debug)]
struct DiffCrossAttention {
    to_q: DiffLinear,
    to_k: DiffLinear,
    to_v: DiffLinear,
    to_out: DiffLinear,
    heads: usize,
    scale: f64,
}

impl DiffCrossAttention {
    fn new(
        ctx: &VideoBuildCtx,
        prefix: &str,
        heads: usize,
        d_head: usize,
        base_off: u64,
    ) -> Result<Self, String> {
        Ok(Self {
            to_q: ctx.build_spatial_linear(&format!("{prefix}.to_q"), base_off)?,
            to_k: ctx.build_spatial_linear(&format!("{prefix}.to_k"), base_off + 1)?,
            to_v: ctx.build_spatial_linear(&format!("{prefix}.to_v"), base_off + 2)?,
            to_out: ctx.build_spatial_linear(&format!("{prefix}.to_out.0"), base_off + 3)?,
            heads,
            scale: 1.0 / (d_head as f64).sqrt(),
        })
    }

    fn forward(&self, xs: &Tensor, context: Option<&Tensor>) -> CandleResult<Tensor> {
        let (b, seq_q, _) = xs.dims3()?;
        let ctx_t = context.unwrap_or(xs);
        let (_, seq_k, _) = ctx_t.dims3()?;
        let in_dtype = xs.dtype();

        let q = self.to_q.forward(xs)?;
        let k = self.to_k.forward(ctx_t)?;
        let v = self.to_v.forward(ctx_t)?;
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

        let total_bh = b * self.heads;
        let slice_bh = 32usize;
        let attended = if total_bh <= slice_bh {
            let sc = q.matmul(&(k.t()? * self.scale)?)?;
            nn::ops::softmax_last_dim(&sc)?.matmul(&v)?
        } else {
            let mut parts = Vec::with_capacity(total_bh.div_ceil(slice_bh));
            let mut start = 0;
            while start < total_bh {
                let len = (total_bh - start).min(slice_bh);
                let sc = q
                    .narrow(0, start, len)?
                    .matmul(&(k.narrow(0, start, len)?.t()? * self.scale)?)?;
                parts.push(nn::ops::softmax_last_dim(&sc)?.matmul(&v.narrow(0, start, len)?)?);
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
struct FrozenGeGluFfn {
    proj: nn::Linear,
    out: nn::Linear,
}

impl FrozenGeGluFfn {
    fn new(vs: VarBuilder, dim: usize) -> CandleResult<Self> {
        let inner = dim * 4;
        let net = vs.pp("net");
        Ok(Self {
            proj: nn::linear(dim, inner * 2, net.pp("0").pp("proj"))?,
            out: nn::linear(inner, dim, net.pp("2"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let chunks = self.proj.forward(xs)?.chunk(2, D::Minus1)?;
        match chunks.as_slice() {
            [a, b] => self.out.forward(&(a * b.gelu()?)?),
            _ => Err(candle::Error::Msg("FrozenGeGluFfn chunk failed".into())),
        }
    }
}

#[derive(Debug)]
struct DiffSpatialTransformerBlock {
    attn1: DiffCrossAttention,
    ff: FrozenGeGluFfn,
    attn2: DiffCrossAttention,
    norm1: nn::LayerNorm,
    norm2: nn::LayerNorm,
    norm3: nn::LayerNorm,
}

#[derive(Debug)]
enum SpatialProj {
    Conv2d(nn::Conv2d),
    Linear(nn::Linear),
}

#[derive(Debug)]
struct DiffSpatialTransformer {
    norm: nn::GroupNorm,
    proj_in: SpatialProj,
    blocks: Vec<DiffSpatialTransformerBlock>,
    proj_out: SpatialProj,
}

impl DiffSpatialTransformer {
    #[allow(clippy::too_many_arguments)]
    fn new(
        vs: VarBuilder,
        ctx: &VideoBuildCtx,
        prefix: &str,
        in_channels: usize,
        heads: usize,
        d_head: usize,
        depth: usize,
        num_groups: usize,
        use_linear: bool,
        off: &mut u64,
    ) -> Result<Self, String> {
        let inner = heads * d_head;
        let norm = nn::group_norm(num_groups, in_channels, 1e-6, vs.pp("norm"))
            .map_err(|e| format!("{prefix}.norm: {e}"))?;
        let proj_in = if use_linear {
            SpatialProj::Linear(
                nn::linear(in_channels, inner, vs.pp("proj_in"))
                    .map_err(|e| format!("{prefix}.proj_in: {e}"))?,
            )
        } else {
            SpatialProj::Conv2d(
                nn::conv2d(in_channels, inner, 1, Default::default(), vs.pp("proj_in"))
                    .map_err(|e| format!("{prefix}.proj_in: {e}"))?,
            )
        };
        let vs_tb = vs.pp("transformer_blocks");
        let mut blocks = Vec::with_capacity(depth);
        for i in 0..depth {
            let bp = format!("{prefix}.transformer_blocks.{i}");
            let vs_i = vs_tb.pp(i.to_string());
            let attn1 = DiffCrossAttention::new(ctx, &format!("{bp}.attn1"), heads, d_head, *off)?;
            *off += 4;
            let attn2 = DiffCrossAttention::new(ctx, &format!("{bp}.attn2"), heads, d_head, *off)?;
            *off += 4;
            let ff =
                FrozenGeGluFfn::new(vs_i.pp("ff"), inner).map_err(|e| format!("{bp}.ff: {e}"))?;
            let norm1 = nn::layer_norm(inner, 1e-5, vs_i.pp("norm1"))
                .map_err(|e| format!("{bp}.norm1: {e}"))?;
            let norm2 = nn::layer_norm(inner, 1e-5, vs_i.pp("norm2"))
                .map_err(|e| format!("{bp}.norm2: {e}"))?;
            let norm3 = nn::layer_norm(inner, 1e-5, vs_i.pp("norm3"))
                .map_err(|e| format!("{bp}.norm3: {e}"))?;
            blocks.push(DiffSpatialTransformerBlock {
                attn1,
                ff,
                attn2,
                norm1,
                norm2,
                norm3,
            });
        }
        let proj_out = if use_linear {
            SpatialProj::Linear(
                nn::linear(inner, in_channels, vs.pp("proj_out"))
                    .map_err(|e| format!("{prefix}.proj_out: {e}"))?,
            )
        } else {
            SpatialProj::Conv2d(
                nn::conv2d(inner, in_channels, 1, Default::default(), vs.pp("proj_out"))
                    .map_err(|e| format!("{prefix}.proj_out: {e}"))?,
            )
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
                let px = p.forward(&xs)?;
                let ic = px.dim(1)?;
                let flat = px
                    .transpose(1, 2)?
                    .t()?
                    .contiguous()?
                    .reshape((b, h * w, ic))?;
                (ic, flat)
            }
            SpatialProj::Linear(p) => {
                let ic = xs.dim(1)?;
                let flat = xs
                    .transpose(1, 2)?
                    .t()?
                    .contiguous()?
                    .reshape((b, h * w, ic))?;
                let px = p.forward(&flat)?;
                let oc = px.dim(2)?;
                (oc, px)
            }
        };
        for blk in &self.blocks {
            let h1 = (blk.attn1.forward(&blk.norm1.forward(&hidden)?, None)? + &hidden)?;
            let h2 = (blk.attn2.forward(&blk.norm2.forward(&h1)?, Some(context))? + h1)?;
            hidden = (blk.ff.forward(&blk.norm3.forward(&h2)?)? + h2)?;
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
                let px = p.forward(&hidden)?;
                let oc = px.dim(2)?;
                px.contiguous()?
                    .reshape((b, h, w, oc))?
                    .t()?
                    .transpose(1, 2)?
            }
        };
        out + residual
    }
}

/// Differentiable 1D Temporal Self-Attention with `LoraLinear` or full `Var` projections.
#[derive(Debug)]
struct DiffTemporalSelfAttn {
    to_q: DiffLinear,
    to_k: DiffLinear,
    to_v: DiffLinear,
    to_out: DiffLinear,
    pos_pe: Option<Tensor>,
    heads: usize,
    scale: f64,
    temporal_slice_size: usize,
}

impl DiffTemporalSelfAttn {
    fn new(
        ctx: &VideoBuildCtx,
        prefix: &str,
        channels: usize,
        heads: usize,
        temporal_slice_size: usize,
        off: &mut u64,
    ) -> Result<Self, String> {
        let pe1 = format!("{prefix}.pos_encoder.pe");
        let pe2 = format!("{prefix}.processor.pos_encoder.pe");
        let pos_pe = ctx
            .motion_weights
            .get(&pe1)
            .or_else(|| ctx.motion_weights.get(&pe2))
            .cloned();
        let to_q = ctx.build_motion_linear(&format!("{prefix}.to_q"), *off)?;
        let to_k = ctx.build_motion_linear(&format!("{prefix}.to_k"), *off + 1)?;
        let to_v = ctx.build_motion_linear(&format!("{prefix}.to_v"), *off + 2)?;
        let to_out = ctx.build_motion_linear(&format!("{prefix}.to_out.0"), *off + 3)?;
        *off += 4;
        let d_head = (channels / heads.max(1)).max(1);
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
        let (bs, frames, dim) = xs.dims3()?;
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
            .reshape((bs, frames, self.heads, d_head))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bs * self.heads, frames, d_head))?
            .to_dtype(DType::F32)?;
        let k = k
            .reshape((bs, frames, self.heads, d_head))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bs * self.heads, frames, d_head))?
            .to_dtype(DType::F32)?;
        let v = v
            .reshape((bs, frames, self.heads, d_head))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bs * self.heads, frames, d_head))?
            .to_dtype(DType::F32)?;

        let scores = q.matmul(&(k.t()? * self.scale)?)?;
        let probs = nn::ops::softmax_last_dim(&scores)?;
        let attended = probs
            .matmul(&v)?
            .to_dtype(in_dtype)?
            .reshape((bs, self.heads, frames, d_head))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bs, frames, dim))?;
        self.to_out.forward(&attended)
    }

    fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let total = xs.dim(0)?;
        if total <= self.temporal_slice_size {
            return self.run_chunk(xs);
        }
        let mut chunks = Vec::with_capacity(total.div_ceil(self.temporal_slice_size));
        let mut start = 0;
        while start < total {
            let len = (total - start).min(self.temporal_slice_size);
            chunks.push(self.run_chunk(&xs.narrow(0, start, len)?)?);
            start += len;
        }
        Tensor::cat(&chunks, 0)
    }
}

#[derive(Debug)]
struct DiffTemporalFfn {
    proj: DiffLinear,
    out: DiffLinear,
}

impl DiffTemporalFfn {
    fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let chunks = self.proj.forward(xs)?.chunk(2, D::Minus1)?;
        match chunks.as_slice() {
            [a, b] => self.out.forward(&(a * b.gelu()?)?),
            _ => Err(candle::Error::Msg("DiffTemporalFfn chunk failed".into())),
        }
    }
}

/// Differentiable `VanillaTemporalModule` supporting `MotionLora`, `JointLora`, and `TemporalAdapter`.
#[derive(Debug)]
pub struct LoraTemporalModule {
    norm: nn::GroupNorm,
    proj_in: DiffLinear,
    attn_blocks: Vec<DiffTemporalSelfAttn>,
    attn_norms: Vec<nn::LayerNorm>,
    ff_norm: nn::LayerNorm,
    ff: DiffTemporalFfn,
    proj_out: DiffLinear,
}

impl LoraTemporalModule {
    fn build(
        vs_motion_frozen: &VarBuilder,
        ctx: &VideoBuildCtx,
        prefix: &str,
        channels: usize,
        heads: usize,
        temporal_slice_size: usize,
        off: &mut u64,
    ) -> Result<Self, String> {
        let tt = format!("{prefix}.temporal_transformer");
        let vs_tt = vs_motion_frozen.pp(&tt);
        let norm = nn::group_norm(32, channels, 1e-6, vs_tt.pp("norm"))
            .map_err(|e| format!("{tt}.norm: {e}"))?;
        let proj_in = ctx.build_motion_linear(&format!("{tt}.proj_in"), *off)?;
        *off += 1;

        let tb = format!("{tt}.transformer_blocks.0");
        let vs_tb = vs_tt.pp("transformer_blocks").pp("0");
        let mut num_ab = 0usize;
        while ctx
            .motion_weights
            .contains_key(&format!("{tb}.attention_blocks.{num_ab}.to_q.weight"))
        {
            num_ab += 1;
        }
        let num_ab = num_ab.max(1);

        let mut attn_blocks = Vec::with_capacity(num_ab);
        let mut attn_norms = Vec::with_capacity(num_ab);
        for ab in 0..num_ab {
            let ab_prefix = format!("{tb}.attention_blocks.{ab}");
            attn_blocks.push(DiffTemporalSelfAttn::new(
                ctx,
                &ab_prefix,
                channels,
                heads,
                temporal_slice_size,
                off,
            )?);
            attn_norms.push(
                nn::layer_norm(channels, 1e-5, vs_tb.pp("norms").pp(ab.to_string()))
                    .map_err(|e| format!("{tb}.norms.{ab}: {e}"))?,
            );
        }
        let ff_norm = nn::layer_norm(channels, 1e-5, vs_tb.pp("ff_norm"))
            .map_err(|e| format!("{tb}.ff_norm: {e}"))?;

        let ff = if ctx.target == VideoTrainTarget::TemporalAdapter {
            let proj = ctx.build_motion_linear(&format!("{tb}.ff.net.0.proj"), *off)?;
            let out = ctx.build_motion_linear(&format!("{tb}.ff.net.2"), *off + 1)?;
            *off += 2;
            DiffTemporalFfn { proj, out }
        } else {
            // Keep FFN frozen in MotionLora / JointLora modes to save VRAM
            let p_w = ctx
                .motion_weights
                .get(&format!("{tb}.ff.net.0.proj.weight"))
                .ok_or_else(|| format!("Missing {tb}.ff.net.0.proj.weight"))?
                .to_dtype(ctx.base_storage_dtype)
                .map_err(|e| e.to_string())?
                .detach();
            let p_b = match ctx.motion_weights.get(&format!("{tb}.ff.net.0.proj.bias")) {
                Some(b) => Some(
                    b.to_dtype(ctx.base_storage_dtype)
                        .map_err(|e| e.to_string())?
                        .detach(),
                ),
                None => None,
            };
            let o_w = ctx
                .motion_weights
                .get(&format!("{tb}.ff.net.2.weight"))
                .ok_or_else(|| format!("Missing {tb}.ff.net.2.weight"))?
                .to_dtype(ctx.base_storage_dtype)
                .map_err(|e| e.to_string())?
                .detach();
            let o_b = match ctx.motion_weights.get(&format!("{tb}.ff.net.2.bias")) {
                Some(b) => Some(
                    b.to_dtype(ctx.base_storage_dtype)
                        .map_err(|e| e.to_string())?
                        .detach(),
                ),
                None => None,
            };
            DiffTemporalFfn {
                proj: DiffLinear::Frozen {
                    weight: p_w,
                    bias: p_b,
                },
                out: DiffLinear::Frozen {
                    weight: o_w,
                    bias: o_b,
                },
            }
        };

        let proj_out = ctx.build_motion_linear(&format!("{tt}.proj_out"), *off)?;
        *off += 1;

        Ok(Self {
            norm,
            proj_in,
            attn_blocks,
            attn_norms,
            ff_norm,
            ff,
            proj_out,
        })
    }

    pub fn forward(&self, xs: &Tensor, num_frames: usize) -> CandleResult<Tensor> {
        if num_frames <= 1 {
            return Ok(xs.clone());
        }
        let residual = xs;
        let normed = self.norm.forward(xs)?;
        let (folded, batch, height, width) = fold_spatial_to_temporal(&normed, num_frames)?;
        let mut hidden = self.proj_in.forward(&folded)?;
        for (attn, norm) in self.attn_blocks.iter().zip(self.attn_norms.iter()) {
            let n_xs = norm.forward(&hidden)?;
            hidden = (attn.forward(&n_xs)? + &hidden)?;
        }
        hidden = (self.ff.forward(&self.ff_norm.forward(&hidden)?)? + hidden)?;
        let projected = self.proj_out.forward(&hidden)?;
        let unfolded = unfold_temporal_to_spatial(&projected, batch, num_frames, height, width)?;
        residual + unfolded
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
struct DiffDownBlock {
    resnets: Vec<ResnetBlock2D>,
    attentions: Vec<Option<DiffSpatialTransformer>>,
    motions: Vec<LoraTemporalModule>,
    downsampler: Option<Downsample2D>,
}

#[derive(Debug)]
struct DiffMidBlock {
    resnet0: ResnetBlock2D,
    attn: DiffSpatialTransformer,
    motion: LoraTemporalModule,
    resnet1: ResnetBlock2D,
}

#[derive(Debug)]
struct DiffUpBlock {
    resnets: Vec<ResnetBlock2D>,
    attentions: Vec<Option<DiffSpatialTransformer>>,
    motions: Vec<LoraTemporalModule>,
    upsampler: Option<Upsample2D>,
}

/// Persistent differentiable Spatiotemporal UNet built once prior to the training loop.
#[derive(Debug)]
pub struct LoraSpatiotemporalUNet {
    conv_in: nn::Conv2d,
    time_proj: Timesteps,
    time_embedding: TimestepEmbedding,
    add_time_proj: Option<Timesteps>,
    add_embedding: Option<TimestepEmbedding>,
    down_blocks: Vec<DiffDownBlock>,
    mid_block: DiffMidBlock,
    up_blocks: Vec<DiffUpBlock>,
    conv_norm_out: nn::GroupNorm,
    conv_out: nn::Conv2d,
    config: UNet2DConditionModelConfig,
    target: VideoTrainTarget,
    lora_handles: Vec<LoraHandle>,
    full_vars: Vec<(String, Var)>,
    frozen_motion_extras: HashMap<String, Tensor>,
}

impl LoraSpatiotemporalUNet {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        spatial_weights: HashMap<String, Tensor>,
        motion_weights_opt: Option<HashMap<String, Tensor>>,
        config: UNet2DConditionModelConfig,
        target: VideoTrainTarget,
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
            .ok_or_else(|| "UNet config requires blocks".to_string())?;
        let last_block = config
            .blocks
            .last()
            .ok_or_else(|| "UNet config requires blocks".to_string())?;
        let n_blocks = config.blocks.len();
        let b_channels = first_block.out_channels;
        let bl_channels = last_block.out_channels;
        let time_embed_dim = b_channels * 4;
        let has_add_embedding = spatial_weights.contains_key("add_embedding.linear_1.weight");

        // Build complete motion weight dictionary (seeding missing temporal blocks deterministically with zero proj_out)
        let mut motion_raw = motion_weights_opt.unwrap_or_default();
        let mut seed_idx = 500u64;
        for (b_idx, blk) in config.blocks.iter().enumerate() {
            for i in 0..config.layers_per_block {
                let p = format!("down_blocks.{b_idx}.motion_modules.{i}");
                if !motion_raw.contains_key(&format!("{p}.temporal_transformer.norm.weight")) {
                    motion_raw.extend(build_zero_init_temporal_tensors(
                        &p,
                        blk.out_channels,
                        2,
                        seed.wrapping_add(seed_idx),
                        DType::F32,
                        device,
                    )?);
                }
                seed_idx += 1;
            }
        }
        if !motion_raw.contains_key("mid_block.motion_modules.0.temporal_transformer.norm.weight") {
            motion_raw.extend(build_zero_init_temporal_tensors(
                "mid_block.motion_modules.0",
                bl_channels,
                2,
                seed.wrapping_add(seed_idx),
                DType::F32,
                device,
            )?);
        }
        seed_idx += 1;
        for b_idx in 0..n_blocks {
            let blk = config.blocks[n_blocks - 1 - b_idx];
            for i in 0..(config.layers_per_block + 1) {
                let p = format!("up_blocks.{b_idx}.motion_modules.{i}");
                if !motion_raw.contains_key(&format!("{p}.temporal_transformer.norm.weight")) {
                    motion_raw.extend(build_zero_init_temporal_tensors(
                        &p,
                        blk.out_channels,
                        2,
                        seed.wrapping_add(seed_idx),
                        DType::F32,
                        device,
                    )?);
                }
                seed_idx += 1;
            }
        }

        let mut frozen_spatial = HashMap::with_capacity(spatial_weights.len());
        let mut raw_spatial = HashMap::with_capacity(spatial_weights.len());
        for (k, t) in spatial_weights {
            let det = t.detach();
            let casted = if det.dtype() != base_storage_dtype {
                det.to_dtype(base_storage_dtype)
                    .map_err(|e| e.to_string())?
            } else {
                det.clone()
            };
            frozen_spatial.insert(k.clone(), casted);
            raw_spatial.insert(k, det);
        }

        let mut frozen_motion = HashMap::with_capacity(motion_raw.len());
        let mut raw_motion = HashMap::with_capacity(motion_raw.len());
        let mut frozen_motion_extras = HashMap::new();
        for (k, t) in motion_raw {
            let det = t.detach();
            let casted = if det.dtype() != base_storage_dtype {
                det.to_dtype(base_storage_dtype)
                    .map_err(|e| e.to_string())?
            } else {
                det.clone()
            };
            if k.contains(".norm.") || k.contains(".norms.") || k.contains(".ff_norm.") {
                if let Ok(cpu_f32) = det
                    .to_dtype(DType::F32)
                    .and_then(|x| x.to_device(&Device::Cpu))
                {
                    frozen_motion_extras.insert(k.clone(), cpu_f32);
                }
            }
            frozen_motion.insert(k.clone(), casted);
            raw_motion.insert(k, det);
        }

        let vs = VarBuilder::from_tensors(frozen_spatial, base_storage_dtype, device);
        let vs_motion = VarBuilder::from_tensors(frozen_motion, base_storage_dtype, device);
        let ctx = VideoBuildCtx {
            spatial_weights: Arc::new(raw_spatial),
            motion_weights: Arc::new(raw_motion),
            varmap: varmap.clone(),
            target,
            rank,
            alpha,
            base_storage_dtype,
            seed,
            lora_handles: Arc::new(Mutex::new(Vec::new())),
            full_vars: Arc::new(Mutex::new(Vec::new())),
        };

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

        let mut off = 0u64;
        let vs_db = vs.pp("down_blocks");
        let mut down_blocks = Vec::with_capacity(n_blocks);
        for (b_idx, &blk) in config.blocks.iter().enumerate() {
            let in_c = if b_idx > 0 {
                config.blocks[b_idx - 1].out_channels
            } else {
                b_channels
            };
            let vs_b = vs_db.pp(b_idx.to_string());
            let r_cfg = ResnetBlock2DConfig {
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
                    ResnetBlock2D::new(vs_b.pp("resnets").pp(i.to_string()), ic, r_cfg)
                        .map_err(|e| format!("down_blocks.{b_idx}.resnets.{i}: {e}"))?,
                );
                if let Some(depth) = blk.use_cross_attn {
                    let nh = blk.attention_head_dim;
                    attentions.push(Some(DiffSpatialTransformer::new(
                        vs_b.pp("attentions").pp(i.to_string()),
                        &ctx,
                        &format!("down_blocks.{b_idx}.attentions.{i}"),
                        blk.out_channels,
                        nh,
                        blk.out_channels / nh,
                        depth,
                        config.norm_num_groups,
                        config.use_linear_projection,
                        &mut off,
                    )?));
                } else {
                    attentions.push(None);
                }
                motions.push(LoraTemporalModule::build(
                    &vs_motion,
                    &ctx,
                    &format!("down_blocks.{b_idx}.motion_modules.{i}"),
                    blk.out_channels,
                    8,
                    DEFAULT_TEMPORAL_SLICE_SIZE,
                    &mut off,
                )?);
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
            down_blocks.push(DiffDownBlock {
                resnets,
                attentions,
                motions,
                downsampler,
            });
        }

        let mid_r_cfg = ResnetBlock2DConfig {
            eps: config.norm_eps,
            groups: config.norm_num_groups,
            output_scale_factor: config.mid_block_scale_factor,
            temb_channels: Some(time_embed_dim),
            ..Default::default()
        };
        let vs_mid = vs.pp("mid_block");
        let mid_nh = last_block.attention_head_dim;
        let mid_depth = last_block.use_cross_attn.unwrap_or(1);
        let mid_block = DiffMidBlock {
            resnet0: ResnetBlock2D::new(vs_mid.pp("resnets").pp("0"), bl_channels, mid_r_cfg)
                .map_err(|e| format!("mid_block.resnets.0: {e}"))?,
            attn: DiffSpatialTransformer::new(
                vs_mid.pp("attentions").pp("0"),
                &ctx,
                "mid_block.attentions.0",
                bl_channels,
                mid_nh,
                bl_channels / mid_nh,
                mid_depth,
                config.norm_num_groups,
                config.use_linear_projection,
                &mut off,
            )?,
            motion: LoraTemporalModule::build(
                &vs_motion,
                &ctx,
                "mid_block.motion_modules.0",
                bl_channels,
                8,
                DEFAULT_TEMPORAL_SLICE_SIZE,
                &mut off,
            )?,
            resnet1: ResnetBlock2D::new(vs_mid.pp("resnets").pp("1"), bl_channels, mid_r_cfg)
                .map_err(|e| format!("mid_block.resnets.1: {e}"))?,
        };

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
            let r_cfg = ResnetBlock2DConfig {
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
                    ResnetBlock2D::new(vs_b.pp("resnets").pp(i.to_string()), r_in + skip_c, r_cfg)
                        .map_err(|e| format!("up_blocks.{b_idx}.resnets.{i}: {e}"))?,
                );
                if let Some(depth) = blk.use_cross_attn {
                    let nh = blk.attention_head_dim;
                    attentions.push(Some(DiffSpatialTransformer::new(
                        vs_b.pp("attentions").pp(i.to_string()),
                        &ctx,
                        &format!("up_blocks.{b_idx}.attentions.{i}"),
                        blk.out_channels,
                        nh,
                        blk.out_channels / nh,
                        depth,
                        config.norm_num_groups,
                        config.use_linear_projection,
                        &mut off,
                    )?));
                } else {
                    attentions.push(None);
                }
                motions.push(LoraTemporalModule::build(
                    &vs_motion,
                    &ctx,
                    &format!("up_blocks.{b_idx}.motion_modules.{i}"),
                    blk.out_channels,
                    8,
                    DEFAULT_TEMPORAL_SLICE_SIZE,
                    &mut off,
                )?);
            }
            let upsampler = if b_idx < n_blocks - 1 {
                Some(
                    Upsample2D::new(vs_b.pp("upsamplers").pp("0"), blk.out_channels)
                        .map_err(|e| format!("up_blocks.{b_idx}.upsampler: {e}"))?,
                )
            } else {
                None
            };
            up_blocks.push(DiffUpBlock {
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

        let mut lora_handles = ctx.lora_handles.lock().map_err(|e| e.to_string())?.clone();
        lora_handles.sort_by(|a, b| a.kohya_base.cmp(&b.kohya_base));
        let mut full_vars = ctx.full_vars.lock().map_err(|e| e.to_string())?.clone();
        full_vars.sort_by(|a, b| a.0.cmp(&b.0));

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
            target,
            lora_handles,
            full_vars,
            frozen_motion_extras,
        })
    }

    pub fn trainable_vars(&self) -> Vec<(String, Var)> {
        match self.target {
            VideoTrainTarget::MotionLora | VideoTrainTarget::JointLora => {
                let mut out = Vec::with_capacity(self.lora_handles.len() * 2);
                for h in &self.lora_handles {
                    out.push((format!("{}.lora_down.weight", h.kohya_base), h.down.clone()));
                    out.push((format!("{}.lora_up.weight", h.kohya_base), h.up.clone()));
                }
                out
            }
            VideoTrainTarget::TemporalAdapter => self.full_vars.clone(),
        }
    }

    pub fn export_safetensors(&self, alpha: f32) -> Result<HashMap<String, Tensor>, String> {
        match self.target {
            VideoTrainTarget::MotionLora | VideoTrainTarget::JointLora => {
                let mut map = HashMap::with_capacity(self.lora_handles.len() * 3);
                let alpha_t = Tensor::new(alpha, &Device::Cpu).map_err(|e| e.to_string())?;
                for h in &self.lora_handles {
                    map.insert(
                        format!("{}.lora_down.weight", h.kohya_base),
                        h.down
                            .as_tensor()
                            .to_dtype(DType::F32)
                            .and_then(|t| t.to_device(&Device::Cpu))
                            .map_err(|e| e.to_string())?,
                    );
                    map.insert(
                        format!("{}.lora_up.weight", h.kohya_base),
                        h.up.as_tensor()
                            .to_dtype(DType::F32)
                            .and_then(|t| t.to_device(&Device::Cpu))
                            .map_err(|e| e.to_string())?,
                    );
                    map.insert(format!("{}.alpha", h.kohya_base), alpha_t.clone());
                }
                Ok(map)
            }
            VideoTrainTarget::TemporalAdapter => {
                let mut map = self.frozen_motion_extras.clone();
                for (name, var) in &self.full_vars {
                    map.insert(
                        name.clone(),
                        var.as_tensor()
                            .to_dtype(DType::F32)
                            .and_then(|t| t.to_device(&Device::Cpu))
                            .map_err(|e| e.to_string())?,
                    );
                }
                Ok(map)
            }
        }
    }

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
                candle::Error::Msg("SDXL LoraSpatiotemporalUNet requires SDXL conditioning".into())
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
                xs = blk.motions[i].forward(&xs, num_frames)?;
                down_res.push(xs.clone());
            }
            if let Some(ref ds) = blk.downsampler {
                xs = ds.forward(&xs)?;
                down_res.push(xs.clone());
            }
        }

        xs = self.mid_block.resnet0.forward(&xs, Some(&emb))?;
        xs = self.mid_block.attn.forward(&xs, encoder_hidden_states)?;
        xs = self.mid_block.motion.forward(&xs, num_frames)?;
        xs = self.mid_block.resnet1.forward(&xs, Some(&emb))?;

        let mut upsample_size = None;
        for (b_idx, blk) in self.up_blocks.iter().enumerate() {
            let n_res = blk.resnets.len();
            if down_res.len() < n_res {
                return Err(candle::Error::Msg("UNet skip stack underflow".into()));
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
                xs = blk.motions[i].forward(&xs, num_frames)?;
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

struct CachedVideoEntry {
    /// `[F, 4, H/8, W/8]`
    latents: Tensor,
    flipped_latents: Option<Tensor>,
    /// `[F, 77, cross_dim]`
    text_emb: Tensor,
    /// `[F, pooled_dim]`
    pooled_emb: Option<Tensor>,
    /// `[F, 6]`
    time_ids: Option<Tensor>,
    bucket: (usize, usize),
}

#[derive(Serialize, Deserialize)]
struct VideoResumeMeta {
    step: usize,
    loss: f32,
    is_sdxl: bool,
    train_target: VideoTrainTarget,
    rank: usize,
    alpha: f32,
    num_frames: usize,
    resolution: usize,
    micro_batches: usize,
    dataset_sha256: String,
    base_model_sha256: String,
    weights_file: String,
    weights_sha256: String,
}

fn video_resume_sidecar_paths(output_path: &Path) -> (PathBuf, PathBuf) {
    let parent = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("video_lora");
    (
        parent.join(format!("{stem}.video_resume.json")),
        parent.join(format!("{stem}.video_resume.zbin")),
    )
}

fn save_video_resume_state(
    output_path: &Path,
    opt: &LoraAdamW,
    loss: f32,
    is_sdxl: bool,
    cfg: &VideoLoraConfig,
    resolution: usize,
    dataset_sha256: &str,
    base_model_sha256: &str,
) -> Result<(), String> {
    let (meta_path, bin_path) = video_resume_sidecar_paths(output_path);
    let map = opt.export_state_map()?;
    let bin_bytes = pack_weights_bin(&map);
    let weights_sha256 = format!("{:x}", Sha256::digest(&bin_bytes));
    write_file_atomic(&bin_path, &bin_bytes)?;

    let weights_file = bin_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("video_lora.video_resume.zbin")
        .to_string();
    let meta = VideoResumeMeta {
        step: opt.step_count(),
        loss,
        is_sdxl,
        train_target: cfg.train_target,
        rank: cfg.rank,
        alpha: cfg.alpha,
        num_frames: cfg.num_frames,
        resolution,
        micro_batches: cfg.micro_batches,
        dataset_sha256: dataset_sha256.to_string(),
        base_model_sha256: base_model_sha256.to_string(),
        weights_file,
        weights_sha256,
    };
    let json = serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?;
    write_file_atomic(&meta_path, json.as_bytes())
}

fn load_video_resume_state(
    resume_path: &Path,
    opt: &mut LoraAdamW,
    is_sdxl: bool,
    cfg: &VideoLoraConfig,
    resolution: usize,
    dataset_sha256: &str,
    base_model_sha256: &str,
) -> Result<(usize, f32), String> {
    let (meta_path, bin_fallback) =
        if resume_path.extension().and_then(|e| e.to_str()) == Some("json") {
            (
                resume_path.to_path_buf(),
                resume_path.with_extension("zbin"),
            )
        } else {
            video_resume_sidecar_paths(resume_path)
        };
    if !meta_path.is_file() {
        return Err(format!(
            "Video LoRA resume sidecar not found: {}",
            meta_path.display()
        ));
    }
    let meta_str = std::fs::read_to_string(&meta_path).map_err(|e| e.to_string())?;
    let meta: VideoResumeMeta = serde_json::from_str(&meta_str).map_err(|e| e.to_string())?;
    if meta.is_sdxl != is_sdxl
        || meta.train_target != cfg.train_target
        || meta.rank != cfg.rank
        || (meta.alpha - cfg.alpha).abs() > f32::EPSILON
        || meta.num_frames != cfg.num_frames
        || meta.resolution != resolution
        || meta.micro_batches != cfg.micro_batches
        || meta.dataset_sha256 != dataset_sha256
        || meta.base_model_sha256 != base_model_sha256
    {
        return Err(
            "Video LoRA resume provenance mismatch (dataset, base model, frames, target, or rank changed)"
                .into(),
        );
    }
    let bin_path = meta_path
        .parent()
        .map(|p| p.join(&meta.weights_file))
        .unwrap_or(bin_fallback);
    let bin_bytes = std::fs::read(&bin_path).map_err(|e| e.to_string())?;
    let actual_sha = format!("{:x}", Sha256::digest(&bin_bytes));
    if actual_sha != meta.weights_sha256 {
        return Err(format!(
            "Video resume binary SHA-256 mismatch on {}",
            bin_path.display()
        ));
    }
    let map = unpack_weights_bin(&bin_bytes);
    opt.import_state_map(meta.step, &map)?;
    Ok((meta.step, meta.loss))
}

fn repeat_1_to_frames(t: &Tensor, num_frames: usize) -> Result<Tensor, String> {
    let refs: Vec<&Tensor> = (0..num_frames).map(|_| t).collect();
    Tensor::cat(&refs, 0).map_err(|e| e.to_string())
}

/// Executes end-to-end Video / Motion LoRA or Temporal Adapter training on real video clips.
pub fn train_video_lora<F>(
    config: &VideoLoraConfig,
    mut on_event: F,
) -> Result<VideoLoraSummary, String>
where
    F: FnMut(VideoLoraEvent),
{
    if config.steps == 0 {
        return Err("Training steps must be >= 1".into());
    }
    if config.num_frames < 2 || config.num_frames > 64 {
        return Err(format!(
            "num_frames must be in [2, 64] for video training, got {}",
            config.num_frames
        ));
    }
    if config.micro_batches == 0 || config.rank == 0 {
        return Err("micro_batches and rank must be >= 1".into());
    }
    if !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
        return Err("learning_rate must be finite and positive".into());
    }
    if !config.model_path.is_file() {
        return Err(format!(
            "Base diffusion checkpoint not found: {}",
            config.model_path.display()
        ));
    }
    if let Some(ref mm) = config.motion_module_path {
        if !mm.as_os_str().is_empty() && !mm.is_file() {
            return Err(format!(
                "Motion module checkpoint not found: {}",
                mm.display()
            ));
        }
    }

    let resolution = (config.resolution / 8).max(8) * 8;
    let num_frames = config.num_frames;
    let samples = collect_video_samples(&config.video_dir, &config.default_caption)?;
    let dataset_sha256 = format!("sha256:{}", compute_video_dataset_sha256(&samples)?);
    let base_model_sha256 = sha256_file(&config.model_path)?;
    on_event(VideoLoraEvent::DatasetLoaded {
        clip_count: samples.len(),
        num_frames,
    });

    let mmap = unsafe { candle::safetensors::MmapedSafetensors::new(&config.model_path) }
        .map_err(|e| format!("Failed to mmap {}: {e}", config.model_path.display()))?;
    let all_names: Vec<String> = mmap.tensors().into_iter().map(|(n, _)| n).collect();
    let is_sdxl = all_names
        .iter()
        .any(|n| n.starts_with("conditioner.embedders.1.") || n.contains("add_embedding"));

    let (device, device_label, cuda_warn) =
        select_training_device(is_sdxl, config.prefer_cuda_sdxl);
    if let Some(warn) = cuda_warn {
        on_event(VideoLoraEvent::Stage { status: warn });
    }

    let sd_cfg = if is_sdxl {
        StableDiffusionConfig::sdxl(Some(1), Some(resolution), Some(resolution))
    } else {
        StableDiffusionConfig::v1_5(None, Some(resolution), Some(resolution))
    };

    // 1. Pre-encode CLIP text embeddings for all video captions, then drop CLIP from VRAM
    on_event(VideoLoraEvent::Stage {
        status: format!(
            "Encoding CLIP conditioning for {} video clip(s) on {device_label}...",
            samples.len()
        ),
    });
    let tokenizer = load_clip_tokenizer()?;
    let mut clip1_map = HashMap::new();
    let mut clip2_map = HashMap::new();
    let mut clip2_proj: Option<Tensor> = None;
    for name in &all_names {
        if let Some(rest) = name
            .strip_prefix("cond_stage_model.transformer.")
            .or_else(|| name.strip_prefix("conditioner.embedders.0.transformer."))
        {
            let t = mmap
                .load(name, &device)
                .and_then(|x| x.to_dtype(DType::F32))
                .map_err(|e| e.to_string())?;
            clip1_map.insert(rest.to_string(), t);
        } else if is_sdxl && name == "conditioner.embedders.1.model.text_projection" {
            clip2_proj = Some(
                mmap.load(name, &device)
                    .and_then(|x| x.to_dtype(DType::F32))
                    .map_err(|e| e.to_string())?,
            );
        } else if is_sdxl && name.starts_with("conditioner.embedders.1.model.") {
            let t = mmap
                .load(name, &device)
                .and_then(|x| x.to_dtype(DType::F32))
                .map_err(|e| e.to_string())?;
            insert_sdxl_clip2_tensor(&mut clip2_map, name, t)?;
        }
    }
    let clip1 = ClipTextTransformer::new(
        VarBuilder::from_tensors(clip1_map, DType::F32, &device),
        &sd_cfg.clip,
    )
    .map_err(|e| format!("CLIP build error: {e}"))?;
    let clip2 = if is_sdxl {
        match sd_cfg.clip2.as_ref() {
            Some(c2_cfg) => Some(
                ClipTextTransformer::new(
                    VarBuilder::from_tensors(clip2_map, DType::F32, &device),
                    c2_cfg,
                )
                .map_err(|e| format!("SDXL CLIP2 build error: {e}"))?,
            ),
            None => None,
        }
    } else {
        None
    };

    let encode_caption = |caption: &str| -> Result<(Tensor, Option<Tensor>), String> {
        if let Some(ref c2) = clip2 {
            let (p1, _) = encode_clip_penultimate(&tokenizer, &clip1, caption, &device)?;
            let (p2, pooled) = encode_sdxl_clip2_penultimate_and_pooled(
                &tokenizer,
                c2,
                clip2_proj.as_ref(),
                caption,
                &device,
            )?;
            let cat = Tensor::cat(&[&p1, &p2], D::Minus1).map_err(|e| e.to_string())?;
            Ok((
                repeat_1_to_frames(&cat.detach(), num_frames)?,
                Some(repeat_1_to_frames(&pooled.detach(), num_frames)?),
            ))
        } else {
            let ids_enc = tokenizer
                .encode(caption, false)
                .map_err(|e| format!("CLIP encode error: {e}"))?;
            let mut ids = vec![49406u32];
            ids.extend(ids_enc.get_ids().iter().copied().take(75));
            while ids.len() < 77 {
                ids.push(49407);
            }
            let inp = Tensor::new(ids.as_slice(), &device)
                .and_then(|t| t.unsqueeze(0))
                .map_err(|e| e.to_string())?;
            let out = clip1.forward(&inp).map_err(|e| e.to_string())?.detach();
            Ok((repeat_1_to_frames(&out, num_frames)?, None))
        }
    };

    let (uncond_text, uncond_pooled) = encode_caption("")?;
    let mut caption_embs = Vec::with_capacity(samples.len());
    for s in &samples {
        caption_embs.push(encode_caption(&s.caption)?);
    }
    drop(clip1);
    drop(clip2);
    drop(clip2_proj);

    // 2. Pre-encode all F-frame video clips via AutoEncoderKL, then drop VAE from VRAM
    on_event(VideoLoraEvent::Stage {
        status: format!(
            "Pre-encoding {}x{num_frames} video frame latents via AutoEncoderKL...",
            samples.len()
        ),
    });
    let mut vae_map = HashMap::new();
    for name in &all_names {
        if name.starts_with("first_stage_model.") {
            let t = mmap
                .load(name, &device)
                .and_then(|x| x.to_dtype(DType::F32))
                .map_err(|e| e.to_string())?;
            vae_map.insert(remap_vae_key(name), t);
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
        VarBuilder::from_tensors(vae_map, DType::F32, &device),
        3,
        3,
        vae_cfg,
    )
    .map_err(|e| format!("VAE build error: {e}"))?;
    let vae_scale = if is_sdxl {
        SDXL_VAE_SCALE
    } else {
        SD15_VAE_SCALE
    };

    let mut cached_clips = Vec::with_capacity(samples.len());
    for (idx, (sample, (text_emb, pooled_emb))) in samples.iter().zip(caption_embs).enumerate() {
        if config
            .cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
        {
            return Err("Cancelled during video VAE pre-encoding".into());
        }
        on_event(VideoLoraEvent::Stage {
            status: format!(
                "Encoding video clip {}/{}: {}...",
                idx + 1,
                samples.len(),
                sample.stem
            ),
        });
        let prep = load_and_preprocess_video_clip(
            sample,
            resolution,
            num_frames,
            config.frame_stride,
            config.aspect_bucketing,
            config.random_flip,
        )?;
        let mut frame_lats = Vec::with_capacity(num_frames);
        for f_img in &prep.frames {
            let ft = dyn_image_to_tensor(f_img, &device)?;
            let dist = vae
                .encode(&ft)
                .map_err(|e| format!("VAE encode failed on {}: {e}", sample.stem))?;
            let z = (dist.sample().map_err(|e| e.to_string())? * vae_scale)
                .map_err(|e| e.to_string())?
                .to_dtype(DType::F32)
                .map_err(|e| e.to_string())?
                .detach();
            frame_lats.push(z);
        }
        let latents = Tensor::cat(&frame_lats, 0).map_err(|e| e.to_string())?;

        let flipped_latents = if let Some(ref fl_frames) = prep.flipped_frames {
            let mut fl_lats = Vec::with_capacity(num_frames);
            for f_img in fl_frames {
                let ft = dyn_image_to_tensor(f_img, &device)?;
                let dist = vae.encode(&ft).map_err(|e| e.to_string())?;
                let z = (dist.sample().map_err(|e| e.to_string())? * vae_scale)
                    .map_err(|e| e.to_string())?
                    .to_dtype(DType::F32)
                    .map_err(|e| e.to_string())?
                    .detach();
                fl_lats.push(z);
            }
            Some(Tensor::cat(&fl_lats, 0).map_err(|e| e.to_string())?)
        } else {
            None
        };

        let time_ids = if is_sdxl {
            let t1 = Tensor::from_slice(&prep.sdxl_time_ids, (1, 6), &device)
                .map_err(|e| e.to_string())?;
            Some(repeat_1_to_frames(&t1, num_frames)?)
        } else {
            None
        };

        cached_clips.push(CachedVideoEntry {
            latents,
            flipped_latents,
            text_emb,
            pooled_emb,
            time_ids,
            bucket: prep.bucket,
        });
    }
    drop(vae);

    // 3. Build persistent LoraSpatiotemporalUNet
    on_event(VideoLoraEvent::Stage {
        status: format!(
            "Building persistent LoraSpatiotemporalUNet (target={})...",
            config.train_target.as_str()
        ),
    });
    let mut base_unet = HashMap::new();
    for name in &all_names {
        if name.starts_with("model.diffusion_model.") {
            let mut t = mmap.load(name, &device).map_err(|e| e.to_string())?;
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
            base_unet.insert(mapped, t.detach());
        }
    }

    let motion_weights_opt =
        if let Some(mm_path) = config.motion_module_path.as_ref().filter(|p| p.is_file()) {
            Some(load_motion_module_tensors(
                mm_path,
                None,
                1.0,
                &device,
                DType::F32,
            )?)
        } else {
            None
        };

    let base_storage_dtype = if config.base_storage_f16 {
        DType::F16
    } else {
        DType::F32
    };
    let model_dtype = base_storage_dtype;
    let unet_cfg = if is_sdxl {
        sdxl_unet_config(Some(1))
    } else {
        sd15_unet_config()
    };
    let varmap = VarMap::new();
    let unet = LoraSpatiotemporalUNet::new(
        base_unet,
        motion_weights_opt,
        unet_cfg,
        config.train_target,
        config.rank,
        config.alpha,
        base_storage_dtype,
        config.seed,
        &device,
        &varmap,
    )?;

    let trainable = unet.trainable_vars();
    if trainable.is_empty() {
        return Err("No trainable video parameters constructed".into());
    }

    let mut optimizer = LoraAdamW::new(trainable.clone())?;
    let mut start_step = 0usize;
    let mut final_loss = 0.0f32;
    if let Some(ref resume_path) = config.resume_lora {
        let (s, l) = load_video_resume_state(
            resume_path,
            &mut optimizer,
            is_sdxl,
            config,
            resolution,
            &dataset_sha256,
            &base_model_sha256,
        )?;
        start_step = s;
        final_loss = l;
        on_event(VideoLoraEvent::Stage {
            status: format!("Resumed video training at step {start_step} (loss {final_loss:.4})"),
        });
    }
    if start_step >= config.steps {
        return Err(format!(
            "Resume step ({start_step}) >= target steps ({})",
            config.steps
        ));
    }

    let alphas_cumprod = build_sd_alpha_cumprod();
    let mut rng = StdRng::seed_from_u64(config.seed.wrapping_add(start_step as u64));
    let mut bucket_map: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (idx, clip) in cached_clips.iter().enumerate() {
        bucket_map.entry(clip.bucket).or_default().push(idx);
    }
    let bucket_keys: Vec<(usize, usize)> = bucket_map.keys().copied().collect();

    on_event(VideoLoraEvent::Stage {
        status: format!(
            "Training {} video tensors (target={}, frames={num_frames}, rank={}, lr={:.1e}) steps {}..={}...",
            trainable.len(),
            config.train_target.as_str(),
            config.rank,
            config.learning_rate,
            start_step + 1,
            config.steps
        ),
    });

    let mut steps_completed = start_step;
    for step in (start_step + 1)..=config.steps {
        if config
            .cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
        {
            break;
        }
        let t_step = Instant::now();
        let step_lr = scheduled_lr(
            config.learning_rate,
            step,
            config.steps,
            config.warmup_steps,
        );
        let mut acc_grads: HashMap<String, Tensor> = HashMap::new();
        let mut step_loss_sum = 0.0f64;
        let inv_micro = 1.0 / config.micro_batches as f64;

        for mb in 0..config.micro_batches {
            on_event(VideoLoraEvent::Stage {
                status: format!(
                    "Step {step}/{}: video UNet forward {}/{}...",
                    config.steps,
                    mb + 1,
                    config.micro_batches
                ),
            });
            let idx = if !bucket_keys.is_empty() {
                let b = bucket_keys[rng.random_range(0..bucket_keys.len())];
                let list = &bucket_map[&b];
                list[rng.random_range(0..list.len())]
            } else {
                rng.random_range(0..cached_clips.len())
            };
            let entry = &cached_clips[idx];
            let timestep = rng.random_range(0..DDPM_TIMESTEPS);

            let lat_src = match &entry.flipped_latents {
                Some(fl) if rng.random_bool(0.5) => fl,
                _ => &entry.latents,
            };
            let latents = if lat_src.dtype() == model_dtype {
                lat_src.clone()
            } else {
                lat_src.to_dtype(model_dtype).map_err(|e| e.to_string())?
            };
            let (_, _, lh, lw) = latents.dims4().map_err(|e| e.to_string())?;

            let drop_cap =
                config.caption_dropout > 0.0 && rng.random::<f64>() < config.caption_dropout;
            let (t_emb_src, p_opt) = if drop_cap {
                (&uncond_text, uncond_pooled.as_ref())
            } else {
                (&entry.text_emb, entry.pooled_emb.as_ref())
            };
            let text_emb = if t_emb_src.dtype() == model_dtype {
                t_emb_src.clone()
            } else {
                t_emb_src.to_dtype(model_dtype).map_err(|e| e.to_string())?
            };
            let pooled = p_opt
                .map(|p| {
                    if p.dtype() == model_dtype {
                        Ok(p.clone())
                    } else {
                        p.to_dtype(model_dtype).map_err(|e| e.to_string())
                    }
                })
                .transpose()?;
            let time_ids = entry
                .time_ids
                .as_ref()
                .map(|t| {
                    if t.dtype() == model_dtype {
                        Ok(t.clone())
                    } else {
                        t.to_dtype(model_dtype).map_err(|e| e.to_string())
                    }
                })
                .transpose()?;
            let sdxl_cond = match (pooled.as_ref(), time_ids.as_ref()) {
                (Some(p), Some(t)) => Some((p, t)),
                _ => None,
            };

            let noise_f32 = sample_correlated_video_noise(
                num_frames,
                4,
                lh,
                lw,
                config.noise_offset_alpha,
                &mut rng,
                &device,
            )
            .map_err(|e| e.to_string())?;
            let noise = if model_dtype == DType::F32 {
                noise_f32
            } else {
                noise_f32.to_dtype(model_dtype).map_err(|e| e.to_string())?
            };

            let alpha_t = alphas_cumprod[timestep];
            let noisy_latents = ((latents * alpha_t.sqrt()).map_err(|e| e.to_string())?
                + (&noise * (1.0 - alpha_t).sqrt()).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;

            let pred = unet
                .forward(
                    &noisy_latents,
                    timestep as f64,
                    &text_emb,
                    num_frames,
                    sdxl_cond,
                )
                .map_err(|e| format!("Video UNet forward error: {e}"))?;
            let mse = (&pred - &noise)
                .and_then(|d| d.sqr())
                .and_then(|s| s.mean_all())
                .map_err(|e| e.to_string())?;
            let snr_w = match config.min_snr_gamma {
                Some(g) => min_snr_weight(alpha_t, g),
                None => 1.0,
            };
            let loss_scalar = (mse * (snr_w * inv_micro))
                .and_then(|l| l.to_dtype(DType::F32))
                .map_err(|e| e.to_string())?;
            let mb_loss = loss_scalar.to_scalar::<f32>().map_err(|e| e.to_string())?;
            if !mb_loss.is_finite() {
                return Err(format!(
                    "Non-finite video diffusion loss at step {step}; aborting without corrupting weights"
                ));
            }
            step_loss_sum += f64::from(mb_loss);

            on_event(VideoLoraEvent::Stage {
                status: format!(
                    "Step {step}/{}: backward {}/{}...",
                    config.steps,
                    mb + 1,
                    config.micro_batches
                ),
            });
            let grads = loss_scalar
                .backward()
                .map_err(|e| format!("Video UNet backward error: {e}"))?;
            for (name, var) in &trainable {
                if let Some(g) = grads.get(var) {
                    let g_f32 = g.to_dtype(DType::F32).map_err(|e| e.to_string())?.detach();
                    match acc_grads.get_mut(name) {
                        Some(prev) => {
                            *prev = (prev.clone() + g_f32).map_err(|e| e.to_string())?.detach();
                        }
                        None => {
                            acc_grads.insert(name.clone(), g_f32);
                        }
                    }
                }
            }
        }

        let grad_norm =
            optimizer.step_with_accumulated_grads(&acc_grads, step_lr, config.grad_clip_norm)?;
        final_loss = step_loss_sum as f32;
        steps_completed = step;
        let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;

        on_event(VideoLoraEvent::Step {
            step,
            total_steps: config.steps,
            loss: final_loss,
            lr: step_lr,
            step_ms,
            grad_norm,
        });

        if config.preview_interval > 0 && step.is_multiple_of(config.preview_interval) {
            if let Ok((gif_path, gif_bytes, first_png)) =
                write_video_preview_gif(config, &unet, step, resolution)
            {
                on_event(VideoLoraEvent::Preview {
                    step,
                    gif_path,
                    gif_bytes,
                    first_frame_png: first_png,
                });
            }
        }
    }

    let export_map = unet.export_safetensors(config.alpha)?;
    let tensor_count = export_map.len();
    save_safetensors_atomic(&export_map, &config.output_path)?;
    save_video_resume_state(
        &config.output_path,
        &optimizer,
        final_loss,
        is_sdxl,
        config,
        resolution,
        &dataset_sha256,
        &base_model_sha256,
    )?;
    on_event(VideoLoraEvent::Saved {
        output_path: config.output_path.clone(),
        tensor_count,
    });

    Ok(VideoLoraSummary {
        output_path: config.output_path.clone(),
        clip_count: samples.len(),
        num_frames,
        steps_completed,
        final_loss,
        trainable_tensors: trainable.len(),
        train_target: config.train_target,
        device_label: device_label.to_string(),
    })
}

fn write_video_preview_gif(
    config: &VideoLoraConfig,
    unet: &LoraSpatiotemporalUNet,
    step: usize,
    resolution: usize,
) -> Result<(PathBuf, Vec<u8>, Vec<u8>), String> {
    let preview_dir = config.preview_dir.clone().unwrap_or_else(|| {
        config
            .output_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .join("video_previews")
    });
    std::fs::create_dir_all(&preview_dir).map_err(|e| e.to_string())?;
    let tmp_ckpt = preview_dir.join(format!(".preview_video_{step}.safetensors"));
    let exported = unet.export_safetensors(config.alpha)?;
    save_safetensors_atomic(&exported, &tmp_ckpt)?;

    let (mm_path, lora_path) = match config.train_target {
        VideoTrainTarget::TemporalAdapter => (Some(tmp_ckpt.clone()), None),
        VideoTrainTarget::MotionLora | VideoTrainTarget::JointLora => {
            (config.motion_module_path.clone(), Some(tmp_ckpt.clone()))
        }
    };
    let prompt = config
        .preview_prompt
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&config.default_caption)
        .to_string();
    let v_params = VideoGenerationParams {
        model_path: config.model_path.clone(),
        motion_module_path: mm_path,
        lora_path,
        lora_scale: 1.0,
        i2v_source_image: None,
        i2v_noise_aug: 0.15,
        prompt,
        negative_prompt: "blurry, low quality, static".into(),
        width: resolution,
        height: resolution,
        num_frames: config.num_frames.min(12),
        fps: config.fps,
        motion_scale: 1.0,
        temporal_noise_alpha: config.noise_offset_alpha,
        steps: 10,
        cfg_scale: 7.0,
        sampler: "euler_ancestral".into(),
        scheduler: "normal".into(),
        seed: config.seed,
        cancel_flag: config.cancel_flag.clone(),
    };
    let res = run_safetensors_video_pipeline_with_events(&v_params, |_| {});
    let _ = std::fs::remove_file(&tmp_ckpt);
    let out = res?;
    let gif_path = preview_dir.join(format!("video_preview_step_{step:05}.gif"));
    export_video_frames_to_disk(&out.frames, config.fps, &gif_path, None)?;
    let gif_bytes = std::fs::read(&gif_path).map_err(|e| e.to_string())?;
    let first_png = out.frames_png.into_iter().next().unwrap_or_default();
    Ok((gif_path, gif_bytes, first_png))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_start_lora_temporal_module_is_exact_identity_and_learns_motion() {
        let dev = Device::Cpu;
        let prefix = "down_blocks.0.motion_modules.0";
        let channels = 32usize;
        let raw_motion =
            build_zero_init_temporal_tensors(prefix, channels, 2, 77, DType::F32, &dev).unwrap();

        let vs_frozen = VarBuilder::from_tensors(raw_motion.clone(), DType::F32, &dev);
        let varmap = VarMap::new();
        let ctx = VideoBuildCtx {
            spatial_weights: Arc::new(HashMap::new()),
            motion_weights: Arc::new(raw_motion),
            varmap,
            target: VideoTrainTarget::MotionLora,
            rank: 4,
            alpha: 4.0,
            base_storage_dtype: DType::F32,
            seed: 99,
            lora_handles: Arc::new(Mutex::new(Vec::new())),
            full_vars: Arc::new(Mutex::new(Vec::new())),
        };
        let mut off = 0u64;
        let tm =
            LoraTemporalModule::build(&vs_frozen, &ctx, prefix, channels, 4, 16, &mut off).unwrap();

        let xs = Tensor::randn(0.0f32, 1.0f32, (4, channels, 4, 4), &dev).unwrap();
        // Step 0 must be exact identity!
        let y0 = tm.forward(&xs, 4).unwrap();
        let diff0 = (&y0 - &xs)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            diff0 < 1e-6,
            "Expected exact identity at step 0, got {diff0}"
        );

        // Target with temporal motion difference across frames: verify loss strictly drops over 3 steps!
        let target = (&xs * 1.35).unwrap();
        let handles = ctx.lora_handles.lock().unwrap().clone();
        let mut vars = Vec::new();
        for h in &handles {
            vars.push((format!("{}.lora_down.weight", h.kohya_base), h.down.clone()));
            vars.push((format!("{}.lora_up.weight", h.kohya_base), h.up.clone()));
        }
        let mut opt = LoraAdamW::new(vars.clone()).unwrap();

        let mut losses = Vec::new();
        for _ in 0..4 {
            let pred = tm.forward(&xs, 4).unwrap();
            let loss = (&pred - &target)
                .unwrap()
                .sqr()
                .unwrap()
                .mean_all()
                .unwrap();
            let loss_val = loss.to_scalar::<f32>().unwrap();
            losses.push(loss_val);
            let grads = loss.backward().unwrap();
            let mut g_map = HashMap::new();
            for (n, v) in &vars {
                if let Some(g) = grads.get(v) {
                    g_map.insert(n.clone(), g.clone());
                }
            }
            opt.step_with_accumulated_grads(&g_map, 5e-3, 1.0).unwrap();
        }
        assert!(
            losses.last().unwrap() < losses.first().unwrap(),
            "Expected cold-start Motion LoRA loss to decrease: {losses:?}"
        );
    }
}
