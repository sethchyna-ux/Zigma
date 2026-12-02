use crate::inference::samplers::{
    FlowMatchEulerScheduler, KDiffusionScheduler, KSamplerKind, KSigmaSchedule,
};
use candle::{DType, Device, IndexOp, Tensor};
use candle_nn::{Module, VarBuilder};
use candle_transformers::models::stable_diffusion::{
    clip::ClipTextTransformer,
    ddim::DDIMSchedulerConfig,
    euler_ancestral_discrete::EulerAncestralDiscreteSchedulerConfig,
    schedulers::{BetaSchedule, Scheduler, SchedulerConfig, TimestepSpacing},
    unet_2d::UNet2DConditionModel,
    uni_pc::{
        ExponentialSigmaSchedule, KarrasSigmaSchedule, SigmaSchedule, TimestepSchedule,
        UniPCSchedulerConfig,
    },
    vae::AutoEncoderKL,
    StableDiffusionConfig,
};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use tokenizers::models::bpe::BPE;
use tokenizers::{AddedToken, PaddingParams, PaddingStrategy, TruncationParams};

pub struct SdGenerationParams {
    pub model_path: PathBuf,
    pub lora_path: Option<PathBuf>,
    pub lora_scale: f32,
    /// Additional chained LoRA adapters `(path, scale)` applied after `lora_path`.
    pub extra_loras: Vec<(PathBuf, f32)>,
    /// Optional source image for Img2Img / High-Res Upscale Refinement.
    pub init_image: Option<PathBuf>,
    /// Denoising strength in `(0.0, 1.0]` for Img2Img / Upscale Refine (`1.0` = full T2I).
    pub denoise: f32,
    pub prompt: String,
    pub negative_prompt: String,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub cfg_scale: f64,
    pub sampler: String,
    pub scheduler: String,
    pub seed: u64,
    pub cancel_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    pub worker_endpoint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SdCacheKey {
    model_path: PathBuf,
    model_mtime_secs: u64,
    loras: Vec<(PathBuf, i32)>,
}

struct CachedSdModels {
    key: SdCacheKey,
    is_sdxl: bool,
    device: Device,
    dtype: DType,
    device_label: &'static str,
    tokenizer: tokenizers::Tokenizer,
    clip1: ClipTextTransformer,
    clip2: Option<ClipTextTransformer>,
    unet: UNet2DConditionModel,
    vae: AutoEncoderKL,
}

static SD_MODEL_CACHE: OnceLock<Mutex<Option<CachedSdModels>>> = OnceLock::new();

/// Drops any GPU-resident SD1.5/SDXL pipeline weights from the in-process cache to reclaim VRAM/RAM.
pub fn clear_sd_model_cache() -> bool {
    if let Some(lock) = SD_MODEL_CACHE.get() {
        if let Ok(mut guard) = lock.lock() {
            return guard.take().is_some();
        }
    }
    false
}

/// Returns true if an SD1.5/SDXL pipeline is currently resident in GPU memory.
pub fn is_sd_model_cached() -> bool {
    SD_MODEL_CACHE
        .get()
        .and_then(|lock| lock.lock().ok())
        .is_some_and(|guard| guard.is_some())
}

fn file_mtime_secs(path: &Path) -> u64 {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .and_then(|t| {
            t.duration_since(std::time::UNIX_EPOCH)
                .map_err(std::io::Error::other)
        })
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Pure Lanczos3 super-resolution upscale (used when `denoise == 0.0` or as a fast standalone pre-pass).
pub fn upscale_image_lanczos(
    input: &Path,
    target_w: u32,
    target_h: u32,
) -> Result<SdImageBuffer, String> {
    let img = image::open(input)
        .map_err(|e| format!("Failed opening source image {}: {e}", input.display()))?;
    let resized = img
        .resize_exact(
            target_w.max(64),
            target_h.max(64),
            image::imageops::FilterType::Lanczos3,
        )
        .to_rgba8();
    Ok(SdImageBuffer {
        width: resized.width(),
        height: resized.height(),
        rgba: resized.into_raw(),
    })
}

fn encode_init_image_latent(
    image_path: &Path,
    vae: &AutoEncoderKL,
    width: usize,
    height: usize,
    vae_scale: f64,
    dtype: DType,
    device: &Device,
) -> Result<Tensor, String> {
    let img = image::open(image_path)
        .map_err(|e| format!("Failed opening init image {}: {e}", image_path.display()))?;
    let resized = img
        .resize_exact(
            width as u32,
            height as u32,
            image::imageops::FilterType::Lanczos3,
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
    let img_t = Tensor::from_vec(chw, (1, 3, height, width), device)
        .and_then(|t| t.to_dtype(dtype))
        .map_err(|e| e.to_string())?;
    let dist = vae
        .encode(&img_t)
        .map_err(|e| format!("VAE encode init image failed: {e}"))?;
    dist.sample()
        .and_then(|z| z * vae_scale)
        .map_err(|e| format!("VAE latent sample error: {e}"))
}

pub struct SdImageBuffer {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Debug, Clone, Default)]
pub struct SdStageTimings {
    pub checkpoint_load_ms: f64,
    pub clip_pos_ms: f64,
    pub clip_neg_ms: f64,
    pub unet_load_ms: f64,
    pub lora_apply_ms: Option<f64>,
    pub latent_init_ms: f64,
    pub denoise_ms: f64,
    pub vae_decode_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdPipelineStage {
    CheckpointLoad,
    ClipPositive,
    ClipNegative,
    UnetLoad,
    LoraApply,
    LatentInit,
    Denoise,
    VaeDecode,
}

pub enum SdPipelineEvent {
    StageStarted {
        stage: SdPipelineStage,
        status: String,
    },
    StageCompleted {
        stage: SdPipelineStage,
        elapsed_ms: f64,
    },
    DenoiseStep {
        step: usize,
        total_steps: usize,
        step_ms: f64,
        preview: Option<SdImageBuffer>,
    },
    RemoteFallback {
        reason: String,
        device_label: String,
    },
}

pub struct SdGenerationOutput {
    pub image: SdImageBuffer,
    pub device_label: String,
    pub architecture: String,
    pub stage_timings: SdStageTimings,
    pub fallback_events: Vec<String>,
}

pub fn build_sd_scheduler(
    sampler: &str,
    scheduler: &str,
    steps: usize,
) -> Result<Box<dyn Scheduler>, String> {
    build_sd_scheduler_seeded(sampler, scheduler, steps, 42)
}

pub fn build_sd_scheduler_seeded(
    sampler: &str,
    scheduler: &str,
    steps: usize,
    seed: u64,
) -> Result<Box<dyn Scheduler>, String> {
    if steps == 0 {
        return Err("Diffusion steps must be at least 1".into());
    }
    let sampler_norm = sampler.trim().to_ascii_lowercase();
    let sched_norm = scheduler.trim().to_ascii_lowercase();

    let parse_beta_and_spacing = |s: &str| -> Option<(BetaSchedule, TimestepSpacing)> {
        match s {
            "normal" | "leading" => Some((BetaSchedule::ScaledLinear, TimestepSpacing::Leading)),
            "linspace" => Some((BetaSchedule::ScaledLinear, TimestepSpacing::Linspace)),
            "trailing" => Some((BetaSchedule::ScaledLinear, TimestepSpacing::Trailing)),
            "cosine" => Some((BetaSchedule::SquaredcosCapV2, TimestepSpacing::Leading)),
            "linear" => Some((BetaSchedule::Linear, TimestepSpacing::Leading)),
            _ => None,
        }
    };

    match sampler_norm.as_str() {
        "dpmpp_2m" => {
            let k_sched = KSigmaSchedule::parse(&sched_norm).ok_or_else(|| {
                format!(
                    "Unsupported scheduler '{scheduler}' for sampler 'dpmpp_2m'; supported: karras, exponential, normal, sgm_uniform, beta, trailing, linspace"
                )
            })?;
            Ok(Box::new(KDiffusionScheduler::new(
                KSamplerKind::Dpmpp2m,
                k_sched,
                steps,
                seed,
            )))
        }
        "dpmpp_2m_sde" => {
            let k_sched = KSigmaSchedule::parse(&sched_norm).ok_or_else(|| {
                format!(
                    "Unsupported scheduler '{scheduler}' for sampler 'dpmpp_2m_sde'; supported: karras, exponential, normal, sgm_uniform, beta, trailing, linspace"
                )
            })?;
            Ok(Box::new(KDiffusionScheduler::new(
                KSamplerKind::Dpmpp2mSde,
                k_sched,
                steps,
                seed,
            )))
        }
        "dpmpp_sde" => {
            let k_sched = KSigmaSchedule::parse(&sched_norm).ok_or_else(|| {
                format!(
                    "Unsupported scheduler '{scheduler}' for sampler 'dpmpp_sde'; supported: karras, exponential, normal, sgm_uniform, beta, trailing, linspace"
                )
            })?;
            Ok(Box::new(KDiffusionScheduler::new(
                KSamplerKind::DpmppSde,
                k_sched,
                steps,
                seed,
            )))
        }
        "euler" => {
            let k_sched = KSigmaSchedule::parse(&sched_norm).ok_or_else(|| {
                format!(
                    "Unsupported scheduler '{scheduler}' for sampler 'euler'; supported: karras, exponential, normal, sgm_uniform, beta, trailing, linspace"
                )
            })?;
            Ok(Box::new(KDiffusionScheduler::new(
                KSamplerKind::Euler,
                k_sched,
                steps,
                seed,
            )))
        }
        "heun" => {
            let k_sched = KSigmaSchedule::parse(&sched_norm).ok_or_else(|| {
                format!(
                    "Unsupported scheduler '{scheduler}' for sampler 'heun'; supported: karras, exponential, normal, sgm_uniform, beta, trailing, linspace"
                )
            })?;
            Ok(Box::new(KDiffusionScheduler::new(
                KSamplerKind::Heun,
                k_sched,
                steps,
                seed,
            )))
        }
        "lcm" => {
            let k_sched = KSigmaSchedule::parse(&sched_norm).ok_or_else(|| {
                format!(
                    "Unsupported scheduler '{scheduler}' for sampler 'lcm'; supported: sgm_uniform, karras, normal, trailing, linspace"
                )
            })?;
            Ok(Box::new(KDiffusionScheduler::new(
                KSamplerKind::Lcm,
                k_sched,
                steps,
                seed,
            )))
        }
        "euler_ancestral" => {
            if matches!(
                sched_norm.as_str(),
                "karras" | "exponential" | "exp" | "sgm_uniform" | "sgm" | "beta"
            ) {
                let k_sched = KSigmaSchedule::parse(&sched_norm)
                    .unwrap_or(KSigmaSchedule::Karras);
                return Ok(Box::new(KDiffusionScheduler::new(
                    KSamplerKind::EulerAncestral,
                    k_sched,
                    steps,
                    seed,
                )));
            }
            let (beta_schedule, timestep_spacing) =
                parse_beta_and_spacing(&sched_norm).ok_or_else(|| {
                    format!(
                        "Unsupported scheduler '{scheduler}' for sampler 'euler_ancestral'; supported: karras, exponential, sgm_uniform, beta, normal, trailing, linspace, cosine, linear"
                    )
                })?;
            EulerAncestralDiscreteSchedulerConfig {
                beta_schedule,
                timestep_spacing,
                ..Default::default()
            }
            .build(steps)
            .map_err(|e| format!("Scheduler error: {e}"))
        }
        "ddim" => {
            let (beta_schedule, timestep_spacing) =
                parse_beta_and_spacing(&sched_norm).ok_or_else(|| {
                    format!(
                        "Unsupported scheduler '{scheduler}' for sampler 'ddim'; supported: normal, trailing, linspace, cosine, linear"
                    )
                })?;
            DDIMSchedulerConfig {
                beta_schedule,
                timestep_spacing,
                ..Default::default()
            }
            .build(steps)
            .map_err(|e| format!("Scheduler error: {e}"))
        }
        "unipc" => {
            let (sigma_schedule, timestep_schedule) = match sched_norm.as_str() {
                "karras" => (
                    SigmaSchedule::Karras(KarrasSigmaSchedule::default()),
                    TimestepSchedule::FromSigmas,
                ),
                "exponential" => (
                    SigmaSchedule::Exponential(ExponentialSigmaSchedule::default()),
                    TimestepSchedule::FromSigmas,
                ),
                "normal" | "linspace" => (
                    SigmaSchedule::Karras(KarrasSigmaSchedule::default()),
                    TimestepSchedule::Linspace,
                ),
                _ => {
                    return Err(format!(
                        "Unsupported scheduler '{scheduler}' for sampler 'unipc'; supported: karras, exponential, normal, linspace"
                    ));
                }
            };
            UniPCSchedulerConfig {
                sigma_schedule,
                timestep_schedule,
                ..Default::default()
            }
            .build(steps)
            .map_err(|e| format!("Scheduler error: {e}"))
        }
        "flow_match_euler" => {
            let shift = match sched_norm.as_str() {
                "normal" | "linear" | "linspace" => 1.0,
                "shifted" | "karras" | "ltx" => 2.05,
                "sgm_uniform" => 1.5,
                _ => {
                    return Err(format!(
                        "Unsupported scheduler '{scheduler}' for sampler 'flow_match_euler'; supported: normal, shifted, ltx, sgm_uniform, linear"
                    ));
                }
            };
            Ok(Box::new(FlowMatchEulerScheduler::new(steps, shift)))
        }
        _ => Err(format!(
            "Unsupported sampler '{sampler}'; supported: dpmpp_2m, dpmpp_2m_sde, dpmpp_sde, euler, euler_ancestral, heun, lcm, unipc, ddim, flow_match_euler"
        )),
    }
}

#[derive(Debug, PartialEq, Eq)]
enum CfgSplitOutcome<R, L> {
    BothOk(R, L),
    RemoteFailedLocalOk { remote_err: String, local: L },
}

fn resolve_cfg_split_outcome<R, L, RE, LE>(
    remote: Result<R, RE>,
    local: Result<L, LE>,
) -> Result<CfgSplitOutcome<R, L>, String>
where
    RE: std::fmt::Display,
    LE: std::fmt::Display,
{
    let local_val = local.map_err(|err| format!("Local UNet forward error: {err}"))?;
    match remote {
        Ok(remote_val) => Ok(CfgSplitOutcome::BothOk(remote_val, local_val)),
        Err(remote_err) => Ok(CfgSplitOutcome::RemoteFailedLocalOk {
            remote_err: remote_err.to_string(),
            local: local_val,
        }),
    }
}

pub(crate) fn select_candle_device() -> (Device, DType, &'static str) {
    #[cfg(target_os = "macos")]
    {
        if let Ok(dev) = Device::new_metal(0) {
            return (dev, DType::F16, "Apple M4 Metal (Candle FP16)");
        }
    }
    (Device::Cpu, DType::F32, "CPU (Candle FP32)")
}

pub fn select_worker_device() -> (Device, DType, &'static str) {
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = Device::new_cuda(0) {
            return (dev, DType::F16, "NVIDIA CUDA (FP16)");
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(dev) = Device::new_metal(0) {
            return (dev, DType::F16, "Apple Metal (FP16)");
        }
    }
    (Device::Cpu, DType::F32, "Worker CPU (FP32)")
}

pub fn sd15_unet_config(
) -> candle_transformers::models::stable_diffusion::unet_2d::UNet2DConditionModelConfig {
    use candle_transformers::models::stable_diffusion::unet_2d::{
        BlockConfig, UNet2DConditionModelConfig,
    };
    UNet2DConditionModelConfig {
        blocks: vec![
            BlockConfig {
                out_channels: 320,
                use_cross_attn: Some(1),
                attention_head_dim: 8,
            },
            BlockConfig {
                out_channels: 640,
                use_cross_attn: Some(1),
                attention_head_dim: 8,
            },
            BlockConfig {
                out_channels: 1280,
                use_cross_attn: Some(1),
                attention_head_dim: 8,
            },
            BlockConfig {
                out_channels: 1280,
                use_cross_attn: None,
                attention_head_dim: 8,
            },
        ],
        center_input_sample: false,
        cross_attention_dim: 768,
        downsample_padding: 1,
        flip_sin_to_cos: true,
        freq_shift: 0.,
        layers_per_block: 2,
        mid_block_scale_factor: 1.,
        norm_eps: 1e-5,
        norm_num_groups: 32,
        sliced_attention_size: None,
        use_linear_projection: false,
    }
}

pub fn sdxl_unet_config(
    sliced_attention_size: Option<usize>,
) -> candle_transformers::models::stable_diffusion::unet_2d::UNet2DConditionModelConfig {
    use candle_transformers::models::stable_diffusion::unet_2d::{
        BlockConfig, UNet2DConditionModelConfig,
    };
    UNet2DConditionModelConfig {
        blocks: vec![
            BlockConfig {
                out_channels: 320,
                use_cross_attn: None,
                attention_head_dim: 5,
            },
            BlockConfig {
                out_channels: 640,
                use_cross_attn: Some(2),
                attention_head_dim: 10,
            },
            BlockConfig {
                out_channels: 1280,
                use_cross_attn: Some(10),
                attention_head_dim: 20,
            },
        ],
        center_input_sample: false,
        cross_attention_dim: 2048,
        downsample_padding: 1,
        flip_sin_to_cos: true,
        freq_shift: 0.,
        layers_per_block: 2,
        mid_block_scale_factor: 1.,
        norm_eps: 1e-5,
        norm_num_groups: 32,
        sliced_attention_size,
        use_linear_projection: true,
    }
}

pub(crate) fn remap_sdxl_unet_key(ldm_key: &str) -> String {
    let k = ldm_key
        .strip_prefix("model.diffusion_model.")
        .unwrap_or(ldm_key);

    if let Some(rest) = k.strip_prefix("time_embed.0.") {
        return format!("time_embedding.linear_1.{rest}");
    }
    if let Some(rest) = k.strip_prefix("time_embed.2.") {
        return format!("time_embedding.linear_2.{rest}");
    }
    if let Some(rest) = k.strip_prefix("label_emb.0.0.") {
        return format!("add_embedding.linear_1.{rest}");
    }
    if let Some(rest) = k.strip_prefix("label_emb.0.2.") {
        return format!("add_embedding.linear_2.{rest}");
    }
    if let Some(rest) = k.strip_prefix("input_blocks.0.0.") {
        return format!("conv_in.{rest}");
    }
    if let Some(rest) = k.strip_prefix("out.0.") {
        return format!("conv_norm_out.{rest}");
    }
    if let Some(rest) = k.strip_prefix("out.2.") {
        return format!("conv_out.{rest}");
    }
    if let Some(rest) = k.strip_prefix("middle_block.0.") {
        return remap_unet_inner(&format!("mid_block.resnets.0.{rest}"));
    }
    if let Some(rest) = k.strip_prefix("middle_block.1.") {
        return format!("mid_block.attentions.0.{rest}");
    }
    if let Some(rest) = k.strip_prefix("middle_block.2.") {
        return remap_unet_inner(&format!("mid_block.resnets.1.{rest}"));
    }

    if let Some(rest) = k.strip_prefix("input_blocks.") {
        if let Some((idx_str, after_idx)) = rest.split_once('.') {
            if let Ok(idx) = idx_str.parse::<usize>() {
                if (1..=8).contains(&idx) {
                    let block_id = (idx - 1) / 3;
                    let layer_id = (idx - 1) % 3;
                    if let Some((sub_str, tail)) = after_idx.split_once('.') {
                        if layer_id == 2 && sub_str == "0" {
                            let tail = tail.strip_prefix("op.").unwrap_or(tail);
                            return format!("down_blocks.{block_id}.downsamplers.0.conv.{tail}");
                        } else if sub_str == "0" {
                            return remap_unet_inner(&format!(
                                "down_blocks.{block_id}.resnets.{layer_id}.{tail}"
                            ));
                        } else if sub_str == "1" {
                            return format!("down_blocks.{block_id}.attentions.{layer_id}.{tail}");
                        }
                    }
                }
            }
        }
    }

    if let Some(rest) = k.strip_prefix("output_blocks.") {
        if let Some((idx_str, after_idx)) = rest.split_once('.') {
            if let Ok(idx) = idx_str.parse::<usize>() {
                if idx <= 8 {
                    let block_id = idx / 3;
                    let layer_id = idx % 3;
                    if let Some((sub_str, tail)) = after_idx.split_once('.') {
                        if sub_str == "0" {
                            return remap_unet_inner(&format!(
                                "up_blocks.{block_id}.resnets.{layer_id}.{tail}"
                            ));
                        } else if sub_str == "1" {
                            if block_id == 2 {
                                return format!(
                                    "up_blocks.{block_id}.attentions.{layer_id}.{tail}"
                                );
                            } else if layer_id == 2 {
                                return format!("up_blocks.{block_id}.upsamplers.0.{tail}");
                            } else {
                                return format!(
                                    "up_blocks.{block_id}.attentions.{layer_id}.{tail}"
                                );
                            }
                        } else if sub_str == "2" {
                            return format!("up_blocks.{block_id}.upsamplers.0.{tail}");
                        }
                    }
                }
            }
        }
    }

    remap_unet_inner(k)
}

pub(crate) fn insert_sdxl_clip2_tensor(
    map: &mut HashMap<String, Tensor>,
    raw_name: &str,
    t: Tensor,
) -> Result<(), String> {
    let Some(rest) = raw_name.strip_prefix("conditioner.embedders.1.model.") else {
        return Ok(());
    };
    if rest == "token_embedding.weight" {
        map.insert("text_model.embeddings.token_embedding.weight".into(), t);
    } else if rest == "positional_embedding" {
        map.insert("text_model.embeddings.position_embedding.weight".into(), t);
    } else if let Some(ln) = rest.strip_prefix("ln_final.") {
        map.insert(format!("text_model.final_layer_norm.{ln}"), t);
    } else if let Some(rb_rest) = rest.strip_prefix("transformer.resblocks.") {
        if let Some((layer_str, tail)) = rb_rest.split_once('.') {
            let prefix = format!("text_model.encoder.layers.{layer_str}");
            if let Some(ln) = tail.strip_prefix("ln_1.") {
                map.insert(format!("{prefix}.layer_norm1.{ln}"), t);
            } else if let Some(ln) = tail.strip_prefix("ln_2.") {
                map.insert(format!("{prefix}.layer_norm2.{ln}"), t);
            } else if let Some(fc) = tail.strip_prefix("mlp.c_fc.") {
                map.insert(format!("{prefix}.mlp.fc1.{fc}"), t);
            } else if let Some(fc) = tail.strip_prefix("mlp.c_proj.") {
                map.insert(format!("{prefix}.mlp.fc2.{fc}"), t);
            } else if let Some(out) = tail.strip_prefix("attn.out_proj.") {
                map.insert(format!("{prefix}.self_attn.out_proj.{out}"), t);
            } else if tail == "attn.in_proj_weight" || tail == "attn.in_proj_bias" {
                let suffix = if tail.ends_with("weight") {
                    "weight"
                } else {
                    "bias"
                };
                let chunks = t.chunk(3, 0).map_err(|e| e.to_string())?;
                if chunks.len() == 3 {
                    map.insert(
                        format!("{prefix}.self_attn.q_proj.{suffix}"),
                        chunks[0].clone(),
                    );
                    map.insert(
                        format!("{prefix}.self_attn.k_proj.{suffix}"),
                        chunks[1].clone(),
                    );
                    map.insert(
                        format!("{prefix}.self_attn.v_proj.{suffix}"),
                        chunks[2].clone(),
                    );
                }
            }
        }
    }
    Ok(())
}

pub fn load_unet_from_safetensors(
    model_path: &Path,
    lora_path: Option<&Path>,
    lora_scale: f32,
    device: &Device,
    dtype: DType,
) -> Result<UNet2DConditionModel, String> {
    let mmap = unsafe { candle::safetensors::MmapedSafetensors::new(model_path) }
        .map_err(|e| format!("Failed to mmap safetensors {}: {e}", model_path.display()))?;
    let all_names: Vec<String> = mmap.tensors().into_iter().map(|(n, _)| n).collect();
    let is_sdxl = all_names
        .iter()
        .any(|n| n.starts_with("conditioner.embedders.1.") || n.contains("add_embedding"));

    let mut unet_map = HashMap::new();
    for name in &all_names {
        if name.starts_with("model.diffusion_model.") {
            let tensor = mmap.load(name, device).map_err(|e| e.to_string())?;
            let mut t = if tensor.dtype() != dtype {
                tensor.to_dtype(dtype).map_err(|e| e.to_string())?
            } else {
                tensor
            };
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
    if unet_map.is_empty() {
        return Err(format!(
            "No model.diffusion_model.* tensors in {}",
            model_path.display()
        ));
    }
    if let Some(lora) = lora_path {
        if lora.is_file() {
            let mut empty_clip = HashMap::new();
            let _ = apply_lora_to_maps(
                lora,
                lora_scale,
                &mut empty_clip,
                &mut unet_map,
                device,
                dtype,
            )?;
        }
    }
    let vs_unet = VarBuilder::from_tensors(unet_map, dtype, device);
    let cfg = if is_sdxl {
        sdxl_unet_config(Some(1))
    } else {
        sd15_unet_config()
    };
    UNet2DConditionModel::new(vs_unet, 4, 4, false, cfg)
        .map_err(|e| format!("Failed to build UNet2D: {e}"))
}

pub fn tensor_to_f32_le_bytes(t: &Tensor) -> Result<Vec<u8>, String> {
    let data = t
        .to_dtype(DType::F32)
        .and_then(|x| x.to_device(&Device::Cpu))
        .and_then(|x| x.flatten_all())
        .and_then(|x| x.to_vec1::<f32>())
        .map_err(|e| e.to_string())?;
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(bytes)
}

pub fn f32_le_bytes_to_tensor(
    bytes: &[u8],
    shape: &[usize],
    device: &Device,
    dtype: DType,
) -> Result<Tensor, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err("Invalid f32 byte buffer length".into());
    }
    let mut floats = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.as_chunks::<4>().0 {
        floats.push(f32::from_le_bytes(*chunk));
    }
    Tensor::from_vec(floats, shape, device)
        .and_then(|t| t.to_dtype(dtype))
        .map_err(|e| e.to_string())
}

pub(crate) fn load_clip_tokenizer() -> Result<tokenizers::Tokenizer, String> {
    let mut candidates = Vec::new();
    if let Some(dir) = std::env::var_os("ZIGMA_CLIP_TOKENIZER_DIR") {
        candidates.push(PathBuf::from(dir));
    }
    candidates.push(PathBuf::from("assets/clip_tokenizer"));
    if let Some(ws) = std::env::var_os("ZIGMA_WORKSPACE_DIR") {
        candidates.push(PathBuf::from(ws).join("assets/clip_tokenizer"));
    }
    let dir = candidates
        .into_iter()
        .find(|d| d.join("vocab.json").is_file() && d.join("merges.txt").is_file())
        .ok_or_else(|| {
            "CLIP tokenizer vocab.json / merges.txt not found in assets/clip_tokenizer".to_string()
        })?;

    let bpe = BPE::from_file(
        &dir.join("vocab.json").to_string_lossy(),
        &dir.join("merges.txt").to_string_lossy(),
    )
    .build()
    .map_err(|e| format!("Failed to build CLIP BPE tokenizer: {e}"))?;

    let mut tok = tokenizers::Tokenizer::new(bpe);
    tok.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
    ));
    tok.add_special_tokens(&[
        AddedToken::from("<|startoftext|>", true),
        AddedToken::from("<|endoftext|>", true),
    ]);
    let _ = tok.with_truncation(Some(TruncationParams {
        max_length: 75,
        ..Default::default()
    }));
    tok.with_padding(Some(PaddingParams {
        strategy: PaddingStrategy::Fixed(77),
        pad_id: 49407,
        pad_token: "<|endoftext|>".into(),
        ..Default::default()
    }));
    Ok(tok)
}

pub(crate) fn encode_clip_prompt(
    tok: &tokenizers::Tokenizer,
    clip: &ClipTextTransformer,
    prompt: &str,
    device: &Device,
) -> Result<Tensor, String> {
    let bos = 49406u32;
    let eos = 49407u32;
    let enc = tok
        .encode(prompt, false)
        .map_err(|e| format!("CLIP encode error: {e}"))?;
    let mut ids = Vec::with_capacity(77);
    ids.push(bos);
    for &id in enc.get_ids().iter().take(75) {
        ids.push(id);
    }
    while ids.len() < 77 {
        ids.push(eos);
    }
    let input = Tensor::new(ids.as_slice(), device)
        .and_then(|t| t.unsqueeze(0))
        .map_err(|e| format!("CLIP tensor error: {e}"))?;
    clip.forward(&input)
        .map_err(|e| format!("CLIP forward error: {e}"))
}

pub(crate) fn remap_vae_key(ldm_key: &str) -> String {
    let mut k = ldm_key
        .strip_prefix("first_stage_model.")
        .unwrap_or(ldm_key)
        .to_string();
    k = k.replace("encoder.norm_out.", "encoder.conv_norm_out.");
    k = k.replace("decoder.norm_out.", "decoder.conv_norm_out.");
    k = k.replace(".nin_shortcut.", ".conv_shortcut.");

    // Mid blocks
    for prefix in ["encoder.mid", "decoder.mid"] {
        k = k.replace(
            &format!("{prefix}.block_1."),
            &format!("{prefix}_block.resnets.0."),
        );
        k = k.replace(
            &format!("{prefix}.block_2."),
            &format!("{prefix}_block.resnets.1."),
        );
        k = k.replace(
            &format!("{prefix}.attn_1.norm."),
            &format!("{prefix}_block.attentions.0.group_norm."),
        );
        k = k.replace(
            &format!("{prefix}.attn_1.q."),
            &format!("{prefix}_block.attentions.0.to_q."),
        );
        k = k.replace(
            &format!("{prefix}.attn_1.k."),
            &format!("{prefix}_block.attentions.0.to_k."),
        );
        k = k.replace(
            &format!("{prefix}.attn_1.v."),
            &format!("{prefix}_block.attentions.0.to_v."),
        );
        k = k.replace(
            &format!("{prefix}.attn_1.proj_out."),
            &format!("{prefix}_block.attentions.0.to_out.0."),
        );
    }

    // Encoder down blocks
    for i in 0..4 {
        k = k.replace(
            &format!("encoder.down.{i}.block."),
            &format!("encoder.down_blocks.{i}.resnets."),
        );
        k = k.replace(
            &format!("encoder.down.{i}.downsample."),
            &format!("encoder.down_blocks.{i}.downsamplers.0."),
        );
    }

    // Decoder up blocks (LDM reverses order 3..0 -> Diffusers 0..3)
    for i in 0..4 {
        let rev = 3 - i;
        k = k.replace(
            &format!("decoder.up.{i}.block."),
            &format!("decoder.up_blocks.{rev}.resnets."),
        );
        k = k.replace(
            &format!("decoder.up.{i}.upsample."),
            &format!("decoder.up_blocks.{rev}.upsamplers.0."),
        );
    }

    k
}

fn remap_unet_inner(s: &str) -> String {
    s.replace(".in_layers.0.", ".norm1.")
        .replace(".in_layers.2.", ".conv1.")
        .replace(".out_layers.0.", ".norm2.")
        .replace(".out_layers.3.", ".conv2.")
        .replace(".emb_layers.1.", ".time_emb_proj.")
        .replace(".skip_connection.", ".conv_shortcut.")
}

pub(crate) fn remap_unet_key(ldm_key: &str) -> String {
    let k = ldm_key
        .strip_prefix("model.diffusion_model.")
        .unwrap_or(ldm_key);

    if let Some(rest) = k.strip_prefix("time_embed.0.") {
        return format!("time_embedding.linear_1.{rest}");
    }
    if let Some(rest) = k.strip_prefix("time_embed.2.") {
        return format!("time_embedding.linear_2.{rest}");
    }
    if let Some(rest) = k.strip_prefix("input_blocks.0.0.") {
        return format!("conv_in.{rest}");
    }
    if let Some(rest) = k.strip_prefix("out.0.") {
        return format!("conv_norm_out.{rest}");
    }
    if let Some(rest) = k.strip_prefix("out.2.") {
        return format!("conv_out.{rest}");
    }
    if let Some(rest) = k.strip_prefix("middle_block.0.") {
        return remap_unet_inner(&format!("mid_block.resnets.0.{rest}"));
    }
    if let Some(rest) = k.strip_prefix("middle_block.1.") {
        return format!("mid_block.attentions.0.{rest}");
    }
    if let Some(rest) = k.strip_prefix("middle_block.2.") {
        return remap_unet_inner(&format!("mid_block.resnets.1.{rest}"));
    }

    if let Some(rest) = k.strip_prefix("input_blocks.") {
        if let Some((idx_str, after_idx)) = rest.split_once('.') {
            if let Ok(idx) = idx_str.parse::<usize>() {
                if (1..=11).contains(&idx) {
                    let block_id = (idx - 1) / 3;
                    let layer_id = (idx - 1) % 3;
                    if let Some((sub_str, tail)) = after_idx.split_once('.') {
                        if layer_id == 2 && sub_str == "0" {
                            let tail = tail.strip_prefix("op.").unwrap_or(tail);
                            return format!("down_blocks.{block_id}.downsamplers.0.conv.{tail}");
                        } else if sub_str == "0" {
                            return remap_unet_inner(&format!(
                                "down_blocks.{block_id}.resnets.{layer_id}.{tail}"
                            ));
                        } else if sub_str == "1" {
                            return format!("down_blocks.{block_id}.attentions.{layer_id}.{tail}");
                        }
                    }
                }
            }
        }
    }

    if let Some(rest) = k.strip_prefix("output_blocks.") {
        if let Some((idx_str, after_idx)) = rest.split_once('.') {
            if let Ok(idx) = idx_str.parse::<usize>() {
                if idx <= 11 {
                    let block_id = idx / 3;
                    let layer_id = idx % 3;
                    if let Some((sub_str, tail)) = after_idx.split_once('.') {
                        if sub_str == "0" {
                            return remap_unet_inner(&format!(
                                "up_blocks.{block_id}.resnets.{layer_id}.{tail}"
                            ));
                        } else if sub_str == "1" {
                            if block_id == 0 {
                                return format!("up_blocks.{block_id}.upsamplers.0.{tail}");
                            } else {
                                return format!(
                                    "up_blocks.{block_id}.attentions.{layer_id}.{tail}"
                                );
                            }
                        } else if sub_str == "2" {
                            return format!("up_blocks.{block_id}.upsamplers.0.{tail}");
                        }
                    }
                }
            }
        }
    }

    remap_unet_inner(k)
}

/// Maps a Kohya `lora_unet_*` base tensor prefix back to the Diffusers UNet weight key.
pub fn kohya_base_to_unet_weight_key(base: &str) -> Option<String> {
    let rest = base.strip_prefix("lora_unet_")?;
    let candidate = rest
        .replace("_resnets_", ".resnets.")
        .replace("_attentions_", ".attentions.")
        .replace("_transformer_blocks_", ".transformer_blocks.")
        .replace("_downsamplers_0_", ".downsamplers.0.")
        .replace("_upsamplers_0_", ".upsamplers.0.")
        .replace("down_blocks_", "down_blocks.")
        .replace("mid_block_", "mid_block.")
        .replace("up_blocks_", "up_blocks.")
        .replace("_attn1_", ".attn1.")
        .replace("_attn2_", ".attn2.")
        .replace("_ff_net_", ".ff.net.")
        .replace(".to_out_0", ".to_out.0")
        .replace("_to_out_0", ".to_out.0");
    Some(format!("{candidate}.weight"))
}

pub(crate) fn apply_lora_to_maps(
    lora_path: &Path,
    scale: f32,
    clip_map: &mut HashMap<String, Tensor>,
    unet_map: &mut HashMap<String, Tensor>,
    device: &Device,
    dtype: DType,
) -> Result<usize, String> {
    if scale.abs() < 1e-6 {
        return Ok(0);
    }
    let lora_tensors = candle::safetensors::load(lora_path, device)
        .map_err(|e| format!("Failed to load LoRA {}: {e}", lora_path.display()))?;

    let mut applied = 0usize;
    let mut bases = Vec::new();
    for k in lora_tensors.keys() {
        if let Some(base) = k.strip_suffix(".lora_down.weight") {
            bases.push(base.to_string());
        }
    }

    for base in bases {
        let Some(down) = lora_tensors.get(&format!("{base}.lora_down.weight")) else {
            continue;
        };
        let Some(up) = lora_tensors.get(&format!("{base}.lora_up.weight")) else {
            continue;
        };
        let rank = down.dims()[0].max(1) as f64;
        let alpha = lora_tensors
            .get(&format!("{base}.alpha"))
            .and_then(|t| t.to_dtype(DType::F32).ok())
            .and_then(|t| t.to_scalar::<f32>().ok())
            .map(f64::from)
            .unwrap_or(rank);
        let factor = (alpha / rank) * f64::from(scale);

        // Compute delta = (up @ down) * factor
        let delta = if up.rank() == 2 && down.rank() == 2 {
            up.to_dtype(DType::F32)
                .and_then(|u| u.matmul(&down.to_dtype(DType::F32)?))
                .and_then(|d| d * factor)
                .and_then(|d| d.to_dtype(dtype))
        } else if up.rank() == 4 && down.rank() == 4 {
            let (out_c, r, k1, k2) = up.dims4().map_err(|e| e.to_string())?;
            let (_, in_c, dk1, dk2) = down.dims4().map_err(|e| e.to_string())?;
            if k1 == 1 && k2 == 1 && dk1 == 1 && dk2 == 1 {
                let u2 = up.reshape((out_c, r)).map_err(|e| e.to_string())?;
                let d2 = down.reshape((r, in_c)).map_err(|e| e.to_string())?;
                u2.to_dtype(DType::F32)
                    .and_then(|u| u.matmul(&d2.to_dtype(DType::F32)?))
                    .and_then(|m| m * factor)
                    .and_then(|m| m.reshape((out_c, in_c, 1, 1)))
                    .and_then(|m| m.to_dtype(dtype))
            } else {
                continue;
            }
        } else {
            continue;
        };
        let Ok(delta) = delta else {
            continue;
        };

        // Match Diffusers-style or LDM-style Kohya LoRA keys
        let target_key = if let Some(w_key) = kohya_base_to_unet_weight_key(&base) {
            if unet_map.contains_key(&w_key) {
                if let Some(orig) = unet_map.get_mut(&w_key) {
                    if orig.dims() == delta.dims() {
                        if let Ok(updated) = orig.broadcast_add(&delta) {
                            *orig = updated;
                            applied += 1;
                        }
                    }
                }
                continue;
            }
            w_key
        } else if let Some(rest) = base.strip_prefix("lora_te_text_model_") {
            let candidate = format!(
                "text_model.{}",
                rest.replace("encoder_layers_", "encoder.layers.")
                    .replace("_self_attn_", ".self_attn.")
                    .replace("_mlp_", ".mlp.")
            );
            let w_key = format!("{candidate}.weight");
            if let Some(orig) = clip_map.get_mut(&w_key) {
                if orig.dims() == delta.dims() {
                    if let Ok(updated) = orig.broadcast_add(&delta) {
                        *orig = updated;
                        applied += 1;
                    }
                }
            }
            continue;
        } else {
            continue;
        };
        let _ = target_key;
    }

    Ok(applied)
}

pub(crate) fn latent_to_quick_preview(latent: &Tensor) -> Result<SdImageBuffer, String> {
    let lat = latent
        .i(0)
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.to_device(&Device::Cpu))
        .map_err(|e| e.to_string())?;
    let (_, lh, lw) = lat.dims3().map_err(|e| e.to_string())?;
    let flat = lat
        .flatten_all()
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| e.to_string())?;
    let plane = lh * lw;

    let mut rgba = Vec::with_capacity(lh * lw * 4);
    for y in 0..lh {
        for x in 0..lw {
            let idx = y * lw + x;
            let c0 = flat[idx];
            let c1 = flat[plane + idx];
            let c2 = flat[2 * plane + idx];
            let c3 = flat[3 * plane + idx];

            let r =
                ((0.298 * c0 + 0.187 * c1 - 0.158 * c2 - 0.184 * c3) * 0.5 + 0.5).clamp(0.0, 1.0);
            let g =
                ((0.207 * c0 + 0.286 * c1 + 0.189 * c2 - 0.271 * c3) * 0.5 + 0.5).clamp(0.0, 1.0);
            let b =
                ((0.208 * c0 + 0.173 * c1 + 0.264 * c2 - 0.473 * c3) * 0.5 + 0.5).clamp(0.0, 1.0);
            rgba.push((r * 255.0) as u8);
            rgba.push((g * 255.0) as u8);
            rgba.push((b * 255.0) as u8);
            rgba.push(255);
        }
    }

    Ok(SdImageBuffer {
        width: lw as u32,
        height: lh as u32,
        rgba,
    })
}

pub(crate) fn tensor_to_rgba(img: &Tensor) -> Result<SdImageBuffer, String> {
    let img = img
        .i(0)
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.to_device(&Device::Cpu))
        .map_err(|e| e.to_string())?;
    let (c, h, w) = img.dims3().map_err(|e| e.to_string())?;
    if c < 3 {
        return Err(format!("Expected 3 RGB channels from VAE, got {c}"));
    }
    let data = img
        .flatten_all()
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| e.to_string())?;
    let plane = h * w;
    let mut rgba = Vec::with_capacity(h * w * 4);
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let r = ((data[idx] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            let g = ((data[plane + idx] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            let b = ((data[2 * plane + idx] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            rgba.push(r);
            rgba.push(g);
            rgba.push(b);
            rgba.push(255);
        }
    }
    Ok(SdImageBuffer {
        width: w as u32,
        height: h as u32,
        rgba,
    })
}

pub fn run_safetensors_sd_pipeline<F>(
    params: &SdGenerationParams,
    mut on_step: F,
) -> Result<SdGenerationOutput, String>
where
    F: FnMut(usize, usize, f64, Option<SdImageBuffer>),
{
    run_safetensors_sd_pipeline_with_events(params, |event| {
        if let SdPipelineEvent::DenoiseStep {
            step,
            total_steps,
            step_ms,
            preview,
        } = event
        {
            on_step(step, total_steps, step_ms, preview);
        }
    })
}

pub fn run_safetensors_sd_pipeline_with_events<F>(
    params: &SdGenerationParams,
    mut on_event: F,
) -> Result<SdGenerationOutput, String>
where
    F: FnMut(SdPipelineEvent),
{
    let width = (params.width / 8).max(32) * 8;
    let height = (params.height / 8).max(32) * 8;

    // Fast path: Pure Lanczos3 upscale when init_image is set and denoise <= 0.01
    if let Some(ref init_path) = params.init_image {
        if !init_path.is_file() {
            return Err(format!("Init image not found: {}", init_path.display()));
        }
        if params.denoise <= 0.01 {
            let t0 = std::time::Instant::now();
            let image = upscale_image_lanczos(init_path, width as u32, height as u32)?;
            let stage_timings = SdStageTimings {
                vae_decode_ms: t0.elapsed().as_secs_f64() * 1000.0,
                ..Default::default()
            };
            return Ok(SdGenerationOutput {
                image,
                device_label: "CPU (Lanczos3 Super-Res)".into(),
                architecture: "Lanczos3 Upscale".into(),
                stage_timings,
                fallback_events: Vec::new(),
            });
        }
    }

    if !params.model_path.is_file() {
        return Err(format!(
            "Model file not found: {}",
            params.model_path.display()
        ));
    }

    if crate::inference::gguf_loader::is_gguf_file(&params.model_path) {
        let meta_desc =
            match crate::inference::gguf_loader::inspect_gguf_metadata(&params.model_path) {
                Ok(meta) => format!(
                    "GGUF architecture='{}', name='{}', {} tensors",
                    meta.architecture,
                    meta.name.as_deref().unwrap_or("unnamed"),
                    meta.tensor_count
                ),
                Err(e) => format!("GGUF file (header inspection note: {e})"),
            };
        return Err(format!(
            "Cannot load {} with the SD1.5/SDXL Safetensors pipeline ({meta_desc}). \
             SD1.5/SDXL Image Studio T2I requires a bundled .safetensors checkpoint (UNet + CLIP + VAE). \
             For LTX-Video .gguf models, switch Mode to '🚀 LTX-Video 2B'; for LLM .gguf models (Qwen/Llama/Gemma/Phi), use '🤖 Agent Chat' or 'Inference / WGSL'. \
             (Standalone DiT GGUFs like Qwen-Image/Flux require a separate text encoder + VAE pipeline.)",
            params.model_path.display()
        ));
    }

    // Collect primary + chained extra LoRAs in application order
    let mut active_loras: Vec<(PathBuf, f32)> = Vec::new();
    if let Some(ref lora) = params.lora_path {
        if !lora.is_file() {
            return Err(format!("LoRA file not found: {}", lora.display()));
        }
        active_loras.push((lora.clone(), params.lora_scale));
    }
    for (extra_path, extra_scale) in &params.extra_loras {
        if !extra_path.is_file() {
            return Err(format!(
                "Extra LoRA file not found: {}",
                extra_path.display()
            ));
        }
        active_loras.push((extra_path.clone(), *extra_scale));
    }

    let mut scheduler = build_sd_scheduler_seeded(
        &params.sampler,
        &params.scheduler,
        params.steps,
        params.seed,
    )?;
    let mut stage_timings = SdStageTimings::default();
    let mut fallback_events = Vec::new();

    let cache_key = SdCacheKey {
        model_path: params.model_path.clone(),
        model_mtime_secs: file_mtime_secs(&params.model_path),
        loras: active_loras
            .iter()
            .map(|(p, s)| (p.clone(), (*s * 1000.0).round() as i32))
            .collect(),
    };

    let cache_lock = SD_MODEL_CACHE.get_or_init(|| Mutex::new(None));
    let mut cache_guard = cache_lock
        .lock()
        .map_err(|_| "SD model cache lock poisoned".to_string())?;

    let cache_hit = cache_guard
        .as_ref()
        .is_some_and(|cached| cached.key == cache_key);

    if !cache_hit {
        // Drop any previous cached model first to free GPU memory before allocating new weights
        *cache_guard = None;
        let (device, dtype, device_label) = select_candle_device();

        on_event(SdPipelineEvent::StageStarted {
            stage: SdPipelineStage::CheckpointLoad,
            status: format!("Loading checkpoint {}...", params.model_path.display()),
        });
        let t_ckpt = std::time::Instant::now();

        let mmap = unsafe { candle::safetensors::MmapedSafetensors::new(&params.model_path) }
            .map_err(|e| {
                format!(
                    "Failed to mmap safetensors {}: {e}",
                    params.model_path.display()
                )
            })?;
        let all_names: Vec<String> = mmap.tensors().into_iter().map(|(n, _)| n).collect();
        let is_sdxl = all_names
            .iter()
            .any(|n| n.starts_with("conditioner.embedders.1.") || n.contains("add_embedding"));

        let mut clip_map = HashMap::new();
        let mut clip2_map = HashMap::new();
        for name in &all_names {
            if let Some(rest) = name
                .strip_prefix("cond_stage_model.transformer.")
                .or_else(|| name.strip_prefix("conditioner.embedders.0.transformer."))
            {
                let tensor = mmap.load(name, &device).map_err(|e| e.to_string())?;
                let t = if tensor.dtype() != dtype {
                    tensor.to_dtype(dtype).map_err(|e| e.to_string())?
                } else {
                    tensor
                };
                clip_map.insert(rest.to_string(), t);
            } else if is_sdxl && name.starts_with("conditioner.embedders.1.model.") {
                let tensor = mmap.load(name, &device).map_err(|e| e.to_string())?;
                let t = if tensor.dtype() != dtype {
                    tensor.to_dtype(dtype).map_err(|e| e.to_string())?
                } else {
                    tensor
                };
                insert_sdxl_clip2_tensor(&mut clip2_map, name, t)?;
            }
        }

        let has_unet = all_names
            .iter()
            .any(|n| n.starts_with("model.diffusion_model."));
        let has_vae = all_names
            .iter()
            .any(|n| n.starts_with("first_stage_model."));
        if !has_unet || !has_vae || clip_map.is_empty() || (is_sdxl && clip2_map.is_empty()) {
            return Err(format!(
                "Checkpoint {} is missing LDM components (is_sdxl={}, clip1={}, clip2={}, vae={}, unet={}).",
                params.model_path.display(),
                is_sdxl,
                clip_map.len(),
                clip2_map.len(),
                has_vae,
                has_unet
            ));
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

        let tokenizer = load_clip_tokenizer()?;
        let vs_clip = VarBuilder::from_tensors(clip_map, dtype, &device);
        let clip1 = ClipTextTransformer::new(vs_clip, &sd_cfg.clip)
            .map_err(|e| format!("Failed to build CLIP transformer: {e}"))?;
        let clip2 = if is_sdxl {
            if let Some(ref clip2_cfg) = sd_cfg.clip2 {
                let vs_clip2 = VarBuilder::from_tensors(clip2_map, dtype, &device);
                Some(
                    ClipTextTransformer::new(vs_clip2, clip2_cfg)
                        .map_err(|e| format!("Failed to build SDXL OpenCLIP-2: {e}"))?,
                )
            } else {
                None
            }
        } else {
            None
        };

        // Stream UNet from mmap & Apply all chained LoRAs
        on_event(SdPipelineEvent::StageStarted {
            stage: SdPipelineStage::UnetLoad,
            status: "Loading UNet2D weights into GPU cache...".into(),
        });
        let t_unet = std::time::Instant::now();
        let mut unet_map = HashMap::new();
        for name in &all_names {
            if name.starts_with("model.diffusion_model.") {
                let tensor = mmap.load(name, &device).map_err(|e| e.to_string())?;
                let mut t = if tensor.dtype() != dtype {
                    tensor.to_dtype(dtype).map_err(|e| e.to_string())?
                } else {
                    tensor
                };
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
        stage_timings.unet_load_ms = t_unet.elapsed().as_secs_f64() * 1000.0;

        if !active_loras.is_empty() {
            on_event(SdPipelineEvent::StageStarted {
                stage: SdPipelineStage::LoraApply,
                status: format!("Applying {} LoRA adapter(s)...", active_loras.len()),
            });
            let t_lora = std::time::Instant::now();
            let mut empty_clip = HashMap::new();
            for (lora_path, lora_scale) in &active_loras {
                let _ = apply_lora_to_maps(
                    lora_path,
                    *lora_scale,
                    &mut empty_clip,
                    &mut unet_map,
                    &device,
                    dtype,
                )?;
            }
            let lora_ms = t_lora.elapsed().as_secs_f64() * 1000.0;
            stage_timings.lora_apply_ms = Some(lora_ms);
            on_event(SdPipelineEvent::StageCompleted {
                stage: SdPipelineStage::LoraApply,
                elapsed_ms: lora_ms,
            });
        }

        let t_unet_build = std::time::Instant::now();
        let vs_unet = VarBuilder::from_tensors(unet_map, dtype, &device);
        let unet_cfg = if is_sdxl {
            sdxl_unet_config(Some(1))
        } else {
            sd15_unet_config()
        };
        let unet = UNet2DConditionModel::new(vs_unet, 4, 4, false, unet_cfg)
            .map_err(|e| format!("Failed to build UNet2D: {e}"))?;
        stage_timings.unet_load_ms += t_unet_build.elapsed().as_secs_f64() * 1000.0;
        on_event(SdPipelineEvent::StageCompleted {
            stage: SdPipelineStage::UnetLoad,
            elapsed_ms: stage_timings.unet_load_ms,
        });

        let mut vae_map = HashMap::new();
        for name in &all_names {
            if name.starts_with("first_stage_model.") {
                let tensor = mmap.load(name, &device).map_err(|e| e.to_string())?;
                let t = if tensor.dtype() != dtype {
                    tensor.to_dtype(dtype).map_err(|e| e.to_string())?
                } else {
                    tensor
                };
                vae_map.insert(remap_vae_key(name), t);
            }
        }
        let vae_cfg = candle_transformers::models::stable_diffusion::vae::AutoEncoderKLConfig {
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            latent_channels: 4,
            norm_num_groups: 32,
            use_quant_conv: true,
            use_post_quant_conv: true,
        };
        let vs_vae = VarBuilder::from_tensors(vae_map, dtype, &device);
        let vae = AutoEncoderKL::new(vs_vae, 3, 3, vae_cfg)
            .map_err(|e| format!("Failed to build VAE: {e}"))?;

        *cache_guard = Some(CachedSdModels {
            key: cache_key,
            is_sdxl,
            device,
            dtype,
            device_label,
            tokenizer,
            clip1,
            clip2,
            unet,
            vae,
        });
    } else {
        on_event(SdPipelineEvent::StageStarted {
            stage: SdPipelineStage::CheckpointLoad,
            status: "GPU cache hit — reusing resident CLIP, UNet & VAE!".into(),
        });
        on_event(SdPipelineEvent::StageCompleted {
            stage: SdPipelineStage::CheckpointLoad,
            elapsed_ms: 0.1,
        });
    }

    let cached = cache_guard
        .as_ref()
        .ok_or_else(|| "SD model cache unexpectedly empty".to_string())?;
    let is_sdxl = cached.is_sdxl;
    let device = cached.device.clone();
    let dtype = cached.dtype;
    let device_label = cached.device_label;
    let vae_scale = if is_sdxl { 0.13025 } else { 0.18215 };

    // 1. CLIP Text Encode (using resident CLIP weights)
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::ClipPositive,
        status: "Encoding positive conditioning (CLIP)...".into(),
    });
    let t_pos = std::time::Instant::now();
    let mut pos_emb =
        encode_clip_prompt(&cached.tokenizer, &cached.clip1, &params.prompt, &device)?;
    stage_timings.clip_pos_ms = t_pos.elapsed().as_secs_f64() * 1000.0;

    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::ClipNegative,
        status: "Encoding negative conditioning (CLIP)...".into(),
    });
    let t_neg = std::time::Instant::now();
    let mut neg_emb = encode_clip_prompt(
        &cached.tokenizer,
        &cached.clip1,
        &params.negative_prompt,
        &device,
    )?;
    stage_timings.clip_neg_ms = t_neg.elapsed().as_secs_f64() * 1000.0;

    if let Some(ref clip2_model) = cached.clip2 {
        let t_pos2 = std::time::Instant::now();
        let pos2 = encode_clip_prompt(&cached.tokenizer, clip2_model, &params.prompt, &device)?;
        pos_emb = Tensor::cat(&[&pos_emb, &pos2], candle::D::Minus1)
            .map_err(|e| format!("SDXL CLIP concat error: {e}"))?;
        stage_timings.clip_pos_ms += t_pos2.elapsed().as_secs_f64() * 1000.0;

        let t_neg2 = std::time::Instant::now();
        let neg2 = encode_clip_prompt(
            &cached.tokenizer,
            clip2_model,
            &params.negative_prompt,
            &device,
        )?;
        neg_emb = Tensor::cat(&[&neg_emb, &neg2], candle::D::Minus1)
            .map_err(|e| format!("SDXL CLIP concat error: {e}"))?;
        stage_timings.clip_neg_ms += t_neg2.elapsed().as_secs_f64() * 1000.0;
    }
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::ClipPositive,
        elapsed_ms: stage_timings.clip_pos_ms,
    });
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::ClipNegative,
        elapsed_ms: stage_timings.clip_neg_ms,
    });

    let text_embeddings =
        Tensor::cat(&[&neg_emb, &pos_emb], 0).map_err(|e| format!("CLIP concat error: {e}"))?;

    // Optional Remote Worker CFG Split (SD 1.5: Unconditional branch on worker, Conditional local)
    let mut final_device_label = if cache_hit {
        format!("{device_label} [cached]")
    } else {
        device_label.to_string()
    };
    let rt = if !is_sdxl && params.worker_endpoint.is_some() {
        Some(
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| format!("Failed to build remote worker tokio runtime: {e}"))?,
        )
    } else {
        None
    };
    let mut remote_session: Option<(
        crate::training::distributed::DistributedCoordinatorClient,
        String,
    )> = None;
    if let Some(ref ep) = params.worker_endpoint {
        if is_sdxl {
            let reason = format!(
                "Remote CFG split ({ep}) supports SD1.5 only; falling back to local SDXL execution"
            );
            tracing::warn!("{reason}");
            final_device_label = format!("{device_label} (local fallback: SDXL)");
            fallback_events.push(reason.clone());
            on_event(SdPipelineEvent::RemoteFallback {
                reason,
                device_label: final_device_label.clone(),
            });
        } else if let Some(ref runtime) = rt {
            let neg_bytes = tensor_to_f32_le_bytes(&neg_emb)?;
            let sid = format!("diff_{}", params.seed);
            let model_str = params.model_path.to_string_lossy().to_string();
            let lora_str = params
                .lora_path
                .as_ref()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default();
            let res: Result<_, String> = runtime.block_on(async {
                let mut client =
                    crate::training::distributed::DistributedCoordinatorClient::connect(ep.clone())
                        .await
                        .map_err(|e| e.to_string())?;
                let resp = client
                    .init_diffusion_worker(
                        &sid,
                        &model_str,
                        &lora_str,
                        params.lora_scale,
                        neg_bytes,
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                Ok((client, sid, resp))
            });
            match res {
                Ok((client, sid, resp)) if resp.ready => {
                    final_device_label = format!("{device_label} + {}", resp.device_label);
                    remote_session = Some((client, sid));
                }
                Ok((_, _, resp)) => {
                    let reason = format!(
                        "Remote diffusion worker {} not ready ({}); falling back to local execution",
                        ep, resp.device_label
                    );
                    tracing::warn!("{reason}");
                    final_device_label = format!("{device_label} (local fallback: worker unready)");
                    fallback_events.push(reason.clone());
                    on_event(SdPipelineEvent::RemoteFallback {
                        reason,
                        device_label: final_device_label.clone(),
                    });
                }
                Err(err) => {
                    let reason = format!(
                        "Remote diffusion worker {ep} connect/init failed ({err}); falling back to local execution"
                    );
                    tracing::warn!("{reason}");
                    final_device_label = format!("{device_label} (local fallback: init failed)");
                    fallback_events.push(reason.clone());
                    on_event(SdPipelineEvent::RemoteFallback {
                        reason,
                        device_label: final_device_label.clone(),
                    });
                }
            }
        }
    }

    let all_timesteps = scheduler.timesteps().to_vec();

    // 3. Seeded Initial Latents (T2I Gaussian noise OR Img2Img/Upscale VAE encode + add_noise)
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::LatentInit,
        status: if params.init_image.is_some() {
            format!(
                "Encoding init image & adding noise (denoise {:.2}) at {}x{}...",
                params.denoise, width, height
            )
        } else {
            format!("Initializing {}x{} seeded latent...", width, height)
        },
    });
    let t_latent = std::time::Instant::now();
    let lh = height / 8;
    let lw = width / 8;
    let n_elems = 4 * lh * lw;
    let mut rng = StdRng::seed_from_u64(params.seed);
    let mut noise_vec = Vec::with_capacity(n_elems);
    while noise_vec.len() < n_elems {
        let u1: f32 = rng.random::<f32>().max(1e-7);
        let u2: f32 = rng.random::<f32>();
        let mag = (-2.0 * u1.ln()).sqrt();
        let angle = 2.0 * std::f32::consts::PI * u2;
        noise_vec.push(mag * angle.cos());
        if noise_vec.len() < n_elems {
            noise_vec.push(mag * angle.sin());
        }
    }
    let base_noise = Tensor::from_vec(noise_vec, (1, 4, lh, lw), &device)
        .map_err(|e| format!("Latent noise error: {e}"))?;

    let (mut latents, timesteps) = if let Some(ref init_path) = params.init_image {
        let denoise = params.denoise.clamp(0.05, 1.0);
        let total = all_timesteps.len().max(1);
        let active_steps = ((total as f32 * denoise).round() as usize).clamp(1, total);
        let start_idx = total.saturating_sub(active_steps);
        let sliced = all_timesteps[start_idx..].to_vec();
        let init_lat = encode_init_image_latent(
            init_path,
            &cached.vae,
            width,
            height,
            vae_scale,
            dtype,
            &device,
        )?;
        let first_t = sliced.first().copied().unwrap_or(0);
        let noise_cast = base_noise.to_dtype(dtype).map_err(|e| e.to_string())?;
        let noisy = scheduler
            .add_noise(&init_lat, noise_cast, first_t)
            .map_err(|e| format!("Img2Img add_noise error: {e}"))?;
        (noisy, sliced)
    } else {
        let init_lat = (&base_noise * scheduler.init_noise_sigma())
            .and_then(|t| t.to_dtype(dtype))
            .map_err(|e| format!("Latent init error: {e}"))?;
        (init_lat, all_timesteps)
    };

    stage_timings.latent_init_ms = t_latent.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::LatentInit,
        elapsed_ms: stage_timings.latent_init_ms,
    });

    // 4. Denoising Loop
    let total_steps = timesteps.len().max(1);
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::Denoise,
        status: format!(
            "Denoising {} steps ({} / {}) on {}...",
            total_steps, params.sampler, params.scheduler, final_device_label
        ),
    });
    let t_denoise = std::time::Instant::now();
    for (idx, &t) in timesteps.iter().enumerate() {
        if params
            .cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
        {
            return Err("Generation cancelled by user.".into());
        }
        let step_t0 = std::time::Instant::now();
        let (noise_uncond, noise_text) = if let (Some((ref mut client, ref sid)), Some(runtime)) =
            (&mut remote_session, &rt)
        {
            let scaled_single = scheduler
                .scale_model_input(latents.clone(), t)
                .map_err(|e| e.to_string())?;
            let lat_bytes = tensor_to_f32_le_bytes(&scaled_single)?;

            let (remote_res, local_res) = std::thread::scope(|s| {
                let r_handle =
                    s.spawn(|| {
                        runtime.block_on(client.step_diffusion_unet(
                            sid, t as f64, 1, 4, lh as u32, lw as u32, lat_bytes,
                        ))
                    });
                let l_res = cached.unet.forward(&scaled_single, t as f64, &pos_emb);
                let r_res = r_handle.join().unwrap_or_else(|_| {
                    Err(crate::training::distributed::DistributedError::Worker(
                        "remote thread panicked".into(),
                    ))
                });
                (r_res, l_res)
            });

            match resolve_cfg_split_outcome(remote_res, local_res)? {
                CfgSplitOutcome::BothOk(resp, text_pred) => {
                    let uncond_pred = f32_le_bytes_to_tensor(
                        &resp.noise_pred_f32,
                        &[1, 4, lh, lw],
                        &device,
                        dtype,
                    )?;
                    (uncond_pred, text_pred)
                }
                CfgSplitOutcome::RemoteFailedLocalOk {
                    remote_err,
                    local: text_pred,
                } => {
                    remote_session = None;
                    let reason = format!(
                            "Remote diffusion worker failed at step {}: {remote_err}; computing remaining CFG branches locally",
                            idx + 1
                        );
                    tracing::warn!("{reason}");
                    final_device_label =
                        format!("{device_label} (local fallback after step {})", idx + 1);
                    fallback_events.push(reason.clone());
                    on_event(SdPipelineEvent::RemoteFallback {
                        reason,
                        device_label: final_device_label.clone(),
                    });
                    let uncond_pred = cached
                        .unet
                        .forward(&scaled_single, t as f64, &neg_emb)
                        .map_err(|e| format!("Local UNet fallback error at step {idx}: {e}"))?;
                    (uncond_pred, text_pred)
                }
            }
        } else {
            let latent_model_input =
                Tensor::cat(&[&latents, &latents], 0).map_err(|e| e.to_string())?;
            let latent_model_input = scheduler
                .scale_model_input(latent_model_input, t)
                .map_err(|e| e.to_string())?;
            let noise_pred = cached
                .unet
                .forward(&latent_model_input, t as f64, &text_embeddings)
                .map_err(|e| format!("UNet forward error at step {idx}: {e}"))?;
            let chunks = noise_pred.chunk(2, 0).map_err(|e| e.to_string())?;
            (chunks[0].clone(), chunks[1].clone())
        };

        let diff = (&noise_text - &noise_uncond).map_err(|e| e.to_string())?;
        let guided = (&noise_uncond + (diff * params.cfg_scale).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;

        latents = scheduler
            .step(&guided, t, &latents)
            .map_err(|e| format!("Scheduler step error: {e}"))?;

        let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
        let preview = if idx % 3 == 0 || idx + 1 == total_steps {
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
    if let (Some((mut client, sid)), Some(runtime)) = (remote_session, &rt) {
        let _ = runtime.block_on(client.terminate_diffusion_worker(&sid));
    }

    // 5. Decode via cached VAE
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::VaeDecode,
        status: format!("Decoding latent via VAE on {final_device_label}..."),
    });
    let t_vae = std::time::Instant::now();
    let scaled_latents = (&latents / vae_scale).map_err(|e| e.to_string())?;
    let decoded = cached
        .vae
        .decode(&scaled_latents)
        .map_err(|e| format!("VAE decode error: {e}"))?;
    let image = tensor_to_rgba(&decoded)?;
    stage_timings.vae_decode_ms = t_vae.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::VaeDecode,
        elapsed_ms: stage_timings.vae_decode_ms,
    });

    Ok(SdGenerationOutput {
        image,
        device_label: final_device_label,
        architecture: if is_sdxl {
            "SDXL (Candle)".into()
        } else {
            "SD1.5 (Candle)".into()
        },
        stage_timings,
        fallback_events,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheduler_factory_propagates_distinct_schedules_and_rejects_unsupported() {
        let euler_normal = build_sd_scheduler("euler_ancestral", "normal", 10).unwrap();
        let euler_trailing = build_sd_scheduler("euler_ancestral", "trailing", 10).unwrap();
        let euler_linspace = build_sd_scheduler("euler_ancestral", "linspace", 10).unwrap();
        let euler_karras = build_sd_scheduler("euler_ancestral", "karras", 10).unwrap();
        assert_ne!(euler_normal.timesteps(), euler_trailing.timesteps());
        assert_ne!(euler_normal.timesteps(), euler_linspace.timesteps());
        assert_ne!(euler_normal.timesteps(), euler_karras.timesteps());

        let dpm_karras = build_sd_scheduler("dpmpp_2m", "karras", 12).unwrap();
        let dpm_exp = build_sd_scheduler("dpmpp_2m", "exponential", 12).unwrap();
        let dpm_beta = build_sd_scheduler("dpmpp_2m", "beta", 12).unwrap();
        assert_ne!(dpm_karras.timesteps(), dpm_exp.timesteps());
        assert_ne!(dpm_karras.timesteps(), dpm_beta.timesteps());

        assert!(build_sd_scheduler("dpmpp_2m_sde", "karras", 10).is_ok());
        assert!(build_sd_scheduler("dpmpp_sde", "karras", 10).is_ok());
        assert!(build_sd_scheduler("euler", "karras", 10).is_ok());
        assert!(build_sd_scheduler("heun", "karras", 10).is_ok());
        assert!(build_sd_scheduler("lcm", "sgm_uniform", 6).is_ok());
        assert!(build_sd_scheduler("flow_match_euler", "normal", 10).is_ok());
        assert!(build_sd_scheduler("flow_match_euler", "shifted", 10).is_ok());

        let ddim_normal = build_sd_scheduler("ddim", "normal", 10).unwrap();
        let ddim_linspace = build_sd_scheduler("ddim", "linspace", 10).unwrap();
        assert_ne!(ddim_normal.timesteps(), ddim_linspace.timesteps());

        let unipc_karras = build_sd_scheduler("unipc", "karras", 10).unwrap();
        let unipc_exp = build_sd_scheduler("unipc", "exponential", 10).unwrap();
        let unipc_normal = build_sd_scheduler("unipc", "normal", 10).unwrap();
        assert_ne!(unipc_karras.timesteps(), unipc_exp.timesteps());
        assert_ne!(unipc_karras.timesteps(), unipc_normal.timesteps());

        assert!(build_sd_scheduler("unknown_sampler", "karras", 10).is_err());
        assert!(build_sd_scheduler("ddim", "karras", 10).is_err());
        assert!(build_sd_scheduler("ddim", "normal", 0).is_err());
    }

    #[test]
    fn cfg_split_outcome_propagates_local_errors_and_surfaces_remote_fallback() {
        assert_eq!(
            resolve_cfg_split_outcome::<i32, i32, &str, &str>(Ok(1), Ok(2)).unwrap(),
            CfgSplitOutcome::BothOk(1, 2)
        );
        assert_eq!(
            resolve_cfg_split_outcome::<i32, i32, &str, &str>(Err("rpc lost"), Ok(2)).unwrap(),
            CfgSplitOutcome::RemoteFailedLocalOk {
                remote_err: "rpc lost".into(),
                local: 2,
            }
        );
        let err_local =
            resolve_cfg_split_outcome::<i32, i32, &str, &str>(Ok(1), Err("metal oom")).unwrap_err();
        assert!(err_local.contains("metal oom"));
        let err_both =
            resolve_cfg_split_outcome::<i32, i32, &str, &str>(Err("rpc lost"), Err("local fail"))
                .unwrap_err();
        assert!(err_both.contains("local fail"));
    }

    #[test]
    fn smoke_test_cyberrealistic_fp16_two_steps() {
        let Some(model_path) = std::env::var_os("ZIGMA_TEST_SD_MODEL").map(PathBuf::from) else {
            return;
        };
        if !model_path.is_file() {
            return;
        }
        let params = SdGenerationParams {
            model_path,
            lora_path: None,
            lora_scale: 0.85,
            extra_loras: Vec::new(),
            init_image: None,
            denoise: 1.0,
            prompt: "a glowing neon cyberpunk city street at night, reflections".into(),
            negative_prompt: "blurry, low quality".into(),
            width: 512,
            height: 512,
            steps: 2,
            cfg_scale: 7.0,
            sampler: "dpmpp_2m".into(),
            scheduler: "karras".into(),
            seed: 42,
            cancel_flag: None,
            worker_endpoint: None,
        };
        let out = run_safetensors_sd_pipeline(&params, |step, total, ms, _| {
            println!("step {step}/{total} ({ms:.1} ms)");
        })
        .expect("SD1.5 pipeline should load and run 2 steps cleanly");
        assert_eq!(out.image.width, 512);
        assert_eq!(out.image.height, 512);
        assert_eq!(out.image.rgba.len(), 512 * 512 * 4);
    }
}
