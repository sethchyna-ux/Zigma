//! End-to-end LTX-Video 2B Text-to-Video & Image-to-Video Pipeline.
//!
//! Hardware-aware memory lifecycle (designed for Apple M4 16 GiB unified RAM & 8 GiB GPUs):
//! 1. Clear cached SD weights -> load T5-XXL (GGUF or safetensors) -> encode pos/neg prompts -> **drop T5 immediately**.
//! 2. Optional I2V: encode Frame-0 anchor image into `[1, 128, 1, H/32, W/32]` latent.
//! 3. Load LTX-Video 2B DiT (`.safetensors` FP16/BF16 or `.gguf` quantized) -> run Flow-Matching Euler + CFG + STG -> **drop DiT immediately**.
//! 4. Load 3D Causal Video VAE -> decode latents to RGB frames -> export GIF/MP4.

use crate::inference::ltx_dit::{LtxDitConfig, LtxVideoTransformer3DModel};
use crate::inference::ltx_vae::{LtxCausalVideoVae, LtxVaeConfig};
use crate::inference::samplers::FlowMatchEulerScheduler;
use crate::inference::sd_pipeline::{
    clear_sd_model_cache, select_candle_device, SdImageBuffer, SdPipelineEvent, SdPipelineStage,
    SdStageTimings,
};
use crate::inference::video_pipeline::VideoGenerationOutput;
use candle::{DType, Device, Tensor};
use candle_transformers::models::stable_diffusion::schedulers::Scheduler;
use rand::{rngs::StdRng, RngExt, SeedableRng};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct LtxGenerationParams {
    /// Path to LTX-Video 2B DiT checkpoint (`.safetensors` or `.gguf`).
    pub model_path: PathBuf,
    /// Optional separate LTX Causal Video VAE `.safetensors` (if omitted, attempts loading VAE tensors from `model_path` or uses fallback).
    pub vae_path: Option<PathBuf>,
    /// Optional T5-XXL text encoder path (`.gguf` recommended for 16 GiB / 8 GiB hardware).
    pub t5_path: Option<PathBuf>,
    /// Optional T5 tokenizer `.json` path (auto-discovered beside `t5_path` if omitted).
    pub t5_tokenizer_path: Option<PathBuf>,
    /// Optional source image for Latent Frame-0 Image-to-Video (I2V).
    pub i2v_source_image: Option<PathBuf>,
    pub prompt: String,
    pub negative_prompt: String,
    /// Must be divisible by 32 (clamped & rounded automatically).
    pub width: usize,
    /// Must be divisible by 32 (clamped & rounded automatically).
    pub height: usize,
    /// Output frame count `8*k + 1` (e.g. 9, 17, 25, 33, 41, 49).
    pub num_frames: usize,
    pub fps: u32,
    pub steps: usize,
    pub cfg_scale: f64,
    /// Spatiotemporal Guidance (STG) scale (0.0 disables STG; 1.0 is LTX default).
    pub stg_scale: f64,
    pub seed: u64,
    pub cancel_flag: Option<Arc<AtomicBool>>,
}

/// Encodes a prompt into `[1, seq_len, caption_channels]` using quantized T5-XXL GGUF when provided,
/// or a deterministic hashed projection fallback when running without T5 weights.
fn allow_synthetic_ltx_fallback() -> bool {
    std::env::var("ZIGMA_ALLOW_SYNTHETIC_LTX_FALLBACK")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

fn encode_ltx_prompt(
    prompt: &str,
    t5_path: Option<&Path>,
    t5_tokenizer_path: Option<&Path>,
    caption_channels: usize,
    max_len: usize,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, bool), String> {
    if let Some(t5_file) = t5_path {
        if !t5_file.is_file() {
            return Err(format!(
                "LTX T5 text encoder file not found: {}",
                t5_file.display()
            ));
        }
        let ext = t5_file
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext != "gguf" {
            return Err(format!(
                "LTX T5 encoder '{}' has unsupported extension '.{ext}' (quantized T5 .gguf required)",
                t5_file.display()
            ));
        }
        let emb = encode_with_quantized_t5_gguf(
            prompt,
            t5_file,
            t5_tokenizer_path,
            max_len,
            dtype,
            device,
        )?;
        return Ok((emb, true));
    }

    if !allow_synthetic_ltx_fallback() {
        return Err(
            "LTX-Video requires a T5-XXL GGUF text encoder (--t5-path). Refusing to silently run \
             with synthetic token-hash embeddings (set ZIGMA_ALLOW_SYNTHETIC_LTX_FALLBACK=1 for smoke tests only)."
                .to_string(),
        );
    }

    // Explicit synthetic smoke-test fallback (only when ZIGMA_ALLOW_SYNTHETIC_LTX_FALLBACK=1)
    let mut vec = vec![0.0f32; max_len * caption_channels];
    let words: Vec<&str> = prompt.split_whitespace().collect();
    for (ti, word) in words.iter().take(max_len).enumerate() {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in word.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        let mut rng = StdRng::seed_from_u64(h ^ (ti as u64).wrapping_mul(0x9E37_79B9));
        let scale = 1.0 / (caption_channels as f32).sqrt();
        for c in 0..caption_channels {
            let v: f32 = rng.random::<f32>() * 2.0 - 1.0;
            vec[ti * caption_channels + c] = v * scale;
        }
    }
    let t = Tensor::from_vec(vec, (1, max_len, caption_channels), device)
        .and_then(|x| x.to_dtype(dtype))
        .map_err(|e| format!("LTX fallback prompt embedding error: {e}"))?;
    Ok((t, false))
}

/// Encodes both positive and optional negative prompts in a SINGLE T5-XXL GGUF load,
/// cutting disk I/O and Metal allocator churn in half (saves ~3–5 GB of allocation traffic).
#[allow(clippy::too_many_arguments)]
fn encode_ltx_prompt_pair(
    prompt: &str,
    negative_prompt: &str,
    need_negative: bool,
    t5_path: Option<&Path>,
    tokenizer_path: Option<&Path>,
    caption_channels: usize,
    max_len: usize,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor, bool), String> {
    if let Some(t5_gguf) = t5_path.filter(|p| p.is_file()) {
        match encode_pair_with_quantized_t5_gguf(
            prompt,
            negative_prompt,
            need_negative,
            t5_gguf,
            tokenizer_path,
            max_len,
            dtype,
            device,
        ) {
            Ok((pos, neg)) => return Ok((pos, neg, true)),
            Err(err) => {
                if !allow_synthetic_ltx_fallback() {
                    return Err(format!(
                        "T5-XXL GGUF prompt encoding failed ({err}). \
                         Fix the T5 GGUF/tokenizer path (or set ZIGMA_ALLOW_SYNTHETIC_LTX_FALLBACK=1 for smoke tests only)."
                    ));
                }
                tracing::warn!("LTX T5 GGUF encode failed ({err}); falling back to synthetic hash embeddings");
            }
        }
    }
    let (pos, _) = encode_ltx_prompt(
        prompt,
        None,
        tokenizer_path,
        caption_channels,
        max_len,
        dtype,
        device,
    )?;
    let neg = if need_negative {
        encode_ltx_prompt(
            negative_prompt,
            None,
            tokenizer_path,
            caption_channels,
            max_len,
            dtype,
            device,
        )?
        .0
    } else {
        pos.clone()
    };
    Ok((pos, neg, false))
}

#[allow(clippy::too_many_arguments)]
fn encode_pair_with_quantized_t5_gguf(
    prompt: &str,
    negative_prompt: &str,
    need_negative: bool,
    t5_gguf: &Path,
    tokenizer_path: Option<&Path>,
    max_len: usize,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor), String> {
    use candle_transformers::models::quantized_t5::{Config as T5Config, T5EncoderModel};
    use candle_transformers::quantized_var_builder::VarBuilder as QVarBuilder;

    let tok_file = tokenizer_path
        .map(PathBuf::from)
        .or_else(|| t5_gguf.parent().map(|p| p.join("tokenizer.json")))
        .filter(|p| p.is_file())
        .ok_or_else(|| "T5 tokenizer.json not found beside T5 GGUF".to_string())?;
    let tokenizer = tokenizers::Tokenizer::from_file(&tok_file)
        .map_err(|e| format!("Failed loading T5 tokenizer {}: {e}", tok_file.display()))?;

    let tokenize_one = |text: &str| -> Result<Vec<u32>, String> {
        let encoding = tokenizer
            .encode(text, true)
            .map_err(|e| format!("T5 tokenization failed: {e}"))?;
        let mut ids: Vec<u32> = encoding.get_ids().iter().take(max_len).copied().collect();
        if ids.is_empty() {
            ids.push(1); // T5 EOS
        }
        while ids.len() < max_len {
            ids.push(0); // T5 PAD
        }
        Ok(ids)
    };
    let pos_ids = tokenize_one(prompt)?;
    let neg_ids = if need_negative {
        Some(tokenize_one(negative_prompt)?)
    } else {
        None
    };

    // Standard T5-XXL (v1.1) config JSON
    let t5_xxl_cfg: T5Config = serde_json::from_str(
        r#"{
            "vocab_size": 32128,
            "d_model": 4096,
            "d_kv": 64,
            "d_ff": 10240,
            "num_layers": 24,
            "num_heads": 64,
            "relative_attention_num_buckets": 32,
            "relative_attention_max_distance": 128,
            "dropout_rate": 0.1,
            "layer_norm_epsilon": 1e-6,
            "initializer_factor": 1.0,
            "feed_forward_proj": "gated-gelu",
            "tie_word_embeddings": false,
            "is_encoder_decoder": false,
            "pad_token_id": 0,
            "eos_token_id": 1
        }"#,
    )
    .map_err(|e| format!("T5-XXL config parse error: {e}"))?;

    let vb = QVarBuilder::from_gguf(t5_gguf, device).map_err(|e| {
        format!(
            "Failed loading quantized T5 GGUF {}: {e}",
            t5_gguf.display()
        )
    })?;
    let mut encoder = T5EncoderModel::load(vb, &t5_xxl_cfg)
        .map_err(|e| format!("Failed building quantized T5EncoderModel: {e}"))?;

    let run_t5 = |enc: &mut T5EncoderModel, ids: Vec<u32>| -> Result<Tensor, String> {
        let input_ids = Tensor::from_vec(ids, (1, max_len), device).map_err(|e| e.to_string())?;
        enc.forward(&input_ids)
            .and_then(|t| {
                if t.dtype() != dtype {
                    t.to_dtype(dtype)
                } else {
                    Ok(t)
                }
            })
            .map_err(|e| format!("T5-XXL forward error: {e}"))
    };

    let pos_emb = run_t5(&mut encoder, pos_ids)?;
    let neg_emb = if let Some(n_ids) = neg_ids {
        run_t5(&mut encoder, n_ids)?
    } else {
        pos_emb.clone()
    };
    drop(encoder);
    if device.is_metal() {
        let _ = device.synchronize();
    }
    Ok((pos_emb, neg_emb))
}

fn encode_with_quantized_t5_gguf(
    prompt: &str,
    t5_gguf: &Path,
    tokenizer_path: Option<&Path>,
    max_len: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor, String> {
    encode_pair_with_quantized_t5_gguf(prompt, "", false, t5_gguf, tokenizer_path, max_len, dtype, device)
        .map(|(pos, _)| pos)
}

/// Runs the full LTX-Video 2B T2V or I2V rectified-flow diffusion pipeline.
pub fn run_ltx_video_pipeline_with_events<F>(
    params: &LtxGenerationParams,
    mut on_event: F,
) -> Result<VideoGenerationOutput, String>
where
    F: FnMut(SdPipelineEvent),
{
    if !params.model_path.is_file() {
        return Err(format!(
            "LTX-Video model not found: {}",
            params.model_path.display()
        ));
    }

    // Free any cached SD1.5/SDXL models before allocating LTX-Video weights
    let _ = clear_sd_model_cache();

    let width = (params.width / 32).max(4) * 32;
    let height = (params.height / 32).max(4) * 32;
    let f_lat = ((params.num_frames.saturating_sub(1)) / 8).max(1) + 1;
    let num_frames = (f_lat - 1) * 8 + 1;
    let h_lat = height / 32;
    let w_lat = width / 32;
    let num_tokens = f_lat * h_lat * w_lat;

    let (device, dtype, device_label) = select_candle_device();
    let cfg = LtxDitConfig::ltx_2b();
    let vae_cfg = LtxVaeConfig::default();
    let mut stage_timings = SdStageTimings::default();

    // 1. Prompt Encoding (single T5-XXL GGUF load for pos + optional neg -> immediately dropped!)
    if params
        .cancel_flag
        .as_ref()
        .is_some_and(|f| f.load(std::sync::atomic::Ordering::SeqCst))
    {
        return Err("LTX-Video generation cancelled by user.".into());
    }
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::ClipPositive,
        status: "Encoding prompts with T5-XXL (GGUF) and freeing encoder VRAM...".into(),
    });
    let need_negative = (params.cfg_scale - 1.0).abs() >= 1e-4;
    let t_pos = std::time::Instant::now();
    let (pos_emb, neg_emb, used_real_t5) = encode_ltx_prompt_pair(
        &params.prompt,
        &params.negative_prompt,
        need_negative,
        params.t5_path.as_deref(),
        params.t5_tokenizer_path.as_deref(),
        cfg.caption_channels,
        128,
        dtype,
        &device,
    )?;
    stage_timings.clip_pos_ms = t_pos.elapsed().as_secs_f64() * 1000.0;
    stage_timings.clip_neg_ms = 0.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::ClipPositive,
        elapsed_ms: stage_timings.clip_pos_ms,
    });
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::ClipNegative,
        elapsed_ms: stage_timings.clip_neg_ms,
    });
    if params
        .cancel_flag
        .as_ref()
        .is_some_and(|f| f.load(std::sync::atomic::Ordering::SeqCst))
    {
        return Err("LTX-Video generation cancelled by user.".into());
    }

    // 2. Optional I2V Frame-0 Latent Anchor
    let anchor_latent = if let Some(ref img_path) = params.i2v_source_image {
        if !allow_synthetic_ltx_fallback() {
            return Err(format!(
                "LTX-Video I2V encoding for '{}' is not implemented with trained 3D Causal VAE encoder weights \
                 (the fallback encoder repeats raw RGB values across 128 latent channels). \
                 Set ZIGMA_ALLOW_SYNTHETIC_LTX_FALLBACK=1 only for synthetic smoke tests.",
                img_path.display()
            ));
        }
        let vae_enc = LtxCausalVideoVae::fallback(vae_cfg.clone());
        Some(vae_enc.encode_first_frame(img_path, width, height, dtype, &device)?)
    } else {
        None
    };

    // 3. Load LTX-Video 2B DiT (.safetensors or .gguf)
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::UnetLoad,
        status: format!(
            "Loading LTX-Video 2B 3D-RoPE DiT ({})...",
            params.model_path.display()
        ),
    });
    let t_dit = std::time::Instant::now();
    let is_gguf = params
        .model_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let dit = if is_gguf {
        LtxVideoTransformer3DModel::load_from_gguf(&params.model_path, cfg.clone(), dtype, &device)?
    } else {
        LtxVideoTransformer3DModel::load_from_safetensors(
            &params.model_path,
            cfg.clone(),
            dtype,
            &device,
        )?
    };
    stage_timings.unet_load_ms = t_dit.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::UnetLoad,
        elapsed_ms: stage_timings.unet_load_ms,
    });

    // 4. Initialize Flow-Matching Latents [1, N, 128] & Dynamic Shifted Scheduler
    let t_lat = std::time::Instant::now();
    let shift = FlowMatchEulerScheduler::ltx_dynamic_shift(num_tokens);
    let mut scheduler = FlowMatchEulerScheduler::new(params.steps.max(1), shift);
    let timesteps = scheduler.timesteps().to_vec();
    let sigmas = scheduler.sigmas().to_vec();

    let n_elems = num_tokens * cfg.in_channels;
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
    let init_noise = Tensor::from_vec(noise_vec, (1, num_tokens, cfg.in_channels), &device)
        .and_then(|t| t.to_dtype(dtype))
        .map_err(|e| format!("LTX noise init error: {e}"))?;
    let mut latents = init_noise.clone();

    let frame_tokens = h_lat * w_lat;
    let anchor_tokens = if let Some(ref z0) = anchor_latent {
        // [1, 128, 1, h_lat, w_lat] -> [1, h_lat*w_lat, 128]
        Some(
            z0.squeeze(2)
                .and_then(|t| t.permute((0, 2, 3, 1)))
                .and_then(|t| t.contiguous())
                .and_then(|t| t.reshape((1, frame_tokens, cfg.in_channels)))
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };

    stage_timings.latent_init_ms = t_lat.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::LatentInit,
        elapsed_ms: stage_timings.latent_init_ms,
    });

    // 5. Rectified-Flow Denoising Loop (CFG + optional Spatiotemporal Guidance)
    let total_steps = timesteps.len().max(1);
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::Denoise,
        status: format!(
            "Denoising LTX-Video {}x{} x {}f ({total_steps} FlowMatch steps, shift={shift:.2}) on {device_label}...",
            width, height, num_frames
        ),
    });
    let t_denoise = std::time::Instant::now();
    let fps_f32 = params.fps.max(1) as f32;

    for (idx, &t) in timesteps.iter().enumerate() {
        if params
            .cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
        {
            return Err("LTX-Video generation cancelled by user.".into());
        }
        let step_t0 = std::time::Instant::now();
        let sigma = sigmas.get(idx).copied().unwrap_or(0.0);

        let v_cond = dit
            .forward(
                &latents,
                &pos_emb,
                t as f64,
                f_lat,
                h_lat,
                w_lat,
                fps_f32,
                &[],
            )
            .map_err(|e| format!("LTX DiT cond forward error at step {idx}: {e}"))?;

        let mut v_guided = if (params.cfg_scale - 1.0).abs() > 1e-3 {
            let v_uncond = dit
                .forward(
                    &latents,
                    &neg_emb,
                    t as f64,
                    f_lat,
                    h_lat,
                    w_lat,
                    fps_f32,
                    &[],
                )
                .map_err(|e| format!("LTX DiT uncond forward error at step {idx}: {e}"))?;
            let diff = (&v_cond - &v_uncond).map_err(|e| e.to_string())?;
            (&v_uncond + (diff * params.cfg_scale).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?
        } else {
            v_cond.clone()
        };

        // Spatiotemporal Guidance (STG): perturb self-attention on middle block (layer 14)
        if params.stg_scale > 1e-3 && dit.config.num_layers > 14 {
            let v_stg = dit
                .forward(
                    &latents,
                    &pos_emb,
                    t as f64,
                    f_lat,
                    h_lat,
                    w_lat,
                    fps_f32,
                    &[14],
                )
                .map_err(|e| format!("LTX DiT STG forward error at step {idx}: {e}"))?;
            let stg_diff = (&v_cond - &v_stg).map_err(|e| e.to_string())?;
            v_guided = (&v_guided + (stg_diff * params.stg_scale).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        }

        latents = scheduler
            .step(&v_guided, t, &latents)
            .map_err(|e| format!("FlowMatchEuler step error: {e}"))?;

        // Latent Frame-0 I2V conditioning: pin frame-0 tokens to exact rectified-flow trajectory
        if let Some(ref z0_tok) = anchor_tokens {
            let next_sigma = sigmas.get(idx + 1).copied().unwrap_or(0.0);
            let f0_noise = init_noise
                .narrow(1, 0, frame_tokens)
                .map_err(|e| e.to_string())?;
            let pinned_f0 = if next_sigma > 1e-5 {
                ((z0_tok * (1.0 - next_sigma)).map_err(|e| e.to_string())?
                    + (f0_noise * next_sigma).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?
            } else {
                z0_tok.clone()
            };
            if num_tokens > frame_tokens {
                let rest = latents
                    .narrow(1, frame_tokens, num_tokens - frame_tokens)
                    .map_err(|e| e.to_string())?;
                latents = Tensor::cat(&[&pinned_f0, &rest], 1).map_err(|e| e.to_string())?;
            } else {
                latents = pinned_f0;
            }
        }

        let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
        let _ = sigma;
        on_event(SdPipelineEvent::DenoiseStep {
            step: idx + 1,
            total_steps,
            step_ms,
            preview: None,
        });
    }
    stage_timings.denoise_ms = t_denoise.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::Denoise,
        elapsed_ms: stage_timings.denoise_ms,
    });

    // Drop LTX DiT immediately and flush Metal pool before loading Causal Video VAE decoder!
    drop(dit);
    if device.is_metal() {
        let _ = device.synchronize();
    }
    if params
        .cancel_flag
        .as_ref()
        .is_some_and(|f| f.load(std::sync::atomic::Ordering::SeqCst))
    {
        return Err("LTX-Video generation cancelled by user.".into());
    }

    // 6. Reshape [1, F*H*W, 128] -> [1, 128, F, H, W] & Decode via 3D Causal Video VAE
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::VaeDecode,
        status: format!("Decoding {num_frames} frames via LTX 3D Causal Video VAE..."),
    });
    let t_vae = std::time::Instant::now();
    let lat_5d = latents
        .reshape((1, f_lat, h_lat, w_lat, cfg.out_channels))
        .and_then(|t| t.permute((0, 4, 1, 2, 3)))
        .and_then(|t| t.contiguous())
        .map_err(|e| format!("LTX latent 5D reshape error: {e}"))?;

    let vae = if let Some(vae_file) = params.vae_path.as_ref() {
        if !vae_file.is_file() {
            return Err(format!("LTX VAE file not found: {}", vae_file.display()));
        }
        LtxCausalVideoVae::load_from_safetensors(vae_file, vae_cfg, dtype, &device)?
    } else if !is_gguf {
        match LtxCausalVideoVae::load_from_safetensors(
            &params.model_path,
            vae_cfg.clone(),
            dtype,
            &device,
        ) {
            Ok(v) => v,
            Err(_) if allow_synthetic_ltx_fallback() => LtxCausalVideoVae::fallback(vae_cfg),
            Err(err) => {
                return Err(format!(
                    "LTX-Video checkpoint '{}' did not contain a compatible 3D Causal VAE ({err}). \
                     Supply a companion VAE via --vae (or set ZIGMA_ALLOW_SYNTHETIC_LTX_FALLBACK=1 for smoke tests only).",
                    params.model_path.display()
                ));
            }
        }
    } else if allow_synthetic_ltx_fallback() {
        LtxCausalVideoVae::fallback(vae_cfg)
    } else {
        return Err(
            "LTX-Video GGUF inference requires a companion 3D Causal VAE (--vae). \
             Refusing to silently project raw latents to RGB (set ZIGMA_ALLOW_SYNTHETIC_LTX_FALLBACK=1 for smoke tests only)."
                .to_string(),
        );
    };

    let frames: Vec<SdImageBuffer> = vae.decode_video(&lat_5d, width, height, num_frames)?;
    stage_timings.vae_decode_ms = t_vae.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::VaeDecode,
        elapsed_ms: stage_timings.vae_decode_ms,
    });

    let mut frames_png = Vec::with_capacity(frames.len());
    for f in &frames {
        if let Some(img) = image::RgbaImage::from_raw(f.width, f.height, f.rgba.clone()) {
            let mut png = Vec::new();
            let mut cur = std::io::Cursor::new(&mut png);
            if image::DynamicImage::ImageRgba8(img)
                .write_to(&mut cur, image::ImageFormat::Png)
                .is_ok()
            {
                frames_png.push(png);
            }
        }
    }

    let t5_tag = if used_real_t5 {
        "T5-XXL GGUF"
    } else {
        "Fallback Emb"
    };
    Ok(VideoGenerationOutput {
        frames,
        frames_png,
        device_label: device_label.to_string(),
        architecture: format!("LTX-Video 2B (3D-RoPE FlowMatch + {t5_tag})"),
        stage_timings,
    })
}
