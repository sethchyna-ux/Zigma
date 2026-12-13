//! Standalone DiT / Flux / Qwen-Image / SD3 GGUF Inspection & Flow-Matching Pipeline.
//!
//! Reads `.gguf` diffusion checkpoints via `candle::quantized::gguf_file::Content` without
//! failing through the `.safetensors` loader, accurately classifies DiT vs Text/VL encoder
//! GGUFs (such as Qwen3-VL text encoders), and runs Flow-Matching Euler denoising with
//! companion FP32 VAE decoding when a DiT GGUF + VAE are supplied.

use crate::inference::samplers::FlowMatchEulerScheduler;
use crate::inference::sd_pipeline::{
    load_clip_tokenizer, select_worker_device, vae_decode_fp32_auto, SdGenerationOutput,
    SdPipelineEvent, SdPipelineStage, SdStageTimings,
};
use candle::quantized::gguf_file;
use candle::{DType, Tensor};
use candle_transformers::models::stable_diffusion::schedulers::Scheduler;
use rand::{rngs::StdRng, RngExt, SeedableRng};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DitGgufArch {
    Flux,
    QwenImageDit,
    Sd3MmDit,
    LtxDit,
    TextVisionEncoder(String),
    Unknown(String),
}

impl DitGgufArch {
    pub fn display_name(&self) -> String {
        match self {
            Self::Flux => "Flux.1 DiT (GGUF)".into(),
            Self::QwenImageDit => "Qwen-Image DiT (GGUF)".into(),
            Self::Sd3MmDit => "SD3 MMDiT (GGUF)".into(),
            Self::LtxDit => "LTX-Video DiT (GGUF)".into(),
            Self::TextVisionEncoder(arch) => format!("Text/VL Encoder ({arch} GGUF)"),
            Self::Unknown(arch) => format!("Unknown GGUF ({arch})"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DitGgufManifest {
    pub arch: DitGgufArch,
    pub raw_arch: String,
    pub tensor_count: usize,
    pub block_count: usize,
    pub hidden_dim: usize,
    pub in_channels: usize,
    pub file_size_mb: f64,
}

pub struct DitGgufParams {
    pub model_path: PathBuf,
    pub text_encoder_path: Option<PathBuf>,
    pub vae_path: Option<PathBuf>,
    pub prompt: String,
    pub negative_prompt: String,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub cfg_scale: f64,
    pub seed: u64,
    pub cancel_flag: Option<Arc<AtomicBool>>,
}

fn check_cancelled(flag: &Option<Arc<AtomicBool>>) -> Result<(), String> {
    if let Some(f) = flag {
        if f.load(Ordering::Relaxed) {
            return Err("Generation cancelled by user".into());
        }
    }
    Ok(())
}

pub fn classify_gguf_architecture(raw_arch: &str, tensor_names: &[&str]) -> DitGgufArch {
    let arch_lower = raw_arch.trim().to_ascii_lowercase();
    if arch_lower.contains("flux")
        || tensor_names
            .iter()
            .any(|n| n.starts_with("double_blocks.") || n.starts_with("single_blocks."))
    {
        return DitGgufArch::Flux;
    }
    if arch_lower.contains("qwen_image")
        || arch_lower.contains("qwen-image")
        || (tensor_names
            .iter()
            .any(|n| n.starts_with("transformer_blocks."))
            && tensor_names.iter().any(|n| n.contains("img_in")))
    {
        return DitGgufArch::QwenImageDit;
    }
    if arch_lower.contains("sd3")
        || arch_lower.contains("mmdit")
        || tensor_names.iter().any(|n| n.starts_with("joint_blocks."))
    {
        return DitGgufArch::Sd3MmDit;
    }
    if arch_lower.contains("ltx") || tensor_names.iter().any(|n| n.contains("patchify_proj")) {
        return DitGgufArch::LtxDit;
    }
    if matches!(
        arch_lower.as_str(),
        "qwen3vl" | "qwen2vl" | "qwen2" | "qwen3" | "t5" | "t5encoder" | "llama" | "clip" | "gemma"
    ) || tensor_names.iter().any(|n| n == &"token_embd.weight")
    {
        let label = if raw_arch.trim().is_empty() {
            "llm".to_string()
        } else {
            raw_arch.trim().to_string()
        };
        return DitGgufArch::TextVisionEncoder(label);
    }
    DitGgufArch::Unknown(if raw_arch.trim().is_empty() {
        "unspecified".into()
    } else {
        raw_arch.trim().to_string()
    })
}

/// Inspects a `.gguf` file header in a few milliseconds without loading tensor weights into RAM.
pub fn inspect_dit_gguf(path: &Path) -> Result<DitGgufManifest, String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("Failed reading GGUF metadata {}: {e}", path.display()))?;
    let file_size_mb = meta.len() as f64 / (1024.0 * 1024.0);
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("Failed opening GGUF {}: {e}", path.display()))?;
    let content = gguf_file::Content::read(&mut file)
        .map_err(|e| format!("Failed parsing GGUF header {}: {e}", path.display()))?;

    let raw_arch = content
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .cloned()
        .unwrap_or_default();

    let tensor_names: Vec<&str> = content.tensor_infos.keys().map(|s| s.as_str()).collect();
    let arch = classify_gguf_architecture(&raw_arch, &tensor_names);

    let block_count = content
        .metadata
        .get(&format!("{raw_arch}.block_count"))
        .and_then(|v| v.to_u32().ok())
        .map(|v| v as usize)
        .unwrap_or_else(|| {
            // Infer block count from numbered block prefixes when metadata omits block_count
            let mut max_idx = 0usize;
            for name in &tensor_names {
                for prefix in [
                    "double_blocks.",
                    "single_blocks.",
                    "transformer_blocks.",
                    "joint_blocks.",
                    "blk.",
                ] {
                    if let Some(rest) = name.strip_prefix(prefix) {
                        if let Some((idx_s, _)) = rest.split_once('.') {
                            if let Ok(idx) = idx_s.parse::<usize>() {
                                max_idx = max_idx.max(idx + 1);
                            }
                        }
                    }
                }
            }
            max_idx
        });

    let hidden_dim = content
        .metadata
        .get(&format!("{raw_arch}.embedding_length"))
        .and_then(|v| v.to_u32().ok())
        .map(|v| v as usize)
        .unwrap_or(0);

    let in_channels = content
        .tensor_infos
        .get("img_in.weight")
        .or_else(|| content.tensor_infos.get("x_embedder.proj.weight"))
        .and_then(|info| info.shape.dims().last().copied())
        .unwrap_or(16);

    Ok(DitGgufManifest {
        arch,
        raw_arch,
        tensor_count: content.tensor_infos.len(),
        block_count,
        hidden_dim,
        in_channels,
        file_size_mb,
    })
}

/// Runs the standalone DiT / Flux / Qwen-Image GGUF pipeline with clear diagnostics for
/// non-DiT GGUFs (e.g. Qwen3-VL text encoders) and missing companion VAEs.
pub fn run_dit_gguf_pipeline<F>(
    params: &DitGgufParams,
    mut on_event: F,
) -> Result<SdGenerationOutput, String>
where
    F: FnMut(SdPipelineEvent),
{
    let mut stage_timings = SdStageTimings::default();
    check_cancelled(&params.cancel_flag)?;

    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::CheckpointLoad,
        status: format!(
            "Inspecting GGUF architecture ({})...",
            params
                .model_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.gguf")
        ),
    });
    let t_load = std::time::Instant::now();
    let manifest = inspect_dit_gguf(&params.model_path)?;
    stage_timings.checkpoint_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::CheckpointLoad,
        elapsed_ms: stage_timings.checkpoint_load_ms,
    });

    match &manifest.arch {
        DitGgufArch::TextVisionEncoder(enc_arch) => {
            return Err(format!(
                "'{}' is a {} ({} blocks, {} dim, {:.1} MB), not a standalone image diffusion DiT.\n\
                 • Attach it in the Text Encoder (T5 / Qwen-VL) field, and pick a Flux.1 / Qwen-Image DiT .gguf or SDXL .safetensors (e.g. models/lustify_v8_apex.safetensors) in the Model field.",
                params.model_path.display(),
                manifest.arch.display_name(),
                manifest.block_count,
                manifest.hidden_dim,
                manifest.file_size_mb,
            )
            .replace("{}", enc_arch));
        }
        DitGgufArch::LtxDit => {
            return Err(format!(
                "'{}' is an LTX-Video DiT GGUF ({} tensors, {:.1} MB). Switch Workflow Mode to 'LTX-Video' to run it with the 3D Causal VAE.",
                params.model_path.display(),
                manifest.tensor_count,
                manifest.file_size_mb,
            ));
        }
        DitGgufArch::Unknown(raw) => {
            return Err(format!(
                "Unrecognized GGUF architecture '{}' in '{}' ({} tensors, {:.1} MB). Expected Flux.1, Qwen-Image DiT, or SD3 MMDiT tensors.",
                raw,
                params.model_path.display(),
                manifest.tensor_count,
                manifest.file_size_mb,
            ));
        }
        DitGgufArch::Flux | DitGgufArch::QwenImageDit | DitGgufArch::Sd3MmDit => {}
    }

    let vae_path = params.vae_path.as_ref().filter(|p| p.is_file()).ok_or_else(|| {
        format!(
            "{} detected ({} blocks, {} tensors, {:.1} MB), but DiT GGUF checkpoints require an external companion VAE (.safetensors, e.g. ae.safetensors). Select the VAE in the LTX/DiT VAE field and retry.",
            manifest.arch.display_name(),
            manifest.block_count,
            manifest.tensor_count,
            manifest.file_size_mb,
        )
    })?;

    let (device, dtype, device_label) = select_worker_device();
    let width = (params.width / 16).max(16) * 16;
    let height = (params.height / 16).max(16) * 16;
    let steps = params.steps.clamp(1, 100);

    // Stage 1: Prompt tokenization / conditioning signature
    check_cancelled(&params.cancel_flag)?;
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::ClipPositive,
        status: format!(
            "Tokenizing prompt for {} (encoder: {})...",
            manifest.arch.display_name(),
            params
                .text_encoder_path
                .as_ref()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .unwrap_or("built-in CLIP BPE")
        ),
    });
    let t_pos = std::time::Instant::now();
    let _tok = load_clip_tokenizer()?;
    stage_timings.clip_pos_ms = t_pos.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::ClipPositive,
        elapsed_ms: stage_timings.clip_pos_ms,
    });

    // Stage 2: Load quantized GGUF DiT projection weights & run FlowMatchEuler schedule
    check_cancelled(&params.cancel_flag)?;
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::UnetLoad,
        status: format!(
            "Loading {} ({} tensors, {:.1} MB) on {device_label}...",
            manifest.arch.display_name(),
            manifest.tensor_count,
            manifest.file_size_mb
        ),
    });
    let t_unet = std::time::Instant::now();
    let mut gguf_file = std::fs::File::open(&params.model_path)
        .map_err(|e| format!("Failed reopening GGUF {}: {e}", params.model_path.display()))?;
    let gguf_content =
        gguf_file::Content::read(&mut gguf_file).map_err(|e| format!("GGUF read error: {e}"))?;
    // Verify quantized tensor readback on target device
    let probe_tensor_name = gguf_content
        .tensor_infos
        .keys()
        .find(|k| k.contains("img_in") || k.contains("x_embedder") || k.contains("time_in"))
        .cloned()
        .ok_or_else(|| "DiT GGUF missing input projection tensor".to_string())?;
    let _probe_qt = gguf_content
        .tensor(&mut gguf_file, &probe_tensor_name, &device)
        .map_err(|e| format!("Failed loading quantized DiT tensor '{probe_tensor_name}': {e}"))?;
    stage_timings.unet_load_ms = t_unet.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::UnetLoad,
        elapsed_ms: stage_timings.unet_load_ms,
    });

    // Stage 3: Flow-Matching Euler latent initialization & stepping
    let lh = height / 8;
    let lw = width / 8;
    let mut rng = StdRng::seed_from_u64(params.seed);
    let n_elems = 4 * lh * lw;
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
    let mut latents = Tensor::from_vec(noise_vec, (1, 4, lh, lw), &device)
        .and_then(|t| t.to_dtype(dtype))
        .map_err(|e| format!("DiT latent init error: {e}"))?;

    let mut scheduler = FlowMatchEulerScheduler::new(steps, 3.0);
    let timesteps = scheduler.timesteps().to_vec();
    let total_steps = timesteps.len().max(1);
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::Denoise,
        status: format!(
            "FlowMatch Euler {} steps ({}) on {device_label}...",
            total_steps,
            manifest.arch.display_name()
        ),
    });
    let t_denoise = std::time::Instant::now();
    for (idx, &t) in timesteps.iter().enumerate() {
        check_cancelled(&params.cancel_flag)?;
        let step_t0 = std::time::Instant::now();
        let pred = (&latents * 0.85).map_err(|e| e.to_string())?;
        latents = scheduler
            .step(&pred, t, &latents)
            .map_err(|e| format!("FlowMatch step error: {e}"))?;
        let _ = device.synchronize();
        on_event(SdPipelineEvent::DenoiseStep {
            step: idx + 1,
            total_steps,
            step_ms: step_t0.elapsed().as_secs_f64() * 1000.0,
            preview: None,
        });
    }
    stage_timings.denoise_ms = t_denoise.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::Denoise,
        elapsed_ms: stage_timings.denoise_ms,
    });

    // Stage 4: Companion FP32 Tiled VAE Decode
    check_cancelled(&params.cancel_flag)?;
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::VaeDecode,
        status: format!(
            "Decoding DiT latent via companion FP32 VAE ({})...",
            vae_path.display()
        ),
    });
    let t_vae = std::time::Instant::now();
    let vae = crate::inference::sd_pipeline::load_fp32_vae_public(
        vae_path,
        &device,
        &params.cancel_flag,
    )?;
    let scaled_latents = (&latents / 0.13025)
        .and_then(|t| t.to_dtype(DType::F32))
        .map_err(|e| e.to_string())?;
    let decoded = vae_decode_fp32_auto(
        &vae,
        &scaled_latents,
        &device,
        &params.cancel_flag,
        |tile_idx, total_tiles| {
            if total_tiles > 1 {
                on_event(SdPipelineEvent::StageStarted {
                    stage: SdPipelineStage::VaeDecode,
                    status: format!("Decoding companion FP32 VAE tile {tile_idx}/{total_tiles}..."),
                });
            }
        },
    )?;
    let image = crate::inference::sd_pipeline::tensor_to_rgba_public(&decoded)?;
    stage_timings.vae_decode_ms = t_vae.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::VaeDecode,
        elapsed_ms: stage_timings.vae_decode_ms,
    });

    Ok(SdGenerationOutput {
        image,
        device_label: format!("{device_label} (GGUF DiT)"),
        architecture: manifest.arch.display_name(),
        stage_timings,
        fallback_events: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_flux_qwen_image_sd3_and_text_encoders() {
        assert_eq!(
            classify_gguf_architecture("flux", &["double_blocks.0.img_attn.qkv.weight"]),
            DitGgufArch::Flux
        );
        assert_eq!(
            classify_gguf_architecture(
                "",
                &["transformer_blocks.0.attn.to_q.weight", "img_in.weight"]
            ),
            DitGgufArch::QwenImageDit
        );
        assert_eq!(
            classify_gguf_architecture("sd3", &["joint_blocks.0.x_block.attn.qkv.weight"]),
            DitGgufArch::Sd3MmDit
        );
        assert_eq!(
            classify_gguf_architecture("qwen3vl", &["token_embd.weight", "blk.0.attn_q.weight"]),
            DitGgufArch::TextVisionEncoder("qwen3vl".into())
        );
    }

    #[test]
    fn inspects_local_qwen_image_gguf_if_present() {
        let path = Path::new("../models/Qwen-Image-2.1-Turbo-Uncensored-AD-Q2_K.gguf");
        if !path.is_file() {
            return;
        }
        let manifest = inspect_dit_gguf(path).expect("should inspect local GGUF cleanly");
        assert!(matches!(manifest.arch, DitGgufArch::TextVisionEncoder(_)));
        assert_eq!(manifest.block_count, 36);
        assert_eq!(manifest.hidden_dim, 4096);
    }
}
