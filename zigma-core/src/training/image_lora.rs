use crate::inference::sd_pipeline::{
    encode_clip_prompt, load_clip_tokenizer, remap_unet_key, remap_vae_key, sd15_unet_config,
};
use candle::{DType, Device, Tensor, Var};
use candle_nn::{Optimizer, VarBuilder, VarMap};
use candle_transformers::models::stable_diffusion::{
    clip::ClipTextTransformer,
    unet_2d::UNet2DConditionModel,
    vae::{AutoEncoderKL, AutoEncoderKLConfig},
    StableDiffusionConfig,
};
use image::imageops::FilterType;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Instant;

const SD15_VAE_SCALE: f64 = 0.18215;
const DDPM_TIMESTEPS: usize = 1000;

#[derive(Debug, Clone)]
pub struct ImageLoraConfig {
    pub model_path: PathBuf,
    pub image_dir: PathBuf,
    pub output_path: PathBuf,
    pub default_caption: String,
    pub resolution: usize,
    pub micro_batches: usize,
    pub steps: usize,
    pub learning_rate: f64,
    pub rank: usize,
    pub alpha: f32,
    pub min_snr_gamma: Option<f64>,
    pub caption_dropout: f64,
    pub seed: u64,
    pub cancel_flag: Option<Arc<AtomicBool>>,
}

impl Default for ImageLoraConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::from("models/CyberRealistic_FINAL_FP16.safetensors"),
            image_dir: PathBuf::from("data/images"),
            output_path: PathBuf::from("models/trained_image_lora.safetensors"),
            default_caption: "photo".to_string(),
            resolution: 512,
            micro_batches: 1,
            steps: 200,
            learning_rate: 1e-4,
            rank: 8,
            alpha: 8.0,
            min_snr_gamma: Some(5.0),
            caption_dropout: 0.0,
            seed: 42,
            cancel_flag: None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum ImageLoraEvent {
    Stage {
        status: String,
    },
    DatasetLoaded {
        image_count: usize,
    },
    Step {
        step: usize,
        total_steps: usize,
        loss: f32,
        step_ms: f64,
    },
    Saved {
        output_path: PathBuf,
        tensor_count: usize,
    },
}

#[derive(Debug, Clone)]
pub struct ImageLoraSummary {
    pub output_path: PathBuf,
    pub image_count: usize,
    pub steps_completed: usize,
    pub final_loss: f32,
    pub lora_layers: usize,
    pub device_label: String,
}

#[derive(Debug, Clone)]
pub struct ImageTrainingSample {
    pub path: PathBuf,
    pub caption: String,
}

struct LoraBinding {
    unet_key: String,
    kohya_base: String,
    base_w: Tensor,
    down: Var,
    up: Var,
}

fn select_training_device() -> (Device, &'static str) {
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = Device::new_cuda(0) {
            return (dev, "NVIDIA CUDA (Candle FP32)");
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(dev) = Device::new_metal(0) {
            return (dev, "Apple M4 Metal (Candle FP32)");
        }
    }
    (Device::Cpu, "CPU (Candle FP32)")
}

fn is_supported_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "webp"
            )
        })
        .unwrap_or(false)
}

/// Scans `image_dir` for supported image files and pairs each with `<stem>.txt` if present.
pub fn collect_image_samples(
    image_dir: &Path,
    default_caption: &str,
) -> Result<Vec<ImageTrainingSample>, String> {
    if !image_dir.is_dir() {
        return Err(format!(
            "Image directory does not exist: {}",
            image_dir.display()
        ));
    }
    let entries = std::fs::read_dir(image_dir)
        .map_err(|e| format!("Failed to read {}: {e}", image_dir.display()))?;
    let mut paths = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && is_supported_image(&p) {
            paths.push(p);
        }
    }
    paths.sort();
    if paths.is_empty() {
        return Err(format!(
            "No .png/.jpg/.jpeg/.webp images found in {}",
            image_dir.display()
        ));
    }

    let fallback = if default_caption.trim().is_empty() {
        "photo".to_string()
    } else {
        default_caption.trim().to_string()
    };

    let samples = paths
        .into_iter()
        .map(|path| {
            let txt_path = path.with_extension("txt");
            let caption = std::fs::read_to_string(&txt_path)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| fallback.clone());
            ImageTrainingSample { path, caption }
        })
        .collect();
    Ok(samples)
}

/// Center-crops to square, resizes to `resolution x resolution`, and normalizes RGB to `[-1, 1]`.
pub fn load_preprocessed_image_tensor(
    path: &Path,
    resolution: usize,
    device: &Device,
) -> Result<Tensor, String> {
    let dyn_img =
        image::open(path).map_err(|e| format!("Failed to open image {}: {e}", path.display()))?;
    let (w, h) = (dyn_img.width(), dyn_img.height());
    let side = w.min(h);
    let x0 = (w - side) / 2;
    let y0 = (h - side) / 2;
    let cropped = dyn_img.crop_imm(x0, y0, side, side);
    let resized = cropped.resize_exact(resolution as u32, resolution as u32, FilterType::Lanczos3);
    let rgb = resized.to_rgb8();
    let res = resolution;
    let mut chw = vec![0.0f32; 3 * res * res];
    for y in 0..res {
        for x in 0..res {
            let px = rgb.get_pixel(x as u32, y as u32);
            let idx = y * res + x;
            chw[idx] = (px[0] as f32 / 127.5) - 1.0;
            chw[res * res + idx] = (px[1] as f32 / 127.5) - 1.0;
            chw[2 * res * res + idx] = (px[2] as f32 / 127.5) - 1.0;
        }
    }
    Tensor::from_vec(chw, (1, 3, res, res), device).map_err(|e| e.to_string())
}

fn is_target_lora_weight(unet_key: &str) -> bool {
    (unet_key.contains(".attn1.") || unet_key.contains(".attn2."))
        && (unet_key.ends_with(".to_q.weight")
            || unet_key.ends_with(".to_k.weight")
            || unet_key.ends_with(".to_v.weight")
            || unet_key.ends_with(".to_out.0.weight"))
}

/// Converts a Candle Diffusers UNet weight key into the Kohya `lora_unet_*` base name
/// expected by `sd_pipeline::apply_lora_to_maps`.
pub fn unet_key_to_kohya_base(unet_key: &str) -> String {
    let stem = unet_key.strip_suffix(".weight").unwrap_or(unet_key);
    format!("lora_unet_{}", stem.replace('.', "_"))
}

fn build_sd15_alpha_cumprod() -> Vec<f64> {
    let beta_start = 0.00085f64.sqrt();
    let beta_end = 0.012f64.sqrt();
    let mut alphas_cumprod = Vec::with_capacity(DDPM_TIMESTEPS);
    let mut prod = 1.0f64;
    for i in 0..DDPM_TIMESTEPS {
        let t = i as f64 / (DDPM_TIMESTEPS - 1) as f64;
        let beta = (beta_start + t * (beta_end - beta_start)).powi(2);
        prod *= 1.0 - beta;
        alphas_cumprod.push(prod);
    }
    alphas_cumprod
}

fn check_cancelled(flag: &Option<Arc<AtomicBool>>) -> Result<(), String> {
    if flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed)) {
        return Err("Image LoRA training cancelled by user".to_string());
    }
    Ok(())
}

/// Trains an SD 1.5 UNet LoRA adapter on a folder of images + `.txt` captions and writes
/// a Kohya-compatible `.safetensors` file usable directly by Zigma's SD inference pipeline.
pub fn train_sd15_image_lora<F>(
    config: &ImageLoraConfig,
    mut on_event: F,
) -> Result<ImageLoraSummary, String>
where
    F: FnMut(ImageLoraEvent),
{
    if config.steps == 0 {
        return Err("Training steps must be at least 1".to_string());
    }
    if config.micro_batches == 0 {
        return Err("Micro-batches must be at least 1".to_string());
    }
    if config.rank == 0 {
        return Err("LoRA rank must be at least 1".to_string());
    }
    if !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
        return Err("Learning rate must be finite and greater than 0".to_string());
    }
    if let Some(gamma) = config.min_snr_gamma {
        if !gamma.is_finite() || gamma <= 0.0 {
            return Err("min_snr_gamma must be finite and greater than 0".to_string());
        }
    }
    if !config.caption_dropout.is_finite() || !(0.0..=1.0).contains(&config.caption_dropout) {
        return Err("caption_dropout must be between 0.0 and 1.0".to_string());
    }
    if !config.model_path.is_file() {
        return Err(format!(
            "Base checkpoint not found: {}",
            config.model_path.display()
        ));
    }

    let resolution = (config.resolution / 8).max(32) * 8;
    let samples = collect_image_samples(&config.image_dir, &config.default_caption)?;
    on_event(ImageLoraEvent::DatasetLoaded {
        image_count: samples.len(),
    });

    let (device, device_label) = select_training_device();
    on_event(ImageLoraEvent::Stage {
        status: format!(
            "Memory-mapping {} on {device_label}...",
            config.model_path.display()
        ),
    });

    let mmap = unsafe { candle::safetensors::MmapedSafetensors::new(&config.model_path) }
        .map_err(|e| format!("Failed to mmap {}: {e}", config.model_path.display()))?;
    let all_names: Vec<String> = mmap.tensors().into_iter().map(|(n, _)| n).collect();

    let is_sdxl = all_names
        .iter()
        .any(|n| n.starts_with("conditioner.embedders.1.") || n.contains("add_embedding"));
    if is_sdxl {
        return Err("SDXL checkpoints are not yet supported for image LoRA training; use an SD 1.5 checkpoint.".to_string());
    }

    let has_unet = all_names
        .iter()
        .any(|n| n.starts_with("model.diffusion_model."));
    let has_vae = all_names
        .iter()
        .any(|n| n.starts_with("first_stage_model."));
    let has_clip = all_names
        .iter()
        .any(|n| n.starts_with("cond_stage_model.transformer."));
    if !has_unet || !has_vae || !has_clip {
        return Err(format!(
            "Checkpoint {} is missing SD 1.5 LDM components (clip={}, vae={}, unet={}).",
            config.model_path.display(),
            has_clip,
            has_vae,
            has_unet
        ));
    }

    // 1. Pre-encode all training images with VAE, then drop VAE.
    on_event(ImageLoraEvent::Stage {
        status: format!(
            "Encoding {} images into VAE latents ({resolution}x{resolution})...",
            samples.len()
        ),
    });
    let mut vae_map = HashMap::new();
    for name in &all_names {
        if name.starts_with("first_stage_model.") {
            let t = mmap
                .load(name, &device)
                .and_then(|t| t.to_dtype(DType::F32))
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
    .map_err(|e| format!("Failed to build VAE: {e}"))?;

    let mut cached_latents = Vec::with_capacity(samples.len());
    for sample in &samples {
        check_cancelled(&config.cancel_flag)?;
        let img = load_preprocessed_image_tensor(&sample.path, resolution, &device)?;
        let dist = vae
            .encode(&img)
            .map_err(|e| format!("VAE encode failed for {}: {e}", sample.path.display()))?;
        let latent = (dist.sample().map_err(|e| e.to_string())? * SD15_VAE_SCALE)
            .map_err(|e| e.to_string())?
            .detach();
        cached_latents.push(latent);
    }
    drop(vae);

    // 2. Pre-encode unique captions with CLIP, then drop CLIP.
    on_event(ImageLoraEvent::Stage {
        status: "Encoding captions with CLIP text encoder...".to_string(),
    });
    let sd_cfg = StableDiffusionConfig::v1_5(None, Some(resolution), Some(resolution));
    let tokenizer = load_clip_tokenizer()?;
    let mut clip_map = HashMap::new();
    for name in &all_names {
        if let Some(rest) = name.strip_prefix("cond_stage_model.transformer.") {
            let t = mmap
                .load(name, &device)
                .and_then(|t| t.to_dtype(DType::F32))
                .map_err(|e| e.to_string())?;
            clip_map.insert(rest.to_string(), t);
        }
    }
    let clip = ClipTextTransformer::new(
        VarBuilder::from_tensors(clip_map, DType::F32, &device),
        &sd_cfg.clip,
    )
    .map_err(|e| format!("Failed to build CLIP text encoder: {e}"))?;

    let mut caption_cache: HashMap<String, Tensor> = HashMap::new();
    let mut cached_text_embs = Vec::with_capacity(samples.len());
    for sample in &samples {
        check_cancelled(&config.cancel_flag)?;
        if let Some(emb) = caption_cache.get(&sample.caption) {
            cached_text_embs.push(emb.clone());
        } else {
            let emb = encode_clip_prompt(&tokenizer, &clip, &sample.caption, &device)?
                .to_dtype(DType::F32)
                .map_err(|e| e.to_string())?
                .detach();
            caption_cache.insert(sample.caption.clone(), emb.clone());
            cached_text_embs.push(emb);
        }
    }
    drop(clip);

    // 3. Load frozen UNet weights in F32 and attach trainable LoRA bindings.
    on_event(ImageLoraEvent::Stage {
        status: "Loading UNet2D and initializing LoRA layers...".to_string(),
    });
    let mut base_unet = HashMap::new();
    for name in &all_names {
        if name.starts_with("model.diffusion_model.") {
            let t = mmap
                .load(name, &device)
                .and_then(|t| t.to_dtype(DType::F32))
                .map_err(|e| e.to_string())?;
            base_unet.insert(remap_unet_key(name), t.detach());
        }
    }

    let varmap = VarMap::new();
    let mut bindings = Vec::new();
    let mut target_keys: Vec<String> = base_unet
        .keys()
        .filter(|k| is_target_lora_weight(k))
        .cloned()
        .collect();
    target_keys.sort();

    let init_std = 1.0f64 / (config.rank as f64).sqrt();
    for key in target_keys {
        let Some(base_w) = base_unet.get(&key) else {
            continue;
        };
        let Ok((out_dim, in_dim)) = base_w.dims2() else {
            continue;
        };
        let kohya_base = unet_key_to_kohya_base(&key);
        let down_init = Tensor::randn(0.0f32, init_std as f32, (config.rank, in_dim), &device)
            .map_err(|e| e.to_string())?;
        let up_init = Tensor::zeros((out_dim, config.rank), DType::F32, &device)
            .map_err(|e| e.to_string())?;
        let down = Var::from_tensor(&down_init).map_err(|e| e.to_string())?;
        let up = Var::from_tensor(&up_init).map_err(|e| e.to_string())?;
        {
            let mut data = varmap.data().lock().map_err(|e| e.to_string())?;
            data.insert(format!("{kohya_base}.lora_down.weight"), down.clone());
            data.insert(format!("{kohya_base}.lora_up.weight"), up.clone());
        }
        bindings.push(LoraBinding {
            unet_key: key,
            kohya_base,
            base_w: base_w.clone(),
            down,
            up,
        });
    }

    if bindings.is_empty() {
        return Err("No attention projection weights found in UNet for LoRA injection".to_string());
    }

    let scale = f64::from(config.alpha) / config.rank as f64;
    let unet_cfg = sd15_unet_config();
    let alphas_cumprod = build_sd15_alpha_cumprod();
    let mut optimizer = candle_nn::AdamW::new_lr(varmap.all_vars(), config.learning_rate)
        .map_err(|e| format!("Failed to initialize AdamW optimizer: {e}"))?;
    let mut rng = StdRng::seed_from_u64(config.seed);

    on_event(ImageLoraEvent::Stage {
        status: format!(
            "Training {} LoRA layers (rank={}, lr={:.1e}) for {} steps...",
            bindings.len(),
            config.rank,
            config.learning_rate,
            config.steps
        ),
    });

    let mut final_loss = 0.0f32;
    let mut steps_completed = 0usize;
    for step in 1..=config.steps {
        check_cancelled(&config.cancel_flag)?;
        let t_step = Instant::now();
        let idx = rng.gen_range(0..cached_latents.len());
        let timestep = rng.gen_range(0..DDPM_TIMESTEPS);
        let latent = &cached_latents[idx];
        let text_emb = &cached_text_embs[idx];

        let noise =
            Tensor::randn(0.0f32, 1.0f32, latent.shape(), &device).map_err(|e| e.to_string())?;
        let alpha_t = alphas_cumprod[timestep];
        let sqrt_alpha = alpha_t.sqrt();
        let sqrt_one_minus = (1.0 - alpha_t).sqrt();
        let noisy_latent = ((latent * sqrt_alpha).map_err(|e| e.to_string())?
            + (&noise * sqrt_one_minus).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;

        let mut step_map = base_unet.clone();
        for b in &bindings {
            let delta = (b
                .up
                .as_tensor()
                .matmul(b.down.as_tensor())
                .map_err(|e| e.to_string())?
                * scale)
                .map_err(|e| e.to_string())?;
            let merged = (&b.base_w + &delta).map_err(|e| e.to_string())?;
            step_map.insert(b.unet_key.clone(), merged);
        }

        let unet = UNet2DConditionModel::new(
            VarBuilder::from_tensors(step_map, DType::F32, &device),
            4,
            4,
            false,
            unet_cfg.clone(),
        )
        .map_err(|e| format!("UNet step build error: {e}"))?;

        let pred = unet
            .forward(&noisy_latent, timestep as f64, text_emb)
            .map_err(|e| format!("UNet forward error: {e}"))?;
        let loss = (&pred - &noise)
            .map_err(|e| e.to_string())?
            .sqr()
            .map_err(|e| e.to_string())?
            .mean_all()
            .map_err(|e| e.to_string())?;
        let grads = loss
            .backward()
            .map_err(|e| format!("UNet backward error: {e}"))?;
        optimizer
            .step(&grads)
            .map_err(|e| format!("AdamW step error: {e}"))?;

        final_loss = loss.to_scalar::<f32>().map_err(|e| e.to_string())?;
        steps_completed = step;
        let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
        on_event(ImageLoraEvent::Step {
            step,
            total_steps: config.steps,
            loss: final_loss,
            step_ms,
        });
    }

    if let Some(parent) = config.output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
        }
    }

    let mut export_map: HashMap<String, Tensor> = HashMap::with_capacity(bindings.len() * 3);
    for b in &bindings {
        export_map.insert(
            format!("{}.lora_down.weight", b.kohya_base),
            b.down
                .as_tensor()
                .to_device(&Device::Cpu)
                .map_err(|e| e.to_string())?,
        );
        export_map.insert(
            format!("{}.lora_up.weight", b.kohya_base),
            b.up.as_tensor()
                .to_device(&Device::Cpu)
                .map_err(|e| e.to_string())?,
        );
        let alpha_t = Tensor::new(config.alpha, &Device::Cpu).map_err(|e| e.to_string())?;
        export_map.insert(format!("{}.alpha", b.kohya_base), alpha_t);
    }
    let tensor_count = export_map.len();
    candle::safetensors::save(&export_map, &config.output_path)
        .map_err(|e| format!("Failed to save {}: {e}", config.output_path.display()))?;

    on_event(ImageLoraEvent::Saved {
        output_path: config.output_path.clone(),
        tensor_count,
    });

    Ok(ImageLoraSummary {
        output_path: config.output_path.clone(),
        image_count: samples.len(),
        steps_completed,
        final_loss,
        lora_layers: bindings.len(),
        device_label: device_label.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kohya_key_roundtrip_matches_unet_target() {
        let key = "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0.weight";
        assert!(is_target_lora_weight(key));
        let kohya = unet_key_to_kohya_base(key);
        assert_eq!(
            kohya,
            "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn2_to_out_0"
        );
    }

    #[test]
    fn collect_samples_reads_matching_txt_captions_and_fallback() {
        let dir = std::env::temp_dir().join(format!(
            "zigma_img_lora_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let img1 = image::RgbImage::new(64, 64);
        let img2 = image::RgbImage::new(64, 64);
        img1.save(dir.join("a.png")).unwrap();
        img2.save(dir.join("b.jpg")).unwrap();
        std::fs::write(dir.join("a.txt"), "custom style subject\n").unwrap();

        let samples = collect_image_samples(&dir, "fallback caption").unwrap();
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].caption, "custom style subject");
        assert_eq!(samples[1].caption, "fallback caption");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
