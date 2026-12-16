use crate::inference::sd_pipeline::{
    encode_clip_prompt, insert_sdxl_clip2_tensor, load_clip_tokenizer, remap_sdxl_unet_key,
    remap_unet_key, remap_vae_key, run_safetensors_sd_pipeline, sd15_unet_config, sdxl_unet_config,
    SdGenerationParams,
};
use crate::training::distributed::{pack_weights_bin, unpack_weights_bin};
use crate::training::lora_unet::LoraUNet2DConditionModel;
use crate::training::{commit_temp_file_atomic, write_file_atomic};
use candle::{DType, Device, IndexOp, Tensor, Var, D};
use candle_nn::{VarBuilder, VarMap};
use candle_transformers::models::stable_diffusion::{
    clip::ClipTextTransformer,
    vae::{AutoEncoderKL, AutoEncoderKLConfig},
    StableDiffusionConfig,
};
use image::{imageops::FilterType, DynamicImage};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex, OnceLock,
};
use std::time::{Instant, UNIX_EPOCH};

const SD15_VAE_SCALE: f64 = 0.18215;
const SDXL_VAE_SCALE: f64 = 0.13025;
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
            grad_clip_norm: 1.0,
            warmup_steps: 0,
            rank: 8,
            alpha: 8.0,
            min_snr_gamma: Some(5.0),
            caption_dropout: 0.0,
            random_flip: false,
            aspect_bucketing: true,
            base_storage_f16: false,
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
pub enum ImageLoraEvent {
    Stage {
        status: String,
    },
    DeviceSelected {
        device_label: String,
        is_cpu_fallback: bool,
        note: Option<String>,
    },
    DatasetLoaded {
        image_count: usize,
    },
    Step {
        step: usize,
        total_steps: usize,
        loss: f32,
        lr: f64,
        step_ms: f64,
    },
    Preview {
        step: usize,
        png_path: PathBuf,
        png_bytes: Vec<u8>,
    },
    Saved {
        output_path: PathBuf,
        tensor_count: usize,
    },
}

/// Inspects a `.safetensors` checkpoint header without loading weights to determine whether it is SDXL.
pub fn detect_safetensors_is_sdxl(model_path: &Path) -> Result<bool, String> {
    let mmap = unsafe { candle::safetensors::MmapedSafetensors::new(model_path) }
        .map_err(|e| format!("Failed to mmap {}: {e}", model_path.display()))?;
    let all_names: Vec<String> = mmap.tensors().into_iter().map(|(n, _)| n).collect();
    Ok(all_names.iter().any(|n| {
        n.starts_with("conditioner.embedders.1.")
            || n.contains("add_embedding")
            || n.contains("label_emb")
    }))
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

#[derive(Debug, Clone)]
struct CachedSampleEntry {
    latent: Tensor,
    flipped_latent: Option<Tensor>,
    text_emb: Tensor,
    pooled_emb: Option<Tensor>,
    time_ids: Option<Tensor>,
    bucket: (usize, usize),
}

/// Computes Min-SNR-gamma loss weighting `min(SNR, gamma) / SNR` for a DDPM alpha_cumprod.
/// Guards `gamma <= 0.0`, `alpha_cumprod <= 0.0`, or non-finite inputs cleanly with `1.0`.
pub fn min_snr_weight(alpha_cumprod: f64, gamma: f64) -> f64 {
    if !alpha_cumprod.is_finite() || !gamma.is_finite() || alpha_cumprod <= 0.0 || gamma <= 0.0 {
        return 1.0;
    }
    let one_minus_alpha = (1.0 - alpha_cumprod).max(1e-12);
    let snr = alpha_cumprod / one_minus_alpha;
    if !snr.is_finite() || snr <= 0.0 {
        1.0
    } else {
        snr.min(gamma) / snr
    }
}

/// Computes linear warmup followed by cosine decay down to `0.1 * base_lr`.
pub fn scheduled_lr(base_lr: f64, step: usize, total_steps: usize, warmup_steps: usize) -> f64 {
    if !base_lr.is_finite() || base_lr <= 0.0 || total_steps == 0 {
        return base_lr;
    }
    let eff_warmup = if warmup_steps == 0 && total_steps >= 10 {
        (total_steps / 10).min(50)
    } else {
        warmup_steps.min(total_steps)
    };
    if eff_warmup > 0 && step <= eff_warmup {
        return base_lr * (step as f64 / eff_warmup as f64);
    }
    if total_steps <= eff_warmup {
        return base_lr;
    }
    let span = (total_steps - eff_warmup).max(1) as f64;
    let progress = (step.saturating_sub(eff_warmup) as f64 / span).clamp(0.0, 1.0);
    let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    base_lr * (0.1 + 0.9 * cosine)
}

/// Computes `(bucket_w, bucket_h)` multiples of 64 preserving aspect ratio (clamped `[0.5, 2.0]`)
/// around `target_resolution^2` pixel area.
pub fn compute_aspect_bucket(orig_w: u32, orig_h: u32, target_resolution: usize) -> (usize, usize) {
    let base = (target_resolution / 8).max(8) * 8;
    let quant = if base >= 64 { 64 } else { 8 };
    let min_side = if base >= 256 { 256 } else { base };
    let max_side = (base * 2).max(min_side);

    let w = f64::from(orig_w.max(1));
    let h = f64::from(orig_h.max(1));
    let ratio = (w / h).clamp(0.5, 2.0);
    let area = (base as f64) * (base as f64);

    let raw_w = (area * ratio).sqrt();
    let raw_h = (area / ratio).sqrt();
    let round_q = |val: f64| -> usize {
        let q = ((val / quant as f64).round() as usize).max(1) * quant;
        q.clamp(min_side, max_side)
    };
    (round_q(raw_w), round_q(raw_h))
}

pub(crate) fn select_training_device(
    is_sdxl: bool,
    prefer_cuda_sdxl: bool,
) -> (Device, &'static str, Option<String>) {
    #[cfg(target_os = "macos")]
    {
        // CUDA opt-in only matters on non-macOS targets.
        let _ = prefer_cuda_sdxl;
        match Device::new_metal(0) {
            Ok(dev) => {
                return (
                    dev,
                    if is_sdxl {
                        "Apple M4 Metal (SDXL Candle F32 LoRA)"
                    } else {
                        "Apple M4 Metal (Candle F32 LoRA)"
                    },
                    None,
                );
            }
            Err(err) => {
                return (
                    Device::Cpu,
                    "CPU (Candle F32 LoRA)",
                    Some(format!("Apple Metal device initialization failed: {err}")),
                );
            }
        }
    }
    #[cfg(feature = "cuda")]
    {
        // Pascal sm_61 defaults SDXL LoRA to Mac M4 / CPU unless explicit CUDA opt-in.
        if !is_sdxl || prefer_cuda_sdxl {
            match Device::new_cuda(0) {
                Ok(dev) => return (dev, "NVIDIA CUDA (Candle F32 LoRA)", None),
                Err(err) => {
                    return (
                        Device::Cpu,
                        "CPU (Candle F32 LoRA)",
                        Some(format!("CUDA device initialization failed: {err}")),
                    );
                }
            }
        } else {
            return (
                Device::Cpu,
                "CPU (Candle F32 LoRA)",
                Some(
                    "SDXL CUDA LoRA opt-in disabled (enable 'Allow SDXL on <12GB Pascal' or pass --allow-cuda-sdxl to use GPU)"
                        .to_string(),
                ),
            );
        }
    }
    #[cfg(not(any(target_os = "macos", feature = "cuda")))]
    {
        let _ = (is_sdxl, prefer_cuda_sdxl);
        (
            Device::Cpu,
            "CPU (Candle F32 LoRA)",
            Some(
                "Binary was built without Candle CUDA (`--features cuda`); LoRA training is running on CPU (~200s/step). Rebuild zigma-node with `--features native-cuda,cuda` or run locally on Apple Metal."
                    .to_string(),
            ),
        )
    }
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

pub(crate) fn dyn_image_to_tensor(img: &DynamicImage, device: &Device) -> Result<Tensor, String> {
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let chw = crate::compute::zig_kernels::hwc_u8_to_chw_f32(rgb.as_raw(), w, h)?;
    Tensor::from_vec(chw, (1, 3, h, w), device).map_err(|e| e.to_string())
}

fn preprocess_image_with_bucket(
    path: &Path,
    target_w: usize,
    target_h: usize,
    center_square: bool,
) -> Result<(DynamicImage, [f32; 6]), String> {
    let dyn_img =
        image::open(path).map_err(|e| format!("Failed to open image {}: {e}", path.display()))?;
    let (orig_w, orig_h) = (dyn_img.width(), dyn_img.height());
    let (cropped, crop_top, crop_left) = if center_square {
        let side = orig_w.min(orig_h);
        let x0 = (orig_w - side) / 2;
        let y0 = (orig_h - side) / 2;
        (dyn_img.crop_imm(x0, y0, side, side), y0, x0)
    } else {
        let scale = (target_w as f64 / f64::from(orig_w.max(1)))
            .max(target_h as f64 / f64::from(orig_h.max(1)));
        let resized_w = ((f64::from(orig_w) * scale).round() as u32).max(target_w as u32);
        let resized_h = ((f64::from(orig_h) * scale).round() as u32).max(target_h as u32);
        let scaled = dyn_img.resize_exact(resized_w, resized_h, FilterType::Lanczos3);
        let x0 = (resized_w.saturating_sub(target_w as u32)) / 2;
        let y0 = (resized_h.saturating_sub(target_h as u32)) / 2;
        return Ok((
            scaled.crop_imm(x0, y0, target_w as u32, target_h as u32),
            [
                orig_h as f32,
                orig_w as f32,
                y0 as f32,
                x0 as f32,
                target_h as f32,
                target_w as f32,
            ],
        ));
    };
    let resized = cropped.resize_exact(target_w as u32, target_h as u32, FilterType::Lanczos3);
    Ok((
        resized,
        [
            orig_h as f32,
            orig_w as f32,
            crop_top as f32,
            crop_left as f32,
            target_h as f32,
            target_w as f32,
        ],
    ))
}

/// Center-crops to square, resizes to `resolution x resolution`, and normalizes RGB to `[-1, 1]`.
pub fn load_preprocessed_image_tensor(
    path: &Path,
    resolution: usize,
    device: &Device,
) -> Result<Tensor, String> {
    let (img, _) = preprocess_image_with_bucket(path, resolution, resolution, true)?;
    dyn_image_to_tensor(&img, device)
}

/// Converts a Candle Diffusers UNet weight key into the Kohya `lora_unet_*` base name
/// expected by `sd_pipeline::apply_lora_to_maps`.
pub fn unet_key_to_kohya_base(unet_key: &str) -> String {
    let stem = unet_key.strip_suffix(".weight").unwrap_or(unet_key);
    format!("lora_unet_{}", stem.replace('.', "_"))
}

pub(crate) fn build_sd_alpha_cumprod() -> Vec<f64> {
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

fn check_cancelled(flag: &Option<Arc<AtomicBool>>) -> bool {
    flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed))
}

pub(crate) fn save_safetensors_atomic(
    tensors: &HashMap<String, Tensor>,
    target: &Path,
) -> Result<(), String> {
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)
        .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("lora.safetensors");
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}", uuid::Uuid::new_v4()));
    if let Err(e) = candle::safetensors::save(tensors, &tmp_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "Failed writing staged safetensors {}: {e}",
            tmp_path.display()
        ));
    }
    commit_temp_file_atomic(&tmp_path, target)
}

/// Strictly `F32` AdamW optimizer for LoRA parameters supporting accumulated gradients,
/// non-finite circuit breakers, global L2 norm clipping, and resumable state snapshots.
pub struct LoraAdamW {
    vars: Vec<(String, Var)>,
    m: HashMap<String, Tensor>,
    v: HashMap<String, Tensor>,
    step_t: usize,
    weight_decay: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
}

impl LoraAdamW {
    pub fn new(vars: Vec<(String, Var)>) -> Result<Self, String> {
        let mut m = HashMap::with_capacity(vars.len());
        let mut v = HashMap::with_capacity(vars.len());
        for (name, var) in &vars {
            if var.dtype() != DType::F32 {
                return Err(format!(
                    "LoRA parameter {name} must stay in F32 (got {:?})",
                    var.dtype()
                ));
            }
            m.insert(
                name.clone(),
                Tensor::zeros(var.shape(), DType::F32, var.device()).map_err(|e| e.to_string())?,
            );
            v.insert(
                name.clone(),
                Tensor::zeros(var.shape(), DType::F32, var.device()).map_err(|e| e.to_string())?,
            );
        }
        Ok(Self {
            vars,
            m,
            v,
            step_t: 0,
            weight_decay: 1e-2,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        })
    }

    pub fn step_count(&self) -> usize {
        self.step_t
    }

    pub(crate) fn export_state_map(&self) -> Result<HashMap<String, Vec<f32>>, String> {
        let mut map: HashMap<String, Vec<f32>> = HashMap::with_capacity(self.vars.len() * 3);
        for (name, var) in &self.vars {
            map.insert(format!("w::{name}"), tensor_to_f32_vec(var.as_tensor())?);
            if let Some(m_t) = self.m.get(name) {
                map.insert(format!("m::{name}"), tensor_to_f32_vec(m_t)?);
            }
            if let Some(v_t) = self.v.get(name) {
                map.insert(format!("v::{name}"), tensor_to_f32_vec(v_t)?);
            }
        }
        Ok(map)
    }

    pub(crate) fn import_state_map(
        &mut self,
        step: usize,
        map: &HashMap<String, Vec<f32>>,
    ) -> Result<(), String> {
        for (name, var) in &self.vars {
            let dev = var.device().clone();
            let shape = var.shape().clone();
            let elem_count = shape.elem_count();
            if let Some(w_vec) = map.get(&format!("w::{name}")) {
                if w_vec.len() == elem_count {
                    let t = Tensor::from_vec(w_vec.clone(), shape.clone(), &dev)
                        .map_err(|e| e.to_string())?;
                    var.set(&t).map_err(|e| e.to_string())?;
                }
            }
            if let Some(m_vec) = map.get(&format!("m::{name}")) {
                if m_vec.len() == elem_count {
                    let t = Tensor::from_vec(m_vec.clone(), shape.clone(), &dev)
                        .map_err(|e| e.to_string())?;
                    self.m.insert(name.clone(), t);
                }
            }
            if let Some(v_vec) = map.get(&format!("v::{name}")) {
                if v_vec.len() == elem_count {
                    let t =
                        Tensor::from_vec(v_vec.clone(), shape, &dev).map_err(|e| e.to_string())?;
                    self.v.insert(name.clone(), t);
                }
            }
        }
        self.step_t = step;
        Ok(())
    }

    pub fn step_with_accumulated_grads(
        &mut self,
        acc_grads: &HashMap<String, Tensor>,
        lr: f64,
        grad_clip_norm: f64,
    ) -> Result<f64, String> {
        if !lr.is_finite() || lr <= 0.0 {
            return Err("LoRA learning rate must be finite and positive".into());
        }
        let mut active_names: Vec<&str> = Vec::with_capacity(self.vars.len());
        let mut sq_terms: Vec<Tensor> = Vec::with_capacity(self.vars.len());
        for (name, _) in &self.vars {
            if let Some(g) = acc_grads.get(name) {
                let sq = g
                    .to_dtype(DType::F32)
                    .and_then(|t| t.sqr())
                    .and_then(|t| t.sum_all())
                    .map_err(|e| format!("Grad norm failed for {name}: {e}"))?;
                active_names.push(name.as_str());
                sq_terms.push(sq);
            }
        }
        let mut sum_sq = 0.0f64;
        if !sq_terms.is_empty() {
            let per_param_sq = Tensor::stack(&sq_terms, 0)
                .and_then(|t| t.to_device(&Device::Cpu))
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| format!("Batched LoRA grad norm readback failed: {e}"))?;
            for (name, norm_sq) in active_names.iter().zip(per_param_sq.iter().copied()) {
                let sq_f64 = f64::from(norm_sq);
                if !sq_f64.is_finite() {
                    return Err(format!(
                        "Non-finite gradient detected for {name}; LoRA step aborted without mutating weights"
                    ));
                }
                sum_sq += sq_f64;
            }
        }
        let global_norm = sum_sq.sqrt();
        if !global_norm.is_finite() {
            return Err("Non-finite global LoRA gradient norm; step aborted".into());
        }
        let clip_scale =
            if grad_clip_norm > 0.0 && grad_clip_norm.is_finite() && global_norm > grad_clip_norm {
                grad_clip_norm / global_norm
            } else {
                1.0
            };

        self.step_t += 1;
        let scale_m = 1.0 / (1.0 - self.beta1.powi(self.step_t as i32));
        let scale_v = 1.0 / (1.0 - self.beta2.powi(self.step_t as i32));
        let lr_lambda = lr * self.weight_decay;

        for (name, var) in &self.vars {
            let Some(raw_g) = acc_grads.get(name) else {
                continue;
            };
            let g = if (clip_scale - 1.0).abs() > 1e-12 {
                (raw_g * clip_scale).map_err(|e| e.to_string())?
            } else {
                raw_g.clone()
            };
            let prev_m = self
                .m
                .get(name)
                .ok_or_else(|| format!("Missing m state for {name}"))?;
            let prev_v = self
                .v
                .get(name)
                .ok_or_else(|| format!("Missing v state for {name}"))?;

            let next_m = ((prev_m * self.beta1).map_err(|e| e.to_string())?
                + (&g * (1.0 - self.beta1)).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?
            .detach();
            let g_sq = g.sqr().map_err(|e| e.to_string())?;
            let next_v = ((prev_v * self.beta2).map_err(|e| e.to_string())?
                + (&g_sq * (1.0 - self.beta2)).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?
            .detach();

            let m_hat = (&next_m * scale_m).map_err(|e| e.to_string())?;
            let v_hat = (&next_v * scale_v).map_err(|e| e.to_string())?;
            let denom =
                (v_hat.sqrt().map_err(|e| e.to_string())? + self.eps).map_err(|e| e.to_string())?;
            let update = (m_hat / denom).map_err(|e| e.to_string())?;

            let decayed = (var.as_tensor() * (1.0 - lr_lambda)).map_err(|e| e.to_string())?;
            let next_theta = (decayed - (&update * lr).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?
                .detach();

            var.set(&next_theta).map_err(|e| e.to_string())?;
            self.m.insert(name.clone(), next_m);
            self.v.insert(name.clone(), next_v);
        }
        Ok(global_norm)
    }
}

#[derive(Serialize, Deserialize)]
struct LoraResumeMeta {
    step: usize,
    loss: f32,
    is_sdxl: bool,
    rank: usize,
    alpha: f32,
    #[serde(default)]
    dataset_sha256: Option<String>,
    #[serde(default)]
    base_model_sha256: Option<String>,
    #[serde(default)]
    resolution: Option<usize>,
    #[serde(default)]
    micro_batches: Option<usize>,
    weights_file: String,
    weights_sha256: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FileHashKey {
    path: PathBuf,
    len: u64,
    mtime_nanos: u128,
}

static FILE_SHA256_CACHE: OnceLock<Mutex<HashMap<FileHashKey, String>>> = OnceLock::new();

pub(crate) fn sha256_file(path: &Path) -> Result<String, String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("Failed to stat {} for SHA-256: {e}", path.display()))?;
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let key = FileHashKey {
        path: canon,
        len: meta.len(),
        mtime_nanos,
    };
    let cache = FILE_SHA256_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&key) {
            return Ok(hit.clone());
        }
    }
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("Failed to open {} for SHA-256: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 1024 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("Failed to hash {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = format!("sha256:{:x}", hasher.finalize());
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= 2048 {
            guard.clear();
        }
        guard.insert(key, digest.clone());
    }
    Ok(digest)
}

fn image_dataset_sha256(samples: &[ImageTrainingSample]) -> Result<String, String> {
    let mut hasher = Sha256::new();
    for sample in samples {
        let caption = sample.caption.as_bytes();
        hasher.update((caption.len() as u64).to_le_bytes());
        hasher.update(caption);

        let image_hash = sha256_file(&sample.path)?;
        let image_len = std::fs::metadata(&sample.path)
            .map_err(|e| format!("Failed to stat {}: {e}", sample.path.display()))?
            .len();
        hasher.update(image_len.to_le_bytes());
        hasher.update(image_hash.as_bytes());
    }
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

fn resume_sidecar_paths(output_path: &Path) -> (PathBuf, PathBuf) {
    let parent = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("lora");
    (
        parent.join(format!("{stem}.resume.json")),
        parent.join(format!("{stem}.resume.zbin")),
    )
}

fn tensor_to_f32_vec(t: &Tensor) -> Result<Vec<f32>, String> {
    t.to_dtype(DType::F32)
        .and_then(|x| x.to_device(&Device::Cpu))
        .and_then(|x| x.flatten_all())
        .and_then(|x| x.to_vec1::<f32>())
        .map_err(|e| e.to_string())
}

#[derive(Serialize, Deserialize)]
struct LoraPrepCacheMeta {
    version: u32,
    is_sdxl: bool,
    resolution: usize,
    aspect_bucketing: bool,
    random_flip: bool,
    uncond_text_dims: Vec<usize>,
    uncond_pooled_dims: Option<Vec<usize>>,
    samples: Vec<LoraPrepSampleMeta>,
}

#[derive(Serialize, Deserialize)]
struct LoraPrepSampleMeta {
    bucket: (usize, usize),
    latent_dims: Vec<usize>,
    has_flipped: bool,
    text_dims: Vec<usize>,
    pooled_dims: Option<Vec<usize>>,
    time_ids_dims: Option<Vec<usize>>,
}

fn lora_prep_cache_paths(
    image_dir: &Path,
    base_model_sha256: &str,
    dataset_sha256: &str,
    resolution: usize,
    aspect_bucketing: bool,
    random_flip: bool,
    is_sdxl: bool,
) -> (PathBuf, PathBuf) {
    let mut h = Sha256::new();
    h.update(b"zigma-lora-prep-v1:");
    h.update(base_model_sha256.as_bytes());
    h.update(b":");
    h.update(dataset_sha256.as_bytes());
    h.update(format!(":{resolution}:{aspect_bucketing}:{random_flip}:{is_sdxl}").as_bytes());
    let key = format!("{:x}", h.finalize());
    let short_key = &key[..24];
    let dir = image_dir.join(".zigma_lora_cache");
    (
        dir.join(format!("{short_key}.meta.json")),
        dir.join(format!("{short_key}.zbin")),
    )
}

#[allow(clippy::type_complexity)]
fn try_load_lora_prep_cache(
    meta_path: &Path,
    bin_path: &Path,
    expected_samples: usize,
    is_sdxl: bool,
    resolution: usize,
    aspect_bucketing: bool,
    random_flip: bool,
    device: &Device,
) -> Option<(Tensor, Option<Tensor>, Vec<CachedSampleEntry>)> {
    let meta_str = std::fs::read_to_string(meta_path).ok()?;
    let meta: LoraPrepCacheMeta = serde_json::from_str(&meta_str).ok()?;
    if meta.version != 1
        || meta.is_sdxl != is_sdxl
        || meta.resolution != resolution
        || meta.aspect_bucketing != aspect_bucketing
        || meta.random_flip != random_flip
        || meta.samples.len() != expected_samples
    {
        return None;
    }
    let bin = std::fs::read(bin_path).ok()?;
    let map = unpack_weights_bin(&bin);
    let make_tensor = |key: &str, dims: &[usize]| -> Option<Tensor> {
        let data = map.get(key)?;
        let expected: usize = dims.iter().copied().product();
        if data.len() != expected {
            return None;
        }
        Tensor::from_vec(data.clone(), dims, device)
            .ok()
            .map(|t| t.detach())
    };
    let uncond_text = make_tensor("uncond_text", &meta.uncond_text_dims)?;
    let uncond_pooled = match meta.uncond_pooled_dims.as_deref() {
        Some(dims) => Some(make_tensor("uncond_pooled", dims)?),
        None => None,
    };
    let mut entries = Vec::with_capacity(meta.samples.len());
    for (idx, sm) in meta.samples.iter().enumerate() {
        let latent = make_tensor(&format!("s{idx}.latent"), &sm.latent_dims)?;
        let flipped_latent = if sm.has_flipped {
            Some(make_tensor(&format!("s{idx}.flipped"), &sm.latent_dims)?)
        } else {
            None
        };
        let text_emb = make_tensor(&format!("s{idx}.text"), &sm.text_dims)?;
        let pooled_emb = match sm.pooled_dims.as_deref() {
            Some(dims) => Some(make_tensor(&format!("s{idx}.pooled"), dims)?),
            None => None,
        };
        let time_ids = match sm.time_ids_dims.as_deref() {
            Some(dims) => Some(make_tensor(&format!("s{idx}.time_ids"), dims)?),
            None => None,
        };
        entries.push(CachedSampleEntry {
            latent,
            flipped_latent,
            text_emb,
            pooled_emb,
            time_ids,
            bucket: sm.bucket,
        });
    }
    Some((uncond_text, uncond_pooled, entries))
}

#[allow(clippy::too_many_arguments)]
fn save_lora_prep_cache(
    meta_path: &Path,
    bin_path: &Path,
    is_sdxl: bool,
    resolution: usize,
    aspect_bucketing: bool,
    random_flip: bool,
    uncond_text: &Tensor,
    uncond_pooled: Option<&Tensor>,
    samples: &[CachedSampleEntry],
) -> Result<(), String> {
    if let Some(parent) = meta_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut map: HashMap<String, Vec<f32>> = HashMap::with_capacity(samples.len() * 4 + 2);
    map.insert("uncond_text".into(), tensor_to_f32_vec(uncond_text)?);
    let uncond_pooled_dims = if let Some(p) = uncond_pooled {
        map.insert("uncond_pooled".into(), tensor_to_f32_vec(p)?);
        Some(p.dims().to_vec())
    } else {
        None
    };
    let mut sample_metas = Vec::with_capacity(samples.len());
    for (idx, s) in samples.iter().enumerate() {
        map.insert(format!("s{idx}.latent"), tensor_to_f32_vec(&s.latent)?);
        let has_flipped = if let Some(ref f) = s.flipped_latent {
            map.insert(format!("s{idx}.flipped"), tensor_to_f32_vec(f)?);
            true
        } else {
            false
        };
        map.insert(format!("s{idx}.text"), tensor_to_f32_vec(&s.text_emb)?);
        let pooled_dims = if let Some(ref p) = s.pooled_emb {
            map.insert(format!("s{idx}.pooled"), tensor_to_f32_vec(p)?);
            Some(p.dims().to_vec())
        } else {
            None
        };
        let time_ids_dims = if let Some(ref t) = s.time_ids {
            map.insert(format!("s{idx}.time_ids"), tensor_to_f32_vec(t)?);
            Some(t.dims().to_vec())
        } else {
            None
        };
        sample_metas.push(LoraPrepSampleMeta {
            bucket: s.bucket,
            latent_dims: s.latent.dims().to_vec(),
            has_flipped,
            text_dims: s.text_emb.dims().to_vec(),
            pooled_dims,
            time_ids_dims,
        });
    }
    let bin_bytes = pack_weights_bin(&map);
    write_file_atomic(bin_path, &bin_bytes)?;
    let meta = LoraPrepCacheMeta {
        version: 1,
        is_sdxl,
        resolution,
        aspect_bucketing,
        random_flip,
        uncond_text_dims: uncond_text.dims().to_vec(),
        uncond_pooled_dims,
        samples: sample_metas,
    };
    let meta_json = serde_json::to_string(&meta).map_err(|e| e.to_string())?;
    write_file_atomic(meta_path, meta_json.as_bytes())
}

fn save_lora_resume_state(
    output_path: &Path,
    opt: &LoraAdamW,
    loss: f32,
    is_sdxl: bool,
    rank: usize,
    alpha: f32,
    dataset_sha256: &str,
    base_model_sha256: &str,
    resolution: usize,
    micro_batches: usize,
) -> Result<(), String> {
    let (meta_path, bin_path) = resume_sidecar_paths(output_path);
    let mut map: HashMap<String, Vec<f32>> = HashMap::with_capacity(opt.vars.len() * 3);
    for (name, var) in &opt.vars {
        map.insert(format!("w::{name}"), tensor_to_f32_vec(var.as_tensor())?);
        if let Some(m_t) = opt.m.get(name) {
            map.insert(format!("m::{name}"), tensor_to_f32_vec(m_t)?);
        }
        if let Some(v_t) = opt.v.get(name) {
            map.insert(format!("v::{name}"), tensor_to_f32_vec(v_t)?);
        }
    }
    let bin_bytes = pack_weights_bin(&map);
    let sha = sha256_hex(&bin_bytes);
    write_file_atomic(&bin_path, &bin_bytes)?;

    let file_name = bin_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("lora.resume.zbin")
        .to_string();
    let meta = LoraResumeMeta {
        step: opt.step_count(),
        loss,
        is_sdxl,
        rank,
        alpha,
        dataset_sha256: Some(dataset_sha256.to_string()),
        base_model_sha256: Some(base_model_sha256.to_string()),
        resolution: Some(resolution),
        micro_batches: Some(micro_batches),
        weights_file: file_name,
        weights_sha256: sha,
    };
    let meta_json = serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?;
    write_file_atomic(&meta_path, meta_json.as_bytes())
}

fn load_lora_resume_state(
    resume_path: &Path,
    opt: &mut LoraAdamW,
    is_sdxl: bool,
    rank: usize,
    alpha: f32,
    dataset_sha256: &str,
    base_model_sha256: &str,
    resolution: usize,
    micro_batches: usize,
) -> Result<(usize, f32), String> {
    let (meta_path, bin_fallback) =
        if resume_path.extension().and_then(|e| e.to_str()) == Some("json") {
            let bin = resume_path.with_extension("zbin");
            (resume_path.to_path_buf(), bin)
        } else {
            resume_sidecar_paths(resume_path)
        };
    if !meta_path.is_file() {
        return Err(format!(
            "LoRA resume metadata not found: {} (expected sidecar next to {})",
            meta_path.display(),
            resume_path.display()
        ));
    }
    let meta_str = std::fs::read_to_string(&meta_path)
        .map_err(|e| format!("Failed reading {}: {e}", meta_path.display()))?;
    let meta: LoraResumeMeta = serde_json::from_str(&meta_str).map_err(|e| e.to_string())?;
    if meta.is_sdxl != is_sdxl || meta.rank != rank {
        return Err(format!(
            "LoRA resume mismatch (saved sdxl={} rank={}, requested sdxl={} rank={})",
            meta.is_sdxl, meta.rank, is_sdxl, rank
        ));
    }
    if (meta.alpha - alpha).abs() > f32::EPSILON {
        return Err(format!(
            "LoRA resume alpha mismatch (saved {}, requested {})",
            meta.alpha, alpha
        ));
    }
    if meta.dataset_sha256.as_deref() != Some(dataset_sha256)
        || meta.base_model_sha256.as_deref() != Some(base_model_sha256)
        || meta.resolution != Some(resolution)
        || meta.micro_batches != Some(micro_batches)
    {
        return Err(
            "LoRA resume provenance mismatch (dataset, base model, resolution, or micro-batches changed; legacy sidecars must be restarted; use the exported adapter separately for weights-only inference)".into(),
        );
    }
    let bin_path = meta_path
        .parent()
        .map(|p| p.join(&meta.weights_file))
        .unwrap_or(bin_fallback);
    let bin_bytes = std::fs::read(&bin_path)
        .map_err(|e| format!("Failed reading {}: {e}", bin_path.display()))?;
    let actual_sha = sha256_hex(&bin_bytes);
    if actual_sha != meta.weights_sha256 {
        return Err(format!(
            "LoRA resume SHA-256 mismatch for {}: expected {}, got {actual_sha}",
            bin_path.display(),
            meta.weights_sha256
        ));
    }
    let map = unpack_weights_bin(&bin_bytes);
    for (name, var) in &opt.vars {
        let dev = var.device().clone();
        let shape = var.shape().clone();
        let elem_count = shape.elem_count();
        if let Some(w_vec) = map.get(&format!("w::{name}")) {
            if w_vec.len() == elem_count {
                let t = Tensor::from_vec(w_vec.clone(), shape.clone(), &dev)
                    .map_err(|e| e.to_string())?;
                var.set(&t).map_err(|e| e.to_string())?;
            }
        }
        if let Some(m_vec) = map.get(&format!("m::{name}")) {
            if m_vec.len() == elem_count {
                let t = Tensor::from_vec(m_vec.clone(), shape.clone(), &dev)
                    .map_err(|e| e.to_string())?;
                opt.m.insert(name.clone(), t);
            }
        }
        if let Some(v_vec) = map.get(&format!("v::{name}")) {
            if v_vec.len() == elem_count {
                let t = Tensor::from_vec(v_vec.clone(), shape, &dev).map_err(|e| e.to_string())?;
                opt.v.insert(name.clone(), t);
            }
        }
    }
    opt.step_t = meta.step;
    Ok((meta.step, meta.loss))
}

pub(crate) fn encode_clip_penultimate(
    tok: &tokenizers::Tokenizer,
    clip: &ClipTextTransformer,
    prompt: &str,
    device: &Device,
) -> Result<(Tensor, usize), String> {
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
    let eos_idx = ids.len().min(76);
    while ids.len() < 77 {
        ids.push(eos);
    }
    let input = Tensor::new(ids.as_slice(), device)
        .and_then(|t| t.unsqueeze(0))
        .map_err(|e| format!("CLIP tensor error: {e}"))?;
    let (normed_final, penultimate) = clip
        .forward_until_encoder_layer(&input, usize::MAX, -2)
        .map_err(|e| format!("CLIP penultimate forward error: {e}"))?;
    let _ = normed_final;
    Ok((penultimate, eos_idx))
}

pub(crate) fn encode_sdxl_clip2_penultimate_and_pooled(
    tok: &tokenizers::Tokenizer,
    clip2: &ClipTextTransformer,
    text_projection: Option<&Tensor>,
    prompt: &str,
    device: &Device,
) -> Result<(Tensor, Tensor), String> {
    let bos = 49406u32;
    let eos = 49407u32;
    let enc = tok
        .encode(prompt, false)
        .map_err(|e| format!("CLIP-2 encode error: {e}"))?;
    let mut ids = Vec::with_capacity(77);
    ids.push(bos);
    for &id in enc.get_ids().iter().take(75) {
        ids.push(id);
    }
    let eos_idx = ids.len().min(76);
    while ids.len() < 77 {
        ids.push(eos);
    }
    let input = Tensor::new(ids.as_slice(), device)
        .and_then(|t| t.unsqueeze(0))
        .map_err(|e| format!("CLIP-2 tensor error: {e}"))?;
    let (normed_final, penultimate) = clip2
        .forward_until_encoder_layer(&input, usize::MAX, -2)
        .map_err(|e| format!("CLIP-2 forward error: {e}"))?;
    let eos_hidden = normed_final
        .i((0, eos_idx))
        .and_then(|t| t.unsqueeze(0))
        .map_err(|e| e.to_string())?;
    let pooled = match text_projection {
        Some(proj) => eos_hidden.matmul(proj).map_err(|e| e.to_string())?,
        None => eos_hidden,
    };
    Ok((penultimate, pooled))
}

fn write_preview_png(
    config: &ImageLoraConfig,
    unet: &LoraUNet2DConditionModel,
    step: usize,
    resolution: usize,
    default_caption: &str,
) -> Result<PathBuf, String> {
    let preview_dir = config.preview_dir.clone().unwrap_or_else(|| {
        config
            .output_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .join("previews")
    });
    std::fs::create_dir_all(&preview_dir)
        .map_err(|e| format!("Failed creating preview dir {}: {e}", preview_dir.display()))?;
    let tmp_lora = preview_dir.join(format!(".preview_lora_{step}.safetensors"));
    let export_map = unet.export_kohya_tensors(config.alpha)?;
    save_safetensors_atomic(&export_map, &tmp_lora)?;

    let prompt = config
        .preview_prompt
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_caption);
    let sd_params = SdGenerationParams {
        model_path: config.model_path.clone(),
        lora_path: Some(tmp_lora.clone()),
        lora_scale: 1.0,
        extra_loras: Vec::new(),
        init_image: None,
        inpaint_mask: None,
        control_image: None,
        control_mode: "canny".into(),
        control_strength: 0.0,
        denoise: 1.0,
        prompt: prompt.to_string(),
        negative_prompt: "blurry, low quality".to_string(),
        width: resolution,
        height: resolution,
        steps: 12,
        cfg_scale: 7.0,
        sampler: "euler_ancestral".to_string(),
        scheduler: "normal".to_string(),
        seed: config.seed,
        cancel_flag: config.cancel_flag.clone(),
        worker_endpoint: None,
    };
    let output_res = run_safetensors_sd_pipeline(&sd_params, |_, _, _, _| {});
    let _ = std::fs::remove_file(&tmp_lora);
    let output = output_res?;

    let img_buf =
        image::RgbaImage::from_raw(output.image.width, output.image.height, output.image.rgba)
            .ok_or_else(|| "Failed to assemble preview RGBA buffer".to_string())?;
    let out_png = preview_dir.join(format!("preview_step_{step:05}.png"));
    let tmp_png = preview_dir.join(format!(
        ".preview_step_{step:05}.tmp.{}.png",
        uuid::Uuid::new_v4()
    ));
    if let Err(e) = img_buf.save(&tmp_png) {
        let _ = std::fs::remove_file(&tmp_png);
        return Err(format!("Failed saving preview PNG: {e}"));
    }
    commit_temp_file_atomic(&tmp_png, &out_png)?;
    Ok(out_png)
}

/// Trains an SD 1.5 or SDXL Kohya-compatible UNet LoRA adapter on a folder of images +
/// `.txt` captions using a zero-clone persistent `LoraUNet2DConditionModel`, Min-SNR-gamma
/// weighting, caption dropout, linear warmup + cosine LR decay, and atomic checkpoints.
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
    if !config.grad_clip_norm.is_finite() || config.grad_clip_norm < 0.0 {
        return Err("grad_clip_norm must be finite and non-negative".to_string());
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

    let resolution = (config.resolution / 8).max(8) * 8;
    let samples = collect_image_samples(&config.image_dir, &config.default_caption)?;
    let dataset_sha256 = image_dataset_sha256(&samples)?;
    let base_model_sha256 = sha256_file(&config.model_path)?;
    on_event(ImageLoraEvent::DatasetLoaded {
        image_count: samples.len(),
    });

    let mmap = unsafe { candle::safetensors::MmapedSafetensors::new(&config.model_path) }
        .map_err(|e| format!("Failed to mmap {}: {e}", config.model_path.display()))?;
    let all_names: Vec<String> = mmap.tensors().into_iter().map(|(n, _)| n).collect();

    let is_sdxl = all_names.iter().any(|n| {
        n.starts_with("conditioner.embedders.1.")
            || n.contains("add_embedding")
            || n.contains("label_emb")
    });
    let has_unet = all_names
        .iter()
        .any(|n| n.starts_with("model.diffusion_model."));
    let has_vae = all_names
        .iter()
        .any(|n| n.starts_with("first_stage_model."));
    let has_clip1 = all_names.iter().any(|n| {
        n.starts_with("cond_stage_model.transformer.")
            || n.starts_with("conditioner.embedders.0.transformer.")
    });
    let has_clip2 = all_names
        .iter()
        .any(|n| n.starts_with("conditioner.embedders.1.model."));
    if !has_unet || !has_vae || !has_clip1 || (is_sdxl && !has_clip2) {
        return Err(format!(
            "Checkpoint {} is missing LDM components (sdxl={is_sdxl}, clip1={has_clip1}, clip2={has_clip2}, vae={has_vae}, unet={has_unet}).",
            config.model_path.display()
        ));
    }

    let (device, device_label, device_note) =
        select_training_device(is_sdxl, config.prefer_cuda_sdxl);
    let is_cpu_fallback = matches!(device, Device::Cpu);
    let _metal_guard = if matches!(device, Device::Metal(_)) {
        crate::training::metal_lock::MetalTrainingGuard::acquire("image-lora").ok()
    } else {
        None
    };
    on_event(ImageLoraEvent::DeviceSelected {
        device_label: device_label.to_string(),
        is_cpu_fallback,
        note: device_note.clone(),
    });
    if let Some(note) = device_note {
        on_event(ImageLoraEvent::Stage {
            status: format!("⚠ {note}"),
        });
    }
    on_event(ImageLoraEvent::Stage {
        status: format!(
            "Memory-mapping {} ({}) on {device_label}...",
            config.model_path.display(),
            if is_sdxl { "SDXL" } else { "SD 1.5" }
        ),
    });

    let (cache_meta_path, cache_bin_path) = lora_prep_cache_paths(
        &config.image_dir,
        &base_model_sha256,
        &dataset_sha256,
        resolution,
        config.aspect_bucketing,
        config.random_flip,
        is_sdxl,
    );
    let (uncond_text, uncond_pooled, cached_samples) = if let Some(cached) =
        try_load_lora_prep_cache(
            &cache_meta_path,
            &cache_bin_path,
            samples.len(),
            is_sdxl,
            resolution,
            config.aspect_bucketing,
            config.random_flip,
            &device,
        ) {
        on_event(ImageLoraEvent::Stage {
            status: format!(
                "Loaded cached CLIP + VAE latents for {} image(s) from disk (skipped CLIP & VAE).",
                samples.len()
            ),
        });
        cached
    } else {
        // 1. Pre-encode unique captions + empty unconditional "" prompt with CLIP (sequential for SDXL), then drop CLIP.
        on_event(ImageLoraEvent::Stage {
            status: if is_sdxl {
                "Encoding captions sequentially with dual SDXL CLIP-L + OpenCLIP-G...".to_string()
            } else {
                "Encoding captions + unconditional dropout prompt with CLIP...".to_string()
            },
        });
        let sd_cfg = if is_sdxl {
            StableDiffusionConfig::sdxl(Some(1), Some(resolution), Some(resolution))
        } else {
            StableDiffusionConfig::v1_5(None, Some(resolution), Some(resolution))
        };
        let tokenizer = load_clip_tokenizer()?;
        let mut clip1_map = HashMap::new();
        for name in &all_names {
            if let Some(rest) = name
                .strip_prefix("cond_stage_model.transformer.")
                .or_else(|| name.strip_prefix("conditioner.embedders.0.transformer."))
            {
                let t = mmap
                    .load(name, &device)
                    .and_then(|t| t.to_dtype(DType::F32))
                    .map_err(|e| e.to_string())?;
                clip1_map.insert(rest.to_string(), t);
            }
        }
        let clip1 = ClipTextTransformer::new(
            VarBuilder::from_tensors(clip1_map, DType::F32, &device),
            &sd_cfg.clip,
        )
        .map_err(|e| format!("Failed to build CLIP-1 text encoder: {e}"))?;

        let mut unique_captions: Vec<String> = Vec::new();
        unique_captions.push(String::new());
        for s in &samples {
            if !unique_captions.iter().any(|c| c == &s.caption) {
                unique_captions.push(s.caption.clone());
            }
        }

        let mut clip1_cache: HashMap<String, Tensor> =
            HashMap::with_capacity(unique_captions.len());
        for caption in &unique_captions {
            if check_cancelled(&config.cancel_flag) {
                return Err("Image LoRA training cancelled during CLIP encoding".into());
            }
            let emb = if is_sdxl {
                encode_clip_penultimate(&tokenizer, &clip1, caption, &device)?.0
            } else {
                encode_clip_prompt(&tokenizer, &clip1, caption, &device)?
            }
            .to_dtype(DType::F32)
            .map_err(|e| e.to_string())?
            .detach();
            clip1_cache.insert(caption.clone(), emb);
        }
        drop(clip1);

        let mut text_cache: HashMap<String, (Tensor, Option<Tensor>)> =
            HashMap::with_capacity(unique_captions.len());
        if is_sdxl {
            let clip2_cfg = sd_cfg
                .clip2
                .as_ref()
                .ok_or_else(|| "SDXL config missing clip2 specification".to_string())?;
            let mut clip2_map = HashMap::new();
            let mut text_proj: Option<Tensor> = None;
            for name in &all_names {
                if name == "conditioner.embedders.1.model.text_projection" {
                    let t = mmap
                        .load(name, &device)
                        .and_then(|t| t.to_dtype(DType::F32))
                        .map_err(|e| e.to_string())?
                        .detach();
                    text_proj = Some(t);
                } else if name.starts_with("conditioner.embedders.1.model.") {
                    let t = mmap
                        .load(name, &device)
                        .and_then(|t| t.to_dtype(DType::F32))
                        .map_err(|e| e.to_string())?;
                    insert_sdxl_clip2_tensor(&mut clip2_map, name, t)?;
                }
            }
            let clip2 = ClipTextTransformer::new(
                VarBuilder::from_tensors(clip2_map, DType::F32, &device),
                clip2_cfg,
            )
            .map_err(|e| format!("Failed to build SDXL OpenCLIP-G: {e}"))?;
            for caption in &unique_captions {
                if check_cancelled(&config.cancel_flag) {
                    return Err("Image LoRA training cancelled during SDXL CLIP-2 encoding".into());
                }
                let emb1 = clip1_cache
                    .get(caption)
                    .ok_or_else(|| format!("Missing cached CLIP-1 embedding for '{caption}'"))?;
                let (emb2, pooled) = encode_sdxl_clip2_penultimate_and_pooled(
                    &tokenizer,
                    &clip2,
                    text_proj.as_ref(),
                    caption,
                    &device,
                )?;
                let combined = Tensor::cat(&[emb1, &emb2], D::Minus1)
                    .and_then(|t| t.to_dtype(DType::F32))
                    .map_err(|e| e.to_string())?
                    .detach();
                let pooled = pooled
                    .to_dtype(DType::F32)
                    .map_err(|e| e.to_string())?
                    .detach();
                text_cache.insert(caption.clone(), (combined, Some(pooled)));
            }
            drop(clip2);
        } else {
            for (caption, emb) in clip1_cache {
                text_cache.insert(caption, (emb, None));
            }
        }

        let (uncond_text, uncond_pooled) = text_cache
            .get("")
            .cloned()
            .ok_or_else(|| "Missing pre-cached empty unconditional CLIP embedding".to_string())?;

        // 2. Pre-encode all training images with VAE strictly in DType::F32, then drop VAE.
        on_event(ImageLoraEvent::Stage {
            status: format!(
                "Encoding {} images into F32 VAE latents on {device_label} (aspect_bucketing={}, flip={})...",
                samples.len(),
                config.aspect_bucketing,
                config.random_flip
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
        let vae_scale = if is_sdxl {
            SDXL_VAE_SCALE
        } else {
            SD15_VAE_SCALE
        };

        let mut cached_samples = Vec::with_capacity(samples.len());
        for (sample_idx, sample) in samples.iter().enumerate() {
            if check_cancelled(&config.cancel_flag) {
                return Err("Image LoRA training cancelled during VAE encoding".into());
            }
            if sample_idx > 0 && (sample_idx + 1).is_multiple_of(16) {
                on_event(ImageLoraEvent::Stage {
                    status: format!(
                        "VAE encoding {}/{} images on {device_label}...",
                        sample_idx + 1,
                        samples.len()
                    ),
                });
            }
            let dims = image::image_dimensions(&sample.path).map_err(|e| {
                format!(
                    "Failed reading dimensions of {}: {e}",
                    sample.path.display()
                )
            })?;
            let (target_w, target_h, center_square) = if config.aspect_bucketing {
                let (bw, bh) = compute_aspect_bucket(dims.0, dims.1, resolution);
                (bw, bh, false)
            } else {
                (resolution, resolution, true)
            };
            let (cropped_img, time_ids_arr) =
                preprocess_image_with_bucket(&sample.path, target_w, target_h, center_square)?;
            let img_t = dyn_image_to_tensor(&cropped_img, &device)?;
            let dist = vae
                .encode(&img_t)
                .map_err(|e| format!("VAE encode failed for {}: {e}", sample.path.display()))?;
            let latent = (dist.sample().map_err(|e| e.to_string())? * vae_scale)
                .map_err(|e| e.to_string())?
                .to_dtype(DType::F32)
                .map_err(|e| e.to_string())?
                .detach();

            let flipped_latent = if config.random_flip {
                let fliph_img = cropped_img.fliph();
                let fliph_t = dyn_image_to_tensor(&fliph_img, &device)?;
                let f_dist = vae
                    .encode(&fliph_t)
                    .map_err(|e| format!("Flipped VAE encode failed: {e}"))?;
                Some(
                    (f_dist.sample().map_err(|e| e.to_string())? * vae_scale)
                        .map_err(|e| e.to_string())?
                        .to_dtype(DType::F32)
                        .map_err(|e| e.to_string())?
                        .detach(),
                )
            } else {
                None
            };

            let (text_emb, pooled_emb) = text_cache.get(&sample.caption).cloned().ok_or_else(|| {
                format!(
                    "Missing cached CLIP embedding for {}",
                    sample.path.display()
                )
            })?;
            let time_ids = if is_sdxl {
                Some(
                    Tensor::from_vec(time_ids_arr.to_vec(), (1, 6), &device)
                        .map_err(|e| e.to_string())?
                        .detach(),
                )
            } else {
                None
            };

            cached_samples.push(CachedSampleEntry {
                latent,
                flipped_latent,
                text_emb,
                pooled_emb,
                time_ids,
                bucket: (target_w, target_h),
            });
        }
        drop(vae);
        save_lora_prep_cache(
            &cache_meta_path,
            &cache_bin_path,
            is_sdxl,
            resolution,
            config.aspect_bucketing,
            config.random_flip,
            &uncond_text,
            uncond_pooled.as_ref(),
            &cached_samples,
        )?;
        (uncond_text, uncond_pooled, cached_samples)
    };

    // 3. Build persistent LoraUNet2DConditionModel ONCE before the training loop.
    let base_storage_dtype = if config.base_storage_f16 {
        DType::F16
    } else {
        DType::F32
    };
    let model_dtype = base_storage_dtype;
    on_event(ImageLoraEvent::Stage {
        status: format!(
            "Building persistent LoraUNet2DConditionModel ({:?}) on {device_label}...",
            base_storage_dtype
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
            let is_lora_bias = (mapped.contains(".attn1.") || mapped.contains(".attn2."))
                && (mapped.ends_with(".to_q.bias")
                    || mapped.ends_with(".to_k.bias")
                    || mapped.ends_with(".to_v.bias")
                    || mapped.ends_with(".to_out.0.bias"));
            let target_dtype = if is_lora_bias {
                DType::F32
            } else {
                base_storage_dtype
            };
            if t.dtype() != target_dtype {
                t = t.to_dtype(target_dtype).map_err(|e| e.to_string())?;
            }
            base_unet.insert(mapped, t.detach());
        }
    }

    // Pre-cast cached latents & text conditioning once to model_dtype to avoid per-step casts.
    let uncond_text = if uncond_text.dtype() == model_dtype {
        uncond_text
    } else {
        uncond_text
            .to_dtype(model_dtype)
            .map_err(|e| e.to_string())?
            .detach()
    };
    let uncond_pooled = uncond_pooled
        .map(|p| {
            if p.dtype() == model_dtype {
                Ok(p)
            } else {
                p.to_dtype(model_dtype)
                    .map(|t| t.detach())
                    .map_err(|e| e.to_string())
            }
        })
        .transpose()?;
    let mut cached_samples = cached_samples;
    if model_dtype != DType::F32 {
        for entry in &mut cached_samples {
            entry.latent = entry
                .latent
                .to_dtype(model_dtype)
                .map_err(|e| e.to_string())?
                .detach();
            if let Some(ref f) = entry.flipped_latent {
                entry.flipped_latent = Some(
                    f.to_dtype(model_dtype)
                        .map_err(|e| e.to_string())?
                        .detach(),
                );
            }
            entry.text_emb = entry
                .text_emb
                .to_dtype(model_dtype)
                .map_err(|e| e.to_string())?
                .detach();
            if let Some(ref p) = entry.pooled_emb {
                entry.pooled_emb = Some(
                    p.to_dtype(model_dtype)
                        .map_err(|e| e.to_string())?
                        .detach(),
                );
            }
            if let Some(ref t) = entry.time_ids {
                entry.time_ids = Some(
                    t.to_dtype(model_dtype)
                        .map_err(|e| e.to_string())?
                        .detach(),
                );
            }
        }
    }
    let unet_cfg = if is_sdxl {
        sdxl_unet_config(Some(1))
    } else {
        sd15_unet_config()
    };
    let varmap = VarMap::new();
    let unet = LoraUNet2DConditionModel::new(
        base_unet,
        unet_cfg,
        config.rank,
        config.alpha,
        base_storage_dtype,
        config.seed,
        &device,
        &varmap,
    )?;
    if unet.lora_layer_count() == 0 {
        return Err("No attention projection weights found in UNet for LoRA injection".to_string());
    }

    let mut optimizer = LoraAdamW::new(unet.lora_vars())?;
    let mut start_step = 0usize;
    let mut final_loss = 0.0f32;
    if let Some(ref resume_path) = config.resume_lora {
        let (loaded_step, loaded_loss) = load_lora_resume_state(
            resume_path,
            &mut optimizer,
            is_sdxl,
            config.rank,
            config.alpha,
            &dataset_sha256,
            &base_model_sha256,
            resolution,
            config.micro_batches,
        )?;
        start_step = loaded_step;
        final_loss = loaded_loss;
        on_event(ImageLoraEvent::Stage {
            status: format!(
                "Resumed LoRA training state from {} at step {start_step} (loss {loaded_loss:.4})",
                resume_path.display()
            ),
        });
    }
    if start_step >= config.steps {
        return Err(format!(
            "LoRA resume step ({start_step}) >= target steps ({}); pass a larger --steps",
            config.steps
        ));
    }

    let alphas_cumprod = build_sd_alpha_cumprod();
    let mut rng = StdRng::seed_from_u64(config.seed.wrapping_add(start_step as u64));

    // Group cached samples by aspect-ratio bucket for structured batching.
    let mut bucket_map: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (idx, sample) in cached_samples.iter().enumerate() {
        bucket_map.entry(sample.bucket).or_default().push(idx);
    }
    let bucket_keys: Vec<(usize, usize)> = bucket_map.keys().copied().collect();
    let mut loss_tracker = crate::training::trainer::LossTracker::new(20, 3.0);
    on_event(ImageLoraEvent::Stage {
        status: format!(
            "Training {} persistent LoRA layers (rank={}, alpha={}, lr={:.1e}, micro_batches={}) steps {}..={}...",
            unet.lora_layer_count(),
            config.rank,
            config.alpha,
            config.learning_rate,
            config.micro_batches,
            start_step + 1,
            config.steps
        ),
    });

    let mut steps_completed = start_step;
    let mut stopped_early = false;
    for step in (start_step + 1)..=config.steps {
        if check_cancelled(&config.cancel_flag) {
            stopped_early = true;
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
        let inv_micro = 1.0f64 / config.micro_batches as f64;

        on_event(ImageLoraEvent::Stage {
            status: format!(
                "Step {step}/{total}: preparing {} micro-batch(es)...",
                config.micro_batches,
                total = config.steps
            ),
        });

        for micro_batch in 0..config.micro_batches {
            on_event(ImageLoraEvent::Stage {
                status: format!(
                    "Step {step}: UNet forward {}/{}...",
                    micro_batch + 1,
                    config.micro_batches
                ),
            });
            // Sample from a specific aspect-ratio bucket to preserve uniform spatial resolution.
            let idx = if !bucket_keys.is_empty() {
                let bucket = bucket_keys[rng.random_range(0..bucket_keys.len())];
                let indices = &bucket_map[&bucket];
                indices[rng.random_range(0..indices.len())]
            } else {
                rng.random_range(0..cached_samples.len())
            };
            let timestep = rng.random_range(0..DDPM_TIMESTEPS);
            let entry = cached_samples
                .get(idx)
                .ok_or_else(|| format!("Sample index {idx} out of bounds"))?;
            let latent = match &entry.flipped_latent {
                Some(flipped) if rng.random_bool(0.5) => flipped,
                _ => &entry.latent,
            };
            let latent = if latent.dtype() == model_dtype {
                latent.clone()
            } else {
                latent
                    .to_dtype(model_dtype)
                    .map_err(|e| format!("Failed casting latent to {:?}: {e}", model_dtype))?
            };
            let drop_caption =
                config.caption_dropout > 0.0 && rng.random::<f64>() < config.caption_dropout;
            let (text_emb, pooled_opt) = if drop_caption {
                (&uncond_text, uncond_pooled.as_ref())
            } else {
                (&entry.text_emb, entry.pooled_emb.as_ref())
            };
            let text_emb = if text_emb.dtype() == model_dtype {
                text_emb.clone()
            } else {
                text_emb.to_dtype(model_dtype).map_err(|e| {
                    format!("Failed casting text conditioning to {:?}: {e}", model_dtype)
                })?
            };
            let pooled = pooled_opt
                .map(|p| {
                    if p.dtype() == model_dtype {
                        Ok(p.clone())
                    } else {
                        p.to_dtype(model_dtype).map_err(|e| {
                            format!(
                                "Failed casting pooled conditioning to {:?}: {e}",
                                model_dtype
                            )
                        })
                    }
                })
                .transpose()?;
            let sdxl_time_ids = entry
                .time_ids
                .as_ref()
                .map(|t| {
                    if t.dtype() == model_dtype {
                        Ok(t.clone())
                    } else {
                        t.to_dtype(model_dtype).map_err(|e| {
                            format!("Failed casting SDXL time IDs to {:?}: {e}", model_dtype)
                        })
                    }
                })
                .transpose()?;
            let sdxl_cond = match (pooled.as_ref(), sdxl_time_ids.as_ref()) {
                (Some(p), Some(t)) => Some((p, t)),
                _ => None,
            };

            let noise = Tensor::randn(0.0f32, 1.0f32, latent.shape(), &device)
                .map_err(|e| e.to_string())?;
            let noise = if model_dtype == DType::F32 {
                noise
            } else {
                noise
                    .to_dtype(model_dtype)
                    .map_err(|e| format!("Failed casting noise to {:?}: {e}", model_dtype))?
            };
            let alpha_t = *alphas_cumprod
                .get(timestep)
                .ok_or_else(|| format!("Timestep {timestep} out of range"))?;
            let sqrt_alpha = alpha_t.sqrt();
            let sqrt_one_minus = (1.0 - alpha_t).sqrt();
            let noisy_latent = ((latent * sqrt_alpha).map_err(|e| e.to_string())?
                + (&noise * sqrt_one_minus).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;

            let pred = unet
                .forward(&noisy_latent, timestep as f64, &text_emb, sdxl_cond)
                .map_err(|e| format!("Persistent LoRA UNet forward error: {e}"))?;
            let mse = (&pred - &noise)
                .map_err(|e| e.to_string())?
                .sqr()
                .map_err(|e| e.to_string())?
                .mean_all()
                .map_err(|e| e.to_string())?;
            let snr_w = match config.min_snr_gamma {
                Some(gamma) => min_snr_weight(alpha_t, gamma),
                None => 1.0,
            };
            let loss_scalar = (mse * (snr_w * inv_micro))
                .map_err(|e| e.to_string())?
                .to_dtype(DType::F32)
                .map_err(|e| e.to_string())?;
            if step == start_step + 1 {
                on_event(ImageLoraEvent::Stage {
                    status: format!(
                        "Step {step}: backward {}/{}...",
                        micro_batch + 1,
                        config.micro_batches
                    ),
                });
            }
            // Queue backward before syncing scalar loss back to CPU so forward+backward fuse on GPU.
            let grads = loss_scalar
                .backward()
                .map_err(|e| format!("LoRA UNet backward error: {e}"))?;
            let mb_loss = loss_scalar.to_scalar::<f32>().map_err(|e| e.to_string())?;
            if !mb_loss.is_finite() {
                return Err(format!(
                    "Non-finite diffusion LoRA loss at step {step}; step aborted without mutating weights"
                ));
            }
            step_loss_sum += f64::from(mb_loss);
            for (name, var) in unet.lora_vars() {
                if let Some(g) = grads.get(&var) {
                    let g_f32 = g.to_dtype(DType::F32).map_err(|e| e.to_string())?.detach();
                    match acc_grads.get_mut(&name) {
                        Some(existing) => {
                            *existing = (existing.clone() + g_f32)
                                .map_err(|e| e.to_string())?
                                .detach();
                        }
                        None => {
                            acc_grads.insert(name, g_f32);
                        }
                    }
                }
            }
        }

        on_event(ImageLoraEvent::Stage {
            status: format!("Step {step}: optimizer update..."),
        });
        optimizer.step_with_accumulated_grads(&acc_grads, step_lr, config.grad_clip_norm)?;
        final_loss = step_loss_sum as f32;
        if let Err(trip) = loss_tracker.check_and_update(final_loss) {
            let reason = match trip {
                crate::training::trainer::FailureKind::NonFiniteLoss => {
                    format!("Diffusion LoRA circuit breaker tripped at step {step}: non-finite loss ({final_loss})")
                }
                crate::training::trainer::FailureKind::LossSpike {
                    loss: l,
                    moving_avg: avg,
                    multiplier: m,
                } => {
                    format!("Diffusion LoRA circuit breaker tripped at step {step}: loss {l:.4} exceeded {m:.2}x moving avg ({avg:.4})")
                }
                crate::training::trainer::FailureKind::NonFiniteGradient => {
                    format!("Diffusion LoRA circuit breaker tripped at step {step}: non-finite gradient")
                }
            };
            return Err(reason);
        }
        steps_completed = step;

        let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
        on_event(ImageLoraEvent::Step {
            step,
            total_steps: config.steps,
            loss: final_loss,
            lr: step_lr,
            step_ms,
        });

        if config.preview_interval > 0 && step.is_multiple_of(config.preview_interval) {
            match write_preview_png(config, &unet, step, resolution, &config.default_caption) {
                Ok(png_path) => {
                    on_event(ImageLoraEvent::Stage {
                        status: format!("Saved preview PNG at step {step}: {}", png_path.display()),
                    });
                    if let Ok(png_bytes) = std::fs::read(&png_path) {
                        on_event(ImageLoraEvent::Preview {
                            step,
                            png_path,
                            png_bytes,
                        });
                    }
                }
                Err(err) => {
                    on_event(ImageLoraEvent::Stage {
                        status: format!("Preview PNG skipped at step {step}: {err}"),
                    });
                }
            }
        }
    }

    let export_map = unet.export_kohya_tensors(config.alpha)?;
    let tensor_count = export_map.len();
    save_safetensors_atomic(&export_map, &config.output_path)?;
    save_lora_resume_state(
        &config.output_path,
        &optimizer,
        final_loss,
        is_sdxl,
        config.rank,
        config.alpha,
        &dataset_sha256,
        &base_model_sha256,
        resolution,
        config.micro_batches,
    )?;

    if stopped_early {
        on_event(ImageLoraEvent::Stage {
            status: format!(
                "Paused cleanly at step {steps_completed}; saved Kohya LoRA + resume state."
            ),
        });
    }
    on_event(ImageLoraEvent::Saved {
        output_path: config.output_path.clone(),
        tensor_count,
    });

    Ok(ImageLoraSummary {
        output_path: config.output_path.clone(),
        image_count: samples.len(),
        steps_completed,
        final_loss,
        lora_layers: unet.lora_layer_count(),
        device_label: device_label.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kohya_key_roundtrip_matches_unet_target() {
        let key = "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0.weight";
        let kohya = unet_key_to_kohya_base(key);
        assert_eq!(
            kohya,
            "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn2_to_out_0"
        );
    }

    #[test]
    fn min_snr_weight_handles_t0_mid_end_and_degenerate_inputs() {
        let alphas = build_sd_alpha_cumprod();
        let gamma = 5.0;

        // t = 0: very high SNR -> weight much smaller than 1.0
        let w_t0 = min_snr_weight(alphas[0], gamma);
        assert!(w_t0.is_finite() && w_t0 > 0.0 && w_t0 < 0.05, "w_t0={w_t0}");

        // Mid t where SNR <= gamma -> weight == 1.0; or above gamma -> gamma / SNR
        let mid_idx = DDPM_TIMESTEPS / 2;
        let a_mid = alphas[mid_idx];
        let snr_mid = a_mid / (1.0 - a_mid);
        let w_mid = min_snr_weight(a_mid, gamma);
        assert!((w_mid - (snr_mid.min(gamma) / snr_mid)).abs() < 1e-12);

        // t = T - 1: low SNR (< gamma) -> weight == 1.0
        let w_end = min_snr_weight(alphas[DDPM_TIMESTEPS - 1], gamma);
        assert!((w_end - 1.0).abs() < 1e-12, "w_end={w_end}");

        // Edge / degenerate guards: alpha <= 0, alpha == 1.0, gamma <= 0, NaN
        assert_eq!(min_snr_weight(0.0, gamma), 1.0);
        assert_eq!(min_snr_weight(-0.1, gamma), 1.0);
        assert_eq!(min_snr_weight(alphas[0], 0.0), 1.0);
        assert_eq!(min_snr_weight(f64::NAN, gamma), 1.0);
        let w_one = min_snr_weight(1.0, gamma);
        assert!(w_one.is_finite() && w_one >= 0.0);
    }

    #[test]
    fn scheduled_lr_and_aspect_bucket_invariants_hold() {
        assert!((scheduled_lr(1e-4, 5, 100, 10) - 5e-5).abs() < 1e-12);
        assert!((scheduled_lr(1e-4, 10, 100, 10) - 1e-4).abs() < 1e-12);
        assert!((scheduled_lr(1e-4, 100, 100, 10) - 1e-5).abs() < 1e-12);

        let (bw, bh) = compute_aspect_bucket(1920, 1080, 1024);
        assert_eq!(bw % 64, 0);
        assert_eq!(bh % 64, 0);
        assert!(bw > bh);

        let (sq_w, sq_h) = compute_aspect_bucket(512, 512, 512);
        assert_eq!((sq_w, sq_h), (512, 512));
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
        std::fs::write(dir.join("a.png"), b"png").unwrap();
        std::fs::write(dir.join("a.txt"), "custom studio portrait\n").unwrap();
        std::fs::write(dir.join("b.jpg"), b"jpg").unwrap();

        let samples = collect_image_samples(&dir, "fallback tag").unwrap();
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].caption, "custom studio portrait");
        assert_eq!(samples[1].caption, "fallback tag");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
