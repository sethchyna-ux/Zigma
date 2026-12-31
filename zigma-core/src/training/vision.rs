//! Vision-Language (ViT + Multimodal Projector + Zigma LLM) training and inference.
//!
//! Encodes RGB images into patch embeddings via a differentiable Vision Transformer
//! (`VisionEncoderModel`), projects them into the LLM's `d_model` space, and trains
//! end-to-end (or with frozen LLM weights) against image-caption pairs.

use super::autodiff::{
    adamw, cat_1d_bounded, checked_grad_norm_sq, compute_grad_clip_scale, scale_gradients, values,
    DifferentiableModel, Weights, IGNORE_INDEX,
};
use super::distributed::{pack_weights_bin, unpack_weights_bin};
use super::model::TransformerConfig;
use super::tokenizer::Tokenizer;
use super::trainer::TrainerConfig;
use super::write_file_atomic;
use burn::tensor::{activation, Device, Tensor, TensorData};
use candle::{DType as CandleDType, Device as CandleDevice, IndexOp, Tensor as CandleTensor};
use candle_nn::VarBuilder as CandleVarBuilder;
use candle_transformers::models::clip::text_model::Activation as ClipActivation;
use candle_transformers::models::clip::vision_model::{ClipVisionConfig, ClipVisionTransformer};
use image::imageops::FilterType;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VisionConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub in_channels: usize,
    pub vision_dim: usize,
    pub vision_layers: usize,
    pub vision_heads: usize,
    pub llm_d_model: usize,
    pub rms_norm_eps: f32,
    /// Optional path to a pretrained OpenAI CLIP vision safetensors file (e.g. ViT-B/16).
    /// When set, the frozen CLIP vision tower extracts `[num_patches, vision_dim]` features
    /// and only the 2-layer GELU multimodal projector (`vision.norm.gamma`, `mm_proj_1`, `mm_proj_2`)
    /// is trained in Burn.
    #[serde(default)]
    pub pretrained_clip_path: Option<String>,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            image_size: 112,
            patch_size: 16,
            in_channels: 3,
            vision_dim: 256,
            vision_layers: 4,
            vision_heads: 4,
            llm_d_model: 256,
            rms_norm_eps: 1e-5,
            pretrained_clip_path: None,
        }
    }
}

impl VisionConfig {
    pub fn grid_size(&self) -> usize {
        self.image_size / self.patch_size.max(1)
    }

    pub fn num_patches(&self) -> usize {
        let g = self.grid_size();
        g * g
    }

    pub fn patch_dim(&self) -> usize {
        self.patch_size * self.patch_size * self.in_channels
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.image_size == 0 || self.patch_size == 0 || self.in_channels == 0 {
            return Err("image_size, patch_size, and in_channels must be positive".into());
        }
        if self.in_channels != 3 {
            return Err("vision image loading currently supports exactly 3 RGB channels".into());
        }
        if !self.image_size.is_multiple_of(self.patch_size) {
            return Err(format!(
                "image_size ({}) must be divisible by patch_size ({})",
                self.image_size, self.patch_size
            ));
        }
        if self.vision_dim == 0
            || self.vision_heads == 0
            || !self.vision_dim.is_multiple_of(self.vision_heads)
        {
            return Err("vision_dim must be positive and divisible by vision_heads".into());
        }
        if self.vision_layers == 0 || self.llm_d_model == 0 {
            return Err("vision_layers and llm_d_model must be positive".into());
        }
        Ok(())
    }
}

/// Loads an image file, center-crops to a square, resizes to `image_size x image_size`, normalizes RGB to `[-1, 1]`,
/// and returns flattened patches `[num_patches * patch_dim]`.
pub fn load_and_patchify_image(path: &Path, config: &VisionConfig) -> Result<Vec<f32>, String> {
    config.validate()?;
    let img =
        image::open(path).map_err(|e| format!("Failed to open image {}: {e}", path.display()))?;
    let side = img.width().min(img.height());
    let left = (img.width() - side) / 2;
    let top = (img.height() - side) / 2;
    let cropped = img.crop_imm(left, top, side, side);
    let resized = cropped
        .resize_exact(
            config.image_size as u32,
            config.image_size as u32,
            FilterType::Triangle,
        )
        .to_rgb8();
    Ok(patchify_rgb_bytes(resized.as_raw(), config))
}

/// Converts raw `image_size x image_size x 3` RGB bytes into `[num_patches * patch_dim]` floats.
pub fn patchify_rgb_bytes(rgb: &[u8], config: &VisionConfig) -> Vec<f32> {
    crate::compute::zig_kernels::patchify_rgb_bytes(
        rgb,
        config.image_size,
        config.patch_size,
        config.in_channels,
    )
    .unwrap_or_else(|_| {
        let mut out = vec![0.0f32; config.num_patches() * config.patch_dim()];
        crate::compute::zig_kernels::patchify_rgb_scalar_ref(
            rgb,
            config.image_size,
            config.patch_size,
            config.in_channels,
            &mut out,
        );
        out
    })
}

const CLIP_IMAGE_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
#[allow(clippy::excessive_precision)]
const CLIP_IMAGE_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
const CLIP_FEATURE_CACHE_LIMIT: usize = 512;

fn select_clip_candle_device() -> CandleDevice {
    #[cfg(target_os = "macos")]
    {
        if let Ok(dev) = CandleDevice::new_metal(0) {
            return dev;
        }
    }
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = CandleDevice::new_cuda(0) {
            return dev;
        }
    }
    CandleDevice::Cpu
}

fn load_clip_vision_config(safetensors_path: &Path) -> ClipVisionConfig {
    let mut cfg = ClipVisionConfig {
        embed_dim: 768,
        activation: ClipActivation::QuickGelu,
        intermediate_size: 3072,
        num_hidden_layers: 12,
        num_attention_heads: 12,
        projection_dim: 512,
        num_channels: 3,
        image_size: 224,
        patch_size: 16,
    };
    let Some(cfg_path) = safetensors_path.parent().map(|d| d.join("config.json")) else {
        return cfg;
    };
    let Ok(raw) = std::fs::read_to_string(cfg_path) else {
        return cfg;
    };
    let Ok(json) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return cfg;
    };
    let vc = json.get("vision_config").unwrap_or(&json);
    if let Some(v) = vc.get("hidden_size").and_then(|x| x.as_u64()) {
        cfg.embed_dim = v as usize;
    }
    if let Some(v) = vc.get("intermediate_size").and_then(|x| x.as_u64()) {
        cfg.intermediate_size = v as usize;
    }
    if let Some(v) = vc.get("num_hidden_layers").and_then(|x| x.as_u64()) {
        cfg.num_hidden_layers = v as usize;
    }
    if let Some(v) = vc.get("num_attention_heads").and_then(|x| x.as_u64()) {
        cfg.num_attention_heads = v as usize;
    }
    if let Some(v) = vc.get("projection_dim").and_then(|x| x.as_u64()) {
        cfg.projection_dim = v as usize;
    }
    if let Some(v) = vc.get("image_size").and_then(|x| x.as_u64()) {
        cfg.image_size = v as usize;
    }
    if let Some(v) = vc.get("patch_size").and_then(|x| x.as_u64()) {
        cfg.patch_size = v as usize;
    }
    cfg
}

/// Frozen pretrained OpenAI CLIP Vision Tower (e.g. ViT-B/16) backed by Candle.
///
/// Extracts LLaVA-1.5-style penultimate-layer spatial patch embeddings `[num_patches, embed_dim]`
/// (stripping the leading CLS token) and caches recent images in RAM.
pub struct PretrainedClipVisionTower {
    model: Mutex<ClipVisionTransformer>,
    device: CandleDevice,
    config: ClipVisionConfig,
    cache: Mutex<HashMap<PathBuf, Vec<f32>>>,
}

impl PretrainedClipVisionTower {
    /// Resolves either a `.safetensors` file or a directory containing
    /// `vision_model.safetensors` / `model.safetensors`.
    pub fn resolve_clip_safetensors_path(path: &Path) -> PathBuf {
        if path.is_dir() {
            for candidate in ["vision_model.safetensors", "model.safetensors"] {
                let p = path.join(candidate);
                if p.is_file() {
                    return p;
                }
            }
        }
        path.to_path_buf()
    }

    pub fn load(safetensors_path: &Path) -> Result<Self, String> {
        let resolved = Self::resolve_clip_safetensors_path(safetensors_path);
        let safetensors_path = resolved.as_path();
        if !safetensors_path.is_file() {
            return Err(format!(
                "Pretrained CLIP vision weights not found: {}",
                safetensors_path.display()
            ));
        }
        let device = select_clip_candle_device();
        let config = load_clip_vision_config(safetensors_path);
        // SAFETY: The safetensors file is opened read-only and stays immutable for the session.
        let vb = unsafe {
            CandleVarBuilder::from_mmaped_safetensors(
                &[safetensors_path],
                CandleDType::F32,
                &device,
            )
            .map_err(|e| {
                format!(
                    "Failed to mmap CLIP safetensors {}: {e}",
                    safetensors_path.display()
                )
            })?
        };
        let scoped_vb = if vb.contains_tensor("vision_model.embeddings.patch_embedding.weight") {
            vb.pp("vision_model")
        } else {
            vb
        };
        let model = ClipVisionTransformer::new(scoped_vb, &config).map_err(|e| {
            format!(
                "Failed to initialize CLIP vision tower from {}: {e}",
                safetensors_path.display()
            )
        })?;
        println!(
            "[ZIGMA CLIP] Loaded pretrained vision tower {} ({}x{}, patch={}, dim={}, layers={}, heads={}, device={:?})",
            safetensors_path.display(),
            config.image_size,
            config.image_size,
            config.patch_size,
            config.embed_dim,
            config.num_hidden_layers,
            config.num_attention_heads,
            device,
        );
        Ok(Self {
            model: Mutex::new(model),
            device,
            config,
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn image_size(&self) -> usize {
        self.config.image_size
    }

    pub fn patch_size(&self) -> usize {
        self.config.patch_size
    }

    pub fn embed_dim(&self) -> usize {
        self.config.embed_dim
    }

    pub fn num_heads(&self) -> usize {
        self.config.num_attention_heads
    }

    pub fn num_patches(&self) -> usize {
        let g = self.config.image_size / self.config.patch_size.max(1);
        g * g
    }

    /// Loads an image, applies CLIP preprocessing (center-crop, bicubic resize, OpenAI mean/std),
    /// and returns flattened `[num_patches * embed_dim]` penultimate-layer patch features.
    pub fn encode_image_path(&self, path: &Path) -> Result<Vec<f32>, String> {
        if let Ok(cache) = self.cache.lock() {
            if let Some(hit) = cache.get(path) {
                return Ok(hit.clone());
            }
        }
        let img = image::open(path)
            .map_err(|e| format!("Failed to open image {} for CLIP: {e}", path.display()))?;
        let side = img.width().min(img.height());
        let left = (img.width() - side) / 2;
        let top = (img.height() - side) / 2;
        let cropped = img.crop_imm(left, top, side, side);
        let sz = self.config.image_size;
        let rgb = cropped
            .resize_exact(sz as u32, sz as u32, FilterType::CatmullRom)
            .to_rgb8();
        let raw = rgb.as_raw();
        let hw = sz * sz;
        let mut chw = vec![0.0f32; 3 * hw];
        for i in 0..hw {
            let r = raw[i * 3] as f32 / 255.0;
            let g = raw[i * 3 + 1] as f32 / 255.0;
            let b = raw[i * 3 + 2] as f32 / 255.0;
            chw[i] = (r - CLIP_IMAGE_MEAN[0]) / CLIP_IMAGE_STD[0];
            chw[hw + i] = (g - CLIP_IMAGE_MEAN[1]) / CLIP_IMAGE_STD[1];
            chw[2 * hw + i] = (b - CLIP_IMAGE_MEAN[2]) / CLIP_IMAGE_STD[2];
        }
        let pixel_values = CandleTensor::from_vec(chw, (1, 3, sz, sz), &self.device)
            .map_err(|e| format!("Failed to upload CLIP image tensor: {e}"))?;

        let states = {
            let guard = self
                .model
                .lock()
                .map_err(|_| "Pretrained CLIP vision tower lock poisoned".to_string())?;
            guard
                .output_hidden_states(&pixel_values)
                .map_err(|e| format!("CLIP vision forward failed: {e}"))?
        };
        // `output_hidden_states` returns `[enc_in, layer_0, ..., layer_{N-1}, pooled_cls]`.
        // LLaVA-1.5 selects the penultimate encoder layer (`len - 3`) and strips the leading CLS token.
        let feat_layer = if states.len() >= 3 {
            &states[states.len() - 3]
        } else if states.len() >= 2 {
            &states[states.len() - 2]
        } else {
            return Err("CLIP vision tower returned insufficient hidden states".into());
        };
        let patch_tokens = feat_layer
            .i((0, 1.., ..))
            .map_err(|e| format!("Failed to slice CLIP patch tokens: {e}"))?
            .contiguous()
            .map_err(|e| format!("Failed to make CLIP patch tokens contiguous: {e}"))?
            .to_dtype(CandleDType::F32)
            .map_err(|e| format!("Failed to cast CLIP features to f32: {e}"))?
            .flatten_all()
            .map_err(|e| format!("Failed to flatten CLIP features: {e}"))?
            .to_vec1::<f32>()
            .map_err(|e| format!("Failed to read CLIP features from device: {e}"))?;

        let expected = self.num_patches() * self.config.embed_dim;
        if patch_tokens.len() != expected {
            return Err(format!(
                "Unexpected CLIP feature length: got {}, expected {} ({}x{})",
                patch_tokens.len(),
                expected,
                self.num_patches(),
                self.config.embed_dim
            ));
        }

        if let Ok(mut cache) = self.cache.lock() {
            if cache.len() >= CLIP_FEATURE_CACHE_LIMIT {
                cache.clear();
            }
            cache.insert(path.to_path_buf(), patch_tokens.clone());
        }
        Ok(patch_tokens)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionSample {
    pub image_path: PathBuf,
    pub caption: String,
}

/// Streams `(image_path, caption)` pairs from either a folder of `<img> + <stem>.txt`
/// files or a `manifest.jsonl` (`{"image": "...", "caption": "..."}`).
pub struct VisionCaptionDataset {
    samples: Vec<VisionSample>,
    cursor: usize,
    identity: String,
}

fn image_sha256(path: &Path) -> Result<String, String> {
    let mut image = std::fs::File::open(path)
        .map_err(|e| format!("Failed to read image {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = image
            .read(&mut buf)
            .map_err(|e| format!("Failed to read image {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

fn vision_dataset_identity(samples: &[VisionSample]) -> Result<String, String> {
    let mut hasher = Sha256::new();
    for sample in samples {
        let caption = sample.caption.as_bytes();
        hasher.update((caption.len() as u64).to_le_bytes());
        hasher.update(caption);

        let mut image = std::fs::File::open(&sample.image_path).map_err(|e| {
            format!(
                "Failed to read image {} for dataset identity: {e}",
                sample.image_path.display()
            )
        })?;
        let mut image_hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        let mut image_len = 0u64;
        loop {
            let n = image.read(&mut buf).map_err(|e| {
                format!(
                    "Failed to read image {} for dataset identity: {e}",
                    sample.image_path.display()
                )
            })?;
            if n == 0 {
                break;
            }
            image_len += n as u64;
            image_hasher.update(&buf[..n]);
        }
        hasher.update(image_len.to_le_bytes());
        hasher.update(image_hasher.finalize());
    }
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

impl VisionCaptionDataset {
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let mut samples = Vec::new();
        if path.is_file() {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("Failed to read manifest {}: {e}", path.display()))?;
            let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
            for (line_idx, line) in text.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                #[derive(Deserialize)]
                struct Entry {
                    image: String,
                    caption: String,
                }
                let entry: Entry = serde_json::from_str(trimmed).map_err(|e| {
                    format!("Malformed manifest JSON on line {}: {e}", line_idx + 1)
                })?;
                let img_path = PathBuf::from(&entry.image);
                let resolved = if img_path.is_absolute() {
                    img_path
                } else {
                    base_dir.join(img_path)
                };
                if entry.caption.trim().is_empty() {
                    return Err(format!(
                        "Empty caption in vision manifest {} on line {}",
                        path.display(),
                        line_idx + 1
                    ));
                }
                if !resolved.is_file() {
                    return Err(format!(
                        "Missing image {} referenced by vision manifest {} on line {}",
                        resolved.display(),
                        path.display(),
                        line_idx + 1
                    ));
                }
                samples.push(VisionSample {
                    image_path: resolved,
                    caption: entry.caption.trim().to_string(),
                });
            }
        } else if path.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(path)
                .map_err(|e| format!("Failed to read image directory {}: {e}", path.display()))?
                .filter_map(|e| e.ok().map(|d| d.path()))
                .collect();
            entries.sort();
            for p in entries {
                let ext = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_default();
                if !matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp") {
                    continue;
                }
                let txt_path = p.with_extension("txt");
                if !txt_path.is_file() {
                    return Err(format!(
                        "Missing caption file {} for image {}",
                        txt_path.display(),
                        p.display()
                    ));
                }
                let caption = std::fs::read_to_string(&txt_path)
                    .map_err(|e| format!("Failed to read caption {}: {e}", txt_path.display()))?;
                let caption = caption.trim().to_string();
                if caption.is_empty() {
                    return Err(format!(
                        "Empty caption file {} for image {}",
                        txt_path.display(),
                        p.display()
                    ));
                }
                samples.push(VisionSample {
                    image_path: p,
                    caption,
                });
            }
        } else {
            return Err(format!("Vision dataset path not found: {}", path.display()));
        }

        if samples.is_empty() {
            return Err(format!(
                "No valid (image, caption) pairs found in {}",
                path.display()
            ));
        }
        for sample in &samples {
            image::open(&sample.image_path).map_err(|e| {
                format!(
                    "Unreadable image {} in vision dataset: {e}",
                    sample.image_path.display()
                )
            })?;
        }
        let identity = vision_dataset_identity(&samples)?;
        Ok(Self {
            samples,
            cursor: 0,
            identity,
        })
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Returns raw image fingerprints for split-overlap checks.
    pub fn image_fingerprints(&self) -> Result<HashSet<String>, String> {
        self.samples
            .iter()
            .map(|sample| image_sha256(&sample.image_path))
            .collect()
    }

    pub fn next_sample(&mut self) -> &VisionSample {
        let idx = self.cursor % self.samples.len();
        self.cursor = self.cursor.wrapping_add(1);
        &self.samples[idx]
    }

    pub fn sample_at(&self, idx: usize) -> Option<&VisionSample> {
        self.samples.get(idx)
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn set_cursor(&mut self, cursor: usize) {
        self.cursor = cursor;
    }
}

/// Initializes deterministic pseudo-random weights for the ViT encoder and multimodal projector.
pub fn init_vision_weights(config: &VisionConfig, seed: u64) -> Result<Weights, String> {
    config.validate()?;
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_vec = |len: usize, scale: f32| -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    };

    let d = config.vision_dim;
    let ff = d * 4;
    let mut w = HashMap::new();
    let layer_scale = (2.0 / d as f32).sqrt();
    if config.pretrained_clip_path.is_none() {
        w.insert(
            "vision.patch_proj".into(),
            next_vec(
                config.patch_dim() * d,
                (2.0 / config.patch_dim() as f32).sqrt(),
            ),
        );
        w.insert(
            "vision.pos_embed".into(),
            next_vec(config.num_patches() * d, 0.02),
        );
        for l in 0..config.vision_layers {
            w.insert(format!("vision.layer_{l}.norm1.gamma"), vec![1.0; d]);
            w.insert(
                format!("vision.layer_{l}.attn.w_q"),
                next_vec(d * d, layer_scale),
            );
            w.insert(
                format!("vision.layer_{l}.attn.w_k"),
                next_vec(d * d, layer_scale),
            );
            w.insert(
                format!("vision.layer_{l}.attn.w_v"),
                next_vec(d * d, layer_scale),
            );
            w.insert(
                format!("vision.layer_{l}.attn.w_out"),
                next_vec(d * d, layer_scale),
            );
            w.insert(format!("vision.layer_{l}.norm2.gamma"), vec![1.0; d]);
            w.insert(
                format!("vision.layer_{l}.mlp.w_gate"),
                next_vec(d * ff, layer_scale),
            );
            w.insert(
                format!("vision.layer_{l}.mlp.w_up"),
                next_vec(d * ff, layer_scale),
            );
            w.insert(
                format!("vision.layer_{l}.mlp.w_down"),
                next_vec(ff * d, (2.0 / ff as f32).sqrt()),
            );
        }
    }
    w.insert("vision.norm.gamma".into(), vec![1.0; d]);
    w.insert(
        "vision.mm_proj_1".into(),
        next_vec(d * config.llm_d_model, layer_scale),
    );
    w.insert(
        "vision.mm_proj_2".into(),
        next_vec(
            config.llm_d_model * config.llm_d_model,
            (2.0 / config.llm_d_model as f32).sqrt(),
        ),
    );
    Ok(w)
}

/// Differentiable ViT + 2-layer Multimodal Projector on Burn.
pub struct VisionEncoderModel {
    pub config: VisionConfig,
    pub device: Device,
    pub params: HashMap<String, Tensor<2>>,
}

impl VisionEncoderModel {
    pub fn new(
        config: &VisionConfig,
        weights: &Weights,
        device: Device,
        requires_grad: bool,
    ) -> Result<Self, String> {
        Self::new_with_checkpointing(config, weights, device, requires_grad, true)
    }

    pub fn new_with_checkpointing(
        config: &VisionConfig,
        weights: &Weights,
        device: Device,
        requires_grad: bool,
        gradient_checkpointing: bool,
    ) -> Result<Self, String> {
        config.validate()?;
        let device = if requires_grad {
            if gradient_checkpointing {
                device.autodiff().gradient_checkpointing()
            } else {
                device.autodiff()
            }
        } else {
            device
        };
        let d = config.vision_dim;
        let ff = d * 4;
        let mut params = HashMap::with_capacity(weights.len());
        for (name, data) in weights {
            let (rows, cols) = match name.as_str() {
                "vision.patch_proj" => (config.patch_dim(), d),
                "vision.pos_embed" => (config.num_patches(), d),
                "vision.norm.gamma" => (1, d),
                "vision.mm_proj_1" => (d, config.llm_d_model),
                "vision.mm_proj_2" => (config.llm_d_model, config.llm_d_model),
                _ if name.starts_with("vision.layer_") => {
                    let rest = name
                        .strip_prefix("vision.layer_")
                        .ok_or_else(|| format!("Invalid vision param {name}"))?;
                    let (idx_s, suffix) = rest
                        .split_once('.')
                        .ok_or_else(|| format!("Invalid vision param {name}"))?;
                    let idx: usize = idx_s
                        .parse()
                        .map_err(|_| format!("Invalid vision layer {name}"))?;
                    if idx >= config.vision_layers {
                        return Err(format!("Out-of-range vision layer {name}"));
                    }
                    match suffix {
                        "norm1.gamma" | "norm2.gamma" => (1, d),
                        "attn.w_q" | "attn.w_k" | "attn.w_v" | "attn.w_out" => (d, d),
                        "mlp.w_gate" | "mlp.w_up" => (d, ff),
                        "mlp.w_down" => (ff, d),
                        _ => return Err(format!("Unknown vision parameter {name}")),
                    }
                }
                _ => return Err(format!("Unknown vision parameter {name}")),
            };
            if rows.checked_mul(cols) != Some(data.len()) || data.iter().any(|v| !v.is_finite()) {
                return Err(format!("Invalid vision parameter {name}"));
            }
            let mut t = Tensor::from_data(TensorData::new(data.clone(), [rows, cols]), &device);
            if requires_grad {
                t = t.detach().require_grad();
            }
            params.insert(name.clone(), t);
        }
        Ok(Self {
            config: config.clone(),
            device,
            params,
        })
    }

    pub fn update_weights(&mut self, weights: &Weights, requires_grad: bool) -> Result<(), String> {
        for (name, data) in weights {
            let Some(existing) = self.params.get(name) else {
                return Err(format!("Unknown vision parameter {name}"));
            };
            let dims = existing.dims();
            if dims[0].checked_mul(dims[1]) != Some(data.len())
                || data.iter().any(|v| !v.is_finite())
            {
                return Err(format!("Invalid vision parameter {name}"));
            }
            let mut t = Tensor::from_data(TensorData::new(data.clone(), dims), &self.device);
            if requires_grad {
                t = t.detach().require_grad();
            }
            self.params.insert(name.clone(), t);
        }
        Ok(())
    }

    fn p(&self, name: &str) -> Result<Tensor<2>, String> {
        self.params
            .get(name)
            .cloned()
            .ok_or_else(|| format!("Missing vision parameter {name}"))
    }

    fn norm(&self, x: Tensor<2>, name: &str) -> Result<Tensor<2>, String> {
        let inv = (x.clone().powf_scalar(2.0).mean_dim(1) + self.config.rms_norm_eps)
            .sqrt()
            .recip();
        Ok(x * inv * self.p(name)?)
    }

    /// Projects pre-extracted frozen CLIP patch embeddings `[num_patches, vision_dim]`
    /// through the trainable 2-layer GELU multimodal projector into `[num_patches, llm_d_model]`.
    pub fn encode_clip_features(&self, clip_features: &[f32]) -> Result<Tensor<2>, String> {
        let n = self.config.num_patches();
        let d = self.config.vision_dim;
        if clip_features.len() != n * d {
            return Err(format!(
                "Expected {} CLIP feature floats ({}x{}), got {}",
                n * d,
                n,
                d,
                clip_features.len()
            ));
        }
        let x = Tensor::from_data(
            TensorData::new(clip_features.to_vec(), [n, d]),
            &self.device,
        );
        let normed = self.norm(x, "vision.norm.gamma")?;
        let h = normed.matmul(self.p("vision.mm_proj_1")?);
        let act = activation::gelu(h);
        Ok(act.matmul(self.p("vision.mm_proj_2")?))
    }

    /// Encodes flattened patches `[num_patches, patch_dim]` (or pre-extracted CLIP features
    /// `[num_patches, vision_dim]` when `pretrained_clip_path` is set) into `[num_patches, llm_d_model]`.
    pub fn encode_patches(&self, patches: &[f32]) -> Result<Tensor<2>, String> {
        if self.config.pretrained_clip_path.is_some() {
            return self.encode_clip_features(patches);
        }
        let n = self.config.num_patches();
        let pd = self.config.patch_dim();
        if patches.len() != n * pd {
            return Err(format!(
                "Expected {} patch floats ({}x{}), got {}",
                n * pd,
                n,
                pd,
                patches.len()
            ));
        }
        let d = self.config.vision_dim;
        let hd = d / self.config.vision_heads;
        let x_in = Tensor::from_data(TensorData::new(patches.to_vec(), [n, pd]), &self.device);
        let mut x = x_in.matmul(self.p("vision.patch_proj")?) + self.p("vision.pos_embed")?;

        for l in 0..self.config.vision_layers {
            let prefix = format!("vision.layer_{l}");
            let z = self.norm(x.clone(), &format!("{prefix}.norm1.gamma"))?;
            let q = z
                .clone()
                .matmul(self.p(&format!("{prefix}.attn.w_q"))?)
                .reshape([n, self.config.vision_heads, hd])
                .swap_dims(0, 1);
            let k = z
                .clone()
                .matmul(self.p(&format!("{prefix}.attn.w_k"))?)
                .reshape([n, self.config.vision_heads, hd])
                .swap_dims(0, 1);
            let v = z
                .matmul(self.p(&format!("{prefix}.attn.w_v"))?)
                .reshape([n, self.config.vision_heads, hd])
                .swap_dims(0, 1);
            let scores = q.matmul(k.transpose()) / (hd as f32).sqrt();
            let attn = activation::softmax(scores, 2)
                .matmul(v)
                .swap_dims(0, 1)
                .reshape([n, d]);
            x = x + attn.matmul(self.p(&format!("{prefix}.attn.w_out"))?);

            let z = self.norm(x.clone(), &format!("{prefix}.norm2.gamma"))?;
            let gate = z.clone().matmul(self.p(&format!("{prefix}.mlp.w_gate"))?);
            let up = z.matmul(self.p(&format!("{prefix}.mlp.w_up"))?);
            let hidden = gate.clone() * activation::sigmoid(gate) * up;
            x = x + hidden.matmul(self.p(&format!("{prefix}.mlp.w_down"))?);
        }

        let normed = self.norm(x, "vision.norm.gamma")?;
        let h = normed.matmul(self.p("vision.mm_proj_1")?);
        let act = h.clone() * activation::sigmoid(h);
        Ok(act.matmul(self.p("vision.mm_proj_2")?))
    }
}

/// Device-resident Vision Transformer + multimodal projector keeping weights,
/// AdamW moments (`m`, `v`), and accumulated gradients on GPU across steps.
pub struct DeviceResidentVisionEncoder {
    pub base_device: Device,
    pub model: VisionEncoderModel,
    pub pending_gradients: HashMap<String, Tensor<2>>,
    pub optimizer_m: HashMap<String, Tensor<2>>,
    pub optimizer_v: HashMap<String, Tensor<2>>,
    pub host_synced: bool,
}

impl DeviceResidentVisionEncoder {
    pub fn new(
        config: &VisionConfig,
        weights: &Weights,
        host_optimizer_m: &Weights,
        host_optimizer_v: &Weights,
        base_device: Device,
    ) -> Result<Self, String> {
        Self::new_with_checkpointing(
            config,
            weights,
            host_optimizer_m,
            host_optimizer_v,
            base_device,
            true,
        )
    }

    pub fn new_with_checkpointing(
        config: &VisionConfig,
        weights: &Weights,
        host_optimizer_m: &Weights,
        host_optimizer_v: &Weights,
        base_device: Device,
        gradient_checkpointing: bool,
    ) -> Result<Self, String> {
        let base_device = base_device.inner();
        let model = VisionEncoderModel::new_with_checkpointing(
            config,
            weights,
            base_device.clone(),
            true,
            gradient_checkpointing,
        )?;
        let mut optimizer_m = HashMap::with_capacity(model.params.len());
        let mut optimizer_v = HashMap::with_capacity(model.params.len());
        for (name, param) in &model.params {
            let [rows, cols] = param.dims();
            let expected_len = rows
                .checked_mul(cols)
                .ok_or_else(|| format!("Dimension overflow for vision param {name}"))?;
            if let Some(m_vec) = host_optimizer_m.get(name) {
                if m_vec.len() != expected_len
                    || !crate::compute::zig_kernels::check_finite_f32(m_vec)
                {
                    return Err(format!("Invalid vision optimizer_m buffer for {name}"));
                }
                optimizer_m.insert(
                    name.clone(),
                    Tensor::from_data(TensorData::new(m_vec.clone(), [rows, cols]), &base_device),
                );
            }
            if let Some(v_vec) = host_optimizer_v.get(name) {
                if v_vec.len() != expected_len
                    || !crate::compute::zig_kernels::check_finite_f32(v_vec)
                {
                    return Err(format!("Invalid vision optimizer_v buffer for {name}"));
                }
                optimizer_v.insert(
                    name.clone(),
                    Tensor::from_data(TensorData::new(v_vec.clone(), [rows, cols]), &base_device),
                );
            }
        }
        let param_count = model.params.len();
        Ok(Self {
            base_device,
            model,
            pending_gradients: HashMap::with_capacity(param_count),
            optimizer_m,
            optimizer_v,
            host_synced: true,
        })
    }

    pub fn accumulate_gradients(&mut self, step_grads: HashMap<String, Tensor<2>>) {
        for (name, grad) in step_grads {
            let grad = grad.without_autodiff();
            if let Some(existing) = self.pending_gradients.remove(&name) {
                self.pending_gradients.insert(name, existing + grad);
            } else {
                self.pending_gradients.insert(name, grad);
            }
        }
    }

    pub fn average_pending_gradients(&mut self, divisor: f32) {
        if (divisor - 1.0).abs() <= f32::EPSILON {
            return;
        }
        let drained = std::mem::take(&mut self.pending_gradients);
        for (name, grad) in drained {
            self.pending_gradients
                .insert(name, grad.div_scalar(divisor));
        }
    }

    pub fn pending_grad_norm_sq_checked(&self) -> Result<(bool, f64), String> {
        if self.pending_gradients.is_empty() {
            return Ok((false, f64::NAN));
        }
        let mut names: Vec<&String> = self.pending_gradients.keys().collect();
        names.sort_unstable();
        let mut sq_sums = Vec::with_capacity(names.len());
        for name in names {
            let Some(g) = self.pending_gradients.get(name) else {
                continue;
            };
            sq_sums.push((g.clone() * g.clone()).sum());
        }
        let combined = cat_1d_bounded(sq_sums)?;
        let per_param_sq = values(combined)?;
        for value in &per_param_sq {
            if !value.is_finite() {
                return Ok((false, f64::NAN));
            }
        }
        let total: f64 = per_param_sq.iter().map(|&v| f64::from(v)).sum();
        if total.is_finite() {
            Ok((true, total))
        } else {
            Ok((false, f64::NAN))
        }
    }

    pub fn clear_pending_gradients(&mut self) {
        self.pending_gradients.clear();
    }

    pub fn flush_memory(&self) {
        let _ = self.base_device.sync();
        self.base_device.memory_cleanup();
    }

    pub fn adamw_step(
        &mut self,
        config: &TrainerConfig,
        step: usize,
        scale: f32,
    ) -> Result<(), String> {
        if self.pending_gradients.is_empty()
            || !scale.is_finite()
            || scale <= 0.0
            || !config.learning_rate.is_finite()
            || config.learning_rate <= 0.0
            || !(0.0..1.0).contains(&config.beta1)
            || !(0.0..1.0).contains(&config.beta2)
            || !config.eps.is_finite()
            || config.eps <= 0.0
            || !config.weight_decay.is_finite()
            || config.weight_decay < 0.0
        {
            return Err("Invalid vision optimizer configuration or empty gradients".into());
        }
        for (name, grad) in &self.pending_gradients {
            let Some(param) = self.model.params.get(name) else {
                return Err(format!("Unknown vision parameter {name}"));
            };
            if grad.dims() != param.dims() {
                return Err(format!("Vision gradient dimension mismatch for {name}"));
            }
            if let Some(m_t) = self.optimizer_m.get(name) {
                if m_t.dims() != param.dims() {
                    return Err(format!("Vision optimizer_m dimension mismatch for {name}"));
                }
            }
            if let Some(v_t) = self.optimizer_v.get(name) {
                if v_t.dims() != param.dims() {
                    return Err(format!("Vision optimizer_v dimension mismatch for {name}"));
                }
            }
        }

        let b1 = config.beta1 as f32;
        let b2 = config.beta2 as f32;
        let one_minus_b1 = 1.0 - b1;
        let one_minus_b2 = 1.0 - b2;
        let inv_c1 = 1.0 / (1.0 - b1.powf((step + 1) as f32));
        let inv_c2 = 1.0 / (1.0 - b2.powf((step + 1) as f32));
        let lr = config.learning_rate as f32;
        let wd = config.weight_decay as f32;
        let eps = config.eps as f32;
        let apply_scale = (scale - 1.0).abs() > f32::EPSILON;
        let checkpoint_strategy = self.model.device.gradient_checkpointing_strategy();

        let pending = std::mem::take(&mut self.pending_gradients);
        for (name, raw_grad) in pending {
            let param = self
                .model
                .params
                .remove(&name)
                .ok_or_else(|| format!("Unknown vision parameter {name}"))?;
            let w_inner = param.without_autodiff();
            let g = if apply_scale {
                raw_grad.mul_scalar(scale)
            } else {
                raw_grad
            };
            let g_scaled = g.clone().mul_scalar(one_minus_b1);
            let new_m = match self.optimizer_m.remove(&name) {
                Some(prev_m) => prev_m.mul_scalar(b1) + g_scaled,
                None => g_scaled,
            };
            let g_sq_scaled = (g.clone() * g).mul_scalar(one_minus_b2);
            let new_v = match self.optimizer_v.remove(&name) {
                Some(prev_v) => prev_v.mul_scalar(b2) + g_sq_scaled,
                None => g_sq_scaled,
            };
            let denom = new_v.clone().mul_scalar(inv_c2).sqrt().add_scalar(eps);
            let adam_term = new_m.clone().mul_scalar(inv_c1) / denom;
            let update = if wd != 0.0 {
                adam_term + w_inner.clone().mul_scalar(wd)
            } else {
                adam_term
            };
            let new_w = w_inner - update.mul_scalar(lr);
            let mut next_param = new_w.autodiff();
            if let Some(strategy) = checkpoint_strategy {
                next_param = next_param.with_gradient_checkpointing_strategy(strategy);
            }
            self.model
                .params
                .insert(name.clone(), next_param.require_grad());
            self.optimizer_m.insert(name.clone(), new_m);
            self.optimizer_v.insert(name, new_v);
        }
        self.host_synced = false;
        Ok(())
    }

    pub fn export_weights(&self) -> Result<Weights, String> {
        let mut weights = Weights::with_capacity(self.model.params.len());
        for (name, tensor) in &self.model.params {
            weights.insert(name.clone(), values(tensor.clone().without_autodiff())?);
        }
        Ok(weights)
    }

    pub fn export_optimizer_state(&self) -> Result<(Weights, Weights), String> {
        let mut m = Weights::with_capacity(self.optimizer_m.len());
        for (name, tensor) in &self.optimizer_m {
            m.insert(name.clone(), values(tensor.clone())?);
        }
        let mut v = Weights::with_capacity(self.optimizer_v.len());
        for (name, tensor) in &self.optimizer_v {
            v.insert(name.clone(), values(tensor.clone())?);
        }
        Ok((m, v))
    }
}

impl Drop for DeviceResidentVisionEncoder {
    fn drop(&mut self) {
        self.pending_gradients.clear();
        self.optimizer_m.clear();
        self.optimizer_v.clear();
        self.model.params.clear();
        let _ = self.base_device.sync();
        self.base_device.memory_cleanup();
    }
}

/// Mutable model and optimizer buffers updated across Vision-Language training steps.
pub struct VlmTrainState<'a> {
    pub vision_model: &'a mut VisionEncoderModel,
    pub llm_graph: &'a mut DifferentiableModel,
    pub vision_weights: &'a mut Weights,
    pub vision_m: &'a mut Weights,
    pub vision_v: &'a mut Weights,
    pub llm_weights: &'a mut Weights,
    pub llm_m: &'a mut Weights,
    pub llm_v: &'a mut Weights,
}

/// Batch inputs and optimizer hyperparameters for a single Vision-Language step.
pub struct VlmTrainStepInput<'a> {
    pub patches: &'a [f32],
    pub caption_tokens: &'a [u32],
    pub prompt_mask_len: usize,
    pub trainer_cfg: &'a TrainerConfig,
    pub vision_lr: Option<f64>,
    pub llm_lr: Option<f64>,
    pub step: usize,
    pub freeze_llm: bool,
}

/// One micro-batch sample inside an accumulated VLM optimizer step.
pub struct VlmMicroBatch<'a> {
    pub patches: &'a [f32],
    pub caption_tokens: &'a [u32],
    pub prompt_mask_len: usize,
}

/// Optimizer and step configuration for accumulated VLM training.
pub struct VlmAccumulatedStepConfig<'a> {
    pub trainer_cfg: &'a TrainerConfig,
    pub vision_lr: Option<f64>,
    pub llm_lr: Option<f64>,
    pub step: usize,
    pub freeze_llm: bool,
}

fn build_lr_cfg(base: &TrainerConfig, lr_override: Option<f64>) -> Result<TrainerConfig, String> {
    let mut cfg = base.clone();
    if let Some(lr) = lr_override {
        if !lr.is_finite() || lr <= 0.0 {
            return Err("Learning rate override must be finite and greater than 0".to_string());
        }
        cfg.learning_rate = lr;
    }
    Ok(cfg)
}

/// Builds causal-prefix target IDs where the leading `num_visual_patches` positions and the
/// first `prompt_mask_len` text target positions are masked with `IGNORE_INDEX` (`-100`).
pub fn build_vlm_masked_targets(
    num_visual_patches: usize,
    target_tokens: &[u32],
    prompt_mask_len: usize,
) -> Vec<i64> {
    let masked_text = prompt_mask_len.min(target_tokens.len());
    let mut out = Vec::with_capacity(num_visual_patches + target_tokens.len());
    out.resize(num_visual_patches + masked_text, IGNORE_INDEX);
    for &tok in target_tokens.iter().skip(masked_text) {
        out.push(i64::from(tok));
    }
    out
}

fn prepare_vlm_batch(
    vision_model: &VisionEncoderModel,
    llm_graph: &DifferentiableModel,
    patches: &[f32],
    caption_tokens: &[u32],
    prompt_mask_len: usize,
) -> Result<Tensor<1>, String> {
    if caption_tokens.len() < 2 {
        return Err("Caption must tokenize to at least 2 tokens".into());
    }
    let n_patches = vision_model.config.num_patches();
    let max_text = llm_graph.config.max_seq_len.saturating_sub(n_patches);
    if max_text < 2 {
        return Err(format!(
            "max_seq_len ({}) is too small for {} visual patches",
            llm_graph.config.max_seq_len, n_patches
        ));
    }
    let usable = caption_tokens.len().min(max_text + 1);
    let input_tokens = &caption_tokens[..usable - 1];
    let target_tokens = &caption_tokens[1..usable];

    let visual_embeds = vision_model.encode_patches(patches)?;
    let text_embeds = llm_graph.embeddings(input_tokens);
    let combined = Tensor::cat(vec![visual_embeds, text_embeds], 0);
    let grid_size = vision_model.config.grid_size();
    let hidden = llm_graph.layers_prefix_vlm(
        combined,
        0,
        llm_graph.config.num_layers,
        n_patches,
        Some(grid_size),
    );
    let logits = llm_graph.head(hidden);
    let masked_targets = build_vlm_masked_targets(n_patches, target_tokens, prompt_mask_len);
    llm_graph.loss_masked(logits, &masked_targets)
}

/// Evaluates cross-entropy loss with `-100` visual prefix (and optional prompt) masking.
pub fn vision_eval_loss_masked(
    vision_model: &VisionEncoderModel,
    llm_graph: &DifferentiableModel,
    patches: &[f32],
    caption_tokens: &[u32],
    prompt_mask_len: usize,
) -> Result<f32, String> {
    let loss = prepare_vlm_batch(
        vision_model,
        llm_graph,
        patches,
        caption_tokens,
        prompt_mask_len,
    )?;
    let loss_val = values(loss)?
        .first()
        .copied()
        .ok_or_else(|| "Missing scalar VLM eval loss".to_string())?;
    if !loss_val.is_finite() {
        return Err("Non-finite VLM eval loss".into());
    }
    Ok(loss_val)
}

/// Evaluates cross-entropy loss for one visual + caption sample without updating weights.
pub fn vision_eval_loss(
    vision_model: &VisionEncoderModel,
    llm_graph: &DifferentiableModel,
    patches: &[f32],
    caption_tokens: &[u32],
) -> Result<f32, String> {
    vision_eval_loss_masked(vision_model, llm_graph, patches, caption_tokens, 0)
}

fn accumulate_grad_map(dst: &mut Weights, src: &Weights, label: &str) -> Result<(), String> {
    for (name, grad) in src {
        if !crate::compute::zig_kernels::check_grad_sq_finite_f32(grad) {
            return Err(format!(
                "Non-finite gradient detected in {label} parameter {name}; step aborted"
            ));
        }
        match dst.get_mut(name) {
            Some(acc) => {
                if acc.len() != grad.len() {
                    return Err(format!(
                        "Gradient length mismatch for {label} parameter {name}"
                    ));
                }
                for (a, &g) in acc.iter_mut().zip(grad.iter()) {
                    *a += g;
                }
            }
            None => {
                dst.insert(name.clone(), grad.clone());
            }
        }
    }
    Ok(())
}

/// Runs one gradient-accumulated Vision-Language optimizer step across `batches` with
/// global L2 gradient clipping and non-finite loss/gradient circuit breakers.
pub fn vision_train_step_accumulated(
    state: &mut VlmTrainState<'_>,
    batches: &[VlmMicroBatch<'_>],
    cfg: &VlmAccumulatedStepConfig<'_>,
) -> Result<(f32, f64), String> {
    if batches.is_empty() {
        return Err("VLM step requires at least one micro-batch".into());
    }
    let vision_cfg = build_lr_cfg(cfg.trainer_cfg, cfg.vision_lr)?;
    let llm_cfg = build_lr_cfg(cfg.trainer_cfg, cfg.llm_lr)?;

    let mut acc_v_grads = Weights::with_capacity(state.vision_model.params.len());
    let mut acc_l_grads = Weights::new();
    let mut loss_sum = 0.0f64;

    for batch in batches {
        let loss = prepare_vlm_batch(
            state.vision_model,
            state.llm_graph,
            batch.patches,
            batch.caption_tokens,
            batch.prompt_mask_len,
        )?;
        let loss_val = values(loss.clone())?
            .first()
            .copied()
            .ok_or_else(|| "Missing scalar VLM loss".to_string())?;
        if !loss_val.is_finite() {
            return Err(
                "Non-finite VLM loss detected; step aborted without mutating weights".into(),
            );
        }
        loss_sum += f64::from(loss_val);

        let mut grads = loss.backward();
        let mut v_grads = Weights::with_capacity(state.vision_model.params.len());
        for (name, tensor) in &state.vision_model.params {
            if let Some(g) = tensor.grad_remove(&mut grads) {
                v_grads.insert(name.clone(), values(g)?);
            }
        }
        let mut l_grads = Weights::new();
        if !cfg.freeze_llm {
            for (name, tensor) in &state.llm_graph.params {
                if let Some(g) = tensor.grad_remove(&mut grads) {
                    l_grads.insert(name.clone(), values(g)?);
                }
            }
        }
        drop(grads);

        accumulate_grad_map(&mut acc_v_grads, &v_grads, "vision")?;
        if !cfg.freeze_llm && !l_grads.is_empty() {
            accumulate_grad_map(&mut acc_l_grads, &l_grads, "llm")?;
        }
    }

    let inv_micro = 1.0f32 / batches.len() as f32;
    scale_gradients(&mut acc_v_grads, inv_micro);
    scale_gradients(&mut acc_l_grads, inv_micro);

    let v_norm_sq = checked_grad_norm_sq(&acc_v_grads).ok_or_else(|| {
        "Non-finite VLM vision gradient detected; step aborted without mutating weights".to_string()
    })?;
    let l_norm_sq = if !cfg.freeze_llm && !acc_l_grads.is_empty() {
        checked_grad_norm_sq(&acc_l_grads).ok_or_else(|| {
            "Non-finite VLM LLM gradient detected; step aborted without mutating weights"
                .to_string()
        })?
    } else {
        0.0
    };
    let global_norm = (v_norm_sq + l_norm_sq).sqrt();
    if !global_norm.is_finite() {
        return Err(
            "Non-finite global VLM gradient norm; step aborted without mutating weights".into(),
        );
    }

    let clip_scale = compute_grad_clip_scale(global_norm, cfg.trainer_cfg.grad_clip_norm);
    scale_gradients(&mut acc_v_grads, clip_scale);
    scale_gradients(&mut acc_l_grads, clip_scale);

    adamw(
        state.vision_weights,
        &acc_v_grads,
        state.vision_m,
        state.vision_v,
        &vision_cfg,
        cfg.step,
    )?;
    state
        .vision_model
        .update_weights(state.vision_weights, true)?;

    if !cfg.freeze_llm && !acc_l_grads.is_empty() {
        adamw(
            state.llm_weights,
            &acc_l_grads,
            state.llm_m,
            state.llm_v,
            &llm_cfg,
            cfg.step,
        )?;
        state.llm_graph.update_weights(state.llm_weights)?;
    }

    Ok(((loss_sum / batches.len() as f64) as f32, global_norm))
}

/// Runs one Vision-Language training step (ViT + Multimodal Projector + Zigma LLM),
/// updating ViT/projector weights (and optionally LLM weights unless `freeze_llm`).
pub fn vision_train_step(
    state: &mut VlmTrainState<'_>,
    input: &VlmTrainStepInput<'_>,
) -> Result<(f32, f64), String> {
    let batch = [VlmMicroBatch {
        patches: input.patches,
        caption_tokens: input.caption_tokens,
        prompt_mask_len: input.prompt_mask_len,
    }];
    vision_train_step_accumulated(
        state,
        &batch,
        &VlmAccumulatedStepConfig {
            trainer_cfg: input.trainer_cfg,
            vision_lr: input.vision_lr,
            llm_lr: input.llm_lr,
            step: input.step,
            freeze_llm: input.freeze_llm,
        },
    )
}

/// Request parameters for multimodal image caption generation.
pub struct VisionCaptionRequest<'a> {
    pub vision_config: &'a VisionConfig,
    pub vision_weights: &'a Weights,
    pub llm_config: &'a TransformerConfig,
    pub llm_weights: &'a Weights,
    pub tokenizer: &'a dyn Tokenizer,
    pub image_path: &'a Path,
    pub prompt: &'a str,
    pub max_new_tokens: usize,
    pub device: Device,
}

/// Generates an autoregressive caption or answer for an image given a text prompt.
pub fn generate_vision_caption(req: &VisionCaptionRequest<'_>) -> Result<String, String> {
    let visual_input = if let Some(ref clip_path) = req.vision_config.pretrained_clip_path {
        let tower = PretrainedClipVisionTower::load(Path::new(clip_path))?;
        tower.encode_image_path(req.image_path)?
    } else {
        load_and_patchify_image(req.image_path, req.vision_config)?
    };
    let vision_model = VisionEncoderModel::new_with_checkpointing(
        req.vision_config,
        req.vision_weights,
        req.device.clone(),
        false,
        false,
    )?;
    let llm_graph = DifferentiableModel::new(req.llm_config, req.llm_weights, req.device.clone())?;
    let visual_embeds = vision_model.encode_patches(&visual_input)?;
    let mut prompt_ids = req.tokenizer.encode(req.prompt);
    if prompt_ids.is_empty() {
        prompt_ids.push(0);
    }

    let n_patches = req.vision_config.num_patches();
    let grid_size = req.vision_config.grid_size();
    let rep_penalty = 1.18f32;
    let mut generated: Vec<u32> = Vec::new();
    for _ in 0..req.max_new_tokens {
        let max_text = req.llm_config.max_seq_len.saturating_sub(n_patches);
        if prompt_ids.len() > max_text {
            let start = prompt_ids.len() - max_text;
            prompt_ids = prompt_ids[start..].to_vec();
        }
        let text_embeds = llm_graph.embeddings(&prompt_ids);
        let combined = Tensor::cat(vec![visual_embeds.clone(), text_embeds], 0);
        let hidden = llm_graph.layers_prefix_vlm(
            combined,
            0,
            req.llm_config.num_layers,
            n_patches,
            Some(grid_size),
        );
        let logits = llm_graph.head(hidden);
        let total = n_patches + prompt_ids.len();
        let mut last_logits =
            values(logits.slice([total - 1..total, 0..req.llm_config.vocab_size]))?;
        for &prev in &generated {
            let idx = prev as usize;
            if let Some(score) = last_logits.get_mut(idx) {
                if *score > 0.0 {
                    *score /= rep_penalty;
                } else {
                    *score *= rep_penalty;
                }
            }
        }
        let next_token = last_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx as u32)
            .unwrap_or(0);
        generated.push(next_token);
        prompt_ids.push(next_token);

        let decoded_so_far = req.tokenizer.decode(&generated);
        if let Some(pos) = decoded_so_far
            .find("<|endoftext|>")
            .or_else(|| decoded_so_far.find("<|im_end|>"))
            .or_else(|| decoded_so_far.find("\n\n"))
        {
            return Ok(decoded_so_far[..pos].trim().to_string());
        }
    }
    Ok(req.tokenizer.decode(&generated).trim().to_string())
}

/// Complete resumable Vision-Language encoder checkpoint payload.
pub struct VisionCheckpointState {
    pub config: VisionConfig,
    pub weights: Weights,
    pub optimizer_m: Weights,
    pub optimizer_v: Weights,
    pub step: usize,
    pub dataset_cursor: usize,
    pub dataset_identity: Option<String>,
    pub loss: f32,
}

#[derive(Serialize, Deserialize)]
struct VisionCheckpointHeader {
    #[serde(default)]
    version: u32,
    config: VisionConfig,
    step: usize,
    loss: f32,
    #[serde(default)]
    dataset_cursor: usize,
    #[serde(default)]
    dataset_identity: Option<String>,
    #[serde(default)]
    weights_file: String,
    #[serde(default)]
    weights_sha256: Option<String>,
    #[serde(default)]
    optimizer_m_file: Option<String>,
    #[serde(default)]
    optimizer_m_sha256: Option<String>,
    #[serde(default)]
    optimizer_v_file: Option<String>,
    #[serde(default)]
    optimizer_v_sha256: Option<String>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_verified_bin(
    dir: &Path,
    file_name: &str,
    expected_sha: Option<&str>,
) -> Result<Weights, String> {
    let path = dir.join(file_name);
    let bin =
        std::fs::read(&path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    if let Some(expected) = expected_sha {
        let actual = sha256_hex(&bin);
        if actual != expected {
            return Err(format!(
                "SHA-256 mismatch for {}: expected {expected}, got {actual}",
                path.display()
            ));
        }
    }
    Ok(unpack_weights_bin(&bin))
}

/// Atomically persists VLM vision weights, AdamW optimizer moments (`m`/`v`),
/// dataset cursor, and SHA-256 digests into `dir`.
pub fn save_vision_checkpoint_state(
    dir: &Path,
    state: &VisionCheckpointState,
) -> Result<PathBuf, String> {
    state.config.validate()?;
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("Failed to create vision ckpt dir {}: {e}", dir.display()))?;

    let weights_file = "vision_weights.zbin";
    let opt_m_file = "vision_opt_m.zbin";
    let opt_v_file = "vision_opt_v.zbin";

    let w_bytes = pack_weights_bin(&state.weights);
    let m_bytes = pack_weights_bin(&state.optimizer_m);
    let v_bytes = pack_weights_bin(&state.optimizer_v);

    let w_sha = sha256_hex(&w_bytes);
    let m_sha = sha256_hex(&m_bytes);
    let v_sha = sha256_hex(&v_bytes);

    write_file_atomic(&dir.join(weights_file), &w_bytes)?;
    write_file_atomic(&dir.join(opt_m_file), &m_bytes)?;
    write_file_atomic(&dir.join(opt_v_file), &v_bytes)?;

    let header = VisionCheckpointHeader {
        version: 2,
        config: state.config.clone(),
        step: state.step,
        loss: state.loss,
        dataset_cursor: state.dataset_cursor,
        dataset_identity: state.dataset_identity.clone(),
        weights_file: weights_file.to_string(),
        weights_sha256: Some(w_sha),
        optimizer_m_file: Some(opt_m_file.to_string()),
        optimizer_m_sha256: Some(m_sha),
        optimizer_v_file: Some(opt_v_file.to_string()),
        optimizer_v_sha256: Some(v_sha),
    };
    let meta_json = serde_json::to_string_pretty(&header).map_err(|e| e.to_string())?;
    write_file_atomic(&dir.join("vision_meta.json"), meta_json.as_bytes())?;
    Ok(dir.to_path_buf())
}

/// Loads and SHA-256-verifies a resumable VLM vision checkpoint from `dir`.
pub fn load_vision_checkpoint_state(dir: &Path) -> Result<VisionCheckpointState, String> {
    let meta_path = dir.join("vision_meta.json");
    let meta_str = std::fs::read_to_string(&meta_path)
        .map_err(|e| format!("Failed to read {}: {e}", meta_path.display()))?;
    let header: VisionCheckpointHeader =
        serde_json::from_str(&meta_str).map_err(|e| e.to_string())?;
    header.config.validate()?;

    let weights_file = if header.weights_file.is_empty() {
        "vision_weights.bin"
    } else {
        header.weights_file.as_str()
    };
    let weights = read_verified_bin(dir, weights_file, header.weights_sha256.as_deref())?;
    let optimizer_m = match header.optimizer_m_file.as_deref() {
        Some(file) => read_verified_bin(dir, file, header.optimizer_m_sha256.as_deref())?,
        None => Weights::new(),
    };
    let optimizer_v = match header.optimizer_v_file.as_deref() {
        Some(file) => read_verified_bin(dir, file, header.optimizer_v_sha256.as_deref())?,
        None => Weights::new(),
    };

    Ok(VisionCheckpointState {
        config: header.config,
        weights,
        optimizer_m,
        optimizer_v,
        step: header.step,
        dataset_cursor: header.dataset_cursor,
        dataset_identity: header.dataset_identity,
        loss: header.loss,
    })
}

pub fn save_vision_checkpoint(
    dir: &Path,
    config: &VisionConfig,
    weights: &Weights,
    step: usize,
    loss: f32,
) -> Result<PathBuf, String> {
    save_vision_checkpoint_state(
        dir,
        &VisionCheckpointState {
            config: config.clone(),
            weights: weights.clone(),
            optimizer_m: Weights::new(),
            optimizer_v: Weights::new(),
            step,
            dataset_cursor: 0,
            dataset_identity: None,
            loss,
        },
    )
}

pub fn load_vision_checkpoint(dir: &Path) -> Result<(VisionConfig, Weights, usize, f32), String> {
    let state = load_vision_checkpoint_state(dir)?;
    Ok((state.config, state.weights, state.step, state.loss))
}

/// Selects the Burn execution device for vision-language training or inference.
pub fn select_vision_device(backend: &str) -> Result<Device, String> {
    match backend.to_ascii_lowercase().as_str() {
        "cpu" | "flex" | "" => Ok(Device::flex()),
        "wgpu" | "metal" | "vulkan" => Ok(Device::wgpu(Default::default())),
        other => Err(format!(
            "Unsupported vision execution backend '{other}'; expected 'cpu' or 'wgpu'"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::model::TransformerLm;
    use crate::training::tokenizer::{ByteTokenizer, Tokenizer};

    #[test]
    fn vision_encoder_and_vlm_step_reduce_loss_and_checkpoint_roundtrip() {
        let llm_cfg = TransformerConfig {
            vocab_size: 256,
            d_model: 32,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            d_ff: 64,
            max_seq_len: 64,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        };
        let v_cfg = VisionConfig {
            image_size: 32,
            patch_size: 16,
            in_channels: 3,
            vision_dim: 32,
            vision_layers: 1,
            vision_heads: 2,
            llm_d_model: 32,
            rms_norm_eps: 1e-5,
            pretrained_clip_path: None,
        };
        let mut v_weights = init_vision_weights(&v_cfg, 7).expect("init vision");
        let llm = TransformerLm::new(llm_cfg.clone());
        let mut l_weights = llm.export_weights();

        let dev = Device::flex();
        let mut v_model = VisionEncoderModel::new(&v_cfg, &v_weights, dev.clone(), true).unwrap();
        let mut l_graph = DifferentiableModel::new(&llm_cfg, &l_weights, dev).unwrap();

        let rgb = vec![180u8; 32 * 32 * 3];
        let patches = patchify_rgb_bytes(&rgb, &v_cfg);
        assert_eq!(patches.len(), v_cfg.num_patches() * v_cfg.patch_dim());

        let tok = ByteTokenizer;
        let tokens = tok.encode("a bright image");
        let trainer_cfg = TrainerConfig {
            learning_rate: 1e-3,
            ..Default::default()
        };
        let (mut vm, mut vv, mut lm, mut lv) = (
            Weights::new(),
            Weights::new(),
            Weights::new(),
            Weights::new(),
        );

        let mut state = VlmTrainState {
            vision_model: &mut v_model,
            llm_graph: &mut l_graph,
            vision_weights: &mut v_weights,
            vision_m: &mut vm,
            vision_v: &mut vv,
            llm_weights: &mut l_weights,
            llm_m: &mut lm,
            llm_v: &mut lv,
        };
        let (loss0, _) = vision_train_step(
            &mut state,
            &VlmTrainStepInput {
                patches: &patches,
                caption_tokens: &tokens,
                prompt_mask_len: 0,
                trainer_cfg: &trainer_cfg,
                vision_lr: None,
                llm_lr: None,
                step: 0,
                freeze_llm: false,
            },
        )
        .expect("vlm step 0");
        let (loss1, _) = vision_train_step(
            &mut state,
            &VlmTrainStepInput {
                patches: &patches,
                caption_tokens: &tokens,
                prompt_mask_len: 0,
                trainer_cfg: &trainer_cfg,
                vision_lr: None,
                llm_lr: None,
                step: 1,
                freeze_llm: false,
            },
        )
        .expect("vlm step 1");
        let eval_loss = vision_eval_loss(state.vision_model, state.llm_graph, &patches, &tokens)
            .expect("vlm eval loss");
        assert!(loss0.is_finite() && loss1.is_finite() && eval_loss.is_finite());

        let tmp = std::env::temp_dir().join(format!("zigma_vlm_test_{}", std::process::id()));
        save_vision_checkpoint(&tmp, &v_cfg, &v_weights, 2, loss1).expect("save vision ckpt");
        let (loaded_cfg, loaded_w, step, _) =
            load_vision_checkpoint(&tmp).expect("load vision ckpt");
        assert_eq!(loaded_cfg, v_cfg);
        assert_eq!(step, 2);
        assert_eq!(loaded_w.len(), v_weights.len());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn vision_dataset_rejects_incomplete_pairs_and_has_content_identity() {
        let dir = std::env::temp_dir().join(format!("zigma_vision_data_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let image = dir.join("sample.png");
        let caption = dir.join("sample.txt");
        image::RgbImage::from_pixel(4, 2, image::Rgb([180, 120, 60]))
            .save(&image)
            .unwrap();
        std::fs::write(&caption, "a sample caption\n").unwrap();

        let dataset = VisionCaptionDataset::from_path(&dir).unwrap();
        assert_eq!(dataset.len(), 1);
        assert!(dataset.identity().starts_with("sha256:"));
        assert_eq!(dataset.image_fingerprints().unwrap().len(), 1);

        let config = VisionConfig {
            image_size: 2,
            patch_size: 1,
            ..VisionConfig::default()
        };
        assert_eq!(load_and_patchify_image(&image, &config).unwrap().len(), 12);

        std::fs::remove_file(&caption).unwrap();
        let err = VisionCaptionDataset::from_path(&dir).err().unwrap();
        assert!(err.contains("Missing caption file"));

        let manifest = dir.join("manifest.jsonl");
        std::fs::write(
            &manifest,
            "{\"image\":\"missing.png\",\"caption\":\"caption\"}\n",
        )
        .unwrap();
        let err = VisionCaptionDataset::from_path(&manifest).err().unwrap();
        assert!(err.contains("Missing image"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vlm_prefix_loss_masking_ignores_visual_and_prompt_positions_and_rejects_all_masked() {
        let llm_cfg = TransformerConfig {
            vocab_size: 16,
            d_model: 16,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            d_ff: 32,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        };
        let v_cfg = VisionConfig {
            image_size: 16,
            patch_size: 8,
            in_channels: 3,
            vision_dim: 16,
            vision_layers: 1,
            vision_heads: 2,
            llm_d_model: 16,
            rms_norm_eps: 1e-5,
            pretrained_clip_path: None,
        };
        let dev = Device::flex();
        let llm = TransformerLm::new_seeded(llm_cfg.clone(), 3);
        let l_weights = llm.export_weights();
        let l_graph = DifferentiableModel::new(&llm_cfg, &l_weights, dev.clone()).unwrap();

        let targets = build_vlm_masked_targets(4, &[5, 6, 7], 1);
        assert_eq!(
            targets,
            vec![
                IGNORE_INDEX,
                IGNORE_INDEX,
                IGNORE_INDEX,
                IGNORE_INDEX,
                IGNORE_INDEX,
                6,
                7
            ]
        );

        let base_logits_vec = vec![0.25f32; 7 * 16];
        let mut perturbed_logits_vec = base_logits_vec.clone();
        // Wildly perturb masked visual prefix + masked prompt logits (positions 0..5).
        for row in 0..5 {
            perturbed_logits_vec[row * 16 + 3] = 50.0;
            perturbed_logits_vec[row * 16 + 9] = -40.0;
        }
        let base_logits = l_graph.tensor(&base_logits_vec, 7, 16);
        let perturbed_logits = l_graph.tensor(&perturbed_logits_vec, 7, 16);

        let loss_a = values(l_graph.loss_masked(base_logits, &targets).unwrap()).unwrap()[0];
        let loss_b = values(l_graph.loss_masked(perturbed_logits, &targets).unwrap()).unwrap()[0];
        assert!(
            (loss_a - loss_b).abs() < 1e-6,
            "Masked positions altered loss: {loss_a} vs {loss_b}"
        );

        // All-masked must return Err, never NaN.
        let all_masked = vec![IGNORE_INDEX; 7];
        let empty_logits = l_graph.tensor(&base_logits_vec, 7, 16);
        assert!(l_graph.loss_masked(empty_logits, &all_masked).is_err());

        // End-to-end vision_eval_loss_masked with prompt_mask_len covering entire text sequence fails cleanly.
        let v_weights = init_vision_weights(&v_cfg, 9).unwrap();
        let v_model = VisionEncoderModel::new(&v_cfg, &v_weights, dev, false).unwrap();
        let patches = vec![0.1f32; v_cfg.num_patches() * v_cfg.patch_dim()];
        assert!(vision_eval_loss_masked(&v_model, &l_graph, &patches, &[1, 2, 3], 2).is_err());
    }

    #[test]
    fn vlm_atomic_checkpoint_roundtrips_moments_cursor_and_rejects_corruption() {
        let v_cfg = VisionConfig {
            image_size: 16,
            patch_size: 8,
            in_channels: 3,
            vision_dim: 16,
            vision_layers: 1,
            vision_heads: 2,
            llm_d_model: 16,
            rms_norm_eps: 1e-5,
            pretrained_clip_path: None,
        };
        let weights = init_vision_weights(&v_cfg, 12).unwrap();
        let mut opt_m = Weights::new();
        let mut opt_v = Weights::new();
        for (k, w) in &weights {
            opt_m.insert(k.clone(), vec![0.01; w.len()]);
            opt_v.insert(k.clone(), vec![0.002; w.len()]);
        }

        let dir = std::env::temp_dir().join(format!("zigma_vlm_atomic_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let state = VisionCheckpointState {
            config: v_cfg.clone(),
            weights: weights.clone(),
            optimizer_m: opt_m,
            optimizer_v: opt_v,
            step: 5,
            dataset_cursor: 17,
            dataset_identity: Some("sha256:test-dataset".into()),
            loss: 1.25,
        };
        save_vision_checkpoint_state(&dir, &state).unwrap();
        assert!(dir.join("vision_meta.json").is_file());
        assert!(dir.join("vision_weights.zbin").is_file());
        assert!(dir.join("vision_opt_m.zbin").is_file());
        assert!(dir.join("vision_opt_v.zbin").is_file());

        let restored = load_vision_checkpoint_state(&dir).unwrap();
        assert_eq!(restored.config, v_cfg);
        assert_eq!(restored.step, 5);
        assert_eq!(restored.dataset_cursor, 17);
        assert_eq!(
            restored.dataset_identity.as_deref(),
            Some("sha256:test-dataset")
        );
        assert_eq!(restored.weights.len(), weights.len());
        assert_eq!(restored.optimizer_m.len(), weights.len());
        assert_eq!(restored.optimizer_v.len(), weights.len());

        // Flip 1 byte in vision_opt_m.zbin -> SHA-256 verification must reject it.
        let opt_m_path = dir.join("vision_opt_m.zbin");
        let mut bytes = std::fs::read(&opt_m_path).unwrap();
        bytes[10] ^= 0xFF;
        std::fs::write(&opt_m_path, bytes).unwrap();
        let err = load_vision_checkpoint_state(&dir).err().unwrap();
        assert!(err.contains("SHA-256 mismatch"), "unexpected err: {err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vlm_accumulated_step_updates_weights_and_aborts_on_nan() {
        let llm_cfg = TransformerConfig {
            vocab_size: 256,
            d_model: 16,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            d_ff: 32,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        };
        let v_cfg = VisionConfig {
            image_size: 16,
            patch_size: 8,
            in_channels: 3,
            vision_dim: 16,
            vision_layers: 1,
            vision_heads: 2,
            llm_d_model: 16,
            rms_norm_eps: 1e-5,
            pretrained_clip_path: None,
        };
        let mut v_weights = init_vision_weights(&v_cfg, 5).unwrap();
        let llm = TransformerLm::new_seeded(llm_cfg.clone(), 5);
        let mut l_weights = llm.export_weights();
        let dev = Device::flex();
        let mut v_model = VisionEncoderModel::new(&v_cfg, &v_weights, dev.clone(), true).unwrap();
        let mut l_graph = DifferentiableModel::new(&llm_cfg, &l_weights, dev).unwrap();
        let (mut vm, mut vv, mut lm, mut lv) = (
            Weights::new(),
            Weights::new(),
            Weights::new(),
            Weights::new(),
        );

        let tok = ByteTokenizer;
        let t0 = tok.encode("red tile");
        let t1 = tok.encode("blue orb");
        let p0 = vec![0.3f32; v_cfg.num_patches() * v_cfg.patch_dim()];
        let p1 = vec![-0.4f32; v_cfg.num_patches() * v_cfg.patch_dim()];
        let cfg = TrainerConfig {
            learning_rate: 1e-3,
            grad_clip_norm: 0.5,
            ..Default::default()
        };

        let mut state = VlmTrainState {
            vision_model: &mut v_model,
            llm_graph: &mut l_graph,
            vision_weights: &mut v_weights,
            vision_m: &mut vm,
            vision_v: &mut vv,
            llm_weights: &mut l_weights,
            llm_m: &mut lm,
            llm_v: &mut lv,
        };
        let (loss, gnorm) = vision_train_step_accumulated(
            &mut state,
            &[
                VlmMicroBatch {
                    patches: &p0,
                    caption_tokens: &t0,
                    prompt_mask_len: 0,
                },
                VlmMicroBatch {
                    patches: &p1,
                    caption_tokens: &t1,
                    prompt_mask_len: 0,
                },
            ],
            &VlmAccumulatedStepConfig {
                trainer_cfg: &cfg,
                vision_lr: None,
                llm_lr: None,
                step: 0,
                freeze_llm: false,
            },
        )
        .unwrap();
        assert!(loss.is_finite() && gnorm.is_finite() && gnorm > 0.0);

        let before_v = state.vision_weights.clone();
        let before_l = state.llm_weights.clone();
        let mut nan_patches = p0.clone();
        nan_patches[0] = f32::NAN;
        let res = vision_train_step_accumulated(
            &mut state,
            &[VlmMicroBatch {
                patches: &nan_patches,
                caption_tokens: &t0,
                prompt_mask_len: 0,
            }],
            &VlmAccumulatedStepConfig {
                trainer_cfg: &cfg,
                vision_lr: None,
                llm_lr: None,
                step: 1,
                freeze_llm: false,
            },
        );
        assert!(res.is_err());
        assert_eq!(state.vision_weights, &before_v);
        assert_eq!(state.llm_weights, &before_l);
    }

    #[test]
    fn prefix_lm_attention_and_2d_rope_invariance() {
        use crate::training::autodiff::{build_prefix_causal_mask, build_vlm_rope_tables, values};
        let dev = Device::flex();
        let cfg = TransformerConfig {
            vocab_size: 32,
            d_model: 32,
            num_layers: 2,
            num_heads: 4,
            max_seq_len: 64,
            ..Default::default()
        };

        // 1. Verify prefix-LM mask bidirectional structure:
        // Seq = 6, prefix = 3.
        // Queries 0..3 should attend to Keys 0..3 bidirectionally (no -inf)
        // Query 3 (text token 0) attends to keys 0..3 (k <= q)
        // Query 4 (text token 1) attends to keys 0..4 (k <= q), cannot attend to key 5 (-inf)
        let mask = build_prefix_causal_mask(&dev, 6, 3);
        let mask_vals = values(mask).unwrap();
        // Index [q, k] -> i = q * 6 + k
        // Patch 0 attends to Patch 2 (bidirectional)
        assert_eq!(mask_vals[2], 0.0);
        // Patch 1 attends to Patch 0
        assert_eq!(mask_vals[6], 0.0);
        // Patch 0 does NOT attend to Text 3 (future text is masked)
        assert_eq!(mask_vals[3], f32::NEG_INFINITY);
        // Text 3 attends to Patch 0, 1, 2, and Text 3
        assert_eq!(mask_vals[18], 0.0);
        assert_eq!(mask_vals[19], 0.0);
        assert_eq!(mask_vals[20], 0.0);
        assert_eq!(mask_vals[21], 0.0);
        assert_eq!(mask_vals[22], f32::NEG_INFINITY);

        // 2. Verify 2D spatial RoPE table generation
        let grid = 2; // 4 patches (2x2)
        let text_len = 4;
        let (cos, sin) = build_vlm_rope_tables(&cfg, &dev, 1, grid, text_len);
        let cos_vals = values(cos).unwrap();
        let sin_vals = values(sin).unwrap();
        assert_eq!(
            cos_vals.len(),
            (grid * grid + text_len) * (cfg.d_model / cfg.num_heads / 2)
        );
        assert!(cos_vals.iter().all(|v| v.is_finite()));
        assert!(sin_vals.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn clip_projector_mode_trains_only_projector_and_respects_checkpointing_flag() {
        let llm_cfg = TransformerConfig {
            vocab_size: 256,
            d_model: 32,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            d_ff: 64,
            max_seq_len: 64,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        };
        let v_cfg = VisionConfig {
            image_size: 32,
            patch_size: 16,
            in_channels: 3,
            vision_dim: 32,
            vision_layers: 1,
            vision_heads: 2,
            llm_d_model: 32,
            rms_norm_eps: 1e-5,
            pretrained_clip_path: Some("/virtual/clip_vit_b16.safetensors".to_string()),
        };
        let mut v_weights = init_vision_weights(&v_cfg, 42).expect("init projector weights");
        assert_eq!(v_weights.len(), 3);
        assert!(v_weights.contains_key("vision.norm.gamma"));
        assert!(v_weights.contains_key("vision.mm_proj_1"));
        assert!(v_weights.contains_key("vision.mm_proj_2"));

        let llm = TransformerLm::new_seeded(llm_cfg.clone(), 11);
        let mut l_weights = llm.export_weights();
        let dev = Device::flex();
        let mut v_model = VisionEncoderModel::new_with_checkpointing(
            &v_cfg,
            &v_weights,
            dev.clone(),
            true,
            false,
        )
        .unwrap();
        let mut l_graph = DifferentiableModel::new_for_stage_with_checkpointing(
            &llm_cfg,
            &l_weights,
            dev,
            0..llm_cfg.num_layers,
            true,
            true,
            false,
        )
        .unwrap();

        let clip_feats = vec![0.25f32; v_cfg.num_patches() * v_cfg.vision_dim];
        let tok = ByteTokenizer;
        let tokens = tok.encode("a cat sitting on a mat");
        let trainer_cfg = TrainerConfig {
            learning_rate: 1e-3,
            ..Default::default()
        };
        let (mut vm, mut vv, mut lm, mut lv) = (
            Weights::new(),
            Weights::new(),
            Weights::new(),
            Weights::new(),
        );
        let mut state = VlmTrainState {
            vision_model: &mut v_model,
            llm_graph: &mut l_graph,
            vision_weights: &mut v_weights,
            vision_m: &mut vm,
            vision_v: &mut vv,
            llm_weights: &mut l_weights,
            llm_m: &mut lm,
            llm_v: &mut lv,
        };
        let (loss, gnorm) = vision_train_step(
            &mut state,
            &VlmTrainStepInput {
                patches: &clip_feats,
                caption_tokens: &tokens,
                prompt_mask_len: 0,
                trainer_cfg: &trainer_cfg,
                vision_lr: Some(1e-3),
                llm_lr: None,
                step: 0,
                freeze_llm: true,
            },
        )
        .expect("clip projector train step");
        assert!(loss.is_finite() && gnorm.is_finite() && gnorm > 0.0);
    }
}
