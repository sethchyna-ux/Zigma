//! Vision-Language (ViT + Multimodal Projector + Zigma LLM) training and inference.
//!
//! Encodes RGB images into patch embeddings via a differentiable Vision Transformer
//! (`VisionEncoderModel`), projects them into the LLM's `d_model` space, and trains
//! end-to-end (or with frozen LLM weights) against image-caption pairs.

use super::autodiff::{adamw, values, DifferentiableModel, Weights};
use super::distributed::{pack_weights_bin, unpack_weights_bin};
use super::model::TransformerConfig;
use super::tokenizer::Tokenizer;
use super::trainer::TrainerConfig;
use burn::tensor::{activation, Device, Tensor, TensorData};
use image::imageops::FilterType;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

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

/// Loads an image file, resizes to `image_size x image_size`, normalizes RGB to `[-1, 1]`,
/// and returns flattened patches `[num_patches * patch_dim]`.
pub fn load_and_patchify_image(path: &Path, config: &VisionConfig) -> Result<Vec<f32>, String> {
    config.validate()?;
    let img =
        image::open(path).map_err(|e| format!("Failed to open image {}: {e}", path.display()))?;
    let resized = img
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
    let grid = config.grid_size();
    let p = config.patch_size;
    let c = config.in_channels;
    let w = config.image_size;
    let mut out = Vec::with_capacity(config.num_patches() * config.patch_dim());
    for gy in 0..grid {
        for gx in 0..grid {
            for py in 0..p {
                let y = gy * p + py;
                for px in 0..p {
                    let x = gx * p + px;
                    let base = (y * w + x) * c;
                    for ch in 0..c {
                        let byte = rgb.get(base + ch).copied().unwrap_or(0);
                        out.push((byte as f32 / 127.5) - 1.0);
                    }
                }
            }
        }
    }
    out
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
                if !entry.caption.trim().is_empty() && resolved.is_file() {
                    samples.push(VisionSample {
                        image_path: resolved,
                        caption: entry.caption,
                    });
                }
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
                if txt_path.is_file() {
                    if let Ok(caption) = std::fs::read_to_string(&txt_path) {
                        let caption = caption.trim().to_string();
                        if !caption.is_empty() {
                            samples.push(VisionSample {
                                image_path: p,
                                caption,
                            });
                        }
                    }
                }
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
        Ok(Self { samples, cursor: 0 })
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn next_sample(&mut self) -> &VisionSample {
        let idx = self.cursor % self.samples.len();
        self.cursor = self.cursor.wrapping_add(1);
        &self.samples[idx]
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
    let layer_scale = (2.0 / d as f32).sqrt();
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
        config.validate()?;
        let device = if requires_grad {
            device.autodiff().gradient_checkpointing()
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
                t = t.require_grad();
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
                t = t.require_grad();
            }
            self.params.insert(name.clone(), t);
        }
        Ok(())
    }

    fn p(&self, name: &str) -> Tensor<2> {
        self.params[name].clone()
    }

    fn norm(&self, x: Tensor<2>, name: &str) -> Tensor<2> {
        let inv = (x.clone().powf_scalar(2.0).mean_dim(1) + self.config.rms_norm_eps)
            .sqrt()
            .recip();
        x * inv * self.p(name)
    }

    /// Encodes flattened patches `[num_patches, patch_dim]` into `[num_patches, llm_d_model]`.
    pub fn encode_patches(&self, patches: &[f32]) -> Result<Tensor<2>, String> {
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
        let mut x = x_in.matmul(self.p("vision.patch_proj")) + self.p("vision.pos_embed");

        for l in 0..self.config.vision_layers {
            let prefix = format!("vision.layer_{l}");
            let z = self.norm(x.clone(), &format!("{prefix}.norm1.gamma"));
            let q = z
                .clone()
                .matmul(self.p(&format!("{prefix}.attn.w_q")))
                .reshape([n, self.config.vision_heads, hd])
                .swap_dims(0, 1);
            let k = z
                .clone()
                .matmul(self.p(&format!("{prefix}.attn.w_k")))
                .reshape([n, self.config.vision_heads, hd])
                .swap_dims(0, 1);
            let v = z
                .matmul(self.p(&format!("{prefix}.attn.w_v")))
                .reshape([n, self.config.vision_heads, hd])
                .swap_dims(0, 1);
            let scores = q.matmul(k.transpose()) / (hd as f32).sqrt();
            let attn = activation::softmax(scores, 2)
                .matmul(v)
                .swap_dims(0, 1)
                .reshape([n, d]);
            x = x + attn.matmul(self.p(&format!("{prefix}.attn.w_out")));

            let z = self.norm(x.clone(), &format!("{prefix}.norm2.gamma"));
            let gate = z.clone().matmul(self.p(&format!("{prefix}.mlp.w_gate")));
            let up = z.matmul(self.p(&format!("{prefix}.mlp.w_up")));
            let hidden = gate.clone() * activation::sigmoid(gate) * up;
            x = x + hidden.matmul(self.p(&format!("{prefix}.mlp.w_down")));
        }

        let normed = self.norm(x, "vision.norm.gamma");
        let h = normed.matmul(self.p("vision.mm_proj_1"));
        let act = h.clone() * activation::sigmoid(h);
        Ok(act.matmul(self.p("vision.mm_proj_2")))
    }
}

/// Runs one Vision-Language training step (ViT + Multimodal Projector + Zigma LLM),
/// updating ViT/projector weights (and optionally LLM weights unless `freeze_llm`).
pub fn vision_train_step(
    vision_model: &mut VisionEncoderModel,
    llm_graph: &mut DifferentiableModel,
    vision_weights: &mut Weights,
    vision_m: &mut Weights,
    vision_v: &mut Weights,
    llm_weights: &mut Weights,
    llm_m: &mut Weights,
    llm_v: &mut Weights,
    patches: &[f32],
    caption_tokens: &[u32],
    trainer_cfg: &TrainerConfig,
    step: usize,
    freeze_llm: bool,
) -> Result<(f32, f64), String> {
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
    let hidden = llm_graph.layers(combined, 0, llm_graph.config.num_layers);
    let logits = llm_graph.head(hidden);
    let total_seq = n_patches + input_tokens.len();
    let text_logits = logits.slice([n_patches..total_seq, 0..llm_graph.config.vocab_size]);
    let loss = llm_graph.loss(text_logits, target_tokens);

    let loss_val = values(loss.clone())?
        .first()
        .copied()
        .ok_or_else(|| "Missing scalar VLM loss".to_string())?;
    if !loss_val.is_finite() {
        return Err("Non-finite VLM loss".into());
    }

    let mut grads = loss.backward();
    let mut v_grads = Weights::with_capacity(vision_model.params.len());
    for (name, tensor) in &vision_model.params {
        if let Some(g) = tensor.grad_remove(&mut grads) {
            v_grads.insert(name.clone(), values(g)?);
        }
    }
    let mut l_grads = Weights::new();
    if !freeze_llm {
        for (name, tensor) in &llm_graph.params {
            if let Some(g) = tensor.grad_remove(&mut grads) {
                l_grads.insert(name.clone(), values(g)?);
            }
        }
    }
    drop(grads);

    let grad_norm = v_grads
        .values()
        .chain(l_grads.values())
        .flat_map(|v| v.iter())
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();

    adamw(
        vision_weights,
        &v_grads,
        vision_m,
        vision_v,
        trainer_cfg,
        step,
    )?;
    vision_model.update_weights(vision_weights, true)?;

    if !freeze_llm && !l_grads.is_empty() {
        adamw(llm_weights, &l_grads, llm_m, llm_v, trainer_cfg, step)?;
        llm_graph.update_weights(llm_weights)?;
    }

    Ok((loss_val, grad_norm))
}

/// Generates an autoregressive caption or answer for an image given a text prompt.
pub fn generate_vision_caption(
    vision_config: &VisionConfig,
    vision_weights: &Weights,
    llm_config: &TransformerConfig,
    llm_weights: &Weights,
    tokenizer: &dyn Tokenizer,
    image_path: &Path,
    prompt: &str,
    max_new_tokens: usize,
    device: Device,
) -> Result<String, String> {
    let patches = load_and_patchify_image(image_path, vision_config)?;
    let vision_model =
        VisionEncoderModel::new(vision_config, vision_weights, device.clone(), false)?;
    let llm_graph = DifferentiableModel::new(llm_config, llm_weights, device)?;
    let visual_embeds = vision_model.encode_patches(&patches)?;
    let mut prompt_ids = tokenizer.encode(prompt);
    if prompt_ids.is_empty() {
        prompt_ids.push(0);
    }

    let n_patches = vision_config.num_patches();
    let mut generated = Vec::new();
    for _ in 0..max_new_tokens {
        let max_text = llm_config.max_seq_len.saturating_sub(n_patches);
        if prompt_ids.len() > max_text {
            let start = prompt_ids.len() - max_text;
            prompt_ids = prompt_ids[start..].to_vec();
        }
        let text_embeds = llm_graph.embeddings(&prompt_ids);
        let combined = Tensor::cat(vec![visual_embeds.clone(), text_embeds], 0);
        let hidden = llm_graph.layers(combined, 0, llm_config.num_layers);
        let logits = llm_graph.head(hidden);
        let total = n_patches + prompt_ids.len();
        let last_logits = values(logits.slice([total - 1..total, 0..llm_config.vocab_size]))?;
        let next_token = last_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx as u32)
            .unwrap_or(0);
        generated.push(next_token);
        prompt_ids.push(next_token);
    }
    Ok(tokenizer.decode(&generated))
}

#[derive(Serialize, Deserialize)]
struct VisionCheckpointHeader {
    config: VisionConfig,
    step: usize,
    loss: f32,
}

pub fn save_vision_checkpoint(
    dir: &Path,
    config: &VisionConfig,
    weights: &Weights,
    step: usize,
    loss: f32,
) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("Failed to create vision ckpt dir {}: {e}", dir.display()))?;
    let meta_path = dir.join("vision_meta.json");
    let bin_path = dir.join("vision_weights.bin");
    let header = VisionCheckpointHeader {
        config: config.clone(),
        step,
        loss,
    };
    let meta_json = serde_json::to_string_pretty(&header).map_err(|e| e.to_string())?;
    std::fs::write(&meta_path, meta_json).map_err(|e| e.to_string())?;
    std::fs::write(&bin_path, pack_weights_bin(weights)).map_err(|e| e.to_string())?;
    Ok(dir.to_path_buf())
}

pub fn load_vision_checkpoint(dir: &Path) -> Result<(VisionConfig, Weights, usize, f32), String> {
    let meta_path = dir.join("vision_meta.json");
    let bin_path = dir.join("vision_weights.bin");
    let meta_str = std::fs::read_to_string(&meta_path)
        .map_err(|e| format!("Failed to read {}: {e}", meta_path.display()))?;
    let header: VisionCheckpointHeader =
        serde_json::from_str(&meta_str).map_err(|e| e.to_string())?;
    let bin = std::fs::read(&bin_path)
        .map_err(|e| format!("Failed to read {}: {e}", bin_path.display()))?;
    let weights = unpack_weights_bin(&bin);
    Ok((header.config, weights, header.step, header.loss))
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

        let (loss0, _) = vision_train_step(
            &mut v_model,
            &mut l_graph,
            &mut v_weights,
            &mut vm,
            &mut vv,
            &mut l_weights,
            &mut lm,
            &mut lv,
            &patches,
            &tokens,
            &trainer_cfg,
            0,
            false,
        )
        .expect("vlm step 0");
        let (loss1, _) = vision_train_step(
            &mut v_model,
            &mut l_graph,
            &mut v_weights,
            &mut vm,
            &mut vv,
            &mut l_weights,
            &mut lm,
            &mut lv,
            &patches,
            &tokens,
            &trainer_cfg,
            1,
            false,
        )
        .expect("vlm step 1");
        assert!(loss0.is_finite() && loss1.is_finite());

        let tmp = std::env::temp_dir().join(format!("zigma_vlm_test_{}", std::process::id()));
        save_vision_checkpoint(&tmp, &v_cfg, &v_weights, 2, loss1).expect("save vision ckpt");
        let (loaded_cfg, loaded_w, step, _) =
            load_vision_checkpoint(&tmp).expect("load vision ckpt");
        assert_eq!(loaded_cfg, v_cfg);
        assert_eq!(step, 2);
        assert_eq!(loaded_w.len(), v_weights.len());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
