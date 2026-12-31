use crate::training::image_lora::LoraAdamW;
use crate::training::write_file_atomic;
use candle::{DType, Device, Module, Tensor, Var, D};
use candle_nn::{
    conv2d, embedding, layer_norm, linear, Conv2d, Conv2dConfig, Embedding, LayerNorm,
    LayerNormConfig, Linear, VarBuilder, VarMap,
};
use image::{imageops::FilterType, RgbImage};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Instant;

/// Architecture configuration for Zigma's from-scratch Flow-Matching DiT image generator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScratchDitConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    pub vocab_size: usize,
    pub max_text_len: usize,
    #[serde(default = "default_text_layers")]
    pub text_layers: usize,
}

fn default_text_layers() -> usize {
    2
}

impl Default for ScratchDitConfig {
    fn default() -> Self {
        Self {
            image_size: 64,
            patch_size: 4,
            dim: 384,
            layers: 8,
            heads: 6,
            vocab_size: 8192,
            max_text_len: 64,
            text_layers: 2,
        }
    }
}

impl ScratchDitConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.image_size == 0 || self.patch_size == 0 {
            return Err("image_size and patch_size must be positive".into());
        }
        if !self.image_size.is_multiple_of(self.patch_size) {
            return Err(format!(
                "image_size ({}) must be divisible by patch_size ({})",
                self.image_size, self.patch_size
            ));
        }
        if self.dim == 0 || self.heads == 0 || !self.dim.is_multiple_of(self.heads) {
            return Err(format!(
                "dim ({}) must be positive and divisible by heads ({})",
                self.dim, self.heads
            ));
        }
        if self.layers == 0 || self.vocab_size == 0 || self.max_text_len == 0 {
            return Err("layers, vocab_size, and max_text_len must be positive".into());
        }
        Ok(())
    }

    pub fn grid_size(&self) -> usize {
        self.image_size / self.patch_size
    }

    pub fn num_patches(&self) -> usize {
        let g = self.grid_size();
        g * g
    }

    pub fn patch_dim(&self) -> usize {
        self.patch_size * self.patch_size * 3
    }
}

#[derive(Debug, Clone)]
pub struct ScratchImageSample {
    pub image_path: PathBuf,
    pub caption: String,
}

/// Scans `dir` recursively (depth <= 2) for image files paired with `.txt` captions.
pub fn load_image_caption_pairs(dir: &Path) -> Result<Vec<ScratchImageSample>, String> {
    if !dir.is_dir() {
        return Err(format!("Dataset directory not found: {}", dir.display()));
    }
    let mut out = Vec::new();
    collect_pairs_recursive(dir, 0, &mut out)?;
    out.sort_by(|a, b| a.image_path.cmp(&b.image_path));
    if out.is_empty() {
        return Err(format!(
            "No image + .txt caption pairs found in {}",
            dir.display()
        ));
    }
    Ok(out)
}

fn collect_pairs_recursive(
    dir: &Path,
    depth: usize,
    out: &mut Vec<ScratchImageSample>,
) -> Result<(), String> {
    if depth > 2 {
        return Ok(());
    }
    let rd =
        std::fs::read_dir(dir).map_err(|e| format!("Failed to read {}: {e}", dir.display()))?;
    for entry in rd.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_pairs_recursive(&path, depth + 1, out)?;
        } else if path.is_file() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(ext.as_str(), "jpg" | "jpeg" | "png" | "webp") {
                let txt_path = path.with_extension("txt");
                let caption = std::fs::read_to_string(&txt_path)
                    .unwrap_or_default()
                    .trim()
                    .to_string();
                if !caption.is_empty() {
                    out.push(ScratchImageSample {
                        image_path: path,
                        caption,
                    });
                }
            }
        }
    }
    Ok(())
}

struct MultiHeadAttn {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    heads: usize,
    head_dim: usize,
}

impl MultiHeadAttn {
    fn new(dim: usize, heads: usize, vb: VarBuilder) -> candle::Result<Self> {
        let head_dim = dim / heads;
        Ok(Self {
            q_proj: linear(dim, dim, vb.pp("q"))?,
            k_proj: linear(dim, dim, vb.pp("k"))?,
            v_proj: linear(dim, dim, vb.pp("v"))?,
            o_proj: linear(dim, dim, vb.pp("o"))?,
            heads,
            head_dim,
        })
    }

    fn forward(&self, q_in: &Tensor, kv_in: &Tensor) -> candle::Result<Tensor> {
        let (b, lq, d) = q_in.dims3()?;
        let lk = kv_in.dim(1)?;
        let q = self
            .q_proj
            .forward(q_in)?
            .reshape((b, lq, self.heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(kv_in)?
            .reshape((b, lk, self.heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(kv_in)?
            .reshape((b, lk, self.heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let ctx = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, lq, d))?;
        self.o_proj.forward(&ctx)
    }
}

struct Mlp {
    fc1: Linear,
    fc2: Linear,
}

impl Mlp {
    fn new(dim: usize, mult: usize, vb: VarBuilder) -> candle::Result<Self> {
        Ok(Self {
            fc1: linear(dim, dim * mult, vb.pp("fc1"))?,
            fc2: linear(dim * mult, dim, vb.pp("fc2"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> candle::Result<Tensor> {
        let h = self.fc1.forward(x)?.gelu_erf()?;
        self.fc2.forward(&h)
    }
}

struct TextBlock {
    ln1: LayerNorm,
    attn: MultiHeadAttn,
    ln2: LayerNorm,
    mlp: Mlp,
}

impl TextBlock {
    fn new(dim: usize, heads: usize, vb: VarBuilder) -> candle::Result<Self> {
        let cfg = LayerNormConfig::default();
        Ok(Self {
            ln1: layer_norm(dim, cfg, vb.pp("ln1"))?,
            attn: MultiHeadAttn::new(dim, heads, vb.pp("attn"))?,
            ln2: layer_norm(dim, cfg, vb.pp("ln2"))?,
            mlp: Mlp::new(dim, 4, vb.pp("mlp"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> candle::Result<Tensor> {
        let h1 = self.ln1.forward(x)?;
        let x = (x + self.attn.forward(&h1, &h1)?)?;
        let h2 = self.ln2.forward(&x)?;
        &x + self.mlp.forward(&h2)?
    }
}

struct DitBlock {
    ln1: LayerNorm,
    self_attn: MultiHeadAttn,
    ln_cross: LayerNorm,
    cross_attn: MultiHeadAttn,
    ln2: LayerNorm,
    mlp: Mlp,
    ada_proj: Linear,
}

impl DitBlock {
    fn new(dim: usize, heads: usize, vb: VarBuilder) -> candle::Result<Self> {
        let cfg = LayerNormConfig {
            affine: false,
            ..LayerNormConfig::default()
        };
        Ok(Self {
            ln1: layer_norm(dim, cfg, vb.pp("ln1"))?,
            self_attn: MultiHeadAttn::new(dim, heads, vb.pp("self_attn"))?,
            ln_cross: layer_norm(dim, LayerNormConfig::default(), vb.pp("ln_cross"))?,
            cross_attn: MultiHeadAttn::new(dim, heads, vb.pp("cross_attn"))?,
            ln2: layer_norm(dim, cfg, vb.pp("ln2"))?,
            mlp: Mlp::new(dim, 4, vb.pp("mlp"))?,
            ada_proj: linear(dim, dim * 6, vb.pp("ada"))?,
        })
    }

    fn forward(&self, x: &Tensor, t_cond: &Tensor, text_ctx: &Tensor) -> candle::Result<Tensor> {
        let mod_params = self.ada_proj.forward(&t_cond.silu()?)?;
        let chunks = mod_params.chunk(6, D::Minus1)?;
        let shift_msa = chunks[0].unsqueeze(1)?;
        let scale_msa = (&chunks[1].unsqueeze(1)? + 1.0)?;
        let gate_msa = chunks[2].unsqueeze(1)?;
        let shift_mlp = chunks[3].unsqueeze(1)?;
        let scale_mlp = (&chunks[4].unsqueeze(1)? + 1.0)?;
        let gate_mlp = chunks[5].unsqueeze(1)?;

        let h1 = self.ln1.forward(x)?;
        let h1 = h1.broadcast_mul(&scale_msa)?.broadcast_add(&shift_msa)?;
        let x = (x + self.self_attn.forward(&h1, &h1)?.broadcast_mul(&gate_msa)?)?;

        let h_cross = self.ln_cross.forward(&x)?;
        let x = (&x + self.cross_attn.forward(&h_cross, text_ctx)?)?;

        let h2 = self.ln2.forward(&x)?;
        let h2 = h2.broadcast_mul(&scale_mlp)?.broadcast_add(&shift_mlp)?;
        &x + self.mlp.forward(&h2)?.broadcast_mul(&gate_mlp)?
    }
}

/// Self-contained from-scratch Flow-Matching DiT (no SDXL, no external CLIP, no LoRA).
pub struct ZigmaFlowDiT {
    cfg: ScratchDitConfig,
    patch_in: Linear,
    img_pos_emb: Tensor,
    t_mlp1: Linear,
    t_mlp2: Linear,
    text_emb: Embedding,
    text_pos_emb: Tensor,
    text_blocks: Vec<TextBlock>,
    dit_blocks: Vec<DitBlock>,
    final_ln: LayerNorm,
    final_ada: Linear,
    patch_out: Linear,
    refine_conv1: Conv2d,
    refine_conv2: Conv2d,
}

impl ZigmaFlowDiT {
    pub fn new(cfg: ScratchDitConfig, vb: VarBuilder) -> Result<Self, String> {
        cfg.validate()?;
        let dim = cfg.dim;
        let patch_dim = cfg.patch_dim();
        let num_patches = cfg.num_patches();
        let heads = cfg.heads;

        let patch_in = linear(patch_dim, dim, vb.pp("patch_in")).map_err(|e| e.to_string())?;
        let img_pos_emb = vb
            .get_with_hints(
                (1, num_patches, dim),
                "img_pos_emb",
                candle_nn::Init::Randn {
                    mean: 0.0,
                    stdev: 0.02,
                },
            )
            .map_err(|e| e.to_string())?;
        let t_mlp1 = linear(dim, dim * 4, vb.pp("t_mlp1")).map_err(|e| e.to_string())?;
        let t_mlp2 = linear(dim * 4, dim, vb.pp("t_mlp2")).map_err(|e| e.to_string())?;
        let text_emb =
            embedding(cfg.vocab_size, dim, vb.pp("text_emb")).map_err(|e| e.to_string())?;
        let text_pos_emb = vb
            .get_with_hints(
                (1, cfg.max_text_len, dim),
                "text_pos_emb",
                candle_nn::Init::Randn {
                    mean: 0.0,
                    stdev: 0.02,
                },
            )
            .map_err(|e| e.to_string())?;

        let mut text_blocks = Vec::with_capacity(cfg.text_layers);
        for i in 0..cfg.text_layers {
            text_blocks.push(
                TextBlock::new(dim, heads, vb.pp(format!("text_blk_{i}")))
                    .map_err(|e| e.to_string())?,
            );
        }

        let mut dit_blocks = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            dit_blocks.push(
                DitBlock::new(dim, heads, vb.pp(format!("dit_blk_{i}")))
                    .map_err(|e| e.to_string())?,
            );
        }

        let final_ln = layer_norm(
            dim,
            LayerNormConfig {
                affine: false,
                ..LayerNormConfig::default()
            },
            vb.pp("final_ln"),
        )
        .map_err(|e| e.to_string())?;
        let final_ada = linear(dim, dim * 2, vb.pp("final_ada")).map_err(|e| e.to_string())?;
        let patch_out = linear(dim, patch_dim, vb.pp("patch_out")).map_err(|e| e.to_string())?;
        let refine_cfg = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let refine_conv1 =
            conv2d(3, 32, 3, refine_cfg, vb.pp("refine_conv1")).map_err(|e| e.to_string())?;
        let refine_conv2 =
            conv2d(32, 3, 3, refine_cfg, vb.pp("refine_conv2")).map_err(|e| e.to_string())?;

        Ok(Self {
            cfg,
            patch_in,
            img_pos_emb,
            t_mlp1,
            t_mlp2,
            text_emb,
            text_pos_emb,
            text_blocks,
            dit_blocks,
            final_ln,
            final_ada,
            patch_out,
            refine_conv1,
            refine_conv2,
        })
    }

    fn unpatchify_and_refine(&self, out_patches: &Tensor, b: usize) -> candle::Result<Tensor> {
        let img = patches_to_image(out_patches, b, self.cfg.grid_size(), self.cfg.patch_size)?;
        let res = self
            .refine_conv2
            .forward(&self.refine_conv1.forward(&img)?.silu()?)?;
        &img + &res
    }

    pub fn encode_text(&self, token_ids: &Tensor) -> candle::Result<Tensor> {
        let mut h = self.text_emb.forward(token_ids)?;
        h = h.broadcast_add(&self.text_pos_emb)?;
        for blk in &self.text_blocks {
            h = blk.forward(&h)?;
        }
        Ok(h)
    }

    pub fn forward_velocity(
        &self,
        x_t: &Tensor,
        timesteps: &Tensor,
        text_ctx: &Tensor,
    ) -> candle::Result<Tensor> {
        let b = x_t.dim(0)?;
        let patches = image_to_patches(x_t, self.cfg.patch_size)?;
        let mut h = self.patch_in.forward(&patches)?;
        h = h.broadcast_add(&self.img_pos_emb)?;

        let t_sin = sinusoidal_timestep_emb(timesteps, self.cfg.dim)?;
        let t_cond = self.t_mlp2.forward(&self.t_mlp1.forward(&t_sin)?.silu()?)?;

        for blk in &self.dit_blocks {
            h = blk.forward(&h, &t_cond, text_ctx)?;
        }

        let mod_final = self.final_ada.forward(&t_cond.silu()?)?;
        let chunks = mod_final.chunk(2, D::Minus1)?;
        let shift = chunks[0].unsqueeze(1)?;
        let scale = (&chunks[1].unsqueeze(1)? + 1.0)?;
        let h = self
            .final_ln
            .forward(&h)?
            .broadcast_mul(&scale)?
            .broadcast_add(&shift)?;
        let out_patches = self.patch_out.forward(&h)?;
        self.unpatchify_and_refine(&out_patches, b)
    }

    pub fn forward_stage1(
        &self,
        x_t: &Tensor,
        timesteps: &Tensor,
        text_ctx: &Tensor,
        split_layer: usize,
    ) -> candle::Result<(Tensor, Tensor)> {
        let patches = image_to_patches(x_t, self.cfg.patch_size)?;
        let mut h = self.patch_in.forward(&patches)?;
        h = h.broadcast_add(&self.img_pos_emb)?;

        let t_sin = sinusoidal_timestep_emb(timesteps, self.cfg.dim)?;
        let t_cond = self.t_mlp2.forward(&self.t_mlp1.forward(&t_sin)?.silu()?)?;

        let end = split_layer.min(self.dit_blocks.len());
        for blk in &self.dit_blocks[..end] {
            h = blk.forward(&h, &t_cond, text_ctx)?;
        }
        Ok((h, t_cond))
    }

    pub fn forward_stage2(
        &self,
        h_in: &Tensor,
        t_cond: &Tensor,
        text_ctx: &Tensor,
        split_layer: usize,
    ) -> candle::Result<Tensor> {
        let b = h_in.dim(0)?;
        let mut h = h_in.clone();
        let start = split_layer.min(self.dit_blocks.len());
        for blk in &self.dit_blocks[start..] {
            h = blk.forward(&h, t_cond, text_ctx)?;
        }
        let mod_final = self.final_ada.forward(&t_cond.silu()?)?;
        let chunks = mod_final.chunk(2, D::Minus1)?;
        let shift = chunks[0].unsqueeze(1)?;
        let scale = (&chunks[1].unsqueeze(1)? + 1.0)?;
        let h = self
            .final_ln
            .forward(&h)?
            .broadcast_mul(&scale)?
            .broadcast_add(&shift)?;
        let out_patches = self.patch_out.forward(&h)?;
        self.unpatchify_and_refine(&out_patches, b)
    }
}

fn image_to_patches(x: &Tensor, p: usize) -> candle::Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    let gh = h / p;
    let gw = w / p;
    x.reshape((b, c, gh, p, gw, p))?
        .permute((0, 2, 4, 3, 5, 1))?
        .contiguous()?
        .reshape((b, gh * gw, p * p * c))
}

fn patches_to_image(patches: &Tensor, b: usize, g: usize, p: usize) -> candle::Result<Tensor> {
    patches
        .reshape((b, g, g, p, p, 3))?
        .permute((0, 5, 1, 3, 2, 4))?
        .contiguous()?
        .reshape((b, 3, g * p, g * p))
}

fn sinusoidal_timestep_emb(t: &Tensor, dim: usize) -> candle::Result<Tensor> {
    let half = dim / 2;
    let dev = t.device();
    let freqs: Vec<f32> = (0..half)
        .map(|i| (-(i as f32) * (10000.0f32.ln()) / (half.max(1) as f32)).exp())
        .collect();
    let freq_t = Tensor::from_vec(freqs, (1, half), dev)?;
    let args = (t.unsqueeze(1)?.broadcast_mul(&freq_t)? * 1000.0)?;
    let emb = Tensor::cat(&[args.cos()?, args.sin()?], 1)?;
    if dim % 2 == 1 {
        let pad = Tensor::zeros((t.dim(0)?, 1), DType::F32, dev)?;
        Tensor::cat(&[emb, pad], 1)
    } else {
        Ok(emb)
    }
}

fn load_and_resize_image(path: &Path, size: usize) -> Result<Vec<f32>, String> {
    let img = image::open(path)
        .map_err(|e| format!("Failed to open {}: {e}", path.display()))?
        .resize_to_fill(size as u32, size as u32, FilterType::Lanczos3)
        .to_rgb8();
    let raw = img.into_raw();
    let hw = size * size;
    let mut chw = vec![0.0f32; 3 * hw];
    for i in 0..hw {
        chw[i] = (raw[i * 3] as f32 / 127.5) - 1.0;
        chw[hw + i] = (raw[i * 3 + 1] as f32 / 127.5) - 1.0;
        chw[2 * hw + i] = (raw[i * 3 + 2] as f32 / 127.5) - 1.0;
    }
    Ok(chw)
}

fn encode_caption_padded<F>(caption: &str, max_len: usize, encode_fn: &F) -> Vec<u32>
where
    F: Fn(&str) -> Vec<u32>,
{
    let mut ids = if caption.trim().is_empty() {
        Vec::new()
    } else {
        encode_fn(caption)
    };
    ids.truncate(max_len);
    ids.resize(max_len, 0);
    ids
}

struct CachedScratchDataset {
    pairs: Vec<ScratchImageSample>,
    cached_images: Vec<Option<Vec<f32>>>,
    cached_tokens: Vec<Vec<u32>>,
    uncond_tokens: Vec<u32>,
    image_size: usize,
}

impl CachedScratchDataset {
    fn new<F>(
        pairs: Vec<ScratchImageSample>,
        image_size: usize,
        max_len: usize,
        encode_fn: &F,
    ) -> Result<Self, String>
    where
        F: Fn(&str) -> Vec<u32>,
    {
        const MAX_CACHE_BYTES: usize = 512 * 1024 * 1024;
        let bytes_per_img = 3 * image_size * image_size * std::mem::size_of::<f32>();
        let mut used_bytes = 0usize;
        let mut cached_images = Vec::with_capacity(pairs.len());
        let mut cached_tokens = Vec::with_capacity(pairs.len());

        for sample in &pairs {
            cached_tokens.push(encode_caption_padded(&sample.caption, max_len, encode_fn));
            if used_bytes + bytes_per_img <= MAX_CACHE_BYTES {
                let chw = load_and_resize_image(&sample.image_path, image_size)?;
                used_bytes += chw.len() * std::mem::size_of::<f32>();
                cached_images.push(Some(chw));
            } else {
                cached_images.push(None);
            }
        }
        let uncond_tokens = encode_caption_padded("", max_len, encode_fn);
        Ok(Self {
            pairs,
            cached_images,
            cached_tokens,
            uncond_tokens,
            image_size,
        })
    }

    fn len(&self) -> usize {
        self.pairs.len()
    }

    fn get_sample(&self, idx: usize, drop_caption: bool) -> Result<(Vec<f32>, &[u32]), String> {
        let img = match &self.cached_images[idx] {
            Some(chw) => chw.clone(),
            None => load_and_resize_image(&self.pairs[idx].image_path, self.image_size)?,
        };
        let toks = if drop_caption {
            self.uncond_tokens.as_slice()
        } else {
            self.cached_tokens[idx].as_slice()
        };
        Ok((img, toks))
    }
}

pub fn encode_f16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
    }
    out
}

pub fn decode_f16_bytes(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(2) {
        return Err(format!("Invalid f16 byte buffer length: {}", bytes.len()));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.as_chunks::<2>().0 {
        out.push(half::f16::from_le_bytes(*chunk).to_f32());
    }
    Ok(out)
}

fn save_chw_png(chw: &[f32], size: usize, path: &Path) -> Result<(), String> {
    let hw = size * size;
    if chw.len() < 3 * hw {
        return Err("Image buffer smaller than expected".into());
    }
    let mut rgb = Vec::with_capacity(3 * hw);
    for i in 0..hw {
        for c in 0..3 {
            let v = ((chw[c * hw + i] + 1.0) * 127.5).clamp(0.0, 255.0) as u8;
            rgb.push(v);
        }
    }
    let img = RgbImage::from_raw(size as u32, size as u32, rgb)
        .ok_or_else(|| "Failed to build RGB image buffer".to_string())?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
    }
    img.save(path)
        .map_err(|e| format!("Failed to save {}: {e}", path.display()))
}

pub fn select_compute_device(prefer_metal: bool) -> Device {
    if prefer_metal {
        if let Ok(dev) = Device::new_metal(0) {
            return dev;
        }
    }
    Device::Cpu
}

#[derive(Debug, Clone)]
pub struct ScratchDitTrainParams {
    pub config: ScratchDitConfig,
    pub data_dir: PathBuf,
    pub val_dir: Option<PathBuf>,
    pub steps: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub grad_clip: f64,
    pub caption_dropout: f64,
    pub eval_interval: usize,
    pub eval_steps: usize,
    pub checkpoint_interval: usize,
    pub checkpoint_dir: PathBuf,
    pub warm_start: Option<PathBuf>,
    pub seed: u64,
    pub prefer_metal: bool,
}

#[derive(Debug, Clone)]
pub struct ScratchDitTrainReport {
    pub final_loss: f32,
    pub best_val_loss: Option<f32>,
    pub final_checkpoint: PathBuf,
}

fn varmap_vars(varmap: &VarMap) -> Result<Vec<(String, Var)>, String> {
    let data = varmap
        .data()
        .lock()
        .map_err(|_| "VarMap mutex poisoned".to_string())?;
    let mut vars: Vec<(String, Var)> = data.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    vars.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(vars)
}

fn save_scratch_checkpoint(
    dir: &Path,
    cfg: &ScratchDitConfig,
    varmap: &VarMap,
) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("Failed to create {}: {e}", dir.display()))?;
    let cfg_json = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("Failed to serialize ScratchDitConfig: {e}"))?;
    write_file_atomic(&dir.join("config.json"), cfg_json.as_bytes())
        .map_err(|e| format!("Failed to write config.json: {e}"))?;
    let weights_path = dir.join("model.safetensors");
    varmap
        .save(&weights_path)
        .map_err(|e| format!("Failed to save {}: {e}", weights_path.display()))?;
    Ok(())
}

/// Trains `ZigmaFlowDiT` completely from scratch using Rectified Flow / Flow Matching.
pub fn train_scratch_dit<F>(
    params: &ScratchDitTrainParams,
    encode_fn: F,
    cancel_flag: Option<&Arc<AtomicBool>>,
) -> Result<ScratchDitTrainReport, String>
where
    F: Fn(&str) -> Vec<u32>,
{
    params.config.validate()?;
    let sz = params.config.image_size;
    let max_len = params.config.max_text_len;
    let train_pairs = load_image_caption_pairs(&params.data_dir)?;
    let train_ds = CachedScratchDataset::new(train_pairs, sz, max_len, &encode_fn)?;
    let val_ds = match params.val_dir.as_deref() {
        Some(vd) => Some(CachedScratchDataset::new(
            load_image_caption_pairs(vd)?,
            sz,
            max_len,
            &encode_fn,
        )?),
        None => None,
    };

    let dev = select_compute_device(params.prefer_metal);
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
    let model = ZigmaFlowDiT::new(params.config.clone(), vb)?;
    if let Some(ref ws_dir) = params.warm_start {
        let weights = ws_dir.join("model.safetensors");
        let bytes = std::fs::read(&weights)
            .map_err(|e| format!("Failed to read {}: {e}", weights.display()))?;
        load_safetensors_bytes_into_varmap(&varmap, &bytes, None, &dev)?;
    }

    let vars = varmap_vars(&varmap)?;
    let param_count: usize = vars.iter().map(|(_, v)| v.elem_count()).sum();
    let mut optimizer = LoraAdamW::new(vars.clone())?;
    let mut rng = StdRng::seed_from_u64(params.seed);

    println!("================================================================================");
    println!("               ZIGMA FROM-SCRATCH FLOW-MATCHING DiT IMAGE TRAINER               ");
    println!("================================================================================");
    println!("Device:         {:?}", dev);
    println!(
        "Architecture:   {}x{} (patch={}), dim={}, layers={}, heads={} ({:.2}M params)",
        params.config.image_size,
        params.config.image_size,
        params.config.patch_size,
        params.config.dim,
        params.config.layers,
        params.config.heads,
        param_count as f64 / 1_000_000.0
    );
    println!(
        "Dataset:        {} train pairs{}",
        train_ds.len(),
        val_ds
            .as_ref()
            .map(|v| format!(", {} val pairs", v.len()))
            .unwrap_or_default()
    );

    let mut final_loss = 0.0f32;
    let mut best_val_loss: Option<f32> = None;
    let warmup = (params.steps / 10).clamp(5, 200);
    let bs = params.batch_size.max(1);

    for step in 1..=params.steps {
        if cancel_flag.is_some_and(|c| c.load(Ordering::Relaxed)) {
            break;
        }
        let t0 = Instant::now();

        let mut img_buf = Vec::with_capacity(bs * 3 * sz * sz);
        let mut tok_buf = Vec::with_capacity(bs * max_len);
        for _ in 0..bs {
            let idx = rng.random_range(0..train_ds.len());
            let drop_cap = rng.random::<f64>() < params.caption_dropout;
            let (chw, toks) = train_ds.get_sample(idx, drop_cap)?;
            img_buf.extend_from_slice(&chw);
            tok_buf.extend_from_slice(toks);
        }

        let x0 = Tensor::from_vec(img_buf, (bs, 3, sz, sz), &dev).map_err(|e| e.to_string())?;
        let tokens = Tensor::from_vec(tok_buf, (bs, max_len), &dev).map_err(|e| e.to_string())?;
        let noise = Tensor::randn(0.0f32, 1.0f32, x0.shape(), &dev).map_err(|e| e.to_string())?;
        let t_vals: Vec<f32> = (0..bs)
            .map(|_| rng.random_range(0.001f32..0.999f32))
            .collect();
        let t_1d = Tensor::from_vec(t_vals, bs, &dev).map_err(|e| e.to_string())?;
        let t_4d = t_1d.reshape((bs, 1, 1, 1)).map_err(|e| e.to_string())?;
        let one_minus_t = (1.0 - &t_4d).map_err(|e| e.to_string())?;
        let x_t = (x0.broadcast_mul(&one_minus_t).map_err(|e| e.to_string())?
            + noise.broadcast_mul(&t_4d).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
        let v_target = (&noise - &x0).map_err(|e| e.to_string())?;

        let text_ctx = model.encode_text(&tokens).map_err(|e| e.to_string())?;
        let v_pred = model
            .forward_velocity(&x_t, &t_1d, &text_ctx)
            .map_err(|e| e.to_string())?;
        let loss = (v_pred - v_target)
            .and_then(|d| d.sqr())
            .and_then(|s| s.mean_all())
            .map_err(|e| e.to_string())?;
        final_loss = loss.to_scalar::<f32>().map_err(|e| e.to_string())?;

        let grads = loss.backward().map_err(|e| e.to_string())?;
        let mut grad_map: HashMap<String, Tensor> = HashMap::with_capacity(vars.len());
        for (name, var) in &vars {
            if let Some(g) = grads.get(var) {
                grad_map.insert(name.clone(), g.clone());
            }
        }

        let lr = cosine_lr(step, params.steps, warmup, params.learning_rate);
        let grad_norm = optimizer.step_with_accumulated_grads(&grad_map, lr, params.grad_clip)?;
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;

        if step == 1 || step % 10 == 0 || step == params.steps {
            println!(
                "[SCRATCH DiT {step:05}/{}] loss: {final_loss:.4} | {step_ms:.1} ms | lr {lr:.3e} | grad {grad_norm:.4}",
                params.steps
            );
            append_scratch_metrics_line(
                step,
                params.steps,
                final_loss,
                None,
                step_ms,
                lr,
                grad_norm,
            );
        }

        if params.eval_interval > 0 && step % params.eval_interval == 0 {
            if let Some(ref vp) = val_ds {
                let vloss = eval_scratch_dit(
                    &model,
                    vp,
                    sz,
                    max_len,
                    bs,
                    params.eval_steps.max(1),
                    &dev,
                    &mut rng,
                )?;
                println!("[SCRATCH DiT EVAL step {step:05}] val_loss: {vloss:.4}");
                best_val_loss = Some(best_val_loss.map_or(vloss, |b| b.min(vloss)));
            }
        }

        if params.checkpoint_interval > 0
            && (step % params.checkpoint_interval == 0 || step == params.steps)
        {
            let ckpt_sub = params.checkpoint_dir.join(format!("step_{step:08}"));
            save_scratch_checkpoint(&ckpt_sub, &params.config, &varmap)?;
            let preview_prompt = train_ds.pairs[0].caption.as_str();
            let preview_path = ckpt_sub.join("preview.png");
            sample_with_model(
                &model,
                &params.config,
                &encode_fn,
                preview_prompt,
                "",
                24,
                3.0,
                params.seed + step as u64,
                &dev,
                &preview_path,
            )?;
            println!("Checkpoint + preview saved: {}", ckpt_sub.display());
        }
    }

    let final_ckpt = params
        .checkpoint_dir
        .join(format!("step_{:08}", optimizer.step_count().max(1)));
    if !final_ckpt.join("model.safetensors").is_file() {
        save_scratch_checkpoint(&final_ckpt, &params.config, &varmap)?;
    }
    Ok(ScratchDitTrainReport {
        final_loss,
        best_val_loss,
        final_checkpoint: final_ckpt,
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_scratch_dit(
    model: &ZigmaFlowDiT,
    val_ds: &CachedScratchDataset,
    sz: usize,
    max_len: usize,
    bs: usize,
    eval_steps: usize,
    dev: &Device,
    rng: &mut StdRng,
) -> Result<f32, String> {
    let mut total = 0.0f32;
    for s in 0..eval_steps {
        let mut img_buf = Vec::with_capacity(bs * 3 * sz * sz);
        let mut tok_buf = Vec::with_capacity(bs * max_len);
        for b in 0..bs {
            let idx = (s * bs + b) % val_ds.len();
            let (chw, toks) = val_ds.get_sample(idx, false)?;
            img_buf.extend_from_slice(&chw);
            tok_buf.extend_from_slice(toks);
        }
        let x0 = Tensor::from_vec(img_buf, (bs, 3, sz, sz), dev).map_err(|e| e.to_string())?;
        let tokens = Tensor::from_vec(tok_buf, (bs, max_len), dev).map_err(|e| e.to_string())?;
        let noise = Tensor::randn(0.0f32, 1.0f32, x0.shape(), dev).map_err(|e| e.to_string())?;
        let t_vals: Vec<f32> = (0..bs)
            .map(|_| rng.random_range(0.05f32..0.95f32))
            .collect();
        let t_1d = Tensor::from_vec(t_vals, bs, dev).map_err(|e| e.to_string())?;
        let t_4d = t_1d.reshape((bs, 1, 1, 1)).map_err(|e| e.to_string())?;
        let x_t = (x0
            .broadcast_mul(&(1.0 - &t_4d).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?
            + noise.broadcast_mul(&t_4d).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
        let v_target = (&noise - &x0).map_err(|e| e.to_string())?;
        let text_ctx = model.encode_text(&tokens).map_err(|e| e.to_string())?;
        let v_pred = model
            .forward_velocity(&x_t, &t_1d, &text_ctx)
            .map_err(|e| e.to_string())?;
        let loss = (v_pred - v_target)
            .and_then(|d| d.sqr())
            .and_then(|sq| sq.mean_all())
            .and_then(|m| m.to_scalar::<f32>())
            .map_err(|e| e.to_string())?;
        total += loss;
    }
    Ok(total / eval_steps as f32)
}

#[allow(clippy::too_many_arguments)]
fn sample_with_model<F>(
    model: &ZigmaFlowDiT,
    cfg: &ScratchDitConfig,
    encode_fn: &F,
    prompt: &str,
    negative_prompt: &str,
    sample_steps: usize,
    cfg_scale: f64,
    seed: u64,
    dev: &Device,
    out_png: &Path,
) -> Result<(), String>
where
    F: Fn(&str) -> Vec<u32>,
{
    let sz = cfg.image_size;
    let max_len = cfg.max_text_len;
    let cond_ids = encode_caption_padded(prompt, max_len, encode_fn);
    let uncond_ids = encode_caption_padded(negative_prompt, max_len, encode_fn);
    let cond_t = Tensor::from_vec(cond_ids, (1, max_len), dev).map_err(|e| e.to_string())?;
    let uncond_t = Tensor::from_vec(uncond_ids, (1, max_len), dev).map_err(|e| e.to_string())?;
    let cond_ctx = model
        .encode_text(&cond_t)
        .map_err(|e| e.to_string())?
        .detach();
    let uncond_ctx = model
        .encode_text(&uncond_t)
        .map_err(|e| e.to_string())?
        .detach();

    let mut rng = StdRng::seed_from_u64(seed);
    let mut x_vec = Vec::with_capacity(3 * sz * sz);
    for _ in 0..(3 * sz * sz) {
        let u1: f32 = rng.random_range(1e-6f32..1.0f32);
        let u2: f32 = rng.random_range(0.0f32..std::f32::consts::TAU);
        x_vec.push((-2.0 * u1.ln()).sqrt() * u2.cos());
    }
    let mut x = Tensor::from_vec(x_vec, (1, 3, sz, sz), dev).map_err(|e| e.to_string())?;

    let steps = sample_steps.max(1);
    let dt = 1.0 / steps as f64;
    for i in 0..steps {
        let t_val = 1.0f32 - (i as f32 / steps as f32);
        let t_tensor = Tensor::from_vec(vec![t_val], 1, dev).map_err(|e| e.to_string())?;
        let v_cond = model
            .forward_velocity(&x, &t_tensor, &cond_ctx)
            .map_err(|e| e.to_string())?
            .detach();
        let v = if (cfg_scale - 1.0).abs() > 1e-4 {
            let v_uncond = model
                .forward_velocity(&x, &t_tensor, &uncond_ctx)
                .map_err(|e| e.to_string())?
                .detach();
            (&v_uncond
                + ((&v_cond - &v_uncond).map_err(|e| e.to_string())? * cfg_scale)
                    .map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?
            .detach()
        } else {
            v_cond
        };
        x = (x - (v * dt).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?
            .detach();
    }

    let chw = x
        .flatten_all()
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| e.to_string())?;
    save_chw_png(&chw, sz, out_png)
}

/// Generates an image from a saved from-scratch `ZigmaFlowDiT` checkpoint directory.
#[allow(clippy::too_many_arguments)]
pub fn generate_scratch_dit<F>(
    checkpoint_dir: &Path,
    encode_fn: F,
    prompt: &str,
    negative_prompt: &str,
    sample_steps: usize,
    cfg_scale: f64,
    seed: u64,
    out_png: &Path,
    prefer_metal: bool,
) -> Result<(), String>
where
    F: Fn(&str) -> Vec<u32>,
{
    let cfg_raw = std::fs::read_to_string(checkpoint_dir.join("config.json"))
        .map_err(|e| format!("Failed to read config.json: {e}"))?;
    let cfg: ScratchDitConfig =
        serde_json::from_str(&cfg_raw).map_err(|e| format!("Failed to parse config.json: {e}"))?;
    cfg.validate()?;

    let dev = select_compute_device(prefer_metal);
    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
    let model = ZigmaFlowDiT::new(cfg.clone(), vb)?;
    let weights_path = checkpoint_dir.join("model.safetensors");
    varmap
        .load(&weights_path)
        .map_err(|e| format!("Failed to load {}: {e}", weights_path.display()))?;

    sample_with_model(
        &model,
        &cfg,
        &encode_fn,
        prompt,
        negative_prompt,
        sample_steps,
        cfg_scale,
        seed,
        &dev,
        out_png,
    )
}

fn append_scratch_metrics_line(
    step: usize,
    max_steps: usize,
    train_loss: f32,
    val_loss: Option<f32>,
    step_time_ms: f64,
    learning_rate: f64,
    gradient_norm: f64,
) {
    use std::io::Write;
    let dir = Path::new(".zigma/runs");
    let _ = std::fs::create_dir_all(dir);
    let path = dir.join(format!("scratch_dit_{}.metrics.jsonl", std::process::id()));
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);
    let line = serde_json::json!({
        "step": step,
        "max_steps": max_steps,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "step_time_ms": step_time_ms,
        "learning_rate": learning_rate,
        "gradient_norm": gradient_norm,
        "timestamp_unix_ms": ts,
    });
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = writeln!(f, "{line}");
    }
}

fn cosine_lr(step: usize, total_steps: usize, warmup_steps: usize, peak_lr: f64) -> f64 {
    let min_lr = peak_lr * 0.1;
    if warmup_steps > 0 && step <= warmup_steps {
        return peak_lr * (step as f64 / warmup_steps as f64);
    }
    let decay_steps = total_steps.saturating_sub(warmup_steps).max(1);
    let progress =
        ((step.saturating_sub(warmup_steps)) as f64 / decay_steps as f64).clamp(0.0, 1.0);
    let cos_val = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    min_lr + (peak_lr - min_lr) * cos_val
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistributedScratchDitMode {
    Pipeline { split_layer: usize },
    DataParallel,
}

pub fn select_worker_compute_device() -> Device {
    #[cfg(feature = "cuda")]
    if let Ok(dev) = Device::new_cuda(0) {
        return dev;
    }
    if let Ok(dev) = Device::new_metal(0) {
        return dev;
    }
    Device::Cpu
}

fn is_stage2_var(name: &str, split_layer: usize) -> bool {
    if name.starts_with("final_") || name.starts_with("patch_out.") || name.starts_with("refine_") {
        return true;
    }
    if let Some(rest) = name.strip_prefix("dit_blk_") {
        if let Some((idx_str, _)) = rest.split_once('.') {
            if let Ok(idx) = idx_str.parse::<usize>() {
                return idx >= split_layer;
            }
        }
    }
    false
}

fn encode_grad_map(grads: &HashMap<String, Tensor>) -> Result<Vec<u8>, String> {
    let mut names: Vec<&String> = grads.keys().collect();
    names.sort();
    let mut out = Vec::new();
    out.extend_from_slice(&(names.len() as u32).to_le_bytes());
    for name in names {
        let t = &grads[name];
        let flat = t
            .to_dtype(DType::F32)
            .and_then(|x| x.flatten_all())
            .and_then(|x| x.to_vec1::<f32>())
            .map_err(|e| format!("Failed to serialize grad {name}: {e}"))?;
        let nb = name.as_bytes();
        out.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(&(flat.len() as u32).to_le_bytes());
        for v in flat {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok(out)
}

fn decode_grad_map(
    bytes: &[u8],
    vars: &[(String, Var)],
    dev: &Device,
) -> Result<HashMap<String, Tensor>, String> {
    if bytes.len() < 4 {
        return Err("Empty grad buffer".into());
    }
    let shape_map: HashMap<&str, candle::Shape> = vars
        .iter()
        .map(|(n, v)| (n.as_str(), v.shape().clone()))
        .collect();
    let mut pos = 0usize;
    let count = u32::from_le_bytes(
        bytes[pos..pos + 4]
            .try_into()
            .map_err(|_| "Truncated grad count".to_string())?,
    ) as usize;
    pos += 4;
    let mut out = HashMap::with_capacity(count);
    for _ in 0..count {
        if pos + 4 > bytes.len() {
            return Err("Truncated grad name len".into());
        }
        let nlen = u32::from_le_bytes(
            bytes[pos..pos + 4]
                .try_into()
                .map_err(|_| "Truncated grad name len".to_string())?,
        ) as usize;
        pos += 4;
        if pos + nlen + 4 > bytes.len() {
            return Err("Truncated grad header".into());
        }
        let name = std::str::from_utf8(&bytes[pos..pos + nlen])
            .map_err(|e| format!("Invalid grad UTF-8: {e}"))?
            .to_string();
        pos += nlen;
        let vlen = u32::from_le_bytes(
            bytes[pos..pos + 4]
                .try_into()
                .map_err(|_| "Truncated grad vec len".to_string())?,
        ) as usize;
        pos += 4;
        let byte_len = vlen.saturating_mul(4);
        if pos + byte_len > bytes.len() {
            return Err("Truncated grad payload".into());
        }
        let mut vals = Vec::with_capacity(vlen);
        for chunk in bytes[pos..pos + byte_len].as_chunks::<4>().0 {
            vals.push(f32::from_le_bytes(*chunk));
        }
        pos += byte_len;
        if let Some(shape) = shape_map.get(name.as_str()) {
            let t = Tensor::from_vec(vals, shape.clone(), dev).map_err(|e| e.to_string())?;
            out.insert(name, t);
        }
    }
    Ok(out)
}

fn export_varmap_safetensors_bytes(varmap: &VarMap) -> Result<Vec<u8>, String> {
    let tmp = std::env::temp_dir().join(format!(
        "zigma_scratch_export_{}_{}.safetensors",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    varmap
        .save(&tmp)
        .map_err(|e| format!("Failed to save temporary safetensors: {e}"))?;
    let bytes =
        std::fs::read(&tmp).map_err(|e| format!("Failed to read temporary safetensors: {e}"))?;
    let _ = std::fs::remove_file(&tmp);
    Ok(bytes)
}

fn load_safetensors_bytes_into_varmap(
    varmap: &VarMap,
    bytes: &[u8],
    filter_stage2: Option<usize>,
    dev: &Device,
) -> Result<(), String> {
    if bytes.is_empty() {
        return Ok(());
    }
    let loaded = candle::safetensors::load_buffer(bytes, dev).map_err(|e| e.to_string())?;
    let data = varmap
        .data()
        .lock()
        .map_err(|_| "VarMap mutex poisoned".to_string())?;
    for (k, var) in data.iter() {
        if let Some(split) = filter_stage2 {
            if !is_stage2_var(k, split) {
                continue;
            }
        }
        if let Some(src) = loaded.get(k) {
            var.set(&src.to_dtype(DType::F32).map_err(|e| e.to_string())?)
                .map_err(|e| format!("Failed setting {k}: {e}"))?;
        }
    }
    Ok(())
}

/// Worker-side stateful session for distributed Pipeline or Data-Parallel Scratch DiT training.
type WorkerScratchStageOutput = (f32, f32, Vec<f32>, Vec<f32>, Vec<f32>);
type ScratchSampledBatch = (Vec<f32>, Vec<u32>, Vec<f32>, Vec<f32>);

pub struct WorkerScratchDitSession {
    pub cfg: ScratchDitConfig,
    pub mode: String,
    pub split_layer: usize,
    varmap: VarMap,
    model: ZigmaFlowDiT,
    vars: Vec<(String, Var)>,
    optimizer: LoraAdamW,
    device: Device,
    pending_grads: HashMap<String, Tensor>,
    accum_count: usize,
}

impl WorkerScratchDitSession {
    pub fn init(
        cfg: ScratchDitConfig,
        mode: String,
        split_layer: usize,
        initial_weights_safetensors: &[u8],
    ) -> Result<(Self, String, usize), String> {
        cfg.validate()?;
        let dev = select_worker_compute_device();
        let dev_label = format!("{dev:?}");
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let model = ZigmaFlowDiT::new(cfg.clone(), vb)?;
        if !initial_weights_safetensors.is_empty() {
            load_safetensors_bytes_into_varmap(&varmap, initial_weights_safetensors, None, &dev)?;
        }
        let all_vars = varmap_vars(&varmap)?;
        let vars: Vec<(String, Var)> = if mode == "pipeline" {
            all_vars
                .into_iter()
                .filter(|(n, _)| is_stage2_var(n, split_layer))
                .collect()
        } else {
            all_vars
        };
        let param_count: usize = vars.iter().map(|(_, v)| v.elem_count()).sum();
        let optimizer = LoraAdamW::new(vars.clone())?;
        Ok((
            Self {
                cfg,
                mode,
                split_layer,
                varmap,
                model,
                vars,
                optimizer,
                device: dev,
                pending_grads: HashMap::new(),
                accum_count: 0,
            },
            dev_label,
            param_count,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_pipeline(
        &mut self,
        bs: usize,
        num_patches: usize,
        text_len: usize,
        hidden_f32: Vec<f32>,
        t_cond_f32: Vec<f32>,
        text_ctx_f32: Vec<f32>,
        v_target_f32: Vec<f32>,
        lr: f64,
        grad_clip: f64,
        accumulate_only: bool,
    ) -> Result<WorkerScratchStageOutput, String> {
        let dim = self.cfg.dim;
        let sz = self.cfg.image_size;
        let h_var = Var::from_slice(&hidden_f32, (bs, num_patches, dim), &self.device)
            .map_err(|e| e.to_string())?;
        let t_var =
            Var::from_slice(&t_cond_f32, (bs, dim), &self.device).map_err(|e| e.to_string())?;
        let txt_var = Var::from_slice(&text_ctx_f32, (bs, text_len, dim), &self.device)
            .map_err(|e| e.to_string())?;
        let v_target = Tensor::from_vec(v_target_f32, (bs, 3, sz, sz), &self.device)
            .map_err(|e| e.to_string())?;

        let v_pred = self
            .model
            .forward_stage2(
                h_var.as_tensor(),
                t_var.as_tensor(),
                txt_var.as_tensor(),
                self.split_layer,
            )
            .map_err(|e| e.to_string())?;
        let loss = (v_pred - v_target)
            .and_then(|d| d.sqr())
            .and_then(|s| s.mean_all())
            .map_err(|e| e.to_string())?;
        let loss_val = loss.to_scalar::<f32>().map_err(|e| e.to_string())?;
        let grads = loss.backward().map_err(|e| e.to_string())?;

        let g_h = grads
            .get(&h_var)
            .ok_or_else(|| "Missing grad for hidden".to_string())?
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| e.to_string())?;
        let g_t = grads
            .get(&t_var)
            .ok_or_else(|| "Missing grad for t_cond".to_string())?
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| e.to_string())?;
        let g_txt = grads
            .get(&txt_var)
            .ok_or_else(|| "Missing grad for text_ctx".to_string())?
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| e.to_string())?;

        for (name, var) in &self.vars {
            if let Some(g) = grads.get(var) {
                if let Some(prev) = self.pending_grads.get_mut(name) {
                    *prev = (&*prev + g).map_err(|e| e.to_string())?;
                } else {
                    self.pending_grads.insert(name.clone(), g.clone());
                }
            }
        }
        self.accum_count += 1;

        if accumulate_only {
            return Ok((loss_val, 0.0, g_h, g_t, g_txt));
        }

        let count = self.accum_count.max(1) as f64;
        let mut gmap = std::mem::take(&mut self.pending_grads);
        self.accum_count = 0;
        if count > 1.0 {
            let scale = 1.0 / count;
            for g in gmap.values_mut() {
                *g = (&*g * scale).map_err(|e| e.to_string())?;
            }
        }
        let gnorm = self
            .optimizer
            .step_with_accumulated_grads(&gmap, lr, grad_clip)?;
        Ok((loss_val, gnorm as f32, g_h, g_t, g_txt))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_data_parallel(
        &mut self,
        bs: usize,
        x_t_f32: Vec<f32>,
        t_vals_f32: Vec<f32>,
        tokens_u32: Vec<u32>,
        v_target_f32: Vec<f32>,
        apply_averaged_grads: bool,
        averaged_grads_bin: &[u8],
        lr: f64,
        grad_clip: f64,
    ) -> Result<(f32, f32, Vec<u8>), String> {
        if apply_averaged_grads {
            let gmap = decode_grad_map(averaged_grads_bin, &self.vars, &self.device)?;
            let gnorm = self
                .optimizer
                .step_with_accumulated_grads(&gmap, lr, grad_clip)?;
            return Ok((0.0, gnorm as f32, Vec::new()));
        }
        let sz = self.cfg.image_size;
        let max_len = self.cfg.max_text_len;
        let x_t =
            Tensor::from_vec(x_t_f32, (bs, 3, sz, sz), &self.device).map_err(|e| e.to_string())?;
        let t_1d = Tensor::from_vec(t_vals_f32, bs, &self.device).map_err(|e| e.to_string())?;
        let tokens =
            Tensor::from_vec(tokens_u32, (bs, max_len), &self.device).map_err(|e| e.to_string())?;
        let v_target = Tensor::from_vec(v_target_f32, (bs, 3, sz, sz), &self.device)
            .map_err(|e| e.to_string())?;

        let text_ctx = self.model.encode_text(&tokens).map_err(|e| e.to_string())?;
        let v_pred = self
            .model
            .forward_velocity(&x_t, &t_1d, &text_ctx)
            .map_err(|e| e.to_string())?;
        let loss = (v_pred - v_target)
            .and_then(|d| d.sqr())
            .and_then(|s| s.mean_all())
            .map_err(|e| e.to_string())?;
        let loss_val = loss.to_scalar::<f32>().map_err(|e| e.to_string())?;
        let grads = loss.backward().map_err(|e| e.to_string())?;

        let mut gmap = HashMap::with_capacity(self.vars.len());
        for (name, var) in &self.vars {
            if let Some(g) = grads.get(var) {
                gmap.insert(name.clone(), g.clone());
            }
        }
        let bytes = encode_grad_map(&gmap)?;
        Ok((loss_val, 0.0, bytes))
    }

    pub fn export_safetensors_bytes(&self) -> Result<Vec<u8>, String> {
        export_varmap_safetensors_bytes(&self.varmap)
    }
}

/// Trains `ZigmaFlowDiT` across Coordinator (Mac) and Worker (Arch CUDA) in Pipeline or Data-Parallel mode.
pub async fn train_scratch_dit_distributed<F>(
    params: &ScratchDitTrainParams,
    dist_mode: DistributedScratchDitMode,
    worker_endpoint: &str,
    encode_fn: F,
    cancel_flag: Option<&Arc<AtomicBool>>,
) -> Result<ScratchDitTrainReport, String>
where
    F: Fn(&str) -> Vec<u32>,
{
    use crate::training::distributed::DistributedCoordinatorClient;
    use crate::zgeneration::{
        ExportScratchDitWeightsRequest, InitScratchDitRequest, ScratchDitDataParallelStepRequest,
        ScratchDitPipelineStepRequest,
    };

    params.config.validate()?;
    let sz = params.config.image_size;
    let max_len = params.config.max_text_len;
    let train_pairs = load_image_caption_pairs(&params.data_dir)?;
    let train_ds = CachedScratchDataset::new(train_pairs, sz, max_len, &encode_fn)?;
    let val_ds = match params.val_dir.as_deref() {
        Some(vd) => Some(CachedScratchDataset::new(
            load_image_caption_pairs(vd)?,
            sz,
            max_len,
            &encode_fn,
        )?),
        None => None,
    };

    let dev = select_compute_device(params.prefer_metal);
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
    let model = ZigmaFlowDiT::new(params.config.clone(), vb)?;
    if let Some(ref ws_dir) = params.warm_start {
        let weights = ws_dir.join("model.safetensors");
        let bytes = std::fs::read(&weights)
            .map_err(|e| format!("Failed to read {}: {e}", weights.display()))?;
        load_safetensors_bytes_into_varmap(&varmap, &bytes, None, &dev)?;
    }

    let initial_bytes = export_varmap_safetensors_bytes(&varmap)?;
    let (mode_str, split_layer) = match dist_mode {
        DistributedScratchDitMode::Pipeline { split_layer } => {
            ("pipeline".to_string(), split_layer)
        }
        DistributedScratchDitMode::DataParallel => ("data_parallel".to_string(), 0),
    };

    let mut client = DistributedCoordinatorClient::connect(worker_endpoint)
        .await
        .map_err(|e| format!("Worker connect failed: {e}"))?;
    let init_resp = client
        .init_scratch_dit(InitScratchDitRequest {
            mode: mode_str.clone(),
            image_size: params.config.image_size as u32,
            patch_size: params.config.patch_size as u32,
            dim: params.config.dim as u32,
            layers: params.config.layers as u32,
            heads: params.config.heads as u32,
            vocab_size: params.config.vocab_size as u32,
            max_text_len: params.config.max_text_len as u32,
            text_layers: params.config.text_layers as u32,
            split_layer: split_layer as u32,
            seed: params.seed,
            initial_weights_safetensors: initial_bytes,
        })
        .await
        .map_err(|e| format!("InitScratchDit failed: {e}"))?;

    let all_vars = varmap_vars(&varmap)?;
    let local_vars: Vec<(String, Var)> = match dist_mode {
        DistributedScratchDitMode::Pipeline { split_layer } => all_vars
            .iter()
            .filter(|(n, _)| !is_stage2_var(n, split_layer))
            .cloned()
            .collect(),
        DistributedScratchDitMode::DataParallel => all_vars.clone(),
    };
    let mut optimizer = LoraAdamW::new(local_vars.clone())?;
    let mut rng = StdRng::seed_from_u64(params.seed);

    println!("================================================================================");
    println!("         ZIGMA DISTRIBUTED FROM-SCRATCH FLOW-MATCHING DiT TRAINER             ");
    println!("================================================================================");
    println!(
        "Mode:           {} | Coordinator: {:?} | Worker: {} ({})",
        mode_str, dev, worker_endpoint, init_resp.device_label
    );

    let mut final_loss = 0.0f32;
    let mut best_val_loss: Option<f32> = None;
    let warmup = (params.steps / 10).clamp(5, 200);
    let bs = params.batch_size.max(1);
    let num_patches = params.config.num_patches();
    let dim = params.config.dim;

    for step in 1..=params.steps {
        if cancel_flag.is_some_and(|c| c.load(Ordering::Relaxed)) {
            break;
        }
        let t0 = Instant::now();
        let lr = cosine_lr(step, params.steps, warmup, params.learning_rate);

        let sample_batch = |rng: &mut StdRng,
                            sub_bs: usize|
         -> Result<ScratchSampledBatch, String> {
            let mut img_buf = Vec::with_capacity(sub_bs * 3 * sz * sz);
            let mut tok_buf = Vec::with_capacity(sub_bs * max_len);
            for _ in 0..sub_bs {
                let idx = rng.random_range(0..train_ds.len());
                let drop_cap = rng.random::<f64>() < params.caption_dropout;
                let (chw, toks) = train_ds.get_sample(idx, drop_cap)?;
                img_buf.extend_from_slice(&chw);
                tok_buf.extend_from_slice(toks);
            }
            let x0 =
                Tensor::from_vec(img_buf, (sub_bs, 3, sz, sz), &dev).map_err(|e| e.to_string())?;
            let noise =
                Tensor::randn(0.0f32, 1.0f32, x0.shape(), &dev).map_err(|e| e.to_string())?;
            let t_vals: Vec<f32> = (0..sub_bs)
                .map(|_| rng.random_range(0.001f32..0.999f32))
                .collect();
            let t_1d = Tensor::from_vec(t_vals.clone(), sub_bs, &dev).map_err(|e| e.to_string())?;
            let t_4d = t_1d.reshape((sub_bs, 1, 1, 1)).map_err(|e| e.to_string())?;
            let one_minus_t = (1.0 - &t_4d).map_err(|e| e.to_string())?;
            let x_t = (x0.broadcast_mul(&one_minus_t).map_err(|e| e.to_string())?
                + noise.broadcast_mul(&t_4d).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
            let v_target = (&noise - &x0).map_err(|e| e.to_string())?;
            let x_t_v = x_t
                .flatten_all()
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| e.to_string())?;
            let v_tgt_v = v_target
                .flatten_all()
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| e.to_string())?;
            Ok((x_t_v, tok_buf, t_vals, v_tgt_v))
        };

        let run_stage1 = |sub_bs: usize,
                          x_t_v: Vec<f32>,
                          tok_buf: Vec<u32>,
                          t_vals: Vec<f32>|
         -> Result<(Tensor, Tensor, Tensor), String> {
            let x_t =
                Tensor::from_vec(x_t_v, (sub_bs, 3, sz, sz), &dev).map_err(|e| e.to_string())?;
            let tokens =
                Tensor::from_vec(tok_buf, (sub_bs, max_len), &dev).map_err(|e| e.to_string())?;
            let t_1d = Tensor::from_vec(t_vals, sub_bs, &dev).map_err(|e| e.to_string())?;
            let text_ctx = model.encode_text(&tokens).map_err(|e| e.to_string())?;
            let (h_split, t_cond) = model
                .forward_stage1(&x_t, &t_1d, &text_ctx, split_layer)
                .map_err(|e| e.to_string())?;
            Ok((text_ctx, h_split, t_cond))
        };

        let build_pipe_req = |sub_bs: usize,
                              text_ctx: &Tensor,
                              h_split: &Tensor,
                              t_cond: &Tensor,
                              v_tgt_v: &[f32],
                              accumulate_only: bool|
         -> Result<ScratchDitPipelineStepRequest, String> {
            let h_vec = h_split
                .flatten_all()
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| e.to_string())?;
            let t_vec = t_cond
                .flatten_all()
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| e.to_string())?;
            let txt_vec = text_ctx
                .flatten_all()
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| e.to_string())?;
            Ok(ScratchDitPipelineStepRequest {
                batch_size: sub_bs as u32,
                num_patches: num_patches as u32,
                text_len: max_len as u32,
                hidden_f32: Vec::new(),
                t_cond_f32: Vec::new(),
                text_ctx_f32: Vec::new(),
                v_target_f32: Vec::new(),
                lr,
                grad_clip: params.grad_clip,
                accumulate_only,
                hidden_f16: encode_f16_bytes(&h_vec),
                t_cond_f16: encode_f16_bytes(&t_vec),
                text_ctx_f16: encode_f16_bytes(&txt_vec),
                v_target_f16: encode_f16_bytes(v_tgt_v),
            })
        };

        let decode_pipe_grads = |sub_bs: usize,
                                 resp: &crate::zgeneration::ScratchDitPipelineStepResponse|
         -> Result<(Tensor, Tensor, Tensor), String> {
            let gh_vec = if !resp.grad_hidden_f16.is_empty() {
                decode_f16_bytes(&resp.grad_hidden_f16)?
            } else {
                resp.grad_hidden_f32.clone()
            };
            let gt_vec = if !resp.grad_t_cond_f16.is_empty() {
                decode_f16_bytes(&resp.grad_t_cond_f16)?
            } else {
                resp.grad_t_cond_f32.clone()
            };
            let gtxt_vec = if !resp.grad_text_ctx_f16.is_empty() {
                decode_f16_bytes(&resp.grad_text_ctx_f16)?
            } else {
                resp.grad_text_ctx_f32.clone()
            };
            let gh = Tensor::from_vec(gh_vec, (sub_bs, num_patches, dim), &dev)
                .map_err(|e| e.to_string())?;
            let gt = Tensor::from_vec(gt_vec, (sub_bs, dim), &dev).map_err(|e| e.to_string())?;
            let gtxt = Tensor::from_vec(gtxt_vec, (sub_bs, max_len, dim), &dev)
                .map_err(|e| e.to_string())?;
            Ok((gh, gt, gtxt))
        };

        let grad_norm = match dist_mode {
            DistributedScratchDitMode::Pipeline { .. } => {
                if bs >= 2 {
                    let bs0 = bs / 2;
                    let bs1 = bs - bs0;
                    let (x0_v, tok0, t0_v, v_tgt0) = sample_batch(&mut rng, bs0)?;
                    let (x1_v, tok1, t1_v, v_tgt1) = sample_batch(&mut rng, bs1)?;

                    // Micro-batch 0 forward on Mac, then dispatch to Arch while Mac computes mb1 forward.
                    let (txt0, h0, tc0) = run_stage1(bs0, x0_v, tok0, t0_v)?;
                    let req0 = build_pipe_req(bs0, &txt0, &h0, &tc0, &v_tgt0, true)?;
                    let mut c0 = client.clone();
                    let rpc0 =
                        tokio::spawn(async move { c0.step_scratch_dit_pipeline(req0).await });

                    let (txt1, h1, tc1) = run_stage1(bs1, x1_v, tok1, t1_v)?;
                    let resp0 = rpc0
                        .await
                        .map_err(|e| format!("StepScratchDitPipeline mb0 join failed: {e}"))?
                        .map_err(|e| format!("StepScratchDitPipeline mb0 failed: {e}"))?;

                    // Dispatch mb1 to Arch while Mac computes mb0 backward.
                    let req1 = build_pipe_req(bs1, &txt1, &h1, &tc1, &v_tgt1, false)?;
                    let mut c1 = client.clone();
                    let rpc1 =
                        tokio::spawn(async move { c1.step_scratch_dit_pipeline(req1).await });

                    let (gh0, gt0, gtxt0) = decode_pipe_grads(bs0, &resp0)?;
                    let surr0 = ((h0 * gh0)
                        .and_then(|t| t.sum_all())
                        .map_err(|e| e.to_string())?
                        + (tc0 * gt0)
                            .and_then(|t| t.sum_all())
                            .map_err(|e| e.to_string())?
                        + (txt0 * gtxt0)
                            .and_then(|t| t.sum_all())
                            .map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
                    let grads0 = surr0.backward().map_err(|e| e.to_string())?;

                    let resp1 = rpc1
                        .await
                        .map_err(|e| format!("StepScratchDitPipeline mb1 join failed: {e}"))?
                        .map_err(|e| format!("StepScratchDitPipeline mb1 failed: {e}"))?;
                    final_loss = 0.5 * (resp0.loss + resp1.loss);

                    let (gh1, gt1, gtxt1) = decode_pipe_grads(bs1, &resp1)?;
                    let surr1 = ((h1 * gh1)
                        .and_then(|t| t.sum_all())
                        .map_err(|e| e.to_string())?
                        + (tc1 * gt1)
                            .and_then(|t| t.sum_all())
                            .map_err(|e| e.to_string())?
                        + (txt1 * gtxt1)
                            .and_then(|t| t.sum_all())
                            .map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
                    let grads1 = surr1.backward().map_err(|e| e.to_string())?;

                    let mut gmap = HashMap::with_capacity(local_vars.len());
                    for (name, var) in &local_vars {
                        match (grads0.get(var), grads1.get(var)) {
                            (Some(g0), Some(g1)) => {
                                let avg = ((g0 + g1).map_err(|e| e.to_string())? * 0.5)
                                    .map_err(|e| e.to_string())?;
                                gmap.insert(name.clone(), avg);
                            }
                            (Some(g), None) | (None, Some(g)) => {
                                gmap.insert(name.clone(), g.clone());
                            }
                            (None, None) => {}
                        }
                    }
                    optimizer.step_with_accumulated_grads(&gmap, lr, params.grad_clip)?
                } else {
                    let (x_t_v, tok_buf, t_vals, v_tgt_v) = sample_batch(&mut rng, bs)?;
                    let (text_ctx, h_split, t_cond) = run_stage1(bs, x_t_v, tok_buf, t_vals)?;
                    let req = build_pipe_req(bs, &text_ctx, &h_split, &t_cond, &v_tgt_v, false)?;
                    let resp = client
                        .step_scratch_dit_pipeline(req)
                        .await
                        .map_err(|e| format!("StepScratchDitPipeline failed: {e}"))?;
                    final_loss = resp.loss;

                    let (gh, gt, gtxt) = decode_pipe_grads(bs, &resp)?;
                    let surrogate = ((h_split * gh)
                        .and_then(|t| t.sum_all())
                        .map_err(|e| e.to_string())?
                        + (t_cond * gt)
                            .and_then(|t| t.sum_all())
                            .map_err(|e| e.to_string())?
                        + (text_ctx * gtxt)
                            .and_then(|t| t.sum_all())
                            .map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
                    let grads = surrogate.backward().map_err(|e| e.to_string())?;
                    let mut gmap = HashMap::with_capacity(local_vars.len());
                    for (name, var) in &local_vars {
                        if let Some(g) = grads.get(var) {
                            gmap.insert(name.clone(), g.clone());
                        }
                    }
                    optimizer.step_with_accumulated_grads(&gmap, lr, params.grad_clip)?
                }
            }
            DistributedScratchDitMode::DataParallel => {
                let (x_t_a, tok_a, t_a, v_tgt_a) = sample_batch(&mut rng, bs)?;
                let (x_t_b, tok_b, t_b, v_tgt_b) = sample_batch(&mut rng, bs)?;

                // Dispatch Arch DataParallel step concurrently with Mac forward+backward.
                let dp_req = ScratchDitDataParallelStepRequest {
                    batch_size: bs as u32,
                    x_t_f32: x_t_b,
                    t_vals_f32: t_b,
                    tokens_u32: tok_b,
                    v_target_f32: v_tgt_b,
                    apply_averaged_grads: false,
                    averaged_grads_bin: Vec::new(),
                    lr,
                    grad_clip: params.grad_clip,
                };
                let mut c_dp = client.clone();
                let rpc_dp =
                    tokio::spawn(async move { c_dp.step_scratch_dit_data_parallel(dp_req).await });

                let x_t =
                    Tensor::from_vec(x_t_a, (bs, 3, sz, sz), &dev).map_err(|e| e.to_string())?;
                let tokens =
                    Tensor::from_vec(tok_a, (bs, max_len), &dev).map_err(|e| e.to_string())?;
                let t_1d = Tensor::from_vec(t_a, bs, &dev).map_err(|e| e.to_string())?;
                let v_target =
                    Tensor::from_vec(v_tgt_a, (bs, 3, sz, sz), &dev).map_err(|e| e.to_string())?;
                let text_ctx = model.encode_text(&tokens).map_err(|e| e.to_string())?;
                let v_pred = model
                    .forward_velocity(&x_t, &t_1d, &text_ctx)
                    .map_err(|e| e.to_string())?;
                let loss_mac = (v_pred - v_target)
                    .and_then(|d| d.sqr())
                    .and_then(|s| s.mean_all())
                    .map_err(|e| e.to_string())?;
                let loss_mac_val = loss_mac.to_scalar::<f32>().map_err(|e| e.to_string())?;
                let grads_mac = loss_mac.backward().map_err(|e| e.to_string())?;

                let worker_resp = rpc_dp
                    .await
                    .map_err(|e| format!("DataParallel worker join failed: {e}"))?
                    .map_err(|e| format!("DataParallel worker step failed: {e}"))?;

                final_loss = 0.5 * (loss_mac_val + worker_resp.loss);
                let worker_grads =
                    decode_grad_map(&worker_resp.worker_grads_bin, &local_vars, &dev)?;
                let mut avg_grads = HashMap::with_capacity(local_vars.len());
                for (name, var) in &local_vars {
                    match (grads_mac.get(var), worker_grads.get(name)) {
                        (Some(gm), Some(gw)) => {
                            let avg = ((gm + gw).map_err(|e| e.to_string())? * 0.5)
                                .map_err(|e| e.to_string())?;
                            avg_grads.insert(name.clone(), avg);
                        }
                        (Some(gm), None) => {
                            avg_grads.insert(name.clone(), gm.clone());
                        }
                        (None, Some(gw)) => {
                            avg_grads.insert(name.clone(), gw.clone());
                        }
                        (None, None) => {}
                    }
                }
                let avg_bytes = encode_grad_map(&avg_grads)?;
                let apply_req = ScratchDitDataParallelStepRequest {
                    batch_size: bs as u32,
                    x_t_f32: Vec::new(),
                    t_vals_f32: Vec::new(),
                    tokens_u32: Vec::new(),
                    v_target_f32: Vec::new(),
                    apply_averaged_grads: true,
                    averaged_grads_bin: avg_bytes,
                    lr,
                    grad_clip: params.grad_clip,
                };
                let mut c_apply = client.clone();
                let rpc_apply =
                    tokio::spawn(
                        async move { c_apply.step_scratch_dit_data_parallel(apply_req).await },
                    );
                let gnorm =
                    optimizer.step_with_accumulated_grads(&avg_grads, lr, params.grad_clip)?;
                let _ = rpc_apply
                    .await
                    .map_err(|e| format!("DataParallel apply join failed: {e}"))?
                    .map_err(|e| format!("DataParallel apply_averaged_grads failed: {e}"))?;
                gnorm
            }
        };

        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if step == 1 || step % 10 == 0 || step == params.steps {
            println!(
                "[DIST SCRATCH DiT ({mode_str}) {step:05}/{}] loss: {final_loss:.4} | {step_ms:.1} ms | lr {lr:.3e} | grad {grad_norm:.4}",
                params.steps
            );
            append_scratch_metrics_line(
                step,
                params.steps,
                final_loss,
                None,
                step_ms,
                lr,
                grad_norm,
            );
        }

        if params.eval_interval > 0 && step % params.eval_interval == 0 {
            if let Some(ref vp) = val_ds {
                if let DistributedScratchDitMode::Pipeline { split_layer } = dist_mode {
                    let exported = client
                        .export_scratch_dit_weights(ExportScratchDitWeightsRequest {})
                        .await
                        .map_err(|e| format!("ExportScratchDitWeights failed: {e}"))?;
                    load_safetensors_bytes_into_varmap(
                        &varmap,
                        &exported.safetensors_bytes,
                        Some(split_layer),
                        &dev,
                    )?;
                }
                let vloss = eval_scratch_dit(
                    &model,
                    vp,
                    sz,
                    max_len,
                    bs,
                    params.eval_steps.max(1),
                    &dev,
                    &mut rng,
                )?;
                println!("[DIST SCRATCH DiT EVAL step {step:05}] val_loss: {vloss:.4}");
                best_val_loss = Some(best_val_loss.map_or(vloss, |b| b.min(vloss)));
            }
        }

        if params.checkpoint_interval > 0
            && (step % params.checkpoint_interval == 0 || step == params.steps)
        {
            if let DistributedScratchDitMode::Pipeline { split_layer } = dist_mode {
                let exported = client
                    .export_scratch_dit_weights(ExportScratchDitWeightsRequest {})
                    .await
                    .map_err(|e| format!("ExportScratchDitWeights failed: {e}"))?;
                load_safetensors_bytes_into_varmap(
                    &varmap,
                    &exported.safetensors_bytes,
                    Some(split_layer),
                    &dev,
                )?;
            }
            let ckpt_sub = params.checkpoint_dir.join(format!("step_{step:08}"));
            save_scratch_checkpoint(&ckpt_sub, &params.config, &varmap)?;
            let preview_path = ckpt_sub.join("preview.png");
            sample_with_model(
                &model,
                &params.config,
                &encode_fn,
                train_ds.pairs[0].caption.as_str(),
                "",
                24,
                3.0,
                params.seed + step as u64,
                &dev,
                &preview_path,
            )?;
            println!(
                "Distributed checkpoint + preview saved: {}",
                ckpt_sub.display()
            );
        }
    }

    let final_ckpt = params
        .checkpoint_dir
        .join(format!("step_{:08}", optimizer.step_count().max(1)));
    if !final_ckpt.join("model.safetensors").is_file() {
        save_scratch_checkpoint(&final_ckpt, &params.config, &varmap)?;
    }
    Ok(ScratchDitTrainReport {
        final_loss,
        best_val_loss,
        final_checkpoint: final_ckpt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_dit_forward_backward_save_and_sample() {
        let cfg = ScratchDitConfig {
            image_size: 16,
            patch_size: 4,
            dim: 32,
            layers: 2,
            heads: 4,
            vocab_size: 64,
            max_text_len: 8,
            text_layers: 1,
        };
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let model = ZigmaFlowDiT::new(cfg.clone(), vb).expect("model init");
        let vars = varmap_vars(&varmap).expect("vars");
        let mut opt = LoraAdamW::new(vars.clone()).expect("adamw");

        let x_t = Tensor::randn(0.0f32, 1.0f32, (2, 3, 16, 16), &dev).expect("x_t");
        let t = Tensor::from_vec(vec![0.25f32, 0.75f32], 2, &dev).expect("t");
        let tok = Tensor::from_vec(vec![1u32; 16], (2, 8), &dev).expect("tok");
        let ctx = model.encode_text(&tok).expect("encode_text");
        let pred = model.forward_velocity(&x_t, &t, &ctx).expect("forward");
        assert_eq!(pred.dims4().expect("dims4"), (2, 3, 16, 16));

        let loss = pred.sqr().expect("sqr").mean_all().expect("mean");
        let loss_val = loss.to_scalar::<f32>().expect("scalar");
        assert!(loss_val.is_finite());

        let grads = loss.backward().expect("backward");
        let mut gmap = HashMap::new();
        for (name, var) in &vars {
            if let Some(g) = grads.get(var) {
                gmap.insert(name.clone(), g.clone());
            }
        }
        let gnorm = opt
            .step_with_accumulated_grads(&gmap, 1e-3, 1.0)
            .expect("opt step");
        assert!(gnorm.is_finite());

        let tmp = std::env::temp_dir().join("zigma_scratch_dit_test");
        let _ = std::fs::remove_dir_all(&tmp);
        save_scratch_checkpoint(&tmp, &cfg, &varmap).expect("save");
        let out_png = tmp.join("sample.png");
        generate_scratch_dit(
            &tmp,
            |s| s.bytes().map(|b| (b as u32 % 63) + 1).collect(),
            "cora portrait",
            "",
            2,
            2.0,
            42,
            &out_png,
            false,
        )
        .expect("generate");
        assert!(out_png.is_file());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn train_scratch_dit_updates_parameters() {
        let tmp = std::env::temp_dir().join(format!(
            "zigma_scratch_dit_train_updates_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let data_dir = tmp.join("data");
        let out_dir = tmp.join("out");
        std::fs::create_dir_all(&data_dir).expect("mkdir data");

        let img = image::RgbImage::from_fn(16, 16, |x, y| {
            image::Rgb([(x * 15) as u8, (y * 15) as u8, 128])
        });
        img.save(data_dir.join("sample.png")).expect("save png");
        std::fs::write(data_dir.join("sample.txt"), "bright gradient").expect("save txt");

        let cfg = ScratchDitConfig {
            image_size: 16,
            patch_size: 4,
            dim: 32,
            layers: 1,
            heads: 4,
            vocab_size: 64,
            max_text_len: 8,
            text_layers: 1,
        };
        let init_dir = tmp.join("init");
        let dev = Device::Cpu;
        let varmap_init = VarMap::new();
        let vb_init = VarBuilder::from_varmap(&varmap_init, DType::F32, &dev);
        let _ = ZigmaFlowDiT::new(cfg.clone(), vb_init).expect("init model");
        save_scratch_checkpoint(&init_dir, &cfg, &varmap_init).expect("save init");
        let before_bytes = std::fs::read(init_dir.join("model.safetensors")).expect("read init");

        let params = ScratchDitTrainParams {
            data_dir,
            val_dir: None,
            checkpoint_dir: out_dir,
            config: cfg,
            steps: 2,
            batch_size: 1,
            learning_rate: 1e-2,
            grad_clip: 1.0,
            caption_dropout: 0.0,
            eval_interval: 0,
            eval_steps: 0,
            checkpoint_interval: 0,
            seed: 7,
            prefer_metal: false,
            warm_start: Some(init_dir),
        };
        let report = train_scratch_dit(
            &params,
            |s| s.bytes().map(|b| (b as u32 % 63) + 1).collect(),
            None,
        )
        .expect("train_scratch_dit");
        assert!(report.final_loss.is_finite());
        let after_bytes =
            std::fs::read(report.final_checkpoint.join("model.safetensors")).expect("read final");
        assert_ne!(
            before_bytes, after_bytes,
            "train_scratch_dit must update model weights (graph must not be detached)"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
