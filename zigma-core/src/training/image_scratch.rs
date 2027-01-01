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
    /// Latent channels (> 0 enables 4x/2x/8x ZigmaConvVAE latent space; 0 = raw pixel space).
    #[serde(default)]
    pub latent_channels: usize,
    /// Spatial downsampling factor of ZigmaConvVAE when `latent_channels > 0`.
    #[serde(default = "default_vae_downsample")]
    pub vae_downsample: usize,
    /// Scale factor applied to VAE latents (`z * latent_scale`) to match unit variance in Flow Matching.
    #[serde(default = "default_latent_scale")]
    pub latent_scale: f32,
}

fn default_text_layers() -> usize {
    2
}

fn default_vae_downsample() -> usize {
    1
}

fn default_latent_scale() -> f32 {
    1.0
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
            latent_channels: 0,
            vae_downsample: 1,
            latent_scale: 1.0,
        }
    }
}

impl ScratchDitConfig {
    pub fn model_channels(&self) -> usize {
        if self.latent_channels > 0 {
            self.latent_channels
        } else {
            3
        }
    }

    pub fn effective_downsample(&self) -> usize {
        if self.latent_channels > 0 {
            self.vae_downsample.max(1)
        } else {
            1
        }
    }

    pub fn feature_size(&self) -> usize {
        self.image_size / self.effective_downsample()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.image_size == 0 || self.patch_size == 0 {
            return Err("image_size and patch_size must be positive".into());
        }
        let ds = self.effective_downsample();
        if self.latent_channels > 0 && (!ds.is_power_of_two() || !(2..=8).contains(&ds)) {
            return Err(format!(
                "vae_downsample must be 2, 4, or 8 when latent_channels > 0 (got {ds})"
            ));
        }
        if !self.image_size.is_multiple_of(ds) {
            return Err(format!(
                "image_size ({}) must be divisible by vae_downsample ({ds})",
                self.image_size
            ));
        }
        let feat = self.feature_size();
        if !feat.is_multiple_of(self.patch_size) {
            return Err(format!(
                "feature_size ({feat}) must be divisible by patch_size ({})",
                self.patch_size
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
        self.feature_size() / self.patch_size
    }

    pub fn num_patches(&self) -> usize {
        let g = self.grid_size();
        g * g
    }

    pub fn patch_dim(&self) -> usize {
        self.patch_size * self.patch_size * self.model_channels()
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

fn group_norm_4d(
    x: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    groups: usize,
) -> candle::Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    let mut g = groups.min(c).max(1);
    while g > 1 && !c.is_multiple_of(g) {
        g -= 1;
    }
    let xg = x.reshape((b, g, (c / g) * h * w))?;
    let mean = xg.mean_keepdim(2)?;
    let centered = xg.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(2)?;
    let inv_std = (var + 1e-5)?.sqrt()?.recip()?;
    let norm = centered.broadcast_mul(&inv_std)?.reshape((b, c, h, w))?;
    let g_4d = gamma.reshape((1, c, 1, 1))?;
    let b_4d = beta.reshape((1, c, 1, 1))?;
    norm.broadcast_mul(&g_4d)?.broadcast_add(&b_4d)
}

fn upsample2x_nearest(x: &Tensor) -> candle::Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    x.reshape((b, c, h, 1, w, 1))?
        .broadcast_as((b, c, h, 2, w, 2))?
        .contiguous()?
        .reshape((b, c, h * 2, w * 2))
}

fn build_2d_sincos_pos_emb(grid_sz: usize, dim: usize, dev: &Device) -> candle::Result<Tensor> {
    let num_patches = grid_sz * grid_sz;
    let half_d = dim / 2;
    let qtr_d = (half_d / 2).max(1);
    let mut data = vec![0.0f32; num_patches * dim];
    for r in 0..grid_sz {
        for c in 0..grid_sz {
            let tok = r * grid_sz + c;
            let row_base = tok * dim;
            for i in 0..qtr_d {
                let freq = 10000.0f64.powf(-(i as f64) / (qtr_d as f64));
                let ay = (r as f64) * freq;
                let ax = (c as f64) * freq;
                if i * 2 + 1 < half_d {
                    data[row_base + i * 2] = (ay.sin() as f32) * 0.1;
                    data[row_base + i * 2 + 1] = (ay.cos() as f32) * 0.1;
                }
                let x_off = half_d + i * 2;
                if x_off + 1 < dim {
                    data[row_base + x_off] = (ax.sin() as f32) * 0.1;
                    data[row_base + x_off + 1] = (ax.cos() as f32) * 0.1;
                }
            }
        }
    }
    Tensor::from_vec(data, (1, num_patches, dim), dev)
}

/// Exact 2D convolution wrapper: avoids `candle-core 0.11.1`'s Metal `Conv2D` backward bug
/// (`metal_backend/mod.rs` ignores its contiguous `kernel_c` copy when `kernel_l` is transposed,
/// corrupting weight gradients whenever `B > 1`). Running `B == 1` slices keeps
/// `grad.transpose(0, 1)` contiguous so Metal matches CPU/CUDA to `1e-6` with zero extra `im2col` RAM.
struct ExactConv2d {
    inner: Conv2d,
}

impl ExactConv2d {
    fn new(
        in_ch: usize,
        out_ch: usize,
        kernel_size: usize,
        cfg: Conv2dConfig,
        vb: VarBuilder,
    ) -> Result<Self, String> {
        let inner = conv2d(in_ch, out_ch, kernel_size, cfg, vb).map_err(|e| e.to_string())?;
        Ok(Self { inner })
    }

    fn forward(&self, x: &Tensor) -> candle::Result<Tensor> {
        if !x.device().is_metal() {
            return self.inner.forward(x);
        }
        let b = x.dim(0)?;
        if b <= 1 {
            return self.inner.forward(x);
        }
        let mut outs = Vec::with_capacity(b);
        for i in 0..b {
            outs.push(self.inner.forward(&x.narrow(0, i, 1)?)?);
        }
        let refs: Vec<&Tensor> = outs.iter().collect();
        Tensor::cat(&refs, 0)
    }
}

struct AeResBlock {
    gn1_w: Tensor,
    gn1_b: Tensor,
    conv1: ExactConv2d,
    gn2_w: Tensor,
    gn2_b: Tensor,
    conv2: ExactConv2d,
    groups: usize,
}

impl AeResBlock {
    fn new(ch: usize, vb: VarBuilder) -> Result<Self, String> {
        let cfg = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        Ok(Self {
            gn1_w: vb
                .get_with_hints(ch, "gn1_w", candle_nn::Init::Const(1.0))
                .map_err(|e| e.to_string())?,
            gn1_b: vb
                .get_with_hints(ch, "gn1_b", candle_nn::Init::Const(0.0))
                .map_err(|e| e.to_string())?,
            conv1: ExactConv2d::new(ch, ch, 3, cfg, vb.pp("conv1"))?,
            gn2_w: vb
                .get_with_hints(ch, "gn2_w", candle_nn::Init::Const(1.0))
                .map_err(|e| e.to_string())?,
            gn2_b: vb
                .get_with_hints(ch, "gn2_b", candle_nn::Init::Const(0.0))
                .map_err(|e| e.to_string())?,
            conv2: ExactConv2d::new(ch, ch, 3, cfg, vb.pp("conv2"))?,
            groups: 8,
        })
    }

    fn forward(&self, x: &Tensor) -> candle::Result<Tensor> {
        let h = group_norm_4d(x, &self.gn1_w, &self.gn1_b, self.groups)?.silu()?;
        let h = self.conv1.forward(&h)?;
        let h = group_norm_4d(&h, &self.gn2_w, &self.gn2_b, self.groups)?.silu()?;
        let h = self.conv2.forward(&h)?;
        x + h
    }
}

/// Inspects `ZigmaConvVAE` architecture directly from the safetensors JSON header
/// (zero tensor deserialization or CPU buffer allocation).
fn infer_vae_arch_from_bytes(bytes: &[u8]) -> (usize, usize, usize) {
    if bytes.len() < 8 {
        return (48, 2, 3);
    }
    let header_len = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]) as usize;
    let Some(header_slice) = bytes.get(8..8usize.saturating_add(header_len)) else {
        return (48, 2, 3);
    };
    let Ok(header_val) = serde_json::from_slice::<serde_json::Value>(header_slice) else {
        return (48, 2, 3);
    };
    let Some(obj) = header_val.as_object() else {
        return (48, 2, 3);
    };
    let shape_dim = |key: &str, dim_idx: usize| -> Option<usize> {
        obj.get(key)?
            .get("shape")?
            .as_array()?
            .get(dim_idx)?
            .as_u64()
            .map(|v| v as usize)
    };
    let base_ch = shape_dim("enc_in.weight", 0).unwrap_or(48);
    let down_k = shape_dim("enc_down_0.weight", 2).unwrap_or(3);
    let extra_mids = (1usize..8)
        .take_while(|i| obj.contains_key(&format!("enc_mid_{i}.conv1.weight")))
        .count();
    (base_ch, 1 + extra_mids, down_k)
}

/// Inspects `ZigmaConvVAE` architecture from a safetensors file by reading only its header.
fn infer_vae_arch_from_path(path: &Path) -> (usize, usize, usize) {
    let Ok(mmap) = (unsafe { candle::safetensors::MmapedSafetensors::new(path) }) else {
        return (48, 2, 3);
    };
    let mut base_ch = 48usize;
    let mut down_k = 3usize;
    let mut mid_indices = std::collections::HashSet::new();
    for (name, view) in mmap.tensors() {
        let shape = view.shape();
        if name == "enc_in.weight" {
            if let Some(&c) = shape.first() {
                base_ch = c;
            }
        } else if name == "enc_down_0.weight" {
            if let Some(&k) = shape.get(2) {
                down_k = k;
            }
        } else if let Some(rest) = name.strip_prefix("enc_mid_") {
            if let Some(num) = rest.strip_suffix(".conv1.weight") {
                if let Ok(idx) = num.parse::<usize>() {
                    mid_indices.insert(idx);
                }
            }
        }
    }
    let extra_mids = (1usize..8)
        .take_while(|i| mid_indices.contains(i))
        .count();
    (base_ch, 1 + extra_mids, down_k)
}

/// Self-contained Convolutional Variational Autoencoder (`2x`/`4x`/`8x` downsample) for latent DiT training & sampling.
pub struct ZigmaConvVAE {
    enc_in: ExactConv2d,
    enc_downs: Vec<(AeResBlock, ExactConv2d)>,
    enc_mids: Vec<AeResBlock>,
    enc_norm_w: Tensor,
    enc_norm_b: Tensor,
    enc_out: ExactConv2d,
    dec_in: ExactConv2d,
    dec_mids: Vec<AeResBlock>,
    dec_ups: Vec<(ExactConv2d, AeResBlock)>,
    dec_norm_w: Tensor,
    dec_norm_b: Tensor,
    dec_out: ExactConv2d,
}

impl ZigmaConvVAE {
    pub fn new(latent_channels: usize, downsample: usize, vb: VarBuilder) -> Result<Self, String> {
        Self::new_with_arch(latent_channels, downsample, 48, 2, 3, vb)
    }

    pub fn new_with_arch(
        latent_channels: usize,
        downsample: usize,
        base_ch: usize,
        mid_blocks: usize,
        down_k: usize,
        vb: VarBuilder,
    ) -> Result<Self, String> {
        let num_stages = match downsample {
            2 => 1,
            4 => 2,
            8 => 3,
            _ => return Err(format!("Unsupported ZigmaConvVAE downsample: {downsample}")),
        };
        let pad1 = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let down_cfg = Conv2dConfig {
            stride: 2,
            padding: 1,
            ..Default::default()
        };
        let ch_cap = (base_ch * 2).min(256);
        let mid_count = mid_blocks.max(1);
        let enc_in = ExactConv2d::new(3, base_ch, 3, pad1, vb.pp("enc_in"))?;
        let mut enc_downs = Vec::with_capacity(num_stages);
        let mut ch = base_ch;
        for i in 0..num_stages {
            let next_ch = (ch * 2).min(ch_cap);
            let res = AeResBlock::new(ch, vb.pp(format!("enc_res_{i}")))?;
            let down = ExactConv2d::new(
                ch,
                next_ch,
                down_k,
                down_cfg,
                vb.pp(format!("enc_down_{i}")),
            )?;
            enc_downs.push((res, down));
            ch = next_ch;
        }
        let mut enc_mids = Vec::with_capacity(mid_count);
        for i in 0..mid_count {
            let scope = if i == 0 {
                "enc_mid".to_string()
            } else {
                format!("enc_mid_{i}")
            };
            enc_mids.push(AeResBlock::new(ch, vb.pp(scope))?);
        }
        let enc_norm_w = vb
            .get_with_hints(ch, "enc_norm_w", candle_nn::Init::Const(1.0))
            .map_err(|e| e.to_string())?;
        let enc_norm_b = vb
            .get_with_hints(ch, "enc_norm_b", candle_nn::Init::Const(0.0))
            .map_err(|e| e.to_string())?;
        let enc_out = ExactConv2d::new(ch, latent_channels * 2, 3, pad1, vb.pp("enc_out"))?;

        let dec_in = ExactConv2d::new(latent_channels, ch, 3, pad1, vb.pp("dec_in"))?;
        let mut dec_mids = Vec::with_capacity(mid_count);
        for i in 0..mid_count {
            let scope = if i == 0 {
                "dec_mid".to_string()
            } else {
                format!("dec_mid_{i}")
            };
            dec_mids.push(AeResBlock::new(ch, vb.pp(scope))?);
        }
        let mut dec_ups = Vec::with_capacity(num_stages);
        for i in 0..num_stages {
            let out_ch = if i + 1 == num_stages { base_ch } else { ch };
            let up_conv = ExactConv2d::new(ch, out_ch, 3, pad1, vb.pp(format!("dec_up_{i}")))?;
            let res = AeResBlock::new(out_ch, vb.pp(format!("dec_res_{i}")))?;
            dec_ups.push((up_conv, res));
            ch = out_ch;
        }
        let dec_norm_w = vb
            .get_with_hints(ch, "dec_norm_w", candle_nn::Init::Const(1.0))
            .map_err(|e| e.to_string())?;
        let dec_norm_b = vb
            .get_with_hints(ch, "dec_norm_b", candle_nn::Init::Const(0.0))
            .map_err(|e| e.to_string())?;
        let dec_out = ExactConv2d::new(ch, 3, 3, pad1, vb.pp("dec_out"))?;

        Ok(Self {
            enc_in,
            enc_downs,
            enc_mids,
            enc_norm_w,
            enc_norm_b,
            enc_out,
            dec_in,
            dec_mids,
            dec_ups,
            dec_norm_w,
            dec_norm_b,
            dec_out,
        })
    }

    pub fn encode_mu_logvar(&self, x: &Tensor) -> candle::Result<(Tensor, Tensor)> {
        let mut h = self.enc_in.forward(x)?;
        for (res, down) in &self.enc_downs {
            h = res.forward(&h)?;
            h = down.forward(&h)?.silu()?;
        }
        for mid in &self.enc_mids {
            h = mid.forward(&h)?;
        }
        h = group_norm_4d(&h, &self.enc_norm_w, &self.enc_norm_b, 8)?.silu()?;
        let stats = self.enc_out.forward(&h)?;
        let chunks = stats.chunk(2, 1)?;
        let logvar = chunks[1].clamp(-10.0f32, 10.0f32)?;
        Ok((chunks[0].clone(), logvar))
    }

    pub fn encode_deterministic(&self, x: &Tensor) -> candle::Result<Tensor> {
        let (mu, _) = self.encode_mu_logvar(x)?;
        Ok(mu)
    }

    pub fn decode(&self, z: &Tensor) -> candle::Result<Tensor> {
        let mut h = self.dec_in.forward(z)?;
        for mid in &self.dec_mids {
            h = mid.forward(&h)?;
        }
        for (up_conv, res) in &self.dec_ups {
            h = upsample2x_nearest(&h)?;
            h = up_conv.forward(&h)?;
            h = res.forward(&h)?;
        }
        h = group_norm_4d(&h, &self.dec_norm_w, &self.dec_norm_b, 8)?.silu()?;
        self.dec_out.forward(&h)
    }
}

/// Self-contained from-scratch Flow-Matching DiT (no SDXL, no external CLIP, no LoRA).
pub struct ZigmaFlowDiT {
    cfg: ScratchDitConfig,
    stem_conv: ExactConv2d,
    patch_in: Linear,
    img_pos_emb: Tensor,
    pos_2d_emb: Tensor,
    t_mlp1: Linear,
    t_mlp2: Linear,
    text_emb: Embedding,
    text_pos_emb: Tensor,
    text_blocks: Vec<TextBlock>,
    dit_blocks: Vec<DitBlock>,
    final_ln: LayerNorm,
    final_ada: Linear,
    patch_out: Linear,
    refine_conv1: ExactConv2d,
    refine_gn1_w: Tensor,
    refine_gn1_b: Tensor,
    refine_conv2: ExactConv2d,
    refine_gn2_w: Tensor,
    refine_gn2_b: Tensor,
    refine_conv3: ExactConv2d,
}

impl ZigmaFlowDiT {
    pub fn new(cfg: ScratchDitConfig, vb: VarBuilder) -> Result<Self, String> {
        cfg.validate()?;
        let dim = cfg.dim;
        let in_ch = cfg.model_channels();
        let patch_dim = cfg.patch_dim();
        let grid_sz = cfg.grid_size();
        let num_patches = cfg.num_patches();
        let heads = cfg.heads;
        let refine_cfg = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };

        let stem_conv = ExactConv2d::new(in_ch, in_ch, 3, refine_cfg, vb.pp("stem_conv"))?;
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
        let pos_2d_emb =
            build_2d_sincos_pos_emb(grid_sz, dim, vb.device()).map_err(|e| e.to_string())?;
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
        let refine_conv1 = ExactConv2d::new(in_ch, 64, 3, refine_cfg, vb.pp("refine_conv1"))?;
        let refine_gn1_w = vb
            .get_with_hints(64, "refine_gn1_w", candle_nn::Init::Const(1.0))
            .map_err(|e| e.to_string())?;
        let refine_gn1_b = vb
            .get_with_hints(64, "refine_gn1_b", candle_nn::Init::Const(0.0))
            .map_err(|e| e.to_string())?;
        let refine_conv2 = ExactConv2d::new(64, 64, 3, refine_cfg, vb.pp("refine_conv2"))?;
        let refine_gn2_w = vb
            .get_with_hints(64, "refine_gn2_w", candle_nn::Init::Const(1.0))
            .map_err(|e| e.to_string())?;
        let refine_gn2_b = vb
            .get_with_hints(64, "refine_gn2_b", candle_nn::Init::Const(0.0))
            .map_err(|e| e.to_string())?;
        let refine_conv3 = ExactConv2d::new(64, in_ch, 3, refine_cfg, vb.pp("refine_conv3"))?;

        Ok(Self {
            cfg,
            stem_conv,
            patch_in,
            img_pos_emb,
            pos_2d_emb,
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
            refine_gn1_w,
            refine_gn1_b,
            refine_conv2,
            refine_gn2_w,
            refine_gn2_b,
            refine_conv3,
        })
    }

    fn unpatchify_and_refine(&self, out_patches: &Tensor, b: usize) -> candle::Result<Tensor> {
        let img = patches_to_image(
            out_patches,
            b,
            self.cfg.model_channels(),
            self.cfg.grid_size(),
            self.cfg.patch_size,
        )?;
        let h = self.refine_conv1.forward(&img)?;
        let h = group_norm_4d(&h, &self.refine_gn1_w, &self.refine_gn1_b, 8)?.silu()?;
        let h = self.refine_conv2.forward(&h)?;
        let h = group_norm_4d(&h, &self.refine_gn2_w, &self.refine_gn2_b, 8)?.silu()?;
        let res = self.refine_conv3.forward(&h)?;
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
        let x_stem = (x_t + &self.stem_conv.forward(x_t)?)?;
        let patches = image_to_patches(&x_stem, self.cfg.patch_size)?;
        let mut h = self.patch_in.forward(&patches)?;
        h = h
            .broadcast_add(&self.pos_2d_emb)?
            .broadcast_add(&self.img_pos_emb)?;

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
        let x_stem = (x_t + &self.stem_conv.forward(x_t)?)?;
        let patches = image_to_patches(&x_stem, self.cfg.patch_size)?;
        let mut h = self.patch_in.forward(&patches)?;
        h = h
            .broadcast_add(&self.pos_2d_emb)?
            .broadcast_add(&self.img_pos_emb)?;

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

fn patches_to_image(
    patches: &Tensor,
    b: usize,
    c: usize,
    g: usize,
    p: usize,
) -> candle::Result<Tensor> {
    patches
        .reshape((b, g, g, p, p, c))?
        .permute((0, 5, 1, 3, 2, 4))?
        .contiguous()?
        .reshape((b, c, g * p, g * p))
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

fn load_and_resize_image_rgb8(path: &Path, size: usize) -> Result<Vec<u8>, String> {
    let img = image::open(path)
        .map_err(|e| format!("Failed to open {}: {e}", path.display()))?
        .resize_to_fill(size as u32, size as u32, FilterType::Triangle)
        .to_rgb8();
    Ok(img.into_raw())
}

fn rgb8_to_chw_f32(raw: &[u8], size: usize) -> Vec<f32> {
    let hw = size * size;
    let mut chw = vec![0.0f32; 3 * hw];
    for i in 0..hw {
        chw[i] = (raw[i * 3] as f32 / 127.5) - 1.0;
        chw[hw + i] = (raw[i * 3 + 1] as f32 / 127.5) - 1.0;
        chw[2 * hw + i] = (raw[i * 3 + 2] as f32 / 127.5) - 1.0;
    }
    chw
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
    cached_images: std::sync::Mutex<(usize, Vec<Option<Vec<u8>>>)>,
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
        let cached_tokens: Vec<Vec<u32>> = pairs
            .iter()
            .map(|sample| encode_caption_padded(&sample.caption, max_len, encode_fn))
            .collect();
        let uncond_tokens = encode_caption_padded("", max_len, encode_fn);
        let slots = vec![None; pairs.len()];
        Ok(Self {
            pairs,
            cached_images: std::sync::Mutex::new((0usize, slots)),
            cached_tokens,
            uncond_tokens,
            image_size,
        })
    }

    fn len(&self) -> usize {
        self.pairs.len()
    }

    fn get_sample(&self, idx: usize, drop_caption: bool) -> Result<(Vec<f32>, &[u32]), String> {
        const MAX_CACHE_BYTES: usize = 512 * 1024 * 1024;
        let cached_raw = {
            let guard = self
                .cached_images
                .lock()
                .map_err(|_| "Image cache mutex poisoned".to_string())?;
            guard.1[idx].clone()
        };
        let raw = match cached_raw {
            Some(buf) => buf,
            None => {
                let decoded =
                    load_and_resize_image_rgb8(&self.pairs[idx].image_path, self.image_size)?;
                if let Ok(mut guard) = self.cached_images.lock() {
                    let next_bytes = guard.0.saturating_add(decoded.len());
                    if guard.1[idx].is_none() && next_bytes <= MAX_CACHE_BYTES {
                        guard.0 = next_bytes;
                        guard.1[idx] = Some(decoded.clone());
                    }
                }
                decoded
            }
        };
        let img = rgb8_to_chw_f32(&raw, self.image_size);
        let toks = if drop_caption {
            self.uncond_tokens.as_slice()
        } else {
            self.cached_tokens[idx].as_slice()
        };
        Ok((img, toks))
    }
}

pub fn encode_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    // Use bfloat16 on the wire: same 2x bandwidth savings as f16 with full f32 exponent range (no 65504 overflow).
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
    }
    out
}

pub fn decode_bf16_bytes(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(2) {
        return Err(format!("Invalid bf16 byte buffer length: {}", bytes.len()));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.as_chunks::<2>().0 {
        out.push(half::bf16::from_le_bytes(*chunk).to_f32());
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
    pub vae_steps: usize,
    pub vae_path: Option<PathBuf>,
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
    vae_varmap: Option<&VarMap>,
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
    if let Some(vv) = vae_varmap {
        let vae_path = dir.join("vae.safetensors");
        vv.save(&vae_path)
            .map_err(|e| format!("Failed to save {}: {e}", vae_path.display()))?;
    }
    Ok(())
}

fn encode_pixels_to_model_space(
    x_rgb: &Tensor,
    vae: Option<&ZigmaConvVAE>,
    latent_scale: f32,
) -> Result<Tensor, String> {
    match vae {
        Some(v) => v
            .encode_deterministic(x_rgb)
            .and_then(|t| t * f64::from(latent_scale.max(1e-3)))
            .map(|t| t.detach())
            .map_err(|e| e.to_string()),
        None => Ok(x_rgb.clone()),
    }
}

fn calibrate_vae_latent_scale(
    vae: &ZigmaConvVAE,
    train_ds: &CachedScratchDataset,
    sz: usize,
    dev: &Device,
) -> Result<f32, String> {
    let n_samples = train_ds.len().min(32);
    if n_samples == 0 {
        return Ok(1.0);
    }
    let bs = 4usize;
    let mut sum_sq = 0.0f64;
    let mut total_elems = 0usize;
    for start in (0..n_samples).step_by(bs) {
        let end = (start + bs).min(n_samples);
        let cur_bs = end - start;
        let mut buf = Vec::with_capacity(cur_bs * 3 * sz * sz);
        for idx in start..end {
            let (chw, _) = train_ds.get_sample(idx, false)?;
            buf.extend_from_slice(&chw);
        }
        let x = Tensor::from_vec(buf, (cur_bs, 3, sz, sz), dev).map_err(|e| e.to_string())?;
        let mu = vae
            .encode_deterministic(&x)
            .map_err(|e| e.to_string())?
            .detach();
        let batch_sq = mu
            .sqr()
            .and_then(|s| s.sum_all())
            .and_then(|t| t.to_scalar::<f32>())
            .map_err(|e| e.to_string())?;
        sum_sq += f64::from(batch_sq);
        total_elems += mu.elem_count();
    }
    let rms = (sum_sq / total_elems.max(1) as f64).sqrt();
    let scale = (1.0 / rms.max(1e-3)).clamp(0.05, 20.0) as f32;
    println!("Calibrated ZigmaConvVAE latent_scale = {scale:.4} (raw_rms={rms:.4})");
    Ok(scale)
}

fn save_vae_preview_sheet(
    vae: &ZigmaConvVAE,
    ds: &CachedScratchDataset,
    sz: usize,
    dev: &Device,
    out_path: &Path,
) -> Result<(), String> {
    let rows = ds.len().min(4);
    if rows == 0 {
        return Ok(());
    }
    let width = sz * 2;
    let hw = sz * sz;
    let mut rgb = Vec::with_capacity(3 * sz * rows * width);
    for r in 0..rows {
        let (orig_chw, _) = ds.get_sample(r, false)?;
        let x0 =
            Tensor::from_vec(orig_chw.clone(), (1, 3, sz, sz), dev).map_err(|e| e.to_string())?;
        let z = vae.encode_deterministic(&x0).map_err(|e| e.to_string())?;
        let rec = vae.decode(&z.detach()).map_err(|e| e.to_string())?;
        let recon_chw = rec
            .detach()
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| e.to_string())?;
        if orig_chw.len() < 3 * hw || recon_chw.len() < 3 * hw {
            return Err("VAE preview buffer smaller than expected".into());
        }
        for y in 0..sz {
            for x in 0..sz {
                let idx = y * sz + x;
                for c in 0..3 {
                    rgb.push(((orig_chw[c * hw + idx] + 1.0) * 127.5).clamp(0.0, 255.0) as u8);
                }
            }
            for x in 0..sz {
                let idx = y * sz + x;
                for c in 0..3 {
                    rgb.push(((recon_chw[c * hw + idx] + 1.0) * 127.5).clamp(0.0, 255.0) as u8);
                }
            }
        }
    }
    let img = RgbImage::from_raw(width as u32, (sz * rows) as u32, rgb)
        .ok_or_else(|| "Failed to build VAE preview sheet".to_string())?;
    if let Some(parent) = out_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    img.save(out_path)
        .map_err(|e| format!("Failed to write {}: {e}", out_path.display()))
}

fn prepare_scratch_vae(
    params: &ScratchDitTrainParams,
    train_ds: &CachedScratchDataset,
    val_ds: Option<&CachedScratchDataset>,
    dev: &Device,
    cancel_flag: Option<&Arc<AtomicBool>>,
) -> Result<Option<(VarMap, ZigmaConvVAE, f32, f32)>, String> {
    if params.config.latent_channels == 0 {
        return Ok(None);
    }
    let ds = params.config.effective_downsample();
    let sz = params.config.image_size;
    let vae_vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vae_vm, DType::F32, dev);

    let existing_vae = params
        .vae_path
        .as_ref()
        .filter(|p| p.is_file())
        .cloned()
        .or_else(|| {
            params
                .warm_start
                .as_ref()
                .map(|ws| ws.join("vae.safetensors"))
                .filter(|p| p.is_file())
        });
    if let Some(ref vp) = existing_vae {
        let bytes =
            std::fs::read(vp).map_err(|e| format!("Failed to read VAE {}: {e}", vp.display()))?;
        let (base_ch, mid_blocks, down_k) = infer_vae_arch_from_bytes(&bytes);
        let vae = ZigmaConvVAE::new_with_arch(
            params.config.latent_channels,
            ds,
            base_ch,
            mid_blocks,
            down_k,
            vb,
        )?;
        load_safetensors_bytes_into_varmap(&vae_vm, &bytes, None, dev)?;
        let scale = calibrate_vae_latent_scale(&vae, train_ds, sz, dev)?;
        println!(
            "Loaded pretrained ZigmaConvVAE ({base_ch}ch, {mid_blocks} mids, k={down_k}) from {}",
            vp.display()
        );
        return Ok(Some((vae_vm, vae, scale, 0.0)));
    }

    let vae = ZigmaConvVAE::new(params.config.latent_channels, ds, vb)?;
    let vae_steps = if params.vae_steps > 0 {
        params.vae_steps
    } else {
        3000
    };
    let vars = varmap_vars(&vae_vm)?;
    let vae_params_m = vars.iter().map(|(_, v)| v.elem_count()).sum::<usize>() as f64 / 1e6;
    let mut opt = LoraAdamW::new(vars.clone())?.with_weight_decay(1e-4);
    let mut rng = StdRng::seed_from_u64(params.seed.wrapping_add(1337));
    let bs = params.batch_size.clamp(4, 8);
    let warmup = (vae_steps / 10).clamp(10, 150);
    std::fs::create_dir_all(&params.checkpoint_dir)
        .map_err(|e| format!("Failed to create {}: {e}", params.checkpoint_dir.display()))?;
    let preview_ds = val_ds.filter(|v| v.len() > 0).unwrap_or(train_ds);
    let saved_vae = params.checkpoint_dir.join("vae.safetensors");
    let preview_path = params.checkpoint_dir.join("vae_recon_preview.png");
    println!(
        "Pre-training ZigmaConvVAE ({ds}x downsample, {}ch latent, {vae_params_m:.2}M params, micro-bs=1 exact Metal conv) for {vae_steps} steps...",
        params.config.latent_channels
    );
    let _ = std::io::Write::flush(&mut std::io::stdout());

    let mut last_loss = 0.0f32;
    let inv_bs = 1.0f64 / (bs as f64);
    for step in 1..=vae_steps {
        if cancel_flag.is_some_and(|c| c.load(Ordering::Relaxed)) {
            break;
        }
        let t0 = Instant::now();
        let mut gmap: HashMap<String, Tensor> = HashMap::with_capacity(vars.len());
        let mut loss_acc = 0.0f32;
        let mut l1_acc = 0.0f32;
        let mut edge_acc = 0.0f32;

        // Accumulate gradients one sample at a time (bs = 1 per backward graph): keeps
        // Metal Conv2D weight gradients contiguous/exact AND keeps peak Unified Memory tiny.
        for _ in 0..bs {
            let idx = rng.random_range(0..train_ds.len());
            let (chw, _) = train_ds.get_sample(idx, false)?;
            let x = Tensor::from_vec(chw, (1, 3, sz, sz), dev).map_err(|e| e.to_string())?;
            let (mu, _) = vae.encode_mu_logvar(&x).map_err(|e| e.to_string())?;
            let eps = Tensor::randn(0.0f32, 0.02f32, mu.shape(), dev).map_err(|e| e.to_string())?;
            let z = (&mu + &eps).map_err(|e| e.to_string())?;
            let recon = vae.decode(&z).map_err(|e| e.to_string())?;

            let diff = (&recon - &x).map_err(|e| e.to_string())?;
            let l1 = diff
                .abs()
                .and_then(|a| a.mean_all())
                .map_err(|e| e.to_string())?;
            let mse = diff
                .sqr()
                .and_then(|s| s.mean_all())
                .map_err(|e| e.to_string())?;
            let dx_diff = (recon.narrow(3, 1, sz - 1).map_err(|e| e.to_string())?
                - recon.narrow(3, 0, sz - 1).map_err(|e| e.to_string())?)
            .and_then(|dr| {
                let dx_x = (x.narrow(3, 1, sz - 1)? - x.narrow(3, 0, sz - 1)?)?;
                (dr - dx_x)?.abs()?.mean_all()
            })
            .map_err(|e| e.to_string())?;
            let dy_diff = (recon.narrow(2, 1, sz - 1).map_err(|e| e.to_string())?
                - recon.narrow(2, 0, sz - 1).map_err(|e| e.to_string())?)
            .and_then(|dr| {
                let dy_x = (x.narrow(2, 1, sz - 1)? - x.narrow(2, 0, sz - 1)?)?;
                (dr - dy_x)?.abs()?.mean_all()
            })
            .map_err(|e| e.to_string())?;
            let edge = ((dx_diff + dy_diff).map_err(|e| e.to_string())? * 0.5)
                .map_err(|e| e.to_string())?;
            let reg = mu
                .sqr()
                .and_then(|s| s.mean_all())
                .map_err(|e| e.to_string())?;

            l1_acc += l1.to_scalar::<f32>().map_err(|e| e.to_string())?;
            edge_acc += edge.to_scalar::<f32>().map_err(|e| e.to_string())?;
            let mse_w = (mse * 0.5).map_err(|e| e.to_string())?;
            let edge_w = (edge * 0.5).map_err(|e| e.to_string())?;
            let reg_w = (reg * 1e-3).map_err(|e| e.to_string())?;
            let loss = (((l1 + mse_w).map_err(|e| e.to_string())? + edge_w)
                .map_err(|e| e.to_string())?
                + reg_w)
                .map_err(|e| e.to_string())?;
            loss_acc += loss.to_scalar::<f32>().map_err(|e| e.to_string())?;
            let scaled_loss = (&loss * inv_bs).map_err(|e| e.to_string())?;
            let grads = scaled_loss.backward().map_err(|e| e.to_string())?;
            for (name, var) in &vars {
                if let Some(g) = grads.get(var) {
                    let gd = g.detach();
                    match gmap.get(name) {
                        Some(prev) => {
                            gmap.insert(
                                name.clone(),
                                (prev + &gd).map_err(|e| e.to_string())?.detach(),
                            );
                        }
                        None => {
                            gmap.insert(name.clone(), gd);
                        }
                    }
                }
            }
        }

        let loss_val = loss_acc / (bs as f32);
        let l1_val = l1_acc / (bs as f32);
        let edge_val = edge_acc / (bs as f32);
        last_loss = loss_val;
        let lr = cosine_lr(step, vae_steps, warmup, 1.5e-3);
        let gnorm = opt.step_with_accumulated_grads(&gmap, lr, 2.0)?;
        if step == 1 || step % 20 == 0 || step == vae_steps {
            println!(
                "[SCRATCH VAE {step:05}/{vae_steps}] loss: {loss_val:.4} (l1={l1_val:.4}, edge={edge_val:.4}) | {:.1} ms | lr {lr:.2e} | grad {gnorm:.4}",
                t0.elapsed().as_secs_f64() * 1000.0
            );
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
        if step % 200 == 0 {
            let _ = vae_vm.save(&saved_vae);
            let _ = save_vae_preview_sheet(&vae, preview_ds, sz, dev, &preview_path);
        }
    }

    vae_vm
        .save(&saved_vae)
        .map_err(|e| format!("Failed to save {}: {e}", saved_vae.display()))?;
    let scale = calibrate_vae_latent_scale(&vae, train_ds, sz, dev)?;
    let _ = save_vae_preview_sheet(&vae, preview_ds, sz, dev, &preview_path);
    println!("Saved ZigmaConvVAE to {}", saved_vae.display());
    Ok(Some((vae_vm, vae, scale, last_loss)))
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
    let mut effective_cfg = params.config.clone();
    let vae_pair = prepare_scratch_vae(params, &train_ds, val_ds.as_ref(), &dev, cancel_flag)?;
    if let Some((_, _, scale, vae_loss)) = vae_pair.as_ref() {
        effective_cfg.latent_scale = *scale;
        if params.steps == 0 {
            return Ok(ScratchDitTrainReport {
                final_loss: *vae_loss,
                best_val_loss: None,
                final_checkpoint: params.checkpoint_dir.join("vae.safetensors"),
            });
        }
    }
    let vae_ref = vae_pair.as_ref().map(|(_, v, _, _)| v);
    let vae_vm_ref = vae_pair.as_ref().map(|(vm, _, _, _)| vm);
    let latent_scale = effective_cfg.latent_scale;
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
    let model = ZigmaFlowDiT::new(effective_cfg.clone(), vb)?;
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
        "Architecture:   {}x{} (latent={}ch @ {}x{}, patch={}), dim={}, layers={}, heads={} ({:.2}M params)",
        params.config.image_size,
        params.config.image_size,
        params.config.model_channels(),
        params.config.feature_size(),
        params.config.feature_size(),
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

        let x0_rgb = Tensor::from_vec(img_buf, (bs, 3, sz, sz), &dev).map_err(|e| e.to_string())?;
        let x0 = encode_pixels_to_model_space(&x0_rgb, vae_ref, latent_scale)?;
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
                    vae_ref,
                    latent_scale,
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
            save_scratch_checkpoint(&ckpt_sub, &effective_cfg, &varmap, vae_vm_ref)?;
            let preview_prompt = train_ds.pairs[0].caption.as_str();
            let preview_path = ckpt_sub.join("preview.png");
            sample_with_model(
                &model,
                vae_ref,
                &effective_cfg,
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

    let final_step = optimizer.step_count().max(1);
    let final_ckpt = params.checkpoint_dir.join(format!("step_{final_step:08}"));
    if !final_ckpt.join("model.safetensors").is_file() {
        save_scratch_checkpoint(&final_ckpt, &effective_cfg, &varmap, vae_vm_ref)?;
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
    vae: Option<&ZigmaConvVAE>,
    latent_scale: f32,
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
        let x0_rgb = Tensor::from_vec(img_buf, (bs, 3, sz, sz), dev).map_err(|e| e.to_string())?;
        let x0 = encode_pixels_to_model_space(&x0_rgb, vae, latent_scale)?;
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
        let text_ctx = model
            .encode_text(&tokens)
            .map_err(|e| e.to_string())?
            .detach();
        let v_pred = model
            .forward_velocity(&x_t, &t_1d, &text_ctx)
            .map_err(|e| e.to_string())?
            .detach();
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
    vae: Option<&ZigmaConvVAE>,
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
    let img_sz = cfg.image_size;
    let feat_sz = cfg.feature_size();
    let c_in = cfg.model_channels();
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
    let numel = c_in * feat_sz * feat_sz;
    let mut x_vec = Vec::with_capacity(numel);
    for _ in 0..numel {
        let u1: f32 = rng.random_range(1e-6f32..1.0f32);
        let u2: f32 = rng.random_range(0.0f32..std::f32::consts::TAU);
        x_vec.push((-2.0 * u1.ln()).sqrt() * u2.cos());
    }
    let mut x =
        Tensor::from_vec(x_vec, (1, c_in, feat_sz, feat_sz), dev).map_err(|e| e.to_string())?;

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

    let decoded = match vae {
        Some(v) => {
            let inv_scale = 1.0f64 / f64::from(cfg.latent_scale.max(1e-3));
            let unscaled = (&x * inv_scale).map_err(|e| e.to_string())?;
            v.decode(&unscaled).map_err(|e| e.to_string())?.detach()
        }
        None => x,
    };
    let chw = decoded
        .flatten_all()
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| e.to_string())?;
    save_chw_png(&chw, img_sz, out_png)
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
    // Load via mmap (`VarMap::load`) directly into existing vars instead of reading into Vec<u8>
    // + `load_buffer` + `var.set` (eliminates 3× peak RAM during Scratch DiT inference).
    load_safetensors_path_into_varmap(&mut varmap, &weights_path, &dev)?;

    let vae_holder = if cfg.latent_channels > 0 {
        let mut vae_vm = VarMap::new();
        let vae_vb = VarBuilder::from_varmap(&vae_vm, DType::F32, &dev);
        let vae_weights = checkpoint_dir.join("vae.safetensors");
        // Inspect architecture from mmap header metadata without deserializing any tensors.
        let (base_ch, mid_blocks, down_k) = infer_vae_arch_from_path(&vae_weights);
        let vae = ZigmaConvVAE::new_with_arch(
            cfg.latent_channels,
            cfg.effective_downsample(),
            base_ch,
            mid_blocks,
            down_k,
            vae_vb,
        )?;
        load_safetensors_path_into_varmap(&mut vae_vm, &vae_weights, &dev)?;
        Some(vae)
    } else {
        None
    };

    sample_with_model(
        &model,
        vae_holder.as_ref(),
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
    // Each entry needs at least 8 bytes (4B name len + 4B vec len).
    let max_possible_entries = bytes.len().saturating_sub(pos) / 8;
    if count > max_possible_entries {
        return Err(format!(
            "Invalid grad map count {count} for {} byte buffer",
            bytes.len()
        ));
    }
    let mut out = HashMap::with_capacity(count.min(4096));
    for _ in 0..count {
        let name_len_end = pos
            .checked_add(4)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| "Truncated grad name len".to_string())?;
        let nlen = u32::from_le_bytes(
            bytes[pos..name_len_end]
                .try_into()
                .map_err(|_| "Truncated grad name len".to_string())?,
        ) as usize;
        pos = name_len_end;
        let name_end = pos
            .checked_add(nlen)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| "Truncated grad name".to_string())?;
        let name = std::str::from_utf8(&bytes[pos..name_end])
            .map_err(|e| format!("Invalid grad UTF-8: {e}"))?
            .to_string();
        pos = name_end;
        let vlen_end = pos
            .checked_add(4)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| "Truncated grad vec len".to_string())?;
        let vlen = u32::from_le_bytes(
            bytes[pos..vlen_end]
                .try_into()
                .map_err(|_| "Truncated grad vec len".to_string())?,
        ) as usize;
        pos = vlen_end;
        let byte_len = vlen
            .checked_mul(4)
            .ok_or_else(|| "Grad vec byte length overflow".to_string())?;
        let payload_end = pos
            .checked_add(byte_len)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| "Truncated grad payload".to_string())?;
        let mut vals = Vec::with_capacity(vlen);
        for chunk in bytes[pos..payload_end].as_chunks::<4>().0 {
            let v = f32::from_le_bytes(*chunk);
            if !v.is_finite() {
                return Err(format!("Non-finite gradient value in parameter '{name}'"));
            }
            vals.push(v);
        }
        pos = payload_end;
        if let Some(shape) = shape_map.get(name.as_str()) {
            if vals.len() != shape.elem_count() {
                return Err(format!(
                    "Grad length mismatch for '{name}': got {}, expected {}",
                    vals.len(),
                    shape.elem_count()
                ));
            }
            let t = Tensor::from_vec(vals, shape.clone(), dev).map_err(|e| e.to_string())?;
            out.insert(name, t);
        }
    }
    if pos != bytes.len() {
        return Err(format!(
            "Trailing bytes in grad buffer ({} unexpected)",
            bytes.len() - pos
        ));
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

/// Streams tensors directly from a `.safetensors` file via mmap into `varmap`, verifying that
/// every required weight exists and has matching shape (no silent uninitialized layers, no 3× copy).
fn load_safetensors_path_into_varmap(
    varmap: &mut VarMap,
    path: &Path,
    dev: &Device,
) -> Result<(), String> {
    let mmap = unsafe { candle::safetensors::MmapedSafetensors::new(path) }
        .map_err(|e| format!("Failed to mmap {}: {e}", path.display()))?;
    let data = varmap
        .data()
        .lock()
        .map_err(|_| "VarMap mutex poisoned".to_string())?;
    let mut loaded = 0usize;
    let mut missing = Vec::new();
    for (k, var) in data.iter() {
        let src = match mmap.load(k, dev) {
            Ok(t) => t,
            Err(_) => {
                missing.push(k.clone());
                continue;
            }
        };
        if src.dims() != var.dims() {
            return Err(format!(
                "Checkpoint {} shape mismatch for '{k}': expected {:?}, found {:?}",
                path.display(),
                var.dims(),
                src.dims()
            ));
        }
        let cast = if src.dtype() != DType::F32 {
            src.to_dtype(DType::F32).map_err(|e| e.to_string())?
        } else {
            src
        };
        var.set(&cast)
            .map_err(|e| format!("Failed setting {k}: {e}"))?;
        loaded += 1;
        if dev.is_metal() && loaded.is_multiple_of(32) {
            let _ = dev.synchronize();
        }
    }
    drop(mmap);
    if dev.is_metal() {
        let _ = dev.synchronize();
    }
    if !missing.is_empty() {
        return Err(format!(
            "Checkpoint {} is missing {} required tensor(s) (first: {})",
            path.display(),
            missing.len(),
            missing[0]
        ));
    }
    Ok(())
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
        let Some(src) = loaded.get(k) else {
            return Err(format!("Missing tensor '{k}' in checkpoint payload"));
        };
        if src.dims() != var.dims() {
            return Err(format!(
                "Shape mismatch for '{k}': expected {:?}, found {:?}",
                var.dims(),
                src.dims()
            ));
        }
        var.set(&src.to_dtype(DType::F32).map_err(|e| e.to_string())?)
            .map_err(|e| format!("Failed setting {k}: {e}"))?;
    }
    Ok(())
}

/// Worker-side stateful session for distributed Pipeline or Data-Parallel Scratch DiT training.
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
    accum_samples: usize,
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
                accum_samples: 0,
            },
            dev_label,
            param_count,
        ))
    }

    fn clear_pending(&mut self) {
        self.pending_grads.clear();
        self.accum_count = 0;
        self.accum_samples = 0;
    }

    fn sync_metal_if_needed(&self) {
        #[cfg(target_os = "macos")]
        if matches!(self.device, Device::Metal(_)) {
            let _ = self.device.synchronize();
        }
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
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
    ) -> Result<(f32, f32, Vec<f32>, Vec<f32>, Vec<f32>), String> {
        if bs == 0 || !lr.is_finite() || lr <= 0.0 || !grad_clip.is_finite() || grad_clip < 0.0 {
            self.clear_pending();
            return Err("Invalid Scratch DiT pipeline step parameters".into());
        }
        if !crate::compute::zig_kernels::check_finite_f32(&hidden_f32)
            || !crate::compute::zig_kernels::check_finite_f32(&t_cond_f32)
            || !crate::compute::zig_kernels::check_finite_f32(&text_ctx_f32)
            || !crate::compute::zig_kernels::check_finite_f32(&v_target_f32)
        {
            self.clear_pending();
            return Err("Non-finite input tensors passed to Scratch DiT pipeline worker".into());
        }

        let dim = self.cfg.dim;
        let feat_sz = self.cfg.feature_size();
        let c_in = self.cfg.model_channels();
        let h_var = Var::from_slice(&hidden_f32, (bs, num_patches, dim), &self.device)
            .map_err(|e| e.to_string())?;
        let t_var =
            Var::from_slice(&t_cond_f32, (bs, dim), &self.device).map_err(|e| e.to_string())?;
        let txt_var = Var::from_slice(&text_ctx_f32, (bs, text_len, dim), &self.device)
            .map_err(|e| e.to_string())?;
        let v_target = Tensor::from_vec(v_target_f32, (bs, c_in, feat_sz, feat_sz), &self.device)
            .map_err(|e| e.to_string())?;

        let v_pred = self
            .model
            .forward_stage2(
                h_var.as_tensor(),
                t_var.as_tensor(),
                txt_var.as_tensor(),
                self.split_layer,
            )
            .map_err(|e| {
                self.clear_pending();
                e.to_string()
            })?;
        let loss = (v_pred - v_target)
            .and_then(|d| d.sqr())
            .and_then(|s| s.mean_all())
            .map_err(|e| {
                self.clear_pending();
                e.to_string()
            })?;
        let loss_val = loss.to_scalar::<f32>().map_err(|e| {
            self.clear_pending();
            e.to_string()
        })?;
        if !loss_val.is_finite() {
            self.clear_pending();
            self.sync_metal_if_needed();
            return Err(format!("Non-finite Scratch DiT pipeline loss ({loss_val})"));
        }
        let grads = loss.backward().map_err(|e| {
            self.clear_pending();
            e.to_string()
        })?;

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
        if !crate::compute::zig_kernels::check_finite_f32(&g_h)
            || !crate::compute::zig_kernels::check_finite_f32(&g_t)
            || !crate::compute::zig_kernels::check_finite_f32(&g_txt)
        {
            self.clear_pending();
            self.sync_metal_if_needed();
            return Err("Non-finite Scratch DiT boundary gradients".into());
        }

        // Accumulate sample-weighted detached gradients so odd batch splits (`bs0 != bs1`)
        // preserve exact per-sample weighting and do not retain Candle autograd graphs.
        let sample_weight = bs as f64;
        for (name, var) in &self.vars {
            if let Some(g) = grads.get(var) {
                let weighted = (g.detach() * sample_weight)
                    .map_err(|e| e.to_string())?
                    .detach();
                if let Some(prev) = self.pending_grads.get_mut(name) {
                    *prev = (&*prev + &weighted)
                        .map_err(|e| e.to_string())?
                        .detach();
                } else {
                    self.pending_grads.insert(name.clone(), weighted);
                }
            }
        }
        self.accum_count += 1;
        self.accum_samples += bs;

        if accumulate_only {
            self.sync_metal_if_needed();
            return Ok((loss_val, 0.0, g_h, g_t, g_txt));
        }

        let total_samples = self.accum_samples.max(1) as f64;
        let mut gmap = std::mem::take(&mut self.pending_grads);
        self.accum_count = 0;
        self.accum_samples = 0;
        let scale = 1.0 / total_samples;
        for g in gmap.values_mut() {
            *g = (&*g * scale).map_err(|e| e.to_string())?.detach();
        }
        let gnorm = self
            .optimizer
            .step_with_accumulated_grads(&gmap, lr, grad_clip)?;
        self.sync_metal_if_needed();
        if !gnorm.is_finite() {
            return Err(format!("Non-finite Scratch DiT grad norm ({gnorm})"));
        }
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
        let feat_sz = self.cfg.feature_size();
        let c_in = self.cfg.model_channels();
        let max_len = self.cfg.max_text_len;
        let x_t = Tensor::from_vec(x_t_f32, (bs, c_in, feat_sz, feat_sz), &self.device)
            .map_err(|e| e.to_string())?;
        let t_1d = Tensor::from_vec(t_vals_f32, bs, &self.device).map_err(|e| e.to_string())?;
        let tokens =
            Tensor::from_vec(tokens_u32, (bs, max_len), &self.device).map_err(|e| e.to_string())?;
        let v_target = Tensor::from_vec(v_target_f32, (bs, c_in, feat_sz, feat_sz), &self.device)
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
    let mut effective_cfg = params.config.clone();
    let vae_pair = prepare_scratch_vae(params, &train_ds, val_ds.as_ref(), &dev, cancel_flag)?;
    if let Some((_, _, scale, vae_loss)) = vae_pair.as_ref() {
        effective_cfg.latent_scale = *scale;
        if params.steps == 0 {
            return Ok(ScratchDitTrainReport {
                final_loss: *vae_loss,
                best_val_loss: None,
                final_checkpoint: params.checkpoint_dir.join("vae.safetensors"),
            });
        }
    }
    let vae_ref = vae_pair.as_ref().map(|(_, v, _, _)| v);
    let vae_vm_ref = vae_pair.as_ref().map(|(vm, _, _, _)| vm);
    let latent_scale = effective_cfg.latent_scale;
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
    let model = ZigmaFlowDiT::new(effective_cfg.clone(), vb)?;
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
            latent_channels: params.config.latent_channels as u32,
            vae_downsample: params.config.vae_downsample as u32,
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
    let feat_sz = params.config.feature_size();
    let c_in = params.config.model_channels();

    for step in 1..=params.steps {
        if cancel_flag.is_some_and(|c| c.load(Ordering::Relaxed)) {
            break;
        }
        let t0 = Instant::now();
        let lr = cosine_lr(step, params.steps, warmup, params.learning_rate);

        type SampledScratchBatch = (Vec<f32>, Vec<u32>, Vec<f32>, Vec<f32>);
        let sample_batch = |rng: &mut StdRng,
                            sub_bs: usize|
         -> Result<SampledScratchBatch, String> {
            let mut img_buf = Vec::with_capacity(sub_bs * 3 * sz * sz);
            let mut tok_buf = Vec::with_capacity(sub_bs * max_len);
            for _ in 0..sub_bs {
                let idx = rng.random_range(0..train_ds.len());
                let drop_cap = rng.random::<f64>() < params.caption_dropout;
                let (chw, toks) = train_ds.get_sample(idx, drop_cap)?;
                img_buf.extend_from_slice(&chw);
                tok_buf.extend_from_slice(toks);
            }
            let x0_rgb =
                Tensor::from_vec(img_buf, (sub_bs, 3, sz, sz), &dev).map_err(|e| e.to_string())?;
            let x0 = encode_pixels_to_model_space(&x0_rgb, vae_ref, latent_scale)?;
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
            let x_t = Tensor::from_vec(x_t_v, (sub_bs, c_in, feat_sz, feat_sz), &dev)
                .map_err(|e| e.to_string())?;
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
                hidden_f16: encode_bf16_bytes(&h_vec),
                t_cond_f16: encode_bf16_bytes(&t_vec),
                text_ctx_f16: encode_bf16_bytes(&txt_vec),
                v_target_f16: encode_bf16_bytes(v_tgt_v),
            })
        };

        let decode_pipe_grads = |sub_bs: usize,
                                 resp: &crate::zgeneration::ScratchDitPipelineStepResponse|
         -> Result<(Tensor, Tensor, Tensor), String> {
            let gh_vec = if !resp.grad_hidden_f16.is_empty() {
                decode_bf16_bytes(&resp.grad_hidden_f16)?
            } else {
                resp.grad_hidden_f32.clone()
            };
            let gt_vec = if !resp.grad_t_cond_f16.is_empty() {
                decode_bf16_bytes(&resp.grad_t_cond_f16)?
            } else {
                resp.grad_t_cond_f32.clone()
            };
            let gtxt_vec = if !resp.grad_text_ctx_f16.is_empty() {
                decode_bf16_bytes(&resp.grad_text_ctx_f16)?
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
                    if !resp0.loss.is_finite() || !resp1.loss.is_finite() {
                        return Err(format!(
                            "Non-finite Scratch DiT pipeline loss (mb0={}, mb1={})",
                            resp0.loss, resp1.loss
                        ));
                    }
                    let w0 = bs0 as f64 / bs as f64;
                    let w1 = bs1 as f64 / bs as f64;
                    final_loss = (w0 * f64::from(resp0.loss) + w1 * f64::from(resp1.loss)) as f32;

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
                                let g0w = (g0.detach() * w0).map_err(|e| e.to_string())?;
                                let g1w = (g1.detach() * w1).map_err(|e| e.to_string())?;
                                let avg = (&g0w + &g1w).map_err(|e| e.to_string())?.detach();
                                gmap.insert(name.clone(), avg);
                            }
                            (Some(g0), None) => {
                                let g0w = (g0.detach() * w0).map_err(|e| e.to_string())?.detach();
                                gmap.insert(name.clone(), g0w);
                            }
                            (None, Some(g1)) => {
                                let g1w = (g1.detach() * w1).map_err(|e| e.to_string())?.detach();
                                gmap.insert(name.clone(), g1w);
                            }
                            (None, None) => {}
                        }
                    }
                    let gn = optimizer.step_with_accumulated_grads(&gmap, lr, params.grad_clip)?;
                    #[cfg(target_os = "macos")]
                    if matches!(dev, Device::Metal(_)) {
                        let _ = dev.synchronize();
                    }
                    gn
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

                let x_t = Tensor::from_vec(x_t_a, (bs, c_in, feat_sz, feat_sz), &dev)
                    .map_err(|e| e.to_string())?;
                let tokens =
                    Tensor::from_vec(tok_a, (bs, max_len), &dev).map_err(|e| e.to_string())?;
                let t_1d = Tensor::from_vec(t_a, bs, &dev).map_err(|e| e.to_string())?;
                let v_target = Tensor::from_vec(v_tgt_a, (bs, c_in, feat_sz, feat_sz), &dev)
                    .map_err(|e| e.to_string())?;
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

                if !loss_mac_val.is_finite() || !worker_resp.loss.is_finite() {
                    return Err(format!(
                        "Non-finite Scratch DiT DataParallel loss (mac={loss_mac_val}, worker={})",
                        worker_resp.loss
                    ));
                }
                final_loss = 0.5 * (loss_mac_val + worker_resp.loss);
                let worker_grads =
                    decode_grad_map(&worker_resp.worker_grads_bin, &local_vars, &dev)?;
                let mut avg_grads = HashMap::with_capacity(local_vars.len());
                for (name, var) in &local_vars {
                    match (grads_mac.get(var), worker_grads.get(name)) {
                        (Some(gm), Some(gw)) => {
                            let avg = ((gm.detach() + gw.detach()).map_err(|e| e.to_string())?
                                * 0.5)
                                .map_err(|e| e.to_string())?
                                .detach();
                            avg_grads.insert(name.clone(), avg);
                        }
                        (Some(gm), None) => {
                            // Scale single-sided gradients by 0.5 so missing rank grads do not double-weight.
                            let half = (gm.detach() * 0.5).map_err(|e| e.to_string())?.detach();
                            avg_grads.insert(name.clone(), half);
                        }
                        (None, Some(gw)) => {
                            let half = (gw.detach() * 0.5).map_err(|e| e.to_string())?.detach();
                            avg_grads.insert(name.clone(), half);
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
                    vae_ref,
                    latent_scale,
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
            save_scratch_checkpoint(&ckpt_sub, &effective_cfg, &varmap, vae_vm_ref)?;
            let preview_path = ckpt_sub.join("preview.png");
            sample_with_model(
                &model,
                vae_ref,
                &effective_cfg,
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

    let final_step = optimizer.step_count().max(1);
    let final_ckpt = params.checkpoint_dir.join(format!("step_{final_step:08}"));
    if !final_ckpt.join("model.safetensors").is_file() {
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
        save_scratch_checkpoint(&final_ckpt, &effective_cfg, &varmap, vae_vm_ref)?;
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
            latent_channels: 0,
            vae_downsample: 1,
            latent_scale: 1.0,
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
        save_scratch_checkpoint(&tmp, &cfg, &varmap, None).expect("save");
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
    fn scratch_conv_vae_and_latent_dit_roundtrip() {
        let cfg = ScratchDitConfig {
            image_size: 32,
            patch_size: 2,
            dim: 32,
            layers: 2,
            heads: 4,
            vocab_size: 64,
            max_text_len: 8,
            text_layers: 1,
            latent_channels: 4,
            vae_downsample: 4,
            latent_scale: 1.0,
        };
        assert_eq!(cfg.feature_size(), 8);
        assert_eq!(cfg.grid_size(), 4);
        assert_eq!(cfg.num_patches(), 16);
        assert_eq!(cfg.patch_dim(), 16);
        cfg.validate().expect("valid latent cfg");

        let dev = Device::Cpu;
        let vae_vm = VarMap::new();
        let vae_vb = VarBuilder::from_varmap(&vae_vm, DType::F32, &dev);
        let vae = ZigmaConvVAE::new(4, 4, vae_vb).expect("vae init");
        let vae_vars = varmap_vars(&vae_vm).expect("vae vars");
        let mut vae_opt = LoraAdamW::new(vae_vars.clone()).expect("vae adamw");

        let rgb = Tensor::randn(0.0f32, 0.5f32, (2, 3, 32, 32), &dev).expect("rgb");
        let (mu, logvar) = vae.encode_mu_logvar(&rgb).expect("enc");
        assert_eq!(mu.dims4().expect("mu dims"), (2, 4, 8, 8));
        assert_eq!(logvar.dims4().expect("lv dims"), (2, 4, 8, 8));
        let recon = vae.decode(&mu).expect("dec");
        assert_eq!(recon.dims4().expect("rec dims"), (2, 3, 32, 32));
        let vae_loss = (&recon - &rgb)
            .expect("diff")
            .sqr()
            .expect("sqr")
            .mean_all()
            .expect("mean");
        let vae_grads = vae_loss.backward().expect("vae backward");
        let mut vgmap = HashMap::new();
        for (name, var) in &vae_vars {
            if let Some(g) = vae_grads.get(var) {
                vgmap.insert(name.clone(), g.clone());
            }
        }
        assert!(vae_opt
            .step_with_accumulated_grads(&vgmap, 1e-3, 1.0)
            .expect("vae step")
            .is_finite());

        let dit_vm = VarMap::new();
        let dit_vb = VarBuilder::from_varmap(&dit_vm, DType::F32, &dev);
        let dit = ZigmaFlowDiT::new(cfg.clone(), dit_vb).expect("dit init");
        let tok = Tensor::from_vec(vec![1u32; 16], (2, 8), &dev).expect("tok");
        let ctx = dit.encode_text(&tok).expect("ctx");
        let z_t = vae.encode_deterministic(&rgb).expect("z_t").detach();
        let t = Tensor::from_vec(vec![0.3f32, 0.7f32], 2, &dev).expect("t");
        let v_pred = dit.forward_velocity(&z_t, &t, &ctx).expect("v_pred");
        assert_eq!(v_pred.dims4().expect("v dims"), (2, 4, 8, 8));

        let tmp = std::env::temp_dir().join("zigma_scratch_latent_vae_test");
        let _ = std::fs::remove_dir_all(&tmp);
        save_scratch_checkpoint(&tmp, &cfg, &dit_vm, Some(&vae_vm)).expect("save latent ckpt");
        let out_png = tmp.join("latent_sample.png");
        generate_scratch_dit(
            &tmp,
            |s| s.bytes().map(|b| (b as u32 % 63) + 1).collect(),
            "portrait photo",
            "",
            2,
            2.0,
            7,
            &out_png,
            false,
        )
        .expect("generate latent");
        assert!(out_png.is_file());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn vae_single_image_overfit_cpu_vs_metal() {
        for use_metal in [false, true] {
            let dev = if use_metal {
                match Device::new_metal(0) {
                    Ok(d) => d,
                    Err(_) => continue,
                }
            } else {
                Device::Cpu
            };
            let vae_vm = VarMap::new();
            let vb = VarBuilder::from_varmap(&vae_vm, DType::F32, &dev);
            let vae = ZigmaConvVAE::new_with_arch(8, 4, 32, 1, 3, vb).expect("vae");
            let vars = varmap_vars(&vae_vm).expect("vars");
            let mut opt = LoraAdamW::new(vars.clone()).expect("opt");

            // Deterministic synthetic RGB gradient pattern in [-1, 1]
            let sz = 16usize;
            let mut data = vec![0.0f32; 3 * sz * sz];
            for y in 0..sz {
                for x in 0..sz {
                    let i = y * sz + x;
                    data[i] = (x as f32 / sz as f32) * 2.0 - 1.0;
                    data[sz * sz + i] = (y as f32 / sz as f32) * 2.0 - 1.0;
                    data[2 * sz * sz + i] = 0.25;
                }
            }
            let target = Tensor::from_vec(data, (1, 3, sz, sz), &dev).expect("target");
            let mut first_loss = 0.0f32;
            let mut last_loss = 0.0f32;
            for step in 1..=15 {
                let mu = vae.encode_deterministic(&target).expect("enc");
                let rec = vae.decode(&mu).expect("dec");
                let loss = (&rec - &target)
                    .expect("diff")
                    .sqr()
                    .expect("sqr")
                    .mean_all()
                    .expect("mean");
                let lv = loss.to_scalar::<f32>().expect("lv");
                if step == 1 {
                    first_loss = lv;
                }
                last_loss = lv;
                let grads = loss.backward().expect("bwd");
                let mut gmap = HashMap::new();
                for (n, v) in &vars {
                    if let Some(g) = grads.get(v) {
                        gmap.insert(n.clone(), g.clone());
                    }
                }
                opt.step_with_accumulated_grads(&gmap, 3e-3, 1.0)
                    .expect("step");
            }
            println!(
                "VAE overfit metal={use_metal}: step1={first_loss:.4} -> step25={last_loss:.4}"
            );
            assert!(
                last_loss < first_loss * 0.3,
                "Expected loss drop on metal={use_metal}: {first_loss} -> {last_loss}"
            );
        }
    }

    #[test]
    fn vae_bs4_cpu_vs_metal_exact_grad_parity() {
        let Ok(metal_dev) = Device::new_metal(0) else {
            return;
        };
        let cpu_dev = Device::Cpu;

        let cpu_vm = VarMap::new();
        let cpu_vae =
            ZigmaConvVAE::new(8, 4, VarBuilder::from_varmap(&cpu_vm, DType::F32, &cpu_dev))
                .expect("cpu vae");
        let metal_vm = VarMap::new();
        let metal_vae = ZigmaConvVAE::new(
            8,
            4,
            VarBuilder::from_varmap(&metal_vm, DType::F32, &metal_dev),
        )
        .expect("metal vae");

        let cpu_vars = varmap_vars(&cpu_vm).expect("cpu vars");
        let metal_vars = varmap_vars(&metal_vm).expect("metal vars");
        for ((cn, cv), (mn, mv)) in cpu_vars.iter().zip(metal_vars.iter()) {
            assert_eq!(cn, mn);
            let t = cv
                .as_tensor()
                .to_device(&metal_dev)
                .expect("copy weight to metal");
            mv.set(&t).expect("set metal weight");
        }

        let bs = 4usize;
        let sz = 64usize;
        let mut x_vec = vec![0.0f32; bs * 3 * sz * sz];
        for b in 0..bs {
            for c in 0..3 {
                for y in 0..sz {
                    for x in 0..sz {
                        let i = ((b * 3 + c) * sz + y) * sz + x;
                        let u = x as f32 / sz as f32;
                        let v = y as f32 / sz as f32;
                        x_vec[i] = ((u * (3.0 + b as f32) + v * (2.0 + c as f32))
                            * std::f32::consts::TAU)
                            .sin()
                            * 0.8;
                    }
                }
            }
        }

        type VaeParityResult = (f32, Vec<f32>, Vec<(String, f32, Vec<f32>)>, f64);
        let eval_device = |vae: &ZigmaConvVAE,
                           vars: &[(String, Var)],
                           dev: &Device|
         -> VaeParityResult {
            let t0 = Instant::now();
            let x = Tensor::from_vec(x_vec.clone(), (bs, 3, sz, sz), dev).expect("x");
            let mu = vae.encode_deterministic(&x).expect("mu");
            let rec = vae.decode(&mu).expect("rec");
            let diff = (&rec - &x).expect("diff");
            let l1 = diff.abs().expect("abs").mean_all().expect("l1");
            let mse = diff.sqr().expect("sqr").mean_all().expect("mse");
            let dx = (rec.narrow(3, 1, sz - 1).expect("n1")
                - rec.narrow(3, 0, sz - 1).expect("n2"))
            .expect("dxr");
            let dx_x = (x.narrow(3, 1, sz - 1).expect("x1") - x.narrow(3, 0, sz - 1).expect("x2"))
                .expect("dxx");
            let dx_diff = (dx - dx_x)
                .expect("dxd")
                .abs()
                .expect("abs")
                .mean_all()
                .expect("m");
            let dy = (rec.narrow(2, 1, sz - 1).expect("y1")
                - rec.narrow(2, 0, sz - 1).expect("y2"))
            .expect("dyr");
            let dy_x = (x.narrow(2, 1, sz - 1).expect("yx1")
                - x.narrow(2, 0, sz - 1).expect("yx2"))
            .expect("dyx");
            let dy_diff = (dy - dy_x)
                .expect("dyd")
                .abs()
                .expect("abs")
                .mean_all()
                .expect("m");
            let edge = ((dx_diff + dy_diff).expect("eadd") * 0.5).expect("ehalf");
            let reg = mu.sqr().expect("msq").mean_all().expect("mreg");
            let loss = (((l1 + (mse * 0.5).expect("mw")).expect("a1") + (edge * 0.5).expect("ew"))
                .expect("a2")
                + (reg * 2e-3).expect("rw"))
            .expect("loss");
            let lv = loss.to_scalar::<f32>().expect("lv");
            let grads = loss.backward().expect("bwd");
            let mut gout = Vec::with_capacity(vars.len());
            for (name, var) in vars {
                if let Some(g) = grads.get(var) {
                    let gv = g
                        .to_device(&Device::Cpu)
                        .expect("to cpu")
                        .flatten_all()
                        .expect("flat")
                        .to_vec1::<f32>()
                        .expect("vec");
                    let norm: f32 = gv.iter().map(|v| v * v).sum::<f32>().sqrt();
                    gout.push((name.clone(), norm, gv));
                }
            }
            let rec_v = rec
                .to_device(&Device::Cpu)
                .expect("rec cpu")
                .flatten_all()
                .expect("flat")
                .to_vec1::<f32>()
                .expect("rec vec");
            (lv, rec_v, gout, t0.elapsed().as_secs_f64() * 1000.0)
        };

        let (c_loss, c_rec, c_grads, c_ms) = eval_device(&cpu_vae, &cpu_vars, &cpu_dev);
        let (m_loss, m_rec, m_grads, m_ms) = eval_device(&metal_vae, &metal_vars, &metal_dev);
        let max_rec_diff = c_rec
            .iter()
            .zip(m_rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("Scaled ZigmaConvVAE CPU loss={c_loss:.6} ({c_ms:.1} ms) | Metal loss={m_loss:.6} ({m_ms:.1} ms) | max_rec_diff={max_rec_diff:.6}");
        assert_eq!(c_grads.len(), m_grads.len());
        let mut worst_diff = 0.0f32;
        let mut worst_name = String::new();
        for ((cn, cnorm, cv), (mn, mnorm, mv)) in c_grads.iter().zip(m_grads.iter()) {
            assert_eq!(cn, mn);
            let max_gdiff = cv
                .iter()
                .zip(mv.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if max_gdiff > worst_diff {
                worst_diff = max_gdiff;
                worst_name = format!("{cn} (cpu_norm={cnorm:.4}, metal_norm={mnorm:.4})");
            }
        }
        println!(
            "Scaled ZigmaConvVAE worst param grad diff: {worst_name} max_abs_diff={worst_diff:.6}"
        );
        assert!(max_rec_diff < 1e-4, "Forward parity failed: {max_rec_diff}");
        assert!(
            worst_diff < 1e-4,
            "Backward parity failed on {worst_name}: {worst_diff}"
        );
    }

    #[test]
    fn dit_bs4_cpu_vs_metal_exact_grad_parity() {
        let Ok(metal_dev) = Device::new_metal(0) else {
            return;
        };
        let cpu_dev = Device::Cpu;
        let cfg = ScratchDitConfig {
            image_size: 32,
            patch_size: 2,
            dim: 64,
            layers: 2,
            heads: 4,
            vocab_size: 32,
            max_text_len: 8,
            text_layers: 1,
            latent_channels: 8,
            vae_downsample: 4,
            latent_scale: 1.0,
        };
        let cpu_vm = VarMap::new();
        let cpu_dit = ZigmaFlowDiT::new(
            cfg.clone(),
            VarBuilder::from_varmap(&cpu_vm, DType::F32, &cpu_dev),
        )
        .expect("cpu dit");
        let metal_vm = VarMap::new();
        let metal_dit = ZigmaFlowDiT::new(
            cfg,
            VarBuilder::from_varmap(&metal_vm, DType::F32, &metal_dev),
        )
        .expect("metal dit");
        let cpu_vars = varmap_vars(&cpu_vm).expect("cv");
        let metal_vars = varmap_vars(&metal_vm).expect("mv");
        for ((_, cv), (_, mv)) in cpu_vars.iter().zip(metal_vars.iter()) {
            mv.set(&cv.as_tensor().to_device(&metal_dev).expect("to metal"))
                .expect("set");
        }

        let bs = 4usize;
        let x_vec: Vec<f32> = (0..bs * 8 * 8 * 8)
            .map(|i| ((i as f32) * 0.031).sin() * 0.5)
            .collect();
        let tgt_vec: Vec<f32> = (0..bs * 8 * 8 * 8)
            .map(|i| ((i as f32) * 0.019).cos() * 0.5)
            .collect();
        let toks = [1u32, 2, 3, 4, 0, 0, 0, 0];
        let mut tok_all = Vec::with_capacity(bs * 8);
        for b in 0..bs {
            for (k, &v) in toks.iter().enumerate() {
                tok_all.push(if v > 0 { v + b as u32 } else { 0 });
                let _ = k;
            }
        }
        let t_vals = vec![0.1f32, 0.35, 0.65, 0.9];

        let run_dit = |dit: &ZigmaFlowDiT, vars: &[(String, Var)], dev: &Device| {
            let x = Tensor::from_vec(x_vec.clone(), (bs, 8, 8, 8), dev).expect("x");
            let tgt = Tensor::from_vec(tgt_vec.clone(), (bs, 8, 8, 8), dev).expect("tgt");
            let tok = Tensor::from_vec(tok_all.clone(), (bs, 8), dev).expect("tok");
            let t = Tensor::from_vec(t_vals.clone(), bs, dev).expect("t");
            let ctx = dit.encode_text(&tok).expect("ctx");
            let v = dit.forward_velocity(&x, &t, &ctx).expect("v");
            let loss = (&v - &tgt)
                .expect("d")
                .sqr()
                .expect("s")
                .mean_all()
                .expect("m");
            let grads = loss.backward().expect("b");
            let mut out = Vec::new();
            for (n, var) in vars {
                if let Some(g) = grads.get(var) {
                    let gv = g
                        .to_device(&Device::Cpu)
                        .expect("cpu")
                        .flatten_all()
                        .expect("fl")
                        .to_vec1::<f32>()
                        .expect("vec");
                    out.push((n.clone(), gv));
                }
            }
            (loss.to_scalar::<f32>().expect("lv"), out)
        };

        let (cl, cg) = run_dit(&cpu_dit, &cpu_vars, &cpu_dev);
        let (ml, mg) = run_dit(&metal_dit, &metal_vars, &metal_dev);
        let mut worst = 0.0f32;
        let mut wname = String::new();
        for ((cn, cv), (mn, mv)) in cg.iter().zip(mg.iter()) {
            assert_eq!(cn, mn);
            let d = cv
                .iter()
                .zip(mv.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if d > worst {
                worst = d;
                wname = cn.clone();
            }
        }
        println!(
            "DiT bs=4 CPU loss={cl:.6} Metal loss={ml:.6} worst_grad={wname} max_diff={worst:.6}"
        );
        assert!((cl - ml).abs() < 1e-4, "DiT forward mismatch: {cl} vs {ml}");
        assert!(worst < 5e-4, "DiT backward mismatch on {wname}: {worst}");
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
            latent_channels: 0,
            vae_downsample: 1,
            latent_scale: 1.0,
        };
        let init_dir = tmp.join("init");
        let dev = Device::Cpu;
        let varmap_init = VarMap::new();
        let vb_init = VarBuilder::from_varmap(&varmap_init, DType::F32, &dev);
        let _ = ZigmaFlowDiT::new(cfg.clone(), vb_init).expect("init model");
        save_scratch_checkpoint(&init_dir, &cfg, &varmap_init, None).expect("save init");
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
            vae_steps: 0,
            vae_path: None,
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
