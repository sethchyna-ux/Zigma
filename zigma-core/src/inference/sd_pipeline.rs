use crate::inference::samplers::{
    FlowMatchEulerScheduler, KDiffusionScheduler, KSamplerKind, KSigmaSchedule,
};
use candle::{DType, Device, IndexOp, Tensor};
use candle_nn::{Module, VarBuilder};
use candle_transformers::models::stable_diffusion::{
    clip::ClipTextTransformer,
    ddim::DDIMSchedulerConfig,
    schedulers::{BetaSchedule, Scheduler, SchedulerConfig, TimestepSpacing},
    unet_2d::UNet2DConditionModel,
    uni_pc::{KarrasSigmaSchedule, SigmaSchedule, TimestepSchedule, UniPCSchedulerConfig},
    vae::AutoEncoderKL,
    StableDiffusionConfig,
};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use tokenizers::models::bpe::BPE;
use tokenizers::AddedToken;

pub struct SdGenerationParams {
    pub model_path: PathBuf,
    pub lora_path: Option<PathBuf>,
    pub lora_scale: f32,
    /// Additional chained LoRA adapters `(path, scale)` applied after `lora_path`.
    pub extra_loras: Vec<(PathBuf, f32)>,
    /// Optional source image for Img2Img / High-Res Upscale Refinement / Inpainting.
    pub init_image: Option<PathBuf>,
    /// Optional grayscale inpainting mask `(width, height, luma_pixels)` where `255` = regenerate
    /// and `0` = preserve `init_image`. Only used when `init_image` is `Some`.
    pub inpaint_mask: Option<(u32, u32, Vec<u8>)>,
    /// Optional ControlNet / Reference guide image (`canny`, `softedge`, `depth`, `reference`).
    pub control_image: Option<PathBuf>,
    /// ControlNet / Reference preprocessing mode (`"canny"`, `"softedge"`, `"depth"`, `"reference"`).
    pub control_mode: String,
    /// ControlNet / Reference guidance strength in `0.0..=1.5`.
    pub control_strength: f32,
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
    /// When `true` (explicit remote target), fail immediately on remote init/step/VAE errors
    /// instead of falling back to slow local CPU/GPU execution only to discard the result.
    pub require_remote_worker: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SdCacheKey {
    model_path: PathBuf,
    model_mtime_secs: u64,
    loras: Vec<(PathBuf, u64, i32)>,
    local_vae_required: bool,
    remote_worker_active: bool,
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
    clip2_text_projection: Option<Tensor>,
    unet: crate::inference::sdxl_unet::SdxlUNet2D,
    vae: Option<AutoEncoderKL>,
}

static SD_MODEL_CACHE: OnceLock<Mutex<Option<CachedSdModels>>> = OnceLock::new();
/// Monotonic invalidation epoch bumped by `clear_sd_model_cache()`.
/// Prevents an in-flight generation that checked out the model from re-inserting it
/// after the user explicitly requested a cache clear.
static SD_CACHE_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Sweeps dropped Metal temporary buffers (`drop_unused_buffers()`) during weight
/// loading, dtype casting, LoRA merging, and denoising so peak unified memory stays bounded.
#[inline]
fn sync_metal_buffers(device: &Device) {
    if device.is_metal() {
        let _ = device.synchronize();
    }
}

/// Drops any GPU-resident SD1.5/SDXL pipeline weights from the in-process cache to reclaim VRAM/RAM.
/// Bumps `SD_CACHE_EPOCH` unconditionally so an in-flight generation will also drop its checked-out
/// model on exit instead of putting it back. Uses `try_lock()` so clearing never stalls callers.
pub fn clear_sd_model_cache() -> bool {
    SD_CACHE_EPOCH.fetch_add(1, Ordering::SeqCst);
    if let Some(lock) = SD_MODEL_CACHE.get() {
        match lock.try_lock() {
            Ok(mut guard) => return guard.take().is_some(),
            Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                return poisoned.into_inner().take().is_some();
            }
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
    }
    false
}

/// Returns true if an SD1.5/SDXL pipeline is currently resident in the idle cache.
/// Never blocks if the cache mutex is transiently contended.
pub fn is_sd_model_cached() -> bool {
    SD_MODEL_CACHE
        .get()
        .and_then(|lock| match lock.try_lock() {
            Ok(guard) => Some(guard.is_some()),
            Err(std::sync::TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner().is_some()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        })
        .unwrap_or(false)
}

/// RAII guard that holds a checked-out `CachedSdModels` outside `SD_MODEL_CACHE`'s mutex
/// during generation and returns it on drop unless explicitly discarded or invalidated
/// by a concurrent `clear_sd_model_cache()` call.
struct SdCacheReturnGuard {
    model: Option<CachedSdModels>,
    epoch: u64,
}

impl SdCacheReturnGuard {
    fn new(model: CachedSdModels, epoch: u64) -> Self {
        Self {
            model: Some(model),
            epoch,
        }
    }

    fn get(&self) -> Result<&CachedSdModels, String> {
        self.model
            .as_ref()
            .ok_or_else(|| "SD model cache guard unexpectedly empty".to_string())
    }
}

impl Drop for SdCacheReturnGuard {
    fn drop(&mut self) {
        let Some(model) = self.model.take() else {
            return;
        };
        if SD_CACHE_EPOCH.load(Ordering::SeqCst) != self.epoch {
            let dev = model.device.clone();
            drop(model);
            sync_metal_buffers(&dev);
            return;
        }
        let cache_lock = SD_MODEL_CACHE.get_or_init(|| Mutex::new(None));
        let mut guard = match cache_lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if SD_CACHE_EPOCH.load(Ordering::SeqCst) == self.epoch {
            *guard = Some(model);
        }
    }
}

/// Wraps a `Scheduler` whose internal math uses F64 tensors unsupported on Metal (such as
/// Candle's `UniPCScheduler`) by running scheduler arithmetic on CPU F32 for the small
/// `[1, 4, H/8, W/8]` latent tensor (~256 KB at 1024px) and transferring back to the active device.
struct CpuRoundTripScheduler {
    inner: Box<dyn Scheduler>,
}

impl Scheduler for CpuRoundTripScheduler {
    fn timesteps(&self) -> &[usize] {
        self.inner.timesteps()
    }

    fn add_noise(&self, original: &Tensor, noise: Tensor, timestep: usize) -> candle::Result<Tensor> {
        let orig_dev = original.device().clone();
        let orig_dtype = original.dtype();
        if !orig_dev.is_metal() {
            return self.inner.add_noise(original, noise, timestep);
        }
        let orig_cpu = original.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let noise_cpu = noise.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let out = self.inner.add_noise(&orig_cpu, noise_cpu, timestep)?;
        out.to_device(&orig_dev)?.to_dtype(orig_dtype)
    }

    fn init_noise_sigma(&self) -> f64 {
        self.inner.init_noise_sigma()
    }

    fn scale_model_input(&self, sample: Tensor, timestep: usize) -> candle::Result<Tensor> {
        let orig_dev = sample.device().clone();
        let orig_dtype = sample.dtype();
        if !orig_dev.is_metal() {
            return self.inner.scale_model_input(sample, timestep);
        }
        let sample_cpu = sample.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let out = self.inner.scale_model_input(sample_cpu, timestep)?;
        out.to_device(&orig_dev)?.to_dtype(orig_dtype)
    }

    fn step(
        &mut self,
        model_output: &Tensor,
        timestep: usize,
        sample: &Tensor,
    ) -> candle::Result<Tensor> {
        let orig_dev = sample.device().clone();
        let orig_dtype = sample.dtype();
        if !orig_dev.is_metal() {
            return self.inner.step(model_output, timestep, sample);
        }
        let pred_cpu = model_output.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let sample_cpu = sample.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let out = self.inner.step(&pred_cpu, timestep, &sample_cpu)?;
        out.to_device(&orig_dev)?.to_dtype(orig_dtype)
    }
}

/// Computes classifier-free guidance in F32 to prevent FP16 overflow at high CFG scales.
fn apply_cfg_f32(
    noise_uncond: &Tensor,
    noise_text: &Tensor,
    cfg_scale: f64,
    out_dtype: DType,
) -> Result<Tensor, String> {
    let uncond = noise_uncond
        .to_dtype(DType::F32)
        .map_err(|e| e.to_string())?;
    let text = noise_text
        .to_dtype(DType::F32)
        .map_err(|e| e.to_string())?;
    let diff = (&text - &uncond).map_err(|e| e.to_string())?;
    let guided = (&uncond + (diff * cfg_scale).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    if out_dtype != DType::F32 {
        guided.to_dtype(out_dtype).map_err(|e| e.to_string())
    } else {
        Ok(guided)
    }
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

/// Multiplies `t` by an `f32` scalar via a 0-dim tensor in `t`'s own dtype
/// on `t`'s own device.
///
/// Candle's `Tensor * f64` / `/ f64` operators dispatch through the f64
/// `affine` path; on Metal that fails outright for F64 storage
/// ("Metal contiguous affine F64 not implemented" / "unsupported const-set
/// f64"). A broadcast_mul with a dtype-matched scalar tensor keeps
/// VAE/latent scaling in F32/F16/BF16 on every backend — note a plain F32
/// scalar tensor mismatches F16 Metal latents (`dtype mismatch in mul,
/// lhs: F16, rhs: F32`), so the scalar must be converted to `t.dtype()`.
/// The scalar is created on `t.device()` because the tiled VAE
/// encode/decode paths return CPU tensors even when model tensors live on
/// Metal.
pub(crate) fn scale_tensor_f32(t: &Tensor, scale: f32) -> Result<Tensor, String> {
    let scalar = Tensor::new(scale, t.device())
        .and_then(|s| s.to_dtype(t.dtype()))
        .map_err(|e| e.to_string())?;
    t.broadcast_mul(&scalar).map_err(|e| e.to_string())
}

fn encode_init_image_latent(
    image_path: &Path,
    vae: &AutoEncoderKL,
    width: usize,
    height: usize,
    vae_scale: f32,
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
    // AutoEncoderKL always runs in F32 to prevent SDXL FP16 NaN/black-image overflow;
    // automatically switches to overlapped tiled encoding above 1024px to prevent M4 OOM.
    let img_t = Tensor::from_vec(chw, (1, 3, height, width), device).map_err(|e| e.to_string())?;
    let z = vae_encode_fp32_auto(vae, &img_t, device)?;
    let z = scale_tensor_f32(&z, vae_scale).map_err(|e| format!("VAE latent scale error: {e}"))?;
    z.to_dtype(dtype)
        .map_err(|e| format!("VAE latent scale error: {e}"))
}

/// Computes tile start offsets covering `0..total` with fixed `tile` size and at least `overlap`
/// overlap between adjacent tiles.
pub(crate) fn compute_tile_starts(total: usize, tile: usize, overlap: usize) -> Vec<usize> {
    if total <= tile {
        return vec![0];
    }
    let stride = tile.saturating_sub(overlap).max(1);
    let mut starts = Vec::new();
    let mut pos = 0usize;
    while pos + tile < total {
        starts.push(pos);
        pos += stride;
    }
    let last = total - tile;
    if starts.last().copied() != Some(last) {
        starts.push(last);
    }
    starts
}

/// Builds a 1D raised-cosine feathering weight curve for a tile of length `tile_len`,
/// ramping smoothly from `0 -> 1` over `left_overlap` and `1 -> 0` over `right_overlap`.
pub(crate) fn build_tile_1d_weights(
    tile_len: usize,
    left_overlap: usize,
    right_overlap: usize,
) -> Vec<f32> {
    let mut w = vec![1.0f32; tile_len];
    if left_overlap > 0 {
        let ramp = left_overlap.min(tile_len);
        for (i, val) in w.iter_mut().take(ramp).enumerate() {
            let t = (i as f32 + 0.5) / (ramp as f32);
            *val *= 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
        }
    }
    if right_overlap > 0 {
        let ramp = right_overlap.min(tile_len);
        for i in 0..ramp {
            let t = (i as f32 + 0.5) / (ramp as f32);
            let fade = 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
            w[tile_len - 1 - i] *= fade;
        }
    }
    w
}

/// Decodes F32 scaled latents `(1, 4, lh, lw)` to `(1, 3, lh*8, lw*8)` on CPU using direct VAE
/// decode up to 512px and overlapped cosine-feathered tiled FP32 VAE decode above 512px
/// (e.g. 1024×1024 SDXL = 2×2 tiles of 576px, cutting peak Metal memory by ~10× to prevent hangs).
pub(crate) fn vae_decode_fp32_auto<P>(
    vae: &AutoEncoderKL,
    scaled_latents_f32: &Tensor,
    device: &Device,
    cancel_flag: &Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    mut on_tile: P,
) -> Result<Tensor, String>
where
    P: FnMut(usize, usize),
{
    let (_, _, lh, lw) = scaled_latents_f32
        .dims4()
        .map_err(|e| format!("VAE decode latent shape error: {e}"))?;
    // Above 512px (64 latent), VAE mid-block self-attention scales O(N^2) in spatial pixels
    // (1024px = 16384^2 * 4B = 1.07 GB attention matrix alone), which can hang Apple Metal.
    const DIRECT_MAX_LATENT: usize = 64; // 512px
    if lh <= DIRECT_MAX_LATENT && lw <= DIRECT_MAX_LATENT {
        check_cancelled(cancel_flag)?;
        on_tile(1, 1);
        let decoded = vae
            .decode(scaled_latents_f32)
            .map_err(|e| format!("VAE decode error: {e}"))?;
        let _ = device.synchronize();
        return Ok(decoded);
    }

    // 72-latent (576px) tiles with 12-latent (96px) overlap:
    // - 1024×1024 (128×128 latent) -> 2×2 = 4 tiles (10× less peak Metal memory than untiled)
    // - 1536×1536 (192×192 latent) -> 3×3 = 9 tiles
    let tile_lat = 72usize;
    let overlap_lat = 12usize;
    let tile_h = tile_lat.min(lh);
    let tile_w = tile_lat.min(lw);
    let ys = compute_tile_starts(lh, tile_h, overlap_lat.min(tile_h / 2));
    let xs = compute_tile_starts(lw, tile_w, overlap_lat.min(tile_w / 2));
    let total_tiles = ys.len() * xs.len();

    let out_h = lh * 8;
    let out_w = lw * 8;
    let plane = out_h * out_w;
    let mut acc = vec![0.0f32; 3 * plane];
    let mut w_acc = vec![0.0f32; plane];
    let mut tile_idx = 0usize;

    for (yi, &y0) in ys.iter().enumerate() {
        let left_y_ov = if yi > 0 {
            (ys[yi - 1] + tile_h).saturating_sub(y0) * 8
        } else {
            0
        };
        let right_y_ov = if yi + 1 < ys.len() {
            (y0 + tile_h).saturating_sub(ys[yi + 1]) * 8
        } else {
            0
        };
        let wy = build_tile_1d_weights(tile_h * 8, left_y_ov, right_y_ov);

        for (xi, &x0) in xs.iter().enumerate() {
            check_cancelled(cancel_flag)?;
            tile_idx += 1;
            on_tile(tile_idx, total_tiles);

            let left_x_ov = if xi > 0 {
                (xs[xi - 1] + tile_w).saturating_sub(x0) * 8
            } else {
                0
            };
            let right_x_ov = if xi + 1 < xs.len() {
                (x0 + tile_w).saturating_sub(xs[xi + 1]) * 8
            } else {
                0
            };
            let wx = build_tile_1d_weights(tile_w * 8, left_x_ov, right_x_ov);

            let lat_tile = scaled_latents_f32
                .narrow(2, y0, tile_h)
                .and_then(|t| t.narrow(3, x0, tile_w))
                .and_then(|t| t.contiguous())
                .map_err(|e| format!("Tiled VAE decode slice error: {e}"))?;
            let dec_tile = vae
                .decode(&lat_tile)
                .map_err(|e| format!("Tiled VAE decode error at ({x0},{y0}): {e}"))?;
            let dec_cpu = dec_tile
                .to_device(&Device::Cpu)
                .and_then(|t| t.to_dtype(DType::F32))
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| format!("Tiled VAE decode readback error: {e}"))?;
            drop(dec_tile);
            drop(lat_tile);
            // Flush Metal command buffer between tiles so temporary buffers recycle immediately.
            let _ = device.synchronize();

            let th = tile_h * 8;
            let tw = tile_w * 8;
            let tile_plane = th * tw;
            let py0 = y0 * 8;
            let px0 = x0 * 8;

            for (ty, &wy_v) in wy.iter().enumerate().take(th) {
                let dst_row = (py0 + ty) * out_w + px0;
                let src_row = ty * tw;
                for (tx, &wx_v) in wx.iter().enumerate().take(tw) {
                    let w = wy_v * wx_v;
                    let dst_idx = dst_row + tx;
                    let src_idx = src_row + tx;
                    w_acc[dst_idx] += w;
                    acc[dst_idx] += dec_cpu[src_idx] * w;
                    acc[plane + dst_idx] += dec_cpu[tile_plane + src_idx] * w;
                    acc[2 * plane + dst_idx] += dec_cpu[2 * tile_plane + src_idx] * w;
                }
            }
        }
    }

    for idx in 0..plane {
        let inv = 1.0 / w_acc[idx].max(1e-6);
        acc[idx] *= inv;
        acc[plane + idx] *= inv;
        acc[2 * plane + idx] *= inv;
    }

    // Keep stitched output on CPU since `tensor_to_rgba` reads it immediately on CPU.
    Tensor::from_vec(acc, (1, 3, out_h, out_w), &Device::Cpu)
        .map_err(|e| format!("Tiled VAE decode output tensor error: {e}"))
}

fn validate_worker_vae_response(
    response: crate::zgeneration::DecodeDiffusionVaeResponse,
    latent_height: usize,
    latent_width: usize,
) -> Result<(SdImageBuffer, String), String> {
    let expected_width = latent_width
        .checked_mul(8)
        .and_then(|width| u32::try_from(width).ok())
        .ok_or_else(|| "Remote VAE output width overflow".to_string())?;
    let expected_height = latent_height
        .checked_mul(8)
        .and_then(|height| u32::try_from(height).ok())
        .ok_or_else(|| "Remote VAE output height overflow".to_string())?;
    if response.width != expected_width || response.height != expected_height {
        return Err(format!(
            "Remote VAE returned {}x{}; expected {}x{}",
            response.width, response.height, expected_width, expected_height
        ));
    }
    let expected_rgba_len = (response.width as usize)
        .checked_mul(response.height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| "Remote VAE RGBA output size overflow".to_string())?;
    if response.rgba.len() != expected_rgba_len {
        return Err(format!(
            "Remote VAE returned {} RGBA bytes; expected {expected_rgba_len}",
            response.rgba.len()
        ));
    }
    Ok((
        SdImageBuffer {
            width: response.width,
            height: response.height,
            rgba: response.rgba,
        },
        response.device_label,
    ))
}

/// Executes an async gRPC future on `runtime` with a hard wall-clock `timeout` AND
/// 100 ms cooperative polling of `cancel_flag`, so blocking remote diffusion calls never
/// hang the UI or ignore Cancel.
fn run_cancellable_rpc<T, F>(
    runtime: &tokio::runtime::Runtime,
    cancel_flag: &Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    timeout: std::time::Duration,
    label: &str,
    fut: F,
) -> Result<T, String>
where
    F: std::future::Future<Output = Result<T, String>>,
{
    check_cancelled(cancel_flag)?;
    let cancel_opt = cancel_flag.clone();
    runtime.block_on(async move {
        let cancel_wait = async {
            match cancel_opt {
                Some(flag) => loop {
                    if flag.load(Ordering::SeqCst) {
                        return;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                },
                None => std::future::pending::<()>().await,
            }
        };
        tokio::select! {
            _ = cancel_wait => Err("Generation cancelled by user.".to_string()),
            res = tokio::time::timeout(timeout, fut) => match res {
                Ok(inner) => inner,
                Err(_) => Err(format!(
                    "{label} timed out after {}s",
                    timeout.as_secs()
                )),
            }
        }
    })
}

fn decode_vae_on_worker(
    endpoint: &str,
    model_path: &Path,
    session_id: &str,
    scaled_latents_f32: &Tensor,
    cancel_flag: &Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
) -> Result<(SdImageBuffer, String), String> {
    check_cancelled(cancel_flag)?;
    let (batch, channels, latent_height, latent_width) = scaled_latents_f32
        .dims4()
        .map_err(|e| format!("Remote VAE latent shape error: {e}"))?;
    if batch != 1 || channels != 4 {
        return Err(format!(
            "Remote VAE decode expects shape [1, 4, height, width], got [{batch}, {channels}, {latent_height}, {latent_width}]"
        ));
    }
    let latent_f32 = tensor_to_f32_le_bytes(scaled_latents_f32)?;
    let model_reference = crate::training::distributed::logical_worker_asset_reference(model_path);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Failed to build remote VAE runtime: {e}"))?;
    let endpoint_owned = endpoint.to_string();
    let session_owned = session_id.to_string();
    let response = run_cancellable_rpc(
        &runtime,
        cancel_flag,
        std::time::Duration::from_secs(90),
        &format!("Remote VAE decode on {endpoint}"),
        async move {
            let mut client =
                crate::training::distributed::DistributedCoordinatorClient::connect(&endpoint_owned)
                    .await
                    .map_err(|e| format!("Failed to connect to VAE worker {endpoint_owned}: {e}"))?;
            match client.terminate_diffusion_worker(&session_owned).await {
                Ok(true) => {}
                Ok(false) => {
                    tracing::debug!(
                        session_id = session_owned,
                        endpoint = endpoint_owned,
                        "Remote diffusion session already released before VAE decode"
                    );
                }
                Err(e) => {
                    tracing::warn!(
                        session_id = session_owned,
                        endpoint = endpoint_owned,
                        error = %e,
                        "Best-effort remote UNet release before VAE decode returned error; proceeding to DecodeDiffusionVae"
                    );
                }
            }
            client
                .decode_diffusion_vae(
                    &model_reference,
                    latent_height as u32,
                    latent_width as u32,
                    latent_f32,
                )
                .await
                .map_err(|e| format!("Remote VAE decode failed on {endpoint_owned}: {e}"))
        },
    )?;
    check_cancelled(cancel_flag)?;
    validate_worker_vae_response(response, latent_height, latent_width)
}

/// Encodes an F32 image tensor `(1, 3, H, W)` to unscaled latent `(1, 4, H/8, W/8)` using
/// direct VAE encode up to 512px and overlapped cosine-feathered tiled FP32 VAE encode above 512px.
pub(crate) fn vae_encode_fp32_auto(
    vae: &AutoEncoderKL,
    img_f32: &Tensor,
    device: &Device,
) -> Result<Tensor, String> {
    let (_, _, h, w) = img_f32
        .dims4()
        .map_err(|e| format!("VAE encode image shape error: {e}"))?;
    const DIRECT_MAX_PX: usize = 512;
    if h <= DIRECT_MAX_PX && w <= DIRECT_MAX_PX {
        let z = vae
            .encode(img_f32)
            .and_then(|dist| dist.sample())
            .map_err(|e| format!("VAE encode init image failed: {e}"))?;
        let _ = device.synchronize();
        return Ok(z);
    }

    let tile_px = 576usize;
    let overlap_px = 96usize;
    let tile_h = tile_px.min(h);
    let tile_w = tile_px.min(w);
    let ys = compute_tile_starts(h, tile_h, overlap_px.min(tile_h / 2));
    let xs = compute_tile_starts(w, tile_w, overlap_px.min(tile_w / 2));

    let lh = h / 8;
    let lw = w / 8;
    let plane = lh * lw;
    let mut acc = vec![0.0f32; 4 * plane];
    let mut w_acc = vec![0.0f32; plane];

    for (yi, &y0) in ys.iter().enumerate() {
        let ly0 = y0 / 8;
        let lth = tile_h / 8;
        let left_y_ov = if yi > 0 {
            ((ys[yi - 1] + tile_h).saturating_sub(y0)) / 8
        } else {
            0
        };
        let right_y_ov = if yi + 1 < ys.len() {
            ((y0 + tile_h).saturating_sub(ys[yi + 1])) / 8
        } else {
            0
        };
        let wy = build_tile_1d_weights(lth, left_y_ov, right_y_ov);

        for (xi, &x0) in xs.iter().enumerate() {
            let lx0 = x0 / 8;
            let ltw = tile_w / 8;
            let left_x_ov = if xi > 0 {
                ((xs[xi - 1] + tile_w).saturating_sub(x0)) / 8
            } else {
                0
            };
            let right_x_ov = if xi + 1 < xs.len() {
                ((x0 + tile_w).saturating_sub(xs[xi + 1])) / 8
            } else {
                0
            };
            let wx = build_tile_1d_weights(ltw, left_x_ov, right_x_ov);

            let img_tile = img_f32
                .narrow(2, y0, tile_h)
                .and_then(|t| t.narrow(3, x0, tile_w))
                .and_then(|t| t.contiguous())
                .map_err(|e| format!("Tiled VAE encode slice error: {e}"))?;
            let lat_tile = vae
                .encode(&img_tile)
                .and_then(|dist| dist.sample())
                .map_err(|e| format!("Tiled VAE encode error at ({x0},{y0}): {e}"))?;
            let lat_cpu = lat_tile
                .to_device(&Device::Cpu)
                .and_then(|t| t.to_dtype(DType::F32))
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| format!("Tiled VAE encode readback error: {e}"))?;
            drop(lat_tile);
            drop(img_tile);
            let _ = device.synchronize();

            let tile_plane = lth * ltw;
            for (ty, &wy_v) in wy.iter().enumerate().take(lth) {
                let dst_row = (ly0 + ty) * lw + lx0;
                let src_row = ty * ltw;
                for (tx, &wx_v) in wx.iter().enumerate().take(ltw) {
                    let w = wy_v * wx_v;
                    let dst_idx = dst_row + tx;
                    let src_idx = src_row + tx;
                    w_acc[dst_idx] += w;
                    for c in 0..4 {
                        acc[c * plane + dst_idx] += lat_cpu[c * tile_plane + src_idx] * w;
                    }
                }
            }
        }
    }

    for idx in 0..plane {
        let inv = 1.0 / w_acc[idx].max(1e-6);
        for c in 0..4 {
            acc[c * plane + idx] *= inv;
        }
    }

    Tensor::from_vec(acc, (1, 4, lh, lw), device)
        .map_err(|e| format!("Tiled VAE encode output tensor error: {e}"))
}

/// Resizes a grayscale inpainting mask `(w, h, luma)` to latent resolution `(1, 1, lh, lw)`
/// returning `(mask, inv_mask)` in `dtype` on `device`, where `mask = 1.0` regenerates and
/// `inv_mask = 1.0 - mask` preserves the original `init_image` latent.
pub(crate) fn prepare_latent_inpaint_mask(
    mask_w: u32,
    mask_h: u32,
    pixels: &[u8],
    lw: usize,
    lh: usize,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor), String> {
    if mask_w == 0 || mask_h == 0 || pixels.len() != (mask_w as usize) * (mask_h as usize) {
        return Err(format!(
            "Invalid inpaint mask dimensions {}x{} (got {} bytes)",
            mask_w,
            mask_h,
            pixels.len()
        ));
    }
    let gray = image::GrayImage::from_raw(mask_w, mask_h, pixels.to_vec())
        .ok_or_else(|| "Failed to construct grayscale inpaint mask".to_string())?;
    let resized = image::imageops::resize(
        &gray,
        lw as u32,
        lh as u32,
        image::imageops::FilterType::Triangle,
    );
    let mut m_vec = Vec::with_capacity(lh * lw);
    let mut inv_vec = Vec::with_capacity(lh * lw);
    for &p in resized.as_raw() {
        let m = (p as f32 / 255.0).clamp(0.0, 1.0);
        m_vec.push(m);
        inv_vec.push(1.0 - m);
    }
    let mask_t = Tensor::from_vec(m_vec, (1, 1, lh, lw), device)
        .and_then(|t| t.to_dtype(dtype))
        .map_err(|e| format!("Inpaint mask tensor error: {e}"))?;
    let inv_mask_t = Tensor::from_vec(inv_vec, (1, 1, lh, lw), device)
        .and_then(|t| t.to_dtype(dtype))
        .map_err(|e| format!("Inpaint inverse mask tensor error: {e}"))?;
    Ok((mask_t, inv_mask_t))
}

/// Extracts a preprocessed RGB control map (`canny`, `softedge`, `depth`, or `reference`)
/// as an F32 tensor `(1, 3, height, width)` in `[-1.0, 1.0]` and encodes it into latent space
/// for structural/reference guidance during early denoising steps.
pub(crate) fn extract_control_map_chw(
    image_path: &Path,
    mode: &str,
    width: usize,
    height: usize,
) -> Result<Vec<f32>, String> {
    let img = image::open(image_path)
        .map_err(|e| format!("Failed opening control image {}: {e}", image_path.display()))?;
    let rgb = img
        .resize_exact(
            width as u32,
            height as u32,
            image::imageops::FilterType::Lanczos3,
        )
        .to_rgb8();
    let raw = rgb.as_raw();
    let plane = width * height;
    let mut chw = vec![0.0f32; 3 * plane];

    match mode.trim().to_ascii_lowercase().as_str() {
        "reference" | "ip_adapter" => {
            for idx in 0..plane {
                chw[idx] = (raw[3 * idx] as f32 / 127.5) - 1.0;
                chw[plane + idx] = (raw[3 * idx + 1] as f32 / 127.5) - 1.0;
                chw[2 * plane + idx] = (raw[3 * idx + 2] as f32 / 127.5) - 1.0;
            }
        }
        "depth" => {
            let mut luma = vec![0.0f32; plane];
            for idx in 0..plane {
                luma[idx] = (0.299 * raw[3 * idx] as f32
                    + 0.587 * raw[3 * idx + 1] as f32
                    + 0.114 * raw[3 * idx + 2] as f32)
                    / 255.0;
            }
            for y in 0..height {
                for x in 0..width {
                    let mut sum = 0.0f32;
                    let mut cnt = 0.0f32;
                    for dy in -1isize..=1 {
                        let ny = (y as isize + dy).clamp(0, height as isize - 1) as usize;
                        for dx in -1isize..=1 {
                            let nx = (x as isize + dx).clamp(0, width as isize - 1) as usize;
                            sum += luma[ny * width + nx];
                            cnt += 1.0;
                        }
                    }
                    let v = (sum / cnt) * 2.0 - 1.0;
                    let idx = y * width + x;
                    chw[idx] = v;
                    chw[plane + idx] = v;
                    chw[2 * plane + idx] = v;
                }
            }
        }
        other => {
            let is_canny = other != "softedge";
            let mut luma = vec![0.0f32; plane];
            for idx in 0..plane {
                luma[idx] = (0.299 * raw[3 * idx] as f32
                    + 0.587 * raw[3 * idx + 1] as f32
                    + 0.114 * raw[3 * idx + 2] as f32)
                    / 255.0;
            }
            for y in 0..height {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(height - 1);
                for x in 0..width {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(width - 1);
                    let tl = luma[ym * width + xm];
                    let tc = luma[ym * width + x];
                    let tr = luma[ym * width + xp];
                    let ml = luma[y * width + xm];
                    let mr = luma[y * width + xp];
                    let bl = luma[yp * width + xm];
                    let bc = luma[yp * width + x];
                    let br = luma[yp * width + xp];
                    let gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
                    let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
                    let mag = (gx * gx + gy * gy).sqrt().min(1.0);
                    let edge = if is_canny {
                        if mag > 0.24 {
                            1.0
                        } else {
                            0.0
                        }
                    } else {
                        mag
                    };
                    let v = edge * 2.0 - 1.0;
                    let idx = y * width + x;
                    chw[idx] = v;
                    chw[plane + idx] = v;
                    chw[2 * plane + idx] = v;
                }
            }
        }
    }
    Ok(chw)
}

fn encode_control_image_latent(
    image_path: &Path,
    mode: &str,
    vae: &AutoEncoderKL,
    width: usize,
    height: usize,
    vae_scale: f32,
    dtype: DType,
    device: &Device,
) -> Result<Tensor, String> {
    let chw = extract_control_map_chw(image_path, mode, width, height)?;
    let img_t = Tensor::from_vec(chw, (1, 3, height, width), device).map_err(|e| e.to_string())?;
    let z = vae_encode_fp32_auto(vae, &img_t, device)?;
    let z = scale_tensor_f32(&z, vae_scale)
        .map_err(|e| format!("ControlNet latent encode error: {e}"))?;
    z.to_dtype(dtype)
        .map_err(|e| format!("ControlNet latent encode error: {e}"))
}

/// Applies noise-matched ControlNet/Reference structural guidance during the first 65% of denoising.
#[allow(clippy::too_many_arguments)]
fn apply_control_guidance_step(
    latents: &Tensor,
    control_latent: &Tensor,
    base_noise: &Tensor,
    scheduler: &dyn Scheduler,
    next_t: usize,
    step_idx: usize,
    total_steps: usize,
    strength: f32,
    dtype: DType,
) -> Result<Tensor, String> {
    let s = strength.clamp(0.0, 1.5);
    if s <= 1e-4 || total_steps <= 1 {
        return Ok(latents.clone());
    }
    let progress = (step_idx + 1) as f32 / (total_steps as f32);
    if progress > 0.65 {
        return Ok(latents.clone());
    }
    let decay = (1.0 - (progress / 0.65)).powf(1.5);
    let alpha = (s * 0.22 * decay).clamp(0.0, 0.35);
    if alpha <= 1e-4 {
        return Ok(latents.clone());
    }
    let noise_cast = base_noise.to_dtype(dtype).map_err(|e| e.to_string())?;
    let ctrl_noised = scheduler
        .add_noise(control_latent, noise_cast, next_t)
        .map_err(|e| format!("Control guidance add_noise error: {e}"))?;
    let kept = scale_tensor_f32(latents, 1.0 - alpha)?;
    let pulled = scale_tensor_f32(&ctrl_noised, alpha)?;
    (&kept + &pulled).map_err(|e| e.to_string())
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
            // Route all euler_ancestral schedules through seeded KDiffusionScheduler
            // for deterministic, reproducible sampling.
            let k_sched = match sched_norm.as_str() {
                "karras" => KSigmaSchedule::Karras,
                "exponential" | "exp" => KSigmaSchedule::Exponential,
                "sgm_uniform" | "sgm" => KSigmaSchedule::SgmUniform,
                "beta" | "cosine" => KSigmaSchedule::Beta,
                "trailing" => KSigmaSchedule::Trailing,
                "linspace" | "linear" => KSigmaSchedule::Linspace,
                "normal" => KSigmaSchedule::Normal,
                _ => {
                    return Err(format!(
                        "Unsupported scheduler '{scheduler}' for sampler 'euler_ancestral'; supported: karras, exponential, sgm_uniform, beta, normal, trailing, linspace, cosine, linear"
                    ));
                }
            };
            Ok(Box::new(KDiffusionScheduler::new(
                KSamplerKind::EulerAncestral,
                k_sched,
                steps,
                seed,
            )))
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
            // Explicit SD1.5/SDXL sigma bounds (sigma_min=0.0292, sigma_max=14.6146, rho=7.0)
            // instead of Candle's EDM defaults (sigma_max=80.0 / 10.0).
            let sd_karras = KarrasSigmaSchedule {
                sigma_min: 0.0292,
                sigma_max: 14.6146,
                rho: 7.0,
            };
            let (sigma_schedule, timestep_schedule) = match sched_norm.as_str() {
                "karras" => (
                    SigmaSchedule::Karras(sd_karras),
                    TimestepSchedule::FromSigmas,
                ),
                // Candle's `ExponentialSigmaSchedule` has private EDM-only bounds (0.1..80.0),
                // while `KarrasSigmaSchedule` with large `rho` converges to the exact geometric
                // (log-linear exponential) curve on `[0.0292, 14.6146]` (within 0.4% at rho=1000,
                // vs rho=1.0 which is linear).
                "exponential" => (
                    SigmaSchedule::Karras(KarrasSigmaSchedule {
                        sigma_min: 0.0292,
                        sigma_max: 14.6146,
                        rho: 1000.0,
                    }),
                    TimestepSchedule::FromSigmas,
                ),
                "normal" | "linspace" => (
                    SigmaSchedule::Karras(sd_karras),
                    TimestepSchedule::Linspace,
                ),
                _ => {
                    return Err(format!(
                        "Unsupported scheduler '{scheduler}' for sampler 'unipc'; supported: karras, exponential, normal, linspace"
                    ));
                }
            };
            let inner = UniPCSchedulerConfig {
                sigma_schedule,
                timestep_schedule,
                ..Default::default()
            }
            .build(steps)
            .map_err(|e| format!("Scheduler error: {e}"))?;
            // Wrap in CpuRoundTripScheduler so Candle's F64 UniPC ops never crash Metal.
            Ok(Box::new(CpuRoundTripScheduler { inner }))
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

/// Selects the coordinator-side Candle device.
///
/// Even when CFG-splitting with a remote diffusion worker, prefer Apple Metal FP16 on macOS:
/// Apple Silicon shares unified memory between CPU and GPU, so CPU FP32 consumes ~2x MORE RAM
/// (~3.4 GB vs ~1.7 GB for SD1.5 UNet) while running ~15-20x slower (~5.5 s/step vs ~0.3 s/step)
/// and stalling the remote GPU between steps. Set `ZIGMA_COORDINATOR_CPU=1` to force CPU FP32.
pub(crate) fn select_coordinator_device(
    remote_worker_active: bool,
) -> (Device, DType, &'static str) {
    if remote_worker_active
        && std::env::var("ZIGMA_COORDINATOR_CPU")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
    {
        return (Device::Cpu, DType::F32, "CPU Coordinator (Remote Offload)");
    }
    select_candle_device()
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
                            // In SDXL, up_blocks.0 (idx 0..=2) and up_blocks.1 (idx 3..=5)
                            // carry attentions on sub-module 1 for all 3 layers (including
                            // layer_id == 2, where the upsampler sits on sub-module 2).
                            return format!("up_blocks.{block_id}.attentions.{layer_id}.{tail}");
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
    let mut loaded_count = 0usize;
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
            loaded_count += 1;
            if loaded_count.is_multiple_of(32) {
                sync_metal_buffers(device);
            }
        }
    }
    drop(mmap);
    sync_metal_buffers(device);
    if unet_map.is_empty() {
        return Err(format!(
            "No model.diffusion_model.* tensors in {}",
            model_path.display()
        ));
    }
    if let Some(lora) = lora_path {
        if lora.is_file() {
            let mut empty_clip = HashMap::new();
            let mut empty_clip2 = HashMap::new();
            let _ = apply_lora_to_maps(
                lora,
                lora_scale,
                &mut empty_clip,
                &mut empty_clip2,
                &mut unet_map,
                is_sdxl,
                device,
                dtype,
            )?;
        }
    }
    let vs_unet = VarBuilder::from_tensors(unet_map, dtype, device);
    let cfg = if is_sdxl {
        sdxl_unet_config(None)
    } else {
        sd15_unet_config()
    };
    UNet2DConditionModel::new(vs_unet, 4, 4, false, cfg)
        .map_err(|e| format!("Failed to build UNet2D: {e}"))
}

/// Loads an SD1.5 or SDXL `SdxlUNet2D` (with `add_embedding` when present) for remote diffusion workers.
pub fn load_sdxl_unet_from_safetensors(
    model_path: &Path,
    lora_path: Option<&Path>,
    lora_scale: f32,
    device: &Device,
    dtype: DType,
) -> Result<crate::inference::sdxl_unet::SdxlUNet2D, String> {
    let mmap = unsafe { candle::safetensors::MmapedSafetensors::new(model_path) }
        .map_err(|e| format!("Failed to mmap safetensors {}: {e}", model_path.display()))?;
    let all_names: Vec<String> = mmap.tensors().into_iter().map(|(n, _)| n).collect();
    let is_sdxl = all_names
        .iter()
        .any(|n| n.starts_with("conditioner.embedders.1.") || n.contains("add_embedding"));

    let mut unet_map = HashMap::new();
    let mut loaded_count = 0usize;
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
            loaded_count += 1;
            if loaded_count.is_multiple_of(32) {
                sync_metal_buffers(device);
            }
        }
    }
    drop(mmap);
    sync_metal_buffers(device);
    if unet_map.is_empty() {
        return Err(format!(
            "No model.diffusion_model.* tensors in {}",
            model_path.display()
        ));
    }
    if let Some(lora) = lora_path {
        if lora.is_file() {
            let mut empty_clip = HashMap::new();
            let mut empty_clip2 = HashMap::new();
            let _ = apply_lora_to_maps(
                lora,
                lora_scale,
                &mut empty_clip,
                &mut empty_clip2,
                &mut unet_map,
                is_sdxl,
                device,
                dtype,
            )?;
        }
    }
    let has_add_embedding = unet_map.contains_key("add_embedding.linear_1.weight");
    let vs_unet = VarBuilder::from_tensors(unet_map, dtype, device);
    let cfg = if is_sdxl {
        sdxl_unet_config(None)
    } else {
        sd15_unet_config()
    };
    crate::inference::sdxl_unet::SdxlUNet2D::new(vs_unet, 4, 4, false, has_add_embedding, cfg)
        .map_err(|e| format!("Failed to build SdxlUNet2D: {e}"))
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
    // Walk up from the CWD: `cargo test`/tooling run from a crate directory
    // (e.g. zigma-core/), where the workspace-root assets/ is one level up.
    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
            candidates.push(ancestor.join("assets/clip_tokenizer"));
        }
    }
    // Walk up from the executable: covers the macOS app bundle
    // (Contents/MacOS -> ../Resources/assets/...) and dev binaries in target/.
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            for ancestor in exe_dir.ancestors() {
                candidates.push(ancestor.join("assets/clip_tokenizer"));
                candidates.push(ancestor.join("Resources/assets/clip_tokenizer"));
            }
        }
    }
    let searched: Vec<String> = candidates.iter().map(|d| d.display().to_string()).collect();
    let dir = candidates
        .into_iter()
        .find(|d| d.join("vocab.json").is_file() && d.join("merges.txt").is_file())
        .ok_or_else(|| {
            format!(
                "CLIP tokenizer vocab.json / merges.txt not found (searched: {}); set ZIGMA_CLIP_TOKENIZER_DIR or ZIGMA_WORKSPACE_DIR to the workspace root containing assets/clip_tokenizer",
                searched.join(", ")
            )
        })?;

    let bpe = BPE::from_file(
        &dir.join("vocab.json").to_string_lossy(),
        &dir.join("merges.txt").to_string_lossy(),
    )
    .end_of_word_suffix("</w>".into())
    .build()
    .map_err(|e| format!("Failed to build CLIP BPE tokenizer: {e}"))?;

    let mut tok = tokenizers::Tokenizer::new(bpe);
    tok.with_normalizer(Some(tokenizers::normalizers::Sequence::new(vec![
        tokenizers::normalizers::NFC.into(),
        tokenizers::normalizers::Lowercase.into(),
    ])));
    let clip_split = tokenizers::pre_tokenizers::split::Split::new(
        tokenizers::pre_tokenizers::split::SplitPattern::Regex(
            r"'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+".into(),
        ),
        tokenizers::SplitDelimiterBehavior::Removed,
        true,
    )
    .map_err(|e| format!("Failed to build CLIP regex pre-tokenizer: {e}"))?;
    tok.with_pre_tokenizer(Some(clip_split));
    tok.add_special_tokens(&[
        AddedToken::from("<|startoftext|>", true),
        AddedToken::from("<|endoftext|>", true),
    ]);
    // Do not truncate at 75 tokens here; `tokenize_weighted_chunks` splits prompts
    // into 75-token chunks (up to MAX_CLIP_CHUNKS) for long-prompt conditioning.
    let _ = tok.with_truncation(None);
    tok.with_padding(None);
    Ok(tok)
}

const MAX_CLIP_CHUNKS: usize = 4;

/// Parses A1111/ComfyUI prompt emphasis syntax into `(text, weight)` segments:
/// - `(text)` multiplies weight by `1.1`, `((text))` by `1.21`, etc.
/// - `(text:1.35)` multiplies weight by `1.35` (clamped to `[0.0, 5.0]`).
/// - `[text]` divides weight by `1.1`.
/// - `\(`, `\)`, `\[`, `\]`, `\\` escape literal delimiters.
pub(crate) fn parse_prompt_weights(prompt: &str) -> Vec<(String, f32)> {
    const ROUND_MULT: f32 = 1.1;
    const SQUARE_MULT: f32 = 1.0 / 1.1;

    let mut res: Vec<(String, f32)> = Vec::new();
    let mut round_brackets: Vec<usize> = Vec::new();
    let mut square_brackets: Vec<usize> = Vec::new();
    let mut current = String::new();

    let flush = |cur: &mut String, out: &mut Vec<(String, f32)>| {
        if !cur.is_empty() {
            out.push((std::mem::take(cur), 1.0));
        }
    };
    let multiply_range = |out: &mut [(String, f32)], start: usize, mult: f32| {
        for item in out.iter_mut().skip(start) {
            item.1 *= mult;
        }
    };

    let mut chars = prompt.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                if let Some(next_ch) = chars.next() {
                    current.push(next_ch);
                }
            }
            '(' => {
                flush(&mut current, &mut res);
                round_brackets.push(res.len());
            }
            '[' => {
                flush(&mut current, &mut res);
                square_brackets.push(res.len());
            }
            ')' => {
                flush(&mut current, &mut res);
                if let Some(start) = round_brackets.pop() {
                    let mut mult = ROUND_MULT;
                    if res.len() > start {
                        if let Some(last) = res.last_mut() {
                            if let Some(colon_pos) = last.0.rfind(':') {
                                let weight_str = last.0[colon_pos + 1..].trim();
                                if !weight_str.is_empty() {
                                    if let Ok(parsed) = weight_str.parse::<f32>() {
                                        if parsed.is_finite() {
                                            mult = parsed.clamp(0.0, 5.0);
                                            last.0.truncate(colon_pos);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    multiply_range(&mut res, start, mult);
                } else {
                    current.push(')');
                }
            }
            ']' => {
                flush(&mut current, &mut res);
                if let Some(start) = square_brackets.pop() {
                    multiply_range(&mut res, start, SQUARE_MULT);
                } else {
                    current.push(']');
                }
            }
            other => current.push(other),
        }
    }
    flush(&mut current, &mut res);

    for start in round_brackets {
        multiply_range(&mut res, start, ROUND_MULT);
    }
    for start in square_brackets {
        multiply_range(&mut res, start, SQUARE_MULT);
    }

    // Merge adjacent segments with matching weights and drop empty spans.
    let mut merged: Vec<(String, f32)> = Vec::with_capacity(res.len().max(1));
    for (text, weight) in res {
        if text.is_empty() {
            continue;
        }
        if let Some(prev) = merged.last_mut() {
            if (prev.1 - weight).abs() < 1e-5 {
                prev.0.push_str(&text);
                continue;
            }
        }
        merged.push((text, weight));
    }
    if merged.is_empty() {
        merged.push((String::new(), 1.0));
    }
    merged
}

struct WeightedClipChunk {
    ids: [u32; 77],
    weights: [f32; 77],
    eos_idx: usize,
}

fn tokenize_weighted_chunks(
    tok: &tokenizers::Tokenizer,
    prompt: &str,
    pad_id: u32,
    min_chunks: usize,
) -> Result<Vec<WeightedClipChunk>, String> {
    const BOS: u32 = 49406;
    const EOS: u32 = 49407;
    let segments = parse_prompt_weights(prompt);
    let mut weighted_tokens: Vec<(u32, f32)> = Vec::new();
    let max_tokens = MAX_CLIP_CHUNKS * 75;

    for (seg_text, weight) in segments {
        if seg_text.is_empty() {
            continue;
        }
        let enc = tok
            .encode(seg_text.as_str(), false)
            .map_err(|e| format!("CLIP encode error: {e}"))?;
        for &id in enc.get_ids() {
            if weighted_tokens.len() >= max_tokens {
                break;
            }
            weighted_tokens.push((id, weight));
        }
        if weighted_tokens.len() >= max_tokens {
            break;
        }
    }

    let natural_chunks = weighted_tokens.len().div_ceil(75).max(1);
    let total_chunks = natural_chunks.max(min_chunks.clamp(1, MAX_CLIP_CHUNKS));
    let mut chunks = Vec::with_capacity(total_chunks);

    for chunk_idx in 0..total_chunks {
        let start = chunk_idx * 75;
        let end = ((chunk_idx + 1) * 75).min(weighted_tokens.len());
        let slice = if start < weighted_tokens.len() {
            &weighted_tokens[start..end]
        } else {
            &[]
        };

        let mut ids = [pad_id; 77];
        let mut weights = [1.0f32; 77];
        ids[0] = BOS;
        for (i, &(tok_id, w)) in slice.iter().enumerate() {
            ids[1 + i] = tok_id;
            weights[1 + i] = w;
        }
        let eos_idx = (1 + slice.len()).min(76);
        ids[eos_idx] = EOS;
        chunks.push(WeightedClipChunk {
            ids,
            weights,
            eos_idx,
        });
    }

    Ok(chunks)
}

pub(crate) fn prompt_chunk_count(
    tok: &tokenizers::Tokenizer,
    prompt: &str,
) -> Result<usize, String> {
    Ok(tokenize_weighted_chunks(tok, prompt, 49407, 1)?.len())
}

/// Applies A1111-style per-token emphasis scaling with mean-preserving normalization
/// so emphasized/de-emphasized prompts preserve overall conditioning magnitude.
fn apply_chunk_token_weights(
    hidden: &Tensor,
    weights: &[f32; 77],
    device: &Device,
) -> Result<Tensor, String> {
    if weights.iter().all(|w| (w - 1.0).abs() < 1e-5) {
        return Ok(hidden.clone());
    }
    let orig_dtype = hidden.dtype();
    let z = hidden
        .to_dtype(DType::F32)
        .map_err(|e| format!("CLIP weight F32 cast error: {e}"))?;
    let orig_mean = z
        .mean_all()
        .and_then(|t| t.to_scalar::<f32>())
        .map_err(|e| format!("CLIP orig_mean error: {e}"))?;
    let w_tensor = Tensor::from_slice(weights, (1, 77, 1), device)
        .map_err(|e| format!("CLIP weight tensor error: {e}"))?;
    let z_weighted = z
        .broadcast_mul(&w_tensor)
        .map_err(|e| format!("CLIP weight mul error: {e}"))?;
    let new_mean = z_weighted
        .mean_all()
        .and_then(|t| t.to_scalar::<f32>())
        .map_err(|e| format!("CLIP new_mean error: {e}"))?;
    let normalized = if new_mean.abs() > 1e-6 && orig_mean.abs() > 1e-6 {
        let ratio = (orig_mean / new_mean) as f64;
        if ratio.is_finite() && (0.1..=10.0).contains(&ratio) {
            (z_weighted * ratio).map_err(|e| format!("CLIP mean norm error: {e}"))?
        } else {
            z_weighted
        }
    } else {
        z_weighted
    };
    normalized
        .to_dtype(orig_dtype)
        .map_err(|e| format!("CLIP weight dtype restore error: {e}"))
}

pub(crate) fn encode_clip_prompt(
    tok: &tokenizers::Tokenizer,
    clip: &ClipTextTransformer,
    prompt: &str,
    device: &Device,
) -> Result<Tensor, String> {
    encode_clip_prompt_chunked(tok, clip, prompt, 1, device)
}

pub(crate) fn encode_clip_prompt_chunked(
    tok: &tokenizers::Tokenizer,
    clip: &ClipTextTransformer,
    prompt: &str,
    min_chunks: usize,
    device: &Device,
) -> Result<Tensor, String> {
    let chunks = tokenize_weighted_chunks(tok, prompt, 49407, min_chunks)?;
    let mut encoded = Vec::with_capacity(chunks.len());
    for chunk in &chunks {
        let input = Tensor::new(chunk.ids.as_slice(), device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format!("CLIP tensor error: {e}"))?;
        let z = clip
            .forward(&input)
            .map_err(|e| format!("CLIP forward error: {e}"))?;
        encoded.push(apply_chunk_token_weights(&z, &chunk.weights, device)?);
    }
    if encoded.len() == 1 {
        Ok(encoded.swap_remove(0))
    } else {
        let refs: Vec<&Tensor> = encoded.iter().collect();
        Tensor::cat(&refs, 1).map_err(|e| format!("CLIP multi-chunk concat error: {e}"))
    }
}

/// Encodes a prompt for SDXL with A1111 weighting & >77-token chunking:
/// - returns `(penultimate_hidden_states, chunk0_eos_final_ln_hidden)`
/// - uses `pad_id = 49407` for CLIP-1 and `pad_id = 0` for OpenCLIP-2 (after the single EOS token).
pub(crate) fn encode_sdxl_clip_prompt_chunked(
    tok: &tokenizers::Tokenizer,
    clip: &ClipTextTransformer,
    prompt: &str,
    pad_id: u32,
    min_chunks: usize,
    device: &Device,
) -> Result<(Tensor, Tensor), String> {
    let chunks = tokenize_weighted_chunks(tok, prompt, pad_id, min_chunks)?;
    let mut encoded = Vec::with_capacity(chunks.len());
    let mut first_eos: Option<Tensor> = None;

    for (idx, chunk) in chunks.iter().enumerate() {
        let input = Tensor::new(chunk.ids.as_slice(), device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format!("CLIP tensor error: {e}"))?;
        let (final_hidden, penultimate) = clip
            .forward_until_encoder_layer(&input, usize::MAX, -2)
            .map_err(|e| format!("SDXL CLIP forward error: {e}"))?;
        if idx == 0 {
            let eos_vec = final_hidden
                .i((0, chunk.eos_idx))
                .and_then(|t| t.unsqueeze(0))
                .map_err(|e| format!("SDXL CLIP pooled EOS slice error: {e}"))?;
            first_eos = Some(eos_vec);
        }
        encoded.push(apply_chunk_token_weights(
            &penultimate,
            &chunk.weights,
            device,
        )?);
    }

    let hidden = if encoded.len() == 1 {
        encoded.swap_remove(0)
    } else {
        let refs: Vec<&Tensor> = encoded.iter().collect();
        Tensor::cat(&refs, 1).map_err(|e| format!("SDXL CLIP multi-chunk concat error: {e}"))?
    };
    let eos_vec = first_eos.ok_or_else(|| "SDXL CLIP produced no chunks".to_string())?;
    Ok((hidden, eos_vec))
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
/// Supports both Diffusers-style (`down_blocks_*`, `mid_block_*`, `up_blocks_*`) and
/// LDM-style SD1.5/SDXL keys (`input_blocks_*`, `middle_block_*`, `output_blocks_*`).
pub fn kohya_base_to_unet_weight_key(base: &str) -> Option<String> {
    kohya_base_to_unet_weight_key_for_arch(base, false)
}

pub fn kohya_base_to_unet_weight_key_for_arch(base: &str, is_sdxl: bool) -> Option<String> {
    let rest = base.strip_prefix("lora_unet_")?;

    // LDM-style Kohya keys (standard for SDXL & Kohya sd-scripts):
    // e.g. lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q
    if rest.starts_with("input_blocks_")
        || rest.starts_with("middle_block_")
        || rest.starts_with("output_blocks_")
    {
        let dotted = rest
            .replace("input_blocks_", "input_blocks.")
            .replace("middle_block_", "middle_block.")
            .replace("output_blocks_", "output_blocks.")
            .replace("_transformer_blocks_", ".transformer_blocks.")
            .replace("_attn1_", ".attn1.")
            .replace("_attn2_", ".attn2.")
            .replace("_ff_net_0_proj", ".ff.net.0.proj")
            .replace("_ff_net_", ".ff.net.")
            .replace("_to_out_0", ".to_out.0")
            .replace("_proj_in", ".proj_in")
            .replace("_proj_out", ".proj_out")
            .replace("_in_layers_", ".in_layers.")
            .replace("_out_layers_", ".out_layers.")
            .replace("_emb_layers_", ".emb_layers.")
            .replace("_skip_connection", ".skip_connection")
            .replace("_op", ".op")
            .replace("_conv", ".conv");
        // Convert leading numeric block indices like `input_blocks.4_1.` -> `input_blocks.4.1.`
        let mut ldm_key = String::with_capacity(dotted.len() + 24);
        ldm_key.push_str("model.diffusion_model.");
        let bytes = dotted.as_bytes();
        for i in 0..bytes.len() {
            if bytes[i] == b'_'
                && i > 0
                && i + 1 < bytes.len()
                && bytes[i - 1].is_ascii_digit()
                && bytes[i + 1].is_ascii_digit()
            {
                ldm_key.push('.');
            } else {
                ldm_key.push(bytes[i] as char);
            }
        }
        ldm_key.push_str(".weight");
        let mapped = if is_sdxl {
            remap_sdxl_unet_key(&ldm_key)
        } else {
            remap_unet_key(&ldm_key)
        };
        return Some(mapped);
    }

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
        .replace("_ff_net_0_proj", ".ff.net.0.proj")
        .replace("_ff_net_", ".ff.net.")
        .replace(".to_out_0", ".to_out.0")
        .replace("_to_out_0", ".to_out.0")
        .replace("_proj_in", ".proj_in")
        .replace("_proj_out", ".proj_out")
        .replace("_conv1", ".conv1")
        .replace("_conv2", ".conv2")
        .replace("_conv_shortcut", ".conv_shortcut")
        .replace("_time_emb_proj", ".time_emb_proj");
    Some(format!("{candidate}.weight"))
}

fn kohya_base_to_clip_weight_key(rest: &str) -> String {
    let candidate = format!(
        "text_model.{}",
        rest.replace("encoder_layers_", "encoder.layers.")
            .replace("_self_attn_", ".self_attn.")
            .replace("_mlp_", ".mlp.")
    );
    format!("{candidate}.weight")
}

fn add_lora_delta_to_tensor(orig: &mut Tensor, delta: &Tensor) -> bool {
    if orig.dims() == delta.dims() {
        if let Ok(updated) = orig.broadcast_add(delta) {
            *orig = updated;
            return true;
        }
    } else if orig.rank() == 2 && delta.rank() == 4 {
        if let Ok((oc, ic, 1, 1)) = delta.dims4() {
            if let Ok(d2) = delta.reshape((oc, ic)) {
                if orig.dims() == d2.dims() {
                    if let Ok(updated) = orig.broadcast_add(&d2) {
                        *orig = updated;
                        return true;
                    }
                }
            }
        }
    }
    false
}

pub(crate) fn apply_lora_to_maps(
    lora_path: &Path,
    scale: f32,
    clip_map: &mut HashMap<String, Tensor>,
    clip2_map: &mut HashMap<String, Tensor>,
    unet_map: &mut HashMap<String, Tensor>,
    is_sdxl: bool,
    device: &Device,
    dtype: DType,
) -> Result<usize, String> {
    if scale.abs() < 1e-6 {
        return Ok(0);
    }
    if clip_map.is_empty() && clip2_map.is_empty() && unet_map.is_empty() {
        return Ok(0);
    }

    // Mmap the LoRA file instead of eager `candle::safetensors::load` (which reads the whole
    // file into a heap `Vec<u8>` AND copies every tensor to GPU simultaneously).
    let mmap = unsafe { candle::safetensors::MmapedSafetensors::new(lora_path) }
        .map_err(|e| format!("Failed to mmap LoRA {}: {e}", lora_path.display()))?;
    let tensor_names: std::collections::HashSet<String> =
        mmap.tensors().into_iter().map(|(n, _)| n).collect();

    enum LoraTarget {
        Unet(String),
        Clip1(String),
        Clip2(String),
    }

    let mut applied = 0usize;
    let mut bases: Vec<String> = tensor_names
        .iter()
        .filter_map(|k| k.strip_suffix(".lora_down.weight").map(str::to_string))
        .collect();
    bases.sort();

    for base in bases {
        // Resolve and verify target weight presence BEFORE loading tensors or running F32 matmuls.
        // In SDXL staged runs, Stage 1 skips ~90% of UNet weights and Stage 2 skips all CLIP weights.
        let target = if let Some(w_key) = kohya_base_to_unet_weight_key_for_arch(&base, is_sdxl) {
            if unet_map.contains_key(&w_key) {
                Some(LoraTarget::Unet(w_key))
            } else {
                None
            }
        } else if let Some(rest) = base
            .strip_prefix("lora_te1_text_model_")
            .or_else(|| base.strip_prefix("lora_te_text_model_"))
        {
            let w_key = kohya_base_to_clip_weight_key(rest);
            if clip_map.contains_key(&w_key) {
                Some(LoraTarget::Clip1(w_key))
            } else {
                None
            }
        } else if let Some(rest) = base.strip_prefix("lora_te2_text_model_") {
            let w_key = kohya_base_to_clip_weight_key(rest);
            if clip2_map.contains_key(&w_key) {
                Some(LoraTarget::Clip2(w_key))
            } else {
                None
            }
        } else {
            None
        };
        let Some(target) = target else {
            continue;
        };

        let down_name = format!("{base}.lora_down.weight");
        let up_name = format!("{base}.lora_up.weight");
        if !tensor_names.contains(&up_name) {
            continue;
        }
        let Ok(down) = mmap.load(&down_name, device) else {
            continue;
        };
        let Ok(up) = mmap.load(&up_name, device) else {
            continue;
        };
        let rank = down.dims().first().copied().unwrap_or(1).max(1) as f64;
        let alpha_name = format!("{base}.alpha");
        let alpha = if tensor_names.contains(&alpha_name) {
            mmap.load(&alpha_name, &Device::Cpu)
                .ok()
                .and_then(|t| t.to_dtype(DType::F32).ok())
                .and_then(|t| t.to_scalar::<f32>().ok())
                .map(f64::from)
                .unwrap_or(rank)
        } else {
            rank
        };
        let factor = (alpha / rank) * f64::from(scale);

        // Compute delta = (up @ down) * factor for Linear and 1x1 Conv2d LoRAs
        let delta = if up.rank() == 2 && down.rank() == 2 {
            up.to_dtype(DType::F32)
                .and_then(|u| u.matmul(&down.to_dtype(DType::F32)?))
                .and_then(|d| d * factor)
                .and_then(|d| d.to_dtype(dtype))
        } else if up.rank() == 4 && down.rank() == 4 {
            let (out_c, r, k1, k2) = up.dims4().map_err(|e| e.to_string())?;
            let (_, in_c, dk1, dk2) = down.dims4().map_err(|e| e.to_string())?;
            if k1 == 1 && k2 == 1 {
                let u2 = up.reshape((out_c, r)).map_err(|e| e.to_string())?;
                let d2 = down
                    .reshape((r, in_c * dk1 * dk2))
                    .map_err(|e| e.to_string())?;
                u2.to_dtype(DType::F32)
                    .and_then(|u| u.matmul(&d2.to_dtype(DType::F32)?))
                    .and_then(|m| m * factor)
                    .and_then(|m| m.reshape((out_c, in_c, dk1, dk2)))
                    .and_then(|m| m.to_dtype(dtype))
            } else {
                continue;
            }
        } else {
            continue;
        };
        drop(up);
        drop(down);
        let Ok(delta) = delta else {
            continue;
        };

        let merged = match target {
            LoraTarget::Unet(w_key) => unet_map
                .get_mut(&w_key)
                .is_some_and(|orig| add_lora_delta_to_tensor(orig, &delta)),
            LoraTarget::Clip1(w_key) => clip_map
                .get_mut(&w_key)
                .is_some_and(|orig| add_lora_delta_to_tensor(orig, &delta)),
            LoraTarget::Clip2(w_key) => clip2_map
                .get_mut(&w_key)
                .is_some_and(|orig| add_lora_delta_to_tensor(orig, &delta)),
        };
        drop(delta);
        if merged {
            applied += 1;
            if applied.is_multiple_of(24) {
                sync_metal_buffers(device);
            }
        }
    }
    drop(mmap);
    if applied > 0 {
        sync_metal_buffers(device);
    }

    if applied == 0 {
        tracing::warn!(
            "LoRA {} matched 0 weights (is_sdxl={})",
            lora_path.display(),
            is_sdxl
        );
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

fn is_cancelled(flag: &Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) -> bool {
    flag.as_ref()
        .is_some_and(|f| f.load(std::sync::atomic::Ordering::SeqCst))
}

fn check_cancelled(
    flag: &Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
) -> Result<(), String> {
    if is_cancelled(flag) {
        Err("Generation cancelled by user.".into())
    } else {
        Ok(())
    }
}

pub fn run_safetensors_sd_pipeline_with_events<F>(
    params: &SdGenerationParams,
    mut on_event: F,
) -> Result<SdGenerationOutput, String>
where
    F: FnMut(SdPipelineEvent),
{
    let first = run_safetensors_sd_pipeline_on_device(params, None, &mut on_event);
    match first {
        Err(err) if is_metal_out_of_memory(&err) && !is_cancelled(&params.cancel_flag) => {
            // Evict all in-process model caches to reclaim unified/GPU memory immediately.
            let _ = clear_sd_model_cache();
            let _ = crate::inference::gguf_loader::clear_gguf_model_cache();
            let _ = crate::inference::model_loader::clear_qwen2_model_cache();

            // On Apple Silicon unified memory, CPU and Metal share the exact same physical RAM.
            // Retrying in CPU FP32 doubles weight memory (~2x FP16) and triggers severe swap
            // thrashing at 50-100x slower speed, so fail cleanly with actionable guidance instead.
            #[cfg(target_os = "macos")]
            {
                Err(format!(
                    "Apple Metal ran out of unified memory (all model caches have been cleared; CPU FP32 fallback is disabled on macOS unified memory because it doubles RAM usage). Try lowering resolution, closing other memory-heavy apps, or offloading to a remote worker. Original error: {err}"
                ))
            }
            #[cfg(not(target_os = "macos"))]
            {
                let reason = format!(
                    "GPU ran out of memory; retrying image generation on CPU (original error: {err})"
                );
                on_event(SdPipelineEvent::StageStarted {
                    stage: SdPipelineStage::CheckpointLoad,
                    status: reason.clone(),
                });
                match run_safetensors_sd_pipeline_on_device(
                    params,
                    Some((
                        Device::Cpu,
                        DType::F32,
                        "CPU (GPU OOM fallback, Candle FP32)",
                    )),
                    &mut on_event,
                ) {
                    Ok(mut output) => {
                        output.fallback_events.insert(0, reason);
                        Ok(output)
                    }
                    Err(retry_err) => Err(format!("{err}; CPU fallback also failed: {retry_err}")),
                }
            }
        }
        result => result,
    }
}

/// Builds an actionable remote-worker init failure reason from the raw gRPC error.
///
/// The worker returns specific causes (auth, allowlisted-asset miss, TLS,
/// connectivity); preserving the raw error plus the logical asset reference
/// actually sent lets the user fix the worker side instead of seeing a
/// generic "init failed".
fn remote_init_failure_reason(
    kind: &str,
    endpoint: &str,
    model_ref: &str,
    lora_ref: &str,
    err: &str,
) -> String {
    let lower = err.to_ascii_lowercase();
    let category_hint = if lower.contains("unauthenticated")
        || lower.contains("missing authorization")
        || lower.contains("permissiondenied")
        || lower.contains("permission denied")
        || lower.contains("invalid token")
        || lower.contains("token")
    {
        "authentication failed: ensure ZIGMA_RPC_TOKEN (or ~/.zigma/rpc_token) on this host matches the worker's --auth-token"
    } else if lower.contains("not found")
        || lower.contains("allowed worker")
        || lower.contains("allowlist")
        || lower.contains("no such file")
    {
        "asset not found on worker: place the checkpoint under models/, checkpoints/ or data/ on the worker (or add its directory via ZIGMA_ALLOWED_MODEL_DIRS / --allowed-model-dir); a path outside those roots, or a non-.safetensors file, is rejected"
    } else if lower.contains("certificate") || lower.contains("tls") {
        "TLS failure: check the worker certificate / ZIGMA_TLS_CA_CERT and that the endpoint uses the matching http:// or https:// scheme"
    } else if lower.contains("connect")
        || lower.contains("transport")
        || lower.contains("timed out")
        || lower.contains("deadline")
        || lower.contains("dns")
        || lower.contains("unreachable")
        || lower.contains("connection refused")
    {
        "connectivity failure: worker is unreachable; check the endpoint address/port and that zigma-node (or the UI worker service) is running"
    } else {
        "worker returned an error during init; see the raw worker error below"
    };
    let lora_part = if lora_ref.trim().is_empty() {
        String::new()
    } else {
        format!(" lora='{lora_ref}'")
    };
    format!(
        "Remote {kind} worker {endpoint} init failed (model='{model_ref}'{lora_part}): {category_hint}; worker error: {err}"
    )
}

fn is_metal_out_of_memory(error: &str) -> bool {
    let normalized = error.to_ascii_lowercase();
    normalized.contains("metal")
        && (normalized.contains("insufficient memory")
            || normalized.contains("out of memory")
            || normalized.contains("outofmemory"))
}

fn run_safetensors_sd_pipeline_on_device<F>(
    params: &SdGenerationParams,
    device_override: Option<(Device, DType, &'static str)>,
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

    let remote_worker_active = params.worker_endpoint.is_some();
    let local_vae_required = !remote_worker_active
        || params.init_image.is_some()
        || (params.control_strength > 1e-3
            && params
                .control_image
                .as_ref()
                .is_some_and(|path| path.is_file()));
    let cache_key = SdCacheKey {
        model_path: params.model_path.clone(),
        model_mtime_secs: file_mtime_secs(&params.model_path),
        loras: active_loras
            .iter()
            .map(|(p, s)| (p.clone(), file_mtime_secs(p), (*s * 1000.0).round() as i32))
            .collect(),
        local_vae_required,
        remote_worker_active,
    };

    let cache_lock = SD_MODEL_CACHE.get_or_init(|| Mutex::new(None));
    let (checked_out, cache_epoch) = {
        let mut cache_guard = match cache_lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let epoch = SD_CACHE_EPOCH.load(Ordering::SeqCst);
        if cache_guard
            .as_ref()
            .is_some_and(|cached| cached.key == cache_key)
        {
            // Check out the model and release the mutex immediately so `clear_sd_model_cache()`
            // and `is_sd_model_cached()` never block or silently fail during generation.
            (cache_guard.take(), epoch)
        } else {
            // Drop any previous cached diffusion weights before loading the new model.
            if let Some(old) = cache_guard.take() {
                let old_dev = old.device.clone();
                drop(old);
                sync_metal_buffers(&old_dev);
            }
            (None, epoch)
        }
    };

    let cache_hit = checked_out.is_some();
    let cached_model = if let Some(hit) = checked_out {
        let cache_contents = if local_vae_required {
            "CLIP, UNet & VAE"
        } else {
            "CLIP & UNet"
        };
        on_event(SdPipelineEvent::StageStarted {
            stage: SdPipelineStage::CheckpointLoad,
            status: format!("GPU cache hit — reusing resident {cache_contents}!"),
        });
        on_event(SdPipelineEvent::StageCompleted {
            stage: SdPipelineStage::CheckpointLoad,
            elapsed_ms: 0.1,
        });
        hit
    } else {
        let _ = crate::inference::gguf_loader::clear_gguf_model_cache();
        let _ = crate::inference::model_loader::clear_qwen2_model_cache();
        let (device, dtype, device_label) =
            device_override.unwrap_or_else(|| select_coordinator_device(remote_worker_active));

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

        if is_sdxl {
            drop(mmap);
            return run_sdxl_staged_pipeline(
                params,
                width,
                height,
                &active_loras,
                scheduler,
                device,
                dtype,
                device_label,
                &mut on_event,
            );
        }

        let mut clip_map = HashMap::new();
        let mut clip2_map = HashMap::new();
        let mut clip2_text_projection: Option<Tensor> = None;
        let mut clip_loaded = 0usize;
        for (i, name) in all_names.iter().enumerate() {
            if i % 16 == 0 {
                check_cancelled(&params.cancel_flag)?;
            }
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
                clip_loaded += 1;
                if clip_loaded.is_multiple_of(32) {
                    sync_metal_buffers(&device);
                }
            } else if is_sdxl && name == "conditioner.embedders.1.model.text_projection" {
                let tensor = mmap.load(name, &device).map_err(|e| e.to_string())?;
                let t = if tensor.dtype() != dtype {
                    tensor.to_dtype(dtype).map_err(|e| e.to_string())?
                } else {
                    tensor
                };
                clip2_text_projection = Some(t);
                clip_loaded += 1;
            } else if is_sdxl && name.starts_with("conditioner.embedders.1.model.") {
                let tensor = mmap.load(name, &device).map_err(|e| e.to_string())?;
                let t = if tensor.dtype() != dtype {
                    tensor.to_dtype(dtype).map_err(|e| e.to_string())?
                } else {
                    tensor
                };
                insert_sdxl_clip2_tensor(&mut clip2_map, name, t)?;
                clip_loaded += 1;
                if clip_loaded.is_multiple_of(32) {
                    sync_metal_buffers(&device);
                }
            }
        }
        sync_metal_buffers(&device);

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
            StableDiffusionConfig::sdxl(None, Some(height), Some(width))
        } else {
            StableDiffusionConfig::v1_5(None, Some(height), Some(width))
        };
        stage_timings.checkpoint_load_ms = t_ckpt.elapsed().as_secs_f64() * 1000.0;
        on_event(SdPipelineEvent::StageCompleted {
            stage: SdPipelineStage::CheckpointLoad,
            elapsed_ms: stage_timings.checkpoint_load_ms,
        });

        let tokenizer = load_clip_tokenizer()?;

        // Stream UNet from mmap, then apply all chained LoRAs to CLIP-1, CLIP-2, and UNet
        // BEFORE constructing the models so text-encoder LoRAs take effect.
        on_event(SdPipelineEvent::StageStarted {
            stage: SdPipelineStage::UnetLoad,
            status: "Loading UNet2D weights into GPU cache...".into(),
        });
        let t_unet = std::time::Instant::now();
        let mut unet_map = HashMap::new();
        let mut unet_loaded = 0usize;
        for (i, name) in all_names.iter().enumerate() {
            if i % 16 == 0 {
                check_cancelled(&params.cancel_flag)?;
            }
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
                unet_loaded += 1;
                if unet_loaded.is_multiple_of(32) {
                    sync_metal_buffers(&device);
                }
            }
        }
        sync_metal_buffers(&device);
        stage_timings.unet_load_ms = t_unet.elapsed().as_secs_f64() * 1000.0;

        let vae_map_opt = if local_vae_required {
            let mut vae_map = HashMap::new();
            let mut vae_loaded = 0usize;
            for (i, name) in all_names.iter().enumerate() {
                if i % 16 == 0 {
                    check_cancelled(&params.cancel_flag)?;
                }
                if name.starts_with("first_stage_model.") {
                    let tensor = mmap.load(name, &device).map_err(|e| e.to_string())?;
                    let t = if tensor.dtype() != DType::F32 {
                        tensor.to_dtype(DType::F32).map_err(|e| e.to_string())?
                    } else {
                        tensor
                    };
                    vae_map.insert(remap_vae_key(name), t);
                    vae_loaded += 1;
                    if vae_loaded.is_multiple_of(32) {
                        sync_metal_buffers(&device);
                    }
                }
            }
            sync_metal_buffers(&device);
            Some(vae_map)
        } else {
            None
        };
        // Release the checkpoint mmap before LoRA merging and model construction.
        drop(mmap);

        if !active_loras.is_empty() {
            on_event(SdPipelineEvent::StageStarted {
                stage: SdPipelineStage::LoraApply,
                status: format!("Applying {} LoRA adapter(s)...", active_loras.len()),
            });
            let t_lora = std::time::Instant::now();
            for (lora_path, lora_scale) in &active_loras {
                let _ = apply_lora_to_maps(
                    lora_path,
                    *lora_scale,
                    &mut clip_map,
                    &mut clip2_map,
                    &mut unet_map,
                    is_sdxl,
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

        let t_unet_build = std::time::Instant::now();
        let has_add_embedding = is_sdxl && unet_map.contains_key("add_embedding.linear_1.weight");
        let vs_unet = VarBuilder::from_tensors(unet_map, dtype, &device);
        let unet_cfg = if is_sdxl {
            sdxl_unet_config(None)
        } else {
            sd15_unet_config()
        };
        let unet = crate::inference::sdxl_unet::SdxlUNet2D::new(
            vs_unet,
            4,
            4,
            false,
            has_add_embedding,
            unet_cfg,
        )
        .map_err(|e| format!("Failed to build UNet2D: {e}"))?;
        stage_timings.unet_load_ms += t_unet_build.elapsed().as_secs_f64() * 1000.0;
        on_event(SdPipelineEvent::StageCompleted {
            stage: SdPipelineStage::UnetLoad,
            elapsed_ms: stage_timings.unet_load_ms,
        });

        let vae = if let Some(vae_map) = vae_map_opt {
            let vae_cfg = candle_transformers::models::stable_diffusion::vae::AutoEncoderKLConfig {
                block_out_channels: vec![128, 256, 512, 512],
                layers_per_block: 2,
                latent_channels: 4,
                norm_num_groups: 32,
                use_quant_conv: true,
                use_post_quant_conv: true,
            };
            let vs_vae = VarBuilder::from_tensors(vae_map, DType::F32, &device);
            Some(
                AutoEncoderKL::new(vs_vae, 3, 3, vae_cfg)
                    .map_err(|e| format!("Failed to build VAE: {e}"))?,
            )
        } else {
            None
        };

        CachedSdModels {
            key: cache_key,
            is_sdxl,
            device,
            dtype,
            device_label,
            tokenizer,
            clip1,
            clip2,
            clip2_text_projection,
            unet,
            vae,
        }
    };

    let cache_return_guard = SdCacheReturnGuard::new(cached_model, cache_epoch);
    let cached = cache_return_guard.get()?;
    let is_sdxl = cached.is_sdxl;
    let device = cached.device.clone();
    let dtype = cached.dtype;
    let device_label = cached.device_label;
    let vae_scale: f32 = if is_sdxl { 0.13025 } else { 0.18215 };

    // 1. CLIP Text Encode (using resident CLIP weights, with A1111 weighting & >77-token chunking)
    // SDXL requires penultimate (-2) unnormalized hidden states for both CLIP-1 and OpenCLIP-2,
    // 0-padding after EOS for OpenCLIP-2, and pooled text_projection + time_ids for add_embedding.
    check_cancelled(&params.cancel_flag)?;
    let target_chunks = prompt_chunk_count(&cached.tokenizer, &params.prompt)?.max(
        prompt_chunk_count(&cached.tokenizer, &params.negative_prompt)?,
    );
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::ClipPositive,
        status: if target_chunks > 1 {
            format!("Encoding positive conditioning (CLIP, {target_chunks} chunks)...")
        } else {
            "Encoding positive conditioning (CLIP)...".into()
        },
    });
    let t_pos = std::time::Instant::now();
    let mut pos_emb = if is_sdxl {
        encode_sdxl_clip_prompt_chunked(
            &cached.tokenizer,
            &cached.clip1,
            &params.prompt,
            49407,
            target_chunks,
            &device,
        )?
        .0
    } else {
        encode_clip_prompt_chunked(
            &cached.tokenizer,
            &cached.clip1,
            &params.prompt,
            target_chunks,
            &device,
        )?
    };
    stage_timings.clip_pos_ms = t_pos.elapsed().as_secs_f64() * 1000.0;

    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::ClipNegative,
        status: "Encoding negative conditioning (CLIP)...".into(),
    });
    let t_neg = std::time::Instant::now();
    let mut neg_emb = if is_sdxl {
        encode_sdxl_clip_prompt_chunked(
            &cached.tokenizer,
            &cached.clip1,
            &params.negative_prompt,
            49407,
            target_chunks,
            &device,
        )?
        .0
    } else {
        encode_clip_prompt_chunked(
            &cached.tokenizer,
            &cached.clip1,
            &params.negative_prompt,
            target_chunks,
            &device,
        )?
    };
    stage_timings.clip_neg_ms = t_neg.elapsed().as_secs_f64() * 1000.0;

    let mut sdxl_pos_pooled: Option<Tensor> = None;
    let mut sdxl_neg_pooled: Option<Tensor> = None;
    if let Some(ref clip2_model) = cached.clip2 {
        check_cancelled(&params.cancel_flag)?;
        let t_pos2 = std::time::Instant::now();
        let (pos2, pos2_eos) = encode_sdxl_clip_prompt_chunked(
            &cached.tokenizer,
            clip2_model,
            &params.prompt,
            0,
            target_chunks,
            &device,
        )?;
        pos_emb = Tensor::cat(&[&pos_emb, &pos2], candle::D::Minus1)
            .map_err(|e| format!("SDXL CLIP concat error: {e}"))?;
        let pos_pooled = if let Some(ref proj) = cached.clip2_text_projection {
            pos2_eos
                .matmul(proj)
                .map_err(|e| format!("SDXL OpenCLIP-2 text_projection error: {e}"))?
        } else {
            pos2_eos
        };
        sdxl_pos_pooled = Some(pos_pooled);
        stage_timings.clip_pos_ms += t_pos2.elapsed().as_secs_f64() * 1000.0;

        let t_neg2 = std::time::Instant::now();
        let (neg2, neg2_eos) = encode_sdxl_clip_prompt_chunked(
            &cached.tokenizer,
            clip2_model,
            &params.negative_prompt,
            0,
            target_chunks,
            &device,
        )?;
        neg_emb = Tensor::cat(&[&neg_emb, &neg2], candle::D::Minus1)
            .map_err(|e| format!("SDXL CLIP concat error: {e}"))?;
        let neg_pooled = if let Some(ref proj) = cached.clip2_text_projection {
            neg2_eos
                .matmul(proj)
                .map_err(|e| format!("SDXL OpenCLIP-2 neg text_projection error: {e}"))?
        } else {
            neg2_eos
        };
        sdxl_neg_pooled = Some(neg_pooled);
        stage_timings.clip_neg_ms += t_neg2.elapsed().as_secs_f64() * 1000.0;
    }
    let sdxl_time_ids: Option<Tensor> = if is_sdxl {
        let ids = [
            height as f32,
            width as f32,
            0.0f32,
            0.0f32,
            height as f32,
            width as f32,
        ];
        Some(
            Tensor::new(ids.as_slice(), &device)
                .and_then(|t| t.unsqueeze(0))
                .map_err(|e| format!("SDXL time_ids error: {e}"))?,
        )
    } else {
        None
    };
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
            check_cancelled(&params.cancel_flag)?;
            on_event(SdPipelineEvent::StageStarted {
                stage: SdPipelineStage::Denoise,
                status: format!(
                    "Initializing remote diffusion worker {ep} (loading UNet on worker)..."
                ),
            });
            let neg_bytes = tensor_to_f32_le_bytes(&neg_emb)?;
            let (_, neg_seq, neg_dim) = neg_emb.dims3().unwrap_or((1, 77, 768));
            let sid = format!("diff_{}", params.seed);
            let model_str =
                crate::training::distributed::logical_worker_asset_reference(&params.model_path);
            let lora_str = params
                .lora_path
                .as_ref()
                .map(|p| crate::training::distributed::logical_worker_asset_reference(p))
                .unwrap_or_default();
            let ep_clone = ep.clone();
            let sid_clone = sid.clone();
            let model_clone = model_str.clone();
            let lora_clone = lora_str.clone();
            let lora_scale = params.lora_scale;
            let res = run_cancellable_rpc(
                runtime,
                &params.cancel_flag,
                std::time::Duration::from_secs(90),
                &format!("Remote diffusion worker init on {ep}"),
                async move {
                    let mut client =
                        crate::training::distributed::DistributedCoordinatorClient::connect(
                            ep_clone,
                        )
                        .await
                        .map_err(|e| e.to_string())?;
                    let resp = client
                        .init_diffusion_worker_with_conditioning(
                            &sid_clone,
                            &model_clone,
                            &lora_clone,
                            lora_scale,
                            neg_bytes,
                            neg_seq as u32,
                            neg_dim as u32,
                            Vec::new(),
                            Vec::new(),
                        )
                        .await
                        .map_err(|e| e.to_string())?;
                    Ok((client, sid_clone, resp))
                },
            );
            check_cancelled(&params.cancel_flag)?;
            match res {
                Ok((client, sid, resp)) if resp.ready => {
                    final_device_label = format!("{device_label} + {}", resp.device_label);
                    remote_session = Some((client, sid));
                }
                Ok((_, _, resp)) => {
                    let reason = format!(
                        "Remote diffusion worker {} not ready ({}; model='{model_str}')",
                        ep, resp.device_label
                    );
                    if params.require_remote_worker {
                        return Err(format!(
                            "{reason}. Remote target was selected, so local fallback is disabled."
                        ));
                    }
                    let fallback_msg = format!("{reason}; falling back to local execution");
                    tracing::warn!("{fallback_msg}");
                    final_device_label = format!("{device_label} (local fallback: worker unready)");
                    fallback_events.push(fallback_msg.clone());
                    on_event(SdPipelineEvent::RemoteFallback {
                        reason: fallback_msg,
                        device_label: final_device_label.clone(),
                    });
                }
                Err(err) => {
                    let base_reason =
                        remote_init_failure_reason("diffusion", ep, &model_str, &lora_str, &err);
                    if params.require_remote_worker {
                        return Err(format!(
                            "{base_reason}. Remote target was selected, so local fallback is disabled."
                        ));
                    }
                    let reason = format!("{base_reason}; falling back to local execution");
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

    let (mut latents, timesteps, init_latent_opt) = if let Some(ref init_path) = params.init_image {
        let denoise = params.denoise.clamp(0.05, 1.0);
        let total = all_timesteps.len().max(1);
        let active_steps = ((total as f32 * denoise).round() as usize).clamp(1, total);
        let start_idx = total.saturating_sub(active_steps);
        let sliced = all_timesteps[start_idx..].to_vec();
        let vae = cached.vae.as_ref().ok_or_else(|| {
            "Local VAE is required to encode an init image, but it is not loaded".to_string()
        })?;
        let init_lat =
            encode_init_image_latent(init_path, vae, width, height, vae_scale, dtype, &device)?;
        let first_t = sliced.first().copied().unwrap_or(0);
        let noise_cast = base_noise.to_dtype(dtype).map_err(|e| e.to_string())?;
        let noisy = scheduler
            .add_noise(&init_lat, noise_cast, first_t)
            .map_err(|e| format!("Img2Img add_noise error: {e}"))?;
        (noisy, sliced, Some(init_lat))
    } else {
        let init_lat = (&base_noise * scheduler.init_noise_sigma())
            .and_then(|t| t.to_dtype(dtype))
            .map_err(|e| format!("Latent init error: {e}"))?;
        (init_lat, all_timesteps, None)
    };
    let inpaint_masks = if init_latent_opt.is_some() {
        if let Some((mw, mh, ref pixels)) = params.inpaint_mask {
            if pixels.iter().any(|&p| p > 0) {
                Some(prepare_latent_inpaint_mask(
                    mw, mh, pixels, lw, lh, dtype, &device,
                )?)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let control_latent_opt = if let Some(ref ctrl_path) = params.control_image {
        if params.control_strength > 1e-3 && ctrl_path.is_file() {
            let vae = cached.vae.as_ref().ok_or_else(|| {
                "Local VAE is required to encode a control image, but it is not loaded".to_string()
            })?;
            Some(encode_control_image_latent(
                ctrl_path,
                &params.control_mode,
                vae,
                width,
                height,
                vae_scale,
                dtype,
                &device,
            )?)
        } else {
            None
        }
    } else {
        None
    };

    stage_timings.latent_init_ms = t_latent.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::LatentInit,
        elapsed_ms: stage_timings.latent_init_ms,
    });

    // 4. Denoising Loop
    let use_cfg = (params.cfg_scale - 1.0).abs() >= 1e-4;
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
        check_cancelled(&params.cancel_flag)?;
        let step_t0 = std::time::Instant::now();
        let guided = if !use_cfg {
            // CFG == 1.0 fast path (LCM / Turbo / Lightning): skip unconditional branch (2x faster).
            let scaled_single = scheduler
                .scale_model_input(latents.clone(), t)
                .map_err(|e| e.to_string())?;
            let pos_added = if is_sdxl {
                sdxl_pos_pooled.as_ref().zip(sdxl_time_ids.as_ref())
            } else {
                None
            };
            cached
                .unet
                .forward(&scaled_single, t as f64, &pos_emb, pos_added)
                .map_err(|e| format!("UNet forward error at step {idx}: {e}"))?
        } else {
            let (noise_uncond, noise_text) = if let (
                Some((ref mut client, ref sid)),
                Some(runtime),
            ) = (&mut remote_session, &rt)
            {
                let scaled_single = scheduler
                    .scale_model_input(latents.clone(), t)
                    .map_err(|e| e.to_string())?;
                let lat_bytes = tensor_to_f32_le_bytes(&scaled_single)?;

                let (remote_res, local_res) = std::thread::scope(|s| {
                    let r_handle = s.spawn(|| {
                        run_cancellable_rpc(
                            runtime,
                            &params.cancel_flag,
                            std::time::Duration::from_secs(60),
                            &format!("Remote UNet step {}", idx + 1),
                            async {
                                client
                                    .step_diffusion_unet(
                                        sid, t as f64, 1, 4, lh as u32, lw as u32, lat_bytes,
                                    )
                                    .await
                                    .map_err(|e| e.to_string())
                            },
                        )
                    });
                    let l_res = cached
                        .unet
                        .forward(&scaled_single, t as f64, &pos_emb, None);
                    let r_res = r_handle
                        .join()
                        .unwrap_or_else(|_| Err("remote thread panicked".to_string()));
                    (r_res, l_res)
                });
                check_cancelled(&params.cancel_flag)?;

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
                        if params.require_remote_worker {
                            return Err(format!(
                                "Remote diffusion worker failed at step {}: {remote_err}. Remote target was selected, so local fallback is disabled.",
                                idx + 1
                            ));
                        }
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
                            .forward(&scaled_single, t as f64, &neg_emb, None)
                            .map_err(|e| format!("Local UNet fallback error at step {idx}: {e}"))?;
                        (uncond_pred, text_pred)
                    }
                }
            } else if is_sdxl {
                // Run SDXL CFG branches sequentially so Cancel responds mid-step and
                // peak unified-memory activation footprint is halved on 16 GiB Apple Silicon.
                let scaled_single = scheduler
                    .scale_model_input(latents.clone(), t)
                    .map_err(|e| e.to_string())?;
                let neg_added = sdxl_neg_pooled.as_ref().zip(sdxl_time_ids.as_ref());
                let pos_added = sdxl_pos_pooled.as_ref().zip(sdxl_time_ids.as_ref());
                let noise_uncond = cached
                    .unet
                    .forward(&scaled_single, t as f64, &neg_emb, neg_added)
                    .map_err(|e| format!("UNet uncond forward error at step {idx}: {e}"))?;
                check_cancelled(&params.cancel_flag)?;
                let noise_text = cached
                    .unet
                    .forward(&scaled_single, t as f64, &pos_emb, pos_added)
                    .map_err(|e| format!("UNet cond forward error at step {idx}: {e}"))?;
                (noise_uncond, noise_text)
            } else {
                let latent_model_input =
                    Tensor::cat(&[&latents, &latents], 0).map_err(|e| e.to_string())?;
                let latent_model_input = scheduler
                    .scale_model_input(latent_model_input, t)
                    .map_err(|e| e.to_string())?;
                let noise_pred = cached
                    .unet
                    .forward(&latent_model_input, t as f64, &text_embeddings, None)
                    .map_err(|e| format!("UNet forward error at step {idx}: {e}"))?;
                let chunks = noise_pred.chunk(2, 0).map_err(|e| e.to_string())?;
                (chunks[0].clone(), chunks[1].clone())
            };
            check_cancelled(&params.cancel_flag)?;
            apply_cfg_f32(&noise_uncond, &noise_text, params.cfg_scale, dtype)?
        };
        check_cancelled(&params.cancel_flag)?;

        latents = scheduler
            .step(&guided, t, &latents)
            .map_err(|e| format!("Scheduler step error: {e}"))?;
        // Sweep dropped Metal activation buffers on every step, not only on preview steps.
        sync_metal_buffers(&device);

        if let (Some(ref init_lat), Some((ref mask_t, ref inv_mask_t))) =
            (&init_latent_opt, &inpaint_masks)
        {
            let ref_lat = if idx + 1 < total_steps {
                let next_t = timesteps[idx + 1];
                let noise_cast = base_noise.to_dtype(dtype).map_err(|e| e.to_string())?;
                scheduler
                    .add_noise(init_lat, noise_cast, next_t)
                    .map_err(|e| format!("Inpaint add_noise error: {e}"))?
            } else {
                init_lat.clone()
            };
            let masked_gen = latents.broadcast_mul(mask_t).map_err(|e| e.to_string())?;
            let masked_orig = ref_lat
                .broadcast_mul(inv_mask_t)
                .map_err(|e| e.to_string())?;
            latents = (&masked_gen + &masked_orig).map_err(|e| e.to_string())?;
        }
        if let Some(ref ctrl_lat) = control_latent_opt {
            if idx + 1 < total_steps {
                latents = apply_control_guidance_step(
                    &latents,
                    ctrl_lat,
                    &base_noise,
                    scheduler.as_ref(),
                    timesteps[idx + 1],
                    idx,
                    total_steps,
                    params.control_strength,
                    dtype,
                )?;
            }
        }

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
    let remote_offload_active = remote_session.is_some();
    drop(remote_session);

    // 5. Decode via the remote worker only when remote offload stayed active, otherwise use local FP32 VAE.
    check_cancelled(&params.cancel_flag)?;
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::VaeDecode,
        status: if remote_offload_active {
            if let Some(endpoint) = params.worker_endpoint.as_deref() {
                format!("Offloading FP32 VAE decode to {endpoint}...")
            } else {
                format!("Decoding latent via FP32 VAE on {final_device_label}...")
            }
        } else {
            format!("Decoding latent via FP32 VAE on {final_device_label}...")
        },
    });
    let t_vae = std::time::Instant::now();
    let scaled_latents = scale_tensor_f32(&latents, vae_scale.recip())
        .and_then(|t| t.to_dtype(DType::F32).map_err(|e| e.to_string()))?;
    let remote_image = if remote_offload_active {
        if let Some(endpoint) = params.worker_endpoint.as_deref() {
            let session_id = format!("diff_{}", params.seed);
            match decode_vae_on_worker(
                endpoint,
                &params.model_path,
                &session_id,
                &scaled_latents,
                &params.cancel_flag,
            ) {
                Ok((img, worker_label)) => {
                    final_device_label = format!("{final_device_label} + {worker_label}");
                    Some(img)
                }
                Err(err) => {
                    check_cancelled(&params.cancel_flag)?;
                    if params.require_remote_worker {
                        return Err(format!(
                            "Remote VAE decode failed ({err}). Remote target was selected, so local fallback is disabled."
                        ));
                    }
                    let reason =
                        format!("Remote VAE decode failed ({err}); falling back to local FP32 VAE");
                    tracing::warn!("{reason}");
                    fallback_events.push(reason.clone());
                    on_event(SdPipelineEvent::RemoteFallback {
                        reason,
                        device_label: final_device_label.clone(),
                    });
                    None
                }
            }
        } else {
            None
        }
    } else {
        None
    };
    let image = if let Some(img) = remote_image {
        img
    } else {
        let owned_vae;
        let vae = if let Some(v) = cached.vae.as_ref() {
            v
        } else {
            owned_vae = load_fp32_vae(&params.model_path, &device, &params.cancel_flag)?;
            &owned_vae
        };
        let decoded = vae_decode_fp32_auto(
            vae,
            &scaled_latents,
            &device,
            &params.cancel_flag,
            |tile_idx, total_tiles| {
                if total_tiles > 1 {
                    on_event(SdPipelineEvent::StageStarted {
                        stage: SdPipelineStage::VaeDecode,
                        status: format!(
                            "Decoding FP32 VAE tile {tile_idx}/{total_tiles} on {final_device_label}..."
                        ),
                    });
                }
            },
        )?;
        tensor_to_rgba(&decoded)?
    };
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

/// Low-VRAM stage-by-stage SDXL pipeline for 16 GiB unified-memory hosts.
/// Never keeps CLIP-1/OpenCLIP-2, UNet, and FP32 VAE resident simultaneously,
/// cutting peak GPU/RAM footprint from ~14 GB down to ~5.5 GB.
#[allow(clippy::too_many_arguments)]
fn run_sdxl_staged_pipeline<F>(
    params: &SdGenerationParams,
    width: usize,
    height: usize,
    active_loras: &[(PathBuf, f32)],
    mut scheduler: Box<dyn Scheduler>,
    device: Device,
    dtype: DType,
    device_label: &'static str,
    on_event: &mut F,
) -> Result<SdGenerationOutput, String>
where
    F: FnMut(SdPipelineEvent),
{
    let mut stage_timings = SdStageTimings::default();
    let mut fallback_events = Vec::new();
    let mut final_device_label = format!("{device_label} (SDXL Staged Offload)");
    let vae_scale = 0.13025f32;

    let sd_cfg = StableDiffusionConfig::sdxl(None, Some(height), Some(width));

    // =========================================================================
    // STAGE 1: CLIP-1 + OpenCLIP-2 (~1.7 GB) -> encode -> DROP immediately
    // =========================================================================
    check_cancelled(&params.cancel_flag)?;
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::CheckpointLoad,
        status: "Stage 1/3: Loading SDXL CLIP-1 & OpenCLIP-2...".into(),
    });
    let t_ckpt = std::time::Instant::now();
    let (pos_emb, neg_emb, pos_pooled, neg_pooled) = {
        let mmap = unsafe { candle::safetensors::MmapedSafetensors::new(&params.model_path) }
            .map_err(|e| {
                format!(
                    "Failed to mmap safetensors {}: {e}",
                    params.model_path.display()
                )
            })?;
        let all_names: Vec<String> = mmap.tensors().into_iter().map(|(n, _)| n).collect();

        let mut clip_map = HashMap::new();
        let mut clip2_map = HashMap::new();
        let mut clip2_text_projection: Option<Tensor> = None;
        let mut clip_loaded = 0usize;
        for (i, name) in all_names.iter().enumerate() {
            if i % 16 == 0 {
                check_cancelled(&params.cancel_flag)?;
            }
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
                clip_loaded += 1;
                if clip_loaded.is_multiple_of(32) {
                    sync_metal_buffers(&device);
                }
            } else if name == "conditioner.embedders.1.model.text_projection" {
                let tensor = mmap.load(name, &device).map_err(|e| e.to_string())?;
                let t = if tensor.dtype() != dtype {
                    tensor.to_dtype(dtype).map_err(|e| e.to_string())?
                } else {
                    tensor
                };
                clip2_text_projection = Some(t);
                clip_loaded += 1;
            } else if name.starts_with("conditioner.embedders.1.model.") {
                let tensor = mmap.load(name, &device).map_err(|e| e.to_string())?;
                let t = if tensor.dtype() != dtype {
                    tensor.to_dtype(dtype).map_err(|e| e.to_string())?
                } else {
                    tensor
                };
                insert_sdxl_clip2_tensor(&mut clip2_map, name, t)?;
                clip_loaded += 1;
                if clip_loaded.is_multiple_of(32) {
                    sync_metal_buffers(&device);
                }
            }
        }
        drop(mmap);
        sync_metal_buffers(&device);

        if clip_map.is_empty() || clip2_map.is_empty() {
            return Err(format!(
                "SDXL checkpoint {} is missing CLIP encoders (clip1={}, clip2={}).",
                params.model_path.display(),
                clip_map.len(),
                clip2_map.len()
            ));
        }

        if !active_loras.is_empty() {
            let mut empty_unet = HashMap::new();
            for (lora_path, lora_scale) in active_loras {
                let _ = apply_lora_to_maps(
                    lora_path,
                    *lora_scale,
                    &mut clip_map,
                    &mut clip2_map,
                    &mut empty_unet,
                    true,
                    &device,
                    dtype,
                )?;
            }
        }

        let tokenizer = load_clip_tokenizer()?;
        let vs_clip = VarBuilder::from_tensors(clip_map, dtype, &device);
        let clip1 = ClipTextTransformer::new(vs_clip, &sd_cfg.clip)
            .map_err(|e| format!("Failed to build SDXL CLIP-1: {e}"))?;
        let clip2_cfg = sd_cfg
            .clip2
            .as_ref()
            .ok_or_else(|| "SDXL config missing clip2".to_string())?;
        let vs_clip2 = VarBuilder::from_tensors(clip2_map, dtype, &device);
        let clip2 = ClipTextTransformer::new(vs_clip2, clip2_cfg)
            .map_err(|e| format!("Failed to build SDXL OpenCLIP-2: {e}"))?;

        stage_timings.checkpoint_load_ms = t_ckpt.elapsed().as_secs_f64() * 1000.0;
        on_event(SdPipelineEvent::StageCompleted {
            stage: SdPipelineStage::CheckpointLoad,
            elapsed_ms: stage_timings.checkpoint_load_ms,
        });

        let target_chunks = prompt_chunk_count(&tokenizer, &params.prompt)?
            .max(prompt_chunk_count(&tokenizer, &params.negative_prompt)?);
        on_event(SdPipelineEvent::StageStarted {
            stage: SdPipelineStage::ClipPositive,
            status: if target_chunks > 1 {
                format!("Encoding positive prompt (CLIP-1 + OpenCLIP-2, {target_chunks} chunks)...")
            } else {
                "Encoding positive prompt (CLIP-1 + OpenCLIP-2)...".into()
            },
        });
        let t_pos = std::time::Instant::now();
        let (pos1, _) = encode_sdxl_clip_prompt_chunked(
            &tokenizer,
            &clip1,
            &params.prompt,
            49407,
            target_chunks,
            &device,
        )?;
        let (pos2, pos2_eos) = encode_sdxl_clip_prompt_chunked(
            &tokenizer,
            &clip2,
            &params.prompt,
            0,
            target_chunks,
            &device,
        )?;
        let pos_emb = Tensor::cat(&[&pos1, &pos2], candle::D::Minus1)
            .map_err(|e| format!("SDXL CLIP concat error: {e}"))?;
        let pos_pooled = if let Some(ref proj) = clip2_text_projection {
            pos2_eos
                .matmul(proj)
                .map_err(|e| format!("SDXL OpenCLIP-2 text_projection error: {e}"))?
        } else {
            pos2_eos
        };
        stage_timings.clip_pos_ms = t_pos.elapsed().as_secs_f64() * 1000.0;
        on_event(SdPipelineEvent::StageCompleted {
            stage: SdPipelineStage::ClipPositive,
            elapsed_ms: stage_timings.clip_pos_ms,
        });

        on_event(SdPipelineEvent::StageStarted {
            stage: SdPipelineStage::ClipNegative,
            status: "Encoding negative prompt (CLIP-1 + OpenCLIP-2)...".into(),
        });
        let t_neg = std::time::Instant::now();
        let (neg1, _) = encode_sdxl_clip_prompt_chunked(
            &tokenizer,
            &clip1,
            &params.negative_prompt,
            49407,
            target_chunks,
            &device,
        )?;
        let (neg2, neg2_eos) = encode_sdxl_clip_prompt_chunked(
            &tokenizer,
            &clip2,
            &params.negative_prompt,
            0,
            target_chunks,
            &device,
        )?;
        let neg_emb = Tensor::cat(&[&neg1, &neg2], candle::D::Minus1)
            .map_err(|e| format!("SDXL CLIP concat error: {e}"))?;
        let neg_pooled = if let Some(ref proj) = clip2_text_projection {
            neg2_eos
                .matmul(proj)
                .map_err(|e| format!("SDXL OpenCLIP-2 neg text_projection error: {e}"))?
        } else {
            neg2_eos
        };
        stage_timings.clip_neg_ms = t_neg.elapsed().as_secs_f64() * 1000.0;
        on_event(SdPipelineEvent::StageCompleted {
            stage: SdPipelineStage::ClipNegative,
            elapsed_ms: stage_timings.clip_neg_ms,
        });

        (pos_emb, neg_emb, pos_pooled, neg_pooled)
        // clip1, clip2, clip2_text_projection, and tokenizer drop here (~1.7 GB freed)
    };
    let _ = device.synchronize();

    let time_ids = Tensor::new(
        &[
            height as f32,
            width as f32,
            0.0f32,
            0.0f32,
            height as f32,
            width as f32,
        ],
        &device,
    )
    .and_then(|t| t.unsqueeze(0))
    .map_err(|e| format!("SDXL time_ids error: {e}"))?;

    // =========================================================================
    // STAGE 1.5: Seeded Initial Latents (or Img2Img FP32 VAE Encode -> DROP VAE)
    // =========================================================================
    check_cancelled(&params.cancel_flag)?;
    let all_timesteps = scheduler.timesteps().to_vec();
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::LatentInit,
        status: format!("Initializing {}x{} seeded latent...", width, height),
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

    // Share a single FP32 VAE load when both `init_image` and `control_image` are present,
    // then drop it and synchronize Metal BEFORE Stage 2 loads the ~5.1 GB SDXL UNet.
    let active_ctrl_path = params
        .control_image
        .as_ref()
        .filter(|p| params.control_strength > 1e-3 && p.is_file());
    let shared_encode_vae = if params.init_image.is_some() || active_ctrl_path.is_some() {
        Some(load_fp32_vae(&params.model_path, &device, &params.cancel_flag)?)
    } else {
        None
    };

    let (mut latents, timesteps, init_latent_opt) = if let Some(ref init_path) = params.init_image {
        let denoise = params.denoise.clamp(0.05, 1.0);
        let total = all_timesteps.len().max(1);
        let active_steps = ((total as f32 * denoise).round() as usize).clamp(1, total);
        let start_idx = total.saturating_sub(active_steps);
        let sliced = all_timesteps[start_idx..].to_vec();
        let vae = shared_encode_vae
            .as_ref()
            .ok_or_else(|| "FP32 VAE unavailable for img2img encode".to_string())?;
        let init_lat =
            encode_init_image_latent(init_path, vae, width, height, vae_scale, dtype, &device)?;
        let t_start = sliced[0];
        let noise_cast = base_noise.to_dtype(dtype).map_err(|e| e.to_string())?;
        let noised = scheduler
            .add_noise(&init_lat, noise_cast, t_start)
            .map_err(|e| format!("Scheduler add_noise error: {e}"))?;
        (noised, sliced, Some(init_lat))
    } else {
        let scaled = (base_noise.clone() * scheduler.init_noise_sigma())
            .and_then(|t| t.to_dtype(dtype))
            .map_err(|e| format!("Latent noise scale error: {e}"))?;
        (scaled, all_timesteps, None)
    };
    let inpaint_masks = if init_latent_opt.is_some() {
        if let Some((mw, mh, ref pixels)) = params.inpaint_mask {
            if pixels.iter().any(|&p| p > 0) {
                Some(prepare_latent_inpaint_mask(
                    mw, mh, pixels, lw, lh, dtype, &device,
                )?)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    let control_latent_opt = if let Some(ctrl_path) = active_ctrl_path {
        let vae = shared_encode_vae
            .as_ref()
            .ok_or_else(|| "FP32 VAE unavailable for control image encode".to_string())?;
        let ctrl = encode_control_image_latent(
            ctrl_path,
            &params.control_mode,
            vae,
            width,
            height,
            vae_scale,
            dtype,
            &device,
        )?;
        Some(ctrl)
    } else {
        None
    };
    if shared_encode_vae.is_some() {
        drop(shared_encode_vae);
        sync_metal_buffers(&device);
    }
    stage_timings.latent_init_ms = t_latent.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::LatentInit,
        elapsed_ms: stage_timings.latent_init_ms,
    });

    // =========================================================================
    // STAGE 2: SDXL UNet (~5.1 GB) -> denoise -> DROP immediately
    // =========================================================================
    check_cancelled(&params.cancel_flag)?;
    let sdxl_remote_offload_active = {
        on_event(SdPipelineEvent::StageStarted {
            stage: SdPipelineStage::UnetLoad,
            status: "Stage 2/3: Loading SDXL UNet (CLIP offloaded)...".into(),
        });
        let t_unet = std::time::Instant::now();
        let mmap = unsafe { candle::safetensors::MmapedSafetensors::new(&params.model_path) }
            .map_err(|e| {
                format!(
                    "Failed to mmap safetensors {}: {e}",
                    params.model_path.display()
                )
            })?;
        let all_names: Vec<String> = mmap.tensors().into_iter().map(|(n, _)| n).collect();
        let mut unet_map = HashMap::new();
        let mut unet_loaded = 0usize;
        for (i, name) in all_names.iter().enumerate() {
            if i % 16 == 0 {
                check_cancelled(&params.cancel_flag)?;
            }
            if name.starts_with("model.diffusion_model.") {
                let tensor = mmap.load(name, &device).map_err(|e| e.to_string())?;
                let mut t = if tensor.dtype() != dtype {
                    tensor.to_dtype(dtype).map_err(|e| e.to_string())?
                } else {
                    tensor
                };
                if (name.ends_with(".proj_in.weight") || name.ends_with(".proj_out.weight"))
                    && t.rank() == 4
                {
                    if let Ok((oc, ic, 1, 1)) = t.dims4() {
                        t = t.reshape((oc, ic)).map_err(|e| e.to_string())?;
                    }
                }
                unet_map.insert(remap_sdxl_unet_key(name), t);
                unet_loaded += 1;
                if unet_loaded.is_multiple_of(32) {
                    sync_metal_buffers(&device);
                }
            }
        }
        drop(mmap);
        sync_metal_buffers(&device);

        if !active_loras.is_empty() {
            on_event(SdPipelineEvent::StageStarted {
                stage: SdPipelineStage::LoraApply,
                status: format!("Applying {} SDXL UNet LoRA(s)...", active_loras.len()),
            });
            let t_lora = std::time::Instant::now();
            let mut empty_c1 = HashMap::new();
            let mut empty_c2 = HashMap::new();
            for (lora_path, lora_scale) in active_loras {
                let _ = apply_lora_to_maps(
                    lora_path,
                    *lora_scale,
                    &mut empty_c1,
                    &mut empty_c2,
                    &mut unet_map,
                    true,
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

        let has_add_embedding = unet_map.contains_key("add_embedding.linear_1.weight");
        let vs_unet = VarBuilder::from_tensors(unet_map, dtype, &device);
        let unet = crate::inference::sdxl_unet::SdxlUNet2D::new(
            vs_unet,
            4,
            4,
            false,
            has_add_embedding,
            sdxl_unet_config(None),
        )
        .map_err(|e| format!("Failed to build SDXL UNet2D: {e}"))?;
        stage_timings.unet_load_ms = t_unet.elapsed().as_secs_f64() * 1000.0;
        on_event(SdPipelineEvent::StageCompleted {
            stage: SdPipelineStage::UnetLoad,
            elapsed_ms: stage_timings.unet_load_ms,
        });

        // Optional Remote SDXL CFG Split: offload unconditional SDXL UNet branch to remote worker
        let rt = if params.worker_endpoint.is_some() {
            Some(
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| format!("Failed to build SDXL remote worker runtime: {e}"))?,
            )
        } else {
            None
        };
        let mut remote_session: Option<(
            crate::training::distributed::DistributedCoordinatorClient,
            String,
        )> = None;
        if let (Some(ref ep), Some(ref runtime)) = (&params.worker_endpoint, &rt) {
            check_cancelled(&params.cancel_flag)?;
            on_event(SdPipelineEvent::StageStarted {
                stage: SdPipelineStage::Denoise,
                status: format!(
                    "Initializing remote SDXL worker {ep} (loading UNet on worker)..."
                ),
            });
            let neg_bytes = tensor_to_f32_le_bytes(&neg_emb)?;
            let (_, neg_seq, neg_dim) = neg_emb.dims3().unwrap_or((1, 77, 2048));
            let neg_pooled_bytes = tensor_to_f32_le_bytes(&neg_pooled)?;
            let time_ids_bytes = tensor_to_f32_le_bytes(&time_ids)?;
            let sid = format!("sdxl_diff_{}", params.seed);
            let model_str =
                crate::training::distributed::logical_worker_asset_reference(&params.model_path);
            let lora_str = params
                .lora_path
                .as_ref()
                .map(|p| crate::training::distributed::logical_worker_asset_reference(p))
                .unwrap_or_default();
            let ep_clone = ep.clone();
            let sid_clone = sid.clone();
            let model_clone = model_str.clone();
            let lora_clone = lora_str.clone();
            let lora_scale = params.lora_scale;
            let res = run_cancellable_rpc(
                runtime,
                &params.cancel_flag,
                std::time::Duration::from_secs(120),
                &format!("Remote SDXL worker init on {ep}"),
                async move {
                    let mut client =
                        crate::training::distributed::DistributedCoordinatorClient::connect(
                            ep_clone,
                        )
                        .await
                        .map_err(|e| e.to_string())?;
                    let resp = client
                        .init_diffusion_worker_with_conditioning(
                            &sid_clone,
                            &model_clone,
                            &lora_clone,
                            lora_scale,
                            neg_bytes,
                            neg_seq as u32,
                            neg_dim as u32,
                            neg_pooled_bytes,
                            time_ids_bytes,
                        )
                        .await
                        .map_err(|e| e.to_string())?;
                    Ok((client, sid_clone, resp))
                },
            );
            check_cancelled(&params.cancel_flag)?;
            match res {
                Ok((client, sid, resp)) if resp.ready => {
                    final_device_label = format!("{device_label} + {}", resp.device_label);
                    remote_session = Some((client, sid));
                }
                Ok((_, _, resp)) => {
                    let reason = format!(
                        "Remote SDXL worker {ep} not ready ({}; model='{model_str}')",
                        resp.device_label
                    );
                    if params.require_remote_worker {
                        return Err(format!(
                            "{reason}. Remote target was selected, so local fallback is disabled."
                        ));
                    }
                    let fallback_msg = format!("{reason}; running locally");
                    tracing::warn!("{fallback_msg}");
                    fallback_events.push(fallback_msg.clone());
                    on_event(SdPipelineEvent::RemoteFallback {
                        reason: fallback_msg,
                        device_label: final_device_label.clone(),
                    });
                }
                Err(err) => {
                    let base_reason =
                        remote_init_failure_reason("SDXL", ep, &model_str, &lora_str, &err);
                    if params.require_remote_worker {
                        return Err(format!(
                            "{base_reason}. Remote target was selected, so local fallback is disabled."
                        ));
                    }
                    let reason = format!("{base_reason}; running locally");
                    tracing::warn!("{reason}");
                    fallback_events.push(reason.clone());
                    on_event(SdPipelineEvent::RemoteFallback {
                        reason,
                        device_label: final_device_label.clone(),
                    });
                }
            }
        }

        let total_steps = timesteps.len().max(1);
        on_event(SdPipelineEvent::StageStarted {
            stage: SdPipelineStage::Denoise,
            status: format!(
                "Denoising {} SDXL steps ({} / {}) on {}...",
                total_steps, params.sampler, params.scheduler, final_device_label
            ),
        });
        let use_cfg = (params.cfg_scale - 1.0).abs() >= 1e-4;
        let t_denoise = std::time::Instant::now();
        for (idx, &t) in timesteps.iter().enumerate() {
            check_cancelled(&params.cancel_flag)?;
            let step_t0 = std::time::Instant::now();
            let scaled_single = scheduler
                .scale_model_input(latents.clone(), t)
                .map_err(|e| e.to_string())?;
            let guided = if !use_cfg {
                // CFG == 1.0 fast path (SDXL-Turbo / Lightning / LCM): single UNet forward per step.
                unet.forward(
                    &scaled_single,
                    t as f64,
                    &pos_emb,
                    Some((&pos_pooled, &time_ids)),
                )
                .map_err(|e| format!("SDXL UNet forward error at step {idx}: {e}"))?
            } else {
                let (noise_uncond, noise_text) = if let (
                    Some((ref mut client, ref sid)),
                    Some(ref runtime),
                ) = (&mut remote_session, &rt)
                {
                    let lat_bytes = tensor_to_f32_le_bytes(&scaled_single)?;
                    let (remote_res, local_res) = std::thread::scope(|s| {
                        let r_handle = s.spawn(|| {
                            run_cancellable_rpc(
                                runtime,
                                &params.cancel_flag,
                                std::time::Duration::from_secs(90),
                                &format!("Remote SDXL UNet step {}", idx + 1),
                                async {
                                    client
                                        .step_diffusion_unet(
                                            sid, t as f64, 1, 4, lh as u32, lw as u32, lat_bytes,
                                        )
                                        .await
                                        .map_err(|e| e.to_string())
                                },
                            )
                        });
                        let l_res = unet.forward(
                            &scaled_single,
                            t as f64,
                            &pos_emb,
                            Some((&pos_pooled, &time_ids)),
                        );
                        let r_res = r_handle
                            .join()
                            .unwrap_or_else(|_| Err("remote SDXL thread panicked".to_string()));
                        (r_res, l_res)
                    });
                    check_cancelled(&params.cancel_flag)?;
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
                            if params.require_remote_worker {
                                return Err(format!(
                                    "Remote SDXL worker failed at step {}: {remote_err}. Remote target was selected, so local fallback is disabled.",
                                    idx + 1
                                ));
                            }
                            let reason = format!(
                                "Remote SDXL worker failed at step {}: {remote_err}; continuing locally",
                                idx + 1
                            );
                            tracing::warn!("{reason}");
                            final_device_label = format!("{device_label} (SDXL local fallback)");
                            fallback_events.push(reason.clone());
                            on_event(SdPipelineEvent::RemoteFallback {
                                reason,
                                device_label: final_device_label.clone(),
                            });
                            let uncond_pred = unet
                                .forward(
                                    &scaled_single,
                                    t as f64,
                                    &neg_emb,
                                    Some((&neg_pooled, &time_ids)),
                                )
                                .map_err(|e| {
                                    format!("SDXL UNet local fallback error at step {idx}: {e}")
                                })?;
                            (uncond_pred, text_pred)
                        }
                    }
                } else {
                    let noise_uncond = unet
                        .forward(
                            &scaled_single,
                            t as f64,
                            &neg_emb,
                            Some((&neg_pooled, &time_ids)),
                        )
                        .map_err(|e| format!("SDXL UNet uncond forward error at step {idx}: {e}"))?;
                    check_cancelled(&params.cancel_flag)?;
                    let noise_text = unet
                        .forward(
                            &scaled_single,
                            t as f64,
                            &pos_emb,
                            Some((&pos_pooled, &time_ids)),
                        )
                        .map_err(|e| format!("SDXL UNet cond forward error at step {idx}: {e}"))?;
                    (noise_uncond, noise_text)
                };
                check_cancelled(&params.cancel_flag)?;
                apply_cfg_f32(&noise_uncond, &noise_text, params.cfg_scale, dtype)?
            };
            check_cancelled(&params.cancel_flag)?;
            latents = scheduler
                .step(&guided, t, &latents)
                .map_err(|e| format!("Scheduler step error: {e}"))?;
            // Synchronize Metal per step so SDXL activation buffers recycle cleanly on 16 GiB M4.
            sync_metal_buffers(&device);

            if let (Some(ref init_lat), Some((ref mask_t, ref inv_mask_t))) =
                (&init_latent_opt, &inpaint_masks)
            {
                let ref_lat = if idx + 1 < total_steps {
                    let next_t = timesteps[idx + 1];
                    let noise_cast = base_noise.to_dtype(dtype).map_err(|e| e.to_string())?;
                    scheduler
                        .add_noise(init_lat, noise_cast, next_t)
                        .map_err(|e| format!("SDXL inpaint add_noise error: {e}"))?
                } else {
                    init_lat.clone()
                };
                let masked_gen = latents.broadcast_mul(mask_t).map_err(|e| e.to_string())?;
                let masked_orig = ref_lat
                    .broadcast_mul(inv_mask_t)
                    .map_err(|e| e.to_string())?;
                latents = (&masked_gen + &masked_orig).map_err(|e| e.to_string())?;
            }
            if let Some(ref ctrl_lat) = control_latent_opt {
                if idx + 1 < total_steps {
                    latents = apply_control_guidance_step(
                        &latents,
                        ctrl_lat,
                        &base_noise,
                        scheduler.as_ref(),
                        timesteps[idx + 1],
                        idx,
                        total_steps,
                        params.control_strength,
                        dtype,
                    )?;
                }
            }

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
        let remote_offload_active = remote_session.is_some();
        drop(remote_session);
        // unet drops here (~5.1 GB freed before FP32 VAE decode!)
        remote_offload_active
    };
    // Synchronize Metal so dropped UNet buffers are reclaimed before allocating FP32 VAE.
    let _ = device.synchronize();

    // =========================================================================
    // STAGE 3: FP32 VAE Decode (~0.35 GB) -> RGBA -> DROP
    // =========================================================================
    check_cancelled(&params.cancel_flag)?;
    on_event(SdPipelineEvent::StageStarted {
        stage: SdPipelineStage::VaeDecode,
        status: if sdxl_remote_offload_active {
            if let Some(endpoint) = params.worker_endpoint.as_deref() {
                format!("Stage 3/3: Offloading FP32 VAE decode to {endpoint}...")
            } else {
                format!("Stage 3/3: Loading FP32 VAE on {final_device_label}...")
            }
        } else {
            format!("Stage 3/3: Loading FP32 VAE on {final_device_label}...")
        },
    });
    let t_vae = std::time::Instant::now();
    let image = {
        let scaled_latents = scale_tensor_f32(&latents, vae_scale.recip())
            .and_then(|t| t.to_dtype(DType::F32).map_err(|e| e.to_string()))?;
        let remote_img = if sdxl_remote_offload_active {
            if let Some(endpoint) = params.worker_endpoint.as_deref() {
                let session_id = format!("sdxl_diff_{}", params.seed);
                match decode_vae_on_worker(
                    endpoint,
                    &params.model_path,
                    &session_id,
                    &scaled_latents,
                    &params.cancel_flag,
                ) {
                    Ok((image, worker_label)) => {
                        final_device_label = format!("{final_device_label} + {worker_label}");
                        Some(image)
                    }
                    Err(err) => {
                        check_cancelled(&params.cancel_flag)?;
                        if params.require_remote_worker {
                            return Err(format!(
                                "Remote SDXL VAE decode failed ({err}). Remote target was selected, so local fallback is disabled."
                            ));
                        }
                        let reason = format!(
                            "Remote SDXL VAE decode failed ({err}); falling back to local FP32 VAE"
                        );
                        tracing::warn!("{reason}");
                        fallback_events.push(reason.clone());
                        on_event(SdPipelineEvent::RemoteFallback {
                            reason,
                            device_label: final_device_label.clone(),
                        });
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some(image) = remote_img {
            image
        } else {
            let vae = load_fp32_vae(&params.model_path, &device, &params.cancel_flag)?;
            let decoded = vae_decode_fp32_auto(
                &vae,
                &scaled_latents,
                &device,
                &params.cancel_flag,
                |tile_idx, total_tiles| {
                    on_event(SdPipelineEvent::StageStarted {
                        stage: SdPipelineStage::VaeDecode,
                        status: if total_tiles > 1 {
                            format!(
                                "Stage 3/3: Decoding FP32 VAE tile {tile_idx}/{total_tiles} on {final_device_label}..."
                            )
                        } else {
                            format!(
                                "Stage 3/3: Decoding latent via FP32 VAE on {final_device_label}..."
                            )
                        },
                    });
                },
            )?;
            tensor_to_rgba(&decoded)?
        }
    };
    let _ = device.synchronize();
    stage_timings.vae_decode_ms = t_vae.elapsed().as_secs_f64() * 1000.0;
    on_event(SdPipelineEvent::StageCompleted {
        stage: SdPipelineStage::VaeDecode,
        elapsed_ms: stage_timings.vae_decode_ms,
    });

    Ok(SdGenerationOutput {
        image,
        device_label: final_device_label,
        architecture: "SDXL (Candle Staged)".into(),
        stage_timings,
        fallback_events,
    })
}

pub(crate) fn load_fp32_vae_public(
    model_path: &Path,
    device: &Device,
    cancel_flag: &Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
) -> Result<AutoEncoderKL, String> {
    load_fp32_vae(model_path, device, cancel_flag)
}

pub(crate) fn tensor_to_rgba_public(decoded: &Tensor) -> Result<SdImageBuffer, String> {
    tensor_to_rgba(decoded)
}

fn load_fp32_vae(
    model_path: &Path,
    device: &Device,
    cancel_flag: &Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
) -> Result<AutoEncoderKL, String> {
    let mmap = unsafe { candle::safetensors::MmapedSafetensors::new(model_path) }
        .map_err(|e| format!("Failed to mmap safetensors {}: {e}", model_path.display()))?;
    let all_names: Vec<String> = mmap.tensors().into_iter().map(|(n, _)| n).collect();
    let mut vae_map = HashMap::new();
    let mut vae_loaded = 0usize;
    for (i, name) in all_names.iter().enumerate() {
        if i % 16 == 0 {
            check_cancelled(cancel_flag)?;
        }
        if name.starts_with("first_stage_model.") {
            let tensor = mmap.load(name, device).map_err(|e| e.to_string())?;
            let t = if tensor.dtype() != DType::F32 {
                tensor.to_dtype(DType::F32).map_err(|e| e.to_string())?
            } else {
                tensor
            };
            vae_map.insert(remap_vae_key(name), t);
            vae_loaded += 1;
            if vae_loaded.is_multiple_of(32) {
                sync_metal_buffers(device);
            }
        }
    }
    drop(mmap);
    sync_metal_buffers(device);
    let vae_cfg = candle_transformers::models::stable_diffusion::vae::AutoEncoderKLConfig {
        block_out_channels: vec![128, 256, 512, 512],
        layers_per_block: 2,
        latent_channels: 4,
        norm_num_groups: 32,
        use_quant_conv: true,
        use_post_quant_conv: true,
    };
    let vs_vae = VarBuilder::from_tensors(vae_map, DType::F32, device);
    AutoEncoderKL::new(vs_vae, 3, 3, vae_cfg).map_err(|e| format!("Failed to build FP32 VAE: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_vae_response_requires_expected_dimensions_and_rgba_length() {
        let valid = crate::zgeneration::DecodeDiffusionVaeResponse {
            width: 8,
            height: 16,
            rgba: vec![255; 8 * 16 * 4],
            device_label: "NVIDIA CUDA (FP32 VAE)".into(),
        };
        let (image, device) = validate_worker_vae_response(valid, 2, 1).unwrap();
        assert_eq!((image.width, image.height), (8, 16));
        assert_eq!(image.rgba.len(), 8 * 16 * 4);
        assert_eq!(device, "NVIDIA CUDA (FP32 VAE)");

        let malformed = crate::zgeneration::DecodeDiffusionVaeResponse {
            width: 8,
            height: 16,
            rgba: vec![255; 12],
            device_label: "worker".into(),
        };
        assert!(validate_worker_vae_response(malformed, 2, 1).is_err());
    }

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
    fn sdxl_unet_remapping_preserves_up_block_attentions_and_upsamplers() {
        assert_eq!(
            remap_sdxl_unet_key("model.diffusion_model.output_blocks.2.1.norm.weight"),
            "up_blocks.0.attentions.2.norm.weight"
        );
        assert_eq!(
            remap_sdxl_unet_key("model.diffusion_model.output_blocks.2.2.conv.weight"),
            "up_blocks.0.upsamplers.0.conv.weight"
        );
        assert_eq!(
            remap_sdxl_unet_key("model.diffusion_model.output_blocks.5.1.proj_in.weight"),
            "up_blocks.1.attentions.2.proj_in.weight"
        );
        assert_eq!(
            remap_sdxl_unet_key("model.diffusion_model.output_blocks.5.2.conv.bias"),
            "up_blocks.1.upsamplers.0.conv.bias"
        );
        assert_eq!(sdxl_unet_config(None).sliced_attention_size, None);
        assert_eq!(
            kohya_base_to_unet_weight_key_for_arch(
                "lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q",
                true
            )
            .as_deref(),
            Some("down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.weight")
        );
        assert_eq!(
            kohya_base_to_unet_weight_key_for_arch("lora_unet_output_blocks_2_1_proj_in", true)
                .as_deref(),
            Some("up_blocks.0.attentions.2.proj_in.weight")
        );
        assert_eq!(
            kohya_base_to_unet_weight_key_for_arch(
                "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_ff_net_0_proj",
                false
            )
            .as_deref(),
            Some("down_blocks.1.attentions.0.transformer_blocks.0.ff.net.0.proj.weight")
        );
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
        let size = std::env::var("ZIGMA_TEST_SD_SIZE")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(512);
        let steps = std::env::var("ZIGMA_TEST_SD_STEPS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(2);
        let prompt = std::env::var("ZIGMA_TEST_SD_PROMPT").unwrap_or_else(|_| {
            "a glowing neon cyberpunk city street at night, reflections, 35mm film photography"
                .into()
        });
        let lora_path = std::env::var_os("ZIGMA_TEST_SD_LORA")
            .map(PathBuf::from)
            .filter(|p| p.is_file());
        let worker_endpoint = std::env::var("ZIGMA_TEST_SD_WORKER")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let sampler = std::env::var("ZIGMA_TEST_SD_SAMPLER").unwrap_or_else(|_| "dpmpp_2m".into());
        let scheduler =
            std::env::var("ZIGMA_TEST_SD_SCHEDULER").unwrap_or_else(|_| "karras".into());
        let params = SdGenerationParams {
            model_path,
            lora_path,
            lora_scale: 0.85,
            extra_loras: Vec::new(),
            init_image: None,
            inpaint_mask: None,
            control_image: None,
            control_mode: "canny".into(),
            control_strength: 0.0,
            denoise: 1.0,
            prompt,
            negative_prompt: "blurry, low quality, deformed, watermark".into(),
            width: size,
            height: size,
            steps,
            cfg_scale: 6.0,
            sampler,
            scheduler,
            seed: 42,
            cancel_flag: None,
            worker_endpoint,
            require_remote_worker: false,
        };
        let t0 = std::time::Instant::now();
        let out = run_safetensors_sd_pipeline_with_events(&params, |event| match event {
            SdPipelineEvent::StageStarted { stage, status } => {
                println!("[{:.2}s] START {:?}: {status}", t0.elapsed().as_secs_f64(), stage);
            }
            SdPipelineEvent::StageCompleted { stage, elapsed_ms } => {
                println!("[{:.2}s] DONE  {:?}: {elapsed_ms:.1} ms", t0.elapsed().as_secs_f64(), stage);
            }
            SdPipelineEvent::DenoiseStep { step, total_steps, step_ms, .. } => {
                println!("[{:.2}s] STEP  {step}/{total_steps} ({step_ms:.1} ms)", t0.elapsed().as_secs_f64(), );
            }
            SdPipelineEvent::RemoteFallback { reason, device_label } => {
                println!("[{:.2}s] FALLBACK -> {device_label}: {reason}", t0.elapsed().as_secs_f64());
            }
        })
        .expect("SD pipeline should load and run cleanly");
        assert_eq!(out.image.width, size as u32);
        assert_eq!(out.image.height, size as u32);
        assert_eq!(out.image.rgba.len(), size * size * 4);
        let non_zero = out.image.rgba.iter().step_by(4).filter(|&&r| r > 5).count();
        println!(
            "Rendered {}x{} ({}, {}) | non_zero_r={} | load={:.0}ms unet={:.0}ms denoise={:.0}ms vae={:.0}ms",
            out.image.width,
            out.image.height,
            out.architecture,
            out.device_label,
            non_zero,
            out.stage_timings.checkpoint_load_ms,
            out.stage_timings.unet_load_ms,
            out.stage_timings.denoise_ms,
            out.stage_timings.vae_decode_ms,
        );
        if let Ok(out_path) = std::env::var("ZIGMA_TEST_SD_OUT") {
            let img = image::RgbaImage::from_raw(out.image.width, out.image.height, out.image.rgba)
                .expect("valid rgba");
            img.save(&out_path).expect("save test png");
            println!("Saved test output to {out_path}");
        }
    }

    #[test]
    fn prompt_weighting_parses_parens_brackets_explicit_weights_and_escapes() {
        let segs = parse_prompt_weights(r"a (cyberpunk:1.35) ((neon)) [foggy] city \(night\)");
        assert_eq!(segs.len(), 7);
        assert_eq!(segs[0].0, "a ");
        assert!((segs[0].1 - 1.0).abs() < 1e-5);
        assert_eq!(segs[1].0, "cyberpunk");
        assert!((segs[1].1 - 1.35).abs() < 1e-5);
        assert_eq!(segs[3].0, "neon");
        assert!((segs[3].1 - 1.21).abs() < 1e-4);
        assert_eq!(segs[5].0, "foggy");
        assert!((segs[5].1 - (1.0 / 1.1)).abs() < 1e-4);
        assert_eq!(segs[6].0, " city (night)");
        assert!((segs[6].1 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn apply_chunk_token_weights_preserves_mean_and_handles_identity() {
        let dev = Device::Cpu;
        let data: Vec<f32> = (0..77 * 4).map(|i| (i as f32 * 0.01) + 0.5).collect();
        let hidden = Tensor::from_vec(data, (1, 77, 4), &dev).unwrap();
        let mut weights = [1.0f32; 77];
        let id = apply_chunk_token_weights(&hidden, &weights, &dev).unwrap();
        let id_diff = (&hidden - &id)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(id_diff < 1e-6);

        weights[1] = 1.5;
        weights[2] = 0.7;
        let weighted = apply_chunk_token_weights(&hidden, &weights, &dev).unwrap();
        let orig_mean = hidden.mean_all().unwrap().to_scalar::<f32>().unwrap();
        let new_mean = weighted.mean_all().unwrap().to_scalar::<f32>().unwrap();
        assert!((orig_mean - new_mean).abs() < 1e-4);
    }

    #[test]
    fn scale_tensor_f32_scales_without_promoting_dtype() {
        let dev = Device::Cpu;
        let t = Tensor::new(vec![1.0f32, -2.0, 0.5], &dev).unwrap();
        let scaled = scale_tensor_f32(&t, 0.13025).unwrap();
        assert_eq!(scaled.dtype(), DType::F32);
        assert_eq!(
            scaled.to_vec1::<f32>().unwrap(),
            vec![0.13025f32, -0.2605, 0.065125]
        );
        // Reciprocal round-trip mirrors the VAE encode/decode scaling pair.
        let back = scale_tensor_f32(&scaled, 0.13025f32.recip()).unwrap();
        let vals = back.to_vec1::<f32>().unwrap();
        assert!((vals[0] - 1.0).abs() < 1e-5, "{vals:?}");
        assert!((vals[1] + 2.0).abs() < 1e-5, "{vals:?}");

        // F16 latents (the Metal decode case) must not mismatch against an F32 scalar.
        let t16 = t.to_dtype(DType::F16).unwrap();
        let scaled16 = scale_tensor_f32(&t16, 0.13025).unwrap();
        assert_eq!(scaled16.dtype(), DType::F16);
        let _ = dev.synchronize();

        // Same scaling must work on Metal, where the f64 affine path is unsupported.
        #[cfg(target_os = "macos")]
        if let Ok(metal) = Device::new_metal(0) {
            let t = Tensor::new(vec![1.0f32, -2.0, 0.5], &metal).unwrap();
            let scaled = scale_tensor_f32(&t, 0.13025).unwrap();
            assert_eq!(scaled.dtype(), DType::F32);
            let vals = scaled.to_vec1::<f32>().unwrap();
            assert!((vals[0] - 0.13025).abs() < 1e-5, "{vals:?}");
            assert!((vals[1] + 0.2605).abs() < 1e-5, "{vals:?}");
            // F16 Metal latents, as produced by the FP16 UNet before VAE decode.
            let t16 = t.to_dtype(DType::F16).unwrap();
            let scaled16 = scale_tensor_f32(&t16, 0.13025).unwrap();
            assert_eq!(scaled16.dtype(), DType::F16);
            let back = scale_tensor_f32(&scaled16, 0.13025f32.recip()).unwrap();
            let vals = back.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap();
            assert!((vals[0] - 1.0).abs() < 1e-3, "{vals:?}");
            let _ = metal.synchronize();
        }
    }

    #[test]
    fn remote_init_failure_reason_classifies_worker_errors() {
        let auth = remote_init_failure_reason(
            "diffusion",
            "http://10.77.0.2:50051",
            "models/a.safetensors",
            "",
            "status: Unauthenticated, message: \"missing authorization token\"",
        );
        assert!(auth.contains("authentication failed"), "{auth}");
        assert!(auth.contains("models/a.safetensors"), "{auth}");

        let asset = remote_init_failure_reason(
            "SDXL",
            "http://10.77.0.2:50051",
            "models/missing.safetensors",
            "models/lora.safetensors",
            "status: NotFound, message: \"Safetensors checkpoint 'models/missing.safetensors' not found in allowed worker directories\"",
        );
        assert!(asset.contains("asset not found on worker"), "{asset}");
        assert!(asset.contains("ZIGMA_ALLOWED_MODEL_DIRS"), "{asset}");
        assert!(asset.contains("models/lora.safetensors"), "{asset}");
        // Raw worker error is always preserved for diagnosis.
        assert!(asset.contains("NotFound"), "{asset}");
    }

    #[test]
    fn tiled_vae_feathering_covers_full_extent_with_positive_weights() {
        let total = 192usize; // 1536px latent
        let tile = 64usize;
        let overlap = 16usize;
        let starts = compute_tile_starts(total, tile, overlap);
        assert_eq!(starts, vec![0, 48, 96, 128]);
        let mut acc = vec![0.0f32; total];
        for (i, &s) in starts.iter().enumerate() {
            let left_ov = if i > 0 {
                (starts[i - 1] + tile).saturating_sub(s)
            } else {
                0
            };
            let right_ov = if i + 1 < starts.len() {
                (s + tile).saturating_sub(starts[i + 1])
            } else {
                0
            };
            let w = build_tile_1d_weights(tile, left_ov, right_ov);
            for (k, &wk) in w.iter().enumerate() {
                acc[s + k] += wk;
            }
        }
        assert!(acc.iter().all(|&v| v > 0.25));
    }

    #[test]
    fn prepare_latent_inpaint_mask_downsamples_and_complements() {
        let mut pixels = vec![0u8; 16 * 16];
        for y in 4..12 {
            for x in 4..12 {
                pixels[y * 16 + x] = 255;
            }
        }
        let (mask, inv) =
            prepare_latent_inpaint_mask(16, 16, &pixels, 8, 8, DType::F32, &Device::Cpu).unwrap();
        assert_eq!(mask.dims(), &[1, 1, 8, 8]);
        let sum = (&mask + &inv).unwrap();
        let max_err = (sum - 1.0f64)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(max_err < 1e-5);
    }

    #[test]
    fn select_coordinator_device_matches_active_accelerator_unless_cpu_override() {
        let (dev_remote, dtype_remote, _label_remote) = select_coordinator_device(true);
        let (dev_local, dtype_local, _label_local) = select_coordinator_device(false);
        assert_eq!(dev_remote.is_metal(), dev_local.is_metal());
        assert_eq!(dtype_remote, dtype_local);
    }

    #[test]
    fn run_cancellable_rpc_aborts_immediately_on_cancel_and_timeout() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build runtime");
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cancel_trigger = std::sync::Arc::clone(&cancel);
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(60));
            cancel_trigger.store(true, Ordering::SeqCst);
        });
        let t0 = std::time::Instant::now();
        let err = run_cancellable_rpc(
            &rt,
            &Some(cancel),
            std::time::Duration::from_secs(30),
            "test rpc",
            async {
                tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                Ok::<(), String>(())
            },
        )
        .expect_err("cancelled rpc must abort");
        assert!(err.contains("cancelled"), "unexpected err: {err}");
        assert!(
            t0.elapsed() < std::time::Duration::from_secs(2),
            "cancel took too long: {:?}",
            t0.elapsed()
        );

        let timeout_err = run_cancellable_rpc(
            &rt,
            &None,
            std::time::Duration::from_millis(50),
            "slow rpc",
            async {
                tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                Ok::<(), String>(())
            },
        )
        .expect_err("slow rpc must time out");
        assert!(
            timeout_err.contains("timed out"),
            "unexpected timeout err: {timeout_err}"
        );
    }

    #[test]
    fn unipc_exponential_schedule_is_log_linear_and_steps_cleanly() {
        let mut sched = build_sd_scheduler_seeded("unipc", "exponential", 20, 42)
            .expect("build unipc exponential");
        let karras =
            build_sd_scheduler_seeded("unipc", "karras", 20, 42).expect("build unipc karras");
        let ts = sched.timesteps().to_vec();
        assert_eq!(ts.len(), 20);
        assert_ne!(ts, karras.timesteps());
        // UniPC's `FromSigmas` maps log(sigma) linearly onto 0..=999, so a true exponential
        // (log-linear) sigma schedule spaces timesteps evenly (~472 at midpoint), whereas the
        // old linear rho=1.0 schedule clustered midpoint timesteps around ~890.
        let mid_t = ts[ts.len() / 2];
        assert!(
            (440..=520).contains(&mid_t),
            "expected log-linear exponential midpoint timestep in 440..=520, got {mid_t} (timesteps: {ts:?})"
        );
        let sample = Tensor::zeros((1, 4, 8, 8), DType::F32, &Device::Cpu).unwrap();
        let pred = Tensor::ones((1, 4, 8, 8), DType::F32, &Device::Cpu).unwrap();
        let next = sched.step(&pred, ts[0], &sample).expect("unipc cpu step");
        assert_eq!(next.dims(), &[1, 4, 8, 8]);

        // Verify Metal FP16 round-trip succeeds without Metal F64 kernel errors.
        #[cfg(target_os = "macos")]
        if let Ok(metal_dev) = Device::new_metal(0) {
            let mut metal_sched = build_sd_scheduler_seeded("unipc", "karras", 10, 42)
                .expect("build unipc karras for metal");
            let mts = metal_sched.timesteps().to_vec();
            let ms = Tensor::zeros((1, 4, 8, 8), DType::F16, &metal_dev).unwrap();
            let mp = Tensor::ones((1, 4, 8, 8), DType::F16, &metal_dev).unwrap();
            let mnext = metal_sched
                .step(&mp, mts[0], &ms)
                .expect("unipc metal step");
            assert!(mnext.device().is_metal());
            assert_eq!(mnext.dtype(), DType::F16);
            assert_eq!(mnext.dims(), &[1, 4, 8, 8]);
        }
    }

    #[test]
    fn apply_cfg_f32_preserves_precision_and_casts_output() {
        let uncond = Tensor::full(1.0f32, (1, 4, 2, 2), &Device::Cpu)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let text = Tensor::full(3.0f32, (1, 4, 2, 2), &Device::Cpu)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let out = apply_cfg_f32(&uncond, &text, 7.5, DType::F16).unwrap();
        assert_eq!(out.dtype(), DType::F16);
        let v = out
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        // 1.0 + (3.0 - 1.0) * 7.5 = 16.0
        assert!((v[0] - 16.0).abs() < 1e-2);
    }

    #[test]
    fn clear_sd_model_cache_bumps_epoch_without_blocking() {
        let before = SD_CACHE_EPOCH.load(Ordering::SeqCst);
        let _ = clear_sd_model_cache();
        let after = SD_CACHE_EPOCH.load(Ordering::SeqCst);
        assert!(after > before);
        assert!(!is_sd_model_cached());
    }
}
