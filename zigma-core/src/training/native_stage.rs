//! Safe Rust bridge for native GPU training stages:
//! - macOS: Apple Metal + `MPSMatrixMultiplication` + fused MSL FlashAttention-2 (fwd/bwd)
//! - Linux/CUDA: NVIDIA cuBLAS + custom `sm_61`-safe tiled SRAM FlashAttention-2 (fwd/bwd)
//!
//! All parameter weights, AdamW moments, accumulated gradients, and per-layer activation
//! arenas are pre-allocated once on device at stage creation, eliminating dynamic GPU
//! allocator churn and per-step host/device stalls.

use super::autodiff::{Weights, IGNORE_INDEX};
use super::model::TransformerConfig;
use super::trainer::TrainerConfig;
#[cfg(any(has_native_metal, has_native_cuda))]
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Mutex;

#[cfg(any(has_native_metal, has_native_cuda))]
use std::ffi::CStr;
#[cfg(any(has_native_metal, has_native_cuda))]
use std::ptr::NonNull;

/// Opaque ticket identifying a reserved Stage-1 activation cache slot for an
/// in-flight pipelined micro-batch.
#[derive(Debug)]
pub struct NativeStage1Ticket {
    slot: usize,
    batch_size: usize,
    seq_len: usize,
}

impl NativeStage1Ticket {
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }
}

/// Returns `true` when this binary was compiled with a native GPU training engine
/// (Apple Metal on macOS or native CUDA/cuBLAS on Linux).
pub const fn is_native_gpu_compiled() -> bool {
    cfg!(any(has_native_metal, has_native_cuda))
}

/// Returns the compile-time native GPU backend identifier (`"metal"`, `"native-cuda"`, or `"none"`).
pub const fn compiled_native_backend_name() -> &'static str {
    #[cfg(has_native_metal)]
    {
        "metal"
    }
    #[cfg(all(not(has_native_metal), has_native_cuda))]
    {
        "native-cuda"
    }
    #[cfg(not(any(has_native_metal, has_native_cuda)))]
    {
        "none"
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParamKind {
    TokenEmbeddings = 0,
    FinalNormGamma = 1,
    LmHead = 2,
    Norm1Gamma = 3,
    AttnWq = 4,
    AttnWk = 5,
    AttnWv = 6,
    AttnWout = 7,
    Norm2Gamma = 8,
    MlpWgate = 9,
    MlpWup = 10,
    MlpWdown = 11,
}

#[repr(u32)]
#[cfg_attr(not(any(has_native_metal, has_native_cuda)), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParamSlot {
    Weight = 0,
    OptM = 1,
    OptV = 2,
    Grad = 3,
}

#[cfg_attr(not(any(has_native_metal, has_native_cuda)), allow(dead_code))]
#[derive(Debug, Clone)]
struct ParamDescriptor {
    name: String,
    kind: ParamKind,
    local_layer: u32,
    len: usize,
}

#[cfg(any(has_native_metal, has_native_cuda))]
mod ffi {
    use std::ffi::c_char;

    #[repr(C)]
    pub struct ZigmaNativeStage {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct ZigmaNativeStageConfig {
        pub vocab_size: u32,
        pub d_model: u32,
        pub num_heads: u32,
        pub num_layers: u32,
        pub d_ff: u32,
        pub max_seq_len: u32,
        pub max_batch_size: u32,
        pub start_layer: u32,
        pub end_layer: u32,
        pub max_in_flight: u32,
        pub rms_norm_eps: f32,
        pub rope_theta: f32,
        pub include_embeddings: u8,
        pub include_head: u8,
        pub amp_fp16: u8,
        pub reserved: u8,
    }

    #[repr(C)]
    pub struct ZigmaNativeAdamWConfig {
        pub learning_rate: f32,
        pub beta1: f32,
        pub beta2: f32,
        pub eps: f32,
        pub weight_decay: f32,
        pub clip_scale: f32,
        pub step: u64,
    }

    extern "C" {
        pub fn zigma_native_stage_create(
            cfg: *const ZigmaNativeStageConfig,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut ZigmaNativeStage;

        pub fn zigma_native_stage_destroy(stage: *mut ZigmaNativeStage);

        pub fn zigma_native_stage_device_info(
            stage: *const ZigmaNativeStage,
            out_buf: *mut c_char,
            out_cap: usize,
        ) -> i32;

        pub fn zigma_native_stage_allocated_bytes(stage: *const ZigmaNativeStage) -> u64;

        pub fn zigma_native_stage_upload_param(
            stage: *mut ZigmaNativeStage,
            kind: u32,
            local_layer_idx: u32,
            slot: u32,
            data: *const f32,
            len: usize,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;

        pub fn zigma_native_stage_download_param(
            stage: *const ZigmaNativeStage,
            kind: u32,
            local_layer_idx: u32,
            slot: u32,
            out_data: *mut f32,
            len: usize,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;

        pub fn zigma_native_stage_forward_tokens(
            stage: *mut ZigmaNativeStage,
            cache_slot: u32,
            tokens: *const u32,
            batch_size: u32,
            seq_len: u32,
            prefix_len: u32,
            vlm_grid: u32,
            out_boundary: *mut f32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;

        pub fn zigma_native_stage_forward_embeddings(
            stage: *mut ZigmaNativeStage,
            cache_slot: u32,
            input_embeddings: *const f32,
            batch_size: u32,
            seq_len: u32,
            prefix_len: u32,
            vlm_grid: u32,
            out_boundary: *mut f32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;

        pub fn zigma_native_stage_backward_from_boundary(
            stage: *mut ZigmaNativeStage,
            cache_slot: u32,
            grad_output: *const f32,
            batch_size: u32,
            seq_len: u32,
            compute_param_grads: u8,
            out_grad_input: *mut f32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;

        pub fn zigma_native_stage_forward_backward_stage2(
            stage: *mut ZigmaNativeStage,
            input_activations: *const f32,
            masked_targets: *const i64,
            batch_size: u32,
            seq_len: u32,
            prefix_len: u32,
            vlm_grid: u32,
            compute_param_grads: u8,
            out_loss: *mut f32,
            out_grad_input: *mut f32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;

        pub fn zigma_native_stage_forward_backward_full_tokens(
            stage: *mut ZigmaNativeStage,
            tokens: *const u32,
            masked_targets: *const i64,
            batch_size: u32,
            seq_len: u32,
            prefix_len: u32,
            vlm_grid: u32,
            compute_param_grads: u8,
            out_loss: *mut f32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;

        pub fn zigma_native_stage_eval_stage1_tokens(
            stage: *mut ZigmaNativeStage,
            tokens: *const u32,
            batch_size: u32,
            seq_len: u32,
            out_boundary: *mut f32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;

        pub fn zigma_native_stage_eval_stage2_loss(
            stage: *mut ZigmaNativeStage,
            input_activations: *const f32,
            masked_targets: *const i64,
            batch_size: u32,
            seq_len: u32,
            prefix_len: u32,
            vlm_grid: u32,
            out_loss: *mut f32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;

        pub fn zigma_native_stage_average_gradients(
            stage: *mut ZigmaNativeStage,
            divisor: f32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;

        pub fn zigma_native_stage_grad_norm_sq_checked(
            stage: *mut ZigmaNativeStage,
            out_is_finite: *mut u8,
            out_norm_sq: *mut f64,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;

        pub fn zigma_native_stage_clear_gradients(
            stage: *mut ZigmaNativeStage,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;

        pub fn zigma_native_stage_adamw_step(
            stage: *mut ZigmaNativeStage,
            cfg: *const ZigmaNativeAdamWConfig,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
    }
}

#[cfg(any(has_native_metal, has_native_cuda))]
struct RawNativeHandle(NonNull<ffi::ZigmaNativeStage>);

// SAFETY: The underlying Metal/CUDA stage handle is exclusively owned by this wrapper
// and all accesses are serialized through the containing `Mutex`.
#[cfg(any(has_native_metal, has_native_cuda))]
unsafe impl Send for RawNativeHandle {}

#[cfg(any(has_native_metal, has_native_cuda))]
impl Drop for RawNativeHandle {
    fn drop(&mut self) {
        // SAFETY: Pointer was created by `zigma_native_stage_create` and is destroyed once.
        unsafe {
            ffi::zigma_native_stage_destroy(self.0.as_ptr());
        }
    }
}

#[cfg(any(has_native_metal, has_native_cuda))]
fn extract_err(buf: &[std::ffi::c_char], fallback: &str) -> String {
    // SAFETY: `buf` is always NUL-terminated by the C shim or initialized with zeros.
    let msg = unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .trim()
        .to_string();
    if msg.is_empty() {
        fallback.to_string()
    } else {
        msg
    }
}

#[cfg_attr(not(any(has_native_metal, has_native_cuda)), allow(dead_code))]
struct StageRuntimeState {
    #[cfg(any(has_native_metal, has_native_cuda))]
    handle: RawNativeHandle,
    slot_in_use: Vec<bool>,
    has_pending_grads: bool,
}

/// Device-resident native GPU training stage backed by Metal/MPS or CUDA/cuBLAS
/// with fused FlashAttention-2 forward and backward kernels.
pub struct NativeResidentStage {
    pub config: TransformerConfig,
    pub layer_range: Range<usize>,
    pub include_embeddings: bool,
    pub include_head: bool,
    pub amp_fp16: bool,
    pub max_batch_size: usize,
    pub host_synced: bool,
    #[cfg_attr(not(any(has_native_metal, has_native_cuda)), allow(dead_code))]
    params: Vec<ParamDescriptor>,
    state: Mutex<StageRuntimeState>,
}

fn build_param_descriptors(
    config: &TransformerConfig,
    layer_range: &Range<usize>,
    include_embeddings: bool,
    include_head: bool,
) -> Result<Vec<ParamDescriptor>, String> {
    let dm = config.d_model;
    let dff = config.d_ff;
    let vocab = config.vocab_size;
    let dm_dm = dm
        .checked_mul(dm)
        .ok_or_else(|| "d_model * d_model overflow".to_string())?;
    let dm_dff = dm
        .checked_mul(dff)
        .ok_or_else(|| "d_model * d_ff overflow".to_string())?;
    let vocab_dm = vocab
        .checked_mul(dm)
        .ok_or_else(|| "vocab_size * d_model overflow".to_string())?;

    let mut params = Vec::new();
    if include_embeddings {
        params.push(ParamDescriptor {
            name: "token_embeddings".into(),
            kind: ParamKind::TokenEmbeddings,
            local_layer: 0,
            len: vocab_dm,
        });
    }
    for (local_idx, global_layer) in layer_range.clone().enumerate() {
        let local_u32 = u32::try_from(local_idx).map_err(|_| "layer index overflow".to_string())?;
        let prefix = format!("layer_{global_layer}");
        params.push(ParamDescriptor {
            name: format!("{prefix}.norm1.gamma"),
            kind: ParamKind::Norm1Gamma,
            local_layer: local_u32,
            len: dm,
        });
        params.push(ParamDescriptor {
            name: format!("{prefix}.attn.w_q"),
            kind: ParamKind::AttnWq,
            local_layer: local_u32,
            len: dm_dm,
        });
        params.push(ParamDescriptor {
            name: format!("{prefix}.attn.w_k"),
            kind: ParamKind::AttnWk,
            local_layer: local_u32,
            len: dm_dm,
        });
        params.push(ParamDescriptor {
            name: format!("{prefix}.attn.w_v"),
            kind: ParamKind::AttnWv,
            local_layer: local_u32,
            len: dm_dm,
        });
        params.push(ParamDescriptor {
            name: format!("{prefix}.attn.w_out"),
            kind: ParamKind::AttnWout,
            local_layer: local_u32,
            len: dm_dm,
        });
        params.push(ParamDescriptor {
            name: format!("{prefix}.norm2.gamma"),
            kind: ParamKind::Norm2Gamma,
            local_layer: local_u32,
            len: dm,
        });
        params.push(ParamDescriptor {
            name: format!("{prefix}.mlp.w_gate"),
            kind: ParamKind::MlpWgate,
            local_layer: local_u32,
            len: dm_dff,
        });
        params.push(ParamDescriptor {
            name: format!("{prefix}.mlp.w_up"),
            kind: ParamKind::MlpWup,
            local_layer: local_u32,
            len: dm_dff,
        });
        params.push(ParamDescriptor {
            name: format!("{prefix}.mlp.w_down"),
            kind: ParamKind::MlpWdown,
            local_layer: local_u32,
            len: dm_dff,
        });
    }
    if include_head {
        params.push(ParamDescriptor {
            name: "final_norm.gamma".into(),
            kind: ParamKind::FinalNormGamma,
            local_layer: 0,
            len: dm,
        });
        params.push(ParamDescriptor {
            name: "lm_head".into(),
            kind: ParamKind::LmHead,
            local_layer: 0,
            len: vocab_dm,
        });
    }
    Ok(params)
}

impl NativeResidentStage {
    #[allow(clippy::too_many_arguments)]
    pub fn new_for_stage(
        config: &TransformerConfig,
        weights: &Weights,
        host_optimizer_m: &Weights,
        host_optimizer_v: &Weights,
        layer_range: Range<usize>,
        include_embeddings: bool,
        include_head: bool,
        amp_fp16: bool,
        max_in_flight: usize,
    ) -> Result<Self, String> {
        Self::new_for_stage_with_batch(
            config,
            weights,
            host_optimizer_m,
            host_optimizer_v,
            layer_range,
            include_embeddings,
            include_head,
            amp_fp16,
            max_in_flight,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_for_stage_with_batch(
        config: &TransformerConfig,
        weights: &Weights,
        host_optimizer_m: &Weights,
        host_optimizer_v: &Weights,
        layer_range: Range<usize>,
        include_embeddings: bool,
        include_head: bool,
        amp_fp16: bool,
        max_in_flight: usize,
        max_batch_size: usize,
    ) -> Result<Self, String> {
        config.validate()?;
        if layer_range.start > layer_range.end || layer_range.end > config.num_layers {
            return Err(format!(
                "Invalid layer range {:?} for model with {} layers",
                layer_range, config.num_layers
            ));
        }
        let head_dim = config.d_model / config.num_heads;
        if head_dim == 0 || head_dim > 256 || !head_dim.is_multiple_of(2) {
            return Err(format!(
                "Native FlashAttention-2 requires even head_dim in 2..=256 (got {head_dim})"
            ));
        }
        let max_in_flight = max_in_flight.clamp(1, 16);
        let max_batch_size = max_batch_size.clamp(1, 64);
        let params =
            build_param_descriptors(config, &layer_range, include_embeddings, include_head)?;

        // Validate every required weight & optional optimizer moment before allocating on GPU.
        for desc in &params {
            let w = weights
                .get(&desc.name)
                .ok_or_else(|| format!("Missing required weight {}", desc.name))?;
            if w.len() != desc.len || !crate::compute::zig_kernels::check_finite_f32(w) {
                return Err(format!("Invalid weight buffer for {}", desc.name));
            }
            if let Some(m) = host_optimizer_m.get(&desc.name) {
                if m.len() != desc.len || !crate::compute::zig_kernels::check_finite_f32(m) {
                    return Err(format!("Invalid optimizer_m buffer for {}", desc.name));
                }
            }
            if let Some(v) = host_optimizer_v.get(&desc.name) {
                if v.len() != desc.len || !crate::compute::zig_kernels::check_finite_f32(v) {
                    return Err(format!("Invalid optimizer_v buffer for {}", desc.name));
                }
            }
        }

        #[cfg(any(has_native_metal, has_native_cuda))]
        {
            let ffi_cfg = ffi::ZigmaNativeStageConfig {
                vocab_size: u32::try_from(config.vocab_size)
                    .map_err(|_| "vocab_size overflow".to_string())?,
                d_model: u32::try_from(config.d_model)
                    .map_err(|_| "d_model overflow".to_string())?,
                num_heads: u32::try_from(config.num_heads)
                    .map_err(|_| "num_heads overflow".to_string())?,
                num_layers: u32::try_from(config.num_layers)
                    .map_err(|_| "num_layers overflow".to_string())?,
                d_ff: u32::try_from(config.d_ff).map_err(|_| "d_ff overflow".to_string())?,
                max_seq_len: u32::try_from(config.max_seq_len)
                    .map_err(|_| "max_seq_len overflow".to_string())?,
                max_batch_size: u32::try_from(max_batch_size)
                    .map_err(|_| "max_batch_size overflow".to_string())?,
                start_layer: u32::try_from(layer_range.start)
                    .map_err(|_| "start_layer overflow".to_string())?,
                end_layer: u32::try_from(layer_range.end)
                    .map_err(|_| "end_layer overflow".to_string())?,
                max_in_flight: u32::try_from(max_in_flight)
                    .map_err(|_| "max_in_flight overflow".to_string())?,
                rms_norm_eps: config.rms_norm_eps,
                rope_theta: config.rope_theta,
                include_embeddings: u8::from(include_embeddings),
                include_head: u8::from(include_head),
                amp_fp16: u8::from(amp_fp16),
                reserved: 0,
            };

            let mut err_buf = [0 as std::ffi::c_char; 512];
            // SAFETY: `ffi_cfg` and `err_buf` are valid for the duration of the call.
            let raw = unsafe {
                ffi::zigma_native_stage_create(&ffi_cfg, err_buf.as_mut_ptr(), err_buf.len())
            };
            let handle = NonNull::new(raw).map(RawNativeHandle).ok_or_else(|| {
                extract_err(&err_buf, "Failed to initialize native GPU training stage")
            })?;

            // Upload all weights and optional optimizer moments.
            for desc in &params {
                if let Some(w) = weights.get(&desc.name) {
                    err_buf.fill(0);
                    let rc = unsafe {
                        ffi::zigma_native_stage_upload_param(
                            handle.0.as_ptr(),
                            desc.kind as u32,
                            desc.local_layer,
                            ParamSlot::Weight as u32,
                            w.as_ptr(),
                            w.len(),
                            err_buf.as_mut_ptr(),
                            err_buf.len(),
                        )
                    };
                    if rc != 0 {
                        return Err(extract_err(
                            &err_buf,
                            &format!("Failed uploading weight {}", desc.name),
                        ));
                    }
                }
                if let Some(m) = host_optimizer_m.get(&desc.name) {
                    err_buf.fill(0);
                    let rc = unsafe {
                        ffi::zigma_native_stage_upload_param(
                            handle.0.as_ptr(),
                            desc.kind as u32,
                            desc.local_layer,
                            ParamSlot::OptM as u32,
                            m.as_ptr(),
                            m.len(),
                            err_buf.as_mut_ptr(),
                            err_buf.len(),
                        )
                    };
                    if rc != 0 {
                        return Err(extract_err(
                            &err_buf,
                            &format!("Failed uploading optimizer_m {}", desc.name),
                        ));
                    }
                }
                if let Some(v) = host_optimizer_v.get(&desc.name) {
                    err_buf.fill(0);
                    let rc = unsafe {
                        ffi::zigma_native_stage_upload_param(
                            handle.0.as_ptr(),
                            desc.kind as u32,
                            desc.local_layer,
                            ParamSlot::OptV as u32,
                            v.as_ptr(),
                            v.len(),
                            err_buf.as_mut_ptr(),
                            err_buf.len(),
                        )
                    };
                    if rc != 0 {
                        return Err(extract_err(
                            &err_buf,
                            &format!("Failed uploading optimizer_v {}", desc.name),
                        ));
                    }
                }
            }

            Ok(Self {
                config: config.clone(),
                layer_range,
                include_embeddings,
                include_head,
                amp_fp16,
                max_batch_size,
                host_synced: true,
                params,
                state: Mutex::new(StageRuntimeState {
                    handle,
                    slot_in_use: vec![false; max_in_flight],
                    has_pending_grads: false,
                }),
            })
        }

        #[cfg(not(any(has_native_metal, has_native_cuda)))]
        {
            let _ = (params, max_in_flight, max_batch_size, amp_fp16);
            Err("Native GPU training engine is not compiled into this binary (enable macOS Metal or Linux `--features native-cuda`)".into())
        }
    }

    pub fn device_info(&self) -> String {
        #[cfg(any(has_native_metal, has_native_cuda))]
        {
            let Ok(guard) = self.state.lock() else {
                return "native-gpu (lock poisoned)".into();
            };
            let mut out = [0 as std::ffi::c_char; 256];
            let rc = unsafe {
                ffi::zigma_native_stage_device_info(
                    guard.handle.0.as_ptr(),
                    out.as_mut_ptr(),
                    out.len(),
                )
            };
            if rc == 0 {
                extract_err(&out, compiled_native_backend_name())
            } else {
                compiled_native_backend_name().to_string()
            }
        }
        #[cfg(not(any(has_native_metal, has_native_cuda)))]
        {
            "unavailable".into()
        }
    }

    pub fn allocated_bytes(&self) -> u64 {
        #[cfg(any(has_native_metal, has_native_cuda))]
        {
            let Ok(guard) = self.state.lock() else {
                return 0;
            };
            unsafe { ffi::zigma_native_stage_allocated_bytes(guard.handle.0.as_ptr()) }
        }
        #[cfg(not(any(has_native_metal, has_native_cuda)))]
        {
            0
        }
    }

    pub fn forward_stage1_tokens(
        &mut self,
        tokens: &[u32],
        prefix_len: usize,
        vlm_grid: Option<usize>,
    ) -> Result<(Vec<f32>, NativeStage1Ticket), String> {
        self.forward_stage1_tokens_batched(tokens, 1, tokens.len(), prefix_len, vlm_grid)
    }

    pub fn forward_stage1_tokens_batched(
        &mut self,
        tokens: &[u32],
        batch_size: usize,
        seq_len: usize,
        prefix_len: usize,
        vlm_grid: Option<usize>,
    ) -> Result<(Vec<f32>, NativeStage1Ticket), String> {
        if !self.include_embeddings {
            return Err("Stage does not own token_embeddings".into());
        }
        let total_tokens = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| "Token count overflow".to_string())?;
        if batch_size == 0
            || batch_size > self.max_batch_size
            || seq_len == 0
            || seq_len > self.config.max_seq_len
            || tokens.len() != total_tokens
            || tokens
                .iter()
                .any(|&t| (t as usize) >= self.config.vocab_size)
        {
            return Err("Invalid token batch for native Stage 1 forward".into());
        }
        let out_len = total_tokens
            .checked_mul(self.config.d_model)
            .ok_or_else(|| "Boundary size overflow".to_string())?;

        #[cfg(any(has_native_metal, has_native_cuda))]
        {
            let mut out_boundary = vec![0.0f32; out_len];
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "Native stage mutex poisoned".to_string())?;
            let slot = guard
                .slot_in_use
                .iter()
                .position(|&used| !used)
                .ok_or_else(|| {
                    "No free native Stage-1 cache slots (increase max_in_flight)".to_string()
                })?;
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                ffi::zigma_native_stage_forward_tokens(
                    guard.handle.0.as_ptr(),
                    slot as u32,
                    tokens.as_ptr(),
                    batch_size as u32,
                    seq_len as u32,
                    prefix_len as u32,
                    vlm_grid.unwrap_or(0) as u32,
                    out_boundary.as_mut_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(extract_err(
                    &err_buf,
                    "Native Stage-1 forward_tokens failed",
                ));
            }
            guard.slot_in_use[slot] = true;
            Ok((
                out_boundary,
                NativeStage1Ticket {
                    slot,
                    batch_size,
                    seq_len,
                },
            ))
        }
        #[cfg(not(any(has_native_metal, has_native_cuda)))]
        {
            let _ = (prefix_len, vlm_grid, out_len);
            Err("Native GPU backend not compiled".into())
        }
    }

    pub fn forward_stage1_embeddings(
        &mut self,
        input_embeddings: &[f32],
        seq_len: usize,
        prefix_len: usize,
        vlm_grid: Option<usize>,
    ) -> Result<(Vec<f32>, NativeStage1Ticket), String> {
        self.forward_stage1_embeddings_batched(input_embeddings, 1, seq_len, prefix_len, vlm_grid)
    }

    pub fn forward_stage1_embeddings_batched(
        &mut self,
        input_embeddings: &[f32],
        batch_size: usize,
        seq_len: usize,
        prefix_len: usize,
        vlm_grid: Option<usize>,
    ) -> Result<(Vec<f32>, NativeStage1Ticket), String> {
        let total_tokens = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| "Embedding batch overflow".to_string())?;
        let expected_len = total_tokens
            .checked_mul(self.config.d_model)
            .ok_or_else(|| "Embedding size overflow".to_string())?;
        if batch_size == 0
            || batch_size > self.max_batch_size
            || seq_len == 0
            || seq_len > self.config.max_seq_len
            || input_embeddings.len() != expected_len
        {
            return Err("Invalid embeddings batch for native Stage 1 forward".into());
        }

        #[cfg(any(has_native_metal, has_native_cuda))]
        {
            let mut out_boundary = vec![0.0f32; expected_len];
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "Native stage mutex poisoned".to_string())?;
            let slot = guard
                .slot_in_use
                .iter()
                .position(|&used| !used)
                .ok_or_else(|| {
                    "No free native Stage-1 cache slots (increase max_in_flight)".to_string()
                })?;
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                ffi::zigma_native_stage_forward_embeddings(
                    guard.handle.0.as_ptr(),
                    slot as u32,
                    input_embeddings.as_ptr(),
                    batch_size as u32,
                    seq_len as u32,
                    prefix_len as u32,
                    vlm_grid.unwrap_or(0) as u32,
                    out_boundary.as_mut_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(extract_err(
                    &err_buf,
                    "Native Stage-1 forward_embeddings failed",
                ));
            }
            guard.slot_in_use[slot] = true;
            Ok((
                out_boundary,
                NativeStage1Ticket {
                    slot,
                    batch_size,
                    seq_len,
                },
            ))
        }
        #[cfg(not(any(has_native_metal, has_native_cuda)))]
        {
            let _ = (prefix_len, vlm_grid, expected_len);
            Err("Native GPU backend not compiled".into())
        }
    }

    /// Releases a Stage-1 cache ticket without running backward (used on error/abort paths).
    pub fn release_stage1_ticket(&mut self, ticket: NativeStage1Ticket) {
        if let Ok(mut guard) = self.state.lock() {
            if let Some(used) = guard.slot_in_use.get_mut(ticket.slot) {
                *used = false;
            }
        }
    }

    pub fn backward_stage1_from_boundary(
        &mut self,
        ticket: NativeStage1Ticket,
        grad_output: &[f32],
        compute_param_grads: bool,
        return_grad_input: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        let expected_len = ticket
            .batch_size
            .checked_mul(ticket.seq_len)
            .and_then(|n| n.checked_mul(self.config.d_model))
            .ok_or_else(|| "Boundary gradient size overflow".to_string())?;
        if grad_output.len() != expected_len {
            self.release_stage1_ticket(ticket);
            return Err("Boundary gradient length mismatch".into());
        }

        #[cfg(any(has_native_metal, has_native_cuda))]
        {
            let mut grad_input = if return_grad_input {
                Some(vec![0.0f32; expected_len])
            } else {
                None
            };
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "Native stage mutex poisoned".to_string())?;
            let out_ptr = grad_input
                .as_mut()
                .map_or(std::ptr::null_mut(), Vec::as_mut_ptr);
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                ffi::zigma_native_stage_backward_from_boundary(
                    guard.handle.0.as_ptr(),
                    ticket.slot as u32,
                    grad_output.as_ptr(),
                    ticket.batch_size as u32,
                    ticket.seq_len as u32,
                    u8::from(compute_param_grads),
                    out_ptr,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if let Some(used) = guard.slot_in_use.get_mut(ticket.slot) {
                *used = false;
            }
            if rc != 0 {
                return Err(extract_err(&err_buf, "Native Stage-1 backward failed"));
            }
            if compute_param_grads {
                guard.has_pending_grads = true;
            }
            Ok(grad_input)
        }
        #[cfg(not(any(has_native_metal, has_native_cuda)))]
        {
            let _ = (compute_param_grads, return_grad_input);
            self.release_stage1_ticket(ticket);
            Err("Native GPU backend not compiled".into())
        }
    }

    pub fn forward_backward_stage2(
        &mut self,
        input_activations: &[f32],
        masked_targets: &[i64],
        seq_len: usize,
        prefix_len: usize,
        vlm_grid: Option<usize>,
        compute_param_grads: bool,
    ) -> Result<(f32, Vec<f32>), String> {
        self.forward_backward_stage2_batched(
            input_activations,
            masked_targets,
            1,
            seq_len,
            prefix_len,
            vlm_grid,
            compute_param_grads,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_stage2_batched(
        &mut self,
        input_activations: &[f32],
        masked_targets: &[i64],
        batch_size: usize,
        seq_len: usize,
        prefix_len: usize,
        vlm_grid: Option<usize>,
        compute_param_grads: bool,
    ) -> Result<(f32, Vec<f32>), String> {
        if !self.include_head {
            return Err("Stage does not own final_norm / lm_head".into());
        }
        let total_tokens = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| "Stage-2 batch overflow".to_string())?;
        let expected_len = total_tokens
            .checked_mul(self.config.d_model)
            .ok_or_else(|| "Stage-2 activation size overflow".to_string())?;
        if batch_size == 0
            || batch_size > self.max_batch_size
            || seq_len == 0
            || seq_len > self.config.max_seq_len
            || input_activations.len() != expected_len
            || masked_targets.len() != total_tokens
        {
            return Err("Invalid Stage-2 batch dimensions".into());
        }
        validate_masked_targets(masked_targets, self.config.vocab_size)?;

        #[cfg(any(has_native_metal, has_native_cuda))]
        {
            let mut loss = 0.0f32;
            let mut grad_input = vec![0.0f32; expected_len];
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "Native stage mutex poisoned".to_string())?;
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                ffi::zigma_native_stage_forward_backward_stage2(
                    guard.handle.0.as_ptr(),
                    input_activations.as_ptr(),
                    masked_targets.as_ptr(),
                    batch_size as u32,
                    seq_len as u32,
                    prefix_len as u32,
                    vlm_grid.unwrap_or(0) as u32,
                    u8::from(compute_param_grads),
                    &mut loss,
                    grad_input.as_mut_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(extract_err(
                    &err_buf,
                    "Native Stage-2 forward/backward failed",
                ));
            }
            if compute_param_grads {
                guard.has_pending_grads = true;
            }
            Ok((loss, grad_input))
        }
        #[cfg(not(any(has_native_metal, has_native_cuda)))]
        {
            let _ = (prefix_len, vlm_grid, compute_param_grads);
            Err("Native GPU backend not compiled".into())
        }
    }

    pub fn forward_backward_full_tokens(
        &mut self,
        tokens: &[u32],
        masked_targets: &[i64],
        prefix_len: usize,
        vlm_grid: Option<usize>,
        compute_param_grads: bool,
    ) -> Result<f32, String> {
        self.forward_backward_full_tokens_batched(
            tokens,
            masked_targets,
            1,
            tokens.len(),
            prefix_len,
            vlm_grid,
            compute_param_grads,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_full_tokens_batched(
        &mut self,
        tokens: &[u32],
        masked_targets: &[i64],
        batch_size: usize,
        seq_len: usize,
        prefix_len: usize,
        vlm_grid: Option<usize>,
        compute_param_grads: bool,
    ) -> Result<f32, String> {
        if !self.include_embeddings || !self.include_head {
            return Err(
                "Full-token step requires both embeddings and LM head on this stage".into(),
            );
        }
        let total_tokens = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| "Full-token batch overflow".to_string())?;
        if batch_size == 0
            || batch_size > self.max_batch_size
            || seq_len == 0
            || seq_len > self.config.max_seq_len
            || tokens.len() != total_tokens
            || masked_targets.len() != total_tokens
            || tokens
                .iter()
                .any(|&t| (t as usize) >= self.config.vocab_size)
        {
            return Err("Invalid full-token batch".into());
        }
        validate_masked_targets(masked_targets, self.config.vocab_size)?;

        #[cfg(any(has_native_metal, has_native_cuda))]
        {
            let mut loss = 0.0f32;
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "Native stage mutex poisoned".to_string())?;
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                ffi::zigma_native_stage_forward_backward_full_tokens(
                    guard.handle.0.as_ptr(),
                    tokens.as_ptr(),
                    masked_targets.as_ptr(),
                    batch_size as u32,
                    seq_len as u32,
                    prefix_len as u32,
                    vlm_grid.unwrap_or(0) as u32,
                    u8::from(compute_param_grads),
                    &mut loss,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(extract_err(
                    &err_buf,
                    "Native full-token forward/backward failed",
                ));
            }
            if compute_param_grads {
                guard.has_pending_grads = true;
            }
            Ok(loss)
        }
        #[cfg(not(any(has_native_metal, has_native_cuda)))]
        {
            let _ = (prefix_len, vlm_grid, compute_param_grads);
            Err("Native GPU backend not compiled".into())
        }
    }

    pub fn evaluate_stage1_boundary(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.evaluate_stage1_boundary_batched(tokens, 1, tokens.len())
    }

    pub fn evaluate_stage1_boundary_batched(
        &self,
        tokens: &[u32],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<Vec<f32>, String> {
        if !self.include_embeddings {
            return Err("Stage does not own token_embeddings".into());
        }
        let total_tokens = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| "Eval token batch overflow".to_string())?;
        if batch_size == 0
            || batch_size > self.max_batch_size
            || seq_len == 0
            || seq_len > self.config.max_seq_len
            || tokens.len() != total_tokens
            || tokens
                .iter()
                .any(|&t| (t as usize) >= self.config.vocab_size)
        {
            return Err("Invalid evaluation token batch".into());
        }
        let out_len = total_tokens
            .checked_mul(self.config.d_model)
            .ok_or_else(|| "Boundary size overflow".to_string())?;

        #[cfg(any(has_native_metal, has_native_cuda))]
        {
            let mut out_boundary = vec![0.0f32; out_len];
            let guard = self
                .state
                .lock()
                .map_err(|_| "Native stage mutex poisoned".to_string())?;
            if guard.slot_in_use.first().copied().unwrap_or(false) {
                return Err(
                    "Cannot evaluate Stage-1 boundary while native pipeline slot 0 is in use"
                        .to_string(),
                );
            }
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                ffi::zigma_native_stage_eval_stage1_tokens(
                    guard.handle.0.as_ptr(),
                    tokens.as_ptr(),
                    batch_size as u32,
                    seq_len as u32,
                    out_boundary.as_mut_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(extract_err(&err_buf, "Native Stage-1 evaluation failed"));
            }
            Ok(out_boundary)
        }
        #[cfg(not(any(has_native_metal, has_native_cuda)))]
        {
            let _ = out_len;
            Err("Native GPU backend not compiled".into())
        }
    }

    pub fn evaluate_stage_loss_masked_prefix_vlm(
        &self,
        activations: &[f32],
        masked_targets: &[i64],
        seq_len: usize,
        prefix_len: usize,
        vlm_grid: Option<usize>,
    ) -> Result<f32, String> {
        self.evaluate_stage_loss_masked_prefix_vlm_batched(
            activations,
            masked_targets,
            1,
            seq_len,
            prefix_len,
            vlm_grid,
        )
    }

    pub fn evaluate_stage_loss_masked_prefix_vlm_batched(
        &self,
        activations: &[f32],
        masked_targets: &[i64],
        batch_size: usize,
        seq_len: usize,
        prefix_len: usize,
        vlm_grid: Option<usize>,
    ) -> Result<f32, String> {
        if !self.include_head {
            return Err("Stage does not own final_norm / lm_head".into());
        }
        let total_tokens = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| "Eval batch overflow".to_string())?;
        let expected_len = total_tokens
            .checked_mul(self.config.d_model)
            .ok_or_else(|| "Eval activation size overflow".to_string())?;
        if batch_size == 0
            || batch_size > self.max_batch_size
            || seq_len == 0
            || seq_len > self.config.max_seq_len
            || activations.len() != expected_len
            || masked_targets.len() != total_tokens
        {
            return Err("Invalid evaluation batch".into());
        }
        validate_masked_targets(masked_targets, self.config.vocab_size)?;

        #[cfg(any(has_native_metal, has_native_cuda))]
        {
            let mut loss = 0.0f32;
            let guard = self
                .state
                .lock()
                .map_err(|_| "Native stage mutex poisoned".to_string())?;
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                ffi::zigma_native_stage_eval_stage2_loss(
                    guard.handle.0.as_ptr(),
                    activations.as_ptr(),
                    masked_targets.as_ptr(),
                    batch_size as u32,
                    seq_len as u32,
                    prefix_len as u32,
                    vlm_grid.unwrap_or(0) as u32,
                    &mut loss,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(extract_err(&err_buf, "Native Stage-2 evaluation failed"));
            }
            Ok(loss)
        }
        #[cfg(not(any(has_native_metal, has_native_cuda)))]
        {
            let _ = (prefix_len, vlm_grid);
            Err("Native GPU backend not compiled".into())
        }
    }

    pub fn average_pending_gradients(&mut self, divisor: f32) -> Result<(), String> {
        if !divisor.is_finite() || divisor <= 0.0 {
            return Err("Invalid gradient averaging divisor".into());
        }
        if (divisor - 1.0).abs() <= f32::EPSILON {
            return Ok(());
        }
        #[cfg(any(has_native_metal, has_native_cuda))]
        {
            let guard = self
                .state
                .lock()
                .map_err(|_| "Native stage mutex poisoned".to_string())?;
            if !guard.has_pending_grads {
                return Ok(());
            }
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                ffi::zigma_native_stage_average_gradients(
                    guard.handle.0.as_ptr(),
                    divisor,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(extract_err(&err_buf, "Native gradient averaging failed"));
            }
            Ok(())
        }
        #[cfg(not(any(has_native_metal, has_native_cuda)))]
        {
            Err("Native GPU backend not compiled".into())
        }
    }

    pub fn pending_grad_norm_sq_checked(&self) -> Result<(bool, f64), String> {
        #[cfg(any(has_native_metal, has_native_cuda))]
        {
            let guard = self
                .state
                .lock()
                .map_err(|_| "Native stage mutex poisoned".to_string())?;
            if !guard.has_pending_grads {
                return Ok((false, f64::NAN));
            }
            let mut is_finite = 0u8;
            let mut norm_sq = f64::NAN;
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                ffi::zigma_native_stage_grad_norm_sq_checked(
                    guard.handle.0.as_ptr(),
                    &mut is_finite,
                    &mut norm_sq,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(extract_err(&err_buf, "Native grad norm check failed"));
            }
            if is_finite != 0 && norm_sq.is_finite() {
                Ok((true, norm_sq))
            } else {
                Ok((false, f64::NAN))
            }
        }
        #[cfg(not(any(has_native_metal, has_native_cuda)))]
        {
            Err("Native GPU backend not compiled".into())
        }
    }

    pub fn clear_pending_gradients(&mut self) {
        #[cfg(any(has_native_metal, has_native_cuda))]
        if let Ok(mut guard) = self.state.lock() {
            let mut err_buf = [0 as std::ffi::c_char; 256];
            let _ = unsafe {
                ffi::zigma_native_stage_clear_gradients(
                    guard.handle.0.as_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            guard.has_pending_grads = false;
            guard.slot_in_use.fill(false);
        }
    }

    pub fn adamw_step(
        &mut self,
        config: &TrainerConfig,
        step: usize,
        clip_scale: f32,
    ) -> Result<(), String> {
        if !clip_scale.is_finite()
            || clip_scale <= 0.0
            || !config.learning_rate.is_finite()
            || config.learning_rate <= 0.0
            || !(0.0..1.0).contains(&config.beta1)
            || !(0.0..1.0).contains(&config.beta2)
            || !config.eps.is_finite()
            || config.eps <= 0.0
            || !config.weight_decay.is_finite()
            || config.weight_decay < 0.0
        {
            return Err("Invalid optimizer configuration".into());
        }

        #[cfg(any(has_native_metal, has_native_cuda))]
        {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "Native stage mutex poisoned".to_string())?;
            if !guard.has_pending_grads {
                return Err("Empty gradients for native AdamW step".into());
            }
            let adam_cfg = ffi::ZigmaNativeAdamWConfig {
                learning_rate: config.learning_rate as f32,
                beta1: config.beta1 as f32,
                beta2: config.beta2 as f32,
                eps: config.eps as f32,
                weight_decay: config.weight_decay as f32,
                clip_scale,
                step: step as u64,
            };
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                ffi::zigma_native_stage_adamw_step(
                    guard.handle.0.as_ptr(),
                    &adam_cfg,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(extract_err(&err_buf, "Native AdamW step failed"));
            }
            guard.has_pending_grads = false;
            self.host_synced = false;
            Ok(())
        }
        #[cfg(not(any(has_native_metal, has_native_cuda)))]
        {
            let _ = (step, clip_scale);
            Err("Native GPU backend not compiled".into())
        }
    }

    fn export_slot(&self, slot: ParamSlot) -> Result<Weights, String> {
        #[cfg(any(has_native_metal, has_native_cuda))]
        {
            let guard = self
                .state
                .lock()
                .map_err(|_| "Native stage mutex poisoned".to_string())?;
            let mut out = HashMap::with_capacity(self.params.len());
            let mut err_buf = [0 as std::ffi::c_char; 512];
            for desc in &self.params {
                let mut buf = vec![0.0f32; desc.len];
                err_buf.fill(0);
                let rc = unsafe {
                    ffi::zigma_native_stage_download_param(
                        guard.handle.0.as_ptr(),
                        desc.kind as u32,
                        desc.local_layer,
                        slot as u32,
                        buf.as_mut_ptr(),
                        buf.len(),
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                };
                if rc != 0 {
                    return Err(extract_err(
                        &err_buf,
                        &format!("Failed downloading {} ({slot:?})", desc.name),
                    ));
                }
                out.insert(desc.name.clone(), buf);
            }
            Ok(out)
        }
        #[cfg(not(any(has_native_metal, has_native_cuda)))]
        {
            let _ = slot;
            Err("Native GPU backend not compiled".into())
        }
    }

    pub fn export_weights(&self) -> Result<Weights, String> {
        self.export_slot(ParamSlot::Weight)
    }

    pub fn export_optimizer_state(&self) -> Result<(Weights, Weights), String> {
        let m = self.export_slot(ParamSlot::OptM)?;
        let v = self.export_slot(ParamSlot::OptV)?;
        Ok((m, v))
    }

    pub fn export_gradients(&self) -> Result<Weights, String> {
        self.export_slot(ParamSlot::Grad)
    }
}

fn validate_masked_targets(masked_targets: &[i64], vocab_size: usize) -> Result<usize, String> {
    let mut valid = 0usize;
    for &t in masked_targets {
        if t == IGNORE_INDEX {
            continue;
        }
        if t < 0 || (t as usize) >= vocab_size {
            return Err(format!(
                "Target token {t} out of vocabulary [0, {vocab_size})"
            ));
        }
        valid += 1;
    }
    if valid == 0 {
        return Err(
            "All target tokens are masked (-100); cannot compute cross-entropy loss".into(),
        );
    }
    Ok(valid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::autodiff::{
        clip_grad_norm, compute_grad_clip_scale, values, DeviceResidentStage, DifferentiableModel,
    };
    use crate::training::model::TransformerLm;
    use burn::tensor::Device;

    fn assert_close_slice(label: &str, expected: &[f32], actual: &[f32], tol: f32) {
        assert_eq!(
            expected.len(),
            actual.len(),
            "{label}: length mismatch {} vs {}",
            expected.len(),
            actual.len()
        );
        let mut max_diff = 0.0f32;
        let mut max_idx = 0usize;
        for (i, (&e, &a)) in expected.iter().zip(actual.iter()).enumerate() {
            assert!(a.is_finite(), "{label}[{i}] is non-finite: {a}");
            let diff = (e - a).abs();
            if diff > max_diff {
                max_diff = diff;
                max_idx = i;
            }
        }
        assert!(
            max_diff <= tol,
            "{label}: max abs diff {max_diff} > {tol} at idx {max_idx} (expected={}, actual={})",
            expected[max_idx],
            actual[max_idx]
        );
    }

    #[test]
    fn native_gpu_full_model_matches_burn_autodiff_fp32_and_amp() {
        if !is_native_gpu_compiled() {
            return;
        }
        let cfg = TransformerConfig {
            vocab_size: 48,
            d_model: 128,
            num_layers: 2,
            num_heads: 2, // head_dim = 64 -> exercises production fa2_fwd_64 / bwd_64 path
            num_kv_heads: 2,
            d_ff: 256,
            max_seq_len: 80,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        };
        let lm = TransformerLm::new_seeded(cfg.clone(), 42);
        let weights = lm.export_weights();
        let empty = Weights::new();

        // Non-tile-aligned seq_len = 67 (> 2*32) with masked (-100) and duplicate tokens
        let seq_len = 67usize;
        let tokens: Vec<u32> = (0..seq_len)
            .map(|i| ((i * 7 + 3) % cfg.vocab_size) as u32)
            .collect();
        let mut targets: Vec<i64> = (0..seq_len)
            .map(|i| ((i * 11 + 5) % cfg.vocab_size) as i64)
            .collect();
        targets[0] = IGNORE_INDEX;
        targets[17] = IGNORE_INDEX;
        targets[66] = IGNORE_INDEX;

        // Reference Burn Flex CPU autodiff
        let burn_model = DifferentiableModel::new_for_stage_with_checkpointing(
            &cfg,
            &weights,
            Device::flex(),
            0..2,
            true,
            true,
            false,
        )
        .expect("burn init");
        let h_ref = burn_model.layers(burn_model.embeddings(&tokens), 0, 2);
        let logits_ref = burn_model.head(h_ref);
        let loss_t = burn_model
            .loss_masked(logits_ref, &targets)
            .expect("burn loss");
        let loss_ref = values(loss_t.clone()).expect("loss val")[0];
        let grads_ref = burn_model.gradients(loss_t).expect("burn grads");

        // Native GPU FP32 exact parity check
        let mut native = NativeResidentStage::new_for_stage(
            &cfg,
            &weights,
            &empty,
            &empty,
            0..2,
            true,
            true,
            false,
            1,
        )
        .expect("native init");
        let loss_nat = native
            .forward_backward_full_tokens(&tokens, &targets, 0, None, true)
            .expect("native full step");
        assert!(
            (loss_ref - loss_nat).abs() < 1e-4,
            "loss mismatch: ref={loss_ref} native={loss_nat}"
        );
        let grads_nat = native.export_gradients().expect("export native grads");
        assert_eq!(grads_ref.len(), grads_nat.len());
        for (name, ref_g) in &grads_ref {
            let nat_g = grads_nat.get(name).expect("missing native grad");
            assert_close_slice(&format!("grad({name})"), ref_g, nat_g, 2e-4);
        }

        // Native GPU AMP FP16 parity check
        let mut native_amp = NativeResidentStage::new_for_stage(
            &cfg,
            &weights,
            &empty,
            &empty,
            0..2,
            true,
            true,
            true,
            1,
        )
        .expect("native amp init");
        let loss_amp = native_amp
            .forward_backward_full_tokens(&tokens, &targets, 0, None, true)
            .expect("native amp full step");
        assert!(
            (loss_ref - loss_amp).abs() < 5e-2,
            "AMP loss diverged: ref={loss_ref} amp={loss_amp}"
        );
        let (finite, norm_sq) = native_amp
            .pending_grad_norm_sq_checked()
            .expect("amp norm check");
        assert!(finite && norm_sq.is_finite() && norm_sq > 0.0);
    }

    #[test]
    fn native_gpu_split_stage_pipelined_multistep_matches_burn() {
        if !is_native_gpu_compiled() {
            return;
        }
        let cfg = TransformerConfig {
            vocab_size: 32,
            d_model: 32,
            num_layers: 4,
            num_heads: 4, // head_dim = 8
            num_kv_heads: 4,
            d_ff: 64,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        };
        let lm = TransformerLm::new_seeded(cfg.clone(), 99);
        let weights = lm.export_weights();
        let empty = Weights::new();
        let trainer_cfg = TrainerConfig {
            learning_rate: 1e-3,
            weight_decay: 0.01,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            grad_clip_norm: 1.0,
            ..Default::default()
        };

        let mut burn_full = DeviceResidentStage::new_for_stage_with_checkpointing(
            &cfg,
            &weights,
            &empty,
            &empty,
            Device::flex(),
            0..4,
            true,
            true,
            false,
        )
        .expect("burn stage");

        let mut s1 = NativeResidentStage::new_for_stage(
            &cfg,
            &weights,
            &empty,
            &empty,
            0..2,
            true,
            false,
            false,
            2,
        )
        .expect("native s1");
        let mut s2 = NativeResidentStage::new_for_stage(
            &cfg,
            &weights,
            &empty,
            &empty,
            2..4,
            false,
            true,
            false,
            1,
        )
        .expect("native s2");

        for step in 0..3usize {
            let batches: [(Vec<u32>, Vec<i64>); 2] = [
                (
                    (0..19)
                        .map(|i| ((i + step * 5) % cfg.vocab_size) as u32)
                        .collect(),
                    (0..19)
                        .map(|i| ((i * 3 + step + 1) % cfg.vocab_size) as i64)
                        .collect(),
                ),
                (
                    (0..19)
                        .map(|i| ((i * 2 + step * 7 + 1) % cfg.vocab_size) as u32)
                        .collect(),
                    (0..19)
                        .map(|i| ((i * 5 + step + 2) % cfg.vocab_size) as i64)
                        .collect(),
                ),
            ];

            // Burn reference: 2 accumulated micro-batches + clip + AdamW
            let mut ref_loss = 0.0f32;
            for (toks, tgts) in &batches {
                let h = burn_full
                    .model
                    .layers(burn_full.model.embeddings(toks), 0, 4);
                let logits = burn_full.model.head(h);
                let l = burn_full.model.loss_masked(logits, tgts).expect("loss");
                ref_loss += values(l.clone()).expect("l")[0];
                let mut g = l.backward();
                let mut sg = HashMap::new();
                for (k, p) in &burn_full.model.params {
                    if let Some(gr) = p.grad_remove(&mut g) {
                        sg.insert(k.clone(), gr);
                    }
                }
                burn_full.accumulate_gradients(sg);
            }
            burn_full.average_pending_gradients(2.0);
            let (ref_fin, ref_nsq) = burn_full.pending_grad_norm_sq_checked().expect("ref norm");
            assert!(ref_fin);
            let ref_scale = compute_grad_clip_scale(ref_nsq.sqrt(), trainer_cfg.grad_clip_norm);
            burn_full
                .adamw_step(&trainer_cfg, step, ref_scale)
                .expect("burn adamw");
            burn_full.clear_pending_gradients();

            // Native pipelined split: enqueue BOTH Stage-1 forwards before running backwards!
            let (b0, t0) = s1
                .forward_stage1_tokens(&batches[0].0, 0, None)
                .expect("s1 fwd 0");
            let (b1, t1) = s1
                .forward_stage1_tokens(&batches[1].0, 0, None)
                .expect("s1 fwd 1");

            let (l0, db0) = s2
                .forward_backward_stage2(&b0, &batches[0].1, batches[0].0.len(), 0, None, true)
                .expect("s2 0");
            s1.backward_stage1_from_boundary(t0, &db0, true, false)
                .expect("s1 bwd 0");

            let (l1, db1) = s2
                .forward_backward_stage2(&b1, &batches[1].1, batches[1].0.len(), 0, None, true)
                .expect("s2 1");
            s1.backward_stage1_from_boundary(t1, &db1, true, false)
                .expect("s1 bwd 1");

            let nat_loss = l0 + l1;
            assert!(
                (ref_loss - nat_loss).abs() < 2e-4,
                "step {step} loss mismatch: ref={ref_loss} nat={nat_loss}"
            );

            s1.average_pending_gradients(2.0).expect("avg s1");
            s2.average_pending_gradients(2.0).expect("avg s2");
            let (f1, n1) = s1.pending_grad_norm_sq_checked().expect("norm s1");
            let (f2, n2) = s2.pending_grad_norm_sq_checked().expect("norm s2");
            assert!(f1 && f2);
            let nat_nsq = n1 + n2;
            assert!(
                ((ref_nsq.sqrt() - nat_nsq.sqrt()).abs() / ref_nsq.sqrt().max(1.0)) < 1e-4,
                "step {step} grad norm mismatch: ref={} nat={}",
                ref_nsq.sqrt(),
                nat_nsq.sqrt()
            );
            let nat_scale = compute_grad_clip_scale(nat_nsq.sqrt(), trainer_cfg.grad_clip_norm);
            s1.adamw_step(&trainer_cfg, step, nat_scale)
                .expect("s1 adamw");
            s2.adamw_step(&trainer_cfg, step, nat_scale)
                .expect("s2 adamw");
        }

        // Compare all weights after 3 AdamW steps!
        let ref_w = burn_full.export_weights().expect("ref weights");
        let w1 = s1.export_weights().expect("s1 weights");
        let w2 = s2.export_weights().expect("s2 weights");
        for (k, v) in &w1 {
            assert_close_slice(&format!("w_s1({k})"), &ref_w[k], v, 2e-4);
        }
        for (k, v) in &w2 {
            assert_close_slice(&format!("w_s2({k})"), &ref_w[k], v, 2e-4);
        }

        // Verify no-grad eval path parity
        let eval_toks: Vec<u32> = (0..19)
            .map(|i| ((i * 3 + 2) % cfg.vocab_size) as u32)
            .collect();
        let eval_tgts: Vec<i64> = (0..19)
            .map(|i| ((i * 7 + 1) % cfg.vocab_size) as i64)
            .collect();
        let b_eval = s1.evaluate_stage1_boundary(&eval_toks).expect("eval s1");
        let nat_eval_loss = s2
            .evaluate_stage_loss_masked_prefix_vlm(&b_eval, &eval_tgts, eval_toks.len(), 0, None)
            .expect("eval s2");
        let ref_b_eval = burn_full
            .evaluate_stage1_boundary(&eval_toks, 2)
            .expect("ref eval s1");
        let ref_eval_loss = burn_full
            .evaluate_stage_loss_masked(&ref_b_eval, &eval_tgts, eval_toks.len(), 2, 4)
            .expect("ref eval s2");
        assert!(
            (ref_eval_loss - nat_eval_loss).abs() < 1e-4,
            "eval loss mismatch: ref={ref_eval_loss} nat={nat_eval_loss}"
        );
    }

    #[test]
    fn native_gpu_vlm_2d_rope_prefix_lm_matches_burn() {
        if !is_native_gpu_compiled() {
            return;
        }
        let cfg = TransformerConfig {
            vocab_size: 32,
            d_model: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 4,
            d_ff: 64,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        };
        let lm = TransformerLm::new_seeded(cfg.clone(), 7);
        let weights = lm.export_weights();
        let empty = Weights::new();
        let grid = 3usize; // 9 visual prefix patches
        let prefix_len = grid * grid;
        let seq_len = prefix_len + 8; // 17 total tokens
        let embeddings: Vec<f32> = (0..seq_len * cfg.d_model)
            .map(|i| ((i as f32) * 0.13).sin() * 0.3)
            .collect();
        let mut targets: Vec<i64> = vec![IGNORE_INDEX; prefix_len];
        for i in 0..(seq_len - prefix_len) {
            targets.push(((i * 5 + 3) % cfg.vocab_size) as i64);
        }

        // Reference Burn Flex CPU
        let burn_m = DifferentiableModel::new_for_stage_with_checkpointing(
            &cfg,
            &weights,
            Device::flex(),
            0..2,
            false,
            true,
            false,
        )
        .expect("burn vlm");
        let inp = burn_m
            .tensor(&embeddings, seq_len, cfg.d_model)
            .require_grad();
        let h = burn_m.layers_prefix_vlm(inp.clone(), 0, 2, prefix_len, Some(grid));
        let (l_t, gin_t, g_map) = burn_m
            .head_loss_masked_backward_chunked(h, &inp, &targets, true, None)
            .expect("burn vlm bwd");
        let loss_ref = values(l_t).expect("loss")[0];
        let gin_ref = values(gin_t.expect("gin")).expect("gin vals");
        let mut g_ref = Weights::new();
        for (k, v) in g_map {
            g_ref.insert(k, values(v).expect("g val"));
        }
        let _ = clip_grad_norm(&mut g_ref.clone(), 10.0);

        // Native GPU Stage-2 with prefix_len + 2D RoPE
        let mut nat = NativeResidentStage::new_for_stage(
            &cfg,
            &weights,
            &empty,
            &empty,
            0..2,
            false,
            true,
            false,
            1,
        )
        .expect("native vlm");
        let (loss_nat, gin_nat) = nat
            .forward_backward_stage2(&embeddings, &targets, seq_len, prefix_len, Some(grid), true)
            .expect("native vlm bwd");
        assert!(
            (loss_ref - loss_nat).abs() < 1e-4,
            "VLM loss mismatch: ref={loss_ref} nat={loss_nat}"
        );
        assert_close_slice("vlm_grad_input", &gin_ref, &gin_nat, 2e-4);
        let g_nat = nat.export_gradients().expect("vlm grads");
        for (k, v_ref) in &g_ref {
            assert_close_slice(&format!("vlm_grad({k})"), v_ref, &g_nat[k], 2e-4);
        }
    }

    #[test]
    fn native_gpu_distributed_stage_worker_matches_burn() {
        if !is_native_gpu_compiled() {
            return;
        }
        let cfg = TransformerConfig {
            vocab_size: 32,
            d_model: 32,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 4,
            d_ff: 64,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        };
        let lm = TransformerLm::new_seeded(cfg.clone(), 55);
        let weights = lm.export_weights();

        let mut burn_worker =
            crate::training::DistributedStageWorker::new("s-burn", cfg.clone(), 2, 4, 1e-3, 0.01)
                .with_device_resident(true);
        burn_worker.training_backend = "cpu".into();
        burn_worker.load_weights(&weights);

        let mut nat_worker =
            crate::training::DistributedStageWorker::new("s-nat", cfg.clone(), 2, 4, 1e-3, 0.01);
        nat_worker.training_backend = compiled_native_backend_name().into();
        nat_worker.load_weights(&weights);
        assert!(nat_worker.use_native_backend());

        let seq_len = 17usize;
        let act: Vec<f32> = (0..seq_len * cfg.d_model)
            .map(|i| ((i as f32) * 0.07).cos() * 0.25)
            .collect();
        let targets: Vec<u32> = (0..seq_len)
            .map(|i| ((i * 5 + 1) % cfg.vocab_size) as u32)
            .collect();

        let (l_ref, g_ref) = futures::executor::block_on(
            burn_worker.step_async_with_commit(&act, &targets, seq_len, false),
        )
        .expect("burn worker step");
        let (l_nat, g_nat) = futures::executor::block_on(
            nat_worker.step_async_with_commit(&act, &targets, seq_len, false),
        )
        .expect("native worker step");
        assert!(
            (l_ref - l_nat).abs() < 1e-4,
            "worker loss mismatch: ref={l_ref} nat={l_nat}"
        );
        assert_close_slice("worker_grad_act", &g_ref, &g_nat, 2e-4);

        let p_ref = burn_worker.prepare_pending_gradients().expect("burn prep");
        let p_nat = nat_worker.prepare_pending_gradients().expect("nat prep");
        assert!(p_ref.gradients_finite && p_nat.gradients_finite);
        assert!(
            ((p_ref.grad_norm_sq.sqrt() - p_nat.grad_norm_sq.sqrt()).abs()
                / p_ref.grad_norm_sq.sqrt().max(1.0))
                < 1e-4
        );

        burn_worker
            .commit_pending_gradients_with_scale(Some(0.5))
            .expect("burn commit");
        nat_worker
            .commit_pending_gradients_with_scale(Some(0.5))
            .expect("nat commit");

        let snap_ref = burn_worker.try_snapshot().expect("burn snap");
        let snap_nat = nat_worker.try_snapshot().expect("nat snap");
        assert_eq!(snap_ref.step, snap_nat.step);
        for (k, v_ref) in &snap_ref.weights {
            assert_close_slice(&format!("worker_w({k})"), v_ref, &snap_nat.weights[k], 2e-4);
        }
        let eval_ref = burn_worker
            .evaluate_batch(&act, &targets, seq_len)
            .expect("burn eval");
        let eval_nat = nat_worker
            .evaluate_batch(&act, &targets, seq_len)
            .expect("nat eval");
        assert!((eval_ref - eval_nat).abs() < 1e-4);
    }

    #[test]
    fn native_gpu_batched_b2_matches_burn_autodiff() {
        if !is_native_gpu_compiled() {
            return;
        }
        let cfg = TransformerConfig {
            vocab_size: 48,
            d_model: 128,
            num_layers: 4,
            num_heads: 2, // head_dim = 64 -> exercises simdgroup/CUDA FA2 with batchIdx.z
            num_kv_heads: 2,
            d_ff: 256,
            max_seq_len: 48,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        };
        let lm = TransformerLm::new_seeded(cfg.clone(), 77);
        let weights = lm.export_weights();
        let empty = Weights::new();
        let batch_size = 2usize;
        let seq_len = 37usize;
        let total = batch_size * seq_len;

        let tokens: Vec<u32> = (0..total)
            .map(|i| ((i * 11 + 5) % cfg.vocab_size) as u32)
            .collect();
        let mut targets: Vec<i64> = (0..total)
            .map(|i| ((i * 7 + 3) % cfg.vocab_size) as i64)
            .collect();
        targets[0] = IGNORE_INDEX;
        targets[seq_len] = IGNORE_INDEX;
        targets[total - 1] = IGNORE_INDEX;

        // Burn Flex CPU batched reference
        let burn_model = DifferentiableModel::new_for_stage_with_checkpointing(
            &cfg,
            &weights,
            Device::flex(),
            0..4,
            true,
            true,
            false,
        )
        .expect("burn init");
        let h_ref =
            burn_model.layers_batched(burn_model.embeddings(&tokens), batch_size, seq_len, 0, 4);
        let logits_ref = burn_model.head(h_ref);
        let loss_t = burn_model
            .loss_masked(logits_ref, &targets)
            .expect("burn loss");
        let loss_ref = values(loss_t.clone()).expect("loss val")[0];
        let grads_ref = burn_model.gradients(loss_t).expect("burn grads");

        // 1. Native full-model batched B=2
        let mut native = NativeResidentStage::new_for_stage_with_batch(
            &cfg,
            &weights,
            &empty,
            &empty,
            0..4,
            true,
            true,
            false,
            1,
            batch_size,
        )
        .expect("native init");
        let loss_nat = native
            .forward_backward_full_tokens_batched(
                &tokens, &targets, batch_size, seq_len, 0, None, true,
            )
            .expect("native batched full step");
        assert!(
            (loss_ref - loss_nat).abs() < 1e-4,
            "batched full loss mismatch: ref={loss_ref} nat={loss_nat}"
        );
        let grads_nat = native.export_gradients().expect("export native grads");
        assert_eq!(grads_ref.len(), grads_nat.len());
        for (name, ref_g) in &grads_ref {
            assert_close_slice(
                &format!("batched_grad({name})"),
                ref_g,
                &grads_nat[name],
                2e-4,
            );
        }

        // 2. Native split Stage 1 (0..2) <-> Stage 2 (2..4) batched B=2 + eval parity
        let mut s1 = NativeResidentStage::new_for_stage_with_batch(
            &cfg,
            &weights,
            &empty,
            &empty,
            0..2,
            true,
            false,
            false,
            2,
            batch_size,
        )
        .expect("s1 init");
        let mut s2 = NativeResidentStage::new_for_stage_with_batch(
            &cfg,
            &weights,
            &empty,
            &empty,
            2..4,
            false,
            true,
            false,
            1,
            batch_size,
        )
        .expect("s2 init");
        let (boundary, ticket) = s1
            .forward_stage1_tokens_batched(&tokens, batch_size, seq_len, 0, None)
            .expect("s1 batched fwd");
        let (loss_split, grad_boundary) = s2
            .forward_backward_stage2_batched(
                &boundary, &targets, batch_size, seq_len, 0, None, true,
            )
            .expect("s2 batched step");
        assert!(
            (loss_ref - loss_split).abs() < 1e-4,
            "batched split loss mismatch: ref={loss_ref} split={loss_split}"
        );
        s1.backward_stage1_from_boundary(ticket, &grad_boundary, true, false)
            .expect("s1 batched bwd");
        let g1 = s1.export_gradients().expect("s1 grads");
        let g2 = s2.export_gradients().expect("s2 grads");
        for (name, v) in g1.iter().chain(g2.iter()) {
            assert_close_slice(
                &format!("split_batched_grad({name})"),
                &grads_ref[name],
                v,
                2e-4,
            );
        }
        let b_eval = s1
            .evaluate_stage1_boundary_batched(&tokens, batch_size, seq_len)
            .expect("eval s1 batched");
        let eval_loss = s2
            .evaluate_stage_loss_masked_prefix_vlm_batched(
                &b_eval, &targets, batch_size, seq_len, 0, None,
            )
            .expect("eval s2 batched");
        assert!(
            (loss_ref - eval_loss).abs() < 1e-4,
            "batched eval loss mismatch: ref={loss_ref} eval={eval_loss}"
        );
    }

    #[test]
    #[ignore = "Manual GPU speed benchmark for 49.3M Llama at seq_len=1024"]
    fn bench_native_gpu_50m_llama_seq1024() {
        if !is_native_gpu_compiled() {
            return;
        }
        let cfg = TransformerConfig {
            vocab_size: 8192,
            d_model: 512,
            num_layers: 12,
            num_heads: 8,
            num_kv_heads: 8,
            d_ff: 1536,
            max_seq_len: 1024,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
        };
        let lm = TransformerLm::new_seeded(cfg.clone(), 42);
        let weights = lm.export_weights();
        let empty = Weights::new();
        let trainer_cfg = TrainerConfig {
            learning_rate: 4e-4,
            weight_decay: 0.01,
            grad_clip_norm: 1.0,
            ..Default::default()
        };
        let seq_len = 1024usize;
        let tokens_b1: Vec<u32> = (0..seq_len)
            .map(|i| ((i * 13 + 7) % cfg.vocab_size) as u32)
            .collect();
        let targets_b1: Vec<i64> = (0..seq_len)
            .map(|i| ((i * 17 + 11) % cfg.vocab_size) as i64)
            .collect();
        let fake_grad_b1 = vec![0.001f32; seq_len * cfg.d_model];

        let tokens_b2: Vec<u32> = (0..(2 * seq_len))
            .map(|i| ((i * 13 + 7) % cfg.vocab_size) as u32)
            .collect();
        let targets_b2: Vec<i64> = (0..(2 * seq_len))
            .map(|i| ((i * 17 + 11) % cfg.vocab_size) as i64)
            .collect();
        let fake_grad_b2 = vec![0.001f32; 2 * seq_len * cfg.d_model];

        for &(batch_size, micro_batches) in &[(1usize, 4usize), (2usize, 2usize)] {
            let tokens = if batch_size == 1 {
                &tokens_b1
            } else {
                &tokens_b2
            };
            let targets = if batch_size == 1 {
                &targets_b1
            } else {
                &targets_b2
            };
            let fake_grad = if batch_size == 1 {
                &fake_grad_b1
            } else {
                &fake_grad_b2
            };
            let amp = false;

            // 1. 6-layer Stage 1
            let mut s1 = NativeResidentStage::new_for_stage_with_batch(
                &cfg,
                &weights,
                &empty,
                &empty,
                0..6,
                true,
                false,
                amp,
                2,
                batch_size,
            )
            .expect("s1 init");
            for _ in 0..2 {
                let (_, t) = s1
                    .forward_stage1_tokens_batched(tokens, batch_size, seq_len, 0, None)
                    .expect("s1 fwd");
                s1.backward_stage1_from_boundary(t, fake_grad, true, false)
                    .expect("s1 bwd");
                s1.adamw_step(&trainer_cfg, 0, 1.0).expect("s1 opt");
            }
            let iters = 8usize;
            let t0 = std::time::Instant::now();
            for step in 0..iters {
                for _ in 0..micro_batches {
                    let (_, t) = s1
                        .forward_stage1_tokens_batched(tokens, batch_size, seq_len, 0, None)
                        .expect("s1 fwd");
                    s1.backward_stage1_from_boundary(t, fake_grad, true, false)
                        .expect("s1 bwd");
                }
                s1.average_pending_gradients(micro_batches as f32)
                    .expect("avg");
                let _ = s1.pending_grad_norm_sq_checked().expect("norm");
                s1.adamw_step(&trainer_cfg, step + 1, 1.0).expect("opt");
            }
            let s1_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            println!(
                "[BENCH B={batch_size} Stage1 6L | {}] {:.1} MiB | 4096-tok step: {:.1} ms ({:.1} ms / mb) -> {:.1} tok/s",
                s1.device_info(),
                s1.allocated_bytes() as f64 / (1024.0 * 1024.0),
                s1_ms,
                s1_ms / micro_batches as f64,
                4096.0 / (s1_ms / 1000.0)
            );
            drop(s1);

            // 2. Full 12-layer local model
            let mut full = NativeResidentStage::new_for_stage_with_batch(
                &cfg,
                &weights,
                &empty,
                &empty,
                0..12,
                true,
                true,
                amp,
                1,
                batch_size,
            )
            .expect("full init");
            for _ in 0..2 {
                let _ = full
                    .forward_backward_full_tokens_batched(
                        tokens, targets, batch_size, seq_len, 0, None, true,
                    )
                    .expect("full");
                full.adamw_step(&trainer_cfg, 0, 1.0).expect("full opt");
            }
            let t1 = std::time::Instant::now();
            let mut last_loss = 0.0f32;
            for step in 0..iters {
                for _ in 0..micro_batches {
                    last_loss = full
                        .forward_backward_full_tokens_batched(
                            tokens, targets, batch_size, seq_len, 0, None, true,
                        )
                        .expect("full");
                }
                full.average_pending_gradients(micro_batches as f32)
                    .expect("avg");
                let _ = full.pending_grad_norm_sq_checked().expect("norm");
                full.adamw_step(&trainer_cfg, step + 1, 1.0).expect("opt");
            }
            let full_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            println!(
                "[BENCH B={batch_size} Full 12L 49.3M | {}] {:.1} MiB | loss={:.4} | 4096-tok step: {:.1} ms ({:.1} ms / mb) -> {:.1} tok/s",
                full.device_info(),
                full.allocated_bytes() as f64 / (1024.0 * 1024.0),
                last_loss,
                full_ms,
                full_ms / micro_batches as f64,
                4096.0 / (full_ms / 1000.0)
            );
        }
    }
}
