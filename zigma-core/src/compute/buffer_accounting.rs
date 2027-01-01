use crate::compute::split_mode::SplitMode;
use serde::{Deserialize, Serialize};
use std::fmt;
use thiserror::Error;

/// Mandatory runtime safety reserve dedicated to backend scratch allocations and dynamic execution pipelines.
pub const MANDATORY_SAFETY_RESERVE_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB

fn default_activation_dtype_bytes() -> f64 {
    2.0
}

fn default_training_optimizer_bytes_per_param() -> f64 {
    8.0
}

fn default_training_grad_bytes_per_param() -> f64 {
    4.0
}

fn default_pipeline_depth() -> usize {
    1
}

/// Execution workload profile governing KV-cache, optimizer, gradient, and activation accounting.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum WorkloadProfile {
    Inference {
        #[serde(default = "default_activation_dtype_bytes")]
        kv_dtype_bytes: f64,
        #[serde(default)]
        flash_attention: bool,
    },
    Training {
        /// Optimizer state bytes per trainable parameter (e.g., 8.0 for FP32 AdamW m+v, 12.0 with FP32 master weights).
        #[serde(default = "default_training_optimizer_bytes_per_param")]
        optimizer_bytes_per_param: f64,
        /// Gradient tensor bytes per trainable parameter (4.0 FP32, 2.0 FP16/BF16).
        #[serde(default = "default_training_grad_bytes_per_param")]
        grad_bytes_per_param: f64,
        /// Whether activation checkpointing recomputes per-layer activations during backward.
        #[serde(default)]
        grad_checkpointing: bool,
        /// Number of in-flight pipeline micro-batches retaining activations simultaneously.
        #[serde(default = "default_pipeline_depth")]
        pipeline_depth: usize,
        /// When true, only LoRA adapter parameters carry optimizer states & gradients (base weights frozen).
        #[serde(default)]
        lora_only: bool,
    },
}

impl Default for WorkloadProfile {
    fn default() -> Self {
        Self::Inference {
            kv_dtype_bytes: 2.0,
            flash_attention: true,
        }
    }
}

impl WorkloadProfile {
    /// Standard FP32 AdamW training profile (4 B weights + 4 B grads + 8 B AdamW m/v = 16 B/param).
    pub fn training_adamw_fp32(
        grad_checkpointing: bool,
        pipeline_depth: usize,
        lora_only: bool,
    ) -> Self {
        Self::Training {
            optimizer_bytes_per_param: 8.0,
            grad_bytes_per_param: 4.0,
            grad_checkpointing,
            pipeline_depth: pipeline_depth.max(1),
            lora_only,
        }
    }

    /// Mixed-precision AMP training profile (2 B compute weights + 4 B FP32 master + 2 B grads + 8 B AdamW m/v).
    pub fn training_adamw_amp(
        grad_checkpointing: bool,
        pipeline_depth: usize,
        lora_only: bool,
    ) -> Self {
        Self::Training {
            optimizer_bytes_per_param: 12.0,
            grad_bytes_per_param: 2.0,
            grad_checkpointing,
            pipeline_depth: pipeline_depth.max(1),
            lora_only,
        }
    }

    pub fn is_training(&self) -> bool {
        matches!(self, Self::Training { .. })
    }
}

/// GPU device descriptor for VRAM accounting and multi-GPU partitioning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDevice {
    pub device_id: usize,
    pub name: String,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub safety_reserve_bytes: u64,
    /// True when this GPU shares physical memory with host RAM (e.g., Apple Silicon unified memory).
    #[serde(default)]
    pub unified_memory: bool,
}

impl GpuDevice {
    pub fn new(
        device_id: usize,
        name: impl Into<String>,
        total_vram_bytes: u64,
        free_vram_bytes: u64,
    ) -> Self {
        Self {
            device_id,
            name: name.into(),
            total_vram_bytes,
            free_vram_bytes,
            safety_reserve_bytes: MANDATORY_SAFETY_RESERVE_BYTES,
            unified_memory: false,
        }
    }

    /// Marks whether this device shares its physical pool with host RAM (Apple Silicon / APU).
    pub fn with_unified_memory(mut self, unified_memory: bool) -> Self {
        self.unified_memory = unified_memory;
        self
    }

    /// Available memory headroom strictly above the mandatory safety reserve.
    pub fn usable_headroom_bytes(&self) -> u64 {
        self.free_vram_bytes
            .saturating_sub(self.safety_reserve_bytes)
    }
}

/// Architectural parameters of a transformer model used to determine weight sizes and buffer allocations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub model_name: String,
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub bytes_per_param: f64,
    /// Bytes per element for runtime activations, residual streams, and all-reduce buffers (never sub-byte quantized).
    #[serde(default = "default_activation_dtype_bytes")]
    pub activation_bytes_per_elem: f64,
    /// Workload profile (inference vs training) controlling KV cache, optimizer, gradient, and activation budgets.
    #[serde(default)]
    pub workload: WorkloadProfile,
    #[serde(default)]
    pub vocab_size: Option<usize>,
    /// Weights for embeddings, text encoder, VAE, or language model head outside the repeating transformer blocks.
    pub non_layer_weights_bytes: u64,
    /// Optional portion of `non_layer_weights_bytes` belonging to the output LM head (placed on the final pipeline stage).
    #[serde(default)]
    pub lm_head_bytes: u64,
    /// Memory required for one full transformer block's weight tensors.
    pub bytes_per_layer: u64,
    /// Peak scratch / activation buffer required during single-layer computation.
    pub single_layer_scratch_bytes: u64,
}

impl ModelSpec {
    /// Helper to construct a standard model spec (e.g. 7B/13B/70B diffusion or LLM backbone).
    pub fn new_transformer(
        model_name: impl Into<String>,
        num_layers: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
        num_attention_heads: usize,
        num_kv_heads: usize,
        bytes_per_param: f64,
        non_layer_weights_bytes: u64,
    ) -> Self {
        let heads = num_attention_heads.max(1);
        let kv_heads = num_kv_heads.clamp(1, heads);
        let safe_bpp = if bytes_per_param.is_finite() && bytes_per_param > 0.0 {
            bytes_per_param
        } else {
            2.0
        };
        let activation_bytes_per_elem = if safe_bpp > 2.0 { 4.0 } else { 2.0 };
        // Calculation of parameters per layer using widening u128 arithmetic:
        // Self-attention: Q, K, V, O projections
        // MLP/FFN: Gate, Up, Down projections
        // LayerNorms: pre-attention norm, post-attention norm
        let hd = hidden_dim as u128;
        let id = intermediate_dim as u128;
        let kv_dim = (kv_heads as u128 * hd) / (heads as u128);
        let q_params = hd.saturating_mul(hd);
        let k_params = hd.saturating_mul(kv_dim);
        let v_params = hd.saturating_mul(kv_dim);
        let o_params = hd.saturating_mul(hd);
        let mlp_params = 3u128.saturating_mul(hd).saturating_mul(id);
        let norm_params = 2u128.saturating_mul(hd);
        let total_layer_params = q_params
            .saturating_add(k_params)
            .saturating_add(v_params)
            .saturating_add(o_params)
            .saturating_add(mlp_params)
            .saturating_add(norm_params);
        let bytes_per_layer = ((total_layer_params as f64) * safe_bpp)
            .round()
            .clamp(0.0, u64::MAX as f64) as u64;

        // Baseline single layer activation / scratch buffer size for context=2048, batch=1
        let seq_len = 2048u128;
        let batch_size = 1u128;
        let activation_bytes = batch_size
            .saturating_mul(seq_len)
            .saturating_mul(hd)
            .saturating_mul(4);
        let attention_scratch = batch_size
            .saturating_mul(heads as u128)
            .saturating_mul(seq_len)
            .saturating_mul(seq_len / 4)
            .saturating_mul(2);
        let single_layer_scratch_bytes = activation_bytes
            .saturating_add(attention_scratch)
            .min(u64::MAX as u128) as u64;

        Self {
            model_name: model_name.into(),
            num_layers,
            hidden_dim,
            intermediate_dim,
            num_attention_heads: heads,
            num_kv_heads: kv_heads,
            bytes_per_param: safe_bpp,
            activation_bytes_per_elem,
            workload: WorkloadProfile::default(),
            vocab_size: None,
            non_layer_weights_bytes,
            lm_head_bytes: 0,
            bytes_per_layer,
            single_layer_scratch_bytes,
        }
    }

    /// Attaches explicit vocabulary size metadata so LoRA tensor synthesis does not fall back to defaults.
    pub fn with_vocab_size(mut self, vocab_size: usize) -> Self {
        self.vocab_size = Some(vocab_size);
        self
    }

    /// Sets the workload profile (inference vs training with optimizer/gradient/activation budgets).
    pub fn with_workload(mut self, workload: WorkloadProfile) -> Self {
        self.workload = workload;
        self
    }

    /// Marks the portion of `non_layer_weights_bytes` belonging to the output LM head (placed on the final pipeline stage).
    pub fn with_lm_head_bytes(mut self, lm_head_bytes: u64) -> Self {
        self.lm_head_bytes = lm_head_bytes.min(self.non_layer_weights_bytes);
        self
    }

    /// Sets the runtime activation/communication element size (e.g., 2.0 for FP16/BF16, 4.0 for FP32).
    pub fn with_activation_bytes_per_elem(mut self, bytes: f64) -> Self {
        if bytes.is_finite() && bytes >= 1.0 {
            self.activation_bytes_per_elem = bytes;
        }
        self
    }

    /// Validates model geometry and scalar invariants before planning.
    pub fn validate(&self) -> Result<(), MemoryAccountingError> {
        if self.hidden_dim == 0
            || self.intermediate_dim == 0
            || self.num_attention_heads == 0
            || self.num_kv_heads == 0
            || self.num_kv_heads > self.num_attention_heads
            || !self.hidden_dim.is_multiple_of(self.num_attention_heads)
            || !self.bytes_per_param.is_finite()
            || self.bytes_per_param <= 0.0
            || !self.activation_bytes_per_elem.is_finite()
            || self.activation_bytes_per_elem <= 0.0
        {
            return Err(MemoryAccountingError::InvalidModelSpec {
                reason: format!(
                    "model '{}' has invalid dimensions or dtype (hidden={}, intermediate={}, heads={}, kv_heads={}, bpp={}, act_bytes={})",
                    self.model_name,
                    self.hidden_dim,
                    self.intermediate_dim,
                    self.num_attention_heads,
                    self.num_kv_heads,
                    self.bytes_per_param,
                    self.activation_bytes_per_elem
                ),
            });
        }
        Ok(())
    }

    /// Effective activation/communication element size (guards against legacy JSONs lacking the field).
    fn effective_activation_bytes(&self) -> f64 {
        if self.activation_bytes_per_elem.is_finite() && self.activation_bytes_per_elem >= 1.0 {
            self.activation_bytes_per_elem
        } else if self.bytes_per_param.is_finite() && self.bytes_per_param > 2.0 {
            4.0
        } else {
            2.0
        }
    }

    /// Total weight memory across all layers and non-layer weights.
    pub fn total_weights_bytes(&self) -> u64 {
        self.non_layer_weights_bytes
            .saturating_add((self.num_layers as u64).saturating_mul(self.bytes_per_layer))
    }

    /// Residual stream transfer buffer size between layer blocks: `batch_size * seq_len * hidden_dim * activation_bytes`.
    pub fn residual_stream_buffer_bytes(&self, batch_size: usize, seq_len: usize) -> u64 {
        let elements = (batch_size as u128)
            .saturating_mul(seq_len as u128)
            .saturating_mul(self.hidden_dim as u128);
        ((elements as f64) * self.effective_activation_bytes())
            .round()
            .clamp(0.0, u64::MAX as f64) as u64
    }

    /// All-reduce reduction buffer size per matmul barrier in row split mode.
    pub fn reduction_buffer_bytes(&self, batch_size: usize, seq_len: usize) -> u64 {
        self.residual_stream_buffer_bytes(batch_size, seq_len)
    }

    /// Computes dynamic per-device `(optimizer_state_bytes, gradient_bytes, kv_cache_bytes, scratch_bytes)`
    /// for a device holding `weight_bytes_on_device` and `assigned_layers` blocks at `(batch_size, seq_len)`.
    pub fn device_runtime_state_bytes(
        &self,
        assigned_layers: usize,
        batch_size: usize,
        seq_len: usize,
        weight_bytes_on_device: u64,
    ) -> (u64, u64, u64, u64) {
        let batch = batch_size.max(1) as u128;
        let seq = seq_len.max(1) as u128;
        let hd = self.hidden_dim as u128;
        let heads = self.num_attention_heads.max(1) as u128;
        let kv_heads = self.num_kv_heads.clamp(1, self.num_attention_heads.max(1)) as u128;
        let head_dim = (hd / heads).max(1);
        let act_bytes = self.effective_activation_bytes();

        match self.workload {
            WorkloadProfile::Inference {
                kv_dtype_bytes,
                flash_attention,
            } => {
                let kv_b = if kv_dtype_bytes.is_finite() && kv_dtype_bytes > 0.0 {
                    kv_dtype_bytes
                } else {
                    2.0
                };
                // 2 (K + V) * layers * batch * seq * kv_heads * head_dim * kv_dtype_bytes
                let kv_elems = 2u128
                    .saturating_mul(assigned_layers as u128)
                    .saturating_mul(batch)
                    .saturating_mul(seq)
                    .saturating_mul(kv_heads)
                    .saturating_mul(head_dim);
                let kv_cache_bytes = ((kv_elems as f64) * kv_b)
                    .round()
                    .clamp(0.0, u64::MAX as f64) as u64;

                let dynamic_act = batch
                    .saturating_mul(seq)
                    .saturating_mul(hd)
                    .saturating_mul(4);
                let attn_scratch = if flash_attention {
                    // Online tiled FlashAttention: O(batch * heads * seq * tile)
                    batch
                        .saturating_mul(heads)
                        .saturating_mul(seq)
                        .saturating_mul(128)
                        .saturating_mul(act_bytes.round() as u128)
                } else {
                    // Materialized attention scores: batch * heads * seq * seq * act_bytes
                    batch
                        .saturating_mul(heads)
                        .saturating_mul(seq)
                        .saturating_mul(seq)
                        .saturating_mul(act_bytes.round() as u128)
                };
                let dynamic_scratch = dynamic_act
                    .saturating_add(attn_scratch)
                    .min(u64::MAX as u128) as u64;
                let scratch = if assigned_layers > 0 {
                    self.single_layer_scratch_bytes.max(dynamic_scratch)
                } else {
                    0
                };
                (0, 0, kv_cache_bytes, scratch)
            }
            WorkloadProfile::Training {
                optimizer_bytes_per_param,
                grad_bytes_per_param,
                grad_checkpointing,
                pipeline_depth,
                lora_only,
            } => {
                let param_count_on_device = if self.bytes_per_param > 0.0 {
                    weight_bytes_on_device as f64 / self.bytes_per_param
                } else {
                    0.0
                };
                let (opt_bytes, grad_bytes) = if lora_only {
                    // Base model is frozen; LoRA optimizer/grad states are accounted separately in apply_lora_memory.
                    (0u64, 0u64)
                } else {
                    let opt = (param_count_on_device * optimizer_bytes_per_param.max(0.0))
                        .round()
                        .clamp(0.0, u64::MAX as f64) as u64;
                    let grad = (param_count_on_device * grad_bytes_per_param.max(0.0))
                        .round()
                        .clamp(0.0, u64::MAX as f64) as u64;
                    (opt, grad)
                };
                // Per-layer backward saved activations (~4 * batch * seq * hidden_dim * act_bytes + MLP intermediates)
                let per_layer_act_elems = batch
                    .saturating_mul(seq)
                    .saturating_mul(
                        hd.saturating_mul(4)
                            .saturating_add((self.intermediate_dim as u128).saturating_mul(2)),
                    );
                let per_layer_act_bytes = ((per_layer_act_elems as f64) * act_bytes)
                    .round()
                    .clamp(0.0, u64::MAX as f64) as u64;
                let retained_layers = if assigned_layers == 0 {
                    0usize
                } else if grad_checkpointing {
                    // Only boundary residual + 1 recomputed block live at a time
                    1usize
                } else {
                    assigned_layers
                };
                let depth = pipeline_depth.max(1) as u64;
                let activation_bytes = (retained_layers as u64)
                    .saturating_mul(per_layer_act_bytes)
                    .saturating_mul(depth);
                let scratch = if assigned_layers > 0 {
                    self.single_layer_scratch_bytes.max(activation_bytes)
                } else {
                    0
                };
                (opt_bytes, grad_bytes, 0, scratch)
            }
        }
    }
}

/// Detailed memory allocation breakdown for a single GPU device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceMemoryAllocation {
    pub device_id: usize,
    pub device_name: String,
    pub weight_bytes: u64,
    /// Optimizer state bytes (e.g., AdamW first/second moments + optional master weights) for training workloads.
    #[serde(default)]
    pub optimizer_state_bytes: u64,
    /// Gradient buffer bytes for training workloads.
    #[serde(default)]
    pub gradient_bytes: u64,
    /// Inference KV-cache bytes scaled by assigned layers, batch size, and sequence length.
    #[serde(default)]
    pub kv_cache_bytes: u64,
    /// LoRA adapter weights (plus optimizer/gradient states in training mode).
    #[serde(default)]
    pub lora_bytes: u64,
    /// Scratch / activation buffer allocated on this device.
    /// Under GGML row-split conservative accounting, this holds the FULL split buffer size.
    pub scratch_buffer_bytes: u64,
    /// Residual stream communication buffer (layer split) or reduction buffer (row split).
    pub communication_buffer_bytes: u64,
    /// Mandatory 512 MiB runtime safety reserve.
    pub safety_reserve_bytes: u64,
    /// Total accounted bytes across weights, states, KV cache, LoRA, scratch, comm, and safety reserve.
    pub total_accounted_bytes: u64,
    pub available_free_bytes: u64,
    pub remaining_headroom_bytes: i64,
    pub is_oom: bool,
    /// Layer range assigned (for layer split). None for row split.
    pub assigned_layer_range: Option<(usize, usize)>,
    /// Fractional shard ratio (for row split). None for layer split.
    pub row_split_fraction: Option<f64>,
}

/// Comprehensive multi-device memory accounting report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiGpuMemoryPlan {
    #[serde(default)]
    pub split_mode: SplitMode,
    #[serde(default)]
    pub devices: Vec<DeviceMemoryAllocation>,
    #[serde(default)]
    pub total_weights_bytes: u64,
    #[serde(default)]
    pub total_allocated_bytes: u64,
    #[serde(default)]
    pub fits_in_vram: bool,
    #[serde(default)]
    pub conservative_accounting_applied: bool,
}

impl fmt::Display for MultiGpuMemoryPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "=== Multi-GPU Memory Allocation Plan ({}) ===",
            self.split_mode
        )?;
        writeln!(
            f,
            "Conservative GGML row-split buffer accounting: {}",
            if self.conservative_accounting_applied {
                "ACTIVE (100% full split buffer per device)"
            } else {
                "INACTIVE"
            }
        )?;
        writeln!(
            f,
            "Total Model Weights: {:.2} GiB | Total Accounted VRAM: {:.2} GiB | Status: {}",
            self.total_weights_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
            self.total_allocated_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
            if self.fits_in_vram {
                "OK (Fits VRAM)"
            } else {
                "FAILED (VRAM Exceeded)"
            }
        )?;
        writeln!(f, "{:-<90}", "")?;
        writeln!(
            f,
            "{:<8} {:<20} {:<12} {:<12} {:<12} {:<12} {:<10}",
            "GPU ID", "Device Name", "Weights", "Scratch", "Reserve", "Total Req", "Headroom"
        )?;
        writeln!(f, "{:-<90}", "")?;
        for d in &self.devices {
            let status = if d.is_oom { "OOM" } else { "OK" };
            writeln!(
                f,
                "{:<8} {:<20} {:<12} {:<12} {:<12} {:<12} {:<10} [{}]",
                d.device_id,
                d.device_name,
                format!(
                    "{:.2} GiB",
                    d.weight_bytes as f64 / 1024.0 / 1024.0 / 1024.0
                ),
                format!(
                    "{:.2} GiB",
                    d.scratch_buffer_bytes as f64 / 1024.0 / 1024.0 / 1024.0
                ),
                format!("{:.0} MiB", d.safety_reserve_bytes as f64 / 1024.0 / 1024.0),
                format!(
                    "{:.2} GiB",
                    d.total_accounted_bytes as f64 / 1024.0 / 1024.0 / 1024.0
                ),
                format!(
                    "{:.2} GiB",
                    d.remaining_headroom_bytes as f64 / 1024.0 / 1024.0 / 1024.0
                ),
                status
            )?;
            if let Some((start, end)) = d.assigned_layer_range {
                writeln!(
                    f,
                    "   -> Assigned Layer Blocks: [{}..{}] ({} layers)",
                    start,
                    end,
                    end.saturating_sub(start) + 1
                )?;
            }
            if let Some(frac) = d.row_split_fraction {
                writeln!(
                    f,
                    "   -> Tensor Parallel Shard Fraction: {:.2}%",
                    frac * 100.0
                )?;
            }
        }
        writeln!(f, "{:-<90}", "")
    }
}

#[derive(Debug, Error)]
pub enum MemoryAccountingError {
    #[error("No GPU devices available for memory planning")]
    NoDevicesAvailable,
    #[error("Total usable VRAM headroom across all devices ({usable_bytes} bytes) is insufficient for model weights ({required_bytes} bytes)")]
    TotalVramInsufficient {
        usable_bytes: u64,
        required_bytes: u64,
    },
    #[error("Device {device_id} ({name}) would exceed VRAM capacity by {deficit_bytes} bytes")]
    DeviceOom {
        device_id: usize,
        name: String,
        deficit_bytes: u64,
    },
    #[error("Invalid layer split {split_layer} for {num_layers}-layer model across {num_devices} devices")]
    InvalidLayerSplit {
        split_layer: usize,
        num_layers: usize,
        num_devices: usize,
    },
    #[error("Row-split tensor parallelism requires at least 2 GPU devices (got {num_devices})")]
    RowSplitRequiresMultipleDevices { num_devices: usize },
    #[error("Invalid tensor split proportions: {reason}")]
    InvalidTensorSplit { reason: String },
    #[error("Invalid model specification: {reason}")]
    InvalidModelSpec { reason: String },
}

fn saturating_headroom_diff(free_bytes: u64, required_bytes: u64) -> i64 {
    (free_bytes as i128 - required_bytes as i128).clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

/// Buffer accounting and partitioning engine.
pub struct MemoryAccountingEngine;

impl MemoryAccountingEngine {
    /// Calculate layer-split partitioning:
    /// Sequential transformer blocks are assigned proportionally across devices based on free VRAM headroom.
    pub fn calculate_layer_split(
        devices: &[GpuDevice],
        model: &ModelSpec,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<MultiGpuMemoryPlan, MemoryAccountingError> {
        Self::calculate_layer_split_with_override(devices, model, batch_size, seq_len, None)
    }

    /// Calculate layer-split partitioning with an optional explicit coordinator/worker boundary layer.
    pub fn calculate_layer_split_with_override(
        devices: &[GpuDevice],
        model: &ModelSpec,
        batch_size: usize,
        seq_len: usize,
        stage_split_layer: Option<usize>,
    ) -> Result<MultiGpuMemoryPlan, MemoryAccountingError> {
        if devices.is_empty() {
            return Err(MemoryAccountingError::NoDevicesAvailable);
        }
        model.validate()?;

        let num_devices = devices.len();
        if num_devices == 1 {
            if let Some(split_layer) = stage_split_layer {
                return Err(MemoryAccountingError::InvalidLayerSplit {
                    split_layer,
                    num_layers: model.num_layers,
                    num_devices,
                });
            }
            return Self::calculate_single_device(&devices[0], model, batch_size, seq_len);
        }

        // Usable headrooms after mandatory safety reserve
        let headrooms: Vec<u64> = devices.iter().map(|d| d.usable_headroom_bytes()).collect();
        let total_headroom: u64 = headrooms.iter().copied().fold(0u64, u64::saturating_add);
        let total_weights = model.total_weights_bytes();

        if stage_split_layer.is_none() && total_headroom < total_weights {
            return Err(MemoryAccountingError::TotalVramInsufficient {
                usable_bytes: total_headroom,
                required_bytes: total_weights,
            });
        }

        // Split non-layer weights: embeddings on Device 0; optional LM head on the last active stage.
        let lm_head_bytes = model.lm_head_bytes.min(model.non_layer_weights_bytes);
        let primary_non_layer_bytes = model.non_layer_weights_bytes.saturating_sub(lm_head_bytes);

        let mut adjusted_headrooms = headrooms.clone();
        adjusted_headrooms[0] = adjusted_headrooms[0].saturating_sub(primary_non_layer_bytes);
        if lm_head_bytes > 0 {
            let last = num_devices - 1;
            adjusted_headrooms[last] = adjusted_headrooms[last].saturating_sub(lm_head_bytes);
        }
        let total_adjusted_headroom: u64 = adjusted_headrooms
            .iter()
            .copied()
            .fold(0u64, u64::saturating_add);

        let mut layers_per_device = vec![0usize; num_devices];
        if let Some(split_layer) = stage_split_layer {
            if split_layer == 0 || split_layer >= model.num_layers {
                return Err(MemoryAccountingError::InvalidLayerSplit {
                    split_layer,
                    num_layers: model.num_layers,
                    num_devices,
                });
            }
            layers_per_device[0] = split_layer;
            let remaining_layers = model.num_layers - split_layer;
            let worker_headroom_sum: u64 = adjusted_headrooms[1..]
                .iter()
                .copied()
                .fold(0u64, u64::saturating_add);
            let mut assigned_workers = 0usize;
            for i in 1..num_devices {
                let count = if worker_headroom_sum > 0 {
                    ((adjusted_headrooms[i] as f64 / worker_headroom_sum as f64)
                        * remaining_layers as f64)
                        .round() as usize
                } else if i == 1 {
                    remaining_layers
                } else {
                    0
                };
                layers_per_device[i] = count;
                assigned_workers += count;
            }
            while assigned_workers < remaining_layers {
                // Capacity-aware remainder placement: pick the worker with most remaining free headroom.
                let best_idx = (1..num_devices)
                    .max_by_key(|&idx| {
                        let used = (layers_per_device[idx] as u64)
                            .saturating_mul(model.bytes_per_layer);
                        adjusted_headrooms[idx] as i128 - used as i128
                    })
                    .unwrap_or(1);
                layers_per_device[best_idx] += 1;
                assigned_workers += 1;
            }
            while assigned_workers > remaining_layers {
                let worst_idx = (1..num_devices)
                    .filter(|&idx| layers_per_device[idx] > 0)
                    .min_by_key(|&idx| {
                        let used = (layers_per_device[idx] as u64)
                            .saturating_mul(model.bytes_per_layer);
                        adjusted_headrooms[idx] as i128 - used as i128
                    })
                    .unwrap_or(1);
                if layers_per_device[worst_idx] > 0 {
                    layers_per_device[worst_idx] -= 1;
                    assigned_workers -= 1;
                } else {
                    break;
                }
            }
        } else {
            // Calculate layer shares proportionally
            let mut assigned_layers_count = 0usize;

            for (i, &headroom) in adjusted_headrooms.iter().enumerate() {
                if total_adjusted_headroom > 0 {
                    let share = (headroom as f64 / total_adjusted_headroom as f64)
                        * model.num_layers as f64;
                    let count = share.round() as usize;
                    layers_per_device[i] = count;
                    assigned_layers_count += count;
                }
            }

            // Capacity-aware rounding drift correction to guarantee exact match with model.num_layers
            while assigned_layers_count < model.num_layers {
                let best_idx = (0..num_devices)
                    .max_by_key(|&idx| {
                        let used = (layers_per_device[idx] as u64)
                            .saturating_mul(model.bytes_per_layer);
                        adjusted_headrooms[idx] as i128 - used as i128
                    })
                    .unwrap_or(0);
                layers_per_device[best_idx] += 1;
                assigned_layers_count += 1;
            }
            while assigned_layers_count > model.num_layers {
                let worst_idx = (0..num_devices)
                    .filter(|&idx| layers_per_device[idx] > 0)
                    .min_by_key(|&idx| {
                        let used = (layers_per_device[idx] as u64)
                            .saturating_mul(model.bytes_per_layer);
                        adjusted_headrooms[idx] as i128 - used as i128
                    })
                    .unwrap_or(0);
                if layers_per_device[worst_idx] > 0 {
                    layers_per_device[worst_idx] -= 1;
                    assigned_layers_count -= 1;
                } else {
                    break;
                }
            }
        }

        let active_indices: Vec<usize> = (0..num_devices)
            .filter(|&idx| layers_per_device[idx] > 0)
            .collect();
        let last_active_idx = active_indices.last().copied().unwrap_or(0);

        let residual_buffer_bytes = model.residual_stream_buffer_bytes(batch_size, seq_len);
        let mut device_allocations = Vec::with_capacity(num_devices);
        let mut current_layer_start = 0usize;
        let mut all_fit = true;
        let mut total_allocated_bytes = 0u64;

        for (i, dev) in devices.iter().enumerate() {
            let layer_count = layers_per_device[i];
            let layer_range = if layer_count > 0 {
                let start = current_layer_start;
                let end = current_layer_start + layer_count - 1;
                current_layer_start += layer_count;
                Some((start, end))
            } else {
                None
            };

            let mut weight_bytes = (layer_count as u64).saturating_mul(model.bytes_per_layer);
            if i == 0 {
                weight_bytes = weight_bytes.saturating_add(primary_non_layer_bytes);
            }
            if lm_head_bytes > 0 && i == last_active_idx {
                weight_bytes = weight_bytes.saturating_add(lm_head_bytes);
            }

            let (optimizer_state_bytes, gradient_bytes, kv_cache_bytes, scratch_buffer_bytes) =
                model.device_runtime_state_bytes(layer_count, batch_size, seq_len, weight_bytes);

            // Communication buffers for residual transfers only across active boundary edges:
            // first active stage sends (1x), middle stages send+recv (2x), last stage receives (1x).
            let comm_buffer_bytes = if active_indices.len() <= 1 {
                0
            } else if let Some(pos) = active_indices.iter().position(|&idx| idx == i) {
                if pos == 0 || pos + 1 == active_indices.len() {
                    residual_buffer_bytes
                } else {
                    residual_buffer_bytes.saturating_mul(2)
                }
            } else {
                0
            };

            let total_req = weight_bytes
                .saturating_add(optimizer_state_bytes)
                .saturating_add(gradient_bytes)
                .saturating_add(kv_cache_bytes)
                .saturating_add(scratch_buffer_bytes)
                .saturating_add(comm_buffer_bytes)
                .saturating_add(dev.safety_reserve_bytes);
            total_allocated_bytes = total_allocated_bytes.saturating_add(total_req);

            let remaining_headroom = saturating_headroom_diff(dev.free_vram_bytes, total_req);
            let is_oom = remaining_headroom < 0;
            if is_oom {
                all_fit = false;
            }

            device_allocations.push(DeviceMemoryAllocation {
                device_id: dev.device_id,
                device_name: dev.name.clone(),
                weight_bytes,
                optimizer_state_bytes,
                gradient_bytes,
                kv_cache_bytes,
                lora_bytes: 0,
                scratch_buffer_bytes,
                communication_buffer_bytes: comm_buffer_bytes,
                safety_reserve_bytes: dev.safety_reserve_bytes,
                total_accounted_bytes: total_req,
                available_free_bytes: dev.free_vram_bytes,
                remaining_headroom_bytes: remaining_headroom,
                is_oom,
                assigned_layer_range: layer_range,
                row_split_fraction: None,
            });
        }

        Ok(MultiGpuMemoryPlan {
            split_mode: SplitMode::Layer,
            devices: device_allocations,
            total_weights_bytes: total_weights,
            total_allocated_bytes,
            fits_in_vram: all_fit,
            conservative_accounting_applied: false,
        })
    }

    /// Calculate row-split partitioning with Conservative GGML Buffer Accounting:
    /// Individual matrix multiplication weight rows are sliced across all GPUs for parallel computation.
    /// Because GGML/runtime allocators do not expose exact per-device shard allocation slices,
    /// managed memory budgets count a split buffer's FULL size on each device to eliminate runtime OOM risk.
    pub fn calculate_row_split(
        devices: &[GpuDevice],
        model: &ModelSpec,
        batch_size: usize,
        seq_len: usize,
        tensor_split_proportions: Option<&[f64]>,
    ) -> Result<MultiGpuMemoryPlan, MemoryAccountingError> {
        if devices.is_empty() {
            return Err(MemoryAccountingError::NoDevicesAvailable);
        }
        model.validate()?;

        let num_devices = devices.len();
        if num_devices < 2 {
            return Err(MemoryAccountingError::RowSplitRequiresMultipleDevices { num_devices });
        }

        // Validate and normalize split fractions (strictly reject negative, zero, non-finite, or wrong length)
        let split_fractions: Vec<f64> = match tensor_split_proportions {
            Some(props) => {
                if props.len() != num_devices {
                    return Err(MemoryAccountingError::InvalidTensorSplit {
                        reason: format!(
                            "expected {} split proportions for {} devices, got {}",
                            num_devices,
                            num_devices,
                            props.len()
                        ),
                    });
                }
                for (idx, &p) in props.iter().enumerate() {
                    if !p.is_finite() || p <= 0.0 {
                        return Err(MemoryAccountingError::InvalidTensorSplit {
                            reason: format!(
                                "proportion at index {idx} must be finite and positive (got {p})"
                            ),
                        });
                    }
                }
                let sum: f64 = props.iter().sum();
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(MemoryAccountingError::InvalidTensorSplit {
                        reason: format!("sum of split proportions must be finite and positive (got {sum})"),
                    });
                }
                props.iter().map(|&p| p / sum).collect()
            }
            None => vec![1.0 / num_devices as f64; num_devices],
        };

        let total_layer_weights = (model.num_layers as u64).saturating_mul(model.bytes_per_layer);
        let total_weights = model.total_weights_bytes();
        let reduction_buffer_bytes = model.reduction_buffer_bytes(batch_size, seq_len);

        // Conservative GGML Buffer Accounting:
        // Slicing weights across devices partitions weight bytes by split_fraction,
        // BUT the full scratch buffer is accounted on EVERY device.
        let mut device_allocations = Vec::with_capacity(num_devices);
        let mut all_fit = true;
        let mut total_allocated_bytes = 0u64;

        for (i, dev) in devices.iter().enumerate() {
            let fraction = split_fractions[i];
            let mut sharded_weight_bytes = ((total_layer_weights as f64) * fraction)
                .round()
                .clamp(0.0, u64::MAX as f64) as u64;

            // Non-layer weights (e.g. embeddings, head) are placed on primary GPU
            if i == 0 {
                sharded_weight_bytes =
                    sharded_weight_bytes.saturating_add(model.non_layer_weights_bytes);
            }

            // Runtime state: weights/optimizer/grads scale with shard fraction;
            // KV cache scales with shard fraction across heads; scratch uses FULL conservative size.
            let (optimizer_state_bytes, gradient_bytes, full_kv_cache_bytes, full_scratch_bytes) =
                model.device_runtime_state_bytes(
                    model.num_layers,
                    batch_size,
                    seq_len,
                    sharded_weight_bytes,
                );
            let kv_cache_bytes = ((full_kv_cache_bytes as f64) * fraction)
                .round()
                .clamp(0.0, u64::MAX as f64) as u64;

            // CRITICAL CONSERVATIVE ACCOUNTING RULE:
            // Count full size of split scratch buffer on each device rather than sharded scratch.
            let scratch_buffer_bytes = full_scratch_bytes;

            // Communication reduction buffer for all-reduce reductions on every matmul
            let comm_buffer_bytes = reduction_buffer_bytes;

            let total_req = sharded_weight_bytes
                .saturating_add(optimizer_state_bytes)
                .saturating_add(gradient_bytes)
                .saturating_add(kv_cache_bytes)
                .saturating_add(scratch_buffer_bytes)
                .saturating_add(comm_buffer_bytes)
                .saturating_add(dev.safety_reserve_bytes);
            total_allocated_bytes = total_allocated_bytes.saturating_add(total_req);

            let remaining_headroom = saturating_headroom_diff(dev.free_vram_bytes, total_req);
            let is_oom = remaining_headroom < 0;
            if is_oom {
                all_fit = false;
            }

            device_allocations.push(DeviceMemoryAllocation {
                device_id: dev.device_id,
                device_name: dev.name.clone(),
                weight_bytes: sharded_weight_bytes,
                optimizer_state_bytes,
                gradient_bytes,
                kv_cache_bytes,
                lora_bytes: 0,
                scratch_buffer_bytes,
                communication_buffer_bytes: comm_buffer_bytes,
                safety_reserve_bytes: dev.safety_reserve_bytes,
                total_accounted_bytes: total_req,
                available_free_bytes: dev.free_vram_bytes,
                remaining_headroom_bytes: remaining_headroom,
                is_oom,
                assigned_layer_range: None,
                row_split_fraction: Some(fraction),
            });
        }

        Ok(MultiGpuMemoryPlan {
            split_mode: SplitMode::Row,
            devices: device_allocations,
            total_weights_bytes: total_weights,
            total_allocated_bytes,
            fits_in_vram: all_fit,
            conservative_accounting_applied: true,
        })
    }

    /// Accounts for LoRA adapter weights (plus optimizer/gradient states during training)
    /// across the assigned devices in an already-computed `MultiGpuMemoryPlan`.
    pub fn apply_lora_memory(
        plan: &mut MultiGpuMemoryPlan,
        lora_plan: &crate::compute::lora::LoraApplicationPlan,
        rank: usize,
        model: &ModelSpec,
    ) {
        use crate::compute::lora::LoraTensorAction;
        if rank == 0 || plan.devices.is_empty() {
            return;
        }
        let lora_bytes_per_param = match model.workload {
            WorkloadProfile::Training {
                optimizer_bytes_per_param,
                grad_bytes_per_param,
                ..
            } => {
                // LoRA adapters are kept in FP32/compute precision + grads + AdamW states
                model.effective_activation_bytes()
                    + optimizer_bytes_per_param.max(0.0)
                    + grad_bytes_per_param.max(0.0)
            }
            WorkloadProfile::Inference { .. } => model.effective_activation_bytes(),
        };

        let mut per_device_lora = vec![0u64; plan.devices.len()];
        for res in &lora_plan.resolutions {
            if matches!(res.action, LoraTensorAction::SkippedWithWarning { .. }) {
                continue;
            }
            // Infer (in_dim, out_dim) from tensor name + model geometry
            let name = res.tensor_name.as_str();
            let kv_dim = ((model.num_kv_heads.max(1) * model.hidden_dim)
                / model.num_attention_heads.max(1))
            .max(1);
            let vocab = model.vocab_size.unwrap_or(32_000);
            let (in_d, out_d) = if name.contains("k_proj") || name.contains("v_proj") {
                (model.hidden_dim, kv_dim)
            } else if name.contains("gate_proj") || name.contains("up_proj") {
                (model.hidden_dim, model.intermediate_dim)
            } else if name.contains("down_proj") {
                (model.intermediate_dim, model.hidden_dim)
            } else if name.contains("embed_tokens") || name.contains("lm_head") {
                (vocab, model.hidden_dim)
            } else {
                (model.hidden_dim, model.hidden_dim)
            };
            // A: [in_d, rank], B: [rank, out_d]
            let adapter_params = (in_d as u128)
                .saturating_add(out_d as u128)
                .saturating_mul(rank as u128);
            let adapter_bytes = ((adapter_params as f64) * lora_bytes_per_param)
                .round()
                .clamp(0.0, u64::MAX as f64) as u64;

            // Parse layer index if present (`model.layers.<L>....`)
            let layer_idx = name
                .strip_prefix("model.layers.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|s| s.parse::<usize>().ok());

            match plan.split_mode {
                SplitMode::Layer => {
                    let target_idx = if let Some(l) = layer_idx {
                        plan.devices
                            .iter()
                            .position(|d| {
                                d.assigned_layer_range
                                    .is_some_and(|(s, e)| l >= s && l <= e)
                            })
                            .unwrap_or(0)
                    } else if name.contains("lm_head") && model.lm_head_bytes > 0 {
                        plan.devices
                            .iter()
                            .rposition(|d| d.assigned_layer_range.is_some())
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    per_device_lora[target_idx] =
                        per_device_lora[target_idx].saturating_add(adapter_bytes);
                }
                SplitMode::Row => {
                    for (idx, d) in plan.devices.iter().enumerate() {
                        let frac = d.row_split_fraction.unwrap_or(1.0 / plan.devices.len() as f64);
                        let share = ((adapter_bytes as f64) * frac)
                            .round()
                            .clamp(0.0, u64::MAX as f64) as u64;
                        per_device_lora[idx] = per_device_lora[idx].saturating_add(share);
                    }
                }
            }
        }

        let mut total_allocated = 0u64;
        let mut all_fit = true;
        for (idx, dev) in plan.devices.iter_mut().enumerate() {
            let add = per_device_lora[idx];
            dev.lora_bytes = dev.lora_bytes.saturating_add(add);
            dev.total_accounted_bytes = dev.total_accounted_bytes.saturating_add(add);
            dev.remaining_headroom_bytes =
                saturating_headroom_diff(dev.available_free_bytes, dev.total_accounted_bytes);
            dev.is_oom = dev.remaining_headroom_bytes < 0;
            if dev.is_oom {
                all_fit = false;
            }
            total_allocated = total_allocated.saturating_add(dev.total_accounted_bytes);
        }
        plan.total_allocated_bytes = total_allocated;
        plan.fits_in_vram = all_fit;
    }

    /// Single device baseline fallback.
    fn calculate_single_device(
        device: &GpuDevice,
        model: &ModelSpec,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<MultiGpuMemoryPlan, MemoryAccountingError> {
        let total_weights = model.total_weights_bytes();
        let (optimizer_state_bytes, gradient_bytes, kv_cache_bytes, scratch_buffer_bytes) =
            model.device_runtime_state_bytes(model.num_layers, batch_size, seq_len, total_weights);
        let comm_buffer_bytes = 0u64;

        let total_req = total_weights
            .saturating_add(optimizer_state_bytes)
            .saturating_add(gradient_bytes)
            .saturating_add(kv_cache_bytes)
            .saturating_add(scratch_buffer_bytes)
            .saturating_add(comm_buffer_bytes)
            .saturating_add(device.safety_reserve_bytes);

        let remaining_headroom = saturating_headroom_diff(device.free_vram_bytes, total_req);
        let is_oom = remaining_headroom < 0;

        let assigned_layer_range = (model.num_layers > 0).then(|| (0, model.num_layers - 1));
        let allocation = DeviceMemoryAllocation {
            device_id: device.device_id,
            device_name: device.name.clone(),
            weight_bytes: total_weights,
            optimizer_state_bytes,
            gradient_bytes,
            kv_cache_bytes,
            lora_bytes: 0,
            scratch_buffer_bytes,
            communication_buffer_bytes: comm_buffer_bytes,
            safety_reserve_bytes: device.safety_reserve_bytes,
            total_accounted_bytes: total_req,
            available_free_bytes: device.free_vram_bytes,
            remaining_headroom_bytes: remaining_headroom,
            is_oom,
            assigned_layer_range,
            row_split_fraction: Some(1.0),
        };

        Ok(MultiGpuMemoryPlan {
            split_mode: SplitMode::Layer,
            devices: vec![allocation],
            total_weights_bytes: total_weights,
            total_allocated_bytes: total_req,
            fits_in_vram: !is_oom,
            conservative_accounting_applied: false,
        })
    }
}
