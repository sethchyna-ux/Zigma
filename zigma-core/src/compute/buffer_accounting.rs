use crate::compute::split_mode::SplitMode;
use serde::{Deserialize, Serialize};
use std::fmt;
use thiserror::Error;

/// Mandatory runtime safety reserve dedicated to backend scratch allocations and dynamic execution pipelines.
pub const MANDATORY_SAFETY_RESERVE_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB

/// GPU device descriptor for VRAM accounting and multi-GPU partitioning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDevice {
    pub device_id: usize,
    pub name: String,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub safety_reserve_bytes: u64,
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
        }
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
    #[serde(default)]
    pub vocab_size: Option<usize>,
    /// Weights for embeddings, text encoder, VAE, or language model head outside the repeating transformer blocks.
    pub non_layer_weights_bytes: u64,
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
        let kv_heads = num_kv_heads.max(1);
        // Calculation of parameters per layer:
        // Self-attention: Q, K, V, O projections
        // MLP/FFN: Gate, Up, Down projections
        // LayerNorms: pre-attention norm, post-attention norm
        let q_params = hidden_dim * hidden_dim;
        let k_params = hidden_dim * (kv_heads * hidden_dim / heads);
        let v_params = hidden_dim * (kv_heads * hidden_dim / heads);
        let o_params = hidden_dim * hidden_dim;
        let mlp_params = 3 * hidden_dim * intermediate_dim;
        let norm_params = 2 * hidden_dim;
        let total_layer_params =
            (q_params + k_params + v_params + o_params + mlp_params + norm_params) as f64;
        let bytes_per_layer = (total_layer_params * bytes_per_param).round() as u64;

        // Baseline single layer activation / scratch buffer size for context=2048, batch=1
        let seq_len = 2048usize;
        let batch_size = 1usize;
        let activation_bytes = (batch_size * seq_len * hidden_dim * 4) as u64;
        let attention_scratch = (batch_size * heads * seq_len * (seq_len / 4) * 2) as u64;
        let single_layer_scratch_bytes = activation_bytes + attention_scratch;

        Self {
            model_name: model_name.into(),
            num_layers,
            hidden_dim,
            intermediate_dim,
            num_attention_heads: heads,
            num_kv_heads: kv_heads,
            bytes_per_param,
            vocab_size: None,
            non_layer_weights_bytes,
            bytes_per_layer,
            single_layer_scratch_bytes,
        }
    }

    /// Attaches explicit vocabulary size metadata so LoRA tensor synthesis does not fall back to defaults.
    pub fn with_vocab_size(mut self, vocab_size: usize) -> Self {
        self.vocab_size = Some(vocab_size);
        self
    }

    /// Total weight memory across all layers and non-layer weights.
    pub fn total_weights_bytes(&self) -> u64 {
        self.non_layer_weights_bytes + (self.num_layers as u64 * self.bytes_per_layer)
    }

    /// Residual stream transfer buffer size between layer blocks: batch_size * seq_len * hidden_dim * dtype_bytes
    pub fn residual_stream_buffer_bytes(&self, batch_size: usize, seq_len: usize) -> u64 {
        let elements = batch_size * seq_len * self.hidden_dim;
        (elements as f64 * self.bytes_per_param).round() as u64
    }

    /// All-reduce reduction buffer size per matmul barrier in row split mode.
    pub fn reduction_buffer_bytes(&self, batch_size: usize, seq_len: usize) -> u64 {
        let elements = batch_size * seq_len * self.hidden_dim;
        (elements as f64 * self.bytes_per_param).round() as u64
    }
}

/// Detailed memory allocation breakdown for a single GPU device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceMemoryAllocation {
    pub device_id: usize,
    pub device_name: String,
    pub weight_bytes: u64,
    /// Scratch buffer allocated on this device.
    /// Under GGML row-split conservative accounting, this holds the FULL split buffer size.
    pub scratch_buffer_bytes: u64,
    /// Residual stream communication buffer (layer split) or reduction buffer (row split).
    pub communication_buffer_bytes: u64,
    /// Mandatory 512 MiB runtime safety reserve.
    pub safety_reserve_bytes: u64,
    /// Total accounted bytes: weight + scratch + communication + safety_reserve.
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

        // Usable headrooms after mandatory 512 MiB safety reserve
        let headrooms: Vec<u64> = devices.iter().map(|d| d.usable_headroom_bytes()).collect();
        let total_headroom: u64 = headrooms.iter().sum();
        let total_weights = model.total_weights_bytes();

        if stage_split_layer.is_none() && total_headroom < total_weights {
            return Err(MemoryAccountingError::TotalVramInsufficient {
                usable_bytes: total_headroom,
                required_bytes: total_weights,
            });
        }

        // Primary GPU (Device 0) hosts non-layer weights (embeddings, VAE, text encoder, etc.)
        let non_layer_bytes = model.non_layer_weights_bytes;
        let remaining_headroom_primary = headrooms[0].saturating_sub(non_layer_bytes);

        let mut adjusted_headrooms = headrooms.clone();
        adjusted_headrooms[0] = remaining_headroom_primary;
        let total_adjusted_headroom: u64 = adjusted_headrooms.iter().sum();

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
            let worker_headroom_sum: u64 = adjusted_headrooms[1..].iter().sum();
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
                let max_idx = (1..num_devices)
                    .max_by_key(|&idx| adjusted_headrooms[idx])
                    .unwrap_or(1);
                layers_per_device[max_idx] += 1;
                assigned_workers += 1;
            }
            while assigned_workers > remaining_layers {
                let max_idx = (1..num_devices)
                    .max_by_key(|&idx| layers_per_device[idx])
                    .unwrap_or(1);
                if layers_per_device[max_idx] > 0 {
                    layers_per_device[max_idx] -= 1;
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

            // Fix rounding drift to guarantee exact match with model.num_layers
            while assigned_layers_count < model.num_layers {
                let max_idx = adjusted_headrooms
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, &h)| h)
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                layers_per_device[max_idx] += 1;
                assigned_layers_count += 1;
            }
            while assigned_layers_count > model.num_layers {
                let max_idx = layers_per_device
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, &c)| c)
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                if layers_per_device[max_idx] > 0 {
                    layers_per_device[max_idx] -= 1;
                    assigned_layers_count -= 1;
                } else {
                    break;
                }
            }
        }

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

            let mut weight_bytes = layer_count as u64 * model.bytes_per_layer;
            if i == 0 {
                weight_bytes += non_layer_bytes;
            }

            let scratch_buffer_bytes = if layer_count > 0 {
                model.single_layer_scratch_bytes
            } else {
                0
            };

            // Communication buffer for residual stream transfers across device boundaries
            let comm_buffer_bytes = if i > 0 && i < num_devices {
                residual_buffer_bytes
            } else {
                0
            };

            let total_req =
                weight_bytes + scratch_buffer_bytes + comm_buffer_bytes + dev.safety_reserve_bytes;
            total_allocated_bytes += total_req;

            let remaining_headroom = dev.free_vram_bytes as i64 - total_req as i64;
            let is_oom = remaining_headroom < 0;
            if is_oom {
                all_fit = false;
            }

            device_allocations.push(DeviceMemoryAllocation {
                device_id: dev.device_id,
                device_name: dev.name.clone(),
                weight_bytes,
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

        let num_devices = devices.len();
        if num_devices == 1 {
            return Self::calculate_single_device(&devices[0], model, batch_size, seq_len);
        }

        // Determine split fractions (either user specified proportions or uniform 1/N)
        let split_fractions = match tensor_split_proportions {
            Some(props) if props.len() == num_devices => {
                let sum: f64 = props.iter().sum();
                if sum <= 0.0 {
                    vec![1.0 / num_devices as f64; num_devices]
                } else {
                    props.iter().map(|&p| p / sum).collect()
                }
            }
            _ => vec![1.0 / num_devices as f64; num_devices],
        };

        let total_layer_weights = model.num_layers as u64 * model.bytes_per_layer;
        let total_weights = model.total_weights_bytes();
        let reduction_buffer_bytes = model.reduction_buffer_bytes(batch_size, seq_len);

        // Conservative GGML Buffer Accounting:
        // Slicing weights across devices partitions weight bytes by split_fraction,
        // BUT the full single_layer_scratch_bytes is accounted on EVERY device.
        let full_split_scratch_bytes = model.single_layer_scratch_bytes;

        let mut device_allocations = Vec::with_capacity(num_devices);
        let mut all_fit = true;
        let mut total_allocated_bytes = 0u64;

        for (i, dev) in devices.iter().enumerate() {
            let fraction = split_fractions[i];
            let mut sharded_weight_bytes = (total_layer_weights as f64 * fraction).round() as u64;

            // Non-layer weights (e.g. embeddings, head) are placed on primary GPU (or partitioned if supported)
            if i == 0 {
                sharded_weight_bytes += model.non_layer_weights_bytes;
            }

            // CRITICAL CONSERVATIVE ACCOUNTING RULE:
            // Count full size of split scratch buffer on each device rather than sharded scratch.
            let scratch_buffer_bytes = full_split_scratch_bytes;

            // Communication reduction buffer for all-reduce reductions on every matmul
            let comm_buffer_bytes = reduction_buffer_bytes;

            let total_req = sharded_weight_bytes
                + scratch_buffer_bytes
                + comm_buffer_bytes
                + dev.safety_reserve_bytes;
            total_allocated_bytes += total_req;

            let remaining_headroom = dev.free_vram_bytes as i64 - total_req as i64;
            let is_oom = remaining_headroom < 0;
            if is_oom {
                all_fit = false;
            }

            device_allocations.push(DeviceMemoryAllocation {
                device_id: dev.device_id,
                device_name: dev.name.clone(),
                weight_bytes: sharded_weight_bytes,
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

    /// Single device baseline fallback.
    fn calculate_single_device(
        device: &GpuDevice,
        model: &ModelSpec,
        _batch_size: usize,
        _seq_len: usize,
    ) -> Result<MultiGpuMemoryPlan, MemoryAccountingError> {
        let total_weights = model.total_weights_bytes();
        let scratch_buffer_bytes = model.single_layer_scratch_bytes;
        let comm_buffer_bytes = 0u64;

        let total_req =
            total_weights + scratch_buffer_bytes + comm_buffer_bytes + device.safety_reserve_bytes;

        let remaining_headroom = device.free_vram_bytes as i64 - total_req as i64;
        let is_oom = remaining_headroom < 0;

        let allocation = DeviceMemoryAllocation {
            device_id: device.device_id,
            device_name: device.name.clone(),
            weight_bytes: total_weights,
            scratch_buffer_bytes,
            communication_buffer_bytes: comm_buffer_bytes,
            safety_reserve_bytes: device.safety_reserve_bytes,
            total_accounted_bytes: total_req,
            available_free_bytes: device.free_vram_bytes,
            remaining_headroom_bytes: remaining_headroom,
            is_oom,
            assigned_layer_range: Some((0, model.num_layers.saturating_sub(1))),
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
