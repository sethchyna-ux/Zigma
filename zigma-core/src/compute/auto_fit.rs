use crate::compute::buffer_accounting::{
    DeviceMemoryAllocation, GpuDevice, MANDATORY_SAFETY_RESERVE_BYTES,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Mandatory VRAM safety reserve dedicated to runtime scratch allocations and execution headroom
pub const MANDATORY_VRAM_SAFETY_RESERVE_BYTES: u64 = MANDATORY_SAFETY_RESERVE_BYTES;

/// Host RAM minimum safety buffer: 2 GiB
pub const HOST_RAM_MIN_RESERVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Host RAM safety percentage ratio: 10% of total host RAM
pub const HOST_RAM_RESERVE_RATIO: f64 = 0.10;

/// Default page chunk size for disk offload paging: 64 MiB
pub const DEFAULT_PAGE_SIZE_BYTES: usize = 64 * 1024 * 1024;

/// Pipeline component classification governing allocation priority under `--auto-fit`.
/// Allocation ordering invariant: Diffusion -> TextEncoder -> Vae
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PipelineComponentType {
    /// Diffusion backbone (U-Net or DiT): Priority 1 for high-bandwidth GPU VRAM
    Diffusion = 1,
    /// Text Encoder (CLIP, T5, etc.): Priority 2 for GPU VRAM
    TextEncoder = 2,
    /// Variational Autoencoder (VAE): Priority 3 for GPU VRAM
    Vae = 3,
}

impl fmt::Display for PipelineComponentType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Diffusion => write!(f, "diffusion"),
            Self::TextEncoder => write!(f, "te"),
            Self::Vae => write!(f, "vae"),
        }
    }
}

impl PipelineComponentType {
    /// Numerical priority score: lower number = higher allocation priority (1 is highest)
    pub fn priority(&self) -> usize {
        *self as usize
    }

    /// Human-readable descriptor
    pub fn description(&self) -> &'static str {
        match self {
            Self::Diffusion => "Diffusion Denoiser Backbone (U-Net / DiT)",
            Self::TextEncoder => "Text Conditioning Encoder (CLIP / T5)",
            Self::Vae => "Variational Autoencoder (Latent Decode/Encode)",
        }
    }
}

/// Specification of a single generative pipeline component.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineComponent {
    pub component_type: PipelineComponentType,
    pub name: String,
    pub total_bytes: u64,
    pub num_layers: usize,
    pub bytes_per_layer: u64,
    pub non_layer_bytes: u64,
    pub scratch_bytes: u64,
}

impl PipelineComponent {
    pub fn new(
        component_type: PipelineComponentType,
        name: impl Into<String>,
        num_layers: usize,
        bytes_per_layer: u64,
        non_layer_bytes: u64,
        scratch_bytes: u64,
    ) -> Self {
        let total_bytes = non_layer_bytes + (num_layers as u64 * bytes_per_layer);
        Self {
            component_type,
            name: name.into(),
            total_bytes,
            num_layers,
            bytes_per_layer,
            non_layer_bytes,
            scratch_bytes,
        }
    }

    pub fn new_diffusion(
        name: impl Into<String>,
        num_layers: usize,
        bytes_per_layer: u64,
        non_layer_bytes: u64,
        scratch_bytes: u64,
    ) -> Self {
        Self::new(
            PipelineComponentType::Diffusion,
            name,
            num_layers,
            bytes_per_layer,
            non_layer_bytes,
            scratch_bytes,
        )
    }

    pub fn new_text_encoder(
        name: impl Into<String>,
        num_layers: usize,
        bytes_per_layer: u64,
        non_layer_bytes: u64,
        scratch_bytes: u64,
    ) -> Self {
        Self::new(
            PipelineComponentType::TextEncoder,
            name,
            num_layers,
            bytes_per_layer,
            non_layer_bytes,
            scratch_bytes,
        )
    }

    pub fn new_vae(name: impl Into<String>, total_bytes: u64, scratch_bytes: u64) -> Self {
        Self::new(
            PipelineComponentType::Vae,
            name,
            0,
            0,
            total_bytes,
            scratch_bytes,
        )
    }
}

/// Multi-component generative diffusion model pipeline specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffusionPipelineSpec {
    pub pipeline_name: String,
    pub components: Vec<PipelineComponent>,
}

impl DiffusionPipelineSpec {
    pub fn new(pipeline_name: impl Into<String>, components: Vec<PipelineComponent>) -> Self {
        Self {
            pipeline_name: pipeline_name.into(),
            components,
        }
    }

    /// Standard SDXL Pipeline model spec (6.6B total parameters: 2.6B UNet, CLIP-L + OpenCLIP-G, VAE)
    pub fn sdxl_pipeline() -> Self {
        Self::new(
            "Stable-Diffusion-XL",
            vec![
                PipelineComponent::new_diffusion(
                    "SDXL-UNet-Denoiser",
                    32,
                    150 * 1024 * 1024, // ~150 MiB per block (approx 4.8 GiB total layers)
                    400 * 1024 * 1024, // 400 MiB non-layer (in/out convs)
                    512 * 1024 * 1024, // 512 MiB scratch workspace
                ),
                PipelineComponent::new_text_encoder(
                    "SDXL-TextEncoders-CLIP",
                    24,
                    80 * 1024 * 1024,  // ~80 MiB per layer (~1.9 GiB)
                    128 * 1024 * 1024, // 128 MiB embeddings
                    256 * 1024 * 1024, // 256 MiB scratch
                ),
                PipelineComponent::new_vae(
                    "SDXL-VAE-Decoder",
                    335 * 1024 * 1024, // ~335 MiB VAE weights
                    384 * 1024 * 1024, // 384 MiB latent upsample scratch
                ),
            ],
        )
    }

    /// Standard Flux.1 Dev Pipeline model spec (12B DiT + T5-XXL + CLIP-L + VAE)
    pub fn flux_pipeline() -> Self {
        Self::new(
            "FLUX.1-Dev",
            vec![
                PipelineComponent::new_diffusion(
                    "Flux-MMDiT-Backbone",
                    38,
                    600 * 1024 * 1024, // ~600 MiB per dual/single stream block (~22.8 GiB)
                    1024 * 1024 * 1024, // 1 GiB embed/projection
                    1024 * 1024 * 1024, // 1 GiB scratch
                ),
                PipelineComponent::new_text_encoder(
                    "T5-XXL-TextEncoder",
                    24,
                    380 * 1024 * 1024, // ~380 MiB per layer (~9.1 GiB)
                    512 * 1024 * 1024, // 512 MiB embeddings
                    512 * 1024 * 1024, // 512 MiB scratch
                ),
                PipelineComponent::new_vae(
                    "Flux-VAE-Decoder",
                    335 * 1024 * 1024,
                    512 * 1024 * 1024,
                ),
            ],
        )
    }

    /// Sum of all component model weights across the pipeline
    pub fn total_weights_bytes(&self) -> u64 {
        self.components.iter().map(|c| c.total_bytes).sum()
    }

    /// Components sorted strictly by `--auto-fit` allocation priority:
    /// Diffusion (1) -> TextEncoder (2) -> Vae (3)
    pub fn components_by_priority(&self) -> Vec<PipelineComponent> {
        let mut sorted = self.components.clone();
        sorted.sort_by_key(|c| c.component_type.priority());
        sorted
    }
}

/// Host System RAM descriptor enforcing overhead protection:
/// Safety reserve: max(2 GiB, 10% total RAM)
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostRamSpec {
    pub total_ram_bytes: u64,
    pub free_ram_bytes: u64,
    pub safety_reserve_bytes: u64,
}

impl HostRamSpec {
    pub fn new(total_ram_bytes: u64, free_ram_bytes: u64) -> Self {
        let safety_reserve_bytes = Self::calculate_reserve(total_ram_bytes);
        Self {
            total_ram_bytes,
            free_ram_bytes,
            safety_reserve_bytes,
        }
    }

    /// Calculate mandatory host RAM overhead reserve: max(2 GiB, 10% system RAM)
    pub fn calculate_reserve(total_ram_bytes: u64) -> u64 {
        let ten_percent = (total_ram_bytes as f64 * HOST_RAM_RESERVE_RATIO).round() as u64;
        std::cmp::max(HOST_RAM_MIN_RESERVE_BYTES, ten_percent)
    }

    /// Available host RAM strictly above the mandatory overhead reserve
    pub fn usable_headroom_bytes(&self) -> u64 {
        self.free_ram_bytes
            .saturating_sub(self.safety_reserve_bytes)
    }
}

/// Disk Offload Paging specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskOffloadSpec {
    pub offload_dir: PathBuf,
    pub available_disk_bytes: u64,
    pub page_size_bytes: usize,
    pub prefetch_enabled: bool,
    pub pin_memory: bool,
}

impl DiskOffloadSpec {
    pub fn new(offload_dir: impl AsRef<Path>, available_disk_bytes: u64) -> Self {
        Self {
            offload_dir: offload_dir.as_ref().to_path_buf(),
            available_disk_bytes,
            page_size_bytes: DEFAULT_PAGE_SIZE_BYTES,
            prefetch_enabled: true,
            pin_memory: true,
        }
    }

    pub fn with_page_size(mut self, page_size_bytes: usize) -> Self {
        self.page_size_bytes = page_size_bytes;
        self
    }
}

/// Physical memory tier target where a component block or layer resides.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AllocationTier {
    /// GPU High-Bandwidth VRAM
    GpuVram {
        device_id: usize,
        device_name: String,
    },
    /// Protected System Host RAM
    HostRam,
    /// Disk Offload Paging Storage (Secondary/Tertiary Tier)
    DiskOffload {
        path: PathBuf,
        page_size_bytes: usize,
    },
}

impl fmt::Display for AllocationTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GpuVram {
                device_id,
                device_name,
            } => {
                write!(f, "GPU {} VRAM ({})", device_id, device_name)
            }
            Self::HostRam => write!(f, "Host System RAM (Pinned)"),
            Self::DiskOffload {
                path,
                page_size_bytes,
            } => {
                write!(
                    f,
                    "Disk Offload Paging [{} MiB pages] @ {}",
                    page_size_bytes / 1024 / 1024,
                    path.display()
                )
            }
        }
    }
}

/// Granular placement of an individual layer or parameter block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerPlacement {
    pub layer_index: usize,
    pub tier: AllocationTier,
    pub byte_size: u64,
}

/// Placement record for a complete pipeline component.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentPlacement {
    pub component_type: PipelineComponentType,
    pub component_name: String,
    pub total_bytes: u64,
    pub non_layer_bytes: u64,
    pub non_layer_tier: AllocationTier,
    pub vram_allocated_bytes: HashMap<usize, u64>,
    pub host_ram_allocated_bytes: u64,
    pub disk_offload_allocated_bytes: u64,
    pub layer_placements: Vec<LayerPlacement>,
}

impl ComponentPlacement {
    pub fn is_fully_in_vram(&self) -> bool {
        self.host_ram_allocated_bytes == 0 && self.disk_offload_allocated_bytes == 0
    }

    pub fn total_vram_bytes(&self) -> u64 {
        self.vram_allocated_bytes.values().sum()
    }
}

/// Paging operation generated for disk-offloaded parameter blocks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PagingOp {
    /// Asynchronous prefetch of page chunks from disk offload storage into pinned host buffer
    PrefetchDiskToHost {
        component: PipelineComponentType,
        layer_index: usize,
        byte_size: u64,
    },
    /// Asynchronous PCIe DMA transfer from pinned host memory to target GPU device
    DmaHostToDevice {
        component: PipelineComponentType,
        layer_index: usize,
        target_device_id: usize,
        byte_size: u64,
    },
    /// Execute compute kernel on target GPU with staged parameter blocks
    ExecuteLayerBlock {
        component: PipelineComponentType,
        layer_index: usize,
        target_device_id: usize,
    },
    /// Evict or drop parameter block from GPU VRAM to reclaim workspace for upcoming layers
    EvictFromDevice {
        component: PipelineComponentType,
        layer_index: usize,
        target_device_id: usize,
        reclaimed_bytes: u64,
    },
}

/// Host RAM allocation breakdown and reserve accounting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostRamAllocation {
    pub total_ram_bytes: u64,
    pub free_ram_bytes: u64,
    pub safety_reserve_bytes: u64,
    pub allocated_bytes: u64,
    pub remaining_headroom_bytes: i64,
    pub is_exhausted: bool,
}

/// Disk offload allocation breakdown.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskOffloadAllocation {
    pub offload_dir: PathBuf,
    pub available_disk_bytes: u64,
    pub allocated_bytes: u64,
    pub page_size_bytes: usize,
    pub pages_count: usize,
    pub remaining_disk_bytes: i64,
}

/// Comprehensive `--auto-fit` placement plan encompassing multi-tier parameter allocation,
/// VRAM 512 MiB safety reserves, Host RAM overhead protection, and disk paging schedules.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoFitPlan {
    pub pipeline_name: String,
    pub components: Vec<ComponentPlacement>,
    pub gpu_vram_allocations: Vec<DeviceMemoryAllocation>,
    pub host_ram_allocation: HostRamAllocation,
    pub disk_offload_allocation: Option<DiskOffloadAllocation>,
    pub total_weights_bytes: u64,
    pub total_vram_allocated_bytes: u64,
    pub total_host_ram_allocated_bytes: u64,
    pub total_disk_offload_allocated_bytes: u64,
    pub paging_schedule: Vec<PagingOp>,
    pub diagnostic_warnings: Vec<String>,
}

impl AutoFitPlan {
    pub fn requires_disk_paging(&self) -> bool {
        self.total_disk_offload_allocated_bytes > 0
    }

    pub fn requires_host_offload(&self) -> bool {
        self.total_host_ram_allocated_bytes > 0
    }

    pub fn is_pure_vram(&self) -> bool {
        !self.requires_host_offload() && !self.requires_disk_paging()
    }
}

impl fmt::Display for AutoFitPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "================================================================================"
        )?;
        writeln!(
            f,
            "          ZIGMA --auto-fit PARAMETER PLACEMENT & MEMORY PLAN                   "
        )?;
        writeln!(
            f,
            "================================================================================"
        )?;
        writeln!(f, "Pipeline Target:     {}", self.pipeline_name)?;
        writeln!(f, "Allocation Order:    diffusion (1) -> te (2) -> vae (3)")?;
        writeln!(
            f,
            "Execution State:     {}",
            if self.is_pure_vram() {
                "VRAM OPTIMAL (100% weights fit in GPU high-bandwidth memory)"
            } else if self.requires_disk_paging() {
                "TIER 3 PAGING (VRAM + Host RAM + Disk Offload Paging Active)"
            } else {
                "TIER 2 HYBRID (VRAM + Host RAM Offload Active)"
            }
        )?;
        writeln!(
            f,
            "Total Weights:       {:.2} GiB (VRAM: {:.2} GiB, Host RAM: {:.2} GiB, Disk: {:.2} GiB)",
            self.total_weights_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
            self.total_vram_allocated_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
            self.total_host_ram_allocated_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
            self.total_disk_offload_allocated_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
        )?;
        writeln!(f, "{:-<80}", "")?;

        // 1. GPU VRAM Allocation Table
        writeln!(
            f,
            "GPU VRAM TIER ALLOCATION (Mandatory 512 MiB Safety Buffer Enforced):"
        )?;
        writeln!(
            f,
            "  {:<8} {:<24} {:<12} {:<12} {:<12} {:<10}",
            "GPU ID", "Device Name", "Weights", "Scratch", "Reserve", "Headroom"
        )?;
        writeln!(f, "  {:-<76}", "")?;
        for d in &self.gpu_vram_allocations {
            writeln!(
                f,
                "  {:<8} {:<24} {:<12} {:<12} {:<12} {:<10}",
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
                    d.remaining_headroom_bytes as f64 / 1024.0 / 1024.0 / 1024.0
                ),
            )?;
        }

        // 2. Host RAM Allocation
        writeln!(
            f,
            "\nHOST SYSTEM RAM TIER (Overhead Protection: max(2 GiB, 10% RAM)):"
        )?;
        writeln!(
            f,
            "  Total RAM:    {:.2} GiB | Free RAM: {:.2} GiB",
            self.host_ram_allocation.total_ram_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
            self.host_ram_allocation.free_ram_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
        )?;
        writeln!(
            f,
            "  Protection:   {:.2} GiB reserved (never encroached)",
            self.host_ram_allocation.safety_reserve_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
        )?;
        writeln!(
            f,
            "  Allocated:    {:.2} GiB | Remaining Headroom: {:.2} GiB",
            self.host_ram_allocation.allocated_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
            self.host_ram_allocation.remaining_headroom_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
        )?;

        // 3. Disk Offload Paging
        if let Some(ref disk) = self.disk_offload_allocation {
            writeln!(f, "\nDISK OFFLOAD PAGING TIER:")?;
            writeln!(f, "  Offload Path: {}", disk.offload_dir.display())?;
            writeln!(
                f,
                "  Allocated:    {:.2} GiB in {} pages (page size: {} MiB)",
                disk.allocated_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                disk.pages_count,
                disk.page_size_bytes / 1024 / 1024,
            )?;
            writeln!(
                f,
                "  Available:    {:.2} GiB remaining on disk",
                disk.remaining_disk_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
            )?;
        }

        // 4. Component Placement Summary
        writeln!(f, "\nCOMPONENT PLACEMENT BREAKDOWN:")?;
        for c in &self.components {
            let (vram_pct, host_pct, disk_pct) = if c.total_bytes > 0 {
                (
                    (c.total_vram_bytes() as f64 / c.total_bytes as f64) * 100.0,
                    (c.host_ram_allocated_bytes as f64 / c.total_bytes as f64) * 100.0,
                    (c.disk_offload_allocated_bytes as f64 / c.total_bytes as f64) * 100.0,
                )
            } else {
                (0.0, 0.0, 0.0)
            };
            writeln!(
                f,
                "  * [{:<3}] {:<24} ({:.2} GiB) -> VRAM: {:.1}% | Host RAM: {:.1}% | Disk: {:.1}%",
                c.component_type,
                c.component_name,
                c.total_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                vram_pct,
                host_pct,
                disk_pct,
            )?;
            if !c.layer_placements.is_empty() {
                let vram_layers = c
                    .layer_placements
                    .iter()
                    .filter(|l| matches!(l.tier, AllocationTier::GpuVram { .. }))
                    .count();
                let host_layers = c
                    .layer_placements
                    .iter()
                    .filter(|l| matches!(l.tier, AllocationTier::HostRam))
                    .count();
                let disk_layers = c
                    .layer_placements
                    .iter()
                    .filter(|l| matches!(l.tier, AllocationTier::DiskOffload { .. }))
                    .count();
                writeln!(
                    f,
                    "      Layers: {} total (VRAM: {}, Host: {}, Disk: {})",
                    c.layer_placements.len(),
                    vram_layers,
                    host_layers,
                    disk_layers,
                )?;
            }
        }

        // 5. Diagnostics & Warnings
        if !self.diagnostic_warnings.is_empty() {
            writeln!(f, "\nAUTO-FIT DIAGNOSTICS & OPTIMIZATION NOTICES:")?;
            for w in &self.diagnostic_warnings {
                writeln!(f, "  [!] {}", w)?;
            }
        }

        // 6. Paging Pipeline Schedule Preview
        if !self.paging_schedule.is_empty() {
            writeln!(
                f,
                "\nDISK PAGING PIPELINE SCHEDULE (First {} of {} ops):",
                self.paging_schedule.len().min(6),
                self.paging_schedule.len()
            )?;
            for (idx, op) in self.paging_schedule.iter().take(6).enumerate() {
                match op {
                    PagingOp::PrefetchDiskToHost {
                        component,
                        layer_index,
                        byte_size,
                    } => {
                        writeln!(
                            f,
                            "  {}. [PREFETCH]  {:?} L{} from disk -> pinned host ({:.1} MiB)",
                            idx + 1,
                            component,
                            layer_index,
                            *byte_size as f64 / 1024.0 / 1024.0
                        )?;
                    }
                    PagingOp::DmaHostToDevice {
                        component,
                        layer_index,
                        target_device_id,
                        byte_size,
                    } => {
                        writeln!(
                            f,
                            "  {}. [DMA XFER]  {:?} L{} pinned host -> GPU {} ({:.1} MiB)",
                            idx + 1,
                            component,
                            layer_index,
                            target_device_id,
                            *byte_size as f64 / 1024.0 / 1024.0
                        )?;
                    }
                    PagingOp::ExecuteLayerBlock {
                        component,
                        layer_index,
                        target_device_id,
                    } => {
                        writeln!(
                            f,
                            "  {}. [COMPUTE]   {:?} L{} execute on GPU {}",
                            idx + 1,
                            component,
                            layer_index,
                            target_device_id
                        )?;
                    }
                    PagingOp::EvictFromDevice {
                        component,
                        layer_index,
                        target_device_id,
                        reclaimed_bytes,
                    } => {
                        writeln!(
                            f,
                            "  {}. [EVICT]     {:?} L{} evict from GPU {} (reclaim {:.1} MiB)",
                            idx + 1,
                            component,
                            layer_index,
                            target_device_id,
                            *reclaimed_bytes as f64 / 1024.0 / 1024.0
                        )?;
                    }
                }
            }
        }

        writeln!(f, "{:-<80}", "")
    }
}

/// Errors occurring during `--auto-fit` placement evaluation.
#[derive(Debug, Error)]
pub enum AutoFitError {
    #[error("No GPU devices provided for placement evaluation")]
    NoGpuDevices,
    #[error("Diffusion pipeline has no components defined")]
    EmptyPipeline,
    #[error("Total memory requirements ({required_bytes} bytes) exceed combined capacity of all VRAM, Host RAM, and Disk Offload tiers")]
    AllTiersExhausted {
        required_bytes: u64,
        available_bytes: u64,
    },
    #[error("Disk offload paging required but no offload directory or insufficient disk space ({available_bytes} bytes available, {required_bytes} bytes needed)")]
    InsufficientDiskSpace {
        required_bytes: u64,
        available_bytes: u64,
    },
    #[error("Host RAM overhead violation: requested {requested_bytes} bytes but only {usable_bytes} bytes are usable above safety reserve")]
    HostRamOverheadViolation {
        requested_bytes: u64,
        usable_bytes: u64,
    },
}

/// Auto-fit placement engine orchestrating parameter placement across memory tiers.
pub struct AutoFitEngine;

impl AutoFitEngine {
    /// Compute optimal `--auto-fit` parameter placement and memory reserve strategy.
    /// Invariants strictly enforced:
    /// 1. Component allocation priority: diffusion -> te -> vae
    /// 2. Mandatory 512 MiB VRAM safety buffer on every GPU device
    /// 3. Host RAM overhead protection: max(2 GiB, 10% system RAM) preserved
    /// 4. Disk offload paging generated when weights exceed usable VRAM + usable Host RAM
    pub fn plan_auto_fit(
        pipeline: &DiffusionPipelineSpec,
        devices: &[GpuDevice],
        host_ram: &HostRamSpec,
        disk_offload: Option<&DiskOffloadSpec>,
    ) -> Result<AutoFitPlan, AutoFitError> {
        if devices.is_empty() {
            return Err(AutoFitError::NoGpuDevices);
        }
        if pipeline.components.is_empty() {
            return Err(AutoFitError::EmptyPipeline);
        }

        let mut warnings = Vec::new();
        let primary_device_id = devices[0].device_id;
        let has_unified_memory = devices.iter().any(|d| d.unified_memory);

        // Enforce mandatory host RAM safety reserve even if deserialized JSON zeroed it.
        let effective_host_reserve = host_ram
            .safety_reserve_bytes
            .max(HostRamSpec::calculate_reserve(host_ram.total_ram_bytes));
        let raw_host_usable_headroom = host_ram
            .free_ram_bytes
            .saturating_sub(effective_host_reserve);

        // 1. Calculate usable VRAM headroom per GPU device
        // Formula: free_vram - safety_reserve - max_component_scratch (- staging reserve when offloading)
        let max_scratch_bytes = pipeline
            .components
            .iter()
            .map(|c| c.scratch_bytes)
            .max()
            .unwrap_or(0);

        let num_gpus = devices.len();
        let mut gpu_usable_headrooms: Vec<u64> = devices
            .iter()
            .map(|d| {
                let mut headroom = d.usable_headroom_bytes();
                if d.unified_memory {
                    // On unified-memory hosts (Apple Silicon), GPU allocations share physical RAM with the OS.
                    headroom = headroom.min(raw_host_usable_headroom);
                }
                headroom.saturating_sub(max_scratch_bytes)
            })
            .collect();

        // Determine if the pipeline exceeds pure GPU VRAM and will need a DMA staging window on the primary GPU.
        let total_pipeline_weights = pipeline.total_weights_bytes();
        let pure_vram_capacity: u64 = gpu_usable_headrooms
            .iter()
            .copied()
            .fold(0u64, u64::saturating_add);
        let max_block_bytes = pipeline
            .components
            .iter()
            .map(|c| c.bytes_per_layer.max(c.non_layer_bytes))
            .max()
            .unwrap_or(0);
        let staging_reserve_bytes = if total_pipeline_weights > pure_vram_capacity {
            let desired = max_block_bytes;
            let reserved = desired.min(gpu_usable_headrooms[0]);
            if reserved < desired {
                warnings.push(format!(
                    "Primary GPU {} has only {:.1} MiB free after scratch for {:.1} MiB offloaded block staging; runtime streaming may require sub-block chunking.",
                    primary_device_id,
                    gpu_usable_headrooms[0] as f64 / (1024.0 * 1024.0),
                    desired as f64 / (1024.0 * 1024.0),
                ));
            }
            gpu_usable_headrooms[0] = gpu_usable_headrooms[0].saturating_sub(reserved);
            reserved
        } else {
            0
        };

        let mut gpu_allocated_weights = vec![0u64; num_gpus];

        // 2. Calculate usable Host RAM headroom.
        // On unified-memory hosts, GPU VRAM and Host RAM are the SAME physical pool, so do NOT
        // double-count Host RAM as a separate spill tier; spill directly to DiskOffload instead.
        let mut host_usable_headroom = if has_unified_memory {
            warnings.push(
                "Unified memory device detected: binding GPU and Host RAM to a single physical pool (no additive Host RAM spill tier)."
                    .to_string(),
            );
            0
        } else {
            raw_host_usable_headroom
        };
        let mut host_allocated_weights = 0u64;

        // 3. Calculate usable Disk Offload headroom
        let mut disk_usable_headroom = disk_offload.map(|d| d.available_disk_bytes).unwrap_or(0);
        let mut disk_allocated_weights = 0u64;
        let page_size_bytes = disk_offload
            .map(|d| {
                if d.page_size_bytes > 0 {
                    d.page_size_bytes
                } else {
                    DEFAULT_PAGE_SIZE_BYTES
                }
            })
            .unwrap_or(DEFAULT_PAGE_SIZE_BYTES);

        // Snapshot initial total capacity for accurate exhaustion diagnostics.
        let initial_total_available_bytes = gpu_usable_headrooms
            .iter()
            .copied()
            .fold(0u64, u64::saturating_add)
            .saturating_add(host_usable_headroom)
            .saturating_add(disk_usable_headroom);

        // 4. Sort components strictly by allocation priority:
        // Diffusion (1) -> TextEncoder (2) -> Vae (3)
        let components_sorted = pipeline.components_by_priority();

        let mut component_placements = Vec::with_capacity(components_sorted.len());
        let mut paging_schedule = Vec::new();

        for comp in &components_sorted {
            let mut comp_vram_allocs: HashMap<usize, u64> = HashMap::new();
            let mut comp_host_alloc = 0u64;
            let mut comp_disk_alloc = 0u64;
            let mut layer_placements = Vec::new();

            // A. Allocate non-layer weights (e.g. embeddings, projections, in/out convs, entire VAE)
            let non_layer_bytes = comp.non_layer_bytes;
            let non_layer_tier = if non_layer_bytes > 0 {
                // Try primary GPU first, then other GPUs, then Host RAM, then Disk
                let mut placed_tier = None;
                for (dev_idx, headroom) in gpu_usable_headrooms.iter_mut().enumerate() {
                    if *headroom >= non_layer_bytes {
                        let dev_id = devices[dev_idx].device_id;
                        *headroom -= non_layer_bytes;
                        gpu_allocated_weights[dev_idx] =
                            gpu_allocated_weights[dev_idx].saturating_add(non_layer_bytes);
                        *comp_vram_allocs.entry(dev_id).or_insert(0) += non_layer_bytes;
                        placed_tier = Some(AllocationTier::GpuVram {
                            device_id: dev_id,
                            device_name: devices[dev_idx].name.clone(),
                        });
                        break;
                    }
                }

                if placed_tier.is_none() {
                    // Try Host RAM (zero on unified-memory hosts)
                    if host_usable_headroom >= non_layer_bytes {
                        host_usable_headroom -= non_layer_bytes;
                        host_allocated_weights =
                            host_allocated_weights.saturating_add(non_layer_bytes);
                        comp_host_alloc = comp_host_alloc.saturating_add(non_layer_bytes);
                        placed_tier = Some(AllocationTier::HostRam);
                    } else if let Some(disk) = disk_offload {
                        // Disk Offload
                        if disk_usable_headroom >= non_layer_bytes {
                            disk_usable_headroom -= non_layer_bytes;
                            disk_allocated_weights =
                                disk_allocated_weights.saturating_add(non_layer_bytes);
                            comp_disk_alloc = comp_disk_alloc.saturating_add(non_layer_bytes);
                            placed_tier = Some(AllocationTier::DiskOffload {
                                path: disk.offload_dir.clone(),
                                page_size_bytes,
                            });
                            // Schedule disk paging for non-layer blocks (including VAEs with num_layers == 0).
                            paging_schedule.push(PagingOp::PrefetchDiskToHost {
                                component: comp.component_type,
                                layer_index: 0,
                                byte_size: non_layer_bytes,
                            });
                            paging_schedule.push(PagingOp::DmaHostToDevice {
                                component: comp.component_type,
                                layer_index: 0,
                                target_device_id: primary_device_id,
                                byte_size: non_layer_bytes,
                            });
                            paging_schedule.push(PagingOp::ExecuteLayerBlock {
                                component: comp.component_type,
                                layer_index: 0,
                                target_device_id: primary_device_id,
                            });
                            paging_schedule.push(PagingOp::EvictFromDevice {
                                component: comp.component_type,
                                layer_index: 0,
                                target_device_id: primary_device_id,
                                reclaimed_bytes: non_layer_bytes,
                            });
                        } else {
                            return Err(AutoFitError::InsufficientDiskSpace {
                                required_bytes: non_layer_bytes,
                                available_bytes: disk_usable_headroom,
                            });
                        }
                    }
                }

                match placed_tier {
                    Some(t) => t,
                    None => {
                        return Err(AutoFitError::AllTiersExhausted {
                            required_bytes: total_pipeline_weights,
                            available_bytes: initial_total_available_bytes,
                        });
                    }
                }
            } else {
                AllocationTier::GpuVram {
                    device_id: primary_device_id,
                    device_name: devices[0].name.clone(),
                }
            };

            // B. Allocate layer blocks sequentially
            if comp.num_layers > 0 && comp.bytes_per_layer > 0 {
                for layer_idx in 0..comp.num_layers {
                    let layer_bytes = comp.bytes_per_layer;
                    let mut allocated_tier = None;

                    // 1. Try GPU VRAM (Primary GPU -> Secondary GPUs)
                    for (dev_idx, headroom) in gpu_usable_headrooms.iter_mut().enumerate() {
                        if *headroom >= layer_bytes {
                            let dev_id = devices[dev_idx].device_id;
                            *headroom -= layer_bytes;
                            gpu_allocated_weights[dev_idx] =
                                gpu_allocated_weights[dev_idx].saturating_add(layer_bytes);
                            *comp_vram_allocs.entry(dev_id).or_insert(0) += layer_bytes;
                            allocated_tier = Some(AllocationTier::GpuVram {
                                device_id: dev_id,
                                device_name: devices[dev_idx].name.clone(),
                            });
                            break;
                        }
                    }

                    // 2. Try Protected Host System RAM
                    if allocated_tier.is_none() && host_usable_headroom >= layer_bytes {
                        host_usable_headroom -= layer_bytes;
                        host_allocated_weights =
                            host_allocated_weights.saturating_add(layer_bytes);
                        comp_host_alloc = comp_host_alloc.saturating_add(layer_bytes);
                        allocated_tier = Some(AllocationTier::HostRam);
                    }

                    // 3. Fallback to Disk Offload Paging
                    if allocated_tier.is_none() {
                        if let Some(disk) = disk_offload {
                            if disk_usable_headroom >= layer_bytes {
                                disk_usable_headroom -= layer_bytes;
                                disk_allocated_weights =
                                    disk_allocated_weights.saturating_add(layer_bytes);
                                comp_disk_alloc = comp_disk_alloc.saturating_add(layer_bytes);
                                allocated_tier = Some(AllocationTier::DiskOffload {
                                    path: disk.offload_dir.clone(),
                                    page_size_bytes,
                                });

                                // Build paging schedule ops for disk-offloaded layer
                                paging_schedule.push(PagingOp::PrefetchDiskToHost {
                                    component: comp.component_type,
                                    layer_index: layer_idx,
                                    byte_size: layer_bytes,
                                });
                                paging_schedule.push(PagingOp::DmaHostToDevice {
                                    component: comp.component_type,
                                    layer_index: layer_idx,
                                    target_device_id: primary_device_id,
                                    byte_size: layer_bytes,
                                });
                                paging_schedule.push(PagingOp::ExecuteLayerBlock {
                                    component: comp.component_type,
                                    layer_index: layer_idx,
                                    target_device_id: primary_device_id,
                                });
                                paging_schedule.push(PagingOp::EvictFromDevice {
                                    component: comp.component_type,
                                    layer_index: layer_idx,
                                    target_device_id: primary_device_id,
                                    reclaimed_bytes: layer_bytes,
                                });
                            } else {
                                return Err(AutoFitError::InsufficientDiskSpace {
                                    required_bytes: layer_bytes,
                                    available_bytes: disk_usable_headroom,
                                });
                            }
                        } else {
                            return Err(AutoFitError::AllTiersExhausted {
                                required_bytes: total_pipeline_weights,
                                available_bytes: initial_total_available_bytes,
                            });
                        }
                    }

                    let tier = allocated_tier.ok_or(AutoFitError::AllTiersExhausted {
                        required_bytes: total_pipeline_weights,
                        available_bytes: initial_total_available_bytes,
                    })?;
                    layer_placements.push(LayerPlacement {
                        layer_index: layer_idx,
                        tier,
                        byte_size: layer_bytes,
                    });
                }
            }

            component_placements.push(ComponentPlacement {
                component_type: comp.component_type,
                component_name: comp.name.clone(),
                total_bytes: comp.total_bytes,
                non_layer_bytes: comp.non_layer_bytes,
                non_layer_tier,
                vram_allocated_bytes: comp_vram_allocs,
                host_ram_allocated_bytes: comp_host_alloc,
                disk_offload_allocated_bytes: comp_disk_alloc,
                layer_placements,
            });
        }

        // 5. Construct GPU Device allocations and verify mandatory safety buffer
        let mut gpu_allocations = Vec::with_capacity(num_gpus);
        for (i, dev) in devices.iter().enumerate() {
            let weight_bytes = gpu_allocated_weights[i];
            let device_staging = if i == 0 && (host_allocated_weights > 0 || disk_allocated_weights > 0) {
                staging_reserve_bytes
            } else {
                0
            };
            let scratch_buffer_bytes = if weight_bytes > 0 || device_staging > 0 {
                max_scratch_bytes.saturating_add(device_staging)
            } else {
                0
            };
            let safety_reserve_bytes = dev.safety_reserve_bytes;
            let comm_buffer_bytes = 0u64;

            let total_accounted = weight_bytes
                .saturating_add(scratch_buffer_bytes)
                .saturating_add(comm_buffer_bytes)
                .saturating_add(safety_reserve_bytes);
            let effective_free = if dev.unified_memory {
                dev.free_vram_bytes.min(host_ram.free_ram_bytes)
            } else {
                dev.free_vram_bytes
            };
            let remaining_headroom = (effective_free as i128 - total_accounted as i128)
                .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
            let is_oom = remaining_headroom < 0;

            if is_oom {
                warnings.push(format!(
                    "GPU {} ({}) exceeded safe headroom by {} bytes",
                    dev.device_id,
                    dev.name,
                    remaining_headroom.unsigned_abs()
                ));
            }

            gpu_allocations.push(DeviceMemoryAllocation {
                device_id: dev.device_id,
                device_name: dev.name.clone(),
                weight_bytes,
                optimizer_state_bytes: 0,
                gradient_bytes: 0,
                kv_cache_bytes: 0,
                lora_bytes: 0,
                scratch_buffer_bytes,
                communication_buffer_bytes: comm_buffer_bytes,
                safety_reserve_bytes,
                total_accounted_bytes: total_accounted,
                available_free_bytes: effective_free,
                remaining_headroom_bytes: remaining_headroom,
                is_oom,
                assigned_layer_range: None,
                row_split_fraction: None,
            });
        }

        // 6. Construct Host RAM allocation record
        let unified_gpu_usage = if has_unified_memory {
            gpu_allocations
                .iter()
                .zip(devices.iter())
                .filter(|(_, d)| d.unified_memory)
                .map(|(alloc, _)| alloc.weight_bytes.saturating_add(alloc.scratch_buffer_bytes))
                .fold(0u64, u64::saturating_add)
        } else {
            0
        };
        let host_committed = host_allocated_weights
            .saturating_add(unified_gpu_usage)
            .saturating_add(effective_host_reserve);
        let host_remaining = (host_ram.free_ram_bytes as i128 - host_committed as i128)
            .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        let host_ram_allocation = HostRamAllocation {
            total_ram_bytes: host_ram.total_ram_bytes,
            free_ram_bytes: host_ram.free_ram_bytes,
            safety_reserve_bytes: effective_host_reserve,
            allocated_bytes: host_allocated_weights,
            remaining_headroom_bytes: host_remaining,
            is_exhausted: host_remaining <= 0,
        };

        // 7. Construct Disk Offload allocation record
        let disk_offload_allocation = if let Some(disk) = disk_offload {
            let pages_count = if page_size_bytes > 0 {
                (disk_allocated_weights as usize).div_ceil(page_size_bytes)
            } else {
                0
            };
            let remaining_disk = (disk.available_disk_bytes as i128 - disk_allocated_weights as i128)
                .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
            Some(DiskOffloadAllocation {
                offload_dir: disk.offload_dir.clone(),
                available_disk_bytes: disk.available_disk_bytes,
                allocated_bytes: disk_allocated_weights,
                page_size_bytes,
                pages_count,
                remaining_disk_bytes: remaining_disk,
            })
        } else {
            None
        };

        // 8. Generate diagnostic warnings
        if host_allocated_weights > 0 {
            warnings.push(format!(
                "Host RAM offload active ({:.2} GiB). Model exceeds GPU VRAM capacity; transfers over PCIe will throttle forward pass latency.",
                host_allocated_weights as f64 / 1024.0 / 1024.0 / 1024.0
            ));
        }

        if disk_allocated_weights > 0 {
            warnings.push(format!(
                "Disk offload paging active ({:.2} GiB across {} pages). Prefetching and DMA streaming enabled to prevent host RAM starvation.",
                disk_allocated_weights as f64 / 1024.0 / 1024.0 / 1024.0,
                disk_offload_allocation.as_ref().map(|d| d.pages_count).unwrap_or(0)
            ));
        }

        // Verify allocation order invariants across components
        let mut saw_te_or_vae_in_vram = false;
        let mut saw_diffusion_offloaded = false;
        for c in &component_placements {
            match c.component_type {
                PipelineComponentType::Diffusion => {
                    if c.host_ram_allocated_bytes > 0 || c.disk_offload_allocated_bytes > 0 {
                        saw_diffusion_offloaded = true;
                    }
                }
                PipelineComponentType::TextEncoder | PipelineComponentType::Vae => {
                    if c.total_vram_bytes() > 0 {
                        saw_te_or_vae_in_vram = true;
                    }
                }
            }
        }
        if saw_diffusion_offloaded && saw_te_or_vae_in_vram {
            warnings.push(
                "Notice: Diffusion layers spilled to offload tiers while secondary components retained VRAM shares."
                    .to_string(),
            );
        }

        let total_vram_allocated_bytes = gpu_allocated_weights.iter().sum();

        Ok(AutoFitPlan {
            pipeline_name: pipeline.pipeline_name.clone(),
            components: component_placements,
            gpu_vram_allocations: gpu_allocations,
            host_ram_allocation,
            disk_offload_allocation,
            total_weights_bytes: pipeline.total_weights_bytes(),
            total_vram_allocated_bytes,
            total_host_ram_allocated_bytes: host_allocated_weights,
            total_disk_offload_allocated_bytes: disk_allocated_weights,
            paging_schedule,
            diagnostic_warnings: warnings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_devices(gpu_free_gb: &[u64]) -> Vec<GpuDevice> {
        gpu_free_gb
            .iter()
            .enumerate()
            .map(|(i, &free_gb)| {
                GpuDevice::new(
                    i,
                    format!("Test-GPU-{}", i),
                    (free_gb + 2) * 1024 * 1024 * 1024,
                    free_gb * 1024 * 1024 * 1024,
                )
            })
            .collect()
    }

    #[test]
    fn test_host_ram_reserve_calculation() {
        // Test case 1: 16 GiB total RAM -> 10% is 1.6 GiB, min is 2 GiB -> reserve must be 2 GiB
        let host16 = HostRamSpec::new(16 * 1024 * 1024 * 1024, 12 * 1024 * 1024 * 1024);
        assert_eq!(host16.safety_reserve_bytes, 2 * 1024 * 1024 * 1024);
        assert_eq!(host16.usable_headroom_bytes(), 10 * 1024 * 1024 * 1024);

        // Test case 2: 64 GiB total RAM -> 10% is 6.4 GiB, min is 2 GiB -> reserve must be 6.4 GiB
        let host64 = HostRamSpec::new(64 * 1024 * 1024 * 1024, 40 * 1024 * 1024 * 1024);
        let expected_64 = (64.0f64 * 0.10f64 * 1024.0f64 * 1024.0f64 * 1024.0f64).round() as u64;
        assert_eq!(host64.safety_reserve_bytes, expected_64);
        assert_eq!(
            host64.usable_headroom_bytes(),
            40 * 1024 * 1024 * 1024 - expected_64
        );

        // Test case 3: 8 GiB total RAM -> 10% is 0.8 GiB, min is 2 GiB -> reserve must be 2 GiB
        let host8 = HostRamSpec::new(8 * 1024 * 1024 * 1024, 3 * 1024 * 1024 * 1024);
        assert_eq!(host8.safety_reserve_bytes, 2 * 1024 * 1024 * 1024);
        assert_eq!(host8.usable_headroom_bytes(), 1024 * 1024 * 1024);
    }

    #[test]
    fn test_component_priority_ordering() {
        let pipeline = DiffusionPipelineSpec::sdxl_pipeline();
        let sorted = pipeline.components_by_priority();

        assert_eq!(sorted.len(), 3);
        assert_eq!(sorted[0].component_type, PipelineComponentType::Diffusion);
        assert_eq!(sorted[1].component_type, PipelineComponentType::TextEncoder);
        assert_eq!(sorted[2].component_type, PipelineComponentType::Vae);
    }

    #[test]
    fn test_auto_fit_pure_vram_fit() {
        // 24 GiB GPU -> SDXL (~6.6 GiB) easily fits purely in VRAM
        let devices = create_test_devices(&[20]); // 20 GiB free
        let host = HostRamSpec::new(32 * 1024 * 1024 * 1024, 24 * 1024 * 1024 * 1024);
        let pipeline = DiffusionPipelineSpec::sdxl_pipeline();

        let plan = AutoFitEngine::plan_auto_fit(&pipeline, &devices, &host, None)
            .expect("AutoFit should succeed for fitting model");

        assert!(plan.is_pure_vram());
        assert!(!plan.requires_host_offload());
        assert!(!plan.requires_disk_paging());
        assert_eq!(plan.total_host_ram_allocated_bytes, 0);
        assert_eq!(plan.total_disk_offload_allocated_bytes, 0);

        // Verify 512 MiB safety reserve honored
        assert_eq!(
            plan.gpu_vram_allocations[0].safety_reserve_bytes,
            MANDATORY_SAFETY_RESERVE_BYTES
        );
        assert!(!plan.gpu_vram_allocations[0].is_oom);
    }

    #[test]
    fn test_auto_fit_diffusion_priority_and_host_offload() {
        // Constrained GPU: 4 GiB free VRAM (after 512 MiB reserve + 512 MiB scratch = 3 GiB usable for weights)
        // SDXL UNet is ~5.2 GiB.
        // UNet should occupy VRAM up to limit, then spill to Host RAM.
        // Text Encoder and VAE should go to Host RAM since VRAM was consumed by Diffusion!
        let devices = create_test_devices(&[4]); // 4 GiB free
        let host = HostRamSpec::new(32 * 1024 * 1024 * 1024, 20 * 1024 * 1024 * 1024);
        let pipeline = DiffusionPipelineSpec::sdxl_pipeline();

        let plan = AutoFitEngine::plan_auto_fit(&pipeline, &devices, &host, None)
            .expect("AutoFit should succeed with host offload");

        assert!(!plan.is_pure_vram());
        assert!(plan.requires_host_offload());
        assert!(!plan.requires_disk_paging());

        // Check component placements:
        // Diffusion should have got the priority VRAM allocations (2950 MiB out of 3072 MiB usable)
        let diff_comp = plan
            .components
            .iter()
            .find(|c| c.component_type == PipelineComponentType::Diffusion)
            .unwrap();
        assert!(
            diff_comp.total_vram_bytes() > 0,
            "Diffusion must receive available VRAM"
        );
        assert!(
            diff_comp.host_ram_allocated_bytes > 0,
            "Excess Diffusion layers spill to Host RAM"
        );

        // TextEncoder gets allocated AFTER Diffusion (plus GPU DMA staging workspace reserve).
        // Almost all (or all) TE layers must spill to Host RAM rather than displacing Diffusion.
        let te_comp = plan
            .components
            .iter()
            .find(|c| c.component_type == PipelineComponentType::TextEncoder)
            .unwrap();
        assert!(
            te_comp.total_vram_bytes() <= 80 * 1024 * 1024,
            "TextEncoder must not claim VRAM ahead of Diffusion + staging workspace"
        );
        assert!(te_comp.host_ram_allocated_bytes > 0);
        // Verify GPU 0 reserved DMA staging workspace on top of max component scratch (512 MiB)
        assert!(
            plan.gpu_vram_allocations[0].scratch_buffer_bytes > 512 * 1024 * 1024,
            "Primary GPU must reserve DMA staging VRAM when offloading"
        );

        // VAE gets allocated LAST (Priority 3). With only 42 MiB leftover, all 335 MiB spill to Host RAM!
        let vae_comp = plan
            .components
            .iter()
            .find(|c| c.component_type == PipelineComponentType::Vae)
            .unwrap();
        assert_eq!(
            vae_comp.total_vram_bytes(),
            0,
            "VAE must yield VRAM to higher priority components"
        );
        assert!(vae_comp.host_ram_allocated_bytes > 0);

        // Verify Host RAM overhead protection:
        assert_eq!(
            plan.host_ram_allocation.safety_reserve_bytes,
            HostRamSpec::calculate_reserve(host.total_ram_bytes)
        );
        assert!(plan.host_ram_allocation.remaining_headroom_bytes >= 0);
    }

    #[test]
    fn test_auto_fit_disk_offload_paging_activation() {
        // Extreme constraint:
        // GPU: 2 GiB free (usable = 2 - 0.5 - 0.5 = 1 GiB)
        // Host RAM: 4 GiB total, 2.5 GiB free -> reserve is max(2 GiB, 0.4 GiB) = 2 GiB -> usable = 0.5 GiB
        // Model: Flux.1 Dev (~32 GiB total)
        // Disk: 100 GiB available offload
        let devices = create_test_devices(&[2]);
        let host = HostRamSpec::new(
            4 * 1024 * 1024 * 1024,
            (2.5 * 1024.0 * 1024.0 * 1024.0) as u64,
        );
        let disk = DiskOffloadSpec::new("/tmp/zigma_offload", 100 * 1024 * 1024 * 1024);
        let pipeline = DiffusionPipelineSpec::flux_pipeline();

        let plan = AutoFitEngine::plan_auto_fit(&pipeline, &devices, &host, Some(&disk))
            .expect("AutoFit should page to disk under extreme constraints");

        assert!(plan.requires_disk_paging());
        assert!(plan.total_disk_offload_allocated_bytes > 0);

        // Verify paging schedule generated
        assert!(!plan.paging_schedule.is_empty());
        let prefetch_ops = plan
            .paging_schedule
            .iter()
            .filter(|op| matches!(op, PagingOp::PrefetchDiskToHost { .. }))
            .count();
        let dma_ops = plan
            .paging_schedule
            .iter()
            .filter(|op| matches!(op, PagingOp::DmaHostToDevice { .. }))
            .count();
        assert!(prefetch_ops > 0);
        assert_eq!(prefetch_ops, dma_ops);

        // Disk offload allocation record
        let disk_alloc = plan.disk_offload_allocation.as_ref().unwrap();
        assert!(disk_alloc.allocated_bytes > 0);
        assert!(disk_alloc.pages_count > 0);
        assert!(disk_alloc.remaining_disk_bytes > 0);
    }

    #[test]
    fn test_auto_fit_multi_gpu_distribution() {
        // Multi-GPU: GPU 0 with 6 GiB free, GPU 1 with 8 GiB free
        // Total usable VRAM ~ 12 GiB.
        // SDXL (~6.6 GiB) should be distributed across GPU 0 and GPU 1 without hitting Host RAM
        let devices = create_test_devices(&[6, 8]);
        let host = HostRamSpec::new(32 * 1024 * 1024 * 1024, 20 * 1024 * 1024 * 1024);
        let pipeline = DiffusionPipelineSpec::sdxl_pipeline();

        let plan = AutoFitEngine::plan_auto_fit(&pipeline, &devices, &host, None)
            .expect("Multi-GPU AutoFit should succeed");

        assert!(plan.is_pure_vram());
        assert_eq!(plan.gpu_vram_allocations.len(), 2);
        for d in &plan.gpu_vram_allocations {
            assert_eq!(d.safety_reserve_bytes, MANDATORY_SAFETY_RESERVE_BYTES);
            assert!(!d.is_oom);
        }
    }

    #[test]
    fn test_auto_fit_unified_memory_does_not_double_count_host_ram() {
        // 32 GiB Apple Silicon unified memory: 24 GiB Metal free + 24 GiB OS free share ONE pool.
        // FLUX.1 (~33 GiB weights) MUST NOT fit in VRAM + Host RAM; without disk offload it must error,
        // and with disk offload it must spill directly to Disk with 0 Host RAM allocation.
        let devices = vec![
            GpuDevice::new(0, "Apple M4 Max", 32 << 30, 24 << 30).with_unified_memory(true),
        ];
        let host = HostRamSpec::new(32 << 30, 24 << 30);
        let pipeline = DiffusionPipelineSpec::flux_pipeline();

        let err = AutoFitEngine::plan_auto_fit(&pipeline, &devices, &host, None);
        assert!(
            matches!(err, Err(AutoFitError::AllTiersExhausted { .. })),
            "Unified-memory host must not double-count VRAM + Host RAM to fit 33 GiB on a 32 GiB Mac"
        );

        let disk = DiskOffloadSpec::new("/tmp/zigma_unified_offload", 100 << 30);
        let plan = AutoFitEngine::plan_auto_fit(&pipeline, &devices, &host, Some(&disk))
            .expect("Unified-memory host with disk offload should succeed");
        assert_eq!(plan.total_host_ram_allocated_bytes, 0);
        assert!(plan.requires_disk_paging());
        // Disk-offloaded VAE (num_layers == 0, non_layer_bytes > 0) must be included in paging_schedule
        assert!(
            plan.paging_schedule.iter().any(|op| matches!(
                op,
                PagingOp::PrefetchDiskToHost {
                    component: PipelineComponentType::Vae,
                    ..
                }
            )),
            "Disk-offloaded VAE must emit paging ops"
        );
    }

    #[test]
    fn test_auto_fit_preserves_nonzero_device_ids() {
        let devices = vec![
            GpuDevice::new(2, "Secondary-GPU-A", 8 << 30, 6 << 30),
            GpuDevice::new(5, "Secondary-GPU-B", 10 << 30, 8 << 30),
        ];
        let host = HostRamSpec::new(32 << 30, 20 << 30);
        let pipeline = DiffusionPipelineSpec::sdxl_pipeline();
        let plan = AutoFitEngine::plan_auto_fit(&pipeline, &devices, &host, None)
            .expect("non-zero device IDs should plan cleanly");
        for comp in &plan.components {
            for &dev_id in comp.vram_allocated_bytes.keys() {
                assert!(
                    dev_id == 2 || dev_id == 5,
                    "expected real device_id (2 or 5), got {dev_id}"
                );
            }
        }
    }
}
