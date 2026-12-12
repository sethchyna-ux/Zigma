pub mod codec;
pub mod coordinator;
pub mod diffusion_worker;
pub mod service;
pub mod stage_worker;
pub mod vlm;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_transport;

pub use crate::zgeneration::distributed_training_service_server::DistributedTrainingServiceServer;
pub use codec::{
    decode_snapshot, encode_snapshot, int8_block_wire_byte_len, pack_f32_le_bytes,
    pack_f32_to_bf16_bytes, pack_f32_to_fp16_bytes, pack_f32_to_int8_block_bytes, pack_weights_bin,
    unpack_bf16_bytes_to_f32, unpack_f32_le_bytes, unpack_fp16_bytes_to_f32,
    unpack_int8_block_bytes_to_f32, unpack_weights_bin, ChunkedBlobAssembler, FP16_MAX_FINITE,
    IMAGE_LORA_STREAM_CHUNK_BYTES, INT8_WIRE_BLOCK_SIZE,
};
pub use coordinator::DistributedCoordinatorClient;
pub use diffusion_worker::{DiffusionBackend, DiffusionWorkerSession};
pub use service::DistributedTrainingWorkerService;
pub use stage_worker::{DistributedStageWorker, PreparedPipelineGradients};
pub use vlm::{
    distributed_vision_eval_loss, distributed_vision_train_step_accumulated,
    distributed_vision_train_step_resident, DistributedVlmStepConfig, DistributedVlmStepOutcome,
};

use serde::{Deserialize, Serialize};
use std::path::{Component, Path, PathBuf};
use thiserror::Error;
use tonic::Status;

/// Errors encountered in heterogeneous distributed cluster orchestration.
#[derive(Debug, Error)]
pub enum DistributedError {
    #[error("gRPC transport error: {0}")]
    Transport(#[from] tonic::transport::Error),

    #[error("gRPC status error: {0}")]
    Status(#[from] Status),

    #[error("JSON serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("Session protocol error: {0}")]
    Session(String),

    #[error("Worker compute error: {0}")]
    Worker(String),

    #[error("Non-finite worker training state: {0}")]
    NonFinite(String),
}

/// Converts a coordinator-local model path into a portable worker asset
/// reference when it lives below a conventional workspace directory.
///
/// Remote workers must never be asked to open an arbitrary path from the
/// coordinator host. Keeping the logical `models/...`, `checkpoints/...`, or
/// `data/...` suffix lets the worker resolve the asset inside its own
/// allowlisted roots. Unknown paths are left unchanged so the worker can
/// return a precise allowlist error rather than silently selecting another
/// file.
pub fn logical_worker_asset_reference(path: &Path) -> String {
    if !path.is_absolute() {
        return path.display().to_string();
    }

    let components: Vec<Component<'_>> = path.components().collect();
    for marker in ["models", "checkpoints", "data"] {
        if let Some(index) = components.iter().position(|component| {
            matches!(component, Component::Normal(value) if value.to_str() == Some(marker))
        }) {
            let mut logical = PathBuf::from(marker);
            for component in components.iter().skip(index + 1) {
                if let Component::Normal(value) = component {
                    logical.push(value);
                }
            }
            if logical != PathBuf::from(marker) {
                return logical.display().to_string();
            }
        }
    }

    path.display().to_string()
}

/// Recognized hardware compute backend acceleration types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ComputeBackendKind {
    /// Apple Silicon Metal via Burn-WGPU / Metal Shading Language
    AppleSiliconMetal,
    /// Planning-only CUDA target classification; actual execution reports its selected backend.
    NvidiaCudaPtx,
    /// Portable Vulkan SPIR-V compute pipeline
    VulkanSpirv,
    /// Host CPU fallback with AVX-512 / NEON vectorization
    CpuVectorized,
}

/// Node hardware profile describing device compute and memory resources.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeHardwareProfile {
    pub node_id: String,
    pub hostname: String,
    pub os: String,
    pub backend: ComputeBackendKind,
    pub vram_bytes: u64,
    pub host_ram_bytes: u64,
    pub estimated_tflops: f32,
}

impl NodeHardwareProfile {
    /// Standard profile for an Apple Silicon Mac workstation.
    pub fn mac_apple_silicon(node_id: impl Into<String>, unified_ram_gib: u64) -> Self {
        Self {
            node_id: node_id.into(),
            hostname: "mac-studio.local".into(),
            os: "macOS".into(),
            backend: ComputeBackendKind::AppleSiliconMetal,
            vram_bytes: unified_ram_gib * 1024 * 1024 * 1024,
            host_ram_bytes: unified_ram_gib * 1024 * 1024 * 1024,
            estimated_tflops: 16.0,
        }
    }

    /// Standard profile for an Arch Linux NVIDIA machine.
    pub fn arch_linux_nvidia(node_id: impl Into<String>, vram_gib: u64) -> Self {
        Self {
            node_id: node_id.into(),
            hostname: "arch-rig.internal".into(),
            os: "Arch Linux".into(),
            backend: ComputeBackendKind::NvidiaCudaPtx,
            vram_bytes: vram_gib * 1024 * 1024 * 1024,
            host_ram_bytes: 64 * 1024 * 1024 * 1024,
            estimated_tflops: 35.0,
        }
    }
}

/// Operational role assigned to a node in the distributed training cluster.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrainingNodeRole {
    /// Coordinator: Manages DataLoader, Tokenizer, Checkpoints, and Stage 1 Transformer layers
    MacCoordinator {
        stage_layers: std::ops::Range<usize>,
    },
    /// Compute Worker: Manages Stage 2 Transformer layers, LM Head, and Cross-Entropy Loss
    ArchComputeWorker {
        stage_layers: std::ops::Range<usize>,
    },
}

/// Specification for heterogeneous distributed training across Mac and Arch Linux.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistributedTrainingSpec {
    pub coordinator: NodeHardwareProfile,
    pub worker: NodeHardwareProfile,
    pub total_layers: usize,
    pub stage_split_layer: usize,
    pub grpc_transport_addr: String,
}

impl DistributedTrainingSpec {
    /// Formulates an optimal heterogeneous pipeline split based on FLOPS and memory ratios.
    pub fn new_mac_and_arch_nvidia(
        mac_node: NodeHardwareProfile,
        arch_node: NodeHardwareProfile,
        total_layers: usize,
        grpc_addr: impl Into<String>,
    ) -> Self {
        // Distribute layers proportionally based on estimated TFLOPS
        let total_flops = mac_node.estimated_tflops + arch_node.estimated_tflops;
        let mac_fraction = mac_node.estimated_tflops / total_flops;
        let split_layer = ((total_layers as f32) * mac_fraction).round().max(1.0) as usize;

        Self {
            coordinator: mac_node,
            worker: arch_node,
            total_layers,
            stage_split_layer: split_layer,
            grpc_transport_addr: grpc_addr.into(),
        }
    }

    /// Returns the pipeline stages allocated to the Mac coordinator.
    pub fn mac_role(&self) -> TrainingNodeRole {
        TrainingNodeRole::MacCoordinator {
            stage_layers: 0..self.stage_split_layer,
        }
    }

    /// Returns the pipeline stages allocated to the Arch Linux worker.
    pub fn arch_role(&self) -> TrainingNodeRole {
        TrainingNodeRole::ArchComputeWorker {
            stage_layers: self.stage_split_layer..self.total_layers,
        }
    }
}

pub const DEFAULT_GRPC_MAX_MESSAGE_BYTES: usize = 2000 * 1024 * 1024;
pub const MAX_GRPC_MESSAGE_BYTES: usize = 2000 * 1024 * 1024;

pub fn configured_grpc_max_message_bytes() -> usize {
    let mib = std::env::var("ZIGMA_RPC_MAX_MESSAGE_MIB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_GRPC_MAX_MESSAGE_BYTES / (1024 * 1024));
    mib.clamp(1, MAX_GRPC_MESSAGE_BYTES / (1024 * 1024)) * 1024 * 1024
}

/// Hardware capability summary advertised by a remote worker during handshake.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerHardwareCapability {
    pub gpu_arch: String,
    pub supports_native_bf16: bool,
    pub vram_bytes: u64,
}

impl Default for WorkerHardwareCapability {
    fn default() -> Self {
        Self {
            gpu_arch: "cpu".into(),
            supports_native_bf16: true,
            vram_bytes: 0,
        }
    }
}

impl WorkerHardwareCapability {
    /// Returns true if the worker is an NVIDIA Pascal GPU (`sm_60`/`sm_61`) or lacks native BF16.
    pub fn is_pascal_or_no_bf16(&self) -> bool {
        let arch = self.gpu_arch.trim().to_ascii_lowercase();
        !self.supports_native_bf16
            || arch.starts_with("sm_6")
            || arch.starts_with("6.")
            || arch.contains("pascal")
            || arch.contains("gtx 10")
    }

    /// Returns true when the worker targets CUDA with `< 12 GiB` VRAM (e.g. 8 GB GTX 1070).
    pub fn is_constrained_cuda_pascal(&self) -> bool {
        let arch = self.gpu_arch.trim().to_ascii_lowercase();
        let is_cuda = arch.starts_with("sm_")
            || arch.contains("cuda")
            || arch.contains("pascal")
            || arch.contains("gtx");
        let under_12_gib = self.vram_bytes > 0 && self.vram_bytes < 12 * 1024 * 1024 * 1024;
        self.is_pascal_or_no_bf16() && (is_cuda || under_12_gib) || (is_cuda && under_12_gib)
    }
}

/// Detects the local worker GPU architecture and BF16 support (respecting `ZIGMA_WORKER_GPU_ARCH`
/// and `ZIGMA_WORKER_VRAM_MIB` overrides when configured).
pub fn detect_local_worker_capability() -> WorkerHardwareCapability {
    let env_arch = std::env::var("ZIGMA_WORKER_GPU_ARCH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let env_vram = std::env::var("ZIGMA_WORKER_VRAM_MIB")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|mib| mib.saturating_mul(1024 * 1024));

    if let Some(arch) = env_arch {
        let lower = arch.to_ascii_lowercase();
        let supports_bf16 = !(lower.starts_with("sm_6")
            || lower.starts_with("sm_7")
            || lower.starts_with("6.")
            || lower.starts_with("7.")
            || lower.contains("pascal")
            || lower.contains("gtx 10"));
        return WorkerHardwareCapability {
            gpu_arch: arch,
            supports_native_bf16: supports_bf16,
            vram_bytes: env_vram.unwrap_or(0),
        };
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(output) = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=compute_cap,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .output()
        {
            if output.status.success() {
                let text = String::from_utf8_lossy(&output.stdout);
                if let Some(line) = text.lines().next() {
                    let mut parts = line.split(',').map(str::trim);
                    let cc = parts.next().unwrap_or("");
                    let vram_mib = parts
                        .next()
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(0);
                    if !cc.is_empty() {
                        let major = cc
                            .split('.')
                            .next()
                            .and_then(|m| m.parse::<u32>().ok())
                            .unwrap_or(0);
                        let minor = cc
                            .split('.')
                            .nth(1)
                            .and_then(|m| m.parse::<u32>().ok())
                            .unwrap_or(0);
                        return WorkerHardwareCapability {
                            gpu_arch: format!("sm_{major}{minor}"),
                            supports_native_bf16: major >= 8,
                            vram_bytes: env_vram.unwrap_or_else(|| vram_mib * 1024 * 1024),
                        };
                    }
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        let detected_vram = env_vram.unwrap_or_else(|| {
            use objc2_metal::MTLDevice as _;
            objc2_metal::MTLCreateSystemDefaultDevice()
                .map(|dev| dev.recommendedMaxWorkingSetSize())
                .filter(|&bytes| bytes > 0)
                .unwrap_or_else(|| {
                    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
                    let total_pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
                    if page_size > 0 && total_pages > 0 {
                        let total = (page_size as u64).saturating_mul(total_pages as u64);
                        // Apple Silicon Metal working-set budget is ~75% of unified memory.
                        total.saturating_mul(3) / 4
                    } else {
                        0
                    }
                })
        });
        return WorkerHardwareCapability {
            gpu_arch: "metal".into(),
            supports_native_bf16: true,
            vram_bytes: detected_vram,
        };
    }

    #[allow(unreachable_code)]
    WorkerHardwareCapability {
        gpu_arch: "cpu".into(),
        supports_native_bf16: true,
        vram_bytes: env_vram.unwrap_or(0),
    }
}

/// Negotiates the pipeline boundary wire dtype with the worker's hardware capability.
/// Pascal (`sm_61`) and non-BF16 workers automatically fall back from `BF16` to `FP16` with a warning.
pub fn negotiate_wire_dtype(
    requested: crate::zgeneration::TensorWireDtype,
    cap: &WorkerHardwareCapability,
) -> (crate::zgeneration::TensorWireDtype, Option<String>) {
    use crate::zgeneration::TensorWireDtype;
    if requested == TensorWireDtype::TensorWireBf16Le && cap.is_pascal_or_no_bf16() {
        let warning = format!(
            "Worker '{}' lacks native BF16 support (supports_native_bf16={}); auto-falling back boundary wire dtype from bf16 to fp16 (upcast to F32 for compute)",
            cap.gpu_arch, cap.supports_native_bf16
        );
        tracing::warn!("{warning}");
        (TensorWireDtype::TensorWireFp16Le, Some(warning))
    } else {
        (requested, None)
    }
}

/// Parses `--boundary-dtype` strings (`f32`, `fp16`, `bf16`, `int8`).
pub fn parse_boundary_dtype(raw: &str) -> Result<crate::zgeneration::TensorWireDtype, String> {
    use crate::zgeneration::TensorWireDtype;
    match raw.trim().to_ascii_lowercase().as_str() {
        "f32" | "fp32" => Ok(TensorWireDtype::TensorWireF32Le),
        "fp16" | "f16" => Ok(TensorWireDtype::TensorWireFp16Le),
        "bf16" => Ok(TensorWireDtype::TensorWireBf16Le),
        "int8" | "q8" => Ok(TensorWireDtype::TensorWireInt8BlockLe),
        other => Err(format!(
            "Unsupported boundary dtype '{other}'; expected f32, fp16, bf16, or int8"
        )),
    }
}

/// Returns the canonical CLI/UI label for a wire dtype.
pub fn boundary_dtype_label(dtype: crate::zgeneration::TensorWireDtype) -> &'static str {
    use crate::zgeneration::TensorWireDtype;
    match dtype {
        TensorWireDtype::TensorWireF32Le => "f32",
        TensorWireDtype::TensorWireBf16Le => "bf16",
        TensorWireDtype::TensorWireFp16Le => "fp16",
        TensorWireDtype::TensorWireInt8BlockLe => "int8",
    }
}

/// Enforces the Pascal `< 12 GiB` CUDA SDXL LoRA safety gate unless `allow_cuda_sdxl` is set.
pub fn validate_remote_sdxl_policy(
    is_sdxl: bool,
    allow_cuda_sdxl: bool,
    cap: &WorkerHardwareCapability,
) -> Result<(), String> {
    if is_sdxl && !allow_cuda_sdxl && cap.is_constrained_cuda_pascal() {
        return Err(format!(
            "Refusing remote SDXL LoRA training on constrained Pascal/CUDA worker '{}' ({:.1} GiB VRAM); pass --allow-cuda-sdxl to override",
            cap.gpu_arch,
            cap.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        ));
    }
    Ok(())
}
