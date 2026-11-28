pub mod codec;
pub mod coordinator;
pub mod diffusion_worker;
pub mod service;
pub mod stage_worker;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_transport;

pub use crate::zgeneration::distributed_training_service_server::DistributedTrainingServiceServer;
pub use codec::{
    decode_snapshot, encode_snapshot, pack_f32_le_bytes, pack_f32_to_bf16_bytes, pack_weights_bin,
    unpack_bf16_bytes_to_f32, unpack_f32_le_bytes, unpack_weights_bin,
};
pub use coordinator::DistributedCoordinatorClient;
pub use diffusion_worker::{DiffusionBackend, DiffusionWorkerSession};
pub use service::DistributedTrainingWorkerService;
pub use stage_worker::{DistributedStageWorker, PreparedPipelineGradients};

use serde::{Deserialize, Serialize};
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
