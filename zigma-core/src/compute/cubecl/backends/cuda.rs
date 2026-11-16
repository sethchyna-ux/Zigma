use crate::compute::cubecl::ir::*;
use serde::{Deserialize, Serialize};

/// Supported NVIDIA GPU Streaming Multiprocessor (SM) Compute Architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SmArchitecture {
    Sm75, // Turing (RTX 2080, T4)
    Sm80, // Ampere Data Center (A100)
    Sm86, // Ampere Consumer (RTX 3090, RTX 3080)
    Sm89, // Ada Lovelace (RTX 4090, L40)
    Sm90, // Hopper (H100)
}

impl SmArchitecture {
    pub fn ptx_target_str(&self) -> &'static str {
        match self {
            Self::Sm75 => "sm_75",
            Self::Sm80 => "sm_80",
            Self::Sm86 => "sm_86",
            Self::Sm89 => "sm_89",
            Self::Sm90 => "sm_90",
        }
    }
}

/// Target configuration for CUDA PTX code generation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CudaPtxTarget {
    pub sm_arch: SmArchitecture,
    pub ptx_major: u32,
    pub ptx_minor: u32,
    pub address_bits: u32,
}

impl Default for CudaPtxTarget {
    fn default() -> Self {
        Self {
            sm_arch: SmArchitecture::Sm80,
            ptx_major: 8,
            ptx_minor: 0,
            address_bits: 64,
        }
    }
}

impl CudaPtxTarget {
    pub fn sm_80() -> Self {
        Self::default()
    }

    pub fn sm_89() -> Self {
        Self {
            sm_arch: SmArchitecture::Sm89,
            ptx_major: 8,
            ptx_minor: 1,
            address_bits: 64,
        }
    }

    pub fn sm_90() -> Self {
        Self {
            sm_arch: SmArchitecture::Sm90,
            ptx_major: 8,
            ptx_minor: 2,
            address_bits: 64,
        }
    }
}

/// CUDA PTX Backend Code Generator.
#[derive(Debug, Clone, Default)]
pub struct CudaPtxBackend {
    pub target: CudaPtxTarget,
}

impl CudaPtxBackend {
    pub fn new(target: CudaPtxTarget) -> Self {
        Self { target }
    }

    pub fn compile_ptx(&self, _ir: &KernelIR) -> Result<String, String> {
        Err("Direct PTX is unsupported; use the validated WGSL compiler".into())
    }
}
