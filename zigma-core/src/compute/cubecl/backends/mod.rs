pub mod cuda;
pub mod vulkan;

pub use cuda::{CudaPtxBackend, CudaPtxTarget, SmArchitecture};
pub use vulkan::{VulkanApiVersion, VulkanSpirvBackend, VulkanSpirvTarget};

use crate::compute::cubecl::ir::KernelIR;
use crate::compute::cubecl::pipeline::{CompiledKernel, CubeError};

/// Polymorphic GPU Target Architecture definition.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum CubeTarget {
    CudaPtx(CudaPtxTarget),
    VulkanSpirv(VulkanSpirvTarget),
}

/// Abstract polymorphic backend interface for GPU kernel code compilation.
pub trait CubeBackend: Send + Sync {
    /// Friendly target backend display name.
    fn name(&self) -> &'static str;

    /// Target architecture configuration.
    fn target(&self) -> CubeTarget;

    /// Compile a dynamic KernelIR into a target-specialized CompiledKernel.
    fn compile(&self, ir: &KernelIR) -> Result<CompiledKernel, CubeError>;
}

impl CubeBackend for CudaPtxBackend {
    fn name(&self) -> &'static str {
        "CUDA PTX"
    }

    fn target(&self) -> CubeTarget {
        CubeTarget::CudaPtx(self.target.clone())
    }

    fn compile(&self, ir: &KernelIR) -> Result<CompiledKernel, CubeError> {
        let ptx_src = self
            .compile_ptx(ir)
            .map_err(|e| CubeError::CompilationFailed(format!("CUDA PTX: {}", e)))?;

        Ok(CompiledKernel {
            name: ir.name.clone(),
            target: self.target(),
            ptx_source: Some(ptx_src),
            spirv_binary: None,
            spirv_text: None,
            vector_width: ir
                .inputs
                .first()
                .map(|a| a.vector_width)
                .unwrap_or_default(),
            workgroup_size: ir.local_workgroup_size,
            shared_memory_bytes: ir.shared_memory_bytes,
        })
    }
}

impl CubeBackend for VulkanSpirvBackend {
    fn name(&self) -> &'static str {
        "Vulkan SPIR-V"
    }

    fn target(&self) -> CubeTarget {
        CubeTarget::VulkanSpirv(self.target.clone())
    }

    fn compile(&self, ir: &KernelIR) -> Result<CompiledKernel, CubeError> {
        let words = self
            .compile_binary(ir)
            .map_err(CubeError::CompilationFailed)?;
        let text = self
            .compile_textual(ir)
            .map_err(|e| CubeError::CompilationFailed(format!("Vulkan SPIR-V: {}", e)))?;

        Ok(CompiledKernel {
            name: ir.name.clone(),
            target: self.target(),
            ptx_source: None,
            spirv_binary: Some(words),
            spirv_text: Some(text),
            vector_width: ir
                .inputs
                .first()
                .map(|a| a.vector_width)
                .unwrap_or_default(),
            workgroup_size: ir.local_workgroup_size,
            shared_memory_bytes: ir.shared_memory_bytes,
        })
    }
}
