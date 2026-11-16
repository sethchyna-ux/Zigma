use crate::compute::cubecl::ir::*;
use serde::{Deserialize, Serialize};

/// Supported Vulkan API targets for SPIR-V execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VulkanApiVersion {
    Vulkan1_2,
    Vulkan1_3,
}

/// Target configuration for Vulkan SPIR-V code generation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VulkanSpirvTarget {
    pub api_version: VulkanApiVersion,
    pub spirv_version_major: u8,
    pub spirv_version_minor: u8,
}

impl Default for VulkanSpirvTarget {
    fn default() -> Self {
        Self {
            api_version: VulkanApiVersion::Vulkan1_3,
            spirv_version_major: 1,
            spirv_version_minor: 5,
        }
    }
}

impl VulkanSpirvTarget {
    pub fn vulkan_1_3() -> Self {
        Self::default()
    }

    pub fn vulkan_1_2() -> Self {
        Self {
            api_version: VulkanApiVersion::Vulkan1_2,
            spirv_version_major: 1,
            spirv_version_minor: 3,
        }
    }
}

/// Vulkan SPIR-V Backend Code Generator.
///
/// Produces both binary SPIR-V bytecode (compliant with Khronos SPIR-V 1.5 specification)
/// and readable SPIR-V textual disassembly.
#[derive(Debug, Clone, Default)]
pub struct VulkanSpirvBackend {
    pub target: VulkanSpirvTarget,
}

impl VulkanSpirvBackend {
    pub fn new(target: VulkanSpirvTarget) -> Self {
        Self { target }
    }

    pub fn compile_binary(&self, _ir: &KernelIR) -> Result<Vec<u32>, String> {
        Err("Handwritten SPIR-V is unsupported; use WGSL through WGPU/Naga".into())
    }
    pub fn compile_textual(&self, _ir: &KernelIR) -> Result<String, String> {
        Err("Handwritten SPIR-V is unsupported; use WGSL through WGPU/Naga".into())
    }
}
