use super::backends::{
    CubeBackend, CubeTarget, CudaPtxBackend, CudaPtxTarget, VulkanSpirvBackend, VulkanSpirvTarget,
};
use super::comptime::ComptimeSpecializer;
use super::ir::{KernelIR, VectorWidth};
use super::vectorization::AutoVectorizer;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CubeError {
    #[error("cube compilation failed: {0}")]
    CompilationFailed(String),

    #[error("kernel cache lock poisoned")]
    CachePoisoned,

    #[error("invalid launch configuration: {0}")]
    InvalidLaunchConfig(String),

    #[error("target backend error: {0}")]
    BackendError(String),
}

/// Compiled polymorphic GPU kernel artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledKernel {
    pub name: String,
    pub target: CubeTarget,
    pub ptx_source: Option<String>,
    pub spirv_binary: Option<Vec<u32>>,
    pub spirv_text: Option<String>,
    pub vector_width: VectorWidth,
    pub workgroup_size: [u32; 3],
    pub shared_memory_bytes: usize,
}

impl CompiledKernel {
    pub fn is_cuda(&self) -> bool {
        matches!(self.target, CubeTarget::CudaPtx(_))
    }

    pub fn is_vulkan(&self) -> bool {
        matches!(self.target, CubeTarget::VulkanSpirv(_))
    }

    pub fn ptx_source(&self) -> Option<&str> {
        self.ptx_source.as_deref()
    }

    pub fn spirv_binary(&self) -> Option<&[u32]> {
        self.spirv_binary.as_deref()
    }

    pub fn spirv_text(&self) -> Option<&str> {
        self.spirv_text.as_deref()
    }

    /// Calculate deterministic content hash for JIT caching and verification.
    pub fn content_hash(&self) -> String {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut hasher = DefaultHasher::new();
        self.name.hash(&mut hasher);
        self.workgroup_size.hash(&mut hasher);
        self.shared_memory_bytes.hash(&mut hasher);
        (self.vector_width as usize).hash(&mut hasher);
        if let Some(ref ptx) = self.ptx_source {
            ptx.hash(&mut hasher);
        }
        if let Some(ref spv) = self.spirv_binary {
            spv.hash(&mut hasher);
        }
        format!("{:016x}", hasher.finish())
    }
}

/// JIT compilation cache key based on kernel name, backend target, vector width, and comptime parameters.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KernelCacheKey {
    pub name: String,
    pub target: CubeTarget,
    pub vector_width: VectorWidth,
    pub workgroup_size: [u32; 3],
    pub comptime_signature: String,
}

/// In-memory thread-safe JIT kernel compilation cache.
#[derive(Debug, Default)]
pub struct KernelCache {
    entries: RwLock<HashMap<KernelCacheKey, Arc<CompiledKernel>>>,
}

impl KernelCache {
    pub fn new() -> Self {
        Self {
            entries: RwLock::new(HashMap::new()),
        }
    }

    pub fn get(&self, key: &KernelCacheKey) -> Option<Arc<CompiledKernel>> {
        let guard = self.entries.read().ok()?;
        guard.get(key).cloned()
    }

    pub fn insert(&self, key: KernelCacheKey, kernel: Arc<CompiledKernel>) {
        if let Ok(mut guard) = self.entries.write() {
            guard.insert(key, kernel);
        }
    }

    pub fn len(&self) -> usize {
        self.entries.read().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Execution launch configuration for dispatching GPU compute kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchConfig {
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub shared_memory_bytes: usize,
}

impl LaunchConfig {
    pub fn new_1d(grid_x: u32, block_x: u32) -> Self {
        Self {
            grid_dim: [grid_x, 1, 1],
            block_dim: [block_x, 1, 1],
            shared_memory_bytes: 0,
        }
    }

    pub fn new_2d(grid: [u32; 2], block: [u32; 2]) -> Self {
        Self {
            grid_dim: [grid[0], grid[1], 1],
            block_dim: [block[0], block[1], 1],
            shared_memory_bytes: 0,
        }
    }

    pub fn with_shared_memory(mut self, bytes: usize) -> Self {
        self.shared_memory_bytes = bytes;
        self
    }
}

/// Verification receipt for a launched/dispatched GPU kernel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaunchReceipt {
    pub kernel_name: String,
    pub target: CubeTarget,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub vector_width: VectorWidth,
    pub shared_memory_bytes: usize,
    pub kernel_hash: String,
    pub verified: bool,
}

/// High-Performance CubeCL Polymorphic GPU Compute Pipeline.
pub struct CubeComputePipeline {
    backend: Box<dyn CubeBackend>,
    cache: Arc<KernelCache>,
    specializer: ComptimeSpecializer,
    vectorizer: AutoVectorizer,
}

impl CubeComputePipeline {
    pub fn new(backend: Box<dyn CubeBackend>) -> Self {
        Self {
            backend,
            cache: Arc::new(KernelCache::new()),
            specializer: ComptimeSpecializer::new(),
            vectorizer: AutoVectorizer::new(),
        }
    }

    pub fn cuda_default() -> Self {
        Self::new(Box::new(CudaPtxBackend::default()))
    }

    pub fn cuda_with_target(target: CudaPtxTarget) -> Self {
        Self::new(Box::new(CudaPtxBackend::new(target)))
    }

    pub fn vulkan_default() -> Self {
        Self::new(Box::new(VulkanSpirvBackend::default()))
    }

    pub fn vulkan_with_target(target: VulkanSpirvTarget) -> Self {
        Self::new(Box::new(VulkanSpirvBackend::new(target)))
    }

    pub fn cache(&self) -> &Arc<KernelCache> {
        &self.cache
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend.name()
    }

    pub fn target(&self) -> CubeTarget {
        self.backend.target()
    }

    /// Compile a dynamic KernelIR using active comptime specialization and automatic vectorization.
    pub fn compile_with_vectorization(
        &self,
        ir: &KernelIR,
        vector_width: VectorWidth,
    ) -> Result<CompiledKernel, CubeError> {
        // Step 1: Comptime specialization (constant folding, loop unrolling, branch pruning)
        let specialized_ir = self.specializer.specialize(ir.clone());

        // Step 2: Automatic vectorization transformation
        let vectorized_ir = self.vectorizer.vectorize(specialized_ir, vector_width);

        // Step 3: Backend compilation
        self.backend.compile(&vectorized_ir)
    }

    /// Compile and cache the kernel in the JIT cache.
    pub fn compile(&self, ir: &KernelIR) -> Result<Arc<CompiledKernel>, CubeError> {
        let vec_width = ir
            .inputs
            .first()
            .map(|a| a.vector_width)
            .unwrap_or(VectorWidth::Scalar);
        let cache_key = KernelCacheKey {
            name: ir.name.clone(),
            target: self.backend.target(),
            vector_width: vec_width,
            workgroup_size: ir.local_workgroup_size,
            comptime_signature: format!("{:?}", ir.comptime_metadata),
        };

        if let Some(cached) = self.cache.get(&cache_key) {
            return Ok(cached);
        }

        let compiled = self.compile_with_vectorization(ir, vec_width)?;
        let arc_compiled = Arc::new(compiled);
        self.cache.insert(cache_key, Arc::clone(&arc_compiled));

        Ok(arc_compiled)
    }

    /// Polymorphically compile a single KernelIR to BOTH CUDA PTX and Vulkan SPIR-V.
    pub fn compile_polymorphic(
        ir: &KernelIR,
        vector_width: VectorWidth,
    ) -> Result<(CompiledKernel, CompiledKernel), CubeError> {
        let cuda_pipeline = Self::cuda_default();
        let vulkan_pipeline = Self::vulkan_default();

        let cuda_kernel = cuda_pipeline.compile_with_vectorization(ir, vector_width)?;
        let vulkan_kernel = vulkan_pipeline.compile_with_vectorization(ir, vector_width)?;

        Ok((cuda_kernel, vulkan_kernel))
    }

    /// Verify launch parameters and dispatch the compiled kernel.
    pub fn launch(
        &self,
        kernel: &CompiledKernel,
        config: &LaunchConfig,
    ) -> Result<LaunchReceipt, CubeError> {
        let _ = (kernel, config);
        Err(CubeError::BackendError(
            "Legacy launch is unsupported; compile WGSL and execute with bound buffers".into(),
        ))
    }
}
