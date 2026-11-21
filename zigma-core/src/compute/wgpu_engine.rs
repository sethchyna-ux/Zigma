use crate::compute::cubecl::portable_kernels::{self, KernelKey};
use crate::compute::cubecl::wgsl::{self, CompiledWgsl};
use std::sync::Arc;
use thiserror::Error;
use wgpu::util::DeviceExt;

#[derive(Debug, Error)]
pub enum WgpuComputeError {
    #[error("failed to request suitable GPU adapter: {0}")]
    NoAdapter(String),

    #[error("failed to request GPU device: {0}")]
    DeviceRequest(String),

    #[error("GPU buffer mapping error: {0}")]
    BufferMapping(String),

    #[error("dimension mismatch: {0}")]
    DimensionMismatch(String),

    #[error("WGSL kernel compilation error: {0}")]
    KernelCompile(String),
}

/// Information about the active physical GPU adapter.
#[derive(Debug, Clone)]
pub struct GpuAdapterSummary {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub device_type: String,
    pub driver: String,
    pub backend: String,
}

/// Unified custom WGSL IR compute engine for hardware-accelerated tensor operations.
///
/// Compiles and caches Zigma IR kernels once (with Naga validation) and dispatches
/// directly to the GPU via Metal (macOS Apple Silicon) and Vulkan (Linux NVIDIA/AMD/Intel).
pub struct WgpuEngine {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub adapter_info: GpuAdapterSummary,
    pub(crate) custom_pipelines:
        std::sync::Mutex<std::collections::HashMap<String, Arc<wgpu::ComputePipeline>>>,
    pub(crate) compiled_kernels:
        std::sync::Mutex<std::collections::HashMap<KernelKey, Arc<CompiledWgsl>>>,
    pub(crate) keyed_pipelines:
        std::sync::Mutex<std::collections::HashMap<KernelKey, Arc<wgpu::ComputePipeline>>>,
    pub(crate) weight_buffers:
        std::sync::Mutex<std::collections::HashMap<(u64, u64, usize), Arc<wgpu::Buffer>>>,
    pub gemm_tile: u32,
    pub compare_kernels: bool,
}

impl WgpuEngine {
    pub async fn adapter_names() -> Vec<String> {
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env())
            .enumerate_adapters(wgpu::Backends::from_env().unwrap_or(wgpu::Backends::all()))
            .await
            .into_iter()
            .map(|a| a.get_info().name)
            .collect()
    }
    /// Initializes the WGPU compute engine targeting the highest performance GPU.
    pub async fn new() -> Result<Self, WgpuComputeError> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| WgpuComputeError::NoAdapter(e.to_string()))?;

        Self::from_adapter(instance, adapter).await
    }

    /// Initializes the engine using the adapter at the same index returned by
    /// [`Self::adapter_names`]. This makes the CLI's `--main-gpu` selection an
    /// actual device choice instead of an advisory flag.
    pub async fn new_with_adapter_index(index: usize) -> Result<Self, WgpuComputeError> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapters = instance
            .enumerate_adapters(wgpu::Backends::from_env().unwrap_or(wgpu::Backends::all()))
            .await;
        let adapter_count = adapters.len();
        let adapter = adapters.into_iter().nth(index).ok_or_else(|| {
            WgpuComputeError::NoAdapter(format!(
                "adapter index {index} is unavailable ({adapter_count} adapters found)"
            ))
        })?;
        Self::from_adapter(instance, adapter).await
    }

    async fn from_adapter(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
    ) -> Result<Self, WgpuComputeError> {
        let info = adapter.get_info();
        let adapter_summary = GpuAdapterSummary {
            name: info.name.clone(),
            vendor: info.vendor,
            device: info.device,
            device_type: format!("{:?}", info.device_type),
            driver: info.driver.clone(),
            backend: format!("{:?}", info.backend),
        };

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Zigma WGPU Compute Device"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
            .map_err(|e| WgpuComputeError::DeviceRequest(e.to_string()))?;

        let device = Arc::new(device);
        let queue = Arc::new(queue);

        let engine = Self {
            custom_pipelines: Default::default(),
            compiled_kernels: Default::default(),
            keyed_pipelines: Default::default(),
            weight_buffers: Default::default(),
            gemm_tile: 16,
            compare_kernels: false,
            instance,
            adapter,
            device,
            queue,
            adapter_info: adapter_summary,
        };
        // Pre-warm core IR kernels so the first inference pass pays zero Naga compile latency.
        engine.get_or_compile_kernel(KernelKey::RmsNorm)?;
        engine.get_or_compile_kernel(KernelKey::GemmTiled(16, 16))?;
        Ok(engine)
    }

    pub fn effective_gemm_tile(&self, requested: u32) -> u32 {
        let req = requested.max(1);
        let limits = self.device.limits();
        let invocs = u64::from(req) * u64::from(req);
        let shared = (req as usize) * (req as usize + 1) * 8;
        if req <= limits.max_compute_workgroup_size_x
            && req <= limits.max_compute_workgroup_size_y
            && invocs <= limits.max_compute_invocations_per_workgroup as u64
            && shared <= limits.max_compute_workgroup_storage_size as usize
        {
            req
        } else {
            16
        }
    }

    /// Compiles and caches the Naga-validated WGSL shader and its `ComputePipeline` for `key`.
    pub fn get_or_compile_kernel(
        &self,
        key: KernelKey,
    ) -> Result<(Arc<CompiledWgsl>, Arc<wgpu::ComputePipeline>), WgpuComputeError> {
        let cached_compiled = self
            .compiled_kernels
            .lock()
            .map_err(|_| WgpuComputeError::KernelCompile("compiled kernel cache poisoned".into()))?
            .get(&key)
            .cloned();
        let cached_pipe = self
            .keyed_pipelines
            .lock()
            .map_err(|_| WgpuComputeError::KernelCompile("pipeline cache poisoned".into()))?
            .get(&key)
            .cloned();
        if let (Some(c), Some(p)) = (cached_compiled, cached_pipe) {
            return Ok((c, p));
        }

        let ir = portable_kernels::build_ir_for_key(key);
        let compiled = Arc::new(
            wgsl::compile(&ir).map_err(|e| WgpuComputeError::KernelCompile(e.to_string()))?,
        );
        compiled
            .validate_limits(&self.device.limits())
            .map_err(|e| WgpuComputeError::KernelCompile(e.to_string()))?;

        let error_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Zigma unified WGSL IR"),
                source: wgpu::ShaderSource::Wgsl(compiled.source().into()),
            });
        let pipeline = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("Zigma unified WGSL pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            },
        ));
        if let Some(err) = futures::executor::block_on(error_scope.pop()) {
            return Err(WgpuComputeError::KernelCompile(format!(
                "WGPU validation failed compiling {key:?}: {err}"
            )));
        }

        if let Ok(mut guard) = self.compiled_kernels.lock() {
            guard.insert(key, Arc::clone(&compiled));
        }
        if let Ok(mut guard) = self.keyed_pipelines.lock() {
            guard.insert(key, Arc::clone(&pipeline));
        }
        Ok((compiled, pipeline))
    }

    pub(crate) fn fingerprint_bytes(data: &[u8]) -> (u64, u64) {
        let mut h1: u64 = 0x243f_6a88_85a3_08d3 ^ (data.len() as u64);
        let mut h2: u64 = 0x1319_8a2e_0370_7344 ^ (data.len() as u64).rotate_left(29);
        let (chunks, remainder) = data.as_chunks::<8>();
        for &chunk in chunks {
            let word = u64::from_le_bytes(chunk);
            h1 = h1.wrapping_add(word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h1 ^= h1 >> 30;
            h2 = (h2 ^ word).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h2 = h2.rotate_left(27).wrapping_add(0x94d0_49bb_1331_11eb);
        }
        let mut rem_word = 0u64;
        for (idx, &byte) in remainder.iter().enumerate() {
            rem_word |= u64::from(byte) << (idx * 8);
        }
        h1 ^= rem_word;
        h1 = (h1 ^ (h1 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h1 = (h1 ^ (h1 >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h1 ^= h1 >> 31;

        h2 = h2
            .wrapping_add(rem_word)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h2 = (h2 ^ (h2 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h2 ^= h2 >> 31;
        (h1, h2)
    }

    pub(crate) fn get_or_upload_storage_bytes(
        &self,
        data: &[u8],
        cacheable: bool,
    ) -> Arc<wgpu::Buffer> {
        if cacheable && data.len() >= 4096 {
            let (h1, h2) = Self::fingerprint_bytes(data);
            let key = (h1, h2, data.len());
            if let Ok(guard) = self.weight_buffers.lock() {
                if let Some(buf) = guard.get(&key) {
                    return Arc::clone(buf);
                }
            }
            let buf = Arc::new(
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("Cached Matrix B Weight Buffer"),
                        contents: data,
                        usage: wgpu::BufferUsages::STORAGE,
                    }),
            );
            if let Ok(mut guard) = self.weight_buffers.lock() {
                if guard.len() >= 512 {
                    guard.clear();
                }
                guard.insert(key, Arc::clone(&buf));
            }
            return buf;
        }
        Arc::new(
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Custom WGSL Input Buffer"),
                    contents: data,
                    usage: wgpu::BufferUsages::STORAGE,
                }),
        )
    }

    /// Forces the WGPU device to poll all completed command buffer submissions
    /// and reclaim deallocated VRAM pages immediately.
    pub fn flush_and_reclaim(&self) {
        if let Ok(mut cache) = self.weight_buffers.lock() {
            // Prevent unbounded growth if dynamic/mutated tensors are cached during training
            if cache.len() > 512 {
                cache.clear();
            }
        }
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Executes GEMM matrix multiplication: C = A * B on the GPU.
    ///
    /// - Matrix A: [M, K]
    /// - Matrix B: [K, N]
    /// - Matrix C: [M, N]
    pub async fn matmul(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>, WgpuComputeError> {
        if a.len() != m * k || b.len() != k * n {
            return Err(WgpuComputeError::DimensionMismatch(format!(
                "A len {} != {}*{} or B len {} != {}*{}",
                a.len(),
                m,
                k,
                b.len(),
                k,
                n
            )));
        }

        let tile = self.effective_gemm_tile(self.gemm_tile);
        let result = portable_kernels::gemm_tiled(self, a, b, m, k, n, tile, tile)
            .await
            .map_err(|e| WgpuComputeError::DimensionMismatch(e.to_string()))?;
        if self.compare_kernels {
            let mut reference = vec![0.0; m * n];
            for row in 0..m {
                for inner in 0..k {
                    let a_ri = a[row * k + inner];
                    let b_row = &b[inner * n..(inner + 1) * n];
                    let out_row = &mut reference[row * n..(row + 1) * n];
                    for (out, &b_val) in out_row.iter_mut().zip(b_row) {
                        *out += a_ri * b_val;
                    }
                }
            }
            if result
                .iter()
                .zip(&reference)
                .any(|(&x, &y)| !x.is_finite() || (x - y).abs() > 1e-4 + 1e-3 * y.abs())
            {
                return Err(WgpuComputeError::DimensionMismatch(
                    "custom GEMM failed CPU comparison".into(),
                ));
            }
        }
        Ok(result)
    }

    /// Executes RMSNorm normalization on the GPU using the unified IR kernel.
    pub async fn rmsnorm(
        &self,
        x: &[f32],
        gamma: &[f32],
        seq_len: usize,
        d_model: usize,
        eps: f32,
    ) -> Result<Vec<f32>, WgpuComputeError> {
        portable_kernels::rmsnorm(self, x, gamma, seq_len, d_model, eps)
            .await
            .map_err(|e| WgpuComputeError::DimensionMismatch(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    #[ignore = "requires a hardware WGPU adapter; run explicitly on Metal/Vulkan CI"]
    async fn test_wgpu_engine_matmul_execution() {
        let engine = WgpuEngine::new()
            .await
            .expect("hardware WGPU adapter required");

        println!(
            "Running on physical GPU: {} ({})",
            engine.adapter_info.name, engine.adapter_info.backend
        );

        // Matrix A: 2x3
        // [ 1.0, 2.0, 3.0 ]
        // [ 4.0, 5.0, 6.0 ]
        let a = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];

        // Matrix B: 3x2
        // [ 7.0,  8.0 ]
        // [ 9.0, 10.0 ]
        // [ 11.0, 12.0 ]
        let b = vec![7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];

        // Expected C: 2x2
        // [ 1*7 + 2*9 + 3*11,  1*8 + 2*10 + 3*12 ] = [ 58, 64 ]
        // [ 4*7 + 5*9 + 6*11,  4*8 + 5*10 + 6*12 ] = [ 139, 154 ]
        let c = engine
            .matmul(&a, &b, 2, 3, 2)
            .await
            .expect("GEMM execution failed");

        assert_eq!(c.len(), 4);
        assert!((c[0] - 58.0).abs() < 1e-4, "c[0] was {}", c[0]);
        assert!((c[1] - 64.0).abs() < 1e-4, "c[1] was {}", c[1]);
        assert!((c[2] - 139.0).abs() < 1e-4, "c[2] was {}", c[2]);
        assert!((c[3] - 154.0).abs() < 1e-4, "c[3] was {}", c[3]);
    }

    #[tokio::test]
    #[ignore = "requires a hardware WGPU adapter; run explicitly on Metal/Vulkan CI"]
    async fn test_wgpu_engine_rmsnorm_execution() {
        let engine = WgpuEngine::new()
            .await
            .expect("hardware WGPU adapter required");

        let x = vec![1.0f32, 2.0, 3.0, 4.0];
        let gamma = vec![1.0f32, 1.0, 1.0, 1.0];
        let d_model = 4;
        let seq_len = 1;
        let eps = 1e-5f32;

        let out = engine
            .rmsnorm(&x, &gamma, seq_len, d_model, eps)
            .await
            .expect("RMSNorm failed");
        assert_eq!(out.len(), 4);

        // Ground truth: mean(x^2) = (1 + 4 + 9 + 16) / 4 = 30 / 4 = 7.5
        // rms = 1 / sqrt(7.5 + 1e-5) = 1 / 2.7386127 = 0.365148
        let expected_0 = 1.0 * (1.0 / (7.5f32 + eps).sqrt());
        assert!(
            (out[0] - expected_0).abs() < 1e-3,
            "out[0] was {}, expected {}",
            out[0],
            expected_0
        );
    }

    #[test]
    fn validate_limits_rejects_oversized_workgroup_on_downlevel_adapter() {
        let downlevel = wgpu::Limits::downlevel_defaults();
        let compiled_32 = wgsl::compile(&portable_kernels::build_ir_for_key(
            KernelKey::FlashAttentionScore(16, 32),
        ))
        .unwrap();
        let err = compiled_32
            .validate_limits(&downlevel)
            .expect_err("32x32 (1024 invocations) must exceed downlevel limit of 256");
        assert!(err
            .to_string()
            .contains("max_compute_invocations_per_workgroup"));

        let compiled_16 = wgsl::compile(&portable_kernels::build_ir_for_key(
            KernelKey::FlashAttentionScore(16, 16),
        ))
        .unwrap();
        compiled_16.validate_limits(&downlevel).unwrap();
    }

    #[test]
    fn validate_limits_rejects_excessive_shared_memory_and_storage_bindings() {
        let gemm = wgsl::compile(&portable_kernels::build_ir_for_key(KernelKey::GemmTiled(
            16, 16,
        )))
        .unwrap();
        let tiny_shared = wgpu::Limits {
            max_compute_workgroup_storage_size: 64,
            ..Default::default()
        };
        let err = gemm
            .validate_limits(&tiny_shared)
            .expect_err("GemmTiled shared memory should exceed 64-byte limit");
        assert!(err
            .to_string()
            .contains("max_compute_workgroup_storage_size"));

        let fma = wgsl::compile(&portable_kernels::build_ir_for_key(KernelKey::Fma)).unwrap();
        let few_bindings = wgpu::Limits {
            max_storage_buffers_per_shader_stage: 2,
            ..Default::default()
        };
        let err = fma
            .validate_limits(&few_bindings)
            .expect_err("Fma (5 bindings) should exceed 2-binding limit");
        assert!(err
            .to_string()
            .contains("max_storage_buffers_per_shader_stage"));
    }

    #[test]
    fn fingerprint_bytes_distinguishes_same_length_buffers() {
        let buf_a = vec![1u8; 4096];
        let mut buf_b = vec![1u8; 4096];
        buf_b[2047] = 2;
        assert_ne!(
            WgpuEngine::fingerprint_bytes(&buf_a),
            WgpuEngine::fingerprint_bytes(&buf_b)
        );
        assert_eq!(
            WgpuEngine::fingerprint_bytes(&buf_a),
            WgpuEngine::fingerprint_bytes(&vec![1u8; 4096])
        );
    }
}
