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

/// High-performance WGPU Compute Engine for hardware-accelerated tensor operations.
///
/// Dispatches matrix multiplications, SwiGLU activations, and RMSNorm directly to
/// the GPU via Vulkan (Linux NVIDIA/AMD/Intel) and Metal (macOS Apple Silicon).
pub struct WgpuEngine {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub adapter_info: GpuAdapterSummary,
    pub(crate) custom_pipelines:
        std::sync::Mutex<std::collections::HashMap<String, Arc<wgpu::ComputePipeline>>>,
    pub(crate) weight_buffers:
        std::sync::Mutex<std::collections::HashMap<(usize, usize), Arc<wgpu::Buffer>>>,
    pub custom_kernels: bool,
    pub compare_kernels: bool,
    gemm_pipeline: wgpu::ComputePipeline,
    rmsnorm_pipeline: wgpu::ComputePipeline,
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
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
            .map_err(|e| WgpuComputeError::DeviceRequest(e.to_string()))?;

        let device = Arc::new(device);
        let queue = Arc::new(queue);

        // Compile WGSL Compute Shaders
        let gemm_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Zigma GEMM Compute Shader"),
            source: wgpu::ShaderSource::Wgsl(WGSL_GEMM_TILED.into()),
        });

        let gemm_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Zigma GEMM Pipeline"),
            layout: None,
            module: &gemm_shader,
            entry_point: Some("gemm_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let rmsnorm_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Zigma RMSNorm Compute Shader"),
            source: wgpu::ShaderSource::Wgsl(WGSL_RMSNORM.into()),
        });

        let rmsnorm_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Zigma RMSNorm Pipeline"),
            layout: None,
            module: &rmsnorm_shader,
            entry_point: Some("rmsnorm_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            custom_pipelines: Default::default(),
            weight_buffers: Default::default(),
            custom_kernels: false,
            compare_kernels: false,
            instance,
            adapter,
            device,
            queue,
            adapter_info: adapter_summary,
            gemm_pipeline,
            rmsnorm_pipeline,
        })
    }

    pub(crate) fn get_or_upload_weight_buffer(&self, b: &[f32]) -> Arc<wgpu::Buffer> {
        self.get_or_upload_storage_bytes(bytemuck::cast_slice(b), true)
    }

    pub(crate) fn get_or_upload_storage_bytes(
        &self,
        data: &[u8],
        cacheable: bool,
    ) -> Arc<wgpu::Buffer> {
        if cacheable && data.len() >= 4096 {
            let key = (data.as_ptr() as usize, data.len());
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
                if guard.len() >= 96 {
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
            if cache.len() > 96 {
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

        if self.custom_kernels {
            let result = crate::compute::cubecl::portable_kernels::gemm(self, a, b, m, k, n)
                .await
                .map_err(|e| WgpuComputeError::DimensionMismatch(e.to_string()))?;
            if self.compare_kernels {
                let mut reference = vec![0.0; m * n];
                for row in 0..m {
                    for col in 0..n {
                        for inner in 0..k {
                            reference[row * n + col] += a[row * k + inner] * b[inner * n + col];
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
            return Ok(result);
        }
        let total_c_elements = m * n;

        let c_byte_len = (total_c_elements * std::mem::size_of::<f32>()) as u64;

        // Create GPU storage buffers
        let buf_a = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Matrix A Buffer"),
                contents: bytemuck::cast_slice(a),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let buf_b = self.get_or_upload_weight_buffer(b);

        let buf_c = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Matrix C Buffer"),
            size: c_byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Uniform buffer containing dimensions [M, K, N, _padding]
        let dims: [u32; 4] = [m as u32, k as u32, n as u32, 0];
        let buf_dims = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Dimensions Uniform Buffer"),
                contents: bytemuck::cast_slice(&dims),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let bind_group_layout = self.gemm_pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("GEMM Bind Group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buf_c.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: buf_dims.as_entire_binding(),
                },
            ],
        });

        // Staging buffer for readback
        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GEMM Staging Readback Buffer"),
            size: c_byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("GEMM Encoder"),
            });

        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("GEMM Compute Pass"),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(&self.gemm_pipeline);
            compute_pass.set_bind_group(0, &bind_group, &[]);
            // 16x16 workgroup tiles
            let workgroups_x = n.div_ceil(16) as u32;
            let workgroups_y = m.div_ceil(16) as u32;
            compute_pass.dispatch_workgroups(workgroups_x, workgroups_y, 1);
        }

        encoder.copy_buffer_to_buffer(&buf_c, 0, &staging_buf, 0, c_byte_len);
        self.queue.submit(Some(encoder.finish()));

        // Async readback with buffer slice mapping
        let slice = staging_buf.slice(..);
        let (sender, receiver) = tokio::sync::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = sender.send(res);
        });

        // Poll device until buffer is mapped
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        receiver
            .await
            .map_err(|e| WgpuComputeError::BufferMapping(e.to_string()))?
            .map_err(|e| WgpuComputeError::BufferMapping(e.to_string()))?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| WgpuComputeError::BufferMapping(format!("{:?}", e)))?;
        let result: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging_buf.unmap();

        Ok(result)
    }

    /// Executes RMSNorm normalization on the GPU.
    pub async fn rmsnorm(
        &self,
        x: &[f32],
        gamma: &[f32],
        seq_len: usize,
        d_model: usize,
        eps: f32,
    ) -> Result<Vec<f32>, WgpuComputeError> {
        let total_elements = seq_len * d_model;
        let byte_len = (total_elements * std::mem::size_of::<f32>()) as u64;

        let buf_x = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("RMSNorm X Buffer"),
                contents: bytemuck::cast_slice(x),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let buf_gamma = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("RMSNorm Gamma Buffer"),
                contents: bytemuck::cast_slice(gamma),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let buf_out = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("RMSNorm Out Buffer"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let params: [f32; 4] = [seq_len as f32, d_model as f32, eps, 0.0];
        let buf_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("RMSNorm Params Buffer"),
                contents: bytemuck::cast_slice(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let bind_group_layout = self.rmsnorm_pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("RMSNorm Bind Group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf_x.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf_gamma.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buf_out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: buf_params.as_entire_binding(),
                },
            ],
        });

        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("RMSNorm Staging Buffer"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("RMSNorm Encoder"),
            });

        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("RMSNorm Compute Pass"),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(&self.rmsnorm_pipeline);
            compute_pass.set_bind_group(0, &bind_group, &[]);
            compute_pass.dispatch_workgroups(seq_len as u32, 1, 1);
        }

        encoder.copy_buffer_to_buffer(&buf_out, 0, &staging_buf, 0, byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (sender, receiver) = tokio::sync::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = sender.send(res);
        });

        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        receiver
            .await
            .map_err(|e| WgpuComputeError::BufferMapping(e.to_string()))?
            .map_err(|e| WgpuComputeError::BufferMapping(e.to_string()))?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| WgpuComputeError::BufferMapping(format!("{:?}", e)))?;
        let result: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging_buf.unmap();

        Ok(result)
    }
}

/// Optimized WGSL Tiled Matrix Multiplication Compute Shader.
const WGSL_GEMM_TILED: &str = r#"
struct Dimensions {
    M: u32,
    K: u32,
    N: u32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> matrix_a: array<f32>;
@group(0) @binding(1) var<storage, read> matrix_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> matrix_c: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dimensions;

var<workgroup> tile_a: array<array<f32, 16>, 16>;
var<workgroup> tile_b: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16, 1)
fn gemm_main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>
) {
    let row = global_id.y;
    let col = global_id.x;
    var acc: f32 = 0.0;

    let num_tiles = (dims.K + 15u) / 16u;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let tiled_k_a = t * 16u + local_id.x;
        if (row < dims.M && tiled_k_a < dims.K) {
            tile_a[local_id.y][local_id.x] = matrix_a[row * dims.K + tiled_k_a];
        } else {
            tile_a[local_id.y][local_id.x] = 0.0;
        }

        let tiled_k_b = t * 16u + local_id.y;
        if (tiled_k_b < dims.K && col < dims.N) {
            tile_b[local_id.y][local_id.x] = matrix_b[tiled_k_b * dims.N + col];
        } else {
            tile_b[local_id.y][local_id.x] = 0.0;
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            acc = acc + tile_a[local_id.y][k] * tile_b[k][local_id.x];
        }

        workgroupBarrier();
    }

    if (row < dims.M && col < dims.N) {
        matrix_c[row * dims.N + col] = acc;
    }
}
"#;

/// Optimized WGSL RMSNorm Compute Shader.
const WGSL_RMSNORM: &str = r#"
struct Params {
    seq_len: f32,
    d_model: f32,
    eps: f32,
    _pad: f32,
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn rmsnorm_main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let s = workgroup_id.x;
    let d_model = u32(params.d_model);
    let offset = s * d_model;

    var sum_sq: f32 = 0.0;
    for (var d: u32 = 0u; d < d_model; d = d + 1u) {
        let val = x[offset + d];
        sum_sq = sum_sq + val * val;
    }

    let rms = inverseSqrt(sum_sq / params.d_model + params.eps);

    let idx = local_id.x;
    for (var d: u32 = idx; d < d_model; d = d + 64u) {
        out[offset + d] = x[offset + d] * rms * gamma[d];
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_wgpu_engine_matmul_execution() {
        // Attempt GPU initialization; gracefully skip if running in headless CI without GPU
        let engine = match WgpuEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("[SKIP] WgpuEngine init skipped: {}", e);
                return;
            }
        };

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
    async fn test_wgpu_engine_rmsnorm_execution() {
        let engine = match WgpuEngine::new().await {
            Ok(e) => e,
            Err(e) => {
                eprintln!("[SKIP] WgpuEngine init skipped: {}", e);
                return;
            }
        };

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
}
