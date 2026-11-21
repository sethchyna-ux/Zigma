//! Persistent GPU model inference session executing an entire Transformer forward
//! pass (batched prefill or single-token decode) inside one `wgpu::CommandEncoder`
//! submission using Zigma's custom WGSL IR kernels.

use crate::compute::cubecl::portable_kernels::{self, KernelKey};
use crate::compute::wgpu_engine::{WgpuComputeError, WgpuEngine};
use crate::training::model::{TransformerConfig, TransformerLm};
use std::sync::Arc;
use wgpu::util::DeviceExt;

pub struct GpuModelSession {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    config: TransformerConfig,
    head_dim: usize,
    gemm_tile: u32,
    attn_wg: u32,
    pipelines: SessionPipelines,
    token_embeddings: wgpu::Buffer,
    final_norm_gamma: wgpu::Buffer,
    lm_head_t: wgpu::Buffer,
    layers: Vec<GpuLayerWeights>,
    k_caches: Vec<wgpu::Buffer>,
    v_caches: Vec<wgpu::Buffer>,
    rope_cs: wgpu::Buffer,
    rope_capacity: usize,
    rmsnorm_params: wgpu::Buffer,
    attn_scale: wgpu::Buffer,
    final_norm_dims: wgpu::Buffer,
    lm_head_dims: wgpu::Buffer,
    scratch: ScratchArena,
    bind_groups: SessionBindGroups,
    pos: usize,
    kv_len: usize,
}

struct SessionPipelines {
    embed: Arc<wgpu::ComputePipeline>,
    rmsnorm: Arc<wgpu::ComputePipeline>,
    gemv_t: Arc<wgpu::ComputePipeline>,
    gemm_t: Arc<wgpu::ComputePipeline>,
    rope_kv: Arc<wgpu::ComputePipeline>,
    flash_attn: Arc<wgpu::ComputePipeline>,
    swiglu: Arc<wgpu::ComputePipeline>,
    residual_add: Arc<wgpu::ComputePipeline>,
}

struct GpuLayerWeights {
    norm1_gamma: wgpu::Buffer,
    w_q_t: wgpu::Buffer,
    w_k_t: wgpu::Buffer,
    w_v_t: wgpu::Buffer,
    w_out_t: wgpu::Buffer,
    norm2_gamma: wgpu::Buffer,
    w_gate_t: wgpu::Buffer,
    w_up_t: wgpu::Buffer,
    w_down_t: wgpu::Buffer,
}

struct ScratchArena {
    capacity_seq: usize,
    tokens: wgpu::Buffer,
    hidden: wgpu::Buffer,
    norm: wgpu::Buffer,
    q: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    attn_out: wgpu::Buffer,
    proj_out: wgpu::Buffer,
    gate: wgpu::Buffer,
    up: wgpu::Buffer,
    last_hidden: wgpu::Buffer,
    final_norm_out: wgpu::Buffer,
    logits: wgpu::Buffer,
    logits_staging: wgpu::Buffer,
    embed_dims: wgpu::Buffer,
    norm_dims: wgpu::Buffer,
    proj_dd_dims: wgpu::Buffer,
    proj_df_dims: wgpu::Buffer,
    proj_fd_dims: wgpu::Buffer,
    step_dims: wgpu::Buffer,
    swiglu_dims: wgpu::Buffer,
    residual_dims: wgpu::Buffer,
}

struct ProjBindGroupSet {
    q: wgpu::BindGroup,
    k: wgpu::BindGroup,
    v: wgpu::BindGroup,
    o: wgpu::BindGroup,
    gate: wgpu::BindGroup,
    up: wgpu::BindGroup,
    down: wgpu::BindGroup,
}

struct LayerBindGroups {
    norm1: wgpu::BindGroup,
    decode_proj: ProjBindGroupSet,
    prefill_proj: ProjBindGroupSet,
    rope_kv: wgpu::BindGroup,
    flash_attn: wgpu::BindGroup,
    res_attn: wgpu::BindGroup,
    norm2: wgpu::BindGroup,
    swiglu: wgpu::BindGroup,
    res_mlp: wgpu::BindGroup,
}

struct SessionBindGroups {
    embed: wgpu::BindGroup,
    layers: Vec<LayerBindGroups>,
    final_norm: wgpu::BindGroup,
    lm_head: wgpu::BindGroup,
}

fn check_storage_buffer_bytes(
    label: &str,
    elems: usize,
    elem_size: usize,
    limits: &wgpu::Limits,
) -> Result<u64, WgpuComputeError> {
    let bytes = elems.checked_mul(elem_size).ok_or_else(|| {
        WgpuComputeError::DimensionMismatch(format!("{label} buffer size overflow"))
    })?;
    let bytes_u64 = u64::try_from(bytes).map_err(|_| {
        WgpuComputeError::DimensionMismatch(format!("{label} buffer size exceeds u64"))
    })?;
    let max_buf = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    if bytes_u64 > max_buf {
        return Err(WgpuComputeError::DimensionMismatch(format!(
            "{label} requires {bytes_u64} bytes, exceeding adapter storage binding limit {max_buf}"
        )));
    }
    Ok(bytes_u64)
}

fn checked_rope_capacity(
    max_pos_needed: usize,
    head_dim: usize,
    limits: &wgpu::Limits,
) -> Result<usize, WgpuComputeError> {
    let min_elems = max_pos_needed
        .checked_mul(head_dim)
        .ok_or_else(|| WgpuComputeError::DimensionMismatch("rope_cs elements overflow".into()))?;
    check_storage_buffer_bytes("rope_cs", min_elems, std::mem::size_of::<f32>(), limits)?;

    if let Some(doubled) = max_pos_needed.checked_next_power_of_two() {
        let cap = doubled.max(max_pos_needed);
        if let Some(elems) = cap.checked_mul(head_dim) {
            if check_storage_buffer_bytes("rope_cs", elems, std::mem::size_of::<f32>(), limits)
                .is_ok()
            {
                return Ok(cap);
            }
        }
    }
    Ok(max_pos_needed)
}

fn validate_dispatch_grid(
    label: &str,
    grid: [u32; 3],
    max_workgroups_per_dim: u32,
) -> Result<(), WgpuComputeError> {
    let limit = max_workgroups_per_dim.min(65_535);
    for (axis, &dim) in grid.iter().enumerate() {
        if dim == 0 || dim > limit {
            return Err(WgpuComputeError::DimensionMismatch(format!(
                "{label} dispatch grid {grid:?} axis {axis} ({dim}) outside valid range 1..={limit}"
            )));
        }
    }
    Ok(())
}

impl GpuModelSession {
    /// Creates a persistent GPU inference session for `model` on `engine`,
    /// precompiling all unified WGSL IR pipelines and uploading transposed weights once.
    pub fn from_engine(
        engine: &WgpuEngine,
        model: &TransformerLm,
        requested_gemm_tile: u32,
    ) -> Result<Self, WgpuComputeError> {
        model
            .config
            .validate()
            .map_err(WgpuComputeError::DimensionMismatch)?;
        let cfg = &model.config;
        let head_dim = cfg.d_model / cfg.num_heads;
        if head_dim == 0 || head_dim > 256 || !head_dim.is_multiple_of(2) {
            return Err(WgpuComputeError::DimensionMismatch(format!(
                "GpuModelSession requires even head_dim in 2..=256, got {head_dim}"
            )));
        }

        let limits = engine.device.limits();
        check_storage_buffer_bytes(
            "token_embeddings",
            cfg.vocab_size.checked_mul(cfg.d_model).ok_or_else(|| {
                WgpuComputeError::DimensionMismatch("token_embeddings size overflow".into())
            })?,
            std::mem::size_of::<f32>(),
            &limits,
        )?;
        check_storage_buffer_bytes(
            "lm_head",
            cfg.d_model.checked_mul(cfg.vocab_size).ok_or_else(|| {
                WgpuComputeError::DimensionMismatch("lm_head size overflow".into())
            })?,
            std::mem::size_of::<f32>(),
            &limits,
        )?;
        check_storage_buffer_bytes(
            "kv_cache",
            cfg.max_seq_len.checked_mul(cfg.d_model).ok_or_else(|| {
                WgpuComputeError::DimensionMismatch("kv_cache size overflow".into())
            })?,
            std::mem::size_of::<f32>(),
            &limits,
        )?;
        check_storage_buffer_bytes(
            "mlp_weights",
            cfg.d_model.checked_mul(cfg.d_ff).ok_or_else(|| {
                WgpuComputeError::DimensionMismatch("mlp_weights size overflow".into())
            })?,
            std::mem::size_of::<f32>(),
            &limits,
        )?;
        check_storage_buffer_bytes(
            "logits",
            cfg.vocab_size,
            std::mem::size_of::<f32>(),
            &limits,
        )?;

        let gemm_tile = engine.effective_gemm_tile(requested_gemm_tile);
        let attn_wg = (head_dim as u32).next_power_of_two().clamp(32, 256);

        let pipelines = SessionPipelines {
            embed: engine.get_or_compile_kernel(KernelKey::EmbedLookup)?.1,
            rmsnorm: engine.get_or_compile_kernel(KernelKey::RmsNorm)?.1,
            gemv_t: engine.get_or_compile_kernel(KernelKey::GemvTransposed)?.1,
            gemm_t: engine
                .get_or_compile_kernel(KernelKey::GemmTiledTransposed(gemm_tile))?
                .1,
            rope_kv: engine.get_or_compile_kernel(KernelKey::RopeKvAppend)?.1,
            flash_attn: engine
                .get_or_compile_kernel(KernelKey::FlashAttentionMultiHead(attn_wg))?
                .1,
            swiglu: engine.get_or_compile_kernel(KernelKey::SwiGlu)?.1,
            residual_add: engine.get_or_compile_kernel(KernelKey::ResidualAdd)?.1,
        };

        let device = Arc::clone(&engine.device);
        let queue = Arc::clone(&engine.queue);

        let token_embeddings = create_storage_f32(
            &device,
            "sess.token_embeddings",
            &model.token_embeddings.data,
        );
        let final_norm_gamma =
            create_storage_f32(&device, "sess.final_norm", &model.final_norm.gamma.data);
        let lm_head_t_vec = transpose_matrix(&model.lm_head.data, cfg.d_model, cfg.vocab_size);
        let lm_head_t = create_storage_f32(&device, "sess.lm_head_t", &lm_head_t_vec);

        let mut layers = Vec::with_capacity(cfg.num_layers);
        let mut k_caches = Vec::with_capacity(cfg.num_layers);
        let mut v_caches = Vec::with_capacity(cfg.num_layers);
        let kv_bytes = (cfg.max_seq_len * cfg.d_model * std::mem::size_of::<f32>()) as u64;

        for (i, layer) in model.layers.iter().enumerate() {
            layers.push(GpuLayerWeights {
                norm1_gamma: create_storage_f32(
                    &device,
                    &format!("layer_{i}.norm1"),
                    &layer.norm1.gamma.data,
                ),
                w_q_t: create_storage_f32(
                    &device,
                    &format!("layer_{i}.w_q_t"),
                    &transpose_matrix(&layer.attn.w_q.data, cfg.d_model, cfg.d_model),
                ),
                w_k_t: create_storage_f32(
                    &device,
                    &format!("layer_{i}.w_k_t"),
                    &transpose_matrix(&layer.attn.w_k.data, cfg.d_model, cfg.d_model),
                ),
                w_v_t: create_storage_f32(
                    &device,
                    &format!("layer_{i}.w_v_t"),
                    &transpose_matrix(&layer.attn.w_v.data, cfg.d_model, cfg.d_model),
                ),
                w_out_t: create_storage_f32(
                    &device,
                    &format!("layer_{i}.w_out_t"),
                    &transpose_matrix(&layer.attn.w_out.data, cfg.d_model, cfg.d_model),
                ),
                norm2_gamma: create_storage_f32(
                    &device,
                    &format!("layer_{i}.norm2"),
                    &layer.norm2.gamma.data,
                ),
                w_gate_t: create_storage_f32(
                    &device,
                    &format!("layer_{i}.w_gate_t"),
                    &transpose_matrix(&layer.mlp.w_gate.data, cfg.d_model, cfg.d_ff),
                ),
                w_up_t: create_storage_f32(
                    &device,
                    &format!("layer_{i}.w_up_t"),
                    &transpose_matrix(&layer.mlp.w_up.data, cfg.d_model, cfg.d_ff),
                ),
                w_down_t: create_storage_f32(
                    &device,
                    &format!("layer_{i}.w_down_t"),
                    &transpose_matrix(&layer.mlp.w_down.data, cfg.d_ff, cfg.d_model),
                ),
            });

            k_caches.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("layer_{i}.k_cache")),
                size: kv_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            v_caches.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("layer_{i}.v_cache")),
                size: kv_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }

        let rope_capacity = checked_rope_capacity(
            cfg.max_seq_len
                .checked_mul(2)
                .unwrap_or(cfg.max_seq_len)
                .max(128),
            head_dim,
            &limits,
        )?;
        let rope_table = build_rope_cs_table(rope_capacity, head_dim, cfg.rope_theta);
        let rope_cs = create_storage_f32(&device, "sess.rope_cs", &rope_table);

        let rmsnorm_params = create_storage_f32(
            &device,
            "sess.rmsnorm_params",
            &[1.0 / cfg.d_model as f32, cfg.rms_norm_eps],
        );
        let attn_scale = create_storage_f32(
            &device,
            "sess.attn_scale",
            &[1.0 / (head_dim as f32).sqrt()],
        );
        let final_norm_dims =
            create_storage_u32(&device, "sess.final_norm_dims", &[1u32, cfg.d_model as u32]);
        let lm_head_dims = create_storage_u32(
            &device,
            "sess.lm_head_dims",
            &[1u32, cfg.d_model as u32, cfg.vocab_size as u32],
        );

        let initial_seq = cfg.max_seq_len.clamp(1, 64);
        check_storage_buffer_bytes(
            "scratch",
            initial_seq
                .checked_mul(cfg.d_ff.max(cfg.d_model))
                .ok_or_else(|| {
                    WgpuComputeError::DimensionMismatch("scratch size overflow".into())
                })?,
            std::mem::size_of::<f32>(),
            &limits,
        )?;
        let scratch = ScratchArena::new(&device, cfg, initial_seq);
        let bind_groups = build_bind_groups(
            &device,
            &pipelines,
            &token_embeddings,
            &final_norm_gamma,
            &lm_head_t,
            &layers,
            &k_caches,
            &v_caches,
            &rope_cs,
            &rmsnorm_params,
            &attn_scale,
            &final_norm_dims,
            &lm_head_dims,
            &scratch,
        );

        Ok(Self {
            device,
            queue,
            config: cfg.clone(),
            head_dim,
            gemm_tile,
            attn_wg,
            pipelines,
            token_embeddings,
            final_norm_gamma,
            lm_head_t,
            layers,
            k_caches,
            v_caches,
            rope_cs,
            rope_capacity,
            rmsnorm_params,
            attn_scale,
            final_norm_dims,
            lm_head_dims,
            scratch,
            bind_groups,
            pos: 0,
            kv_len: 0,
        })
    }

    pub fn gemm_tile(&self) -> u32 {
        self.gemm_tile
    }

    pub fn attn_workgroup_size(&self) -> u32 {
        self.attn_wg
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.kv_len = 0;
    }

    fn rebuild_bind_groups(&mut self) {
        self.bind_groups = build_bind_groups(
            &self.device,
            &self.pipelines,
            &self.token_embeddings,
            &self.final_norm_gamma,
            &self.lm_head_t,
            &self.layers,
            &self.k_caches,
            &self.v_caches,
            &self.rope_cs,
            &self.rmsnorm_params,
            &self.attn_scale,
            &self.final_norm_dims,
            &self.lm_head_dims,
            &self.scratch,
        );
    }

    fn ensure_capacities(
        &mut self,
        seq_len: usize,
        max_pos_needed: usize,
    ) -> Result<(), WgpuComputeError> {
        let mut need_rebuild = false;
        let limits = self.device.limits();
        if seq_len > self.scratch.capacity_seq {
            let candidate = seq_len
                .checked_next_power_of_two()
                .unwrap_or(seq_len)
                .max(seq_len);
            let stride = self.config.d_ff.max(self.config.d_model);
            let new_cap = if candidate.checked_mul(stride).is_some_and(|elems| {
                check_storage_buffer_bytes("scratch", elems, std::mem::size_of::<f32>(), &limits)
                    .is_ok()
            }) {
                candidate
            } else {
                let min_elems = seq_len.checked_mul(stride).ok_or_else(|| {
                    WgpuComputeError::DimensionMismatch("scratch size overflow".into())
                })?;
                check_storage_buffer_bytes(
                    "prompt sequence scratch",
                    min_elems,
                    std::mem::size_of::<f32>(),
                    &limits,
                )?;
                seq_len
            };
            self.scratch = ScratchArena::new(&self.device, &self.config, new_cap);
            need_rebuild = true;
        }
        if max_pos_needed > self.rope_capacity {
            let new_rope = checked_rope_capacity(max_pos_needed, self.head_dim, &limits)?;
            let table = build_rope_cs_table(new_rope, self.head_dim, self.config.rope_theta);
            self.rope_cs = create_storage_f32(&self.device, "sess.rope_cs", &table);
            self.rope_capacity = new_rope;
            need_rebuild = true;
        }
        if need_rebuild {
            self.rebuild_bind_groups();
        }
        Ok(())
    }

    /// Runs a batched prefill over `tokens` (resets KV cache first) and returns
    /// next-token logits `[vocab_size]` for the final token.
    pub async fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, WgpuComputeError> {
        self.reset();
        if tokens.is_empty() {
            return self.run_forward_step(&[0]).await;
        }
        if tokens.len() <= self.config.max_seq_len {
            return self.run_forward_step(tokens).await;
        }
        // Prompt exceeds context window: batch-prefill the initial window in 1 submit,
        // then advance remaining prompt tokens one by one to match sliding-window RoPE & KV state.
        let win = self.config.max_seq_len;
        let mut logits = self.run_forward_step(&tokens[..win]).await?;
        for &tok in &tokens[win..] {
            logits = self.decode_token(tok).await?;
        }
        Ok(logits)
    }

    /// Runs one autoregressive decode step for `token` at `self.pos` in 1 GPU submission.
    pub async fn decode_token(&mut self, token: u32) -> Result<Vec<f32>, WgpuComputeError> {
        self.run_forward_step(&[token]).await
    }

    async fn run_forward_step(&mut self, tokens: &[u32]) -> Result<Vec<f32>, WgpuComputeError> {
        let seq_len = tokens.len();
        if seq_len == 0 || seq_len > self.config.max_seq_len {
            return Err(WgpuComputeError::DimensionMismatch(format!(
                "invalid forward step seq_len {seq_len} (max_seq_len = {})",
                self.config.max_seq_len
            )));
        }

        let pos_start = self.pos;
        let max_pos_needed = pos_start.checked_add(seq_len).ok_or_else(|| {
            WgpuComputeError::DimensionMismatch("sequence position overflow".into())
        })?;
        let new_kv_len = (self.kv_len + seq_len).min(self.config.max_seq_len);
        self.ensure_capacities(seq_len, max_pos_needed)?;

        let to_u32 = |name: &str, v: usize| -> Result<u32, WgpuComputeError> {
            u32::try_from(v).map_err(|_| {
                WgpuComputeError::DimensionMismatch(format!("{name} ({v}) exceeds u32 range"))
            })
        };
        let d_model = to_u32("d_model", self.config.d_model)?;
        let d_ff = to_u32("d_ff", self.config.d_ff)?;
        let vocab_size = to_u32("vocab_size", self.config.vocab_size)?;
        let num_heads = to_u32("num_heads", self.config.num_heads)?;
        let head_dim = to_u32("head_dim", self.head_dim)?;
        let max_seq_len = to_u32("max_seq_len", self.config.max_seq_len)?;
        let seq_u = to_u32("seq_len", seq_len)?;
        let pos_u = to_u32("pos_start", pos_start)?;
        let new_kv_u = to_u32("new_kv_len", new_kv_len)?;
        let swiglu_len = seq_u.checked_mul(d_ff).ok_or_else(|| {
            WgpuComputeError::DimensionMismatch("seq_len * d_ff exceeds u32".into())
        })?;
        let residual_len = seq_u.checked_mul(d_model).ok_or_else(|| {
            WgpuComputeError::DimensionMismatch("seq_len * d_model exceeds u32".into())
        })?;

        let is_decode = seq_len == 1;
        let tile = self.gemm_tile;
        let embed_grid = [d_model.div_ceil(64), seq_u, 1];
        let norm_grid = [seq_u, 1, 1];
        let rope_grid = [(d_model / 2).div_ceil(64), seq_u, 1];
        let attn_grid = [num_heads, seq_u, 1];
        let dd_grid = if is_decode {
            portable_kernels::grid_1d_over_workgroups(d_model)
        } else {
            [d_model.div_ceil(tile), seq_u.div_ceil(tile), 1]
        };
        let df_grid = if is_decode {
            portable_kernels::grid_1d_over_workgroups(d_ff)
        } else {
            [d_ff.div_ceil(tile), seq_u.div_ceil(tile), 1]
        };
        let fd_grid = dd_grid;
        let swiglu_grid = portable_kernels::grid_1d_over_workgroups(swiglu_len.div_ceil(64));
        let residual_grid = portable_kernels::grid_1d_over_workgroups(residual_len.div_ceil(64));
        let lm_head_grid = portable_kernels::grid_1d_over_workgroups(vocab_size);

        let max_wg = self.device.limits().max_compute_workgroups_per_dimension;
        for (label, grid) in [
            ("embed", embed_grid),
            ("rmsnorm", norm_grid),
            ("rope_kv", rope_grid),
            ("flash_attn", attn_grid),
            ("proj_dd", dd_grid),
            ("proj_df", df_grid),
            ("proj_fd", fd_grid),
            ("swiglu", swiglu_grid),
            ("residual_add", residual_grid),
            ("lm_head", lm_head_grid),
        ] {
            validate_dispatch_grid(label, grid, max_wg)?;
        }

        self.queue
            .write_buffer(&self.scratch.tokens, 0, bytemuck::cast_slice(tokens));
        self.queue.write_buffer(
            &self.scratch.embed_dims,
            0,
            bytemuck::cast_slice(&[seq_u, d_model, vocab_size]),
        );
        self.queue.write_buffer(
            &self.scratch.norm_dims,
            0,
            bytemuck::cast_slice(&[seq_u, d_model]),
        );
        self.queue.write_buffer(
            &self.scratch.proj_dd_dims,
            0,
            bytemuck::cast_slice(&[seq_u, d_model, d_model]),
        );
        self.queue.write_buffer(
            &self.scratch.proj_df_dims,
            0,
            bytemuck::cast_slice(&[seq_u, d_model, d_ff]),
        );
        self.queue.write_buffer(
            &self.scratch.proj_fd_dims,
            0,
            bytemuck::cast_slice(&[seq_u, d_ff, d_model]),
        );
        self.queue.write_buffer(
            &self.scratch.step_dims,
            0,
            bytemuck::cast_slice(&[
                seq_u,
                pos_u,
                new_kv_u,
                num_heads,
                head_dim,
                d_model,
                max_seq_len,
            ]),
        );
        self.queue.write_buffer(
            &self.scratch.swiglu_dims,
            0,
            bytemuck::cast_slice(&[swiglu_len]),
        );
        self.queue.write_buffer(
            &self.scratch.residual_dims,
            0,
            bytemuck::cast_slice(&[residual_len]),
        );

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Zigma single-submit forward"),
            });

        let matmul_pipe = if is_decode {
            &self.pipelines.gemv_t
        } else {
            &self.pipelines.gemm_t
        };

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Zigma fused transformer pass"),
                timestamp_writes: None,
            });
            dispatch_in_pass(
                &mut pass,
                &self.pipelines.embed,
                &self.bind_groups.embed,
                embed_grid,
            );
            for layer_bg in &self.bind_groups.layers {
                let proj = if is_decode {
                    &layer_bg.decode_proj
                } else {
                    &layer_bg.prefill_proj
                };
                dispatch_in_pass(
                    &mut pass,
                    &self.pipelines.rmsnorm,
                    &layer_bg.norm1,
                    norm_grid,
                );
                dispatch_in_pass(&mut pass, matmul_pipe, &proj.q, dd_grid);
                dispatch_in_pass(&mut pass, matmul_pipe, &proj.k, dd_grid);
                dispatch_in_pass(&mut pass, matmul_pipe, &proj.v, dd_grid);
                dispatch_in_pass(
                    &mut pass,
                    &self.pipelines.rope_kv,
                    &layer_bg.rope_kv,
                    rope_grid,
                );
                dispatch_in_pass(
                    &mut pass,
                    &self.pipelines.flash_attn,
                    &layer_bg.flash_attn,
                    attn_grid,
                );
                dispatch_in_pass(&mut pass, matmul_pipe, &proj.o, dd_grid);
                dispatch_in_pass(
                    &mut pass,
                    &self.pipelines.residual_add,
                    &layer_bg.res_attn,
                    residual_grid,
                );
                dispatch_in_pass(
                    &mut pass,
                    &self.pipelines.rmsnorm,
                    &layer_bg.norm2,
                    norm_grid,
                );
                dispatch_in_pass(&mut pass, matmul_pipe, &proj.gate, df_grid);
                dispatch_in_pass(&mut pass, matmul_pipe, &proj.up, df_grid);
                dispatch_in_pass(
                    &mut pass,
                    &self.pipelines.swiglu,
                    &layer_bg.swiglu,
                    swiglu_grid,
                );
                dispatch_in_pass(&mut pass, matmul_pipe, &proj.down, fd_grid);
                dispatch_in_pass(
                    &mut pass,
                    &self.pipelines.residual_add,
                    &layer_bg.res_mlp,
                    residual_grid,
                );
            }
        }

        let last_row_byte_offset =
            ((seq_len - 1) * self.config.d_model * std::mem::size_of::<f32>()) as u64;
        let row_bytes = (self.config.d_model * std::mem::size_of::<f32>()) as u64;
        encoder.copy_buffer_to_buffer(
            &self.scratch.hidden,
            last_row_byte_offset,
            &self.scratch.last_hidden,
            0,
            row_bytes,
        );

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Zigma final norm + lm_head pass"),
                timestamp_writes: None,
            });
            dispatch_in_pass(
                &mut pass,
                &self.pipelines.rmsnorm,
                &self.bind_groups.final_norm,
                [1, 1, 1],
            );
            dispatch_in_pass(
                &mut pass,
                &self.pipelines.gemv_t,
                &self.bind_groups.lm_head,
                lm_head_grid,
            );
        }

        let vocab_bytes = (self.config.vocab_size * std::mem::size_of::<f32>()) as u64;
        encoder.copy_buffer_to_buffer(
            &self.scratch.logits,
            0,
            &self.scratch.logits_staging,
            0,
            vocab_bytes,
        );

        self.queue.submit(Some(encoder.finish()));

        let slice = self.scratch.logits_staging.slice(..);
        let (tx, rx) = tokio::sync::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| WgpuComputeError::BufferMapping(e.to_string()))?;
        rx.await
            .map_err(|e| WgpuComputeError::BufferMapping(e.to_string()))?
            .map_err(|e| WgpuComputeError::BufferMapping(e.to_string()))?;
        let logits = {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| WgpuComputeError::BufferMapping(format!("{e:?}")))?;
            let result: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
            drop(mapped);
            result
        };
        self.scratch.logits_staging.unmap();

        self.pos += seq_len;
        self.kv_len = new_kv_len;
        Ok(logits)
    }
}

fn dispatch_in_pass(
    pass: &mut wgpu::ComputePass<'_>,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    grid: [u32; 3],
) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.dispatch_workgroups(grid[0], grid[1], grid[2]);
}

impl ScratchArena {
    fn new(device: &wgpu::Device, cfg: &TransformerConfig, capacity_seq: usize) -> Self {
        let f32_bytes = |n: usize| (n * std::mem::size_of::<f32>()) as u64;
        let rw = wgpu::BufferUsages::STORAGE;
        let rw_src = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let rw_dst = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;

        let hidden_bytes = f32_bytes(capacity_seq * cfg.d_model);
        let ff_bytes = f32_bytes(capacity_seq * cfg.d_ff);
        let row_bytes = f32_bytes(cfg.d_model);
        let vocab_bytes = f32_bytes(cfg.vocab_size);

        Self {
            capacity_seq,
            tokens: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scratch.tokens"),
                size: (capacity_seq * std::mem::size_of::<u32>()) as u64,
                usage: rw_dst,
                mapped_at_creation: false,
            }),
            hidden: create_empty_buf(device, "scratch.hidden", hidden_bytes, rw_src),
            norm: create_empty_buf(device, "scratch.norm", hidden_bytes, rw),
            q: create_empty_buf(device, "scratch.q", hidden_bytes, rw),
            k: create_empty_buf(device, "scratch.k", hidden_bytes, rw),
            v: create_empty_buf(device, "scratch.v", hidden_bytes, rw),
            attn_out: create_empty_buf(device, "scratch.attn_out", hidden_bytes, rw),
            proj_out: create_empty_buf(device, "scratch.proj_out", hidden_bytes, rw),
            gate: create_empty_buf(device, "scratch.gate", ff_bytes, rw),
            up: create_empty_buf(device, "scratch.up", ff_bytes, rw),
            last_hidden: create_empty_buf(device, "scratch.last_hidden", row_bytes, rw_dst),
            final_norm_out: create_empty_buf(device, "scratch.final_norm_out", row_bytes, rw),
            logits: create_empty_buf(device, "scratch.logits", vocab_bytes, rw_src),
            logits_staging: create_empty_buf(
                device,
                "scratch.logits_staging",
                vocab_bytes,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            ),
            embed_dims: create_empty_buf(device, "dims.embed", 12, rw_dst),
            norm_dims: create_empty_buf(device, "dims.norm", 8, rw_dst),
            proj_dd_dims: create_empty_buf(device, "dims.proj_dd", 12, rw_dst),
            proj_df_dims: create_empty_buf(device, "dims.proj_df", 12, rw_dst),
            proj_fd_dims: create_empty_buf(device, "dims.proj_fd", 12, rw_dst),
            step_dims: create_empty_buf(device, "dims.step", 28, rw_dst),
            swiglu_dims: create_empty_buf(device, "dims.swiglu", 4, rw_dst),
            residual_dims: create_empty_buf(device, "dims.residual", 4, rw_dst),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_bind_groups(
    device: &wgpu::Device,
    pipes: &SessionPipelines,
    token_embeddings: &wgpu::Buffer,
    final_norm_gamma: &wgpu::Buffer,
    lm_head_t: &wgpu::Buffer,
    layers: &[GpuLayerWeights],
    k_caches: &[wgpu::Buffer],
    v_caches: &[wgpu::Buffer],
    rope_cs: &wgpu::Buffer,
    rmsnorm_params: &wgpu::Buffer,
    attn_scale: &wgpu::Buffer,
    final_norm_dims: &wgpu::Buffer,
    lm_head_dims: &wgpu::Buffer,
    s: &ScratchArena,
) -> SessionBindGroups {
    let embed = make_bind_group(
        device,
        &pipes.embed,
        "bg.embed",
        &[&s.tokens, token_embeddings, &s.embed_dims, &s.hidden],
    );

    let mut layer_bgs = Vec::with_capacity(layers.len());
    for i in 0..layers.len() {
        let lw = &layers[i];
        let kc = &k_caches[i];
        let vc = &v_caches[i];

        let norm1 = make_bind_group(
            device,
            &pipes.rmsnorm,
            "bg.norm1",
            &[
                &s.hidden,
                &lw.norm1_gamma,
                &s.norm_dims,
                rmsnorm_params,
                &s.norm,
            ],
        );
        let decode_proj = build_proj_bind_groups(device, &pipes.gemv_t, lw, s);
        let prefill_proj = build_proj_bind_groups(device, &pipes.gemm_t, lw, s);
        let rope_kv = make_bind_group(
            device,
            &pipes.rope_kv,
            "bg.rope_kv",
            &[rope_cs, &s.k, &s.v, &s.step_dims, &s.q, kc, vc],
        );
        let flash_attn = make_bind_group(
            device,
            &pipes.flash_attn,
            "bg.flash_attn",
            &[&s.q, kc, vc, &s.step_dims, attn_scale, &s.attn_out],
        );
        let res_attn = make_bind_group(
            device,
            &pipes.residual_add,
            "bg.res_attn",
            &[&s.proj_out, &s.residual_dims, &s.hidden],
        );
        let norm2 = make_bind_group(
            device,
            &pipes.rmsnorm,
            "bg.norm2",
            &[
                &s.hidden,
                &lw.norm2_gamma,
                &s.norm_dims,
                rmsnorm_params,
                &s.norm,
            ],
        );
        let swiglu = make_bind_group(
            device,
            &pipes.swiglu,
            "bg.swiglu",
            &[&s.up, &s.swiglu_dims, &s.gate],
        );
        let res_mlp = make_bind_group(
            device,
            &pipes.residual_add,
            "bg.res_mlp",
            &[&s.proj_out, &s.residual_dims, &s.hidden],
        );

        layer_bgs.push(LayerBindGroups {
            norm1,
            decode_proj,
            prefill_proj,
            rope_kv,
            flash_attn,
            res_attn,
            norm2,
            swiglu,
            res_mlp,
        });
    }

    let final_norm = make_bind_group(
        device,
        &pipes.rmsnorm,
        "bg.final_norm",
        &[
            &s.last_hidden,
            final_norm_gamma,
            final_norm_dims,
            rmsnorm_params,
            &s.final_norm_out,
        ],
    );
    let lm_head = make_bind_group(
        device,
        &pipes.gemv_t,
        "bg.lm_head",
        &[&s.final_norm_out, lm_head_t, lm_head_dims, &s.logits],
    );

    SessionBindGroups {
        embed,
        layers: layer_bgs,
        final_norm,
        lm_head,
    }
}

fn build_proj_bind_groups(
    device: &wgpu::Device,
    pipe: &wgpu::ComputePipeline,
    lw: &GpuLayerWeights,
    s: &ScratchArena,
) -> ProjBindGroupSet {
    ProjBindGroupSet {
        q: make_bind_group(
            device,
            pipe,
            "bg.q",
            &[&s.norm, &lw.w_q_t, &s.proj_dd_dims, &s.q],
        ),
        k: make_bind_group(
            device,
            pipe,
            "bg.k",
            &[&s.norm, &lw.w_k_t, &s.proj_dd_dims, &s.k],
        ),
        v: make_bind_group(
            device,
            pipe,
            "bg.v",
            &[&s.norm, &lw.w_v_t, &s.proj_dd_dims, &s.v],
        ),
        o: make_bind_group(
            device,
            pipe,
            "bg.o",
            &[&s.attn_out, &lw.w_out_t, &s.proj_dd_dims, &s.proj_out],
        ),
        gate: make_bind_group(
            device,
            pipe,
            "bg.gate",
            &[&s.norm, &lw.w_gate_t, &s.proj_df_dims, &s.gate],
        ),
        up: make_bind_group(
            device,
            pipe,
            "bg.up",
            &[&s.norm, &lw.w_up_t, &s.proj_df_dims, &s.up],
        ),
        down: make_bind_group(
            device,
            pipe,
            "bg.down",
            &[&s.gate, &lw.w_down_t, &s.proj_fd_dims, &s.proj_out],
        ),
    }
}

fn make_bind_group(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    label: &str,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

fn create_empty_buf(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn create_storage_f32(device: &wgpu::Device, label: &str, data: &[f32]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn create_storage_u32(device: &wgpu::Device, label: &str, data: &[u32]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn transpose_matrix(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; data.len()];
    for r in 0..rows {
        let src_row = r * cols;
        for c in 0..cols {
            out[c * rows + r] = data[src_row + c];
        }
    }
    out
}

fn build_rope_cs_table(max_positions: usize, head_dim: usize, rope_theta: f32) -> Vec<f32> {
    let half_hd = head_dim / 2;
    let mut table = Vec::with_capacity(max_positions * half_hd * 2);
    for pos in 0..max_positions {
        let pos_f = pos as f32;
        for i in 0..half_hd {
            let theta = rope_theta.powf(-((2 * i) as f32) / (head_dim as f32));
            let angle = pos_f * theta;
            table.push(angle.cos());
            table.push(angle.sin());
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::{GenerationConfig, TextGenerator};

    fn assert_close(actual: &[f32], expected: &[f32], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label} length mismatch");
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() <= 2e-4 + 1e-3 * b.abs(),
                "{label}[{i}] mismatch: gpu={a} cpu={b}"
            );
        }
    }

    #[test]
    fn rope_capacity_and_storage_limits_reject_oversized_allocations() {
        // 8192 bytes = 2048 f32s -> with head_dim=64 that is 32 positions max.
        let limits_32 = wgpu::Limits {
            max_storage_buffer_binding_size: 8192,
            max_buffer_size: 8192,
            ..Default::default()
        };
        assert_eq!(checked_rope_capacity(20, 64, &limits_32).unwrap(), 32);

        // 6400 bytes = 25 positions max (head_dim=64): next_power_of_two(20)=32 exceeds 25,
        // so helper must clamp to 20 instead of failing, and 26 must return an error.
        let limits_25 = wgpu::Limits {
            max_storage_buffer_binding_size: 6400,
            max_buffer_size: 6400,
            ..Default::default()
        };
        assert_eq!(checked_rope_capacity(20, 64, &limits_25).unwrap(), 20);
        let err = checked_rope_capacity(26, 64, &limits_25)
            .expect_err("oversized rope_cs table must be rejected");
        assert!(err
            .to_string()
            .contains("exceeding adapter storage binding limit"));
    }

    #[test]
    fn dispatch_grid_validation_rejects_zero_and_over_65535() {
        validate_dispatch_grid("valid_max", [65_535, 1, 1], 65_535).unwrap();
        assert!(validate_dispatch_grid("zero_x", [0, 1, 1], 65_535).is_err());
        assert!(validate_dispatch_grid("over_x", [65_536, 1, 1], 65_535).is_err());
        assert!(validate_dispatch_grid("over_y", [4, 65_536, 1], 65_535).is_err());
        assert!(validate_dispatch_grid("adapter_cap", [2048, 1, 1], 1024).is_err());
    }

    #[tokio::test]
    #[ignore = "requires a hardware WGPU adapter; run explicitly on Metal/Vulkan CI"]
    async fn gpu_session_prefill_and_decode_matches_cpu() {
        let engine = WgpuEngine::new()
            .await
            .expect("hardware WGPU adapter required");

        let configs = [
            (
                "hd4",
                TransformerConfig {
                    vocab_size: 16,
                    d_model: 8,
                    num_layers: 2,
                    num_heads: 2,
                    num_kv_heads: 2,
                    d_ff: 16,
                    max_seq_len: 16,
                    ..Default::default()
                },
            ),
            (
                "hd16",
                TransformerConfig {
                    vocab_size: 32,
                    d_model: 32,
                    num_layers: 1,
                    num_heads: 2,
                    num_kv_heads: 2,
                    d_ff: 64,
                    max_seq_len: 16,
                    ..Default::default()
                },
            ),
            (
                "hd32",
                TransformerConfig {
                    vocab_size: 256,
                    d_model: 128,
                    num_layers: 2,
                    num_heads: 4,
                    num_kv_heads: 4,
                    d_ff: 256,
                    max_seq_len: 32,
                    ..Default::default()
                },
            ),
            (
                "hd64",
                TransformerConfig {
                    vocab_size: 64,
                    d_model: 128,
                    num_layers: 1,
                    num_heads: 2,
                    num_kv_heads: 2,
                    d_ff: 256,
                    max_seq_len: 16,
                    ..Default::default()
                },
            ),
            (
                "hd128",
                TransformerConfig {
                    vocab_size: 64,
                    d_model: 256,
                    num_layers: 1,
                    num_heads: 2,
                    num_kv_heads: 2,
                    d_ff: 512,
                    max_seq_len: 16,
                    ..Default::default()
                },
            ),
        ];

        for (label, cfg) in configs {
            let model = TransformerLm::new_seeded(cfg.clone(), 42);
            let prompt = [1u32, 5, 3, 7, 2];

            // Verify batched prefill last-token logits against full CPU forward pass.
            let cpu_all = model.forward(&prompt);
            let cpu_last = &cpu_all[(prompt.len() - 1) * cfg.vocab_size..];

            let tile32_requested =
                if engine.device.limits().max_compute_invocations_per_workgroup >= 1024 {
                    32
                } else {
                    16
                };
            let mut session = GpuModelSession::from_engine(&engine, &model, tile32_requested)
                .expect("create GpuModelSession");
            let gpu_prefill = session.prefill(&prompt).await.expect("gpu prefill");
            assert_close(&gpu_prefill, cpu_last, &format!("{label}_prefill"));

            // Verify reset() + autoregressive greedy decode parity token-for-token vs CPU KV-cache.
            let gen_cfg = GenerationConfig {
                max_new_tokens: 8,
                temperature: 0.0,
                ..Default::default()
            };
            let generator = TextGenerator::new(&model);
            let cpu_tokens = generator.generate_tokens_kv(&prompt, &gen_cfg);
            let gpu_tokens = generator
                .generate_tokens_session_streaming(&prompt, &gen_cfg, &mut session, |_| {})
                .await
                .expect("session decode");
            assert_eq!(
                gpu_tokens, cpu_tokens,
                "{label} greedy token mismatch between GPU session and CPU KV"
            );
        }
    }

    #[tokio::test]
    #[ignore = "requires a hardware WGPU adapter; run explicitly on Metal/Vulkan CI"]
    async fn gpu_session_matches_cpu_with_sliding_window_wrap() {
        let engine = WgpuEngine::new()
            .await
            .expect("hardware WGPU adapter required");
        let cfg = TransformerConfig {
            vocab_size: 24,
            d_model: 16,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 2,
            d_ff: 32,
            max_seq_len: 4,
            ..Default::default()
        };
        let model = TransformerLm::new_seeded(cfg, 19);
        let prompt = [2u32, 4, 6, 8, 10, 12]; // longer than max_seq_len = 4
        let gen_cfg = GenerationConfig {
            max_new_tokens: 6,
            temperature: 0.0,
            ..Default::default()
        };
        let generator = TextGenerator::new(&model);
        let cpu_tokens = generator.generate_tokens_kv(&prompt, &gen_cfg);
        let mut session =
            GpuModelSession::from_engine(&engine, &model, 16).expect("create session");
        let gpu_tokens = generator
            .generate_tokens_session_streaming(&prompt, &gen_cfg, &mut session, |_| {})
            .await
            .expect("sliding window decode");
        assert_eq!(gpu_tokens, cpu_tokens);
    }
}
