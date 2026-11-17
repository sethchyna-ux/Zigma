//! Scalar FP32 kernels expressed exclusively in Zigma's builder IR.
use super::{builder::KernelBuilder, ir::*, wgsl};
fn conditional(b: &mut KernelBuilder, condition: &Variable, body: impl FnOnce(&mut KernelBuilder)) {
    b.branch(condition, body, None::<fn(&mut KernelBuilder)>);
}
fn dim(b: &mut KernelBuilder, dims: &Variable, index: u32) -> Variable {
    let i = b.constant_u32(index);
    b.load_global(dims, &i)
}

pub fn fma_ir() -> KernelIR {
    let mut b = KernelBuilder::new("vector_fma");
    b.set_local_size(64, 1, 1);
    let x = b.input_tensor("x", ElemType::F32, VectorWidth::Scalar);
    let a = b.input_tensor("a", ElemType::F32, VectorWidth::Scalar);
    let c = b.input_tensor("c", ElemType::F32, VectorWidth::Scalar);
    let dims = b.input_tensor("dims", ElemType::U32, VectorWidth::Scalar);
    let y = b.output_tensor("y", ElemType::F32, VectorWidth::Scalar);
    let gid = b.builtin(BuiltinVariable::GlobalInvocationId(Axis::X));
    let n = dim(&mut b, &dims, 0);
    let valid = b.binary_op(BinaryOperator::LessThan, &gid, &n);
    conditional(&mut b, &valid, |b| {
        let x = b.load_global(&x, &gid);
        let a = b.load_global(&a, &gid);
        let c = b.load_global(&c, &gid);
        let v = b.fma(&a, &x, &c);
        b.store_global(&y, &gid, &v);
    });
    b.build()
}
pub fn gemm_ir() -> KernelIR {
    gemm_ir_tiled(16, 16)
}

pub fn gemm_ir_tiled(tile_m: u32, tile_n: u32) -> KernelIR {
    let mut b = KernelBuilder::new("gemm");
    let tile = tile_m.max(tile_n).max(1);
    b.set_local_size(tile, tile, 1);

    let a = b.input_tensor("a", ElemType::F32, VectorWidth::Scalar);
    let w = b.input_tensor("b", ElemType::F32, VectorWidth::Scalar);
    let dims = b.input_tensor("dims", ElemType::U32, VectorWidth::Scalar);
    let out = b.output_tensor("c", ElemType::F32, VectorWidth::Scalar);

    // Allocate on-chip workgroup tile memory (shared bytes > 0)
    let tile_elems = (tile * tile) as usize;
    let tile_a = b.shared_memory("tile_a", ElemType::F32, tile_elems);
    let tile_b = b.shared_memory("tile_b", ElemType::F32, tile_elems);

    let m = dim(&mut b, &dims, 0);
    let k_dim = dim(&mut b, &dims, 1);
    let n = dim(&mut b, &dims, 2);

    let col = b.builtin(BuiltinVariable::GlobalInvocationId(Axis::X));
    let row = b.builtin(BuiltinVariable::GlobalInvocationId(Axis::Y));
    let lid_x = b.builtin(BuiltinVariable::LocalInvocationId(Axis::X));
    let lid_y = b.builtin(BuiltinVariable::LocalInvocationId(Axis::Y));

    let tile_u = b.constant_u32(tile);
    let tile_minus_1 = b.constant_u32(tile - 1);
    let zero_u = b.constant_u32(0);
    let zero_f = b.constant_f32(0.0);

    let local_row_base = b.mul(&lid_y, &tile_u);
    let local_idx = b.add(&local_row_base, &lid_x);

    let acc = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    b.assign(&acc, &zero_f);

    let k_padded = b.add(&k_dim, &tile_minus_1);
    let num_tiles = b.div(&k_padded, &tile_u);

    let t = b.local_variable(ElemType::U32, VectorWidth::Scalar);
    b.loop_range(&t, &zero_u, &num_tiles, 1, |b| {
        let t_offset = b.mul(&t, &tile_u);
        let a_col = b.add(&t_offset, &lid_x);
        let b_row = b.add(&t_offset, &lid_y);

        // Zero-pad shared memory tiles before guarded global reads
        b.store_shared(&tile_a, &local_idx, &zero_f);
        b.store_shared(&tile_b, &local_idx, &zero_f);

        let valid_row = b.binary_op(BinaryOperator::LessThan, &row, &m);
        let valid_a_col = b.binary_op(BinaryOperator::LessThan, &a_col, &k_dim);
        conditional(b, &valid_row, |b| {
            conditional(b, &valid_a_col, |b| {
                let a_row_offset = b.mul(&row, &k_dim);
                let a_idx = b.add(&a_row_offset, &a_col);
                let av = b.load_global(&a, &a_idx);
                b.store_shared(&tile_a, &local_idx, &av);
            });
        });

        let valid_b_row = b.binary_op(BinaryOperator::LessThan, &b_row, &k_dim);
        let valid_col = b.binary_op(BinaryOperator::LessThan, &col, &n);
        conditional(b, &valid_b_row, |b| {
            conditional(b, &valid_col, |b| {
                let b_row_offset = b.mul(&b_row, &n);
                let b_idx = b.add(&b_row_offset, &col);
                let bv = b.load_global(&w, &b_idx);
                b.store_shared(&tile_b, &local_idx, &bv);
            });
        });

        b.sync_workgroup();

        let k_inner = b.local_variable(ElemType::U32, VectorWidth::Scalar);
        b.loop_range(&k_inner, &zero_u, &tile_u, 1, |b| {
            let s4_idx = b.add(&local_row_base, &k_inner);
            let k_row = b.mul(&k_inner, &tile_u);
            let s5_idx = b.add(&k_row, &lid_x);
            let av = b.load_shared(&tile_a, &s4_idx);
            let bv = b.load_shared(&tile_b, &s5_idx);
            let sum = b.fma(&av, &bv, &acc);
            b.assign(&acc, &sum);
        });

        b.sync_workgroup();
    });

    let valid_row = b.binary_op(BinaryOperator::LessThan, &row, &m);
    let valid_col = b.binary_op(BinaryOperator::LessThan, &col, &n);
    conditional(&mut b, &valid_row, |b| {
        conditional(b, &valid_col, |b| {
            let out_row = b.mul(&row, &n);
            let ci = b.add(&out_row, &col);
            b.store_global(&out, &ci, &acc);
        });
    });

    b.build()
}

/// Dedicated M=1 GEMV decode kernel (`C[1, N] = A[1, K] * B[K, N]`).
/// All 64 threads in workgroup `wid.x = col` collaborate along the inner
/// dimension `K` and reduce in shared memory so 0 threads sit idle when M=1.
pub fn gemv_ir() -> KernelIR {
    let mut b = KernelBuilder::new("gemv_decode_64");
    b.set_local_size(64, 1, 1);

    let x = b.input_tensor("a", ElemType::F32, VectorWidth::Scalar);
    let w = b.input_tensor("b", ElemType::F32, VectorWidth::Scalar);
    let dims = b.input_tensor("dims", ElemType::U32, VectorWidth::Scalar);
    let out = b.output_tensor("c", ElemType::F32, VectorWidth::Scalar);

    let shared = b.shared_memory("partial", ElemType::F32, 64);

    let col = b.builtin(BuiltinVariable::WorkgroupId(Axis::X));
    let lid = b.builtin(BuiltinVariable::LocalInvocationId(Axis::X));

    let k_dim = dim(&mut b, &dims, 1);
    let n_dim = dim(&mut b, &dims, 2);

    let zero_u = b.constant_u32(0);
    let stride_u = b.constant_u32(64);
    let c63_u = b.constant_u32(63);
    let zero_f = b.constant_f32(0.0);

    let acc = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    b.assign(&acc, &zero_f);

    let k_padded = b.add(&k_dim, &c63_u);
    let num_chunks = b.div(&k_padded, &stride_u);
    let step = b.local_variable(ElemType::U32, VectorWidth::Scalar);

    b.loop_range(&step, &zero_u, &num_chunks, 1, |b| {
        let base_k = b.mul(&step, &stride_u);
        let k_idx = b.add(&base_k, &lid);
        let valid_k = b.binary_op(BinaryOperator::LessThan, &k_idx, &k_dim);
        let valid_col = b.binary_op(BinaryOperator::LessThan, &col, &n_dim);
        conditional(b, &valid_k, |b| {
            conditional(b, &valid_col, |b| {
                let xv = b.load_global(&x, &k_idx);
                let w_row = b.mul(&k_idx, &n_dim);
                let w_idx = b.add(&w_row, &col);
                let wv = b.load_global(&w, &w_idx);
                let sum = b.fma(&xv, &wv, &acc);
                b.assign(&acc, &sum);
            });
        });
    });

    b.store_shared(&shared, &lid, &acc);
    b.sync_workgroup();

    for width in [32, 16, 8, 4, 2, 1] {
        let w_u = b.constant_u32(width);
        let active = b.binary_op(BinaryOperator::LessThan, &lid, &w_u);
        conditional(&mut b, &active, |b| {
            let other = b.add(&lid, &w_u);
            let lhs = b.load_shared(&shared, &lid);
            let rhs = b.load_shared(&shared, &other);
            let sum = b.add(&lhs, &rhs);
            b.store_shared(&shared, &lid, &sum);
        });
        b.sync_workgroup();
    }

    let is_lane0 = b.binary_op(BinaryOperator::Equal, &lid, &zero_u);
    let valid_col = b.binary_op(BinaryOperator::LessThan, &col, &n_dim);
    conditional(&mut b, &is_lane0, |b| {
        conditional(b, &valid_col, |b| {
            let total = b.load_shared(&shared, &zero_u);
            b.store_global(&out, &col, &total);
        });
    });

    b.build()
}

/// Generates a true workgroup-tiled WGSL GEMM compute shader (`C[M, N] = A[M, K] * B[K, N]`)
/// with identical bindings (`b0`, `b1`, `b2`, `b3`) to the CubeCL harness.
///
/// - `tile_size = 16` -> workgroup `[16, 16, 1]`, shared bytes = `2048` (2 * 256 * 4B)
/// - `tile_size = 32` -> workgroup `[32, 32, 1]`, shared bytes = `8192` (2 * 1024 * 4B)
pub fn build_tiled_gemm_wgsl(tile_size: u32) -> (String, u32) {
    let tile = if tile_size == 32 { 32u32 } else { 16u32 };
    let tile_elems = tile * tile;
    let shared_bytes = tile_elems * 4 * 2; // tileA + tileB in f32

    let wgsl = format!(
        r#"@group(0) @binding(0) var<storage, read> b0: array<f32>;
@group(0) @binding(1) var<storage, read> b1: array<f32>;
@group(0) @binding(2) var<storage, read> b2: array<u32>;
@group(0) @binding(3) var<storage, read_write> b3: array<f32>;

var<workgroup> tile_a: array<f32, {tile_elems}>;
var<workgroup> tile_b: array<f32, {tile_elems}>;

@compute @workgroup_size({tile}, {tile}, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {{
    let m_dim: u32 = b2[0u];
    let k_dim: u32 = b2[1u];
    let n_dim: u32 = b2[2u];

    let row: u32 = gid.y;
    let col: u32 = gid.x;
    let local_idx: u32 = lid.y * {tile}u + lid.x;

    var acc: f32 = 0.0f;
    let num_tiles: u32 = (k_dim + {tile_minus_1}u) / {tile}u;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {{
        let a_col: u32 = t * {tile}u + lid.x;
        let b_row: u32 = t * {tile}u + lid.y;

        if (row < m_dim && a_col < k_dim) {{
            tile_a[local_idx] = b0[row * k_dim + a_col];
        }} else {{
            tile_a[local_idx] = 0.0f;
        }}

        if (b_row < k_dim && col < n_dim) {{
            tile_b[local_idx] = b1[b_row * n_dim + col];
        }} else {{
            tile_b[local_idx] = 0.0f;
        }}

        workgroupBarrier();

        let local_row_base: u32 = lid.y * {tile}u;
        for (var k: u32 = 0u; k < {tile}u; k = k + 1u) {{
            acc = fma(
                tile_a[local_row_base + k],
                tile_b[k * {tile}u + lid.x],
                acc
            );
        }}

        workgroupBarrier();
    }}

    if (row < m_dim && col < n_dim) {{
        b3[row * n_dim + col] = acc;
    }}
}}
"#,
        tile = tile,
        tile_elems = tile_elems,
        tile_minus_1 = tile - 1,
    );

    (wgsl, shared_bytes)
}
/// One output per workgroup. All lanes participate in every barrier; out-of-range
/// lanes contribute zero. Host sums the partials for the initial probe API.
pub fn reduction_ir() -> KernelIR {
    let mut b = KernelBuilder::new("sum_partials");
    b.set_local_size(64, 1, 1);
    let x = b.input_tensor("x", ElemType::F32, VectorWidth::Scalar);
    let dims = b.input_tensor("dims", ElemType::U32, VectorWidth::Scalar);
    let out = b.output_tensor("sum", ElemType::F32, VectorWidth::Scalar);
    let shared = b.shared_memory("scratch", ElemType::F32, 64);
    let gid = b.builtin(BuiltinVariable::GlobalInvocationId(Axis::X));
    let lid = b.builtin(BuiltinVariable::LocalInvocationId(Axis::X));
    let wid = b.builtin(BuiltinVariable::WorkgroupId(Axis::X));
    let n = dim(&mut b, &dims, 0);
    let zero = b.constant_f32(0.0);
    b.store_shared(&shared, &lid, &zero);
    let valid = b.binary_op(BinaryOperator::LessThan, &gid, &n);
    conditional(&mut b, &valid, |b| {
        let v = b.load_global(&x, &gid);
        b.store_shared(&shared, &lid, &v);
    });
    b.sync_workgroup();
    for width in [32, 16, 8, 4, 2, 1] {
        let width = b.constant_u32(width);
        let active = b.binary_op(BinaryOperator::LessThan, &lid, &width);
        conditional(&mut b, &active, |b| {
            let other = b.add(&lid, &width);
            let x = b.load_shared(&shared, &lid);
            let y = b.load_shared(&shared, &other);
            let sum = b.add(&x, &y);
            b.store_shared(&shared, &lid, &sum);
        });
        b.sync_workgroup();
    }
    let zero = b.constant_u32(0);
    let first = b.binary_op(BinaryOperator::Equal, &lid, &zero);
    conditional(&mut b, &first, |b| {
        let sum = b.load_shared(&shared, &zero);
        b.store_global(&out, &wid, &sum);
    });
    b.build()
}
fn bytes<T: bytemuck::Pod>(x: &[T]) -> Vec<u8> {
    bytemuck::cast_slice(x).to_vec()
}
fn output(result: wgsl::Execution) -> Vec<f32> {
    result.outputs[0]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes(*c))
        .collect()
}
fn dimension(n: usize) -> wgsl::Result<u32> {
    u32::try_from(n).map_err(|_| wgsl::CompileError::Execution("dimension exceeds u32".into()))
}
pub async fn gemm(
    engine: &crate::compute::WgpuEngine,
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> wgsl::Result<Vec<f32>> {
    gemm_tiled(engine, a, b, m, k, n, 16, 16).await
}

pub async fn gemm_tiled(
    engine: &crate::compute::WgpuEngine,
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    tile_m: u32,
    tile_n: u32,
) -> wgsl::Result<Vec<f32>> {
    if m == 0
        || k == 0
        || n == 0
        || m.checked_mul(k) != Some(a.len())
        || k.checked_mul(n) != Some(b.len())
    {
        return Err(wgsl::CompileError::Execution(
            "invalid GEMM dimensions".into(),
        ));
    }
    let dims = [dimension(m)?, dimension(k)?, dimension(n)?];
    let a_bytes: &[u8] = bytemuck::cast_slice(a);
    let b_bytes: &[u8] = bytemuck::cast_slice(b);
    let dims_bytes: &[u8] = bytemuck::cast_slice(&dims);

    // Fast path for single-token autoregressive decode (M = 1)
    if m == 1 && k >= 64 {
        let kernel = wgsl::compile(&gemv_ir())?;
        return Ok(output(
            kernel
                .execute_slices(
                    engine,
                    &[a_bytes, b_bytes, dims_bytes],
                    &[n],
                    [dims[2], 1, 1],
                )
                .await?,
        ));
    }

    let tile_m = tile_m.max(1);
    let tile_n = tile_n.max(1);
    let kernel = wgsl::compile(&gemm_ir_tiled(tile_m, tile_n))?;
    Ok(output(
        kernel
            .execute_slices(
                engine,
                &[a_bytes, b_bytes, dims_bytes],
                &[m.checked_mul(n)
                    .ok_or_else(|| wgsl::CompileError::Execution("output size overflow".into()))?],
                [dims[2].div_ceil(tile_n), dims[0].div_ceil(tile_m), 1],
            )
            .await?,
    ))
}
pub async fn fma(
    engine: &crate::compute::WgpuEngine,
    x: &[f32],
    a: &[f32],
    b: &[f32],
) -> wgsl::Result<Vec<f32>> {
    if x.is_empty() || x.len() != a.len() || x.len() != b.len() {
        return Err(wgsl::CompileError::Execution(
            "invalid FMA dimensions".into(),
        ));
    }
    let n = dimension(x.len())?;
    Ok(output(
        wgsl::compile(&fma_ir())?
            .execute(
                engine,
                &[bytes(x), bytes(a), bytes(b), bytes(&[n])],
                &[x.len()],
                [n.div_ceil(64), 1, 1],
            )
            .await?,
    ))
}

/// Executes the causal scaled-dot-product score stage for one attention head.
/// `q` and `k` are row-major `[seq_len, head_dim]`; the result is
/// `[seq_len, seq_len]` with future keys masked to zero.
pub async fn flash_attention_scores(
    engine: &crate::compute::WgpuEngine,
    q: &[f32],
    k: &[f32],
    seq_len: usize,
    head_dim: usize,
) -> wgsl::Result<Vec<f32>> {
    flash_attention_scores_tiled(engine, q, k, seq_len, head_dim, 16).await
}

/// Executes the score stage with an explicit square workgroup tile.  The portable
/// probe and UI expose 16x16 and 32x32 variants so occupancy can be compared across
/// Metal and Vulkan adapters without changing the numerical kernel body.
pub async fn flash_attention_scores_tiled(
    engine: &crate::compute::WgpuEngine,
    q: &[f32],
    k: &[f32],
    seq_len: usize,
    head_dim: usize,
    tile: u32,
) -> wgsl::Result<Vec<f32>> {
    if seq_len == 0
        || head_dim == 0
        || seq_len.checked_mul(head_dim) != Some(q.len())
        || q.len() != k.len()
        || !matches!(tile, 16 | 32)
    {
        return Err(wgsl::CompileError::Execution(
            "invalid attention score dimensions".into(),
        ));
    }
    let seq = dimension(seq_len)?;
    let head = dimension(head_dim)?;
    let mut ir = super::kernel::FlashAttentionScoreKernel::build_ir(head);
    ir.local_workgroup_size = [tile, tile, 1];
    let kernel = wgsl::compile(&ir)?;
    let result = kernel
        .execute(
            engine,
            &[bytes(q), bytes(k), bytes(&[seq])],
            &[seq_len.checked_mul(seq_len).ok_or_else(|| {
                wgsl::CompileError::Execution("attention output size overflow".into())
            })?],
            [seq.div_ceil(tile), seq.div_ceil(tile), 1],
        )
        .await?;
    Ok(output(result))
}

/// Executes causal attention with an online softmax accumulator. Unlike the
/// score probe above, this path never materializes a `[seq_len, seq_len]`
/// matrix and is suitable for autoregressive decode rows.
pub async fn flash_attention(
    engine: &crate::compute::WgpuEngine,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    head_dim: usize,
) -> wgsl::Result<Vec<f32>> {
    let elements = seq_len.checked_mul(head_dim);
    if seq_len == 0
        || head_dim == 0
        || head_dim > 256
        || elements != Some(q.len())
        || q.len() != k.len()
        || q.len() != v.len()
    {
        return Err(wgsl::CompileError::Execution(
            "invalid attention dimensions".into(),
        ));
    }
    let dims = [
        dimension(seq_len)?,
        dimension(head_dim)?,
        dimension(seq_len)?,
        0,
    ];
    let kernel = wgsl::compile(&super::kernel::FlashAttentionKernel::build_ir(dimension(
        head_dim,
    )?))?;
    let result = kernel
        .execute(
            engine,
            &[bytes(q), bytes(k), bytes(v), bytes(&dims)],
            &[q.len()],
            [dims[0], 1, 1],
        )
        .await?;
    Ok(output(result))
}

/// Executes one decode query against a longer cached K/V sequence. The
/// `query_offset` is the absolute position of the query row in that cache.
pub async fn flash_attention_decode(
    engine: &crate::compute::WgpuEngine,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    kv_len: usize,
    head_dim: usize,
    query_offset: usize,
) -> wgsl::Result<Vec<f32>> {
    let cache_elements = kv_len.checked_mul(head_dim);
    if kv_len == 0
        || head_dim == 0
        || head_dim > 256
        || q.len() != head_dim
        || cache_elements != Some(k_cache.len())
        || k_cache.len() != v_cache.len()
        || query_offset >= kv_len
    {
        return Err(wgsl::CompileError::Execution(
            "invalid attention decode dimensions".into(),
        ));
    }
    let dims = [
        1,
        dimension(head_dim)?,
        dimension(kv_len)?,
        dimension(query_offset)?,
    ];
    let kernel = wgsl::compile(&super::kernel::FlashAttentionKernel::build_ir(dimension(
        head_dim,
    )?))?;
    let result = kernel
        .execute(
            engine,
            &[bytes(q), bytes(k_cache), bytes(v_cache), bytes(&dims)],
            &[head_dim],
            [1, 1, 1],
        )
        .await?;
    Ok(output(result))
}

/// Executes the fused RMSNorm + rotary-position embedding kernel. Inputs are
/// row-major activations `[seq_len, d_model]`, per-channel `gamma`, and packed
/// cosine/sine tables `[seq_len, d_model / 2]`.
pub async fn rmsnorm_rope(
    engine: &crate::compute::WgpuEngine,
    x: &[f32],
    gamma: &[f32],
    cos: &[f32],
    sin: &[f32],
    seq_len: usize,
    d_model: usize,
    eps: f32,
) -> wgsl::Result<Vec<f32>> {
    if seq_len == 0
        || d_model == 0
        || d_model > 256
        || !d_model.is_multiple_of(2)
        || seq_len.checked_mul(d_model) != Some(x.len())
        || gamma.len() != d_model
        || cos.len() != seq_len.saturating_mul(d_model / 2)
        || sin.len() != cos.len()
    {
        return Err(wgsl::CompileError::Execution(
            "invalid RMSNorm/RoPE dimensions".into(),
        ));
    }
    let dims = [
        dimension(seq_len)?,
        dimension(d_model)?,
        dimension(d_model / 2)?,
    ];
    let kernel = wgsl::compile(&super::kernel::RmsNormRopeKernel::build_ir(
        dimension(d_model)?,
        eps,
    ))?;
    let result = kernel
        .execute(
            engine,
            &[bytes(x), bytes(gamma), bytes(cos), bytes(sin), bytes(&dims)],
            &[x.len()],
            [dims[0], 1, 1],
        )
        .await?;
    Ok(output(result))
}

pub async fn sum(engine: &crate::compute::WgpuEngine, x: &[f32]) -> wgsl::Result<f32> {
    if x.is_empty() {
        return Err(wgsl::CompileError::Execution("empty reduction".into()));
    }
    let n = dimension(x.len())?;
    let groups = n.div_ceil(64);
    Ok(output(
        wgsl::compile(&reduction_ir())?
            .execute(
                engine,
                &[bytes(x), bytes(&[n])],
                &[groups as usize],
                [groups, 1, 1],
            )
            .await?,
    )
    .iter()
    .sum())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_tiled_gemm_wgsl_validation_and_shared_bytes() {
        let (wgsl_16, shared_16) = build_tiled_gemm_wgsl(16);
        assert_eq!(shared_16, 2048);
        let module_16 = naga::front::wgsl::parse_str(&wgsl_16).expect("parse wgsl 16x16");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module_16)
        .expect("validate wgsl 16x16");

        let (wgsl_32, shared_32) = build_tiled_gemm_wgsl(32);
        assert_eq!(shared_32, 8192);
        let module_32 = naga::front::wgsl::parse_str(&wgsl_32).expect("parse wgsl 32x32");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module_32)
        .expect("validate wgsl 32x32");
    }

    #[test]
    fn test_gemm_ir_tiled_has_shared_memory() {
        let ir = gemm_ir_tiled(16, 16);
        let compiled = wgsl::compile(&ir).expect("compile gemm_ir_tiled");
        assert_eq!(compiled.shared_bytes(), 2048);
    }
}
