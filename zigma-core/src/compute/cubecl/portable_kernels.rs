//! Scalar FP32 kernels expressed exclusively in Zigma's builder IR.
use super::{builder::KernelBuilder, ir::*, wgsl};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelKey {
    EmbedLookup,
    RmsNorm,
    GemvRowMajor,
    GemvTransposed,
    GemmTiled(u32, u32),
    GemmTiledTransposed(u32),
    RopeKvAppend,
    FlashAttentionMultiHead(u32),
    FlashAttentionOnline(u32),
    FlashAttentionScore(u32, u32),
    SwiGlu,
    ResidualAdd,
    Fma,
    FmaVec4,
    Reduction,
    RmsNormRope(u32, u32),
}

pub fn grid_1d_over_workgroups(count: u32) -> [u32; 3] {
    if count <= 1 {
        [1, 1, 1]
    } else if count <= 65535 {
        [count, 1, 1]
    } else {
        let x = count.div_ceil(65535).clamp(256, 65535);
        [x, count.div_ceil(x), 1]
    }
}

fn flat_global_id_64(b: &mut KernelBuilder) -> Variable {
    let wid_x = b.builtin(BuiltinVariable::WorkgroupId(Axis::X));
    let wid_y = b.builtin(BuiltinVariable::WorkgroupId(Axis::Y));
    let nwg_x = b.builtin(BuiltinVariable::NumWorkgroups(Axis::X));
    let lid = b.builtin(BuiltinVariable::LocalInvocationId(Axis::X));
    let c64 = b.constant_u32(64);
    let wid_row = b.mul(&wid_y, &nwg_x);
    let flat_wid = b.add(&wid_row, &wid_x);
    let wg_base = b.mul(&flat_wid, &c64);
    b.add(&wg_base, &lid)
}

pub fn build_ir_for_key(key: KernelKey) -> KernelIR {
    match key {
        KernelKey::EmbedLookup => embed_lookup_ir(),
        KernelKey::RmsNorm => rmsnorm_ir(),
        KernelKey::GemvRowMajor => gemv_ir(),
        KernelKey::GemvTransposed => gemv_transposed_ir(),
        KernelKey::GemmTiled(tm, tn) => gemm_ir_tiled(tm, tn),
        KernelKey::GemmTiledTransposed(tile) => gemm_tiled_transposed_ir(tile),
        KernelKey::RopeKvAppend => rope_kv_append_ir(),
        KernelKey::FlashAttentionMultiHead(wg) => flash_attention_multihead_ir(wg),
        KernelKey::FlashAttentionOnline(head_dim) => {
            super::kernel::FlashAttentionKernel::build_ir(head_dim)
        }
        KernelKey::FlashAttentionScore(head_dim, tile) => {
            let mut ir = super::kernel::FlashAttentionScoreKernel::build_ir(head_dim);
            ir.local_workgroup_size = [tile, tile, 1];
            ir
        }
        KernelKey::SwiGlu => swiglu_ir(),
        KernelKey::ResidualAdd => residual_add_ir(),
        KernelKey::Fma => fma_ir(),
        KernelKey::FmaVec4 => fma_vec4_ir(),
        KernelKey::Reduction => reduction_ir(),
        KernelKey::RmsNormRope(d_model, eps_bits) => {
            super::kernel::RmsNormRopeKernel::build_ir(d_model, f32::from_bits(eps_bits))
        }
    }
}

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
    let gid = flat_global_id_64(&mut b);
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

/// Vectorized 128-bit `vec4<f32>` FMA kernel: `y[i] = a[i] * x[i] + c[i]` over `dims[0]` vec4 chunks.
pub fn fma_vec4_ir() -> KernelIR {
    let mut b = KernelBuilder::new("vector_fma_vec4");
    b.set_local_size(64, 1, 1);
    let x = b.input_tensor("x", ElemType::F32, VectorWidth::Vec4);
    let a = b.input_tensor("a", ElemType::F32, VectorWidth::Vec4);
    let c = b.input_tensor("c", ElemType::F32, VectorWidth::Vec4);
    let dims = b.input_tensor("dims", ElemType::U32, VectorWidth::Scalar);
    let y = b.output_tensor("y", ElemType::F32, VectorWidth::Vec4);
    let gid = flat_global_id_64(&mut b);
    let n_vec4 = dim(&mut b, &dims, 0);
    let valid = b.binary_op(BinaryOperator::LessThan, &gid, &n_vec4);
    conditional(&mut b, &valid, |b| {
        let xv = b.load_global(&x, &gid);
        let av = b.load_global(&a, &gid);
        let cv = b.load_global(&c, &gid);
        let res = b.fma(&av, &xv, &cv);
        b.store_global(&y, &gid, &res);
    });
    b.build()
}

pub fn gemm_ir() -> KernelIR {
    gemm_ir_tiled(16, 16)
}

pub fn gemm_ir_tiled(tile_m: u32, tile_n: u32) -> KernelIR {
    let mut b = KernelBuilder::new("gemm");
    let tile = tile_m.max(tile_n).max(1);
    let tile_stride = tile + 1;
    b.set_local_size(tile, tile, 1);

    let a = b.input_tensor("a", ElemType::F32, VectorWidth::Scalar);
    let w = b.input_tensor("b", ElemType::F32, VectorWidth::Scalar);
    let dims = b.input_tensor("dims", ElemType::U32, VectorWidth::Scalar);
    let out = b.output_tensor("c", ElemType::F32, VectorWidth::Scalar);

    // Allocate +1 column-padded on-chip workgroup tile memory to eliminate shared bank conflicts.
    let tile_elems = (tile * tile_stride) as usize;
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
    let tile_stride_u = b.constant_u32(tile_stride);
    let tile_minus_1 = b.constant_u32(tile - 1);
    let zero_u = b.constant_u32(0);
    let zero_f = b.constant_f32(0.0);

    let local_row_base = b.mul(&lid_y, &tile_stride_u);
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
            let k_row = b.mul(&k_inner, &tile_stride_u);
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
/// Uses 2D workgroup grid addressing (`col = wid.y * nwg.x + wid.x`) so vocabularies
/// larger than 65,535 stay within WebGPU's per-dimension dispatch limit.
pub fn gemv_ir() -> KernelIR {
    let mut b = KernelBuilder::new("gemv_decode_64");
    b.set_local_size(64, 1, 1);

    let x = b.input_tensor("a", ElemType::F32, VectorWidth::Scalar);
    let w = b.input_tensor("b", ElemType::F32, VectorWidth::Scalar);
    let dims = b.input_tensor("dims", ElemType::U32, VectorWidth::Scalar);
    let out = b.output_tensor("c", ElemType::F32, VectorWidth::Scalar);

    let shared = b.shared_memory("partial", ElemType::F32, 64);

    let wid_x = b.builtin(BuiltinVariable::WorkgroupId(Axis::X));
    let wid_y = b.builtin(BuiltinVariable::WorkgroupId(Axis::Y));
    let nwg_x = b.builtin(BuiltinVariable::NumWorkgroups(Axis::X));
    let wid_row = b.mul(&wid_y, &nwg_x);
    let col = b.add(&wid_row, &wid_x);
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

/// Coalesced 4x K-unrolled M=1 GEMV decode kernel (`out[col] = dot(a[0..K], w_t[col, 0..K])`)
/// where weights `w_t` are pre-transposed `[N, K]`. Uses 4 independent FMA accumulators to
/// hide GPU pipeline latency and hoists bounds checks out of the inner K loop.
pub fn gemv_transposed_ir() -> KernelIR {
    let mut b = KernelBuilder::new("gemv_transposed_64_unroll4");
    b.set_local_size(64, 1, 1);

    let x = b.input_tensor("a", ElemType::F32, VectorWidth::Scalar);
    let w_t = b.input_tensor("w_t", ElemType::F32, VectorWidth::Scalar);
    let dims = b.input_tensor("dims", ElemType::U32, VectorWidth::Scalar);
    let out = b.output_tensor("c", ElemType::F32, VectorWidth::Scalar);

    let shared = b.shared_memory("partial", ElemType::F32, 64);

    let wid_x = b.builtin(BuiltinVariable::WorkgroupId(Axis::X));
    let wid_y = b.builtin(BuiltinVariable::WorkgroupId(Axis::Y));
    let nwg_x = b.builtin(BuiltinVariable::NumWorkgroups(Axis::X));
    let wid_row = b.mul(&wid_y, &nwg_x);
    let col = b.add(&wid_row, &wid_x);
    let lid = b.builtin(BuiltinVariable::LocalInvocationId(Axis::X));

    let k_dim = dim(&mut b, &dims, 1);
    let n_dim = dim(&mut b, &dims, 2);

    let zero_u = b.constant_u32(0);
    let c64 = b.constant_u32(64);
    let c128 = b.constant_u32(128);
    let c192 = b.constant_u32(192);
    let stride_u = b.constant_u32(256);
    let c255_u = b.constant_u32(255);
    let zero_f = b.constant_f32(0.0);

    let acc0 = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    let acc1 = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    let acc2 = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    let acc3 = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    b.assign(&acc0, &zero_f);
    b.assign(&acc1, &zero_f);
    b.assign(&acc2, &zero_f);
    b.assign(&acc3, &zero_f);

    let valid_col = b.binary_op(BinaryOperator::LessThan, &col, &n_dim);
    let w_base = b.mul(&col, &k_dim);
    let k_padded = b.add(&k_dim, &c255_u);
    let num_chunks = b.div(&k_padded, &stride_u);
    let step = b.local_variable(ElemType::U32, VectorWidth::Scalar);

    b.loop_range(&step, &zero_u, &num_chunks, 1, |b| {
        conditional(b, &valid_col, |b| {
            let chunk_base = b.mul(&step, &stride_u);
            let k0 = b.add(&chunk_base, &lid);
            let k1 = b.add(&k0, &c64);
            let k2 = b.add(&k0, &c128);
            let k3 = b.add(&k0, &c192);

            let fast_ok = b.binary_op(BinaryOperator::LessThan, &k3, &k_dim);
            b.branch(
                &fast_ok,
                |b| {
                    let x0 = b.load_global(&x, &k0);
                    let x1 = b.load_global(&x, &k1);
                    let x2 = b.load_global(&x, &k2);
                    let x3 = b.load_global(&x, &k3);

                    let wi0 = b.add(&w_base, &k0);
                    let wi1 = b.add(&w_base, &k1);
                    let wi2 = b.add(&w_base, &k2);
                    let wi3 = b.add(&w_base, &k3);

                    let w0 = b.load_global(&w_t, &wi0);
                    let w1 = b.load_global(&w_t, &wi1);
                    let w2 = b.load_global(&w_t, &wi2);
                    let w3 = b.load_global(&w_t, &wi3);

                    let s0 = b.fma(&x0, &w0, &acc0);
                    let s1 = b.fma(&x1, &w1, &acc1);
                    let s2 = b.fma(&x2, &w2, &acc2);
                    let s3 = b.fma(&x3, &w3, &acc3);
                    b.assign(&acc0, &s0);
                    b.assign(&acc1, &s1);
                    b.assign(&acc2, &s2);
                    b.assign(&acc3, &s3);
                },
                Some(|b: &mut KernelBuilder| {
                    let ok0 = b.binary_op(BinaryOperator::LessThan, &k0, &k_dim);
                    conditional(b, &ok0, |b| {
                        let x0 = b.load_global(&x, &k0);
                        let wi0 = b.add(&w_base, &k0);
                        let w0 = b.load_global(&w_t, &wi0);
                        let s0 = b.fma(&x0, &w0, &acc0);
                        b.assign(&acc0, &s0);
                    });
                    let ok1 = b.binary_op(BinaryOperator::LessThan, &k1, &k_dim);
                    conditional(b, &ok1, |b| {
                        let x1 = b.load_global(&x, &k1);
                        let wi1 = b.add(&w_base, &k1);
                        let w1 = b.load_global(&w_t, &wi1);
                        let s1 = b.fma(&x1, &w1, &acc1);
                        b.assign(&acc1, &s1);
                    });
                    let ok2 = b.binary_op(BinaryOperator::LessThan, &k2, &k_dim);
                    conditional(b, &ok2, |b| {
                        let x2 = b.load_global(&x, &k2);
                        let wi2 = b.add(&w_base, &k2);
                        let w2 = b.load_global(&w_t, &wi2);
                        let s2 = b.fma(&x2, &w2, &acc2);
                        b.assign(&acc2, &s2);
                    });
                }),
            );
        });
    });

    let sum01 = b.add(&acc0, &acc1);
    let sum23 = b.add(&acc2, &acc3);
    let acc = b.add(&sum01, &sum23);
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
    conditional(&mut b, &is_lane0, |b| {
        conditional(b, &valid_col, |b| {
            let total = b.load_shared(&shared, &zero_u);
            b.store_global(&out, &col, &total);
        });
    });

    b.build()
}

/// Bank-conflict-free workgroup-tiled GEMM for batched prefill against transposed `[N, K]` weights:
/// `C[M, N] = A[M, K] * W_T[N, K]^T` with +1 column-padded shared tiles.
pub fn gemm_tiled_transposed_ir(tile: u32) -> KernelIR {
    let mut b = KernelBuilder::new("gemm_transposed");
    let tile = tile.max(1);
    let tile_stride = tile + 1;
    b.set_local_size(tile, tile, 1);

    let a = b.input_tensor("a", ElemType::F32, VectorWidth::Scalar);
    let w_t = b.input_tensor("w_t", ElemType::F32, VectorWidth::Scalar);
    let dims = b.input_tensor("dims", ElemType::U32, VectorWidth::Scalar);
    let out = b.output_tensor("c", ElemType::F32, VectorWidth::Scalar);

    let tile_elems = (tile * tile_stride) as usize;
    let tile_a = b.shared_memory("tile_a", ElemType::F32, tile_elems);
    let tile_b = b.shared_memory("tile_b", ElemType::F32, tile_elems);

    let m = dim(&mut b, &dims, 0);
    let k_dim = dim(&mut b, &dims, 1);
    let n = dim(&mut b, &dims, 2);

    let col = b.builtin(BuiltinVariable::GlobalInvocationId(Axis::X));
    let row = b.builtin(BuiltinVariable::GlobalInvocationId(Axis::Y));
    let lid_x = b.builtin(BuiltinVariable::LocalInvocationId(Axis::X));
    let lid_y = b.builtin(BuiltinVariable::LocalInvocationId(Axis::Y));
    let wid_x = b.builtin(BuiltinVariable::WorkgroupId(Axis::X));

    let tile_u = b.constant_u32(tile);
    let tile_stride_u = b.constant_u32(tile_stride);
    let tile_minus_1 = b.constant_u32(tile - 1);
    let zero_u = b.constant_u32(0);
    let zero_f = b.constant_f32(0.0);

    let local_row_base = b.mul(&lid_y, &tile_stride_u);
    let local_idx = b.add(&local_row_base, &lid_x);
    let b_block_base = b.mul(&wid_x, &tile_u);
    let b_n = b.add(&b_block_base, &lid_y);
    let out_col_base = b.mul(&lid_x, &tile_stride_u);

    let acc = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    b.assign(&acc, &zero_f);

    let k_padded = b.add(&k_dim, &tile_minus_1);
    let num_tiles = b.div(&k_padded, &tile_u);

    let t = b.local_variable(ElemType::U32, VectorWidth::Scalar);
    b.loop_range(&t, &zero_u, &num_tiles, 1, |b| {
        let t_offset = b.mul(&t, &tile_u);
        let k_pos = b.add(&t_offset, &lid_x);

        b.store_shared(&tile_a, &local_idx, &zero_f);
        b.store_shared(&tile_b, &local_idx, &zero_f);

        let valid_row = b.binary_op(BinaryOperator::LessThan, &row, &m);
        let valid_k = b.binary_op(BinaryOperator::LessThan, &k_pos, &k_dim);
        conditional(b, &valid_row, |b| {
            conditional(b, &valid_k, |b| {
                let a_row_offset = b.mul(&row, &k_dim);
                let a_idx = b.add(&a_row_offset, &k_pos);
                let av = b.load_global(&a, &a_idx);
                b.store_shared(&tile_a, &local_idx, &av);
            });
        });

        let valid_bn = b.binary_op(BinaryOperator::LessThan, &b_n, &n);
        conditional(b, &valid_bn, |b| {
            conditional(b, &valid_k, |b| {
                let b_row_offset = b.mul(&b_n, &k_dim);
                let b_idx = b.add(&b_row_offset, &k_pos);
                let bv = b.load_global(&w_t, &b_idx);
                b.store_shared(&tile_b, &local_idx, &bv);
            });
        });

        b.sync_workgroup();

        let k_inner = b.local_variable(ElemType::U32, VectorWidth::Scalar);
        b.loop_range(&k_inner, &zero_u, &tile_u, 1, |b| {
            let sa_idx = b.add(&local_row_base, &k_inner);
            let sb_idx = b.add(&out_col_base, &k_inner);
            let av = b.load_shared(&tile_a, &sa_idx);
            let bv = b.load_shared(&tile_b, &sb_idx);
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

/// Token embedding table lookup: `out[s, d] = embeddings[min(tokens[s], vocab-1), d]`.
pub fn embed_lookup_ir() -> KernelIR {
    let mut b = KernelBuilder::new("embed_lookup");
    b.set_local_size(64, 1, 1);

    let tokens = b.input_tensor("tokens", ElemType::U32, VectorWidth::Scalar);
    let embeddings = b.input_tensor("embeddings", ElemType::F32, VectorWidth::Scalar);
    let dims = b.input_tensor("dims", ElemType::U32, VectorWidth::Scalar);
    let out = b.output_tensor("out", ElemType::F32, VectorWidth::Scalar);

    let seq_len = dim(&mut b, &dims, 0);
    let d_model = dim(&mut b, &dims, 1);
    let vocab_size = dim(&mut b, &dims, 2);

    let tid = b.builtin(BuiltinVariable::GlobalInvocationId(Axis::X));
    let s = b.builtin(BuiltinVariable::WorkgroupId(Axis::Y));
    let one_u = b.constant_u32(1);

    let valid_s = b.binary_op(BinaryOperator::LessThan, &s, &seq_len);
    let valid_d = b.binary_op(BinaryOperator::LessThan, &tid, &d_model);
    conditional(&mut b, &valid_s, |b| {
        conditional(b, &valid_d, |b| {
            let raw_tok = b.load_global(&tokens, &s);
            let max_tok = b.sub(&vocab_size, &one_u);
            let tok = b.local_variable(ElemType::U32, VectorWidth::Scalar);
            b.assign(&tok, &raw_tok);
            let oob = b.binary_op(BinaryOperator::GreaterEqual, &raw_tok, &vocab_size);
            conditional(b, &oob, |b| {
                b.assign(&tok, &max_tok);
            });
            let src_row = b.mul(&tok, &d_model);
            let src_idx = b.add(&src_row, &tid);
            let dst_row = b.mul(&s, &d_model);
            let dst_idx = b.add(&dst_row, &tid);
            let val = b.load_global(&embeddings, &src_idx);
            b.store_global(&out, &dst_idx, &val);
        });
    });

    b.build()
}

/// Unified 4x-unrolled RMSNorm with parallel workgroup tree reduction across arbitrary `d_model`.
pub fn rmsnorm_ir() -> KernelIR {
    let mut b = KernelBuilder::new("rmsnorm_64_unroll4");
    b.set_local_size(64, 1, 1);

    let x = b.input_tensor("x", ElemType::F32, VectorWidth::Scalar);
    let gamma = b.input_tensor("gamma", ElemType::F32, VectorWidth::Scalar);
    let dims = b.input_tensor("dims", ElemType::U32, VectorWidth::Scalar);
    let params = b.input_tensor("params", ElemType::F32, VectorWidth::Scalar);
    let out = b.output_tensor("out", ElemType::F32, VectorWidth::Scalar);

    let shared = b.shared_memory("partial_sq", ElemType::F32, 64);

    let row = b.builtin(BuiltinVariable::WorkgroupId(Axis::X));
    let lid = b.builtin(BuiltinVariable::LocalInvocationId(Axis::X));

    let zero_u = b.constant_u32(0);
    let one_u = b.constant_u32(1);
    let c64 = b.constant_u32(64);
    let c128 = b.constant_u32(128);
    let c192 = b.constant_u32(192);
    let stride_u = b.constant_u32(256);
    let c255_u = b.constant_u32(255);
    let zero_f = b.constant_f32(0.0);

    let seq_len = b.load_global(&dims, &zero_u);
    let d_model = b.load_global(&dims, &one_u);
    let inv_d_model = b.load_global(&params, &zero_u);
    let eps = b.load_global(&params, &one_u);

    let valid_row = b.binary_op(BinaryOperator::LessThan, &row, &seq_len);
    let row_base = b.mul(&row, &d_model);
    let acc0 = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    let acc1 = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    let acc2 = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    let acc3 = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    b.assign(&acc0, &zero_f);
    b.assign(&acc1, &zero_f);
    b.assign(&acc2, &zero_f);
    b.assign(&acc3, &zero_f);

    let d_padded = b.add(&d_model, &c255_u);
    let num_chunks = b.div(&d_padded, &stride_u);
    let step = b.local_variable(ElemType::U32, VectorWidth::Scalar);

    b.loop_range(&step, &zero_u, &num_chunks, 1, |b| {
        conditional(b, &valid_row, |b| {
            let chunk_base = b.mul(&step, &stride_u);
            let k0 = b.add(&chunk_base, &lid);
            let k1 = b.add(&k0, &c64);
            let k2 = b.add(&k0, &c128);
            let k3 = b.add(&k0, &c192);
            let fast_ok = b.binary_op(BinaryOperator::LessThan, &k3, &d_model);
            b.branch(
                &fast_ok,
                |b| {
                    let idx0 = b.add(&row_base, &k0);
                    let idx1 = b.add(&row_base, &k1);
                    let idx2 = b.add(&row_base, &k2);
                    let idx3 = b.add(&row_base, &k3);
                    let v0 = b.load_global(&x, &idx0);
                    let v1 = b.load_global(&x, &idx1);
                    let v2 = b.load_global(&x, &idx2);
                    let v3 = b.load_global(&x, &idx3);
                    let s0 = b.fma(&v0, &v0, &acc0);
                    let s1 = b.fma(&v1, &v1, &acc1);
                    let s2 = b.fma(&v2, &v2, &acc2);
                    let s3 = b.fma(&v3, &v3, &acc3);
                    b.assign(&acc0, &s0);
                    b.assign(&acc1, &s1);
                    b.assign(&acc2, &s2);
                    b.assign(&acc3, &s3);
                },
                Some(|b: &mut KernelBuilder| {
                    let ok0 = b.binary_op(BinaryOperator::LessThan, &k0, &d_model);
                    conditional(b, &ok0, |b| {
                        let idx0 = b.add(&row_base, &k0);
                        let v0 = b.load_global(&x, &idx0);
                        let s0 = b.fma(&v0, &v0, &acc0);
                        b.assign(&acc0, &s0);
                    });
                    let ok1 = b.binary_op(BinaryOperator::LessThan, &k1, &d_model);
                    conditional(b, &ok1, |b| {
                        let idx1 = b.add(&row_base, &k1);
                        let v1 = b.load_global(&x, &idx1);
                        let s1 = b.fma(&v1, &v1, &acc1);
                        b.assign(&acc1, &s1);
                    });
                    let ok2 = b.binary_op(BinaryOperator::LessThan, &k2, &d_model);
                    conditional(b, &ok2, |b| {
                        let idx2 = b.add(&row_base, &k2);
                        let v2 = b.load_global(&x, &idx2);
                        let s2 = b.fma(&v2, &v2, &acc2);
                        b.assign(&acc2, &s2);
                    });
                }),
            );
        });
    });

    let sum01 = b.add(&acc0, &acc1);
    let sum23 = b.add(&acc2, &acc3);
    let sum_sq = b.add(&sum01, &sum23);
    b.store_shared(&shared, &lid, &sum_sq);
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

    let total_sq = b.load_shared(&shared, &zero_u);
    let mean_sq = b.mul(&total_sq, &inv_d_model);
    let variance = b.add(&mean_sq, &eps);
    let inv_rms = b.unary_op(UnaryOperator::Rsqrt, &variance);

    let step2 = b.local_variable(ElemType::U32, VectorWidth::Scalar);
    b.loop_range(&step2, &zero_u, &num_chunks, 1, |b| {
        conditional(b, &valid_row, |b| {
            let chunk_base = b.mul(&step2, &stride_u);
            let k0 = b.add(&chunk_base, &lid);
            let k1 = b.add(&k0, &c64);
            let k2 = b.add(&k0, &c128);
            let k3 = b.add(&k0, &c192);
            let fast_ok = b.binary_op(BinaryOperator::LessThan, &k3, &d_model);
            b.branch(
                &fast_ok,
                |b| {
                    for k_v in [&k0, &k1, &k2, &k3] {
                        let idx = b.add(&row_base, k_v);
                        let xv = b.load_global(&x, &idx);
                        let gv = b.load_global(&gamma, k_v);
                        let scaled = b.mul(&xv, &inv_rms);
                        let out_v = b.mul(&scaled, &gv);
                        b.store_global(&out, &idx, &out_v);
                    }
                },
                Some(|b: &mut KernelBuilder| {
                    for k_v in [&k0, &k1, &k2] {
                        let ok = b.binary_op(BinaryOperator::LessThan, k_v, &d_model);
                        conditional(b, &ok, |b| {
                            let idx = b.add(&row_base, k_v);
                            let xv = b.load_global(&x, &idx);
                            let gv = b.load_global(&gamma, k_v);
                            let scaled = b.mul(&xv, &inv_rms);
                            let out_v = b.mul(&scaled, &gv);
                            b.store_global(&out, &idx, &out_v);
                        });
                    }
                }),
            );
        });
    });

    b.build()
}

/// Fused in-place RoPE rotation on Q, RoPE rotation on K into GPU K-cache,
/// and direct V append into GPU V-cache using a ring slot `abs_pos % max_seq_len`.
pub fn rope_kv_append_ir() -> KernelIR {
    let mut b = KernelBuilder::new("rope_kv_append");
    b.set_local_size(64, 1, 1);

    let rope_cs = b.input_tensor("rope_cs", ElemType::F32, VectorWidth::Scalar);
    let k_in = b.input_tensor("k_in", ElemType::F32, VectorWidth::Scalar);
    let v_in = b.input_tensor("v_in", ElemType::F32, VectorWidth::Scalar);
    let step_dims = b.input_tensor("step_dims", ElemType::U32, VectorWidth::Scalar);

    let q_inout = b.output_tensor("q_inout", ElemType::F32, VectorWidth::Scalar);
    let k_cache = b.output_tensor("k_cache", ElemType::F32, VectorWidth::Scalar);
    let v_cache = b.output_tensor("v_cache", ElemType::F32, VectorWidth::Scalar);

    let seq_len = dim(&mut b, &step_dims, 0);
    let pos_start = dim(&mut b, &step_dims, 1);
    let head_dim = dim(&mut b, &step_dims, 4);
    let d_model = dim(&mut b, &step_dims, 5);
    let max_seq_len = dim(&mut b, &step_dims, 6);

    let pair = b.builtin(BuiltinVariable::GlobalInvocationId(Axis::X));
    let s = b.builtin(BuiltinVariable::WorkgroupId(Axis::Y));
    let one_u = b.constant_u32(1);
    let two_u = b.constant_u32(2);

    let half_d = b.div(&d_model, &two_u);
    let half_hd = b.div(&head_dim, &two_u);

    let valid_s = b.binary_op(BinaryOperator::LessThan, &s, &seq_len);
    let valid_pair = b.binary_op(BinaryOperator::LessThan, &pair, &half_d);
    conditional(&mut b, &valid_s, |b| {
        conditional(b, &valid_pair, |b| {
            let pair_in_head = b.binary_op(BinaryOperator::Mod, &pair, &half_hd);
            let abs_pos = b.add(&pos_start, &s);
            let rope_row = b.mul(&abs_pos, &half_hd);
            let rope_pair_idx = b.add(&rope_row, &pair_in_head);
            let rope_idx0 = b.mul(&rope_pair_idx, &two_u);
            let rope_idx1 = b.add(&rope_idx0, &one_u);
            let c = b.load_global(&rope_cs, &rope_idx0);
            let sn = b.load_global(&rope_cs, &rope_idx1);

            let s_row = b.mul(&s, &d_model);
            let pair_offset = b.mul(&pair, &two_u);
            let act_idx0 = b.add(&s_row, &pair_offset);
            let act_idx1 = b.add(&act_idx0, &one_u);

            let q0 = b.load_global(&q_inout, &act_idx0);
            let q1 = b.load_global(&q_inout, &act_idx1);
            let q0c = b.mul(&q0, &c);
            let q1s = b.mul(&q1, &sn);
            let rq0 = b.sub(&q0c, &q1s);
            let q0s = b.mul(&q0, &sn);
            let q1c = b.mul(&q1, &c);
            let rq1 = b.add(&q0s, &q1c);
            b.store_global(&q_inout, &act_idx0, &rq0);
            b.store_global(&q_inout, &act_idx1, &rq1);

            let k0 = b.load_global(&k_in, &act_idx0);
            let k1 = b.load_global(&k_in, &act_idx1);
            let k0c = b.mul(&k0, &c);
            let k1s = b.mul(&k1, &sn);
            let rk0 = b.sub(&k0c, &k1s);
            let k0s = b.mul(&k0, &sn);
            let k1c = b.mul(&k1, &c);
            let rk1 = b.add(&k0s, &k1c);

            let v0 = b.load_global(&v_in, &act_idx0);
            let v1 = b.load_global(&v_in, &act_idx1);

            let slot = b.binary_op(BinaryOperator::Mod, &abs_pos, &max_seq_len);
            let slot_row = b.mul(&slot, &d_model);
            let cache_idx0 = b.add(&slot_row, &pair_offset);
            let cache_idx1 = b.add(&cache_idx0, &one_u);

            b.store_global(&k_cache, &cache_idx0, &rk0);
            b.store_global(&k_cache, &cache_idx1, &rk1);
            b.store_global(&v_cache, &cache_idx0, &v0);
            b.store_global(&v_cache, &cache_idx1, &v1);
        });
    });

    b.build()
}

/// Multi-head online-softmax FlashAttention over GPU-resident K/V cache.
/// Dispatched with `grid = [num_heads, seq_len, 1]` and workgroup size `[wg, 1, 1]`
/// where `wg` is a power of 2 in `{32, 64, 128, 256}` covering `head_dim`.
/// Computes `dot(q, k)` cooperatively ONCE per key via shared-memory tree reduction.
pub fn flash_attention_multihead_ir(wg: u32) -> KernelIR {
    assert!(matches!(wg, 32 | 64 | 128 | 256));
    let mut b = KernelBuilder::new("flash_attention_multihead");
    b.set_local_size(wg, 1, 1);

    let q = b.input_tensor("q", ElemType::F32, VectorWidth::Scalar);
    let k_cache = b.input_tensor("k_cache", ElemType::F32, VectorWidth::Scalar);
    let v_cache = b.input_tensor("v_cache", ElemType::F32, VectorWidth::Scalar);
    let step_dims = b.input_tensor("step_dims", ElemType::U32, VectorWidth::Scalar);
    let scale_buf = b.input_tensor("scale_buf", ElemType::F32, VectorWidth::Scalar);
    let out = b.output_tensor("out", ElemType::F32, VectorWidth::Scalar);

    let shared_dot = b.shared_memory("shared_dot", ElemType::F32, wg as usize);

    let h = b.builtin(BuiltinVariable::WorkgroupId(Axis::X));
    let query_row = b.builtin(BuiltinVariable::WorkgroupId(Axis::Y));
    let d = b.builtin(BuiltinVariable::LocalInvocationId(Axis::X));

    let zero_u = b.constant_u32(0);
    let one_u = b.constant_u32(1);
    let zero_f = b.constant_f32(0.0);
    let neg_inf = b.constant_f32(-1.0e30);

    let pos_start = b.load_global(&step_dims, &one_u);
    let kv_idx = b.constant_u32(2);
    let hd_idx = b.constant_u32(4);
    let dm_idx = b.constant_u32(5);
    let kv_len = b.load_global(&step_dims, &kv_idx);
    let head_dim = b.load_global(&step_dims, &hd_idx);
    let d_model = b.load_global(&step_dims, &dm_idx);
    let scale = b.load_global(&scale_buf, &zero_u);

    let head_offset = b.mul(&h, &head_dim);
    let q_row_base = b.mul(&query_row, &d_model);
    let q_base = b.add(&q_row_base, &head_offset);

    let valid_d = b.binary_op(BinaryOperator::LessThan, &d, &head_dim);
    let q_val = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    b.assign(&q_val, &zero_f);
    conditional(&mut b, &valid_d, |b| {
        let q_idx = b.add(&q_base, &d);
        let raw_q = b.load_global(&q, &q_idx);
        let scaled_q = b.mul(&raw_q, &scale);
        b.assign(&q_val, &scaled_q);
    });

    // limit = min(kv_len, pos_start + query_row + 1)
    let limit = b.local_variable(ElemType::U32, VectorWidth::Scalar);
    let causal_end = b.add(&pos_start, &query_row);
    let causal_end = b.add(&causal_end, &one_u);
    b.assign(&limit, &kv_len);
    let use_causal = b.binary_op(BinaryOperator::LessThan, &causal_end, &kv_len);
    conditional(&mut b, &use_causal, |b| {
        b.assign(&limit, &causal_end);
    });

    let max_score = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    let denom = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    let accumulator = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    b.assign(&max_score, &neg_inf);
    b.assign(&denom, &zero_f);
    b.assign(&accumulator, &zero_f);

    let key = b.local_variable(ElemType::U32, VectorWidth::Scalar);
    b.loop_range(&key, &zero_u, &limit, 1, |b| {
        let k_row_base = b.mul(&key, &d_model);
        let kv_base = b.add(&k_row_base, &head_offset);

        let prod = b.local_variable(ElemType::F32, VectorWidth::Scalar);
        b.assign(&prod, &zero_f);
        conditional(b, &valid_d, |b| {
            let k_idx = b.add(&kv_base, &d);
            let k_val = b.load_global(&k_cache, &k_idx);
            let p = b.mul(&q_val, &k_val);
            b.assign(&prod, &p);
        });
        b.store_shared(&shared_dot, &d, &prod);
        b.sync_workgroup();

        let mut width = wg / 2;
        while width >= 1 {
            let w_u = b.constant_u32(width);
            let active = b.binary_op(BinaryOperator::LessThan, &d, &w_u);
            conditional(b, &active, |b| {
                let other = b.add(&d, &w_u);
                let lhs = b.load_shared(&shared_dot, &d);
                let rhs = b.load_shared(&shared_dot, &other);
                let sum = b.add(&lhs, &rhs);
                b.store_shared(&shared_dot, &d, &sum);
            });
            b.sync_workgroup();
            width /= 2;
        }

        let scaled_score = b.load_shared(&shared_dot, &zero_u);

        let improved = b.binary_op(BinaryOperator::GreaterThan, &scaled_score, &max_score);
        conditional(b, &improved, |b| {
            let delta = b.sub(&max_score, &scaled_score);
            let factor = b.unary_op(UnaryOperator::Exp, &delta);
            let scaled_acc = b.mul(&accumulator, &factor);
            let scaled_denom = b.mul(&denom, &factor);
            b.assign(&accumulator, &scaled_acc);
            b.assign(&denom, &scaled_denom);
            b.assign(&max_score, &scaled_score);
        });

        let centered = b.sub(&scaled_score, &max_score);
        let weight = b.unary_op(UnaryOperator::Exp, &centered);
        let next_denom = b.add(&denom, &weight);
        b.assign(&denom, &next_denom);

        conditional(b, &valid_d, |b| {
            let v_idx = b.add(&kv_base, &d);
            let v_val = b.load_global(&v_cache, &v_idx);
            let next_acc = b.fma(&v_val, &weight, &accumulator);
            b.assign(&accumulator, &next_acc);
        });

        // Wait before next key overwrites shared_dot
        b.sync_workgroup();
    });

    conditional(&mut b, &valid_d, |b| {
        let out_val = b.local_variable(ElemType::F32, VectorWidth::Scalar);
        b.assign(&out_val, &zero_f);
        let has_denom = b.binary_op(BinaryOperator::GreaterThan, &denom, &zero_f);
        conditional(b, &has_denom, |b| {
            let normalized = b.div(&accumulator, &denom);
            b.assign(&out_val, &normalized);
        });
        let out_idx = b.add(&q_base, &d);
        b.store_global(&out, &out_idx, &out_val);
    });

    b.build()
}

/// Elementwise SwiGLU in-place: `gate[i] = (gate[i] / (1.0 + exp(-gate[i]))) * up[i]`.
pub fn swiglu_ir() -> KernelIR {
    let mut b = KernelBuilder::new("swiglu_inplace");
    b.set_local_size(64, 1, 1);

    let up = b.input_tensor("up", ElemType::F32, VectorWidth::Scalar);
    let dims = b.input_tensor("dims", ElemType::U32, VectorWidth::Scalar);
    let gate = b.output_tensor("gate_inout", ElemType::F32, VectorWidth::Scalar);

    let total = dim(&mut b, &dims, 0);
    let wid_x = b.builtin(BuiltinVariable::WorkgroupId(Axis::X));
    let wid_y = b.builtin(BuiltinVariable::WorkgroupId(Axis::Y));
    let nwg_x = b.builtin(BuiltinVariable::NumWorkgroups(Axis::X));
    let lid = b.builtin(BuiltinVariable::LocalInvocationId(Axis::X));
    let c64 = b.constant_u32(64);
    let one_f = b.constant_f32(1.0);

    let wid_row = b.mul(&wid_y, &nwg_x);
    let flat_wid = b.add(&wid_row, &wid_x);
    let wg_base = b.mul(&flat_wid, &c64);
    let idx = b.add(&wg_base, &lid);

    let valid = b.binary_op(BinaryOperator::LessThan, &idx, &total);
    conditional(&mut b, &valid, |b| {
        let g = b.load_global(&gate, &idx);
        let u = b.load_global(&up, &idx);
        let neg_g = b.unary_op(UnaryOperator::Neg, &g);
        let exp_neg_g = b.unary_op(UnaryOperator::Exp, &neg_g);
        let denom = b.add(&one_f, &exp_neg_g);
        let silu = b.div(&g, &denom);
        let res = b.mul(&silu, &u);
        b.store_global(&gate, &idx, &res);
    });

    b.build()
}

/// Elementwise in-place residual add: `x[i] = x[i] + delta[i]`.
pub fn residual_add_ir() -> KernelIR {
    let mut b = KernelBuilder::new("residual_add_inplace");
    b.set_local_size(64, 1, 1);

    let delta = b.input_tensor("delta", ElemType::F32, VectorWidth::Scalar);
    let dims = b.input_tensor("dims", ElemType::U32, VectorWidth::Scalar);
    let x = b.output_tensor("x_inout", ElemType::F32, VectorWidth::Scalar);

    let total = dim(&mut b, &dims, 0);
    let wid_x = b.builtin(BuiltinVariable::WorkgroupId(Axis::X));
    let wid_y = b.builtin(BuiltinVariable::WorkgroupId(Axis::Y));
    let nwg_x = b.builtin(BuiltinVariable::NumWorkgroups(Axis::X));
    let lid = b.builtin(BuiltinVariable::LocalInvocationId(Axis::X));
    let c64 = b.constant_u32(64);

    let wid_row = b.mul(&wid_y, &nwg_x);
    let flat_wid = b.add(&wid_row, &wid_x);
    let wg_base = b.mul(&flat_wid, &c64);
    let idx = b.add(&wg_base, &lid);

    let valid = b.binary_op(BinaryOperator::LessThan, &idx, &total);
    conditional(&mut b, &valid, |b| {
        let xv = b.load_global(&x, &idx);
        let dv = b.load_global(&delta, &idx);
        let sum = b.add(&xv, &dv);
        b.store_global(&x, &idx, &sum);
    });

    b.build()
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
        let (kernel, pipeline) = engine
            .get_or_compile_kernel(KernelKey::GemvRowMajor)
            .map_err(|e| wgsl::CompileError::Execution(e.to_string()))?;
        return Ok(output(
            kernel
                .execute_slices_with_pipeline(
                    engine,
                    &pipeline,
                    &[a_bytes, b_bytes, dims_bytes],
                    &[false, true, false],
                    &[n],
                    grid_1d_over_workgroups(dims[2]),
                )
                .await?,
        ));
    }

    let tile_m = engine.effective_gemm_tile(tile_m.max(1));
    let tile_n = engine.effective_gemm_tile(tile_n.max(1));
    let (kernel, pipeline) = engine
        .get_or_compile_kernel(KernelKey::GemmTiled(tile_m, tile_n))
        .map_err(|e| wgsl::CompileError::Execution(e.to_string()))?;
    Ok(output(
        kernel
            .execute_slices_with_pipeline(
                engine,
                &pipeline,
                &[a_bytes, b_bytes, dims_bytes],
                &[false, true, false],
                &[m.checked_mul(n)
                    .ok_or_else(|| wgsl::CompileError::Execution("output size overflow".into()))?],
                [dims[2].div_ceil(tile_n), dims[0].div_ceil(tile_m), 1],
            )
            .await?,
    ))
}

pub async fn rmsnorm(
    engine: &crate::compute::WgpuEngine,
    x: &[f32],
    gamma: &[f32],
    seq_len: usize,
    d_model: usize,
    eps: f32,
) -> wgsl::Result<Vec<f32>> {
    if seq_len == 0
        || d_model == 0
        || seq_len.checked_mul(d_model) != Some(x.len())
        || gamma.len() != d_model
    {
        return Err(wgsl::CompileError::Execution(
            "invalid RMSNorm dimensions".into(),
        ));
    }
    let dims = [dimension(seq_len)?, dimension(d_model)?];
    let params = [1.0f32 / d_model as f32, eps];
    let (kernel, pipeline) = engine
        .get_or_compile_kernel(KernelKey::RmsNorm)
        .map_err(|e| wgsl::CompileError::Execution(e.to_string()))?;
    let result = kernel
        .execute_slices_with_pipeline(
            engine,
            &pipeline,
            &[
                bytemuck::cast_slice(x),
                bytemuck::cast_slice(gamma),
                bytemuck::cast_slice(&dims),
                bytemuck::cast_slice(&params),
            ],
            &[],
            &[x.len()],
            [dims[0], 1, 1],
        )
        .await?;
    Ok(output(result))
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
    let (kernel, pipeline) = engine
        .get_or_compile_kernel(KernelKey::Fma)
        .map_err(|e| wgsl::CompileError::Execution(e.to_string()))?;
    let n_arr = [n];
    Ok(output(
        kernel
            .execute_slices_with_pipeline(
                engine,
                &pipeline,
                &[
                    bytemuck::cast_slice(x),
                    bytemuck::cast_slice(a),
                    bytemuck::cast_slice(b),
                    bytemuck::cast_slice(&n_arr),
                ],
                &[],
                &[x.len()],
                grid_1d_over_workgroups(n.div_ceil(64)),
            )
            .await?,
    ))
}

/// Vectorized `vec4<f32>` FMA execution on the GPU (128-bit coalesced global loads/stores)
/// for all 4-float aligned prefix elements, plus scalar tail completion when `len % 4 != 0`.
pub async fn fma_vec4(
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
    let vec4_count = x.len() / 4;
    let aligned_elems = vec4_count * 4;
    let mut result = if vec4_count > 0 {
        let count_u = dimension(vec4_count)?;
        let (kernel, pipeline) = engine
            .get_or_compile_kernel(KernelKey::FmaVec4)
            .map_err(|e| wgsl::CompileError::Execution(e.to_string()))?;
        let dims_arr = [count_u];
        output(
            kernel
                .execute_slices_with_pipeline(
                    engine,
                    &pipeline,
                    &[
                        bytemuck::cast_slice(&x[..aligned_elems]),
                        bytemuck::cast_slice(&a[..aligned_elems]),
                        bytemuck::cast_slice(&b[..aligned_elems]),
                        bytemuck::cast_slice(&dims_arr),
                    ],
                    &[],
                    &[aligned_elems],
                    grid_1d_over_workgroups(count_u.div_ceil(64)),
                )
                .await?,
        )
    } else {
        Vec::with_capacity(x.len())
    };
    for idx in aligned_elems..x.len() {
        result.push(a[idx] * x[idx] + b[idx]);
    }
    Ok(result)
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
    let (kernel, pipeline) = engine
        .get_or_compile_kernel(KernelKey::FlashAttentionScore(head, tile))
        .map_err(|e| wgsl::CompileError::Execution(e.to_string()))?;
    let seq_arr = [seq];
    let result = kernel
        .execute_slices_with_pipeline(
            engine,
            &pipeline,
            &[
                bytemuck::cast_slice(q),
                bytemuck::cast_slice(k),
                bytemuck::cast_slice(&seq_arr),
            ],
            &[],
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
    let head_u = dimension(head_dim)?;
    let dims = [dimension(seq_len)?, head_u, dimension(seq_len)?, 0];
    let (kernel, pipeline) = engine
        .get_or_compile_kernel(KernelKey::FlashAttentionOnline(head_u))
        .map_err(|e| wgsl::CompileError::Execution(e.to_string()))?;
    let result = kernel
        .execute_slices_with_pipeline(
            engine,
            &pipeline,
            &[
                bytemuck::cast_slice(q),
                bytemuck::cast_slice(k),
                bytemuck::cast_slice(v),
                bytemuck::cast_slice(&dims),
            ],
            &[],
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
    let head_u = dimension(head_dim)?;
    let dims = [1, head_u, dimension(kv_len)?, dimension(query_offset)?];
    let (kernel, pipeline) = engine
        .get_or_compile_kernel(KernelKey::FlashAttentionOnline(head_u))
        .map_err(|e| wgsl::CompileError::Execution(e.to_string()))?;
    let result = kernel
        .execute_slices_with_pipeline(
            engine,
            &pipeline,
            &[
                bytemuck::cast_slice(q),
                bytemuck::cast_slice(k_cache),
                bytemuck::cast_slice(v_cache),
                bytemuck::cast_slice(&dims),
            ],
            &[],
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
    let d_u = dimension(d_model)?;
    let dims = [dimension(seq_len)?, d_u, dimension(d_model / 2)?];
    let (kernel, pipeline) = engine
        .get_or_compile_kernel(KernelKey::RmsNormRope(d_u, eps.to_bits()))
        .map_err(|e| wgsl::CompileError::Execution(e.to_string()))?;
    let result = kernel
        .execute_slices_with_pipeline(
            engine,
            &pipeline,
            &[
                bytemuck::cast_slice(x),
                bytemuck::cast_slice(gamma),
                bytemuck::cast_slice(cos),
                bytemuck::cast_slice(sin),
                bytemuck::cast_slice(&dims),
            ],
            &[],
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
    let (kernel, pipeline) = engine
        .get_or_compile_kernel(KernelKey::Reduction)
        .map_err(|e| wgsl::CompileError::Execution(e.to_string()))?;
    let n_arr = [n];
    Ok(output(
        kernel
            .execute_slices_with_pipeline(
                engine,
                &pipeline,
                &[bytemuck::cast_slice(x), bytemuck::cast_slice(&n_arr)],
                &[],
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
    fn all_unified_ir_kernels_compile_and_validate() {
        let keys = [
            KernelKey::EmbedLookup,
            KernelKey::RmsNorm,
            KernelKey::GemvRowMajor,
            KernelKey::GemvTransposed,
            KernelKey::GemmTiled(16, 16),
            KernelKey::GemmTiledTransposed(16),
            KernelKey::GemmTiledTransposed(32),
            KernelKey::RopeKvAppend,
            KernelKey::FlashAttentionMultiHead(32),
            KernelKey::FlashAttentionMultiHead(64),
            KernelKey::FlashAttentionMultiHead(128),
            KernelKey::FlashAttentionMultiHead(256),
            KernelKey::SwiGlu,
            KernelKey::ResidualAdd,
            KernelKey::Fma,
            KernelKey::FmaVec4,
            KernelKey::Reduction,
        ];
        for key in keys {
            let ir = build_ir_for_key(key);
            let compiled =
                wgsl::compile(&ir).unwrap_or_else(|e| panic!("failed to compile {key:?}: {e}"));
            assert!(!compiled.source().is_empty());
        }
        assert_eq!(
            wgsl::compile(&gemm_tiled_transposed_ir(16))
                .expect("16x16")
                .shared_bytes(),
            16 * 17 * 8
        );
        assert_eq!(
            wgsl::compile(&gemm_tiled_transposed_ir(32))
                .expect("32x32")
                .shared_bytes(),
            32 * 33 * 8
        );
    }

    #[test]
    fn test_gemm_ir_tiled_has_shared_memory() {
        let ir = gemm_ir_tiled(16, 16);
        let compiled = wgsl::compile(&ir).expect("compile gemm_ir_tiled");
        assert_eq!(compiled.shared_bytes(), 16 * 17 * 8);
    }
}
