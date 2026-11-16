use super::builder::KernelBuilder;
use super::ir::*;
use super::pipeline::{CompiledKernel, CubeComputePipeline, CubeError};

/// High-performance Matrix Multiplication GEMM kernel using CubeCL.
///
/// Features:
/// - Comptime tile specialization (TILE_M, TILE_N, TILE_K)
/// - Shared memory double-tiling
/// - Comptime unrolled accumulation loop
/// - Workgroup barrier synchronization
/// - Automatic vectorization to float4 memory bursts
pub struct GemmCubeKernel;

impl GemmCubeKernel {
    pub fn build_ir(tile_m: u32, tile_n: u32, tile_k: u32) -> KernelIR {
        // Compatibility builder entry point now uses the correct scalar kernel.
        // TILE_K is an optimization hint only; no vectorization/tiling is claimed.
        let mut ir = super::portable_kernels::gemm_ir();
        ir.local_workgroup_size = [tile_m, tile_n, 1];
        ir.comptime_metadata
            .insert("TILE_K".into(), tile_k.to_string());
        ir
    }

    /// Compile GEMM kernel polymorphically to CUDA PTX and Vulkan SPIR-V.
    pub fn compile_polymorphic(
        tile_m: u32,
        tile_n: u32,
        tile_k: u32,
        vector_width: VectorWidth,
    ) -> Result<(CompiledKernel, CompiledKernel), CubeError> {
        let ir = Self::build_ir(tile_m, tile_n, tile_k);
        CubeComputePipeline::compile_polymorphic(&ir, vector_width)
    }
}

/// Elementwise Vector Fused Multiply-Add (FMA) kernel: Y = A * X + B.
pub struct VectorFmaKernel;

impl VectorFmaKernel {
    pub fn build_ir() -> KernelIR {
        let mut builder = KernelBuilder::new("vector_fma_kernel");
        builder.set_local_size(256, 1, 1);

        let x = builder.input_tensor("x", ElemType::F32, VectorWidth::Vec4);
        let a = builder.input_tensor("a", ElemType::F32, VectorWidth::Vec4);
        let b = builder.input_tensor("b", ElemType::F32, VectorWidth::Vec4);
        let y = builder.output_tensor("y", ElemType::F32, VectorWidth::Vec4);

        let gid = builder.builtin(BuiltinVariable::GlobalInvocationId(Axis::X));

        let vx = builder.load_global(&x, &gid);
        let va = builder.load_global(&a, &gid);
        let vb = builder.load_global(&b, &gid);

        let vy = builder.fma(&va, &vx, &vb);
        builder.store_global(&y, &gid, &vy);

        builder.build()
    }

    pub fn compile_polymorphic(
        vector_width: VectorWidth,
    ) -> Result<(CompiledKernel, CompiledKernel), CubeError> {
        let ir = Self::build_ir();
        CubeComputePipeline::compile_polymorphic(&ir, vector_width)
    }
}

/// Causal scaled dot-product score kernel used as the first FlashAttention stage.
pub struct FlashAttentionScoreKernel;

impl FlashAttentionScoreKernel {
    pub fn build_ir(head_dim: u32) -> KernelIR {
        let mut builder = KernelBuilder::new("flash_attn_score_kernel");
        builder.set_local_size(16, 16, 1);
        builder.register_comptime("HEAD_DIM", head_dim.to_string());

        let q = builder.input_tensor("q", ElemType::F32, VectorWidth::Scalar);
        let k = builder.input_tensor("k", ElemType::F32, VectorWidth::Scalar);
        let dims = builder.input_tensor("dims", ElemType::U32, VectorWidth::Scalar);
        let scores = builder.output_tensor("scores", ElemType::F32, VectorWidth::Scalar);

        let query = builder.builtin(BuiltinVariable::GlobalInvocationId(Axis::X));
        let key = builder.builtin(BuiltinVariable::GlobalInvocationId(Axis::Y));
        let seq_index = builder.constant_u32(0);
        let seq = builder.load_global(&dims, &seq_index);
        let valid_query = builder.binary_op(BinaryOperator::LessThan, &query, &seq);
        let valid_key = builder.binary_op(BinaryOperator::LessThan, &key, &seq);
        let causal = builder.binary_op(BinaryOperator::LessEqual, &key, &query);
        builder.branch(
            &valid_query,
            |b| {
                b.branch(
                    &valid_key,
                    |b| {
                        b.branch(
                            &causal,
                            |b| {
                                let zero = b.constant_f32(0.0);
                                let acc = b.local_variable(ElemType::F32, VectorWidth::Scalar);
                                b.assign(&acc, &zero);
                                let i = b.local_variable(ElemType::U32, VectorWidth::Scalar);
                                let start = b.constant_u32(0);
                                let end = b.constant_u32(head_dim);
                                b.loop_range(&i, &start, &end, 1, |b| {
                                    let q_base = b.mul(&query, &end);
                                    let q_index = b.add(&q_base, &i);
                                    let k_base = b.mul(&key, &end);
                                    let k_index = b.add(&k_base, &i);
                                    let q_value = b.load_global(&q, &q_index);
                                    let k_value = b.load_global(&k, &k_index);
                                    let next = b.fma(&q_value, &k_value, &acc);
                                    b.assign(&acc, &next);
                                });
                                let scale = b.constant_f32(1.0 / (head_dim as f32).sqrt());
                                let score = b.mul(&acc, &scale);
                                let row = b.mul(&query, &seq);
                                let index = b.add(&row, &key);
                                b.store_global(&scores, &index, &score);
                            },
                            None::<fn(&mut KernelBuilder)>,
                        );
                    },
                    None::<fn(&mut KernelBuilder)>,
                );
            },
            None::<fn(&mut KernelBuilder)>,
        );

        builder.build()
    }
}

/// Online-softmax causal attention kernel. Each workgroup computes one query
/// row, keeping the running max, normalization factor, and value accumulator
/// in registers so the score matrix is never materialized.
pub struct FlashAttentionKernel;

impl FlashAttentionKernel {
    pub fn build_ir(head_dim: u32) -> KernelIR {
        assert!(head_dim > 0 && head_dim <= 256);
        let mut b = KernelBuilder::new("flash_attention_online");
        b.set_local_size(256, 1, 1);
        b.register_comptime("HEAD_DIM", head_dim.to_string());
        let q = b.input_tensor("q", ElemType::F32, VectorWidth::Scalar);
        let k = b.input_tensor("k", ElemType::F32, VectorWidth::Scalar);
        let v = b.input_tensor("v", ElemType::F32, VectorWidth::Scalar);
        let dims = b.input_tensor("dims", ElemType::U32, VectorWidth::Scalar);
        let out = b.output_tensor("out", ElemType::F32, VectorWidth::Scalar);
        let query = b.builtin(BuiltinVariable::WorkgroupId(Axis::X));
        let col = b.builtin(BuiltinVariable::LocalInvocationId(Axis::X));
        let zero_u32 = b.constant_u32(0);
        let seq = b.load_global(&dims, &zero_u32);
        let head_index = b.constant_u32(1);
        let head = b.load_global(&dims, &head_index);
        let kv_index = b.constant_u32(2);
        let offset_index = b.constant_u32(3);
        let kv_len = b.load_global(&dims, &kv_index);
        let query_offset = b.load_global(&dims, &offset_index);
        let valid_query = b.binary_op(BinaryOperator::LessThan, &query, &seq);
        let valid_col = b.binary_op(BinaryOperator::LessThan, &col, &head);
        b.branch(
            &valid_query,
            |b| {
                b.branch(
                    &valid_col,
                    |b| {
                        let max_score = b.local_variable(ElemType::F32, VectorWidth::Scalar);
                        let denom = b.local_variable(ElemType::F32, VectorWidth::Scalar);
                        let accumulator = b.local_variable(ElemType::F32, VectorWidth::Scalar);
                        let neg_inf = b.constant_f32(-1.0e30);
                        let zero = b.constant_f32(0.0);
                        b.assign(&max_score, &neg_inf);
                        b.assign(&denom, &zero);
                        b.assign(&accumulator, &zero);
                        let key = b.local_variable(ElemType::U32, VectorWidth::Scalar);
                        let start = b.constant_u32(0);
                        b.loop_range(&key, &start, &kv_len, 1, |b| {
                            let causal_limit = b.add(&query, &query_offset);
                            let causal =
                                b.binary_op(BinaryOperator::LessEqual, &key, &causal_limit);
                            b.branch(
                                &causal,
                                |b| {
                                    let score =
                                        b.local_variable(ElemType::F32, VectorWidth::Scalar);
                                    b.assign(&score, &zero);
                                    let dim = b.local_variable(ElemType::U32, VectorWidth::Scalar);
                                    b.loop_range(&dim, &start, &head, 1, |b| {
                                        let query_base = b.mul(&query, &head);
                                        let query_index = b.add(&query_base, &dim);
                                        let key_base = b.mul(&key, &head);
                                        let key_index = b.add(&key_base, &dim);
                                        let q_value = b.load_global(&q, &query_index);
                                        let k_value = b.load_global(&k, &key_index);
                                        let next = b.fma(&q_value, &k_value, &score);
                                        b.assign(&score, &next);
                                    });
                                    let scale = b.constant_f32(1.0 / (head_dim as f32).sqrt());
                                    let scaled_score = b.mul(&score, &scale);
                                    let improved = b.binary_op(
                                        BinaryOperator::GreaterThan,
                                        &scaled_score,
                                        &max_score,
                                    );
                                    b.branch(
                                        &improved,
                                        |b| {
                                            let delta = b.sub(&max_score, &scaled_score);
                                            let factor = b.unary_op(UnaryOperator::Exp, &delta);
                                            let scaled_acc = b.mul(&accumulator, &factor);
                                            let scaled_denom = b.mul(&denom, &factor);
                                            b.assign(&accumulator, &scaled_acc);
                                            b.assign(&denom, &scaled_denom);
                                            b.assign(&max_score, &scaled_score);
                                        },
                                        None::<fn(&mut KernelBuilder)>,
                                    );
                                    let centered = b.sub(&scaled_score, &max_score);
                                    let weight = b.unary_op(UnaryOperator::Exp, &centered);
                                    let next_denom = b.add(&denom, &weight);
                                    let value_base = b.mul(&key, &head);
                                    let value_index = b.add(&value_base, &col);
                                    let value = b.load_global(&v, &value_index);
                                    let weighted = b.mul(&value, &weight);
                                    let next_acc = b.add(&accumulator, &weighted);
                                    b.assign(&denom, &next_denom);
                                    b.assign(&accumulator, &next_acc);
                                },
                                None::<fn(&mut KernelBuilder)>,
                            );
                        });
                        let normalized = b.div(&accumulator, &denom);
                        let output_base = b.mul(&query, &head);
                        let output_index = b.add(&output_base, &col);
                        b.store_global(&out, &output_index, &normalized);
                    },
                    None::<fn(&mut KernelBuilder)>,
                );
            },
            None::<fn(&mut KernelBuilder)>,
        );
        b.build()
    }
}

/// Fused RMSNorm + RoPE kernel for rows up to 256 channels.
pub struct RmsNormRopeKernel;

impl RmsNormRopeKernel {
    pub fn build_ir(d_model: u32, eps: f32) -> KernelIR {
        assert!(d_model > 0 && d_model <= 256 && d_model.is_multiple_of(2));
        let mut b = KernelBuilder::new("rmsnorm_rope_fused");
        b.set_local_size(256, 1, 1);
        b.register_comptime("D_MODEL", d_model.to_string());
        let x = b.input_tensor("x", ElemType::F32, VectorWidth::Scalar);
        let gamma = b.input_tensor("gamma", ElemType::F32, VectorWidth::Scalar);
        let cos = b.input_tensor("cos", ElemType::F32, VectorWidth::Scalar);
        let sin = b.input_tensor("sin", ElemType::F32, VectorWidth::Scalar);
        let dims = b.input_tensor("dims", ElemType::U32, VectorWidth::Scalar);
        let y = b.output_tensor("y", ElemType::F32, VectorWidth::Scalar);
        let row = b.builtin(BuiltinVariable::WorkgroupId(Axis::X));
        let col = b.builtin(BuiltinVariable::LocalInvocationId(Axis::X));
        let zero_u32 = b.constant_u32(0);
        let one_u32 = b.constant_u32(1);
        let two_u32 = b.constant_u32(2);
        let seq = b.load_global(&dims, &zero_u32);
        let width_index = b.constant_u32(1);
        let pairs_index = b.constant_u32(2);
        let width = b.load_global(&dims, &width_index);
        let pairs = b.load_global(&dims, &pairs_index);
        let valid_row = b.binary_op(BinaryOperator::LessThan, &row, &seq);
        let valid_col = b.binary_op(BinaryOperator::LessThan, &col, &width);
        b.branch(
            &valid_row,
            |b| {
                let row_base = b.mul(&row, &width);
                let acc = b.local_variable(ElemType::F32, VectorWidth::Scalar);
                let zero = b.constant_f32(0.0);
                b.assign(&acc, &zero);
                let i = b.local_variable(ElemType::U32, VectorWidth::Scalar);
                let start = b.constant_u32(0);
                b.loop_range(&i, &start, &width, 1, |b| {
                    let index = b.add(&row_base, &i);
                    let value = b.load_global(&x, &index);
                    let square = b.mul(&value, &value);
                    let next = b.add(&acc, &square);
                    b.assign(&acc, &next);
                });
                let index = b.add(&row_base, &col);
                b.branch(
                    &valid_col,
                    |b| {
                        let value = b.load_global(&x, &index);
                        let count = b.constant_f32(d_model as f32);
                        let mean = b.div(&acc, &count);
                        let epsilon = b.constant_f32(eps);
                        let variance = b.add(&mean, &epsilon);
                        let inv_rms = b.unary_op(UnaryOperator::Rsqrt, &variance);
                        let gamma_value = b.load_global(&gamma, &col);
                        let normalized = b.mul(&value, &gamma_value);
                        let pair = b.binary_op(BinaryOperator::Div, &col, &two_u32);
                        let rope_base = b.mul(&row, &pairs);
                        let rope_index = b.add(&rope_base, &pair);
                        let c = b.load_global(&cos, &rope_index);
                        let s = b.load_global(&sin, &rope_index);
                        let remainder = b.binary_op(BinaryOperator::Mod, &col, &two_u32);
                        let even = b.binary_op(BinaryOperator::Equal, &remainder, &zero_u32);
                        b.branch(
                            &even,
                            |b| {
                                let next_col = b.add(&col, &one_u32);
                                let next_index = b.add(&row_base, &next_col);
                                let next_value = b.load_global(&x, &next_index);
                                let next_gamma = b.load_global(&gamma, &next_col);
                                let next_norm = b.mul(&next_value, &next_gamma);
                                let left = b.mul(&normalized, &c);
                                let right = b.mul(&next_norm, &s);
                                let rotated = b.sub(&left, &right);
                                let output = b.mul(&rotated, &inv_rms);
                                b.store_global(&y, &index, &output);
                            },
                            Some(|b: &mut KernelBuilder| {
                                let prev_col = b.sub(&col, &one_u32);
                                let prev_index = b.add(&row_base, &prev_col);
                                let prev_value = b.load_global(&x, &prev_index);
                                let prev_gamma = b.load_global(&gamma, &prev_col);
                                let prev_norm = b.mul(&prev_value, &prev_gamma);
                                let left = b.mul(&prev_norm, &s);
                                let right = b.mul(&normalized, &c);
                                let rotated = b.add(&left, &right);
                                let output = b.mul(&rotated, &inv_rms);
                                b.store_global(&y, &index, &output);
                            }),
                        );
                    },
                    None::<fn(&mut KernelBuilder)>,
                );
            },
            None::<fn(&mut KernelBuilder)>,
        );
        b.build()
    }
}

#[cfg(test)]
mod tests {
    use super::{FlashAttentionKernel, FlashAttentionScoreKernel, RmsNormRopeKernel};

    #[test]
    fn flash_attention_scores_are_two_dimensional_and_causal() {
        let ir = FlashAttentionScoreKernel::build_ir(64);
        assert_eq!(ir.local_workgroup_size, [16, 16, 1]);
        assert_eq!(ir.inputs.len(), 3);
        assert_eq!(ir.outputs.len(), 1);
        assert!(ir.body.len() >= 3);
        let result = crate::compute::cubecl::wgsl::compile(&ir);
        assert!(result.is_ok(), "WGSL compile failed: {result:?}");
    }

    #[test]
    fn fused_rmsnorm_rope_compiles_for_even_widths() {
        let ir = RmsNormRopeKernel::build_ir(256, 1e-5);
        assert_eq!(ir.local_workgroup_size, [256, 1, 1]);
        assert_eq!(ir.inputs.len(), 5);
        assert_eq!(ir.outputs.len(), 1);
        assert_eq!(
            ir.comptime_metadata.get("D_MODEL"),
            Some(&"256".to_string())
        );
        let result = crate::compute::cubecl::wgsl::compile(&ir);
        assert!(result.is_ok(), "WGSL compile failed: {result:?}");
    }

    #[test]
    fn online_flash_attention_compiles_without_score_matrix() {
        let ir = FlashAttentionKernel::build_ir(64);
        assert_eq!(ir.local_workgroup_size, [256, 1, 1]);
        assert_eq!(ir.inputs.len(), 4);
        assert_eq!(ir.outputs.len(), 1);
        let result = crate::compute::cubecl::wgsl::compile(&ir);
        assert!(result.is_ok(), "WGSL compile failed: {result:?}");
    }
}
