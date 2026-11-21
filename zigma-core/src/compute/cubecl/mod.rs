pub mod backends;
pub mod builder;
pub mod comptime;
pub mod ir;
pub mod kernel;
pub mod pipeline;
pub mod portable_kernels;
pub mod vectorization;
pub mod wgsl;

// Re-export proc-macro for convenient #[cube(launch)] usage
pub use zigma_cubecl_macros::cube;

pub use backends::{
    CubeBackend, CubeTarget, CudaPtxBackend, CudaPtxTarget, SmArchitecture, VulkanApiVersion,
    VulkanSpirvBackend, VulkanSpirvTarget,
};
pub use builder::KernelBuilder;
pub use comptime::ComptimeSpecializer;
pub use ir::{
    Axis, BarrierKind, BinaryOperator, BuiltinVariable, ElemType, Instruction, KernelArg, KernelIR,
    LiteralValue, MemorySpace, Scope, UnaryOperator, Variable, VariableId, VariableKind,
    VectorWidth,
};
pub use kernel::{
    FlashAttentionKernel, FlashAttentionScoreKernel, GemmCubeKernel, RmsNormRopeKernel,
    VectorFmaKernel,
};
pub use pipeline::{
    CompiledKernel, CubeComputePipeline, CubeError, KernelCache, KernelCacheKey, LaunchConfig,
    LaunchReceipt,
};
pub use portable_kernels::KernelKey;
pub use vectorization::AutoVectorizer;

#[cfg(test)]
mod tests {
    use super::*;

    // Test proc-macro #[cube(launch)] definition
    #[cube(launch)]
    pub fn vector_add_test(#[comptime] vector_factor: usize, #[comptime] unroll_steps: usize) {
        let x = builder.input_tensor("x", ElemType::F32, VectorWidth::Vec4);
        let y = builder.input_tensor("y", ElemType::F32, VectorWidth::Vec4);
        let out = builder.output_tensor("out", ElemType::F32, VectorWidth::Vec4);

        let gid = builder.builtin(BuiltinVariable::GlobalInvocationId(Axis::X));
        let vx = builder.load_global(&x, &gid);
        let vy = builder.load_global(&y, &gid);

        let vout = builder.add(&vx, &vy);
        builder.store_global(&out, &gid, &vout);
    }

    #[test]
    fn test_cube_proc_macro_two_step_expansion() {
        // Step 1 was parsing via syn during compilation.
        // Step 2 is dynamic IR generation when calling build_ir at runtime:
        let ir = vector_add_test::build_ir(4, 2);

        assert_eq!(ir.name, "vector_add_test");
        assert_eq!(ir.inputs.len(), 2);
        assert_eq!(ir.outputs.len(), 1);
        assert_eq!(
            ir.comptime_metadata
                .get("vector_factor")
                .map(|s| s.as_str()),
            Some("4")
        );
        assert_eq!(
            ir.comptime_metadata.get("unroll_steps").map(|s| s.as_str()),
            Some("2")
        );

        // Verify dynamic IR contains expected instructions
        assert!(ir.body.len() >= 4);
    }

    #[test]
    fn test_comptime_specialization_loop_unrolling_and_constant_folding() {
        let mut builder = KernelBuilder::new("comptime_unroll_test");
        let start = builder.constant_u32(0);
        let end = builder.constant_u32(4);
        let iter_var = builder.local_variable(ElemType::U32, VectorWidth::Scalar);

        let c1 = builder.constant_u32(10);
        let c2 = builder.constant_u32(20);

        builder.loop_range(&iter_var, &start, &end, 1, |b_inner| {
            let _sum = b_inner.add(&c1, &c2);
        });

        let raw_ir = builder.build();
        assert_eq!(raw_ir.body.len(), 1); // Contains 1 Loop instruction before comptime pass

        // Run comptime specialization
        let specializer = ComptimeSpecializer::new().with_max_unroll(16);
        let specialized_ir = specializer.specialize(raw_ir);

        // Loop of 4 iterations should be completely unrolled into 4 instructions,
        // and 10 + 20 constant folded!
        assert_eq!(specialized_ir.body.len(), 4);
        for inst in &specialized_ir.body.instructions {
            match inst {
                Instruction::Assign { src, .. } => {
                    assert_eq!(src.as_constant(), Some(&LiteralValue::U32(30)));
                }
                _ => panic!("Expected constant folded assignment"),
            }
        }
    }

    #[test]
    fn test_comptime_branch_pruning() {
        let mut builder = KernelBuilder::new("branch_pruning_test");
        let cond_true = builder.constant_bool(true);
        let cond_false = builder.constant_bool(false);

        let out = builder.output_tensor("out", ElemType::F32, VectorWidth::Scalar);
        let zero = builder.constant_u32(0);
        let one = builder.constant_f32(1.0);
        let two = builder.constant_f32(2.0);

        // Branch 1: True condition -> then branch preserved, else pruned
        builder.branch(
            &cond_true,
            |b| {
                b.store_global(&out, &zero, &one);
            },
            Some(|b: &mut KernelBuilder| {
                b.store_global(&out, &zero, &two);
            }),
        );

        // Branch 2: False condition -> then branch pruned, else preserved
        builder.branch(
            &cond_false,
            |b| {
                b.store_global(&out, &zero, &one);
            },
            Some(|b: &mut KernelBuilder| {
                b.store_global(&out, &zero, &two);
            }),
        );

        let raw_ir = builder.build();
        assert_eq!(raw_ir.body.len(), 2); // 2 Branch instructions before comptime

        let specializer = ComptimeSpecializer::new();
        let specialized_ir = specializer.specialize(raw_ir);

        // Branches must be eliminated and replaced with direct store instructions!
        assert_eq!(specialized_ir.body.len(), 2);
        for inst in &specialized_ir.body.instructions {
            assert!(matches!(inst, Instruction::StoreGlobal { .. }));
        }
    }

    #[test]
    fn test_automatic_vectorization_alignment_deduction() {
        let vectorizer = AutoVectorizer::new().with_max_width(VectorWidth::Vec4);

        // 64-byte aligned, 1024 elements -> Vec4 (128-bit memory bursts)
        let width_aligned = vectorizer.determine_vector_width(ElemType::F32, 64, 1024);
        assert_eq!(width_aligned, VectorWidth::Vec4);

        // 8-byte aligned, 1024 elements -> Vec2
        let width_8byte = vectorizer.determine_vector_width(ElemType::F32, 8, 1024);
        assert_eq!(width_8byte, VectorWidth::Vec2);

        // 4-byte aligned, 1024 elements -> Scalar
        let width_scalar = vectorizer.determine_vector_width(ElemType::F32, 4, 1024);
        assert_eq!(width_scalar, VectorWidth::Scalar);

        // 64-byte aligned, but odd total count (1003) -> cannot vectorize evenly, falls back to Scalar
        let width_odd = vectorizer.determine_vector_width(ElemType::F32, 64, 1003);
        assert_eq!(width_odd, VectorWidth::Scalar);
    }

    #[test]
    fn legacy_backends_reject_unsupported_compilation() {
        let ir = VectorFmaKernel::build_ir();
        assert!(CubeComputePipeline::cuda_default().compile(&ir).is_err());
        assert!(CubeComputePipeline::vulkan_default().compile(&ir).is_err());
    }
}
