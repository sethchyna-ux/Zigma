use zigma_core::compute::{
    cubecl::{ir::*, portable_kernels as kernels, wgsl},
    WgpuEngine,
};
#[test]
fn compiles_all_portable_kernels_and_hashes_body() {
    for ir in [
        kernels::fma_ir(),
        kernels::gemm_ir(),
        kernels::reduction_ir(),
    ] {
        wgsl::compile(&ir).unwrap();
    }
    let mut ir = kernels::fma_ir();
    let old = wgsl::compile(&ir).unwrap().hash().to_owned();
    ir.body.instructions.push(Instruction::Return);
    assert_ne!(old, wgsl::compile(&ir).unwrap().hash());
}
#[test]
fn rejects_invalid_ir() {
    let mut ir = kernels::fma_ir();
    ir.inputs[0].vector_width = VectorWidth::Vec4;
    assert!(wgsl::compile(&ir).is_err());
    let mut ir = kernels::gemm_ir();
    ir.local_workgroup_size[0] = 0;
    assert!(wgsl::compile(&ir).is_err());
    let mut ir = kernels::fma_ir();
    ir.body
        .instructions
        .insert(0, Instruction::Barrier(BarrierKind::SubgroupSync));
    assert!(wgsl::compile(&ir).is_err());
    let mut ir = kernels::fma_ir();
    ir.inputs[0].binding = 99;
    assert!(wgsl::compile(&ir).is_err());
}
#[test]
fn rejects_use_before_definition_and_nonuniform_barriers() {
    use zigma_core::compute::cubecl::KernelBuilder;
    let mut b = KernelBuilder::new("invalid");
    let x = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    let y = b.local_variable(ElemType::F32, VectorWidth::Scalar);
    b.assign(&y, &x);
    assert!(wgsl::compile(&b.build()).is_err());
    let mut b = KernelBuilder::new("divergent");
    let gid = b.builtin(BuiltinVariable::GlobalInvocationId(Axis::X));
    let zero = b.constant_u32(0);
    let cond = b.binary_op(BinaryOperator::Equal, &gid, &zero);
    b.branch(
        &cond,
        |b| b.push_instruction(Instruction::Return),
        None::<fn(&mut KernelBuilder)>,
    );
    b.sync_workgroup();
    assert!(wgsl::compile(&b.build()).is_err());
}
fn near(actual: &[f32], reference: &[f32]) {
    assert_eq!(actual.len(), reference.len());
    for (&a, &b) in actual.iter().zip(reference) {
        assert!(
            a.is_finite() && (a - b).abs() < 1e-4 + 1e-3 * b.abs(),
            "{a} != {b}"
        );
    }
}
// Explicit hardware suite: invoking ignored tests requires real hardware and never skips.
#[tokio::test]
#[ignore = "requires a hardware WGPU adapter; run explicitly on Metal/Vulkan CI"]
async fn hardware_kernels_and_inference_parity() {
    let mut engine = WgpuEngine::new().await.expect("hardware adapter required");
    println!(
        "Adapter: {} ({})",
        engine.adapter_info.name, engine.adapter_info.backend
    );
    for len in [1, 3, 63, 64, 65, 137, 1027] {
        let x: Vec<_> = (0..len).map(|i| i as f32 / 137.0 - 2.0).collect();
        let a = vec![0.5; len];
        let b = vec![-1.0; len];
        near(
            &kernels::fma(&engine, &x, &a, &b).await.unwrap(),
            &x.iter().map(|v| v * 0.5 - 1.0).collect::<Vec<_>>(),
        );
        near(
            &[kernels::sum(&engine, &x).await.unwrap()],
            &[x.iter().sum()],
        );
    }
    for (m, k, n) in [(1, 1, 1), (3, 5, 7), (17, 19, 13), (32, 8, 16)] {
        let a: Vec<_> = (0..m * k).map(|i| i as f32 / 111.0).collect();
        let b: Vec<_> = (0..k * n).map(|i| i as f32 / 117.0 - 1.0).collect();
        let reference = engine.matmul(&a, &b, m, k, n).await.unwrap();
        near(
            &kernels::gemm(&engine, &a, &b, m, k, n).await.unwrap(),
            &reference,
        );
    }
    let cfg = zigma_core::training::TransformerConfig {
        vocab_size: 8,
        d_model: 8,
        num_layers: 1,
        num_heads: 2,
        num_kv_heads: 2,
        d_ff: 12,
        max_seq_len: 8,
        ..Default::default()
    };
    let model = zigma_core::training::TransformerLm::new_seeded(cfg, 7);
    let tokens = [1, 2, 3];
    let expected = model.forward(&tokens);
    engine.custom_kernels = true;
    engine.compare_kernels = true;
    let hidden = model.forward_stage1_gpu(&tokens, 1, &engine).await.unwrap();
    let norm = engine
        .rmsnorm(
            &hidden,
            &model.final_norm.gamma.data,
            3,
            8,
            model.config.rms_norm_eps,
        )
        .await
        .unwrap();
    near(
        &engine
            .matmul(&norm, &model.lm_head.data, 3, 8, 8)
            .await
            .unwrap(),
        &expected,
    );
    let compiled = wgsl::compile(&kernels::fma_ir()).unwrap();
    assert!(compiled
        .execute(&engine, &[], &[1], [1, 1, 1])
        .await
        .is_err());
}
