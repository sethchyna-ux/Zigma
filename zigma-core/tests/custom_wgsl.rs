use zigma_core::compute::{
    cubecl::{ir::*, portable_kernels as kernels, wgsl},
    WgpuEngine,
};
#[test]
fn compiles_all_portable_kernels_and_hashes_body() {
    for ir in [
        kernels::fma_ir(),
        kernels::fma_vec4_ir(),
        kernels::gemm_ir(),
        kernels::reduction_ir(),
    ] {
        wgsl::compile(&ir).unwrap();
    }
    let fma_src = wgsl::compile(&kernels::fma_ir())
        .unwrap()
        .source()
        .to_owned();
    assert!(fma_src.contains("nwg.x"));
    assert!(fma_src.contains("wid.y"));
    let vec4_src = wgsl::compile(&kernels::fma_vec4_ir())
        .unwrap()
        .source()
        .to_owned();
    assert!(vec4_src.contains("array<vec4<f32>>"));
    assert!(vec4_src.contains("nwg.x"));
    assert!(vec4_src.contains("wid.y"));
    let mut ir = kernels::fma_ir();
    let old = wgsl::compile(&ir).unwrap().hash().to_owned();
    ir.body.instructions.push(Instruction::Return);
    assert_ne!(old, wgsl::compile(&ir).unwrap().hash());
}

#[test]
fn grid_1d_over_workgroups_respects_hardware_dimension_limits() {
    for count in [0u32, 1, 65_535, 65_536, 1_000_000, 100_000_000] {
        let [x, y, z] = kernels::grid_1d_over_workgroups(count);
        assert_eq!(z, 1);
        assert!((1..=65_535).contains(&x), "x={x} out of range for {count}");
        assert!((1..=65_535).contains(&y), "y={y} out of range for {count}");
        if count > 0 {
            assert!(
                u64::from(x) * u64::from(y) >= u64::from(count),
                "{x} * {y} < {count}"
            );
        }
    }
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
fn cpu_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for inner in 0..k {
                acc += a[row * k + inner] * b[inner * n + col];
            }
            out[row * n + col] = acc;
        }
    }
    out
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
            &kernels::fma_vec4(&engine, &x, &a, &b).await.unwrap(),
            &x.iter().map(|v| v * 0.5 - 1.0).collect::<Vec<_>>(),
        );
        near(
            &[kernels::sum(&engine, &x).await.unwrap()],
            &[x.iter().sum()],
        );
    }
    for (m, k, n) in [
        (1, 1, 1),
        (1, 64, 17),
        (1, 128, 33),
        (3, 5, 7),
        (17, 19, 13),
        (32, 8, 16),
        (33, 35, 31),
    ] {
        let a: Vec<_> = (0..m * k).map(|i| i as f32 / 111.0).collect();
        let b: Vec<_> = (0..k * n).map(|i| i as f32 / 117.0 - 1.0).collect();
        let reference = cpu_matmul(&a, &b, m, k, n);
        near(
            &kernels::gemm(&engine, &a, &b, m, k, n).await.unwrap(),
            &reference,
        );
        near(&engine.matmul(&a, &b, m, k, n).await.unwrap(), &reference);
        near(
            &kernels::gemm_tiled(&engine, &a, &b, m, k, n, 32, 32)
                .await
                .unwrap(),
            &reference,
        );
    }
    for (seq_len, head_dim) in [(4usize, 4usize), (19, 16)] {
        let q: Vec<f32> = (0..seq_len * head_dim)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.03)
            .collect();
        let k: Vec<f32> = (0..seq_len * head_dim)
            .map(|i| (11.0 - (i % 23) as f32) * 0.025)
            .collect();
        let v: Vec<f32> = (0..seq_len * head_dim)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.04)
            .collect();

        let mut score_ref = Vec::with_capacity(seq_len * seq_len);
        for query in 0..seq_len {
            for key in 0..seq_len {
                score_ref.push(if key > query {
                    0.0
                } else {
                    (0..head_dim)
                        .map(|d| q[query * head_dim + d] * k[key * head_dim + d])
                        .sum::<f32>()
                        / (head_dim as f32).sqrt()
                });
            }
        }
        near(
            &kernels::flash_attention_scores_tiled(&engine, &q, &k, seq_len, head_dim, 16)
                .await
                .unwrap(),
            &score_ref,
        );
        let res32 =
            kernels::flash_attention_scores_tiled(&engine, &q, &k, seq_len, head_dim, 32).await;
        if engine.device.limits().max_compute_invocations_per_workgroup >= 1024 {
            near(&res32.unwrap(), &score_ref);
        } else {
            assert!(
                res32.is_err(),
                "32x32 score probe must error cleanly on adapters limited below 1024 invocations"
            );
        }

        let mut attn_ref = Vec::with_capacity(seq_len * head_dim);
        for query in 0..seq_len {
            let mut logits = Vec::with_capacity(query + 1);
            for key in 0..=query {
                let s = (0..head_dim)
                    .map(|d| q[query * head_dim + d] * k[key * head_dim + d])
                    .sum::<f32>()
                    / (head_dim as f32).sqrt();
                logits.push(s);
            }
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = logits.iter().map(|&x| (x - max_l).exp()).collect();
            let denom: f32 = weights.iter().sum();
            for col in 0..head_dim {
                attn_ref.push(
                    weights
                        .iter()
                        .enumerate()
                        .map(|(key, &w)| w * v[key * head_dim + col])
                        .sum::<f32>()
                        / denom,
                );
            }
        }
        near(
            &kernels::flash_attention(&engine, &q, &k, &v, seq_len, head_dim)
                .await
                .unwrap(),
            &attn_ref,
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

    // Verify 2D workgroup linearization past 65,535 workgroups on real GPU hardware:
    // fma threshold = 65535 * 64 = 4,194,240; fma_vec4 threshold = 65535 * 64 * 4 = 16,776,960.
    let large_vec4_len = 17_000_000usize;
    let large_fma_len = 4_300_000usize;
    let large_x: Vec<f32> = (0..large_vec4_len)
        .map(|i| (i % 1024) as f32 * 0.01 - 2.0)
        .collect();
    let large_a = vec![0.5f32; large_vec4_len];
    let large_b = vec![-1.0f32; large_vec4_len];

    let large_fma_out = kernels::fma(
        &engine,
        &large_x[..large_fma_len],
        &large_a[..large_fma_len],
        &large_b[..large_fma_len],
    )
    .await
    .unwrap();
    assert_eq!(large_fma_out.len(), large_fma_len);
    for (idx, (&actual, &xv)) in large_fma_out
        .iter()
        .zip(&large_x[..large_fma_len])
        .enumerate()
    {
        let expected = xv * 0.5 - 1.0;
        assert!(
            actual.is_finite() && (actual - expected).abs() < 1e-4 + 1e-3 * expected.abs(),
            "large_fma mismatch at {idx}: {actual} != {expected}"
        );
    }

    let large_vec4_out = kernels::fma_vec4(&engine, &large_x, &large_a, &large_b)
        .await
        .unwrap();
    assert_eq!(large_vec4_out.len(), large_vec4_len);
    for (idx, (&actual, &xv)) in large_vec4_out.iter().zip(&large_x).enumerate() {
        let expected = xv * 0.5 - 1.0;
        assert!(
            actual.is_finite() && (actual - expected).abs() < 1e-4 + 1e-3 * expected.abs(),
            "large_vec4 mismatch at {idx}: {actual} != {expected}"
        );
    }
}

#[test]
fn studio_wgsl_presets_validate_and_malformed_shaders_return_line_diagnostics() {
    let presets = wgsl::studio_wgsl_presets();
    assert_eq!(presets.len(), 5);
    for preset in &presets {
        let compiled = wgsl::validate_raw_wgsl(preset.source)
            .unwrap_or_else(|e| panic!("preset '{}' failed Naga validation: {e}", preset.id));
        assert_eq!(compiled.input_count(), 3);
        assert_eq!(compiled.output_count(), 1);
        assert!(!compiled.hash().is_empty());
    }

    // Malformed WGSL surfaces structured line/column error cleanly without panicking.
    let broken_src = "@compute @workgroup_size(64, 1, 1)\nfn main() {\n    let x: f32 = ???;\n}\n";
    let diag = wgsl::validate_raw_wgsl(broken_src).expect_err("malformed WGSL must fail");
    assert_eq!(diag.line, Some(3));
    assert!(diag.column.is_some());
    assert!(!diag.message.is_empty());

    // Missing compute entry point fails cleanly.
    let no_main = "fn helper(x: f32) -> f32 { return x; }\n";
    let err = wgsl::validate_raw_wgsl(no_main).expect_err("missing main must fail");
    assert!(err.message.contains("main"));
}

#[tokio::test]
async fn studio_wgsl_texture_and_latent_roundtrip_on_wgpu_if_available() {
    let Ok(engine) = WgpuEngine::new().await else {
        return;
    };
    let presets = wgsl::studio_wgsl_presets();

    // 1. RGBA texture round-trip with Levels/RGB Curves preset
    let levels = presets
        .iter()
        .find(|p| p.id == "levels_rgb_curves")
        .expect("levels preset");
    let compiled_levels = wgsl::validate_raw_wgsl(levels.source).expect("compile levels");
    let width = 8u32;
    let height = 8u32;
    let rgba: Vec<u8> = (0..(width * height) as usize)
        .flat_map(|i| [(i as u8).wrapping_mul(3), 128, 200, 255])
        .collect();
    let uniforms = wgsl::StudioUniforms {
        width,
        height,
        channels: 4,
        seed: 42,
        u: [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
    };
    let out_rgba = wgsl::execute_studio_wgsl_rgba(
        &engine,
        &compiled_levels,
        &rgba,
        None,
        width,
        height,
        uniforms,
    )
    .await
    .expect("execute levels WGSL on WGPU");
    assert_eq!(out_rgba.len(), rgba.len());
    for (&a, &b) in out_rgba.iter().zip(&rgba) {
        assert!(a.abs_diff(b) <= 1, "identity levels mismatch: {a} vs {b}");
    }

    // 2. Latent tensor round-trip with Latent Perlin/Gaussian Noise preset
    let latent_preset = presets
        .iter()
        .find(|p| p.id == "latent_noise_inject")
        .expect("latent preset");
    let compiled_latent = wgsl::validate_raw_wgsl(latent_preset.source).expect("compile latent");
    let latent_in = vec![0.25f32; 4 * 8 * 8];
    let latent_mask = vec![1.0f32; 8 * 8];
    let latent_uniforms = wgsl::StudioUniforms {
        width: 8,
        height: 8,
        channels: 4,
        seed: 123,
        u: [0.15, 0.4, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    };
    let latent_out = wgsl::execute_studio_wgsl_f32(
        &engine,
        &compiled_latent,
        &latent_in,
        &latent_mask,
        latent_uniforms,
    )
    .await
    .expect("execute latent noise WGSL on WGPU");
    assert_eq!(latent_out.len(), latent_in.len());
    assert!(latent_out.iter().all(|v| v.is_finite()));
    let changed = latent_out
        .iter()
        .zip(&latent_in)
        .any(|(a, b)| (a - b).abs() > 1e-4);
    assert!(changed, "latent noise shader must perturb latent values");
}
