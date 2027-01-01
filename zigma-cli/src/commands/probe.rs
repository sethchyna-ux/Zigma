use crate::args::Args;
use crate::commands::cli_provided;
use clap::ArgMatches;

pub(crate) async fn run(args: &Args, matches: &ArgMatches) -> anyhow::Result<bool> {
    if !args.cubecl_probe {
        return Ok(false);
    }
    use zigma_core::compute::cubecl::{portable_kernels, wgsl};
    println!(
        "{}",
        zigma_core::compute::zig_kernels::benchmark_zig_vs_scalar()
    );
    let gpu = if args.main_gpu == 0 && !cli_provided(matches, "main_gpu") {
        zigma_core::compute::WgpuEngine::new().await?
    } else {
        zigma_core::compute::WgpuEngine::new_with_adapter_index(args.main_gpu).await?
    };
    let effective_gemm_tile = gpu.effective_gemm_tile(args.kernel_tile);
    println!(
        "Custom WGSL probe: {} ({})",
        gpu.adapter_info.name, gpu.adapter_info.backend
    );
    let start = std::time::Instant::now();
    let x: Vec<f32> = (0..137).map(|i| i as f32 / 17.0 - 3.0).collect();
    let a = vec![0.5; x.len()];
    let b = vec![-0.25; x.len()];
    let result = portable_kernels::fma(&gpu, &x, &a, &b).await?;
    ensure_close(
        &result,
        &x.iter().map(|&v| v * 0.5 - 0.25).collect::<Vec<_>>(),
    )?;
    let vec4_result = portable_kernels::fma_vec4(&gpu, &x, &a, &b).await?;
    ensure_close(
        &vec4_result,
        &x.iter().map(|&v| v * 0.5 - 0.25).collect::<Vec<_>>(),
    )?;
    let left: Vec<_> = (0..15).map(|i| i as f32 / 7.0).collect();
    let right: Vec<_> = (0..35).map(|i| i as f32 / 11.0 - 1.0).collect();
    let result = portable_kernels::gemm_tiled(
        &gpu,
        &left,
        &right,
        3,
        5,
        7,
        effective_gemm_tile,
        effective_gemm_tile,
    )
    .await?;
    let reference: Vec<_> = (0..21)
        .map(|i| {
            (0..5)
                .map(|k| left[i / 7 * 5 + k] * right[k * 7 + i % 7])
                .sum()
        })
        .collect();
    let (max_abs, mean_abs, relative_l2) = error_metrics(&result, &reference);
    ensure_close(&result, &reference)?;
    println!(
            "GEMM numerical error: max_abs={max_abs:.6e} mean_abs={mean_abs:.6e} relative_l2={relative_l2:.6e}"
        );
    ensure_close(&[portable_kernels::sum(&gpu, &x).await?], &[x.iter().sum()])?;
    let seq_len = 4usize;
    let head_dim = 4usize;
    let q: Vec<f32> = (0..seq_len * head_dim)
        .map(|i| i as f32 * 0.03125 - 0.5)
        .collect();
    let k: Vec<f32> = (0..seq_len * head_dim)
        .map(|i| 0.25 - i as f32 * 0.017)
        .collect();
    let scores = portable_kernels::flash_attention_scores_tiled(
        &gpu,
        &q,
        &k,
        seq_len,
        head_dim,
        args.attention_tile,
    )
    .await?;
    let mut reference = Vec::with_capacity(seq_len * seq_len);
    for query in 0..seq_len {
        for key in 0..seq_len {
            reference.push(if key > query {
                0.0
            } else {
                (0..head_dim)
                    .map(|d| q[query * head_dim + d] * k[key * head_dim + d])
                    .sum::<f32>()
                    / (head_dim as f32).sqrt()
            });
        }
    }
    ensure_close(&scores, &reference)?;
    let values: Vec<f32> = (0..seq_len * head_dim)
        .map(|i| 0.15 + i as f32 * 0.023)
        .collect();
    let attended =
        portable_kernels::flash_attention(&gpu, &q, &k, &values, seq_len, head_dim).await?;
    let mut attended_reference = Vec::with_capacity(seq_len * head_dim);
    for query in 0..seq_len {
        let mut logits = Vec::with_capacity(query + 1);
        for key in 0..=query {
            let score = (0..head_dim)
                .map(|d| q[query * head_dim + d] * k[key * head_dim + d])
                .sum::<f32>()
                / (head_dim as f32).sqrt();
            logits.push(score);
        }
        let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = logits.iter().map(|&x| (x - max_logit).exp()).collect();
        let normalizer: f32 = weights.iter().sum();
        for col in 0..head_dim {
            attended_reference.push(
                weights
                    .iter()
                    .enumerate()
                    .map(|(key, &weight)| weight * values[key * head_dim + col])
                    .sum::<f32>()
                    / normalizer,
            );
        }
    }
    if let Err(error) = ensure_close(&attended, &attended_reference) {
        eprintln!("online attention mismatch: {error}");
        for (index, (&actual, &expected)) in attended
            .iter()
            .zip(&attended_reference)
            .enumerate()
            .take(16)
        {
            eprintln!("  [{index}] gpu={actual:.6} cpu={expected:.6}");
        }
        return Err(error);
    }
    println!("FMA, rectangular GEMM ({}x{} workgroup), online causal FlashAttention, score parity ({}x{} workgroup), and partial sum reduction matched CPU references in {:?}", effective_gemm_tile, effective_gemm_tile, args.attention_tile, args.attention_tile, start.elapsed());
    let artifact = wgsl::compile(&portable_kernels::gemm_ir_tiled(
        effective_gemm_tile,
        effective_gemm_tile,
    ))?;
    artifact.validate_limits(&gpu.device.limits())?;
    println!("WGSL artifact hash: {}", artifact.hash());
    println!(
        "WGSL validation: valid | workgroup {:?} | inputs {} | outputs {} | shared bytes {}",
        artifact.workgroup_size(),
        artifact.input_count(),
        artifact.output_count(),
        artifact.shared_bytes()
    );
    if args.dump_wgsl {
        println!("WGSL source begin\n{}WGSL source end", artifact.source());
    }
    Ok(true)
}

pub(crate) fn ensure_close(actual: &[f32], expected: &[f32]) -> anyhow::Result<()> {
    anyhow::ensure!(
        actual.len() == expected.len()
            && actual.iter().zip(expected).all(|(&a, &b)| a.is_finite()
                && b.is_finite()
                && (a - b).abs() <= 1e-4 + 1e-3 * b.abs()),
        "GPU numerical verification failed"
    );
    Ok(())
}

pub(crate) fn error_metrics(actual: &[f32], expected: &[f32]) -> (f64, f64, f64) {
    if actual.len() != expected.len() || actual.is_empty() {
        return (f64::INFINITY, f64::INFINITY, f64::INFINITY);
    }
    let mut max_abs = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut error_sq = 0.0f64;
    let mut reference_sq = 0.0f64;
    for (&actual, &expected) in actual.iter().zip(expected) {
        let delta = f64::from(actual) - f64::from(expected);
        let abs = delta.abs();
        max_abs = max_abs.max(abs);
        sum_abs += abs;
        error_sq += delta * delta;
        let reference = f64::from(expected);
        reference_sq += reference * reference;
    }
    (
        max_abs,
        sum_abs / actual.len() as f64,
        (error_sq / reference_sq.max(f64::MIN_POSITIVE)).sqrt(),
    )
}
