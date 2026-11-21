//! Safe Rust FFI bindings and scalar fallbacks for Zigma's Zig 0.17.1 native SIMD kernels.
use std::time::Instant;

#[cfg(has_zig_kernels)]
extern "C" {
    fn zigma_zig_kernel_abi_version() -> u32;
    fn zigma_zig_simd_width_f32() -> u32;
    fn zigma_check_finite_f32(ptr: *const f32, len: usize) -> u8;
    fn zigma_check_grad_sq_finite_f32(ptr: *const f32, len: usize) -> u8;
    #[allow(clippy::too_many_arguments)]
    fn zigma_adamw_step_f32(
        w: *mut f32,
        g: *const f32,
        m: *mut f32,
        v: *mut f32,
        len: usize,
        b1: f32,
        one_minus_b1: f32,
        b2: f32,
        one_minus_b2: f32,
        inv_c1: f32,
        inv_c2: f32,
        lr: f32,
        wd: f32,
        eps: f32,
    );
    fn zigma_grad_norm_sq_f64(g: *const f32, len: usize) -> f64;
    fn zigma_scale_f32(g: *mut f32, len: usize, scale: f32);
    fn zigma_gemv_row_major_f32(x: *const f32, w: *const f32, k: usize, n: usize, out: *mut f32);
    fn zigma_accumulate_weighted_v_f32(
        scores: *const f32,
        v: *const f32,
        scores_len: usize,
        d_model: usize,
        head_offset: usize,
        head_dim: usize,
        out: *mut f32,
    );
    fn zigma_rmsnorm_f32(
        x: *const f32,
        gamma: *const f32,
        seq_len: usize,
        d_model: usize,
        eps: f32,
        out: *mut f32,
    );
    fn zigma_swiglu_f32(gate: *const f32, up: *const f32, len: usize, out: *mut f32);
    fn zigma_pack_bf16(src: *const f32, len: usize, dst_bytes: *mut u8);
    fn zigma_unpack_bf16(src_bytes: *const u8, len_elems: usize, dst: *mut f32);
}

/// Returns true when the Zig 0.17.1 native SIMD static library was linked at build time.
#[inline]
pub fn is_zig_enabled() -> bool {
    #[cfg(has_zig_kernels)]
    {
        unsafe { zigma_zig_kernel_abi_version() == 1 }
    }
    #[cfg(not(has_zig_kernels))]
    {
        false
    }
}

/// Returns the SIMD lane width reported by the Zig kernel library (or 0 if disabled).
#[inline]
pub fn simd_width_f32() -> u32 {
    #[cfg(has_zig_kernels)]
    {
        unsafe { zigma_zig_simd_width_f32() }
    }
    #[cfg(not(has_zig_kernels))]
    {
        0
    }
}

/// Human-readable description of the active CPU SIMD kernel backend.
pub fn backend_summary() -> String {
    if is_zig_enabled() {
        format!(
            "Zig 0.17.1 native SIMD ({}-lane f32x8 / f64x4 @mulAdd, ABI v1, arch={})",
            simd_width_f32(),
            std::env::consts::ARCH
        )
    } else {
        format!(
            "Pure-Rust scalar fallback (Zig compiler not linked, arch={})",
            std::env::consts::ARCH
        )
    }
}

#[inline]
pub fn check_finite_f32(xs: &[f32]) -> bool {
    if xs.is_empty() {
        return true;
    }
    #[cfg(has_zig_kernels)]
    unsafe {
        zigma_check_finite_f32(xs.as_ptr(), xs.len()) == 1
    }
    #[cfg(not(has_zig_kernels))]
    {
        xs.iter().all(|x| x.is_finite())
    }
}

#[inline]
pub fn check_grad_sq_finite_f32(gs: &[f32]) -> bool {
    if gs.is_empty() {
        return true;
    }
    #[cfg(has_zig_kernels)]
    unsafe {
        zigma_check_grad_sq_finite_f32(gs.as_ptr(), gs.len()) == 1
    }
    #[cfg(not(has_zig_kernels))]
    {
        gs.iter().all(|&x| x.is_finite() && (x * x).is_finite())
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn adamw_step_f32(
    w: &mut [f32],
    g: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    b1: f32,
    one_minus_b1: f32,
    b2: f32,
    one_minus_b2: f32,
    inv_c1: f32,
    inv_c2: f32,
    lr: f32,
    wd: f32,
    eps: f32,
) {
    let len = w.len();
    assert!(g.len() == len && m.len() == len && v.len() == len);
    if len == 0 {
        return;
    }
    #[cfg(has_zig_kernels)]
    unsafe {
        zigma_adamw_step_f32(
            w.as_mut_ptr(),
            g.as_ptr(),
            m.as_mut_ptr(),
            v.as_mut_ptr(),
            len,
            b1,
            one_minus_b1,
            b2,
            one_minus_b2,
            inv_c1,
            inv_c2,
            lr,
            wd,
            eps,
        );
    }
    #[cfg(not(has_zig_kernels))]
    {
        adamw_step_scalar_ref(
            w,
            g,
            m,
            v,
            b1,
            one_minus_b1,
            b2,
            one_minus_b2,
            inv_c1,
            inv_c2,
            lr,
            wd,
            eps,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn adamw_step_scalar_ref(
    w: &mut [f32],
    g: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    b1: f32,
    one_minus_b1: f32,
    b2: f32,
    one_minus_b2: f32,
    inv_c1: f32,
    inv_c2: f32,
    lr: f32,
    wd: f32,
    eps: f32,
) {
    for ((w_val, &g_val), (m_val, v_val)) in w
        .iter_mut()
        .zip(g.iter())
        .zip(m.iter_mut().zip(v.iter_mut()))
    {
        *m_val = b1 * *m_val + one_minus_b1 * g_val;
        *v_val = b2 * *v_val + one_minus_b2 * g_val * g_val;
        let update = (*m_val * inv_c1) / ((*v_val * inv_c2).sqrt() + eps) + wd * *w_val;
        *w_val -= lr * update;
    }
}

#[inline]
pub fn grad_norm_sq_f64(g: &[f32]) -> f64 {
    if g.is_empty() {
        return 0.0;
    }
    #[cfg(has_zig_kernels)]
    unsafe {
        zigma_grad_norm_sq_f64(g.as_ptr(), g.len())
    }
    #[cfg(not(has_zig_kernels))]
    {
        g.iter().map(|&x| f64::from(x) * f64::from(x)).sum()
    }
}

#[inline]
pub fn scale_f32(g: &mut [f32], scale: f32) {
    if g.is_empty() {
        return;
    }
    #[cfg(has_zig_kernels)]
    unsafe {
        zigma_scale_f32(g.as_mut_ptr(), g.len(), scale);
    }
    #[cfg(not(has_zig_kernels))]
    {
        for value in g {
            *value *= scale;
        }
    }
}

#[inline]
pub fn gemv_row_major_f32(x: &[f32], w: &[f32], k: usize, n: usize, out: &mut [f32]) {
    assert!(x.len() >= k && w.len() >= k * n && out.len() >= n);
    if n == 0 {
        return;
    }
    if k == 0 {
        out[..n].fill(0.0);
        return;
    }
    #[cfg(has_zig_kernels)]
    unsafe {
        zigma_gemv_row_major_f32(x.as_ptr(), w.as_ptr(), k, n, out.as_mut_ptr());
    }
    #[cfg(not(has_zig_kernels))]
    {
        gemv_row_major_scalar_ref(x, w, k, n, out);
    }
}

#[inline]
pub(crate) fn gemv_row_major_scalar_ref(x: &[f32], w: &[f32], k: usize, n: usize, out: &mut [f32]) {
    out[..n].fill(0.0);
    for (i, &xi) in x[..k].iter().enumerate() {
        if xi == 0.0 {
            continue;
        }
        let w_row = &w[i * n..(i + 1) * n];
        for (o, &wv) in out[..n].iter_mut().zip(w_row) {
            *o += xi * wv;
        }
    }
}

#[inline]
pub fn accumulate_weighted_v_f32(
    scores: &[f32],
    v: &[f32],
    d_model: usize,
    head_offset: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    assert!(out.len() >= head_dim);
    if !scores.is_empty() {
        let max_idx = (scores.len() - 1) * d_model + head_offset + head_dim;
        assert!(v.len() >= max_idx);
    }
    if head_dim == 0 {
        return;
    }
    if scores.is_empty() {
        out[..head_dim].fill(0.0);
        return;
    }
    #[cfg(has_zig_kernels)]
    unsafe {
        zigma_accumulate_weighted_v_f32(
            scores.as_ptr(),
            v.as_ptr(),
            scores.len(),
            d_model,
            head_offset,
            head_dim,
            out.as_mut_ptr(),
        );
    }
    #[cfg(not(has_zig_kernels))]
    {
        out[..head_dim].fill(0.0);
        for (j, &w) in scores.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let v_start = j * d_model + head_offset;
            let v_slice = &v[v_start..v_start + head_dim];
            for (o, &vv) in out[..head_dim].iter_mut().zip(v_slice) {
                *o += w * vv;
            }
        }
    }
}

#[inline]
pub fn rmsnorm_f32(
    x: &[f32],
    gamma: &[f32],
    seq_len: usize,
    d_model: usize,
    eps: f32,
    out: &mut [f32],
) {
    assert!(seq_len > 0 && d_model > 0);
    assert!(
        x.len() >= seq_len * d_model && gamma.len() >= d_model && out.len() >= seq_len * d_model
    );
    #[cfg(has_zig_kernels)]
    unsafe {
        zigma_rmsnorm_f32(
            x.as_ptr(),
            gamma.as_ptr(),
            seq_len,
            d_model,
            eps,
            out.as_mut_ptr(),
        );
    }
    #[cfg(not(has_zig_kernels))]
    {
        rmsnorm_scalar_ref(x, gamma, seq_len, d_model, eps, out);
    }
}

#[inline]
pub(crate) fn rmsnorm_scalar_ref(
    x: &[f32],
    gamma: &[f32],
    seq_len: usize,
    d_model: usize,
    eps: f32,
    out: &mut [f32],
) {
    for s in 0..seq_len {
        let offset = s * d_model;
        let slice = &x[offset..offset + d_model];
        let sum_sq: f32 = slice.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / (d_model as f32) + eps).sqrt();
        for d in 0..d_model {
            out[offset + d] = slice[d] * inv_rms * gamma[d];
        }
    }
}

#[inline]
pub fn swiglu_f32(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let len = gate.len();
    assert!(up.len() == len && out.len() == len);
    if len == 0 {
        return;
    }
    #[cfg(has_zig_kernels)]
    unsafe {
        zigma_swiglu_f32(gate.as_ptr(), up.as_ptr(), len, out.as_mut_ptr());
    }
    #[cfg(not(has_zig_kernels))]
    {
        swiglu_scalar_ref(gate, up, out);
    }
}

#[inline]
pub(crate) fn swiglu_scalar_ref(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for ((&g, &u), o) in gate.iter().zip(up.iter()).zip(out.iter_mut()) {
        let silu = g / (1.0 + (-g).exp());
        *o = silu * u;
    }
}

#[inline]
pub fn pack_bf16_bytes(src: &[f32]) -> Vec<u8> {
    if src.is_empty() {
        return Vec::new();
    }
    #[cfg(has_zig_kernels)]
    {
        let mut out = vec![0u8; src.len() * 2];
        unsafe {
            zigma_pack_bf16(src.as_ptr(), src.len(), out.as_mut_ptr());
        }
        out
    }
    #[cfg(not(has_zig_kernels))]
    {
        pack_bf16_scalar_ref(src)
    }
}

#[inline]
pub(crate) fn pack_bf16_scalar_ref(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &val in src {
        let bits = val.to_bits();
        let bf16_bits = if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            ((bits >> 16) as u16) | 0x0040
        } else if (bits & 0x7FFF_FFFF) == 0x7F80_0000 {
            (bits >> 16) as u16
        } else {
            let rounding_bias = 0x0000_7FFF + ((bits >> 16) & 1);
            ((bits.wrapping_add(rounding_bias)) >> 16) as u16
        };
        out.extend_from_slice(&bf16_bits.to_le_bytes());
    }
    out
}

#[inline]
pub fn unpack_bf16_bytes(bytes: &[u8]) -> Vec<f32> {
    let len_elems = bytes.len() / 2;
    if len_elems == 0 {
        return Vec::new();
    }
    #[cfg(has_zig_kernels)]
    {
        let mut out = vec![0.0f32; len_elems];
        unsafe {
            zigma_unpack_bf16(bytes.as_ptr(), len_elems, out.as_mut_ptr());
        }
        out
    }
    #[cfg(not(has_zig_kernels))]
    {
        unpack_bf16_scalar_ref(bytes)
    }
}

#[inline]
pub(crate) fn unpack_bf16_scalar_ref(bytes: &[u8]) -> Vec<f32> {
    let (chunks, _) = bytes.as_chunks::<2>();
    let mut out = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let bf16_bits = u16::from_le_bytes(*chunk) as u32;
        out.push(f32::from_bits(bf16_bits << 16));
    }
    out
}

/// Benchmarks Zig native SIMD kernels vs scalar Rust references and checks numerical parity.
pub fn benchmark_zig_vs_scalar() -> String {
    use std::fmt::Write;
    let mut report = String::new();
    let _ = writeln!(report, "CPU Kernel Backend: {}", backend_summary());

    // 1. AdamW parity & throughput (1M parameters, 4 iterations = ~16M float updates)
    let n = 1_000_000usize;
    let mut w_zig: Vec<f32> = (0..n).map(|i| (i % 97) as f32 * 0.01 - 0.5).collect();
    let mut w_ref = w_zig.clone();
    let g: Vec<f32> = (0..n)
        .map(|i| ((i * 7) % 101) as f32 * 0.002 - 0.1)
        .collect();
    let mut m_zig = vec![0.0f32; n];
    let mut m_ref = vec![0.0f32; n];
    let mut v_zig = vec![0.0f32; n];
    let mut v_ref = vec![0.0f32; n];

    let iters = 8usize;
    let t_zig_adam = Instant::now();
    for _ in 0..iters {
        adamw_step_f32(
            &mut w_zig, &g, &mut m_zig, &mut v_zig, 0.9, 0.1, 0.95, 0.05, 10.0, 20.0, 3e-4, 0.01,
            1e-8,
        );
    }
    let zig_adam_s = t_zig_adam.elapsed().as_secs_f64();

    let t_ref_adam = Instant::now();
    for _ in 0..iters {
        adamw_step_scalar_ref(
            &mut w_ref, &g, &mut m_ref, &mut v_ref, 0.9, 0.1, 0.95, 0.05, 10.0, 20.0, 3e-4, 0.01,
            1e-8,
        );
    }
    let ref_adam_s = t_ref_adam.elapsed().as_secs_f64();
    let adam_err = w_zig
        .iter()
        .zip(&w_ref)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let adam_gbps = (iters as f64 * n as f64 * 4.0 * 7.0) / zig_adam_s.max(1e-9) / 1e9;
    let _ = writeln!(
        report,
        "  AdamW (1M params x{iters}): Zig={:.2}ms ({adam_gbps:.1} GB/s) vs Scalar={:.2}ms -> {:.2}x (max_err={adam_err:.2e})",
        zig_adam_s * 1000.0,
        ref_adam_s * 1000.0,
        ref_adam_s / zig_adam_s.max(1e-9)
    );

    // 2. GEMV parity & throughput (d_model=800 x d_ff=2048)
    let k = 800usize;
    let n_out = 2048usize;
    let x_vec: Vec<f32> = (0..k).map(|i| (i % 53) as f32 * 0.02 - 0.5).collect();
    let w_mat: Vec<f32> = (0..k * n_out)
        .map(|i| (i % 89) as f32 * 0.005 - 0.22)
        .collect();
    let mut out_zig = vec![0.0f32; n_out];
    let mut out_ref = vec![0.0f32; n_out];

    let gemv_iters = 24usize;
    let t_zig_gemv = Instant::now();
    for _ in 0..gemv_iters {
        gemv_row_major_f32(
            std::hint::black_box(&x_vec),
            std::hint::black_box(&w_mat),
            k,
            n_out,
            std::hint::black_box(&mut out_zig),
        );
    }
    let zig_gemv_s = t_zig_gemv.elapsed().as_secs_f64();

    let t_ref_gemv = Instant::now();
    for _ in 0..gemv_iters {
        gemv_row_major_scalar_ref(
            std::hint::black_box(&x_vec),
            std::hint::black_box(&w_mat),
            k,
            n_out,
            std::hint::black_box(&mut out_ref),
        );
    }
    let ref_gemv_s = t_ref_gemv.elapsed().as_secs_f64();
    let gemv_err = out_zig
        .iter()
        .zip(&out_ref)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let gemv_gflops =
        (gemv_iters as f64 * 2.0 * k as f64 * n_out as f64) / zig_gemv_s.max(1e-9) / 1e9;
    let _ = writeln!(
        report,
        "  GEMV [800 x 2048] x{gemv_iters}: Zig={:.2}ms ({gemv_gflops:.1} GFLOP/s) vs Scalar={:.2}ms -> {:.2}x (max_err={gemv_err:.2e})",
        zig_gemv_s * 1000.0,
        ref_gemv_s * 1000.0,
        ref_gemv_s / zig_gemv_s.max(1e-9)
    );

    // 3. RMSNorm + SwiGLU + BF16
    let seq = 256usize;
    let d_model = 800usize;
    let x_rms: Vec<f32> = (0..seq * d_model)
        .map(|i| (i % 73) as f32 * 0.03 - 1.1)
        .collect();
    let gamma: Vec<f32> = (0..d_model).map(|i| 0.8 + (i % 19) as f32 * 0.02).collect();
    let mut rms_zig = vec![0.0f32; seq * d_model];
    let mut rms_ref = vec![0.0f32; seq * d_model];

    let t_zig_rms = Instant::now();
    for _ in 0..16 {
        rmsnorm_f32(&x_rms, &gamma, seq, d_model, 1e-5, &mut rms_zig);
    }
    let zig_rms_s = t_zig_rms.elapsed().as_secs_f64();

    let t_ref_rms = Instant::now();
    for _ in 0..16 {
        rmsnorm_scalar_ref(&x_rms, &gamma, seq, d_model, 1e-5, &mut rms_ref);
    }
    let ref_rms_s = t_ref_rms.elapsed().as_secs_f64();
    let rms_err = rms_zig
        .iter()
        .zip(&rms_ref)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let _ = writeln!(
        report,
        "  RMSNorm [256 x 800] x16: Zig={:.2}ms vs Scalar={:.2}ms -> {:.2}x (max_err={rms_err:.2e})",
        zig_rms_s * 1000.0,
        ref_rms_s * 1000.0,
        ref_rms_s / zig_rms_s.max(1e-9)
    );

    let mut sw_zig = vec![0.0f32; seq * d_model];
    let mut sw_ref = vec![0.0f32; seq * d_model];
    let t_zig_sw = Instant::now();
    for _ in 0..16 {
        swiglu_f32(&x_rms, &rms_zig, &mut sw_zig);
    }
    let zig_sw_s = t_zig_sw.elapsed().as_secs_f64();
    let t_ref_sw = Instant::now();
    for _ in 0..16 {
        swiglu_scalar_ref(&x_rms, &rms_zig, &mut sw_ref);
    }
    let ref_sw_s = t_ref_sw.elapsed().as_secs_f64();
    let sw_err = sw_zig
        .iter()
        .zip(&sw_ref)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let _ = writeln!(
        report,
        "  SwiGLU [204,800 elems] x16: Zig={:.2}ms vs Scalar={:.2}ms -> {:.2}x (max_err={sw_err:.2e})",
        zig_sw_s * 1000.0,
        ref_sw_s * 1000.0,
        ref_sw_s / zig_sw_s.max(1e-9)
    );

    let t_zig_bf = Instant::now();
    let packed_zig = pack_bf16_bytes(&x_rms);
    let unpacked_zig = unpack_bf16_bytes(&packed_zig);
    let zig_bf_s = t_zig_bf.elapsed().as_secs_f64();
    let packed_ref = pack_bf16_scalar_ref(&x_rms);
    let unpacked_ref = unpack_bf16_scalar_ref(&packed_ref);
    assert_eq!(packed_zig, packed_ref);
    assert_eq!(unpacked_zig.len(), unpacked_ref.len());
    let _ = writeln!(
        report,
        "  BF16 Pack+Unpack [204,800 floats]: Zig={:.2}ms (bit-exact parity verified)",
        zig_bf_s * 1000.0
    );

    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zig_kernels_match_scalar_references_across_edge_lengths() {
        if !std::env::var_os("ZIGMA_DISABLE_ZIG").is_some_and(|v| v == "1") {
            assert!(
                is_zig_enabled(),
                "Zig 0.17.1 compiler is installed; expected has_zig_kernels to be active"
            );
        }

        for len in [0usize, 1, 7, 8, 9, 13, 63, 257] {
            let mut w_z: Vec<f32> = (0..len).map(|i| (i as f32) * 0.1 - 1.2).collect();
            let mut w_r = w_z.clone();
            let g: Vec<f32> = (0..len).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
            let mut m_z = vec![0.01f32; len];
            let mut m_r = m_z.clone();
            let mut v_z = vec![0.02f32; len];
            let mut v_r = v_z.clone();

            assert!(check_finite_f32(&g));
            assert!(check_grad_sq_finite_f32(&g));

            adamw_step_f32(
                &mut w_z, &g, &mut m_z, &mut v_z, 0.9, 0.1, 0.95, 0.05, 10.0, 20.0, 1e-3, 0.01,
                1e-8,
            );
            adamw_step_scalar_ref(
                &mut w_r, &g, &mut m_r, &mut v_r, 0.9, 0.1, 0.95, 0.05, 10.0, 20.0, 1e-3, 0.01,
                1e-8,
            );
            for (a, b) in w_z.iter().zip(&w_r) {
                assert!((a - b).abs() < 1e-6, "adamw len={len}: {a} vs {b}");
            }

            let sq_z = grad_norm_sq_f64(&g);
            let sq_r: f64 = g.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            assert!(
                (sq_z - sq_r).abs() < 1e-11,
                "norm_sq len={len}: {sq_z} vs {sq_r}"
            );

            let mut sc_z = g.clone();
            scale_f32(&mut sc_z, 0.5);
            for (&orig, &scaled) in g.iter().zip(&sc_z) {
                assert!((orig * 0.5 - scaled).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn zig_unaligned_slices_and_d800_gemv_rmsnorm_swiglu_parity() {
        let k = 800usize;
        let n = 2048usize;
        let x_backing: Vec<f32> = (0..k + 3).map(|i| (i % 29) as f32 * 0.03 - 0.4).collect();
        let x = &x_backing[1..1 + k]; // Intentionally 4-byte aligned, NOT 32-byte aligned
        let w_backing: Vec<f32> = (0..k * n + 5)
            .map(|i| (i % 37) as f32 * 0.01 - 0.18)
            .collect();
        let w = &w_backing[3..3 + k * n];

        let mut out_z = vec![0.0f32; n + 5];
        let mut out_r = vec![0.0f32; n];
        gemv_row_major_f32(x, w, k, n, &mut out_z[1..1 + n]);
        gemv_row_major_scalar_ref(x, w, k, n, &mut out_r);
        for (a, b) in out_z[1..1 + n].iter().zip(&out_r) {
            assert!((a - b).abs() < 1e-4, "gemv mismatch: {a} vs {b}");
        }

        let gamma: Vec<f32> = (0..k).map(|i| 0.5 + (i % 13) as f32 * 0.04).collect();
        let mut rms_z = vec![0.0f32; 3 * k];
        let mut rms_r = vec![0.0f32; 3 * k];
        let x_seq: Vec<f32> = (0..3 * k).map(|i| (i % 41) as f32 * 0.05 - 1.0).collect();
        rmsnorm_f32(&x_seq, &gamma, 3, k, 1e-5, &mut rms_z);
        rmsnorm_scalar_ref(&x_seq, &gamma, 3, k, 1e-5, &mut rms_r);
        for (a, b) in rms_z.iter().zip(&rms_r) {
            assert!((a - b).abs() < 1e-5, "rmsnorm mismatch: {a} vs {b}");
        }

        let mut sw_z = vec![0.0f32; 3 * k];
        let mut sw_r = vec![0.0f32; 3 * k];
        swiglu_f32(&x_seq, &rms_z, &mut sw_z);
        swiglu_scalar_ref(&x_seq, &rms_z, &mut sw_r);
        for (a, b) in sw_z.iter().zip(&sw_r) {
            assert!((a - b).abs() < 1e-5, "swiglu mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn zig_bf16_matches_scalar_bitwise() {
        let snan = f32::from_bits(0x7F80_0001);
        let qnan = f32::NAN;
        let vals = [
            qnan,
            snan,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            1.5,
            -2.25,
            std::f32::consts::PI,
            0.0078125,
            -42.125,
            1e-7,
            65504.0,
        ];
        let packed_z = pack_bf16_bytes(&vals);
        let packed_r = pack_bf16_scalar_ref(&vals);
        assert_eq!(packed_z, packed_r);
        let unpacked_z = unpack_bf16_bytes(&packed_z);
        let unpacked_r = unpack_bf16_scalar_ref(&packed_r);
        for (a, b) in unpacked_z.iter().zip(&unpacked_r) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn zig_finiteness_checks_catch_nan_and_inf() {
        let good = [1.0f32, -2.0, 3.5, 0.0, -0.0, 4.0, 5.0, 6.0, 7.0];
        assert!(check_finite_f32(&good));
        assert!(check_grad_sq_finite_f32(&good));

        let mut has_nan = good;
        has_nan[8] = f32::NAN;
        assert!(!check_finite_f32(&has_nan));

        let mut sq_overflow = good;
        sq_overflow[2] = 1.0e20;
        assert!(check_finite_f32(&sq_overflow));
        assert!(!check_grad_sq_finite_f32(&sq_overflow));
    }
}
