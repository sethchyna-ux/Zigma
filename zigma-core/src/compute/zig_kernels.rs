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
    fn zigma_pack_fp16_le(src: *const f32, len: usize, dst_bytes: *mut u8) -> u8;
    fn zigma_unpack_fp16_le(src_bytes: *const u8, len_elems: usize, dst: *mut f32);
    fn zigma_hwc_u8_to_chw_f32(src: *const u8, w: usize, h: usize, dst: *mut f32);
    fn zigma_patchify_rgb_f32(
        rgb: *const u8,
        image_size: usize,
        patch_size: usize,
        in_channels: usize,
        dst: *mut f32,
    );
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
pub fn try_adamw_step_f32(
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
) -> Result<(), String> {
    let len = w.len();
    if g.len() != len || m.len() != len || v.len() != len {
        return Err(format!(
            "adamw_step_f32 length mismatch: w={}, g={}, m={}, v={}",
            len,
            g.len(),
            m.len(),
            v.len()
        ));
    }
    if len == 0 {
        return Ok(());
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
    Ok(())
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
    let _ = try_adamw_step_f32(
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
pub fn try_gemv_row_major_f32(
    x: &[f32],
    w: &[f32],
    k: usize,
    n: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let w_required = k
        .checked_mul(n)
        .ok_or_else(|| format!("gemv_row_major_f32 dimension overflow: {k} * {n}"))?;
    if x.len() < k || w.len() < w_required || out.len() < n {
        return Err(format!(
            "gemv_row_major_f32 buffer too small: x={}, w={}, out={}, k={k}, n={n}",
            x.len(),
            w.len(),
            out.len()
        ));
    }
    if n == 0 {
        return Ok(());
    }
    if k == 0 {
        out[..n].fill(0.0);
        return Ok(());
    }
    #[cfg(has_zig_kernels)]
    unsafe {
        zigma_gemv_row_major_f32(x.as_ptr(), w.as_ptr(), k, n, out.as_mut_ptr());
    }
    #[cfg(not(has_zig_kernels))]
    {
        gemv_row_major_scalar_ref(x, w, k, n, out);
    }
    Ok(())
}

#[inline]
pub fn gemv_row_major_f32(x: &[f32], w: &[f32], k: usize, n: usize, out: &mut [f32]) {
    let _ = try_gemv_row_major_f32(x, w, k, n, out);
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
pub fn try_accumulate_weighted_v_f32(
    scores: &[f32],
    v: &[f32],
    d_model: usize,
    head_offset: usize,
    head_dim: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if out.len() < head_dim {
        return Err(format!(
            "accumulate_weighted_v_f32 output too small: out={}, head_dim={head_dim}",
            out.len()
        ));
    }
    if !scores.is_empty() {
        let max_idx = (scores.len() - 1)
            .checked_mul(d_model)
            .and_then(|base| base.checked_add(head_offset))
            .and_then(|end| end.checked_add(head_dim))
            .ok_or_else(|| {
                format!(
                    "accumulate_weighted_v_f32 index overflow: scores={}, d_model={d_model}, head_offset={head_offset}, head_dim={head_dim}",
                    scores.len()
                )
            })?;
        if v.len() < max_idx {
            return Err(format!(
                "accumulate_weighted_v_f32 value buffer too small: v={}, required={max_idx}",
                v.len()
            ));
        }
    }
    if head_dim == 0 {
        return Ok(());
    }
    if scores.is_empty() {
        out[..head_dim].fill(0.0);
        return Ok(());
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
    Ok(())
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
    let _ = try_accumulate_weighted_v_f32(scores, v, d_model, head_offset, head_dim, out);
}

#[inline]
pub fn try_rmsnorm_f32(
    x: &[f32],
    gamma: &[f32],
    seq_len: usize,
    d_model: usize,
    eps: f32,
    out: &mut [f32],
) -> Result<(), String> {
    if seq_len == 0 || d_model == 0 {
        return Err(format!(
            "rmsnorm_f32 dimensions must be positive: seq_len={seq_len}, d_model={d_model}"
        ));
    }
    let total = seq_len
        .checked_mul(d_model)
        .ok_or_else(|| format!("rmsnorm_f32 dimension overflow: {seq_len} * {d_model}"))?;
    if x.len() < total || gamma.len() < d_model || out.len() < total {
        return Err(format!(
            "rmsnorm_f32 buffer too small: x={}, gamma={}, out={}, required={total}, d_model={d_model}",
            x.len(),
            gamma.len(),
            out.len()
        ));
    }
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
    Ok(())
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
    let _ = try_rmsnorm_f32(x, gamma, seq_len, d_model, eps, out);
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
pub fn try_swiglu_f32(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), String> {
    let len = gate.len();
    if up.len() != len || out.len() != len {
        return Err(format!(
            "swiglu_f32 length mismatch: gate={}, up={}, out={}",
            len,
            up.len(),
            out.len()
        ));
    }
    if len == 0 {
        return Ok(());
    }
    #[cfg(has_zig_kernels)]
    unsafe {
        zigma_swiglu_f32(gate.as_ptr(), up.as_ptr(), len, out.as_mut_ptr());
    }
    #[cfg(not(has_zig_kernels))]
    {
        swiglu_scalar_ref(gate, up, out);
    }
    Ok(())
}

#[inline]
pub fn swiglu_f32(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let _ = try_swiglu_f32(gate, up, out);
}

#[inline]
pub(crate) fn swiglu_scalar_ref(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for ((&g, &u), o) in gate.iter().zip(up.iter()).zip(out.iter_mut()) {
        let silu = g / (1.0 + (-g).exp());
        *o = silu * u;
    }
}

#[inline]
pub fn try_pack_bf16_bytes(src: &[f32]) -> Result<Vec<u8>, String> {
    if src.is_empty() {
        return Ok(Vec::new());
    }
    let out_len = src
        .len()
        .checked_mul(2)
        .ok_or_else(|| "BF16 output byte length overflow".to_string())?;
    #[cfg(has_zig_kernels)]
    {
        let mut out = vec![0u8; out_len];
        unsafe {
            zigma_pack_bf16(src.as_ptr(), src.len(), out.as_mut_ptr());
        }
        Ok(out)
    }
    #[cfg(not(has_zig_kernels))]
    {
        let _ = out_len;
        Ok(pack_bf16_scalar_ref(src))
    }
}

#[inline]
pub fn pack_bf16_bytes(src: &[f32]) -> Vec<u8> {
    try_pack_bf16_bytes(src).unwrap_or_default()
}

#[inline]
pub(crate) fn pack_bf16_scalar_ref(src: &[f32]) -> Vec<u8> {
    let Some(cap) = src.len().checked_mul(2) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(cap);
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

#[inline]
pub fn pack_fp16_bytes(src: &[f32]) -> Result<Vec<u8>, String> {
    if src.is_empty() {
        return Ok(Vec::new());
    }
    let out_len = src
        .len()
        .checked_mul(2)
        .ok_or_else(|| "FP16 output byte length overflow".to_string())?;
    #[cfg(has_zig_kernels)]
    {
        let mut out = vec![0u8; out_len];
        let ok = unsafe { zigma_pack_fp16_le(src.as_ptr(), src.len(), out.as_mut_ptr()) };
        if ok == 0 {
            return Err("non-finite f32 value encountered while packing FP16 wire tensor".into());
        }
        Ok(out)
    }
    #[cfg(not(has_zig_kernels))]
    {
        let _ = out_len;
        pack_fp16_scalar_ref(src)
    }
}

#[inline]
#[allow(dead_code)]
pub(crate) fn pack_fp16_scalar_ref(src: &[f32]) -> Result<Vec<u8>, String> {
    let out_len = src
        .len()
        .checked_mul(2)
        .ok_or_else(|| "FP16 output byte length overflow".to_string())?;
    let mut out = Vec::with_capacity(out_len);
    for &val in src {
        if !val.is_finite() {
            return Err("non-finite f32 value encountered while packing FP16 wire tensor".into());
        }
        let clamped = val.clamp(-65504.0, 65504.0);
        out.extend_from_slice(&half::f16::from_f32(clamped).to_le_bytes());
    }
    Ok(out)
}

#[inline]
pub fn unpack_fp16_bytes(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(2) {
        return Err(format!(
            "invalid fp16 byte length {}: must be a multiple of 2",
            bytes.len()
        ));
    }
    let len_elems = bytes.len() / 2;
    if len_elems == 0 {
        return Ok(Vec::new());
    }
    #[cfg(has_zig_kernels)]
    {
        let mut out = vec![0.0f32; len_elems];
        unsafe {
            zigma_unpack_fp16_le(bytes.as_ptr(), len_elems, out.as_mut_ptr());
        }
        Ok(out)
    }
    #[cfg(not(has_zig_kernels))]
    {
        unpack_fp16_scalar_ref(bytes)
    }
}

#[inline]
#[allow(dead_code)]
pub(crate) fn unpack_fp16_scalar_ref(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let (chunks, _) = bytes.as_chunks::<2>();
    let mut out = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        out.push(half::f16::from_le_bytes(*chunk).to_f32());
    }
    Ok(out)
}

pub fn hwc_u8_to_chw_f32(rgb: &[u8], w: usize, h: usize) -> Result<Vec<f32>, String> {
    let plane = w
        .checked_mul(h)
        .ok_or_else(|| format!("RGB image dimensions overflow: {w}x{h}"))?;
    let expected_bytes = plane
        .checked_mul(3)
        .ok_or_else(|| format!("RGB buffer byte count overflow: {w}x{h}x3"))?;
    if rgb.len() != expected_bytes {
        return Err(format!(
            "RGB buffer size mismatch: expected {} bytes ({}x{}x3), got {}",
            expected_bytes,
            w,
            h,
            rgb.len()
        ));
    }
    if plane == 0 {
        return Ok(Vec::new());
    }
    let mut chw = vec![0.0f32; expected_bytes];
    #[cfg(has_zig_kernels)]
    {
        unsafe {
            zigma_hwc_u8_to_chw_f32(rgb.as_ptr(), w, h, chw.as_mut_ptr());
        }
    }
    #[cfg(not(has_zig_kernels))]
    {
        hwc_u8_to_chw_scalar_ref(rgb, w, h, &mut chw);
    }
    Ok(chw)
}

#[inline]
#[allow(dead_code)]
pub(crate) fn hwc_u8_to_chw_scalar_ref(rgb: &[u8], w: usize, h: usize, chw: &mut [f32]) {
    let plane = w * h;
    for idx in 0..plane {
        let base = idx * 3;
        chw[idx] = (rgb[base] as f32 / 127.5) - 1.0;
        chw[plane + idx] = (rgb[base + 1] as f32 / 127.5) - 1.0;
        chw[2 * plane + idx] = (rgb[base + 2] as f32 / 127.5) - 1.0;
    }
}

pub fn patchify_rgb_bytes(
    rgb: &[u8],
    image_size: usize,
    patch_size: usize,
    in_channels: usize,
) -> Result<Vec<f32>, String> {
    if image_size == 0
        || patch_size == 0
        || in_channels == 0
        || !image_size.is_multiple_of(patch_size)
    {
        return Err("Invalid image dimensions for patchification".into());
    }
    let grid = image_size / patch_size;
    let num_patches = grid
        .checked_mul(grid)
        .ok_or_else(|| "Image patch grid overflow".to_string())?;
    let patch_dim = patch_size
        .checked_mul(patch_size)
        .and_then(|area| area.checked_mul(in_channels))
        .ok_or_else(|| "Image patch dimension overflow".to_string())?;
    let total_elems = num_patches
        .checked_mul(patch_dim)
        .ok_or_else(|| "Image patch element count overflow".to_string())?;
    let expected_bytes = image_size
        .checked_mul(image_size)
        .and_then(|pixels| pixels.checked_mul(in_channels))
        .ok_or_else(|| "RGB buffer byte count overflow".to_string())?;
    if rgb.len() != expected_bytes {
        return Err(format!(
            "RGB buffer size mismatch: expected {} bytes, got {}",
            expected_bytes,
            rgb.len()
        ));
    }
    let mut out = vec![0.0f32; total_elems];
    #[cfg(has_zig_kernels)]
    {
        unsafe {
            zigma_patchify_rgb_f32(
                rgb.as_ptr(),
                image_size,
                patch_size,
                in_channels,
                out.as_mut_ptr(),
            );
        }
    }
    #[cfg(not(has_zig_kernels))]
    {
        patchify_rgb_scalar_ref(rgb, image_size, patch_size, in_channels, &mut out);
    }
    Ok(out)
}

#[inline]
#[allow(dead_code)]
pub(crate) fn patchify_rgb_scalar_ref(
    rgb: &[u8],
    image_size: usize,
    patch_size: usize,
    in_channels: usize,
    out: &mut [f32],
) {
    let grid = image_size / patch_size;
    let mut out_idx = 0;
    for gy in 0..grid {
        for gx in 0..grid {
            for py in 0..patch_size {
                let y = gy * patch_size + py;
                for px in 0..patch_size {
                    let x = gx * patch_size + px;
                    let base = (y * image_size + x) * in_channels;
                    for ch in 0..in_channels {
                        let byte = rgb.get(base + ch).copied().unwrap_or(0);
                        out[out_idx] = (byte as f32 / 127.5) - 1.0;
                        out_idx += 1;
                    }
                }
            }
        }
    }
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
    let bf16_status = if packed_zig == packed_ref && unpacked_zig.len() == unpacked_ref.len() {
        "bit-exact parity verified"
    } else {
        "PARITY MISMATCH"
    };
    let _ = writeln!(
        report,
        "  BF16 Pack+Unpack [204,800 floats]: Zig={:.2}ms ({bf16_status})",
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

    #[test]
    #[allow(clippy::excessive_precision)]
    fn zig_fp16_matches_scalar_and_clamps() {
        let vals = [
            0.0f32,
            -0.0,
            1.0,
            -1.5,
            65504.0,
            -65504.0,
            100_000.0,
            -90_000.0,
            0.00006103515625, // min normal f16
            0.00000005960464, // subnormal f16
            std::f32::consts::PI,
            -42.5,
            12.345,
        ];
        let packed_z = pack_fp16_bytes(&vals).expect("pack zig fp16");
        let packed_r = pack_fp16_scalar_ref(&vals).expect("pack scalar fp16");
        assert_eq!(packed_z, packed_r);

        let unpacked_z = unpack_fp16_bytes(&packed_z).expect("unpack zig fp16");
        let unpacked_r = unpack_fp16_scalar_ref(&packed_r).expect("unpack scalar fp16");
        for (a, b) in unpacked_z.iter().zip(&unpacked_r) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(unpacked_z[4], 65504.0);
        assert_eq!(unpacked_z[5], -65504.0);
        assert_eq!(unpacked_z[6], 65504.0);
        assert_eq!(unpacked_z[7], -65504.0);

        // NaN & Inf error out
        assert!(pack_fp16_bytes(&[1.0, f32::NAN]).is_err());
        assert!(pack_fp16_bytes(&[1.0, f32::INFINITY]).is_err());
        assert!(pack_fp16_bytes(&[1.0, f32::NEG_INFINITY]).is_err());
        assert!(pack_fp16_scalar_ref(&[1.0, f32::NAN]).is_err());
        assert!(pack_fp16_scalar_ref(&[1.0, f32::INFINITY]).is_err());
        assert!(pack_fp16_scalar_ref(&[1.0, f32::NEG_INFINITY]).is_err());
    }

    #[test]
    fn zig_hwc_u8_to_chw_f32_and_patchify_parity() {
        let (w, h) = (7usize, 5usize); // non-multiple of 8
        let mut raw_rgb = Vec::with_capacity(w * h * 3);
        for i in 0..w * h * 3 {
            raw_rgb.push((i * 17 % 256) as u8);
        }

        let chw_z = hwc_u8_to_chw_f32(&raw_rgb, w, h).expect("chw zig");
        let mut chw_r = vec![0.0f32; 3 * w * h];
        hwc_u8_to_chw_scalar_ref(&raw_rgb, w, h, &mut chw_r);
        assert_eq!(chw_z.len(), chw_r.len());
        for (a, b) in chw_z.iter().zip(&chw_r) {
            assert!((a - b).abs() < 1e-6);
        }

        let img_size = 32usize;
        let p_size = 8usize;
        let channels = 3usize;
        let mut square_rgb = Vec::with_capacity(img_size * img_size * channels);
        for i in 0..img_size * img_size * channels {
            square_rgb.push((i * 23 % 256) as u8);
        }

        let patches_z =
            patchify_rgb_bytes(&square_rgb, img_size, p_size, channels).expect("patchify zig");
        let mut patches_r =
            vec![0.0f32; (img_size / p_size) * (img_size / p_size) * (p_size * p_size * channels)];
        patchify_rgb_scalar_ref(&square_rgb, img_size, p_size, channels, &mut patches_r);
        assert_eq!(patches_z.len(), patches_r.len());
        for (a, b) in patches_z.iter().zip(&patches_r) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn zig_ffi_wrappers_reject_overflow_and_mismatches_without_panicking() {
        // 1. AdamW length mismatch
        let mut w = vec![1.0f32; 4];
        let g = vec![0.1f32; 3];
        let mut m = vec![0.0f32; 4];
        let mut v = vec![0.0f32; 4];
        assert!(try_adamw_step_f32(
            &mut w, &g, &mut m, &mut v, 0.9, 0.1, 0.95, 0.05, 10.0, 20.0, 1e-3, 0.01, 1e-8
        )
        .is_err());
        adamw_step_f32(
            &mut w, &g, &mut m, &mut v, 0.9, 0.1, 0.95, 0.05, 10.0, 20.0, 1e-3, 0.01, 1e-8,
        );
        assert_eq!(w, vec![1.0f32; 4]);

        // 2. GEMV overflow (k * n wraps) and short buffers
        let mut out = vec![7.0f32; 2];
        assert!(try_gemv_row_major_f32(&[1.0], &[1.0], usize::MAX, 2, &mut out).is_err());
        gemv_row_major_f32(&[1.0], &[1.0], usize::MAX, 2, &mut out);
        assert_eq!(out, vec![7.0f32; 2]);
        assert!(try_gemv_row_major_f32(&[1.0], &[1.0], 2, 2, &mut out).is_err());

        // 3. accumulate_weighted_v_f32 mul and add overflow
        let mut acc_out = vec![3.0f32; 4];
        assert!(try_accumulate_weighted_v_f32(
            &[1.0, 1.0],
            &[0.0; 4],
            usize::MAX,
            0,
            4,
            &mut acc_out
        )
        .is_err());
        assert!(try_accumulate_weighted_v_f32(
            &[1.0, 1.0],
            &[0.0; 4],
            4,
            usize::MAX,
            4,
            &mut acc_out
        )
        .is_err());
        assert!(try_accumulate_weighted_v_f32(&[1.0], &[0.0; 2], 4, 0, 8, &mut acc_out).is_err());
        accumulate_weighted_v_f32(&[1.0, 1.0], &[0.0; 4], usize::MAX, 0, 4, &mut acc_out);
        assert_eq!(acc_out, vec![3.0f32; 4]);

        // 4. rmsnorm_f32 zero dims and seq_len * d_model overflow
        let mut rms_out = vec![5.0f32; 4];
        assert!(try_rmsnorm_f32(&[1.0; 4], &[1.0; 4], 0, 4, 1e-5, &mut rms_out).is_err());
        assert!(try_rmsnorm_f32(&[1.0; 4], &[1.0; 4], 4, 0, 1e-5, &mut rms_out).is_err());
        assert!(try_rmsnorm_f32(&[1.0; 4], &[1.0; 4], usize::MAX, 2, 1e-5, &mut rms_out).is_err());
        rmsnorm_f32(&[1.0; 4], &[1.0; 4], usize::MAX, 2, 1e-5, &mut rms_out);
        assert_eq!(rms_out, vec![5.0f32; 4]);

        // 5. swiglu_f32 mismatch
        let mut sw_out = vec![9.0f32; 4];
        assert!(try_swiglu_f32(&[1.0; 4], &[1.0; 3], &mut sw_out).is_err());
        swiglu_f32(&[1.0; 4], &[1.0; 3], &mut sw_out);
        assert_eq!(sw_out, vec![9.0f32; 4]);

        // 6. hwc_u8_to_chw_f32 overflow (w * h wraps and w * h * 3 wraps)
        assert!(hwc_u8_to_chw_f32(&[], usize::MAX, 2).is_err());
        assert!(hwc_u8_to_chw_f32(&[], (usize::MAX / 3) + 1, 1).is_err());

        // 7. patchify_rgb_bytes overflow (on 64-bit, (1<<32)*(1<<32) wraps to 0!)
        let half_shift = usize::BITS / 2;
        let overflow_side = 1usize << half_shift;
        assert!(patchify_rgb_bytes(&[], overflow_side, overflow_side, 1).is_err());
        assert!(patchify_rgb_bytes(&[], 4, 4, usize::MAX).is_err());
    }
}
