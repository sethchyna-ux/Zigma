// FP16 little‑endian packing/unpacking helpers used for wire tensor transport.
// The functions reject non‑finite values and clamp to the IEEE‑754 half‑precision range.

/// Pack an iterator of `f32` values into a little‑endian FP16 byte buffer.
///
/// * Finite values are clamped to `[-65504.0, 65504.0]`.
/// * NaN/Inf are returned as an error to avoid silent overflow.
pub fn pack_fp16_le<I: IntoIterator<Item = f32>>(values: I) -> Result<Vec<u8>, String> {
    let vals: Vec<f32> = values.into_iter().collect();
    crate::compute::zig_kernels::pack_fp16_bytes(&vals)
}

/// Unpack a little‑endian FP16 byte slice into a `Vec<f32>`.
/// Returns an error if the slice length is not a multiple of 2.
pub fn unpack_fp16_le(bytes: &[u8]) -> Result<Vec<f32>, String> {
    crate::compute::zig_kernels::unpack_fp16_bytes(bytes)
}
