// FP16 little‑endian packing/unpacking helpers used for wire tensor transport.
// The functions reject non‑finite values and clamp to the IEEE‑754 half‑precision range.

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};

use half::f16;

/// Pack an iterator of `f32` values into a little‑endian FP16 byte buffer.
///
/// * Finite values are clamped to `[-65504.0, 65504.0]`.
/// * NaN/Inf are returned as an error to avoid silent overflow.
pub fn pack_fp16_le<I: IntoIterator<Item = f32>>(values: I) -> Result<Vec<u8>, String> {
    let iter = values.into_iter();
    let mut buf = Vec::with_capacity(iter.size_hint().0 * 2);
    for v in iter {
        if !v.is_finite() {
            return Err("non‑finite f32 value encountered while packing FP16".into());
        }
        let clamped = v.clamp(-65504.0, 65504.0);
        let half = f16::from_f32(clamped);
        buf.write_u16::<LittleEndian>(half.to_bits())
            .map_err(|e| e.to_string())?;
    }
    Ok(buf)
}

/// Unpack a little‑endian FP16 byte slice into a `Vec<f32>`.
/// Returns an error if the slice length is not a multiple of 2.
pub fn unpack_fp16_le(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(2) {
        return Err(format!(
            "invalid fp16 byte length {}: must be a multiple of 2",
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut rdr = std::io::Cursor::new(bytes);
    while let Ok(bits) = rdr.read_u16::<LittleEndian>() {
        out.push(f16::from_bits(bits).to_f32());
    }
    Ok(out)
}
