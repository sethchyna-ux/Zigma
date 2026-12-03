use super::DistributedError;
use crate::zgeneration::TensorWireDtype;
use std::collections::HashMap;
use tonic::Status;

pub const FP16_MAX_FINITE: f32 = 65504.0;
pub const INT8_WIRE_BLOCK_SIZE: usize = 64;
pub const IMAGE_LORA_STREAM_CHUNK_BYTES: usize = 2 * 1024 * 1024;

/// Packs a dictionary of named tensor arrays into a compact, zero-overhead binary buffer.
/// Layout: [num_tensors: u32] { [name_len: u16][name_bytes][num_floats: u32][floats: 4 * num_floats] }
pub fn pack_weights_bin(map: &HashMap<String, Vec<f32>>) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(map.len() as u32).to_le_bytes());
    // Stable key ordering makes ZGS2 snapshots byte-identical across processes,
    // which is required for the coordinator's worker-shard manifest hash.
    let mut names: Vec<&String> = map.keys().collect();
    names.sort_unstable();
    for name in names {
        let tensor = &map[name];
        let name_bytes = name.as_bytes();
        bytes.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        bytes.extend_from_slice(name_bytes);
        bytes.extend_from_slice(&(tensor.len() as u32).to_le_bytes());
        let float_bytes: &[u8] = bytemuck::cast_slice(tensor);
        bytes.extend_from_slice(float_bytes);
    }
    bytes
}

/// Unpacks a compact binary buffer into a dictionary of named tensor arrays.
pub fn unpack_weights_bin(data: &[u8]) -> HashMap<String, Vec<f32>> {
    let mut map = HashMap::new();
    if data.len() < 4 {
        return map;
    }
    let num_tensors = u32::from_le_bytes(data[0..4].try_into().unwrap_or([0; 4])) as usize;
    let mut offset = 4;
    for _ in 0..num_tensors {
        if offset + 2 > data.len() {
            break;
        }
        let name_len =
            u16::from_le_bytes(data[offset..offset + 2].try_into().unwrap_or([0; 2])) as usize;
        offset += 2;
        if offset + name_len > data.len() {
            break;
        }
        let name = String::from_utf8_lossy(&data[offset..offset + name_len]).to_string();
        offset += name_len;
        if offset + 4 > data.len() {
            break;
        }
        let num_floats =
            u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap_or([0; 4])) as usize;
        offset += 4;
        let byte_len = num_floats * 4;
        if offset + byte_len > data.len() {
            break;
        }
        let slice = &data[offset..offset + byte_len];
        let mut floats = vec![0.0f32; num_floats];
        let float_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut floats);
        float_bytes.copy_from_slice(slice);
        offset += byte_len;
        map.insert(name, floats);
    }
    map
}

pub(super) fn validate_weights(
    expected: &HashMap<String, Vec<f32>>,
    weights: &HashMap<String, Vec<f32>>,
) -> Result<(), Status> {
    for (name, w) in expected {
        if weights
            .get(name)
            .is_none_or(|v| v.len() != w.len() || !crate::compute::zig_kernels::check_finite_f32(v))
        {
            return Err(Status::invalid_argument(format!(
                "missing/malformed parameter {name}"
            )));
        }
    }
    Ok(())
}

pub(super) fn validate_optimizer_moment_map(
    expected: &HashMap<String, Vec<f32>>,
    moments: &HashMap<String, Vec<f32>>,
    label: &str,
) -> Result<(), Status> {
    for (name, vec) in moments {
        let Some(w) = expected.get(name) else {
            return Err(Status::invalid_argument(format!(
                "unknown {label} parameter {name}"
            )));
        };
        if vec.len() != w.len() || !crate::compute::zig_kernels::check_finite_f32(vec) {
            return Err(Status::invalid_argument(format!(
                "malformed {label} parameter {name}"
            )));
        }
    }
    Ok(())
}

/// Versioned FP32 snapshot envelope; legacy JSON remains readable. Avoids JSON
/// float expansion and redundant weight copies in the checkpoint RPC.
pub fn encode_snapshot(s: &crate::training::checkpoint::WorkerSnapshot) -> Result<Vec<u8>, String> {
    let header = crate::training::checkpoint::WorkerSnapshot {
        version: s.version,
        step: s.step,
        start_layer: s.start_layer,
        end_layer: s.end_layer,
        config: s.config.clone(),
        trainer: s.trainer.clone(),
        weights: HashMap::new(),
        optimizer_m: HashMap::new(),
        optimizer_v: HashMap::new(),
    };
    let header = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    let mut bytes = b"ZGS2".to_vec();
    for part in [
        header,
        pack_weights_bin(&s.weights),
        pack_weights_bin(&s.optimizer_m),
        pack_weights_bin(&s.optimizer_v),
    ] {
        let size =
            u32::try_from(part.len()).map_err(|_| "snapshot section exceeds u32".to_string())?;
        bytes.extend_from_slice(&size.to_le_bytes());
        bytes.extend_from_slice(&part);
    }
    Ok(bytes)
}
pub fn decode_snapshot(
    bytes: &[u8],
) -> Result<crate::training::checkpoint::WorkerSnapshot, String> {
    if !bytes.starts_with(b"ZGS2") {
        return serde_json::from_slice(bytes).map_err(|e| e.to_string());
    }
    let mut tail = &bytes[4..];
    let mut parts = Vec::new();
    for _ in 0..4 {
        let n_bytes = tail.get(..4).ok_or("truncated snapshot section")?;
        let n_arr: [u8; 4] = n_bytes
            .try_into()
            .map_err(|_| "truncated snapshot section".to_string())?;
        let n = u32::from_le_bytes(n_arr) as usize;
        tail = &tail[4..];
        parts.push(tail.get(..n).ok_or("truncated snapshot data")?);
        tail = &tail[n..];
    }
    if !tail.is_empty() {
        return Err("trailing snapshot data".into());
    }
    let mut snapshot: crate::training::checkpoint::WorkerSnapshot =
        serde_json::from_slice(parts[0]).map_err(|e| e.to_string())?;
    let mut maps = Vec::new();
    for data in &parts[1..] {
        let map = unpack_weights_bin(data);
        let expected = 4 + map
            .iter()
            .map(|(n, v)| 2 + n.len() + 4 + v.len() * 4)
            .sum::<usize>();
        let header_bytes: [u8; 4] = data
            .get(..4)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| "malformed snapshot tensor map".to_string())?;
        if expected != data.len() || u32::from_le_bytes(header_bytes) as usize != map.len() {
            return Err("malformed snapshot tensor map".into());
        }
        maps.push(map);
    }
    snapshot.optimizer_v = maps
        .pop()
        .ok_or_else(|| "missing optimizer_v map in snapshot".to_string())?;
    snapshot.optimizer_m = maps
        .pop()
        .ok_or_else(|| "missing optimizer_m map in snapshot".to_string())?;
    snapshot.weights = maps
        .pop()
        .ok_or_else(|| "missing weights map in snapshot".to_string())?;
    Ok(snapshot)
}

/// Packs an `f32` slice into tightly packed little-endian bytes for zero-copy gRPC transport.
#[inline]
pub fn pack_f32_le_bytes(src: &[f32]) -> Vec<u8> {
    #[cfg(target_endian = "little")]
    {
        bytemuck::cast_slice::<f32, u8>(src).to_vec()
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = Vec::with_capacity(src.len() * std::mem::size_of::<f32>());
        for &val in src {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }
}

/// Unpacks tightly packed little-endian `f32` bytes into a `Vec<f32>`, validating 4-byte alignment.
#[inline]
pub fn unpack_f32_le_bytes(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!(
            "invalid f32 byte length {}: must be a multiple of 4",
            bytes.len()
        ));
    }
    #[cfg(target_endian = "little")]
    {
        let mut out = vec![0.0f32; bytes.len() / 4];
        bytemuck::cast_slice_mut::<f32, u8>(&mut out).copy_from_slice(bytes);
        Ok(out)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let (chunks, _) = bytes.as_chunks::<4>();
        let mut out = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            out.push(f32::from_le_bytes(*chunk));
        }
        Ok(out)
    }
}

/// Converts f32 boundary activations/gradients to packed bf16 (u16) before gRPC send,
/// cutting boundary payload from 4096.0 KiB to 2048.0 KiB with zero allocation overhead.
#[inline]
pub fn pack_f32_to_bf16_bytes(src: &[f32]) -> Vec<u8> {
    crate::compute::zig_kernels::pack_bf16_bytes(src)
}

/// Unpacks bf16 (u16) bytes back into f32 tensor slice on the receiving node.
#[inline]
pub fn unpack_bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    crate::compute::zig_kernels::unpack_bf16_bytes(bytes)
}

/// Converts finite `f32` activations/gradients into little-endian IEEE 754 `fp16` bytes.
/// Rejects `NaN`/`Inf` before clamping finite values into `[-65504.0, 65504.0]` so large
/// magnitudes never become false `f16::INFINITY` while genuine non-finite faults still trip.
pub fn pack_f32_to_fp16_bytes(src: &[f32]) -> Result<Vec<u8>, String> {
    crate::compute::zig_kernels::pack_fp16_bytes(src)
}

/// Unpacks little-endian IEEE 754 `fp16` bytes into an `f32` buffer for worker compute.
pub fn unpack_fp16_bytes_to_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    crate::compute::zig_kernels::unpack_fp16_bytes(bytes)
}

/// Computes the exact wire payload byte length for block-64 symmetric INT8 compression.
#[inline]
pub fn int8_block_wire_byte_len(num_elems: usize) -> Option<usize> {
    let blocks = num_elems.div_ceil(INT8_WIRE_BLOCK_SIZE);
    let scale_bytes = blocks.checked_mul(4)?;
    4usize.checked_add(scale_bytes)?.checked_add(num_elems)
}

/// Packs finite `f32` activations/gradients using per-64-element block symmetric INT8 quantization:
/// `[num_elems: u32 LE] { [scale: f32 LE][q0..qN-1: i8] }`.
/// Reduces boundary payloads by ~3.76x vs FP32 (~1.88x vs FP16) while preserving dynamic range
/// across arbitrarily tiny gradients and large activations.
pub fn pack_f32_to_int8_block_bytes(src: &[f32]) -> Result<Vec<u8>, String> {
    let num_elems_u32 =
        u32::try_from(src.len()).map_err(|_| "int8 wire tensor exceeds u32 length".to_string())?;
    let total_bytes = int8_block_wire_byte_len(src.len())
        .ok_or_else(|| "int8 wire tensor byte length overflow".to_string())?;
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&num_elems_u32.to_le_bytes());

    for block in src.chunks(INT8_WIRE_BLOCK_SIZE) {
        let mut max_abs = 0.0f32;
        for &v in block {
            if !v.is_finite() {
                return Err("non-finite value in int8 block wire tensor".into());
            }
            let abs = v.abs();
            if abs > max_abs {
                max_abs = abs;
            }
        }
        let scale = max_abs / 127.0f32;
        if !scale.is_finite() {
            return Err("non-finite block scale in int8 wire tensor".into());
        }
        out.extend_from_slice(&scale.to_le_bytes());
        let inv_scale = if scale > 0.0f32 {
            1.0f32 / scale
        } else {
            0.0f32
        };
        for &v in block {
            let q = (v * inv_scale).round().clamp(-127.0f32, 127.0f32) as i8;
            out.push(q as u8);
        }
    }
    Ok(out)
}

/// Unpacks a block-64 symmetric INT8 wire payload back into an `f32` vector.
pub fn unpack_int8_block_bytes_to_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let header: [u8; 4] = bytes
        .get(..4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| "truncated int8 wire header".to_string())?;
    let num_elems = u32::from_le_bytes(header) as usize;
    let expected_bytes = int8_block_wire_byte_len(num_elems)
        .ok_or_else(|| "int8 wire byte length overflow".to_string())?;
    if bytes.len() != expected_bytes {
        return Err(format!(
            "invalid int8 wire byte length: expected {expected_bytes}, got {}",
            bytes.len()
        ));
    }

    let mut out = Vec::with_capacity(num_elems);
    let mut offset = 4usize;
    let mut remaining = num_elems;
    while remaining > 0 {
        let block_len = remaining.min(INT8_WIRE_BLOCK_SIZE);
        let scale_bytes: [u8; 4] = bytes[offset..offset + 4]
            .try_into()
            .map_err(|_| "truncated int8 wire block scale".to_string())?;
        let scale = f32::from_le_bytes(scale_bytes);
        if !scale.is_finite() || scale < 0.0f32 {
            return Err(format!("invalid int8 wire block scale {scale}"));
        }
        offset += 4;
        for &qb in &bytes[offset..offset + block_len] {
            out.push(f32::from(qb as i8) * scale);
        }
        offset += block_len;
        remaining -= block_len;
    }
    Ok(out)
}

/// Reassembles offset-ordered streamed binary frames with strict bounds & EOF validation.
pub struct ChunkedBlobAssembler {
    buffer: Vec<u8>,
    expected_offset: u64,
    total_size: Option<u64>,
    max_bytes: u64,
    completed: bool,
}

impl ChunkedBlobAssembler {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            buffer: Vec::new(),
            expected_offset: 0,
            total_size: None,
            max_bytes,
            completed: false,
        }
    }

    pub fn push(
        &mut self,
        offset: u64,
        total_size: u64,
        data: &[u8],
        eof: bool,
    ) -> Result<(), String> {
        if self.completed {
            return Err("received chunk after EOF".into());
        }
        if total_size > self.max_bytes {
            return Err(format!(
                "streamed blob size {total_size} exceeds limit {}",
                self.max_bytes
            ));
        }
        if offset != self.expected_offset {
            return Err(format!(
                "stream offset mismatch: expected {}, got {offset}",
                self.expected_offset
            ));
        }
        if let Some(expected_total) = self.total_size {
            if expected_total != total_size {
                return Err("stream total-size mismatch".into());
            }
        } else {
            self.total_size = Some(total_size);
            self.buffer
                .reserve(total_size.min(64 * 1024 * 1024) as usize);
        }
        self.expected_offset = self
            .expected_offset
            .checked_add(data.len() as u64)
            .filter(|&off| off <= total_size && off <= self.max_bytes)
            .ok_or_else(|| "streamed blob exceeded declared size limit".to_string())?;
        self.buffer.extend_from_slice(data);
        if eof {
            if self.expected_offset != total_size {
                return Err("truncated streamed blob at EOF".into());
            }
            self.completed = true;
        }
        Ok(())
    }

    pub fn finish(self) -> Result<Vec<u8>, String> {
        if !self.completed || self.total_size != Some(self.buffer.len() as u64) {
            return Err("streamed blob ended before EOF".into());
        }
        Ok(self.buffer)
    }
}

pub(super) fn encode_wire_tensor(src: &[f32], dtype: TensorWireDtype) -> Result<Vec<u8>, String> {
    match dtype {
        TensorWireDtype::TensorWireF32Le => Ok(pack_f32_le_bytes(src)),
        TensorWireDtype::TensorWireBf16Le => Ok(pack_f32_to_bf16_bytes(src)),
        TensorWireDtype::TensorWireFp16Le => pack_f32_to_fp16_bytes(src),
        TensorWireDtype::TensorWireInt8BlockLe => pack_f32_to_int8_block_bytes(src),
    }
}

pub(super) fn decode_wire_tensor(
    bin: &[u8],
    wire_dtype: i32,
    legacy_bf16: &[u8],
    legacy_f32: &[f32],
    expected_elems: usize,
    label: &str,
) -> Result<Vec<f32>, Status> {
    let populated_count = usize::from(!bin.is_empty())
        + usize::from(!legacy_bf16.is_empty())
        + usize::from(!legacy_f32.is_empty());
    if populated_count > 1 {
        return Err(Status::invalid_argument(format!(
            "{label} request cannot combine binary and legacy tensor fields"
        )));
    }
    let values = if !bin.is_empty() {
        let dtype = TensorWireDtype::try_from(wire_dtype).map_err(|_| {
            Status::invalid_argument(format!("unsupported {label} wire_dtype: {wire_dtype}"))
        })?;
        match dtype {
            TensorWireDtype::TensorWireF32Le => {
                let expected_bytes = expected_elems.checked_mul(4).ok_or_else(|| {
                    Status::invalid_argument(format!("{label} f32 byte length overflow"))
                })?;
                if bin.len() != expected_bytes {
                    return Err(Status::invalid_argument(format!(
                        "invalid f32 {label} byte length: expected {expected_bytes}, got {}",
                        bin.len()
                    )));
                }
                unpack_f32_le_bytes(bin).map_err(Status::invalid_argument)?
            }
            TensorWireDtype::TensorWireBf16Le => {
                let expected_bytes = expected_elems.checked_mul(2).ok_or_else(|| {
                    Status::invalid_argument(format!("{label} bf16 byte length overflow"))
                })?;
                if bin.len() != expected_bytes {
                    return Err(Status::invalid_argument(format!(
                        "invalid bf16 {label} byte length: expected {expected_bytes}, got {}",
                        bin.len()
                    )));
                }
                unpack_bf16_bytes_to_f32(bin)
            }
            TensorWireDtype::TensorWireFp16Le => {
                let expected_bytes = expected_elems.checked_mul(2).ok_or_else(|| {
                    Status::invalid_argument(format!("{label} fp16 byte length overflow"))
                })?;
                if bin.len() != expected_bytes {
                    return Err(Status::invalid_argument(format!(
                        "invalid fp16 {label} byte length: expected {expected_bytes}, got {}",
                        bin.len()
                    )));
                }
                unpack_fp16_bytes_to_f32(bin).map_err(Status::invalid_argument)?
            }
            TensorWireDtype::TensorWireInt8BlockLe => {
                let expected_bytes = int8_block_wire_byte_len(expected_elems).ok_or_else(|| {
                    Status::invalid_argument(format!("{label} int8 byte length overflow"))
                })?;
                if bin.len() != expected_bytes {
                    return Err(Status::invalid_argument(format!(
                        "invalid int8 {label} byte length: expected {expected_bytes}, got {}",
                        bin.len()
                    )));
                }
                let decoded =
                    unpack_int8_block_bytes_to_f32(bin).map_err(Status::invalid_argument)?;
                if decoded.len() != expected_elems {
                    return Err(Status::invalid_argument(format!(
                        "invalid int8 {label} element count: expected {expected_elems}, got {}",
                        decoded.len()
                    )));
                }
                decoded
            }
        }
    } else if !legacy_bf16.is_empty() {
        let expected_bytes = expected_elems.checked_mul(2).ok_or_else(|| {
            Status::invalid_argument(format!("{label} bf16 byte length overflow"))
        })?;
        if legacy_bf16.len() != expected_bytes {
            return Err(Status::invalid_argument(format!(
                "invalid bf16 {label} byte length: expected {expected_bytes}, got {}",
                legacy_bf16.len()
            )));
        }
        unpack_bf16_bytes_to_f32(legacy_bf16)
    } else {
        if legacy_f32.len() != expected_elems {
            return Err(Status::invalid_argument(format!(
                "invalid {label} element count: expected {expected_elems}, got {}",
                legacy_f32.len()
            )));
        }
        legacy_f32.to_vec()
    };
    if !crate::compute::zig_kernels::check_finite_f32(&values) {
        return Err(Status::invalid_argument(format!("non-finite {label}")));
    }
    Ok(values)
}

pub(super) fn decode_wire_tensor_response(
    bin: &[u8],
    wire_dtype: i32,
    legacy_bf16: &[u8],
    legacy_f32: &[f32],
    label: &str,
) -> Result<(Vec<f32>, usize), DistributedError> {
    let populated_count = usize::from(!bin.is_empty())
        + usize::from(!legacy_bf16.is_empty())
        + usize::from(!legacy_f32.is_empty());
    if populated_count > 1 {
        return Err(DistributedError::Session(format!(
            "worker returned conflicting binary and legacy {label} buffers"
        )));
    }
    if !bin.is_empty() {
        let dtype = TensorWireDtype::try_from(wire_dtype).map_err(|_| {
            DistributedError::Session(format!(
                "worker returned unsupported {label} wire_dtype: {wire_dtype}"
            ))
        })?;
        return match dtype {
            TensorWireDtype::TensorWireF32Le => {
                let values = unpack_f32_le_bytes(bin).map_err(DistributedError::Session)?;
                Ok((values, bin.len()))
            }
            TensorWireDtype::TensorWireBf16Le => {
                if !bin.len().is_multiple_of(2) {
                    return Err(DistributedError::Session(format!(
                        "worker returned odd-length bf16 {label} buffer"
                    )));
                }
                Ok((unpack_bf16_bytes_to_f32(bin), bin.len()))
            }
            TensorWireDtype::TensorWireFp16Le => {
                let values = unpack_fp16_bytes_to_f32(bin).map_err(DistributedError::Session)?;
                Ok((values, bin.len()))
            }
            TensorWireDtype::TensorWireInt8BlockLe => {
                let values =
                    unpack_int8_block_bytes_to_f32(bin).map_err(DistributedError::Session)?;
                Ok((values, bin.len()))
            }
        };
    }
    if !legacy_bf16.is_empty() {
        if !legacy_bf16.len().is_multiple_of(2) {
            return Err(DistributedError::Session(format!(
                "worker returned odd-length bf16 {label} buffer"
            )));
        }
        return Ok((unpack_bf16_bytes_to_f32(legacy_bf16), legacy_bf16.len()));
    }
    Ok((legacy_f32.to_vec(), std::mem::size_of_val(legacy_f32)))
}
