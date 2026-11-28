use super::DistributedError;
use crate::zgeneration::TensorWireDtype;
use std::collections::HashMap;
use tonic::Status;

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
        let n = tail.get(..4).ok_or("truncated snapshot section")?;
        let n = u32::from_le_bytes(n.try_into().unwrap()) as usize;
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
        if data.len() < 4
            || expected != data.len()
            || u32::from_le_bytes(data[..4].try_into().unwrap()) as usize != map.len()
        {
            return Err("malformed snapshot tensor map".into());
        }
        maps.push(map);
    }
    snapshot.optimizer_v = maps.pop().unwrap();
    snapshot.optimizer_m = maps.pop().unwrap();
    snapshot.weights = maps.pop().unwrap();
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

pub(super) fn encode_wire_tensor(src: &[f32], dtype: TensorWireDtype) -> Vec<u8> {
    match dtype {
        TensorWireDtype::TensorWireF32Le => pack_f32_le_bytes(src),
        TensorWireDtype::TensorWireBf16Le => pack_f32_to_bf16_bytes(src),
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
