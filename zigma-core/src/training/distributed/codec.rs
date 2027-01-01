use super::DistributedError;
use crate::zgeneration::TensorWireDtype;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;
use tonic::Status;

pub const FP16_MAX_FINITE: f32 = 65504.0;
pub const INT8_WIRE_BLOCK_SIZE: usize = 64;
pub const IMAGE_LORA_STREAM_CHUNK_BYTES: usize = 2 * 1024 * 1024;
const SNAPSHOT_IO_BUF_BYTES: usize = 4 * 1024 * 1024;
const MAX_SNAPSHOT_HEADER_BYTES: usize = 16 * 1024 * 1024;

fn checked_packed_weights_bin_len(map: &HashMap<String, Vec<f32>>) -> Result<usize, String> {
    if u32::try_from(map.len()).is_err() {
        return Err("snapshot tensor map count exceeds u32".into());
    }
    let mut total: usize = 4;
    for (name, tensor) in map {
        if u16::try_from(name.len()).is_err() {
            return Err(format!("snapshot tensor name exceeds u16: {name}"));
        }
        if u32::try_from(tensor.len()).is_err() {
            return Err(format!("snapshot tensor length exceeds u32: {name}"));
        }
        let float_bytes = tensor
            .len()
            .checked_mul(4)
            .ok_or_else(|| "snapshot tensor byte length overflow".to_string())?;
        total = total
            .checked_add(2)
            .and_then(|v| v.checked_add(name.len()))
            .and_then(|v| v.checked_add(4))
            .and_then(|v| v.checked_add(float_bytes))
            .ok_or_else(|| "snapshot section byte length overflow".to_string())?;
    }
    Ok(total)
}

fn write_weights_bin<W: Write>(w: &mut W, map: &HashMap<String, Vec<f32>>) -> std::io::Result<()> {
    let count = u32::try_from(map.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "tensor map count exceeds u32",
        )
    })?;
    w.write_all(&count.to_le_bytes())?;
    // Stable key ordering makes ZGS2 snapshots byte-identical across processes,
    // which is required for the coordinator's worker-shard manifest hash.
    let mut names: Vec<&String> = map.keys().collect();
    names.sort_unstable();
    for name in names {
        let tensor = &map[name];
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "tensor name exceeds u16")
        })?;
        let tensor_len = u32::try_from(tensor.len()).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "tensor length exceeds u32",
            )
        })?;
        w.write_all(&name_len.to_le_bytes())?;
        w.write_all(name_bytes)?;
        w.write_all(&tensor_len.to_le_bytes())?;
        #[cfg(target_endian = "little")]
        {
            let float_bytes: &[u8] = bytemuck::cast_slice(tensor);
            w.write_all(float_bytes)?;
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &value in tensor {
                w.write_all(&value.to_le_bytes())?;
            }
        }
    }
    Ok(())
}

/// Packs a dictionary of named tensor arrays into a compact, zero-overhead binary buffer.
/// Layout: [num_tensors: u32] { [name_len: u16][name_bytes][num_floats: u32][floats: 4 * num_floats] }
pub fn pack_weights_bin(map: &HashMap<String, Vec<f32>>) -> Vec<u8> {
    let Ok(cap) = checked_packed_weights_bin_len(map) else {
        return Vec::new();
    };
    let mut bytes = Vec::with_capacity(cap);
    if write_weights_bin(&mut bytes, map).is_err() {
        return Vec::new();
    }
    bytes
}

/// Strictly unpacks a compact binary buffer into a dictionary of named tensor arrays,
/// returning an error on truncation, overflow, duplicate keys, or trailing garbage.
pub fn try_unpack_weights_bin(data: &[u8]) -> Result<HashMap<String, Vec<f32>>, String> {
    let mut cursor = std::io::Cursor::new(data);
    read_weights_bin_exact(&mut cursor, data.len())
}

/// Unpacks a compact binary buffer into a dictionary of named tensor arrays.
pub fn unpack_weights_bin(data: &[u8]) -> HashMap<String, Vec<f32>> {
    try_unpack_weights_bin(data).unwrap_or_default()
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

struct Sha256Sink {
    hasher: Sha256,
}

impl Write for Sha256Sink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.hasher.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn prepare_zgs2_header_and_sizes(
    s: &crate::training::checkpoint::WorkerSnapshot,
) -> Result<(Vec<u8>, [u32; 4], u64), String> {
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
    let header_bytes = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    let section_lens = [
        header_bytes.len(),
        checked_packed_weights_bin_len(&s.weights)?,
        checked_packed_weights_bin_len(&s.optimizer_m)?,
        checked_packed_weights_bin_len(&s.optimizer_v)?,
    ];
    let mut section_u32 = [0u32; 4];
    let mut total_len: u64 = 4; // "ZGS2"
    for (idx, len) in section_lens.into_iter().enumerate() {
        let size = u32::try_from(len).map_err(|_| "snapshot section exceeds u32".to_string())?;
        section_u32[idx] = size;
        total_len = total_len
            .checked_add(4)
            .and_then(|v| v.checked_add(u64::from(size)))
            .ok_or_else(|| "snapshot total length overflow".to_string())?;
    }
    Ok((header_bytes, section_u32, total_len))
}

/// Computes the exact byte length of the `ZGS2` encoding for `s` without allocating tensor buffers.
pub fn encoded_snapshot_len(
    s: &crate::training::checkpoint::WorkerSnapshot,
) -> Result<u64, String> {
    let (_, _, total_len) = prepare_zgs2_header_and_sizes(s)?;
    Ok(total_len)
}

/// Streams a versioned `ZGS2` FP32 snapshot directly into `w` without intermediate packed copies.
pub fn encode_snapshot_to_writer<W: Write>(
    w: &mut W,
    s: &crate::training::checkpoint::WorkerSnapshot,
) -> Result<u64, String> {
    let (header_bytes, section_u32, total_len) = prepare_zgs2_header_and_sizes(s)?;
    w.write_all(b"ZGS2").map_err(|e| e.to_string())?;
    w.write_all(&section_u32[0].to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&header_bytes).map_err(|e| e.to_string())?;
    w.write_all(&section_u32[1].to_le_bytes())
        .map_err(|e| e.to_string())?;
    write_weights_bin(w, &s.weights).map_err(|e| e.to_string())?;
    w.write_all(&section_u32[2].to_le_bytes())
        .map_err(|e| e.to_string())?;
    write_weights_bin(w, &s.optimizer_m).map_err(|e| e.to_string())?;
    w.write_all(&section_u32[3].to_le_bytes())
        .map_err(|e| e.to_string())?;
    write_weights_bin(w, &s.optimizer_v).map_err(|e| e.to_string())?;
    Ok(total_len)
}

/// Computes the canonical `sha256:...` digest of `encode_snapshot(s)` in streaming fashion.
pub fn hash_snapshot(s: &crate::training::checkpoint::WorkerSnapshot) -> Result<String, String> {
    let mut sink = Sha256Sink {
        hasher: Sha256::new(),
    };
    encode_snapshot_to_writer(&mut sink, s)?;
    Ok(format!("sha256:{:x}", sink.hasher.finalize()))
}

/// Versioned FP32 snapshot envelope; legacy JSON remains readable. Avoids JSON
/// float expansion and redundant weight copies in the checkpoint RPC.
pub fn encode_snapshot(s: &crate::training::checkpoint::WorkerSnapshot) -> Result<Vec<u8>, String> {
    let (header_bytes, section_u32, total_len) = prepare_zgs2_header_and_sizes(s)?;
    let cap = usize::try_from(total_len)
        .map_err(|_| "snapshot length exceeds platform address space".to_string())?;
    let mut bytes = Vec::with_capacity(cap);
    bytes.extend_from_slice(b"ZGS2");
    bytes.extend_from_slice(&section_u32[0].to_le_bytes());
    bytes.extend_from_slice(&header_bytes);
    bytes.extend_from_slice(&section_u32[1].to_le_bytes());
    write_weights_bin(&mut bytes, &s.weights).map_err(|e| e.to_string())?;
    bytes.extend_from_slice(&section_u32[2].to_le_bytes());
    write_weights_bin(&mut bytes, &s.optimizer_m).map_err(|e| e.to_string())?;
    bytes.extend_from_slice(&section_u32[3].to_le_bytes());
    write_weights_bin(&mut bytes, &s.optimizer_v).map_err(|e| e.to_string())?;
    Ok(bytes)
}

fn read_exact_u32<R: Read>(r: &mut R, err_msg: &str) -> Result<u32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(|_| err_msg.to_string())?;
    Ok(u32::from_le_bytes(buf))
}

const MAX_PREALLOC_MAP_ENTRIES: usize = 4096;
const MAX_LEGACY_JSON_SNAPSHOT_BYTES: u64 = 256 * 1024 * 1024;
const STREAM_READ_CHUNK_FLOATS: usize = 16 * 1024; // 64 KiB

fn read_weights_bin_exact<R: Read>(
    r: &mut R,
    section_len: usize,
) -> Result<HashMap<String, Vec<f32>>, String> {
    if section_len < 4 {
        return Err("malformed snapshot tensor map".into());
    }
    let num_tensors = read_exact_u32(r, "truncated snapshot data")? as usize;
    let mut consumed: usize = 4;
    if num_tensors > (section_len - consumed) / 6 {
        return Err("malformed snapshot tensor map".into());
    }
    // Cap upfront map preallocation so untrusted headers cannot trigger multi-GiB OOM aborts.
    let mut map = HashMap::with_capacity(num_tensors.min(MAX_PREALLOC_MAP_ENTRIES));
    let mut chunk_buf = [0u8; STREAM_READ_CHUNK_FLOATS * 4];
    for _ in 0..num_tensors {
        if section_len.saturating_sub(consumed) < 2 {
            return Err("malformed snapshot tensor map".into());
        }
        let mut name_len_buf = [0u8; 2];
        r.read_exact(&mut name_len_buf)
            .map_err(|_| "truncated snapshot data".to_string())?;
        let name_len = u16::from_le_bytes(name_len_buf) as usize;
        consumed += 2;
        if section_len.saturating_sub(consumed) < name_len.saturating_add(4) {
            return Err("malformed snapshot tensor map".into());
        }
        let mut name_bytes = vec![0u8; name_len];
        r.read_exact(&mut name_bytes)
            .map_err(|_| "truncated snapshot data".to_string())?;
        let name = String::from_utf8_lossy(&name_bytes).to_string();
        consumed += name_len;
        let num_floats = read_exact_u32(r, "truncated snapshot data")? as usize;
        consumed += 4;
        let byte_len = num_floats
            .checked_mul(4)
            .ok_or_else(|| "malformed snapshot tensor map".to_string())?;
        if section_len.saturating_sub(consumed) < byte_len {
            return Err("malformed snapshot tensor map".into());
        }
        // Stream tensor floats in bounded 64 KiB chunks so a bogus `num_floats` on a truncated
        // stream fails quickly instead of attempting a multi-GiB upfront allocation.
        let mut floats = Vec::with_capacity(num_floats.min(STREAM_READ_CHUNK_FLOATS * 16));
        let mut remaining_floats = num_floats;
        while remaining_floats > 0 {
            let take_floats = remaining_floats.min(STREAM_READ_CHUNK_FLOATS);
            let take_bytes = take_floats * 4;
            r.read_exact(&mut chunk_buf[..take_bytes])
                .map_err(|_| "truncated snapshot data".to_string())?;
            #[cfg(target_endian = "little")]
            {
                let src: &[f32] = bytemuck::cast_slice(&chunk_buf[..take_bytes]);
                floats.extend_from_slice(src);
            }
            #[cfg(not(target_endian = "little"))]
            {
                for chunk in chunk_buf[..take_bytes].chunks_exact(4) {
                    floats.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            remaining_floats -= take_floats;
        }
        consumed += byte_len;
        if map.insert(name, floats).is_some() {
            return Err("malformed snapshot tensor map".into());
        }
    }
    if consumed != section_len || map.len() != num_tensors {
        return Err("malformed snapshot tensor map".into());
    }
    Ok(map)
}

fn skip_and_validate_weights_bin_exact<R: Read + Seek>(
    r: &mut R,
    section_len: usize,
) -> Result<(), String> {
    if section_len < 4 {
        return Err("malformed snapshot tensor map".into());
    }
    let num_tensors = read_exact_u32(r, "truncated snapshot data")? as usize;
    let mut consumed: usize = 4;
    if num_tensors > (section_len - consumed) / 6 {
        return Err("malformed snapshot tensor map".into());
    }
    let mut seen_names: HashSet<Vec<u8>> =
        HashSet::with_capacity(num_tensors.min(MAX_PREALLOC_MAP_ENTRIES));
    for _ in 0..num_tensors {
        if section_len.saturating_sub(consumed) < 2 {
            return Err("malformed snapshot tensor map".into());
        }
        let mut name_len_buf = [0u8; 2];
        r.read_exact(&mut name_len_buf)
            .map_err(|_| "truncated snapshot data".to_string())?;
        let name_len = u16::from_le_bytes(name_len_buf) as usize;
        consumed += 2;
        if section_len.saturating_sub(consumed) < name_len.saturating_add(4) {
            return Err("malformed snapshot tensor map".into());
        }
        let mut name_bytes = vec![0u8; name_len];
        r.read_exact(&mut name_bytes)
            .map_err(|_| "truncated snapshot data".to_string())?;
        consumed += name_len;
        let num_floats = read_exact_u32(r, "truncated snapshot data")? as usize;
        consumed += 4;
        let byte_len = num_floats
            .checked_mul(4)
            .ok_or_else(|| "malformed snapshot tensor map".to_string())?;
        if section_len.saturating_sub(consumed) < byte_len {
            return Err("malformed snapshot tensor map".into());
        }
        let seek_delta =
            i64::try_from(byte_len).map_err(|_| "malformed snapshot tensor map".to_string())?;
        r.seek(SeekFrom::Current(seek_delta))
            .map_err(|_| "truncated snapshot data".to_string())?;
        consumed += byte_len;
        if !seen_names.insert(name_bytes) {
            return Err("malformed snapshot tensor map".into());
        }
    }
    if consumed != section_len || seen_names.len() != num_tensors {
        return Err("malformed snapshot tensor map".into());
    }
    Ok(())
}

/// Decodes a `ZGS2` or legacy JSON worker snapshot directly from a stream without buffering
/// the entire encoded payload in memory.
pub fn decode_snapshot_from_reader<R: Read>(
    r: &mut R,
) -> Result<crate::training::checkpoint::WorkerSnapshot, String> {
    let mut magic = [0u8; 4];
    let mut magic_read = 0usize;
    while magic_read < 4 {
        let n = r
            .read(&mut magic[magic_read..])
            .map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        magic_read += n;
    }
    if magic_read < 4 || &magic != b"ZGS2" {
        let mut legacy = Vec::new();
        legacy.extend_from_slice(&magic[..magic_read]);
        r.take(MAX_LEGACY_JSON_SNAPSHOT_BYTES + 1)
            .read_to_end(&mut legacy)
            .map_err(|e| e.to_string())?;
        if legacy.len() as u64 > MAX_LEGACY_JSON_SNAPSHOT_BYTES {
            return Err("legacy JSON snapshot exceeds maximum allowed size".into());
        }
        return serde_json::from_slice(&legacy).map_err(|e| e.to_string());
    }
    let header_len = read_exact_u32(r, "truncated snapshot section")? as usize;
    if header_len > MAX_SNAPSHOT_HEADER_BYTES {
        return Err("snapshot header exceeds maximum size".into());
    }
    let mut header_bytes = vec![0u8; header_len];
    r.read_exact(&mut header_bytes)
        .map_err(|_| "truncated snapshot data".to_string())?;
    let mut snapshot: crate::training::checkpoint::WorkerSnapshot =
        serde_json::from_slice(&header_bytes).map_err(|e| e.to_string())?;

    let weights_len = read_exact_u32(r, "truncated snapshot section")? as usize;
    snapshot.weights = read_weights_bin_exact(r, weights_len)?;

    let m_len = read_exact_u32(r, "truncated snapshot section")? as usize;
    snapshot.optimizer_m = read_weights_bin_exact(r, m_len)?;

    let v_len = read_exact_u32(r, "truncated snapshot section")? as usize;
    snapshot.optimizer_v = read_weights_bin_exact(r, v_len)?;

    let mut extra = [0u8; 1];
    if r.read(&mut extra).map_err(|e| e.to_string())? != 0 {
        return Err("trailing snapshot data".into());
    }
    Ok(snapshot)
}

/// Validates a persisted `ZGS2` snapshot file (including optimizer section framing) and returns
/// only the metadata shell and `weights` map, avoiding allocation of worker optimizer moments.
pub fn read_snapshot_header_and_weights_from_file(
    path: &Path,
) -> Result<
    (
        crate::training::checkpoint::WorkerSnapshot,
        HashMap<String, Vec<f32>>,
    ),
    String,
> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut reader = BufReader::with_capacity(SNAPSHOT_IO_BUF_BYTES, file);

    let mut magic = [0u8; 4];
    if file_len < 4 {
        let mut legacy = Vec::new();
        reader.read_to_end(&mut legacy).map_err(|e| e.to_string())?;
        let mut snap = decode_snapshot(&legacy)?;
        let weights = std::mem::take(&mut snap.weights);
        snap.optimizer_m.clear();
        snap.optimizer_v.clear();
        return Ok((snap, weights));
    }
    reader
        .read_exact(&mut magic)
        .map_err(|_| "truncated snapshot section".to_string())?;
    if &magic != b"ZGS2" {
        reader.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        let mut legacy = Vec::new();
        reader.read_to_end(&mut legacy).map_err(|e| e.to_string())?;
        let mut snap = decode_snapshot(&legacy)?;
        let weights = std::mem::take(&mut snap.weights);
        snap.optimizer_m.clear();
        snap.optimizer_v.clear();
        return Ok((snap, weights));
    }

    let header_len = read_exact_u32(&mut reader, "truncated snapshot section")? as usize;
    if header_len > MAX_SNAPSHOT_HEADER_BYTES {
        return Err("snapshot header exceeds maximum size".into());
    }
    let remaining_after_hdr_len =
        file_len.saturating_sub(reader.stream_position().map_err(|e| e.to_string())?);
    if (header_len as u64) > remaining_after_hdr_len {
        return Err("truncated snapshot data".into());
    }
    let mut header_bytes = vec![0u8; header_len];
    reader
        .read_exact(&mut header_bytes)
        .map_err(|_| "truncated snapshot data".to_string())?;
    let mut header: crate::training::checkpoint::WorkerSnapshot =
        serde_json::from_slice(&header_bytes).map_err(|e| e.to_string())?;
    header.weights.clear();
    header.optimizer_m.clear();
    header.optimizer_v.clear();

    let weights_len = read_exact_u32(&mut reader, "truncated snapshot section")? as usize;
    let weights = read_weights_bin_exact(&mut reader, weights_len)?;

    let m_len = read_exact_u32(&mut reader, "truncated snapshot section")? as usize;
    skip_and_validate_weights_bin_exact(&mut reader, m_len)?;

    let v_len = read_exact_u32(&mut reader, "truncated snapshot section")? as usize;
    skip_and_validate_weights_bin_exact(&mut reader, v_len)?;

    let end_pos = reader.stream_position().map_err(|e| e.to_string())?;
    if end_pos != file_len {
        return Err("trailing snapshot data".into());
    }
    Ok((header, weights))
}

pub fn decode_snapshot(
    bytes: &[u8],
) -> Result<crate::training::checkpoint::WorkerSnapshot, String> {
    let mut cursor = std::io::Cursor::new(bytes);
    decode_snapshot_from_reader(&mut cursor)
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
        if scale == 0.0f32 {
            // Subnormal/underflowed block scale cannot represent non-zero values cleanly; emit zero scale & zeros.
            out.extend_from_slice(&0.0f32.to_le_bytes());
            out.resize(out.len() + block.len(), 0u8);
        } else {
            out.extend_from_slice(&scale.to_le_bytes());
            // Compute inv_scale in f64 so tiny subnormal scales (0 < scale < f32::MIN_POSITIVE)
            // never overflow `1.0f32 / scale` to +Inf.
            let inv_scale = 1.0f64 / f64::from(scale);
            for &v in block {
                let q = (f64::from(v) * inv_scale)
                    .round()
                    .clamp(-127.0f64, 127.0f64) as i8;
                out.push(q as u8);
            }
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

    const MAX_VALID_INT8_SCALE: f32 = f32::MAX / 127.0f32;
    let mut out = Vec::with_capacity(num_elems);
    let mut offset = 4usize;
    let mut remaining = num_elems;
    while remaining > 0 {
        let block_len = remaining.min(INT8_WIRE_BLOCK_SIZE);
        let scale_bytes: [u8; 4] = bytes[offset..offset + 4]
            .try_into()
            .map_err(|_| "truncated int8 wire block scale".to_string())?;
        let scale = f32::from_le_bytes(scale_bytes);
        if !scale.is_finite() || scale < 0.0f32 || scale > MAX_VALID_INT8_SCALE {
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
    if !crate::compute::zig_kernels::check_finite_f32(src) {
        return Err("non-finite value in wire tensor".into());
    }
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
    let (values, wire_bytes) = if !bin.is_empty() {
        let dtype = TensorWireDtype::try_from(wire_dtype).map_err(|_| {
            DistributedError::Session(format!(
                "worker returned unsupported {label} wire_dtype: {wire_dtype}"
            ))
        })?;
        match dtype {
            TensorWireDtype::TensorWireF32Le => {
                let values = unpack_f32_le_bytes(bin).map_err(DistributedError::Session)?;
                (values, bin.len())
            }
            TensorWireDtype::TensorWireBf16Le => {
                if !bin.len().is_multiple_of(2) {
                    return Err(DistributedError::Session(format!(
                        "worker returned odd-length bf16 {label} buffer"
                    )));
                }
                (unpack_bf16_bytes_to_f32(bin), bin.len())
            }
            TensorWireDtype::TensorWireFp16Le => {
                let values = unpack_fp16_bytes_to_f32(bin).map_err(DistributedError::Session)?;
                (values, bin.len())
            }
            TensorWireDtype::TensorWireInt8BlockLe => {
                let values =
                    unpack_int8_block_bytes_to_f32(bin).map_err(DistributedError::Session)?;
                (values, bin.len())
            }
        }
    } else if !legacy_bf16.is_empty() {
        if !legacy_bf16.len().is_multiple_of(2) {
            return Err(DistributedError::Session(format!(
                "worker returned odd-length bf16 {label} buffer"
            )));
        }
        (unpack_bf16_bytes_to_f32(legacy_bf16), legacy_bf16.len())
    } else {
        (legacy_f32.to_vec(), std::mem::size_of_val(legacy_f32))
    };
    if !crate::compute::zig_kernels::check_finite_f32(&values) {
        return Err(DistributedError::NonFinite(format!(
            "worker returned non-finite {label}"
        )));
    }
    Ok((values, wire_bytes))
}
