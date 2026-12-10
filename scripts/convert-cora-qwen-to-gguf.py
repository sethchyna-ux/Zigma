#!/usr/bin/env python3
"""Zero-dependency converter from Qwen2 FP16 .safetensors to GGUF v3 (F16),
ready for `llama-quantize ... Q4_K_M` and native Candle `quantized_qwen2`."""

import json
import os
import struct
import sys

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1


def map_tensor_name(name: str) -> str:
    if name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if name == "model.norm.weight":
        return "output_norm.weight"
    if name == "lm_head.weight":
        return "output.weight"
    if name.startswith("model.layers."):
        parts = name.split(".")
        idx = parts[2]
        tail = ".".join(parts[3:])
        mapping = {
            "input_layernorm.weight": f"blk.{idx}.attn_norm.weight",
            "post_attention_layernorm.weight": f"blk.{idx}.ffn_norm.weight",
            "self_attn.q_proj.weight": f"blk.{idx}.attn_q.weight",
            "self_attn.q_proj.bias": f"blk.{idx}.attn_q.bias",
            "self_attn.k_proj.weight": f"blk.{idx}.attn_k.weight",
            "self_attn.k_proj.bias": f"blk.{idx}.attn_k.bias",
            "self_attn.v_proj.weight": f"blk.{idx}.attn_v.weight",
            "self_attn.v_proj.bias": f"blk.{idx}.attn_v.bias",
            "self_attn.o_proj.weight": f"blk.{idx}.attn_output.weight",
            "mlp.gate_proj.weight": f"blk.{idx}.ffn_gate.weight",
            "mlp.up_proj.weight": f"blk.{idx}.ffn_up.weight",
            "mlp.down_proj.weight": f"blk.{idx}.ffn_down.weight",
        }
        if tail in mapping:
            return mapping[tail]
    raise ValueError(f"Unmapped Qwen2 tensor: {name}")


def f16_bytes_to_f32_bytes(raw: bytes) -> bytes:
    n = len(raw) // 2
    vals = struct.unpack(f"<{n}e", raw)
    return struct.pack(f"<{n}f", *vals)


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv_str(k: str, v: str) -> bytes:
    return pack_str(k) + struct.pack("<I", GGUF_TYPE_STRING) + pack_str(v)


def pack_kv_u32(k: str, v: int) -> bytes:
    return pack_str(k) + struct.pack("<II", GGUF_TYPE_UINT32, v)


def pack_kv_f32(k: str, v: float) -> bytes:
    return pack_str(k) + struct.pack("<If", GGUF_TYPE_FLOAT32, v)


def align_up(n: int, align: int = GGUF_ALIGN) -> int:
    return (n + align - 1) // align * align


def main():
    if len(sys.argv) != 4:
        print("Usage: convert-cora-qwen-to-gguf.py <in.safetensors> <config.json> <out.gguf>")
        sys.exit(1)

    in_st, cfg_path, out_gguf = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(cfg_path, "r") as f:
        cfg = json.load(f)

    with open(in_st, "rb") as fin:
        hdr_len = struct.unpack("<Q", fin.read(8))[0]
        hdr = json.loads(fin.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len

        kvs = [
            pack_kv_str("general.architecture", "qwen2"),
            pack_kv_str("general.name", "Cora Qwen2.5-3B"),
            pack_kv_u32("qwen2.block_count", int(cfg["num_hidden_layers"])),
            pack_kv_u32("qwen2.context_length", min(int(cfg.get("max_position_embeddings", 8192)), 8192)),
            pack_kv_u32("qwen2.embedding_length", int(cfg["hidden_size"])),
            pack_kv_u32("qwen2.feed_forward_length", int(cfg["intermediate_size"])),
            pack_kv_u32("qwen2.attention.head_count", int(cfg["num_attention_heads"])),
            pack_kv_u32("qwen2.attention.head_count_kv", int(cfg["num_key_value_heads"])),
            pack_kv_f32("qwen2.attention.layer_norm_rms_epsilon", float(cfg.get("rms_norm_eps", 1e-6))),
            pack_kv_f32(
                "qwen2.rope.freq_base",
                float(cfg.get("rope_theta", cfg.get("rope_parameters", {}).get("rope_theta", 1000000.0))),
            ),
        ]

        tensors = []
        rel_offset = 0
        for st_name, meta in hdr.items():
            if st_name == "__metadata__":
                continue
            gguf_name = map_tensor_name(st_name)
            shape = meta["shape"]
            start, end = meta["data_offsets"]
            src_len = end - start
            # Convert 1D norm & bias tensors to F32 (required by llama-quantize / candle)
            if len(shape) == 1:
                ggml_type = GGML_TYPE_F32
                out_len = (src_len // 2) * 4 if meta["dtype"] == "F16" else src_len
            else:
                ggml_type = GGML_TYPE_F16
                out_len = src_len
            # GGUF stores dimensions in reverse order (ne[0] = innermost / columns)
            gguf_dims = list(reversed(shape))
            tensors.append((st_name, gguf_name, gguf_dims, ggml_type, start, src_len, rel_offset, out_len, meta["dtype"]))
            rel_offset = align_up(rel_offset + out_len)

        header_buf = bytearray()
        header_buf += GGUF_MAGIC
        header_buf += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))
        for kv in kvs:
            header_buf += kv
        for _, gguf_name, gguf_dims, ggml_type, _, _, t_off, _, _ in tensors:
            header_buf += pack_str(gguf_name)
            header_buf += struct.pack("<I", len(gguf_dims))
            for d in gguf_dims:
                header_buf += struct.pack("<Q", d)
            header_buf += struct.pack("<IQ", ggml_type, t_off)

        pad_header = align_up(len(header_buf)) - len(header_buf)
        header_buf += b"\x00" * pad_header

        print(f"Writing {len(tensors)} tensors ({rel_offset / (1024**3):.2f} GiB) to {out_gguf}...")
        with open(out_gguf, "wb") as fout:
            fout.write(header_buf)
            written = 0
            for idx, (st_name, gguf_name, _, ggml_type, start, src_len, t_off, out_len, src_dtype) in enumerate(tensors):
                if t_off > written:
                    fout.write(b"\x00" * (t_off - written))
                    written = t_off
                fin.seek(data_base + start)
                if ggml_type == GGML_TYPE_F32 and src_dtype == "F16":
                    raw = fin.read(src_len)
                    conv = f16_bytes_to_f32_bytes(raw)
                    fout.write(conv)
                    written += len(conv)
                else:
                    # Stream copy in 8 MiB chunks to keep RAM tiny
                    rem = src_len
                    while rem > 0:
                        chunk = fin.read(min(rem, 8 * 1024 * 1024))
                        fout.write(chunk)
                        rem -= len(chunk)
                        written += len(chunk)
        print("Done writing F16 GGUF.")


if __name__ == "__main__":
    main()
