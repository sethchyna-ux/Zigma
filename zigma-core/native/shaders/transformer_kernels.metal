#include <metal_stdlib>
#include <metal_atomic>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// Sub-warp and Threadgroup Reduction Helpers
// ============================================================================

inline float subwarp_sum4(float v) {
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    return v;
}

inline bool attn_allowed(uint q, uint k, uint prefix_len) {
    return (k <= q) || (q < prefix_len && k < prefix_len);
}

inline float tg_reduce_sum(
    float val,
    uint simd_lane,
    uint simd_id,
    uint num_simds,
    threadgroup float* smem
) {
    val = simd_sum(val);
    if (simd_lane == 0) {
        smem[simd_id] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (simd_lane < num_simds) ? smem[simd_lane] : 0.0f;
    if (simd_id == 0) {
        total = simd_sum(total);
        if (simd_lane == 0) {
            smem[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return smem[0];
}

inline float tg_reduce_max(
    float val,
    uint simd_lane,
    uint simd_id,
    uint num_simds,
    threadgroup float* smem
) {
    val = simd_max(val);
    if (simd_lane == 0) {
        smem[simd_id] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best = (simd_lane < num_simds) ? smem[simd_lane] : -INFINITY;
    if (simd_id == 0) {
        best = simd_max(best);
        if (simd_lane == 0) {
            smem[0] = best;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return smem[0];
}

// ============================================================================
// Elementwise & Utility Kernels
// ============================================================================

kernel void cast_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        dst[gid] = half(src[gid]);
    }
}

kernel void add_inplace_f32(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        dst[gid] += src[gid];
    }
}

kernel void scale_inplace_f32(
    device float* buf [[buffer(0)]],
    constant float& scale [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        buf[gid] *= scale;
    }
}

// ============================================================================
// Token Embedding Lookup & Atomic Scatter-Add Backward
// ============================================================================

struct EmbedParams {
    uint seq_len;
    uint d_model;
};

kernel void embed_fwd(
    device const uint* tokens [[buffer(0)]],
    device const float* table [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.seq_len * p.d_model;
    if (gid >= total) return;
    uint t = gid / p.d_model;
    uint d = gid - t * p.d_model;
    uint tok = tokens[t];
    out[gid] = table[tok * p.d_model + d];
}

kernel void embed_bwd(
    device const uint* tokens [[buffer(0)]],
    device const float* grad_out [[buffer(1)]],
    device atomic_float* grad_table [[buffer(2)]],
    constant EmbedParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.seq_len * p.d_model;
    if (gid >= total) return;
    uint t = gid / p.d_model;
    uint d = gid - t * p.d_model;
    uint tok = tokens[t];
    atomic_fetch_add_explicit(
        &grad_table[tok * p.d_model + d],
        grad_out[gid],
        memory_order_relaxed
    );
}

// ============================================================================
// RMSNorm Forward & Backward (Fused Residual Add Option)
// ============================================================================

struct RmsNormParams {
    uint seq_len;
    uint d_model;
    float eps;
    uint add_to_dx;
};

kernel void rmsnorm_fwd(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device float* y [[buffer(2)]],
    device float* inv_rms [[buffer(3)]],
    constant RmsNormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    if (row >= p.seq_len) return;
    threadgroup float smem[32];

    uint base = row * p.d_model;
    float sum_sq = 0.0f;
    for (uint j = tid; j < p.d_model; j += tg_size) {
        float v = x[base + j];
        sum_sq = fma(v, v, sum_sq);
    }
    float total_sq = tg_reduce_sum(sum_sq, simd_lane, simd_id, num_simds, smem);
    float inv = rsqrt(total_sq / float(p.d_model) + p.eps);
    if (tid == 0) {
        inv_rms[row] = inv;
    }
    for (uint j = tid; j < p.d_model; j += tg_size) {
        y[base + j] = x[base + j] * inv * gamma[j];
    }
}

kernel void rmsnorm_bwd_dx(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* gamma [[buffer(2)]],
    device const float* inv_rms [[buffer(3)]],
    device float* dx [[buffer(4)]],
    constant RmsNormParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    if (row >= p.seq_len) return;
    threadgroup float smem[32];

    uint base = row * p.d_model;
    float dot = 0.0f;
    for (uint j = tid; j < p.d_model; j += tg_size) {
        dot = fma(dy[base + j] * gamma[j], x[base + j], dot);
    }
    float total_dot = tg_reduce_sum(dot, simd_lane, simd_id, num_simds, smem);
    float inv = inv_rms[row];
    float coeff = (inv * inv) * (total_dot / float(p.d_model));
    for (uint j = tid; j < p.d_model; j += tg_size) {
        float val = inv * (dy[base + j] * gamma[j] - x[base + j] * coeff);
        if (p.add_to_dx != 0) {
            dx[base + j] += val;
        } else {
            dx[base + j] = val;
        }
    }
}

// Coalesced 2D tile reduction for dgamma += sum_t (dy[t, j] * x[t, j] * inv_rms[t]).
// Threadgroup: 256 threads = 32 columns (tx) x 8 row-stripes (ty).
kernel void rmsnorm_bwd_dgamma(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* inv_rms [[buffer(2)]],
    device float* dgamma [[buffer(3)]],
    constant RmsNormParams& p [[buffer(4)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float smem[8][32];
    uint tx = tid & 31u;
    uint ty = tid >> 5u;
    uint col = tg_idx * 32u + tx;

    float acc = 0.0f;
    if (col < p.d_model) {
        for (uint t = ty; t < p.seq_len; t += 8u) {
            uint idx = t * p.d_model + col;
            acc = fma(dy[idx] * x[idx], inv_rms[t], acc);
        }
    }
    smem[ty][tx] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ty == 0 && col < p.d_model) {
        float total = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                    + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        dgamma[col] += total;
    }
}

struct QkvRopeParams {
    uint total_rows;
    uint seq_len;
    uint num_heads;
    uint head_dim;
};

// Splits fused [total_rows, 3 * D] QKV output into [total_rows, D] Q_rot, K_rot, and V
// while applying rotary embeddings to Q and K (mod seq_len for batched sequences).
kernel void split_qkv_rope_fwd(
    device const float* qkv [[buffer(0)]],
    device const float* cos_tab [[buffer(1)]],
    device const float* sin_tab [[buffer(2)]],
    device float* q_rot [[buffer(3)]],
    device float* k_rot [[buffer(4)]],
    device float* v [[buffer(5)]],
    constant QkvRopeParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint pairs = p.head_dim >> 1u;
    uint total = p.total_rows * p.num_heads * pairs;
    if (gid >= total) return;

    uint pair_idx = gid % pairs;
    uint tmp = gid / pairs;
    uint head = tmp % p.num_heads;
    uint row = tmp / p.num_heads;
    uint pos = row % p.seq_len;

    uint tab_idx = pos * pairs + pair_idx;
    float c = cos_tab[tab_idx];
    float s = sin_tab[tab_idx];

    uint d_model = p.num_heads * p.head_dim;
    uint d_off = head * p.head_dim + (pair_idx << 1u);
    uint in_base = row * (3u * d_model) + d_off;
    uint out_base = row * d_model + d_off;

    float q0 = qkv[in_base];
    float q1 = qkv[in_base + 1u];
    q_rot[out_base] = q0 * c - q1 * s;
    q_rot[out_base + 1u] = q0 * s + q1 * c;

    uint k_in = in_base + d_model;
    float k0 = qkv[k_in];
    float k1 = qkv[k_in + 1u];
    k_rot[out_base] = k0 * c - k1 * s;
    k_rot[out_base + 1u] = k0 * s + k1 * c;

    uint v_in = k_in + d_model;
    v[out_base] = qkv[v_in];
    v[out_base + 1u] = qkv[v_in + 1u];
}

// Applies inverse RoPE to dQ and dK and packs [dQ | dK | dV] into [total_rows, 3 * D].
kernel void merge_dqkv_rope_bwd(
    device const float* dq [[buffer(0)]],
    device const float* dk [[buffer(1)]],
    device const float* dv [[buffer(2)]],
    device const float* cos_tab [[buffer(3)]],
    device const float* sin_tab [[buffer(4)]],
    device float* dqkv [[buffer(5)]],
    constant QkvRopeParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint pairs = p.head_dim >> 1u;
    uint total = p.total_rows * p.num_heads * pairs;
    if (gid >= total) return;

    uint pair_idx = gid % pairs;
    uint tmp = gid / pairs;
    uint head = tmp % p.num_heads;
    uint row = tmp / p.num_heads;
    uint pos = row % p.seq_len;

    uint tab_idx = pos * pairs + pair_idx;
    float c = cos_tab[tab_idx];
    float s = -sin_tab[tab_idx];

    uint d_model = p.num_heads * p.head_dim;
    uint d_off = head * p.head_dim + (pair_idx << 1u);
    uint src_base = row * d_model + d_off;
    uint dst_base = row * (3u * d_model) + d_off;

    float dq0 = dq[src_base];
    float dq1 = dq[src_base + 1u];
    dqkv[dst_base] = dq0 * c - dq1 * s;
    dqkv[dst_base + 1u] = dq0 * s + dq1 * c;

    uint dk_dst = dst_base + d_model;
    float dk0 = dk[src_base];
    float dk1 = dk[src_base + 1u];
    dqkv[dk_dst] = dk0 * c - dk1 * s;
    dqkv[dk_dst + 1u] = dk0 * s + dk1 * c;

    uint dv_dst = dk_dst + d_model;
    dqkv[dv_dst] = dv[src_base];
    dqkv[dv_dst + 1u] = dv[src_base + 1u];
}

// ============================================================================
// Rotary Position Embedding (1D & VLM 2D via cached cos/sin tables, in-place)
// ============================================================================

struct RopeParams {
    uint seq_len;
    uint num_heads;
    uint head_dim;
    uint inverse;
};

kernel void rope_apply(
    device float* x [[buffer(0)]],
    device const float* cos_tab [[buffer(1)]],
    device const float* sin_tab [[buffer(2)]],
    constant RopeParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint pairs = p.head_dim >> 1u;
    uint total = p.seq_len * p.num_heads * pairs;
    if (gid >= total) return;

    uint pair_idx = gid % pairs;
    uint tmp = gid / pairs;
    uint head = tmp % p.num_heads;
    uint pos = tmp / p.num_heads;

    uint tab_idx = pos * pairs + pair_idx;
    float c = cos_tab[tab_idx];
    float s = sin_tab[tab_idx];
    if (p.inverse != 0) {
        s = -s;
    }

    uint d_model = p.num_heads * p.head_dim;
    uint base = pos * d_model + head * p.head_dim + (pair_idx << 1u);
    float even = x[base];
    float odd = x[base + 1u];
    x[base] = even * c - odd * s;
    x[base + 1u] = even * s + odd * c;
}

// ============================================================================
// Fused FlashAttention-2 Forward & Atomic-Free Backward (Causal + VLM Prefix)
// Layout: Q, K, V, O, dO, dQ, dK, dV are all [seq_len, num_heads * head_dim]
//         L, D_buf are [num_heads, seq_len] FP32.
// Zero [seq_len, seq_len] global allocations; tiled threadgroup SRAM.
// ============================================================================

struct Fa2Params {
    uint seq_len;
    uint num_heads;
    uint head_dim;
    uint prefix_len;
    uint batch_size;
    float inv_sqrt_d;
};

// Preprocess D[(b * H + h), q] = dot(dO[b, q, h, :], O[b, q, h, :]) for FlashAttention-2 backward.
kernel void fa2_bwd_preprocess(
    device const float* O [[buffer(0)]],
    device const float* dO [[buffer(1)]],
    device float* D_buf [[buffer(2)]],
    constant Fa2Params& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint q = gid.x;
    uint h = gid.y;
    uint b = gid.z;
    if (q >= p.seq_len || h >= p.num_heads || b >= p.batch_size) return;

    uint d_model = p.num_heads * p.head_dim;
    ulong row = ulong(b) * ulong(p.seq_len) + ulong(q);
    ulong base = row * ulong(d_model) + ulong(h * p.head_dim);
    float sum = 0.0f;
    for (uint d = 0; d < p.head_dim; ++d) {
        sum = fma(dO[base + d], O[base + d], sum);
    }
    D_buf[(ulong(b) * ulong(p.num_heads) + ulong(h)) * ulong(p.seq_len) + ulong(q)] = sum;
}

template <uint BR, uint BC, uint HD_BUCKET, uint MAX_D_PER_LANE>
kernel void fa2_fwd_impl(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    device float* L [[buffer(4)]],
    constant Fa2Params& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint TG_SIZE = BR * 4u;
    threadgroup float K_smem[BC * HD_BUCKET];
    threadgroup float V_smem[BC * HD_BUCKET];

    uint q_block_start = tg_id.x * BR;
    uint h = tg_id.y;
    uint b = tg_id.z;
    if (q_block_start >= p.seq_len || h >= p.num_heads || b >= p.batch_size) return;

    uint d_model = p.num_heads * p.head_dim;
    ulong batch_tok_off = ulong(b) * ulong(p.seq_len) * ulong(d_model);
    ulong batch_lse_off = ulong(b) * ulong(p.num_heads) * ulong(p.seq_len);
    Q += batch_tok_off;
    K += batch_tok_off;
    V += batch_tok_off;
    O += batch_tok_off;
    L += batch_lse_off;

    uint row = tid >> 2u;
    uint lane = tid & 3u;
    uint q = q_block_start + row;
    bool q_valid = (q < p.seq_len);
    uint d_iters = (p.head_dim + 3u) >> 2u;

    float q_reg[MAX_D_PER_LANE];
    float acc[MAX_D_PER_LANE];
    for (uint i = 0; i < d_iters; ++i) {
        uint d = lane + (i << 2u);
        if (q_valid && d < p.head_dim) {
            q_reg[i] = Q[q * d_model + h * p.head_dim + d];
        } else {
            q_reg[i] = 0.0f;
        }
        acc[i] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float scores[BC];

    uint q_block_end = min(q_block_start + BR, p.seq_len) - 1u;
    uint max_k = q_block_end;
    if (p.prefix_len > 0 && q_block_start < p.prefix_len) {
        max_k = max(max_k, min(p.prefix_len, p.seq_len) - 1u);
    }

    for (uint k_start = 0; k_start <= max_k; k_start += BC) {
        uint tile_len = min(BC, p.seq_len - k_start);
        uint total_elems = tile_len * p.head_dim;
        for (uint idx = tid; idx < total_elems; idx += TG_SIZE) {
            uint r = idx / p.head_dim;
            uint d = idx - r * p.head_dim;
            uint g_off = (k_start + r) * d_model + h * p.head_dim + d;
            K_smem[r * HD_BUCKET + d] = K[g_off];
            V_smem[r * HD_BUCKET + d] = V[g_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tile_max = -INFINITY;
        for (uint j = 0; j < tile_len; ++j) {
            float partial = 0.0f;
            uint k_base = j * HD_BUCKET;
            for (uint i = 0; i < d_iters; ++i) {
                uint d = lane + (i << 2u);
                if (d < p.head_dim) {
                    partial = fma(q_reg[i], K_smem[k_base + d], partial);
                }
            }
            float s = subwarp_sum4(partial) * p.inv_sqrt_d;
            if (!q_valid || !attn_allowed(q, k_start + j, p.prefix_len)) {
                s = -INFINITY;
            }
            scores[j] = s;
            tile_max = max(tile_max, s);
        }

        if (tile_max > -INFINITY) {
            float m_new = max(m_i, tile_max);
            float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
            for (uint i = 0; i < d_iters; ++i) {
                acc[i] *= alpha;
            }
            float l_tile = 0.0f;
            for (uint j = 0; j < tile_len; ++j) {
                float s = scores[j];
                if (s > -INFINITY) {
                    float prob = exp(s - m_new);
                    l_tile += prob;
                    uint v_base = j * HD_BUCKET;
                    for (uint i = 0; i < d_iters; ++i) {
                        uint d = lane + (i << 2u);
                        if (d < p.head_dim) {
                            acc[i] = fma(prob, V_smem[v_base + d], acc[i]);
                        }
                    }
                }
            }
            l_i = l_i * alpha + l_tile;
            m_i = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (uint i = 0; i < d_iters; ++i) {
            uint d = lane + (i << 2u);
            if (d < p.head_dim) {
                O[q * d_model + h * p.head_dim + d] = acc[i] * inv_l;
            }
        }
        if (lane == 0) {
            L[h * p.seq_len + q] = (l_i > 0.0f) ? (m_i + log(l_i)) : -INFINITY;
        }
    }
}

template <uint BR, uint BQ, uint HD_BUCKET, uint MAX_D_PER_LANE>
kernel void fa2_bwd_dkv_impl(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* dO [[buffer(3)]],
    device const float* L [[buffer(4)]],
    device const float* D_buf [[buffer(5)]],
    device float* dK [[buffer(6)]],
    device float* dV [[buffer(7)]],
    constant Fa2Params& p [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint TG_SIZE = BR * 4u;
    threadgroup float Q_smem[BQ * HD_BUCKET];
    threadgroup float dO_smem[BQ * HD_BUCKET];
    threadgroup float L_smem[BQ];
    threadgroup float D_smem[BQ];

    uint k_block_start = tg_id.x * BR;
    uint h = tg_id.y;
    uint b = tg_id.z;
    if (k_block_start >= p.seq_len || h >= p.num_heads || b >= p.batch_size) return;

    uint d_model = p.num_heads * p.head_dim;
    ulong batch_tok_off = ulong(b) * ulong(p.seq_len) * ulong(d_model);
    ulong batch_lse_off = ulong(b) * ulong(p.num_heads) * ulong(p.seq_len);
    Q += batch_tok_off;
    K += batch_tok_off;
    V += batch_tok_off;
    dO += batch_tok_off;
    dK += batch_tok_off;
    dV += batch_tok_off;
    L += batch_lse_off;
    D_buf += batch_lse_off;

    uint row = tid >> 2u;
    uint lane = tid & 3u;
    uint k = k_block_start + row;
    bool k_valid = (k < p.seq_len);
    uint d_iters = (p.head_dim + 3u) >> 2u;

    float k_reg[MAX_D_PER_LANE];
    float v_reg[MAX_D_PER_LANE];
    float dk_acc[MAX_D_PER_LANE];
    float dv_acc[MAX_D_PER_LANE];
    for (uint i = 0; i < d_iters; ++i) {
        uint d = lane + (i << 2u);
        if (k_valid && d < p.head_dim) {
            uint off = k * d_model + h * p.head_dim + d;
            k_reg[i] = K[off];
            v_reg[i] = V[off];
        } else {
            k_reg[i] = 0.0f;
            v_reg[i] = 0.0f;
        }
        dk_acc[i] = 0.0f;
        dv_acc[i] = 0.0f;
    }

    uint min_q = (k_block_start < p.prefix_len) ? 0u : k_block_start;
    uint q_start_init = (min_q / BQ) * BQ;

    for (uint q_start = q_start_init; q_start < p.seq_len; q_start += BQ) {
        uint tile_len = min(BQ, p.seq_len - q_start);
        uint total_elems = tile_len * p.head_dim;
        for (uint idx = tid; idx < total_elems; idx += TG_SIZE) {
            uint r = idx / p.head_dim;
            uint d = idx - r * p.head_dim;
            uint g_off = (q_start + r) * d_model + h * p.head_dim + d;
            Q_smem[r * HD_BUCKET + d] = Q[g_off];
            dO_smem[r * HD_BUCKET + d] = dO[g_off];
        }
        if (tid < tile_len) {
            L_smem[tid] = L[h * p.seq_len + q_start + tid];
            D_smem[tid] = D_buf[h * p.seq_len + q_start + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < tile_len; ++j) {
            uint q_base = j * HD_BUCKET;
            float partial_s = 0.0f;
            float partial_dp = 0.0f;
            for (uint i = 0; i < d_iters; ++i) {
                uint d = lane + (i << 2u);
                if (d < p.head_dim) {
                    partial_s = fma(Q_smem[q_base + d], k_reg[i], partial_s);
                    partial_dp = fma(dO_smem[q_base + d], v_reg[i], partial_dp);
                }
            }
            float s = subwarp_sum4(partial_s) * p.inv_sqrt_d;
            float dp = subwarp_sum4(partial_dp);

            uint q_idx = q_start + j;
            if (k_valid && attn_allowed(q_idx, k, p.prefix_len)) {
                float prob = exp(s - L_smem[j]);
                float ds = prob * (dp - D_smem[j]) * p.inv_sqrt_d;
                for (uint i = 0; i < d_iters; ++i) {
                    uint d = lane + (i << 2u);
                    if (d < p.head_dim) {
                        dv_acc[i] = fma(prob, dO_smem[q_base + d], dv_acc[i]);
                        dk_acc[i] = fma(ds, Q_smem[q_base + d], dk_acc[i]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (k_valid) {
        for (uint i = 0; i < d_iters; ++i) {
            uint d = lane + (i << 2u);
            if (d < p.head_dim) {
                uint off = k * d_model + h * p.head_dim + d;
                dK[off] = dk_acc[i];
                dV[off] = dv_acc[i];
            }
        }
    }
}

template <uint BR, uint BC, uint HD_BUCKET, uint MAX_D_PER_LANE>
kernel void fa2_bwd_dq_impl(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* dO [[buffer(3)]],
    device const float* L [[buffer(4)]],
    device const float* D_buf [[buffer(5)]],
    device float* dQ [[buffer(6)]],
    constant Fa2Params& p [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint TG_SIZE = BR * 4u;
    threadgroup float K_smem[BC * HD_BUCKET];
    threadgroup float V_smem[BC * HD_BUCKET];

    uint q_block_start = tg_id.x * BR;
    uint h = tg_id.y;
    uint b = tg_id.z;
    if (q_block_start >= p.seq_len || h >= p.num_heads || b >= p.batch_size) return;

    uint d_model = p.num_heads * p.head_dim;
    ulong batch_tok_off = ulong(b) * ulong(p.seq_len) * ulong(d_model);
    ulong batch_lse_off = ulong(b) * ulong(p.num_heads) * ulong(p.seq_len);
    Q += batch_tok_off;
    K += batch_tok_off;
    V += batch_tok_off;
    dO += batch_tok_off;
    dQ += batch_tok_off;
    L += batch_lse_off;
    D_buf += batch_lse_off;

    uint row = tid >> 2u;
    uint lane = tid & 3u;
    uint q = q_block_start + row;
    bool q_valid = (q < p.seq_len);
    uint d_iters = (p.head_dim + 3u) >> 2u;

    float q_reg[MAX_D_PER_LANE];
    float do_reg[MAX_D_PER_LANE];
    float dq_acc[MAX_D_PER_LANE];
    for (uint i = 0; i < d_iters; ++i) {
        uint d = lane + (i << 2u);
        if (q_valid && d < p.head_dim) {
            uint off = q * d_model + h * p.head_dim + d;
            q_reg[i] = Q[off];
            do_reg[i] = dO[off];
        } else {
            q_reg[i] = 0.0f;
            do_reg[i] = 0.0f;
        }
        dq_acc[i] = 0.0f;
    }

    float l_q = q_valid ? L[h * p.seq_len + q] : 0.0f;
    float d_q = q_valid ? D_buf[h * p.seq_len + q] : 0.0f;

    uint q_block_end = min(q_block_start + BR, p.seq_len) - 1u;
    uint max_k = q_block_end;
    if (p.prefix_len > 0 && q_block_start < p.prefix_len) {
        max_k = max(max_k, min(p.prefix_len, p.seq_len) - 1u);
    }

    for (uint k_start = 0; k_start <= max_k; k_start += BC) {
        uint tile_len = min(BC, p.seq_len - k_start);
        uint total_elems = tile_len * p.head_dim;
        for (uint idx = tid; idx < total_elems; idx += TG_SIZE) {
            uint r = idx / p.head_dim;
            uint d = idx - r * p.head_dim;
            uint g_off = (k_start + r) * d_model + h * p.head_dim + d;
            K_smem[r * HD_BUCKET + d] = K[g_off];
            V_smem[r * HD_BUCKET + d] = V[g_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < tile_len; ++j) {
            uint k_base = j * HD_BUCKET;
            float partial_s = 0.0f;
            float partial_dp = 0.0f;
            for (uint i = 0; i < d_iters; ++i) {
                uint d = lane + (i << 2u);
                if (d < p.head_dim) {
                    partial_s = fma(q_reg[i], K_smem[k_base + d], partial_s);
                    partial_dp = fma(do_reg[i], V_smem[k_base + d], partial_dp);
                }
            }
            float s = subwarp_sum4(partial_s) * p.inv_sqrt_d;
            float dp = subwarp_sum4(partial_dp);

            if (q_valid && attn_allowed(q, k_start + j, p.prefix_len)) {
                float prob = exp(s - l_q);
                float ds = prob * (dp - d_q) * p.inv_sqrt_d;
                for (uint i = 0; i < d_iters; ++i) {
                    uint d = lane + (i << 2u);
                    if (d < p.head_dim) {
                        dq_acc[i] = fma(ds, K_smem[k_base + d], dq_acc[i]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        for (uint i = 0; i < d_iters; ++i) {
            uint d = lane + (i << 2u);
            if (d < p.head_dim) {
                dQ[q * d_model + h * p.head_dim + d] = dq_acc[i];
            }
        }
    }
}

// Explicit template instantiations for head_dim <= 64, <= 128, <= 256.
template [[host_name("fa2_fwd_64")]]
kernel void fa2_fwd_impl<32u, 32u, 64u, 16u>(
    device const float*, device const float*, device const float*,
    device float*, device float*, constant Fa2Params&, uint3, uint);

template [[host_name("fa2_fwd_128")]]
kernel void fa2_fwd_impl<32u, 16u, 128u, 32u>(
    device const float*, device const float*, device const float*,
    device float*, device float*, constant Fa2Params&, uint3, uint);

template [[host_name("fa2_fwd_256")]]
kernel void fa2_fwd_impl<16u, 8u, 256u, 64u>(
    device const float*, device const float*, device const float*,
    device float*, device float*, constant Fa2Params&, uint3, uint);

template [[host_name("fa2_bwd_dkv_64")]]
kernel void fa2_bwd_dkv_impl<32u, 32u, 64u, 16u>(
    device const float*, device const float*, device const float*,
    device const float*, device const float*, device const float*,
    device float*, device float*, constant Fa2Params&, uint3, uint);

template [[host_name("fa2_bwd_dkv_128")]]
kernel void fa2_bwd_dkv_impl<32u, 16u, 128u, 32u>(
    device const float*, device const float*, device const float*,
    device const float*, device const float*, device const float*,
    device float*, device float*, constant Fa2Params&, uint3, uint);

template [[host_name("fa2_bwd_dkv_256")]]
kernel void fa2_bwd_dkv_impl<16u, 8u, 256u, 64u>(
    device const float*, device const float*, device const float*,
    device const float*, device const float*, device const float*,
    device float*, device float*, constant Fa2Params&, uint3, uint);

template [[host_name("fa2_bwd_dq_64")]]
kernel void fa2_bwd_dq_impl<32u, 32u, 64u, 16u>(
    device const float*, device const float*, device const float*,
    device const float*, device const float*, device const float*,
    device float*, constant Fa2Params&, uint3, uint);

template [[host_name("fa2_bwd_dq_128")]]
kernel void fa2_bwd_dq_impl<32u, 16u, 128u, 32u>(
    device const float*, device const float*, device const float*,
    device const float*, device const float*, device const float*,
    device float*, constant Fa2Params&, uint3, uint);

template [[host_name("fa2_bwd_dq_256")]]
kernel void fa2_bwd_dq_impl<16u, 8u, 256u, 64u>(
    device const float*, device const float*, device const float*,
    device const float*, device const float*, device const float*,
    device float*, constant Fa2Params&, uint3, uint);

// ============================================================================
// Hardware simdgroup_float8x8 FlashAttention-2 Forward & Backward (head_dim=64)
// Uses Apple Silicon matrix coprocessor instructions (simdgroup_multiply_accumulate)
// with BR=32, BC=32 (4 simdgroups x 8 rows each), keeping SRAM <= 25 KiB/TG.
// ============================================================================

kernel void fa2_fwd_simd64(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    device float* L [[buffer(4)]],
    constant Fa2Params& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BR = 32u;
    constexpr uint BC = 32u;
    constexpr uint HD = 64u;
    constexpr uint TG_SIZE = 128u;

    threadgroup float KV_smem[BC * HD];     // 8 KiB (reused for Q init, K, then V)
    threadgroup float S_smem[4][8 * BC];    // 4 KiB (per-simdgroup 8x32 scores / probs)
    threadgroup float O_smem[4][8 * HD];    // 8 KiB (per-simdgroup 8x64 rescale/epilogue)

    uint q_block_start = tg_id.x * BR;
    uint h = tg_id.y;
    uint b = tg_id.z;
    if (q_block_start >= p.seq_len || h >= p.num_heads || b >= p.batch_size) return;

    uint d_model = p.num_heads * HD;
    ulong batch_tok_off = ulong(b) * ulong(p.seq_len) * ulong(d_model);
    ulong batch_lse_off = ulong(b) * ulong(p.num_heads) * ulong(p.seq_len);
    Q += batch_tok_off;
    K += batch_tok_off;
    V += batch_tok_off;
    O += batch_tok_off;
    L += batch_lse_off;

    uint q_sg_start = q_block_start + sg * 8u;

    // 1. Cooperatively load Q block [32, 64] into KV_smem, then into simdgroup registers.
    for (uint idx = tid; idx < BR * HD; idx += TG_SIZE) {
        uint r = idx >> 6u;
        uint d = idx & 63u;
        uint q_idx = q_block_start + r;
        KV_smem[idx] = (q_idx < p.seq_len) ? Q[q_idx * d_model + h * HD + d] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 q_mat[8];
    simdgroup_float8x8 o_acc[8];
    for (uint c = 0; c < 8u; ++c) {
        simdgroup_load(q_mat[c], &KV_smem[(sg * 8u) * HD + c * 8u], HD);
        o_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_i[8];
    float l_i[8];
    for (uint r = 0; r < 8u; ++r) {
        m_i[r] = -INFINITY;
        l_i[r] = 0.0f;
    }

    uint q_block_end = min(q_block_start + BR, p.seq_len) - 1u;
    uint max_k = q_block_end;
    if (p.prefix_len > 0 && q_block_start < p.prefix_len) {
        max_k = max(max_k, min(p.prefix_len, p.seq_len) - 1u);
    }

    for (uint k_start = 0; k_start <= max_k; k_start += BC) {
        uint tile_len = min(BC, p.seq_len - k_start);

        // Load K tile [32, 64] into KV_smem
        for (uint idx = tid; idx < BC * HD; idx += TG_SIZE) {
            uint r = idx >> 6u;
            uint d = idx & 63u;
            KV_smem[idx] = (r < tile_len) ? K[(k_start + r) * d_model + h * HD + d] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S[8 x 32] = Q[8 x 64] @ K^T[64 x 32]
        for (uint kb = 0; kb < 4u; ++kb) {
            simdgroup_float8x8 s_tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d_blk = 0; d_blk < 8u; ++d_blk) {
                simdgroup_float8x8 k_frag;
                simdgroup_load(k_frag, &KV_smem[(kb * 8u) * HD + d_blk * 8u], HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_tile, q_mat[d_blk], k_frag, s_tile);
            }
            simdgroup_store(s_tile, &S_smem[sg][kb * 8u], BC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across the 32 keys (1 lane per key column!)
        float alphas[8];
        bool any_rescale = false;
        uint k_idx = k_start + lane;
        for (uint r = 0; r < 8u; ++r) {
            uint q_idx = q_sg_start + r;
            float s = S_smem[sg][r * BC + lane] * p.inv_sqrt_d;
            if (q_idx >= p.seq_len || lane >= tile_len || !attn_allowed(q_idx, k_idx, p.prefix_len)) {
                s = -INFINITY;
            }
            float row_max = simd_max(s);
            if (row_max > -INFINITY) {
                bool was_finite = (m_i[r] > -INFINITY);
                float m_new = max(m_i[r], row_max);
                float alpha = was_finite ? fast::exp(m_i[r] - m_new) : 0.0f;
                float prob = (s > -INFINITY) ? fast::exp(s - m_new) : 0.0f;
                float l_tile = simd_sum(prob);
                S_smem[sg][r * BC + lane] = prob;
                l_i[r] = l_i[r] * alpha + l_tile;
                m_i[r] = m_new;
                alphas[r] = alpha;
                if (was_finite && alpha != 1.0f) {
                    any_rescale = true;
                }
            } else {
                S_smem[sg][r * BC + lane] = 0.0f;
                alphas[r] = 1.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (any_rescale) {
            for (uint c = 0; c < 8u; ++c) {
                simdgroup_store(o_acc[c], &O_smem[sg][c * 8u], HD);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0; r < 8u; ++r) {
                float a = alphas[r];
                O_smem[sg][r * HD + lane] *= a;
                O_smem[sg][r * HD + lane + 32u] *= a;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = 0; c < 8u; ++c) {
                simdgroup_load(o_acc[c], &O_smem[sg][c * 8u], HD);
            }
        }

        // Wait for all simdgroups to finish reading K before loading V into KV_smem
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < BC * HD; idx += TG_SIZE) {
            uint r = idx >> 6u;
            uint d = idx & 63u;
            KV_smem[idx] = (r < tile_len) ? V[(k_start + r) * d_model + h * HD + d] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O_acc[8 x 64] += P[8 x 32] @ V[32 x 64]
        simdgroup_float8x8 p_frag[4];
        for (uint kb = 0; kb < 4u; ++kb) {
            simdgroup_load(p_frag[kb], &S_smem[sg][kb * 8u], BC);
        }
        for (uint d_blk = 0; d_blk < 8u; ++d_blk) {
            for (uint kb = 0; kb < 4u; ++kb) {
                simdgroup_float8x8 v_frag;
                simdgroup_load(v_frag, &KV_smem[(kb * 8u) * HD + d_blk * 8u], HD);
                simdgroup_multiply_accumulate(o_acc[d_blk], p_frag[kb], v_frag, o_acc[d_blk]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: divide by l_i and store O and L
    for (uint c = 0; c < 8u; ++c) {
        simdgroup_store(o_acc[c], &O_smem[sg][c * 8u], HD);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0; r < 8u; ++r) {
        uint q_idx = q_sg_start + r;
        if (q_idx < p.seq_len) {
            float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
            uint out_base = q_idx * d_model + h * HD;
            O[out_base + lane] = O_smem[sg][r * HD + lane] * inv_l;
            O[out_base + lane + 32u] = O_smem[sg][r * HD + lane + 32u] * inv_l;
            if (lane == 0) {
                L[h * p.seq_len + q_idx] = (l_i[r] > 0.0f) ? (m_i[r] + log(l_i[r])) : -INFINITY;
            }
        }
    }
}

kernel void fa2_bwd_dkv_simd64(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* dO [[buffer(3)]],
    device const float* L [[buffer(4)]],
    device const float* D_buf [[buffer(5)]],
    device float* dK [[buffer(6)]],
    device float* dV [[buffer(7)]],
    constant Fa2Params& p [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BR = 32u;
    constexpr uint BQ = 32u;
    constexpr uint HD = 64u;
    constexpr uint TG_SIZE = 128u;

    threadgroup float Q_smem[BQ * HD];      // 8 KiB
    threadgroup float dO_smem[BQ * HD];     // 8 KiB
    threadgroup float P_smem[4][8 * BQ];    // 4 KiB (S^T -> P^T)
    threadgroup float dS_smem[4][8 * BQ];   // 4 KiB (dP^T -> dS^T)
    threadgroup float L_smem[BQ];
    threadgroup float D_smem[BQ];

    uint k_block_start = tg_id.x * BR;
    uint h = tg_id.y;
    uint b = tg_id.z;
    if (k_block_start >= p.seq_len || h >= p.num_heads || b >= p.batch_size) return;

    uint d_model = p.num_heads * HD;
    ulong batch_tok_off = ulong(b) * ulong(p.seq_len) * ulong(d_model);
    ulong batch_lse_off = ulong(b) * ulong(p.num_heads) * ulong(p.seq_len);
    Q += batch_tok_off;
    K += batch_tok_off;
    V += batch_tok_off;
    dO += batch_tok_off;
    dK += batch_tok_off;
    dV += batch_tok_off;
    L += batch_lse_off;
    D_buf += batch_lse_off;

    uint k_sg_start = k_block_start + sg * 8u;

    // Load K and V block [32, 64] via Q_smem/dO_smem into simdgroup registers
    for (uint idx = tid; idx < BR * HD; idx += TG_SIZE) {
        uint r = idx >> 6u;
        uint d = idx & 63u;
        uint k_idx = k_block_start + r;
        if (k_idx < p.seq_len) {
            uint off = k_idx * d_model + h * HD + d;
            Q_smem[idx] = K[off];
            dO_smem[idx] = V[off];
        } else {
            Q_smem[idx] = 0.0f;
            dO_smem[idx] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 k_mat[8];
    simdgroup_float8x8 v_mat[8];
    simdgroup_float8x8 dk_acc[8];
    simdgroup_float8x8 dv_acc[8];
    for (uint c = 0; c < 8u; ++c) {
        simdgroup_load(k_mat[c], &Q_smem[(sg * 8u) * HD + c * 8u], HD);
        simdgroup_load(v_mat[c], &dO_smem[(sg * 8u) * HD + c * 8u], HD);
        dk_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        dv_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint min_q = (k_block_start < p.prefix_len) ? 0u : k_block_start;
    uint q_start_init = (min_q / BQ) * BQ;

    for (uint q_start = q_start_init; q_start < p.seq_len; q_start += BQ) {
        uint tile_len = min(BQ, p.seq_len - q_start);
        for (uint idx = tid; idx < BQ * HD; idx += TG_SIZE) {
            uint r = idx >> 6u;
            uint d = idx & 63u;
            if (r < tile_len) {
                uint off = (q_start + r) * d_model + h * HD + d;
                Q_smem[idx] = Q[off];
                dO_smem[idx] = dO[off];
            } else {
                Q_smem[idx] = 0.0f;
                dO_smem[idx] = 0.0f;
            }
        }
        if (tid < tile_len) {
            L_smem[tid] = L[h * p.seq_len + q_start + tid];
            D_smem[tid] = D_buf[h * p.seq_len + q_start + tid];
        } else if (tid < BQ) {
            L_smem[tid] = 0.0f;
            D_smem[tid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S^T[8_k x 32_q] = K @ Q^T and dP^T[8_k x 32_q] = V @ dO^T
        for (uint qb = 0; qb < 4u; ++qb) {
            simdgroup_float8x8 s_tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 dp_tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d_blk = 0; d_blk < 8u; ++d_blk) {
                simdgroup_float8x8 q_frag, do_frag;
                simdgroup_load(q_frag, &Q_smem[(qb * 8u) * HD + d_blk * 8u], HD, ulong2(0, 0), true);
                simdgroup_load(do_frag, &dO_smem[(qb * 8u) * HD + d_blk * 8u], HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_tile, k_mat[d_blk], q_frag, s_tile);
                simdgroup_multiply_accumulate(dp_tile, v_mat[d_blk], do_frag, dp_tile);
            }
            simdgroup_store(s_tile, &P_smem[sg][qb * 8u], BQ);
            simdgroup_store(dp_tile, &dS_smem[sg][qb * 8u], BQ);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Compute P^T and dS^T in SRAM (lane = column q within tile)
        uint q_idx = q_start + lane;
        float l_val = L_smem[lane];
        float d_val = D_smem[lane];
        for (uint r = 0; r < 8u; ++r) {
            uint k_idx = k_sg_start + r;
            uint cell = r * BQ + lane;
            if (k_idx < p.seq_len && lane < tile_len && attn_allowed(q_idx, k_idx, p.prefix_len)) {
                float prob = fast::exp(P_smem[sg][cell] * p.inv_sqrt_d - l_val);
                float ds = prob * (dS_smem[sg][cell] - d_val) * p.inv_sqrt_d;
                P_smem[sg][cell] = prob;
                dS_smem[sg][cell] = ds;
            } else {
                P_smem[sg][cell] = 0.0f;
                dS_smem[sg][cell] = 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // dV += P^T @ dO and dK += dS^T @ Q
        simdgroup_float8x8 p_frag[4];
        simdgroup_float8x8 ds_frag[4];
        for (uint qb = 0; qb < 4u; ++qb) {
            simdgroup_load(p_frag[qb], &P_smem[sg][qb * 8u], BQ);
            simdgroup_load(ds_frag[qb], &dS_smem[sg][qb * 8u], BQ);
        }
        for (uint d_blk = 0; d_blk < 8u; ++d_blk) {
            for (uint qb = 0; qb < 4u; ++qb) {
                simdgroup_float8x8 q_frag, do_frag;
                simdgroup_load(do_frag, &dO_smem[(qb * 8u) * HD + d_blk * 8u], HD);
                simdgroup_load(q_frag, &Q_smem[(qb * 8u) * HD + d_blk * 8u], HD);
                simdgroup_multiply_accumulate(dv_acc[d_blk], p_frag[qb], do_frag, dv_acc[d_blk]);
                simdgroup_multiply_accumulate(dk_acc[d_blk], ds_frag[qb], q_frag, dk_acc[d_blk]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store dK and dV via Q_smem / dO_smem epilogue
    for (uint c = 0; c < 8u; ++c) {
        simdgroup_store(dk_acc[c], &Q_smem[(sg * 8u) * HD + c * 8u], HD);
        simdgroup_store(dv_acc[c], &dO_smem[(sg * 8u) * HD + c * 8u], HD);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BR * HD; idx += TG_SIZE) {
        uint r = idx >> 6u;
        uint d = idx & 63u;
        uint k_idx = k_block_start + r;
        if (k_idx < p.seq_len) {
            uint off = k_idx * d_model + h * HD + d;
            dK[off] = Q_smem[idx];
            dV[off] = dO_smem[idx];
        }
    }
}

kernel void fa2_bwd_dq_simd64(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* dO [[buffer(3)]],
    device const float* L [[buffer(4)]],
    device const float* D_buf [[buffer(5)]],
    device float* dQ [[buffer(6)]],
    constant Fa2Params& p [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BR = 32u;
    constexpr uint BC = 32u;
    constexpr uint HD = 64u;
    constexpr uint TG_SIZE = 128u;

    threadgroup float K_smem[BC * HD];      // 8 KiB
    threadgroup float V_smem[BC * HD];      // 8 KiB
    threadgroup float S_smem[4][8 * BC];    // 4 KiB (S -> dS)
    threadgroup float dP_smem[4][8 * BC];   // 4 KiB (dP)

    uint q_block_start = tg_id.x * BR;
    uint h = tg_id.y;
    uint b = tg_id.z;
    if (q_block_start >= p.seq_len || h >= p.num_heads || b >= p.batch_size) return;

    uint d_model = p.num_heads * HD;
    ulong batch_tok_off = ulong(b) * ulong(p.seq_len) * ulong(d_model);
    ulong batch_lse_off = ulong(b) * ulong(p.num_heads) * ulong(p.seq_len);
    Q += batch_tok_off;
    K += batch_tok_off;
    V += batch_tok_off;
    dO += batch_tok_off;
    dQ += batch_tok_off;
    L += batch_lse_off;
    D_buf += batch_lse_off;

    uint q_sg_start = q_block_start + sg * 8u;

    // Load Q and dO block [32, 64] via K_smem/V_smem into simdgroup registers
    for (uint idx = tid; idx < BR * HD; idx += TG_SIZE) {
        uint r = idx >> 6u;
        uint d = idx & 63u;
        uint q_idx = q_block_start + r;
        if (q_idx < p.seq_len) {
            uint off = q_idx * d_model + h * HD + d;
            K_smem[idx] = Q[off];
            V_smem[idx] = dO[off];
        } else {
            K_smem[idx] = 0.0f;
            V_smem[idx] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 q_mat[8];
    simdgroup_float8x8 do_mat[8];
    simdgroup_float8x8 dq_acc[8];
    for (uint c = 0; c < 8u; ++c) {
        simdgroup_load(q_mat[c], &K_smem[(sg * 8u) * HD + c * 8u], HD);
        simdgroup_load(do_mat[c], &V_smem[(sg * 8u) * HD + c * 8u], HD);
        dq_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float l_row[8];
    float d_row[8];
    for (uint r = 0; r < 8u; ++r) {
        uint q_idx = q_sg_start + r;
        if (q_idx < p.seq_len) {
            l_row[r] = L[h * p.seq_len + q_idx];
            d_row[r] = D_buf[h * p.seq_len + q_idx];
        } else {
            l_row[r] = 0.0f;
            d_row[r] = 0.0f;
        }
    }

    uint q_block_end = min(q_block_start + BR, p.seq_len) - 1u;
    uint max_k = q_block_end;
    if (p.prefix_len > 0 && q_block_start < p.prefix_len) {
        max_k = max(max_k, min(p.prefix_len, p.seq_len) - 1u);
    }

    for (uint k_start = 0; k_start <= max_k; k_start += BC) {
        uint tile_len = min(BC, p.seq_len - k_start);
        for (uint idx = tid; idx < BC * HD; idx += TG_SIZE) {
            uint r = idx >> 6u;
            uint d = idx & 63u;
            if (r < tile_len) {
                uint off = (k_start + r) * d_model + h * HD + d;
                K_smem[idx] = K[off];
                V_smem[idx] = V[off];
            } else {
                K_smem[idx] = 0.0f;
                V_smem[idx] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q @ K^T and dP = dO @ V^T
        for (uint kb = 0; kb < 4u; ++kb) {
            simdgroup_float8x8 s_tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 dp_tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d_blk = 0; d_blk < 8u; ++d_blk) {
                simdgroup_float8x8 k_frag, v_frag;
                simdgroup_load(k_frag, &K_smem[(kb * 8u) * HD + d_blk * 8u], HD, ulong2(0, 0), true);
                simdgroup_load(v_frag, &V_smem[(kb * 8u) * HD + d_blk * 8u], HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_tile, q_mat[d_blk], k_frag, s_tile);
                simdgroup_multiply_accumulate(dp_tile, do_mat[d_blk], v_frag, dp_tile);
            }
            simdgroup_store(s_tile, &S_smem[sg][kb * 8u], BC);
            simdgroup_store(dp_tile, &dP_smem[sg][kb * 8u], BC);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint k_idx = k_start + lane;
        for (uint r = 0; r < 8u; ++r) {
            uint q_idx = q_sg_start + r;
            uint cell = r * BC + lane;
            if (q_idx < p.seq_len && lane < tile_len && attn_allowed(q_idx, k_idx, p.prefix_len)) {
                float prob = fast::exp(S_smem[sg][cell] * p.inv_sqrt_d - l_row[r]);
                S_smem[sg][cell] = prob * (dP_smem[sg][cell] - d_row[r]) * p.inv_sqrt_d;
            } else {
                S_smem[sg][cell] = 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // dQ += dS @ K
        simdgroup_float8x8 ds_frag[4];
        for (uint kb = 0; kb < 4u; ++kb) {
            simdgroup_load(ds_frag[kb], &S_smem[sg][kb * 8u], BC);
        }
        for (uint d_blk = 0; d_blk < 8u; ++d_blk) {
            for (uint kb = 0; kb < 4u; ++kb) {
                simdgroup_float8x8 k_frag;
                simdgroup_load(k_frag, &K_smem[(kb * 8u) * HD + d_blk * 8u], HD);
                simdgroup_multiply_accumulate(dq_acc[d_blk], ds_frag[kb], k_frag, dq_acc[d_blk]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint c = 0; c < 8u; ++c) {
        simdgroup_store(dq_acc[c], &K_smem[(sg * 8u) * HD + c * 8u], HD);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BR * HD; idx += TG_SIZE) {
        uint r = idx >> 6u;
        uint d = idx & 63u;
        uint q_idx = q_block_start + r;
        if (q_idx < p.seq_len) {
            dQ[q_idx * d_model + h * HD + d] = K_smem[idx];
        }
    }
}

// ============================================================================
// Fused SwiGLU Forward & Backward (Separate and Interleaved Gate|Up Buffers)
// ============================================================================

struct SwigluFusedParams {
    uint total_rows;
    uint d_ff;
};

kernel void swiglu_fused_fwd(
    device const float* gate_up [[buffer(0)]],
    device float* hidden [[buffer(1)]],
    constant SwigluFusedParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.total_rows * p.d_ff;
    if (gid >= total) return;
    uint row = gid / p.d_ff;
    uint f = gid - row * p.d_ff;
    uint base = row * (2u * p.d_ff) + f;
    float g = gate_up[base];
    float u = gate_up[base + p.d_ff];
    float s = 1.0f / (1.0f + exp(-g));
    hidden[gid] = (g * s) * u;
}

kernel void swiglu_fused_bwd(
    device const float* dh [[buffer(0)]],
    device const float* gate_up [[buffer(1)]],
    device float* d_gate_up [[buffer(2)]],
    constant SwigluFusedParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.total_rows * p.d_ff;
    if (gid >= total) return;
    uint row = gid / p.d_ff;
    uint f = gid - row * p.d_ff;
    uint base = row * (2u * p.d_ff) + f;
    float g = gate_up[base];
    float u = gate_up[base + p.d_ff];
    float d = dh[gid];
    float s = 1.0f / (1.0f + exp(-g));
    float silu_g = g * s;
    float dsilu = s * (1.0f + g * (1.0f - s));
    d_gate_up[base] = d * u * dsilu;
    d_gate_up[base + p.d_ff] = d * silu_g;
}

kernel void swiglu_fwd(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* hidden [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float g = gate[gid];
    float s = 1.0f / (1.0f + exp(-g));
    hidden[gid] = (g * s) * up[gid];
}

kernel void swiglu_bwd(
    device const float* dh [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const float* up [[buffer(2)]],
    device float* dgate [[buffer(3)]],
    device float* dup [[buffer(4)]],
    constant uint& count [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float g = gate[gid];
    float u = up[gid];
    float d = dh[gid];
    float s = 1.0f / (1.0f + exp(-g));
    float silu_g = g * s;
    float dsilu = s * (1.0f + g * (1.0f - s));
    dup[gid] = d * silu_g;
    dgate[gid] = d * u * dsilu;
}

// ============================================================================
// Fused Masked Cross-Entropy Forward & In-Place dLogits Backward
// ============================================================================

struct CrossEntropyParams {
    uint chunk_len;
    uint vocab_size;
    uint chunk_start;
    uint write_dlogits;
    float inv_valid;
};

kernel void cross_entropy_fwd_bwd(
    device float* logits [[buffer(0)]],
    device const long* targets [[buffer(1)]],
    device float* row_losses [[buffer(2)]],
    constant CrossEntropyParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    if (row >= p.chunk_len) return;
    threadgroup float smem[32];

    uint base = row * p.vocab_size;
    long target = targets[p.chunk_start + row];
    if (target < 0) {
        if (tid == 0) {
            row_losses[p.chunk_start + row] = 0.0f;
        }
        if (p.write_dlogits != 0) {
            for (uint j = tid; j < p.vocab_size; j += tg_size) {
                logits[base + j] = 0.0f;
            }
        }
        return;
    }

    float local_max = -INFINITY;
    for (uint j = tid; j < p.vocab_size; j += tg_size) {
        local_max = max(local_max, logits[base + j]);
    }
    float row_max = tg_reduce_max(local_max, simd_lane, simd_id, num_simds, smem);

    float local_sum = 0.0f;
    for (uint j = tid; j < p.vocab_size; j += tg_size) {
        local_sum += exp(logits[base + j] - row_max);
    }
    float sum_exp = tg_reduce_sum(local_sum, simd_lane, simd_id, num_simds, smem);

    uint u_target = uint(target);
    if (tid == 0) {
        float target_logit = logits[base + u_target];
        row_losses[p.chunk_start + row] = (log(sum_exp) + row_max - target_logit) * p.inv_valid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.write_dlogits != 0) {
        float inv_sum = 1.0f / sum_exp;
        for (uint j = tid; j < p.vocab_size; j += tg_size) {
            float prob = exp(logits[base + j] - row_max) * inv_sum;
            if (j == u_target) {
                prob -= 1.0f;
            }
            logits[base + j] = prob * p.inv_valid;
        }
    }
}

// ============================================================================
// Single-Pass Global L2 Grad-Norm + Finiteness Reduction
// ============================================================================

struct GradNormParams {
    uint count;
    uint out_offset;
    uint num_blocks;
};

kernel void grad_norm_sq_reduce(
    device const float* grad [[buffer(0)]],
    device float* partial_sq [[buffer(1)]],
    device atomic_uint* finite_flag [[buffer(2)]],
    constant GradNormParams& p [[buffer(3)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    if (tg_idx >= p.num_blocks) return;
    threadgroup float smem[32];

    uint stride = p.num_blocks * tg_size;
    float acc = 0.0f;
    bool local_finite = true;
    for (uint i = tg_idx * tg_size + tid; i < p.count; i += stride) {
        float v = grad[i];
        float sq = v * v;
        if (!isfinite(v) || !isfinite(sq)) {
            local_finite = false;
        } else {
            acc += sq;
        }
    }
    if (!local_finite) {
        atomic_store_explicit(finite_flag, 0u, memory_order_relaxed);
    }
    float block_sum = tg_reduce_sum(acc, simd_lane, simd_id, num_simds, smem);
    if (tid == 0) {
        if (!isfinite(block_sum)) {
            atomic_store_explicit(finite_flag, 0u, memory_order_relaxed);
        }
        partial_sq[p.out_offset + tg_idx] = block_sum;
    }
}

// ============================================================================
// Fused In-Place AdamW Optimizer + Optional FP16 Shadow Sync + Grad Zeroing
// ============================================================================

struct AdamWKernelParams {
    uint count;
    float lr;
    float b1;
    float one_minus_b1;
    float b2;
    float one_minus_b2;
    float inv_c1;
    float inv_c2;
    float eps;
    float wd;
    float clip_scale;
    uint has_f16_shadow;
};

kernel void adamw_update(
    device float* w [[buffer(0)]],
    device float* grad [[buffer(1)]],
    device float* m [[buffer(2)]],
    device float* v [[buffer(3)]],
    device half* w_f16 [[buffer(4)]],
    constant AdamWKernelParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float g = grad[gid] * p.clip_scale;
    float mv = fma(p.b1, m[gid], p.one_minus_b1 * g);
    float vv = fma(p.b2, v[gid], p.one_minus_b2 * g * g);
    float wv = w[gid];
    float update = (mv * p.inv_c1) / (sqrt(vv * p.inv_c2) + p.eps) + p.wd * wv;
    wv -= p.lr * update;
    w[gid] = wv;
    m[gid] = mv;
    v[gid] = vv;
    grad[gid] = 0.0f;
    if (p.has_f16_shadow != 0) {
        w_f16[gid] = half(wv);
    }
}
