#include "native_stage.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr size_t CHUNKED_LOGITS_MAX_ELEMENTS = 8000000;

void set_err(char* err_buf, size_t err_cap, const std::string& msg) {
    if (!err_buf || err_cap == 0) return;
    size_t n = std::min(msg.size(), err_cap - 1);
    std::memcpy(err_buf, msg.data(), n);
    err_buf[n] = '\0';
}

bool check_cuda(cudaError_t err, char* err_buf, size_t err_cap, const char* ctx) {
    if (err == cudaSuccess) return true;
    set_err(err_buf, err_cap, std::string(ctx) + ": CUDA error: " + cudaGetErrorString(err));
    return false;
}

bool check_cublas(cublasStatus_t st, char* err_buf, size_t err_cap, const char* ctx) {
    if (st == CUBLAS_STATUS_SUCCESS) return true;
    set_err(err_buf, err_cap, std::string(ctx) + ": cuBLAS error code " + std::to_string(int(st)));
    return false;
}

// ============================================================================
// CUDA Device Helpers & Fused Kernels (sm_61 Pascal through sm_90+ Hopper)
// ============================================================================

__device__ __forceinline__ float subwarp_sum4(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float* smem) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t warp = threadIdx.x >> 5u;
    val = warp_sum(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float total = (lane < 8u) ? smem[lane] : 0.0f;
    if (warp == 0) {
        total = warp_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ double block_reduce_sum_f64_256(double val, double* smem) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t warp = threadIdx.x >> 5u;
    val = warp_sum_f64(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    double total = (lane < 8u) ? smem[lane] : 0.0;
    if (warp == 0) {
        total = warp_sum_f64(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max_256(float val, float* smem) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t warp = threadIdx.x >> 5u;
    val = warp_max(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float best = (lane < 8u) ? smem[lane] : -INFINITY;
    if (warp == 0) {
        best = warp_max(best);
        if (lane == 0) smem[0] = best;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ bool attn_allowed(uint32_t q, uint32_t k, uint32_t prefix_len) {
    return (k <= q) || (q < prefix_len && k < prefix_len);
}

__global__ void k_cast_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, uint32_t count) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = __float2half(src[i]);
    }
}

__global__ void k_add_inplace_f32(float* __restrict__ dst, const float* __restrict__ src, uint32_t count) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] += src[i];
    }
}

__global__ void k_scale_inplace_f32(float* __restrict__ buf, float scale, uint32_t count) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        buf[i] *= scale;
    }
}

__global__ void k_embed_fwd(
    const uint32_t* __restrict__ tokens,
    const float* __restrict__ table,
    float* __restrict__ out,
    uint32_t seq_len,
    uint32_t d_model
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = seq_len * d_model;
    if (gid >= total) return;
    uint32_t t = gid / d_model;
    uint32_t d = gid - t * d_model;
    out[gid] = table[size_t(tokens[t]) * size_t(d_model) + d];
}

__global__ void k_embed_bwd(
    const uint32_t* __restrict__ tokens,
    const float* __restrict__ grad_out,
    float* __restrict__ grad_table,
    uint32_t seq_len,
    uint32_t d_model
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = seq_len * d_model;
    if (gid >= total) return;
    uint32_t t = gid / d_model;
    uint32_t d = gid - t * d_model;
    atomicAdd(&grad_table[size_t(tokens[t]) * size_t(d_model) + d], grad_out[gid]);
}

__global__ void k_rmsnorm_fwd(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ y,
    float* __restrict__ inv_rms,
    uint32_t seq_len,
    uint32_t d_model,
    float eps
) {
    uint32_t row = blockIdx.x;
    if (row >= seq_len) return;
    __shared__ float smem[8];

    uint32_t base = row * d_model;
    float sum_sq = 0.0f;
    for (uint32_t j = threadIdx.x; j < d_model; j += blockDim.x) {
        float v = x[base + j];
        sum_sq = fmaf(v, v, sum_sq);
    }
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv = rsqrtf(total_sq / float(d_model) + eps);
    if (threadIdx.x == 0) inv_rms[row] = inv;
    for (uint32_t j = threadIdx.x; j < d_model; j += blockDim.x) {
        y[base + j] = x[base + j] * inv * gamma[j];
    }
}

__global__ void k_rmsnorm_bwd_dx(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ inv_rms,
    float* __restrict__ dx,
    uint32_t seq_len,
    uint32_t d_model,
    uint32_t add_to_dx
) {
    uint32_t row = blockIdx.x;
    if (row >= seq_len) return;
    __shared__ float smem[8];

    uint32_t base = row * d_model;
    float dot = 0.0f;
    for (uint32_t j = threadIdx.x; j < d_model; j += blockDim.x) {
        dot = fmaf(dy[base + j] * gamma[j], x[base + j], dot);
    }
    float total_dot = block_reduce_sum_256(dot, smem);
    float inv = inv_rms[row];
    float coeff = (inv * inv) * (total_dot / float(d_model));
    for (uint32_t j = threadIdx.x; j < d_model; j += blockDim.x) {
        float val = inv * (dy[base + j] * gamma[j] - x[base + j] * coeff);
        if (add_to_dx != 0) {
            dx[base + j] += val;
        } else {
            dx[base + j] = val;
        }
    }
}

__global__ void k_rmsnorm_bwd_dgamma(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ inv_rms,
    float* __restrict__ dgamma,
    uint32_t seq_len,
    uint32_t d_model
) {
    __shared__ float smem[8][32];
    uint32_t tx = threadIdx.x & 31u;
    uint32_t ty = threadIdx.x >> 5u;
    uint32_t col = blockIdx.x * 32u + tx;

    float acc = 0.0f;
    if (col < d_model) {
        for (uint32_t t = ty; t < seq_len; t += 8u) {
            uint32_t idx = t * d_model + col;
            acc = fmaf(dy[idx] * x[idx], inv_rms[t], acc);
        }
    }
    smem[ty][tx] = acc;
    __syncthreads();

    if (ty == 0 && col < d_model) {
        float total = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                    + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        dgamma[col] += total;
    }
}

__global__ void k_rope_apply(
    float* __restrict__ x,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t inverse
) {
    uint32_t pairs = head_dim >> 1u;
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = seq_len * num_heads * pairs;
    if (gid >= total) return;

    uint32_t pair_idx = gid % pairs;
    uint32_t tmp = gid / pairs;
    uint32_t head = tmp % num_heads;
    uint32_t pos = tmp / num_heads;

    uint32_t tab_idx = pos * pairs + pair_idx;
    float c = cos_tab[tab_idx];
    float s = sin_tab[tab_idx];
    if (inverse != 0) s = -s;

    uint32_t d_model = num_heads * head_dim;
    uint32_t base = pos * d_model + head * head_dim + (pair_idx << 1u);
    float even = x[base];
    float odd = x[base + 1u];
    x[base] = even * c - odd * s;
    x[base + 1u] = even * s + odd * c;
}

__global__ void k_fa2_bwd_preprocess(
    const float* __restrict__ O,
    const float* __restrict__ dO,
    float* __restrict__ D_buf,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t head_dim
) {
    uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t h = blockIdx.y;
    if (q >= seq_len || h >= num_heads) return;
    uint32_t d_model = num_heads * head_dim;
    uint32_t base = q * d_model + h * head_dim;
    float sum = 0.0f;
    for (uint32_t d = 0; d < head_dim; ++d) {
        sum = fmaf(dO[base + d], O[base + d], sum);
    }
    D_buf[h * seq_len + q] = sum;
}

template <uint32_t BR, uint32_t BC, uint32_t HD_BUCKET, uint32_t MAX_D_PER_LANE>
__global__ void k_fa2_fwd(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float* __restrict__ L,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t prefix_len,
    float inv_sqrt_d
) {
    constexpr uint32_t TG_SIZE = BR * 4u;
    __shared__ float K_smem[BC * HD_BUCKET];
    __shared__ float V_smem[BC * HD_BUCKET];

    uint32_t q_block_start = blockIdx.x * BR;
    uint32_t h = blockIdx.y;
    if (q_block_start >= seq_len || h >= num_heads) return;

    uint32_t tid = threadIdx.x;
    uint32_t row = tid >> 2u;
    uint32_t lane = tid & 3u;
    uint32_t q = q_block_start + row;
    bool q_valid = (q < seq_len);
    uint32_t d_model = num_heads * head_dim;

    float q_reg[MAX_D_PER_LANE];
    float acc[MAX_D_PER_LANE];
    #pragma unroll
    for (uint32_t i = 0; i < MAX_D_PER_LANE; ++i) {
        uint32_t d = lane + (i << 2u);
        q_reg[i] = (q_valid && d < head_dim) ? Q[q * d_model + h * head_dim + d] : 0.0f;
        acc[i] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float scores[BC];

    uint32_t q_block_end = min(q_block_start + BR, seq_len) - 1u;
    uint32_t max_k = q_block_end;
    if (prefix_len > 0 && q_block_start < prefix_len) {
        max_k = max(max_k, min(prefix_len, seq_len) - 1u);
    }

    for (uint32_t k_start = 0; k_start <= max_k; k_start += BC) {
        uint32_t tile_len = min(BC, seq_len - k_start);
        uint32_t total_elems = tile_len * head_dim;
        for (uint32_t idx = tid; idx < total_elems; idx += TG_SIZE) {
            uint32_t r = idx / head_dim;
            uint32_t d = idx - r * head_dim;
            uint32_t g_off = (k_start + r) * d_model + h * head_dim + d;
            K_smem[r * HD_BUCKET + d] = K[g_off];
            V_smem[r * HD_BUCKET + d] = V[g_off];
        }
        __syncthreads();

        float tile_max = -INFINITY;
        for (uint32_t j = 0; j < tile_len; ++j) {
            float partial = 0.0f;
            uint32_t k_base = j * HD_BUCKET;
            #pragma unroll
            for (uint32_t i = 0; i < MAX_D_PER_LANE; ++i) {
                uint32_t d = lane + (i << 2u);
                if (d < head_dim) {
                    partial = fmaf(q_reg[i], K_smem[k_base + d], partial);
                }
            }
            float s = subwarp_sum4(partial) * inv_sqrt_d;
            if (!q_valid || !attn_allowed(q, k_start + j, prefix_len)) {
                s = -INFINITY;
            }
            scores[j] = s;
            tile_max = fmaxf(tile_max, s);
        }

        if (tile_max > -INFINITY) {
            float m_new = fmaxf(m_i, tile_max);
            float alpha = (m_i == -INFINITY) ? 0.0f : __expf(m_i - m_new);
            #pragma unroll
            for (uint32_t i = 0; i < MAX_D_PER_LANE; ++i) acc[i] *= alpha;
            float l_tile = 0.0f;
            for (uint32_t j = 0; j < tile_len; ++j) {
                float s = scores[j];
                if (s > -INFINITY) {
                    float prob = __expf(s - m_new);
                    l_tile += prob;
                    uint32_t v_base = j * HD_BUCKET;
                    #pragma unroll
                    for (uint32_t i = 0; i < MAX_D_PER_LANE; ++i) {
                        uint32_t d = lane + (i << 2u);
                        if (d < head_dim) {
                            acc[i] = fmaf(prob, V_smem[v_base + d], acc[i]);
                        }
                    }
                }
            }
            l_i = l_i * alpha + l_tile;
            m_i = m_new;
        }
        __syncthreads();
    }

    if (q_valid) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < MAX_D_PER_LANE; ++i) {
            uint32_t d = lane + (i << 2u);
            if (d < head_dim) {
                O[q * d_model + h * head_dim + d] = acc[i] * inv_l;
            }
        }
        if (lane == 0) {
            L[h * seq_len + q] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -INFINITY;
        }
    }
}

template <uint32_t BR, uint32_t BQ, uint32_t HD_BUCKET, uint32_t MAX_D_PER_LANE>
__global__ void k_fa2_bwd_dkv(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ dO,
    const float* __restrict__ L,
    const float* __restrict__ D_buf,
    float* __restrict__ dK,
    float* __restrict__ dV,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t prefix_len,
    float inv_sqrt_d
) {
    constexpr uint32_t TG_SIZE = BR * 4u;
    __shared__ float Q_smem[BQ * HD_BUCKET];
    __shared__ float dO_smem[BQ * HD_BUCKET];
    __shared__ float L_smem[BQ];
    __shared__ float D_smem[BQ];

    uint32_t k_block_start = blockIdx.x * BR;
    uint32_t h = blockIdx.y;
    if (k_block_start >= seq_len || h >= num_heads) return;

    uint32_t tid = threadIdx.x;
    uint32_t row = tid >> 2u;
    uint32_t lane = tid & 3u;
    uint32_t k = k_block_start + row;
    bool k_valid = (k < seq_len);
    uint32_t d_model = num_heads * head_dim;

    float k_reg[MAX_D_PER_LANE];
    float v_reg[MAX_D_PER_LANE];
    float dk_acc[MAX_D_PER_LANE];
    float dv_acc[MAX_D_PER_LANE];
    #pragma unroll
    for (uint32_t i = 0; i < MAX_D_PER_LANE; ++i) {
        uint32_t d = lane + (i << 2u);
        if (k_valid && d < head_dim) {
            uint32_t off = k * d_model + h * head_dim + d;
            k_reg[i] = K[off];
            v_reg[i] = V[off];
        } else {
            k_reg[i] = 0.0f;
            v_reg[i] = 0.0f;
        }
        dk_acc[i] = 0.0f;
        dv_acc[i] = 0.0f;
    }

    uint32_t min_q = (k_block_start < prefix_len) ? 0u : k_block_start;
    uint32_t q_start_init = (min_q / BQ) * BQ;

    for (uint32_t q_start = q_start_init; q_start < seq_len; q_start += BQ) {
        uint32_t tile_len = min(BQ, seq_len - q_start);
        uint32_t total_elems = tile_len * head_dim;
        for (uint32_t idx = tid; idx < total_elems; idx += TG_SIZE) {
            uint32_t r = idx / head_dim;
            uint32_t d = idx - r * head_dim;
            uint32_t g_off = (q_start + r) * d_model + h * head_dim + d;
            Q_smem[r * HD_BUCKET + d] = Q[g_off];
            dO_smem[r * HD_BUCKET + d] = dO[g_off];
        }
        if (tid < tile_len) {
            L_smem[tid] = L[h * seq_len + q_start + tid];
            D_smem[tid] = D_buf[h * seq_len + q_start + tid];
        }
        __syncthreads();

        for (uint32_t j = 0; j < tile_len; ++j) {
            uint32_t q_base = j * HD_BUCKET;
            float partial_s = 0.0f;
            float partial_dp = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < MAX_D_PER_LANE; ++i) {
                uint32_t d = lane + (i << 2u);
                if (d < head_dim) {
                    partial_s = fmaf(Q_smem[q_base + d], k_reg[i], partial_s);
                    partial_dp = fmaf(dO_smem[q_base + d], v_reg[i], partial_dp);
                }
            }
            float s = subwarp_sum4(partial_s) * inv_sqrt_d;
            float dp = subwarp_sum4(partial_dp);

            uint32_t q_idx = q_start + j;
            if (k_valid && attn_allowed(q_idx, k, prefix_len)) {
                float prob = __expf(s - L_smem[j]);
                float ds = prob * (dp - D_smem[j]) * inv_sqrt_d;
                #pragma unroll
                for (uint32_t i = 0; i < MAX_D_PER_LANE; ++i) {
                    uint32_t d = lane + (i << 2u);
                    if (d < head_dim) {
                        dv_acc[i] = fmaf(prob, dO_smem[q_base + d], dv_acc[i]);
                        dk_acc[i] = fmaf(ds, Q_smem[q_base + d], dk_acc[i]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (k_valid) {
        #pragma unroll
        for (uint32_t i = 0; i < MAX_D_PER_LANE; ++i) {
            uint32_t d = lane + (i << 2u);
            if (d < head_dim) {
                uint32_t off = k * d_model + h * head_dim + d;
                dK[off] = dk_acc[i];
                dV[off] = dv_acc[i];
            }
        }
    }
}

template <uint32_t BR, uint32_t BC, uint32_t HD_BUCKET, uint32_t MAX_D_PER_LANE>
__global__ void k_fa2_bwd_dq(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ dO,
    const float* __restrict__ L,
    const float* __restrict__ D_buf,
    float* __restrict__ dQ,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t prefix_len,
    float inv_sqrt_d
) {
    constexpr uint32_t TG_SIZE = BR * 4u;
    __shared__ float K_smem[BC * HD_BUCKET];
    __shared__ float V_smem[BC * HD_BUCKET];

    uint32_t q_block_start = blockIdx.x * BR;
    uint32_t h = blockIdx.y;
    if (q_block_start >= seq_len || h >= num_heads) return;

    uint32_t tid = threadIdx.x;
    uint32_t row = tid >> 2u;
    uint32_t lane = tid & 3u;
    uint32_t q = q_block_start + row;
    bool q_valid = (q < seq_len);
    uint32_t d_model = num_heads * head_dim;

    float q_reg[MAX_D_PER_LANE];
    float do_reg[MAX_D_PER_LANE];
    float dq_acc[MAX_D_PER_LANE];
    #pragma unroll
    for (uint32_t i = 0; i < MAX_D_PER_LANE; ++i) {
        uint32_t d = lane + (i << 2u);
        if (q_valid && d < head_dim) {
            uint32_t off = q * d_model + h * head_dim + d;
            q_reg[i] = Q[off];
            do_reg[i] = dO[off];
        } else {
            q_reg[i] = 0.0f;
            do_reg[i] = 0.0f;
        }
        dq_acc[i] = 0.0f;
    }

    float l_q = q_valid ? L[h * seq_len + q] : 0.0f;
    float d_q = q_valid ? D_buf[h * seq_len + q] : 0.0f;

    uint32_t q_block_end = min(q_block_start + BR, seq_len) - 1u;
    uint32_t max_k = q_block_end;
    if (prefix_len > 0 && q_block_start < prefix_len) {
        max_k = max(max_k, min(prefix_len, seq_len) - 1u);
    }

    for (uint32_t k_start = 0; k_start <= max_k; k_start += BC) {
        uint32_t tile_len = min(BC, seq_len - k_start);
        uint32_t total_elems = tile_len * head_dim;
        for (uint32_t idx = tid; idx < total_elems; idx += TG_SIZE) {
            uint32_t r = idx / head_dim;
            uint32_t d = idx - r * head_dim;
            uint32_t g_off = (k_start + r) * d_model + h * head_dim + d;
            K_smem[r * HD_BUCKET + d] = K[g_off];
            V_smem[r * HD_BUCKET + d] = V[g_off];
        }
        __syncthreads();

        for (uint32_t j = 0; j < tile_len; ++j) {
            uint32_t k_base = j * HD_BUCKET;
            float partial_s = 0.0f;
            float partial_dp = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < MAX_D_PER_LANE; ++i) {
                uint32_t d = lane + (i << 2u);
                if (d < head_dim) {
                    partial_s = fmaf(q_reg[i], K_smem[k_base + d], partial_s);
                    partial_dp = fmaf(do_reg[i], V_smem[k_base + d], partial_dp);
                }
            }
            float s = subwarp_sum4(partial_s) * inv_sqrt_d;
            float dp = subwarp_sum4(partial_dp);

            if (q_valid && attn_allowed(q, k_start + j, prefix_len)) {
                float prob = __expf(s - l_q);
                float ds = prob * (dp - d_q) * inv_sqrt_d;
                #pragma unroll
                for (uint32_t i = 0; i < MAX_D_PER_LANE; ++i) {
                    uint32_t d = lane + (i << 2u);
                    if (d < head_dim) {
                        dq_acc[i] = fmaf(ds, K_smem[k_base + d], dq_acc[i]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        #pragma unroll
        for (uint32_t i = 0; i < MAX_D_PER_LANE; ++i) {
            uint32_t d = lane + (i << 2u);
            if (d < head_dim) {
                dQ[q * d_model + h * head_dim + d] = dq_acc[i];
            }
        }
    }
}

__global__ void k_swiglu_fwd(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ hidden,
    uint32_t count
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float g = gate[i];
    float s = 1.0f / (1.0f + expf(-g));
    hidden[i] = (g * s) * up[i];
}

__global__ void k_swiglu_bwd(
    const float* __restrict__ dh,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dgate,
    float* __restrict__ dup,
    uint32_t count
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float g = gate[i];
    float u = up[i];
    float d = dh[i];
    float s = 1.0f / (1.0f + expf(-g));
    float silu_g = g * s;
    float dsilu = s * (1.0f + g * (1.0f - s));
    dup[i] = d * silu_g;
    dgate[i] = d * u * dsilu;
}

__global__ void k_cross_entropy_fwd_bwd(
    float* __restrict__ logits,
    const int64_t* __restrict__ targets,
    float* __restrict__ row_losses,
    uint32_t chunk_len,
    uint32_t vocab_size,
    uint32_t chunk_start,
    uint32_t write_dlogits,
    float inv_valid
) {
    uint32_t row = blockIdx.x;
    if (row >= chunk_len) return;
    __shared__ float smem[8];

    uint32_t base = row * vocab_size;
    int64_t target = targets[chunk_start + row];
    if (target < 0) {
        if (threadIdx.x == 0) row_losses[chunk_start + row] = 0.0f;
        if (write_dlogits != 0) {
            for (uint32_t j = threadIdx.x; j < vocab_size; j += blockDim.x) {
                logits[base + j] = 0.0f;
            }
        }
        return;
    }

    float local_max = -INFINITY;
    for (uint32_t j = threadIdx.x; j < vocab_size; j += blockDim.x) {
        local_max = fmaxf(local_max, logits[base + j]);
    }
    float row_max = block_reduce_max_256(local_max, smem);

    float local_sum = 0.0f;
    for (uint32_t j = threadIdx.x; j < vocab_size; j += blockDim.x) {
        local_sum += expf(logits[base + j] - row_max);
    }
    float sum_exp = block_reduce_sum_256(local_sum, smem);

    uint32_t u_target = static_cast<uint32_t>(target);
    if (threadIdx.x == 0) {
        float target_logit = logits[base + u_target];
        row_losses[chunk_start + row] = (logf(sum_exp) + row_max - target_logit) * inv_valid;
    }
    __syncthreads();

    if (write_dlogits != 0) {
        float inv_sum = 1.0f / sum_exp;
        for (uint32_t j = threadIdx.x; j < vocab_size; j += blockDim.x) {
            float prob = expf(logits[base + j] - row_max) * inv_sum;
            if (j == u_target) prob -= 1.0f;
            logits[base + j] = prob * inv_valid;
        }
    }
}

__global__ void k_grad_norm_sq_reduce(
    const float* __restrict__ grad,
    double* __restrict__ partial_sq,
    uint32_t* __restrict__ finite_flag,
    uint32_t count,
    uint32_t out_offset,
    uint32_t num_blocks
) {
    if (blockIdx.x >= num_blocks) return;
    __shared__ double smem[8];

    uint32_t stride = num_blocks * blockDim.x;
    double acc = 0.0;
    bool local_finite = true;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        float v = grad[i];
        float sq_f32 = v * v;
        if (!isfinite(v) || !isfinite(sq_f32)) {
            local_finite = false;
        } else {
            double vd = double(v);
            acc += vd * vd;
        }
    }
    if (!local_finite) {
        atomicExch(finite_flag, 0u);
    }
    double block_sum = block_reduce_sum_f64_256(acc, smem);
    if (threadIdx.x == 0) {
        if (!isfinite(block_sum)) {
            atomicExch(finite_flag, 0u);
        }
        partial_sq[out_offset + blockIdx.x] = block_sum;
    }
}

__global__ void k_adamw_update(
    float* __restrict__ w,
    float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    __half* __restrict__ w_f16,
    uint32_t count,
    float lr,
    float b1,
    float one_minus_b1,
    float b2,
    float one_minus_b2,
    float inv_c1,
    float inv_c2,
    float eps,
    float wd,
    float clip_scale
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float g = grad[i] * clip_scale;
    float mv = fmaf(b1, m[i], one_minus_b1 * g);
    float vv = fmaf(b2, v[i], one_minus_b2 * g * g);
    float wv = w[i];
    float update = (mv * inv_c1) / (sqrtf(vv * inv_c2) + eps) + wd * wv;
    wv -= lr * update;
    w[i] = wv;
    m[i] = mv;
    v[i] = vv;
    grad[i] = 0.0f;
    if (w_f16 != nullptr) {
        w_f16[i] = __float2half(wv);
    }
}

// ============================================================================
// Stage Data Structures
// ============================================================================

struct CudaParamBuf {
    float* w = nullptr;
    float* m = nullptr;
    float* v = nullptr;
    float* grad = nullptr;
    __half* w_f16 = nullptr;
    size_t len = 0;
};

struct CudaLayerParams {
    CudaParamBuf norm1_gamma;
    CudaParamBuf w_q;
    CudaParamBuf w_k;
    CudaParamBuf w_v;
    CudaParamBuf w_out;
    CudaParamBuf norm2_gamma;
    CudaParamBuf w_gate;
    CudaParamBuf w_up;
    CudaParamBuf w_down;
};

struct CudaLayerActCache {
    float* x_in = nullptr;
    float* inv_rms1 = nullptr;
    float* z1 = nullptr;
    float* q_rot = nullptr;
    float* k_rot = nullptr;
    float* v = nullptr;
    float* attn_out = nullptr;
    float* lse = nullptr;
    float* x_mid = nullptr;
    float* inv_rms2 = nullptr;
    float* z2 = nullptr;
    float* gate = nullptr;
    float* up = nullptr;
    float* mlp_hidden = nullptr;
};

struct CudaSlotCache {
    std::vector<CudaLayerActCache> layers;
    uint32_t* d_tokens = nullptr;
    float* d_cos = nullptr;
    float* d_sin = nullptr;
    std::vector<float> h_cos;
    std::vector<float> h_sin;
    uint32_t cached_rope_seq = 0;
    uint32_t cached_rope_grid = UINT32_MAX;
    uint32_t saved_seq_len = 0;
    uint32_t saved_prefix_len = 0;
    uint32_t saved_vlm_grid = 0;
    bool saved_from_tokens = false;
};

int32_t count_valid_targets(const int64_t* targets, uint32_t seq_len, uint32_t vocab_size) {
    int32_t valid = 0;
    for (uint32_t i = 0; i < seq_len; ++i) {
        int64_t t = targets[i];
        if (t == -100) continue;
        if (t < 0 || static_cast<uint64_t>(t) >= static_cast<uint64_t>(vocab_size)) {
            return -1;
        }
        ++valid;
    }
    return valid;
}

} // namespace

struct ZigmaNativeStage {
    ZigmaNativeStageConfig cfg{};
    uint32_t stage_layers = 0;
    uint32_t head_dim = 0;
    uint32_t chunk_tokens = 1;
    uint64_t allocated_bytes = 0;
    int cc_major = 0;
    int cc_minor = 0;
    bool use_tc_amp = false;
    std::string device_summary;

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;

    std::vector<void*> device_allocs;
    std::vector<void*> host_pinned_allocs;

    CudaParamBuf token_embeddings;
    std::vector<CudaLayerParams> layers;
    CudaParamBuf final_norm_gamma;
    CudaParamBuf lm_head;
    std::vector<CudaParamBuf*> all_params;

    std::vector<CudaSlotCache> slots;

    // Device scratch
    float* d_x_a = nullptr;
    float* d_x_b = nullptr;
    float* d_curr = nullptr;
    float* d_attn_out = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_z = nullptr;
    float* d_mlp_hidden = nullptr;
    float* d_gate = nullptr;
    float* d_up = nullptr;
    float* d_fa2_D = nullptr;
    __half* d_f16_a = nullptr;
    __half* d_f16_b = nullptr;

    // Head scratch
    float* d_final_inv_rms = nullptr;
    float* d_final_normed = nullptr;
    float* d_logits_chunk = nullptr;
    float* d_row_losses = nullptr;
    int64_t* d_targets = nullptr;

    // Norm reduction scratch
    double* d_partial_sq = nullptr;
    uint32_t* d_finite_flag = nullptr;
    uint32_t total_norm_blocks = 0;

    // Pinned host staging buffers
    float* h_io_boundary = nullptr;
    float* h_row_losses = nullptr;
    int64_t* h_targets = nullptr;
    uint32_t* h_tokens = nullptr;
    double* h_partial_sq = nullptr;
    uint32_t* h_finite_flag = nullptr;

    ~ZigmaNativeStage() {
        if (stream) {
            cudaStreamSynchronize(stream);
        }
        if (cublas) {
            cublasDestroy(cublas);
        }
        if (stream) {
            cudaStreamDestroy(stream);
        }
        for (void* p : device_allocs) {
            cudaFree(p);
        }
        for (void* p : host_pinned_allocs) {
            cudaFreeHost(p);
        }
    }

    template <typename T>
    T* alloc_dev(size_t count, bool zero_init, char* err_buf, size_t err_cap) {
        size_t bytes = std::max<size_t>(count * sizeof(T), 16);
        void* ptr = nullptr;
        if (!check_cuda(cudaMalloc(&ptr, bytes), err_buf, err_cap, "cudaMalloc")) {
            return nullptr;
        }
        device_allocs.push_back(ptr);
        allocated_bytes += bytes;
        if (zero_init) {
            if (!check_cuda(cudaMemset(ptr, 0, bytes), err_buf, err_cap, "cudaMemset")) {
                return nullptr;
            }
        }
        return static_cast<T*>(ptr);
    }

    template <typename T>
    T* alloc_pinned(size_t count, char* err_buf, size_t err_cap) {
        size_t bytes = std::max<size_t>(count * sizeof(T), 16);
        void* ptr = nullptr;
        if (!check_cuda(cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault), err_buf, err_cap, "cudaHostAlloc")) {
            return nullptr;
        }
        std::memset(ptr, 0, bytes);
        host_pinned_allocs.push_back(ptr);
        return static_cast<T*>(ptr);
    }

    bool alloc_param(CudaParamBuf& p, size_t len, bool alloc_f16, char* err_buf, size_t err_cap) {
        p.len = len;
        if (!(p.w = alloc_dev<float>(len, true, err_buf, err_cap))) return false;
        if (!(p.m = alloc_dev<float>(len, true, err_buf, err_cap))) return false;
        if (!(p.v = alloc_dev<float>(len, true, err_buf, err_cap))) return false;
        if (!(p.grad = alloc_dev<float>(len, true, err_buf, err_cap))) return false;
        if (alloc_f16) {
            if (!(p.w_f16 = alloc_dev<__half>(len, true, err_buf, err_cap))) return false;
        }
        all_params.push_back(&p);
        return true;
    }

    CudaParamBuf* lookup_param(uint32_t kind, uint32_t local_layer) {
        switch (kind) {
            case ZIGMA_PARAM_TOKEN_EMBEDDINGS:
                return cfg.include_embeddings ? &token_embeddings : nullptr;
            case ZIGMA_PARAM_FINAL_NORM_GAMMA:
                return cfg.include_head ? &final_norm_gamma : nullptr;
            case ZIGMA_PARAM_LM_HEAD:
                return cfg.include_head ? &lm_head : nullptr;
            default:
                break;
        }
        if (local_layer >= stage_layers) return nullptr;
        auto& lp = layers[local_layer];
        switch (kind) {
            case ZIGMA_PARAM_NORM1_GAMMA: return &lp.norm1_gamma;
            case ZIGMA_PARAM_ATTN_WQ:     return &lp.w_q;
            case ZIGMA_PARAM_ATTN_WK:     return &lp.w_k;
            case ZIGMA_PARAM_ATTN_WV:     return &lp.w_v;
            case ZIGMA_PARAM_ATTN_WOUT:   return &lp.w_out;
            case ZIGMA_PARAM_NORM2_GAMMA: return &lp.norm2_gamma;
            case ZIGMA_PARAM_MLP_WGATE:   return &lp.w_gate;
            case ZIGMA_PARAM_MLP_WUP:     return &lp.w_up;
            case ZIGMA_PARAM_MLP_WDOWN:   return &lp.w_down;
            default: return nullptr;
        }
    }

    bool ensure_rope_tables(CudaSlotCache& sc, uint32_t seq_len, uint32_t vlm_grid, char* err_buf, size_t err_cap) {
        if (sc.cached_rope_seq == seq_len && sc.cached_rope_grid == vlm_grid) {
            return true;
        }
        uint32_t pairs = head_dim / 2;
        sc.h_cos.resize(size_t(seq_len) * pairs);
        sc.h_sin.resize(size_t(seq_len) * pairs);
        if (vlm_grid > 0) {
            uint32_t clamped_patches = std::min(vlm_grid * vlm_grid, seq_len);
            uint32_t y_pairs = pairs / 2;
            uint32_t x_pairs = pairs - y_pairs;
            for (uint32_t patch_idx = 0; patch_idx < clamped_patches; ++patch_idx) {
                float y_pos = static_cast<float>(patch_idx / vlm_grid);
                float x_pos = static_cast<float>(patch_idx % vlm_grid);
                for (uint32_t p = 0; p < y_pairs; ++p) {
                    float theta = std::pow(cfg.rope_theta, -static_cast<float>(p) / static_cast<float>(pairs));
                    sc.h_cos[patch_idx * pairs + p] = std::cos(y_pos * theta);
                    sc.h_sin[patch_idx * pairs + p] = std::sin(y_pos * theta);
                }
                for (uint32_t p = 0; p < x_pairs; ++p) {
                    float theta = std::pow(cfg.rope_theta, -static_cast<float>(y_pairs + p) / static_cast<float>(pairs));
                    sc.h_cos[patch_idx * pairs + y_pairs + p] = std::cos(x_pos * theta);
                    sc.h_sin[patch_idx * pairs + y_pairs + p] = std::sin(x_pos * theta);
                }
            }
            for (uint32_t t = clamped_patches; t < seq_len; ++t) {
                float pos = static_cast<float>(vlm_grid + (t - clamped_patches));
                for (uint32_t p = 0; p < pairs; ++p) {
                    float theta = std::pow(cfg.rope_theta, -static_cast<float>(p) / static_cast<float>(pairs));
                    sc.h_cos[t * pairs + p] = std::cos(pos * theta);
                    sc.h_sin[t * pairs + p] = std::sin(pos * theta);
                }
            }
        } else {
            for (uint32_t pos = 0; pos < seq_len; ++pos) {
                for (uint32_t p = 0; p < pairs; ++p) {
                    float theta = std::pow(cfg.rope_theta, -static_cast<float>(p) / static_cast<float>(pairs));
                    sc.h_cos[pos * pairs + p] = std::cos(static_cast<float>(pos) * theta);
                    sc.h_sin[pos * pairs + p] = std::sin(static_cast<float>(pos) * theta);
                }
            }
        }
        size_t bytes = size_t(seq_len) * pairs * sizeof(float);
        if (!check_cuda(cudaMemcpyAsync(sc.d_cos, sc.h_cos.data(), bytes, cudaMemcpyHostToDevice, stream), err_buf, err_cap, "copy cos")) return false;
        if (!check_cuda(cudaMemcpyAsync(sc.d_sin, sc.h_sin.data(), bytes, cudaMemcpyHostToDevice, stream), err_buf, err_cap, "copy sin")) return false;
        sc.cached_rope_seq = seq_len;
        sc.cached_rope_grid = vlm_grid;
        return true;
    }

    // Row-major GEMM: C[M, N] = opA(A) @ opB(B) + (beta_one ? C : 0)
    // On Pascal sm_61 (GTX 1070), always runs full-speed FP32 cublasSgemm (~5.5 TFLOPS).
    // On Volta/Turing/Ampere+ (sm_70+) with amp_fp16, runs Tensor Core FP16->FP32 cublasGemmEx.
    bool gemm(
        const float* a, uint32_t a_rows, uint32_t a_cols, bool trans_a,
        const float* b, const __half* b_f16, uint32_t b_rows, uint32_t b_cols, bool trans_b,
        float* c, uint32_t m, uint32_t n, uint32_t k,
        bool beta_one, bool allow_amp,
        char* err_buf, size_t err_cap
    ) {
        float alpha = 1.0f;
        float beta = beta_one ? 1.0f : 0.0f;
        cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;

        if (use_tc_amp && allow_amp && d_f16_a && d_f16_b) {
            uint32_t a_elems = a_rows * a_cols;
            k_cast_f32_to_f16<<<(a_elems + 255u) / 256u, 256, 0, stream>>>(a, d_f16_a, a_elems);
            const __half* eff_b = b_f16;
            if (!eff_b) {
                uint32_t b_elems = b_rows * b_cols;
                k_cast_f32_to_f16<<<(b_elems + 255u) / 256u, 256, 0, stream>>>(b, d_f16_b, b_elems);
                eff_b = d_f16_b;
            }
            cublasStatus_t st = cublasGemmEx(
                cublas,
                op_b, op_a,
                int(n), int(m), int(k),
                &alpha,
                eff_b, CUDA_R_16F, int(b_cols),
                d_f16_a, CUDA_R_16F, int(a_cols),
                &beta,
                c, CUDA_R_32F, int(n),
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            return check_cublas(st, err_buf, err_cap, "cublasGemmEx");
        }

        cublasStatus_t st = cublasSgemm(
            cublas,
            op_b, op_a,
            int(n), int(m), int(k),
            &alpha,
            b, int(b_cols),
            a, int(a_cols),
            &beta,
            c, int(n)
        );
        return check_cublas(st, err_buf, err_cap, "cublasSgemm");
    }

    void launch_fa2_fwd(const float* Q, const float* K, const float* V, float* O, float* L, uint32_t seq_len, uint32_t prefix_len) {
        float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
        if (head_dim <= 64) {
            dim3 grid((seq_len + 31u) / 32u, cfg.num_heads, 1);
            k_fa2_fwd<32u, 32u, 64u, 16u><<<grid, 128, 0, stream>>>(Q, K, V, O, L, seq_len, cfg.num_heads, head_dim, prefix_len, inv_sqrt_d);
        } else if (head_dim <= 128) {
            dim3 grid((seq_len + 31u) / 32u, cfg.num_heads, 1);
            k_fa2_fwd<32u, 16u, 128u, 32u><<<grid, 128, 0, stream>>>(Q, K, V, O, L, seq_len, cfg.num_heads, head_dim, prefix_len, inv_sqrt_d);
        } else {
            dim3 grid((seq_len + 15u) / 16u, cfg.num_heads, 1);
            k_fa2_fwd<16u, 8u, 256u, 64u><<<grid, 64, 0, stream>>>(Q, K, V, O, L, seq_len, cfg.num_heads, head_dim, prefix_len, inv_sqrt_d);
        }
    }

    void launch_fa2_bwd(
        const float* Q, const float* K, const float* V, const float* O, const float* dO,
        const float* L, float* dQ, float* dK, float* dV, uint32_t seq_len, uint32_t prefix_len
    ) {
        float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
        dim3 pre_grid((seq_len + 63u) / 64u, cfg.num_heads, 1);
        k_fa2_bwd_preprocess<<<pre_grid, 64, 0, stream>>>(O, dO, d_fa2_D, seq_len, cfg.num_heads, head_dim);
        if (head_dim <= 64) {
            dim3 grid((seq_len + 31u) / 32u, cfg.num_heads, 1);
            k_fa2_bwd_dkv<32u, 32u, 64u, 16u><<<grid, 128, 0, stream>>>(Q, K, V, dO, L, d_fa2_D, dK, dV, seq_len, cfg.num_heads, head_dim, prefix_len, inv_sqrt_d);
            k_fa2_bwd_dq<32u, 32u, 64u, 16u><<<grid, 128, 0, stream>>>(Q, K, V, dO, L, d_fa2_D, dQ, seq_len, cfg.num_heads, head_dim, prefix_len, inv_sqrt_d);
        } else if (head_dim <= 128) {
            dim3 grid((seq_len + 31u) / 32u, cfg.num_heads, 1);
            k_fa2_bwd_dkv<32u, 16u, 128u, 32u><<<grid, 128, 0, stream>>>(Q, K, V, dO, L, d_fa2_D, dK, dV, seq_len, cfg.num_heads, head_dim, prefix_len, inv_sqrt_d);
            k_fa2_bwd_dq<32u, 16u, 128u, 32u><<<grid, 128, 0, stream>>>(Q, K, V, dO, L, d_fa2_D, dQ, seq_len, cfg.num_heads, head_dim, prefix_len, inv_sqrt_d);
        } else {
            dim3 grid((seq_len + 15u) / 16u, cfg.num_heads, 1);
            k_fa2_bwd_dkv<16u, 8u, 256u, 64u><<<grid, 64, 0, stream>>>(Q, K, V, dO, L, d_fa2_D, dK, dV, seq_len, cfg.num_heads, head_dim, prefix_len, inv_sqrt_d);
            k_fa2_bwd_dq<16u, 8u, 256u, 64u><<<grid, 64, 0, stream>>>(Q, K, V, dO, L, d_fa2_D, dQ, seq_len, cfg.num_heads, head_dim, prefix_len, inv_sqrt_d);
        }
    }

    bool layer_forward(
        uint32_t local_layer, CudaSlotCache& sc, const float* x_in_src, float* x_out_dst,
        uint32_t seq_len, uint32_t prefix_len, char* err_buf, size_t err_cap
    ) {
        auto& lp = layers[local_layer];
        auto& ac = sc.layers[local_layer];
        uint32_t D = cfg.d_model;
        uint32_t F = cfg.d_ff;
        uint32_t td = seq_len * D;
        uint32_t tf = seq_len * F;

        if (x_in_src != ac.x_in) {
            if (!check_cuda(cudaMemcpyAsync(ac.x_in, x_in_src, size_t(td) * sizeof(float), cudaMemcpyDeviceToDevice, stream), err_buf, err_cap, "copy x_in")) {
                return false;
            }
        }

        k_rmsnorm_fwd<<<seq_len, 256, 0, stream>>>(ac.x_in, lp.norm1_gamma.w, ac.z1, ac.inv_rms1, seq_len, D, cfg.rms_norm_eps);

        if (!gemm(ac.z1, seq_len, D, false, lp.w_q.w, lp.w_q.w_f16, D, D, false, ac.q_rot, seq_len, D, D, false, true, err_buf, err_cap)) return false;
        if (!gemm(ac.z1, seq_len, D, false, lp.w_k.w, lp.w_k.w_f16, D, D, false, ac.k_rot, seq_len, D, D, false, true, err_buf, err_cap)) return false;
        if (!gemm(ac.z1, seq_len, D, false, lp.w_v.w, lp.w_v.w_f16, D, D, false, ac.v, seq_len, D, D, false, true, err_buf, err_cap)) return false;

        uint32_t rope_pairs = seq_len * cfg.num_heads * (head_dim / 2);
        uint32_t rope_blocks = (rope_pairs + 255u) / 256u;
        k_rope_apply<<<rope_blocks, 256, 0, stream>>>(ac.q_rot, sc.d_cos, sc.d_sin, seq_len, cfg.num_heads, head_dim, 0);
        k_rope_apply<<<rope_blocks, 256, 0, stream>>>(ac.k_rot, sc.d_cos, sc.d_sin, seq_len, cfg.num_heads, head_dim, 0);

        launch_fa2_fwd(ac.q_rot, ac.k_rot, ac.v, ac.attn_out, ac.lse, seq_len, prefix_len);

        if (!gemm(ac.attn_out, seq_len, D, false, lp.w_out.w, lp.w_out.w_f16, D, D, false, ac.x_mid, seq_len, D, D, false, true, err_buf, err_cap)) return false;
        k_add_inplace_f32<<<(td + 255u) / 256u, 256, 0, stream>>>(ac.x_mid, ac.x_in, td);

        k_rmsnorm_fwd<<<seq_len, 256, 0, stream>>>(ac.x_mid, lp.norm2_gamma.w, ac.z2, ac.inv_rms2, seq_len, D, cfg.rms_norm_eps);

        if (!gemm(ac.z2, seq_len, D, false, lp.w_gate.w, lp.w_gate.w_f16, D, F, false, ac.gate, seq_len, F, D, false, true, err_buf, err_cap)) return false;
        if (!gemm(ac.z2, seq_len, D, false, lp.w_up.w, lp.w_up.w_f16, D, F, false, ac.up, seq_len, F, D, false, true, err_buf, err_cap)) return false;
        k_swiglu_fwd<<<(tf + 255u) / 256u, 256, 0, stream>>>(ac.gate, ac.up, ac.mlp_hidden, tf);

        if (!gemm(ac.mlp_hidden, seq_len, F, false, lp.w_down.w, lp.w_down.w_f16, F, D, false, x_out_dst, seq_len, D, F, false, true, err_buf, err_cap)) return false;
        k_add_inplace_f32<<<(td + 255u) / 256u, 256, 0, stream>>>(x_out_dst, ac.x_mid, td);
        return true;
    }

    bool layer_backward(
        uint32_t local_layer, CudaSlotCache& sc, uint32_t seq_len, uint32_t prefix_len,
        bool compute_param_grads, char* err_buf, size_t err_cap
    ) {
        auto& lp = layers[local_layer];
        auto& ac = sc.layers[local_layer];
        uint32_t D = cfg.d_model;
        uint32_t F = cfg.d_ff;
        uint32_t tf = seq_len * F;
        uint32_t d_groups = (D + 31u) / 32u;

        // MLP backward
        if (!gemm(d_curr, seq_len, D, false, lp.w_down.w, lp.w_down.w_f16, F, D, true, d_mlp_hidden, seq_len, F, D, false, true, err_buf, err_cap)) return false;
        if (compute_param_grads) {
            if (!gemm(ac.mlp_hidden, seq_len, F, true, d_curr, nullptr, seq_len, D, false, lp.w_down.grad, F, D, seq_len, true, true, err_buf, err_cap)) return false;
        }
        k_swiglu_bwd<<<(tf + 255u) / 256u, 256, 0, stream>>>(d_mlp_hidden, ac.gate, ac.up, d_gate, d_up, tf);

        if (!gemm(d_gate, seq_len, F, false, lp.w_gate.w, lp.w_gate.w_f16, D, F, true, d_z, seq_len, D, F, false, true, err_buf, err_cap)) return false;
        if (!gemm(d_up, seq_len, F, false, lp.w_up.w, lp.w_up.w_f16, D, F, true, d_z, seq_len, D, F, true, true, err_buf, err_cap)) return false;
        if (compute_param_grads) {
            if (!gemm(ac.z2, seq_len, D, true, d_gate, nullptr, seq_len, F, false, lp.w_gate.grad, D, F, seq_len, true, true, err_buf, err_cap)) return false;
            if (!gemm(ac.z2, seq_len, D, true, d_up, nullptr, seq_len, F, false, lp.w_up.grad, D, F, seq_len, true, true, err_buf, err_cap)) return false;
        }
        k_rmsnorm_bwd_dx<<<seq_len, 256, 0, stream>>>(d_z, ac.x_mid, lp.norm2_gamma.w, ac.inv_rms2, d_curr, seq_len, D, 1);
        if (compute_param_grads) {
            k_rmsnorm_bwd_dgamma<<<d_groups, 256, 0, stream>>>(d_z, ac.x_mid, ac.inv_rms2, lp.norm2_gamma.grad, seq_len, D);
        }

        // Attention backward
        if (!gemm(d_curr, seq_len, D, false, lp.w_out.w, lp.w_out.w_f16, D, D, true, d_attn_out, seq_len, D, D, false, true, err_buf, err_cap)) return false;
        if (compute_param_grads) {
            if (!gemm(ac.attn_out, seq_len, D, true, d_curr, nullptr, seq_len, D, false, lp.w_out.grad, D, D, seq_len, true, true, err_buf, err_cap)) return false;
        }
        launch_fa2_bwd(ac.q_rot, ac.k_rot, ac.v, ac.attn_out, d_attn_out, ac.lse, d_q, d_k, d_v, seq_len, prefix_len);

        uint32_t rope_pairs = seq_len * cfg.num_heads * (head_dim / 2);
        uint32_t rope_blocks = (rope_pairs + 255u) / 256u;
        k_rope_apply<<<rope_blocks, 256, 0, stream>>>(d_q, sc.d_cos, sc.d_sin, seq_len, cfg.num_heads, head_dim, 1);
        k_rope_apply<<<rope_blocks, 256, 0, stream>>>(d_k, sc.d_cos, sc.d_sin, seq_len, cfg.num_heads, head_dim, 1);

        if (!gemm(d_q, seq_len, D, false, lp.w_q.w, lp.w_q.w_f16, D, D, true, d_z, seq_len, D, D, false, true, err_buf, err_cap)) return false;
        if (!gemm(d_k, seq_len, D, false, lp.w_k.w, lp.w_k.w_f16, D, D, true, d_z, seq_len, D, D, true, true, err_buf, err_cap)) return false;
        if (!gemm(d_v, seq_len, D, false, lp.w_v.w, lp.w_v.w_f16, D, D, true, d_z, seq_len, D, D, true, true, err_buf, err_cap)) return false;
        if (compute_param_grads) {
            if (!gemm(ac.z1, seq_len, D, true, d_q, nullptr, seq_len, D, false, lp.w_q.grad, D, D, seq_len, true, true, err_buf, err_cap)) return false;
            if (!gemm(ac.z1, seq_len, D, true, d_k, nullptr, seq_len, D, false, lp.w_k.grad, D, D, seq_len, true, true, err_buf, err_cap)) return false;
            if (!gemm(ac.z1, seq_len, D, true, d_v, nullptr, seq_len, D, false, lp.w_v.grad, D, D, seq_len, true, true, err_buf, err_cap)) return false;
        }
        k_rmsnorm_bwd_dx<<<seq_len, 256, 0, stream>>>(d_z, ac.x_in, lp.norm1_gamma.w, ac.inv_rms1, d_curr, seq_len, D, 1);
        if (compute_param_grads) {
            k_rmsnorm_bwd_dgamma<<<d_groups, 256, 0, stream>>>(d_z, ac.x_in, ac.inv_rms1, lp.norm1_gamma.grad, seq_len, D);
        }
        return true;
    }

    bool head_loss_and_optional_backward(
        const float* x_last, uint32_t seq_len, float inv_valid,
        bool run_backward, bool compute_param_grads,
        char* err_buf, size_t err_cap
    ) {
        uint32_t D = cfg.d_model;
        uint32_t V = cfg.vocab_size;
        k_rmsnorm_fwd<<<seq_len, 256, 0, stream>>>(x_last, final_norm_gamma.w, d_final_normed, d_final_inv_rms, seq_len, D, cfg.rms_norm_eps);

        for (uint32_t c_start = 0; c_start < seq_len; c_start += chunk_tokens) {
            uint32_t c_len = std::min(chunk_tokens, seq_len - c_start);
            const float* normed_c = d_final_normed + size_t(c_start) * D;
            if (!gemm(normed_c, c_len, D, false, lm_head.w, nullptr, D, V, false, d_logits_chunk, c_len, V, D, false, false, err_buf, err_cap)) {
                return false;
            }
            k_cross_entropy_fwd_bwd<<<c_len, 256, 0, stream>>>(
                d_logits_chunk, d_targets, d_row_losses, c_len, V, c_start, run_backward ? 1u : 0u, inv_valid
            );
            if (run_backward) {
                float* dz_c = d_z + size_t(c_start) * D;
                if (!gemm(d_logits_chunk, c_len, V, false, lm_head.w, nullptr, D, V, true, dz_c, c_len, D, V, false, false, err_buf, err_cap)) {
                    return false;
                }
                if (compute_param_grads) {
                    if (!gemm(normed_c, c_len, D, true, d_logits_chunk, nullptr, c_len, V, false, lm_head.grad, D, V, c_len, true, false, err_buf, err_cap)) {
                        return false;
                    }
                }
            }
        }

        if (run_backward) {
            k_rmsnorm_bwd_dx<<<seq_len, 256, 0, stream>>>(d_z, x_last, final_norm_gamma.w, d_final_inv_rms, d_curr, seq_len, D, 0);
            if (compute_param_grads) {
                uint32_t d_groups = (D + 31u) / 32u;
                k_rmsnorm_bwd_dgamma<<<d_groups, 256, 0, stream>>>(d_z, x_last, d_final_inv_rms, final_norm_gamma.grad, seq_len, D);
            }
        }
        return true;
    }
};

extern "C" {

ZigmaNativeStage* zigma_native_stage_create(
    const ZigmaNativeStageConfig* cfg,
    char* err_buf,
    size_t err_cap
) {
    if (!cfg || cfg->d_model == 0 || cfg->num_heads == 0 ||
        cfg->d_model % cfg->num_heads != 0 || cfg->max_seq_len == 0) {
        set_err(err_buf, err_cap, "Invalid ZigmaNativeStageConfig");
        return nullptr;
    }
    uint32_t head_dim = cfg->d_model / cfg->num_heads;
    if (head_dim == 0 || head_dim > 256 || (head_dim % 2 != 0)) {
        set_err(err_buf, err_cap, "Unsupported head_dim for FlashAttention-2");
        return nullptr;
    }

    int dev_count = 0;
    if (!check_cuda(cudaGetDeviceCount(&dev_count), err_buf, err_cap, "cudaGetDeviceCount") || dev_count <= 0) {
        if (dev_count <= 0) set_err(err_buf, err_cap, "No CUDA GPU found");
        return nullptr;
    }
    if (!check_cuda(cudaSetDevice(0), err_buf, err_cap, "cudaSetDevice")) {
        return nullptr;
    }
    cudaDeviceProp prop{};
    if (!check_cuda(cudaGetDeviceProperties(&prop, 0), err_buf, err_cap, "cudaGetDeviceProperties")) {
        return nullptr;
    }

    auto* s = new ZigmaNativeStage();
    s->cfg = *cfg;
    s->stage_layers = cfg->end_layer > cfg->start_layer ? (cfg->end_layer - cfg->start_layer) : 0;
    s->head_dim = head_dim;
    s->chunk_tokens = static_cast<uint32_t>(
        std::max<size_t>(1, CHUNKED_LOGITS_MAX_ELEMENTS / std::max<uint32_t>(1, cfg->vocab_size))
    );
    s->cc_major = prop.major;
    s->cc_minor = prop.minor;
    // Pascal sm_61 (GTX 1070/1080) throttles native FP16 to 1:64 of FP32; use full-speed SGEMM on < sm_70.
    s->use_tc_amp = (cfg->amp_fp16 != 0) && (prop.major >= 7);
    s->device_summary = std::string(prop.name) + " (sm_" + std::to_string(prop.major) +
                        std::to_string(prop.minor) + ", Native CUDA + cuBLAS " +
                        (s->use_tc_amp ? "TensorCore FP16" : "SGEMM FP32") + " + FA2)";

    auto init_all = [&]() -> bool {
        if (!check_cuda(cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking), err_buf, err_cap, "cudaStreamCreate")) return false;
        if (!check_cublas(cublasCreate(&s->cublas), err_buf, err_cap, "cublasCreate")) return false;
        if (!check_cublas(cublasSetStream(s->cublas, s->stream), err_buf, err_cap, "cublasSetStream")) return false;
        if (!check_cublas(cublasSetMathMode(s->cublas, s->use_tc_amp ? CUBLAS_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH), err_buf, err_cap, "cublasSetMathMode")) return false;

        size_t D = cfg->d_model;
        size_t F = cfg->d_ff;
        size_t V = cfg->vocab_size;
        size_t T = cfg->max_seq_len;
        size_t H = cfg->num_heads;

        if (cfg->include_embeddings) {
            if (!s->alloc_param(s->token_embeddings, V * D, false, err_buf, err_cap)) return false;
        }
        s->layers.resize(s->stage_layers);
        for (uint32_t l = 0; l < s->stage_layers; ++l) {
            auto& lp = s->layers[l];
            if (!s->alloc_param(lp.norm1_gamma, D, false, err_buf, err_cap)) return false;
            if (!s->alloc_param(lp.w_q, D * D, s->use_tc_amp, err_buf, err_cap)) return false;
            if (!s->alloc_param(lp.w_k, D * D, s->use_tc_amp, err_buf, err_cap)) return false;
            if (!s->alloc_param(lp.w_v, D * D, s->use_tc_amp, err_buf, err_cap)) return false;
            if (!s->alloc_param(lp.w_out, D * D, s->use_tc_amp, err_buf, err_cap)) return false;
            if (!s->alloc_param(lp.norm2_gamma, D, false, err_buf, err_cap)) return false;
            if (!s->alloc_param(lp.w_gate, D * F, s->use_tc_amp, err_buf, err_cap)) return false;
            if (!s->alloc_param(lp.w_up, D * F, s->use_tc_amp, err_buf, err_cap)) return false;
            if (!s->alloc_param(lp.w_down, F * D, s->use_tc_amp, err_buf, err_cap)) return false;
        }
        if (cfg->include_head) {
            if (!s->alloc_param(s->final_norm_gamma, D, false, err_buf, err_cap)) return false;
            if (!s->alloc_param(s->lm_head, D * V, false, err_buf, err_cap)) return false;
        }

        uint32_t num_slots = std::max<uint32_t>(1, cfg->max_in_flight);
        s->slots.resize(num_slots);
        for (uint32_t sl = 0; sl < num_slots; ++sl) {
            auto& sc = s->slots[sl];
            if (!(sc.d_tokens = s->alloc_dev<uint32_t>(T, false, err_buf, err_cap))) return false;
            if (!(sc.d_cos = s->alloc_dev<float>(T * (head_dim / 2), false, err_buf, err_cap))) return false;
            if (!(sc.d_sin = s->alloc_dev<float>(T * (head_dim / 2), false, err_buf, err_cap))) return false;
            sc.layers.resize(s->stage_layers);
            for (uint32_t l = 0; l < s->stage_layers; ++l) {
                auto& ac = sc.layers[l];
                if (!(ac.x_in = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
                if (!(ac.inv_rms1 = s->alloc_dev<float>(T, false, err_buf, err_cap))) return false;
                if (!(ac.z1 = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
                if (!(ac.q_rot = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
                if (!(ac.k_rot = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
                if (!(ac.v = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
                if (!(ac.attn_out = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
                if (!(ac.lse = s->alloc_dev<float>(H * T, false, err_buf, err_cap))) return false;
                if (!(ac.x_mid = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
                if (!(ac.inv_rms2 = s->alloc_dev<float>(T, false, err_buf, err_cap))) return false;
                if (!(ac.z2 = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
                if (!(ac.gate = s->alloc_dev<float>(T * F, false, err_buf, err_cap))) return false;
                if (!(ac.up = s->alloc_dev<float>(T * F, false, err_buf, err_cap))) return false;
                if (!(ac.mlp_hidden = s->alloc_dev<float>(T * F, false, err_buf, err_cap))) return false;
            }
        }

        if (!(s->d_x_a = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
        if (!(s->d_x_b = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
        if (!(s->d_curr = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
        if (!(s->d_attn_out = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
        if (!(s->d_q = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
        if (!(s->d_k = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
        if (!(s->d_v = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
        if (!(s->d_z = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
        if (!(s->d_mlp_hidden = s->alloc_dev<float>(T * F, false, err_buf, err_cap))) return false;
        if (!(s->d_gate = s->alloc_dev<float>(T * F, false, err_buf, err_cap))) return false;
        if (!(s->d_up = s->alloc_dev<float>(T * F, false, err_buf, err_cap))) return false;
        if (!(s->d_fa2_D = s->alloc_dev<float>(H * T, false, err_buf, err_cap))) return false;

        if (s->use_tc_amp) {
            size_t max_act = std::max(T * D, T * F);
            if (!(s->d_f16_a = s->alloc_dev<__half>(max_act, false, err_buf, err_cap))) return false;
            if (!(s->d_f16_b = s->alloc_dev<__half>(max_act, false, err_buf, err_cap))) return false;
        }

        if (cfg->include_head) {
            if (!(s->d_final_inv_rms = s->alloc_dev<float>(T, false, err_buf, err_cap))) return false;
            if (!(s->d_final_normed = s->alloc_dev<float>(T * D, false, err_buf, err_cap))) return false;
            size_t chunk_elems = std::min<size_t>(T, s->chunk_tokens) * V;
            if (!(s->d_logits_chunk = s->alloc_dev<float>(chunk_elems, false, err_buf, err_cap))) return false;
            if (!(s->d_row_losses = s->alloc_dev<float>(T, false, err_buf, err_cap))) return false;
            if (!(s->d_targets = s->alloc_dev<int64_t>(T, false, err_buf, err_cap))) return false;
            if (!(s->h_row_losses = s->alloc_pinned<float>(T, err_buf, err_cap))) return false;
            if (!(s->h_targets = s->alloc_pinned<int64_t>(T, err_buf, err_cap))) return false;
        }

        if (!(s->h_io_boundary = s->alloc_pinned<float>(T * D, err_buf, err_cap))) return false;
        if (!(s->h_tokens = s->alloc_pinned<uint32_t>(T, err_buf, err_cap))) return false;

        uint32_t total_blocks = 0;
        for (const auto* param : s->all_params) {
            uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((param->len + 255) / 256, 512));
            total_blocks += std::max<uint32_t>(1, blocks);
        }
        s->total_norm_blocks = std::max<uint32_t>(1, total_blocks);
        if (!(s->d_partial_sq = s->alloc_dev<double>(s->total_norm_blocks, false, err_buf, err_cap))) return false;
        if (!(s->d_finite_flag = s->alloc_dev<uint32_t>(1, false, err_buf, err_cap))) return false;
        if (!(s->h_partial_sq = s->alloc_pinned<double>(s->total_norm_blocks, err_buf, err_cap))) return false;
        if (!(s->h_finite_flag = s->alloc_pinned<uint32_t>(1, err_buf, err_cap))) return false;

        return true;
    };

    if (!init_all()) {
        delete s;
        return nullptr;
    }
    return s;
}

void zigma_native_stage_destroy(ZigmaNativeStage* stage) {
    delete stage;
}

int32_t zigma_native_stage_device_info(
    const ZigmaNativeStage* stage,
    char* out_buf,
    size_t out_cap
) {
    if (!stage || !out_buf || out_cap == 0) return -1;
    set_err(out_buf, out_cap, stage->device_summary);
    return 0;
}

uint64_t zigma_native_stage_allocated_bytes(const ZigmaNativeStage* stage) {
    return stage ? stage->allocated_bytes : 0;
}

int32_t zigma_native_stage_upload_param(
    ZigmaNativeStage* stage,
    uint32_t kind,
    uint32_t local_layer_idx,
    uint32_t slot,
    const float* data,
    size_t len,
    char* err_buf,
    size_t err_cap
) {
    if (!stage || !data) {
        set_err(err_buf, err_cap, "Null pointer in upload_param");
        return -1;
    }
    CudaParamBuf* p = stage->lookup_param(kind, local_layer_idx);
    if (!p || p->len != len) {
        set_err(err_buf, err_cap, "Invalid parameter in upload_param");
        return -1;
    }
    float* dst = nullptr;
    switch (slot) {
        case ZIGMA_SLOT_WEIGHT: dst = p->w; break;
        case ZIGMA_SLOT_OPT_M:  dst = p->m; break;
        case ZIGMA_SLOT_OPT_V:  dst = p->v; break;
        case ZIGMA_SLOT_GRAD:   dst = p->grad; break;
        default:
            set_err(err_buf, err_cap, "Invalid parameter slot");
            return -1;
    }
    if (!check_cuda(cudaMemcpyAsync(dst, data, len * sizeof(float), cudaMemcpyHostToDevice, stage->stream), err_buf, err_cap, "upload_param")) {
        return -1;
    }
    if (slot == ZIGMA_SLOT_WEIGHT && p->w_f16 != nullptr) {
        uint32_t count = static_cast<uint32_t>(len);
        k_cast_f32_to_f16<<<(count + 255u) / 256u, 256, 0, stage->stream>>>(p->w, p->w_f16, count);
    }
    return check_cuda(cudaStreamSynchronize(stage->stream), err_buf, err_cap, "upload_param sync") ? 0 : -1;
}

int32_t zigma_native_stage_download_param(
    const ZigmaNativeStage* stage,
    uint32_t kind,
    uint32_t local_layer_idx,
    uint32_t slot,
    float* out_data,
    size_t len,
    char* err_buf,
    size_t err_cap
) {
    if (!stage || !out_data) {
        set_err(err_buf, err_cap, "Null pointer in download_param");
        return -1;
    }
    auto* mut_stage = const_cast<ZigmaNativeStage*>(stage);
    CudaParamBuf* p = mut_stage->lookup_param(kind, local_layer_idx);
    if (!p || p->len != len) {
        set_err(err_buf, err_cap, "Invalid parameter in download_param");
        return -1;
    }
    const float* src = nullptr;
    switch (slot) {
        case ZIGMA_SLOT_WEIGHT: src = p->w; break;
        case ZIGMA_SLOT_OPT_M:  src = p->m; break;
        case ZIGMA_SLOT_OPT_V:  src = p->v; break;
        case ZIGMA_SLOT_GRAD:   src = p->grad; break;
        default:
            set_err(err_buf, err_cap, "Invalid parameter slot");
            return -1;
    }
    if (!check_cuda(cudaMemcpyAsync(out_data, src, len * sizeof(float), cudaMemcpyDeviceToHost, mut_stage->stream), err_buf, err_cap, "download_param")) {
        return -1;
    }
    return check_cuda(cudaStreamSynchronize(mut_stage->stream), err_buf, err_cap, "download_param sync") ? 0 : -1;
}

static int32_t run_stage1_forward_cuda(
    ZigmaNativeStage* stage,
    uint32_t cache_slot,
    const uint32_t* tokens,
    const float* embeddings,
    uint32_t seq_len,
    uint32_t prefix_len,
    uint32_t vlm_grid,
    float* out_boundary,
    char* err_buf,
    size_t err_cap
) {
    if (!stage || !out_boundary || seq_len == 0 || seq_len > stage->cfg.max_seq_len ||
        cache_slot >= stage->slots.size()) {
        set_err(err_buf, err_cap, "Invalid arguments to CUDA Stage-1 forward");
        return -1;
    }
    auto& sc = stage->slots[cache_slot];
    if (!stage->ensure_rope_tables(sc, seq_len, vlm_grid, err_buf, err_cap)) return -1;
    sc.saved_seq_len = seq_len;
    sc.saved_prefix_len = prefix_len;
    sc.saved_vlm_grid = vlm_grid;
    sc.saved_from_tokens = (tokens != nullptr);

    size_t td_bytes = size_t(seq_len) * stage->cfg.d_model * sizeof(float);
    float* cur_x = stage->d_x_a;
    float* next_x = stage->d_x_b;
    if (tokens) {
        if (!stage->cfg.include_embeddings) {
            set_err(err_buf, err_cap, "Stage does not own token_embeddings");
            return -1;
        }
        std::memcpy(stage->h_tokens, tokens, size_t(seq_len) * sizeof(uint32_t));
        if (!check_cuda(cudaMemcpyAsync(sc.d_tokens, stage->h_tokens, size_t(seq_len) * sizeof(uint32_t), cudaMemcpyHostToDevice, stage->stream), err_buf, err_cap, "copy tokens")) return -1;
        uint32_t total = seq_len * stage->cfg.d_model;
        k_embed_fwd<<<(total + 255u) / 256u, 256, 0, stage->stream>>>(sc.d_tokens, stage->token_embeddings.w, cur_x, seq_len, stage->cfg.d_model);
    } else if (embeddings) {
        std::memcpy(stage->h_io_boundary, embeddings, td_bytes);
        if (!check_cuda(cudaMemcpyAsync(cur_x, stage->h_io_boundary, td_bytes, cudaMemcpyHostToDevice, stage->stream), err_buf, err_cap, "copy embeddings")) return -1;
    } else {
        set_err(err_buf, err_cap, "Missing tokens or embeddings");
        return -1;
    }

    for (uint32_t l = 0; l < stage->stage_layers; ++l) {
        if (!stage->layer_forward(l, sc, cur_x, next_x, seq_len, prefix_len, err_buf, err_cap)) return -1;
        std::swap(cur_x, next_x);
    }

    if (!check_cuda(cudaMemcpyAsync(stage->h_io_boundary, cur_x, td_bytes, cudaMemcpyDeviceToHost, stage->stream), err_buf, err_cap, "copy boundary")) return -1;
    if (!check_cuda(cudaStreamSynchronize(stage->stream), err_buf, err_cap, "stage1_forward sync")) return -1;
    std::memcpy(out_boundary, stage->h_io_boundary, td_bytes);
    return 0;
}

int32_t zigma_native_stage_forward_tokens(
    ZigmaNativeStage* stage, uint32_t cache_slot, const uint32_t* tokens,
    uint32_t seq_len, uint32_t prefix_len, uint32_t vlm_grid,
    float* out_boundary, char* err_buf, size_t err_cap
) {
    return run_stage1_forward_cuda(stage, cache_slot, tokens, nullptr, seq_len, prefix_len, vlm_grid, out_boundary, err_buf, err_cap);
}

int32_t zigma_native_stage_forward_embeddings(
    ZigmaNativeStage* stage, uint32_t cache_slot, const float* input_embeddings,
    uint32_t seq_len, uint32_t prefix_len, uint32_t vlm_grid,
    float* out_boundary, char* err_buf, size_t err_cap
) {
    return run_stage1_forward_cuda(stage, cache_slot, nullptr, input_embeddings, seq_len, prefix_len, vlm_grid, out_boundary, err_buf, err_cap);
}

int32_t zigma_native_stage_backward_from_boundary(
    ZigmaNativeStage* stage, uint32_t cache_slot, const float* grad_output,
    uint32_t seq_len, uint8_t compute_param_grads, float* out_grad_input,
    char* err_buf, size_t err_cap
) {
    if (!stage || !grad_output || cache_slot >= stage->slots.size()) {
        set_err(err_buf, err_cap, "Invalid arguments to CUDA Stage-1 backward");
        return -1;
    }
    auto& sc = stage->slots[cache_slot];
    if (sc.saved_seq_len != seq_len || seq_len == 0) {
        set_err(err_buf, err_cap, "Stage-1 cache slot seq_len mismatch");
        return -1;
    }
    size_t td_bytes = size_t(seq_len) * stage->cfg.d_model * sizeof(float);
    std::memcpy(stage->h_io_boundary, grad_output, td_bytes);
    if (!check_cuda(cudaMemcpyAsync(stage->d_curr, stage->h_io_boundary, td_bytes, cudaMemcpyHostToDevice, stage->stream), err_buf, err_cap, "copy grad_output")) return -1;

    for (uint32_t l = stage->stage_layers; l-- > 0;) {
        if (!stage->layer_backward(l, sc, seq_len, sc.saved_prefix_len, compute_param_grads != 0, err_buf, err_cap)) return -1;
    }
    if (sc.saved_from_tokens && compute_param_grads != 0 && stage->cfg.include_embeddings) {
        uint32_t total = seq_len * stage->cfg.d_model;
        k_embed_bwd<<<(total + 255u) / 256u, 256, 0, stage->stream>>>(sc.d_tokens, stage->d_curr, stage->token_embeddings.grad, seq_len, stage->cfg.d_model);
    }
    if (out_grad_input != nullptr) {
        if (!check_cuda(cudaMemcpyAsync(stage->h_io_boundary, stage->d_curr, td_bytes, cudaMemcpyDeviceToHost, stage->stream), err_buf, err_cap, "copy grad_input")) return -1;
    }
    if (!check_cuda(cudaStreamSynchronize(stage->stream), err_buf, err_cap, "stage1_backward sync")) return -1;
    if (out_grad_input != nullptr) {
        std::memcpy(out_grad_input, stage->h_io_boundary, td_bytes);
    }
    return 0;
}

int32_t zigma_native_stage_forward_backward_stage2(
    ZigmaNativeStage* stage, const float* input_activations, const int64_t* masked_targets,
    uint32_t seq_len, uint32_t prefix_len, uint32_t vlm_grid, uint8_t compute_param_grads,
    float* out_loss, float* out_grad_input, char* err_buf, size_t err_cap
) {
    if (!stage || !stage->cfg.include_head || !input_activations || !masked_targets ||
        !out_loss || !out_grad_input || seq_len == 0 || seq_len > stage->cfg.max_seq_len) {
        set_err(err_buf, err_cap, "Invalid arguments to CUDA Stage-2");
        return -1;
    }
    int32_t valid = count_valid_targets(masked_targets, seq_len, stage->cfg.vocab_size);
    if (valid <= 0) {
        set_err(err_buf, err_cap, "Invalid or all-masked targets");
        return -1;
    }
    float inv_valid = 1.0f / static_cast<float>(valid);

    auto& sc = stage->slots[0];
    if (!stage->ensure_rope_tables(sc, seq_len, vlm_grid, err_buf, err_cap)) return -1;

    size_t td_bytes = size_t(seq_len) * stage->cfg.d_model * sizeof(float);
    std::memcpy(stage->h_io_boundary, input_activations, td_bytes);
    std::memcpy(stage->h_targets, masked_targets, size_t(seq_len) * sizeof(int64_t));

    float* cur_x = stage->d_x_a;
    float* next_x = stage->d_x_b;
    if (!check_cuda(cudaMemcpyAsync(cur_x, stage->h_io_boundary, td_bytes, cudaMemcpyHostToDevice, stage->stream), err_buf, err_cap, "copy s2 in")) return -1;
    if (!check_cuda(cudaMemcpyAsync(stage->d_targets, stage->h_targets, size_t(seq_len) * sizeof(int64_t), cudaMemcpyHostToDevice, stage->stream), err_buf, err_cap, "copy targets")) return -1;

    for (uint32_t l = 0; l < stage->stage_layers; ++l) {
        if (!stage->layer_forward(l, sc, cur_x, next_x, seq_len, prefix_len, err_buf, err_cap)) return -1;
        std::swap(cur_x, next_x);
    }
    if (!stage->head_loss_and_optional_backward(cur_x, seq_len, inv_valid, true, compute_param_grads != 0, err_buf, err_cap)) return -1;
    for (uint32_t l = stage->stage_layers; l-- > 0;) {
        if (!stage->layer_backward(l, sc, seq_len, prefix_len, compute_param_grads != 0, err_buf, err_cap)) return -1;
    }

    if (!check_cuda(cudaMemcpyAsync(stage->h_row_losses, stage->d_row_losses, size_t(seq_len) * sizeof(float), cudaMemcpyDeviceToHost, stage->stream), err_buf, err_cap, "copy losses")) return -1;
    if (!check_cuda(cudaMemcpyAsync(stage->h_io_boundary, stage->d_curr, td_bytes, cudaMemcpyDeviceToHost, stage->stream), err_buf, err_cap, "copy grad_in")) return -1;
    if (!check_cuda(cudaStreamSynchronize(stage->stream), err_buf, err_cap, "stage2 sync")) return -1;

    double total_loss = 0.0;
    for (uint32_t i = 0; i < seq_len; ++i) total_loss += double(stage->h_row_losses[i]);
    *out_loss = static_cast<float>(total_loss);
    std::memcpy(out_grad_input, stage->h_io_boundary, td_bytes);
    return 0;
}

int32_t zigma_native_stage_forward_backward_full_tokens(
    ZigmaNativeStage* stage, const uint32_t* tokens, const int64_t* masked_targets,
    uint32_t seq_len, uint32_t prefix_len, uint32_t vlm_grid, uint8_t compute_param_grads,
    float* out_loss, char* err_buf, size_t err_cap
) {
    if (!stage || !stage->cfg.include_embeddings || !stage->cfg.include_head ||
        !tokens || !masked_targets || !out_loss || seq_len == 0 || seq_len > stage->cfg.max_seq_len) {
        set_err(err_buf, err_cap, "Invalid arguments to CUDA full-token step");
        return -1;
    }
    int32_t valid = count_valid_targets(masked_targets, seq_len, stage->cfg.vocab_size);
    if (valid <= 0) {
        set_err(err_buf, err_cap, "Invalid or all-masked targets");
        return -1;
    }
    float inv_valid = 1.0f / static_cast<float>(valid);

    auto& sc = stage->slots[0];
    if (!stage->ensure_rope_tables(sc, seq_len, vlm_grid, err_buf, err_cap)) return -1;

    std::memcpy(stage->h_tokens, tokens, size_t(seq_len) * sizeof(uint32_t));
    std::memcpy(stage->h_targets, masked_targets, size_t(seq_len) * sizeof(int64_t));
    if (!check_cuda(cudaMemcpyAsync(sc.d_tokens, stage->h_tokens, size_t(seq_len) * sizeof(uint32_t), cudaMemcpyHostToDevice, stage->stream), err_buf, err_cap, "copy tokens")) return -1;
    if (!check_cuda(cudaMemcpyAsync(stage->d_targets, stage->h_targets, size_t(seq_len) * sizeof(int64_t), cudaMemcpyHostToDevice, stage->stream), err_buf, err_cap, "copy targets")) return -1;

    float* cur_x = stage->d_x_a;
    float* next_x = stage->d_x_b;
    uint32_t total = seq_len * stage->cfg.d_model;
    k_embed_fwd<<<(total + 255u) / 256u, 256, 0, stage->stream>>>(sc.d_tokens, stage->token_embeddings.w, cur_x, seq_len, stage->cfg.d_model);

    for (uint32_t l = 0; l < stage->stage_layers; ++l) {
        if (!stage->layer_forward(l, sc, cur_x, next_x, seq_len, prefix_len, err_buf, err_cap)) return -1;
        std::swap(cur_x, next_x);
    }
    if (!stage->head_loss_and_optional_backward(cur_x, seq_len, inv_valid, true, compute_param_grads != 0, err_buf, err_cap)) return -1;
    for (uint32_t l = stage->stage_layers; l-- > 0;) {
        if (!stage->layer_backward(l, sc, seq_len, prefix_len, compute_param_grads != 0, err_buf, err_cap)) return -1;
    }
    if (compute_param_grads != 0) {
        k_embed_bwd<<<(total + 255u) / 256u, 256, 0, stage->stream>>>(sc.d_tokens, stage->d_curr, stage->token_embeddings.grad, seq_len, stage->cfg.d_model);
    }

    if (!check_cuda(cudaMemcpyAsync(stage->h_row_losses, stage->d_row_losses, size_t(seq_len) * sizeof(float), cudaMemcpyDeviceToHost, stage->stream), err_buf, err_cap, "copy losses")) return -1;
    if (!check_cuda(cudaStreamSynchronize(stage->stream), err_buf, err_cap, "full_tokens sync")) return -1;

    double total_loss = 0.0;
    for (uint32_t i = 0; i < seq_len; ++i) total_loss += double(stage->h_row_losses[i]);
    *out_loss = static_cast<float>(total_loss);
    return 0;
}

int32_t zigma_native_stage_eval_stage1_tokens(
    ZigmaNativeStage* stage, const uint32_t* tokens, uint32_t seq_len,
    float* out_boundary, char* err_buf, size_t err_cap
) {
    return run_stage1_forward_cuda(stage, 0, tokens, nullptr, seq_len, 0, 0, out_boundary, err_buf, err_cap);
}

int32_t zigma_native_stage_eval_stage2_loss(
    ZigmaNativeStage* stage, const float* input_activations, const int64_t* masked_targets,
    uint32_t seq_len, uint32_t prefix_len, uint32_t vlm_grid,
    float* out_loss, char* err_buf, size_t err_cap
) {
    if (!stage || !stage->cfg.include_head || !input_activations || !masked_targets ||
        !out_loss || seq_len == 0 || seq_len > stage->cfg.max_seq_len) {
        set_err(err_buf, err_cap, "Invalid arguments to CUDA Stage-2 eval");
        return -1;
    }
    int32_t valid = count_valid_targets(masked_targets, seq_len, stage->cfg.vocab_size);
    if (valid <= 0) {
        set_err(err_buf, err_cap, "Invalid or all-masked targets");
        return -1;
    }
    float inv_valid = 1.0f / static_cast<float>(valid);
    auto& sc = stage->slots[0];
    if (!stage->ensure_rope_tables(sc, seq_len, vlm_grid, err_buf, err_cap)) return -1;

    size_t td_bytes = size_t(seq_len) * stage->cfg.d_model * sizeof(float);
    std::memcpy(stage->h_io_boundary, input_activations, td_bytes);
    std::memcpy(stage->h_targets, masked_targets, size_t(seq_len) * sizeof(int64_t));

    float* cur_x = stage->d_x_a;
    float* next_x = stage->d_x_b;
    if (!check_cuda(cudaMemcpyAsync(cur_x, stage->h_io_boundary, td_bytes, cudaMemcpyHostToDevice, stage->stream), err_buf, err_cap, "copy eval in")) return -1;
    if (!check_cuda(cudaMemcpyAsync(stage->d_targets, stage->h_targets, size_t(seq_len) * sizeof(int64_t), cudaMemcpyHostToDevice, stage->stream), err_buf, err_cap, "copy targets")) return -1;

    for (uint32_t l = 0; l < stage->stage_layers; ++l) {
        if (!stage->layer_forward(l, sc, cur_x, next_x, seq_len, prefix_len, err_buf, err_cap)) return -1;
        std::swap(cur_x, next_x);
    }
    if (!stage->head_loss_and_optional_backward(cur_x, seq_len, inv_valid, false, false, err_buf, err_cap)) return -1;
    if (!check_cuda(cudaMemcpyAsync(stage->h_row_losses, stage->d_row_losses, size_t(seq_len) * sizeof(float), cudaMemcpyDeviceToHost, stage->stream), err_buf, err_cap, "copy losses")) return -1;
    if (!check_cuda(cudaStreamSynchronize(stage->stream), err_buf, err_cap, "eval sync")) return -1;

    double total_loss = 0.0;
    for (uint32_t i = 0; i < seq_len; ++i) total_loss += double(stage->h_row_losses[i]);
    *out_loss = static_cast<float>(total_loss);
    return 0;
}

int32_t zigma_native_stage_average_gradients(
    ZigmaNativeStage* stage, float divisor, char* err_buf, size_t err_cap
) {
    if (!stage || !std::isfinite(divisor) || divisor <= 0.0f) {
        set_err(err_buf, err_cap, "Invalid divisor");
        return -1;
    }
    float scale = 1.0f / divisor;
    for (const auto* param : stage->all_params) {
        uint32_t count = static_cast<uint32_t>(param->len);
        k_scale_inplace_f32<<<(count + 255u) / 256u, 256, 0, stage->stream>>>(param->grad, scale, count);
    }
    return check_cuda(cudaStreamSynchronize(stage->stream), err_buf, err_cap, "average_gradients sync") ? 0 : -1;
}

int32_t zigma_native_stage_grad_norm_sq_checked(
    ZigmaNativeStage* stage, uint8_t* out_is_finite, double* out_norm_sq,
    char* err_buf, size_t err_cap
) {
    if (!stage || !out_is_finite || !out_norm_sq) {
        set_err(err_buf, err_cap, "Null pointer in grad_norm_sq_checked");
        return -1;
    }
    *stage->h_finite_flag = 1u;
    if (!check_cuda(cudaMemcpyAsync(stage->d_finite_flag, stage->h_finite_flag, sizeof(uint32_t), cudaMemcpyHostToDevice, stage->stream), err_buf, err_cap, "init finite_flag")) return -1;

    uint32_t offset = 0;
    for (const auto* param : stage->all_params) {
        uint32_t count = static_cast<uint32_t>(param->len);
        uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((param->len + 255) / 256, 512));
        blocks = std::max<uint32_t>(1, blocks);
        k_grad_norm_sq_reduce<<<blocks, 256, 0, stage->stream>>>(
            param->grad, stage->d_partial_sq, stage->d_finite_flag, count, offset, blocks
        );
        offset += blocks;
    }

    if (!check_cuda(cudaMemcpyAsync(stage->h_finite_flag, stage->d_finite_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost, stage->stream), err_buf, err_cap, "copy finite_flag")) return -1;
    if (!check_cuda(cudaMemcpyAsync(stage->h_partial_sq, stage->d_partial_sq, size_t(offset) * sizeof(double), cudaMemcpyDeviceToHost, stage->stream), err_buf, err_cap, "copy partial_sq")) return -1;
    if (!check_cuda(cudaStreamSynchronize(stage->stream), err_buf, err_cap, "grad_norm sync")) return -1;

    if (*stage->h_finite_flag == 0u) {
        *out_is_finite = 0;
        *out_norm_sq = std::numeric_limits<double>::quiet_NaN();
        return 0;
    }
    double total = 0.0;
    for (uint32_t i = 0; i < offset; ++i) {
        double v = stage->h_partial_sq[i];
        if (!std::isfinite(v)) {
            *out_is_finite = 0;
            *out_norm_sq = std::numeric_limits<double>::quiet_NaN();
            return 0;
        }
        total += v;
    }
    *out_is_finite = std::isfinite(total) ? 1 : 0;
    *out_norm_sq = std::isfinite(total) ? total : std::numeric_limits<double>::quiet_NaN();
    return 0;
}

int32_t zigma_native_stage_clear_gradients(
    ZigmaNativeStage* stage, char* err_buf, size_t err_cap
) {
    if (!stage) {
        set_err(err_buf, err_cap, "Null stage in clear_gradients");
        return -1;
    }
    for (const auto* param : stage->all_params) {
        if (!check_cuda(cudaMemsetAsync(param->grad, 0, param->len * sizeof(float), stage->stream), err_buf, err_cap, "clear_gradients")) {
            return -1;
        }
    }
    return check_cuda(cudaStreamSynchronize(stage->stream), err_buf, err_cap, "clear_gradients sync") ? 0 : -1;
}

int32_t zigma_native_stage_adamw_step(
    ZigmaNativeStage* stage, const ZigmaNativeAdamWConfig* cfg, char* err_buf, size_t err_cap
) {
    if (!stage || !cfg) {
        set_err(err_buf, err_cap, "Null argument in adamw_step");
        return -1;
    }
    float b1 = cfg->beta1;
    float b2 = cfg->beta2;
    float inv_c1 = 1.0f / (1.0f - std::pow(b1, static_cast<float>(cfg->step + 1)));
    float inv_c2 = 1.0f / (1.0f - std::pow(b2, static_cast<float>(cfg->step + 1)));

    for (const auto* param : stage->all_params) {
        uint32_t count = static_cast<uint32_t>(param->len);
        k_adamw_update<<<(count + 255u) / 256u, 256, 0, stage->stream>>>(
            param->w, param->grad, param->m, param->v, param->w_f16,
            count, cfg->learning_rate, b1, 1.0f - b1, b2, 1.0f - b2,
            inv_c1, inv_c2, cfg->eps, cfg->weight_decay, cfg->clip_scale
        );
    }
    return check_cuda(cudaStreamSynchronize(stage->stream), err_buf, err_cap, "adamw_step sync") ? 0 : -1;
}

} // extern "C"
