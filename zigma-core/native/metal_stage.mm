#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "native_stage.h"
#include "metal_kernels_embedded.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr size_t CHUNKED_LOGITS_MAX_ELEMENTS = 16u * 1024u * 1024u;

struct EmbedParams {
    uint32_t seq_len;
    uint32_t d_model;
};

struct RmsNormParams {
    uint32_t seq_len;
    uint32_t d_model;
    float eps;
    uint32_t add_to_dx;
};

struct QkvRopeParams {
    uint32_t total_rows;
    uint32_t seq_len;
    uint32_t num_heads;
    uint32_t head_dim;
};

struct SwigluFusedParams {
    uint32_t total_rows;
    uint32_t d_ff;
};

struct Fa2Params {
    uint32_t seq_len;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t prefix_len;
    uint32_t batch_size;
    float inv_sqrt_d;
};

struct CrossEntropyParams {
    uint32_t chunk_len;
    uint32_t vocab_size;
    uint32_t chunk_start;
    uint32_t write_dlogits;
    float inv_valid;
};

struct GradNormParams {
    uint32_t count;
    uint32_t out_offset;
    uint32_t num_blocks;
};

struct AdamWKernelParams {
    uint32_t count;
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
    uint32_t has_f16_shadow;
};

struct GemmKey {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint8_t trans_a;
    uint8_t trans_b;
    uint8_t beta_one;
    uint8_t use_f16;

    bool operator==(const GemmKey& o) const {
        return m == o.m && n == o.n && k == o.k && trans_a == o.trans_a &&
               trans_b == o.trans_b && beta_one == o.beta_one && use_f16 == o.use_f16;
    }
};

struct GemmKeyHash {
    size_t operator()(const GemmKey& g) const {
        size_t h = std::hash<uint32_t>{}(g.m);
        h ^= std::hash<uint32_t>{}(g.n) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(g.k) + 0x9e3779b9 + (h << 6) + (h >> 2);
        uint32_t flags = (uint32_t(g.trans_a) << 0) | (uint32_t(g.trans_b) << 1) |
                         (uint32_t(g.beta_one) << 2) | (uint32_t(g.use_f16) << 3);
        h ^= std::hash<uint32_t>{}(flags) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

void set_err(char* err_buf, size_t err_cap, const std::string& msg) {
    if (!err_buf || err_cap == 0) return;
    size_t n = std::min(msg.size(), err_cap - 1);
    std::memcpy(err_buf, msg.data(), n);
    err_buf[n] = '\0';
}

struct MetalParamBuf {
    id<MTLBuffer> w = nil;
    id<MTLBuffer> m = nil;
    id<MTLBuffer> v = nil;
    id<MTLBuffer> grad = nil;
    id<MTLBuffer> w_f16 = nil;
    size_t len = 0;
};

struct MetalLayerParams {
    MetalParamBuf norm1_gamma;
    MetalParamBuf w_qkv;
    MetalParamBuf w_out;
    MetalParamBuf norm2_gamma;
    MetalParamBuf w_gate_up;
    MetalParamBuf w_down;
};

struct ParamSliceView {
    MetalParamBuf* buf = nullptr;
    size_t rows = 0;
    size_t slice_cols = 0;
    size_t full_cols = 0;
    size_t col_offset = 0;
};

struct MetalLayerActCache {
    id<MTLBuffer> x_in = nil;       // [B*T, D]
    id<MTLBuffer> inv_rms1 = nil;   // [B*T]
    id<MTLBuffer> z1 = nil;         // [B*T, D]
    id<MTLBuffer> q_rot = nil;      // [B*T, D]
    id<MTLBuffer> k_rot = nil;      // [B*T, D]
    id<MTLBuffer> v = nil;          // [B*T, D]
    id<MTLBuffer> attn_out = nil;   // [B*T, D]
    id<MTLBuffer> lse = nil;        // [B*H*T]
    id<MTLBuffer> x_mid = nil;      // [B*T, D]
    id<MTLBuffer> inv_rms2 = nil;   // [B*T]
    id<MTLBuffer> z2 = nil;         // [B*T, D]
    id<MTLBuffer> gate_up = nil;    // [B*T, 2*F]
    id<MTLBuffer> mlp_hidden = nil; // [B*T, F]
};

struct MetalSlotCache {
    std::vector<MetalLayerActCache> layers;
    id<MTLBuffer> tokens_buf = nil;   // [max_B * max_T] uint32 (shared)
    id<MTLBuffer> cos_buf = nil;      // [max_T, pairs] float (shared)
    id<MTLBuffer> sin_buf = nil;      // [max_T, pairs] float (shared)
    uint32_t cached_rope_seq = 0;
    uint32_t cached_rope_grid = UINT32_MAX;
    uint32_t saved_batch_size = 0;
    uint32_t saved_seq_len = 0;
    uint32_t saved_prefix_len = 0;
    uint32_t saved_vlm_grid = 0;
    bool saved_from_tokens = false;
};

struct MetalPipelines {
    id<MTLComputePipelineState> cast_f32_to_f16 = nil;
    id<MTLComputePipelineState> add_inplace_f32 = nil;
    id<MTLComputePipelineState> scale_inplace_f32 = nil;
    id<MTLComputePipelineState> embed_fwd = nil;
    id<MTLComputePipelineState> embed_bwd = nil;
    id<MTLComputePipelineState> rmsnorm_fwd = nil;
    id<MTLComputePipelineState> rmsnorm_bwd_dx = nil;
    id<MTLComputePipelineState> rmsnorm_bwd_dgamma = nil;
    id<MTLComputePipelineState> split_qkv_rope_fwd = nil;
    id<MTLComputePipelineState> merge_dqkv_rope_bwd = nil;
    id<MTLComputePipelineState> fa2_bwd_preprocess = nil;
    id<MTLComputePipelineState> fa2_fwd = nil;
    id<MTLComputePipelineState> fa2_bwd_dkv = nil;
    id<MTLComputePipelineState> fa2_bwd_dq = nil;
    id<MTLComputePipelineState> swiglu_fused_fwd = nil;
    id<MTLComputePipelineState> swiglu_fused_bwd = nil;
    id<MTLComputePipelineState> cross_entropy_fwd_bwd = nil;
    id<MTLComputePipelineState> grad_norm_sq_reduce = nil;
    id<MTLComputePipelineState> adamw_update = nil;
    uint32_t fa2_br = 32;
};

} // namespace

struct ZigmaNativeStage {
    ZigmaNativeStageConfig cfg{};
    uint32_t stage_layers = 0;
    uint32_t head_dim = 0;
    uint32_t max_batch_size = 1;
    uint32_t max_total_rows = 1;
    uint32_t chunk_tokens = 1;
    uint64_t allocated_bytes = 0;
    std::string device_summary;

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    MetalPipelines pso{};

    // Device-resident parameter tensors
    MetalParamBuf token_embeddings;
    std::vector<MetalLayerParams> layers;
    MetalParamBuf final_norm_gamma;
    MetalParamBuf lm_head;
    std::vector<MetalParamBuf*> all_params;

    // Stage activation cache slots (max_in_flight)
    std::vector<MetalSlotCache> slots;

    // Shared scratch buffers
    id<MTLBuffer> io_boundary = nil;    // [B*T, D] shared
    id<MTLBuffer> x_scratch_a = nil;    // [B*T, D] private
    id<MTLBuffer> x_scratch_b = nil;    // [B*T, D] private
    id<MTLBuffer> qkv_scratch = nil;    // [B*T, 3*D] private (fwd QKV & bwd dQKV)
    id<MTLBuffer> d_curr = nil;         // [B*T, D] private
    id<MTLBuffer> d_attn_out = nil;     // [B*T, D] private
    id<MTLBuffer> d_q = nil;            // [B*T, D] private
    id<MTLBuffer> d_k = nil;            // [B*T, D] private
    id<MTLBuffer> d_v = nil;            // [B*T, D] private
    id<MTLBuffer> d_z = nil;            // [B*T, D] private
    id<MTLBuffer> d_mlp_hidden = nil;   // [B*T, F] private
    id<MTLBuffer> d_gate_up = nil;      // [B*T, 2*F] private
    id<MTLBuffer> fa2_D = nil;          // [B*H*T] private
    id<MTLBuffer> f16_scratch_a = nil;  // FP16 cast scratch when amp_fp16
    id<MTLBuffer> f16_scratch_b = nil;  // FP16 cast scratch when amp_fp16

    // Stage 2 head scratch (when include_head)
    id<MTLBuffer> final_inv_rms = nil;  // [B*T] private
    id<MTLBuffer> final_normed = nil;   // [B*T, D] private
    id<MTLBuffer> logits_chunk = nil;   // [chunk_tokens, V] private
    id<MTLBuffer> row_losses = nil;     // [B*T] shared
    id<MTLBuffer> targets_buf = nil;    // [B*T] int64 shared

    // Grad-norm reduction scratch (shared)
    id<MTLBuffer> partial_sq = nil;     // [total_norm_blocks] float shared
    id<MTLBuffer> finite_flag = nil;    // [1] uint32 shared
    uint32_t total_norm_blocks = 0;

    // Cached MPSMatrixMultiplication kernels
    std::unordered_map<GemmKey, MPSMatrixMultiplication*, GemmKeyHash> gemm_cache;

    id<MTLBuffer> alloc_buf(size_t bytes, MTLResourceOptions opts, char* err_buf, size_t err_cap) {
        size_t alloc_sz = std::max<size_t>(bytes, 16);
        id<MTLBuffer> buf = [device newBufferWithLength:alloc_sz options:opts];
        if (!buf) {
            set_err(err_buf, err_cap, "Metal buffer allocation failed (" + std::to_string(alloc_sz) + " bytes)");
            return nil;
        }
        if ((opts & MTLResourceStorageModePrivate) == 0) {
            std::memset([buf contents], 0, alloc_sz);
        }
        allocated_bytes += alloc_sz;
        return buf;
    }

    bool alloc_param(MetalParamBuf& p, size_t len, bool alloc_f16_shadow, char* err_buf, size_t err_cap) {
        p.len = len;
        size_t bytes_f32 = len * sizeof(float);
        p.w = alloc_buf(bytes_f32, MTLResourceStorageModeShared, err_buf, err_cap);
        if (!p.w) return false;
        p.m = alloc_buf(bytes_f32, MTLResourceStorageModeShared, err_buf, err_cap);
        if (!p.m) return false;
        p.v = alloc_buf(bytes_f32, MTLResourceStorageModeShared, err_buf, err_cap);
        if (!p.v) return false;
        p.grad = alloc_buf(bytes_f32, MTLResourceStorageModeShared, err_buf, err_cap);
        if (!p.grad) return false;
        if (alloc_f16_shadow) {
            p.w_f16 = alloc_buf(len * sizeof(uint16_t), MTLResourceStorageModePrivate, err_buf, err_cap);
            if (!p.w_f16) return false;
        }
        all_params.push_back(&p);
        return true;
    }

    ParamSliceView lookup_param_slice(uint32_t kind, uint32_t local_layer) {
        size_t D = cfg.d_model;
        size_t F = cfg.d_ff;
        switch (kind) {
            case ZIGMA_PARAM_TOKEN_EMBEDDINGS:
                return cfg.include_embeddings
                    ? ParamSliceView{&token_embeddings, 1, token_embeddings.len, token_embeddings.len, 0}
                    : ParamSliceView{};
            case ZIGMA_PARAM_FINAL_NORM_GAMMA:
                return cfg.include_head
                    ? ParamSliceView{&final_norm_gamma, 1, final_norm_gamma.len, final_norm_gamma.len, 0}
                    : ParamSliceView{};
            case ZIGMA_PARAM_LM_HEAD:
                return cfg.include_head
                    ? ParamSliceView{&lm_head, 1, lm_head.len, lm_head.len, 0}
                    : ParamSliceView{};
            default:
                break;
        }
        if (local_layer >= stage_layers) return ParamSliceView{};
        MetalLayerParams& lp = layers[local_layer];
        switch (kind) {
            case ZIGMA_PARAM_NORM1_GAMMA: return ParamSliceView{&lp.norm1_gamma, 1, D, D, 0};
            case ZIGMA_PARAM_ATTN_WQ:     return ParamSliceView{&lp.w_qkv, D, D, 3 * D, 0};
            case ZIGMA_PARAM_ATTN_WK:     return ParamSliceView{&lp.w_qkv, D, D, 3 * D, D};
            case ZIGMA_PARAM_ATTN_WV:     return ParamSliceView{&lp.w_qkv, D, D, 3 * D, 2 * D};
            case ZIGMA_PARAM_ATTN_WOUT:   return ParamSliceView{&lp.w_out, 1, lp.w_out.len, lp.w_out.len, 0};
            case ZIGMA_PARAM_NORM2_GAMMA: return ParamSliceView{&lp.norm2_gamma, 1, D, D, 0};
            case ZIGMA_PARAM_MLP_WGATE:   return ParamSliceView{&lp.w_gate_up, D, F, 2 * F, 0};
            case ZIGMA_PARAM_MLP_WUP:     return ParamSliceView{&lp.w_gate_up, D, F, 2 * F, F};
            case ZIGMA_PARAM_MLP_WDOWN:   return ParamSliceView{&lp.w_down, 1, lp.w_down.len, lp.w_down.len, 0};
            default: return ParamSliceView{};
        }
    }

    void ensure_rope_tables(MetalSlotCache& slot, uint32_t seq_len, uint32_t vlm_grid) {
        if (slot.cached_rope_seq == seq_len && slot.cached_rope_grid == vlm_grid) {
            return;
        }
        uint32_t pairs = head_dim / 2;
        float* cos_ptr = static_cast<float*>([slot.cos_buf contents]);
        float* sin_ptr = static_cast<float*>([slot.sin_buf contents]);
        if (vlm_grid > 0) {
            uint32_t num_patches = vlm_grid * vlm_grid;
            uint32_t clamped_patches = std::min(num_patches, seq_len);
            uint32_t y_pairs = pairs / 2;
            uint32_t x_pairs = pairs - y_pairs;
            for (uint32_t patch_idx = 0; patch_idx < clamped_patches; ++patch_idx) {
                float y_pos = static_cast<float>(patch_idx / vlm_grid);
                float x_pos = static_cast<float>(patch_idx % vlm_grid);
                for (uint32_t p = 0; p < y_pairs; ++p) {
                    float theta = std::pow(cfg.rope_theta, -static_cast<float>(p) / static_cast<float>(pairs));
                    float angle = y_pos * theta;
                    cos_ptr[patch_idx * pairs + p] = std::cos(angle);
                    sin_ptr[patch_idx * pairs + p] = std::sin(angle);
                }
                for (uint32_t p = 0; p < x_pairs; ++p) {
                    float theta = std::pow(cfg.rope_theta, -static_cast<float>(y_pairs + p) / static_cast<float>(pairs));
                    float angle = x_pos * theta;
                    cos_ptr[patch_idx * pairs + y_pairs + p] = std::cos(angle);
                    sin_ptr[patch_idx * pairs + y_pairs + p] = std::sin(angle);
                }
            }
            for (uint32_t t = clamped_patches; t < seq_len; ++t) {
                float pos = static_cast<float>(vlm_grid + (t - clamped_patches));
                for (uint32_t p = 0; p < pairs; ++p) {
                    float theta = std::pow(cfg.rope_theta, -static_cast<float>(p) / static_cast<float>(pairs));
                    float angle = pos * theta;
                    cos_ptr[t * pairs + p] = std::cos(angle);
                    sin_ptr[t * pairs + p] = std::sin(angle);
                }
            }
        } else {
            for (uint32_t pos = 0; pos < seq_len; ++pos) {
                for (uint32_t p = 0; p < pairs; ++p) {
                    float theta = std::pow(cfg.rope_theta, -static_cast<float>(p) / static_cast<float>(pairs));
                    float angle = static_cast<float>(pos) * theta;
                    cos_ptr[pos * pairs + p] = std::cos(angle);
                    sin_ptr[pos * pairs + p] = std::sin(angle);
                }
            }
        }
        slot.cached_rope_seq = seq_len;
        slot.cached_rope_grid = vlm_grid;
    }

    bool can_use_f16_gemm(uint32_t m, uint32_t n, uint32_t k, bool allow_amp) const {
        return allow_amp && cfg.amp_fp16 != 0 &&
               (m % 2 == 0) && (n % 2 == 0) && (k % 2 == 0);
    }

    MPSMatrixMultiplication* get_gemm(
        uint32_t m, uint32_t n, uint32_t k,
        bool trans_a, bool trans_b, bool beta_one, bool use_f16
    ) {
        GemmKey key{m, n, k, uint8_t(trans_a), uint8_t(trans_b), uint8_t(beta_one), uint8_t(use_f16)};
        auto it = gemm_cache.find(key);
        if (it != gemm_cache.end()) {
            return it->second;
        }
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:device
             transposeLeft:trans_a
            transposeRight:trans_b
                resultRows:m
             resultColumns:n
           interiorColumns:k
                     alpha:1.0
                      beta:(beta_one ? 1.0 : 0.0)];
        gemm_cache.emplace(key, mm);
        return mm;
    }

    void encode_cast_f16(id<MTLCommandBuffer> cmd, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t count) {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso.cast_f32_to_f16];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&count length:sizeof(uint32_t) atIndex:2];
        MTLSize grid = MTLSizeMake(count, 1, 1);
        MTLSize tg = MTLSizeMake(std::min<uint32_t>(256, std::max<uint32_t>(1, count)), 1, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
    }

    // Row-major GEMM: C[M, N] = opA(A) @ opB(B) + (beta_one ? C : 0)
    // Optional pre-cached FP16 buffer for B (`b_f16`) avoids recasting weights every micro-batch.
    void encode_gemm(
        id<MTLCommandBuffer> cmd,
        id<MTLBuffer> a_buf, size_t a_offset, uint32_t a_rows, uint32_t a_cols, bool trans_a,
        id<MTLBuffer> b_buf, id<MTLBuffer> b_f16, size_t b_offset, uint32_t b_rows, uint32_t b_cols, bool trans_b,
        id<MTLBuffer> c_buf, size_t c_offset, uint32_t m, uint32_t n, uint32_t k,
        bool beta_one,
        bool allow_amp
    ) {
        bool use_f16 = can_use_f16_gemm(m, n, k, allow_amp);
        id<MTLBuffer> eff_a = a_buf;
        size_t eff_a_off = a_offset;
        id<MTLBuffer> eff_b = b_buf;
        size_t eff_b_off = b_offset;
        MPSDataType in_dt = MPSDataTypeFloat32;
        size_t in_elem = sizeof(float);

        if (use_f16) {
            uint32_t a_elems = a_rows * a_cols;
            if (a_offset == 0) {
                encode_cast_f16(cmd, a_buf, f16_scratch_a, a_elems);
                eff_a = f16_scratch_a;
                eff_a_off = 0;
            } else {
                use_f16 = false;
            }
        }
        if (use_f16) {
            if (b_f16 != nil && b_offset == 0) {
                eff_b = b_f16;
                eff_b_off = 0;
            } else if (b_offset == 0) {
                uint32_t b_elems = b_rows * b_cols;
                encode_cast_f16(cmd, b_buf, f16_scratch_b, b_elems);
                eff_b = f16_scratch_b;
                eff_b_off = 0;
            } else {
                use_f16 = false;
                eff_a = a_buf;
                eff_a_off = a_offset;
            }
        }
        if (use_f16) {
            in_dt = MPSDataTypeFloat16;
            in_elem = sizeof(uint16_t);
        }

        MPSMatrixDescriptor* desc_a = [MPSMatrixDescriptor
            matrixDescriptorWithRows:a_rows
                             columns:a_cols
                            rowBytes:size_t(a_cols) * in_elem
                            dataType:in_dt];
        MPSMatrixDescriptor* desc_b = [MPSMatrixDescriptor
            matrixDescriptorWithRows:b_rows
                             columns:b_cols
                            rowBytes:size_t(b_cols) * in_elem
                            dataType:in_dt];
        MPSMatrixDescriptor* desc_c = [MPSMatrixDescriptor
            matrixDescriptorWithRows:m
                             columns:n
                            rowBytes:size_t(n) * sizeof(float)
                            dataType:MPSDataTypeFloat32];

        MPSMatrix* mat_a = [[MPSMatrix alloc] initWithBuffer:eff_a offset:eff_a_off descriptor:desc_a];
        MPSMatrix* mat_b = [[MPSMatrix alloc] initWithBuffer:eff_b offset:eff_b_off descriptor:desc_b];
        MPSMatrix* mat_c = [[MPSMatrix alloc] initWithBuffer:c_buf offset:c_offset descriptor:desc_c];

        MPSMatrixMultiplication* mm = get_gemm(m, n, k, trans_a, trans_b, beta_one, use_f16);
        [mm encodeToCommandBuffer:cmd leftMatrix:mat_a rightMatrix:mat_b resultMatrix:mat_c];
    }

    void encode_rmsnorm_fwd(
        id<MTLCommandBuffer> cmd,
        id<MTLBuffer> x, id<MTLBuffer> gamma, id<MTLBuffer> y, id<MTLBuffer> inv_rms,
        uint32_t seq_len
    ) {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        RmsNormParams p{seq_len, cfg.d_model, cfg.rms_norm_eps, 0};
        [enc setComputePipelineState:pso.rmsnorm_fwd];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:gamma offset:0 atIndex:1];
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBuffer:inv_rms offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }

    void encode_rmsnorm_bwd(
        id<MTLCommandBuffer> cmd,
        id<MTLBuffer> dy, id<MTLBuffer> x, id<MTLBuffer> gamma, id<MTLBuffer> inv_rms,
        id<MTLBuffer> dx, id<MTLBuffer> dgamma,
        uint32_t seq_len, bool add_to_dx, bool compute_param_grads
    ) {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        RmsNormParams p{seq_len, cfg.d_model, cfg.rms_norm_eps, add_to_dx ? 1u : 0u};
        [enc setComputePipelineState:pso.rmsnorm_bwd_dx];
        [enc setBuffer:dy offset:0 atIndex:0];
        [enc setBuffer:x offset:0 atIndex:1];
        [enc setBuffer:gamma offset:0 atIndex:2];
        [enc setBuffer:inv_rms offset:0 atIndex:3];
        [enc setBuffer:dx offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (compute_param_grads) {
            uint32_t d_groups = (cfg.d_model + 31u) / 32u;
            [enc setComputePipelineState:pso.rmsnorm_bwd_dgamma];
            [enc setBuffer:dy offset:0 atIndex:0];
            [enc setBuffer:x offset:0 atIndex:1];
            [enc setBuffer:inv_rms offset:0 atIndex:2];
            [enc setBuffer:dgamma offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(d_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
    }

    void encode_add_inplace(id<MTLCommandBuffer> cmd, id<MTLBuffer> dst, id<MTLBuffer> src, uint32_t count) {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso.add_inplace_f32];
        [enc setBuffer:dst offset:0 atIndex:0];
        [enc setBuffer:src offset:0 atIndex:1];
        [enc setBytes:&count length:sizeof(uint32_t) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256, std::max<uint32_t>(1, count)), 1, 1)];
        [enc endEncoding];
    }

    void encode_layer_forward(
        id<MTLCommandBuffer> cmd,
        uint32_t local_layer,
        MetalSlotCache& slot,
        id<MTLBuffer> x_in_src,
        id<MTLBuffer> x_out_dst,
        uint32_t batch_size,
        uint32_t seq_len,
        uint32_t prefix_len
    ) {
        MetalLayerParams& lp = layers[local_layer];
        MetalLayerActCache& ac = slot.layers[local_layer];
        uint32_t D = cfg.d_model;
        uint32_t F = cfg.d_ff;
        uint32_t total_rows = batch_size * seq_len;
        uint32_t td = total_rows * D;
        uint32_t tf = total_rows * F;

        // Save layer input into ac.x_in if x_in_src isn't already ac.x_in.
        if (x_in_src != ac.x_in) {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit copyFromBuffer:x_in_src sourceOffset:0 toBuffer:ac.x_in destinationOffset:0 size:size_t(td) * sizeof(float)];
            [blit endEncoding];
        }

        // 1. Pre-attention RMSNorm: z1 = rmsnorm(x_in, norm1.gamma)
        encode_rmsnorm_fwd(cmd, ac.x_in, lp.norm1_gamma.w, ac.z1, ac.inv_rms1, total_rows);

        // 2. Fused QKV projection: qkv_scratch [total_rows, 3*D] = z1 @ w_qkv
        encode_gemm(cmd, ac.z1, 0, total_rows, D, false, lp.w_qkv.w, lp.w_qkv.w_f16, 0, D, 3 * D, false, qkv_scratch, 0, total_rows, 3 * D, D, false, true);

        // 3. Fused encoder: split_qkv_rope_fwd + FlashAttention-2 forward across batch_size sequences
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            QkvRopeParams rp{total_rows, seq_len, cfg.num_heads, head_dim};
            uint32_t rope_pairs = total_rows * cfg.num_heads * (head_dim / 2);
            MTLSize rope_grid = MTLSizeMake(rope_pairs, 1, 1);
            MTLSize rope_tg = MTLSizeMake(std::min<uint32_t>(256, std::max<uint32_t>(1, rope_pairs)), 1, 1);

            [enc setComputePipelineState:pso.split_qkv_rope_fwd];
            [enc setBuffer:qkv_scratch offset:0 atIndex:0];
            [enc setBuffer:slot.cos_buf offset:0 atIndex:1];
            [enc setBuffer:slot.sin_buf offset:0 atIndex:2];
            [enc setBuffer:ac.q_rot offset:0 atIndex:3];
            [enc setBuffer:ac.k_rot offset:0 atIndex:4];
            [enc setBuffer:ac.v offset:0 atIndex:5];
            [enc setBytes:&rp length:sizeof(rp) atIndex:6];
            [enc dispatchThreads:rope_grid threadsPerThreadgroup:rope_tg];

            Fa2Params fp{seq_len, cfg.num_heads, head_dim, prefix_len, batch_size, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            uint32_t q_blocks = (seq_len + pso.fa2_br - 1u) / pso.fa2_br;
            [enc setComputePipelineState:pso.fa2_fwd];
            [enc setBuffer:ac.q_rot offset:0 atIndex:0];
            [enc setBuffer:ac.k_rot offset:0 atIndex:1];
            [enc setBuffer:ac.v offset:0 atIndex:2];
            [enc setBuffer:ac.attn_out offset:0 atIndex:3];
            [enc setBuffer:ac.lse offset:0 atIndex:4];
            [enc setBytes:&fp length:sizeof(fp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(q_blocks, cfg.num_heads, batch_size)
                threadsPerThreadgroup:MTLSizeMake(pso.fa2_br * 4u, 1, 1)];
            [enc endEncoding];
        }

        // 4. Output projection + residual: x_mid = x_in + attn_out @ W_out
        encode_gemm(cmd, ac.attn_out, 0, total_rows, D, false, lp.w_out.w, lp.w_out.w_f16, 0, D, D, false, ac.x_mid, 0, total_rows, D, D, false, true);
        encode_add_inplace(cmd, ac.x_mid, ac.x_in, td);

        // 5. Pre-MLP RMSNorm: z2 = rmsnorm(x_mid, norm2.gamma)
        encode_rmsnorm_fwd(cmd, ac.x_mid, lp.norm2_gamma.w, ac.z2, ac.inv_rms2, total_rows);

        // 6. Fused Gate+Up projection & SwiGLU MLP: gate_up [total_rows, 2*F] = z2 @ w_gate_up
        encode_gemm(cmd, ac.z2, 0, total_rows, D, false, lp.w_gate_up.w, lp.w_gate_up.w_f16, 0, D, 2 * F, false, ac.gate_up, 0, total_rows, 2 * F, D, false, true);
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            SwigluFusedParams sp{total_rows, F};
            [enc setComputePipelineState:pso.swiglu_fused_fwd];
            [enc setBuffer:ac.gate_up offset:0 atIndex:0];
            [enc setBuffer:ac.mlp_hidden offset:0 atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(tf, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256, std::max<uint32_t>(1, tf)), 1, 1)];
            [enc endEncoding];
        }

        // 7. Down projection + residual: x_out = x_mid + mlp_hidden @ W_down
        encode_gemm(cmd, ac.mlp_hidden, 0, total_rows, F, false, lp.w_down.w, lp.w_down.w_f16, 0, F, D, false, x_out_dst, 0, total_rows, D, F, false, true);
        encode_add_inplace(cmd, x_out_dst, ac.x_mid, td);
    }

    void encode_layer_backward(
        id<MTLCommandBuffer> cmd,
        uint32_t local_layer,
        MetalSlotCache& slot,
        uint32_t batch_size,
        uint32_t seq_len,
        uint32_t prefix_len,
        bool compute_param_grads
    ) {
        MetalLayerParams& lp = layers[local_layer];
        MetalLayerActCache& ac = slot.layers[local_layer];
        uint32_t D = cfg.d_model;
        uint32_t F = cfg.d_ff;
        uint32_t total_rows = batch_size * seq_len;
        uint32_t tf = total_rows * F;

        // ---- MLP Backward (d_curr holds dL/d(x_out)) ----
        // d_mlp_hidden = d_curr @ W_down^T
        encode_gemm(cmd, d_curr, 0, total_rows, D, false, lp.w_down.w, lp.w_down.w_f16, 0, F, D, true, d_mlp_hidden, 0, total_rows, F, D, false, true);
        if (compute_param_grads) {
            // dW_down += mlp_hidden^T @ d_curr
            encode_gemm(cmd, ac.mlp_hidden, 0, total_rows, F, true, d_curr, nil, 0, total_rows, D, false, lp.w_down.grad, 0, F, D, total_rows, true, true);
        }

        // Fused SwiGLU backward -> d_gate_up [total_rows, 2*F]
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            SwigluFusedParams sp{total_rows, F};
            [enc setComputePipelineState:pso.swiglu_fused_bwd];
            [enc setBuffer:d_mlp_hidden offset:0 atIndex:0];
            [enc setBuffer:ac.gate_up offset:0 atIndex:1];
            [enc setBuffer:d_gate_up offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(tf, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256, std::max<uint32_t>(1, tf)), 1, 1)];
            [enc endEncoding];
        }

        // Fused d_z = d_gate_up @ w_gate_up^T and dW_gate_up += z2^T @ d_gate_up
        encode_gemm(cmd, d_gate_up, 0, total_rows, 2 * F, false, lp.w_gate_up.w, lp.w_gate_up.w_f16, 0, D, 2 * F, true, d_z, 0, total_rows, D, 2 * F, false, true);
        if (compute_param_grads) {
            encode_gemm(cmd, ac.z2, 0, total_rows, D, true, d_gate_up, nil, 0, total_rows, 2 * F, false, lp.w_gate_up.grad, 0, D, 2 * F, total_rows, true, true);
        }

        // RMSNorm2 backward fused with residual add: d_curr += rmsnorm_bwd(d_z, x_mid)
        encode_rmsnorm_bwd(cmd, d_z, ac.x_mid, lp.norm2_gamma.w, ac.inv_rms2, d_curr, lp.norm2_gamma.grad, total_rows, true, compute_param_grads);

        // ---- Attention Backward (d_curr now holds dL/d(x_mid)) ----
        encode_gemm(cmd, d_curr, 0, total_rows, D, false, lp.w_out.w, lp.w_out.w_f16, 0, D, D, true, d_attn_out, 0, total_rows, D, D, false, true);
        if (compute_param_grads) {
            encode_gemm(cmd, ac.attn_out, 0, total_rows, D, true, d_curr, nil, 0, total_rows, D, false, lp.w_out.grad, 0, D, D, total_rows, true, true);
        }

        // Fused encoder: FA2 backward preprocess + dKV + dQ + inverse RoPE & pack dQKV
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            Fa2Params fp{seq_len, cfg.num_heads, head_dim, prefix_len, batch_size, 1.0f / std::sqrt(static_cast<float>(head_dim))};

            [enc setComputePipelineState:pso.fa2_bwd_preprocess];
            [enc setBuffer:ac.attn_out offset:0 atIndex:0];
            [enc setBuffer:d_attn_out offset:0 atIndex:1];
            [enc setBuffer:fa2_D offset:0 atIndex:2];
            [enc setBytes:&fp length:sizeof(fp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(seq_len, cfg.num_heads, batch_size)
           threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(64, std::max<uint32_t>(1, seq_len)), 1, 1)];

            uint32_t blocks = (seq_len + pso.fa2_br - 1u) / pso.fa2_br;
            MTLSize fa_grid = MTLSizeMake(blocks, cfg.num_heads, batch_size);
            MTLSize fa_tg = MTLSizeMake(pso.fa2_br * 4u, 1, 1);

            [enc setComputePipelineState:pso.fa2_bwd_dkv];
            [enc setBuffer:ac.q_rot offset:0 atIndex:0];
            [enc setBuffer:ac.k_rot offset:0 atIndex:1];
            [enc setBuffer:ac.v offset:0 atIndex:2];
            [enc setBuffer:d_attn_out offset:0 atIndex:3];
            [enc setBuffer:ac.lse offset:0 atIndex:4];
            [enc setBuffer:fa2_D offset:0 atIndex:5];
            [enc setBuffer:d_k offset:0 atIndex:6];
            [enc setBuffer:d_v offset:0 atIndex:7];
            [enc setBytes:&fp length:sizeof(fp) atIndex:8];
            [enc dispatchThreadgroups:fa_grid threadsPerThreadgroup:fa_tg];

            [enc setComputePipelineState:pso.fa2_bwd_dq];
            [enc setBuffer:ac.q_rot offset:0 atIndex:0];
            [enc setBuffer:ac.k_rot offset:0 atIndex:1];
            [enc setBuffer:ac.v offset:0 atIndex:2];
            [enc setBuffer:d_attn_out offset:0 atIndex:3];
            [enc setBuffer:ac.lse offset:0 atIndex:4];
            [enc setBuffer:fa2_D offset:0 atIndex:5];
            [enc setBuffer:d_q offset:0 atIndex:6];
            [enc setBytes:&fp length:sizeof(fp) atIndex:7];
            [enc dispatchThreadgroups:fa_grid threadsPerThreadgroup:fa_tg];

            QkvRopeParams rp{total_rows, seq_len, cfg.num_heads, head_dim};
            uint32_t rope_pairs = total_rows * cfg.num_heads * (head_dim / 2);
            MTLSize rope_grid = MTLSizeMake(rope_pairs, 1, 1);
            MTLSize rope_tg = MTLSizeMake(std::min<uint32_t>(256, std::max<uint32_t>(1, rope_pairs)), 1, 1);

            [enc setComputePipelineState:pso.merge_dqkv_rope_bwd];
            [enc setBuffer:d_q offset:0 atIndex:0];
            [enc setBuffer:d_k offset:0 atIndex:1];
            [enc setBuffer:d_v offset:0 atIndex:2];
            [enc setBuffer:slot.cos_buf offset:0 atIndex:3];
            [enc setBuffer:slot.sin_buf offset:0 atIndex:4];
            [enc setBuffer:qkv_scratch offset:0 atIndex:5];
            [enc setBytes:&rp length:sizeof(rp) atIndex:6];
            [enc dispatchThreads:rope_grid threadsPerThreadgroup:rope_tg];
            [enc endEncoding];
        }

        // Fused QKV projection backward: d_z = d_qkv @ w_qkv^T and dW_qkv += z1^T @ d_qkv
        encode_gemm(cmd, qkv_scratch, 0, total_rows, 3 * D, false, lp.w_qkv.w, lp.w_qkv.w_f16, 0, D, 3 * D, true, d_z, 0, total_rows, D, 3 * D, false, true);
        if (compute_param_grads) {
            encode_gemm(cmd, ac.z1, 0, total_rows, D, true, qkv_scratch, nil, 0, total_rows, 3 * D, false, lp.w_qkv.grad, 0, D, 3 * D, total_rows, true, true);
        }

        // RMSNorm1 backward fused with residual add: d_curr += rmsnorm_bwd(d_z, x_in)
        encode_rmsnorm_bwd(cmd, d_z, ac.x_in, lp.norm1_gamma.w, ac.inv_rms1, d_curr, lp.norm1_gamma.grad, total_rows, true, compute_param_grads);
    }

    void encode_head_loss_and_optional_backward(
        id<MTLCommandBuffer> cmd,
        id<MTLBuffer> x_last,
        uint32_t total_rows,
        float inv_valid,
        bool run_backward,
        bool compute_param_grads
    ) {
        uint32_t D = cfg.d_model;
        uint32_t V = cfg.vocab_size;
        encode_rmsnorm_fwd(cmd, x_last, final_norm_gamma.w, final_normed, final_inv_rms, total_rows);

        for (uint32_t c_start = 0; c_start < total_rows; c_start += chunk_tokens) {
            uint32_t c_len = std::min(chunk_tokens, total_rows - c_start);
            size_t normed_off = size_t(c_start) * size_t(D) * sizeof(float);

            // Logits chunk in FP32 (matching autodiff.rs head() precision)
            encode_gemm(cmd, final_normed, normed_off, c_len, D, false,
                        lm_head.w, nil, 0, D, V, false,
                        logits_chunk, 0, c_len, V, D, false, false);

            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                CrossEntropyParams cp{c_len, V, c_start, run_backward ? 1u : 0u, inv_valid};
                [enc setComputePipelineState:pso.cross_entropy_fwd_bwd];
                [enc setBuffer:logits_chunk offset:0 atIndex:0];
                [enc setBuffer:targets_buf offset:0 atIndex:1];
                [enc setBuffer:row_losses offset:0 atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(c_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            if (run_backward) {
                // d_z[c_start..c_end] = dlogits @ lm_head^T
                encode_gemm(cmd, logits_chunk, 0, c_len, V, false,
                            lm_head.w, nil, 0, D, V, true,
                            d_z, normed_off, c_len, D, V, false, false);
                if (compute_param_grads) {
                    // d_lm_head += normed[c_start..c_end]^T @ dlogits
                    encode_gemm(cmd, final_normed, normed_off, c_len, D, true,
                                logits_chunk, nil, 0, c_len, V, false,
                                lm_head.grad, 0, D, V, c_len, true, false);
                }
            }
        }

        if (run_backward) {
            encode_rmsnorm_bwd(cmd, d_z, x_last, final_norm_gamma.w, final_inv_rms,
                               d_curr, final_norm_gamma.grad, total_rows, false, compute_param_grads);
        }
    }

    bool commit_and_wait(id<MTLCommandBuffer> cmd, char* err_buf, size_t err_cap, const char* op_name) {
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            NSError* err = [cmd error];
            std::string desc = err ? std::string([[err localizedDescription] UTF8String]) : "unknown Metal GPU error";
            set_err(err_buf, err_cap, std::string(op_name) + " failed: " + desc);
            return false;
        }
        return true;
    }
};

static id<MTLComputePipelineState> make_pso(
    id<MTLDevice> dev, id<MTLLibrary> lib, const char* fn_name, char* err_buf, size_t err_cap
) {
    NSString* ns = [NSString stringWithUTF8String:fn_name];
    id<MTLFunction> fn = [lib newFunctionWithName:ns];
    if (!fn) {
        set_err(err_buf, err_cap, std::string("Missing Metal kernel function: ") + fn_name);
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) {
        std::string desc = err ? std::string([[err localizedDescription] UTF8String]) : "pipeline creation error";
        set_err(err_buf, err_cap, std::string("Metal pipeline failed for ") + fn_name + ": " + desc);
        return nil;
    }
    return ps;
}

extern "C" {

ZigmaNativeStage* zigma_native_stage_create(
    const ZigmaNativeStageConfig* cfg,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!cfg || cfg->d_model == 0 || cfg->num_heads == 0 ||
            cfg->d_model % cfg->num_heads != 0 || cfg->max_seq_len == 0) {
            set_err(err_buf, err_cap, "Invalid ZigmaNativeStageConfig");
            return nullptr;
        }
        uint32_t head_dim = cfg->d_model / cfg->num_heads;
        if (head_dim == 0 || head_dim > 256 || (head_dim % 2 != 0)) {
            set_err(err_buf, err_cap, "Unsupported head_dim for FlashAttention-2 (expected even 2..=256)");
            return nullptr;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            set_err(err_buf, err_cap, "No Metal GPU device available on this host");
            return nullptr;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            set_err(err_buf, err_cap, "Failed to create Metal command queue");
            return nullptr;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_0;
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }

        NSError* compile_err = nil;
        NSString* src = [NSString stringWithUTF8String:ZIGMA_METAL_KERNELS_SRC];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&compile_err];
        if (!lib) {
            std::string desc = compile_err ? std::string([[compile_err localizedDescription] UTF8String])
                                           : "Metal shader compilation failed";
            set_err(err_buf, err_cap, "MSL compile error: " + desc);
            return nullptr;
        }

        auto* s = new ZigmaNativeStage();
        s->cfg = *cfg;
        s->max_batch_size = std::max<uint32_t>(1, cfg->max_batch_size);
        s->max_total_rows = s->max_batch_size * cfg->max_seq_len;
        s->stage_layers = cfg->end_layer > cfg->start_layer ? (cfg->end_layer - cfg->start_layer) : 0;
        s->head_dim = head_dim;
        s->chunk_tokens = static_cast<uint32_t>(
            std::max<size_t>(1, CHUNKED_LOGITS_MAX_ELEMENTS / std::max<uint32_t>(1, cfg->vocab_size))
        );
        s->device = dev;
        s->queue = queue;
        s->library = lib;
        s->device_summary = std::string([[dev name] UTF8String]) + " (Native Metal + MPS + Fused QKV/MLP + FA2" +
                            (cfg->amp_fp16 ? ", AMP FP16" : ", FP32") + ")";

        const char* fa2_fwd_name = (head_dim == 64) ? "fa2_fwd_simd64"
                                 : (head_dim < 64)  ? "fa2_fwd_64"
                                 : (head_dim <= 128 ? "fa2_fwd_128" : "fa2_fwd_256");
        const char* fa2_dkv_name = (head_dim == 64) ? "fa2_bwd_dkv_simd64"
                                 : (head_dim < 64)  ? "fa2_bwd_dkv_64"
                                 : (head_dim <= 128 ? "fa2_bwd_dkv_128" : "fa2_bwd_dkv_256");
        const char* fa2_dq_name  = (head_dim == 64) ? "fa2_bwd_dq_simd64"
                                 : (head_dim < 64)  ? "fa2_bwd_dq_64"
                                 : (head_dim <= 128 ? "fa2_bwd_dq_128" : "fa2_bwd_dq_256");
        s->pso.fa2_br = (head_dim <= 128) ? 32u : 16u;

        auto load_all = [&]() -> bool {
            if (!(s->pso.cast_f32_to_f16 = make_pso(dev, lib, "cast_f32_to_f16", err_buf, err_cap))) return false;
            if (!(s->pso.add_inplace_f32 = make_pso(dev, lib, "add_inplace_f32", err_buf, err_cap))) return false;
            if (!(s->pso.scale_inplace_f32 = make_pso(dev, lib, "scale_inplace_f32", err_buf, err_cap))) return false;
            if (!(s->pso.embed_fwd = make_pso(dev, lib, "embed_fwd", err_buf, err_cap))) return false;
            if (!(s->pso.embed_bwd = make_pso(dev, lib, "embed_bwd", err_buf, err_cap))) return false;
            if (!(s->pso.rmsnorm_fwd = make_pso(dev, lib, "rmsnorm_fwd", err_buf, err_cap))) return false;
            if (!(s->pso.rmsnorm_bwd_dx = make_pso(dev, lib, "rmsnorm_bwd_dx", err_buf, err_cap))) return false;
            if (!(s->pso.rmsnorm_bwd_dgamma = make_pso(dev, lib, "rmsnorm_bwd_dgamma", err_buf, err_cap))) return false;
            if (!(s->pso.split_qkv_rope_fwd = make_pso(dev, lib, "split_qkv_rope_fwd", err_buf, err_cap))) return false;
            if (!(s->pso.merge_dqkv_rope_bwd = make_pso(dev, lib, "merge_dqkv_rope_bwd", err_buf, err_cap))) return false;
            if (!(s->pso.fa2_bwd_preprocess = make_pso(dev, lib, "fa2_bwd_preprocess", err_buf, err_cap))) return false;
            if (!(s->pso.fa2_fwd = make_pso(dev, lib, fa2_fwd_name, err_buf, err_cap))) return false;
            if (!(s->pso.fa2_bwd_dkv = make_pso(dev, lib, fa2_dkv_name, err_buf, err_cap))) return false;
            if (!(s->pso.fa2_bwd_dq = make_pso(dev, lib, fa2_dq_name, err_buf, err_cap))) return false;
            if (!(s->pso.swiglu_fused_fwd = make_pso(dev, lib, "swiglu_fused_fwd", err_buf, err_cap))) return false;
            if (!(s->pso.swiglu_fused_bwd = make_pso(dev, lib, "swiglu_fused_bwd", err_buf, err_cap))) return false;
            if (!(s->pso.cross_entropy_fwd_bwd = make_pso(dev, lib, "cross_entropy_fwd_bwd", err_buf, err_cap))) return false;
            if (!(s->pso.grad_norm_sq_reduce = make_pso(dev, lib, "grad_norm_sq_reduce", err_buf, err_cap))) return false;
            if (!(s->pso.adamw_update = make_pso(dev, lib, "adamw_update", err_buf, err_cap))) return false;

            size_t D = cfg->d_model;
            size_t F = cfg->d_ff;
            size_t V = cfg->vocab_size;
            size_t T = cfg->max_seq_len;
            size_t B = s->max_batch_size;
            size_t BT = B * T;
            size_t H = cfg->num_heads;
            bool use_f16_shadow = cfg->amp_fp16 != 0;

            if (cfg->include_embeddings) {
                if (!s->alloc_param(s->token_embeddings, V * D, false, err_buf, err_cap)) return false;
            }
            s->layers.resize(s->stage_layers);
            for (uint32_t l = 0; l < s->stage_layers; ++l) {
                auto& lp = s->layers[l];
                if (!s->alloc_param(lp.norm1_gamma, D, false, err_buf, err_cap)) return false;
                if (!s->alloc_param(lp.w_qkv, 3 * D * D, use_f16_shadow, err_buf, err_cap)) return false;
                if (!s->alloc_param(lp.w_out, D * D, use_f16_shadow, err_buf, err_cap)) return false;
                if (!s->alloc_param(lp.norm2_gamma, D, false, err_buf, err_cap)) return false;
                if (!s->alloc_param(lp.w_gate_up, 2 * D * F, use_f16_shadow, err_buf, err_cap)) return false;
                if (!s->alloc_param(lp.w_down, F * D, use_f16_shadow, err_buf, err_cap)) return false;
            }
            if (cfg->include_head) {
                if (!s->alloc_param(s->final_norm_gamma, D, false, err_buf, err_cap)) return false;
                if (!s->alloc_param(s->lm_head, D * V, false, err_buf, err_cap)) return false;
            }

            // Pre-allocate activation cache slots
            uint32_t num_slots = std::max<uint32_t>(1, cfg->max_in_flight);
            s->slots.resize(num_slots);
            for (uint32_t sl = 0; sl < num_slots; ++sl) {
                auto& sc = s->slots[sl];
                sc.tokens_buf = s->alloc_buf(BT * sizeof(uint32_t), MTLResourceStorageModeShared, err_buf, err_cap);
                sc.cos_buf = s->alloc_buf(T * (head_dim / 2) * sizeof(float), MTLResourceStorageModeShared, err_buf, err_cap);
                sc.sin_buf = s->alloc_buf(T * (head_dim / 2) * sizeof(float), MTLResourceStorageModeShared, err_buf, err_cap);
                if (!sc.tokens_buf || !sc.cos_buf || !sc.sin_buf) return false;

                sc.layers.resize(s->stage_layers);
                for (uint32_t l = 0; l < s->stage_layers; ++l) {
                    auto& ac = sc.layers[l];
                    auto priv = MTLResourceStorageModePrivate;
                    if (!(ac.x_in = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
                    if (!(ac.inv_rms1 = s->alloc_buf(BT * sizeof(float), priv, err_buf, err_cap))) return false;
                    if (!(ac.z1 = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
                    if (!(ac.q_rot = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
                    if (!(ac.k_rot = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
                    if (!(ac.v = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
                    if (!(ac.attn_out = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
                    if (!(ac.lse = s->alloc_buf(B * H * T * sizeof(float), priv, err_buf, err_cap))) return false;
                    if (!(ac.x_mid = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
                    if (!(ac.inv_rms2 = s->alloc_buf(BT * sizeof(float), priv, err_buf, err_cap))) return false;
                    if (!(ac.z2 = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
                    if (!(ac.gate_up = s->alloc_buf(BT * 2 * F * sizeof(float), priv, err_buf, err_cap))) return false;
                    if (!(ac.mlp_hidden = s->alloc_buf(BT * F * sizeof(float), priv, err_buf, err_cap))) return false;
                }
            }

            // Shared & private working scratch arena
            auto priv = MTLResourceStorageModePrivate;
            if (!(s->io_boundary = s->alloc_buf(BT * D * sizeof(float), MTLResourceStorageModeShared, err_buf, err_cap))) return false;
            if (!(s->x_scratch_a = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
            if (!(s->x_scratch_b = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
            if (!(s->qkv_scratch = s->alloc_buf(BT * 3 * D * sizeof(float), priv, err_buf, err_cap))) return false;
            if (!(s->d_curr = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
            if (!(s->d_attn_out = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
            if (!(s->d_q = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
            if (!(s->d_k = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
            if (!(s->d_v = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
            if (!(s->d_z = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
            if (!(s->d_mlp_hidden = s->alloc_buf(BT * F * sizeof(float), priv, err_buf, err_cap))) return false;
            if (!(s->d_gate_up = s->alloc_buf(BT * 2 * F * sizeof(float), priv, err_buf, err_cap))) return false;
            if (!(s->fa2_D = s->alloc_buf(B * H * T * sizeof(float), priv, err_buf, err_cap))) return false;

            if (use_f16_shadow) {
                size_t max_act = std::max({BT * 3 * D, BT * 2 * F, D * 3 * D, D * 2 * F});
                if (!(s->f16_scratch_a = s->alloc_buf(max_act * sizeof(uint16_t), priv, err_buf, err_cap))) return false;
                if (!(s->f16_scratch_b = s->alloc_buf(max_act * sizeof(uint16_t), priv, err_buf, err_cap))) return false;
            }

            if (cfg->include_head) {
                if (!(s->final_inv_rms = s->alloc_buf(BT * sizeof(float), priv, err_buf, err_cap))) return false;
                if (!(s->final_normed = s->alloc_buf(BT * D * sizeof(float), priv, err_buf, err_cap))) return false;
                size_t chunk_elems = std::min<size_t>(BT, s->chunk_tokens) * V;
                if (!(s->logits_chunk = s->alloc_buf(chunk_elems * sizeof(float), priv, err_buf, err_cap))) return false;
                if (!(s->row_losses = s->alloc_buf(BT * sizeof(float), MTLResourceStorageModeShared, err_buf, err_cap))) return false;
                if (!(s->targets_buf = s->alloc_buf(BT * sizeof(int64_t), MTLResourceStorageModeShared, err_buf, err_cap))) return false;
            }

            // Grad-norm partial block budget (up to 512 blocks per parameter)
            uint32_t total_blocks = 0;
            for (const auto* param : s->all_params) {
                uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((param->len + 255) / 256, 512));
                total_blocks += std::max<uint32_t>(1, blocks);
            }
            s->total_norm_blocks = std::max<uint32_t>(1, total_blocks);
            if (!(s->partial_sq = s->alloc_buf(size_t(s->total_norm_blocks) * sizeof(float), MTLResourceStorageModeShared, err_buf, err_cap))) return false;
            if (!(s->finite_flag = s->alloc_buf(sizeof(uint32_t), MTLResourceStorageModeShared, err_buf, err_cap))) return false;

            return true;
        };

        if (!load_all()) {
            delete s;
            return nullptr;
        }
        return s;
    }
}

void zigma_native_stage_destroy(ZigmaNativeStage* stage) {
    @autoreleasepool {
        delete stage;
    }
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
    @autoreleasepool {
        if (!stage || !data) {
            set_err(err_buf, err_cap, "Null pointer in upload_param");
            return -1;
        }
        ParamSliceView view = stage->lookup_param_slice(kind, local_layer_idx);
        if (!view.buf || view.rows * view.slice_cols != len) {
            set_err(err_buf, err_cap, "Invalid parameter kind/layer/length in upload_param");
            return -1;
        }
        MetalParamBuf* p = view.buf;
        id<MTLBuffer> dst = nil;
        switch (slot) {
            case ZIGMA_SLOT_WEIGHT: dst = p->w; break;
            case ZIGMA_SLOT_OPT_M:  dst = p->m; break;
            case ZIGMA_SLOT_OPT_V:  dst = p->v; break;
            case ZIGMA_SLOT_GRAD:   dst = p->grad; break;
            default:
                set_err(err_buf, err_cap, "Invalid parameter slot");
                return -1;
        }
        float* dst_ptr = static_cast<float*>([dst contents]);
        if (view.slice_cols == view.full_cols) {
            std::memcpy(dst_ptr, data, len * sizeof(float));
        } else {
            for (size_t r = 0; r < view.rows; ++r) {
                std::memcpy(
                    dst_ptr + r * view.full_cols + view.col_offset,
                    data + r * view.slice_cols,
                    view.slice_cols * sizeof(float)
                );
            }
        }
        if (slot == ZIGMA_SLOT_WEIGHT && p->w_f16 != nil) {
            id<MTLCommandBuffer> cmd = [stage->queue commandBuffer];
            stage->encode_cast_f16(cmd, p->w, p->w_f16, static_cast<uint32_t>(p->len));
            if (!stage->commit_and_wait(cmd, err_buf, err_cap, "upload_param_f16_sync")) {
                return -1;
            }
        }
        return 0;
    }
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
    @autoreleasepool {
        if (!stage || !out_data) {
            set_err(err_buf, err_cap, "Null pointer in download_param");
            return -1;
        }
        auto* mut_stage = const_cast<ZigmaNativeStage*>(stage);
        ParamSliceView view = mut_stage->lookup_param_slice(kind, local_layer_idx);
        if (!view.buf || view.rows * view.slice_cols != len) {
            set_err(err_buf, err_cap, "Invalid parameter kind/layer/length in download_param");
            return -1;
        }
        MetalParamBuf* p = view.buf;
        id<MTLBuffer> src = nil;
        switch (slot) {
            case ZIGMA_SLOT_WEIGHT: src = p->w; break;
            case ZIGMA_SLOT_OPT_M:  src = p->m; break;
            case ZIGMA_SLOT_OPT_V:  src = p->v; break;
            case ZIGMA_SLOT_GRAD:   src = p->grad; break;
            default:
                set_err(err_buf, err_cap, "Invalid parameter slot");
                return -1;
        }
        const float* src_ptr = static_cast<const float*>([src contents]);
        if (view.slice_cols == view.full_cols) {
            std::memcpy(out_data, src_ptr, len * sizeof(float));
        } else {
            for (size_t r = 0; r < view.rows; ++r) {
                std::memcpy(
                    out_data + r * view.slice_cols,
                    src_ptr + r * view.full_cols + view.col_offset,
                    view.slice_cols * sizeof(float)
                );
            }
        }
        return 0;
    }
}

static int32_t run_stage1_forward_common(
    ZigmaNativeStage* stage,
    uint32_t cache_slot,
    const uint32_t* tokens,
    const float* embeddings,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t prefix_len,
    uint32_t vlm_grid,
    float* out_boundary,
    char* err_buf,
    size_t err_cap
) {
    if (!stage || !out_boundary || batch_size == 0 || batch_size > stage->max_batch_size ||
        seq_len == 0 || seq_len > stage->cfg.max_seq_len || cache_slot >= stage->slots.size()) {
        set_err(err_buf, err_cap, "Invalid arguments to Stage-1 forward");
        return -1;
    }
    MetalSlotCache& sc = stage->slots[cache_slot];
    stage->ensure_rope_tables(sc, seq_len, vlm_grid);
    sc.saved_batch_size = batch_size;
    sc.saved_seq_len = seq_len;
    sc.saved_prefix_len = prefix_len;
    sc.saved_vlm_grid = vlm_grid;
    sc.saved_from_tokens = (tokens != nullptr);

    uint32_t total_rows = batch_size * seq_len;
    size_t td_bytes = size_t(total_rows) * size_t(stage->cfg.d_model) * sizeof(float);
    if (tokens) {
        if (!stage->cfg.include_embeddings) {
            set_err(err_buf, err_cap, "Stage does not own token_embeddings");
            return -1;
        }
        std::memcpy([sc.tokens_buf contents], tokens, size_t(total_rows) * sizeof(uint32_t));
    } else if (embeddings) {
        std::memcpy([stage->io_boundary contents], embeddings, td_bytes);
    } else {
        set_err(err_buf, err_cap, "Missing tokens or embeddings input");
        return -1;
    }

    id<MTLCommandBuffer> cmd = [stage->queue commandBuffer];
    id<MTLBuffer> cur_x = stage->x_scratch_a;
    if (tokens) {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        EmbedParams ep{total_rows, stage->cfg.d_model};
        uint32_t total = total_rows * stage->cfg.d_model;
        [enc setComputePipelineState:stage->pso.embed_fwd];
        [enc setBuffer:sc.tokens_buf offset:0 atIndex:0];
        [enc setBuffer:stage->token_embeddings.w offset:0 atIndex:1];
        [enc setBuffer:cur_x offset:0 atIndex:2];
        [enc setBytes:&ep length:sizeof(ep) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(total, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256, std::max<uint32_t>(1, total)), 1, 1)];
        [enc endEncoding];
    } else {
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit copyFromBuffer:stage->io_boundary sourceOffset:0 toBuffer:cur_x destinationOffset:0 size:td_bytes];
        [blit endEncoding];
    }

    id<MTLBuffer> next_x = stage->x_scratch_b;
    for (uint32_t l = 0; l < stage->stage_layers; ++l) {
        stage->encode_layer_forward(cmd, l, sc, cur_x, next_x, batch_size, seq_len, prefix_len);
        std::swap(cur_x, next_x);
    }

    {
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit copyFromBuffer:cur_x sourceOffset:0 toBuffer:stage->io_boundary destinationOffset:0 size:td_bytes];
        [blit endEncoding];
    }

    if (!stage->commit_and_wait(cmd, err_buf, err_cap, "stage1_forward")) {
        return -1;
    }
    std::memcpy(out_boundary, [stage->io_boundary contents], td_bytes);
    return 0;
}

int32_t zigma_native_stage_forward_tokens(
    ZigmaNativeStage* stage,
    uint32_t cache_slot,
    const uint32_t* tokens,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t prefix_len,
    uint32_t vlm_grid,
    float* out_boundary,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        return run_stage1_forward_common(
            stage, cache_slot, tokens, nullptr, batch_size, seq_len, prefix_len, vlm_grid, out_boundary, err_buf, err_cap
        );
    }
}

int32_t zigma_native_stage_forward_embeddings(
    ZigmaNativeStage* stage,
    uint32_t cache_slot,
    const float* input_embeddings,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t prefix_len,
    uint32_t vlm_grid,
    float* out_boundary,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        return run_stage1_forward_common(
            stage, cache_slot, nullptr, input_embeddings, batch_size, seq_len, prefix_len, vlm_grid, out_boundary, err_buf, err_cap
        );
    }
}

int32_t zigma_native_stage_backward_from_boundary(
    ZigmaNativeStage* stage,
    uint32_t cache_slot,
    const float* grad_output,
    uint32_t batch_size,
    uint32_t seq_len,
    uint8_t compute_param_grads,
    float* out_grad_input,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!stage || !grad_output || cache_slot >= stage->slots.size()) {
            set_err(err_buf, err_cap, "Invalid arguments to Stage-1 backward");
            return -1;
        }
        MetalSlotCache& sc = stage->slots[cache_slot];
        if (sc.saved_batch_size != batch_size || sc.saved_seq_len != seq_len ||
            batch_size == 0 || seq_len == 0) {
            set_err(err_buf, err_cap, "Stage-1 cache slot batch/seq_len mismatch");
            return -1;
        }
        uint32_t total_rows = batch_size * seq_len;
        size_t td_bytes = size_t(total_rows) * size_t(stage->cfg.d_model) * sizeof(float);
        std::memcpy([stage->io_boundary contents], grad_output, td_bytes);

        id<MTLCommandBuffer> cmd = [stage->queue commandBuffer];
        {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit copyFromBuffer:stage->io_boundary sourceOffset:0 toBuffer:stage->d_curr destinationOffset:0 size:td_bytes];
            [blit endEncoding];
        }

        for (uint32_t l = stage->stage_layers; l-- > 0;) {
            stage->encode_layer_backward(cmd, l, sc, batch_size, seq_len, sc.saved_prefix_len, compute_param_grads != 0);
        }

        if (sc.saved_from_tokens && compute_param_grads != 0 && stage->cfg.include_embeddings) {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            EmbedParams ep{total_rows, stage->cfg.d_model};
            uint32_t total = total_rows * stage->cfg.d_model;
            [enc setComputePipelineState:stage->pso.embed_bwd];
            [enc setBuffer:sc.tokens_buf offset:0 atIndex:0];
            [enc setBuffer:stage->d_curr offset:0 atIndex:1];
            [enc setBuffer:stage->token_embeddings.grad offset:0 atIndex:2];
            [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(total, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256, std::max<uint32_t>(1, total)), 1, 1)];
            [enc endEncoding];
        }

        if (out_grad_input != nullptr) {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit copyFromBuffer:stage->d_curr sourceOffset:0 toBuffer:stage->io_boundary destinationOffset:0 size:td_bytes];
            [blit endEncoding];
        }

        if (!stage->commit_and_wait(cmd, err_buf, err_cap, "stage1_backward")) {
            return -1;
        }
        if (out_grad_input != nullptr) {
            std::memcpy(out_grad_input, [stage->io_boundary contents], td_bytes);
        }
        return 0;
    }
}

static int32_t count_valid_targets(const int64_t* targets, uint32_t total_rows, uint32_t vocab_size) {
    int32_t valid = 0;
    for (uint32_t i = 0; i < total_rows; ++i) {
        int64_t t = targets[i];
        if (t == -100) continue;
        if (t < 0 || static_cast<uint64_t>(t) >= static_cast<uint64_t>(vocab_size)) {
            return -1;
        }
        ++valid;
    }
    return valid;
}

int32_t zigma_native_stage_forward_backward_stage2(
    ZigmaNativeStage* stage,
    const float* input_activations,
    const int64_t* masked_targets,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t prefix_len,
    uint32_t vlm_grid,
    uint8_t compute_param_grads,
    float* out_loss,
    float* out_grad_input,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!stage || !stage->cfg.include_head || !input_activations || !masked_targets ||
            !out_loss || !out_grad_input || batch_size == 0 || batch_size > stage->max_batch_size ||
            seq_len == 0 || seq_len > stage->cfg.max_seq_len) {
            set_err(err_buf, err_cap, "Invalid arguments to Stage-2 forward/backward");
            return -1;
        }
        uint32_t total_rows = batch_size * seq_len;
        int32_t valid = count_valid_targets(masked_targets, total_rows, stage->cfg.vocab_size);
        if (valid <= 0) {
            set_err(err_buf, err_cap, "Invalid or all-masked targets in Stage-2");
            return -1;
        }
        float inv_valid = 1.0f / static_cast<float>(valid);

        MetalSlotCache& sc = stage->slots[0];
        stage->ensure_rope_tables(sc, seq_len, vlm_grid);

        size_t td_bytes = size_t(total_rows) * size_t(stage->cfg.d_model) * sizeof(float);
        std::memcpy([stage->io_boundary contents], input_activations, td_bytes);
        std::memcpy([stage->targets_buf contents], masked_targets, size_t(total_rows) * sizeof(int64_t));

        id<MTLCommandBuffer> cmd = [stage->queue commandBuffer];
        id<MTLBuffer> cur_x = stage->x_scratch_a;
        {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit copyFromBuffer:stage->io_boundary sourceOffset:0 toBuffer:cur_x destinationOffset:0 size:td_bytes];
            [blit endEncoding];
        }

        id<MTLBuffer> next_x = stage->x_scratch_b;
        for (uint32_t l = 0; l < stage->stage_layers; ++l) {
            stage->encode_layer_forward(cmd, l, sc, cur_x, next_x, batch_size, seq_len, prefix_len);
            std::swap(cur_x, next_x);
        }

        stage->encode_head_loss_and_optional_backward(
            cmd, cur_x, total_rows, inv_valid, true, compute_param_grads != 0
        );

        for (uint32_t l = stage->stage_layers; l-- > 0;) {
            stage->encode_layer_backward(cmd, l, sc, batch_size, seq_len, prefix_len, compute_param_grads != 0);
        }

        {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit copyFromBuffer:stage->d_curr sourceOffset:0 toBuffer:stage->io_boundary destinationOffset:0 size:td_bytes];
            [blit endEncoding];
        }

        if (!stage->commit_and_wait(cmd, err_buf, err_cap, "stage2_forward_backward")) {
            return -1;
        }

        const float* losses = static_cast<const float*>([stage->row_losses contents]);
        double total_loss = 0.0;
        for (uint32_t i = 0; i < total_rows; ++i) {
            total_loss += static_cast<double>(losses[i]);
        }
        *out_loss = static_cast<float>(total_loss);
        std::memcpy(out_grad_input, [stage->io_boundary contents], td_bytes);
        return 0;
    }
}

int32_t zigma_native_stage_forward_backward_full_tokens(
    ZigmaNativeStage* stage,
    const uint32_t* tokens,
    const int64_t* masked_targets,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t prefix_len,
    uint32_t vlm_grid,
    uint8_t compute_param_grads,
    float* out_loss,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!stage || !stage->cfg.include_embeddings || !stage->cfg.include_head ||
            !tokens || !masked_targets || !out_loss || batch_size == 0 ||
            batch_size > stage->max_batch_size || seq_len == 0 || seq_len > stage->cfg.max_seq_len) {
            set_err(err_buf, err_cap, "Invalid arguments to full-token forward/backward");
            return -1;
        }
        uint32_t total_rows = batch_size * seq_len;
        int32_t valid = count_valid_targets(masked_targets, total_rows, stage->cfg.vocab_size);
        if (valid <= 0) {
            set_err(err_buf, err_cap, "Invalid or all-masked targets in full-token step");
            return -1;
        }
        float inv_valid = 1.0f / static_cast<float>(valid);

        MetalSlotCache& sc = stage->slots[0];
        stage->ensure_rope_tables(sc, seq_len, vlm_grid);
        std::memcpy([sc.tokens_buf contents], tokens, size_t(total_rows) * sizeof(uint32_t));
        std::memcpy([stage->targets_buf contents], masked_targets, size_t(total_rows) * sizeof(int64_t));

        id<MTLCommandBuffer> cmd = [stage->queue commandBuffer];
        id<MTLBuffer> cur_x = stage->x_scratch_a;
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            EmbedParams ep{total_rows, stage->cfg.d_model};
            uint32_t total = total_rows * stage->cfg.d_model;
            [enc setComputePipelineState:stage->pso.embed_fwd];
            [enc setBuffer:sc.tokens_buf offset:0 atIndex:0];
            [enc setBuffer:stage->token_embeddings.w offset:0 atIndex:1];
            [enc setBuffer:cur_x offset:0 atIndex:2];
            [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(total, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256, std::max<uint32_t>(1, total)), 1, 1)];
            [enc endEncoding];
        }

        id<MTLBuffer> next_x = stage->x_scratch_b;
        for (uint32_t l = 0; l < stage->stage_layers; ++l) {
            stage->encode_layer_forward(cmd, l, sc, cur_x, next_x, batch_size, seq_len, prefix_len);
            std::swap(cur_x, next_x);
        }

        stage->encode_head_loss_and_optional_backward(
            cmd, cur_x, total_rows, inv_valid, true, compute_param_grads != 0
        );

        for (uint32_t l = stage->stage_layers; l-- > 0;) {
            stage->encode_layer_backward(cmd, l, sc, batch_size, seq_len, prefix_len, compute_param_grads != 0);
        }

        if (compute_param_grads != 0) {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            EmbedParams ep{total_rows, stage->cfg.d_model};
            uint32_t total = total_rows * stage->cfg.d_model;
            [enc setComputePipelineState:stage->pso.embed_bwd];
            [enc setBuffer:sc.tokens_buf offset:0 atIndex:0];
            [enc setBuffer:stage->d_curr offset:0 atIndex:1];
            [enc setBuffer:stage->token_embeddings.grad offset:0 atIndex:2];
            [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(total, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256, std::max<uint32_t>(1, total)), 1, 1)];
            [enc endEncoding];
        }

        if (!stage->commit_and_wait(cmd, err_buf, err_cap, "full_tokens_forward_backward")) {
            return -1;
        }

        const float* losses = static_cast<const float*>([stage->row_losses contents]);
        double total_loss = 0.0;
        for (uint32_t i = 0; i < total_rows; ++i) {
            total_loss += static_cast<double>(losses[i]);
        }
        *out_loss = static_cast<float>(total_loss);
        return 0;
    }
}

int32_t zigma_native_stage_eval_stage1_tokens(
    ZigmaNativeStage* stage,
    const uint32_t* tokens,
    uint32_t batch_size,
    uint32_t seq_len,
    float* out_boundary,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        // Eval runs cleanly on slot 0 (called only between steps when no micro-batches are in flight).
        return run_stage1_forward_common(
            stage, 0, tokens, nullptr, batch_size, seq_len, 0, 0, out_boundary, err_buf, err_cap
        );
    }
}

int32_t zigma_native_stage_eval_stage2_loss(
    ZigmaNativeStage* stage,
    const float* input_activations,
    const int64_t* masked_targets,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t prefix_len,
    uint32_t vlm_grid,
    float* out_loss,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!stage || !stage->cfg.include_head || !input_activations || !masked_targets ||
            !out_loss || batch_size == 0 || batch_size > stage->max_batch_size ||
            seq_len == 0 || seq_len > stage->cfg.max_seq_len) {
            set_err(err_buf, err_cap, "Invalid arguments to Stage-2 eval");
            return -1;
        }
        uint32_t total_rows = batch_size * seq_len;
        int32_t valid = count_valid_targets(masked_targets, total_rows, stage->cfg.vocab_size);
        if (valid <= 0) {
            set_err(err_buf, err_cap, "Invalid or all-masked targets in Stage-2 eval");
            return -1;
        }
        float inv_valid = 1.0f / static_cast<float>(valid);

        MetalSlotCache& sc = stage->slots[0];
        stage->ensure_rope_tables(sc, seq_len, vlm_grid);

        size_t td_bytes = size_t(total_rows) * size_t(stage->cfg.d_model) * sizeof(float);
        std::memcpy([stage->io_boundary contents], input_activations, td_bytes);
        std::memcpy([stage->targets_buf contents], masked_targets, size_t(total_rows) * sizeof(int64_t));

        id<MTLCommandBuffer> cmd = [stage->queue commandBuffer];
        id<MTLBuffer> cur_x = stage->x_scratch_a;
        {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit copyFromBuffer:stage->io_boundary sourceOffset:0 toBuffer:cur_x destinationOffset:0 size:td_bytes];
            [blit endEncoding];
        }

        id<MTLBuffer> next_x = stage->x_scratch_b;
        for (uint32_t l = 0; l < stage->stage_layers; ++l) {
            stage->encode_layer_forward(cmd, l, sc, cur_x, next_x, batch_size, seq_len, prefix_len);
            std::swap(cur_x, next_x);
        }

        stage->encode_head_loss_and_optional_backward(cmd, cur_x, total_rows, inv_valid, false, false);

        if (!stage->commit_and_wait(cmd, err_buf, err_cap, "stage2_eval")) {
            return -1;
        }
        const float* losses = static_cast<const float*>([stage->row_losses contents]);
        double total_loss = 0.0;
        for (uint32_t i = 0; i < total_rows; ++i) {
            total_loss += static_cast<double>(losses[i]);
        }
        *out_loss = static_cast<float>(total_loss);
        return 0;
    }
}

int32_t zigma_native_stage_average_gradients(
    ZigmaNativeStage* stage,
    float divisor,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!stage || !std::isfinite(divisor) || divisor <= 0.0f) {
            set_err(err_buf, err_cap, "Invalid divisor in average_gradients");
            return -1;
        }
        float scale = 1.0f / divisor;
        id<MTLCommandBuffer> cmd = [stage->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:stage->pso.scale_inplace_f32];
        [enc setBytes:&scale length:sizeof(float) atIndex:1];
        for (const auto* param : stage->all_params) {
            uint32_t count = static_cast<uint32_t>(param->len);
            [enc setBuffer:param->grad offset:0 atIndex:0];
            [enc setBytes:&count length:sizeof(uint32_t) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(count, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256, std::max<uint32_t>(1, count)), 1, 1)];
        }
        [enc endEncoding];
        return stage->commit_and_wait(cmd, err_buf, err_cap, "average_gradients") ? 0 : -1;
    }
}

int32_t zigma_native_stage_grad_norm_sq_checked(
    ZigmaNativeStage* stage,
    uint8_t* out_is_finite,
    double* out_norm_sq,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!stage || !out_is_finite || !out_norm_sq) {
            set_err(err_buf, err_cap, "Null pointer in grad_norm_sq_checked");
            return -1;
        }
        uint32_t* flag_ptr = static_cast<uint32_t*>([stage->finite_flag contents]);
        *flag_ptr = 1u;

        id<MTLCommandBuffer> cmd = [stage->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:stage->pso.grad_norm_sq_reduce];
        [enc setBuffer:stage->partial_sq offset:0 atIndex:1];
        [enc setBuffer:stage->finite_flag offset:0 atIndex:2];

        uint32_t offset = 0;
        for (const auto* param : stage->all_params) {
            uint32_t count = static_cast<uint32_t>(param->len);
            uint32_t blocks = static_cast<uint32_t>(std::min<size_t>((param->len + 255) / 256, 512));
            blocks = std::max<uint32_t>(1, blocks);
            GradNormParams gp{count, offset, blocks};
            [enc setBuffer:param->grad offset:0 atIndex:0];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            offset += blocks;
        }
        [enc endEncoding];

        if (!stage->commit_and_wait(cmd, err_buf, err_cap, "grad_norm_sq_checked")) {
            return -1;
        }

        if (*flag_ptr == 0u) {
            *out_is_finite = 0;
            *out_norm_sq = std::numeric_limits<double>::quiet_NaN();
            return 0;
        }
        const float* partials = static_cast<const float*>([stage->partial_sq contents]);
        double total = 0.0;
        for (uint32_t i = 0; i < offset; ++i) {
            float v = partials[i];
            if (!std::isfinite(v)) {
                *out_is_finite = 0;
                *out_norm_sq = std::numeric_limits<double>::quiet_NaN();
                return 0;
            }
            total += static_cast<double>(v);
        }
        if (!std::isfinite(total)) {
            *out_is_finite = 0;
            *out_norm_sq = std::numeric_limits<double>::quiet_NaN();
            return 0;
        }
        *out_is_finite = 1;
        *out_norm_sq = total;
        return 0;
    }
}

int32_t zigma_native_stage_clear_gradients(
    ZigmaNativeStage* stage,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!stage) {
            set_err(err_buf, err_cap, "Null stage in clear_gradients");
            return -1;
        }
        for (auto* param : stage->all_params) {
            std::memset([param->grad contents], 0, param->len * sizeof(float));
        }
        return 0;
    }
}

int32_t zigma_native_stage_adamw_step(
    ZigmaNativeStage* stage,
    const ZigmaNativeAdamWConfig* cfg,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!stage || !cfg) {
            set_err(err_buf, err_cap, "Null argument in adamw_step");
            return -1;
        }
        float b1 = cfg->beta1;
        float b2 = cfg->beta2;
        float inv_c1 = 1.0f / (1.0f - std::pow(b1, static_cast<float>(cfg->step + 1)));
        float inv_c2 = 1.0f / (1.0f - std::pow(b2, static_cast<float>(cfg->step + 1)));

        id<MTLCommandBuffer> cmd = [stage->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:stage->pso.adamw_update];

        for (const auto* param : stage->all_params) {
            uint32_t count = static_cast<uint32_t>(param->len);
            bool has_f16 = (param->w_f16 != nil);
            AdamWKernelParams ap{
                count,
                cfg->learning_rate,
                b1,
                1.0f - b1,
                b2,
                1.0f - b2,
                inv_c1,
                inv_c2,
                cfg->eps,
                cfg->weight_decay,
                cfg->clip_scale,
                has_f16 ? 1u : 0u
            };
            [enc setBuffer:param->w offset:0 atIndex:0];
            [enc setBuffer:param->grad offset:0 atIndex:1];
            [enc setBuffer:param->m offset:0 atIndex:2];
            [enc setBuffer:param->v offset:0 atIndex:3];
            [enc setBuffer:(has_f16 ? param->w_f16 : param->w) offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(count, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(256, std::max<uint32_t>(1, count)), 1, 1)];
        }
        [enc endEncoding];
        return stage->commit_and_wait(cmd, err_buf, err_cap, "adamw_step") ? 0 : -1;
    }
}

} // extern "C"
