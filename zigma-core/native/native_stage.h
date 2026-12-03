#ifndef ZIGMA_NATIVE_STAGE_H
#define ZIGMA_NATIVE_STAGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Opaque handle to a device-resident native GPU training stage
/// (Apple Metal + MPSMatrixMultiplication on macOS, or CUDA + cuBLAS on Linux).
typedef struct ZigmaNativeStage ZigmaNativeStage;

/// Model & stage topology descriptor passed at stage construction.
typedef struct ZigmaNativeStageConfig {
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t num_heads;
    uint32_t num_layers;
    uint32_t d_ff;
    uint32_t max_seq_len;
    uint32_t max_batch_size;     ///< Maximum batch size per forward/backward call (>= 1).
    uint32_t start_layer;
    uint32_t end_layer;
    uint32_t max_in_flight;      ///< Number of Stage-1 activation cache slots (>= 1).
    float rms_norm_eps;
    float rope_theta;
    uint8_t include_embeddings;  ///< 1 if Stage 1 owns token_embeddings.
    uint8_t include_head;        ///< 1 if Stage 2 owns final_norm + lm_head.
    uint8_t amp_fp16;            ///< 1 to enable FP16 mixed-precision linear matmuls (where fast).
    uint8_t reserved;
} ZigmaNativeStageConfig;

/// AdamW hyperparameter bundle.
typedef struct ZigmaNativeAdamWConfig {
    float learning_rate;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    float clip_scale;
    uint64_t step;
} ZigmaNativeAdamWConfig;

/// Parameter identifier for upload/download between Rust `Weights` and GPU buffers.
/// Layer-local index `layer_idx` is in `0..(end_layer - start_layer)` for layer params,
/// and ignored (0) for global params (`TOKEN_EMBEDDINGS`, `FINAL_NORM_GAMMA`, `LM_HEAD`).
typedef enum ZigmaNativeParamKind {
    ZIGMA_PARAM_TOKEN_EMBEDDINGS = 0,
    ZIGMA_PARAM_FINAL_NORM_GAMMA = 1,
    ZIGMA_PARAM_LM_HEAD = 2,
    ZIGMA_PARAM_NORM1_GAMMA = 3,
    ZIGMA_PARAM_ATTN_WQ = 4,
    ZIGMA_PARAM_ATTN_WK = 5,
    ZIGMA_PARAM_ATTN_WV = 6,
    ZIGMA_PARAM_ATTN_WOUT = 7,
    ZIGMA_PARAM_NORM2_GAMMA = 8,
    ZIGMA_PARAM_MLP_WGATE = 9,
    ZIGMA_PARAM_MLP_WUP = 10,
    ZIGMA_PARAM_MLP_WDOWN = 11,
} ZigmaNativeParamKind;

/// Buffer slot selector for parameter upload/download.
typedef enum ZigmaNativeParamSlot {
    ZIGMA_SLOT_WEIGHT = 0,
    ZIGMA_SLOT_OPT_M = 1,
    ZIGMA_SLOT_OPT_V = 2,
    ZIGMA_SLOT_GRAD = 3,
} ZigmaNativeParamSlot;

/// Creates a native GPU training stage. On error returns NULL and writes a
/// NUL-terminated message into `err_buf` (if non-NULL and `err_cap > 0`).
ZigmaNativeStage* zigma_native_stage_create(
    const ZigmaNativeStageConfig* cfg,
    char* err_buf,
    size_t err_cap
);

/// Destroys the stage and releases all GPU buffers, streams, and handles.
void zigma_native_stage_destroy(ZigmaNativeStage* stage);

/// Copies a short human-readable device/backend summary into `out_buf`.
/// Returns 0 on success, non-zero on error.
int32_t zigma_native_stage_device_info(
    const ZigmaNativeStage* stage,
    char* out_buf,
    size_t out_cap
);

/// Returns approximate allocated GPU memory in bytes for telemetry.
uint64_t zigma_native_stage_allocated_bytes(const ZigmaNativeStage* stage);

/// Uploads FP32 data (`len` floats) into a weight or optimizer moment buffer.
int32_t zigma_native_stage_upload_param(
    ZigmaNativeStage* stage,
    uint32_t kind,
    uint32_t local_layer_idx,
    uint32_t slot,
    const float* data,
    size_t len,
    char* err_buf,
    size_t err_cap
);

/// Downloads FP32 data (`len` floats) from a weight, optimizer moment, or grad buffer.
int32_t zigma_native_stage_download_param(
    const ZigmaNativeStage* stage,
    uint32_t kind,
    uint32_t local_layer_idx,
    uint32_t slot,
    float* out_data,
    size_t len,
    char* err_buf,
    size_t err_cap
);

/// Runs Stage 1 forward from token IDs (`[batch_size, seq_len]`), saving per-layer activations
/// in cache slot `cache_slot` (`0..max_in_flight`) and writing `[batch_size * seq_len, d_model]`
/// boundary activations into `out_boundary`.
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
);

/// Runs Stage 1 forward from arbitrary FP32 input embeddings (`[batch_size * seq_len, d_model]`),
/// saving per-layer activations in `cache_slot` and writing boundary activations
/// into `out_boundary`. Used by VLM prefix training and local stage tests.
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
);

/// Runs Stage 1 backward using activations saved in `cache_slot` and upstream
/// boundary gradient `grad_output` (`[batch_size * seq_len, d_model]`).
/// Accumulates parameter gradients in-place on GPU (`compute_param_grads != 0`).
/// If `out_grad_input` is non-NULL, writes `[batch_size * seq_len, d_model]` input gradient there.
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
);

/// Runs Stage 2 forward + chunked LM-head masked cross-entropy + backward in one
/// fused GPU submission.
/// Writes scalar loss into `*out_loss` and `[batch_size * seq_len, d_model]` boundary gradient
/// into `out_grad_input`. Accumulates parameter gradients on GPU when
/// `compute_param_grads != 0`.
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
);

/// Runs a full local model forward + chunked LM-head masked cross-entropy + backward
/// from token IDs (`include_embeddings == 1 && include_head == 1`).
/// Writes scalar loss into `*out_loss` and accumulates all parameter gradients on GPU.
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
);

/// No-grad Stage 1 evaluation forward (`tokens -> out_boundary`).
int32_t zigma_native_stage_eval_stage1_tokens(
    ZigmaNativeStage* stage,
    const uint32_t* tokens,
    uint32_t batch_size,
    uint32_t seq_len,
    float* out_boundary,
    char* err_buf,
    size_t err_cap
);

/// No-grad Stage 2 evaluation forward (`activations + masked_targets -> *out_loss`).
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
);

/// Scales all accumulated parameter gradients on GPU by `1.0 / divisor`.
int32_t zigma_native_stage_average_gradients(
    ZigmaNativeStage* stage,
    float divisor,
    char* err_buf,
    size_t err_cap
);

/// Checks finiteness of all pending parameter gradients and computes their
/// global squared L2 norm in FP64.
int32_t zigma_native_stage_grad_norm_sq_checked(
    ZigmaNativeStage* stage,
    uint8_t* out_is_finite,
    double* out_norm_sq,
    char* err_buf,
    size_t err_cap
);

/// Zeroes all accumulated parameter gradient buffers on GPU.
int32_t zigma_native_stage_clear_gradients(
    ZigmaNativeStage* stage,
    char* err_buf,
    size_t err_cap
);

/// Applies fused in-place AdamW update on GPU (updating weights, m, v, optional FP16
/// shadow weights, and zeroing grad buffers in a single kernel pass).
int32_t zigma_native_stage_adamw_step(
    ZigmaNativeStage* stage,
    const ZigmaNativeAdamWConfig* cfg,
    char* err_buf,
    size_t err_cap
);

#ifdef __cplusplus
}
#endif

#endif // ZIGMA_NATIVE_STAGE_H
