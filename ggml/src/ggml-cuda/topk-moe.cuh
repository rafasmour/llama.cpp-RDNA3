#include "common-context.cuh"
#include "ggml.h"

#include <initializer_list>

// Rows that one CUDA block handles.
#define TOPK_MOE_ROWS_PER_BLOCK 8

// Most tokens for which the router mat-vec can run in the top-k launch (RDNA3).
#define TOPK_MOE_ROUTER_FOLD_MAX_TOKENS 4

struct ggml_cuda_topk_moe_args {
    bool sigmoid{};
    bool sqrt_softplus{};
    bool softmax{};
    bool delayed_softmax{};
    bool prob_bias{};
    bool norm{};
    bool norm_bias{};    // the weight sum gets SCALE (sum + bias) instead of CLAMP
    bool scale{};
    int  n_groups{};     // > 0: pick experts only from the top n_group_used expert groups
    int  n_group_used{};
};

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             denom,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args);

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids);

// RDNA3: router mat-vec (F32 weights, 1..TOPK_MOE_ROUTER_FOLD_MAX_TOKENS tokens) and top-k in one launch.
// The logits are written too and have the same bits as the mul_mat_vec_f result.
bool ggml_cuda_topk_moe_router_fold_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * router_mm);

void ggml_cuda_op_topk_moe_router_fold(ggml_backend_cuda_context &     ctx,
                                       ggml_tensor *                   router_mm,
                                       ggml_tensor *                   weights,
                                       ggml_tensor *                   ids,
                                       const ggml_tensor *             denom,
                                       const ggml_tensor *             scale,
                                       const ggml_tensor *             bias,
                                       const ggml_cuda_topk_moe_args & args);
