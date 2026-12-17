#include "ggml-cuda/common-arch.cuh"
#include "ggml-cuda/common-fastdiv.cuh"
#include "ggml-cuda/common-float.cuh"
#include "ggml-cuda/common-math.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml.h"
#include "topk-moe.cuh"
#include "mmvf.cuh"

#include <cmath>
#include <initializer_list>

// Kernel config struct - passed by value to CUDA kernel
struct topk_moe_config {
    bool  use_sigmoid;
    bool  use_sqrt_softplus;
    bool  with_norm;
    bool  delayed_softmax;
    int   n_groups;
    int   n_group_used;
    float norm_bias;
};

// Warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path.
template <int experts_per_thread, bool use_limit>
__device__ void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = warp_reduce_max<warp_size>(max_val);

    float sum = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = expf(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }

    sum = warp_reduce_sum<warp_size>(sum);

    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? 1.f / (1.f + expf(-vals[i])) : -INFINITY;
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sqrt_softplus_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? sqrtf(vals[i] > 20.0f ? vals[i] : log1pf(expf(vals[i]))) : -INFINITY;
    }
}

// Set -inf for experts outside the top n_group_used groups. Group score is the sum of its top-2 experts (DeepSeek V3).
template <int n_experts, int experts_per_thread>
__device__ void group_mask_warp_inplace(float (&vals)[experts_per_thread], const int n_groups, const int n_group_used, const int lane) {
    const int n_per_group = n_experts / n_groups;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    float score = -INFINITY; // lane g holds the score of group g
    for (int g = 0; g < n_groups; g++) {
        float top1 = -INFINITY;
        float top2 = -INFINITY;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            if ((i * warp_size + lane) / n_per_group == g) {
                top2 = fmaxf(top2, fminf(top1, vals[i]));
                top1 = fmaxf(top1, vals[i]);
            }
        }
#pragma unroll
        for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
            const float o1 = ggml_cuda_shfl_xor(top1, offset, warp_size);
            const float o2 = ggml_cuda_shfl_xor(top2, offset, warp_size);
            top2 = fmaxf(fminf(top1, o1), fmaxf(top2, o2));
            top1 = fmaxf(top1, o1);
        }
        if (lane == g) {
            score = top1 + top2;
        }
    }

    // rank of each group, lower index wins ties
    int rank = 0;
    for (int g = 0; g < n_groups; g++) {
        const float other = ggml_cuda_shfl(score, g, warp_size);
        rank += other > score || (other == score && g < lane);
    }
    const auto keep = ggml_cuda_ballot(lane < n_groups && rank < n_group_used);

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int g = (i * warp_size + lane) / n_per_group;
        if (g >= n_groups || !((keep >> g) & 1)) {
            vals[i] = -INFINITY;
        }
    }
}

static __device__ constexpr int calc_experts_per_thread(int n_experts, int warp_size)
{
    if(n_experts <= warp_size) {
        return 1;
    }
    if(n_experts % warp_size == 0) {
        return n_experts / warp_size;
    }
    return n_experts / warp_size + 1;
}

template <int n_experts, int experts_per_thread>
__device__ __forceinline__ void topk_moe_load_row(const float * logits, float (&wt)[experts_per_thread], const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(experts_per_thread == calc_experts_per_thread(n_experts, warp_size), "bad experts_per_thread");

    // Initialize all slots to -INFINITY
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }

#pragma unroll
    for (int i = 0; i < n_experts; i += warp_size) {
        const int expert  = i + lane;
        wt[i / warp_size] = (n_experts % warp_size == 0 || expert < n_experts) ? logits[expert] : -INFINITY;
    }
}

// gating, top-k selection and weights of one row, one warp per row; wt holds the logits from topk_moe_load_row
template <int n_experts, bool has_bias, int experts_per_thread>
__device__ __forceinline__ void topk_moe_select_row(float (&wt)[experts_per_thread],
                                                    float *                 weights,
                                                    int32_t *               ids,
                                                    const float *           bias,
                                                    const int               n_expert_used,
                                                    const float             clamp_val,
                                                    const float             scale_val,
                                                    const topk_moe_config & config,
                                                    const int               lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(experts_per_thread == calc_experts_per_thread(n_experts, warp_size), "bad experts_per_thread");

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
           sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
        } else if (config.use_sqrt_softplus) {
           sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
        } else {
           softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
        }
    }

    // Sanitize NaN to -FLT_MAX so the iterative argmax produces unique expert IDs.
    // NaN comparisons always return false, which would cause the same expert to be
    // selected repeatedly. -FLT_MAX compares normally and is still excluded by the
    // -INFINITY sentinel used after each selection round.
    // More relevant for the cuBLAS path. See https://github.com/ggml-org/llama.cpp/issues/19659
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    // selection_wt is only needed when bias is present (selection uses wt + bias)
    // when no bias, we use wt directly for both selection and weight values
    [[maybe_unused]] float selection_wt[has_bias ? experts_per_thread : 1];

    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            selection_wt[i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_experts; i += warp_size) {
            const int expert = i + lane;
            selection_wt[i / warp_size] =
                (n_experts % warp_size == 0 || expert < n_experts) ? wt[i / warp_size] + bias[expert] : -INFINITY;
            if (__isnanf(selection_wt[i / warp_size])) {
                selection_wt[i / warp_size] = -FLT_MAX;
            }
        }
    }

    // without bias, masking wt is safe: the matcher ensures the kept groups hold all used experts
    if (config.n_groups > 0) {
        if constexpr (has_bias) {
            group_mask_warp_inplace<n_experts>(selection_wt, config.n_groups, config.n_group_used, lane);
        } else {
            group_mask_warp_inplace<n_experts>(wt, config.n_groups, config.n_group_used, lane);
        }
    }

    //at this point, each thread holds either a portion of the softmax distribution
    //or the raw logits. We do the argmax reduce over n_expert_used, each time marking
    //the expert weight as -inf to exclude from the next iteration

    float wt_sum = 0.f;

    float output_weights[experts_per_thread];

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    ggml_cuda_pdl_lc();
    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = lane;

        if constexpr (has_bias) {
            float max_val_s = selection_wt[0];

#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = lane + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && selection_wt[i] > max_val_s) {
                    max_val    = wt[i];
                    max_val_s  = selection_wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const float val_s  = ggml_cuda_shfl_xor(max_val_s, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }

            if ((max_expert & (warp_size - 1)) == lane) {
                selection_wt[max_expert / warp_size] = -INFINITY;
            }
        } else {
#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = lane + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }

            if ((max_expert & (warp_size - 1)) == lane) {
                wt[max_expert / warp_size] = -INFINITY;
            }
        }

        if ((k & (warp_size - 1)) == lane) {
            output_weights[k / warp_size] = max_val;
        }

        if ((max_expert & (warp_size - 1)) == lane) {
            ids[k] = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if (config.with_norm) {
        wt_sum              = warp_reduce_sum<warp_size>(wt_sum);
        wt_sum              = max(wt_sum, clamp_val) + config.norm_bias;
        const float inv_sum = 1.0f / wt_sum;

        for (int i = 0; i < experts_per_thread; i++) {
            output_weights[i] *= inv_sum;
        }
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, lane);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * warp_size + lane;
        if (idx < n_expert_used) {
            weights[idx] = output_weights[i] * scale_val;
        }
    }
}

/*
    This kernel does the following:
    1. optionally softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models
*/
template <int n_experts, bool has_bias>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * ggml_cuda_get_physical_warp_size(), 1)
__global__ void topk_moe_cuda(const float *         logits,
                              float *               weights,
                              int32_t *             ids,
                              float *               bias,
                              const int             n_rows,
                              const int             n_expert_used,
                              const float           clamp_val,
                              const float           scale_val,
                              const topk_moe_config config) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#if defined(GGML_USE_MUSA)
    // MUSA: every warp of a partially filled block must reach the barrier below.
    const int row = MIN(blockIdx.x * blockDim.y + threadIdx.y, n_rows - 1);
#else
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
#endif // defined(GGML_USE_MUSA)
    if (row >= n_rows) {
        return;
    }

    logits += n_experts * row;
    weights += n_expert_used * row;
    ids += n_experts * row;

    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);

    float wt[experts_per_thread];

    ggml_cuda_pdl_sync();
    topk_moe_load_row<n_experts>(logits, wt, threadIdx.x);

    // Weights and IDs can alias logits, so wait until every row in the block reads its logits.
    __syncthreads();

    topk_moe_select_row<n_experts, has_bias>(wt, weights, ids, bias, n_expert_used, clamp_val, scale_val, config, threadIdx.x);
}

/*
    Router mat-vec + top-k for up to TOPK_MOE_ROUTER_FOLD_MAX_TOKENS tokens in one launch, one block per expert.
    Block b computes logit b of every token with the thread layout, loop and reduction order of mul_mat_vec_f
    (mmvf.cu, F32 weights), so the logits have the same bits as the unfused mat-vec. The last block to arrive
    then runs the top-k with one warp per token. No block waits for another block.
*/
template <int n_experts, bool has_bias>
__launch_bounds__(256, 1)
__global__ void topk_moe_router_fold_cuda(const float *         router,
                                          const float *         x,
                                          float *               logits,
                                          float *               weights,
                                          int32_t *             ids,
                                          float *               bias,
                                          unsigned int *        counter,
                                          const int             ncols2,
                                          const int             stride_row,
                                          const int             stride_col_x2,
                                          const int             n_tokens,
                                          const int             n_expert_used,
                                          const float           clamp_val,
                                          const float           scale_val,
                                          const topk_moe_config config) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int row        = blockIdx.x;
    const int tid        = threadIdx.x;
    const int block_size = blockDim.x;

    __shared__ float buf_iw[warp_size];
    __shared__ int   is_last;

    ggml_cuda_pdl_sync();

    if (block_size > warp_size) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
        }
        __syncthreads();
    }

    float sumf[TOPK_MOE_ROUTER_FOLD_MAX_TOKENS] = {0.0f};

    const float2 * x2 = (const float2 *) (router + int64_t(row)*stride_row);
    const float2 * y2 = (const float2 *) x;

    for (int col2 = tid; col2 < ncols2; col2 += block_size) {
        const float2 tmpx = x2[col2];
#pragma unroll
        for (int j = 0; j < TOPK_MOE_ROUTER_FOLD_MAX_TOKENS; ++j) {
            if (j < n_tokens) {
                const float2 tmpy = y2[j*stride_col_x2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);
            }
        }
    }

    // same template arguments as mul_mat_vec_f with ncols_dst = n_tokens
    const bool lane0_first = block_size > warp_size || n_tokens == 1;
#pragma unroll
    for (int j = 0; j < TOPK_MOE_ROUTER_FOLD_MAX_TOKENS; ++j) {
        if (j >= n_tokens) {
            break;
        }
        sumf[j] = lane0_first ? warp_reduce_sum<warp_size, true>(sumf[j]) : warp_reduce_sum<warp_size, false>(sumf[j]);

        if (block_size > warp_size) {
            if (tid % warp_size == 0) {
                buf_iw[tid/warp_size] = sumf[j];
            }
            __syncthreads();
            if (tid < warp_size) {
                sumf[j] = buf_iw[tid];
                sumf[j] = n_tokens == 1 ? warp_reduce_sum<warp_size, true>(sumf[j]) : warp_reduce_sum<warp_size, false>(sumf[j]);
            }
            __syncthreads();
        }
    }

    // as in mul_mat_vec_f, thread j writes the logit of token j
    if (tid < n_tokens) {
        float value = sumf[0];
#pragma unroll
        for (int j = 1; j < TOPK_MOE_ROUTER_FOLD_MAX_TOKENS; ++j) {
            if (j == tid) {
                value = sumf[j];
            }
        }
        logits[tid*n_experts + row] = value;
        __threadfence();
    }
    __syncthreads();

    if (tid == 0) {
        is_last = atomicAdd(counter, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!is_last) {
        return;
    }

    // all blocks arrived: set the counter back for the next launch, and see their logits
    if (tid == 0) {
        atomicExch(counter, 0u);
    }
    __threadfence();

    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);

    const int warp = tid / warp_size;
    const int lane = tid % warp_size;

    float wt[experts_per_thread];
    if (warp < n_tokens) {
        topk_moe_load_row<n_experts>(logits + warp*n_experts, wt, lane);
    }

    // Weights and IDs can alias logits, so wait until every row reads its logits.
    __syncthreads();

    if (warp < n_tokens) {
        topk_moe_select_row<n_experts, has_bias>(wt, weights + warp*n_expert_used, ids + warp*n_experts, bias,
                                                 n_expert_used, clamp_val, scale_val, config, lane);
    }
}

template<bool has_bias>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 float *                     bias,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used,
                                 const float                 clamp_val,
                                 const float                 scale_val,
                                 const topk_moe_config       config) {
    GGML_ASSERT(!(config.with_norm && config.delayed_softmax) &&
                "delayed softmax is not supported with weight normalization");
    const int    rows_per_block = TOPK_MOE_ROWS_PER_BLOCK;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    dim3         block_dims(warp_size, rows_per_block, 1);
    cudaStream_t stream = ctx.stream();
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    switch (n_expert) {
        case 1:
            ggml_cuda_kernel_launch(topk_moe_cuda<1, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 2:
            ggml_cuda_kernel_launch(topk_moe_cuda<2, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 4:
            ggml_cuda_kernel_launch(topk_moe_cuda<4, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 8:
            ggml_cuda_kernel_launch(topk_moe_cuda<8, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 16:
            ggml_cuda_kernel_launch(topk_moe_cuda<16, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 32:
            ggml_cuda_kernel_launch(topk_moe_cuda<32, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 64:
            ggml_cuda_kernel_launch(topk_moe_cuda<64, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 128:
            ggml_cuda_kernel_launch(topk_moe_cuda<128, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 256:
            ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 288: // StepFun 3.7
            ggml_cuda_kernel_launch(topk_moe_cuda<288, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 384: // DeepSeek V4.1
            ggml_cuda_kernel_launch(topk_moe_cuda<384, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 512:
            ggml_cuda_kernel_launch(topk_moe_cuda<512, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 576:
            ggml_cuda_kernel_launch(topk_moe_cuda<576, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
    }
}

static topk_moe_config topk_moe_make_config(const ggml_tensor *             denom,
                                            const ggml_tensor *             scale,
                                            const ggml_cuda_topk_moe_args & args,
                                            float &                         clamp_val,
                                            float &                         scale_val) {
    scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    // the sum is clamped from below (CLAMP) or gets an additive bias (SCALE with scale 1)
    clamp_val       = -INFINITY;
    float norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = denom != nullptr;
    config.delayed_softmax   = args.delayed_softmax;
    config.n_groups          = args.n_groups;
    config.n_group_used      = args.n_group_used;
    config.norm_bias         = norm_bias;
    return config;
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             denom,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    float *       bias_d    = bias ? (float *) bias->data : nullptr;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    float clamp_val;
    float scale_val;
    const topk_moe_config config = topk_moe_make_config(denom, scale, args, clamp_val, scale_val);

    if (bias) {
        launch_topk_moe_cuda<true>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    } else {
        launch_topk_moe_cuda<false>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids) {
    // must match an instantiation of launch_topk_moe_cuda: a power of 2 up to 512,
    // or one of the non-power-of-2 expert counts of supported models
    const int n_expert = ids->nb[1] / ids->nb[0];
    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 288 && n_expert != 384 && n_expert != 576) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    // the fused kernel reads and writes F32 only
    if (weights->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        const ggml_tensor * softmax  = gating_op;
        float               scale    = 1.0f;
        float               max_bias = 0.0f;

        memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(softmax->src[0])) {
            return false;
        }

        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }

        // don't fuse when masks or sinks are present
        if (softmax->src[1] || softmax->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        ggml_unary_op op = ggml_get_unary_op(gating_op);

        if (op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SOFTPLUS) {
            return false;
        }
    }

    return true;
}

// block size of mul_mat_vec_f (launch_mul_mat_vec_f_cuda in mmvf.cu) for F32 weights; the logits are only the same bits with the same block size
static int topk_moe_router_fold_block_size(const int64_t ncols, const int64_t nrows, const int64_t ncols_dst, const int cc, const int warp_size) {
    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_block_size  = 256;
    if (cc > GGML_CUDA_CC_OFFSET_AMD && cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc) && nrows >= 2048 && (ncols <= 512 || (ncols <= 1024 && ncols_dst == 1))) {
        block_size_best = warp_size;
    }
    return (int) block_size_best;
}

bool ggml_cuda_topk_moe_router_fold_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * router_mm) {
    static const bool disabled = [] {
        const char * env = getenv("GGML_CUDA_NO_ROUTER_FOLD");
        return env != nullptr && atoi(env) != 0;
    }();
    if (disabled) {
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    // RDNA4 is slower with the fold at 256 experts
    if (!GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return false;
    }

    const ggml_tensor * w = router_mm->src[0];
    const ggml_tensor * x = router_mm->src[1];

    if (router_mm->op != GGML_OP_MUL_MAT || w->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
            router_mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(router_mm)) {
        return false;
    }

    const int64_t n_tokens = x->ne[1];
    if (n_tokens < 1 || n_tokens > TOPK_MOE_ROUTER_FOLD_MAX_TOKENS || x->ne[2] != 1 || x->ne[3] != 1 ||
            w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] != x->ne[0]) {
        return false;
    }

    // the layout that mul_mat_vec_f reads as float2
    if (w->nb[0] != sizeof(float) || x->nb[0] != sizeof(float) || w->ne[0] % 2 != 0 ||
            (w->nb[1] / sizeof(float)) % 2 != 0 || (x->nb[1] / sizeof(float)) % 2 != 0 ||
            w->nb[1] % sizeof(float) != 0 || x->nb[1] % sizeof(float) != 0 ||
            (uintptr_t) w->data % (2*sizeof(float)) != 0 || (uintptr_t) x->data % (2*sizeof(float)) != 0) {
        return false;
    }

    // the unfused graph must take mul_mat_vec_f
    if (!ggml_cuda_should_use_mmvf(w, x->type, GGML_TYPE_F32, cc, warp_size, n_tokens, /*mul_mat_id =*/ false)) {
        return false;
    }

    // one warp per token for the top-k
    const int block_size = topk_moe_router_fold_block_size(w->ne[0], w->ne[1], n_tokens, cc, warp_size);
    if (block_size > 256 || n_tokens > block_size / warp_size) {
        return false;
    }

    if (ctx.topk_moe_fold_counters == nullptr) {
        // allocate and clear outside of stream capture only
        cudaStreamCaptureStatus capture_status;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture_status));
        if (capture_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaMalloc((void **) &ctx.topk_moe_fold_counters, GGML_CUDA_MAX_STREAMS*sizeof(unsigned int)));
        CUDA_CHECK(cudaMemsetAsync(ctx.topk_moe_fold_counters, 0, GGML_CUDA_MAX_STREAMS*sizeof(unsigned int), ctx.stream()));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    }

    return true;
}

template <int n_experts, bool has_bias>
static void launch_topk_moe_router_fold(const ggml_cuda_kernel_launch_params & launch_params,
                                        const float * router, const float * x, float * logits, float * weights,
                                        int32_t * ids, float * bias, unsigned int * counter, const int ncols2,
                                        const int stride_row, const int stride_col_x2, const int n_tokens,
                                        const int n_expert_used, const float clamp_val, const float scale_val,
                                        const topk_moe_config config) {
    ggml_cuda_kernel_launch(topk_moe_router_fold_cuda<n_experts, has_bias>, launch_params,
        router, x, logits, weights, ids, bias, counter, ncols2, stride_row, stride_col_x2, n_tokens,
        n_expert_used, clamp_val, scale_val, config);
}

void ggml_cuda_op_topk_moe_router_fold(ggml_backend_cuda_context &     ctx,
                                       ggml_tensor *                   router_mm,
                                       ggml_tensor *                   weights,
                                       ggml_tensor *                   ids,
                                       const ggml_tensor *             denom,
                                       const ggml_tensor *             scale,
                                       const ggml_tensor *             bias,
                                       const ggml_cuda_topk_moe_args & args) {
    const ggml_tensor * w = router_mm->src[0];
    const ggml_tensor * x = router_mm->src[1];

    GGML_ASSERT(w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && router_mm->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    GGML_ASSERT(ctx.topk_moe_fold_counters != nullptr);
    GGML_ASSERT(!args.delayed_softmax);

    const int n_experts = router_mm->ne[0];
    const int n_tokens  = router_mm->ne[1];
    GGML_ASSERT(n_tokens >= 1 && n_tokens <= TOPK_MOE_ROUTER_FOLD_MAX_TOKENS);
    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    float clamp_val;
    float scale_val;
    const topk_moe_config config = topk_moe_make_config(denom, scale, args, clamp_val, scale_val);

    const int cc         = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size  = ggml_cuda_info().devices[ctx.device].warp_size;
    const int block_size = topk_moe_router_fold_block_size(w->ne[0], w->ne[1], n_tokens, cc, warp_size);
    GGML_ASSERT(n_tokens <= block_size / warp_size);

    const float * router_d  = (const float *) w->data;
    const float * x_d       = (const float *) x->data;
    float *       logits_d  = (float *) router_mm->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    float *       bias_d    = bias ? (float *) bias->data : nullptr;
    unsigned int * counter  = ctx.topk_moe_fold_counters + ctx.curr_stream_no;

    const int ncols2        = w->ne[0] / 2;
    const int stride_row    = w->nb[1] / sizeof(float);
    const int stride_col_x2 = x->nb[1] / (2*sizeof(float));

    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(dim3(n_experts, 1, 1), dim3(block_size, 1, 1), 0, ctx.stream());

#define TOPK_MOE_FOLD_CASE(N)                                                                                     \
    case N:                                                                                                       \
        if (bias) {                                                                                               \
            launch_topk_moe_router_fold<N, true>(launch_params, router_d, x_d, logits_d, weights_d, ids_d, bias_d, \
                counter, ncols2, stride_row, stride_col_x2, n_tokens, n_expert_used, clamp_val, scale_val, config); \
        } else {                                                                                                  \
            launch_topk_moe_router_fold<N, false>(launch_params, router_d, x_d, logits_d, weights_d, ids_d, bias_d,\
                counter, ncols2, stride_row, stride_col_x2, n_tokens, n_expert_used, clamp_val, scale_val, config); \
        }                                                                                                         \
        break;

    switch (n_experts) {
        TOPK_MOE_FOLD_CASE(1)
        TOPK_MOE_FOLD_CASE(2)
        TOPK_MOE_FOLD_CASE(4)
        TOPK_MOE_FOLD_CASE(8)
        TOPK_MOE_FOLD_CASE(16)
        TOPK_MOE_FOLD_CASE(32)
        TOPK_MOE_FOLD_CASE(64)
        TOPK_MOE_FOLD_CASE(128)
        TOPK_MOE_FOLD_CASE(256)
        TOPK_MOE_FOLD_CASE(288)
        TOPK_MOE_FOLD_CASE(384)
        TOPK_MOE_FOLD_CASE(512)
        TOPK_MOE_FOLD_CASE(576)
        default:
            GGML_ABORT("fatal error");
    }
#undef TOPK_MOE_FOLD_CASE
}
