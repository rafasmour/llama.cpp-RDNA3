#include "common-arch.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "mmvq.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

// T: the type of the input and the result, the weights and the bias are F32
template <typename T, bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv(const T * src0_ptr, const float * src1_ptr,
                                const float * bias_ptr,
                                const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                T * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const T     * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    T           * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const T *     x_block = (const T *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    T *           y_block = (T *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(T);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = ggml_cuda_cast<float>(x_block[tid * stride_x + j]);
            }
        } else {
            x[(i - 1) % d_conv] = ggml_cuda_cast<float>(x_block[tid * stride_x + i + d_conv - 1]);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf);
    }
}

template <typename T, bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token(const T * __restrict__ src0, const float * __restrict__ src1,
                                           const float * __restrict__ bias,
                                           const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                           const int src1_nb1, T * __restrict__ dst, const int dst_nb0,
                                           const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const T *     x_block = (const T *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                         bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    T *           y_block =
        (T *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(T);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = ggml_cuda_cast<float>(x_block[row * stride_x + col]);
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if ((size_t) idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf);
    }
}

// the arithmetic of ssm_conv<float, true, ...>, column k of [window | x] is read from where it is stored
template <size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_state_f32(const ggml_cuda_ssm_conv_state args, const float * w_ptr, const int src1_nb1,
                                          float * dst, const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const float * w_block = w_ptr + bidy * split_d_inner * stride_w;
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq   = args.state + bidx * args.state_ss + c * args.state_sc;
    const float * x_seq   = args.x + bidx * args.x_ss + c;

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    // the store can write the columns of the window, read them first
    float win[d_conv - 1];
#pragma unroll
    for (size_t j = 0; j < d_conv - 1; j++) {
        const int64_t jc = args.cols ? args.cols[bidx * args.cols_ss + j] : j;
        win[j] = s_seq[jc * args.state_sj];
    }

    const auto col = [&](const int64_t k) -> float {
        return k < (int64_t) d_conv - 1 ? win[k] : x_seq[(k - ((int64_t) d_conv - 1)) * args.x_st];
    };

    const float b = 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = col(j);
            }
        } else {
            x[(i - 1) % d_conv] = col(i + d_conv - 1);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_op_silu_single(sumf);
    }

    float *       store = args.store + bidx * args.store_ss + c * args.store_sc;
    const int64_t first = (int64_t) d_conv - 1 + n_t - args.n_dst;
    for (int64_t k = 0; k < args.n_dst; k++) {
        store[k * args.store_sj] = col(first + k);
    }
}

// ssm_conv of a few tokens and the product with a gate of the same shape (LFM2 short conv).
// do_quantize: also write the result as q8_1 blocks, as quantize_q8_1 would for the mat-vec that reads it
// (a warp holds the values of one block, a row of the copy has q8_1_row_blocks blocks)
template <size_t split_d_inner, size_t d_conv, bool do_quantize>
static __global__ void ssm_conv_mul_f32(const float * src0_ptr, const float * src1_ptr, const float * gate_ptr,
                                        const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                        const int gate_nb1, const int gate_nb2,
                                        float * dst_ptr, const int dst_nb1, const int dst_nb2,
                                        const int n_t, const int q8_1_row_blocks, void * q8_1) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT gate = gate_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int col  = bidy * split_d_inner + tid;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    const float * g_block = (const float *) ((const char *) gate + bidx * gate_nb2) + col;
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2) + col;

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_g = gate_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    for (int i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }

        const float v = g_block[i * stride_g] * sumf;
        y_block[i * stride_y] = v;

        if constexpr (do_quantize) {
            // same arithmetic as quantize_q8_1
            const float  amax = warp_reduce_max<QK8_1>(fabsf(v));
            const float  d    = amax / 127.0f;
            const int8_t q    = amax == 0.0f ? 0 : roundf(v / d);
            const int    sum  = warp_reduce_sum<QK8_1>((int) q);

            block_q8_1 * y   = (block_q8_1 *) q8_1 + (int64_t) (bidx * n_t + i) * q8_1_row_blocks + col / QK8_1;
            const int    iqs = col % QK8_1;
            y->qs[iqs] = q;
            if (iqs == 0) {
                y->ds = make_half2(d, d * sum);
            }
        }
    }
}

void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst) {
    const int64_t nc  = conv_w->ne[0];
    const int64_t nr  = silu_dst->ne[0];
    const int64_t n_t = silu_dst->ne[1];
    const int64_t n_s = silu_dst->ne[2];

    const int threads = 128;

    GGML_ASSERT(nc == 4 && n_t <= 32 && nr % threads == 0);
    GGML_ASSERT(args.n_dst >= 1 && args.n_dst <= nc - 1 + n_t);
    GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
    GGML_ASSERT(silu_dst->type == GGML_TYPE_F32 && silu_dst->nb[0] == sizeof(float));

    const dim3 blocks(n_s, nr / threads, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(ssm_conv_state_f32<threads, 4>, launch_params, args, (const float *) conv_w->data, (int) conv_w->nb[1],
                            (float *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
}

template <typename T, bool apply_silu>
static void ssm_conv_cuda(const T * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                          const int src0_nb2, const int src1_nb1, T * dst, const int dst_nb0, const int dst_nb1,
                          const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                          const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv<T, apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token<T, apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * ggml_element_size(src0));

    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == src0->type);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    auto launch = [&](auto type_tag) {
        using T = decltype(type_tag);
        const T * src0_d = (const T *) src0->data;
        T *       dst_d  = (T *) out->data;
        if (fuse_silu) {
            ssm_conv_cuda<T, true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                                   out->nb[2], nc, nr, n_t, n_s, stream);
        } else {
            ssm_conv_cuda<T, false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                                    out->nb[2], nc, nr, n_t, n_s, stream);
        }
    };

    switch (src0->type) {
        case GGML_TYPE_F32:  launch(float{});       break;
        case GGML_TYPE_BF16: launch(nv_bfloat16{}); break;
        default: GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }
}

#define CUDA_SSM_CONV_MUL_BLOCK_SIZE 128

bool ggml_cuda_can_ssm_conv_mul(const ggml_tensor * conv, const ggml_tensor * mul) {
    const ggml_tensor * src0 = conv->src[0];
    const ggml_tensor * src1 = conv->src[1];
    const ggml_tensor * gate = mul->src[0] == conv ? mul->src[1] : mul->src[0];
    const int64_t       nc   = src1->ne[0];

    if (gate == conv || conv->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 ||
            src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32) {
        return false;
    }
    // the kernel sizes of ssm_conv_f32_cuda, a few tokens
    if ((nc != 3 && nc != 4 && nc != 5 && nc != 7 && nc != 9 && nc != 15) || conv->ne[1] > 32 || conv->ne[3] != 1 ||
            conv->ne[0] % CUDA_SSM_CONV_MUL_BLOCK_SIZE != 0) {
        return false;
    }
    if (!ggml_are_same_shape(gate, conv) || !ggml_are_same_shape(mul, conv) || !ggml_is_contiguous(mul)) {
        return false;
    }
    return src0->nb[0] == sizeof(float) && src0->nb[1] == src0->ne[0] * sizeof(float) && src1->nb[0] == sizeof(float) &&
           gate->nb[0] == sizeof(float) && gate->nb[1] % sizeof(float) == 0 && gate->nb[2] % sizeof(float) == 0;
}

void ggml_cuda_op_ssm_conv_mul(ggml_backend_cuda_context & ctx, ggml_tensor * conv, ggml_tensor * mul, const ggml_tensor * q8_1_src1) {
    const ggml_tensor * src0 = conv->src[0]; // conv_x
    const ggml_tensor * src1 = conv->src[1]; // conv1d.weight
    const ggml_tensor * gate = mul->src[0] == conv ? mul->src[1] : mul->src[0];

    const int64_t nc  = src1->ne[0]; // d_conv
    const int64_t nr  = mul->ne[0];  // d_inner
    const int     n_t = mul->ne[1];  // tokens per sequence
    const int     n_s = mul->ne[2];  // number of sequences in the batch

    GGML_ASSERT(src0->ne[1] == nr && nr % CUDA_SSM_CONV_MUL_BLOCK_SIZE == 0);

    // The next quantized mat-vec reads the result as q8_1 blocks: write them here, into the cache that it looks up.
    void *  q8_1 = nullptr;
    int64_t q_args[8];
    if (q8_1_src1 != nullptr) {
        GGML_ASSERT(q8_1_src1->data == mul->data && q8_1_src1->ne[0] == nr && ggml_nelements(q8_1_src1) == ggml_nelements(mul));
        ggml_cuda_mmvq_q8_1_args(q8_1_src1, q_args);
        ctx.q8_1_cache.clear();
        ctx.q8_1_cache.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(
            ctx.pool(), q_args[7]*q_args[6]*q_args[5]*q_args[4] * sizeof(block_q8_1) / QK8_1);
        q8_1 = ctx.q8_1_cache.buf->get();
    }
    const int q8_1_row_blocks = GGML_PAD(nr, MATRIX_ROW_PADDING) / QK8_1;

    const dim3 blocks(n_s, nr / CUDA_SSM_CONV_MUL_BLOCK_SIZE, 1);
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(blocks, CUDA_SSM_CONV_MUL_BLOCK_SIZE, 0, ctx.stream());

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        const auto launch = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, launch_params,
                (const float *) src0->data, (const float *) src1->data, (const float *) gate->data,
                (int) src0->nb[1], (int) src0->nb[2], (int) src1->nb[1], (int) gate->nb[1], (int) gate->nb[2],
                (float *) mul->data, (int) mul->nb[1], (int) mul->nb[2], n_t, q8_1_row_blocks, q8_1);
        };
        if (q8_1 != nullptr) {
            launch(ssm_conv_mul_f32<CUDA_SSM_CONV_MUL_BLOCK_SIZE, kNC, true>);
        } else {
            launch(ssm_conv_mul_f32<CUDA_SSM_CONV_MUL_BLOCK_SIZE, kNC, false>);
        }
    };

    switch (nc) {
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 3, 4, 5, 7, 9, 15 right now.");
    }

    if (q8_1_src1 != nullptr) {
        ctx.q8_1_cache.set(q8_1_src1, q_args, mul);
    }
}

// the element-wise tail of a causal convolution with input-dependent taps per head (Inkling 2):
//   dst = (cur + base + sum_j x[t + row_j] * tap_j[head, t]) * scale + bias
// x is time major, [n_rows, n_channels, n_seqs] with n_rows = n_conv - 1 + n_seq_tokens; the products and sums keep the
// order and the rounding of the separate MUL and ADD nodes
static __global__ void dyn_conv_tail_f32(const float * __restrict__ x, const float * __restrict__ base, const float * __restrict__ cur,
        const ggml_cuda_dyn_conv_taps taps, float * __restrict__ dst,
        const int n_channels, const int n_seq_tokens, const int n_rows, const int head_dim, const int64_t n,
        const float scale, const float bias) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int     c   = i % n_channels;
    const int64_t t   = i / n_channels;
    const int64_t seq = t / n_seq_tokens;
    const int     tt  = t % n_seq_tokens;
    const int     h   = c / head_dim;

    const float * xc = x + (seq*n_channels + c)*n_rows + tt;

    float acc = base[i];
    for (int j = 0; j < taps.n; ++j) {
        const float tap = taps.data[j][h*taps.nb1[j] + tt*taps.nb2[j] + seq*taps.nb3[j]];
        acc = __fadd_rn(acc, __fmul_rn(xc[taps.row[j]], tap));
    }
    dst[i] = __fadd_rn(cur[i], acc)*scale + bias;
}

void ggml_cuda_op_dyn_conv_tail(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * base, const ggml_tensor * cur,
        const ggml_cuda_dyn_conv_taps & taps, const int head_dim, const ggml_tensor * scale_node, ggml_tensor * dst) {
    const int     n_channels   = dst->ne[0];
    const int     n_rows       = x->ne[0];
    const int     n_seq_tokens = n_rows - taps.n_conv + 1;
    const int64_t n            = ggml_nelements(dst);

    const float scale = ggml_get_op_params_f32(scale_node, 0);
    const float bias  = ggml_get_op_params_f32(scale_node, 1);

    const int block_size = 256;
    const int64_t n_blocks = (n + block_size - 1) / block_size;
    GGML_ASSERT(n_blocks <= INT_MAX);
    dyn_conv_tail_f32<<<n_blocks, block_size, 0, ctx.stream()>>>((const float *) x->data, (const float *) base->data, (const float *) cur->data,
        taps, (float *) dst->data, n_channels, n_seq_tokens, n_rows, head_dim, n, scale, bias);
}
