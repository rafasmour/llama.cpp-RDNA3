#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "fwht.cuh"

#include <climits>

// wide FWHT blocks use one row per thread block with this many threads
#define GGML_CUDA_FWHT_BLOCK_NT 256

template <int N, typename T>
__launch_bounds__(4*ggml_cuda_get_physical_warp_size(), 1)
__global__ void fwht_cuda(const T * src, float * dst, const int64_t n_rows, const float scale) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;

    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    static constexpr int el_w = N / warp_size;
    float     reg[el_w];
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = ggml_cuda_cast<float>(src[i * warp_size + lane]) * scale;
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];

                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst[i * warp_size + lane] = reg[i];
    }
}

// Wide blocks: one row per thread block instead of per warp, so each thread keeps N/NT
// values rather than N/32. Stages below the warp width still shuffle, those up to the
// block width go through shared memory, and the rest stay in registers.
template <int N, int NT, typename T>
__launch_bounds__(NT, 1)
__global__ void fwht_cuda_block(const T * src, float * dst, const int64_t n_rows, const float scale) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int NE        = N / NT;
    static_assert(NE >= 1 && N % NT == 0 && NT % warp_size == 0, "bad FWHT block shape");

    __shared__ float s[N];

    const int64_t r = blockIdx.x;
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;

    ggml_cuda_pdl_sync();

    float reg[NE];
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        reg[i] = ggml_cuda_cast<float>(src[i * NT + tid]) * scale;
    }

    // stages within a warp: partner differs in the lane bits
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

    // stages across warps: partner differs in the thread-index bits above the lane
#pragma unroll
    for (int h = warp_size; h < NT; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            s[j * NT + tid] = reg[j];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = s[j * NT + (tid ^ h)];
            reg[j] = (tid & h) == 0 ? val + val2 : val2 - val;
        }
        __syncthreads();
    }

    // stages above the block width: partner is another register of the same thread
#pragma unroll
    for (int h = NT; h < N; h *= 2) {
        const int step = h / NT;
#pragma unroll
        for (int j = 0; j < NE; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < NE; ++i) {
        dst[i * NT + tid] = reg[i];
    }
}

template <typename T>
static bool ggml_cuda_op_fwht_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    const int     n    = src->ne[0];
    const int64_t rows = ggml_nrows(src);

    const T *     src_d = (const T *) src->data;
    float *       dst_d = (float *) dst->data;

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int rows_per_block = 4;

    const int64_t num_blocks = (rows + rows_per_block - 1) / rows_per_block;

    cudaStream_t                         stream = ctx.stream();
    dim3                                 grid_dims(num_blocks, 1, 1);
    dim3                                 block_dims(warp_size, rows_per_block, 1);
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    const float scale = 1 / sqrtf(n);

    switch (n) {
        case 64:
            ggml_cuda_kernel_launch(fwht_cuda<64, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        case 128:
            ggml_cuda_kernel_launch(fwht_cuda<128, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        case 256:
            ggml_cuda_kernel_launch(fwht_cuda<256, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        case 512:
            ggml_cuda_kernel_launch(fwht_cuda<512, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        default:
            break;
    }

    // wide blocks: one row per thread block
    {
        constexpr int nt = GGML_CUDA_FWHT_BLOCK_NT;

        dim3 grid_dims_w(rows, 1, 1);
        dim3 block_dims_w(nt, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params_w =
            ggml_cuda_kernel_launch_params(grid_dims_w, block_dims_w, 0, stream);

        switch (n) {
            case 1024:
                ggml_cuda_kernel_launch(fwht_cuda_block<1024, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
            case 2048:
                ggml_cuda_kernel_launch(fwht_cuda_block<2048, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
            case 4096:
                ggml_cuda_kernel_launch(fwht_cuda_block<4096, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
#if !defined(GGML_USE_MUSA)
            // 32 KB of shared memory, above the MUSA limit; falls back there
            case 8192:
                ggml_cuda_kernel_launch(fwht_cuda_block<8192, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
#endif // !defined(GGML_USE_MUSA)
            default:
                return false;
        }
    }
}

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op) {
    const struct ggml_tensor * a = op->src[0];
    const struct ggml_tensor * b = op->src[1];

    return op->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
           a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
           ggml_are_same_shape(b, op);
}

bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_shape(src, dst));
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    switch (src->type) {
        case GGML_TYPE_F32:
            return ggml_cuda_op_fwht_impl<float>(ctx, src, dst);
        case GGML_TYPE_F16:
            return ggml_cuda_op_fwht_impl<half>(ctx, src, dst);
        default:
            return false;
    }
}

// quantization of one block of 32 values held by the 32 lanes of a warp (value v of lane l is element l of the block),
// the arithmetic of quantize_f32_q8_0_block / quantize_f32_q4_0_block
template <typename block_t>
static __device__ __forceinline__ void fwht_quantize_block_warp(const float v, block_t * y, const int lane) {
    constexpr int warp_size = 32;
    const float amax = warp_reduce_max<32>(fabsf(v));
    if constexpr (std::is_same_v<block_t, block_q8_0>) {
        const float d  = amax / ((1 << 7) - 1);
        const float id = d ? 1.0f/d : 0.0f;
        y->qs[lane] = roundf(v*id);
        if (lane == 0) {
            y->d = d;
        }
    } else {
        static_assert(std::is_same_v<block_t, block_q4_0>, "unsupported block type");
        // the value of the first element with the largest magnitude
        int first = fabsf(v) == amax ? lane : warp_size;
#pragma unroll
        for (int offset = warp_size/2; offset > 0; offset >>= 1) {
            first = min(first, ggml_cuda_shfl_xor(first, offset, warp_size));
        }
        const float vfirst = ggml_cuda_shfl(v, first < warp_size ? first : 0, warp_size);
        const float vmax   = amax == 0.0f ? 0.0f : vfirst;
        const float d  = vmax / -8;
        const float id = d ? 1.0f/d : 0.0f;
        const float v_hi = ggml_cuda_shfl_xor(v, QK4_0/2, warp_size);
        if (lane < QK4_0/2) {
            const float x0 = v*id;
            const float x1 = v_hi*id;

            const uint8_t xi0 = min(15, (int8_t)(x0 + 8.5f));
            const uint8_t xi1 = min(15, (int8_t)(x1 + 8.5f));

            y->qs[lane] = xi0 | (xi1 << 4);
        }
        if (lane == 0) {
            y->d = d;
        }
    }
}

// FWHT of rows of N values, quantized to q8_0 / q4_0 and stored as rows of a K/V cache (MUL_MAT Hadamard + SET_ROWS).
// One warp per FWHT row as in fwht_cuda; quantization block j is register j of the 32 lanes. The arithmetic is that of
// fwht_cuda followed by k_set_rows_quant, so the stored blocks are the same.
template <int N, typename block_t, typename idx_t>
__launch_bounds__(4*ggml_cuda_get_physical_warp_size(), 1)
__global__ void fwht_set_rows_q(const float * src, const idx_t * idxs, char * dst, const int64_t n_rows,
                                const int rows_per_idx, const int64_t nb_dst_row, const float scale) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    if constexpr (warp_size != 32) {
        GGML_UNUSED_VARS(src, idxs, dst, n_rows, rows_per_idx, nb_dst_row, scale);
        NO_DEVICE_CODE;
    } else {
        const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
        if (r >= n_rows) {
            return;
        }
        src += r * N;

        static constexpr int el_w = N / warp_size;
        float     reg[el_w];
        const int lane = threadIdx.x;

        ggml_cuda_pdl_sync();
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            reg[i] = src[i * warp_size + lane] * scale;
        }

#pragma unroll
        for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
            for (int j = 0; j < el_w; j++) {
                const float val  = reg[j];
                const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);

                reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
            }
        }

#pragma unroll
        for (int h = warp_size; h < N; h *= 2) {
            const int step = h / warp_size;
#pragma unroll
            for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
                for (int k = 0; k < step; k++) {
                    const float x = reg[j + k];
                    const float y = reg[j + k + step];

                    reg[j + k]        = x + y;
                    reg[j + k + step] = x - y;
                }
            }
        }

        const int64_t t     = r / rows_per_idx;
        const int     c     = (int) (r - t * rows_per_idx);
        block_t *     y_row = (block_t *) (dst + (int64_t) idxs[t] * nb_dst_row) + c * (N / 32);

#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            fwht_quantize_block_warp(reg[j], y_row + j, lane);
        }
    }
}

template <typename block_t, typename idx_t>
static bool ggml_cuda_op_fwht_set_rows_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * set_rows, const int rows_per_idx) {
    const int     n      = x->ne[0];
    const int64_t n_rows = ggml_nrows(x);

    const float * x_d   = (const float *) x->data;
    const idx_t * idx_d = (const idx_t *) set_rows->src[1]->data;
    char        * dst_d = (char *) set_rows->data;

    const int rows_per_block = 4;
    const dim3 grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    const dim3 block_dims(32, rows_per_block, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    const float scale = 1 / sqrtf(n);

    switch (n) {
        case 64:
            ggml_cuda_kernel_launch(fwht_set_rows_q<64, block_t, idx_t>, launch_params, x_d, idx_d, dst_d, n_rows, rows_per_idx, (int64_t) set_rows->nb[1], scale);
            return true;
        case 128:
            ggml_cuda_kernel_launch(fwht_set_rows_q<128, block_t, idx_t>, launch_params, x_d, idx_d, dst_d, n_rows, rows_per_idx, (int64_t) set_rows->nb[1], scale);
            return true;
        case 256:
            ggml_cuda_kernel_launch(fwht_set_rows_q<256, block_t, idx_t>, launch_params, x_d, idx_d, dst_d, n_rows, rows_per_idx, (int64_t) set_rows->nb[1], scale);
            return true;
        case 512:
            ggml_cuda_kernel_launch(fwht_set_rows_q<512, block_t, idx_t>, launch_params, x_d, idx_d, dst_d, n_rows, rows_per_idx, (int64_t) set_rows->nb[1], scale);
            return true;
        default:
            return false;
    }
}

// x: the F32 rows of the Hadamard MUL_MAT (src1), set_rows: the SET_ROWS that stores its result (through views)
bool ggml_cuda_op_fwht_set_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * set_rows) {
    const ggml_tensor * rows = set_rows->src[0];
    const ggml_tensor * idx  = set_rows->src[1];

    const int n = x->ne[0];
    if (ggml_cuda_info().devices[ctx.device].warp_size != 32 || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
            (n != 64 && n != 128 && n != 256 && n != 512)) {
        return false;
    }
    // 2D rows and indices only, every stored row made of whole FWHT rows
    if (rows->ne[2] != 1 || rows->ne[3] != 1 || idx->ne[1] != 1 || idx->ne[2] != 1 || !ggml_is_contiguous(idx) ||
            set_rows->ne[2] != 1 || set_rows->ne[3] != 1 || rows->ne[0] % n != 0 || idx->ne[0] != rows->ne[1] ||
            ggml_nrows(x) != (rows->ne[0] / n) * rows->ne[1] || set_rows->nb[0] != ggml_type_size(set_rows->type)) {
        return false;
    }
    const int rows_per_idx = rows->ne[0] / n;

    if (set_rows->type == GGML_TYPE_Q8_0) {
        return idx->type == GGML_TYPE_I64 ? ggml_cuda_op_fwht_set_rows_impl<block_q8_0, int64_t>(ctx, x, set_rows, rows_per_idx)
                                          : ggml_cuda_op_fwht_set_rows_impl<block_q8_0, int32_t>(ctx, x, set_rows, rows_per_idx);
    }
    if (set_rows->type == GGML_TYPE_Q4_0) {
        return idx->type == GGML_TYPE_I64 ? ggml_cuda_op_fwht_set_rows_impl<block_q4_0, int64_t>(ctx, x, set_rows, rows_per_idx)
                                          : ggml_cuda_op_fwht_set_rows_impl<block_q4_0, int32_t>(ctx, x, set_rows, rows_per_idx);
    }
    return false;
}

// RMS norm without weight of each head row (V of Gemma 4 / Inkling 2), FWHT of its NROT-value rows, quantized and stored as cache
// rows: rms_norm_f32 (vector path with the same block size) + fwht_cuda + k_set_rows_quant in one kernel, with the same arithmetic.
template <int HEAD, int NROT, int BLOCK, typename block_t, typename idx_t>
__launch_bounds__(BLOCK, 1)
__global__ void rms_norm_fwht_set_rows_q(const float * x, const idx_t * idxs, char * dst, const int nheads, const int64_t nb_dst_row,
                                         const float eps, const float scale_h) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    if constexpr (warp_size != 32) {
        GGML_UNUSED_VARS(x, idxs, dst, nheads, nb_dst_row, eps, scale_h);
        NO_DEVICE_CODE;
    } else {
        static_assert(HEAD % NROT == 0 && HEAD/4 <= BLOCK && BLOCK % 32 == 0 && (HEAD/NROT) % (BLOCK/32) == 0, "bad shape");
        constexpr int n4     = HEAD/4;
        constexpr int nwarps = BLOCK/32;
        constexpr int el_w   = NROT/32;

        __shared__ float s_sum[32];
        __shared__ float4 s_row[n4];

        const int row = blockIdx.x;
        const int tid = threadIdx.x;

        ggml_cuda_pdl_sync();

        const float4 * x4 = (const float4 *) (x + (int64_t) row*HEAD);
        float4 xs  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float  tmp = 0.0f;
        if (tid < n4) {
            xs  = x4[tid];
            tmp = xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
        }
        tmp = block_reduce<block_reduce_method::SUM, BLOCK>(tmp, s_sum);
        const float scale = rsqrtf(tmp / HEAD + eps);
        if (tid < n4) {
            s_row[tid] = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        }
        __syncthreads();

        const float * v    = (const float *) s_row;
        const int     lane = tid % 32;
        const int     warp = tid / 32;
        const int     t    = row / nheads;
        const int     h    = row - t*nheads;
        block_t * y_head = (block_t *) (dst + (int64_t) idxs[t]*nb_dst_row) + h*(HEAD/32);

#pragma unroll
        for (int rr = warp; rr < HEAD/NROT; rr += nwarps) {
            float reg[el_w];
#pragma unroll
            for (int i = 0; i < el_w; ++i) {
                reg[i] = v[rr*NROT + i*32 + lane] * scale_h;
            }
#pragma unroll
            for (int hh = 1; hh < 32; hh *= 2) {
#pragma unroll
                for (int j = 0; j < el_w; j++) {
                    const float val  = reg[j];
                    const float val2 = ggml_cuda_shfl_xor(val, hh, 32);
                    reg[j] = (lane & hh) == 0 ? val + val2 : val2 - val;
                }
            }
#pragma unroll
            for (int hh = 32; hh < NROT; hh *= 2) {
                const int step = hh / 32;
#pragma unroll
                for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
                    for (int k = 0; k < step; k++) {
                        const float a = reg[j + k];
                        const float b = reg[j + k + step];
                        reg[j + k]        = a + b;
                        reg[j + k + step] = a - b;
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < el_w; ++j) {
                fwht_quantize_block_warp(reg[j], y_head + rr*(NROT/32) + j, lane);
            }
        }
    }
}

template <typename block_t, typename idx_t>
static bool ggml_cuda_op_rms_norm_fwht_set_rows_impl(ggml_backend_cuda_context & ctx, const float * x, const idx_t * idx, char * dst,
        const int head, const int nrot, const int nheads, const int nrows, const int64_t nb_dst_row, const float eps) {
    const dim3 grid_dims(nrows, 1, 1);
    const float scale_h = 1 / sqrtf(nrot);
    cudaStream_t stream = ctx.stream();
    // block sizes of rms_norm_f32_dispatch for HEAD/4 float4 values
    if (head == 256 && nrot == 64) {
        ggml_cuda_kernel_launch(rms_norm_fwht_set_rows_q<256, 64, 128, block_t, idx_t>,
            ggml_cuda_kernel_launch_params(grid_dims, dim3(128, 1, 1), 0, stream), x, idx, dst, nheads, nb_dst_row, eps, scale_h);
        return true;
    }
    if (head == 512 && nrot == 64) {
        ggml_cuda_kernel_launch(rms_norm_fwht_set_rows_q<512, 64, 128, block_t, idx_t>,
            ggml_cuda_kernel_launch_params(grid_dims, dim3(128, 1, 1), 0, stream), x, idx, dst, nheads, nb_dst_row, eps, scale_h);
        return true;
    }
    if (head == 128 && nrot == 64) {
        ggml_cuda_kernel_launch(rms_norm_fwht_set_rows_q<128, 64, 32, block_t, idx_t>,
            ggml_cuda_kernel_launch_params(grid_dims, dim3(32, 1, 1), 0, stream), x, idx, dst, nheads, nb_dst_row, eps, scale_h);
        return true;
    }
    return false;
}

bool ggml_cuda_op_rms_norm_fwht_set_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * norm, const ggml_tensor * mm, const ggml_tensor * set_rows) {
    const ggml_tensor * x    = norm->src[0];
    const ggml_tensor * rows = set_rows->src[0];
    const ggml_tensor * idx  = set_rows->src[1];

    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));

    const int64_t head   = x->ne[0];
    const int64_t nheads = x->ne[1];
    const int64_t ntok   = x->ne[2];
    const int64_t nrot   = mm->src[1]->ne[0];
    if (ggml_cuda_info().devices[ctx.device].warp_size != 32 || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[3] != 1 ||
            !ggml_cuda_is_aligned(x, 16) || rows->ne[0] != head*nheads || rows->ne[1] != ntok || rows->ne[2] != 1 || rows->ne[3] != 1 ||
            idx->ne[0] != ntok || idx->ne[1] != 1 || idx->ne[2] != 1 || !ggml_is_contiguous(idx) ||
            set_rows->ne[2] != 1 || set_rows->ne[3] != 1 || set_rows->nb[0] != ggml_type_size(set_rows->type) || ntok*nheads > INT_MAX) {
        return false;
    }
    const float * x_d   = (const float *) x->data;
    char        * dst_d = (char *) set_rows->data;
    const int     nrows = (int) (ntok*nheads);
    if (set_rows->type == GGML_TYPE_Q8_0) {
        return idx->type == GGML_TYPE_I64
            ? ggml_cuda_op_rms_norm_fwht_set_rows_impl<block_q8_0>(ctx, x_d, (const int64_t *) idx->data, dst_d, head, nrot, nheads, nrows, set_rows->nb[1], eps)
            : ggml_cuda_op_rms_norm_fwht_set_rows_impl<block_q8_0>(ctx, x_d, (const int32_t *) idx->data, dst_d, head, nrot, nheads, nrows, set_rows->nb[1], eps);
    }
    if (set_rows->type == GGML_TYPE_Q4_0) {
        return idx->type == GGML_TYPE_I64
            ? ggml_cuda_op_rms_norm_fwht_set_rows_impl<block_q4_0>(ctx, x_d, (const int64_t *) idx->data, dst_d, head, nrot, nheads, nrows, set_rows->nb[1], eps)
            : ggml_cuda_op_rms_norm_fwht_set_rows_impl<block_q4_0>(ctx, x_d, (const int32_t *) idx->data, dst_d, head, nrot, nheads, nrows, set_rows->nb[1], eps);
    }
    return false;
}
