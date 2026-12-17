#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "mmsm.cuh"

#define MMSM_TILE 32 // rows of src0 and columns of src1 per block, and the K step

// part[z, n, m] = sum_{k in split z} x[k, m]*y[k, n]: one 32 x 32 tile of the output per block, the K range split over blockIdx.z
static __global__ void mul_mat_small_m_f32(
        const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ part,
        const int M, const int N, const int K, const int64_t sx1, const int64_t sy1, const int k_split) {
    constexpr int T = MMSM_TILE;
    __shared__ float xs[T][T + 1];
    __shared__ float ys[T][T + 1];

    const int m0  = blockIdx.x*T;
    const int n0  = blockIdx.y*T;
    const int kb  = blockIdx.z*k_split;
    const int ke  = min(K, kb + k_split);
    const int tid = threadIdx.x;
    const int tm  = tid % 16;
    const int tn  = tid / 16;

    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    for (int k0 = kb; k0 < ke; k0 += T) {
#pragma unroll
        for (int r = 0; r < T*T/256; ++r) {
            const int idx = tid + 256*r;
            const int i   = idx / T;
            const int kk  = idx % T;
            const int k   = k0 + kk;
            xs[kk][i] = m0 + i < M && k < ke ? x[(m0 + i)*sx1 + k] : 0.0f;
            ys[kk][i] = n0 + i < N && k < ke ? y[(n0 + i)*sy1 + k] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < T; ++kk) {
            const float a0 = xs[kk][tm];
            const float a1 = xs[kk][tm + 16];
            const float b0 = ys[kk][tn];
            const float b1 = ys[kk][tn + 16];
            acc[0][0] = fmaf(a0, b0, acc[0][0]);
            acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]);
            acc[1][1] = fmaf(a1, b1, acc[1][1]);
        }
        __syncthreads();
    }

    float * p = part + (int64_t) blockIdx.z*N*M;
#pragma unroll
    for (int a = 0; a < 2; ++a) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int m = m0 + tm + 16*a;
            const int n = n0 + tn + 16*b;
            if (m < M && n < N) {
                p[(int64_t) n*M + m] = acc[a][b];
            }
        }
    }
}

// dst[n, m] = sum_z part[z, n, m], in order of z
static __global__ void mul_mat_small_m_reduce_f32(const float * __restrict__ part, float * __restrict__ dst, const int64_t MN, const int n_split) {
    const int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= MN) {
        return;
    }
    float sum = 0.0f;
    for (int z = 0; z < n_split; ++z) {
        sum += part[z*MN + i];
    }
    dst[i] = sum;
}

bool ggml_cuda_should_use_mmsm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src0->ne[1] <= MMSM_MAX_ROWS && src0->ne[0] >= 256 && src1->ne[1] >= 32 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) && ggml_is_contiguous(dst) &&
        src0->nb[1] % sizeof(float) == 0 && src1->nb[1] % sizeof(float) == 0;
}

void ggml_cuda_mul_mat_small_m(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_should_use_mmsm(src0, src1, dst));

    ggml_cuda_mul_mat_small_m_f32(ctx, (const float *) src0->data, src0->nb[1]/sizeof(float), (const float *) src1->data,
            src1->nb[1]/sizeof(float), (float *) dst->data, src0->ne[1], src1->ne[1], src0->ne[0]);
}

void ggml_cuda_mul_mat_small_m_f32(ggml_backend_cuda_context & ctx, const float * x, int64_t sx1, const float * y, int64_t sy1,
        float * dst, int M, int N, int K) {
    constexpr int T = MMSM_TILE;

    // split K so that there are about 16 blocks per SM: each block runs few K steps, the loads of a step are not hidden
    // (64 x 4608 x 512 on the RX 7900 XT: 171 us with 2 blocks per SM, 104 with 4, 72 with 8, 68 with 16)
    const int nsm      = ggml_cuda_info().devices[ctx.device].nsm;
    const int n_tiles  = ((M + T - 1)/T)*((N + T - 1)/T);
    const int n_steps  = (K + T - 1)/T;
    const int n_split  = std::max(1, std::min((16*nsm + n_tiles - 1)/n_tiles, n_steps));
    const int k_split  = ((n_steps + n_split - 1)/n_split)*T;
    const int n_used   = (K + k_split - 1)/k_split;

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> part(ctx.pool());
    float * out = dst;
    if (n_used > 1) {
        part.alloc((size_t) n_used*M*N);
        out = part.ptr;
    }

    const dim3 grid((M + T - 1)/T, (N + T - 1)/T, n_used);
    mul_mat_small_m_f32<<<grid, 256, 0, stream>>>(x, y, out, M, N, K, sx1, sy1, k_split);

    if (n_used > 1) {
        const int64_t MN = (int64_t) M*N;
        mul_mat_small_m_reduce_f32<<<(MN + 255)/256, 256, 0, stream>>>(part.ptr, dst, MN, n_used);
    }
}
