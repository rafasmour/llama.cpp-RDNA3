#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "mmsk.cuh"

// dst[i, j] = sum_k x[k, i]*y[k, j] (- sub[j]); each thread does one row i of x for ncols_per_block columns j of y
// the products are summed in order of k
template <int K, int ncols_per_block, bool has_sub>
static __global__ void mul_mat_small_k_f32(
        const float * __restrict__ x, const float * __restrict__ y, const float * __restrict__ sub, float * __restrict__ dst,
        const int64_t sub_s1, const int64_t sub_s2, const int64_t sub_s3,
        const int64_t ne01, const int64_t ne11, const int64_t ne12,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s11, const int64_t s12, const int64_t s13,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const uint3 r2, const uint3 r3) {
    const int64_t i  = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const int64_t j0 = int64_t(blockIdx.y)*ncols_per_block;
    const uint32_t i23 = blockIdx.z;
    const uint32_t i3  = i23 / ne12;
    const uint32_t i2  = i23 - i3*ne12;

    if (i >= ne01) {
        return;
    }

    const float * xr = x + fastdiv(i3, r3)*s03 + fastdiv(i2, r2)*s02 + i*s01;
    float xv[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        xv[k] = xr[k];
    }

    const float * yc = y   + i3*s13 + i2*s12;
    float       * dc = dst + i3*s3  + i2*s2 + i;
#pragma unroll
    for (int jj = 0; jj < ncols_per_block; ++jj) {
        const int64_t j = j0 + jj;
        if (j >= ne11) {
            break;
        }
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            sum = fmaf(xv[k], yc[j*s11 + k], sum);
        }
        if constexpr (has_sub) {
            sum -= sub[i3*sub_s3 + i2*sub_s2 + j*sub_s1];
        }
        dc[j*s1] = sum;
    }
}

bool ggml_cuda_should_use_mmsk(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = src0->ne[0];
    if ((K != 8 && K != 16 && K != 32) || src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    // many output columns: the GEMM writes the output, the few products per output do not matter
    return src1->ne[1] >= 16 && src0->ne[1] >= 256 && src1->ne[2] <= 65535*16 && src1->ne[2]*src1->ne[3] <= 65535;
}

template <int K>
static void launch_mmsk(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * sub, ggml_tensor * dst, cudaStream_t stream) {
    constexpr int ncols_per_block = 4;
    constexpr int block_size      = 256;

    GGML_TENSOR_BINARY_OP_LOCALS

    const dim3 grid((ne01 + block_size - 1)/block_size, (ne11 + ncols_per_block - 1)/ncols_per_block, ne12*ne13);
    const uint3 r2 = init_fastdiv_values(ne12/ne02);
    const uint3 r3 = init_fastdiv_values(ne13/ne03);

    const float * sub_d = sub ? (const float *) sub->data : nullptr;
    const int64_t sub_s1 = sub ? sub->nb[1]/sizeof(float) : 0;
    const int64_t sub_s2 = sub ? sub->nb[2]/sizeof(float) : 0;
    const int64_t sub_s3 = sub ? sub->nb[3]/sizeof(float) : 0;
    auto kernel = sub ? mul_mat_small_k_f32<K, ncols_per_block, true> : mul_mat_small_k_f32<K, ncols_per_block, false>;
    kernel<<<grid, block_size, 0, stream>>>(
        (const float *) src0->data, (const float *) src1->data, sub_d, (float *) dst->data, sub_s1, sub_s2, sub_s3, ne01, ne11, ne12,
        nb01/sizeof(float), nb02/sizeof(float), nb03/sizeof(float),
        nb11/sizeof(float), nb12/sizeof(float), nb13/sizeof(float),
        nb1/sizeof(float), nb2/sizeof(float), nb3/sizeof(float), r2, r3);
}

void ggml_cuda_mul_mat_small_k(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * sub) {
    GGML_ASSERT(ggml_cuda_should_use_mmsk(src0, src1, dst));
    GGML_ASSERT(src1->ne[2] % src0->ne[2] == 0 && src1->ne[3] % src0->ne[3] == 0);
    GGML_ASSERT(!sub || (sub->type == GGML_TYPE_F32 && sub->ne[0] == 1 && sub->ne[1] == dst->ne[1] && sub->ne[2] == dst->ne[2] && sub->ne[3] == dst->ne[3]));

    switch (src0->ne[0]) {
        case  8: launch_mmsk< 8>(src0, src1, sub, dst, ctx.stream()); break;
        case 16: launch_mmsk<16>(src0, src1, sub, dst, ctx.stream()); break;
        case 32: launch_mmsk<32>(src0, src1, sub, dst, ctx.stream()); break;
        default: GGML_ABORT("fatal error");
    }
}
