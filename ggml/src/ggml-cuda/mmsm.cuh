#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "common.cuh"

// F32 x F32 matrix multiplication with few rows of src0 (up to MMSM_MAX_ROWS), a long shared dimension and many src1 columns
#define MMSM_MAX_ROWS 128

bool ggml_cuda_should_use_mmsm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

void ggml_cuda_mul_mat_small_m(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// dst[n, m] = sum_k x[k, m]*y[k, n], x rows sx1 apart, y columns sy1 apart, dst contiguous [M, N]
void ggml_cuda_mul_mat_small_m_f32(ggml_backend_cuda_context & ctx, const float * x, int64_t sx1, const float * y, int64_t sy1,
        float * dst, int M, int N, int K);
