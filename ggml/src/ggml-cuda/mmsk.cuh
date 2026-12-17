#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "common.cuh"

// F32 x F32 matrix multiplication with a short shared dimension (up to MMSK_MAX_K), one output per thread
#define MMSK_MAX_K 32

bool ggml_cuda_should_use_mmsk(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

// sub: optional [1, ne1, ne2, ne3], subtracted from each column of the product
void ggml_cuda_mul_mat_small_k(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * sub = nullptr);
