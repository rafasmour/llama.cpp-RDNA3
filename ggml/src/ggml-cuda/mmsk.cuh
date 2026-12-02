#include "common.cuh"

// F32 x F32 matrix multiplication with a short shared dimension (up to MMSK_MAX_K), one output per thread
#define MMSK_MAX_K 32

bool ggml_cuda_should_use_mmsk(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

void ggml_cuda_mul_mat_small_k(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
