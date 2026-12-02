#include "common.cuh"

// F32 x F32 matrix multiplication with few rows of src0 (up to MMSM_MAX_ROWS), a long shared dimension and many src1 columns
#define MMSM_MAX_ROWS 128

bool ggml_cuda_should_use_mmsm(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

void ggml_cuda_mul_mat_small_m(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
