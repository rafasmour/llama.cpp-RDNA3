#include "common-context.cuh"

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op);

// Returns whether the Fast Walsh-Hadamard transform could be used.
bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst);

// FWHT of the rows of x, quantized and stored by set_rows (q8_0 / q4_0); false if the shapes are not supported
bool ggml_cuda_op_fwht_set_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * set_rows);

// RMS_NORM without weight -> Hadamard MUL_MAT (mm) -> SET_ROWS into a q8_0 / q4_0 cache in one kernel; false if not supported
bool ggml_cuda_op_rms_norm_fwht_set_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * norm, const ggml_tensor * mm, const ggml_tensor * set_rows);
