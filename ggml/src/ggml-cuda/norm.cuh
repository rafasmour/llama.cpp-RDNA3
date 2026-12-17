#include "common-context.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// q8_1_src1: the src1 of the quantized mat-vec that reads the result next, to also write its q8_1 copy (q8_1 cache)
void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor,
                                 const ggml_tensor * q8_1_src1 = nullptr);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor,
                                     const ggml_tensor *         q8_1_src1 = nullptr,
                                     ggml_tensor *               scale_tensor = nullptr);

// rms_norm*w1 + r [*scale] -> rms_norm*w2 in one kernel (two norms in a row): writes the residual (add or scale node) and mul2.
// Returns false (nothing launched) when the shapes are not supported.
bool ggml_cuda_op_rms_norm2(ggml_backend_cuda_context & ctx, const ggml_tensor * norm1, const ggml_tensor * mul1, const ggml_tensor * add,
                            const ggml_tensor * scale, const ggml_tensor * norm2, ggml_tensor * mul2, const ggml_tensor * q8_1_src1 = nullptr);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);

// RMS_NORM without weight -> VIEW -> SET_ROWS (F16 / F32 / BF16 cache) in one kernel; false (nothing launched) if not supported
bool ggml_cuda_op_rms_norm_set_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * norm, const ggml_tensor * set_rows);
