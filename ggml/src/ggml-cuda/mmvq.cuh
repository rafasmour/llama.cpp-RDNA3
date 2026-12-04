#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// whether the opt-in multi-row mat-vec of GGML_CUDA_MMVQ_IQ_MULTIROW covers a launch of this type with ncols columns (RDNA3 desktop)
bool ggml_cuda_mmvq_iq_multirow(ggml_type type, int cc, int64_t ncols);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

// launch arguments of the q8_1 copy that ggml_cuda_mul_mat_vec_q makes of src1, the key of the q8_1 cache
void ggml_cuda_mmvq_q8_1_args(const ggml_tensor * src1, int64_t args[8]);

// whether a shared expert of type_shared runs in the launch of routed experts of another type (one token)
bool ggml_cuda_mmvq_mixed_shared_expert(ggml_type type_routed, ggml_type type_shared, int cc);
