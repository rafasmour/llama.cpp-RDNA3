#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused SCALE -> SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// the SIGMOID -> SCALE chain (no input scale) feeding src[2]; sigmoid->src[0] may be a non-contiguous 2-D view
void ggml_cuda_op_dsv4_hc_post_sigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * sigmoid, const ggml_tensor * gate_scale_out);
// SCALE -> VIEW(first n_lo columns) -> SILU in one launch: writes the SCALE result (it also feeds the inject view)
// and the silu of its first n_lo columns
void ggml_cuda_op_scale_silu_lo(ggml_backend_cuda_context & ctx, ggml_tensor * scale_node, ggml_tensor * silu_node);
