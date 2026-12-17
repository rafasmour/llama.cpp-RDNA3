#include "common-context.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);

// the keys gathered by get_rows (src[0] a 2-D f16 or q8_0 cache view, src[1] the I32 rows) read in place: the indexer must score
// the reshape of get_rows and use the 4 head kernels, and its scores must not overlap the rows or the cache
bool ggml_cuda_lightning_indexer_rows_supported(int device, const ggml_tensor * dst, const ggml_tensor * get_rows);
void ggml_cuda_op_lightning_indexer_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * get_rows);
