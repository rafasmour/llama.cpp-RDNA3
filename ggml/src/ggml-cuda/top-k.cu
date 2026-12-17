#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"
#include <cstring>

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// up to this k, long rows are selected by k rounds of a block maximum instead of the radix passes, 0 disables
#ifndef GGML_CUDA_TOP_K_SELECT_MAX_K
#    if defined(GGML_USE_HIP)
#        define GGML_CUDA_TOP_K_SELECT_MAX_K 32
#    else
// not measured on CUDA/MUSA
#        define GGML_CUDA_TOP_K_SELECT_MAX_K 0
#    endif
#endif // GGML_CUDA_TOP_K_SELECT_MAX_K

// one block per row for few long rows, instead of the ten launches of the radix path. Off by default: the env
// GGML_CUDA_TOP_K_ONEBLOCK=1 turns it on, GGML_CUDA_TOP_K_NO_ONEBLOCK=1 turns it off. Not measured outside HIP.
#ifndef GGML_CUDA_TOP_K_ONEBLOCK_DEFAULT
#    define GGML_CUDA_TOP_K_ONEBLOCK_DEFAULT 0
#endif // GGML_CUDA_TOP_K_ONEBLOCK_DEFAULT

// at most this many rows take the one block path, GGML_CUDA_TOP_K_ONEBLOCK_MAX_ROWS overrides
#ifndef GGML_CUDA_TOP_K_ONEBLOCK_MAX_ROWS
#    define GGML_CUDA_TOP_K_ONEBLOCK_MAX_ROWS 8
#endif // GGML_CUDA_TOP_K_ONEBLOCK_MAX_ROWS

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// Selection for small k: the elements are ordered by (value, lower column first) like the radix select orders them,
// packed into one 64-bit key. Each round takes the largest key below the one of the previous round.

static __device__ __forceinline__ uint64_t top_k_select_key(const float value, const int64_t col) {
    return ((uint64_t) top_k_float_to_ordered(value) << 32) | (uint32_t) ~(uint32_t) col;
}

// maximum over the block, the same in all threads. shared: one slot per warp
template<int BLOCK_SIZE>
static __device__ __forceinline__ uint64_t top_k_select_block_max(uint64_t x, uint64_t * shared) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
#pragma unroll
    for (int offset = warp_size/2; offset > 0; offset >>= 1) {
        const uint32_t lo = ggml_cuda_shfl_xor((uint32_t) x, offset, warp_size);
        const uint32_t hi = ggml_cuda_shfl_xor((uint32_t) (x >> 32), offset, warp_size);
        const uint64_t y  = ((uint64_t) hi << 32) | lo;
        x = y > x ? y : x;
    }
    if (threadIdx.x % warp_size == 0) {
        shared[threadIdx.x / warp_size] = x;
    }
    __syncthreads();
    uint64_t res = 0;
#pragma unroll
    for (int w = 0; w < nwarps; ++w) {
        const uint64_t y = shared[w];
        res = y > res ? y : res;
    }
    __syncthreads();
    return res;
}

// the k largest keys of each block of a row, 0 where the block has fewer elements
template<int BLOCK_SIZE>
static __global__ void top_k_select_block(
        const float * __restrict__ src,
        uint64_t * __restrict__ block_keys,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int k) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    __shared__ uint64_t shared[BLOCK_SIZE / warp_size];

    const int row       = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    uint64_t * keys = block_keys + (size_t) blockIdx.x * k;

    uint64_t prev = ~(uint64_t) 0;
    for (int r = 0; r < k; ++r) {
        uint64_t best = 0;
        for (int64_t col = col_begin + threadIdx.x; col < col_end; col += BLOCK_SIZE) {
            const uint64_t key = top_k_select_key(row_src[col], col);
            if (key < prev && key > best) {
                best = key;
            }
        }
        best = top_k_select_block_max<BLOCK_SIZE>(best, shared);
        if (threadIdx.x == 0) {
            keys[r] = best;
        }
        prev = best;
    }
}

// the k largest of the block keys of a row, written as columns in descending order
template<int BLOCK_SIZE>
static __global__ void top_k_select_merge(
        const uint64_t * __restrict__ block_keys,
        int * __restrict__ dst,
        int blocks_per_row,
        int k) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    __shared__ uint64_t shared[BLOCK_SIZE / warp_size];

    const int row = blockIdx.x;
    const uint64_t * keys = block_keys + (size_t) row * blocks_per_row * k;
    const int nkeys = blocks_per_row * k;

    uint64_t prev = ~(uint64_t) 0;
    for (int r = 0; r < k; ++r) {
        uint64_t best = 0;
        for (int i = threadIdx.x; i < nkeys; i += BLOCK_SIZE) {
            const uint64_t key = keys[i];
            if (key < prev && key > best) {
                best = key;
            }
        }
        best = top_k_select_block_max<BLOCK_SIZE>(best, shared);
        if (threadIdx.x == 0) {
            dst[(size_t) row * k + r] = (int) ~(uint32_t) best;
        }
        prev = best;
    }
}

static void top_k_select_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of columns
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row - 1) / blocks_per_row);

    // chunk the rows to bound the key memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * k * sizeof(uint64_t), nrows);

    ggml_cuda_pool_alloc<uint64_t> keys_alloc(pool, (size_t) chunk_nrows * blocks_per_row * k);
    uint64_t * keys = keys_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_select_block<BLOCK_SIZE><<<blocks_per_row * iter_nrows, BLOCK_SIZE, 0, stream>>>(
            src, keys, ncols, block_cols, blocks_per_row, k);
        top_k_select_merge<BLOCK_SIZE><<<iter_nrows, BLOCK_SIZE, 0, stream>>>(keys, dst, blocks_per_row, k);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// One block per row: the radix select of top_k_radix_cuda in a single launch, with the same selection: the elements above
// the k-th largest key, and of those equal to it the lowest columns, so the index sets are identical. The greater
// elements are written in column order, the ties after them, again in column order.
// The row is read in tiles of 1024 columns, thread t owns column i*1024 + t of tile i. With C_MAX > 0 the keys of the
// row stay in registers for all passes (rows of up to C_MAX tiles), C_MAX == 0 reads them again in every pass.
// The 8 bit histogram of a pass has one copy per lane (padded, so equal digits of a warp are in different banks), the
// bin of the k-th largest key is found by a suffix scan of the digit counts.
#define TOP_K_ONEBLOCK_THREADS 1024

template<int C_MAX>
static __global__ void __launch_bounds__(TOP_K_ONEBLOCK_THREADS) top_k_oneblock(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int ncols,
        const int k) {
    constexpr int BLOCK_SIZE  = TOP_K_ONEBLOCK_THREADS;
    constexpr int NBINS       = 256;
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = BLOCK_SIZE / warp_size;
    constexpr int NCOPIES     = warp_size < 32 ? warp_size : 32;
    constexpr int COPY_STRIDE = NBINS + 1;
    constexpr int SCAN_WARPS  = NBINS / warp_size;
    static_assert(nwarps % 4 == 0, "the per warp counts are read four at a time");

    __shared__ int histogram[NCOPIES*COPY_STRIDE];
    __shared__ int warp_sums[SCAN_WARPS];
    __shared__ __align__(16) int warp_counts[2][nwarps];
    __shared__ int selected[2];

    const int tid   = threadIdx.x;
    const int lane  = tid % warp_size;
    const int warp  = tid / warp_size;
    const int nt    = (ncols + BLOCK_SIZE - 1) / BLOCK_SIZE; // tiles of the row

    const float * row_src = src + (size_t) blockIdx.x * ncols;
    int *         row_dst = dst + (size_t) blockIdx.x * k;

    uint32_t keys[C_MAX > 0 ? C_MAX : 1];
    if constexpr (C_MAX > 0) {
#pragma unroll
        for (int i = 0; i < C_MAX; ++i) {
            const int col = i*BLOCK_SIZE + tid;
            keys[i] = (i < nt && col < ncols) ? top_k_float_to_ordered(row_src[col]) : 0u;
        }
    }

    uint32_t prefix      = 0;
    uint32_t prefix_mask = 0;
    int      rank        = k; // the rank of the k-th largest key among the keys of the prefix

#pragma unroll 1
    for (int shift = 32 - 8; shift >= 0; shift -= 8) {
        for (int i = tid; i < NCOPIES*COPY_STRIDE; i += BLOCK_SIZE) {
            histogram[i] = 0;
        }
        __syncthreads();

        int * hist = histogram + (lane % NCOPIES)*COPY_STRIDE;
        if constexpr (C_MAX > 0) {
#pragma unroll
            for (int i = 0; i < C_MAX; ++i) {
                if (i < nt && i*BLOCK_SIZE + tid < ncols && (keys[i] & prefix_mask) == prefix) {
                    atomicAdd(&hist[(keys[i] >> shift) & (NBINS - 1)], 1);
                }
            }
        } else {
            for (int col = tid; col < ncols; col += BLOCK_SIZE) {
                const uint32_t key = top_k_float_to_ordered(row_src[col]);
                if ((key & prefix_mask) == prefix) {
                    atomicAdd(&hist[(key >> shift) & (NBINS - 1)], 1);
                }
            }
        }
        __syncthreads();

        // thread t scans the bin 255 - t, so the inclusive prefix of the threads is the count of the keys of this bin and above
        int count = 0;
        int incl  = 0;
        if (tid < NBINS) {
#pragma unroll
            for (int c = 0; c < NCOPIES; ++c) {
                count += histogram[c*COPY_STRIDE + (NBINS - 1 - tid)];
            }
            incl = count;
#pragma unroll
            for (int offset = 1; offset < warp_size; offset <<= 1) {
                const int y = ggml_cuda_shfl_up(incl, offset, warp_size);
                incl += lane >= offset ? y : 0;
            }
            if (lane == warp_size - 1) {
                warp_sums[warp] = incl;
            }
        }
        __syncthreads();
        if (tid < NBINS) {
            for (int w = 0; w < warp; ++w) {
                incl += warp_sums[w];
            }
            const int excl = incl - count;
            // the bin that holds the rank-th largest key: the keys above it are fewer than the rank, with it they are not
            if (excl < rank && rank <= incl) {
                selected[0] = NBINS - 1 - tid;
                selected[1] = rank - excl;
            }
        }
        __syncthreads();

        prefix      |= (uint32_t) selected[0] << shift;
        prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        rank         = selected[1];
    }

    // prefix is the k-th largest key, rank of the elements equal to it are taken, the others above it are all taken
    const int n_greater = k - rank;
    int pos_greater = 0;
    int pos_tie     = 0;

    const ggml_cuda_thread_mask_t lane_mask = ((ggml_cuda_thread_mask_t) 1 << lane) - 1;

    // writes the greater elements and the ties of tile t, returns whether the selection is complete, the same in all threads
    auto write_tile = [&](const int t, const uint32_t key) -> bool {
        const int  col     = t*BLOCK_SIZE + tid;
        const bool valid   = col < ncols;
        const bool greater = valid && key >  prefix;
        const bool tie     = valid && key == prefix;

        const ggml_cuda_thread_mask_t m_greater = ggml_cuda_ballot(greater);
        const ggml_cuda_thread_mask_t m_tie     = ggml_cuda_ballot(tie);
        const int lane_greater = ggml_cuda_popc(m_greater & lane_mask);
        const int lane_tie     = ggml_cuda_popc(m_tie     & lane_mask);

        // the counts of the tile are exchanged through a buffer per parity of the tile: a warp that has passed the barrier
        // of the next tile has not written this buffer again before every warp has read it
        int * counts = warp_counts[t & 1];
        if (lane == 0) {
            counts[warp] = ggml_cuda_popc(m_greater) | (ggml_cuda_popc(m_tie) << 16);
        }
        __syncthreads();

        int before = 0; // the counts of the warps in front of this one
        int total  = 0; // the counts of the tile
#pragma unroll
        for (int w4 = 0; w4 < nwarps/4; ++w4) {
            const int4 c = ((const int4 *) counts)[w4];
            before += (4*w4 + 0 < warp ? c.x : 0) + (4*w4 + 1 < warp ? c.y : 0) + (4*w4 + 2 < warp ? c.z : 0) + (4*w4 + 3 < warp ? c.w : 0);
            total  += c.x + c.y + c.z + c.w;
        }

        if (greater) {
            row_dst[pos_greater + (before & 0xFFFF) + lane_greater] = col;
        }
        if (tie) {
            const int pos = pos_tie + (before >> 16) + lane_tie;
            if (pos < rank) {
                row_dst[n_greater + pos] = col;
            }
        }
        pos_greater += total & 0xFFFF;
        pos_tie     += total >> 16;

        return pos_greater >= n_greater && pos_tie >= rank;
    };

    if constexpr (C_MAX > 0) {
        // no early exit out of the unrolled loop: the keys must stay in registers
        bool done = false;
#pragma unroll
        for (int i = 0; i < C_MAX; ++i) {
            if (!done && i < nt) {
                done = write_tile(i, keys[i]);
            }
        }
    } else {
        for (int t = 0; t < nt; ++t) {
            const int col = t*BLOCK_SIZE + tid;
            if (write_tile(t, col < ncols ? top_k_float_to_ordered(row_src[col]) : 0u)) {
                return;
            }
        }
    }
}

static void top_k_oneblock_cuda(
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    const int ntiles = (ncols + TOP_K_ONEBLOCK_THREADS - 1) / TOP_K_ONEBLOCK_THREADS;
    const dim3 grid((unsigned int) nrows);

    if (ntiles <= 4) {
        top_k_oneblock<4><<<grid, TOP_K_ONEBLOCK_THREADS, 0, stream>>>(src, dst, ncols, k);
    } else if (ntiles <= 16) {
        top_k_oneblock<16><<<grid, TOP_K_ONEBLOCK_THREADS, 0, stream>>>(src, dst, ncols, k);
    } else if (ntiles <= 48) {
        top_k_oneblock<48><<<grid, TOP_K_ONEBLOCK_THREADS, 0, stream>>>(src, dst, ncols, k);
    } else {
        top_k_oneblock<0><<<grid, TOP_K_ONEBLOCK_THREADS, 0, stream>>>(src, dst, ncols, k);
    }
}

static bool top_k_oneblock_enabled(int64_t ncols, int64_t nrows, int64_t k) {
    static const bool enabled = [] {
        const char * off = getenv("GGML_CUDA_TOP_K_NO_ONEBLOCK");
        if (off != nullptr && strcmp(off, "0") != 0) {
            return false;
        }
        const char * on = getenv("GGML_CUDA_TOP_K_ONEBLOCK");
        return on != nullptr ? strcmp(on, "0") != 0 : GGML_CUDA_TOP_K_ONEBLOCK_DEFAULT != 0;
    }();
    static const int64_t max_rows = [] {
        const char * env = getenv("GGML_CUDA_TOP_K_ONEBLOCK_MAX_ROWS");
        return env != nullptr ? (int64_t) atoi(env) : (int64_t) GGML_CUDA_TOP_K_ONEBLOCK_MAX_ROWS;
    }();

    // short rows are sorted, small k is selected by rounds of a block maximum
    return enabled && nrows <= max_rows &&
        ncols > GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC && k > GGML_CUDA_TOP_K_SELECT_MAX_K && k <= ncols;
}

// long rows without a sort: by selection for small k, else by radix passes
static void top_k_long_rows_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    if (k <= GGML_CUDA_TOP_K_SELECT_MAX_K) {
        top_k_select_cuda(pool, src, dst, ncols, nrows, k, stream);
    } else {
        top_k_radix_cuda(pool, src, dst, ncols, nrows, k, stream);
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (top_k_oneblock_enabled(ncols, nrows, k)) {
        top_k_oneblock_cuda(src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_long_rows_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_long_rows_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_long_rows_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
