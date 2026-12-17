#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "norm.cuh"
#include "convert.cuh"
#include "mmvq.cuh"
#include <cstdint>
#include <climits>

// sum over groups of `width` consecutive lanes (warp_reduce_sum reduces the whole warp on some devices)
template <int width>
static __device__ __forceinline__ int lane_group_reduce_sum(int x) {
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        x += ggml_cuda_shfl_xor(x, offset, width);
    }
    return x;
}

template <int block_size, bool do_multiply = false, bool do_add = false>
static __global__ void norm_f32(const float * x,
                                float *       dst,
                                const int     ncols,
                                const int     nchannels,
                                const int     nsamples,
                                const int64_t stride_row,
                                const int64_t stride_channel,
                                const int64_t stride_sample,
                                const float   eps,
                                const float * mul,
                                const float * add) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float2 s_sum2[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float2 mean_var = make_float2(0.0f, 0.0f);

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                mean_var.x += xi;
                mean_var.y += xi * xi;
            }

            // sum up partial sums
            mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

            const float mean = mean_var.x / ncols;
            const float var = mean_var.y / ncols - mean * mean;
            const float inv_std = rsqrtf(var + eps);

            for (int col = tid; col < ncols; col += block_size) {
                float v = (xc[col] - mean) * inv_std;
                if constexpr (do_multiply) {
                    v *= mul[col];
                }
                if constexpr (do_add) {
                    v += add[col];
                }
                dstc[col] = v;
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum2 across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

template <typename T>
static __device__ __forceinline__ void rms_norm_store4(T * dst, const int i, const float4 r) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const __align__(8) nv_bfloat16 v[4] = {
            ggml_cuda_cast<nv_bfloat16>(r.x), ggml_cuda_cast<nv_bfloat16>(r.y), ggml_cuda_cast<nv_bfloat16>(r.z), ggml_cuda_cast<nv_bfloat16>(r.w) };
        ggml_cuda_memcpy_1<sizeof(v)>(dst + 4*i, v);
    } else {
        ((float4 *) dst)[i] = r;
    }
}

// x and dst are float or nv_bfloat16, mul is float, add is float or the type of x
// do_quantize: also write the result as q8_1 blocks, as quantize_q8_1 would for the mat-vec that reads it (do_vec and float only,
// rows of whole blocks). A thread holds 4 values, so 8 consecutive lanes hold one block.
// T_scale: float for a scale that is an op parameter, a pointer for a scale that is a tensor with one value
template <typename T, int block_size, int vpt, bool do_vec, bool do_multiply = false, bool do_add = false, bool do_scale = false, typename T_add = float,
          bool do_quantize = false, typename T_scale = float>
static __global__ void rms_norm_f32(const T *     x,
                                    T *           dst,
                                    const int     ncols,
                                    const int     nchannels,
                                    const int     nsamples,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const T_add * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const T_scale scale_out_arg        = T_scale(),
                                    void *        q8_1                 = nullptr) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply || do_add, "fusing scale with multiplying is only supported after the add");
    static_assert(!do_quantize || (do_vec && std::is_same_v<T, float>), "the q8_1 copy is made from F32 by the vector kernel");

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();
    [[maybe_unused]] float scale_out;
    if constexpr (std::is_pointer_v<T_scale>) {
        scale_out = *scale_out_arg;
    } else {
        scale_out = scale_out_arg;
    }

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const T * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            T       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            [[maybe_unused]] const float * mulc = nullptr;
            if constexpr (do_multiply) {
                const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
            }

            [[maybe_unused]] const T_add * addc = nullptr;
            if constexpr (do_add) {
                const int add_row     = fastmodulo(row, add_nrows_packed);
                const int add_channel = fastmodulo(channel, add_nchannels_packed);
                const int add_sample  = fastmodulo(sample, add_nsamples_packed);
                addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
            }

            if constexpr (do_vec) {
                const int      ncols4 = ncols / 4;
                [[maybe_unused]] const float4 * mul4 = (const float4 *) mulc;

                float4 xs[vpt];
                float  tmp = 0.0f;

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        xs[k] = rms_norm_load4(xc, i);
                        tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
                    }
                }
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
                const float scale = rsqrtf(tmp / ncols + eps);

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
                        if constexpr (do_multiply) {
                            const float4 m = mul4[i];
                            r.x *= m.x;
                            r.y *= m.y;
                            r.z *= m.z;
                            r.w *= m.w;
                        }
                        if constexpr (do_add) {
                            const float4 a = rms_norm_load4(addc, i);
                            r.x += a.x;
                            r.y += a.y;
                            r.z += a.z;
                            r.w += a.w;
                        }
                        if constexpr (do_scale) {
                            r.x *= scale_out;
                            r.y *= scale_out;
                            r.z *= scale_out;
                            r.w *= scale_out;
                        }
                        rms_norm_store4(dstc, i, r);

                        if constexpr (do_quantize) {
                            // same arithmetic as quantize_q8_1
                            float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
                            amax = warp_reduce_max<8>(amax);

                            const float  d  = amax / 127.0f;
                            const int8_t q0 = amax == 0.0f ? 0 : roundf(r.x / d);
                            const int8_t q1 = amax == 0.0f ? 0 : roundf(r.y / d);
                            const int8_t q2 = amax == 0.0f ? 0 : roundf(r.z / d);
                            const int8_t q3 = amax == 0.0f ? 0 : roundf(r.w / d);

                            const int sum = lane_group_reduce_sum<8>((int) q0 + (int) q1 + (int) q2 + (int) q3);

                            // the rows of the copy are padded as for quantize_q8_1, the mat-vec does not read the padding
                            const int64_t row_cont = (int64_t) (sample*nchannels + channel)*nrows + row;
                            block_q8_1 *  y        = (block_q8_1 *) q8_1 + row_cont*(GGML_PAD(ncols, MATRIX_ROW_PADDING)/QK8_1) + i / (QK8_1/4);
                            const int     iqs      = 4*(i % (QK8_1/4));

                            y->qs[iqs + 0] = q0;
                            y->qs[iqs + 1] = q1;
                            y->qs[iqs + 2] = q2;
                            y->qs[iqs + 3] = q3;
                            if (iqs == 0) {
                                y->ds = make_half2(d, d * sum);
                            }
                        }
                    }
                }
            } else {
                float tmp = 0.0f; // partial sum for thread in warp

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    tmp += xi * xi;
                }

                // sum up partial sums
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

                const float mean = tmp / ncols;
                const float scale = rsqrtf(mean + eps);

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    if constexpr (do_multiply && do_add) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        const int add_col = fastmodulo(col, add_ncols_packed);
                        const float r     = scale * xi * mulc[mul_col] + ggml_cuda_cast<float>(addc[add_col]);
                        dstc[col]         = ggml_cuda_cast<T>(do_scale ? scale_out * r : r);
                    } else if constexpr (do_multiply) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<T>(scale * xi * mulc[mul_col]);
                    } else if constexpr (do_scale) {
                        dstc[col] = ggml_cuda_cast<T>(scale_out * (scale * xi));
                    } else {
                        dstc[col] = ggml_cuda_cast<T>(scale * xi);
                    }
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

// two RMS norms in a row, as after a block with post-norm: y = (rms_norm(x)*w1 + r) [*scale], z = rms_norm(y)*w2.
// y is the residual stream and z the input of the next block, both are written; z also as q8_1 blocks when do_quantize.
// Rows are contiguous F32, w1 and w2 are one row each. A thread keeps the same values of the row for both norms.
template <int block_size, int vpt, bool do_scale, bool do_quantize>
static __global__ void rms_norm2_f32(const float * x, const float * w1, const float * r, const float * scale_ptr, float * y,
                                     const float * w2, float * z, void * q8_1, const int ncols, const int64_t stride_x,
                                     const int64_t stride_r, const float eps1, const float eps2) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int ncols4 = ncols / 4;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    const float4 * x4  = (const float4 *) (x + row*stride_x);
    const float4 * r4  = (const float4 *) (r + row*stride_r);
    const float4 * w14 = (const float4 *) w1;
    const float4 * w24 = (const float4 *) w2;
    float4       * y4  = (float4 *) (y + (int64_t) row*ncols);
    float4       * z4  = (float4 *) (z + (int64_t) row*ncols);

    float4 v[vpt];
    float tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*block_size;
        if (i < ncols4) {
            v[k] = x4[i];
            tmp += v[k].x*v[k].x + v[k].y*v[k].y + v[k].z*v[k].z + v[k].w*v[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale1 = rsqrtf(tmp / ncols + eps1);

    [[maybe_unused]] float scale_out = 1.0f;
    if constexpr (do_scale) {
        scale_out = *scale_ptr;
    }

    tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*block_size;
        if (i < ncols4) {
            const float4 m = w14[i];
            const float4 a = r4[i];
            float4 t = make_float4(scale1*v[k].x, scale1*v[k].y, scale1*v[k].z, scale1*v[k].w);
            t.x *= m.x; t.y *= m.y; t.z *= m.z; t.w *= m.w;
            t.x += a.x; t.y += a.y; t.z += a.z; t.w += a.w;
            if constexpr (do_scale) {
                t.x *= scale_out; t.y *= scale_out; t.z *= scale_out; t.w *= scale_out;
            }
            v[k] = t;
            y4[i] = t;
            tmp += t.x*t.x + t.y*t.y + t.z*t.z + t.w*t.w;
        }
    }
    if constexpr (block_size > WARP_SIZE) {
        __syncthreads(); // s_sum is reused
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale2 = rsqrtf(tmp / ncols + eps2);

#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*block_size;
        if (i < ncols4) {
            const float4 m = w24[i];
            float4 o = make_float4(scale2*v[k].x, scale2*v[k].y, scale2*v[k].z, scale2*v[k].w);
            o.x *= m.x; o.y *= m.y; o.z *= m.z; o.w *= m.w;
            z4[i] = o;

            if constexpr (do_quantize) {
                // same arithmetic as quantize_q8_1, see rms_norm_f32
                float amax = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
                amax = warp_reduce_max<8>(amax);

                const float  d  = amax / 127.0f;
                const int8_t q0 = amax == 0.0f ? 0 : roundf(o.x / d);
                const int8_t q1 = amax == 0.0f ? 0 : roundf(o.y / d);
                const int8_t q2 = amax == 0.0f ? 0 : roundf(o.z / d);
                const int8_t q3 = amax == 0.0f ? 0 : roundf(o.w / d);

                const int sum = lane_group_reduce_sum<8>((int) q0 + (int) q1 + (int) q2 + (int) q3);

                block_q8_1 * yq = (block_q8_1 *) q8_1 + (int64_t) row*(GGML_PAD(ncols, MATRIX_ROW_PADDING)/QK8_1) + i / (QK8_1/4);
                const int iqs = 4*(i % (QK8_1/4));

                yq->qs[iqs + 0] = q0;
                yq->qs[iqs + 1] = q1;
                yq->qs[iqs + 2] = q2;
                yq->qs[iqs + 3] = q3;
                if (iqs == 0) {
                    yq->ds = make_half2(d, d * sum);
                }
            }
        }
    }
}

template <int block_size>
static __global__ void rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xx);
    sum_xg = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void l2_norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f; // partial sum for thread in warp

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }

            // sum up partial sums
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
            const float scale = rsqrtf(fmaxf(tmp, eps * eps));

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = scale * xc[col];
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

// l2_norm with an optional per-column weight before it and SCALE (+ an optional MUL by a per-channel/sample factor) after it,
// with the reduction of l2_norm_f32
template <int block_size, bool has_w, bool has_f>
static __global__ void l2_clip_f32(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            const float * wc   = has_w ? w + sample*w_stride_sample + channel*w_stride_channel + row*w_stride_row : nullptr;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                tmp += xi * xi;
            }

            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float l2 = rsqrtf(fmaxf(tmp, eps * eps));
            const float fc = has_f ? f[sample*f_stride_sample + channel*f_stride_channel] : 1.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                const float yi = scale*(l2*xi) + bias;
                dstc[col] = has_f ? yi*fc : yi;
            }

            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();
            }
        }
    }
}

template <bool do_multiply = false, bool do_add = false>
static void norm_f32_cuda(const float * x,
                          float *       dst,
                          const int     ncols,
                          const int     nrows,
                          const int     nchannels,
                          const int     nsamples,
                          const int64_t stride_row,
                          const int64_t stride_channel,
                          const int64_t stride_sample,
                          const float   eps,
                          cudaStream_t  stream,
                          const float * mul = nullptr,
                          const float * add = nullptr) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (do_multiply && ncols <= 2048) {
        const dim3 block_dims(256, 1, 1);
        norm_f32<256, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else if (!do_multiply && ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE, do_multiply, do_add><<<blocks_num, block_dims, 0, stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

#define RMS_NORM_LAUNCH(BLOCK_SIZE, VPT, VEC) \
    do { \
        const dim3 block_dims(BLOCK_SIZE, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        ggml_cuda_kernel_launch(rms_norm_f32<T, BLOCK_SIZE, VPT, VEC, do_multiply, do_add, do_scale, T_add, do_quantize && VEC, T_scale>, launch_params, \
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, \
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, \
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, \
            add, add_stride_row, add_stride_channel, add_stride_sample, \
            add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, scale_out, q8_1); \
    } while (0)

// returns whether the q8_1 copy was written (do_quantize)
template <bool do_multiply, bool do_add, bool do_scale, typename T_add = float, bool do_quantize = false, typename T_scale = float, typename T>
static bool rms_norm_f32_dispatch(
        const dim3     blocks_num,
        const ggml_tensor * x_t,   T * dst,       const int ncols, const int nchannels, const int nsamples,
        const int64_t  stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const ggml_tensor * mul_t, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const uint3    mul_ncols_packed, const uint3 mul_nrows_packed, const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const ggml_tensor * add_t, const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const uint3    add_ncols_packed, const uint3 add_nrows_packed, const uint3 add_nchannels_packed, const uint3 add_nsamples_packed,
        cudaStream_t   stream, const T_scale scale_out = T_scale(1), void * q8_1 = nullptr) {
    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply || do_add, "fusing scale with multiplying is only supported after the add");

    const T     * x   = (const T *) x_t->data;
    const float * mul = mul_t ? (const float *) mul_t->data : nullptr;
    const T_add * add = add_t ? (const T_add *) add_t->data : nullptr;

    // dst is written at row * ncols, i.e. always at a multiple of ncols, so only its base needs checking here
    bool vec = ncols % 4 == 0 && ncols > 0 && ((uintptr_t) dst % (4*sizeof(T))) == 0;
    vec = vec && ggml_cuda_is_aligned(x_t, 4*sizeof(T));
    if constexpr (do_multiply) {
        vec = vec && mul_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(mul_t, 16);
    }
    if constexpr (do_add) {
        vec = vec && add_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(add_t, 4*sizeof(T_add));
    }

    const int n4 = ncols / 4;
    if constexpr (do_quantize) {
        // the q8_1 copy needs the vector kernel and rows of whole blocks
        if (!vec || n4 > 4096 || ncols % QK8_1 != 0) {
            rms_norm_f32_dispatch<do_multiply, do_add, do_scale, T_add, false, T_scale>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream, scale_out);
            return false;
        }
    }
    if (vec) {
        if (n4 <= 32) {
            RMS_NORM_LAUNCH(32,   1, true);
        } else if (n4 <= 128) {
            RMS_NORM_LAUNCH(128,  1, true);
        } else if (n4 <= 256) {
            RMS_NORM_LAUNCH(256,  1, true);
        } else if (n4 <= 512) {
            RMS_NORM_LAUNCH(512,  1, true);
        } else if (n4 <= 1024) {
            if constexpr (std::is_same_v<T, nv_bfloat16>) {
                // an SM with 1536 threads holds only one 1024-thread block, too few BF16 loads in flight
                RMS_NORM_LAUNCH(512,  2, true);
            } else {
                RMS_NORM_LAUNCH(1024, 1, true);
            }
        } else if (n4 <= 4096) {
            RMS_NORM_LAUNCH(1024, 4, true);
        } else {
            RMS_NORM_LAUNCH(1024, 1, false);
        }
    } else if (ncols < 1024) {
        RMS_NORM_LAUNCH(256,  1, false);
    } else {
        RMS_NORM_LAUNCH(1024, 1, false);
    }
    return do_quantize;
}
#undef RMS_NORM_LAUNCH

template <bool do_scale = false, typename T>
static void rms_norm_f32_cuda(
        const ggml_tensor * x_t, T * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    rms_norm_f32_dispatch</*do_multiply*/false, /*do_add*/false, do_scale>(
        blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        stream, scale_out);
}

// returns whether the q8_1 copy of the result was written
template <typename T>
static bool rms_norm_mul_f32_cuda(const ggml_tensor * x_t,
                                  const ggml_tensor * mul_t,
                                  const ggml_tensor * add_t,
                                  T                 * dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream,
                                  void *         q8_1 = nullptr,
                                  const float *  scale_ptr = nullptr) { // factor after the add, F32 only
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (mul_t == nullptr) {
        rms_norm_f32_cuda(x_t, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return false;
    }
    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
    const uint3 zero_packed          = make_uint3(0, 0, 0);

    if (add_t == nullptr) {
        if constexpr (std::is_same_v<T, float>) {
            if (q8_1 != nullptr) {
                return rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false, float, /*do_quantize*/true>(
                    blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                    mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                    mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                    nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream, 1.0f, q8_1);
            }
        }
        rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false>(
            blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream);
    } else {
        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        // the add operand is F32 or has the type of x (e.g. a BF16 residual)
        if (add_t->type == GGML_TYPE_F32) {
            if constexpr (std::is_same_v<T, float>) {
                if (scale_ptr != nullptr) {
                    rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/true, float, /*do_quantize*/false, const float *>(
                        blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                        mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                        mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                        add_t, add_stride_row, add_stride_channel, add_stride_sample,
                        add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream, scale_ptr);
                    return false;
                }
                if (q8_1 != nullptr) {
                    return rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, float, /*do_quantize*/true>(
                        blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                        mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                        mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                        add_t, add_stride_row, add_stride_channel, add_stride_sample,
                        add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream, 1.0f, q8_1);
                }
            }
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, float>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        } else {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, T>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        }
    }
    return false;
}

// calls launch with the data of dst as float * or nv_bfloat16 *, the output types of the RMS_NORM kernels
template <typename F>
static void rms_norm_launch_typed(ggml_tensor * dst, const F & launch) {
    if (dst->type == GGML_TYPE_BF16) {
        launch((nv_bfloat16 *) dst->data);
    } else {
        launch((float *) dst->data);
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<WARP_SIZE>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<1024>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

template <bool has_w, bool has_f>
static void l2_clip_f32_cuda(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(WARP_SIZE, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(l2_clip_f32<WARP_SIZE, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    } else {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(1024, 1, 1), 32 * sizeof(float), stream);
        ggml_cuda_kernel_launch(l2_clip_f32<1024, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    }
}

void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_are_same_shape(x, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, x, ne);
    GGML_TENSOR_LOCALS(size_t,  nb0, x, nb);

    // broadcast dimensions of w and f have a stride of 0
    auto bcast_stride = [](const ggml_tensor * t, int dim) -> int64_t {
        return t->ne[dim] == 1 ? 0 : (int64_t) (t->nb[dim]/sizeof(float));
    };

    const int64_t ws1 = w ? bcast_stride(w, 1) : 0;
    const int64_t ws2 = w ? bcast_stride(w, 2) : 0;
    const int64_t ws3 = w ? bcast_stride(w, 3) : 0;
    const int64_t fs2 = f ? bcast_stride(f, 2) : 0;
    const int64_t fs3 = f ? bcast_stride(f, 3) : 0;

    const float * x_d = (const float *) x->data;
    const float * w_d = w ? (const float *) w->data : nullptr;
    const float * f_d = f ? (const float *) f->data : nullptr;
    float       * d_d = (float *) dst->data;

    const float eps = ggml_get_op_params_f32(l2_norm, 0);
    const float s   = ggml_get_op_params_f32(scale, 0);
    const float b   = ggml_get_op_params_f32(scale, 1);

    const int64_t s01 = nb01/sizeof(float);
    const int64_t s02 = nb02/sizeof(float);
    const int64_t s03 = nb03/sizeof(float);

    cudaStream_t stream = ctx.stream();

    if (w && f) {
        l2_clip_f32_cuda<true,  true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (w) {
        l2_clip_f32_cuda<true,  false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (f) {
        l2_clip_f32_cuda<false, true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else {
        l2_clip_f32_cuda<false, false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul, ggml_tensor * add) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float *             dst_d  = (float *) (add ? add : mul ? mul : dst)->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    if (mul) {
        const ggml_tensor * weight   = mul->src[0] == dst ? mul->src[1] : mul->src[0];
        const float *       weight_d = (const float *) weight->data;
        if (add) {
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            norm_f32_cuda<true, true>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d,
                                      (const float *) bias->data);
        } else {
            norm_f32_cuda<true, false>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d);
        }
    } else {
        norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    }
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == src0->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_launch_typed(dst, [&](auto * dst_d) {
        rms_norm_f32_cuda(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    });
}

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0   = dst->src[0];
    float *             dst_d  = (float *) scale_tensor->data;
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    float scale;
    memcpy(&scale, (const float *) scale_tensor->op_params + 0, sizeof(float));

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda<true>(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, scale);
}

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor,
                                 const ggml_tensor * q8_1_src1) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    // The next quantized mat-vec reads the result as q8_1 blocks: write them here, into the cache that it looks up.
    void * q8_1 = nullptr;
    int64_t q_args[8];
    if (q8_1_src1 != nullptr) {
        GGML_ASSERT(q8_1_src1->data == mul_tensor->data && ggml_nelements(q8_1_src1) == ggml_nelements(mul_tensor));
        ggml_cuda_mmvq_q8_1_args(q8_1_src1, q_args);
        ctx.q8_1_cache.clear();
        ctx.q8_1_cache.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(
            ctx.pool(), q_args[7]*q_args[6]*q_args[5]*q_args[4] * sizeof(block_q8_1) / QK8_1);
        q8_1 = ctx.q8_1_cache.buf->get();
    }

    bool quantized = false;
    rms_norm_launch_typed(mul_tensor, [&](auto * dst_d) {
        quantized = rms_norm_mul_f32_cuda(rms_norm_src, mul_src, nullptr, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ 0, 0, 0,
                              0, 0, 0, 0,
                              eps, stream, q8_1);
    });

    if (q8_1_src1 != nullptr) {
        if (quantized) {
            ctx.q8_1_cache.set(q8_1_src1, q_args, mul_tensor);
        } else {
            ctx.q8_1_cache.clear();
        }
    }
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor,
                                     const ggml_tensor *         q8_1_src1,
                                     ggml_tensor *               scale_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(add_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(add_src->type == GGML_TYPE_F32 || add_src->type == rms_norm_src->type);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    // the result of the add times one value (scale_tensor is that MUL): the kernel writes the product
    const float * scale = nullptr;
    if (scale_tensor != nullptr) {
        const ggml_tensor * scale_src = scale_tensor->src[0] == add_tensor ? scale_tensor->src[1] : scale_tensor->src[0];
        GGML_ASSERT(q8_1_src1 == nullptr && scale_tensor->type == GGML_TYPE_F32 && add_tensor->type == GGML_TYPE_F32);
        GGML_ASSERT(scale_src->type == GGML_TYPE_F32 && ggml_nelements(scale_src) == 1);
        scale = (const float *) scale_src->data;
    }
    ggml_tensor * out_tensor = scale_tensor ? scale_tensor : add_tensor;

    // see ggml_cuda_op_rms_norm_fused
    void * q8_1 = nullptr;
    int64_t q_args[8];
    if (q8_1_src1 != nullptr) {
        GGML_ASSERT(q8_1_src1->data == add_tensor->data && ggml_nelements(q8_1_src1) == ggml_nelements(add_tensor));
        ggml_cuda_mmvq_q8_1_args(q8_1_src1, q_args);
        ctx.q8_1_cache.clear();
        ctx.q8_1_cache.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(
            ctx.pool(), q_args[7]*q_args[6]*q_args[5]*q_args[4] * sizeof(block_q8_1) / QK8_1);
        q8_1 = ctx.q8_1_cache.buf->get();
    }

    bool quantized = false;
    rms_norm_launch_typed(out_tensor, [&](auto * dst_d) {
        quantized = rms_norm_mul_f32_cuda(rms_norm_src, mul_src, add_src, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ add_s01, add_s02, add_s03,
                              add_ncols, add_nrows, add_nchannels, add_nsamples,
                              eps, stream, q8_1, scale);
    });

    if (q8_1_src1 != nullptr) {
        if (quantized) {
            ctx.q8_1_cache.set(q8_1_src1, q_args, add_tensor);
        } else {
            ctx.q8_1_cache.clear();
        }
    }
}

bool ggml_cuda_op_rms_norm2(ggml_backend_cuda_context & ctx, const ggml_tensor * norm1, const ggml_tensor * mul1, const ggml_tensor * add,
                            const ggml_tensor * scale, const ggml_tensor * norm2, ggml_tensor * mul2, const ggml_tensor * q8_1_src1) {
    const ggml_tensor * x  = norm1->src[0];
    const ggml_tensor * w1 = mul1->src[0] == norm1 ? mul1->src[1] : mul1->src[0];
    const ggml_tensor * r  = add->src[0] == mul1 ? add->src[1] : add->src[0];
    const ggml_tensor * w2 = mul2->src[0] == norm2 ? mul2->src[1] : mul2->src[0];
    ggml_tensor * y = (ggml_tensor *) (scale ? scale : add);

    float eps1 = 0.0f;
    float eps2 = 0.0f;
    memcpy(&eps1, norm1->op_params, sizeof(float));
    memcpy(&eps2, norm2->op_params, sizeof(float));

    const int64_t ncols = x->ne[0];
    const int64_t nrows = ggml_nrows(x);
    const int n4 = ncols / 4;

    const bool rows_ok = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[0] == ncols && ggml_nrows(t) == nrows &&
               t->nb[2] == t->nb[1]*t->ne[1] && t->nb[3] == t->nb[2]*t->ne[2] && ggml_cuda_is_aligned(t, 16) && t->nb[1] % 16 == 0;
    }(x) && [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[0] == ncols && ggml_nrows(t) == nrows &&
               t->nb[2] == t->nb[1]*t->ne[1] && t->nb[3] == t->nb[2]*t->ne[2] && ggml_cuda_is_aligned(t, 16) && t->nb[1] % 16 == 0;
    }(r);
    // w1 and w2 are read as one row of ncols values: a weight broadcast over the rows can have ncols values in another shape
    const bool weights_ok = w1->type == GGML_TYPE_F32 && w2->type == GGML_TYPE_F32 && w1->ne[0] == ncols && w2->ne[0] == ncols &&
                            ggml_nelements(w1) == ncols && ggml_nelements(w2) == ncols &&
                            ggml_is_contiguous(w1) && ggml_is_contiguous(w2) && ggml_cuda_is_aligned(w1, 16) && ggml_cuda_is_aligned(w2, 16);
    const bool outs_ok = y->type == GGML_TYPE_F32 && mul2->type == GGML_TYPE_F32 && ggml_is_contiguous(y) && ggml_is_contiguous(mul2) &&
                         ggml_nelements(y) == ncols*nrows && ggml_nelements(mul2) == ncols*nrows &&
                         ggml_cuda_is_aligned(y, 16) && ggml_cuda_is_aligned(mul2, 16);
    const ggml_tensor * scale_src = scale ? (scale->src[0] == add ? scale->src[1] : scale->src[0]) : nullptr;
    const bool scale_ok = scale == nullptr || (scale->type == GGML_TYPE_F32 && scale_src->type == GGML_TYPE_F32 && ggml_nelements(scale_src) == 1);
    if (ncols % 4 != 0 || n4 > 4096 || nrows > INT_MAX || !rows_ok || !weights_ok || !outs_ok || !scale_ok) {
        return false;
    }

    const float * scale_ptr = scale_src ? (const float *) scale_src->data : nullptr;

    void * q8_1 = nullptr;
    int64_t q_args[8];
    const bool quantize = q8_1_src1 != nullptr && ncols % QK8_1 == 0;
    if (quantize) {
        GGML_ASSERT(q8_1_src1->data == mul2->data && ggml_nelements(q8_1_src1) == ggml_nelements(mul2));
        ggml_cuda_mmvq_q8_1_args(q8_1_src1, q_args);
        ctx.q8_1_cache.clear();
        ctx.q8_1_cache.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(
            ctx.pool(), q_args[7]*q_args[6]*q_args[5]*q_args[4] * sizeof(block_q8_1) / QK8_1);
        q8_1 = ctx.q8_1_cache.buf->get();
    }

    cudaStream_t stream = ctx.stream();
    const int64_t stride_x = x->nb[1] / sizeof(float);
    const int64_t stride_r = r->nb[1] / sizeof(float);
    const dim3 blocks_num(nrows, 1, 1);

#define RMS_NORM2_LAUNCH(BS, VPT) \
    do { \
        const dim3 block_dims(BS, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, BS > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        if (scale_ptr) { \
            if (quantize) ggml_cuda_kernel_launch(rms_norm2_f32<BS, VPT, true, true>,  launch_params, (const float *) x->data, (const float *) w1->data, (const float *) r->data, scale_ptr, (float *) y->data, (const float *) w2->data, (float *) mul2->data, q8_1, (int) ncols, stride_x, stride_r, eps1, eps2); \
            else          ggml_cuda_kernel_launch(rms_norm2_f32<BS, VPT, true, false>, launch_params, (const float *) x->data, (const float *) w1->data, (const float *) r->data, scale_ptr, (float *) y->data, (const float *) w2->data, (float *) mul2->data, q8_1, (int) ncols, stride_x, stride_r, eps1, eps2); \
        } else { \
            if (quantize) ggml_cuda_kernel_launch(rms_norm2_f32<BS, VPT, false, true>,  launch_params, (const float *) x->data, (const float *) w1->data, (const float *) r->data, scale_ptr, (float *) y->data, (const float *) w2->data, (float *) mul2->data, q8_1, (int) ncols, stride_x, stride_r, eps1, eps2); \
            else          ggml_cuda_kernel_launch(rms_norm2_f32<BS, VPT, false, false>, launch_params, (const float *) x->data, (const float *) w1->data, (const float *) r->data, scale_ptr, (float *) y->data, (const float *) w2->data, (float *) mul2->data, q8_1, (int) ncols, stride_x, stride_r, eps1, eps2); \
        } \
    } while (0)

    // the block sizes of rms_norm_f32_dispatch, so that both norms sum in the same order as the unfused kernels
    if (n4 <= 32) {
        RMS_NORM2_LAUNCH(32, 1);
    } else if (n4 <= 128) {
        RMS_NORM2_LAUNCH(128, 1);
    } else if (n4 <= 256) {
        RMS_NORM2_LAUNCH(256, 1);
    } else if (n4 <= 512) {
        RMS_NORM2_LAUNCH(512, 1);
    } else if (n4 <= 1024) {
        RMS_NORM2_LAUNCH(1024, 1);
    } else {
        RMS_NORM2_LAUNCH(1024, 4);
    }
#undef RMS_NORM2_LAUNCH

    if (q8_1_src1 != nullptr) {
        if (quantize) {
            ctx.q8_1_cache.set(q8_1_src1, q_args, mul2);
        } else {
            ctx.q8_1_cache.clear();
        }
    }
    return true;
}

// RMS norm without weight of the rows of V, stored in the K/V cache (VIEW + SET_ROWS): one block per row as the vector path of
// rms_norm_f32 with the same block size, so the norm is the same; the row goes to cache row idx[token] at column head*ncols.
template <int block_size, typename D, typename idx_t>
static __global__ void rms_norm_set_rows_f32(const float * x, const idx_t * idxs, char * dst, const int ncols, const int nheads,
                                             const int64_t nb_dst_row, const float eps) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    const int ncols4 = ncols / 4;
    const float4 * x4 = (const float4 *) (x + (int64_t) row*ncols);

    float4 xs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  tmp = 0.0f;
    if (tid < ncols4) {
        xs  = x4[tid];
        tmp = xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    if (tid < ncols4) {
        const int t = row / nheads;
        const int h = row - t*nheads;
        D * d = (D *) (dst + (int64_t) idxs[t]*nb_dst_row) + (int64_t) h*ncols + 4*tid;
        float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
#if defined(GGML_USE_HIP)
        // the F32 product is rounded before the conversion, as in the unfused path: no mixed-precision FMA to F16
        asm volatile("" : "+v"(r.x), "+v"(r.y), "+v"(r.z), "+v"(r.w));
#endif // defined(GGML_USE_HIP)
        d[0] = ggml_cuda_cast<D>(r.x);
        d[1] = ggml_cuda_cast<D>(r.y);
        d[2] = ggml_cuda_cast<D>(r.z);
        d[3] = ggml_cuda_cast<D>(r.w);
    }
}

template <typename D, typename idx_t>
static void rms_norm_set_rows_f32_cuda(const float * x, const idx_t * idxs, char * dst, const int ncols, const int nheads, const int nrows,
                                       const int64_t nb_dst_row, const float eps, cudaStream_t stream) {
    const int n4 = ncols / 4;
    const dim3 blocks_num(nrows, 1, 1);
#define RMS_NORM_SET_ROWS_LAUNCH(BS) \
    do { \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, dim3(BS, 1, 1), BS > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        ggml_cuda_kernel_launch(rms_norm_set_rows_f32<BS, D, idx_t>, launch_params, x, idxs, dst, ncols, nheads, nb_dst_row, eps); \
    } while (0)
    // the block sizes of rms_norm_f32_dispatch for one float4 per thread
    if (n4 <= 32) {
        RMS_NORM_SET_ROWS_LAUNCH(32);
    } else if (n4 <= 128) {
        RMS_NORM_SET_ROWS_LAUNCH(128);
    } else if (n4 <= 256) {
        RMS_NORM_SET_ROWS_LAUNCH(256);
    } else if (n4 <= 512) {
        RMS_NORM_SET_ROWS_LAUNCH(512);
    } else {
        RMS_NORM_SET_ROWS_LAUNCH(1024);
    }
#undef RMS_NORM_SET_ROWS_LAUNCH
}

bool ggml_cuda_op_rms_norm_set_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * norm, const ggml_tensor * set_rows) {
    const ggml_tensor * x    = norm->src[0];
    const ggml_tensor * rows = set_rows->src[0];
    const ggml_tensor * idx  = set_rows->src[1];

    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));

    const int64_t ncols  = x->ne[0];
    const int64_t nheads = x->ne[1];
    const int64_t ntok   = x->ne[2];
    // contiguous F32 rows of whole float4 (the vector path of rms_norm_f32), 2D rows and indices
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[3] != 1 || ncols % 4 != 0 || ncols/4 > 1024 || !ggml_cuda_is_aligned(x, 16) ||
            rows->ne[0] != ncols*nheads || rows->ne[1] != ntok || rows->ne[2] != 1 || rows->ne[3] != 1 ||
            idx->ne[0] != ntok || idx->ne[1] != 1 || idx->ne[2] != 1 || !ggml_is_contiguous(idx) ||
            set_rows->ne[2] != 1 || set_rows->ne[3] != 1 || ntok*nheads > INT_MAX) {
        return false;
    }

    const char * idx_d = (const char *) idx->data;
    char * dst_d = (char *) set_rows->data;
    const float * x_d = (const float *) x->data;
    const int64_t nb1 = set_rows->nb[1];
    cudaStream_t stream = ctx.stream();

#define RMS_NORM_SET_ROWS_TYPES(D) \
    do { \
        if (idx->type == GGML_TYPE_I64) { \
            rms_norm_set_rows_f32_cuda<D, int64_t>(x_d, (const int64_t *) idx_d, dst_d, ncols, nheads, ntok*nheads, nb1, eps, stream); \
        } else { \
            rms_norm_set_rows_f32_cuda<D, int32_t>(x_d, (const int32_t *) idx_d, dst_d, ncols, nheads, ntok*nheads, nb1, eps, stream); \
        } \
    } while (0)
    switch (set_rows->type) {
        case GGML_TYPE_F16:
            RMS_NORM_SET_ROWS_TYPES(half);
            return true;
        case GGML_TYPE_F32:
            RMS_NORM_SET_ROWS_TYPES(float);
            return true;
        case GGML_TYPE_BF16:
            RMS_NORM_SET_ROWS_TYPES(nv_bfloat16);
            return true;
        default:
            return false;
    }
#undef RMS_NORM_SET_ROWS_TYPES
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}
