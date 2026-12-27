// src/kernels/cuda/bf16_gemv.cu - the BF16 GEMV.  See the header for why it is not `s_gemv`.
#include "moengine/kernels/bf16_gemv.hpp"

#include "moengine/kernels/bf16_bits.hpp"
#include "moengine/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "moengine/log.hpp"

namespace moengine::kernels {
namespace {

constexpr int THREADS = 256;

/// One thread per output row, walking it contiguously.  Kept as the naive reference the split version is
/// checked against, and used directly for the shapes where the output width is already large.
__global__ void bf16_gemv_naive_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                       float* __restrict__ y, long long n_in, long long n_out) {
    const long long o = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    const uint16_t* row = w + o * n_in;
    float acc = 0.0f;
    for (long long i = 0; i < n_in; ++i)
        acc += f32_from_bf16(x[i]) * f32_from_bf16(row[i]);
    y[o] = acc;
}

/// One WARP per output row, lanes striding the reduction axis.  For a fixed `i` consecutive lanes touch
/// consecutive addresses in this layout, so the load is coalesced - the property that took `gr_read` from
/// 262 ms/token to 8.9.
__global__ void bf16_gemv_warp_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                      float* __restrict__ y, long long n_in, long long n_out) {
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long o = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    if (o >= n_out) return;
    const int lane = threadIdx.x & 31;
    const uint16_t* row = w + o * n_in;
    float acc = 0.0f;
    if ((n_in & 7) == 0 && ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(row)) & 15u) == 0u) {
        const auto* xv = reinterpret_cast<const uint4*>(x);
        const auto* rv = reinterpret_cast<const uint4*>(row);
        const long long nv = n_in >> 3;
        for (long long i = lane; i < nv; i += 32) {
            const uint4 a = __ldg(xv + i);
            const uint4 b = __ldg(rv + i);
            acc = fmaf(f32_from_bf16(static_cast<uint16_t>(a.x)), f32_from_bf16(static_cast<uint16_t>(b.x)), acc);
            acc = fmaf(f32_from_bf16(static_cast<uint16_t>(a.x >> 16)), f32_from_bf16(static_cast<uint16_t>(b.x >> 16)), acc);
            acc = fmaf(f32_from_bf16(static_cast<uint16_t>(a.y)), f32_from_bf16(static_cast<uint16_t>(b.y)), acc);
            acc = fmaf(f32_from_bf16(static_cast<uint16_t>(a.y >> 16)), f32_from_bf16(static_cast<uint16_t>(b.y >> 16)), acc);
            acc = fmaf(f32_from_bf16(static_cast<uint16_t>(a.z)), f32_from_bf16(static_cast<uint16_t>(b.z)), acc);
            acc = fmaf(f32_from_bf16(static_cast<uint16_t>(a.z >> 16)), f32_from_bf16(static_cast<uint16_t>(b.z >> 16)), acc);
            acc = fmaf(f32_from_bf16(static_cast<uint16_t>(a.w)), f32_from_bf16(static_cast<uint16_t>(b.w)), acc);
            acc = fmaf(f32_from_bf16(static_cast<uint16_t>(a.w >> 16)), f32_from_bf16(static_cast<uint16_t>(b.w >> 16)), acc);
        }
    } else {
        for (long long i = lane; i < n_in; i += 32)
            acc += f32_from_bf16(x[i]) * f32_from_bf16(row[i]);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) y[o] = acc;
}

/// Multi-token warp-per-row BF16 GEMV reading each BF16 weight row ONCE across `TN` tokens while executing the
/// exact same 32-lane FMA + warp-down reduction tree per token as `bf16_gemv_warp_kernel` (bitwise identical to T=1).
template <int TN>
__global__ void bf16_gemv_warp_batch_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                            float* __restrict__ y, long long n_in, long long n_out, long long ld_y) {
    moengine::kernels::pdl_wait();
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long o = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    if (o >= n_out) return;
    const int lane = threadIdx.x & 31;
    const uint16_t* row = w + o * n_in;
    float acc[TN];
#pragma unroll
    for (int t = 0; t < TN; ++t) acc[t] = 0.0f;
    if ((n_in & 7) == 0 && ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(row)) & 15u) == 0u) {
        const auto* xv = reinterpret_cast<const uint4*>(x);
        const auto* rv = reinterpret_cast<const uint4*>(row);
        const long long nv = n_in >> 3;
        for (long long i = lane; i < nv; i += 32) {
            const uint4 b = __ldg(rv + i);
            const float w0 = f32_from_bf16(static_cast<uint16_t>(b.x));
            const float w1 = f32_from_bf16(static_cast<uint16_t>(b.x >> 16));
            const float w2 = f32_from_bf16(static_cast<uint16_t>(b.y));
            const float w3 = f32_from_bf16(static_cast<uint16_t>(b.y >> 16));
            const float w4 = f32_from_bf16(static_cast<uint16_t>(b.z));
            const float w5 = f32_from_bf16(static_cast<uint16_t>(b.z >> 16));
            const float w6 = f32_from_bf16(static_cast<uint16_t>(b.w));
            const float w7 = f32_from_bf16(static_cast<uint16_t>(b.w >> 16));
#pragma unroll
            for (int t = 0; t < TN; ++t) {
                const uint4 a = __ldg(xv + static_cast<long long>(t) * nv + i);
                acc[t] = fmaf(f32_from_bf16(static_cast<uint16_t>(a.x)), w0, acc[t]);
                acc[t] = fmaf(f32_from_bf16(static_cast<uint16_t>(a.x >> 16)), w1, acc[t]);
                acc[t] = fmaf(f32_from_bf16(static_cast<uint16_t>(a.y)), w2, acc[t]);
                acc[t] = fmaf(f32_from_bf16(static_cast<uint16_t>(a.y >> 16)), w3, acc[t]);
                acc[t] = fmaf(f32_from_bf16(static_cast<uint16_t>(a.z)), w4, acc[t]);
                acc[t] = fmaf(f32_from_bf16(static_cast<uint16_t>(a.z >> 16)), w5, acc[t]);
                acc[t] = fmaf(f32_from_bf16(static_cast<uint16_t>(a.w)), w6, acc[t]);
                acc[t] = fmaf(f32_from_bf16(static_cast<uint16_t>(a.w >> 16)), w7, acc[t]);
            }
        }
    } else {
        for (long long i = lane; i < n_in; i += 32) {
            const float wb = f32_from_bf16(row[i]);
#pragma unroll
            for (int t = 0; t < TN; ++t) {
                acc[t] += f32_from_bf16(x[static_cast<long long>(t) * n_in + i]) * wb;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TN; ++t) {
        for (int off = 16; off > 0; off >>= 1) acc[t] += __shfl_down_sync(0xFFFFFFFFu, acc[t], off);
        if (lane == 0) y[static_cast<long long>(t) * ld_y + o] = acc[t];
    }
}

/// TPR lanes cooperate on ONE row's reduction: `threads_per_row` threads each take a strided slice and the
/// block reduces through shared memory.  Used when the output width is too small to fill the machine.
__global__ void bf16_gemv_split_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                       float* __restrict__ y, long long n_in, long long n_out, int tpr) {
    extern __shared__ float scratch[];
    const long long o = blockIdx.x;
    if (o >= n_out) return;
    const int t = threadIdx.x;                 // 0 .. tpr-1
    const uint16_t* row = w + o * n_in;
    float acc = 0.0f;
    for (long long i = t; i < n_in; i += tpr)
        acc += f32_from_bf16(x[i]) * f32_from_bf16(row[i]);
    // block reduction; `tpr` is at most a few hundred, so a tree in shared is enough
    scratch[t] = acc;
    __syncthreads();
    for (int off = tpr >> 1; off > 0; off >>= 1) {
        if (t < off) scratch[t] += scratch[t + off];
        __syncthreads();
    }
    if (t == 0) y[o] = scratch[0];
}

inline void finish(void* stream, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        moengine::log::error("moengine", "%s launch: %s", what, cudaGetErrorString(e));
        return;
    }
    if (stream != nullptr) return;
    const cudaError_t s = cudaDeviceSynchronize();
    if (s != cudaSuccess) {
        moengine::log::error("moengine", "%s: %s", what, cudaGetErrorString(s));
        return;
    }
}

}  // namespace

void bf16_gemv(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    // **THE NAIVE KERNEL IS UNCOALESCED, SO IT IS NOT THE DEFAULT.**
    //
    // `bf16_gemv_naive_kernel` gives one THREAD per output row and walks the row contiguously, so at a fixed
    // `i` the 32 threads of a warp read `w[(o+k)*n_in + i]` - addresses `n_in * 2` bytes apart.  Every load in
    // the kernel's inner loop costs 32 transactions instead of 1, far below the memory floor.
    //
    // `bf16_gemv_warp_kernel` is checked against it by `bf16_gemv_parity` and is coalesced -
    // consecutive lanes touch consecutive addresses - which is the property `gr_read`'s comment records.  The threshold below is where warp-per-row has enough rows to
    // fill the machine: 8 warps per block, so 64 rows is 8 blocks and 128 is 16, against 48 SMs.
    if (n_out >= 64) {
        const int warps = THREADS / 32;
        const unsigned grid = (unsigned) ((n_out + warps - 1) / warps);
        bf16_gemv_warp_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(x, w, y, n_in, n_out);
        finish(stream, "bf16_gemv(warp)");
        return;
    }
    // Below the threshold the warp kernel would leave most of the machine idle, and the naive one is at least
    // not wasting warps.  It is still uncoalesced, so this is the branch to revisit if a small-output caller
    // ever shows up hot in the profile.
    const unsigned grid = (unsigned) ((n_out + THREADS - 1) / THREADS);
    bf16_gemv_naive_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(x, w, y, n_in, n_out);
    finish(stream, "bf16_gemv");
}

void bf16_gemv_split(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out,
                     int threads_per_row, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    // WARP-PER-ROW when the caller asks for 32, because that path needs no shared memory and no barrier - and
    // with 48 output rows it is the configuration that fills the machine.  A `tpr` that is not 32 and not a
    // power of two is refused rather than quietly rounded, because the tree reduction below needs one.
    if (threads_per_row == 32) {
        const int warps = THREADS / 32;
        const unsigned grid = (unsigned) ((n_out + warps - 1) / warps);
        bf16_gemv_warp_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(x, w, y, n_in, n_out);
        finish(stream, "bf16_gemv_split(warp)");
        return;
    }
    if (threads_per_row <= 0 || (threads_per_row & (threads_per_row - 1)) != 0) {
        moengine::log::error("moengine", "bf16_gemv_split: threads_per_row %d must be a power of two (32 selects the "
                             "warp-per-row path)", threads_per_row);
        return;
    }
    const unsigned grid = (unsigned) n_out;
    bf16_gemv_split_kernel<<<grid, threads_per_row, (size_t) threads_per_row * sizeof(float),
                             (cudaStream_t) stream>>>(x, w, y, n_in, n_out, threads_per_row);
    finish(stream, "bf16_gemv_split");
}

void bf16_gemv_split_batch(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out,
                           int64_t ld_y, int n_tok, void* stream) {
    if (n_in <= 0 || n_out <= 0 || n_tok <= 0) return;
    const int warps = THREADS / 32;
    const unsigned grid = (unsigned) ((n_out + warps - 1) / warps);
    const cudaStream_t cu = (cudaStream_t) stream;
    int t0 = 0;
    while (t0 < n_tok) {
        const int rem = n_tok - t0;
        const uint16_t* xt = x + static_cast<int64_t>(t0) * n_in;
        float* yt = y + static_cast<int64_t>(t0) * ld_y;
        int take = 1;
        if (rem >= 8) {
            take = 8;
            launch_pdl(bf16_gemv_warp_batch_kernel<8>, dim3(grid), dim3(THREADS), 0, cu, xt, w, yt,
                       (long long) n_in, (long long) n_out, (long long) ld_y);
        } else if (rem >= 4) {
            take = 4;
            launch_pdl(bf16_gemv_warp_batch_kernel<4>, dim3(grid), dim3(THREADS), 0, cu, xt, w, yt,
                       (long long) n_in, (long long) n_out, (long long) ld_y);
        } else if (rem == 3) {
            take = 3;
            launch_pdl(bf16_gemv_warp_batch_kernel<3>, dim3(grid), dim3(THREADS), 0, cu, xt, w, yt,
                       (long long) n_in, (long long) n_out, (long long) ld_y);
        } else if (rem == 2) {
            take = 2;
            launch_pdl(bf16_gemv_warp_batch_kernel<2>, dim3(grid), dim3(THREADS), 0, cu, xt, w, yt,
                       (long long) n_in, (long long) n_out, (long long) ld_y);
        } else {
            take = 1;
            launch_pdl(bf16_gemv_warp_batch_kernel<1>, dim3(grid), dim3(THREADS), 0, cu, xt, w, yt,
                       (long long) n_in, (long long) n_out, (long long) ld_y);
        }
        finish(stream, "bf16_gemv_split_batch");
        t0 += take;
    }
}

namespace {

template <bool IS_MXFP8, int NT>
__global__ void __launch_bounds__(128) fp8_dense_gemv_fp32_kernel(const float* __restrict__ x,
                                                                  const uint8_t* __restrict__ w,
                                                                  float* __restrict__ y,
                                                                  long long n_in, long long n_out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long o = (long long) blockIdx.x * 4 + warp;
    if (o >= n_out) return;
    const long long nblocks = (n_in + 127) / 128;
    const uint8_t* row = w + (size_t) o * (size_t) nblocks * 132u;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (long long b = 0; b < nblocks; ++b) {
        const uint8_t* blk = row + (size_t) b * 132u;
        float sc;
        if constexpr (IS_MXFP8) {
            const uint8_t e = blk[lane >> 3];
            sc = (e == 0u) ? 0.0f : __uint_as_float((uint32_t) e << 23);
        } else {
            sc = *reinterpret_cast<const float*>(blk);
        }
        const long long c0 = b * 128 + lane * 4;
        if (c0 < n_in) {
            const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk + 4 + lane * 4);
            const float2 w01 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (q4 & 0xFFFFu), __NV_E4M3));
            const float2 w23 = __half22float2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (q4 >> 16), __NV_E4M3));
            if (c0 + 4 <= n_in) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float4 xv = *reinterpret_cast<const float4*>(x + (size_t) t * (size_t) n_in + c0);
                    float p = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, w23.y * xv.w)));
                    acc[t] = fmaf(sc, p, acc[t]);
                }
            } else {
                const float wv[4] = {w01.x, w01.y, w23.x, w23.y};
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    float p = 0.0f;
                    for (int j = 0; j < 4 && c0 + j < n_in; ++j)
                        p = fmaf(wv[j], x[(size_t) t * (size_t) n_in + c0 + j], p);
                    acc[t] = fmaf(sc, p, acc[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) y[(size_t) t * (size_t) n_out + o] = v;
    }
}

template <bool IS_MXFP8>
void launch_fp8_dense_gemv(const float* x, const void* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                           void* stream, const char* what) {
    if (n_in <= 0 || n_out <= 0 || ncols <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const unsigned grid = static_cast<unsigned>((n_out + 3) / 4);
    for (int t0 = 0; t0 < ncols;) {
        const int rem = ncols - t0;
        const float* xt = x + (size_t) t0 * (size_t) n_in;
        float* yt = y + (size_t) t0 * (size_t) n_out;
        int take = 1;
        if (rem >= 8) { take = 8; fp8_dense_gemv_fp32_kernel<IS_MXFP8, 8><<<grid, 128, 0, cu>>>(xt, (const uint8_t*) w, yt, n_in, n_out); }
        else if (rem >= 4) { take = 4; fp8_dense_gemv_fp32_kernel<IS_MXFP8, 4><<<grid, 128, 0, cu>>>(xt, (const uint8_t*) w, yt, n_in, n_out); }
        else if (rem == 3) { take = 3; fp8_dense_gemv_fp32_kernel<IS_MXFP8, 3><<<grid, 128, 0, cu>>>(xt, (const uint8_t*) w, yt, n_in, n_out); }
        else if (rem == 2) { take = 2; fp8_dense_gemv_fp32_kernel<IS_MXFP8, 2><<<grid, 128, 0, cu>>>(xt, (const uint8_t*) w, yt, n_in, n_out); }
        else { take = 1; fp8_dense_gemv_fp32_kernel<IS_MXFP8, 1><<<grid, 128, 0, cu>>>(xt, (const uint8_t*) w, yt, n_in, n_out); }
        finish(stream, what);
        t0 += take;
    }
}

template <bool IS_MXFP8>
__global__ void fp8_dense_dequant_bf16_kernel(const uint8_t* __restrict__ w, long long row0, long long n_rows,
                                              long long n_cols, uint16_t* __restrict__ out) {
    const long long idx = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = n_rows * n_cols;
    if (idx >= total) return;
    const long long r = idx / n_cols;
    const long long c = idx - r * n_cols;
    const long long nblocks = (n_cols + 127) / 128;
    const uint8_t* blk = w + (size_t) ((row0 + r) * nblocks + (c >> 7)) * 132u;
    float sc;
    if constexpr (IS_MXFP8) {
        const uint8_t e = blk[(c & 127) >> 5];
        sc = (e == 0u) ? 0.0f : __uint_as_float((uint32_t) e << 23);
    } else {
        sc = *reinterpret_cast<const float*>(blk);
    }
    const uint8_t code = blk[4 + (c & 127)];
    const float v = __half2float(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) code, __NV_E4M3)) * sc;
    out[idx] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

}  // namespace

void fp8_b128_gemv_fp32_cols(const float* x, const void* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                             void* stream) {
    launch_fp8_dense_gemv<false>(x, w, y, n_in, n_out, ncols, stream, "fp8_b128_gemv_fp32_cols");
}

void mxfp8_gemv_fp32_cols(const float* x, const void* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                          void* stream) {
    launch_fp8_dense_gemv<true>(x, w, y, n_in, n_out, ncols, stream, "mxfp8_gemv_fp32_cols");
}

void fp8_b128_dequant_bf16(const void* w, int64_t row0, int64_t n_rows, int64_t n_cols, uint16_t* out_bf16,
                           void* stream) {
    const int64_t total = n_rows * n_cols;
    if (total <= 0) return;
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    fp8_dense_dequant_bf16_kernel<false><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(w), row0, n_rows, n_cols, out_bf16);
    finish(stream, "fp8_b128_dequant_bf16");
}

void mxfp8_dequant_bf16(const void* w, int64_t row0, int64_t n_rows, int64_t n_cols, uint16_t* out_bf16,
                        void* stream) {
    const int64_t total = n_rows * n_cols;
    if (total <= 0) return;
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    fp8_dense_dequant_bf16_kernel<true><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(w), row0, n_rows, n_cols, out_bf16);
    finish(stream, "mxfp8_dequant_bf16");
}

}  // namespace moengine::kernels
