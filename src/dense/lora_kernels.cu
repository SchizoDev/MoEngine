// src/dense/lora_kernels.cu - Blackwell sm_120 CUDA kernels for runtime LoRA overlay.
// Computes y[T, rows] += scale * (x[T, cols] @ A^T) @ B^T with BF16 A/B weights and FP32 activations.
// Width-invariant for decode (1 <= T <= 8), pre-allocated scratch, zero syncs/allocs, 100% CUDA-graph safe.
#include "moengine/dense/lora.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace moengine::dense {

namespace {

constexpr int kDecodeMaxT = 16;
constexpr int kVerifyMaxT = 32;

// Stage 1 (Decode / Verify 1 <= T <= 16): 1 warp per (rank row k, token group blockIdx.y) for full 82-SM occupancy.
// Vectorized float2 + __nv_bfloat162 loads for full memory coalescing; bit-exact width-invariant vs T=1.
template <int T_MAX>
__global__ void lora_a_decode_kernel(const __nv_bfloat16* __restrict__ A, const float* __restrict__ x,
                                     float* __restrict__ h, int32_t rank, int64_t cols, int32_t T) {
    const int k = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int t_beg = static_cast<int>(blockIdx.y) * T_MAX;
    const int tc = (T - t_beg < T_MAX) ? (T - t_beg) : T_MAX;
    const int lane = threadIdx.x & 31;
    if (k >= rank || tc <= 0) return;

    const __nv_bfloat16* a_row = A + static_cast<size_t>(k) * static_cast<size_t>(cols);
    const float* x_base = x + static_cast<size_t>(t_beg) * static_cast<size_t>(cols);
    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    const int64_t cols2 = cols >> 1;
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(a_row);
    for (int64_t c = lane; c < cols2; c += 32) {
        const float2 av = __bfloat1622float2(__ldg(a2 + c));
        if constexpr (T_MAX == 1) {
            const float2 xv = __ldg(reinterpret_cast<const float2*>(x_base) + c);
            acc[0] = fmaf(av.x, xv.x, fmaf(av.y, xv.y, acc[0]));
        } else {
            for (int t = 0; t < tc; ++t) {
                const float2 xv = __ldg(reinterpret_cast<const float2*>(x_base + static_cast<size_t>(t) * cols) + c);
                acc[t] = fmaf(av.x, xv.x, fmaf(av.y, xv.y, acc[t]));
            }
        }
    }
    if ((cols & 1) != 0 && lane == 0) {
        const float av = __bfloat162float(a_row[cols - 1]);
        if constexpr (T_MAX == 1) {
            acc[0] = fmaf(av, x_base[cols - 1], acc[0]);
        } else {
            for (int t = 0; t < tc; ++t) acc[t] = fmaf(av, x_base[static_cast<size_t>(t) * cols + cols - 1], acc[t]);
        }
    }

    if constexpr (T_MAX == 1) {
        float v = acc[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) h[static_cast<size_t>(t_beg) * rank + k] = v;
    } else {
        for (int t = 0; t < tc; ++t) {
            float v = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) h[static_cast<size_t>(t_beg + t) * rank + k] = v;
        }
    }
}

// Stage 2 (Decode 1 <= T <= 8): 1 thread per output row `row`, loads h[0..T-1, 0..rank-1] into shared memory once.
template <int T_MAX>
__global__ void lora_b_decode_add_kernel(const __nv_bfloat16* __restrict__ B, const float* __restrict__ h,
                                         float* __restrict__ y, int64_t rows, int32_t rank, float scale, int32_t T) {
    extern __shared__ float sh_h[];
    const int total_h = T * rank;
    for (int i = threadIdx.x; i < total_h; i += blockDim.x) sh_h[i] = h[i];
    __syncthreads();

    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* b_row = B + static_cast<size_t>(row) * static_cast<size_t>(rank);
    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    const int r2 = rank >> 1;
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(b_row);
    for (int k = 0; k < r2; ++k) {
        const float2 bv = __bfloat1622float2(__ldg(b2 + k));
        if constexpr (T_MAX == 1) {
            acc[0] = fmaf(bv.x, sh_h[2 * k], fmaf(bv.y, sh_h[2 * k + 1], acc[0]));
        } else {
            for (int t = 0; t < T; ++t) {
                const float* ht = sh_h + t * rank;
                acc[t] = fmaf(bv.x, ht[2 * k], fmaf(bv.y, ht[2 * k + 1], acc[t]));
            }
        }
    }
    if ((rank & 1) != 0) {
        const float bv = __bfloat162float(b_row[rank - 1]);
        if constexpr (T_MAX == 1) {
            acc[0] = fmaf(bv, sh_h[rank - 1], acc[0]);
        } else {
            for (int t = 0; t < T; ++t) acc[t] = fmaf(bv, sh_h[t * rank + rank - 1], acc[t]);
        }
    }

    if constexpr (T_MAX == 1) {
        y[row] += scale * acc[0];
    } else {
        for (int t = 0; t < T; ++t) {
            y[static_cast<size_t>(t) * static_cast<size_t>(rows) + static_cast<size_t>(row)] += scale * acc[t];
        }
    }
}

// Prefill (T > 32): SMEM-tiled FP32 GEMM (BM=64, BN=32, BK=16) for A -> 64x less DRAM weight traffic & FP32 accuracy.
__global__ __launch_bounds__(256)
void lora_a_tiled_f32_kernel(const __nv_bfloat16* __restrict__ A, const float* __restrict__ x,
                             float* __restrict__ h, int32_t rank, int64_t cols, int32_t T) {
    constexpr int BM = 64, BN = 32, BK = 16;
    const int tid = threadIdx.x;
    const int ty = tid >> 4;   // 0..15
    const int tx = tid & 15;   // 0..15
    const int n_beg = static_cast<int>(blockIdx.x) * BN;
    const int m_beg = static_cast<int>(blockIdx.y) * BM;

    __shared__ float s_x[BM][BK + 1];
    __shared__ float s_a[BN][BK + 1];

    float acc[4][2] = {};
    for (int64_t k0 = 0; k0 < cols; k0 += BK) {
        const int64_t gk = k0 + tx;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = ty + i * 16;
            const int gm = m_beg + r;
            s_x[r][tx] = (gm < T && gk < cols) ? __ldg(x + static_cast<size_t>(gm) * static_cast<size_t>(cols) + gk) : 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = ty + i * 16;
            const int gn = n_beg + r;
            s_a[r][tx] = (gn < rank && gk < cols)
                ? __bfloat162float(__ldg(A + static_cast<size_t>(gn) * static_cast<size_t>(cols) + gk))
                : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float a0 = s_a[tx][k];
            const float a1 = s_a[tx + 16][k];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float xv = s_x[ty + i * 16][k];
                acc[i][0] = fmaf(xv, a0, acc[i][0]);
                acc[i][1] = fmaf(xv, a1, acc[i][1]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m_beg + ty + i * 16;
        if (gm < T) {
            const int gn0 = n_beg + tx;
            const int gn1 = gn0 + 16;
            if (gn0 < rank) h[static_cast<size_t>(gm) * static_cast<size_t>(rank) + gn0] = acc[i][0];
            if (gn1 < rank) h[static_cast<size_t>(gm) * static_cast<size_t>(rank) + gn1] = acc[i][1];
        }
    }
}

// Prefill (T > 32): SMEM-tiled FP32 GEMM + scale-add (BM=64, BN=64, BK=16) for B.
__global__ __launch_bounds__(256)
void lora_b_tiled_add_f32_kernel(const __nv_bfloat16* __restrict__ B, const float* __restrict__ h,
                                 float* __restrict__ y, int64_t rows, int32_t rank, float scale, int32_t T) {
    constexpr int BM = 64, BN = 64, BK = 16;
    const int tid = threadIdx.x;
    const int ty = tid >> 4;   // 0..15
    const int tx = tid & 15;   // 0..15
    const int64_t n_beg = static_cast<int64_t>(blockIdx.x) * BN;
    const int m_beg = static_cast<int>(blockIdx.y) * BM;

    __shared__ float s_h[BM][BK + 1];
    __shared__ float s_b[BN][BK + 1];

    float acc[4][4] = {};
    for (int32_t k0 = 0; k0 < rank; k0 += BK) {
        const int32_t gk = k0 + tx;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = ty + i * 16;
            const int gm = m_beg + r;
            s_h[r][tx] = (gm < T && gk < rank) ? __ldg(h + static_cast<size_t>(gm) * static_cast<size_t>(rank) + gk) : 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = ty + i * 16;
            const int64_t gn = n_beg + r;
            s_b[r][tx] = (gn < rows && gk < rank)
                ? __bfloat162float(__ldg(B + static_cast<size_t>(gn) * static_cast<size_t>(rank) + gk))
                : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float b0 = s_b[tx][k];
            const float b1 = s_b[tx + 16][k];
            const float b2 = s_b[tx + 32][k];
            const float b3 = s_b[tx + 48][k];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float hv = s_h[ty + i * 16][k];
                acc[i][0] = fmaf(hv, b0, acc[i][0]);
                acc[i][1] = fmaf(hv, b1, acc[i][1]);
                acc[i][2] = fmaf(hv, b2, acc[i][2]);
                acc[i][3] = fmaf(hv, b3, acc[i][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m_beg + ty + i * 16;
        if (gm < T) {
            float* y_row = y + static_cast<size_t>(gm) * static_cast<size_t>(rows);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t gn = n_beg + tx + j * 16;
                if (gn < rows) y_row[gn] += scale * acc[i][j];
            }
        }
    }
}

void launch_lora_decode_slice(const __nv_bfloat16* A, const __nv_bfloat16* B,
                              const float* x_f32, float* y_f32, float* scratch_f32,
                              int64_t rows, int64_t cols, int32_t r, float scale, int32_t tc, cudaStream_t stream) {
    // 1 warp per CTA for A -> 64+ CTAs across 82 SMs (instead of 8 CTAs with 8 warps/CTA);
    // for tc > 4, tile tokens in groups of 4 along blockIdx.y (256 CTAs for r=64, tc=16 -> full 82-SM saturation).
    const unsigned grid_a_x = static_cast<unsigned>(r);
    const unsigned grid_b = static_cast<unsigned>((rows + 255) / 256);
    const size_t shmem_b = static_cast<size_t>(tc) * static_cast<size_t>(r) * sizeof(float);
    if (tc == 1) {
        lora_a_decode_kernel<1><<<dim3(grid_a_x, 1u), 32, 0, stream>>>(A, x_f32, scratch_f32, r, cols, 1);
        lora_b_decode_add_kernel<1><<<grid_b, 256, shmem_b, stream>>>(B, scratch_f32, y_f32, rows, r, scale, 1);
    } else if (tc <= 4) {
        lora_a_decode_kernel<4><<<dim3(grid_a_x, 1u), 32, 0, stream>>>(A, x_f32, scratch_f32, r, cols, tc);
        lora_b_decode_add_kernel<4><<<grid_b, 256, shmem_b, stream>>>(B, scratch_f32, y_f32, rows, r, scale, tc);
    } else if (tc <= 8) {
        lora_a_decode_kernel<4><<<dim3(grid_a_x, static_cast<unsigned>((tc + 3) / 4)), 32, 0, stream>>>(
            A, x_f32, scratch_f32, r, cols, tc);
        lora_b_decode_add_kernel<8><<<grid_b, 256, shmem_b, stream>>>(B, scratch_f32, y_f32, rows, r, scale, tc);
    } else {
        lora_a_decode_kernel<4><<<dim3(grid_a_x, static_cast<unsigned>((tc + 3) / 4)), 32, 0, stream>>>(
            A, x_f32, scratch_f32, r, cols, tc);
        lora_b_decode_add_kernel<kDecodeMaxT><<<grid_b, 256, shmem_b, stream>>>(B, scratch_f32, y_f32, rows, r, scale, tc);
    }
}

}  // namespace

int lora_add_f32_gpu(const LoraWeight& lw, int64_t rows, int64_t cols, const float* x_f32, float* y_f32,
                     int32_t n_tokens, float* scratch_f32, cudaStream_t stream, int32_t scratch_max_tokens) {
    if (lw.rank <= 0 || lw.a_bf16 == nullptr || lw.b_bf16 == nullptr || lw.scale == 0.0f) return 0;
    if (x_f32 == nullptr || y_f32 == nullptr || scratch_f32 == nullptr || rows <= 0 || cols <= 0 || n_tokens <= 0)
        return 1;

    const auto* A = static_cast<const __nv_bfloat16*>(lw.a_bf16);
    const auto* B = static_cast<const __nv_bfloat16*>(lw.b_bf16);
    const int32_t r = lw.rank;

    if (n_tokens <= kVerifyMaxT) {
        for (int32_t t0 = 0; t0 < n_tokens; t0 += kDecodeMaxT) {
            const int32_t tc = std::min<int32_t>(kDecodeMaxT, n_tokens - t0);
            launch_lora_decode_slice(A, B,
                                     x_f32 + static_cast<size_t>(t0) * static_cast<size_t>(cols),
                                     y_f32 + static_cast<size_t>(t0) * static_cast<size_t>(rows),
                                     scratch_f32, rows, cols, r, lw.scale, tc, stream);
        }
        return cudaGetLastError() == cudaSuccess ? 0 : 2;
    }

    const int32_t tile_cap = std::max<int32_t>(64, scratch_max_tokens);
    const unsigned grid_ax = static_cast<unsigned>((r + 31) / 32);
    const unsigned grid_bx = static_cast<unsigned>((rows + 63) / 64);
    for (int32_t t0 = 0; t0 < n_tokens; t0 += tile_cap) {
        const int32_t tc = std::min<int32_t>(tile_cap, n_tokens - t0);
        const unsigned grid_m = static_cast<unsigned>((tc + 63) / 64);
        lora_a_tiled_f32_kernel<<<dim3(grid_ax, grid_m), 256, 0, stream>>>(
            A, x_f32 + static_cast<size_t>(t0) * static_cast<size_t>(cols), scratch_f32, r, cols, tc);
        lora_b_tiled_add_f32_kernel<<<dim3(grid_bx, grid_m), 256, 0, stream>>>(
            B, scratch_f32, y_f32 + static_cast<size_t>(t0) * static_cast<size_t>(rows), rows, r, lw.scale, tc);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}

}  // namespace moengine::dense
