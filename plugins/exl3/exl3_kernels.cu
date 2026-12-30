// plugins/exl3/exl3_kernels.cu - Self-contained Blackwell CUDA EXL3 trellis + Hadamard kernels.
//
// Strictly isolated from internal MoEngine headers: includes only exl3_kernels.cuh, STL, and CUDA/cuBLAS.
#include "exl3_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

namespace moengine_exl3_gpu {

namespace {

constexpr float   kInvSqrt128    = 0.08838834764831845f;
constexpr int32_t kDecodeMaxT    = 8;
constexpr int32_t kVerifyMaxT    = 32;
constexpr int32_t kPrefillTileT  = 1024;
constexpr int32_t kPrefillTileN  = 2048;  // Multiple of 128 (16 H_128 blocks)
constexpr size_t  kSplitKMinBuf  = 16ull << 20;

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---------------------------------------------------------------------------
// Device codebook decoders (exact ExLlamaV3 bit-level formulas)
// ---------------------------------------------------------------------------

template <int CB>
__device__ __forceinline__ __half2 decode_cb2(uint32_t w0, uint32_t w1) {
    if constexpr (CB == 0) {
        // 3inst
        uint32_t x0 = w0 * 89226354u + 64248484u;
        uint32_t x1 = w1 * 89226354u + 64248484u;
        x0 = (x0 & 0x8fff8fffu) ^ 0x3b603b60u;
        x1 = (x1 & 0x8fff8fffu) ^ 0x3b603b60u;
        const __half2 h0 = *reinterpret_cast<const __half2*>(&x0);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&x1);
        return __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
    } else if constexpr (CB == 1) {
        // mcg
        uint32_t x0 = w0 * 0xCBAC1FEDu;
        uint32_t x1 = w1 * 0xCBAC1FEDu;
        x0 = (x0 & 0x8fff8fffu) ^ 0x3b603b60u;
        x1 = (x1 & 0x8fff8fffu) ^ 0x3b603b60u;
        const __half2 h0 = *reinterpret_cast<const __half2*>(&x0);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&x1);
        return __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
    } else {
        // mul1: unsigned byte sum via dp4a.u32.u32 + FP16 FMA
        const uint32_t x0 = w0 * 0x83DCD12Du;
        const uint32_t x1 = w1 * 0x83DCD12Du;
        const uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
        const uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
        const uint32_t packed = __byte_perm(sum0, sum1, 0x5410u);
        const __half2 h01 = *reinterpret_cast<const __half2*>(&packed);
        const uint32_t k_inv_u  = 0x1eee1eeeu;
        const uint32_t k_bias_u = 0xc931c931u;
        const __half2 k_inv  = *reinterpret_cast<const __half2*>(&k_inv_u);
        const __half2 k_bias = *reinterpret_cast<const __half2*>(&k_bias_u);
        return __hfma2(h01, k_inv, k_bias);
    }
}

template <int WORDS>
__device__ __forceinline__ int wrap_word(int i) {
    return i >= WORDS ? (i - WORDS) : i;
}

// Extract 2 adjacent 16-bit trellis windows (t_offset, t_offset + 1) for integer K in 1..8.
// Uses 64-bit shift so s2 + K == 32 works without modulo-32 wrap bugs.
template <int K, int CB>
__device__ __forceinline__ __half2 dq2_int(const uint32_t* ptr, int t_offset) {
    constexpr int WORDS = 8 * K;
    const int b0 = (t_offset + 257) * K - 16;
    const int b2 = b0 + K + 16;
    const int i0 = b0 >> 5;
    const int i2 = (b2 - 1) >> 5;
    const int s2 = (-b2) & 31;
    const uint32_t a = ptr[wrap_word<WORDS>(i0)];
    const uint32_t b = ptr[wrap_word<WORDS>(i2)];
    const uint64_t m = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    const uint32_t w1 = static_cast<uint32_t>(m >> s2) & 0xFFFFu;
    const uint32_t w0 = static_cast<uint32_t>(m >> (s2 + K)) & 0xFFFFu;
    return decode_cb2<CB>(w0, w1);
}

// Fast 4-window extraction for integer K <= 4 (3*K + 16 <= 28 <= 32, fits in one funnel shift).
template <int K, int CB>
__device__ __forceinline__ void dq4_small_int(const uint32_t* ptr, int t_offset, __half2& out01, __half2& out23) {
    constexpr int WORDS = 8 * K;
    const int b0 = (t_offset + 257) * K - 16;
    const int b2 = b0 + 3 * K + 16;
    const int i0 = b0 >> 5;
    const int i2 = (b2 - 1) >> 5;
    const int s2 = (-b2) & 31;
    const uint32_t a = ptr[wrap_word<WORDS>(i0)];
    const uint32_t b = ptr[wrap_word<WORDS>(i2)];
    const uint32_t t = __funnelshift_r(b, a, s2);
    const uint32_t w3 = t & 0xFFFFu;
    const uint32_t w2 = (t >> K) & 0xFFFFu;
    const uint32_t w1 = (t >> (2 * K)) & 0xFFFFu;
    const uint32_t w0 = (t >> (3 * K)) & 0xFFFFu;
    out01 = decode_cb2<CB>(w0, w1);
    out23 = decode_cb2<CB>(w2, w3);
}

// Extract 8 weights (4 pairs) for lane `lane_id` (`t_offset = lane_id << 3`) from one 16x16 tile.
template <int K, int CB, bool HALF>
__device__ __forceinline__ void dq8_tile(const uint32_t* ptr, int lane_id,
                                         __half2& f00, __half2& f01, __half2& f10, __half2& f11) {
    const int t_offset = lane_id << 3;
    if constexpr (HALF) {
        constexpr int bits2 = 2 * K + 1;
        constexpr int words = 4 * bits2;
        constexpr int gspan = 18 + 3 * K;  // <= 27 for K <= 3
        const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
        const int e3 = e7 - 2 * bits2;
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        {
            const int hi = (e7 - 1) >> 5;
            const int lo = (e7 - gspan) >> 5;
            const int s  = (-e7) & 31;
            const uint32_t a = ptr[wrap_word<words>(lo)];
            const uint32_t b = ptr[wrap_word<words>(hi)];
            const uint32_t t = __funnelshift_r(b, a, s);
            w7 = t & 0xFFFFu;
            w6 = (t >> (K + 1)) & 0xFFFFu;
            w5 = (t >> (2 * K + 1)) & 0xFFFFu;
            w4 = (t >> (3 * K + 2)) & 0xFFFFu;
        }
        {
            const int hi = (e3 - 1) >> 5;
            const int lo = (e3 - gspan) >> 5;
            const int s  = (-e3) & 31;
            const uint32_t a = ptr[wrap_word<words>(lo)];
            const uint32_t b = ptr[wrap_word<words>(hi)];
            const uint32_t t = __funnelshift_r(b, a, s);
            w3 = t & 0xFFFFu;
            w2 = (t >> (K + 1)) & 0xFFFFu;
            w1 = (t >> (2 * K + 1)) & 0xFFFFu;
            w0 = (t >> (3 * K + 2)) & 0xFFFFu;
        }
        f00 = decode_cb2<CB>(w0, w1);
        f01 = decode_cb2<CB>(w2, w3);
        f10 = decode_cb2<CB>(w4, w5);
        f11 = decode_cb2<CB>(w6, w7);
    } else if constexpr (K <= 4) {
        dq4_small_int<K, CB>(ptr, t_offset, f00, f01);
        dq4_small_int<K, CB>(ptr, t_offset + 4, f10, f11);
    } else {
        f00 = dq2_int<K, CB>(ptr, t_offset);
        f01 = dq2_int<K, CB>(ptr, t_offset + 2);
        f10 = dq2_int<K, CB>(ptr, t_offset + 4);
        f11 = dq2_int<K, CB>(ptr, t_offset + 6);
    }
}

// ---------------------------------------------------------------------------
// 1-warp Sylvester H_128 (4 elements per lane -> 128 elements per warp)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void had128_warp(float& h0, float& h1, float& h2, float& h3, int lane_id) {
    // Stage 1-2: H_4 within thread
    const float a0 = h0 + h1;
    const float a1 = h0 - h1;
    const float a2 = h2 + h3;
    const float a3 = h2 - h3;
    h0 = a0 + a2;
    h1 = a1 + a3;
    h2 = a0 - a2;
    h3 = a1 - a3;
    // Stage 3-7: H_32 across warp lanes
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const float sign = (lane_id & d) ? -1.0f : 1.0f;
        h0 = fmaf(h0, sign, __shfl_xor_sync(0xFFFFFFFFu, h0, d));
        h1 = fmaf(h1, sign, __shfl_xor_sync(0xFFFFFFFFu, h1, d));
        h2 = fmaf(h2, sign, __shfl_xor_sync(0xFFFFFFFFu, h2, d));
        h3 = fmaf(h3, sign, __shfl_xor_sync(0xFFFFFFFFu, h3, d));
    }
    h0 *= kInvSqrt128;
    h1 *= kInvSqrt128;
    h2 *= kInvSqrt128;
    h3 *= kInvSqrt128;
}

// ---------------------------------------------------------------------------
// Input pre-scale + H_128 kernels:
//   X_had[t, :] = (1/sqrt(128)) * H_128(X[t, :] * suh)
// Grid: (k_pad / 128, n_tokens), Block: 32 (1 warp per 128-elem block).
// ---------------------------------------------------------------------------

template <typename OutT>
__global__ __launch_bounds__(128)
void had_pre_scale_kernel(const float* __restrict__ x_in, int32_t ld_x,
                          const __half* __restrict__ suh,
                          OutT* __restrict__ x_had,
                          int32_t k_in, int32_t k_pad, int32_t n_tokens) {
    // 4 warps per block = 4 blocks of 128 elements
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int blk128  = blockIdx.x * 4 + warp_id;
    const int t       = blockIdx.y;
    const int base_k  = blk128 * 128;
    if (base_k >= k_pad || t >= n_tokens) return;

    const int idx = base_k + lane_id * 4;
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
    const float* row = x_in + static_cast<size_t>(t) * static_cast<size_t>(ld_x);
    const bool aligned_vec =
        ((reinterpret_cast<uintptr_t>(row + idx) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(suh + idx) & 7u) == 0u);
    if (aligned_vec && idx + 3 < k_in) {
        const float4 xv = *reinterpret_cast<const float4*>(row + idx);
        const uint2  sv = *reinterpret_cast<const uint2*>(suh + idx);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x);
        const __half2 s23 = *reinterpret_cast<const __half2*>(&sv.y);
        h0 = xv.x * __half2float(__low2half(s01));
        h1 = xv.y * __half2float(__high2half(s01));
        h2 = xv.z * __half2float(__low2half(s23));
        h3 = xv.w * __half2float(__high2half(s23));
    } else {
        if (idx + 0 < k_in) h0 = row[idx + 0] * __half2float(suh[idx + 0]);
        if (idx + 1 < k_in) h1 = row[idx + 1] * __half2float(suh[idx + 1]);
        if (idx + 2 < k_in) h2 = row[idx + 2] * __half2float(suh[idx + 2]);
        if (idx + 3 < k_in) h3 = row[idx + 3] * __half2float(suh[idx + 3]);
    }

    had128_warp(h0, h1, h2, h3, lane_id);

    OutT* out_row = x_had + static_cast<size_t>(t) * static_cast<size_t>(k_pad) + idx;
    if constexpr (sizeof(OutT) == 4) {
        float4 ov = make_float4(h0, h1, h2, h3);
        *reinterpret_cast<float4*>(out_row) = ov;
    } else {
        __half2 o01 = __floats2half2_rn(h0, h1);
        __half2 o23 = __floats2half2_rn(h2, h3);
        uint2 ov;
        ov.x = *reinterpret_cast<const uint32_t*>(&o01);
        ov.y = *reinterpret_cast<const uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(out_row) = ov;
    }
}

// ---------------------------------------------------------------------------
// Regime 1: Decode GEMV (1 <= T <= 8, width-invariant, CUDA-graph safe)
//
// 1 CTA = 8 warps (256 threads) = 1 H_128 output block (128 output cols = 8 x 16-col tiles).
// Grid: (n_pad / 128, split_k).
// When split_k == 1: fuses in-CTA H_128 + svh and writes directly to Y[t, 0..n_out-1]!
// When split_k > 1:  writes deterministic partial sums to y_partial[split_idx, t, n] and a
//                    tiny reduce_had_post_kernel sums across split_idx in fixed order + H_128 + svh.
// ---------------------------------------------------------------------------

template <int K, int CB, bool HALF, int T_MAX>
__global__ __launch_bounds__(256)
void exl3_gemv_kernel(const uint16_t* __restrict__ trellis,
                      const float* __restrict__ x_had,
                      const __half* __restrict__ svh,
                      float* __restrict__ y_out, int32_t ld_y,
                      float* __restrict__ y_partial,
                      int32_t k_pad, int32_t n_out, int32_t n_pad,
                      int32_t n_tokens, int32_t split_k) {
    constexpr int packed_u16 = 16 * K + (HALF ? 8 : 0);
    constexpr int packed_u32 = packed_u16 / 2;

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane_id  = tid & 31;
    const int n_blk128 = blockIdx.x;
    const int split_id = blockIdx.y;

    const int k_tiles = k_pad >> 4;
    const int n_tiles = n_pad >> 4;
    const int kt_per  = (k_tiles + split_k - 1) / split_k;
    const int kt_beg  = split_id * kt_per;
    const int kt_end  = (kt_beg + kt_per < k_tiles) ? (kt_beg + kt_per) : k_tiles;
    const int n_steps = (kt_end > kt_beg) ? ((kt_end - kt_beg + 1) >> 1) : 0;

    // 2-stage ping-pong SMEM holding 2 k_tiles (K_STEP=2) per stage, sharing space with s_y.
    union SharedMem {
        struct {
            uint32_t packed[2][2][8][packed_u32];
            float    x[2][T_MAX][32];
        } pipe;
        float y[T_MAX][128];
    };
    __shared__ SharedMem smem;

    const int r0  = (lane_id & 3) << 1;
    const int col = lane_id >> 2;

    float acc0[T_MAX];
    float acc1[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    const size_t row_stride_u16 = static_cast<size_t>(n_tiles) * static_cast<size_t>(packed_u16);
    const size_t col_off_u16    = static_cast<size_t>(n_blk128 * 8) * static_cast<size_t>(packed_u16);

    const bool load_k0 = (tid < packed_u16);
    const bool load_k1 = (tid >= 128) && ((tid - 128) < packed_u16);
    const int  tid1    = tid - 128;
    const bool load_x  = (tid < n_tokens * 32);
    const int  x_tt    = tid >> 5;
    const int  x_kk    = tid & 31;

    // Prologue: load step 0 into stage 0.
    if (n_steps > 0) {
        const int kt0 = kt_beg;
        const int kt1 = kt0 + 1;
        if (load_k0) {
            const uint16_t* g0 = trellis + static_cast<size_t>(kt0) * row_stride_u16 + col_off_u16;
            reinterpret_cast<int4*>(smem.pipe.packed[0][0])[tid] = reinterpret_cast<const int4*>(g0)[tid];
        } else if (load_k1 && kt1 < kt_end) {
            const uint16_t* g1 = trellis + static_cast<size_t>(kt1) * row_stride_u16 + col_off_u16;
            reinterpret_cast<int4*>(smem.pipe.packed[0][1])[tid1] = reinterpret_cast<const int4*>(g1)[tid1];
        }
        if (load_x) {
            const int gk = kt0 * 16 + x_kk;
            smem.pipe.x[0][x_tt][x_kk] = (gk < kt_end * 16)
                ? x_had[static_cast<size_t>(x_tt) * static_cast<size_t>(k_pad) + gk]
                : 0.0f;
        }
        __syncthreads();
    }

    for (int s = 0; s < n_steps; ++s) {
        const int cur = s & 1;
        const int nxt = cur ^ 1;
        const int kt0 = kt_beg + (s << 1);
        const int kt1 = kt0 + 1;

        // Overlap global DRAM prefetch for step s+1 with compute of step s.
        int4  reg_tile = make_int4(0, 0, 0, 0);
        float reg_x    = 0.0f;
        const bool has_next = (s + 1 < n_steps);
        if (has_next) {
            const int n_kt0 = kt0 + 2;
            const int n_kt1 = n_kt0 + 1;
            if (load_k0) {
                const uint16_t* g0 = trellis + static_cast<size_t>(n_kt0) * row_stride_u16 + col_off_u16;
                reg_tile = reinterpret_cast<const int4*>(g0)[tid];
            } else if (load_k1 && n_kt1 < kt_end) {
                const uint16_t* g1 = trellis + static_cast<size_t>(n_kt1) * row_stride_u16 + col_off_u16;
                reg_tile = reinterpret_cast<const int4*>(g1)[tid1];
            }
            if (load_x) {
                const int gk = n_kt0 * 16 + x_kk;
                if (gk < kt_end * 16) {
                    reg_x = x_had[static_cast<size_t>(x_tt) * static_cast<size_t>(k_pad) + gk];
                }
            }
        }

        // Compute sub-tile 0 (kt0)
        {
            __half2 f00, f01, f10, f11;
            dq8_tile<K, CB, HALF>(smem.pipe.packed[cur][0][warp_id], lane_id, f00, f01, f10, f11);
            const float2 w01 = __half22float2(f00);
            const float2 w23 = __half22float2(f01);
            const float2 w45 = __half22float2(f10);
            const float2 w67 = __half22float2(f11);
            #pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (t < n_tokens) {
                    const float x0 = smem.pipe.x[cur][t][r0];
                    const float x1 = smem.pipe.x[cur][t][r0 + 1];
                    const float x8 = smem.pipe.x[cur][t][r0 + 8];
                    const float x9 = smem.pipe.x[cur][t][r0 + 9];
                    acc0[t] = fmaf(w01.x, x0, acc0[t]);
                    acc0[t] = fmaf(w01.y, x1, acc0[t]);
                    acc0[t] = fmaf(w23.x, x8, acc0[t]);
                    acc0[t] = fmaf(w23.y, x9, acc0[t]);
                    acc1[t] = fmaf(w45.x, x0, acc1[t]);
                    acc1[t] = fmaf(w45.y, x1, acc1[t]);
                    acc1[t] = fmaf(w67.x, x8, acc1[t]);
                    acc1[t] = fmaf(w67.y, x9, acc1[t]);
                }
            }
        }

        // Compute sub-tile 1 (kt1) if in bounds
        if (kt1 < kt_end) {
            __half2 f00, f01, f10, f11;
            dq8_tile<K, CB, HALF>(smem.pipe.packed[cur][1][warp_id], lane_id, f00, f01, f10, f11);
            const float2 w01 = __half22float2(f00);
            const float2 w23 = __half22float2(f01);
            const float2 w45 = __half22float2(f10);
            const float2 w67 = __half22float2(f11);
            #pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (t < n_tokens) {
                    const float x0 = smem.pipe.x[cur][t][16 + r0];
                    const float x1 = smem.pipe.x[cur][t][16 + r0 + 1];
                    const float x8 = smem.pipe.x[cur][t][16 + r0 + 8];
                    const float x9 = smem.pipe.x[cur][t][16 + r0 + 9];
                    acc0[t] = fmaf(w01.x, x0, acc0[t]);
                    acc0[t] = fmaf(w01.y, x1, acc0[t]);
                    acc0[t] = fmaf(w23.x, x8, acc0[t]);
                    acc0[t] = fmaf(w23.y, x9, acc0[t]);
                    acc1[t] = fmaf(w45.x, x0, acc1[t]);
                    acc1[t] = fmaf(w45.y, x1, acc1[t]);
                    acc1[t] = fmaf(w67.x, x8, acc1[t]);
                    acc1[t] = fmaf(w67.y, x9, acc1[t]);
                }
            }
        }

        // Commit prefetched registers into disjoint stage `nxt`, then ONE barrier per 2 k_tiles.
        if (has_next) {
            const int n_kt1 = kt0 + 3;
            if (load_k0) {
                reinterpret_cast<int4*>(smem.pipe.packed[nxt][0])[tid] = reg_tile;
            } else if (load_k1 && n_kt1 < kt_end) {
                reinterpret_cast<int4*>(smem.pipe.packed[nxt][1])[tid1] = reg_tile;
            }
            if (load_x) {
                smem.pipe.x[nxt][x_tt][x_kk] = reg_x;
            }
            __syncthreads();
        }
    }

    // Deterministic 4-lane reduction for each column group (lane_id & 3 == 0..3 share `col`).
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < n_tokens) {
            acc0[t] += __shfl_xor_sync(0xFFFFFFFFu, acc0[t], 1);
            acc0[t] += __shfl_xor_sync(0xFFFFFFFFu, acc0[t], 2);
            acc1[t] += __shfl_xor_sync(0xFFFFFFFFu, acc1[t], 1);
            acc1[t] += __shfl_xor_sync(0xFFFFFFFFu, acc1[t], 2);
        }
    }

    // Ensure all warps have finished reading smem.pipe before reusing the union as smem.y.
    __syncthreads();
    if ((lane_id & 3) == 0) {
        const int c_base = warp_id * 16 + col;
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < n_tokens) {
                smem.y[t][c_base]     = acc0[t];
                smem.y[t][c_base + 8] = acc1[t];
            }
        }
    }
    __syncthreads();

    const int out_base = n_blk128 * 128;
    if (split_k == 1) {
        // Warps 0..(n_tokens-1) each handle one token's 128-point H_128 + svh in parallel!
        if (warp_id < n_tokens) {
            const int t   = warp_id;
            const int idx = lane_id * 4;
            float h0 = smem.y[t][idx + 0];
            float h1 = smem.y[t][idx + 1];
            float h2 = smem.y[t][idx + 2];
            float h3 = smem.y[t][idx + 3];
            had128_warp(h0, h1, h2, h3, lane_id);

            const int g_col = out_base + idx;
            const uint2 sv = *reinterpret_cast<const uint2*>(svh + g_col);
            const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x);
            const __half2 s23 = *reinterpret_cast<const __half2*>(&sv.y);
            h0 *= __half2float(__low2half(s01));
            h1 *= __half2float(__high2half(s01));
            h2 *= __half2float(__low2half(s23));
            h3 *= __half2float(__high2half(s23));

            float* dst = y_out + static_cast<size_t>(t) * static_cast<size_t>(ld_y) + g_col;
            if ((ld_y & 3) == 0 && g_col + 3 < n_out) {
                *reinterpret_cast<float4*>(dst) = make_float4(h0, h1, h2, h3);
            } else {
                if (g_col + 0 < n_out) dst[0] = h0;
                if (g_col + 1 < n_out) dst[1] = h1;
                if (g_col + 2 < n_out) dst[2] = h2;
                if (g_col + 3 < n_out) dst[3] = h3;
            }
        }
    } else {
        // Store partial sums to y_partial[split_id][t][out_base .. out_base+127].
        if (tid < 128) {
            for (int t = 0; t < n_tokens; ++t) {
                const size_t p_off = (static_cast<size_t>(split_id) * static_cast<size_t>(n_tokens) +
                                      static_cast<size_t>(t)) * static_cast<size_t>(n_pad) +
                                     static_cast<size_t>(out_base + tid);
                y_partial[p_off] = smem.y[t][tid];
            }
        }
    }
}

// Deterministic Split-K reduction + H_128 + svh post-scale + trim to n_out.
// Grid: (ceil(n_pad/128 / 4), n_tokens), Block: 128 (4 warps, 1 warp per H_128 block).
__global__ __launch_bounds__(128)
void reduce_had_post_kernel(const float* __restrict__ y_partial,
                            const __half* __restrict__ svh,
                            float* __restrict__ y_out, int32_t ld_y,
                            int32_t n_out, int32_t n_pad,
                            int32_t n_tokens, int32_t split_k) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int blk128  = blockIdx.x * 4 + warp_id;
    const int t       = blockIdx.y;
    const int base_n  = blk128 * 128;
    if (base_n >= n_pad || t >= n_tokens) return;

    const int g_col = base_n + lane_id * 4;
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
    const size_t split_stride = static_cast<size_t>(n_tokens) * static_cast<size_t>(n_pad);
    const size_t base_off     = static_cast<size_t>(t) * static_cast<size_t>(n_pad) + static_cast<size_t>(g_col);
    for (int s = 0; s < split_k; ++s) {
        const float4 pv = *reinterpret_cast<const float4*>(y_partial + static_cast<size_t>(s) * split_stride + base_off);
        h0 += pv.x;
        h1 += pv.y;
        h2 += pv.z;
        h3 += pv.w;
    }

    had128_warp(h0, h1, h2, h3, lane_id);

    const uint2 sv = *reinterpret_cast<const uint2*>(svh + g_col);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x);
    const __half2 s23 = *reinterpret_cast<const __half2*>(&sv.y);
    h0 *= __half2float(__low2half(s01));
    h1 *= __half2float(__high2half(s01));
    h2 *= __half2float(__low2half(s23));
    h3 *= __half2float(__high2half(s23));

    float* dst = y_out + static_cast<size_t>(t) * static_cast<size_t>(ld_y) + g_col;
    if ((ld_y & 3) == 0 && g_col + 3 < n_out) {
        *reinterpret_cast<float4*>(dst) = make_float4(h0, h1, h2, h3);
    } else {
        if (g_col + 0 < n_out) dst[0] = h0;
        if (g_col + 1 < n_out) dst[1] = h1;
        if (g_col + 2 < n_out) dst[2] = h2;
        if (g_col + 3 < n_out) dst[3] = h3;
    }
}

// ---------------------------------------------------------------------------
// Regime 2: Fused Blackwell Tensor Core MMA GEMM (T > 8: verify T=9..32 & prefill T>32)
//
// Decodes EXL3 16x16 trellis tiles directly into mma.sync.aligned.m16n8k16 B-fragments
// with zero shuffles and zero global FP16 weight write/read.
// 1 CTA = 8 warps (256 threads) = BM tokens x 128 output cols (1 H_128 block).
// When split_k == 1: fuses H_128 + svh in SMEM epilogue and writes directly to y_out!
// When split_k > 1 (small-N verify windows T <= 32): writes deterministic partials to y_partial.
// ---------------------------------------------------------------------------

template <int K, int CB, bool HALF, int BM>
__global__ __launch_bounds__(256)
void exl3_mma_gemm_kernel(const uint16_t* __restrict__ trellis,
                          const __half* __restrict__ x_had,
                          const __half* __restrict__ svh,
                          float* __restrict__ y_out, int32_t ld_y,
                          float* __restrict__ y_partial,
                          int32_t k_pad, int32_t n_out, int32_t n_pad,
                          int32_t n_tokens, int32_t split_k) {
    constexpr int packed_u16     = 16 * K + (HALF ? 8 : 0);
    constexpr int packed_u32     = packed_u16 / 2;
    constexpr int M_TILES        = BM / 16;
    constexpr int X_STRIDE       = 40;  // 32 halfs + 8 half pad -> 16B aligned & 0 SMEM bank conflicts
    constexpr int X_LOAD_THREADS = BM * 4;

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane_id  = tid & 31;
    const int n_blk128 = blockIdx.x;
    const int split_id = (split_k > 1) ? static_cast<int>(blockIdx.y) : 0;
    const int m_beg    = (split_k > 1) ? 0 : (static_cast<int>(blockIdx.y) * BM);
    const int row_cnt  = (n_tokens - m_beg < BM) ? (n_tokens - m_beg) : BM;
    if (row_cnt <= 0) return;

    const int k_tiles = k_pad >> 4;
    const int n_tiles = n_pad >> 4;
    const int kt_per  = (k_tiles + split_k - 1) / split_k;
    const int kt_beg  = split_id * kt_per;
    const int kt_end  = (kt_beg + kt_per < k_tiles) ? (kt_beg + kt_per) : k_tiles;
    const int n_steps = (kt_end > kt_beg) ? ((kt_end - kt_beg + 1) >> 1) : 0;

    union SharedMem {
        struct {
            uint32_t packed[2][2][8][packed_u32];
            __half   x[2][BM][X_STRIDE];
        } pipe;
        float y[BM][128];
    };
    __shared__ SharedMem smem;

    float acc[M_TILES][2][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const size_t row_stride_u16 = static_cast<size_t>(n_tiles) * static_cast<size_t>(packed_u16);
    const size_t col_off_u16    = static_cast<size_t>(n_blk128 * 8) * static_cast<size_t>(packed_u16);

    const bool load_k0 = (tid < packed_u16);
    const bool load_k1 = (tid >= 128) && ((tid - 128) < packed_u16);
    const int  tid1    = tid - 128;
    const bool load_x  = (tid < X_LOAD_THREADS);
    const int  x_row   = tid >> 2;
    const int  x_col   = (tid & 3) << 3;  // 0, 8, 16, 24 (1 int4 = 8 halfs)

    const int g = lane_id >> 2;  // 0..7
    const int t = lane_id & 3;   // 0..3

    // Prologue: load step 0 into stage 0.
    if (n_steps > 0) {
        const int kt0 = kt_beg;
        const int kt1 = kt0 + 1;
        if (load_k0) {
            const uint16_t* g0 = trellis + static_cast<size_t>(kt0) * row_stride_u16 + col_off_u16;
            reinterpret_cast<int4*>(smem.pipe.packed[0][0])[tid] = reinterpret_cast<const int4*>(g0)[tid];
        } else if (load_k1 && kt1 < kt_end) {
            const uint16_t* g1 = trellis + static_cast<size_t>(kt1) * row_stride_u16 + col_off_u16;
            reinterpret_cast<int4*>(smem.pipe.packed[0][1])[tid1] = reinterpret_cast<const int4*>(g1)[tid1];
        }
        if (load_x) {
            const int gk = kt0 * 16 + x_col;
            int4 xv = make_int4(0, 0, 0, 0);
            if (x_row < row_cnt && gk < kt_end * 16) {
                xv = *reinterpret_cast<const int4*>(
                    x_had + static_cast<size_t>(m_beg + x_row) * static_cast<size_t>(k_pad) + gk);
            }
            *reinterpret_cast<int4*>(&smem.pipe.x[0][x_row][x_col]) = xv;
        }
        __syncthreads();
    }

    for (int s = 0; s < n_steps; ++s) {
        const int cur = s & 1;
        const int nxt = cur ^ 1;
        const int kt0 = kt_beg + (s << 1);
        const int kt1 = kt0 + 1;

        // Overlap global DRAM prefetch for step s+1 with Tensor Core MMA of step s.
        int4 reg_tile = make_int4(0, 0, 0, 0);
        int4 reg_x    = make_int4(0, 0, 0, 0);
        const bool has_next = (s + 1 < n_steps);
        if (has_next) {
            const int n_kt0 = kt0 + 2;
            const int n_kt1 = n_kt0 + 1;
            if (load_k0) {
                const uint16_t* g0 = trellis + static_cast<size_t>(n_kt0) * row_stride_u16 + col_off_u16;
                reg_tile = reinterpret_cast<const int4*>(g0)[tid];
            } else if (load_k1 && n_kt1 < kt_end) {
                const uint16_t* g1 = trellis + static_cast<size_t>(n_kt1) * row_stride_u16 + col_off_u16;
                reg_tile = reinterpret_cast<const int4*>(g1)[tid1];
            }
            if (load_x) {
                const int gk = n_kt0 * 16 + x_col;
                if (x_row < row_cnt && gk < kt_end * 16) {
                    reg_x = *reinterpret_cast<const int4*>(
                        x_had + static_cast<size_t>(m_beg + x_row) * static_cast<size_t>(k_pad) + gk);
                }
            }
        }

        // Sub-tile 0 (kt0): k_sub = 0
        {
            __half2 f00, f01, f10, f11;
            dq8_tile<K, CB, HALF>(smem.pipe.packed[cur][0][warp_id], lane_id, f00, f01, f10, f11);
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&f00);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&f01);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&f10);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&f11);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int m0 = mi * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.pipe.x[cur][m0 + g    ][2 * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.pipe.x[cur][m0 + g + 8][2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.pipe.x[cur][m0 + g    ][2 * t + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.pipe.x[cur][m0 + g + 8][2 * t + 8]);
                mma_m16n8k16_f16(acc[mi][0][0], acc[mi][0][1], acc[mi][0][2], acc[mi][0][3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f16(acc[mi][1][0], acc[mi][1][1], acc[mi][1][2], acc[mi][1][3], a0, a1, a2, a3, b10, b11);
            }
        }

        // Sub-tile 1 (kt1): k_sub = 16
        if (kt1 < kt_end) {
            __half2 f00, f01, f10, f11;
            dq8_tile<K, CB, HALF>(smem.pipe.packed[cur][1][warp_id], lane_id, f00, f01, f10, f11);
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&f00);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&f01);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&f10);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&f11);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int m0 = mi * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.pipe.x[cur][m0 + g    ][16 + 2 * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.pipe.x[cur][m0 + g + 8][16 + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.pipe.x[cur][m0 + g    ][16 + 2 * t + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.pipe.x[cur][m0 + g + 8][16 + 2 * t + 8]);
                mma_m16n8k16_f16(acc[mi][0][0], acc[mi][0][1], acc[mi][0][2], acc[mi][0][3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f16(acc[mi][1][0], acc[mi][1][1], acc[mi][1][2], acc[mi][1][3], a0, a1, a2, a3, b10, b11);
            }
        }

        if (has_next) {
            const int n_kt1 = kt0 + 3;
            if (load_k0) {
                reinterpret_cast<int4*>(smem.pipe.packed[nxt][0])[tid] = reg_tile;
            } else if (load_k1 && n_kt1 < kt_end) {
                reinterpret_cast<int4*>(smem.pipe.packed[nxt][1])[tid1] = reg_tile;
            }
            if (load_x) {
                *reinterpret_cast<int4*>(&smem.pipe.x[nxt][x_row][x_col]) = reg_x;
            }
            __syncthreads();
        }
    }

    // Reuse SMEM union as smem.y[BM][128].
    __syncthreads();
    const int c0 = warp_id * 16 + 2 * t;
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int m0 = mi * 16;
        smem.y[m0 + g    ][c0 + 0] = acc[mi][0][0];
        smem.y[m0 + g    ][c0 + 1] = acc[mi][0][1];
        smem.y[m0 + g + 8][c0 + 0] = acc[mi][0][2];
        smem.y[m0 + g + 8][c0 + 1] = acc[mi][0][3];
        smem.y[m0 + g    ][c0 + 8] = acc[mi][1][0];
        smem.y[m0 + g    ][c0 + 9] = acc[mi][1][1];
        smem.y[m0 + g + 8][c0 + 8] = acc[mi][1][2];
        smem.y[m0 + g + 8][c0 + 9] = acc[mi][1][3];
    }
    __syncthreads();

    const int out_base = n_blk128 * 128;
    if (split_k == 1) {
        const int idx = lane_id * 4;
        const int g_col = out_base + idx;
        const uint2 sv = *reinterpret_cast<const uint2*>(svh + g_col);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x);
        const __half2 s23 = *reinterpret_cast<const __half2*>(&sv.y);
        const float sf0 = __half2float(__low2half(s01));
        const float sf1 = __half2float(__high2half(s01));
        const float sf2 = __half2float(__low2half(s23));
        const float sf3 = __half2float(__high2half(s23));
        for (int row = warp_id; row < row_cnt; row += 8) {
            float h0 = smem.y[row][idx + 0];
            float h1 = smem.y[row][idx + 1];
            float h2 = smem.y[row][idx + 2];
            float h3 = smem.y[row][idx + 3];
            had128_warp(h0, h1, h2, h3, lane_id);
            h0 *= sf0;
            h1 *= sf1;
            h2 *= sf2;
            h3 *= sf3;

            float* dst = y_out + static_cast<size_t>(m_beg + row) * static_cast<size_t>(ld_y) + g_col;
            if ((ld_y & 3) == 0 && g_col + 3 < n_out) {
                *reinterpret_cast<float4*>(dst) = make_float4(h0, h1, h2, h3);
            } else {
                if (g_col + 0 < n_out) dst[0] = h0;
                if (g_col + 1 < n_out) dst[1] = h1;
                if (g_col + 2 < n_out) dst[2] = h2;
                if (g_col + 3 < n_out) dst[3] = h3;
            }
        }
    } else {
        for (int idx = tid; idx < row_cnt * 128; idx += 256) {
            const int row = idx >> 7;
            const int col = idx & 127;
            const size_t p_off = (static_cast<size_t>(split_id) * static_cast<size_t>(n_tokens) +
                                  static_cast<size_t>(row)) * static_cast<size_t>(n_pad) +
                                 static_cast<size_t>(out_base + col);
            y_partial[p_off] = smem.y[row][col];
        }
    }
}

// ---------------------------------------------------------------------------
// Standalone tile reconstruction helper (used by unit tests / verification)
//
// reconstruct_exl3_f16_kernel:
//   Grid: (n_tiles_slice / 8, k_pad / 16), Block: 256 (8 warps = 16x128 FP16 output tile).
//   Outputs row-major B_deq[k_pad, n_tiles_slice * 16] in FP16.
// ---------------------------------------------------------------------------

template <int K, int CB, bool HALF>
__global__ __launch_bounds__(256)
void reconstruct_exl3_f16_kernel(__half* __restrict__ out_f16,
                                 const uint16_t* __restrict__ trellis,
                                 int32_t total_n_tiles,
                                 int32_t n_tile_off,
                                 int32_t slice_n_tiles) {
    constexpr int packed_u16 = 16 * K + (HALF ? 8 : 0);
    constexpr int packed_u32 = packed_u16 / 2;

    const int tid     = threadIdx.x;
    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;
    const int kt      = blockIdx.y;
    const int nt_loc  = blockIdx.x * 8;

    __shared__ uint32_t s_packed[8][packed_u32];
    const uint16_t* g_packed = trellis +
        (static_cast<size_t>(kt) * static_cast<size_t>(total_n_tiles) +
         static_cast<size_t>(n_tile_off + nt_loc)) * static_cast<size_t>(packed_u16);
    if (tid < packed_u16) {
        reinterpret_cast<int4*>(s_packed)[tid] = reinterpret_cast<const int4*>(g_packed)[tid];
    }
    __syncthreads();

    __half2 f00, f01, f10, f11;
    dq8_tile<K, CB, HALF>(s_packed[warp_id], lane_id, f00, f01, f10, f11);

    // Shuffle from lane layout (col = lane_id >> 2, r0 = (lane_id & 3) * 2) into row-major SMEM tile[16][128].
    __shared__ __half2 s_tile[16][8][8];  // [row 0..15][warp 0..7][col_pair 0..7]
    const __half2 n0 = __shfl_down_sync(0xFFFFFFFFu, f00, 4, 32);
    const __half2 n1 = __shfl_down_sync(0xFFFFFFFFu, f01, 4, 32);
    const __half2 n2 = __shfl_down_sync(0xFFFFFFFFu, f10, 4, 32);
    const __half2 n3 = __shfl_down_sync(0xFFFFFFFFu, f11, 4, 32);

    if ((lane_id & 4) == 0) {
        const int r0 = (lane_id & 3) << 1;
        const int c0 = lane_id >> 3;
        s_tile[r0 + 0][warp_id][c0]     = __halves2half2(__low2half(f00),  __low2half(n0));
        s_tile[r0 + 1][warp_id][c0]     = __halves2half2(__high2half(f00), __high2half(n0));
        s_tile[r0 + 8][warp_id][c0]     = __halves2half2(__low2half(f01),  __low2half(n1));
        s_tile[r0 + 9][warp_id][c0]     = __halves2half2(__high2half(f01), __high2half(n1));
        s_tile[r0 + 0][warp_id][c0 + 4] = __halves2half2(__low2half(f10),  __low2half(n2));
        s_tile[r0 + 1][warp_id][c0 + 4] = __halves2half2(__high2half(f10), __high2half(n2));
        s_tile[r0 + 8][warp_id][c0 + 4] = __halves2half2(__low2half(f11),  __low2half(n3));
        s_tile[r0 + 9][warp_id][c0 + 4] = __halves2half2(__high2half(f11), __high2half(n3));
    }
    __syncthreads();

    // Coalesced int4 store of 16 rows x 128 halfs = 256 int4s (1 int4 per thread).
    const int r = tid >> 4;
    const int c = tid & 15;  // 16 int4s = 128 halfs
    const int4* src_i4 = reinterpret_cast<const int4*>(s_tile);
    int4* dst_i4 = reinterpret_cast<int4*>(out_f16) +
                   static_cast<size_t>(kt * 16 + r) * static_cast<size_t>(slice_n_tiles * 2) +
                   static_cast<size_t>(nt_loc * 2 + c);
    *dst_i4 = src_i4[tid];
}

// Post-GEMM H_128 + svh + column-slice trim to y_out[t_off + t, n_off .. min(n_off+n_cur, n_out)-1].
__global__ __launch_bounds__(128)
void had_post_slice_kernel(const float* __restrict__ y_had, int32_t n_cur,
                           const __half* __restrict__ svh,
                           float* __restrict__ y_out, int32_t ld_y,
                           int32_t n_off, int32_t n_out, int32_t t_cur) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int blk128  = blockIdx.x * 4 + warp_id;
    const int t       = blockIdx.y;
    const int loc_n   = blk128 * 128;
    if (loc_n >= n_cur || t >= t_cur) return;

    const int loc_col = loc_n + lane_id * 4;
    const float4 yv = *reinterpret_cast<const float4*>(
        y_had + static_cast<size_t>(t) * static_cast<size_t>(n_cur) + static_cast<size_t>(loc_col));
    float h0 = yv.x, h1 = yv.y, h2 = yv.z, h3 = yv.w;
    had128_warp(h0, h1, h2, h3, lane_id);

    const int g_col = n_off + loc_col;
    const uint2 sv = *reinterpret_cast<const uint2*>(svh + g_col);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x);
    const __half2 s23 = *reinterpret_cast<const __half2*>(&sv.y);
    h0 *= __half2float(__low2half(s01));
    h1 *= __half2float(__high2half(s01));
    h2 *= __half2float(__low2half(s23));
    h3 *= __half2float(__high2half(s23));

    float* dst = y_out + static_cast<size_t>(t) * static_cast<size_t>(ld_y) + g_col;
    if ((ld_y & 3) == 0 && g_col + 3 < n_out) {
        *reinterpret_cast<float4*>(dst) = make_float4(h0, h1, h2, h3);
    } else {
        if (g_col + 0 < n_out) dst[0] = h0;
        if (g_col + 1 < n_out) dst[1] = h1;
        if (g_col + 2 < n_out) dst[2] = h2;
        if (g_col + 3 < n_out) dst[3] = h3;
    }
}

// ---------------------------------------------------------------------------
// Dispatch helpers across (K, CB, HALF)
// ---------------------------------------------------------------------------

template <int K, int CB, bool HALF>
void launch_gemv_kcb(const uint16_t* trellis, const float* x_had, const __half* svh,
                     float* y_out, int32_t ld_y, float* y_partial,
                     int32_t k_pad, int32_t n_out, int32_t n_pad,
                     int32_t n_tokens, int32_t split_k, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(n_pad / 128), static_cast<unsigned>(split_k), 1u);
    if (n_tokens == 1) {
        exl3_gemv_kernel<K, CB, HALF, 1><<<grid, 256, 0, stream>>>(
            trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, 1, split_k);
    } else if (n_tokens <= 4) {
        exl3_gemv_kernel<K, CB, HALF, 4><<<grid, 256, 0, stream>>>(
            trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k);
    } else {
        exl3_gemv_kernel<K, CB, HALF, 8><<<grid, 256, 0, stream>>>(
            trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k);
    }
}

template <int CB>
int dispatch_gemv_cb(uint32_t k_bits, uint32_t half_k,
                     const uint16_t* trellis, const float* x_had, const __half* svh,
                     float* y_out, int32_t ld_y, float* y_partial,
                     int32_t k_pad, int32_t n_out, int32_t n_pad,
                     int32_t n_tokens, int32_t split_k, cudaStream_t stream) {
    if (half_k) {
        switch (k_bits) {
            case 1: launch_gemv_kcb<1, CB, true>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
            case 2: launch_gemv_kcb<2, CB, true>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
            case 3: launch_gemv_kcb<3, CB, true>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
            default: return -1;
        }
    }
    switch (k_bits) {
        case 1: launch_gemv_kcb<1, CB, false>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
        case 2: launch_gemv_kcb<2, CB, false>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
        case 3: launch_gemv_kcb<3, CB, false>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
        case 4: launch_gemv_kcb<4, CB, false>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
        case 5: launch_gemv_kcb<5, CB, false>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
        case 6: launch_gemv_kcb<6, CB, false>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
        case 7: launch_gemv_kcb<7, CB, false>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
        case 8: launch_gemv_kcb<8, CB, false>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
        default: return -1;
    }
}

template <int CB>
int dispatch_reconstruct_cb(uint32_t k_bits, uint32_t half_k,
                            __half* out_f16, const uint16_t* trellis,
                            int32_t k_tiles, int32_t total_n_tiles,
                            int32_t n_tile_off, int32_t slice_n_tiles,
                            cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(slice_n_tiles / 8), static_cast<unsigned>(k_tiles), 1u);
    if (half_k) {
        switch (k_bits) {
            case 1: reconstruct_exl3_f16_kernel<1, CB, true><<<grid, 256, 0, stream>>>(out_f16, trellis, total_n_tiles, n_tile_off, slice_n_tiles); return 0;
            case 2: reconstruct_exl3_f16_kernel<2, CB, true><<<grid, 256, 0, stream>>>(out_f16, trellis, total_n_tiles, n_tile_off, slice_n_tiles); return 0;
            case 3: reconstruct_exl3_f16_kernel<3, CB, true><<<grid, 256, 0, stream>>>(out_f16, trellis, total_n_tiles, n_tile_off, slice_n_tiles); return 0;
            default: return -1;
        }
    }
    switch (k_bits) {
        case 1: reconstruct_exl3_f16_kernel<1, CB, false><<<grid, 256, 0, stream>>>(out_f16, trellis, total_n_tiles, n_tile_off, slice_n_tiles); return 0;
        case 2: reconstruct_exl3_f16_kernel<2, CB, false><<<grid, 256, 0, stream>>>(out_f16, trellis, total_n_tiles, n_tile_off, slice_n_tiles); return 0;
        case 3: reconstruct_exl3_f16_kernel<3, CB, false><<<grid, 256, 0, stream>>>(out_f16, trellis, total_n_tiles, n_tile_off, slice_n_tiles); return 0;
        case 4: reconstruct_exl3_f16_kernel<4, CB, false><<<grid, 256, 0, stream>>>(out_f16, trellis, total_n_tiles, n_tile_off, slice_n_tiles); return 0;
        case 5: reconstruct_exl3_f16_kernel<5, CB, false><<<grid, 256, 0, stream>>>(out_f16, trellis, total_n_tiles, n_tile_off, slice_n_tiles); return 0;
        case 6: reconstruct_exl3_f16_kernel<6, CB, false><<<grid, 256, 0, stream>>>(out_f16, trellis, total_n_tiles, n_tile_off, slice_n_tiles); return 0;
        case 7: reconstruct_exl3_f16_kernel<7, CB, false><<<grid, 256, 0, stream>>>(out_f16, trellis, total_n_tiles, n_tile_off, slice_n_tiles); return 0;
        case 8: reconstruct_exl3_f16_kernel<8, CB, false><<<grid, 256, 0, stream>>>(out_f16, trellis, total_n_tiles, n_tile_off, slice_n_tiles); return 0;
        default: return -1;
    }
}

template <int K, int CB, bool HALF>
void launch_mma_kcb(const uint16_t* trellis, const __half* x_had, const __half* svh,
                    float* y_out, int32_t ld_y, float* y_partial,
                    int32_t k_pad, int32_t n_out, int32_t n_pad,
                    int32_t n_tokens, int32_t split_k, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(n_pad / 128), static_cast<unsigned>(split_k), 1u);
    if (n_tokens <= 16) {
        exl3_mma_gemm_kernel<K, CB, HALF, 16><<<grid, 256, 0, stream>>>(
            trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k);
    } else {
        exl3_mma_gemm_kernel<K, CB, HALF, 32><<<grid, 256, 0, stream>>>(
            trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k);
    }
}

template <int CB>
int dispatch_mma_cb(uint32_t k_bits, uint32_t half_k,
                    const uint16_t* trellis, const __half* x_had, const __half* svh,
                    float* y_out, int32_t ld_y, float* y_partial,
                    int32_t k_pad, int32_t n_out, int32_t n_pad,
                    int32_t n_tokens, int32_t split_k, cudaStream_t stream) {
    if (half_k) {
        switch (k_bits) {
            case 1: launch_mma_kcb<1, CB, true>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
            case 2: launch_mma_kcb<2, CB, true>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
            case 3: launch_mma_kcb<3, CB, true>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
            default: return -1;
        }
    }
    switch (k_bits) {
        case 1: launch_mma_kcb<1, CB, false>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
        case 2: launch_mma_kcb<2, CB, false>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
        case 3: launch_mma_kcb<3, CB, false>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
        case 4: launch_mma_kcb<4, CB, false>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
        case 5: launch_mma_kcb<5, CB, false>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
        case 6: launch_mma_kcb<6, CB, false>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
        case 7: launch_mma_kcb<7, CB, false>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
        case 8: launch_mma_kcb<8, CB, false>(trellis, x_had, svh, y_out, ld_y, y_partial, k_pad, n_out, n_pad, n_tokens, split_k, stream); return 0;
        default: return -1;
    }
}

// Deterministic Split-K factor depending ONLY on (k_pad, n_pad, max_t_regime) (never on n_tokens -> width-invariant!).
int32_t choose_split_k(int32_t k_pad, int32_t n_pad, int32_t max_t_regime, size_t partial_cap_bytes) {
    const int32_t n_blocks = n_pad / 128;
    const int32_t k_tiles  = k_pad / 16;
    if (n_blocks >= 256 || k_tiles < 32) return 1;
    // Target ~400-650 CTAs across 82+ SMs on Blackwell GPUs so GDDR7 stays saturated.
    int32_t sk = 1;
    if (n_blocks <= 4)        sk = 32;
    else if (n_blocks <= 16)  sk = 16;
    else if (n_blocks <= 40)  sk = 12;
    else if (n_blocks <= 64)  sk = 8;
    else if (n_blocks <= 192) sk = 4;
    else                      sk = 2;
    while (sk > 1 && (k_tiles / sk) < 16) --sk;
    const size_t max_bytes_per_split = static_cast<size_t>(max_t_regime) * static_cast<size_t>(n_pad) * sizeof(float);
    while (sk > 1 && static_cast<size_t>(sk) * max_bytes_per_split > partial_cap_bytes) --sk;
    return sk;
}

// IEEE FP16 <-> FP32 helpers for exact CPU reference.
float f16_to_f32_cpu(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t f32_to_f16_rn_cpu(float v) {
    __half h = __float2half_rn(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

float decode_cb_cpu(uint32_t idx16, uint32_t cb) {
    if (cb == kCodebook3Inst) {
        uint32_t u = idx16 * 89226354u + 64248484u;
        u = (u & 0x8fff8fffu) ^ 0x3b603b60u;
        const float a = f16_to_f32_cpu(static_cast<uint16_t>(u & 0xFFFFu));
        const float b = f16_to_f32_cpu(static_cast<uint16_t>(u >> 16));
        return f16_to_f32_cpu(f32_to_f16_rn_cpu(a + b));
    }
    if (cb == kCodebookMcg) {
        uint32_t u = idx16 * 0xCBAC1FEDu;
        u = (u & 0x8fff8fffu) ^ 0x3b603b60u;
        const float a = f16_to_f32_cpu(static_cast<uint16_t>(u & 0xFFFFu));
        const float b = f16_to_f32_cpu(static_cast<uint16_t>(u >> 16));
        return f16_to_f32_cpu(f32_to_f16_rn_cpu(a + b));
    }
    // mul1: exact IEEE FP16 FMA (matching __hfma on GPU)
    const uint32_t u = idx16 * 0x83DCD12Du;
    const uint32_t bsum = (u & 0xFFu) + ((u >> 8) & 0xFFu) + ((u >> 16) & 0xFFu) + ((u >> 24) & 0xFFu);
    const uint16_t sum_h = static_cast<uint16_t>(0x6400u + bsum);
    const double s = static_cast<double>(f16_to_f32_cpu(sum_h));
    const double k_inv  = static_cast<double>(f16_to_f32_cpu(0x1eeeu));
    const double k_bias = static_cast<double>(f16_to_f32_cpu(0xc931u));
    return f16_to_f32_cpu(f32_to_f16_rn_cpu(static_cast<float>(s * k_inv + k_bias)));
}

void had128_cpu_f64(double* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len * 2) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double scale = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= scale;
}

}  // namespace

struct GpuContext {
    cublasHandle_t cublas = nullptr;
    bool warmed = false;
};

GpuContext* create_context() {
    auto* ctx = new (std::nothrow) GpuContext();
    return ctx;
}

void destroy_context(GpuContext* ctx) {
    if (ctx == nullptr) return;
    if (ctx->cublas != nullptr) {
        cudaStream_t s = nullptr;
        if (cublasGetStream(ctx->cublas, &s) == CUBLAS_STATUS_SUCCESS) {
            (void) cudaStreamSynchronize(s);
        }
        cublasDestroy(ctx->cublas);
        ctx->cublas = nullptr;
    }
    delete ctx;
}

int warmup_context(GpuContext* ctx, cudaStream_t stream) {
    if (ctx == nullptr) return -1;
    if (ctx->cublas == nullptr) {
        if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) return -1;
        cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH);
    }
    if (stream != nullptr) {
        if (cublasSetStream(ctx->cublas, stream) != CUBLAS_STATUS_SUCCESS) return -1;
    }
    ctx->warmed = true;
    return 0;
}

size_t workspace_bytes(int32_t max_tokens, int32_t max_k_pad) {
    if (max_tokens <= 0 || max_k_pad <= 0) return 0;
    const size_t k_pad = static_cast<size_t>((max_k_pad + 127) & ~127);
    // Keep total workspace <= ~144 MiB while letting n_off-outer prefill decode each weight tile ONCE per 4K chunk.
    const size_t t_eff = static_cast<size_t>(std::min<int32_t>(max_tokens, kPrefillTileT));
    const size_t x_f32 = static_cast<size_t>(kDecodeMaxT) * k_pad * sizeof(float);
    const size_t x_f16 = t_eff * k_pad * sizeof(__half);
    const size_t x_buf = align_up_256(std::max(x_f32, x_f16));
    const size_t w_buf = align_up_256(k_pad * static_cast<size_t>(kPrefillTileN) * sizeof(__half));
    const size_t y_buf = align_up_256(std::max(t_eff * static_cast<size_t>(kPrefillTileN) * sizeof(float),
                                               kSplitKMinBuf));
    return x_buf + w_buf + y_buf;
}

int reconstruct_f16(const BoundExl3Mat& mat,
                    int32_t n_tile_off, int32_t n_tiles,
                    void* out_f16, cudaStream_t stream) {
    if (mat.dev_base == nullptr || out_f16 == nullptr || n_tiles <= 0 || (n_tiles & 7) != 0) return -1;
    const Exl3BlobHeader& h = mat.hdr;
    if (h.magic != kExl3BlobMagic || h.k_pad <= 0 || h.n_pad <= 0 ||
        n_tile_off < 0 || n_tile_off + n_tiles > h.n_pad / 16 ||
        !valid_bitrate(h.k_bits, h.half_k)) return -1;
    const auto* base = static_cast<const uint8_t*>(mat.dev_base);
    const auto* trellis = reinterpret_cast<const uint16_t*>(base + h.trellis_off);
    const int32_t k_tiles = h.k_pad / 16;
    const int32_t total_n_tiles = h.n_pad / 16;
    auto* dst = static_cast<__half*>(out_f16);
    switch (h.codebook) {
        case kCodebook3Inst: return dispatch_reconstruct_cb<0>(h.k_bits, h.half_k, dst, trellis, k_tiles, total_n_tiles, n_tile_off, n_tiles, stream);
        case kCodebookMcg:   return dispatch_reconstruct_cb<1>(h.k_bits, h.half_k, dst, trellis, k_tiles, total_n_tiles, n_tile_off, n_tiles, stream);
        case kCodebookMul1:  return dispatch_reconstruct_cb<2>(h.k_bits, h.half_k, dst, trellis, k_tiles, total_n_tiles, n_tile_off, n_tiles, stream);
        default: return -1;
    }
}

int linear_f32(GpuContext* ctx,
               const BoundExl3Mat& mat,
               const float* x_dev, int32_t ld_x,
               float* y_dev, int32_t ld_y,
               int32_t n_tokens,
               void* workspace, size_t workspace_sz,
               cudaStream_t stream) {
    if (ctx == nullptr || mat.dev_base == nullptr || x_dev == nullptr || y_dev == nullptr || n_tokens <= 0) return -1;
    const Exl3BlobHeader& h = mat.hdr;
    if (h.magic != kExl3BlobMagic || h.k_pad <= 0 || h.n_pad <= 0 ||
        h.k_in <= 0 || h.n_out <= 0 || h.k_in > h.k_pad || h.n_out > h.n_pad ||
        ld_x < h.k_in || ld_y < h.n_out ||
        !valid_bitrate(h.k_bits, h.half_k) || (h.k_pad & 127) != 0 || (h.n_pad & 127) != 0) return -1;

    const auto* base    = static_cast<const uint8_t*>(mat.dev_base);
    const auto* trellis = reinterpret_cast<const uint16_t*>(base + h.trellis_off);
    const auto* suh     = reinterpret_cast<const __half*>(base + h.suh_off);
    const auto* svh     = reinterpret_cast<const __half*>(base + h.svh_off);

    auto* ws = static_cast<uint8_t*>(workspace);
    const size_t x_f32_need = align_up_256(static_cast<size_t>(kDecodeMaxT) * static_cast<size_t>(h.k_pad) * sizeof(float));

    // ---- Regime 1: Decode GEMV (1 <= T <= 8, width-invariant, zero cuBLAS calls) ----
    if (n_tokens <= kDecodeMaxT) {
        if (ws == nullptr || workspace_sz < x_f32_need) return -1;
        auto* x_had = reinterpret_cast<float*>(ws);
        auto* y_partial = reinterpret_cast<float*>(ws + x_f32_need);
        const size_t partial_cap = workspace_sz - x_f32_need;

        const int32_t k_blk128 = h.k_pad / 128;
        const dim3 pre_grid(static_cast<unsigned>((k_blk128 + 3) / 4), static_cast<unsigned>(n_tokens), 1u);
        had_pre_scale_kernel<float><<<pre_grid, 128, 0, stream>>>(
            x_dev, ld_x, suh, x_had, h.k_in, h.k_pad, n_tokens);

        const int32_t split_k = choose_split_k(h.k_pad, h.n_pad, kDecodeMaxT, partial_cap);
        int rc = -1;
        switch (h.codebook) {
            case kCodebook3Inst:
                rc = dispatch_gemv_cb<0>(h.k_bits, h.half_k, trellis, x_had, svh, y_dev, ld_y,
                                         y_partial, h.k_pad, h.n_out, h.n_pad, n_tokens, split_k, stream);
                break;
            case kCodebookMcg:
                rc = dispatch_gemv_cb<1>(h.k_bits, h.half_k, trellis, x_had, svh, y_dev, ld_y,
                                         y_partial, h.k_pad, h.n_out, h.n_pad, n_tokens, split_k, stream);
                break;
            case kCodebookMul1:
                rc = dispatch_gemv_cb<2>(h.k_bits, h.half_k, trellis, x_had, svh, y_dev, ld_y,
                                         y_partial, h.k_pad, h.n_out, h.n_pad, n_tokens, split_k, stream);
                break;
            default:
                return -1;
        }
        if (rc != 0) return rc;

        if (split_k > 1) {
            const int32_t n_blk128 = h.n_pad / 128;
            const dim3 red_grid(static_cast<unsigned>((n_blk128 + 3) / 4), static_cast<unsigned>(n_tokens), 1u);
            reduce_had_post_kernel<<<red_grid, 128, 0, stream>>>(
                y_partial, svh, y_dev, ld_y, h.n_out, h.n_pad, n_tokens, split_k);
        }
        return 0;
    }

    // ---- Regime 2: Fused Tensor Core MMA Verify (9 <= T <= 32, zero cuBLAS, 100% CUDA-graph safe, width-invariant) ----
    if (n_tokens <= kVerifyMaxT) {
        const size_t x_f16_bytes = align_up_256(static_cast<size_t>(n_tokens) * static_cast<size_t>(h.k_pad) * sizeof(__half));
        if (ws == nullptr || workspace_sz < x_f16_bytes) return -1;
        auto* x_had_f16 = reinterpret_cast<__half*>(ws);
        auto* y_partial = reinterpret_cast<float*>(ws + x_f16_bytes);
        const size_t partial_cap = workspace_sz - x_f16_bytes;
        const int32_t k_blk128 = h.k_pad / 128;

        const dim3 pre_grid(static_cast<unsigned>((k_blk128 + 3) / 4), static_cast<unsigned>(n_tokens), 1u);
        had_pre_scale_kernel<__half><<<pre_grid, 128, 0, stream>>>(
            x_dev, ld_x, suh, x_had_f16, h.k_in, h.k_pad, n_tokens);

        const int32_t split_k = choose_split_k(h.k_pad, h.n_pad, kVerifyMaxT, partial_cap);
        int rc = -1;
        switch (h.codebook) {
            case kCodebook3Inst:
                rc = dispatch_mma_cb<0>(h.k_bits, h.half_k, trellis, x_had_f16, svh, y_dev, ld_y,
                                        y_partial, h.k_pad, h.n_out, h.n_pad, n_tokens, split_k, stream);
                break;
            case kCodebookMcg:
                rc = dispatch_mma_cb<1>(h.k_bits, h.half_k, trellis, x_had_f16, svh, y_dev, ld_y,
                                        y_partial, h.k_pad, h.n_out, h.n_pad, n_tokens, split_k, stream);
                break;
            case kCodebookMul1:
                rc = dispatch_mma_cb<2>(h.k_bits, h.half_k, trellis, x_had_f16, svh, y_dev, ld_y,
                                        y_partial, h.k_pad, h.n_out, h.n_pad, n_tokens, split_k, stream);
                break;
            default:
                return -1;
        }
        if (rc != 0) return rc;

        if (split_k > 1) {
            const int32_t n_blk128 = h.n_pad / 128;
            const dim3 red_grid(static_cast<unsigned>((n_blk128 + 3) / 4), static_cast<unsigned>(n_tokens), 1u);
            reduce_had_post_kernel<<<red_grid, 128, 0, stream>>>(
                y_partial, svh, y_dev, ld_y, h.n_out, h.n_pad, n_tokens, split_k);
        }
        return 0;
    }

    // ---- Regime 3: Prefill Single-Pass Weight Reconstruct + cuBLAS FP16 Tensor Core GEMM (T > 32) ----
    // Decode every trellis weight tile ONCE (n_off outer) and run fat cuBLAS Tensor Core GEMMs across all tokens!
    if (ctx->cublas == nullptr) {
        // Refuse lazy cublasCreate() during execution to stay CUDA-graph-capture safe (R4-16).
        return -1;
    } else if (cublasSetStream(ctx->cublas, stream) != CUBLAS_STATUS_SUCCESS) {
        return -1;
    }
    if (ws == nullptr || workspace_sz < 4096u) return -1;

    // Partition workspace:
    //   1. Prefer full x_had_f16[n_tokens, k_pad] so had_pre_scale runs ONCE (for k_pad=6656, 4096 rows = 52 MiB).
    //   2. Reserve fat w_deq_f16[k_pad, tile_n] (tile_n up to 2048) decoded ONCE in outer n_off loop.
    //   3. Remainder holds y_had_f32[t_y, tile_n] (inner loop over t_y chunks if needed).
    const size_t x_row_bytes = static_cast<size_t>(h.k_pad) * sizeof(__half);
    const size_t full_x_bytes = align_up_256(static_cast<size_t>(n_tokens) * x_row_bytes);

    int32_t tile_n = std::min<int32_t>(h.n_pad, kPrefillTileN);
    auto calc_w_bytes = [&](int32_t tn) {
        return align_up_256(static_cast<size_t>(h.k_pad) * static_cast<size_t>(tn) * sizeof(__half));
    };

    // Can we hold ALL of x_had_f16 in workspace alongside w_deq_f16 + y_had_f32 (at least 128 rows)?
    bool pre_x_all = false;
    size_t x_buf_bytes = 0;
    int32_t t_y_tile = 0;
    {
        int32_t tn_try = tile_n;
        while (tn_try >= 128) {
            const size_t wb = calc_w_bytes(tn_try);
            const size_t min_y = align_up_256(static_cast<size_t>(std::min<int32_t>(n_tokens, 512)) *
                                              static_cast<size_t>(tn_try) * sizeof(float));
            if (full_x_bytes + wb + min_y <= workspace_sz) {
                pre_x_all = true;
                tile_n = tn_try;
                x_buf_bytes = full_x_bytes;
                const size_t y_rem = workspace_sz - full_x_bytes - wb;
                t_y_tile = static_cast<int32_t>(
                    std::min<size_t>(static_cast<size_t>(n_tokens),
                                     y_rem / (static_cast<size_t>(tile_n) * sizeof(float))));
                break;
            }
            if (tn_try == 128) break;
            tn_try = std::max<int32_t>(128, ((tn_try / 2) / 128) * 128);
        }
    }

    if (!pre_x_all) {
        // Large k_pad (e.g. down_proj k_pad=19968): keep n_off outer so each weight tile is STILL decoded ONCE!
        // Size t_y_tile so x_had_f16[t_y_tile, k_pad] + w_deq_f16[k_pad, tile_n] + y_had_f32[t_y_tile, tile_n] fit.
        tile_n = std::min<int32_t>(h.n_pad, kPrefillTileN);
        while (tile_n > 128 && calc_w_bytes(tile_n) * 2u > workspace_sz) {
            tile_n = std::max<int32_t>(128, ((tile_n / 2) / 128) * 128);
        }
        const size_t wb = calc_w_bytes(tile_n);
        if (wb + 4096u > workspace_sz) return -1;
        const size_t xy_rem = workspace_sz - wb;
        const size_t per_tok_bytes = x_row_bytes + static_cast<size_t>(tile_n) * sizeof(float);
        t_y_tile = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(n_tokens), xy_rem / per_tok_bytes));
        if (t_y_tile < 1) return -1;
        x_buf_bytes = align_up_256(static_cast<size_t>(t_y_tile) * x_row_bytes);
        // Ensure aligned sums fit cleanly
        while (t_y_tile > 1) {
            x_buf_bytes = align_up_256(static_cast<size_t>(t_y_tile) * x_row_bytes);
            const size_t yb = align_up_256(static_cast<size_t>(t_y_tile) * static_cast<size_t>(tile_n) * sizeof(float));
            if (x_buf_bytes + wb + yb <= workspace_sz) break;
            t_y_tile = std::max<int32_t>(1, t_y_tile - 64);
        }
    }

    const size_t w_bytes = calc_w_bytes(tile_n);
    const size_t y_bytes = align_up_256(static_cast<size_t>(t_y_tile) * static_cast<size_t>(tile_n) * sizeof(float));
    if (x_buf_bytes + w_bytes + y_bytes > workspace_sz) return -1;

    auto* x_had_f16 = reinterpret_cast<__half*>(ws);
    auto* w_deq_f16 = reinterpret_cast<__half*>(ws + x_buf_bytes);
    auto* y_had_f32 = reinterpret_cast<float*>(ws + x_buf_bytes + w_bytes);

    const float alpha = 1.0f;
    const float beta  = 0.0f;
    const int32_t k_blk128 = h.k_pad / 128;

    if (pre_x_all) {
        // Transform X_had ONCE for the entire prompt chunk!
        const dim3 pre_grid(static_cast<unsigned>((k_blk128 + 3) / 4), static_cast<unsigned>(n_tokens), 1u);
        had_pre_scale_kernel<__half><<<pre_grid, 128, 0, stream>>>(
            x_dev, ld_x, suh, x_had_f16, h.k_in, h.k_pad, n_tokens);
    }

    // Outer loop over output tiles n_off -> EVERY trellis weight tile is reconstructed ONLY ONCE!
    for (int32_t n_off = 0; n_off < h.n_pad; n_off += tile_n) {
        const int32_t n_cur = std::min<int32_t>(tile_n, h.n_pad - n_off);
        if (reconstruct_f16(mat, n_off / 16, n_cur / 16, w_deq_f16, stream) != 0) return -1;

        for (int32_t t_off = 0; t_off < n_tokens; t_off += t_y_tile) {
            const int32_t t_cur = std::min<int32_t>(t_y_tile, n_tokens - t_off);
            const __half* x_ptr = nullptr;
            if (pre_x_all) {
                x_ptr = x_had_f16 + static_cast<size_t>(t_off) * static_cast<size_t>(h.k_pad);
            } else {
                const float* x_slice = x_dev + static_cast<size_t>(t_off) * static_cast<size_t>(ld_x);
                const dim3 pre_grid(static_cast<unsigned>((k_blk128 + 3) / 4), static_cast<unsigned>(t_cur), 1u);
                had_pre_scale_kernel<__half><<<pre_grid, 128, 0, stream>>>(
                    x_slice, ld_x, suh, x_had_f16, h.k_in, h.k_pad, t_cur);
                x_ptr = x_had_f16;
            }
            float* y_slice = y_dev + static_cast<size_t>(t_off) * static_cast<size_t>(ld_y);

            const cublasStatus_t st = cublasGemmEx(
                ctx->cublas,
                CUBLAS_OP_N, CUBLAS_OP_N,
                n_cur, t_cur, h.k_pad,
                &alpha,
                w_deq_f16, CUDA_R_16F, n_cur,
                x_ptr, CUDA_R_16F, h.k_pad,
                &beta,
                y_had_f32, CUDA_R_32F, n_cur,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) return -1;

            const int32_t n_blk128 = n_cur / 128;
            const dim3 post_grid(static_cast<unsigned>((n_blk128 + 3) / 4), static_cast<unsigned>(t_cur), 1u);
            had_post_slice_kernel<<<post_grid, 128, 0, stream>>>(
                y_had_f32, n_cur, svh, y_slice, ld_y, n_off, h.n_out, t_cur);
            if (cudaGetLastError() != cudaSuccess) return -1;
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Exact CPU FP64 Reference (for unit testing)
// ---------------------------------------------------------------------------

void dequant_tile_cpu(const uint16_t* tile_u16, uint32_t k_bits, uint32_t half_k, uint32_t codebook,
                      float out_16x16[16][16]) {
    const uint32_t packed_u16 = tile_u16_for(k_bits, half_k);
    const uint32_t words = packed_u16 / 2u;
    std::vector<uint32_t> ptr(words);
    std::memcpy(ptr.data(), tile_u16, words * sizeof(uint32_t));

    for (int lane = 0; lane < 32; ++lane) {
        const int t_offset = lane << 3;
        uint32_t w[8] = {};
        if (half_k) {
            const int K = static_cast<int>(k_bits);
            const int bits2 = 2 * K + 1;
            const int gspan = 18 + 3 * K;
            const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
            const int e3 = e7 - 2 * bits2;
            auto extract4 = [&](int e, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
                const int hi = (e - 1) >> 5;
                const int lo = (e - gspan) >> 5;
                const int s  = (-e) & 31;
                const uint32_t pa = ptr[static_cast<size_t>(lo >= static_cast<int>(words) ? lo - static_cast<int>(words) : lo)];
                const uint32_t pb = ptr[static_cast<size_t>(hi >= static_cast<int>(words) ? hi - static_cast<int>(words) : hi)];
                const uint64_t m = (static_cast<uint64_t>(pa) << 32) | static_cast<uint64_t>(pb);
                const uint32_t t = static_cast<uint32_t>(m >> s);
                a3 = t & 0xFFFFu;
                a2 = (t >> (K + 1)) & 0xFFFFu;
                a1 = (t >> (2 * K + 1)) & 0xFFFFu;
                a0 = (t >> (3 * K + 2)) & 0xFFFFu;
            };
            extract4(e3, w[0], w[1], w[2], w[3]);
            extract4(e7, w[4], w[5], w[6], w[7]);
        } else {
            const int K = static_cast<int>(k_bits);
            for (int j = 0; j < 8; ++j) {
                const int b0 = (t_offset + j + 257) * K - 16;
                const int b1 = b0 + 16;
                const int i0 = b0 >> 5;
                const int i1 = (b1 - 1) >> 5;
                const int s0 = (-b1) & 31;
                const uint32_t pa = ptr[static_cast<size_t>(i0 % static_cast<int>(words))];
                const uint32_t pb = ptr[static_cast<size_t>(i1 % static_cast<int>(words))];
                const uint64_t m = (static_cast<uint64_t>(pa) << 32) | static_cast<uint64_t>(pb);
                w[j] = static_cast<uint32_t>(m >> s0) & 0xFFFFu;
            }
        }
        const int r0  = (lane & 3) * 2;
        const int col = lane >> 2;
        out_16x16[r0 + 0][col + 0] = decode_cb_cpu(w[0], codebook);
        out_16x16[r0 + 1][col + 0] = decode_cb_cpu(w[1], codebook);
        out_16x16[r0 + 8][col + 0] = decode_cb_cpu(w[2], codebook);
        out_16x16[r0 + 9][col + 0] = decode_cb_cpu(w[3], codebook);
        out_16x16[r0 + 0][col + 8] = decode_cb_cpu(w[4], codebook);
        out_16x16[r0 + 1][col + 8] = decode_cb_cpu(w[5], codebook);
        out_16x16[r0 + 8][col + 8] = decode_cb_cpu(w[6], codebook);
        out_16x16[r0 + 9][col + 8] = decode_cb_cpu(w[7], codebook);
    }
}

void linear_cpu_ref(const Exl3BlobHeader& hdr,
                    const uint16_t* trellis, const uint16_t* suh_f16, const uint16_t* svh_f16,
                    const float* x, int32_t ld_x,
                    float* y, int32_t ld_y,
                    int32_t n_tokens) {
    const int32_t K_pad = hdr.k_pad;
    const int32_t N_pad = hdr.n_pad;
    const int32_t k_tiles = K_pad / 16;
    const int32_t n_tiles = N_pad / 16;
    const uint32_t tu16 = tile_u16_for(hdr.k_bits, hdr.half_k);

    std::vector<double> B(static_cast<size_t>(K_pad) * static_cast<size_t>(N_pad), 0.0);
    float tile[16][16];
    for (int32_t kt = 0; kt < k_tiles; ++kt) {
        for (int32_t nt = 0; nt < n_tiles; ++nt) {
            const uint16_t* tp = trellis + (static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) +
                                            static_cast<size_t>(nt)) * static_cast<size_t>(tu16);
            dequant_tile_cpu(tp, hdr.k_bits, hdr.half_k, hdr.codebook, tile);
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 16; ++c)
                    B[static_cast<size_t>(kt * 16 + r) * static_cast<size_t>(N_pad) +
                      static_cast<size_t>(nt * 16 + c)] = static_cast<double>(tile[r][c]);
        }
    }

    std::vector<double> xh(static_cast<size_t>(K_pad), 0.0);
    std::vector<double> yh(static_cast<size_t>(N_pad), 0.0);
    for (int32_t t = 0; t < n_tokens; ++t) {
        std::fill(xh.begin(), xh.end(), 0.0);
        for (int32_t k = 0; k < hdr.k_in; ++k) {
            xh[static_cast<size_t>(k)] = static_cast<double>(x[static_cast<size_t>(t) * static_cast<size_t>(ld_x) + k]) *
                                         static_cast<double>(f16_to_f32_cpu(suh_f16[k]));
        }
        for (int32_t b = 0; b < K_pad; b += 128) had128_cpu_f64(xh.data() + b);

        for (int32_t n = 0; n < N_pad; ++n) {
            double acc = 0.0;
            for (int32_t k = 0; k < K_pad; ++k) {
                acc += xh[static_cast<size_t>(k)] * B[static_cast<size_t>(k) * static_cast<size_t>(N_pad) + static_cast<size_t>(n)];
            }
            yh[static_cast<size_t>(n)] = acc;
        }
        for (int32_t b = 0; b < N_pad; b += 128) had128_cpu_f64(yh.data() + b);

        for (int32_t n = 0; n < hdr.n_out; ++n) {
            y[static_cast<size_t>(t) * static_cast<size_t>(ld_y) + n] =
                static_cast<float>(yh[static_cast<size_t>(n)] * static_cast<double>(f16_to_f32_cpu(svh_f16[n])));
        }
    }
}

}  // namespace moengine_exl3_gpu
