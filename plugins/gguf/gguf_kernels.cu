// plugins/gguf/gguf_kernels.cu - Self-contained Blackwell sm_120 CUDA kernels for GGUF K-quants & IQ4/legacy quants.
// Block layouts & dequantization follow upstream llama.cpp (MIT, see THIRD_PARTY_LICENSES).
// Two-regime Pillar 7 execution:
//   1. Decode (1 <= T <= 8): warp-per-row fused dequant + FP32 GEMV (reads W once for all T rows; width-invariant).
//   2. Prefill (T > 8): tiled GPU dequant -> BF16 + cuBLAS Blackwell BF16 Tensor Core GEMM using pre-allocated workspace.
#include "gguf_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace moengine_gguf_gpu {

namespace {

constexpr int kDecodeMaxT = 16;
constexpr int kVerifyMaxT = 32;
constexpr int kWarpsPerBlock = 8;   // 256 threads/CTA -> 8 rows/CTA for high sm_120 occupancy
constexpr int64_t kPrefillTileRows = 2048;
constexpr int32_t kPrefillTileTokens = 4096;
constexpr size_t kPrefillWeightTileMaxBytes = 48ull << 20;  // Fat tiles (>= 2048 rows) for peak cuBLAS TFLOPS
constexpr size_t kPrefillActTileMaxBytes = 56ull << 20;     // Holds full 4096 x 6656 chunk while keeping ws <= 120 MiB
constexpr size_t kCublasWsBytes = 16ull << 20;

__device__ __constant__ int8_t kIq4nlValsDev[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

constexpr int8_t kIq4nlValsHost[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__host__ __device__ __forceinline__ float load_f16_le(const uint8_t* p) {
    const uint16_t bits = static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(bits));
#else
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp = (bits >> 10) & 0x1fu;
    uint32_t mant = bits & 0x3ffu;
    uint32_t fbits = 0;
    if (exp == 0) {
        if (mant == 0) {
            fbits = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
            mant &= 0x3ffu;
            fbits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        fbits = sign | 0x7f800000u | (mant << 13);
    } else {
        fbits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &fbits, 4);
    return f;
#endif
}

__host__ __device__ __forceinline__ float load_bf16_le(const uint8_t* p) {
    const uint32_t bits = (static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8)) << 16;
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}

__host__ __device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

__host__ __device__ __forceinline__ void get_scale_min_k4_u32(
    int j, uint32_t sc0, uint32_t sc1, uint32_t sc2, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = static_cast<uint8_t>((sc0 >> (8 * j)) & 63u);
        m = static_cast<uint8_t>((sc1 >> (8 * j)) & 63u);
    } else {
        const int k = j - 4;
        const uint32_t s8 = (sc2 >> (8 * k)) & 0xFFu;
        const uint32_t s0 = (sc0 >> (8 * k)) & 0xFFu;
        const uint32_t s4 = (sc1 >> (8 * k)) & 0xFFu;
        d = static_cast<uint8_t>((s8 & 0x0Fu) | ((s0 >> 6) << 4));
        m = static_cast<uint8_t>((s8 >> 4) | ((s4 >> 6) << 4));
    }
}

__host__ __device__ __forceinline__ int8_t get_scale_q3k(int is, const uint8_t* scales12) {
    uint32_t aux0 = static_cast<uint32_t>(scales12[0]) | (static_cast<uint32_t>(scales12[1]) << 8) |
                    (static_cast<uint32_t>(scales12[2]) << 16) | (static_cast<uint32_t>(scales12[3]) << 24);
    uint32_t aux1 = static_cast<uint32_t>(scales12[4]) | (static_cast<uint32_t>(scales12[5]) << 8) |
                    (static_cast<uint32_t>(scales12[6]) << 16) | (static_cast<uint32_t>(scales12[7]) << 24);
    uint32_t aux2 = static_cast<uint32_t>(scales12[8]) | (static_cast<uint32_t>(scales12[9]) << 8) |
                    (static_cast<uint32_t>(scales12[10]) << 16) | (static_cast<uint32_t>(scales12[11]) << 24);
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    const uint32_t tmp = aux2;
    const uint32_t w0 = (aux0 & kmask2) | (((tmp >> 0) & kmask1) << 4);
    const uint32_t w1 = (aux1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const uint32_t w2 = ((aux0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    const uint32_t w3 = ((aux1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    const uint32_t word = (is < 4) ? w0 : (is < 8) ? w1 : (is < 12) ? w2 : w3;
    const uint8_t b = static_cast<uint8_t>((word >> ((is & 3) * 8)) & 0xFFu);
    return static_cast<int8_t>(static_cast<int>(b) - 32);
}

// ================================================================
// Decode GEMV kernels: 4 warps/CTA (1 warp per output row), handles T=1..8 simultaneously
// ================================================================

template <int T_MAX>
__device__ __forceinline__ void warp_reduce_store(float acc[T_MAX], int T, int row, int64_t rows, float* __restrict__ y) {
    if constexpr (T_MAX == 1) {
        float v = acc[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if ((threadIdx.x & 31) == 0) y[static_cast<size_t>(row)] = v;
    } else {
        for (int t = 0; t < T; ++t) {
            float v = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if ((threadIdx.x & 31) == 0) y[static_cast<size_t>(t) * static_cast<size_t>(rows) + static_cast<size_t>(row)] = v;
        }
    }
}

// Q6_K: 256 elems / 210 bytes (2-byte aligned). 32 lanes -> half=lane>>4, g=lane&15 (2 elems x 4 quarters = 8 elems/lane).
template <int T_MAX>
__global__ void gemv_q6k_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                int64_t rows, int64_t cols, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) return;

    const int64_t nb = cols >> 8;
    const uint8_t* row_ptr = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 210u;
    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    const int half = lane >> 4;
    const int g = lane & 15;
    const int is = g >> 3;   // 0 for g=0..7 (l=0..15), 1 for g=8..15 (l=16..31)
    const int ql_off = half * 64 + g * 2;
    const int qh_off = 128 + half * 32 + g * 2;
    const int sc_off = 192 + half * 8 + is;
    const int col_in_blk = half * 128 + g * 2;

    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 210u;
        const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
        const int8_t* sch = reinterpret_cast<const int8_t*>(blk + sc_off);
        const float s0 = d * static_cast<float>(__ldg(sch + 0));
        const float s1 = d * static_cast<float>(__ldg(sch + 2));
        const float s2 = d * static_cast<float>(__ldg(sch + 4));
        const float s3 = d * static_cast<float>(__ldg(sch + 6));

        const uint16_t ql0 = __ldg(reinterpret_cast<const uint16_t*>(blk + ql_off));
        const uint16_t ql1 = __ldg(reinterpret_cast<const uint16_t*>(blk + ql_off + 32));
        const uint16_t qhv = __ldg(reinterpret_cast<const uint16_t*>(blk + qh_off));

        const uint32_t ql0_a = ql0 & 0xFFu, ql0_b = ql0 >> 8;
        const uint32_t ql1_a = ql1 & 0xFFu, ql1_b = ql1 >> 8;
        const uint32_t qh_a = qhv & 0xFFu, qh_b = qhv >> 8;

        const float w0a = s0 * static_cast<float>(static_cast<int>((ql0_a & 0x0Fu) | (((qh_a >> 0) & 3u) << 4)) - 32);
        const float w0b = s0 * static_cast<float>(static_cast<int>((ql0_b & 0x0Fu) | (((qh_b >> 0) & 3u) << 4)) - 32);
        const float w1a = s1 * static_cast<float>(static_cast<int>((ql1_a & 0x0Fu) | (((qh_a >> 2) & 3u) << 4)) - 32);
        const float w1b = s1 * static_cast<float>(static_cast<int>((ql1_b & 0x0Fu) | (((qh_b >> 2) & 3u) << 4)) - 32);
        const float w2a = s2 * static_cast<float>(static_cast<int>((ql0_a >> 4) | (((qh_a >> 4) & 3u) << 4)) - 32);
        const float w2b = s2 * static_cast<float>(static_cast<int>((ql0_b >> 4) | (((qh_b >> 4) & 3u) << 4)) - 32);
        const float w3a = s3 * static_cast<float>(static_cast<int>((ql1_a >> 4) | (((qh_a >> 6) & 3u) << 4)) - 32);
        const float w3b = s3 * static_cast<float>(static_cast<int>((ql1_b >> 4) | (((qh_b >> 6) & 3u) << 4)) - 32);

        const int64_t base = (b << 8) + col_in_blk;
        if constexpr (T_MAX == 1) {
            const float2 x0 = __ldg(reinterpret_cast<const float2*>(x + base + 0));
            const float2 x1 = __ldg(reinterpret_cast<const float2*>(x + base + 32));
            const float2 x2 = __ldg(reinterpret_cast<const float2*>(x + base + 64));
            const float2 x3 = __ldg(reinterpret_cast<const float2*>(x + base + 96));
            acc[0] = fmaf(w0a, x0.x, fmaf(w0b, x0.y, acc[0]));
            acc[0] = fmaf(w1a, x1.x, fmaf(w1b, x1.y, acc[0]));
            acc[0] = fmaf(w2a, x2.x, fmaf(w2b, x2.y, acc[0]));
            acc[0] = fmaf(w3a, x3.x, fmaf(w3b, x3.y, acc[0]));
        } else {
            for (int t = 0; t < T; ++t) {
                const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(cols) + base;
                const float2 x0 = __ldg(reinterpret_cast<const float2*>(xt + 0));
                const float2 x1 = __ldg(reinterpret_cast<const float2*>(xt + 32));
                const float2 x2 = __ldg(reinterpret_cast<const float2*>(xt + 64));
                const float2 x3 = __ldg(reinterpret_cast<const float2*>(xt + 96));
                acc[t] = fmaf(w0a, x0.x, fmaf(w0b, x0.y, acc[t]));
                acc[t] = fmaf(w1a, x1.x, fmaf(w1b, x1.y, acc[t]));
                acc[t] = fmaf(w2a, x2.x, fmaf(w2b, x2.y, acc[t]));
                acc[t] = fmaf(w3a, x3.x, fmaf(w3b, x3.y, acc[t]));
            }
        }
    }
    warp_reduce_store<T_MAX>(acc, T, static_cast<int>(row), rows, y);
}

// Q5_K: 256 elems / 176 bytes (16-byte aligned). 32 lanes -> j=lane>>3 (0..3), g=lane&7 (4 elems x 2 halves = 8 elems/lane).
// One 128-byte coalesced load covers all of qs[128] across the warp; 3 uint32_t loads unpack scales without byte loads.
template <int T_MAX>
__global__ void gemv_q5k_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                int64_t rows, int64_t cols, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) return;

    const int64_t nb = cols >> 8;
    const uint8_t* row_ptr = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 176u;
    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    const int j = lane >> 3;
    const int g = lane & 7;
    const uint32_t mask0 = 1u << (2 * j + 0);
    const uint32_t mask1 = 1u << (2 * j + 1);
    const int col_in_blk = j * 64 + g * 4;

    for (int64_t b = 0; b < nb; ++b) {
        const uint32_t* blk32 = reinterpret_cast<const uint32_t*>(row_ptr + static_cast<size_t>(b) * 176u);
        const uint32_t dm = __ldg(blk32 + 0);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
        const uint32_t scw0 = __ldg(blk32 + 1);
        const uint32_t scw1 = __ldg(blk32 + 2);
        const uint32_t scw2 = __ldg(blk32 + 3);

        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_u32(2 * j + 0, scw0, scw1, scw2, sc0, m0);
        get_scale_min_k4_u32(2 * j + 1, scw0, scw1, scw2, sc1, m1);
        const float d0 = d * static_cast<float>(sc0);
        const float mn0 = dmin * static_cast<float>(m0);
        const float d1 = d * static_cast<float>(sc1);
        const float mn1 = dmin * static_cast<float>(m1);

        const uint32_t qh4 = __ldg(blk32 + 4 + g);
        const uint32_t q4 = __ldg(blk32 + 12 + lane);

        const uint32_t qv0 = (q4 >> 0) & 0xFFu, qv1 = (q4 >> 8) & 0xFFu, qv2 = (q4 >> 16) & 0xFFu, qv3 = (q4 >> 24) & 0xFFu;
        const uint32_t hb0 = (qh4 >> 0) & 0xFFu, hb1 = (qh4 >> 8) & 0xFFu, hb2 = (qh4 >> 16) & 0xFFu, hb3 = (qh4 >> 24) & 0xFFu;

        const float w0_0 = d0 * static_cast<float>((qv0 & 0x0Fu) + ((hb0 & mask0) ? 16u : 0u)) - mn0;
        const float w0_1 = d0 * static_cast<float>((qv1 & 0x0Fu) + ((hb1 & mask0) ? 16u : 0u)) - mn0;
        const float w0_2 = d0 * static_cast<float>((qv2 & 0x0Fu) + ((hb2 & mask0) ? 16u : 0u)) - mn0;
        const float w0_3 = d0 * static_cast<float>((qv3 & 0x0Fu) + ((hb3 & mask0) ? 16u : 0u)) - mn0;

        const float w1_0 = d1 * static_cast<float>((qv0 >> 4) + ((hb0 & mask1) ? 16u : 0u)) - mn1;
        const float w1_1 = d1 * static_cast<float>((qv1 >> 4) + ((hb1 & mask1) ? 16u : 0u)) - mn1;
        const float w1_2 = d1 * static_cast<float>((qv2 >> 4) + ((hb2 & mask1) ? 16u : 0u)) - mn1;
        const float w1_3 = d1 * static_cast<float>((qv3 >> 4) + ((hb3 & mask1) ? 16u : 0u)) - mn1;

        const int64_t base = (b << 8) + col_in_blk;
        if constexpr (T_MAX == 1) {
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(x + base + 0));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + base + 32));
            acc[0] = fmaf(w0_0, x0.x, fmaf(w0_1, x0.y, fmaf(w0_2, x0.z, fmaf(w0_3, x0.w, acc[0]))));
            acc[0] = fmaf(w1_0, x1.x, fmaf(w1_1, x1.y, fmaf(w1_2, x1.z, fmaf(w1_3, x1.w, acc[0]))));
        } else {
            for (int t = 0; t < T; ++t) {
                const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(cols) + base;
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xt + 0));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xt + 32));
                acc[t] = fmaf(w0_0, x0.x, fmaf(w0_1, x0.y, fmaf(w0_2, x0.z, fmaf(w0_3, x0.w, acc[t]))));
                acc[t] = fmaf(w1_0, x1.x, fmaf(w1_1, x1.y, fmaf(w1_2, x1.z, fmaf(w1_3, x1.w, acc[t]))));
            }
        }
    }
    warp_reduce_store<T_MAX>(acc, T, static_cast<int>(row), rows, y);
}

// Q4_K: 256 elems / 144 bytes (16-byte aligned). Same coalesced 128-byte qs load as Q5_K.
template <int T_MAX>
__global__ void gemv_q4k_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                int64_t rows, int64_t cols, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) return;

    const int64_t nb = cols >> 8;
    const uint8_t* row_ptr = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 144u;
    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    const int j = lane >> 3;
    const int g = lane & 7;
    const int col_in_blk = j * 64 + g * 4;

    for (int64_t b = 0; b < nb; ++b) {
        const uint32_t* blk32 = reinterpret_cast<const uint32_t*>(row_ptr + static_cast<size_t>(b) * 144u);
        const uint32_t dm = __ldg(blk32 + 0);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
        const uint32_t scw0 = __ldg(blk32 + 1);
        const uint32_t scw1 = __ldg(blk32 + 2);
        const uint32_t scw2 = __ldg(blk32 + 3);

        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_u32(2 * j + 0, scw0, scw1, scw2, sc0, m0);
        get_scale_min_k4_u32(2 * j + 1, scw0, scw1, scw2, sc1, m1);
        const float d0 = d * static_cast<float>(sc0);
        const float mn0 = dmin * static_cast<float>(m0);
        const float d1 = d * static_cast<float>(sc1);
        const float mn1 = dmin * static_cast<float>(m1);

        const uint32_t q4 = __ldg(blk32 + 4 + lane);
        const uint32_t qv0 = (q4 >> 0) & 0xFFu, qv1 = (q4 >> 8) & 0xFFu, qv2 = (q4 >> 16) & 0xFFu, qv3 = (q4 >> 24) & 0xFFu;

        const float w0_0 = d0 * static_cast<float>(qv0 & 0x0Fu) - mn0;
        const float w0_1 = d0 * static_cast<float>(qv1 & 0x0Fu) - mn0;
        const float w0_2 = d0 * static_cast<float>(qv2 & 0x0Fu) - mn0;
        const float w0_3 = d0 * static_cast<float>(qv3 & 0x0Fu) - mn0;

        const float w1_0 = d1 * static_cast<float>(qv0 >> 4) - mn1;
        const float w1_1 = d1 * static_cast<float>(qv1 >> 4) - mn1;
        const float w1_2 = d1 * static_cast<float>(qv2 >> 4) - mn1;
        const float w1_3 = d1 * static_cast<float>(qv3 >> 4) - mn1;

        const int64_t base = (b << 8) + col_in_blk;
        if constexpr (T_MAX == 1) {
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(x + base + 0));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + base + 32));
            acc[0] = fmaf(w0_0, x0.x, fmaf(w0_1, x0.y, fmaf(w0_2, x0.z, fmaf(w0_3, x0.w, acc[0]))));
            acc[0] = fmaf(w1_0, x1.x, fmaf(w1_1, x1.y, fmaf(w1_2, x1.z, fmaf(w1_3, x1.w, acc[0]))));
        } else {
            for (int t = 0; t < T; ++t) {
                const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(cols) + base;
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xt + 0));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xt + 32));
                acc[t] = fmaf(w0_0, x0.x, fmaf(w0_1, x0.y, fmaf(w0_2, x0.z, fmaf(w0_3, x0.w, acc[t]))));
                acc[t] = fmaf(w1_0, x1.x, fmaf(w1_1, x1.y, fmaf(w1_2, x1.z, fmaf(w1_3, x1.w, acc[t]))));
            }
        }
    }
    warp_reduce_store<T_MAX>(acc, T, static_cast<int>(row), rows, y);
}

// Q3_K: 256 elems / 110 bytes.
template <int T_MAX>
__global__ void gemv_q3k_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                int64_t rows, int64_t cols, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) return;

    const int64_t nb = cols >> 8;
    const uint8_t* row_ptr = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 110u;
    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    const int sub = lane >> 4;   // 0 for l=0..15, 1 for l=16..31
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 110u;
        const uint8_t hm = __ldg(blk + lane);
        const uint8_t* qs = blk + 32;
        const uint8_t* scales = blk + 96;
        const float d = load_f16_le(blk + 108);
        const int64_t c0 = b << 8;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t qv = __ldg(qs + half * 32 + lane);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int is = half * 8 + j * 2 + sub;
                const float dl = d * static_cast<float>(get_scale_q3k(is, scales));
                const uint8_t m = static_cast<uint8_t>(1u << (half * 4 + j));
                const int q2 = static_cast<int>((qv >> (2 * j)) & 3u) - ((hm & m) ? 0 : 4);
                const float wf = dl * static_cast<float>(q2);
                const int64_t idx = c0 + half * 128 + j * 32 + lane;
                if constexpr (T_MAX == 1) {
                    acc[0] = fmaf(wf, __ldg(x + idx), acc[0]);
                } else {
                    for (int t = 0; t < T; ++t) {
                        acc[t] = fmaf(wf, __ldg(x + static_cast<size_t>(t) * static_cast<size_t>(cols) + idx), acc[t]);
                    }
                }
            }
        }
    }
    warp_reduce_store<T_MAX>(acc, T, static_cast<int>(row), rows, y);
}

// Q2_K: 256 elems / 84 bytes.
template <int T_MAX>
__global__ void gemv_q2k_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                int64_t rows, int64_t cols, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) return;

    const int64_t nb = cols >> 8;
    const uint8_t* row_ptr = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 84u;
    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    const int sub = lane >> 4;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 84u;
        const uint8_t* scales = blk;
        const uint8_t* qs = blk + 16;
        const float d = load_f16_le(blk + 80);
        const float dmin = load_f16_le(blk + 82);
        const int64_t c0 = b << 8;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t qv = __ldg(qs + half * 32 + lane);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t sc = __ldg(scales + half * 8 + j * 2 + sub);
                const float dl = d * static_cast<float>(sc & 0x0Fu);
                const float ml = dmin * static_cast<float>(sc >> 4);
                const float wf = dl * static_cast<float>((qv >> (2 * j)) & 3u) - ml;
                const int64_t idx = c0 + half * 128 + j * 32 + lane;
                if constexpr (T_MAX == 1) {
                    acc[0] = fmaf(wf, __ldg(x + idx), acc[0]);
                } else {
                    for (int t = 0; t < T; ++t) {
                        acc[t] = fmaf(wf, __ldg(x + static_cast<size_t>(t) * static_cast<size_t>(cols) + idx), acc[t]);
                    }
                }
            }
        }
    }
    warp_reduce_store<T_MAX>(acc, T, static_cast<int>(row), rows, y);
}

// IQ4_XS: 256 elems / 136 bytes. 32 lanes -> lane = (ib_low << 4) | j (2 sub-blocks per pass, 4 passes).
template <int T_MAX>
__global__ void gemv_iq4xs_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                  int64_t rows, int64_t cols, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) return;

    const int64_t nb = cols >> 8;
    const uint8_t* row_ptr = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 136u;
    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    const int sub = lane >> 4;     // 0 or 1
    const int j = lane & 15;       // 0..15
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 136u;
        const float d = load_f16_le(blk + 0);
        const uint16_t scales_h = static_cast<uint16_t>(__ldg(blk + 2)) | (static_cast<uint16_t>(__ldg(blk + 3)) << 8);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        const int64_t c0 = b << 8;

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int ib = p * 2 + sub;
            const int ls = static_cast<int>((__ldg(scales_l + (ib >> 1)) >> (4 * (ib & 1))) & 0x0Fu) |
                           (static_cast<int>((scales_h >> (2 * ib)) & 3u) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t qv = __ldg(qs + ib * 16 + j);
            const float w0 = dl * static_cast<float>(kIq4nlValsDev[qv & 0x0Fu]);
            const float w1 = dl * static_cast<float>(kIq4nlValsDev[qv >> 4]);
            const int64_t base = c0 + ib * 32 + j;
            if constexpr (T_MAX == 1) {
                acc[0] = fmaf(w0, __ldg(x + base + 0), acc[0]);
                acc[0] = fmaf(w1, __ldg(x + base + 16), acc[0]);
            } else {
                for (int t = 0; t < T; ++t) {
                    const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(cols);
                    acc[t] = fmaf(w0, __ldg(xt + base + 0), acc[t]);
                    acc[t] = fmaf(w1, __ldg(xt + base + 16), acc[t]);
                }
            }
        }
    }
    warp_reduce_store<T_MAX>(acc, T, static_cast<int>(row), rows, y);
}

// Generic 32-elem block GEMV for IQ4_NL (20), Q4_0 (2), Q4_1 (3), Q5_0 (6), Q5_1 (7), Q8_0 (8).
template <int T_MAX, uint32_t TYPE>
__global__ void gemv_blk32_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                  int64_t rows, int64_t cols, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) return;

    constexpr size_t kBlkBytes = (TYPE == 20 || TYPE == 2) ? 18u
                               : (TYPE == 3)               ? 20u
                               : (TYPE == 6)               ? 22u
                               : (TYPE == 7)               ? 24u
                                                           : 34u;
    const int64_t nb = cols >> 5;
    const uint8_t* row_ptr = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * kBlkBytes;
    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * kBlkBytes;
        float wf = 0.0f;
        if constexpr (TYPE == 8) {
            const float d = load_f16_le(blk);
            wf = d * static_cast<float>(__ldg(reinterpret_cast<const int8_t*>(blk + 2) + lane));
        } else {
            const int hi = lane >> 4;
            const int j = lane & 15;
            if constexpr (TYPE == 20) {
                const float d = load_f16_le(blk);
                const uint8_t qv = __ldg(blk + 2 + j);
                wf = d * static_cast<float>(kIq4nlValsDev[hi ? (qv >> 4) : (qv & 0x0Fu)]);
            } else if constexpr (TYPE == 2) {
                const float d = load_f16_le(blk);
                const uint8_t qv = __ldg(blk + 2 + j);
                wf = d * static_cast<float>(static_cast<int>(hi ? (qv >> 4) : (qv & 0x0Fu)) - 8);
            } else if constexpr (TYPE == 3) {
                const float d = load_f16_le(blk);
                const float m = load_f16_le(blk + 2);
                const uint8_t qv = __ldg(blk + 4 + j);
                wf = d * static_cast<float>(hi ? (qv >> 4) : (qv & 0x0Fu)) + m;
            } else if constexpr (TYPE == 6) {
                const float d = load_f16_le(blk);
                const uint32_t qh = static_cast<uint32_t>(__ldg(blk + 2)) | (static_cast<uint32_t>(__ldg(blk + 3)) << 8) |
                                    (static_cast<uint32_t>(__ldg(blk + 4)) << 16) | (static_cast<uint32_t>(__ldg(blk + 5)) << 24);
                const uint8_t qv = __ldg(blk + 6 + j);
                const int nib = hi ? (qv >> 4) : (qv & 0x0Fu);
                const int hb = ((qh >> lane) & 1u) << 4;
                wf = d * static_cast<float>((nib | hb) - 16);
            } else if constexpr (TYPE == 7) {
                const float d = load_f16_le(blk);
                const float m = load_f16_le(blk + 2);
                const uint32_t qh = static_cast<uint32_t>(__ldg(blk + 4)) | (static_cast<uint32_t>(__ldg(blk + 5)) << 8) |
                                    (static_cast<uint32_t>(__ldg(blk + 6)) << 16) | (static_cast<uint32_t>(__ldg(blk + 7)) << 24);
                const uint8_t qv = __ldg(blk + 8 + j);
                const int nib = hi ? (qv >> 4) : (qv & 0x0Fu);
                const int hb = ((qh >> lane) & 1u) << 4;
                wf = d * static_cast<float>(nib | hb) + m;
            }
        }
        const int64_t idx = (b << 5) + lane;
        if constexpr (T_MAX == 1) {
            acc[0] = fmaf(wf, __ldg(x + idx), acc[0]);
        } else {
            for (int t = 0; t < T; ++t) {
                acc[t] = fmaf(wf, __ldg(x + static_cast<size_t>(t) * static_cast<size_t>(cols) + idx), acc[t]);
            }
        }
    }
    warp_reduce_store<T_MAX>(acc, T, static_cast<int>(row), rows, y);
}

template <int T_MAX>
int dispatch_decode_gemv(uint32_t ggml_type, const uint8_t* w_u8, const float* x_dev, float* y_dev,
                         int64_t rows, int64_t cols, int32_t n_tokens, cudaStream_t stream) {
    const unsigned grid = static_cast<unsigned>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
    constexpr unsigned threads = kWarpsPerBlock * 32;
    switch (ggml_type) {
    case 14: gemv_q6k_kernel<T_MAX><<<grid, threads, 0, stream>>>(w_u8, x_dev, y_dev, rows, cols, n_tokens); break;
    case 13: gemv_q5k_kernel<T_MAX><<<grid, threads, 0, stream>>>(w_u8, x_dev, y_dev, rows, cols, n_tokens); break;
    case 12: gemv_q4k_kernel<T_MAX><<<grid, threads, 0, stream>>>(w_u8, x_dev, y_dev, rows, cols, n_tokens); break;
    case 11: gemv_q3k_kernel<T_MAX><<<grid, threads, 0, stream>>>(w_u8, x_dev, y_dev, rows, cols, n_tokens); break;
    case 10: gemv_q2k_kernel<T_MAX><<<grid, threads, 0, stream>>>(w_u8, x_dev, y_dev, rows, cols, n_tokens); break;
    case 23: gemv_iq4xs_kernel<T_MAX><<<grid, threads, 0, stream>>>(w_u8, x_dev, y_dev, rows, cols, n_tokens); break;
    case 20: gemv_blk32_kernel<T_MAX, 20><<<grid, threads, 0, stream>>>(w_u8, x_dev, y_dev, rows, cols, n_tokens); break;
    case 2:  gemv_blk32_kernel<T_MAX, 2><<<grid, threads, 0, stream>>>(w_u8, x_dev, y_dev, rows, cols, n_tokens); break;
    case 3:  gemv_blk32_kernel<T_MAX, 3><<<grid, threads, 0, stream>>>(w_u8, x_dev, y_dev, rows, cols, n_tokens); break;
    case 6:  gemv_blk32_kernel<T_MAX, 6><<<grid, threads, 0, stream>>>(w_u8, x_dev, y_dev, rows, cols, n_tokens); break;
    case 7:  gemv_blk32_kernel<T_MAX, 7><<<grid, threads, 0, stream>>>(w_u8, x_dev, y_dev, rows, cols, n_tokens); break;
    case 8:  gemv_blk32_kernel<T_MAX, 8><<<grid, threads, 0, stream>>>(w_u8, x_dev, y_dev, rows, cols, n_tokens); break;
    default: return 3;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

// ================================================================
// Prefill tiled GPU dequant-to-BF16 kernels (feeds Blackwell BF16 Tensor Core cuBLAS GEMM)
// ================================================================

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t i4 = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4u;
    const bool aligned = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u);
    if (aligned && i4 + 3u < n) {
        const float4 v = *reinterpret_cast<const float4*>(src + i4);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&b0);
        out.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(dst + i4) = out;
    } else {
        for (size_t i = i4; i < n && i < i4 + 4u; ++i) dst[i] = __float2bfloat16_rn(src[i]);
    }
}

__global__ void dequant_q6k_bf16_kernel(const uint8_t* __restrict__ w, __nv_bfloat16* __restrict__ dst,
                                        int64_t n_blocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const uint8_t* blk = w + static_cast<size_t>(b) * 210u;
    const int half = lane >> 4;
    const int g = lane & 15;
    const int is = g >> 3;
    const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
    const int8_t* sch = reinterpret_cast<const int8_t*>(blk + 192 + half * 8 + is);
    const float s0 = d * static_cast<float>(__ldg(sch + 0));
    const float s1 = d * static_cast<float>(__ldg(sch + 2));
    const float s2 = d * static_cast<float>(__ldg(sch + 4));
    const float s3 = d * static_cast<float>(__ldg(sch + 6));
    const uint16_t ql0 = __ldg(reinterpret_cast<const uint16_t*>(blk + half * 64 + g * 2));
    const uint16_t ql1 = __ldg(reinterpret_cast<const uint16_t*>(blk + half * 64 + 32 + g * 2));
    const uint16_t qhv = __ldg(reinterpret_cast<const uint16_t*>(blk + 128 + half * 32 + g * 2));
    const uint32_t ql0_a = ql0 & 0xFFu, ql0_b = ql0 >> 8;
    const uint32_t ql1_a = ql1 & 0xFFu, ql1_b = ql1 >> 8;
    const uint32_t qh_a = qhv & 0xFFu, qh_b = qhv >> 8;
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(dst + static_cast<size_t>(b) * 256u + half * 128 + g * 2);
    out2[ 0] = __floats2bfloat162_rn(s0 * (static_cast<int>((ql0_a & 0x0Fu) | (((qh_a >> 0) & 3u) << 4)) - 32),
                                     s0 * (static_cast<int>((ql0_b & 0x0Fu) | (((qh_b >> 0) & 3u) << 4)) - 32));
    out2[16] = __floats2bfloat162_rn(s1 * (static_cast<int>((ql1_a & 0x0Fu) | (((qh_a >> 2) & 3u) << 4)) - 32),
                                     s1 * (static_cast<int>((ql1_b & 0x0Fu) | (((qh_b >> 2) & 3u) << 4)) - 32));
    out2[32] = __floats2bfloat162_rn(s2 * (static_cast<int>((ql0_a >> 4) | (((qh_a >> 4) & 3u) << 4)) - 32),
                                     s2 * (static_cast<int>((ql0_b >> 4) | (((qh_b >> 4) & 3u) << 4)) - 32));
    out2[48] = __floats2bfloat162_rn(s3 * (static_cast<int>((ql1_a >> 4) | (((qh_a >> 6) & 3u) << 4)) - 32),
                                     s3 * (static_cast<int>((ql1_b >> 4) | (((qh_b >> 6) & 3u) << 4)) - 32));
}

__global__ void dequant_q5k_bf16_kernel(const uint8_t* __restrict__ w, __nv_bfloat16* __restrict__ dst,
                                        int64_t n_blocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const uint32_t* blk32 = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(b) * 176u);
    const int j = lane >> 3;
    const int g = lane & 7;
    const uint32_t dm = __ldg(blk32 + 0);
    const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
    const uint32_t scw0 = __ldg(blk32 + 1), scw1 = __ldg(blk32 + 2), scw2 = __ldg(blk32 + 3);
    uint8_t sc0, m0, sc1, m1;
    get_scale_min_k4_u32(2 * j + 0, scw0, scw1, scw2, sc0, m0);
    get_scale_min_k4_u32(2 * j + 1, scw0, scw1, scw2, sc1, m1);
    const float d0 = d * static_cast<float>(sc0), mn0 = dmin * static_cast<float>(m0);
    const float d1 = d * static_cast<float>(sc1), mn1 = dmin * static_cast<float>(m1);
    const uint32_t qh4 = __ldg(blk32 + 4 + g);
    const uint32_t q4 = __ldg(blk32 + 12 + lane);
    const uint32_t mask0 = 1u << (2 * j + 0), mask1 = 1u << (2 * j + 1);
    const uint32_t qv0 = (q4 >> 0) & 0xFFu, qv1 = (q4 >> 8) & 0xFFu, qv2 = (q4 >> 16) & 0xFFu, qv3 = (q4 >> 24) & 0xFFu;
    const uint32_t hb0 = (qh4 >> 0) & 0xFFu, hb1 = (qh4 >> 8) & 0xFFu, hb2 = (qh4 >> 16) & 0xFFu, hb3 = (qh4 >> 24) & 0xFFu;
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(dst + static_cast<size_t>(b) * 256u + j * 64 + g * 4);
    out2[ 0] = __floats2bfloat162_rn(d0 * static_cast<float>((qv0 & 0x0Fu) + ((hb0 & mask0) ? 16u : 0u)) - mn0,
                                     d0 * static_cast<float>((qv1 & 0x0Fu) + ((hb1 & mask0) ? 16u : 0u)) - mn0);
    out2[ 1] = __floats2bfloat162_rn(d0 * static_cast<float>((qv2 & 0x0Fu) + ((hb2 & mask0) ? 16u : 0u)) - mn0,
                                     d0 * static_cast<float>((qv3 & 0x0Fu) + ((hb3 & mask0) ? 16u : 0u)) - mn0);
    out2[16] = __floats2bfloat162_rn(d1 * static_cast<float>((qv0 >> 4) + ((hb0 & mask1) ? 16u : 0u)) - mn1,
                                     d1 * static_cast<float>((qv1 >> 4) + ((hb1 & mask1) ? 16u : 0u)) - mn1);
    out2[17] = __floats2bfloat162_rn(d1 * static_cast<float>((qv2 >> 4) + ((hb2 & mask1) ? 16u : 0u)) - mn1,
                                     d1 * static_cast<float>((qv3 >> 4) + ((hb3 & mask1) ? 16u : 0u)) - mn1);
}

__global__ void dequant_q4k_bf16_kernel(const uint8_t* __restrict__ w, __nv_bfloat16* __restrict__ dst,
                                        int64_t n_blocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const uint32_t* blk32 = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(b) * 144u);
    const int j = lane >> 3;
    const int g = lane & 7;
    const uint32_t dm = __ldg(blk32 + 0);
    const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
    const uint32_t scw0 = __ldg(blk32 + 1), scw1 = __ldg(blk32 + 2), scw2 = __ldg(blk32 + 3);
    uint8_t sc0, m0, sc1, m1;
    get_scale_min_k4_u32(2 * j + 0, scw0, scw1, scw2, sc0, m0);
    get_scale_min_k4_u32(2 * j + 1, scw0, scw1, scw2, sc1, m1);
    const float d0 = d * static_cast<float>(sc0), mn0 = dmin * static_cast<float>(m0);
    const float d1 = d * static_cast<float>(sc1), mn1 = dmin * static_cast<float>(m1);
    const uint32_t q4 = __ldg(blk32 + 4 + lane);
    const uint32_t qv0 = (q4 >> 0) & 0xFFu, qv1 = (q4 >> 8) & 0xFFu, qv2 = (q4 >> 16) & 0xFFu, qv3 = (q4 >> 24) & 0xFFu;
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(dst + static_cast<size_t>(b) * 256u + j * 64 + g * 4);
    out2[ 0] = __floats2bfloat162_rn(d0 * static_cast<float>(qv0 & 0x0Fu) - mn0, d0 * static_cast<float>(qv1 & 0x0Fu) - mn0);
    out2[ 1] = __floats2bfloat162_rn(d0 * static_cast<float>(qv2 & 0x0Fu) - mn0, d0 * static_cast<float>(qv3 & 0x0Fu) - mn0);
    out2[16] = __floats2bfloat162_rn(d1 * static_cast<float>(qv0 >> 4) - mn1, d1 * static_cast<float>(qv1 >> 4) - mn1);
    out2[17] = __floats2bfloat162_rn(d1 * static_cast<float>(qv2 >> 4) - mn1, d1 * static_cast<float>(qv3 >> 4) - mn1);
}

__global__ void dequant_q3k_bf16_kernel(const uint8_t* __restrict__ w, __nv_bfloat16* __restrict__ dst,
                                        int64_t n_blocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const uint8_t* blk = w + static_cast<size_t>(b) * 110u;
    const uint8_t hm = __ldg(blk + lane);
    const uint8_t* qs = blk + 32;
    const uint8_t* scales = blk + 96;
    const float d = load_f16_le(blk + 108);
    __nv_bfloat16* out = dst + static_cast<size_t>(b) * 256u;
    const int sub = lane >> 4;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint8_t qv = __ldg(qs + half * 32 + lane);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float dl = d * static_cast<float>(get_scale_q3k(half * 8 + j * 2 + sub, scales));
            const uint8_t m = static_cast<uint8_t>(1u << (half * 4 + j));
            const int q2 = static_cast<int>((qv >> (2 * j)) & 3u) - ((hm & m) ? 0 : 4);
            out[half * 128 + j * 32 + lane] = __float2bfloat16(dl * static_cast<float>(q2));
        }
    }
}

__global__ void dequant_q2k_bf16_kernel(const uint8_t* __restrict__ w, __nv_bfloat16* __restrict__ dst,
                                        int64_t n_blocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const uint8_t* blk = w + static_cast<size_t>(b) * 84u;
    const uint8_t* scales = blk;
    const uint8_t* qs = blk + 16;
    const float d = load_f16_le(blk + 80);
    const float dmin = load_f16_le(blk + 82);
    __nv_bfloat16* out = dst + static_cast<size_t>(b) * 256u;
    const int sub = lane >> 4;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint8_t qv = __ldg(qs + half * 32 + lane);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t sc = __ldg(scales + half * 8 + j * 2 + sub);
            out[half * 128 + j * 32 + lane] =
                __float2bfloat16(d * static_cast<float>(sc & 0x0Fu) * static_cast<float>((qv >> (2 * j)) & 3u) -
                                 dmin * static_cast<float>(sc >> 4));
        }
    }
}

__global__ void dequant_iq4xs_bf16_kernel(const uint8_t* __restrict__ w, __nv_bfloat16* __restrict__ dst,
                                          int64_t n_blocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const uint8_t* blk = w + static_cast<size_t>(b) * 136u;
    const float d = load_f16_le(blk + 0);
    const uint16_t scales_h = static_cast<uint16_t>(__ldg(blk + 2)) | (static_cast<uint16_t>(__ldg(blk + 3)) << 8);
    const uint8_t* scales_l = blk + 4;
    const uint8_t* qs = blk + 8;
    __nv_bfloat16* out = dst + static_cast<size_t>(b) * 256u;
    const int sub = lane >> 4;
    const int j = lane & 15;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int ib = p * 2 + sub;
        const int ls = static_cast<int>((__ldg(scales_l + (ib >> 1)) >> (4 * (ib & 1))) & 0x0Fu) |
                       (static_cast<int>((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        const uint8_t qv = __ldg(qs + ib * 16 + j);
        out[ib * 32 + j +  0] = __float2bfloat16(dl * static_cast<float>(kIq4nlValsDev[qv & 0x0Fu]));
        out[ib * 32 + j + 16] = __float2bfloat16(dl * static_cast<float>(kIq4nlValsDev[qv >> 4]));
    }
}

template <uint32_t TYPE>
__global__ void dequant_blk32_bf16_kernel(const uint8_t* __restrict__ w, __nv_bfloat16* __restrict__ dst,
                                          int64_t n_blocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    constexpr size_t kBlkBytes = (TYPE == 20 || TYPE == 2) ? 18u
                               : (TYPE == 3)               ? 20u
                               : (TYPE == 6)               ? 22u
                               : (TYPE == 7)               ? 24u
                                                           : 34u;
    const uint8_t* blk = w + static_cast<size_t>(b) * kBlkBytes;
    float wf = 0.0f;
    if constexpr (TYPE == 8) {
        wf = load_f16_le(blk) * static_cast<float>(reinterpret_cast<const int8_t*>(blk + 2)[lane]);
    } else {
        const int hi = lane >> 4;
        const int j = lane & 15;
        if constexpr (TYPE == 20) {
            const uint8_t qv = blk[2 + j];
            wf = load_f16_le(blk) * static_cast<float>(kIq4nlValsDev[hi ? (qv >> 4) : (qv & 0x0Fu)]);
        } else if constexpr (TYPE == 2) {
            const uint8_t qv = blk[2 + j];
            wf = load_f16_le(blk) * static_cast<float>(static_cast<int>(hi ? (qv >> 4) : (qv & 0x0Fu)) - 8);
        } else if constexpr (TYPE == 3) {
            const uint8_t qv = blk[4 + j];
            wf = load_f16_le(blk) * static_cast<float>(hi ? (qv >> 4) : (qv & 0x0Fu)) + load_f16_le(blk + 2);
        } else if constexpr (TYPE == 6) {
            const uint32_t qh = static_cast<uint32_t>(blk[2]) | (static_cast<uint32_t>(blk[3]) << 8) |
                                (static_cast<uint32_t>(blk[4]) << 16) | (static_cast<uint32_t>(blk[5]) << 24);
            const uint8_t qv = blk[6 + j];
            const int nib = hi ? (qv >> 4) : (qv & 0x0Fu);
            const int hb = ((qh >> lane) & 1u) << 4;
            wf = load_f16_le(blk) * static_cast<float>((nib | hb) - 16);
        } else if constexpr (TYPE == 7) {
            const uint32_t qh = static_cast<uint32_t>(blk[4]) | (static_cast<uint32_t>(blk[5]) << 8) |
                                (static_cast<uint32_t>(blk[6]) << 16) | (static_cast<uint32_t>(blk[7]) << 24);
            const uint8_t qv = blk[8 + j];
            const int nib = hi ? (qv >> 4) : (qv & 0x0Fu);
            const int hb = ((qh >> lane) & 1u) << 4;
            wf = load_f16_le(blk) * static_cast<float>(nib | hb) + load_f16_le(blk + 2);
        }
    }
    dst[static_cast<size_t>(b) * 32u + lane] = __float2bfloat16(wf);
}

__global__ void dequant_f16_bf16_kernel(const uint16_t* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(__half2float(__ushort_as_half(src[i])));
}

bool row_bytes_of(uint32_t type, int64_t cols, size_t& out) {
    switch (type) {
    case 0: out = static_cast<size_t>(cols) * 4u; return true;
    case 1: case 30: out = static_cast<size_t>(cols) * 2u; return true;
    case 2: case 20: if (cols % 32) return false; out = static_cast<size_t>(cols / 32) * 18u; return true;
    case 3: if (cols % 32) return false; out = static_cast<size_t>(cols / 32) * 20u; return true;
    case 6: if (cols % 32) return false; out = static_cast<size_t>(cols / 32) * 22u; return true;
    case 7: if (cols % 32) return false; out = static_cast<size_t>(cols / 32) * 24u; return true;
    case 8: if (cols % 32) return false; out = static_cast<size_t>(cols / 32) * 34u; return true;
    case 10: if (cols % 256) return false; out = static_cast<size_t>(cols / 256) * 84u; return true;
    case 11: if (cols % 256) return false; out = static_cast<size_t>(cols / 256) * 110u; return true;
    case 12: if (cols % 256) return false; out = static_cast<size_t>(cols / 256) * 144u; return true;
    case 13: if (cols % 256) return false; out = static_cast<size_t>(cols / 256) * 176u; return true;
    case 14: if (cols % 256) return false; out = static_cast<size_t>(cols / 256) * 210u; return true;
    case 23: if (cols % 256) return false; out = static_cast<size_t>(cols / 256) * 136u; return true;
    default: return false;
    }
}

int launch_dequant_bf16(uint32_t type, const uint8_t* w_tile, __nv_bfloat16* dst, int64_t tile_rows, int64_t cols,
                        cudaStream_t stream) {
    const int64_t elems = tile_rows * cols;
    constexpr unsigned kThreads = kWarpsPerBlock * 32;
    const unsigned grid256 = static_cast<unsigned>(((elems >> 8) + kWarpsPerBlock - 1) / kWarpsPerBlock);
    const unsigned grid32 = static_cast<unsigned>(((elems >> 5) + kWarpsPerBlock - 1) / kWarpsPerBlock);
    switch (type) {
    case 14: dequant_q6k_bf16_kernel<<<grid256, kThreads, 0, stream>>>(w_tile, dst, elems >> 8); break;
    case 13: dequant_q5k_bf16_kernel<<<grid256, kThreads, 0, stream>>>(w_tile, dst, elems >> 8); break;
    case 12: dequant_q4k_bf16_kernel<<<grid256, kThreads, 0, stream>>>(w_tile, dst, elems >> 8); break;
    case 11: dequant_q3k_bf16_kernel<<<grid256, kThreads, 0, stream>>>(w_tile, dst, elems >> 8); break;
    case 10: dequant_q2k_bf16_kernel<<<grid256, kThreads, 0, stream>>>(w_tile, dst, elems >> 8); break;
    case 23: dequant_iq4xs_bf16_kernel<<<grid256, kThreads, 0, stream>>>(w_tile, dst, elems >> 8); break;
    case 20: dequant_blk32_bf16_kernel<20><<<grid32, kThreads, 0, stream>>>(w_tile, dst, elems >> 5); break;
    case 2:  dequant_blk32_bf16_kernel<2><<<grid32, kThreads, 0, stream>>>(w_tile, dst, elems >> 5); break;
    case 3:  dequant_blk32_bf16_kernel<3><<<grid32, kThreads, 0, stream>>>(w_tile, dst, elems >> 5); break;
    case 6:  dequant_blk32_bf16_kernel<6><<<grid32, kThreads, 0, stream>>>(w_tile, dst, elems >> 5); break;
    case 7:  dequant_blk32_bf16_kernel<7><<<grid32, kThreads, 0, stream>>>(w_tile, dst, elems >> 5); break;
    case 8:  dequant_blk32_bf16_kernel<8><<<grid32, kThreads, 0, stream>>>(w_tile, dst, elems >> 5); break;
    case 1:  dequant_f16_bf16_kernel<<<static_cast<unsigned>((elems + 255) / 256), 256, 0, stream>>>(
                 reinterpret_cast<const uint16_t*>(w_tile), dst, static_cast<size_t>(elems)); break;
    case 0:  f32_to_bf16_kernel<<<static_cast<unsigned>(((elems + 3) / 4 + 255) / 256), 256, 0, stream>>>(
                 reinterpret_cast<const float*>(w_tile), dst, static_cast<size_t>(elems)); break;
    case 30:
        if (cudaMemcpyAsync(dst, w_tile, static_cast<size_t>(elems) * 2u, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
            return 2;
        break;
    default: return 1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

}  // namespace

struct Context {
    cublasHandle_t cublas = nullptr;
    void* cublas_ws = nullptr;
    size_t cublas_ws_bytes = 0;
};

Context* create_context() { return new Context(); }

void destroy_context(Context* ctx) {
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

size_t workspace_bytes(int32_t max_tokens, int64_t max_cols) {
    const int64_t c = std::max<int64_t>(max_cols, 4096);
    const int64_t t = std::min<int64_t>(std::max<int64_t>(max_tokens, 1), kPrefillTileTokens);
    const size_t w_tile = std::min<size_t>(
        kPrefillWeightTileMaxBytes,
        static_cast<size_t>(kPrefillTileRows) * static_cast<size_t>(c) * sizeof(__nv_bfloat16));
    const size_t x_tile = std::min<size_t>(
        kPrefillActTileMaxBytes,
        static_cast<size_t>(t) * static_cast<size_t>(c) * sizeof(__nv_bfloat16));
    // Keep total workspace <= 120 MiB so dense::ensure_chunk retains full 4096-token chunks on 24 GiB cards.
    const size_t mono = static_cast<size_t>(std::max<int32_t>(max_tokens, 0)) * 64u;
    return kCublasWsBytes + ((w_tile + 255u) & ~255u) + ((x_tile + 255u) & ~255u) + ((mono + 255u) & ~255u) + 4096u;
}

int warmup(Context* ctx, cudaStream_t stream) {
    if (ctx == nullptr) return 1;
    if (ctx->cublas == nullptr) {
        if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) return 2;
        cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH);
    }
    if (stream != nullptr) cublasSetStream(ctx->cublas, stream);
    return 0;
}

bool type_supported(uint32_t t) {
    switch (t) {
    case 0: case 1: case 2: case 3: case 6: case 7: case 8:
    case 10: case 11: case 12: case 13: case 14: case 20: case 23: case 30:
        return true;
    default:
        return false;
    }
}

int linear_f32(Context* ctx, uint32_t ggml_type, const void* w_dev, int64_t rows, int64_t cols,
               const float* x_dev, float* y_dev, int32_t n_tokens, void* workspace, size_t workspace_sz,
               cudaStream_t stream) {
    if (w_dev == nullptr || x_dev == nullptr || y_dev == nullptr || rows <= 0 || cols <= 0 || n_tokens <= 0)
        return 1;
    size_t row_bytes = 0;
    if (!row_bytes_of(ggml_type, cols, row_bytes)) return 2;

    const auto* w_u8 = static_cast<const uint8_t*>(w_dev);

    // Fast Regime 1: Decode & DFlash2 Verify GEMV (1 <= T <= 32) — warp-per-row fused dequant + FP32 FMA.
    // Width-invariant vs T=1 (bit-exact!), zero cuBLAS calls, 100% CUDA-graph safe.
    if (n_tokens <= kVerifyMaxT && ggml_type != 0 && ggml_type != 1 && ggml_type != 30) {
        if (n_tokens == 1) return dispatch_decode_gemv<1>(ggml_type, w_u8, x_dev, y_dev, rows, cols, 1, stream);
        if (n_tokens <= 4) return dispatch_decode_gemv<4>(ggml_type, w_u8, x_dev, y_dev, rows, cols, n_tokens, stream);
        if (n_tokens <= 8) return dispatch_decode_gemv<8>(ggml_type, w_u8, x_dev, y_dev, rows, cols, n_tokens, stream);
        if (n_tokens <= kDecodeMaxT)
            return dispatch_decode_gemv<kDecodeMaxT>(ggml_type, w_u8, x_dev, y_dev, rows, cols, n_tokens, stream);
        // 17 <= T <= 32 (wide speculative verify): two fused <=16 passes (avoids 120 GB BF16 dequant cliff).
        for (int32_t t0 = 0; t0 < n_tokens; t0 += kDecodeMaxT) {
            const int32_t tc = std::min<int32_t>(kDecodeMaxT, n_tokens - t0);
            const float* xs = x_dev + static_cast<size_t>(t0) * static_cast<size_t>(cols);
            float* ys = y_dev + static_cast<size_t>(t0) * static_cast<size_t>(rows);
            const int rc = (tc == 1)  ? dispatch_decode_gemv<1>(ggml_type, w_u8, xs, ys, rows, cols, 1, stream)
                         : (tc <= 4)  ? dispatch_decode_gemv<4>(ggml_type, w_u8, xs, ys, rows, cols, tc, stream)
                         : (tc <= 8)  ? dispatch_decode_gemv<8>(ggml_type, w_u8, xs, ys, rows, cols, tc, stream)
                                      : dispatch_decode_gemv<kDecodeMaxT>(ggml_type, w_u8, xs, ys, rows, cols, tc, stream);
            if (rc != 0) return rc;
        }
        return 0;
    }

    // Fast Regime 2: Prefill / Dense GEMM (T > 32 or FP16/BF16/F32) — single-pass GPU dequant -> BF16 + cuBLAS TC.
    if (ctx == nullptr || ctx->cublas == nullptr || workspace == nullptr) return 5;
    uint8_t* ws = static_cast<uint8_t*>(workspace);
    const size_t cb_ws = std::min(kCublasWsBytes, workspace_sz / 2u);
    if (ctx->cublas_ws != ws || ctx->cublas_ws_bytes != cb_ws) {
        if (cublasSetWorkspace(ctx->cublas, ws, cb_ws) != CUBLAS_STATUS_SUCCESS) return 5;
        ctx->cublas_ws = ws;
        ctx->cublas_ws_bytes = cb_ws;
    }
    if (cublasSetStream(ctx->cublas, stream) != CUBLAS_STATUS_SUCCESS) return 5;

    const size_t rem_ws = workspace_sz > cb_ws ? (workspace_sz - cb_ws) : 0u;
    const size_t row_bf16_bytes = static_cast<size_t>(cols) * sizeof(__nv_bfloat16);
    if (rem_ws < row_bf16_bytes * 2u + 512u) return 6;

    // Give x_bf16 enough budget to convert all n_tokens once when cols <= ~7K (52 MiB for 4096x6656),
    // leaving >= 48 MiB for fat w_bf16 tiles (>= 2048 rows -> ~98.5 TFLOPS on sm_120).
    // Even when t_tile < n_tokens (e.g. down_proj cols=19968), r0 is the OUTER loop so every weight tile is
    // dequantized ONLY ONCE per 4096-token chunk!
    const size_t full_x_need = (static_cast<size_t>(n_tokens) * row_bf16_bytes + 255u) & ~255u;
    const size_t min_w_budget = std::min<size_t>(kPrefillWeightTileMaxBytes, rem_ws / 2u);
    size_t x_budget = std::min<size_t>(full_x_need, rem_ws - min_w_budget);
    if (x_budget < row_bf16_bytes) x_budget = row_bf16_bytes;
    int32_t t_tile = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(n_tokens), x_budget / row_bf16_bytes));
    if (t_tile < 1) t_tile = 1;
    const size_t x_aligned = (static_cast<size_t>(t_tile) * row_bf16_bytes + 255u) & ~255u;
    if (cb_ws + x_aligned + row_bf16_bytes > workspace_sz) return 6;

    __nv_bfloat16* x_bf16 = reinterpret_cast<__nv_bfloat16*>(ws + cb_ws);
    __nv_bfloat16* w_bf16 = reinterpret_cast<__nv_bfloat16*>(ws + cb_ws + x_aligned);
    const size_t w_avail_bytes = workspace_sz - (cb_ws + x_aligned);
    const int64_t raw_tile_rows = static_cast<int64_t>(w_avail_bytes / row_bf16_bytes);
    // Align tile row stride to 128 so y_dev + r0 and r_cnt always qualify for Blackwell 128-bit align8 Tensor Core GEMM.
    const int64_t max_tile_rows = raw_tile_rows >= 128 ? (raw_tile_rows & ~127ll) : std::max<int64_t>(1, raw_tile_rows);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const bool pre_x_all = (t_tile >= n_tokens);
    if (pre_x_all) {
        const size_t x_elems = static_cast<size_t>(n_tokens) * static_cast<size_t>(cols);
        f32_to_bf16_kernel<<<static_cast<unsigned>(((x_elems + 3u) / 4u + 255u) / 256u), 256, 0, stream>>>(
            x_dev, x_bf16, x_elems);
    }
    for (int64_t r0 = 0; r0 < rows; r0 += max_tile_rows) {
        const int64_t r_cnt = std::min<int64_t>(max_tile_rows, rows - r0);
        const uint8_t* w_slice = w_u8 + static_cast<size_t>(r0) * row_bytes;
        const int dq_rc = launch_dequant_bf16(ggml_type, w_slice, w_bf16, r_cnt, cols, stream);
        if (dq_rc != 0) return 10 + dq_rc;
        for (int32_t t0 = 0; t0 < n_tokens; t0 += t_tile) {
            const int32_t t_cnt = std::min<int32_t>(t_tile, n_tokens - t0);
            if (!pre_x_all) {
                const size_t x_elems = static_cast<size_t>(t_cnt) * static_cast<size_t>(cols);
                f32_to_bf16_kernel<<<static_cast<unsigned>(((x_elems + 3u) / 4u + 255u) / 256u), 256, 0, stream>>>(
                    x_dev + static_cast<size_t>(t0) * static_cast<size_t>(cols), x_bf16, x_elems);
            }
            const __nv_bfloat16* x_ptr = pre_x_all
                ? (x_bf16 + static_cast<size_t>(t0) * static_cast<size_t>(cols))
                : x_bf16;
            const cublasStatus_t st = cublasGemmEx(
                ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(r_cnt), static_cast<int>(t_cnt), static_cast<int>(cols),
                &alpha,
                w_bf16, CUDA_R_16BF, static_cast<int>(cols),
                x_ptr, CUDA_R_16BF, static_cast<int>(cols),
                &beta,
                y_dev + static_cast<size_t>(t0) * static_cast<size_t>(rows) + r0, CUDA_R_32F, static_cast<int>(rows),
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) return 20;
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 21;
}

bool dequant_matrix_cpu(uint32_t ggml_type, const uint8_t* src, size_t src_bytes, int64_t rows, int64_t cols,
                        float* dst) {
    if (src == nullptr || dst == nullptr || rows <= 0 || cols <= 0) return false;
    size_t row_bytes = 0;
    if (!row_bytes_of(ggml_type, cols, row_bytes)) return false;
    if (src_bytes != static_cast<size_t>(rows) * row_bytes) return false;

    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* rp = src + static_cast<size_t>(r) * row_bytes;
        float* out = dst + static_cast<size_t>(r) * static_cast<size_t>(cols);
        switch (ggml_type) {
        case 0:
            std::memcpy(out, rp, static_cast<size_t>(cols) * 4u);
            break;
        case 1:
            for (int64_t c = 0; c < cols; ++c) out[c] = load_f16_le(rp + c * 2);
            break;
        case 30:
            for (int64_t c = 0; c < cols; ++c) out[c] = load_bf16_le(rp + c * 2);
            break;
        case 8:
            for (int64_t b = 0; b < cols / 32; ++b) {
                const uint8_t* blk = rp + b * 34;
                const float d = load_f16_le(blk);
                const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
                for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * static_cast<float>(q[j]);
            }
            break;
        case 2:
            for (int64_t b = 0; b < cols / 32; ++b) {
                const uint8_t* blk = rp + b * 18;
                const float d = load_f16_le(blk);
                for (int j = 0; j < 16; ++j) {
                    out[b * 32 + j + 0] = d * static_cast<float>(static_cast<int>(blk[2 + j] & 0x0Fu) - 8);
                    out[b * 32 + j + 16] = d * static_cast<float>(static_cast<int>(blk[2 + j] >> 4) - 8);
                }
            }
            break;
        case 3:
            for (int64_t b = 0; b < cols / 32; ++b) {
                const uint8_t* blk = rp + b * 20;
                const float d = load_f16_le(blk), m = load_f16_le(blk + 2);
                for (int j = 0; j < 16; ++j) {
                    out[b * 32 + j + 0] = d * static_cast<float>(blk[4 + j] & 0x0Fu) + m;
                    out[b * 32 + j + 16] = d * static_cast<float>(blk[4 + j] >> 4) + m;
                }
            }
            break;
        case 6:
            for (int64_t b = 0; b < cols / 32; ++b) {
                const uint8_t* blk = rp + b * 22;
                const float d = load_f16_le(blk);
                const uint32_t qh = static_cast<uint32_t>(blk[2]) | (static_cast<uint32_t>(blk[3]) << 8) |
                                    (static_cast<uint32_t>(blk[4]) << 16) | (static_cast<uint32_t>(blk[5]) << 24);
                for (int j = 0; j < 16; ++j) {
                    const int lo = static_cast<int>(blk[6 + j] & 0x0Fu) | (static_cast<int>((qh >> j) & 1u) << 4);
                    const int hi = static_cast<int>(blk[6 + j] >> 4) | (static_cast<int>((qh >> (j + 16)) & 1u) << 4);
                    out[b * 32 + j + 0] = d * static_cast<float>(lo - 16);
                    out[b * 32 + j + 16] = d * static_cast<float>(hi - 16);
                }
            }
            break;
        case 7:
            for (int64_t b = 0; b < cols / 32; ++b) {
                const uint8_t* blk = rp + b * 24;
                const float d = load_f16_le(blk), m = load_f16_le(blk + 2);
                const uint32_t qh = static_cast<uint32_t>(blk[4]) | (static_cast<uint32_t>(blk[5]) << 8) |
                                    (static_cast<uint32_t>(blk[6]) << 16) | (static_cast<uint32_t>(blk[7]) << 24);
                for (int j = 0; j < 16; ++j) {
                    const int lo = static_cast<int>(blk[8 + j] & 0x0Fu) | (static_cast<int>((qh >> j) & 1u) << 4);
                    const int hi = static_cast<int>(blk[8 + j] >> 4) | (static_cast<int>((qh >> (j + 16)) & 1u) << 4);
                    out[b * 32 + j + 0] = d * static_cast<float>(lo) + m;
                    out[b * 32 + j + 16] = d * static_cast<float>(hi) + m;
                }
            }
            break;
        case 20:
            for (int64_t b = 0; b < cols / 32; ++b) {
                const uint8_t* blk = rp + b * 18;
                const float d = load_f16_le(blk);
                for (int j = 0; j < 16; ++j) {
                    out[b * 32 + j + 0] = d * static_cast<float>(kIq4nlValsHost[blk[2 + j] & 0x0Fu]);
                    out[b * 32 + j + 16] = d * static_cast<float>(kIq4nlValsHost[blk[2 + j] >> 4]);
                }
            }
            break;
        case 23:
            for (int64_t b = 0; b < cols / 256; ++b) {
                const uint8_t* blk = rp + b * 136;
                const float d = load_f16_le(blk);
                const uint16_t sh = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
                const uint8_t* sl = blk + 4;
                const uint8_t* qs = blk + 8;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = static_cast<int>((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                   (static_cast<int>((sh >> (2 * ib)) & 3u) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        out[b * 256 + ib * 32 + j + 0] = dl * static_cast<float>(kIq4nlValsHost[qs[ib * 16 + j] & 0x0Fu]);
                        out[b * 256 + ib * 32 + j + 16] = dl * static_cast<float>(kIq4nlValsHost[qs[ib * 16 + j] >> 4]);
                    }
                }
            }
            break;
        case 10:
            for (int64_t b = 0; b < cols / 256; ++b) {
                const uint8_t* blk = rp + b * 84;
                const uint8_t* scales = blk;
                const uint8_t* qs = blk + 16;
                const float d = load_f16_le(blk + 80), dmin = load_f16_le(blk + 82);
                int is = 0;
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* q = qs + half * 32;
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t sc0 = scales[is++];
                        for (int l = 0; l < 16; ++l)
                            out[b * 256 + half * 128 + j * 32 + l] =
                                d * static_cast<float>(sc0 & 0x0Fu) * static_cast<float>((q[l] >> (2 * j)) & 3u) -
                                dmin * static_cast<float>(sc0 >> 4);
                        const uint8_t sc1 = scales[is++];
                        for (int l = 0; l < 16; ++l)
                            out[b * 256 + half * 128 + j * 32 + 16 + l] =
                                d * static_cast<float>(sc1 & 0x0Fu) * static_cast<float>((q[l + 16] >> (2 * j)) & 3u) -
                                dmin * static_cast<float>(sc1 >> 4);
                    }
                }
            }
            break;
        case 11:
            for (int64_t b = 0; b < cols / 256; ++b) {
                const uint8_t* blk = rp + b * 110;
                const uint8_t* hm = blk;
                const uint8_t* qs = blk + 32;
                const uint8_t* scales = blk + 96;
                const float d = load_f16_le(blk + 108);
                int is = 0;
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* q = qs + half * 32;
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t m = static_cast<uint8_t>(1u << (half * 4 + j));
                        const float dl0 = d * static_cast<float>(get_scale_q3k(is++, scales));
                        for (int l = 0; l < 16; ++l)
                            out[b * 256 + half * 128 + j * 32 + l] =
                                dl0 * static_cast<float>(static_cast<int>((q[l] >> (2 * j)) & 3u) - ((hm[l] & m) ? 0 : 4));
                        const float dl1 = d * static_cast<float>(get_scale_q3k(is++, scales));
                        for (int l = 0; l < 16; ++l)
                            out[b * 256 + half * 128 + j * 32 + 16 + l] =
                                dl1 * static_cast<float>(static_cast<int>((q[l + 16] >> (2 * j)) & 3u) - ((hm[l + 16] & m) ? 0 : 4));
                    }
                }
            }
            break;
        case 12:
            for (int64_t b = 0; b < cols / 256; ++b) {
                const uint8_t* blk = rp + b * 144;
                const float d = load_f16_le(blk + 0), dmin = load_f16_le(blk + 2);
                const uint8_t* scales = blk + 4;
                const uint8_t* qs = blk + 16;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(2 * j + 0, scales, sc0, m0);
                    get_scale_min_k4(2 * j + 1, scales, sc1, m1);
                    for (int l = 0; l < 32; ++l) {
                        out[b * 256 + j * 64 + l + 0] = d * sc0 * static_cast<float>(qs[j * 32 + l] & 0x0Fu) - dmin * m0;
                        out[b * 256 + j * 64 + l + 32] = d * sc1 * static_cast<float>(qs[j * 32 + l] >> 4) - dmin * m1;
                    }
                }
            }
            break;
        case 13:
            for (int64_t b = 0; b < cols / 256; ++b) {
                const uint8_t* blk = rp + b * 176;
                const float d = load_f16_le(blk + 0), dmin = load_f16_le(blk + 2);
                const uint8_t* scales = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* qs = blk + 48;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(2 * j + 0, scales, sc0, m0);
                    get_scale_min_k4(2 * j + 1, scales, sc1, m1);
                    const uint8_t u0 = static_cast<uint8_t>(1u << (2 * j + 0));
                    const uint8_t u1 = static_cast<uint8_t>(1u << (2 * j + 1));
                    for (int l = 0; l < 32; ++l) {
                        const int hi0 = (qh[l] & u0) ? 16 : 0;
                        const int hi1 = (qh[l] & u1) ? 16 : 0;
                        out[b * 256 + j * 64 + l + 0] = d * sc0 * static_cast<float>((qs[j * 32 + l] & 0x0Fu) + hi0) - dmin * m0;
                        out[b * 256 + j * 64 + l + 32] = d * sc1 * static_cast<float>((qs[j * 32 + l] >> 4) + hi1) - dmin * m1;
                    }
                }
            }
            break;
        case 14:
            for (int64_t b = 0; b < cols / 256; ++b) {
                const uint8_t* blk = rp + b * 210;
                const float d = load_f16_le(blk + 208);
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* ql = blk + half * 64;
                    const uint8_t* qh = blk + 128 + half * 32;
                    const int8_t* sch = sc + half * 8;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        out[b * 256 + half * 128 + l +  0] = d * sch[is + 0] * q1;
                        out[b * 256 + half * 128 + l + 32] = d * sch[is + 2] * q2;
                        out[b * 256 + half * 128 + l + 64] = d * sch[is + 4] * q3;
                        out[b * 256 + half * 128 + l + 96] = d * sch[is + 6] * q4;
                    }
                }
            }
            break;
        default:
            return false;
        }
    }
    return true;
}

}  // namespace moengine_gguf_gpu
