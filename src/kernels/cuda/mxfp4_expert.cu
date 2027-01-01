// src/kernels/cuda/mxfp4_expert.cu - Grouped MXFP4 expert W1/W2 CUDA kernels using block-32 int8 activations + __dp4a.
#include "moengine/kernels/mxfp4_expert.hpp"

#include "moengine/kernels/mxfp4_scale.hpp"
#include "moengine/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace moengine::kernels {
namespace {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("mxfp4_expert: ") + what + ": " + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// Doubled E2M1 LUT (signed int8): 0, 1, 2, 3, 4, 6, 8, 12 | 0, -1, -2, -3, -4, -6, -8, -12.
constexpr uint32_t kPos0 = 0x03020100u, kPos1 = 0x0c080604u;
constexpr uint32_t kNeg0 = 0xfdfeff00u, kNeg1 = 0xf4f8fafcu;

__device__ __forceinline__ int e2m1x4(uint32_t q) {
    const uint32_t pos = __byte_perm(kPos0, kPos1, q);
    const uint32_t neg = __byte_perm(kNeg0, kNeg1, q);
    return static_cast<int>(__byte_perm(pos, neg, 0x3210u | ((q & 0x8888u) >> 1)));
}

__device__ __forceinline__ void store_act_block32(float v, Mxfp4ActBlock32* dst, int lane) {
    const float amax = warp_max(fabsf(v));
    const float scale = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    dst->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) dst->scale = scale;
}

template <int ITERS>
__device__ __forceinline__ void mxfp4_row_load(const uint8_t* row, int nb, int lane, uint32_t (&w)[ITERS][5]) {
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int b = lane + 32 * it;
        if (b < nb) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(row + ((static_cast<size_t>(b) * 17) & ~size_t(3)));
#pragma unroll
            for (int k = 0; k < 5; ++k) w[it][k] = __ldg(p + k);
        }
    }
}

template <int ITERS>
__device__ __forceinline__ float mxfp4_row_dot_act(const uint32_t (&w)[ITERS][5],
                                                   const Mxfp4ActBlock32* __restrict__ x_row, int nb, int lane) {
    float acc = 0.0f;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int b = lane + 32 * it;
        if (b >= nb) continue;
        const Mxfp4ActBlock32& xb = x_row[b];
        const float sx = xb.scale;
        if (sx == 0.0f) continue;
        const int sh = (b & 3) * 8;
        const float sw = mxfp4_scale(static_cast<uint8_t>((w[it][0] >> sh) & 0xffu));
        const uint32_t* x32 = reinterpret_cast<const uint32_t*>(xb.qs);
        int32_t sumi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t n = __funnelshift_rc(w[it][k], w[it][k + 1], sh + 8);
            const uint32_t xa = x32[k];
            const uint32_t xc = x32[k + 4];
            const int32_t xp0 = static_cast<int32_t>(__byte_perm(xa, xc, 0x5140u));
            const int32_t xp1 = static_cast<int32_t>(__byte_perm(xa, xc, 0x7362u));
            sumi = __dp4a(e2m1x4(n), xp0, sumi);
            sumi = __dp4a(e2m1x4(n >> 16), xp1, sumi);
        }
        acc = fmaf(sw * sx, static_cast<float>(sumi), acc);
    }
    return warp_sum(acc);
}

__global__ void __launch_bounds__(256)
mxfp4_act_quantize_kernel(const float* __restrict__ x, Mxfp4ActBlock32* __restrict__ out, int n_rows, int cols) {
    pdl_wait();
    const int nb = cols >> 5;
    const int total_b = n_rows * nb;
    const int idx = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + static_cast<int>(threadIdx.x >> 5);
    if (idx >= total_b) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = idx / nb;
    const int b = idx - row * nb;
    const float v = x[static_cast<int64_t>(row) * cols + b * 32 + lane];
    store_act_block32(v, out + static_cast<int64_t>(row) * nb + b, lane);
}

template <int ITERS>
__global__ void __launch_bounds__(256)
mxfp4_expert_w1_grouped_kernel(const Mxfp4ActBlock32* __restrict__ x_act, const void* const* __restrict__ group_blobs,
                               const int32_t* __restrict__ group_offsets, const int32_t* __restrict__ group_tokens,
                               Mxfp4ActBlock32* __restrict__ h_act, int n_in, int n_ff, float clamp_scale,
                               float inv_scale, const int32_t* __restrict__ d_n_groups) {
    pdl_wait();
    const int g = static_cast<int>(blockIdx.y);
    if (d_n_groups && g >= *d_n_groups) return;
    const int blk32 = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_in_blk = tid >> 5;
    const int lane = tid & 31;
    const int r_base = blk32 * 32 + warp_in_blk * 4;
    if (r_base >= n_ff) return;

    const int p0 = group_offsets[g];
    const int p1 = group_offsets[g + 1];
    if (p0 >= p1) return;

    const int nb = n_in / 32;
    const int nb_ff = n_ff / 32;
    const uint8_t* w1 = static_cast<const uint8_t*>(group_blobs[g]);
    const size_t row_bytes = static_cast<size_t>(nb) * 17;

    uint32_t w[4][ITERS][5];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        mxfp4_row_load<ITERS>(w1 + static_cast<size_t>(r_base + k) * row_bytes, nb, lane, w[k]);
    }

    __shared__ float s_h[32];
    for (int p = p0; p < p1; ++p) {
        const int tok = group_tokens[p];
        const Mxfp4ActBlock32* x_row = x_act + static_cast<int64_t>(tok) * nb;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float dot = mxfp4_row_dot_act<ITERS>(w[k], x_row, nb, lane);
            if (lane == 0) {
                float val = 0.0f;
                if (dot > 0.0f) {
                    const float c = clamp_scale * tanhf(dot * inv_scale);
                    val = c * c;
                }
                s_h[warp_in_blk * 4 + k] = val;
            }
        }
        __syncthreads();
        if (warp_in_blk == 0) {
            store_act_block32(s_h[lane], h_act + static_cast<int64_t>(p) * nb_ff + blk32, lane);
        }
        if (p + 1 < p1) __syncthreads();
    }
}

template <int ITERS>
__global__ void __launch_bounds__(256)
mxfp4_expert_w2_grouped_kernel(const Mxfp4ActBlock32* __restrict__ h_act, const void* const* __restrict__ group_blobs,
                               const int32_t* __restrict__ group_offsets, const int32_t* __restrict__ group_tokens,
                               const float* __restrict__ group_weights, float* __restrict__ out_latent, int n_in,
                               int n_ff, size_t w1_bytes, const int32_t* __restrict__ d_n_groups,
                               const int32_t* __restrict__ group_slots, float* __restrict__ out_slots) {
    pdl_wait();
    const int g = static_cast<int>(blockIdx.y);
    if (d_n_groups && g >= *d_n_groups) return;
    const int warp_in_blk = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int r = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + warp_in_blk;
    if (r >= n_in) return;

    const int p0 = group_offsets[g];
    const int p1 = group_offsets[g + 1];
    if (p0 >= p1) return;

    const int nb = n_ff / 32;
    const uint8_t* w2 = static_cast<const uint8_t*>(group_blobs[g]) + w1_bytes;
    const uint8_t* row_ptr = w2 + static_cast<size_t>(r) * static_cast<size_t>(nb) * 17;

    // Fast single-token sparse path: check zero block scale BEFORE loading w2 from VRAM.
    if (p1 - p0 == 1) {
        const Mxfp4ActBlock32* x_row = h_act + static_cast<int64_t>(p0) * nb;
        float acc = 0.0f;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int b = lane + 32 * it;
            if (b >= nb) continue;
            const Mxfp4ActBlock32& xb = x_row[b];
            const float sx = xb.scale;
            if (sx == 0.0f) continue;
            const uint32_t* p = reinterpret_cast<const uint32_t*>(row_ptr + ((static_cast<size_t>(b) * 17) & ~size_t(3)));
            uint32_t wb[5];
#pragma unroll
            for (int k = 0; k < 5; ++k) wb[k] = __ldg(p + k);
            const int sh = (b & 3) * 8;
            const float sw = mxfp4_scale(static_cast<uint8_t>((wb[0] >> sh) & 0xffu));
            const uint32_t* x32 = reinterpret_cast<const uint32_t*>(xb.qs);
            int32_t sumi = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t n = __funnelshift_rc(wb[k], wb[k + 1], sh + 8);
                const uint32_t xa = x32[k];
                const uint32_t xc = x32[k + 4];
                const int32_t xp0 = static_cast<int32_t>(__byte_perm(xa, xc, 0x5140u));
                const int32_t xp1 = static_cast<int32_t>(__byte_perm(xa, xc, 0x7362u));
                sumi = __dp4a(e2m1x4(n), xp0, sumi);
                sumi = __dp4a(e2m1x4(n >> 16), xp1, sumi);
            }
            acc = fmaf(sw * sx, static_cast<float>(sumi), acc);
        }
        const float dot = warp_sum(acc);
        if (lane == 0) {
            if (out_slots != nullptr) {
                const int slot = group_slots != nullptr ? group_slots[p0] : group_tokens[p0];
                out_slots[static_cast<int64_t>(slot) * n_in + r] = dot;
            } else {
                atomicAdd(out_latent + static_cast<int64_t>(group_tokens[p0]) * n_in + r, group_weights[p0] * dot);
            }
        }
        return;
    }

    uint32_t w[ITERS][5];
    mxfp4_row_load<ITERS>(row_ptr, nb, lane, w);

    for (int p = p0; p < p1; ++p) {
        const int tok = group_tokens[p];
        const float dot = mxfp4_row_dot_act<ITERS>(w, h_act + static_cast<int64_t>(p) * nb, nb, lane);
        if (lane == 0) {
            if (out_slots != nullptr) {
                const int slot = group_slots != nullptr ? group_slots[p] : tok;
                out_slots[static_cast<int64_t>(slot) * n_in + r] = dot;
            } else {
                atomicAdd(out_latent + static_cast<int64_t>(tok) * n_in + r, group_weights[p] * dot);
            }
        }
    }
    pdl_launch_dependents();
}

template <int ITERS>
__global__ void __launch_bounds__(256)
mxfp4_expert_w1_grouped_fp32_kernel(const Mxfp4ActBlock32* __restrict__ x_act, const void* const* __restrict__ group_blobs,
                                    const int32_t* __restrict__ group_offsets, const int32_t* __restrict__ group_tokens,
                                    float* __restrict__ h_fp32, int n_in, int n_ff, float clamp_scale, float inv_scale,
                                    const int32_t* __restrict__ d_n_groups) {
    pdl_wait();
    const int g = static_cast<int>(blockIdx.y);
    if (d_n_groups && g >= *d_n_groups) return;
    const int blk32 = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_in_blk = tid >> 5;
    const int lane = tid & 31;
    const int r_base = blk32 * 32 + warp_in_blk * 4;
    if (r_base >= n_ff) return;

    const int p0 = group_offsets[g];
    const int p1 = group_offsets[g + 1];
    if (p0 >= p1) return;

    const int nb = n_in / 32;
    const uint8_t* w1 = static_cast<const uint8_t*>(group_blobs[g]);
    const size_t row_bytes = static_cast<size_t>(nb) * 17;

    uint32_t w[4][ITERS][5];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        mxfp4_row_load<ITERS>(w1 + static_cast<size_t>(r_base + k) * row_bytes, nb, lane, w[k]);
    }

    for (int p = p0; p < p1; ++p) {
        const int tok = group_tokens[p];
        const Mxfp4ActBlock32* x_row = x_act + static_cast<int64_t>(tok) * nb;
        float* h_dst = h_fp32 + static_cast<int64_t>(p) * n_ff + r_base;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float dot = mxfp4_row_dot_act<ITERS>(w[k], x_row, nb, lane);
            if (lane == 0) {
                float val = 0.0f;
                if (dot > 0.0f) {
                    const float c = clamp_scale * tanhf(dot * inv_scale);
                    val = c * c;
                }
                h_dst[k] = val;
            }
        }
    }
    pdl_launch_dependents();
}

// High-occupancy 64B-coalesced sparse col-major tiled MXFP4 W2: grid=(n_in/128, n_groups), block=256 (8 warps x 32 lanes).
// Each block owns 128 consecutive output rows (4 chunks of 32); each lane handles 4 rows (lo0, lo1, hi0, hi1 via one
// coalesced uint16_t load = 64B/warp = 2 full L2 cache sectors). 4x MLP unrolled with register e2m1x4 (__byte_perm).
__global__ void __launch_bounds__(256)
mxfp4_expert_w2_colmajor_sparse_kernel(const float* __restrict__ h_fp32, const void* const* __restrict__ group_blobs,
                                       const int32_t* __restrict__ group_offsets,
                                       const int32_t* __restrict__ group_tokens,
                                       const float* __restrict__ group_weights, float* __restrict__ out_latent,
                                       int n_in, int n_ff, size_t w1_bytes, const int32_t* __restrict__ d_n_groups,
                                       const int32_t* __restrict__ group_slots, float* __restrict__ out_slots) {
    pdl_wait();
    const int g = static_cast<int>(blockIdx.y);
    if (d_n_groups && g >= *d_n_groups) return;
    const int p0 = group_offsets[g];
    const int p1 = group_offsets[g + 1];
    if (p0 >= p1) return;

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int chunk = static_cast<int>(blockIdx.x);
    const int r_lo = chunk * 128 + (lane >> 3) * 32 + (lane & 7) * 2;
    const int r_hi = r_lo + 16;
    if (r_lo >= n_in) return;

    const uint8_t* w2 = static_cast<const uint8_t*>(group_blobs[g]) + w1_bytes;
    const int n_tiles = n_ff >> 5;
    const size_t col_bytes = static_cast<size_t>(n_in >> 1);
    const size_t tile_bytes = static_cast<size_t>(n_in) * 17;
    const size_t col_u16_off = static_cast<size_t>(chunk) * 32 + static_cast<size_t>(lane);

    // 8 warps x 32 lanes x 4 floats = 4 KiB shared memory.
    __shared__ float s_acc[8][32][4];

    for (int p = p0; p < p1; ++p) {
        const float* h_row = h_fp32 + static_cast<int64_t>(p) * n_ff;
        float acc_lo0 = 0.0f, acc_lo1 = 0.0f;
        float acc_hi0 = 0.0f, acc_hi1 = 0.0f;

        for (int b = warp_id; b < n_tiles; b += 8) {
            const float hv = __ldg(h_row + (b << 5) + lane);
            uint32_t nz = __ballot_sync(0xffffffffu, hv > 0.0f);
            if (nz == 0u) continue;

            const uint8_t* tile = w2 + static_cast<size_t>(b) * tile_bytes;
            const uint16_t s_lo2 = __ldg(reinterpret_cast<const uint16_t*>(tile + r_lo));
            const uint16_t s_hi2 = __ldg(reinterpret_cast<const uint16_t*>(tile + r_hi));
            const uint8_t* tile_cols = tile + n_in;

            float t_lo0 = 0.0f, t_lo1 = 0.0f;
            float t_hi0 = 0.0f, t_hi1 = 0.0f;
            while (__popc(nz) >= 4) {
                const int c0 = __ffs(nz) - 1; nz &= (nz - 1u);
                const int c1 = __ffs(nz) - 1; nz &= (nz - 1u);
                const int c2 = __ffs(nz) - 1; nz &= (nz - 1u);
                const int c3 = __ffs(nz) - 1; nz &= (nz - 1u);
                const float h0 = __shfl_sync(0xffffffffu, hv, c0);
                const float h1 = __shfl_sync(0xffffffffu, hv, c1);
                const float h2 = __shfl_sync(0xffffffffu, hv, c2);
                const float h3 = __shfl_sync(0xffffffffu, hv, c3);
                const uint16_t w0 = __ldg(reinterpret_cast<const uint16_t*>(tile_cols + static_cast<size_t>(c0) * col_bytes) + col_u16_off);
                const uint16_t w1 = __ldg(reinterpret_cast<const uint16_t*>(tile_cols + static_cast<size_t>(c1) * col_bytes) + col_u16_off);
                const uint16_t w2v = __ldg(reinterpret_cast<const uint16_t*>(tile_cols + static_cast<size_t>(c2) * col_bytes) + col_u16_off);
                const uint16_t w3 = __ldg(reinterpret_cast<const uint16_t*>(tile_cols + static_cast<size_t>(c3) * col_bytes) + col_u16_off);
                const int d0 = e2m1x4(static_cast<uint32_t>(w0));
                const int d1 = e2m1x4(static_cast<uint32_t>(w1));
                const int d2 = e2m1x4(static_cast<uint32_t>(w2v));
                const int d3 = e2m1x4(static_cast<uint32_t>(w3));
                t_lo0 = fmaf(h0, static_cast<float>(static_cast<int8_t>(d0 & 0xFF)), t_lo0);
                t_hi0 = fmaf(h0, static_cast<float>(static_cast<int8_t>((d0 >> 8) & 0xFF)), t_hi0);
                t_lo1 = fmaf(h0, static_cast<float>(static_cast<int8_t>((d0 >> 16) & 0xFF)), t_lo1);
                t_hi1 = fmaf(h0, static_cast<float>(static_cast<int8_t>((d0 >> 24) & 0xFF)), t_hi1);
                t_lo0 = fmaf(h1, static_cast<float>(static_cast<int8_t>(d1 & 0xFF)), t_lo0);
                t_hi0 = fmaf(h1, static_cast<float>(static_cast<int8_t>((d1 >> 8) & 0xFF)), t_hi0);
                t_lo1 = fmaf(h1, static_cast<float>(static_cast<int8_t>((d1 >> 16) & 0xFF)), t_lo1);
                t_hi1 = fmaf(h1, static_cast<float>(static_cast<int8_t>((d1 >> 24) & 0xFF)), t_hi1);
                t_lo0 = fmaf(h2, static_cast<float>(static_cast<int8_t>(d2 & 0xFF)), t_lo0);
                t_hi0 = fmaf(h2, static_cast<float>(static_cast<int8_t>((d2 >> 8) & 0xFF)), t_hi0);
                t_lo1 = fmaf(h2, static_cast<float>(static_cast<int8_t>((d2 >> 16) & 0xFF)), t_lo1);
                t_hi1 = fmaf(h2, static_cast<float>(static_cast<int8_t>((d2 >> 24) & 0xFF)), t_hi1);
                t_lo0 = fmaf(h3, static_cast<float>(static_cast<int8_t>(d3 & 0xFF)), t_lo0);
                t_hi0 = fmaf(h3, static_cast<float>(static_cast<int8_t>((d3 >> 8) & 0xFF)), t_hi0);
                t_lo1 = fmaf(h3, static_cast<float>(static_cast<int8_t>((d3 >> 16) & 0xFF)), t_lo1);
                t_hi1 = fmaf(h3, static_cast<float>(static_cast<int8_t>((d3 >> 24) & 0xFF)), t_hi1);
            }
            while (nz != 0u) {
                const int c = __ffs(nz) - 1;
                nz &= (nz - 1u);
                const float hc = __shfl_sync(0xffffffffu, hv, c);
                const uint16_t wv = __ldg(reinterpret_cast<const uint16_t*>(tile_cols + static_cast<size_t>(c) * col_bytes) + col_u16_off);
                const int d = e2m1x4(static_cast<uint32_t>(wv));
                t_lo0 = fmaf(hc, static_cast<float>(static_cast<int8_t>(d & 0xFF)), t_lo0);
                t_hi0 = fmaf(hc, static_cast<float>(static_cast<int8_t>((d >> 8) & 0xFF)), t_hi0);
                t_lo1 = fmaf(hc, static_cast<float>(static_cast<int8_t>((d >> 16) & 0xFF)), t_lo1);
                t_hi1 = fmaf(hc, static_cast<float>(static_cast<int8_t>((d >> 24) & 0xFF)), t_hi1);
            }
            acc_lo0 = fmaf(mxfp4_scale(static_cast<uint8_t>(s_lo2 & 0xFFu)), t_lo0, acc_lo0);
            acc_lo1 = fmaf(mxfp4_scale(static_cast<uint8_t>(s_lo2 >> 8)), t_lo1, acc_lo1);
            acc_hi0 = fmaf(mxfp4_scale(static_cast<uint8_t>(s_hi2 & 0xFFu)), t_hi0, acc_hi0);
            acc_hi1 = fmaf(mxfp4_scale(static_cast<uint8_t>(s_hi2 >> 8)), t_hi1, acc_hi1);
        }

        s_acc[warp_id][lane][0] = acc_lo0;
        s_acc[warp_id][lane][1] = acc_lo1;
        s_acc[warp_id][lane][2] = acc_hi0;
        s_acc[warp_id][lane][3] = acc_hi1;
        __syncthreads();

        if (warp_id == 0) {
            float v[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                v[k] = (s_acc[0][lane][k] + s_acc[1][lane][k]) + (s_acc[2][lane][k] + s_acc[3][lane][k]) +
                       (s_acc[4][lane][k] + s_acc[5][lane][k]) + (s_acc[6][lane][k] + s_acc[7][lane][k]);
            }
            if (out_slots != nullptr) {
                const int slot = group_slots != nullptr ? group_slots[p] : group_tokens[p];
                float* dst = out_slots + static_cast<int64_t>(slot) * n_in;
                *reinterpret_cast<float2*>(dst + r_lo) = make_float2(v[0], v[1]);
                *reinterpret_cast<float2*>(dst + r_hi) = make_float2(v[2], v[3]);
            } else {
                float* dst = out_latent + static_cast<int64_t>(group_tokens[p]) * n_in;
                const float wt = group_weights[p];
                atomicAdd(dst + r_lo + 0, wt * v[0]);
                atomicAdd(dst + r_lo + 1, wt * v[1]);
                atomicAdd(dst + r_hi + 0, wt * v[2]);
                atomicAdd(dst + r_hi + 1, wt * v[3]);
            }
        }
        if (p + 1 < p1) __syncthreads();
    }
}

}  // namespace

void mxfp4_act_quantize(const float* x, Mxfp4ActBlock32* out, int n_rows, int cols, void* stream) {
    if (n_rows <= 0 || cols <= 0) return;
    if ((cols & 31) != 0) throw std::invalid_argument("mxfp4_act_quantize: cols must be a multiple of 32");
    const int total_b = n_rows * (cols >> 5);
    const int blocks = (total_b + 7) / 8;
    launch_pdl(mxfp4_act_quantize_kernel, dim3(static_cast<unsigned>(blocks)), dim3(256), 0,
               static_cast<cudaStream_t>(stream), x, out, n_rows, cols);
    check_cuda(cudaGetLastError(), "mxfp4_act_quantize");
}

void mxfp4_expert_w1_grouped(const Mxfp4ActBlock32* x_act, const void* const* group_blobs,
                             const int32_t* group_offsets, const int32_t* group_tokens, Mxfp4ActBlock32* h_act,
                             int n_in, int n_ff, float clamp_scale, int n_groups, const int32_t* d_n_groups,
                             void* stream) {
    if (n_groups <= 0 || n_ff <= 0 || n_in <= 0) return;
    const int nb = n_in / 32;
    const int iters = (nb + 31) / 32;
    const dim3 grid(static_cast<unsigned>((n_ff + 31) / 32), static_cast<unsigned>(n_groups));
    const dim3 block(256);
    const float inv_scale = 1.0f / clamp_scale;
    auto s = static_cast<cudaStream_t>(stream);
    if (iters == 1) {
        launch_pdl(mxfp4_expert_w1_grouped_kernel<1>, grid, block, 0, s, x_act, group_blobs, group_offsets,
                   group_tokens, h_act, n_in, n_ff, clamp_scale, inv_scale, d_n_groups);
    } else if (iters == 2) {
        launch_pdl(mxfp4_expert_w1_grouped_kernel<2>, grid, block, 0, s, x_act, group_blobs, group_offsets,
                   group_tokens, h_act, n_in, n_ff, clamp_scale, inv_scale, d_n_groups);
    } else if (iters == 3) {
        launch_pdl(mxfp4_expert_w1_grouped_kernel<3>, grid, block, 0, s, x_act, group_blobs, group_offsets,
                   group_tokens, h_act, n_in, n_ff, clamp_scale, inv_scale, d_n_groups);
    } else if (iters == 4) {
        launch_pdl(mxfp4_expert_w1_grouped_kernel<4>, grid, block, 0, s, x_act, group_blobs, group_offsets,
                   group_tokens, h_act, n_in, n_ff, clamp_scale, inv_scale, d_n_groups);
    } else {
        throw std::invalid_argument("mxfp4_expert_w1_grouped: unsupported n_in > 4096");
    }
    check_cuda(cudaGetLastError(), "mxfp4_expert_w1_grouped");
}

void mxfp4_expert_w2_grouped(const Mxfp4ActBlock32* h_act, const void* const* group_blobs,
                             const int32_t* group_offsets, const int32_t* group_tokens, const float* group_weights,
                             float* out_latent, int n_in, int n_ff, int n_groups, const int32_t* d_n_groups,
                             const int32_t* group_slots, float* out_slots, void* stream) {
    if (n_groups <= 0 || n_in <= 0 || n_ff <= 0) return;
    const int nb_in = n_in / 32;
    const int nb_ff = n_ff / 32;
    const size_t w1_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(nb_in) * 17;
    const int iters = (nb_ff + 31) / 32;
    const dim3 grid(static_cast<unsigned>((n_in + 7) / 8), static_cast<unsigned>(n_groups));
    const dim3 block(256);
    auto s = static_cast<cudaStream_t>(stream);
    if (iters == 1) {
        launch_pdl(mxfp4_expert_w2_grouped_kernel<1>, grid, block, 0, s, h_act, group_blobs, group_offsets,
                   group_tokens, group_weights, out_latent, n_in, n_ff, w1_bytes, d_n_groups, group_slots, out_slots);
    } else if (iters == 2) {
        launch_pdl(mxfp4_expert_w2_grouped_kernel<2>, grid, block, 0, s, h_act, group_blobs, group_offsets,
                   group_tokens, group_weights, out_latent, n_in, n_ff, w1_bytes, d_n_groups, group_slots, out_slots);
    } else if (iters == 3) {
        launch_pdl(mxfp4_expert_w2_grouped_kernel<3>, grid, block, 0, s, h_act, group_blobs, group_offsets,
                   group_tokens, group_weights, out_latent, n_in, n_ff, w1_bytes, d_n_groups, group_slots, out_slots);
    } else if (iters == 4) {
        launch_pdl(mxfp4_expert_w2_grouped_kernel<4>, grid, block, 0, s, h_act, group_blobs, group_offsets,
                   group_tokens, group_weights, out_latent, n_in, n_ff, w1_bytes, d_n_groups, group_slots, out_slots);
    } else {
        throw std::invalid_argument("mxfp4_expert_w2_grouped: unsupported n_ff > 4096");
    }
    check_cuda(cudaGetLastError(), "mxfp4_expert_w2_grouped");
}

void mxfp4_expert_w1_grouped_fp32(const Mxfp4ActBlock32* x_act, const void* const* group_blobs,
                                  const int32_t* group_offsets, const int32_t* group_tokens, float* h_fp32, int n_in,
                                  int n_ff, float clamp_scale, int n_groups, const int32_t* d_n_groups, void* stream) {
    if (n_groups <= 0 || n_ff <= 0 || n_in <= 0) return;
    const int nb = n_in / 32;
    const int iters = (nb + 31) / 32;
    const dim3 grid(static_cast<unsigned>((n_ff + 31) / 32), static_cast<unsigned>(n_groups));
    const dim3 block(256);
    const float inv_scale = 1.0f / clamp_scale;
    auto s = static_cast<cudaStream_t>(stream);
    if (iters == 1) {
        launch_pdl(mxfp4_expert_w1_grouped_fp32_kernel<1>, grid, block, 0, s, x_act, group_blobs, group_offsets,
                   group_tokens, h_fp32, n_in, n_ff, clamp_scale, inv_scale, d_n_groups);
    } else if (iters == 2) {
        launch_pdl(mxfp4_expert_w1_grouped_fp32_kernel<2>, grid, block, 0, s, x_act, group_blobs, group_offsets,
                   group_tokens, h_fp32, n_in, n_ff, clamp_scale, inv_scale, d_n_groups);
    } else if (iters == 3) {
        launch_pdl(mxfp4_expert_w1_grouped_fp32_kernel<3>, grid, block, 0, s, x_act, group_blobs, group_offsets,
                   group_tokens, h_fp32, n_in, n_ff, clamp_scale, inv_scale, d_n_groups);
    } else if (iters == 4) {
        launch_pdl(mxfp4_expert_w1_grouped_fp32_kernel<4>, grid, block, 0, s, x_act, group_blobs, group_offsets,
                   group_tokens, h_fp32, n_in, n_ff, clamp_scale, inv_scale, d_n_groups);
    } else {
        throw std::invalid_argument("mxfp4_expert_w1_grouped_fp32: unsupported n_in > 4096");
    }
    check_cuda(cudaGetLastError(), "mxfp4_expert_w1_grouped_fp32");
}

void mxfp4_expert_w2_colmajor_sparse(const float* h_fp32, const void* const* group_blobs, const int32_t* group_offsets,
                                     const int32_t* group_tokens, const float* group_weights, float* out_latent,
                                     int n_in, int n_ff, int n_groups, const int32_t* d_n_groups,
                                     const int32_t* group_slots, float* out_slots, void* stream) {
    if (n_groups <= 0 || n_in <= 0 || n_ff <= 0) return;
    const size_t w1_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_in / 32) * 17;
    const dim3 grid(static_cast<unsigned>((n_in + 127) / 128), static_cast<unsigned>(n_groups));
    const dim3 block(256);
    launch_pdl(mxfp4_expert_w2_colmajor_sparse_kernel, grid, block, 0, static_cast<cudaStream_t>(stream), h_fp32,
               group_blobs, group_offsets, group_tokens, group_weights, out_latent, n_in, n_ff, w1_bytes, d_n_groups,
               group_slots, out_slots);
    check_cuda(cudaGetLastError(), "mxfp4_expert_w2_colmajor_sparse");
}


}  // namespace moengine::kernels
