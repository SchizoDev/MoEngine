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
                                    const int32_t* __restrict__ d_n_groups, uint32_t* __restrict__ nz_mask) {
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
    const int n_tiles = (n_ff + 31) >> 5;
    const uint8_t* w1 = static_cast<const uint8_t*>(group_blobs[g]);
    const size_t row_bytes = static_cast<size_t>(nb) * 17;

    __shared__ uint32_t s_nz;
    uint32_t w[4][ITERS][5];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        mxfp4_row_load<ITERS>(w1 + static_cast<size_t>(r_base + k) * row_bytes, nb, lane, w[k]);
    }

    for (int p = p0; p < p1; ++p) {
        if (nz_mask) {
            if (tid == 0) s_nz = 0u;
            __syncthreads();
        }
        const int tok = group_tokens[p];
        const Mxfp4ActBlock32* x_row = x_act + static_cast<int64_t>(tok) * nb;
        float* h_dst = h_fp32 + static_cast<int64_t>(p) * n_ff + r_base;
        uint32_t local_nz = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float dot = mxfp4_row_dot_act<ITERS>(w[k], x_row, nb, lane);
            if (lane == 0) {
                float val = 0.0f;
                if (dot > 0.0f) {
                    const float c = clamp_scale * tanhf(dot * inv_scale);
                    val = c * c;
                    local_nz |= (1u << (warp_in_blk * 4 + k));
                }
                h_dst[k] = val;
            }
        }
        if (nz_mask) {
            if (lane == 0 && local_nz != 0u) atomicOr(&s_nz, local_nz);
            __syncthreads();
            if (tid == 0) nz_mask[static_cast<int64_t>(p) * n_tiles + blk32] = s_nz;
        }
    }
    pdl_launch_dependents();
}

// High-bandwidth 128B-coalesced 2-token weight-reusing sparse col-major tiled MXFP4 W2:
// grid=(n_in/256, n_groups), block=512 (16 warps x 32 lanes).
// Each block owns 256 consecutive output rows (128 bytes/column = 32 lanes x uint32_t = 1 full 128B L2 cache line).
// Each lane handles 8 rows (r_lo[0..3], r_hi[0..3]) with 2-token weight reuse, 4x/2x MLP unrolled uint32_t loads,
// and float4 stores. 16 warps split the 128 tiles -> only 8 tiles/warp!
__global__ void __launch_bounds__(512)
mxfp4_expert_w2_colmajor_sparse_kernel(const float* __restrict__ h_fp32, const void* const* __restrict__ group_blobs,
                                       const int32_t* __restrict__ group_offsets,
                                       const int32_t* __restrict__ group_tokens,
                                       const float* __restrict__ group_weights, float* __restrict__ out_latent,
                                       int n_in, int n_ff, size_t w1_bytes, const int32_t* __restrict__ d_n_groups,
                                       const int32_t* __restrict__ group_slots, float* __restrict__ out_slots,
                                       const uint32_t* __restrict__ nz_mask) {
    pdl_wait();
    const int g = static_cast<int>(blockIdx.y);
    if (d_n_groups && g >= *d_n_groups) return;
    const int p0 = group_offsets[g];
    const int p1 = group_offsets[g + 1];
    if (p0 >= p1) return;

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int chunk = static_cast<int>(blockIdx.x);
    const int r_lo = chunk * 256 + (lane >> 2) * 32 + (lane & 3) * 4;
    const int r_hi = r_lo + 16;
    if (r_lo >= n_in) return;

    const uint8_t* w2 = static_cast<const uint8_t*>(group_blobs[g]) + w1_bytes;
    const int n_tiles = n_ff >> 5;
    const size_t col_bytes = static_cast<size_t>(n_in >> 1);
    const size_t tile_bytes = static_cast<size_t>(n_in) * 17;
    const size_t col_u32_off = static_cast<size_t>(chunk) * 32 + static_cast<size_t>(lane);

    // 16 warps x 32 lanes x 8 floats = 16 KiB shared memory.
    __shared__ float s_acc[16][32][8];

    auto reduce_store = [&](int tok_p, float a0, float a1, float a2, float a3,
                            float a4, float a5, float a6, float a7, bool sync_after) {
        s_acc[warp_id][lane][0] = a0; s_acc[warp_id][lane][1] = a1;
        s_acc[warp_id][lane][2] = a2; s_acc[warp_id][lane][3] = a3;
        s_acc[warp_id][lane][4] = a4; s_acc[warp_id][lane][5] = a5;
        s_acc[warp_id][lane][6] = a6; s_acc[warp_id][lane][7] = a7;
        __syncthreads();
        if (warp_id == 0) {
            float v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float s0 = (s_acc[0][lane][k] + s_acc[1][lane][k]) + (s_acc[2][lane][k] + s_acc[3][lane][k]);
                const float s1 = (s_acc[4][lane][k] + s_acc[5][lane][k]) + (s_acc[6][lane][k] + s_acc[7][lane][k]);
                const float s2 = (s_acc[8][lane][k] + s_acc[9][lane][k]) + (s_acc[10][lane][k] + s_acc[11][lane][k]);
                const float s3 = (s_acc[12][lane][k] + s_acc[13][lane][k]) + (s_acc[14][lane][k] + s_acc[15][lane][k]);
                v[k] = (s0 + s1) + (s2 + s3);
            }
            if (out_slots != nullptr) {
                const int slot = group_slots != nullptr ? group_slots[tok_p] : group_tokens[tok_p];
                float* dst = out_slots + static_cast<int64_t>(slot) * n_in;
                *reinterpret_cast<float4*>(dst + r_lo) = make_float4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<float4*>(dst + r_hi) = make_float4(v[4], v[5], v[6], v[7]);
            } else {
                float* dst = out_latent + static_cast<int64_t>(group_tokens[tok_p]) * n_in;
                const float wt = group_weights[tok_p];
                atomicAdd(dst + r_lo + 0, wt * v[0]); atomicAdd(dst + r_lo + 1, wt * v[1]);
                atomicAdd(dst + r_lo + 2, wt * v[2]); atomicAdd(dst + r_lo + 3, wt * v[3]);
                atomicAdd(dst + r_hi + 0, wt * v[4]); atomicAdd(dst + r_hi + 1, wt * v[5]);
                atomicAdd(dst + r_hi + 2, wt * v[6]); atomicAdd(dst + r_hi + 3, wt * v[7]);
            }
        }
        if (sync_after) __syncthreads();
    };

    auto decode_accum1 = [](float hc, uint32_t wv, float& tl0, float& tl1, float& tl2, float& tl3,
                            float& th0, float& th1, float& th2, float& th3) {
        const int da = e2m1x4(wv);
        const int db = e2m1x4(wv >> 16);
        tl0 = fmaf(hc, static_cast<float>(static_cast<int8_t>(da & 0xFF)), tl0);
        th0 = fmaf(hc, static_cast<float>(static_cast<int8_t>((da >> 8) & 0xFF)), th0);
        tl1 = fmaf(hc, static_cast<float>(static_cast<int8_t>((da >> 16) & 0xFF)), tl1);
        th1 = fmaf(hc, static_cast<float>(static_cast<int8_t>((da >> 24) & 0xFF)), th1);
        tl2 = fmaf(hc, static_cast<float>(static_cast<int8_t>(db & 0xFF)), tl2);
        th2 = fmaf(hc, static_cast<float>(static_cast<int8_t>((db >> 8) & 0xFF)), th2);
        tl3 = fmaf(hc, static_cast<float>(static_cast<int8_t>((db >> 16) & 0xFF)), tl3);
        th3 = fmaf(hc, static_cast<float>(static_cast<int8_t>((db >> 24) & 0xFF)), th3);
    };

    auto decode_accum2 = [](float ha, float hb, uint32_t wv,
                            float& tl0_a, float& tl1_a, float& tl2_a, float& tl3_a,
                            float& th0_a, float& th1_a, float& th2_a, float& th3_a,
                            float& tl0_b, float& tl1_b, float& tl2_b, float& tl3_b,
                            float& th0_b, float& th1_b, float& th2_b, float& th3_b) {
        const int da = e2m1x4(wv);
        const int db = e2m1x4(wv >> 16);
        const float fl0 = static_cast<float>(static_cast<int8_t>(da & 0xFF));
        const float fh0 = static_cast<float>(static_cast<int8_t>((da >> 8) & 0xFF));
        const float fl1 = static_cast<float>(static_cast<int8_t>((da >> 16) & 0xFF));
        const float fh1 = static_cast<float>(static_cast<int8_t>((da >> 24) & 0xFF));
        const float fl2 = static_cast<float>(static_cast<int8_t>(db & 0xFF));
        const float fh2 = static_cast<float>(static_cast<int8_t>((db >> 8) & 0xFF));
        const float fl3 = static_cast<float>(static_cast<int8_t>((db >> 16) & 0xFF));
        const float fh3 = static_cast<float>(static_cast<int8_t>((db >> 24) & 0xFF));
        tl0_a = fmaf(ha, fl0, tl0_a); th0_a = fmaf(ha, fh0, th0_a);
        tl1_a = fmaf(ha, fl1, tl1_a); th1_a = fmaf(ha, fh1, th1_a);
        tl2_a = fmaf(ha, fl2, tl2_a); th2_a = fmaf(ha, fh2, th2_a);
        tl3_a = fmaf(ha, fl3, tl3_a); th3_a = fmaf(ha, fh3, th3_a);
        tl0_b = fmaf(hb, fl0, tl0_b); th0_b = fmaf(hb, fh0, th0_b);
        tl1_b = fmaf(hb, fl1, tl1_b); th1_b = fmaf(hb, fh1, th1_b);
        tl2_b = fmaf(hb, fl2, tl2_b); th2_b = fmaf(hb, fh2, th2_b);
        tl3_b = fmaf(hb, fl3, tl3_b); th3_b = fmaf(hb, fh3, th3_b);
    };

    int p = p0;
    for (; p + 1 < p1; p += 2) {
        const float* h_row0 = h_fp32 + static_cast<int64_t>(p) * n_ff;
        const float* h_row1 = h_fp32 + static_cast<int64_t>(p + 1) * n_ff;
        float al0_a = 0.0f, al1_a = 0.0f, al2_a = 0.0f, al3_a = 0.0f;
        float ah0_a = 0.0f, ah1_a = 0.0f, ah2_a = 0.0f, ah3_a = 0.0f;
        float al0_b = 0.0f, al1_b = 0.0f, al2_b = 0.0f, al3_b = 0.0f;
        float ah0_b = 0.0f, ah1_b = 0.0f, ah2_b = 0.0f, ah3_b = 0.0f;

        for (int b = warp_id; b < n_tiles; b += 16) {
            if (nz_mask) {
                const uint32_t m0 = __ldg(nz_mask + static_cast<int64_t>(p) * n_tiles + b);
                const uint32_t m1 = __ldg(nz_mask + static_cast<int64_t>(p + 1) * n_tiles + b);
                if ((m0 | m1) == 0u) continue;
            }
            const float hv0 = __ldg(h_row0 + (b << 5) + lane);
            const float hv1 = __ldg(h_row1 + (b << 5) + lane);
            uint32_t nz = __ballot_sync(0xffffffffu, hv0 > 0.0f) | __ballot_sync(0xffffffffu, hv1 > 0.0f);
            if (nz == 0u) continue;

            const uint8_t* tile = w2 + static_cast<size_t>(b) * tile_bytes;
            const uint32_t s_lo4 = __ldg(reinterpret_cast<const uint32_t*>(tile + r_lo));
            const uint32_t s_hi4 = __ldg(reinterpret_cast<const uint32_t*>(tile + r_hi));
            const uint8_t* tile_cols = tile + n_in;

            float tl0_a = 0.0f, tl1_a = 0.0f, tl2_a = 0.0f, tl3_a = 0.0f;
            float th0_a = 0.0f, th1_a = 0.0f, th2_a = 0.0f, th3_a = 0.0f;
            float tl0_b = 0.0f, tl1_b = 0.0f, tl2_b = 0.0f, tl3_b = 0.0f;
            float th0_b = 0.0f, th1_b = 0.0f, th2_b = 0.0f, th3_b = 0.0f;

            while (__popc(nz) >= 2) {
                const int c0 = __ffs(nz) - 1; nz &= (nz - 1u);
                const int c1 = __ffs(nz) - 1; nz &= (nz - 1u);
                const float h0a = __shfl_sync(0xffffffffu, hv0, c0);
                const float h0b = __shfl_sync(0xffffffffu, hv1, c0);
                const float h1a = __shfl_sync(0xffffffffu, hv0, c1);
                const float h1b = __shfl_sync(0xffffffffu, hv1, c1);
                const uint32_t w0 = __ldg(reinterpret_cast<const uint32_t*>(tile_cols + static_cast<size_t>(c0) * col_bytes) + col_u32_off);
                const uint32_t w1 = __ldg(reinterpret_cast<const uint32_t*>(tile_cols + static_cast<size_t>(c1) * col_bytes) + col_u32_off);
                decode_accum2(h0a, h0b, w0, tl0_a, tl1_a, tl2_a, tl3_a, th0_a, th1_a, th2_a, th3_a,
                              tl0_b, tl1_b, tl2_b, tl3_b, th0_b, th1_b, th2_b, th3_b);
                decode_accum2(h1a, h1b, w1, tl0_a, tl1_a, tl2_a, tl3_a, th0_a, th1_a, th2_a, th3_a,
                              tl0_b, tl1_b, tl2_b, tl3_b, th0_b, th1_b, th2_b, th3_b);
            }
            if (nz != 0u) {
                const int c = __ffs(nz) - 1;
                const float ha = __shfl_sync(0xffffffffu, hv0, c);
                const float hb = __shfl_sync(0xffffffffu, hv1, c);
                const uint32_t wv = __ldg(reinterpret_cast<const uint32_t*>(tile_cols + static_cast<size_t>(c) * col_bytes) + col_u32_off);
                decode_accum2(ha, hb, wv, tl0_a, tl1_a, tl2_a, tl3_a, th0_a, th1_a, th2_a, th3_a,
                              tl0_b, tl1_b, tl2_b, tl3_b, th0_b, th1_b, th2_b, th3_b);
            }

            const float sl0 = mxfp4_scale(static_cast<uint8_t>(s_lo4 & 0xFFu));
            const float sl1 = mxfp4_scale(static_cast<uint8_t>((s_lo4 >> 8) & 0xFFu));
            const float sl2 = mxfp4_scale(static_cast<uint8_t>((s_lo4 >> 16) & 0xFFu));
            const float sl3 = mxfp4_scale(static_cast<uint8_t>(s_lo4 >> 24));
            const float sh0 = mxfp4_scale(static_cast<uint8_t>(s_hi4 & 0xFFu));
            const float sh1 = mxfp4_scale(static_cast<uint8_t>((s_hi4 >> 8) & 0xFFu));
            const float sh2 = mxfp4_scale(static_cast<uint8_t>((s_hi4 >> 16) & 0xFFu));
            const float sh3 = mxfp4_scale(static_cast<uint8_t>(s_hi4 >> 24));

            al0_a = fmaf(sl0, tl0_a, al0_a); al1_a = fmaf(sl1, tl1_a, al1_a);
            al2_a = fmaf(sl2, tl2_a, al2_a); al3_a = fmaf(sl3, tl3_a, al3_a);
            ah0_a = fmaf(sh0, th0_a, ah0_a); ah1_a = fmaf(sh1, th1_a, ah1_a);
            ah2_a = fmaf(sh2, th2_a, ah2_a); ah3_a = fmaf(sh3, th3_a, ah3_a);
            al0_b = fmaf(sl0, tl0_b, al0_b); al1_b = fmaf(sl1, tl1_b, al1_b);
            al2_b = fmaf(sl2, tl2_b, al2_b); al3_b = fmaf(sl3, tl3_b, al3_b);
            ah0_b = fmaf(sh0, th0_b, ah0_b); ah1_b = fmaf(sh1, th1_b, ah1_b);
            ah2_b = fmaf(sh2, th2_b, ah2_b); ah3_b = fmaf(sh3, th3_b, ah3_b);
        }

        reduce_store(p, al0_a, al1_a, al2_a, al3_a, ah0_a, ah1_a, ah2_a, ah3_a, true);
        reduce_store(p + 1, al0_b, al1_b, al2_b, al3_b, ah0_b, ah1_b, ah2_b, ah3_b, p + 2 < p1);
    }

    if (p < p1) {
        const float* h_row = h_fp32 + static_cast<int64_t>(p) * n_ff;
        float al0 = 0.0f, al1 = 0.0f, al2 = 0.0f, al3 = 0.0f;
        float ah0 = 0.0f, ah1 = 0.0f, ah2 = 0.0f, ah3 = 0.0f;

        for (int b = warp_id; b < n_tiles; b += 16) {
            if (nz_mask && __ldg(nz_mask + static_cast<int64_t>(p) * n_tiles + b) == 0u) continue;
            const float hv = __ldg(h_row + (b << 5) + lane);
            uint32_t nz = __ballot_sync(0xffffffffu, hv > 0.0f);
            if (nz == 0u) continue;

            const uint8_t* tile = w2 + static_cast<size_t>(b) * tile_bytes;
            const uint32_t s_lo4 = __ldg(reinterpret_cast<const uint32_t*>(tile + r_lo));
            const uint32_t s_hi4 = __ldg(reinterpret_cast<const uint32_t*>(tile + r_hi));
            const uint8_t* tile_cols = tile + n_in;

            float tl0 = 0.0f, tl1 = 0.0f, tl2 = 0.0f, tl3 = 0.0f;
            float th0 = 0.0f, th1 = 0.0f, th2 = 0.0f, th3 = 0.0f;

            while (__popc(nz) >= 4) {
                const int c0 = __ffs(nz) - 1; nz &= (nz - 1u);
                const int c1 = __ffs(nz) - 1; nz &= (nz - 1u);
                const int c2 = __ffs(nz) - 1; nz &= (nz - 1u);
                const int c3 = __ffs(nz) - 1; nz &= (nz - 1u);
                const float h0 = __shfl_sync(0xffffffffu, hv, c0);
                const float h1 = __shfl_sync(0xffffffffu, hv, c1);
                const float h2 = __shfl_sync(0xffffffffu, hv, c2);
                const float h3 = __shfl_sync(0xffffffffu, hv, c3);
                const uint32_t w0 = __ldg(reinterpret_cast<const uint32_t*>(tile_cols + static_cast<size_t>(c0) * col_bytes) + col_u32_off);
                const uint32_t w1 = __ldg(reinterpret_cast<const uint32_t*>(tile_cols + static_cast<size_t>(c1) * col_bytes) + col_u32_off);
                const uint32_t w2v = __ldg(reinterpret_cast<const uint32_t*>(tile_cols + static_cast<size_t>(c2) * col_bytes) + col_u32_off);
                const uint32_t w3 = __ldg(reinterpret_cast<const uint32_t*>(tile_cols + static_cast<size_t>(c3) * col_bytes) + col_u32_off);
                decode_accum1(h0, w0, tl0, tl1, tl2, tl3, th0, th1, th2, th3);
                decode_accum1(h1, w1, tl0, tl1, tl2, tl3, th0, th1, th2, th3);
                decode_accum1(h2, w2v, tl0, tl1, tl2, tl3, th0, th1, th2, th3);
                decode_accum1(h3, w3, tl0, tl1, tl2, tl3, th0, th1, th2, th3);
            }
            while (nz != 0u) {
                const int c = __ffs(nz) - 1;
                nz &= (nz - 1u);
                const float hc = __shfl_sync(0xffffffffu, hv, c);
                const uint32_t wv = __ldg(reinterpret_cast<const uint32_t*>(tile_cols + static_cast<size_t>(c) * col_bytes) + col_u32_off);
                decode_accum1(hc, wv, tl0, tl1, tl2, tl3, th0, th1, th2, th3);
            }

            al0 = fmaf(mxfp4_scale(static_cast<uint8_t>(s_lo4 & 0xFFu)), tl0, al0);
            al1 = fmaf(mxfp4_scale(static_cast<uint8_t>((s_lo4 >> 8) & 0xFFu)), tl1, al1);
            al2 = fmaf(mxfp4_scale(static_cast<uint8_t>((s_lo4 >> 16) & 0xFFu)), tl2, al2);
            al3 = fmaf(mxfp4_scale(static_cast<uint8_t>(s_lo4 >> 24)), tl3, al3);
            ah0 = fmaf(mxfp4_scale(static_cast<uint8_t>(s_hi4 & 0xFFu)), th0, ah0);
            ah1 = fmaf(mxfp4_scale(static_cast<uint8_t>((s_hi4 >> 8) & 0xFFu)), th1, ah1);
            ah2 = fmaf(mxfp4_scale(static_cast<uint8_t>((s_hi4 >> 16) & 0xFFu)), th2, ah2);
            ah3 = fmaf(mxfp4_scale(static_cast<uint8_t>(s_hi4 >> 24)), th3, ah3);
        }

        reduce_store(p, al0, al1, al2, al3, ah0, ah1, ah2, ah3, false);
    }
    pdl_launch_dependents();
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
                                  int n_ff, float clamp_scale, int n_groups, const int32_t* d_n_groups, void* stream,
                                  uint32_t* nz_mask) {
    if (n_groups <= 0 || n_ff <= 0 || n_in <= 0) return;
    const int nb = n_in / 32;
    const int iters = (nb + 31) / 32;
    const dim3 grid(static_cast<unsigned>((n_ff + 31) / 32), static_cast<unsigned>(n_groups));
    const dim3 block(256);
    const float inv_scale = 1.0f / clamp_scale;
    auto s = static_cast<cudaStream_t>(stream);
    if (iters == 1) {
        launch_pdl(mxfp4_expert_w1_grouped_fp32_kernel<1>, grid, block, 0, s, x_act, group_blobs, group_offsets,
                   group_tokens, h_fp32, n_in, n_ff, clamp_scale, inv_scale, d_n_groups, nz_mask);
    } else if (iters == 2) {
        launch_pdl(mxfp4_expert_w1_grouped_fp32_kernel<2>, grid, block, 0, s, x_act, group_blobs, group_offsets,
                   group_tokens, h_fp32, n_in, n_ff, clamp_scale, inv_scale, d_n_groups, nz_mask);
    } else if (iters == 3) {
        launch_pdl(mxfp4_expert_w1_grouped_fp32_kernel<3>, grid, block, 0, s, x_act, group_blobs, group_offsets,
                   group_tokens, h_fp32, n_in, n_ff, clamp_scale, inv_scale, d_n_groups, nz_mask);
    } else if (iters == 4) {
        launch_pdl(mxfp4_expert_w1_grouped_fp32_kernel<4>, grid, block, 0, s, x_act, group_blobs, group_offsets,
                   group_tokens, h_fp32, n_in, n_ff, clamp_scale, inv_scale, d_n_groups, nz_mask);
    } else {
        throw std::invalid_argument("mxfp4_expert_w1_grouped_fp32: unsupported n_in > 4096");
    }
    check_cuda(cudaGetLastError(), "mxfp4_expert_w1_grouped_fp32");
}

void mxfp4_expert_w2_colmajor_sparse(const float* h_fp32, const void* const* group_blobs, const int32_t* group_offsets,
                                     const int32_t* group_tokens, const float* group_weights, float* out_latent,
                                     int n_in, int n_ff, int n_groups, const int32_t* d_n_groups,
                                     const int32_t* group_slots, float* out_slots, void* stream,
                                     const uint32_t* nz_mask) {
    if (n_groups <= 0 || n_in <= 0 || n_ff <= 0) return;
    const size_t w1_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_in / 32) * 17;
    const dim3 grid(static_cast<unsigned>((n_in + 255) / 256), static_cast<unsigned>(n_groups));
    const dim3 block(512);
    launch_pdl(mxfp4_expert_w2_colmajor_sparse_kernel, grid, block, 0, static_cast<cudaStream_t>(stream), h_fp32,
               group_blobs, group_offsets, group_tokens, group_weights, out_latent, n_in, n_ff, w1_bytes, d_n_groups,
               group_slots, out_slots, nz_mask);
    check_cuda(cudaGetLastError(), "mxfp4_expert_w2_colmajor_sparse");
}


}  // namespace moengine::kernels
