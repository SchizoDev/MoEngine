#include "models/nemochonk/kernels/dsa_kernels.hpp"

#include "moengine/kernels/pdl.hpp"
#include "models/nemochonk/cache_layout.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace moengine::models::nemochonk::kernels {
namespace {

constexpr int kTopkThreads = 256;
constexpr int kTopkWarps = kTopkThreads / 32;
constexpr int kTopSelThreads = 1024;
constexpr int kTopChunkKeys = 8192;
constexpr int kTopMaxChunks = 32;

constexpr int kMqaSplitChunk = 64;
constexpr int kMqaSplitHeads = 8;
constexpr int kMqaSplitThreads = 256;
constexpr int kMqaSplitWarps = kMqaSplitThreads / 32;

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("nemochonk dsa: ") + what + ": " + cudaGetErrorString(err));
    }
}

/// Cache base pointer either passed directly or loaded from a device pointer-table slot. The slot form keeps captured
/// batch graphs session-agnostic: the slot address is fixed in the graph and its contents are refreshed before launch.
struct CacheRef {
    uint8_t* direct = nullptr;
    uint8_t** slot = nullptr;
    __device__ __forceinline__ uint8_t* get() const { return slot != nullptr ? *slot : direct; }
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}

// The smallest power of two at least max(amax, amax_floor) / 448.0f (0 for 0), clamped below by scale_floor.
__device__ __forceinline__ float pow2_scale(float amax, float amax_floor = 0.0f, float scale_floor = 0.0f) {
    const float eff_amax = fmaxf(amax, amax_floor);
    const float s = fmaxf(eff_amax / 448.0f, scale_floor);
    if (s == 0.0f) return 0.0f;
    if (!isfinite(s)) return 0.0f;
    const uint32_t b = __float_as_uint(s);
    const uint32_t rounded = (b + 0x7FFFFFu) & 0x7F800000u;
    return __uint_as_float(rounded >= 0x7F800000u ? 0x7F000000u : rounded);
}

__device__ __forceinline__ uint8_t to_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float from_e4m3(uint8_t bits) {
    __nv_fp8_e4m3 v;
    v.__x = bits;
    return static_cast<float>(v);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    const uint32_t u = __float_as_uint(x);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint32_t bits) {
    return __uint_as_float(bits << 16);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) { return bf16_bits_to_f32(bits); }

__device__ __forceinline__ void unpack_bf16x8(const uint4& v, float (&out)[8]) {
    out[0] = bf16_bits_to_f32(v.x & 0xffffu);
    out[1] = bf16_bits_to_f32(v.x >> 16);
    out[2] = bf16_bits_to_f32(v.y & 0xffffu);
    out[3] = bf16_bits_to_f32(v.y >> 16);
    out[4] = bf16_bits_to_f32(v.z & 0xffffu);
    out[5] = bf16_bits_to_f32(v.z >> 16);
    out[6] = bf16_bits_to_f32(v.w & 0xffffu);
    out[7] = bf16_bits_to_f32(v.w >> 16);
}

__device__ __forceinline__ uint32_t order_key(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Quantize one row of a 128-element group with a power-of-two scale. `count` is at most 128 and the warp's 32 lanes
// take four values each (lane + 32 * i); the codes are written in natural element order.
__device__ __forceinline__ float quantize_group_4(const float* __restrict__ src, int base, int count,
                                                  uint8_t* __restrict__ dst, int lane, float amax_floor = 0.0f,
                                                  float scale_floor = 0.0f) {
    float x[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int off = lane + 32 * i;
        x[i] = off < count ? src[base + off] : 0.0f;
        amax = fmaxf(amax, fabsf(x[i]));
    }
    const float s = pow2_scale(warp_max(amax), amax_floor, scale_floor);
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int off = lane + 32 * i;
        if (off < count) dst[base + off] = to_e4m3(x[i] * inv);
    }
    return s;
}

// ---- cache appends ----------------------------------------------------------------------------------------------------

template <bool DPOS>
__global__ void kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                const int32_t* __restrict__ d_pos, int pos0, CacheRef cache_ref, int rows,
                                int head_dim, int fmt, float scale_floor) {
    moengine::kernels::pdl_wait();
    const int r = blockIdx.x;
    if (r >= rows) return;
    uint8_t* cache = cache_ref.get();
    const KvFmt f = static_cast<KvFmt>(fmt);
    const bool bf16 = f == KvFmt::Bf16;
    const int groups = (head_dim + kDsaFp8ScaleGroup - 1) / kDsaFp8ScaleGroup;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= 2 * groups) return;
    const bool is_v = warp >= groups;
    const int g = is_v ? warp - groups : warp;
    const int base = g * kDsaFp8ScaleGroup;
    const int count = min(kDsaFp8ScaleGroup, head_dim - base);
    const int pos = DPOS ? (*d_pos + r) : (pos0 + r);
    const int64_t row_bytes = static_cast<int64_t>(dsa_kv_row_bytes(head_dim, bf16));
    uint8_t* row = cache + static_cast<int64_t>(pos) * row_bytes;
    const float* src = (is_v ? v : k) + static_cast<int64_t>(r) * head_dim;
    if (bf16) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(row) + (is_v ? head_dim : 0) + base;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int off = lane + 32 * i;
            if (off < count) dst[off] = f32_to_bf16(src[base + off]);
        }
        return;
    }
    uint8_t* dst = row + (is_v ? head_dim : 0);
    const float s = quantize_group_4(src, base, count, dst, lane, 0.0f, scale_floor);
    if (lane == 0) {
        reinterpret_cast<float*>(row + 2 * head_dim)[(is_v ? groups : 0) + g] = s;
    }
}

template <bool DPOS>
__global__ void idx_store_kernel(const float* __restrict__ src, const int32_t* __restrict__ d_pos, int pos0,
                                 CacheRef cache_ref, int rows, int idx_dim, int fmt, float k_amax_floor) {
    moengine::kernels::pdl_wait();
    const int r = blockIdx.x;
    if (r >= rows) return;
    uint8_t* cache = cache_ref.get();
    const bool bf16 = static_cast<IdxFmt>(fmt) == IdxFmt::Bf16;
    const int groups = (idx_dim + kDsaFp8ScaleGroup - 1) / kDsaFp8ScaleGroup;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= groups) return;
    const int base = warp * kDsaFp8ScaleGroup;
    const int count = min(kDsaFp8ScaleGroup, idx_dim - base);
    const int pos = DPOS ? (*d_pos + r) : (pos0 + r);
    const int64_t row_bytes = static_cast<int64_t>(dsa_idx_row_bytes(idx_dim, bf16));
    uint8_t* row = cache + static_cast<int64_t>(pos) * row_bytes;
    const float* row_src = src + static_cast<int64_t>(r) * idx_dim;
    if (bf16) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(row) + base;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int off = lane + 32 * i;
            if (off < count) dst[off] = f32_to_bf16(row_src[base + off]);
        }
        return;
    }
    const float s = quantize_group_4(row_src, base, count, row, lane, k_amax_floor, 0.0f);
    if (lane == 0) reinterpret_cast<float*>(row + idx_dim)[warp] = s;
}

__global__ void fill_causal_indices_kernel(int32_t* __restrict__ topk_indices, int* __restrict__ topk_counts, int T,
                                           int pos0, int topk) {
    moengine::kernels::pdl_wait();
    const int t = blockIdx.y;
    const int cur_len = pos0 + t + 1;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        topk_counts[t] = (cur_len < topk) ? cur_len : topk;
    }
    if (cur_len > topk) return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < cur_len) topk_indices[static_cast<int64_t>(t) * topk + j] = j;
}

__global__ void fill_causal_indices_dpos_kernel(int32_t* __restrict__ topk_indices, int* __restrict__ topk_counts,
                                                int T, const int32_t* __restrict__ d_pos, int topk) {
    moengine::kernels::pdl_wait();
    const int t = blockIdx.y;
    const int cur_len = (*d_pos) + t + 1;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        topk_counts[t] = (cur_len < topk) ? cur_len : topk;
    }
    if (cur_len > topk) return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < cur_len) topk_indices[static_cast<int64_t>(t) * topk + j] = j;
}

// ---- indexer scoring (Blackwell mma_e4m3 Tensor Core) -----------------------------------------------------------------

__device__ __forceinline__ void mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Grid (key tiles of 128, row groups of 16): 4 warps = 128 threads. Each warp scores 4 query rows (16 head rows)
// against 128 keys using mma_e4m3. Q is quantized per 128-dim head with pow2_scale(amax) in shared memory on load.
constexpr int kTcIdxHeads = 4;
constexpr int kTcIdxDim = 128;
constexpr int kTcScoreKeys = 128;
constexpr int kTcScoreWarps = 4;
constexpr int kTcScoreRows = kTcScoreWarps * 16 / kTcIdxHeads;  // 16 rows/CTA
constexpr int kTcScoreLd = kTcIdxDim + 16;                      // 144 B/row -> bank-conflict-free 32-bit loads

template <bool DPOS>
__global__ void __launch_bounds__(kTcScoreWarps * 32) dsa_indexer_score_mma_e4m3_kernel(
    const float* __restrict__ idx_q, const float* __restrict__ idx_w, CacheRef idx_k_ref,
    float* __restrict__ scores, int rows, const int32_t* __restrict__ d_pos, int pos0_arg, int max_ctx, int topk,
    float w_scale, float q_amax_floor) {
    moengine::kernels::pdl_wait();
    const uint8_t* idx_k_cache = idx_k_ref.get();
    const int pos0 = DPOS ? *d_pos : pos0_arg;
    const int r0 = static_cast<int>(blockIdx.y) * kTcScoreRows;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t key0 = static_cast<int64_t>(blockIdx.x) * kTcScoreKeys;
    const int r_end = min(rows, r0 + kTcScoreRows);
    if (r0 >= rows) return;
    const int64_t max_n = static_cast<int64_t>(pos0) + r_end;
    if (max_n <= topk || key0 >= max_n) return;

    __shared__ __align__(16) uint8_t sa[kTcScoreRows * kTcIdxHeads][kTcScoreLd];
    __shared__ float sqw[kTcScoreRows * kTcIdxHeads];
    __shared__ __align__(16) uint8_t sb[kTcScoreKeys][kTcScoreLd];
    __shared__ float sks[kTcScoreKeys];

    // Stage Q: each warp quantizes 16 (row, head) entries (4 rows * 4 heads = 64 total across 4 warps).
    for (int ar = warp; ar < kTcScoreRows * kTcIdxHeads; ar += kTcScoreWarps) {
        const int r = r0 + (ar >> 2);
        const int h = ar & 3;
        uint32_t w4 = 0;
        if (r < rows) {
            const float* qp = idx_q + (static_cast<size_t>(r) * kTcIdxHeads + h) * kTcIdxDim;
            const float4 q4 = reinterpret_cast<const float4*>(qp)[lane];
            const float raw[4] = {q4.x, q4.y, q4.z, q4.w};
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(raw[i]));
            const float qs = pow2_scale(warp_max(amax), q_amax_floor, 0.0f);
            const float inv = qs == 0.0f ? 0.0f : 1.0f / qs;
            w4 = static_cast<uint32_t>(to_e4m3(raw[0] * inv)) |
                 (static_cast<uint32_t>(to_e4m3(raw[1] * inv)) << 8) |
                 (static_cast<uint32_t>(to_e4m3(raw[2] * inv)) << 16) |
                 (static_cast<uint32_t>(to_e4m3(raw[3] * inv)) << 24);
            if (lane == 0) sqw[ar] = idx_w[static_cast<size_t>(r) * kTcIdxHeads + h] * w_scale * qs;
        } else if (lane == 0) {
            sqw[ar] = 0.0f;
        }
        *reinterpret_cast<uint32_t*>(&sa[ar][4 * lane]) = w4;
    }

    // Stage K tile: 128 keys * (32 u32 words of E4M3 + 1 u32 float scale).
    const size_t idx_row_b = dsa_idx_row_bytes(kTcIdxDim);
    for (int i = threadIdx.x; i < kTcScoreKeys * (kTcIdxDim / 4 + 1); i += kTcScoreWarps * 32) {
        const int kk = i / (kTcIdxDim / 4 + 1);
        const int c = i % (kTcIdxDim / 4 + 1);
        const int64_t key = key0 + kk;
        const uint32_t w = (key < max_n)
                               ? *reinterpret_cast<const uint32_t*>(idx_k_cache + static_cast<size_t>(key) * idx_row_b +
                                                                    4 * c)
                               : 0u;
        if (c < kTcIdxDim / 4) {
            *reinterpret_cast<uint32_t*>(&sb[kk][4 * c]) = w;
        } else {
            sks[kk] = __uint_as_float(w);
        }
    }
    __syncthreads();

    const int g = lane >> 2;
    const int t = lane & 3;
    float acc[kTcScoreKeys / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < kTcIdxDim / 32; ++ks) {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 4 * t]);
        a[1] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 4 * t]);
        a[2] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 16 + 4 * t]);
        a[3] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
        for (int j = 0; j < kTcScoreKeys / 8; ++j) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 4 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 16 + 4 * t]);
            mma_e4m3(acc[j], a, b0, b1);
        }
    }

    const int h = g & 3;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r_loc = warp * (16 / kTcIdxHeads) + (g >> 2) + 2 * half;
        const int r = r0 + r_loc;
        const int64_t n = (r < rows) ? (static_cast<int64_t>(pos0) + r + 1) : 0;
        const bool live = (r < rows) && (n > topk);
        const float w = live ? sqw[r_loc * kTcIdxHeads + h] : 0.0f;
#pragma unroll
        for (int j = 0; j < kTcScoreKeys / 8; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = w * fmaxf(acc[j][2 * half + e], 0.0f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int kk = j * 8 + 2 * t + e;
                if (h == 0 && live && key0 + kk < n) {
                    scores[static_cast<size_t>(r) * max_ctx + key0 + kk] = v * sks[kk];
                }
            }
        }
    }
}

// ---- sparse MQA (Blackwell mma_bf16 Tensor Core) ----------------------------------------------------------------------

constexpr int kTcAttnThreads = 256;
constexpr int kTcAttnKeys = 32;
constexpr int kTcAttnChunk = 64;
constexpr int kTcAttnMaxHeads = 16;
constexpr int kTcAttnHeadDim = 256;
constexpr int kTcKvLd = kTcAttnHeadDim + 8;  // 528 B/row: bank-conflict-free ldmatrix
constexpr int kTcPLd = kTcAttnKeys + 8;

__device__ __forceinline__ uint32_t pack_bf16_pair(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <bool BF16>
__device__ __forceinline__ uint2 kv_bf16x4(const uint8_t* row, int part, int i) {
    if constexpr (BF16) {
        return *reinterpret_cast<const uint2*>(row + 2 * (static_cast<size_t>(part) * kTcAttnHeadDim + i));
    } else {
        const uint32_t c4 = *reinterpret_cast<const uint32_t*>(row + part * kTcAttnHeadDim + i);
        const float x0 = from_e4m3(static_cast<uint8_t>(c4 & 0xffu));
        const float x1 = from_e4m3(static_cast<uint8_t>((c4 >> 8) & 0xffu));
        const float x2 = from_e4m3(static_cast<uint8_t>((c4 >> 16) & 0xffu));
        const float x3 = from_e4m3(static_cast<uint8_t>((c4 >> 24) & 0xffu));
        return make_uint2(pack_bf16_pair(x0, x1), pack_bf16_pair(x2, x3));
    }
}

struct TcAttnSmem {
    __nv_bfloat16 k[kTcAttnKeys][kTcKvLd];
    __nv_bfloat16 v[kTcAttnKeys][kTcKvLd];
    __nv_bfloat16 p[2][kTcAttnMaxHeads][kTcPLd];
    float s[2][kTcAttnMaxHeads][kTcAttnKeys];
    float ks[2][kTcAttnKeys], vs[2][kTcAttnKeys];
    float m[kTcAttnMaxHeads], l[kTcAttnMaxHeads], alpha[kTcAttnMaxHeads];
};

// Grid (chunk, local_row): processes kTcAttnChunk (64) selected keys of row r0 + blockIdx.y on BF16 Tensor Cores.
// When `stage_kv != nullptr`, non-negative `sel` entries index contiguous VRAM-staged rows (`stage_kv[idx]`), while
// negative entries index the backing cache (`kv_cache[~idx]`) for VRAM-resident segments or staging-cap overflow.
template <bool BF16, bool SEGS = false>
__global__ void __launch_bounds__(kTcAttnThreads) dsa_sparse_mqa_256_mma_bf16_kernel(
    const float* __restrict__ q, CacheRef kv_ref, const int32_t* __restrict__ topk_indices,
    const int* __restrict__ topk_counts, int n_q_heads, int topk_stride, int n_chunks, float scale,
    float* __restrict__ partial_o, float* __restrict__ partial_ml, int r0, DsaSegTable segs = {},
    const uint8_t* __restrict__ stage_kv = nullptr) {
    moengine::kernels::pdl_wait();
    const int rs = static_cast<int>(blockIdx.y);
    const int r = r0 + rs;
    const uint8_t* kv_cache = nullptr;
    if constexpr (SEGS) {
        int s = 0;
        while (s + 1 < segs.n && r >= segs.row0[s + 1]) ++s;
        kv_cache = segs.caches[s];
    } else {
        kv_cache = kv_ref.get();
    }
    const int c = static_cast<int>(blockIdx.x);
    const int n_sel = topk_counts[r];
    const int k0 = c * kTcAttnChunk;
    const int k1 = min(n_sel, k0 + kTcAttnChunk);
    const size_t base_ml = (static_cast<size_t>(rs) * n_chunks + c) * kTcAttnMaxHeads;
    if (k0 >= n_sel) {
        if (threadIdx.x < n_q_heads) {
            partial_ml[(base_ml + threadIdx.x) * 2] = -INFINITY;
            partial_ml[(base_ml + threadIdx.x) * 2 + 1] = 0.0f;
        }
        return;
    }

    constexpr size_t rb = dsa_kv_row_bytes(kTcAttnHeadDim, BF16);
    const int32_t* sel = topk_indices + static_cast<size_t>(stage_kv != nullptr ? rs : r) * topk_stride;
    __shared__ __align__(16) TcAttnSmem sm;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int grp = warp >> 2;
    const int wq = warp & 3;

    uint32_t qa[8][4];
    {
        const float* qr = q + static_cast<size_t>(r) * n_q_heads * kTcAttnHeadDim;
        auto at = [&](int h, int d) { return h < n_q_heads ? qr[static_cast<size_t>(h) * kTcAttnHeadDim + d] : 0.0f; };
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d = grp * 128 + ks * 16 + 2 * t;
            qa[ks][0] = pack_bf16_pair(at(g, d), at(g, d + 1));
            qa[ks][1] = pack_bf16_pair(at(g + 8, d), at(g + 8, d + 1));
            qa[ks][2] = pack_bf16_pair(at(g, d + 8), at(g, d + 9));
            qa[ks][3] = pack_bf16_pair(at(g + 8, d + 8), at(g + 8, d + 9));
        }
    }
    if (threadIdx.x < kTcAttnMaxHeads) {
        sm.m[threadIdx.x] = -INFINITY;
        sm.l[threadIdx.x] = 0.0f;
    }
    float o[4][4] = {};

    for (int t0 = k0; t0 < k1; t0 += kTcAttnKeys) {
        const int nt = min(kTcAttnKeys, k1 - t0);
        for (int i = threadIdx.x; i < kTcAttnKeys * 2 * (kTcAttnHeadDim / 4); i += kTcAttnThreads) {
            const int kk = i / (2 * (kTcAttnHeadDim / 4));
            const int part = (i / (kTcAttnHeadDim / 4)) & 1;
            const int e = 4 * (i % (kTcAttnHeadDim / 4));
            uint2 w = make_uint2(0u, 0u);
            if (kk < nt) {
                const int32_t raw_key = sel[t0 + kk];
                const uint8_t* row_ptr = (stage_kv != nullptr && raw_key >= 0)
                                             ? (stage_kv + static_cast<size_t>(raw_key) * rb)
                                             : (kv_cache + static_cast<size_t>(raw_key >= 0 ? raw_key : ~raw_key) * rb);
                w = kv_bf16x4<BF16>(row_ptr, part, e);
            }
            *reinterpret_cast<uint2*>(part ? &sm.v[kk][e] : &sm.k[kk][e]) = w;
        }
        if (threadIdx.x < kTcAttnKeys * 4) {
            const int kk = threadIdx.x >> 2;
            const int j = threadIdx.x & 3;
            float sc = 0.0f;
            if (kk < nt) {
                if constexpr (BF16) {
                    sc = 1.0f;
                } else {
                    const int32_t raw_key = sel[t0 + kk];
                    const uint8_t* row_ptr = (stage_kv != nullptr && raw_key >= 0)
                                                 ? (stage_kv + static_cast<size_t>(raw_key) * rb)
                                                 : (kv_cache + static_cast<size_t>(raw_key >= 0 ? raw_key : ~raw_key) * rb);
                    sc = reinterpret_cast<const float*>(row_ptr + 2 * kTcAttnHeadDim)[j];
                }
            }
            (j < 2 ? sm.ks[j] : sm.vs[j - 2])[kk] = sc;
        }
        __syncthreads();

        {
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1;
                ldsm_x2(b0, b1, &sm.k[wq * 8 + (lane & 7)][grp * 128 + ks * 16 + ((lane >> 3) & 1) * 8]);
                mma_bf16(acc, qa[ks], b0, b1);
            }
            const int kk = wq * 8 + 2 * t;
            sm.s[grp][g][kk] = acc[0] * sm.ks[grp][kk];
            sm.s[grp][g][kk + 1] = acc[1] * sm.ks[grp][kk + 1];
            sm.s[grp][g + 8][kk] = acc[2] * sm.ks[grp][kk];
            sm.s[grp][g + 8][kk + 1] = acc[3] * sm.ks[grp][kk + 1];
        }
        __syncthreads();

        {
            const int h = threadIdx.x >> 4;
            const int kp = (threadIdx.x & 15) * 2;
            float sv[2], mx = -INFINITY;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                sv[e] = (h < n_q_heads && kp + e < nt) ? (sm.s[0][h][kp + e] + sm.s[1][h][kp + e]) * scale : -INFINITY;
                mx = fmaxf(mx, sv[e]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
            const float mo = sm.m[h];
            const float mn = fmaxf(mo, mx);
            float ps = 0.0f;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float pv = (sv[e] == -INFINITY) ? 0.0f : expf(sv[e] - mn);
                ps += pv;
                sm.p[0][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[0][kp + e]);
                sm.p[1][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[1][kp + e]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
            __syncwarp();
            if ((threadIdx.x & 15) == 0) {
                const float a = (mo == -INFINITY) ? 0.0f : expf(mo - mn);
                sm.alpha[h] = a;
                sm.l[h] = sm.l[h] * a + ps;
                sm.m[h] = mn;
            }
        }
        __syncthreads();

        {
            const float a0 = sm.alpha[g];
            const float a1 = sm.alpha[g + 8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j][0] *= a0;
                o[j][1] *= a0;
                o[j][2] *= a1;
                o[j][3] *= a1;
            }
#pragma unroll
            for (int ks = 0; ks < kTcAttnKeys / 16; ++ks) {
                uint32_t pa[4];
                ldsm_x4(pa, &sm.p[grp][lane & 15][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1;
                    ldsm_x2_t(b0, b1, &sm.v[ks * 16 + (lane & 15)][grp * 128 + wq * 32 + j * 8]);
                    mma_bf16(o[j], pa, b0, b1);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
        if (g < n_q_heads) {
            *reinterpret_cast<float2*>(partial_o + (base_ml + g) * kTcAttnHeadDim + d) = make_float2(o[j][0], o[j][1]);
        }
        if (g + 8 < n_q_heads) {
            *reinterpret_cast<float2*>(partial_o + (base_ml + g + 8) * kTcAttnHeadDim + d) =
                make_float2(o[j][2], o[j][3]);
        }
    }
    if (threadIdx.x < n_q_heads) {
        partial_ml[(base_ml + threadIdx.x) * 2] = sm.m[threadIdx.x];
        partial_ml[(base_ml + threadIdx.x) * 2 + 1] = sm.l[threadIdx.x];
    }
}

__global__ void __launch_bounds__(kTcAttnThreads) dsa_sparse_mqa_256_mma_bf16_merge_kernel(
    const int* __restrict__ topk_counts, int n_q_heads, int n_chunks, const float* __restrict__ partial_o,
    const float* __restrict__ partial_ml, float* __restrict__ out, int r0) {
    moengine::kernels::pdl_wait();
    const int h = static_cast<int>(blockIdx.x);
    const int rs = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (h >= n_q_heads || d >= kTcAttnHeadDim) return;
    const int r = r0 + rs;
    const int n_sel = topk_counts[r];
    const int nc = min(n_chunks, (n_sel + kTcAttnChunk - 1) / kTcAttnChunk);
    __shared__ float s_w[64];
    __shared__ float s_L;
    if (d == 0) {
        float M = -INFINITY;
        for (int c = 0; c < nc; ++c) {
            const size_t pi = (static_cast<size_t>(rs) * n_chunks + c) * kTcAttnMaxHeads + h;
            M = fmaxf(M, partial_ml[pi * 2]);
        }
        float L = 0.0f;
        for (int c = 0; c < nc; ++c) {
            const size_t pi = (static_cast<size_t>(rs) * n_chunks + c) * kTcAttnMaxHeads + h;
            const float mc = partial_ml[pi * 2];
            const float lc = partial_ml[pi * 2 + 1];
            const float a = (lc > 0.0f) ? expf(mc - M) : 0.0f;
            if (c < 64) s_w[c] = a;
            L += lc * a;
        }
        s_L = L;
    }
    __syncthreads();
    const float L = s_L;
    if (!(L > 0.0f)) {
        out[(static_cast<size_t>(r) * n_q_heads + h) * kTcAttnHeadDim + d] = 0.0f;
        return;
    }
    float O = 0.0f;
    if (nc <= 64) {
        for (int c = 0; c < nc; ++c) {
            const float a = s_w[c];
            if (a > 0.0f) {
                const size_t pi = (static_cast<size_t>(rs) * n_chunks + c) * kTcAttnMaxHeads + h;
                O += partial_o[pi * kTcAttnHeadDim + d] * a;
            }
        }
    } else {
        float M = -INFINITY;
        for (int c = 0; c < nc; ++c) {
            const size_t pi = (static_cast<size_t>(rs) * n_chunks + c) * kTcAttnMaxHeads + h;
            M = fmaxf(M, partial_ml[pi * 2]);
        }
        for (int c = 0; c < nc; ++c) {
            const size_t pi = (static_cast<size_t>(rs) * n_chunks + c) * kTcAttnMaxHeads + h;
            const float lc = partial_ml[pi * 2 + 1];
            if (lc > 0.0f) O += partial_o[pi * kTcAttnHeadDim + d] * expf(partial_ml[pi * 2] - M);
        }
    }
    out[(static_cast<size_t>(r) * n_q_heads + h) * kTcAttnHeadDim + d] = O / L;
}

// Generic FP8 indexer scorer for other geometries. Each thread quantizes a head's Q values per 128-dim group itself.
__global__ void dsa_indexer_score_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_w,
                                         CacheRef idx_k_ref, float* __restrict__ scores, int pos0,
                                         int max_ctx, int n_idx_heads, int idx_dim, int topk, float w_scale,
                                         float q_amax_floor) {
    moengine::kernels::pdl_wait();
    const uint8_t* idx_k_cache = idx_k_ref.get();
    const int t = blockIdx.y;
    const int cur_len = pos0 + t + 1;
    if (cur_len <= topk) return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= cur_len) return;

    const float* q_t = idx_q + static_cast<int64_t>(t) * n_idx_heads * idx_dim;
    const float* w_t = idx_w + static_cast<int64_t>(t) * n_idx_heads;
    const int64_t row_bytes = static_cast<int64_t>(dsa_idx_row_bytes(idx_dim, false));
    const uint8_t* krow = idx_k_cache + static_cast<int64_t>(j) * row_bytes;
    const int groups = (idx_dim + kDsaFp8ScaleGroup - 1) / kDsaFp8ScaleGroup;
    const float* kscales = reinterpret_cast<const float*>(krow + idx_dim);

    float total = 0.0f;
    for (int h = 0; h < n_idx_heads; ++h) {
        const float* q_h = q_t + h * idx_dim;
        float head_dot = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const int base = g * kDsaFp8ScaleGroup;
            const int end = min(idx_dim, base + kDsaFp8ScaleGroup);
            float amax = 0.0f;
            for (int d = base; d < end; ++d) amax = fmaxf(amax, fabsf(q_h[d]));
            const float qs = pow2_scale(amax, q_amax_floor, 0.0f);
            const float inv = qs == 0.0f ? 0.0f : 1.0f / qs;
            float dot = 0.0f;
            for (int d = base; d < end; ++d) {
                const float qc = from_e4m3(to_e4m3(q_h[d] * inv));
                dot = fmaf(qc, from_e4m3(krow[d]), dot);
            }
            head_dot += dot * (qs * kscales[g]);
        }
        total = fmaf(w_t[h] * w_scale, fmaxf(0.0f, head_dot), total);
    }
    scores[static_cast<int64_t>(t) * max_ctx + j] = total;
}

// Unquantized BF16 indexer Q/K scorer matching upstream `indexer.py` when `fp8_indexer=false`:
// K rows are stored as BF16 `[idx_dim]` (no scales); Q is rounded to BF16 and dotted in FP32.
template <bool DPOS>
__global__ void dsa_indexer_score_bf16_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_w,
                                              CacheRef idx_k_ref, float* __restrict__ scores,
                                              const int32_t* __restrict__ d_pos, int pos0_arg, int max_ctx,
                                              int n_idx_heads, int idx_dim, int topk, float w_scale) {
    moengine::kernels::pdl_wait();
    const uint8_t* idx_k_cache = idx_k_ref.get();
    const int pos0 = DPOS ? *d_pos : pos0_arg;
    const int t = blockIdx.y;
    const int cur_len = pos0 + t + 1;
    if (cur_len <= topk) return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= cur_len) return;

    const float* q_t = idx_q + static_cast<int64_t>(t) * n_idx_heads * idx_dim;
    const float* w_t = idx_w + static_cast<int64_t>(t) * n_idx_heads;
    const int64_t row_bytes = static_cast<int64_t>(dsa_idx_row_bytes(idx_dim, true));
    const uint16_t* krow = reinterpret_cast<const uint16_t*>(idx_k_cache + static_cast<int64_t>(j) * row_bytes);

    float total = 0.0f;
    for (int h = 0; h < n_idx_heads; ++h) {
        const float* q_h = q_t + h * idx_dim;
        float head_dot = 0.0f;
        for (int d = 0; d < idx_dim; ++d) {
            const float qv = bf16_to_f32(f32_to_bf16(q_h[d]));
            const float kv = bf16_to_f32(krow[d]);
            head_dot = fmaf(qv, kv, head_dot);
        }
        total = fmaf(w_t[h] * w_scale, fmaxf(0.0f, head_dot), total);
    }
    scores[static_cast<int64_t>(t) * max_ctx + j] = total;
}

// ---- deterministic top-k selection ------------------------------------------------------------------------------------

template <typename Op>
__device__ __forceinline__ void for_each_score4(const float* row, int n, int start, int stride, Op op) {
    const int n4 = n >> 2;
    const int tail = n4 << 2;
    if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) {
        const float4* r4 = reinterpret_cast<const float4*>(row);
        for (int i = start; i < n4; i += stride) {
            const float4 v = r4[i];
            const int j = i << 2;
            op(v.x, j);
            op(v.y, j + 1);
            op(v.z, j + 2);
            op(v.w, j + 3);
        }
        for (int j = tail + start; j < n; j += stride) op(row[j], j);
    } else {
        for (int j = start; j < n; j += stride) op(row[j], j);
    }
}

struct HistScoreOp {
    uint32_t* hist;
    int pass;
    int shift;
    uint32_t prefix;
    __device__ __forceinline__ void operator()(float v, int) const {
        const uint32_t key = order_key(v);
        if (pass > 0 && (key >> (shift + 8)) != (prefix >> (shift + 8))) return;
        atomicAdd(&hist[(key >> shift) & 255u], 1u);
    }
};

// Deterministic collection of the keys above the radix threshold and the first `want` ties in ascending position
// order, matching upstream basalt's sdsa.cu. Every thread participates in the chunk ballots and barriers.
template <int THREADS>
__device__ __forceinline__ void collect_topk_deterministic(const float* __restrict__ row, int64_t n, uint32_t thr,
                                                           uint32_t want, int32_t* __restrict__ out, int* s_wt,
                                                           int* s_wc) {
    constexpr int NW = THREADS / 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const unsigned lt_mask = (1u << lane) - 1u;
    int ties_taken = 0;
    int base = 0;
    for (int64_t c0 = 0; c0 < n; c0 += THREADS) {
        const int64_t i = c0 + tid;
        const uint32_t k = i < n ? order_key(row[i]) : 0u;
        const bool above = i < n && k > thr;
        const bool tie = i < n && k == thr;
        const unsigned tb = __ballot_sync(0xffffffffu, tie);
        if (lane == 0) s_wt[w] = __popc(tb);
        __syncthreads();
        int before_t = 0, all_t = 0;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            if (j < w) before_t += s_wt[j];
            all_t += s_wt[j];
        }
        const int my_t = ties_taken + before_t + __popc(tb & lt_mask);
        const bool take = above || (tie && my_t < static_cast<int>(want));
        const unsigned kb = __ballot_sync(0xffffffffu, take);
        if (lane == 0) s_wc[w] = __popc(kb);
        __syncthreads();
        int before = 0, total = 0;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            if (j < w) before += s_wc[j];
            total += s_wc[j];
        }
        if (take) out[base + before + __popc(kb & lt_mask)] = static_cast<int32_t>(i);
        ties_taken += all_t;
        base += total;
        __syncthreads();
    }
}

// Select top-k positions per token when cur_len > topk via four-pass 8-bit radix select, then collect in position
// order.
template <bool DPOS>
__global__ void __launch_bounds__(kTopkThreads) dsa_indexer_select_topk_kernel(
    const float* __restrict__ scores, int32_t* __restrict__ topk_indices, const int32_t* __restrict__ d_pos,
    int pos0_arg, int max_ctx, int topk) {
    moengine::kernels::pdl_wait();
    const int pos0 = DPOS ? *d_pos : pos0_arg;
    const int t = blockIdx.x;
    const int cur_len = pos0 + t + 1;
    if (cur_len <= topk) return;
    const int tid = threadIdx.x;
    const float* row = scores + static_cast<int64_t>(t) * max_ctx;
    int32_t* out = topk_indices + static_cast<int64_t>(t) * topk;
    const int wid = tid >> 5;

    __shared__ uint32_t s_hist[kTopkWarps][256];
    __shared__ uint32_t s_total[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_need;
    __shared__ int s_wt[kTopkWarps];
    __shared__ int s_wc[kTopkWarps];

    if (tid == 0) {
        s_prefix = 0u;
        s_need = topk;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        for (int i = tid; i < kTopkWarps * 256; i += blockDim.x) {
            reinterpret_cast<uint32_t*>(s_hist)[i] = 0u;
        }
        __syncthreads();
        const int shift = 24 - 8 * pass;
        const HistScoreOp op{&s_hist[wid][0], pass, shift, s_prefix};
        for_each_score4(row, cur_len, tid, blockDim.x, op);
        __syncthreads();
        for (int bin = tid; bin < 256; bin += blockDim.x) {
            uint32_t sum = 0;
#pragma unroll
            for (int w = 0; w < kTopkWarps; ++w) sum += s_hist[w][bin];
            s_total[bin] = sum;
        }
        __syncthreads();
        if (tid == 0) {
            const uint32_t prefix = (pass == 0) ? 0u : s_prefix;
            const int need = s_need;
            int cum = 0;
            int sel = 0;
            for (int b = 255; b >= 0; --b) {
                const int c = static_cast<int>(s_total[b]);
                if (cum + c >= need) {
                    sel = b;
                    break;
                }
                cum += c;
            }
            s_need = need - cum;
            s_prefix = prefix | (static_cast<uint32_t>(sel) << shift);
        }
        __syncthreads();
    }

    const uint32_t thr = s_prefix;
    const uint32_t want = static_cast<uint32_t>(s_need);
    collect_topk_deterministic<kTopkThreads>(row, cur_len, thr, want, out, s_wt, s_wc);
}

// Long rows are split per row into chunks so more blocks work on them: each chunk selects its own top-k
// candidates as (order_key, position) in position order, and one block selects the top-k of the chunks' candidates.
// A key in the row's top-k is in its own chunk's top-k and candidate order preserves original positions, so this
// returns exactly the single-block selection in the same order.
struct TopSelShared {
    uint32_t hist[256];
    uint32_t prefix, want;
    int warp_cnt[kTopSelThreads / 32];
    int wt[kTopSelThreads / 32];
    int base;
};

template <class Elem, class Out>
__device__ __forceinline__ void top_select(TopSelShared& sm, int64_t n, uint32_t take, Elem elem, Out out) {
    uint32_t pre = 0, mask = 0, want = take;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += kTopSelThreads) sm.hist[i] = 0;
        __syncthreads();
        for (int64_t i = threadIdx.x; i < n; i += kTopSelThreads) {
            uint32_t k;
            if (elem(i, k) && (k & mask) == pre) atomicAdd(&sm.hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t acc = 0;
            int d = 255;
            for (; d > 0; --d) {
                if (acc + sm.hist[d] >= want) break;
                acc += sm.hist[d];
            }
            sm.prefix = pre | (static_cast<uint32_t>(d) << shift);
            sm.want = want - acc;
        }
        __syncthreads();
        pre = sm.prefix;
        want = sm.want;
        mask |= 255u << shift;
        __syncthreads();
    }
    const uint32_t thr = pre;
    if (threadIdx.x == 0) sm.base = 0;
    __syncthreads();
    int ties_taken = 0;
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const unsigned lt = (1u << lane) - 1u;
    for (int64_t c0 = 0; c0 < n; c0 += kTopSelThreads) {
        const int64_t i = c0 + threadIdx.x;
        uint32_t k = 0;
        const bool valid = i < n && elem(i, k);
        const bool above = valid && k > thr;
        const bool tie = valid && k == thr;
        const unsigned tb = __ballot_sync(0xffffffffu, tie);
        if (lane == 0) sm.wt[w] = __popc(tb);
        __syncthreads();
        int before_t = 0, all_t = 0;
#pragma unroll
        for (int j = 0; j < kTopSelThreads / 32; ++j) {
            if (j < w) before_t += sm.wt[j];
            all_t += sm.wt[j];
        }
        const int my_t = ties_taken + before_t + __popc(tb & lt);
        const bool keep = above || (tie && my_t < static_cast<int>(want));
        const unsigned kb = __ballot_sync(0xffffffffu, keep);
        __syncthreads();
        if (lane == 0) sm.warp_cnt[w] = __popc(kb);
        __syncthreads();
        int before = 0, total = 0;
#pragma unroll
        for (int j = 0; j < kTopSelThreads / 32; ++j) {
            if (j < w) before += sm.warp_cnt[j];
            total += sm.warp_cnt[j];
        }
        if (keep) out(sm.base + before + __popc(kb & lt), i);
        ties_taken += all_t;
        __syncthreads();
        if (threadIdx.x == 0) sm.base += total;
        __syncthreads();
    }
}

template <bool DPOS>
__global__ void __launch_bounds__(kTopSelThreads) dsa_indexer_select_topk_chunk_kernel(
    const float* __restrict__ scores, int64_t ld, const int32_t* __restrict__ d_pos, int pos0_arg, int topk,
    int chunk_keys, int chunks, uint64_t* __restrict__ cand, int* __restrict__ count) {
    moengine::kernels::pdl_wait();
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int pos0 = DPOS ? *d_pos : pos0_arg;
    const int64_t n = static_cast<int64_t>(pos0) + t + 1;
    const int64_t c0 = static_cast<int64_t>(c) * chunk_keys;
    if (n <= topk || c0 >= n) return;
    const int64_t m = (n - c0) < static_cast<int64_t>(chunk_keys) ? (n - c0) : static_cast<int64_t>(chunk_keys);
    const uint32_t take = static_cast<uint32_t>(m < static_cast<int64_t>(topk) ? m : topk);
    const float* s = scores + static_cast<int64_t>(t) * ld + c0;
    uint64_t* o = cand + (static_cast<size_t>(t) * chunks + c) * topk;
    if (threadIdx.x == 0) count[static_cast<size_t>(t) * chunks + c] = static_cast<int>(take);
    __shared__ TopSelShared sm;
    top_select(
        sm, m, take, [&](int64_t i, uint32_t& k) { k = order_key(s[i]); return true; },
        [&](int rank, int64_t i) { o[rank] = (static_cast<uint64_t>(order_key(s[i])) << 32) | static_cast<uint32_t>(c0 + i); });
}

template <bool DPOS>
__global__ void __launch_bounds__(kTopSelThreads) dsa_indexer_select_topk_merge_kernel(
    int32_t* __restrict__ topk_indices, const int32_t* __restrict__ d_pos, int pos0_arg, int topk, int chunk_keys,
    int chunks, const uint64_t* __restrict__ cand, const int* __restrict__ count) {
    moengine::kernels::pdl_wait();
    const int t = blockIdx.x;
    const int pos0 = DPOS ? *d_pos : pos0_arg;
    const int64_t n = static_cast<int64_t>(pos0) + t + 1;
    if (n <= topk) return;
    const int used = static_cast<int>((n + chunk_keys - 1) / chunk_keys);
    const uint64_t* cr = cand + static_cast<size_t>(t) * chunks * topk;
    const int* nr = count + static_cast<size_t>(t) * chunks;
    int32_t* out = topk_indices + static_cast<int64_t>(t) * topk;
    __shared__ TopSelShared sm;
    top_select(
        sm, static_cast<int64_t>(used) * topk, static_cast<uint32_t>(topk),
        [&](int64_t i, uint32_t& k) {
            const int c = static_cast<int>(i / topk);
            const int j = static_cast<int>(i - static_cast<int64_t>(c) * topk);
            if (j >= nr[c]) return false;
            k = static_cast<uint32_t>(cr[i] >> 32);
            return true;
        },
        [&](int rank, int64_t i) { out[rank] = static_cast<int32_t>(cr[i] & 0xffffffffu); });
}

// ---- Fused sampled-cutoff + 4-panel grouped FP8 Tensor-Core DSA indexer (Issue #238 Phase 4) -------------------------
// Eliminates global [bt, max_len] FP32 score writes/reads on long prompts (>= 8192 keys):
//   1. Sample 32 evenly-spaced 128-key blocks (4096 keys) across 4 query panels (up to 64 rows) per K-tile load.
//   2. Pick a conservative per-row order_key cutoff in shared memory (handles negative scores identically).
//   3. Score all causal keys in 4-panel groups (reusing each 128-key K-tile 4x) and emit only keys >= cutoff.
//   4. Select exact top-k with exact lowest-position tie-breaking and shared-memory bitonic position sort;
//      any rare underflow/overflow row triggers a zero-host-sync conditional fallback to exact full score+select.

constexpr int kFusedMaxPanels = 4;
constexpr int kFusedMaxBatch = kTcScoreRows * kFusedMaxPanels;  // 64 query rows per 128-key tile load
constexpr int kFusedSampleBlocks = 64;
constexpr int kFusedSampleKeys = kFusedSampleBlocks * kTcScoreKeys;  // 8192 sampled keys per row (keeps ~0% retries to 1M)
constexpr int kFusedMinKeys = 8192;
constexpr int kFusedBitonicCap = 2048;

__global__ void __launch_bounds__(kTcScoreWarps * 32) dsa_indexer_sample_4panel_mma_e4m3_kernel(
    const float* __restrict__ idx_q, const float* __restrict__ idx_w, CacheRef idx_k_ref,
    uint32_t* __restrict__ samp_keys, int rows, int pos0, int topk, float w_scale, float q_amax_floor,
    int sample_stride_keys) {
    moengine::kernels::pdl_wait();
    const uint8_t* idx_k_cache = idx_k_ref.get();
    const int bx = static_cast<int>(blockIdx.x);
    const int64_t key0 = static_cast<int64_t>(bx) * sample_stride_keys;
    const int64_t max_n = static_cast<int64_t>(pos0) + rows;
    if (max_n <= topk || key0 >= max_n) return;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int h = g & 3;

    __shared__ __align__(16) uint8_t sb[kTcScoreKeys][kTcScoreLd];
    __shared__ float sks[kTcScoreKeys];
    __shared__ __align__(16) uint8_t sa[kTcScoreRows * kTcIdxHeads][kTcScoreLd];
    __shared__ float sqw[kTcScoreRows * kTcIdxHeads];

    // Stage 128 keys ONCE for all query panels (up to 64 query rows).
    const size_t idx_row_b = dsa_idx_row_bytes(kTcIdxDim);
    for (int i = threadIdx.x; i < kTcScoreKeys * (kTcIdxDim / 4 + 1); i += kTcScoreWarps * 32) {
        const int kk = i / (kTcIdxDim / 4 + 1);
        const int c = i % (kTcIdxDim / 4 + 1);
        const int64_t key = key0 + kk;
        const uint32_t w = (key < max_n)
                               ? *reinterpret_cast<const uint32_t*>(idx_k_cache + static_cast<size_t>(key) * idx_row_b +
                                                                    4 * c)
                               : 0u;
        if (c < kTcIdxDim / 4) {
            *reinterpret_cast<uint32_t*>(&sb[kk][4 * c]) = w;
        } else {
            sks[kk] = __uint_as_float(w);
        }
    }
    __syncthreads();

    const int p = static_cast<int>(blockIdx.y);
    const int r0 = p * kTcScoreRows;
    if (r0 >= rows) return;
    {
        for (int ar = warp; ar < kTcScoreRows * kTcIdxHeads; ar += kTcScoreWarps) {
            const int r = r0 + (ar >> 2);
            const int head = ar & 3;
            uint32_t w4 = 0;
            if (r < rows) {
                const float* qp = idx_q + (static_cast<size_t>(r) * kTcIdxHeads + head) * kTcIdxDim;
                const float4 q4 = reinterpret_cast<const float4*>(qp)[lane];
                const float raw[4] = {q4.x, q4.y, q4.z, q4.w};
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(raw[i]));
                const float qs = pow2_scale(warp_max(amax), q_amax_floor, 0.0f);
                const float inv = qs == 0.0f ? 0.0f : 1.0f / qs;
                w4 = static_cast<uint32_t>(to_e4m3(raw[0] * inv)) |
                     (static_cast<uint32_t>(to_e4m3(raw[1] * inv)) << 8) |
                     (static_cast<uint32_t>(to_e4m3(raw[2] * inv)) << 16) |
                     (static_cast<uint32_t>(to_e4m3(raw[3] * inv)) << 24);
                if (lane == 0) sqw[ar] = idx_w[static_cast<size_t>(r) * kTcIdxHeads + head] * w_scale * qs;
            } else if (lane == 0) {
                sqw[ar] = 0.0f;
            }
            *reinterpret_cast<uint32_t*>(&sa[ar][4 * lane]) = w4;
        }
        __syncthreads();

        float acc[kTcScoreKeys / 8][4] = {};
#pragma unroll
        for (int ks = 0; ks < kTcIdxDim / 32; ++ks) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 4 * t]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 4 * t]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 16 + 4 * t]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
            for (int j = 0; j < kTcScoreKeys / 8; ++j) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 4 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 16 + 4 * t]);
                mma_e4m3(acc[j], a, b0, b1);
            }
        }

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r_loc = warp * (16 / kTcIdxHeads) + (g >> 2) + 2 * half;
            const int r = r0 + r_loc;
            const int64_t n = (r < rows) ? (static_cast<int64_t>(pos0) + r + 1) : 0;
            const bool live = (r < rows) && (n > topk);
            const float w = live ? sqw[r_loc * kTcIdxHeads + h] : 0.0f;
#pragma unroll
            for (int j = 0; j < kTcScoreKeys / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float v = w * fmaxf(acc[j][2 * half + e], 0.0f);
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 8);
                    const int kk = j * 8 + 2 * t + e;
                    if (h == 0 && live) {
                        const uint32_t ok = (key0 + kk < n) ? order_key(v * sks[kk]) : 0u;
                        samp_keys[static_cast<size_t>(r) * kFusedSampleKeys + bx * kTcScoreKeys + kk] = ok;
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) dsa_indexer_cutoff_select_kernel(
    const uint32_t* __restrict__ samp_keys, uint32_t* __restrict__ cut_key, int rows, int pos0, int topk, int cand_cap,
    int n_sample_blocks, int sample_stride_keys) {
    moengine::kernels::pdl_wait();
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int64_t cur_len = static_cast<int64_t>(pos0) + r + 1;
    if (cur_len <= topk) {
        if (threadIdx.x == 0) cut_key[r] = 0u;
        return;
    }
    const uint32_t* row = samp_keys + static_cast<size_t>(r) * kFusedSampleKeys;
    const int total_slots = n_sample_blocks * kTcScoreKeys;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_pre;
    __shared__ uint32_t s_want;
    __shared__ uint32_t s_valid;

    if (threadIdx.x == 0) s_valid = 0u;
    __syncthreads();
    uint32_t local_valid = 0u;
    for (int i = threadIdx.x; i < total_slots; i += 256) {
        const int bx = i / kTcScoreKeys;
        const int kk = i % kTcScoreKeys;
        const int64_t key = static_cast<int64_t>(bx) * sample_stride_keys + kk;
        if (key < cur_len) ++local_valid;
    }
    if (local_valid > 0u) atomicAdd(&s_valid, local_valid);
    __syncthreads();

    const int n_valid = static_cast<int>(s_valid);
    if (n_valid <= 0) {
        if (threadIdx.x == 0) cut_key[r] = 0u;
        return;
    }
    // Target ~1.8x..2.5x topk surviving candidates, strictly bounded below 0.72 * cand_cap so 400K..1M contexts
    // never over-select into cand_cap overflow (which previously forced 100% retries above ~400K tokens).
    const int exp_hits = max(1, static_cast<int>((static_cast<int64_t>(topk) * n_valid + cur_len - 1) / cur_len));
    const int safe_cap = max(exp_hits + 4, static_cast<int>((static_cast<int64_t>(cand_cap) * 3 * n_valid) / (4 * cur_len)));
    const int margin = max(8, exp_hits / 2 + static_cast<int>(4.0f * sqrtf(static_cast<float>(exp_hits))));
    uint32_t want = static_cast<uint32_t>(min(n_valid, min(safe_cap, exp_hits + margin)));
    uint32_t pre = 0u;
    uint32_t mask = 0u;

    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[threadIdx.x] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < total_slots; i += 256) {
            const int bx = i / kTcScoreKeys;
            const int kk = i % kTcScoreKeys;
            if (static_cast<int64_t>(bx) * sample_stride_keys + kk < cur_len) {
                const uint32_t k = row[i];
                if ((k & mask) == pre) atomicAdd(&s_hist[(k >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t acc = 0u;
            int d = 255;
            for (; d > 0; --d) {
                if (acc + s_hist[d] >= want) break;
                acc += s_hist[d];
            }
            s_pre = pre | (static_cast<uint32_t>(d) << shift);
            s_want = want - acc;
        }
        __syncthreads();
        pre = s_pre;
        want = s_want;
        mask |= 255u << shift;
        __syncthreads();
    }
    if (threadIdx.x == 0) cut_key[r] = pre;
}

__global__ void __launch_bounds__(kTcScoreWarps * 32) dsa_indexer_fused_4panel_mma_e4m3_kernel(
    const float* __restrict__ idx_q, const float* __restrict__ idx_w, CacheRef idx_k_ref,
    const uint32_t* __restrict__ cut_key, uint64_t* __restrict__ cand, int* __restrict__ cand_cnt, int cand_cap,
    int rows, int pos0, int topk, float w_scale, float q_amax_floor) {
    moengine::kernels::pdl_wait();
    const uint8_t* idx_k_cache = idx_k_ref.get();
    const int64_t key0 = static_cast<int64_t>(blockIdx.x) * kTcScoreKeys;
    const int64_t max_n = static_cast<int64_t>(pos0) + rows;
    if (max_n <= topk || key0 >= max_n) return;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int h = g & 3;

    __shared__ __align__(16) uint8_t sb[kTcScoreKeys][kTcScoreLd];
    __shared__ float sks[kTcScoreKeys];
    __shared__ __align__(16) uint8_t sa[kTcScoreRows * kTcIdxHeads][kTcScoreLd];
    __shared__ float sqw[kTcScoreRows * kTcIdxHeads];
    __shared__ uint32_t scut[kTcScoreRows];

    // Stage 128 keys ONCE, reused across all 4 query panels (up to 64 query rows).
    const size_t idx_row_b = dsa_idx_row_bytes(kTcIdxDim);
    for (int i = threadIdx.x; i < kTcScoreKeys * (kTcIdxDim / 4 + 1); i += kTcScoreWarps * 32) {
        const int kk = i / (kTcIdxDim / 4 + 1);
        const int c = i % (kTcIdxDim / 4 + 1);
        const int64_t key = key0 + kk;
        const uint32_t w = (key < max_n)
                               ? *reinterpret_cast<const uint32_t*>(idx_k_cache + static_cast<size_t>(key) * idx_row_b +
                                                                    4 * c)
                               : 0u;
        if (c < kTcIdxDim / 4) {
            *reinterpret_cast<uint32_t*>(&sb[kk][4 * c]) = w;
        } else {
            sks[kk] = __uint_as_float(w);
        }
    }
    __syncthreads();

    const int n_panels = (rows + kTcScoreRows - 1) / kTcScoreRows;
    for (int p = 0; p < n_panels; ++p) {
        if (p > 0) __syncthreads();
        const int r0 = p * kTcScoreRows;
        if (threadIdx.x < kTcScoreRows) {
            const int r = r0 + threadIdx.x;
            scut[threadIdx.x] = (r < rows) ? cut_key[r] : 0xffffffffu;
        }
        for (int ar = warp; ar < kTcScoreRows * kTcIdxHeads; ar += kTcScoreWarps) {
            const int r = r0 + (ar >> 2);
            const int head = ar & 3;
            uint32_t w4 = 0;
            if (r < rows) {
                const float* qp = idx_q + (static_cast<size_t>(r) * kTcIdxHeads + head) * kTcIdxDim;
                const float4 q4 = reinterpret_cast<const float4*>(qp)[lane];
                const float raw[4] = {q4.x, q4.y, q4.z, q4.w};
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(raw[i]));
                const float qs = pow2_scale(warp_max(amax), q_amax_floor, 0.0f);
                const float inv = qs == 0.0f ? 0.0f : 1.0f / qs;
                w4 = static_cast<uint32_t>(to_e4m3(raw[0] * inv)) |
                     (static_cast<uint32_t>(to_e4m3(raw[1] * inv)) << 8) |
                     (static_cast<uint32_t>(to_e4m3(raw[2] * inv)) << 16) |
                     (static_cast<uint32_t>(to_e4m3(raw[3] * inv)) << 24);
                if (lane == 0) sqw[ar] = idx_w[static_cast<size_t>(r) * kTcIdxHeads + head] * w_scale * qs;
            } else if (lane == 0) {
                sqw[ar] = 0.0f;
            }
            *reinterpret_cast<uint32_t*>(&sa[ar][4 * lane]) = w4;
        }
        __syncthreads();

        float acc[kTcScoreKeys / 8][4] = {};
#pragma unroll
        for (int ks = 0; ks < kTcIdxDim / 32; ++ks) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 4 * t]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 4 * t]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 16 + 4 * t]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
            for (int j = 0; j < kTcScoreKeys / 8; ++j) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 4 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 16 + 4 * t]);
                mma_e4m3(acc[j], a, b0, b1);
            }
        }

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r_loc = warp * (16 / kTcIdxHeads) + (g >> 2) + 2 * half;
            const int r = r0 + r_loc;
            const int64_t n = (r < rows) ? (static_cast<int64_t>(pos0) + r + 1) : 0;
            const bool live = (r < rows) && (n > topk);
            const float w = live ? sqw[r_loc * kTcIdxHeads + h] : 0.0f;
            const uint32_t cut = live ? scut[r_loc] : 0xffffffffu;
#pragma unroll
            for (int j = 0; j < kTcScoreKeys / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float v = w * fmaxf(acc[j][2 * half + e], 0.0f);
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 8);
                    const int kk = j * 8 + 2 * t + e;
                    const bool pass = (h == 0 && live && key0 + kk < n);
                    const uint32_t ok = pass ? order_key(v * sks[kk]) : 0u;
                    const bool hit = pass && (ok >= cut);
                    const uint32_t ballot = __ballot_sync(0xffffffffu, hit);
                    if (hit) {
                        const uint32_t grp_mask = (lane < 16) ? 0x0000000Fu : 0x000F0000u;
                        const uint32_t gbal = ballot & grp_mask;
                        const int grp_cnt = __popc(gbal);
                        const int leader = __ffs(gbal) - 1;
                        const int rank = __popc(gbal & ((1u << lane) - 1u));
                        int base = 0;
                        if (lane == leader) base = atomicAdd(&cand_cnt[r], grp_cnt);
                        base = __shfl_sync(gbal, base, leader);
                        const int slot = base + rank;
                        if (slot < cand_cap) {
                            cand[static_cast<size_t>(r) * cand_cap + slot] =
                                (static_cast<uint64_t>(ok) << 32) | static_cast<uint32_t>(key0 + kk);
                        }
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(kTopSelThreads) dsa_indexer_fused_finalize_kernel(
    const uint64_t* __restrict__ cand, const int* __restrict__ cand_cnt, int cand_cap, int32_t* __restrict__ topk_indices,
    int* __restrict__ retry_mask, int* __restrict__ retry_any, int rows, int pos0, int topk) {
    moengine::kernels::pdl_wait();
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int64_t n = static_cast<int64_t>(pos0) + r + 1;
    if (n <= topk) return;
    const int cnt = cand_cnt[r];
    if (cnt < topk || cnt > cand_cap) {
        if (threadIdx.x == 0) {
            retry_mask[r] = 1;
            atomicOr(retry_any, 1);
        }
        return;
    }
    const uint64_t* cr = cand + static_cast<size_t>(r) * cand_cap;
    __shared__ TopSelShared sm;
    __shared__ uint32_t s_pos[kFusedBitonicCap];
    __shared__ uint32_t s_ties;

    // 1. 4-pass 8-bit radix select on upper 32-bit order_key.
    uint32_t pre = 0u, mask = 0u, want = static_cast<uint32_t>(topk);
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += kTopSelThreads) sm.hist[i] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < cnt; i += kTopSelThreads) {
            const uint32_t k = static_cast<uint32_t>(cr[i] >> 32);
            if ((k & mask) == pre) atomicAdd(&sm.hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t acc = 0u;
            int d = 255;
            for (; d > 0; --d) {
                if (acc + sm.hist[d] >= want) break;
                acc += sm.hist[d];
            }
            sm.prefix = pre | (static_cast<uint32_t>(d) << shift);
            sm.want = want - acc;
        }
        __syncthreads();
        pre = sm.prefix;
        want = sm.want;
        mask |= 255u << shift;
        __syncthreads();
    }
    const uint32_t thr = pre;

    // 2. Count ties at `thr`; if ties_total > want, find exact lowest-position threshold `pos_thr` (all pos distinct).
    if (threadIdx.x == 0) s_ties = 0u;
    __syncthreads();
    uint32_t local_ties = 0u;
    for (int i = threadIdx.x; i < cnt; i += kTopSelThreads) {
        if (static_cast<uint32_t>(cr[i] >> 32) == thr) ++local_ties;
    }
    if (local_ties > 0u) atomicAdd(&s_ties, local_ties);
    __syncthreads();

    uint32_t pos_thr = 0xffffffffu;
    if (s_ties > want) {
        uint32_t ppre = 0u, pmask = 0u, pwant = want;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = threadIdx.x; i < 256; i += kTopSelThreads) sm.hist[i] = 0u;
            __syncthreads();
            for (int i = threadIdx.x; i < cnt; i += kTopSelThreads) {
                if (static_cast<uint32_t>(cr[i] >> 32) == thr) {
                    const uint32_t inv_pos = ~static_cast<uint32_t>(cr[i] & 0xffffffffu);
                    if ((inv_pos & pmask) == ppre) atomicAdd(&sm.hist[(inv_pos >> shift) & 255u], 1u);
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                uint32_t acc = 0u;
                int d = 255;
                for (; d > 0; --d) {
                    if (acc + sm.hist[d] >= pwant) break;
                    acc += sm.hist[d];
                }
                sm.prefix = ppre | (static_cast<uint32_t>(d) << shift);
                sm.want = pwant - acc;
            }
            __syncthreads();
            ppre = sm.prefix;
            pwant = sm.want;
            pmask |= 255u << shift;
            __syncthreads();
        }
        pos_thr = ~ppre;
    }

    // 3. Collect exact `topk` positions into shared memory, padded with 0xffffffffu up to kFusedBitonicCap.
    for (int i = threadIdx.x; i < kFusedBitonicCap; i += kTopSelThreads) s_pos[i] = 0xffffffffu;
    if (threadIdx.x == 0) sm.base = 0;
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const unsigned lt = (1u << lane) - 1u;
    for (int c0 = 0; c0 < cnt; c0 += kTopSelThreads) {
        const int i = c0 + threadIdx.x;
        uint32_t pos = 0xffffffffu;
        bool keep = false;
        if (i < cnt) {
            const uint64_t pair = cr[i];
            const uint32_t k = static_cast<uint32_t>(pair >> 32);
            pos = static_cast<uint32_t>(pair & 0xffffffffu);
            keep = (k > thr) || (k == thr && pos <= pos_thr);
        }
        const unsigned kb = __ballot_sync(0xffffffffu, keep);
        if (lane == 0) sm.warp_cnt[w] = __popc(kb);
        __syncthreads();
        int before = 0, total = 0;
#pragma unroll
        for (int j = 0; j < kTopSelThreads / 32; ++j) {
            if (j < w) before += sm.warp_cnt[j];
            total += sm.warp_cnt[j];
        }
        if (keep) {
            const int dst = sm.base + before + __popc(kb & lt);
            if (dst < topk) s_pos[dst] = pos;
        }
        __syncthreads();
        if (threadIdx.x == 0) sm.base += total;
        __syncthreads();
    }

    // 4. Bitonic sort s_pos[0..2047] in ascending position order (1024 threads handle 2048 elements = 1 pair/thread).
    for (int size = 2; size <= kFusedBitonicCap; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int tid = threadIdx.x;
            const int pair_idx = (tid / stride) * (stride << 1) + (tid & (stride - 1));
            const int partner = pair_idx + stride;
            const bool asc = ((pair_idx & size) == 0);
            const uint32_t a = s_pos[pair_idx];
            const uint32_t b = s_pos[partner];
            if ((asc && a > b) || (!asc && a < b)) {
                s_pos[pair_idx] = b;
                s_pos[partner] = a;
            }
            __syncthreads();
        }
    }

    int32_t* out = topk_indices + static_cast<size_t>(r) * topk;
    for (int i = threadIdx.x; i < topk; i += kTopSelThreads) {
        out[i] = static_cast<int32_t>(s_pos[i]);
    }
}

__global__ void __launch_bounds__(kTcScoreWarps * 32) dsa_indexer_score_mma_e4m3_retry_kernel(
    const float* __restrict__ idx_q, const float* __restrict__ idx_w, CacheRef idx_k_ref,
    float* __restrict__ scores, const int* __restrict__ retry_mask, const int* __restrict__ retry_any, int rows,
    int pos0, int max_ctx, int topk, float w_scale, float q_amax_floor) {
    moengine::kernels::pdl_wait();
    if (*retry_any == 0) return;
    const int r0 = static_cast<int>(blockIdx.y) * kTcScoreRows;
    bool any_live = false;
    for (int i = 0; i < kTcScoreRows && r0 + i < rows; ++i) {
        if (retry_mask[r0 + i] != 0) {
            any_live = true;
            break;
        }
    }
    if (!any_live) return;

    const uint8_t* idx_k_cache = idx_k_ref.get();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t key0 = static_cast<int64_t>(blockIdx.x) * kTcScoreKeys;
    const int r_end = min(rows, r0 + kTcScoreRows);
    const int64_t max_n = static_cast<int64_t>(pos0) + r_end;
    if (max_n <= topk || key0 >= max_n) return;

    __shared__ __align__(16) uint8_t sa[kTcScoreRows * kTcIdxHeads][kTcScoreLd];
    __shared__ float sqw[kTcScoreRows * kTcIdxHeads];
    __shared__ __align__(16) uint8_t sb[kTcScoreKeys][kTcScoreLd];
    __shared__ float sks[kTcScoreKeys];

    for (int ar = warp; ar < kTcScoreRows * kTcIdxHeads; ar += kTcScoreWarps) {
        const int r = r0 + (ar >> 2);
        const int h = ar & 3;
        uint32_t w4 = 0;
        if (r < rows && retry_mask[r] != 0) {
            const float* qp = idx_q + (static_cast<size_t>(r) * kTcIdxHeads + h) * kTcIdxDim;
            const float4 q4 = reinterpret_cast<const float4*>(qp)[lane];
            const float raw[4] = {q4.x, q4.y, q4.z, q4.w};
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(raw[i]));
            const float qs = pow2_scale(warp_max(amax), q_amax_floor, 0.0f);
            const float inv = qs == 0.0f ? 0.0f : 1.0f / qs;
            w4 = static_cast<uint32_t>(to_e4m3(raw[0] * inv)) |
                 (static_cast<uint32_t>(to_e4m3(raw[1] * inv)) << 8) |
                 (static_cast<uint32_t>(to_e4m3(raw[2] * inv)) << 16) |
                 (static_cast<uint32_t>(to_e4m3(raw[3] * inv)) << 24);
            if (lane == 0) sqw[ar] = idx_w[static_cast<size_t>(r) * kTcIdxHeads + h] * w_scale * qs;
        } else if (lane == 0) {
            sqw[ar] = 0.0f;
        }
        *reinterpret_cast<uint32_t*>(&sa[ar][4 * lane]) = w4;
    }

    const size_t idx_row_b = dsa_idx_row_bytes(kTcIdxDim);
    for (int i = threadIdx.x; i < kTcScoreKeys * (kTcIdxDim / 4 + 1); i += kTcScoreWarps * 32) {
        const int kk = i / (kTcIdxDim / 4 + 1);
        const int c = i % (kTcIdxDim / 4 + 1);
        const int64_t key = key0 + kk;
        const uint32_t w = (key < max_n)
                               ? *reinterpret_cast<const uint32_t*>(idx_k_cache + static_cast<size_t>(key) * idx_row_b +
                                                                    4 * c)
                               : 0u;
        if (c < kTcIdxDim / 4) {
            *reinterpret_cast<uint32_t*>(&sb[kk][4 * c]) = w;
        } else {
            sks[kk] = __uint_as_float(w);
        }
    }
    __syncthreads();

    const int g = lane >> 2;
    const int t = lane & 3;
    float acc[kTcScoreKeys / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < kTcIdxDim / 32; ++ks) {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 4 * t]);
        a[1] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 4 * t]);
        a[2] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 16 + 4 * t]);
        a[3] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
        for (int j = 0; j < kTcScoreKeys / 8; ++j) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 4 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 16 + 4 * t]);
            mma_e4m3(acc[j], a, b0, b1);
        }
    }

    const int h = g & 3;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r_loc = warp * (16 / kTcIdxHeads) + (g >> 2) + 2 * half;
        const int r = r0 + r_loc;
        const int64_t n = (r < rows) ? (static_cast<int64_t>(pos0) + r + 1) : 0;
        const bool live = (r < rows) && (n > topk) && (retry_mask[r] != 0);
        const float w = live ? sqw[r_loc * kTcIdxHeads + h] : 0.0f;
#pragma unroll
        for (int j = 0; j < kTcScoreKeys / 8; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = w * fmaxf(acc[j][2 * half + e], 0.0f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int kk = j * 8 + 2 * t + e;
                if (h == 0 && live && key0 + kk < n) {
                    scores[static_cast<size_t>(r) * max_ctx + key0 + kk] = v * sks[kk];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(kTopkThreads) dsa_indexer_select_topk_retry_kernel(
    const float* __restrict__ scores, int32_t* __restrict__ topk_indices, const int* __restrict__ retry_mask,
    const int* __restrict__ retry_any, int pos0, int max_ctx, int topk) {
    moengine::kernels::pdl_wait();
    if (*retry_any == 0) return;
    const int t = static_cast<int>(blockIdx.x);
    if (retry_mask[t] == 0) return;
    const int cur_len = pos0 + t + 1;
    if (cur_len <= topk) return;
    const int tid = threadIdx.x;
    const float* row = scores + static_cast<int64_t>(t) * max_ctx;
    int32_t* out = topk_indices + static_cast<int64_t>(t) * topk;
    const int wid = tid >> 5;

    __shared__ uint32_t s_hist[kTopkWarps][256];
    __shared__ uint32_t s_total[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_need;
    __shared__ int s_wt[kTopkWarps];
    __shared__ int s_wc[kTopkWarps];

    if (tid == 0) {
        s_prefix = 0u;
        s_need = topk;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        for (int i = tid; i < kTopkWarps * 256; i += blockDim.x) {
            reinterpret_cast<uint32_t*>(s_hist)[i] = 0u;
        }
        __syncthreads();
        const int shift = 24 - 8 * pass;
        const HistScoreOp op{&s_hist[wid][0], pass, shift, s_prefix};
        for_each_score4(row, cur_len, tid, blockDim.x, op);
        __syncthreads();
        for (int bin = tid; bin < 256; bin += blockDim.x) {
            uint32_t sum = 0;
#pragma unroll
            for (int w = 0; w < kTopkWarps; ++w) sum += s_hist[w][bin];
            s_total[bin] = sum;
        }
        __syncthreads();
        if (tid == 0) {
            const uint32_t prefix = (pass == 0) ? 0u : s_prefix;
            const int need = s_need;
            int cum = 0;
            int sel = 0;
            for (int b = 255; b >= 0; --b) {
                const int c = static_cast<int>(s_total[b]);
                if (cum + c >= need) {
                    sel = b;
                    break;
                }
                cum += c;
            }
            s_need = need - cum;
            s_prefix = prefix | (static_cast<uint32_t>(sel) << shift);
        }
        __syncthreads();
    }

    const uint32_t thr = s_prefix;
    const uint32_t want = static_cast<uint32_t>(s_need);
    collect_topk_deterministic<kTopkThreads>(row, cur_len, thr, want, out, s_wt, s_wc);
}

// ---- sparse MQA -------------------------------------------------------------------------------------------------------

__device__ __forceinline__ void decode_fp8x8(const uint2 v, float (&out)[8]) {
    const uint32_t w[2] = {v.x, v.y};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        out[4 * i + 0] = from_e4m3(static_cast<uint8_t>(w[i] & 0xffu));
        out[4 * i + 1] = from_e4m3(static_cast<uint8_t>((w[i] >> 8) & 0xffu));
        out[4 * i + 2] = from_e4m3(static_cast<uint8_t>((w[i] >> 16) & 0xffu));
        out[4 * i + 3] = from_e4m3(static_cast<uint8_t>((w[i] >> 24) & 0xffu));
    }
}

template <bool BF16>
struct SplitShared {
    static constexpr int kRows = BF16 ? 32 : kMqaSplitChunk;
    static constexpr int kU4 = BF16 ? 32 : 16;
    alignas(16) uint4 k[kRows][kU4];
    alignas(16) uint4 v[kRows][kU4];
    float ks[BF16 ? 1 : kRows][2];
    float vs[BF16 ? 1 : kRows][2];
};

// Split-K chunked sparse MQA for head_dim == 256: one block per (chunk of 64 selected keys, 8-head group, token).
// Each warp owns one head of the group; the block stages the chunk's K/V rows (FP8 with scales, or BF16 in 32-row
// sub-chunks to stay inside the static shared-memory budget).
template <bool BF16>
__global__ void __launch_bounds__(kMqaSplitThreads) dsa_sparse_mqa_256_split_kernel(
    const float* __restrict__ q, CacheRef kv_ref, const int32_t* __restrict__ topk_indices,
    const int* __restrict__ topk_counts, float* __restrict__ partial_o, float* __restrict__ partial_ml, int n_q_heads,
    int topk_stride, int n_chunks, float attn_scale) {
    moengine::kernels::pdl_wait();
    const uint8_t* kv_cache = kv_ref.get();
    using Smem = SplitShared<BF16>;
    constexpr int kSub = BF16 ? 32 : kMqaSplitChunk;
    const int c = blockIdx.x;
    const int head0 = blockIdx.y * kMqaSplitHeads;
    const int t = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const int n_sel = topk_counts[t];
    const int m0 = c * kMqaSplitChunk;
    int remaining = n_sel - m0;
    if (remaining < 0) remaining = 0;
    const int chunk_len = remaining < kMqaSplitChunk ? remaining : kMqaSplitChunk;
    if (chunk_len <= 0) {
        const int h = head0 + wid;
        if (h < n_q_heads && lane == 0) {
            float* ml = partial_ml + ((static_cast<size_t>(t) * n_q_heads + h) * n_chunks + c) * 2;
            ml[0] = -INFINITY;
            ml[1] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) Smem sm;
    const int32_t* idx_row = topk_indices + static_cast<size_t>(t) * topk_stride;
    const int h = head0 + wid;
    float qr[8] = {};
    if (h < n_q_heads) {
        const float4* q4 = reinterpret_cast<const float4*>(q + (static_cast<size_t>(t) * n_q_heads + h) * 256);
        const float4 qa = q4[lane * 2 + 0];
        const float4 qb = q4[lane * 2 + 1];
        qr[0] = qa.x * attn_scale;
        qr[1] = qa.y * attn_scale;
        qr[2] = qa.z * attn_scale;
        qr[3] = qa.w * attn_scale;
        qr[4] = qb.x * attn_scale;
        qr[5] = qb.y * attn_scale;
        qr[6] = qb.z * attn_scale;
        qr[7] = qb.w * attn_scale;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int64_t row_bytes = static_cast<int64_t>(dsa_kv_row_bytes(256, BF16));

    for (int r0 = 0; r0 < chunk_len; r0 += kSub) {
        const int sn = min(kSub, chunk_len - r0);
        for (int rr = wid; rr < sn; rr += kMqaSplitWarps) {
            const int id = idx_row[m0 + r0 + rr];
            if (id < 0) {
                if constexpr (BF16) {
                    reinterpret_cast<uint4*>(&sm.k[rr][0])[lane] = make_uint4(0u, 0u, 0u, 0u);
                    reinterpret_cast<uint4*>(&sm.v[rr][0])[lane] = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    reinterpret_cast<uint2*>(&sm.k[rr][0])[lane] = make_uint2(0u, 0u);
                    reinterpret_cast<uint2*>(&sm.v[rr][0])[lane] = make_uint2(0u, 0u);
                    if (lane == 0) {
                        sm.ks[rr][0] = sm.ks[rr][1] = 0.0f;
                        sm.vs[rr][0] = sm.vs[rr][1] = 0.0f;
                    }
                }
            } else {
                const uint8_t* row = kv_cache + static_cast<int64_t>(id) * row_bytes;
                if constexpr (BF16) {
                    reinterpret_cast<uint4*>(&sm.k[rr][0])[lane] = reinterpret_cast<const uint4*>(row)[lane];
                    reinterpret_cast<uint4*>(&sm.v[rr][0])[lane] = reinterpret_cast<const uint4*>(row + 512)[lane];
                } else {
                    reinterpret_cast<uint2*>(&sm.k[rr][0])[lane] = reinterpret_cast<const uint2*>(row)[lane];
                    reinterpret_cast<uint2*>(&sm.v[rr][0])[lane] =
                        reinterpret_cast<const uint2*>(row + 256)[lane];
                    if (lane == 0) {
                        const float* sc = reinterpret_cast<const float*>(row + 512);
                        sm.ks[rr][0] = sc[0];
                        sm.ks[rr][1] = sc[1];
                        sm.vs[rr][0] = sc[2];
                        sm.vs[rr][1] = sc[3];
                    }
                }
            }
        }
        __syncthreads();
        if (h < n_q_heads) {
            for (int rr = 0; rr < sn; ++rr) {
                float score;
                uint4 vv;
                uint2 fp8v;
                if constexpr (BF16) {
                    const uint4 kv = reinterpret_cast<const uint4*>(&sm.k[rr][0])[lane];
                    float kvf[8];
                    unpack_bf16x8(kv, kvf);
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) dot = fmaf(qr[i], kvf[i], dot);
                    score = warp_sum(dot);
                    vv = reinterpret_cast<const uint4*>(&sm.v[rr][0])[lane];
                } else {
                    const uint2 kv = reinterpret_cast<const uint2*>(&sm.k[rr][0])[lane];
                    float kvf[8];
                    decode_fp8x8(kv, kvf);
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) dot = fmaf(qr[i], kvf[i], dot);
                    dot *= sm.ks[rr][lane >> 4];
                    score = warp_sum(dot);
                    fp8v = reinterpret_cast<const uint2*>(&sm.v[rr][0])[lane];
                }
                const float new_max = fmaxf(m_max, score);
                const float alpha = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
                const float p = expf(score - new_max);
                if constexpr (BF16) {
                    float vvf[8];
                    unpack_bf16x8(vv, vvf);
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[i] = fmaf(p, vvf[i], acc[i] * alpha);
                } else {
                    float vvf[8];
                    decode_fp8x8(fp8v, vvf);
                    const float pv = p * sm.vs[rr][lane >> 4];
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[i] = fmaf(pv, vvf[i], acc[i] * alpha);
                }
                l_sum = l_sum * alpha + p;
                m_max = new_max;
            }
        }
        __syncthreads();
    }

    if (h < n_q_heads) {
        if (lane == 0) {
            float* ml = partial_ml + ((static_cast<size_t>(t) * n_q_heads + h) * n_chunks + c) * 2;
            ml[0] = m_max;
            ml[1] = l_sum;
        }
        float* op = partial_o + ((static_cast<size_t>(t) * n_q_heads + h) * n_chunks + c) * 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) op[lane * 8 + i] = acc[i];
    }
}

__global__ void __launch_bounds__(256) dsa_sparse_mqa_256_merge_kernel(
    const float* __restrict__ partial_o, const float* __restrict__ partial_ml, float* __restrict__ out,
    int n_q_heads, int n_chunks) {
    moengine::kernels::pdl_wait();
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* mlp = partial_ml + (static_cast<size_t>(t) * n_q_heads + h) * n_chunks * 2;
    const float* op = partial_o + (static_cast<size_t>(t) * n_q_heads + h) * n_chunks * 256;

    float M = -INFINITY;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, mlp[2 * c]);
    float denom = 0.0f;
    float acc = 0.0f;
    if (M > -INFINITY) {
        for (int c = 0; c < n_chunks; ++c) {
            const float m = mlp[2 * c];
            if (m == -INFINITY) continue;
            const float e = expf(m - M);
            denom = fmaf(mlp[2 * c + 1], e, denom);
            acc = fmaf(op[static_cast<size_t>(c) * 256 + tid], e, acc);
        }
    }
    out[(static_cast<size_t>(t) * n_q_heads + h) * 256 + tid] = (denom > 0.0f) ? (acc / denom) : 0.0f;
}

// Fast path for head_dim == 256: 8 warps (256 threads) per (token, q_head).
// Each warp processes a distinct KV token per step (m = wid, wid+8, ...), with each lane holding 8 contiguous
// head_dim elements and ZERO __syncthreads() inside the KV loop.
template <bool BF16>
__global__ void dsa_sparse_mqa_256_kernel(const float* __restrict__ q, CacheRef kv_ref,
                                          const int32_t* __restrict__ topk_indices, const int* __restrict__ topk_counts,
                                          float* __restrict__ out, int n_q_heads, int topk_stride, float attn_scale) {
    moengine::kernels::pdl_wait();
    const uint8_t* kv_cache = kv_ref.get();
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_sel = topk_counts[t];
    const int32_t* idx_row = topk_indices + static_cast<int64_t>(t) * topk_stride;

    const float4* q4 = reinterpret_cast<const float4*>(q + (static_cast<int64_t>(t) * n_q_heads + h) * 256);
    const float4 qa = q4[lane * 2 + 0];
    const float4 qb = q4[lane * 2 + 1];
    const float qr[8] = {qa.x * attn_scale, qa.y * attn_scale, qa.z * attn_scale, qa.w * attn_scale,
                         qb.x * attn_scale, qb.y * attn_scale, qb.z * attn_scale, qb.w * attn_scale};

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int64_t row_bytes = static_cast<int64_t>(dsa_kv_row_bytes(256, BF16));

    for (int m = wid; m < n_sel; m += 8) {
        const int j = idx_row[m];
        const uint8_t* row = kv_cache + static_cast<int64_t>(j) * row_bytes;
        float score;
        if constexpr (BF16) {
            const uint4 kv = reinterpret_cast<const uint4*>(row)[lane];
            float kvf[8];
            unpack_bf16x8(kv, kvf);
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qr[i], kvf[i], dot);
            score = warp_sum(dot);
            const float new_max = fmaxf(m_max, score);
            const float alpha = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
            const float p = expf(score - new_max);
            const uint4 vv = reinterpret_cast<const uint4*>(row + 512)[lane];
            float vvf[8];
            unpack_bf16x8(vv, vvf);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(p, vvf[i], acc[i] * alpha);
            l_sum = l_sum * alpha + p;
            m_max = new_max;
        } else {
            const uint2 kv = reinterpret_cast<const uint2*>(row)[lane];
            float kvf[8];
            decode_fp8x8(kv, kvf);
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qr[i], kvf[i], dot);
            const float* sc = reinterpret_cast<const float*>(row + 512);
            const int g = lane >> 4;
            dot *= sc[g];
            score = warp_sum(dot);
            const float new_max = fmaxf(m_max, score);
            const float alpha = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
            const float p = expf(score - new_max);
            const uint2 vv = reinterpret_cast<const uint2*>(row + 256)[lane];
            float vvf[8];
            decode_fp8x8(vv, vvf);
            const float pv = p * sc[2 + g];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(pv, vvf[i], acc[i] * alpha);
            l_sum = l_sum * alpha + p;
            m_max = new_max;
        }
    }

    __shared__ float s_max[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) {
        s_max[wid] = m_max;
        s_l[wid] = l_sum;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[wid][lane * 8 + i] = acc[i];
    }
    __syncthreads();

    float g_max = -1e30f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    }
    float g_l = 0.0f;
    float g_acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float sc = expf(s_max[w] - g_max);
            g_l += s_l[w] * sc;
            g_acc += s_acc[w][tid] * sc;
        }
    }
    out[(static_cast<int64_t>(t) * n_q_heads + h) * 256 + tid] = (g_l > 0.0f) ? (g_acc / g_l) : 0.0f;
}

// General fallback for head_dim != 256.
__global__ void dsa_sparse_mqa_kernel(const float* __restrict__ q, CacheRef kv_ref,
                                      const int32_t* __restrict__ topk_indices, const int* __restrict__ topk_counts,
                                      float* __restrict__ out, int n_q_heads, int head_dim, int topk_stride,
                                      float attn_scale, int fmt) {
    moengine::kernels::pdl_wait();
    const uint8_t* kv_cache = kv_ref.get();
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_sel = topk_counts[t];
    const int32_t* idx_row = topk_indices + static_cast<int64_t>(t) * topk_stride;
    const bool bf16 = static_cast<KvFmt>(fmt) == KvFmt::Bf16;
    const int64_t row_bytes = static_cast<int64_t>(dsa_kv_row_bytes(head_dim, bf16));

    const float q_val =
        (tid < head_dim) ? (q[(static_cast<int64_t>(t) * n_q_heads + h) * head_dim + tid] * attn_scale) : 0.0f;

    __shared__ float smem[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = (blockDim.x + 31) >> 5;
    const int groups = (head_dim + kDsaFp8ScaleGroup - 1) / kDsaFp8ScaleGroup;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int m = 0; m < n_sel; ++m) {
        const int j = idx_row[m];
        const uint8_t* row = kv_cache + static_cast<int64_t>(j) * row_bytes;
        float k_val = 0.0f;
        float v_val = 0.0f;
        if (tid < head_dim) {
            if (bf16) {
                const uint16_t* b = reinterpret_cast<const uint16_t*>(row);
                k_val = bf16_to_f32(b[tid]);
                v_val = bf16_to_f32(b[head_dim + tid]);
            } else {
                const float* sc = reinterpret_cast<const float*>(row + 2 * head_dim);
                const int g = tid / kDsaFp8ScaleGroup;
                k_val = from_e4m3(row[tid]) * sc[g];
                v_val = from_e4m3(row[head_dim + tid]) * sc[groups + g];
            }
        }
        const float prod = warp_sum(q_val * k_val);
        if (lane == 0) smem[wid] = prod;
        __syncthreads();
        float score = (tid < n_warps) ? smem[tid] : 0.0f;
        if (wid == 0) {
            score = warp_sum(score);
            if (lane == 0) smem[0] = score;
        }
        __syncthreads();
        score = smem[0];

        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);
        acc = fmaf(p, v_val, acc * alpha);
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    }

    if (tid < head_dim) {
        out[(static_cast<int64_t>(t) * n_q_heads + h) * head_dim + tid] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    }
}

int dsa_multiprocessors() {
    static const int sms = [] {
        int dev = 0, n = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        return std::max(n, 1);
    }();
    return sms;
}

int dsa_select_chunks(int rows, int64_t max_keys) {
    const int64_t by_keys = (max_keys + kTopChunkKeys - 1) / kTopChunkKeys;
    if (by_keys < 2) return 1;
    return static_cast<int>(
        std::max<int64_t>(1, std::min<int64_t>({by_keys, dsa_multiprocessors() / std::max(rows, 1), kTopMaxChunks})));
}

size_t dsa_select_scratch_words_impl(int max_rows, int topk, int64_t max_keys) {
    if (max_rows <= 0 || topk <= 0 || max_keys <= 0) return 0;
    const int64_t by_keys = std::min<int64_t>((max_keys + kTopChunkKeys - 1) / kTopChunkKeys, kTopMaxChunks);
    size_t words = 8;
    if (by_keys >= 2) {
        const size_t cand = static_cast<size_t>(max_rows) * static_cast<size_t>(by_keys) * static_cast<size_t>(topk) * 2;
        const size_t cnt = static_cast<size_t>(max_rows) * static_cast<size_t>(by_keys);
        words = cand + cnt + 8;
    }
    if (max_keys >= kFusedMinKeys) {
        const size_t cand_cap = static_cast<size_t>(topk) * 4;
        const size_t fused = static_cast<size_t>(kFusedMaxBatch) * (cand_cap * 2 + kFusedSampleKeys + 4) + 64;
        words = std::max(words, fused);
    }
    return words;
}

}  // namespace

size_t dsa_select_scratch_words() {
    return dsa_select_scratch_words_impl(kDsaScoreBatch, 2048, 1ll << 20);
}

size_t dsa_select_scratch_words(int max_rows, int topk, int64_t max_keys) {
    return dsa_select_scratch_words_impl(max_rows, topk, max_keys);
}

size_t dsa_sparse_mqa_workspace_floats(int n_tokens, int n_q_heads, int max_n_sel, int head_dim) {
    if (n_tokens <= 0 || n_q_heads <= 0 || max_n_sel <= 0 || head_dim <= 0) return 0;
    const size_t n_chunks = (static_cast<size_t>(max_n_sel) + kMqaSplitChunk - 1) / kMqaSplitChunk;
    const size_t heads = static_cast<size_t>(std::max(n_q_heads, kTcAttnMaxHeads));
    return static_cast<size_t>(n_tokens) * heads * n_chunks * (static_cast<size_t>(head_dim) + 2);
}

void dsa_indexer_append_and_topk(const float* idx_q, const float* idx_k_normed, const float* idx_w,
                                 uint8_t* idx_k_cache, float* score_scratch, uint32_t* sel_scratch,
                                 int32_t* topk_indices, int* topk_counts, int T, int pos0, int max_ctx,
                                 int n_idx_heads, int idx_dim, int topk, void* stream,
                                 IdxFmt idx_fmt, float q_amax_floor, float k_amax_floor) {
    if (T <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const CacheRef idx_k_ref{idx_k_cache, nullptr};
    {
        const int groups = (idx_dim + kDsaFp8ScaleGroup - 1) / kDsaFp8ScaleGroup;
        moengine::kernels::launch_pdl(idx_store_kernel<false>, T, 32 * groups, 0, cu, idx_k_normed, nullptr, pos0,
                                      idx_k_ref, T, idx_dim, static_cast<int>(idx_fmt), k_amax_floor);
        check_cuda(cudaGetLastError(), "dsa_indexer_append_k");
    }
    {
        const int threads = 256;
        dim3 grid((topk + threads - 1) / threads, T);
        moengine::kernels::launch_pdl(fill_causal_indices_kernel, grid, threads, 0, cu, topk_indices, topk_counts, T, pos0, topk);
        check_cuda(cudaGetLastError(), "dsa_indexer_fill_causal");
    }
    if (pos0 + T > topk) {
        const float w_scale = 1.0f / sqrtf(static_cast<float>(idx_dim * n_idx_heads));
        const bool can_fused = (T >= 8 && idx_fmt == IdxFmt::Fp8 && idx_dim == 128 && n_idx_heads == 4 && topk > 0 &&
                                topk <= kFusedBitonicCap && sel_scratch != nullptr && score_scratch != nullptr &&
                                (pos0 + T) >= kFusedMinKeys);
        for (int t0 = 0, bt = 0; t0 < T; t0 += bt) {
            const int fused_bt = std::min(kFusedMaxBatch, T - t0);
            const bool use_fused = can_fused && (pos0 + t0 + fused_bt >= kFusedMinKeys);
            bt = use_fused ? fused_bt : std::min(kDsaScoreBatch, T - t0);
            const int p0 = pos0 + t0;
            if (p0 + bt <= topk) continue;
            const int max_len = p0 + bt;
            if (use_fused) {
                const int cand_cap = topk * 4;
                const size_t cand_words = static_cast<size_t>(kFusedMaxBatch) * static_cast<size_t>(cand_cap) * 2;
                const size_t samp_words = static_cast<size_t>(kFusedMaxBatch) * kFusedSampleKeys;
                uint64_t* cand = reinterpret_cast<uint64_t*>(sel_scratch);
                uint32_t* samp = sel_scratch + cand_words;
                uint32_t* cut_key = samp + samp_words;
                int* cand_cnt = reinterpret_cast<int*>(cut_key + kFusedMaxBatch);
                int* retry_mask = cand_cnt + kFusedMaxBatch;
                int* retry_any = retry_mask + kFusedMaxBatch;
                // Zero cand_cnt, retry_mask, retry_any in a single tiny async memset.
                cudaMemsetAsync(cand_cnt, 0, static_cast<size_t>(kFusedMaxBatch * 2 + 4) * sizeof(int), cu);

                const int target_sample_blocks = (max_len >= 131072) ? kFusedSampleBlocks : 32;
                const int sample_stride = std::max(kTcScoreKeys, max_len / target_sample_blocks);
                const int n_sample_blocks =
                    std::min(target_sample_blocks, (max_len + sample_stride - 1) / sample_stride);
                const float* q_ptr = idx_q + static_cast<int64_t>(t0) * n_idx_heads * idx_dim;
                const float* w_ptr = idx_w + static_cast<int64_t>(t0) * n_idx_heads;
                int32_t* out_ptr = topk_indices + static_cast<int64_t>(t0) * topk;

                const unsigned n_panels_samp = static_cast<unsigned>((bt + kTcScoreRows - 1) / kTcScoreRows);
                const dim3 samp_grid(static_cast<unsigned>(n_sample_blocks), n_panels_samp);
                moengine::kernels::launch_pdl(dsa_indexer_sample_4panel_mma_e4m3_kernel,
                                              samp_grid, kTcScoreWarps * 32, 0, cu,
                                              q_ptr, w_ptr, idx_k_ref, samp, bt, p0, topk, w_scale, q_amax_floor,
                                              sample_stride);
                check_cuda(cudaGetLastError(), "dsa_indexer_sample_4panel");

                moengine::kernels::launch_pdl(dsa_indexer_cutoff_select_kernel, static_cast<unsigned>(bt), 256, 0, cu,
                                              samp, cut_key, bt, p0, topk, cand_cap, n_sample_blocks, sample_stride);
                check_cuda(cudaGetLastError(), "dsa_indexer_cutoff_select");

                const unsigned key_blocks = static_cast<unsigned>((max_len + kTcScoreKeys - 1) / kTcScoreKeys);
                moengine::kernels::launch_pdl(dsa_indexer_fused_4panel_mma_e4m3_kernel, key_blocks, kTcScoreWarps * 32,
                                              0, cu, q_ptr, w_ptr, idx_k_ref, cut_key, cand, cand_cnt, cand_cap, bt, p0,
                                              topk, w_scale, q_amax_floor);
                check_cuda(cudaGetLastError(), "dsa_indexer_fused_4panel");

                moengine::kernels::launch_pdl(dsa_indexer_fused_finalize_kernel, static_cast<unsigned>(bt),
                                              kTopSelThreads, 0, cu, cand, cand_cnt, cand_cap, out_ptr, retry_mask,
                                              retry_any, bt, p0, topk);
                check_cuda(cudaGetLastError(), "dsa_indexer_fused_finalize");

                // Zero-sync conditional retry in kDsaScoreBatch slices (exits immediately in < 2 us when *retry_any == 0).
                for (int rb = 0; rb < bt; rb += kDsaScoreBatch) {
                    const int rbt = std::min(kDsaScoreBatch, bt - rb);
                    const int rp0 = p0 + rb;
                    if (rp0 + rbt <= topk) continue;
                    const int rmax_len = rp0 + rbt;
                    dim3 rgrid(static_cast<unsigned>((rmax_len + kTcScoreKeys - 1) / kTcScoreKeys),
                               static_cast<unsigned>((rbt + kTcScoreRows - 1) / kTcScoreRows));
                    moengine::kernels::launch_pdl(dsa_indexer_score_mma_e4m3_retry_kernel, rgrid, kTcScoreWarps * 32,
                                                  0, cu, q_ptr + static_cast<int64_t>(rb) * n_idx_heads * idx_dim,
                                                  w_ptr + static_cast<int64_t>(rb) * n_idx_heads, idx_k_ref,
                                                  score_scratch, retry_mask + rb, retry_any, rbt, rp0, max_ctx, topk,
                                                  w_scale, q_amax_floor);
                    check_cuda(cudaGetLastError(), "dsa_indexer_score_retry");
                    moengine::kernels::launch_pdl(dsa_indexer_select_topk_retry_kernel, static_cast<unsigned>(rbt),
                                                  kTopkThreads, 0, cu, score_scratch,
                                                  out_ptr + static_cast<int64_t>(rb) * topk, retry_mask + rb, retry_any,
                                                  rp0, max_ctx, topk);
                    check_cuda(cudaGetLastError(), "dsa_indexer_select_retry");
                }
                continue;
            }
            if (idx_fmt == IdxFmt::Bf16) {
                const int threads = 128;
                dim3 grid((max_len + threads - 1) / threads, bt);
                moengine::kernels::launch_pdl(dsa_indexer_score_bf16_kernel<false>, grid, threads, 0, cu,
                    idx_q + static_cast<int64_t>(t0) * n_idx_heads * idx_dim,
                    idx_w + static_cast<int64_t>(t0) * n_idx_heads, idx_k_ref, score_scratch, nullptr, p0, max_ctx,
                    n_idx_heads, idx_dim, topk, w_scale);
            } else if (idx_dim == 128 && n_idx_heads == 4) {
                dim3 grid(static_cast<unsigned>((max_len + kTcScoreKeys - 1) / kTcScoreKeys),
                          static_cast<unsigned>((bt + kTcScoreRows - 1) / kTcScoreRows));
                moengine::kernels::launch_pdl(dsa_indexer_score_mma_e4m3_kernel<false>, grid, kTcScoreWarps * 32, 0, cu,
                    idx_q + static_cast<int64_t>(t0) * n_idx_heads * idx_dim,
                    idx_w + static_cast<int64_t>(t0) * n_idx_heads, idx_k_ref, score_scratch, bt, nullptr, p0,
                    max_ctx, topk, w_scale, q_amax_floor);
            } else {
                const int threads = 128;
                dim3 grid((max_len + threads - 1) / threads, bt);
                moengine::kernels::launch_pdl(dsa_indexer_score_kernel, grid, threads, 0, cu,
                    idx_q + static_cast<int64_t>(t0) * n_idx_heads * idx_dim,
                    idx_w + static_cast<int64_t>(t0) * n_idx_heads, idx_k_ref, score_scratch, p0, max_ctx,
                    n_idx_heads, idx_dim, topk, w_scale, q_amax_floor);
            }
            check_cuda(cudaGetLastError(), "dsa_indexer_score");
            const int chunks = dsa_select_chunks(bt, max_len);
            if (sel_scratch != nullptr && chunks >= 2) {
                const int chunk_keys =
                    static_cast<int>((((max_len + chunks - 1) / chunks) + 1023) / 1024 * 1024);
                const size_t cand_words = static_cast<size_t>(bt) * chunks * topk * 2;
                uint64_t* cand = reinterpret_cast<uint64_t*>(sel_scratch);
                int* count = reinterpret_cast<int*>(sel_scratch + cand_words);
                dim3 cgrid(static_cast<unsigned>(chunks), static_cast<unsigned>(bt));
                moengine::kernels::launch_pdl(dsa_indexer_select_topk_chunk_kernel<false>, cgrid, kTopSelThreads, 0, cu, score_scratch, max_ctx, nullptr, p0, topk, chunk_keys, chunks, cand, count);
                check_cuda(cudaGetLastError(), "dsa_indexer_select_chunk");
                int32_t* out = topk_indices + static_cast<int64_t>(t0) * topk;
                moengine::kernels::launch_pdl(dsa_indexer_select_topk_merge_kernel<false>, bt, kTopSelThreads, 0, cu, out, nullptr, p0, topk, chunk_keys, chunks, cand, count);
                check_cuda(cudaGetLastError(), "dsa_indexer_select_merge");
            } else {
                moengine::kernels::launch_pdl(dsa_indexer_select_topk_kernel<false>, bt, kTopkThreads, 0, cu, score_scratch, topk_indices + static_cast<int64_t>(t0) * topk, nullptr, p0, max_ctx, topk);
                check_cuda(cudaGetLastError(), "dsa_indexer_select_topk");
            }
        }
    }
}

namespace {

__global__ void dsa_zero_bytes_kernel(uint8_t* __restrict__ dst, size_t bytes) {
    const size_t n16 = bytes >> 4;
    uint4* dst16 = reinterpret_cast<uint4*>(dst);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4 zero16 = make_uint4(0u, 0u, 0u, 0u);
    if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        for (size_t i = tid; i < n16; i += stride) dst16[i] = zero16;
        for (size_t i = (n16 << 4) + tid; i < bytes; i += stride) dst[i] = 0u;
    } else {
        for (size_t i = tid; i < bytes; i += stride) dst[i] = 0u;
    }
}

__global__ void dsa_stage_begin_kernel(uint32_t* __restrict__ meta, uint32_t step) {
    uint32_t next = meta[0] + step;
    if (next <= step) next = step + 1u;
    meta[0] = next;
    meta[1] = 0u;
}

__global__ void dsa_stage_mark_unique_kernel(const int32_t* __restrict__ topk_indices,
                                             const int* __restrict__ topk_counts, int T, int topk_stride,
                                             uint32_t* __restrict__ stamp, int32_t* __restrict__ remap,
                                             int32_t* __restrict__ keys, uint32_t* __restrict__ meta, int cap,
                                             int max_ctx) {
    const int total = T * topk_stride;
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = idx / topk_stride;
    const int j = idx - r * topk_stride;
    if (j >= topk_counts[r]) return;
    const int32_t key = topk_indices[idx];
    if (key < 0 || key >= max_ctx) return;
    const uint32_t gen = meta[0];
    if (stamp[key] == gen) return;
    if (atomicExch(&stamp[key], gen) != gen) {
        const int slot = static_cast<int>(atomicAdd(&meta[1], 1u));
        if (slot < cap) {
            keys[slot] = key;
            remap[key] = slot;
        } else {
            remap[key] = -1;
        }
    }
}

template <bool BF16>
__global__ void dsa_stage_gather_kv_kernel(CacheRef kv_ref, uint8_t* __restrict__ stage_kv,
                                           const int32_t* __restrict__ keys, const uint32_t* __restrict__ meta,
                                           int cap) {
    const int n_unique = min(static_cast<int>(meta[1]), cap);
    if (n_unique <= 0) return;
    const uint8_t* kv_cache = kv_ref.get();
    const int warp_global = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = (static_cast<int>(gridDim.x) * blockDim.x) >> 5;
    constexpr size_t rb = dsa_kv_row_bytes(kTcAttnHeadDim, BF16);
    constexpr int n_vec = static_cast<int>(rb / 16);
    static_assert(rb % 16 == 0, "DSA KV row size must be 16-byte aligned for uint4 gather");
    for (int slot = warp_global; slot < n_unique; slot += n_warps) {
        const int32_t key = keys[slot];
        const uint4* src = reinterpret_cast<const uint4*>(kv_cache + static_cast<size_t>(key) * rb);
        uint4* dst = reinterpret_cast<uint4*>(stage_kv + static_cast<size_t>(slot) * rb);
#pragma unroll
        for (int v = lane; v < n_vec; v += 32) {
            dst[v] = src[v];
        }
    }
}

__global__ void dsa_stage_remap_topk_kernel(const int32_t* __restrict__ topk_indices,
                                            const int* __restrict__ topk_counts, int T, int topk_stride,
                                            const int32_t* __restrict__ remap, int32_t* __restrict__ topk_out,
                                            int max_ctx) {
    const int total = T * topk_stride;
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = idx / topk_stride;
    const int j = idx - r * topk_stride;
    if (j >= topk_counts[r]) return;
    const int32_t key = topk_indices[idx];
    const int32_t slot = (key >= 0 && key < max_ctx) ? remap[key] : -1;
    topk_out[idx] = (slot >= 0) ? slot : ~key;
}

__global__ void dsa_stage_mark_seg_kernel(const int32_t* __restrict__ topk_indices,
                                          const int* __restrict__ topk_counts, DsaSegTable segs, int seg_idx,
                                          int total_rows, int topk_stride, uint32_t* __restrict__ stamp,
                                          int32_t* __restrict__ remap, int32_t* __restrict__ keys,
                                          int32_t* __restrict__ key_seg, uint32_t* __restrict__ meta, int cap,
                                          int max_ctx) {
    const int total = total_rows * topk_stride;
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = idx / topk_stride;
    if (r < segs.row0[seg_idx] || r >= segs.row0[seg_idx + 1]) return;
    const int j = idx - r * topk_stride;
    if (j >= topk_counts[r]) return;
    const int32_t key = topk_indices[idx];
    if (key < 0 || key >= max_ctx) return;
    const uint32_t gen = meta[0] - static_cast<uint32_t>(seg_idx);
    if (stamp[key] == gen) return;
    if (atomicExch(&stamp[key], gen) != gen) {
        const int slot = static_cast<int>(atomicAdd(&meta[1], 1u));
        if (slot < cap) {
            keys[slot] = key;
            key_seg[slot] = seg_idx;
            remap[key] = slot;
        } else {
            remap[key] = -1;
        }
    }
}

__global__ void dsa_stage_remap_seg_kernel(const int32_t* __restrict__ topk_indices,
                                           const int* __restrict__ topk_counts, DsaSegTable segs, int seg_idx,
                                           int total_rows, int topk_stride, const int32_t* __restrict__ remap,
                                           int32_t* __restrict__ topk_out, int max_ctx) {
    const int total = total_rows * topk_stride;
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = idx / topk_stride;
    if (r < segs.row0[seg_idx] || r >= segs.row0[seg_idx + 1]) return;
    const int j = idx - r * topk_stride;
    if (j >= topk_counts[r]) return;
    const int32_t key = topk_indices[idx];
    const int32_t slot = (key >= 0 && key < max_ctx) ? remap[key] : -1;
    topk_out[idx] = (slot >= 0) ? slot : ~key;
}

__global__ void dsa_stage_passthrough_vram_segs_kernel(const int32_t* __restrict__ topk_indices,
                                                       const int* __restrict__ topk_counts, DsaSegTable segs,
                                                       uint32_t host_seg_mask, int total_rows, int topk_stride,
                                                       int32_t* __restrict__ topk_out) {
    const int total = total_rows * topk_stride;
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = idx / topk_stride;
    const int j = idx - r * topk_stride;
    if (j >= topk_counts[r]) return;
    int s = 0;
    while (s + 1 < segs.n && r >= segs.row0[s + 1]) ++s;
    if ((host_seg_mask & (1u << s)) != 0u) return;
    topk_out[idx] = ~topk_indices[idx];
}

template <bool BF16>
__global__ void dsa_stage_gather_segs_kv_kernel(DsaSegTable segs, uint8_t* __restrict__ stage_kv,
                                                const int32_t* __restrict__ keys, const int32_t* __restrict__ key_seg,
                                                const uint32_t* __restrict__ meta, int cap) {
    const int n_unique = min(static_cast<int>(meta[1]), cap);
    if (n_unique <= 0) return;
    const int warp_global = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = (static_cast<int>(gridDim.x) * blockDim.x) >> 5;
    constexpr size_t rb = dsa_kv_row_bytes(kTcAttnHeadDim, BF16);
    constexpr int n_vec = static_cast<int>(rb / 16);
    for (int slot = warp_global; slot < n_unique; slot += n_warps) {
        const int32_t key = keys[slot];
        const int seg = key_seg[slot];
        const uint8_t* kv_cache = segs.caches[seg];
        const uint4* src = reinterpret_cast<const uint4*>(kv_cache + static_cast<size_t>(key) * rb);
        uint4* dst = reinterpret_cast<uint4*>(stage_kv + static_cast<size_t>(slot) * rb);
#pragma unroll
        for (int v = lane; v < n_vec; v += 32) {
            dst[v] = src[v];
        }
    }
}

bool host_stage_usable(const DsaHostKvStage* hs, int rows) {
    return hs != nullptr && hs->kv != nullptr && hs->stamp != nullptr && hs->remap != nullptr && hs->keys != nullptr &&
           hs->meta != nullptr && hs->topk_out != nullptr && hs->cap > 0 && hs->max_ctx > 0 && rows > 0 &&
           rows <= hs->max_rows;
}

void run_host_kv_stage_single(CacheRef kv_ref, KvFmt kv_fmt, const int32_t* topk_indices, const int* topk_counts,
                              int T, int topk_stride, const DsaHostKvStage& hs, cudaStream_t cu) {
    const int total = T * topk_stride;
    const int blocks = (total + 255) / 256;
    dsa_stage_begin_kernel<<<1, 1, 0, cu>>>(hs.meta, 1u);
    dsa_stage_mark_unique_kernel<<<blocks, 256, 0, cu>>>(topk_indices, topk_counts, T, topk_stride, hs.stamp, hs.remap,
                                                         hs.keys, hs.meta, hs.cap, hs.max_ctx);
    if (kv_fmt == KvFmt::Bf16) {
        dsa_stage_gather_kv_kernel<true><<<256, 128, 0, cu>>>(kv_ref, hs.kv, hs.keys, hs.meta, hs.cap);
    } else {
        dsa_stage_gather_kv_kernel<false><<<256, 128, 0, cu>>>(kv_ref, hs.kv, hs.keys, hs.meta, hs.cap);
    }
    dsa_stage_remap_topk_kernel<<<blocks, 256, 0, cu>>>(topk_indices, topk_counts, T, topk_stride, hs.remap,
                                                        hs.topk_out, hs.max_ctx);
    check_cuda(cudaGetLastError(), "dsa_host_kv_stage_single");
}

}  // namespace

void dsa_zero_bytes(void* ptr, size_t bytes, void* stream) {
    if (ptr == nullptr || bytes == 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const size_t words = (bytes + 15u) >> 4;
    const int blocks = static_cast<int>(std::min<size_t>(256u, std::max<size_t>(1u, (words + 255u) / 256u)));
    dsa_zero_bytes_kernel<<<blocks, 256, 0, cu>>>(static_cast<uint8_t*>(ptr), bytes);
    check_cuda(cudaGetLastError(), "dsa_zero_bytes");
}

void dsa_sparse_mqa(const float* q, const float* k, const float* v, uint8_t* kv_cache, KvFmt kv_fmt,
                    const int32_t* topk_indices, const int* topk_counts, float* out, float* mqa_scratch, int T,
                    int pos0, int max_ctx, int n_q_heads, int head_dim, int topk_stride, void* stream,
                    float kv_scale_floor, const DsaHostKvStage* host_stage) {
    if (T <= 0) return;
    (void) max_ctx;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const CacheRef kv_ref{kv_cache, nullptr};
    {
        const int groups = (head_dim + kDsaFp8ScaleGroup - 1) / kDsaFp8ScaleGroup;
        moengine::kernels::launch_pdl(kv_store_kernel<false>, T, 32 * 2 * groups, 0, cu, k, v, nullptr, pos0, kv_ref,
                                      T, head_dim, static_cast<int>(kv_fmt), kv_scale_floor);
        check_cuda(cudaGetLastError(), "dsa_append_kv");
    }
    const float attn_scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    if (head_dim == 256 && n_q_heads <= kTcAttnMaxHeads && mqa_scratch != nullptr) {
        const int max_n_sel = std::min(pos0 + T, topk_stride);
        const int n_chunks = std::max(1, (max_n_sel + kTcAttnChunk - 1) / kTcAttnChunk);
        const int slice = std::min(T, kDsaSparseMqaSplitMaxT);
        const bool use_stage = host_stage_usable(host_stage, slice);
        float* partial_o = mqa_scratch;
        float* partial_ml = mqa_scratch + static_cast<size_t>(slice) * kTcAttnMaxHeads * n_chunks * kTcAttnHeadDim;
        for (int r0 = 0; r0 < T; r0 += slice) {
            const int n = std::min(slice, T - r0);
            const int32_t* attn_topk = topk_indices;
            const uint8_t* stage_kv = nullptr;
            if (use_stage) {
                run_host_kv_stage_single(kv_ref, kv_fmt, topk_indices + static_cast<size_t>(r0) * topk_stride,
                                         topk_counts + r0, n, topk_stride, *host_stage, cu);
                attn_topk = host_stage->topk_out;
                stage_kv = host_stage->kv;
            }
            dim3 grid(static_cast<unsigned>(n_chunks), static_cast<unsigned>(n));
            if (kv_fmt == KvFmt::Bf16) {
                moengine::kernels::launch_pdl(dsa_sparse_mqa_256_mma_bf16_kernel<true>, grid, kTcAttnThreads, 0, cu, q, kv_ref, attn_topk, topk_counts, n_q_heads, topk_stride, n_chunks, attn_scale, partial_o,
                    partial_ml, r0, DsaSegTable{}, stage_kv);
            } else {
                moengine::kernels::launch_pdl(dsa_sparse_mqa_256_mma_bf16_kernel<false>, grid, kTcAttnThreads, 0, cu, q, kv_ref, attn_topk, topk_counts, n_q_heads, topk_stride, n_chunks, attn_scale, partial_o,
                    partial_ml, r0, DsaSegTable{}, stage_kv);
            }
            check_cuda(cudaGetLastError(), "dsa_sparse_mqa_256_mma_bf16");
            moengine::kernels::launch_pdl(dsa_sparse_mqa_256_mma_bf16_merge_kernel,
                                          dim3(static_cast<unsigned>(n_q_heads), static_cast<unsigned>(n)),
                                          kTcAttnThreads, 0, cu, topk_counts, n_q_heads, n_chunks, partial_o,
                                          partial_ml, out, r0);
            check_cuda(cudaGetLastError(), "dsa_sparse_mqa_256_mma_bf16_merge");
        }
    } else if (head_dim == 256) {
        const int max_n_sel = std::min(pos0 + T, topk_stride);
        const bool use_split = T <= kDsaSparseMqaSplitMaxT && topk_stride >= 256 && max_n_sel >= 256 &&
                               mqa_scratch != nullptr;
        if (use_split) {
            const int n_chunks = (max_n_sel + kMqaSplitChunk - 1) / kMqaSplitChunk;
            float* partial_o = mqa_scratch;
            float* partial_ml = mqa_scratch + static_cast<size_t>(T) * n_q_heads * n_chunks * 256;
            dim3 split_grid(n_chunks, (n_q_heads + kMqaSplitHeads - 1) / kMqaSplitHeads, T);
            if (kv_fmt == KvFmt::Bf16) {
                moengine::kernels::launch_pdl(dsa_sparse_mqa_256_split_kernel<true>, split_grid, kMqaSplitThreads, 0, cu, q, kv_ref, topk_indices, topk_counts, partial_o, partial_ml, n_q_heads, topk_stride, n_chunks,
                    attn_scale);
            } else {
                moengine::kernels::launch_pdl(dsa_sparse_mqa_256_split_kernel<false>, split_grid, kMqaSplitThreads, 0, cu, q, kv_ref, topk_indices, topk_counts, partial_o, partial_ml, n_q_heads, topk_stride, n_chunks,
                    attn_scale);
            }
            check_cuda(cudaGetLastError(), "dsa_sparse_mqa_256_split");
            dim3 merge_grid(n_q_heads, T);
            moengine::kernels::launch_pdl(dsa_sparse_mqa_256_merge_kernel, merge_grid, 256, 0, cu, partial_o, partial_ml, out, n_q_heads,
                                                                        n_chunks);
            check_cuda(cudaGetLastError(), "dsa_sparse_mqa_256_merge");
        } else {
            dim3 grid(n_q_heads, T);
            if (kv_fmt == KvFmt::Bf16) {
                moengine::kernels::launch_pdl(dsa_sparse_mqa_256_kernel<true>, grid, 256, 0, cu, q, kv_ref, topk_indices, topk_counts, out,
                                                                      n_q_heads, topk_stride, attn_scale);
            } else {
                moengine::kernels::launch_pdl(dsa_sparse_mqa_256_kernel<false>, grid, 256, 0, cu, q, kv_ref, topk_indices, topk_counts, out,
                                                                       n_q_heads, topk_stride, attn_scale);
            }
            check_cuda(cudaGetLastError(), "dsa_sparse_mqa_256");
        }
    } else {
        dim3 grid(n_q_heads, T);
        int threads = 256;
        while (threads < head_dim) threads <<= 1;
        moengine::kernels::launch_pdl(dsa_sparse_mqa_kernel, grid, threads, 0, cu, q, kv_ref, topk_indices, topk_counts, out, n_q_heads,
                                                        head_dim, topk_stride, attn_scale, static_cast<int>(kv_fmt));
        check_cuda(cudaGetLastError(), "dsa_sparse_mqa");
    }
}

void dsa_indexer_append_only(const float* idx_k_normed, uint8_t* idx_k_cache, int T, int pos0, int idx_dim,
                             void* stream, IdxFmt idx_fmt, float k_amax_floor) {
    if (T <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const CacheRef idx_k_ref{idx_k_cache, nullptr};
    const int groups = (idx_dim + kDsaFp8ScaleGroup - 1) / kDsaFp8ScaleGroup;
    moengine::kernels::launch_pdl(idx_store_kernel<false>, T, 32 * groups, 0, cu, idx_k_normed, nullptr, pos0,
                                  idx_k_ref, T, idx_dim, static_cast<int>(idx_fmt), k_amax_floor);
    check_cuda(cudaGetLastError(), "dsa_indexer_append_only");
}

void dsa_kv_append_only(const float* k, const float* v, uint8_t* kv_cache, KvFmt kv_fmt, int T, int pos0,
                        int head_dim, void* stream, float kv_scale_floor) {
    if (T <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const CacheRef kv_ref{kv_cache, nullptr};
    const int groups = (head_dim + kDsaFp8ScaleGroup - 1) / kDsaFp8ScaleGroup;
    moengine::kernels::launch_pdl(kv_store_kernel<false>, T, 32 * 2 * groups, 0, cu, k, v, nullptr, pos0, kv_ref, T,
                                  head_dim, static_cast<int>(kv_fmt), kv_scale_floor);
    check_cuda(cudaGetLastError(), "dsa_kv_append_only");
}

namespace {

void dsa_indexer_append_causal_dpos_impl(const float* idx_k_normed, CacheRef idx_k_ref, int32_t* topk_indices,
                                         int* topk_counts, int T, const int32_t* d_pos, int idx_dim, int topk,
                                         void* stream, IdxFmt idx_fmt, float k_amax_floor) {
    if (T <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    {
        const int groups = (idx_dim + kDsaFp8ScaleGroup - 1) / kDsaFp8ScaleGroup;
        moengine::kernels::launch_pdl(idx_store_kernel<true>, T, 32 * groups, 0, cu, idx_k_normed, d_pos, 0,
                                      idx_k_ref, T, idx_dim, static_cast<int>(idx_fmt), k_amax_floor);
        check_cuda(cudaGetLastError(), "dsa_indexer_append_k_dpos");
    }
    {
        const int threads = 256;
        dim3 grid((topk + threads - 1) / threads, T);
        moengine::kernels::launch_pdl(fill_causal_indices_dpos_kernel, grid, threads, 0, cu, topk_indices, topk_counts, T, d_pos, topk);
        check_cuda(cudaGetLastError(), "dsa_indexer_fill_causal_dpos");
    }
}

void dsa_indexer_append_and_topk_dpos_impl(const float* idx_q, const float* idx_k_normed, const float* idx_w,
                                           CacheRef idx_k_ref, float* score_scratch, uint32_t* sel_scratch,
                                           int32_t* topk_indices, int* topk_counts, int T, const int32_t* d_pos,
                                           int max_keys, int max_ctx, int n_idx_heads, int idx_dim, int topk,
                                           void* stream, IdxFmt idx_fmt, float q_amax_floor, float k_amax_floor) {
    if (T <= 0) return;
    dsa_indexer_append_causal_dpos_impl(idx_k_normed, idx_k_ref, topk_indices, topk_counts, T, d_pos, idx_dim, topk,
                                        stream, idx_fmt, k_amax_floor);
    if (max_keys <= topk) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const float w_scale = 1.0f / sqrtf(static_cast<float>(idx_dim * n_idx_heads));
    const int capped_keys = std::min(max_keys, max_ctx);
    if (idx_fmt == IdxFmt::Bf16) {
        const int threads = 128;
        dim3 score_grid(static_cast<unsigned>((capped_keys + threads - 1) / threads), static_cast<unsigned>(T));
        moengine::kernels::launch_pdl(dsa_indexer_score_bf16_kernel<true>, score_grid, threads, 0, cu, idx_q, idx_w,
                                      idx_k_ref, score_scratch, d_pos, 0, max_ctx, n_idx_heads, idx_dim, topk,
                                      w_scale);
    } else {
        dim3 score_grid(static_cast<unsigned>((capped_keys + kTcScoreKeys - 1) / kTcScoreKeys),
                        static_cast<unsigned>((T + kTcScoreRows - 1) / kTcScoreRows));
        moengine::kernels::launch_pdl(dsa_indexer_score_mma_e4m3_kernel<true>, score_grid, kTcScoreWarps * 32, 0, cu,
                                      idx_q, idx_w, idx_k_ref, score_scratch, T, d_pos, 0, max_ctx, topk, w_scale,
                                      q_amax_floor);
    }
    check_cuda(cudaGetLastError(), "dsa_indexer_score_dpos");
    const int chunks = dsa_select_chunks(T, capped_keys);
    if (sel_scratch != nullptr && chunks >= 2) {
        const int chunk_keys =
            static_cast<int>((((capped_keys + chunks - 1) / chunks) + 1023) / 1024 * 1024);
        const size_t cand_words = static_cast<size_t>(T) * chunks * topk * 2;
        uint64_t* cand = reinterpret_cast<uint64_t*>(sel_scratch);
        int* count = reinterpret_cast<int*>(sel_scratch + cand_words);
        dim3 cgrid(static_cast<unsigned>(chunks), static_cast<unsigned>(T));
        moengine::kernels::launch_pdl(dsa_indexer_select_topk_chunk_kernel<true>, cgrid, kTopSelThreads, 0, cu, score_scratch, max_ctx, d_pos, 0, topk, chunk_keys, chunks, cand, count);
        check_cuda(cudaGetLastError(), "dsa_indexer_select_chunk_dpos");
        moengine::kernels::launch_pdl(dsa_indexer_select_topk_merge_kernel<true>, T, kTopSelThreads, 0, cu, topk_indices, d_pos, 0, topk, chunk_keys, chunks, cand, count);
        check_cuda(cudaGetLastError(), "dsa_indexer_select_merge_dpos");
    } else {
        moengine::kernels::launch_pdl(dsa_indexer_select_topk_kernel<true>, T, kTopkThreads, 0, cu, score_scratch, topk_indices, d_pos, 0, max_ctx, topk);
        check_cuda(cudaGetLastError(), "dsa_indexer_select_topk_dpos");
    }
}

void dsa_sparse_mqa_dpos_impl(const float* q, const float* k, const float* v, CacheRef kv_ref, KvFmt kv_fmt,
                              const int32_t* topk_indices, const int* topk_counts, float* out, float* mqa_scratch,
                              int T, const int32_t* d_pos, int n_q_heads, int head_dim, int topk_stride,
                              void* stream, float kv_scale_floor, const DsaHostKvStage* host_stage = nullptr) {
    if (T <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    {
        const int groups = (head_dim + kDsaFp8ScaleGroup - 1) / kDsaFp8ScaleGroup;
        moengine::kernels::launch_pdl(kv_store_kernel<true>, T, 32 * 2 * groups, 0, cu, k, v, d_pos, 0, kv_ref, T,
                                      head_dim, static_cast<int>(kv_fmt), kv_scale_floor);
        check_cuda(cudaGetLastError(), "dsa_append_kv_dpos");
    }
    const float attn_scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    if (head_dim == 256 && n_q_heads <= kTcAttnMaxHeads && mqa_scratch != nullptr) {
        const int n_chunks = std::max(1, (topk_stride + kTcAttnChunk - 1) / kTcAttnChunk);
        const int slice = std::min(T, kDsaSparseMqaSplitMaxT);
        const bool use_stage = host_stage_usable(host_stage, slice);
        float* partial_o = mqa_scratch;
        float* partial_ml = mqa_scratch + static_cast<size_t>(slice) * kTcAttnMaxHeads * n_chunks * kTcAttnHeadDim;
        for (int r0 = 0; r0 < T; r0 += slice) {
            const int n = std::min(slice, T - r0);
            const int32_t* attn_topk = topk_indices;
            const uint8_t* stage_kv = nullptr;
            if (use_stage) {
                run_host_kv_stage_single(kv_ref, kv_fmt, topk_indices + static_cast<size_t>(r0) * topk_stride,
                                         topk_counts + r0, n, topk_stride, *host_stage, cu);
                attn_topk = host_stage->topk_out;
                stage_kv = host_stage->kv;
            }
            dim3 grid(static_cast<unsigned>(n_chunks), static_cast<unsigned>(n));
            if (kv_fmt == KvFmt::Bf16) {
                moengine::kernels::launch_pdl(dsa_sparse_mqa_256_mma_bf16_kernel<true>, grid, kTcAttnThreads, 0, cu, q, kv_ref, attn_topk, topk_counts, n_q_heads, topk_stride, n_chunks, attn_scale, partial_o,
                    partial_ml, r0, DsaSegTable{}, stage_kv);
            } else {
                moengine::kernels::launch_pdl(dsa_sparse_mqa_256_mma_bf16_kernel<false>, grid, kTcAttnThreads, 0, cu, q, kv_ref, attn_topk, topk_counts, n_q_heads, topk_stride, n_chunks, attn_scale, partial_o,
                    partial_ml, r0, DsaSegTable{}, stage_kv);
            }
            check_cuda(cudaGetLastError(), "dsa_sparse_mqa_256_mma_bf16");
            moengine::kernels::launch_pdl(dsa_sparse_mqa_256_mma_bf16_merge_kernel,
                                          dim3(static_cast<unsigned>(n_q_heads), static_cast<unsigned>(n)),
                                          kTcAttnThreads, 0, cu, topk_counts, n_q_heads, n_chunks, partial_o,
                                          partial_ml, out, r0);
            check_cuda(cudaGetLastError(), "dsa_sparse_mqa_256_mma_bf16_merge");
        }
    } else if (head_dim == 256) {
        const bool use_split = T <= kDsaSparseMqaSplitMaxT && topk_stride >= 256 && mqa_scratch != nullptr;
        if (use_split) {
            const int n_chunks = (topk_stride + kMqaSplitChunk - 1) / kMqaSplitChunk;
            float* partial_o = mqa_scratch;
            float* partial_ml = mqa_scratch + static_cast<size_t>(T) * n_q_heads * n_chunks * 256;
            dim3 split_grid(n_chunks, (n_q_heads + kMqaSplitHeads - 1) / kMqaSplitHeads, T);
            if (kv_fmt == KvFmt::Bf16) {
                moengine::kernels::launch_pdl(dsa_sparse_mqa_256_split_kernel<true>, split_grid, kMqaSplitThreads, 0, cu, q, kv_ref, topk_indices, topk_counts, partial_o, partial_ml, n_q_heads, topk_stride, n_chunks,
                    attn_scale);
            } else {
                moengine::kernels::launch_pdl(dsa_sparse_mqa_256_split_kernel<false>, split_grid, kMqaSplitThreads, 0, cu, q, kv_ref, topk_indices, topk_counts, partial_o, partial_ml, n_q_heads, topk_stride, n_chunks,
                    attn_scale);
            }
            check_cuda(cudaGetLastError(), "dsa_sparse_mqa_256_split_dpos");
            dim3 merge_grid(n_q_heads, T);
            moengine::kernels::launch_pdl(dsa_sparse_mqa_256_merge_kernel, merge_grid, 256, 0, cu, partial_o, partial_ml, out, n_q_heads,
                                                                        n_chunks);
            check_cuda(cudaGetLastError(), "dsa_sparse_mqa_256_merge_dpos");
        } else {
            dim3 grid(n_q_heads, T);
            if (kv_fmt == KvFmt::Bf16) {
                moengine::kernels::launch_pdl(dsa_sparse_mqa_256_kernel<true>, grid, 256, 0, cu, q, kv_ref, topk_indices, topk_counts, out,
                                                                      n_q_heads, topk_stride, attn_scale);
            } else {
                moengine::kernels::launch_pdl(dsa_sparse_mqa_256_kernel<false>, grid, 256, 0, cu, q, kv_ref, topk_indices, topk_counts, out,
                                                                       n_q_heads, topk_stride, attn_scale);
            }
            check_cuda(cudaGetLastError(), "dsa_sparse_mqa_dpos");
        }
    } else {
        dim3 grid(n_q_heads, T);
        int threads = 256;
        while (threads < head_dim) threads <<= 1;
        moengine::kernels::launch_pdl(dsa_sparse_mqa_kernel, grid, threads, 0, cu, q, kv_ref, topk_indices, topk_counts, out, n_q_heads,
                                                        head_dim, topk_stride, attn_scale, static_cast<int>(kv_fmt));
        check_cuda(cudaGetLastError(), "dsa_sparse_mqa_dpos");
    }
}

}  // namespace

void dsa_indexer_append_causal_dpos(const float* idx_k_normed, uint8_t* idx_k_cache, int32_t* topk_indices,
                                    int* topk_counts, int T, const int32_t* d_pos, int idx_dim, int topk,
                                    void* stream, IdxFmt idx_fmt, float k_amax_floor) {
    dsa_indexer_append_causal_dpos_impl(idx_k_normed, CacheRef{idx_k_cache, nullptr}, topk_indices, topk_counts, T,
                                        d_pos, idx_dim, topk, stream, idx_fmt, k_amax_floor);
}

void dsa_indexer_append_causal_dpos_ptrs(const float* idx_k_normed, uint8_t** idx_k_cache_slot,
                                         int32_t* topk_indices, int* topk_counts, int T, const int32_t* d_pos,
                                         int idx_dim, int topk, void* stream, IdxFmt idx_fmt, float k_amax_floor) {
    dsa_indexer_append_causal_dpos_impl(idx_k_normed, CacheRef{nullptr, idx_k_cache_slot}, topk_indices, topk_counts,
                                        T, d_pos, idx_dim, topk, stream, idx_fmt, k_amax_floor);
}

void dsa_indexer_append_and_topk_dpos(const float* idx_q, const float* idx_k_normed, const float* idx_w,
                                      uint8_t* idx_k_cache, float* score_scratch, uint32_t* sel_scratch,
                                      int32_t* topk_indices, int* topk_counts, int T, const int32_t* d_pos,
                                      int max_keys, int max_ctx, int n_idx_heads, int idx_dim, int topk, void* stream,
                                      IdxFmt idx_fmt, float q_amax_floor, float k_amax_floor) {
    dsa_indexer_append_and_topk_dpos_impl(idx_q, idx_k_normed, idx_w, CacheRef{idx_k_cache, nullptr}, score_scratch,
                                          sel_scratch, topk_indices, topk_counts, T, d_pos, max_keys, max_ctx,
                                          n_idx_heads, idx_dim, topk, stream, idx_fmt, q_amax_floor, k_amax_floor);
}

void dsa_indexer_append_and_topk_dpos_ptrs(const float* idx_q, const float* idx_k_normed, const float* idx_w,
                                           uint8_t** idx_k_cache_slot, float* score_scratch,
                                           uint32_t* sel_scratch, int32_t* topk_indices, int* topk_counts, int T,
                                           const int32_t* d_pos, int max_keys, int max_ctx, int n_idx_heads,
                                           int idx_dim, int topk, void* stream, IdxFmt idx_fmt, float q_amax_floor,
                                           float k_amax_floor) {
    dsa_indexer_append_and_topk_dpos_impl(idx_q, idx_k_normed, idx_w, CacheRef{nullptr, idx_k_cache_slot},
                                          score_scratch, sel_scratch, topk_indices, topk_counts, T, d_pos, max_keys,
                                          max_ctx, n_idx_heads, idx_dim, topk, stream, idx_fmt, q_amax_floor,
                                          k_amax_floor);
}

void dsa_sparse_mqa_dpos(const float* q, const float* k, const float* v, uint8_t* kv_cache, KvFmt kv_fmt,
                         const int32_t* topk_indices, const int* topk_counts, float* out, float* mqa_scratch, int T,
                         const int32_t* d_pos, int n_q_heads, int head_dim, int topk_stride, void* stream,
                         float kv_scale_floor, const DsaHostKvStage* host_stage) {
    dsa_sparse_mqa_dpos_impl(q, k, v, CacheRef{kv_cache, nullptr}, kv_fmt, topk_indices, topk_counts, out,
                             mqa_scratch, T, d_pos, n_q_heads, head_dim, topk_stride, stream, kv_scale_floor,
                             host_stage);
}

void dsa_sparse_mqa_dpos_ptrs(const float* q, const float* k, const float* v, uint8_t** kv_cache_slot,
                              KvFmt kv_fmt, const int32_t* topk_indices, const int* topk_counts, float* out,
                              float* mqa_scratch, int T, const int32_t* d_pos, int n_q_heads, int head_dim,
                              int topk_stride, void* stream, float kv_scale_floor) {
    dsa_sparse_mqa_dpos_impl(q, k, v, CacheRef{nullptr, kv_cache_slot}, kv_fmt, topk_indices, topk_counts, out,
                             mqa_scratch, T, d_pos, n_q_heads, head_dim, topk_stride, stream, kv_scale_floor);
}

namespace {

__device__ __forceinline__ int find_seg_for_row(const DsaSegTable& segs, int r) {
    int s = 0;
    while (s + 1 < segs.n && r >= segs.row0[s + 1]) ++s;
    return s;
}

__global__ void idx_store_segs_kernel(const float* __restrict__ src, DsaSegTable segs, int rows, int idx_dim, int fmt,
                                      float k_amax_floor) {
    moengine::kernels::pdl_wait();
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int s = find_seg_for_row(segs, r);
    uint8_t* cache = segs.caches[s];
    const int pos = segs.pos[s] + (r - segs.row0[s]);
    const bool bf16 = static_cast<IdxFmt>(fmt) == IdxFmt::Bf16;
    const int groups = (idx_dim + kDsaFp8ScaleGroup - 1) / kDsaFp8ScaleGroup;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= groups) return;
    const int base = warp * kDsaFp8ScaleGroup;
    const int count = min(kDsaFp8ScaleGroup, idx_dim - base);
    const int64_t row_bytes = static_cast<int64_t>(dsa_idx_row_bytes(idx_dim, bf16));
    uint8_t* row = cache + static_cast<int64_t>(pos) * row_bytes;
    const float* row_src = src + static_cast<int64_t>(r) * idx_dim;
    if (bf16) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(row) + base;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int off = lane + 32 * i;
            if (off < count) dst[off] = f32_to_bf16(row_src[base + off]);
        }
        return;
    }
    const float sc = quantize_group_4(row_src, base, count, row, lane, k_amax_floor, 0.0f);
    if (lane == 0) reinterpret_cast<float*>(row + idx_dim)[warp] = sc;
}

__global__ void fill_causal_indices_segs_kernel(int32_t* __restrict__ topk_indices, int* __restrict__ topk_counts,
                                                DsaSegTable segs, int rows, int topk) {
    moengine::kernels::pdl_wait();
    const int r = blockIdx.y;
    if (r >= rows) return;
    const int s = find_seg_for_row(segs, r);
    const int cur_len = segs.pos[s] + (r - segs.row0[s]) + 1;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        topk_counts[r] = (cur_len < topk) ? cur_len : topk;
    }
    if (cur_len > topk) return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < cur_len) topk_indices[static_cast<int64_t>(r) * topk + j] = j;
}

__global__ void kv_store_segs_kernel(const float* __restrict__ k, const float* __restrict__ v, DsaSegTable segs,
                                     int rows, int head_dim, int fmt, float scale_floor) {
    moengine::kernels::pdl_wait();
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int s = find_seg_for_row(segs, r);
    uint8_t* cache = segs.caches[s];
    const int pos = segs.pos[s] + (r - segs.row0[s]);
    const bool bf16 = static_cast<KvFmt>(fmt) == KvFmt::Bf16;
    const int groups = (head_dim + kDsaFp8ScaleGroup - 1) / kDsaFp8ScaleGroup;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= 2 * groups) return;
    const bool is_v = warp >= groups;
    const int g = is_v ? warp - groups : warp;
    const int base = g * kDsaFp8ScaleGroup;
    const int count = min(kDsaFp8ScaleGroup, head_dim - base);
    const int64_t row_bytes = static_cast<int64_t>(dsa_kv_row_bytes(head_dim, bf16));
    uint8_t* row = cache + static_cast<int64_t>(pos) * row_bytes;
    const float* src = (is_v ? v : k) + static_cast<int64_t>(r) * head_dim;
    if (bf16) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(row) + (is_v ? head_dim : 0) + base;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int off = lane + 32 * i;
            if (off < count) dst[off] = f32_to_bf16(src[base + off]);
        }
        return;
    }
    uint8_t* dst = row + (is_v ? head_dim : 0);
    const float sc = quantize_group_4(src, base, count, dst, lane, 0.0f, scale_floor);
    if (lane == 0) {
        reinterpret_cast<float*>(row + 2 * head_dim)[(is_v ? groups : 0) + g] = sc;
    }
}

}  // namespace

void dsa_indexer_append_causal_segs(const float* idx_k_normed, const DsaSegTable& segs, int total_rows,
                                    int32_t* topk_indices, int* topk_counts, int idx_dim, int topk, void* stream,
                                    IdxFmt idx_fmt, float k_amax_floor) {
    if (total_rows <= 0 || segs.n <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    {
        const int groups = (idx_dim + kDsaFp8ScaleGroup - 1) / kDsaFp8ScaleGroup;
        moengine::kernels::launch_pdl(idx_store_segs_kernel, total_rows, 32 * groups, 0, cu, idx_k_normed, segs,
                                      total_rows, idx_dim, static_cast<int>(idx_fmt), k_amax_floor);
        check_cuda(cudaGetLastError(), "dsa_indexer_append_k_segs");
    }
    {
        const int threads = 256;
        dim3 grid((topk + threads - 1) / threads, total_rows);
        moengine::kernels::launch_pdl(fill_causal_indices_segs_kernel, grid, threads, 0, cu, topk_indices, topk_counts,
                                      segs, total_rows, topk);
        check_cuda(cudaGetLastError(), "dsa_indexer_fill_causal_segs");
    }
}

void dsa_indexer_topk_only_dpos_ptrs(const float* idx_q, const float* idx_w, uint8_t** idx_k_cache_slot,
                                     float* score_scratch, uint32_t* sel_scratch, int32_t* topk_indices, int T,
                                     const int32_t* d_pos, int max_keys, int max_ctx, int n_idx_heads, int idx_dim,
                                     int topk, void* stream, IdxFmt idx_fmt, float q_amax_floor) {
    if (T <= 0 || max_keys <= topk) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const CacheRef idx_k_ref{nullptr, idx_k_cache_slot};
    const float w_scale = 1.0f / sqrtf(static_cast<float>(idx_dim * n_idx_heads));
    const int capped_keys = std::min(max_keys, max_ctx);
    if (idx_fmt == IdxFmt::Bf16) {
        const int threads = 128;
        dim3 score_grid(static_cast<unsigned>((capped_keys + threads - 1) / threads), static_cast<unsigned>(T));
        moengine::kernels::launch_pdl(dsa_indexer_score_bf16_kernel<true>, score_grid, threads, 0, cu, idx_q, idx_w,
                                      idx_k_ref, score_scratch, d_pos, 0, max_ctx, n_idx_heads, idx_dim, topk,
                                      w_scale);
    } else {
        dim3 score_grid(static_cast<unsigned>((capped_keys + kTcScoreKeys - 1) / kTcScoreKeys),
                        static_cast<unsigned>((T + kTcScoreRows - 1) / kTcScoreRows));
        moengine::kernels::launch_pdl(dsa_indexer_score_mma_e4m3_kernel<true>, score_grid, kTcScoreWarps * 32, 0, cu,
                                      idx_q, idx_w, idx_k_ref, score_scratch, T, d_pos, 0, max_ctx, topk, w_scale,
                                      q_amax_floor);
    }
    check_cuda(cudaGetLastError(), "dsa_indexer_score_only_dpos");
    const int chunks = dsa_select_chunks(T, capped_keys);
    if (sel_scratch != nullptr && chunks >= 2) {
        const int chunk_keys =
            static_cast<int>((((capped_keys + chunks - 1) / chunks) + 1023) / 1024 * 1024);
        const size_t cand_words = static_cast<size_t>(T) * chunks * topk * 2;
        uint64_t* cand = reinterpret_cast<uint64_t*>(sel_scratch);
        int* count = reinterpret_cast<int*>(sel_scratch + cand_words);
        dim3 cgrid(static_cast<unsigned>(chunks), static_cast<unsigned>(T));
        moengine::kernels::launch_pdl(dsa_indexer_select_topk_chunk_kernel<true>, cgrid, kTopSelThreads, 0, cu,
                                      score_scratch, max_ctx, d_pos, 0, topk, chunk_keys, chunks, cand, count);
        check_cuda(cudaGetLastError(), "dsa_indexer_select_chunk_only_dpos");
        moengine::kernels::launch_pdl(dsa_indexer_select_topk_merge_kernel<true>, T, kTopSelThreads, 0, cu,
                                      topk_indices, d_pos, 0, topk, chunk_keys, chunks, cand, count);
        check_cuda(cudaGetLastError(), "dsa_indexer_select_merge_only_dpos");
    } else {
        moengine::kernels::launch_pdl(dsa_indexer_select_topk_kernel<true>, T, kTopkThreads, 0, cu, score_scratch,
                                      topk_indices, d_pos, 0, max_ctx, topk);
        check_cuda(cudaGetLastError(), "dsa_indexer_select_topk_only_dpos");
    }
}

void dsa_sparse_mqa_segs(const float* q, const float* k, const float* v, const DsaSegTable& segs, int total_rows,
                         KvFmt kv_fmt, const int32_t* topk_indices, const int* topk_counts, float* out,
                         float* mqa_scratch, int n_q_heads, int head_dim, int topk_stride, void* stream,
                         float kv_scale_floor, const DsaHostKvStage* host_stage, uint32_t host_seg_mask) {
    if (total_rows <= 0 || segs.n <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    {
        const int groups = (head_dim + kDsaFp8ScaleGroup - 1) / kDsaFp8ScaleGroup;
        moengine::kernels::launch_pdl(kv_store_segs_kernel, total_rows, 32 * 2 * groups, 0, cu, k, v, segs, total_rows,
                                      head_dim, static_cast<int>(kv_fmt), kv_scale_floor);
        check_cuda(cudaGetLastError(), "dsa_append_kv_segs");
    }
    const int32_t* attn_topk = topk_indices;
    const uint8_t* stage_kv = nullptr;
    const bool use_stage = host_seg_mask != 0u && head_dim == 256 && n_q_heads <= kTcAttnMaxHeads &&
                           host_stage_usable(host_stage, total_rows) && host_stage->key_seg != nullptr;
    if (use_stage) {
        const int total = total_rows * topk_stride;
        const int blocks = (total + 255) / 256;
        dsa_stage_begin_kernel<<<1, 1, 0, cu>>>(host_stage->meta, static_cast<uint32_t>(segs.n));
        bool any_vram = false;
        for (int s = 0; s < segs.n; ++s) {
            if ((host_seg_mask & (1u << s)) != 0u) {
                dsa_stage_mark_seg_kernel<<<blocks, 256, 0, cu>>>(
                    topk_indices, topk_counts, segs, s, total_rows, topk_stride, host_stage->stamp, host_stage->remap,
                    host_stage->keys, host_stage->key_seg, host_stage->meta, host_stage->cap, host_stage->max_ctx);
                dsa_stage_remap_seg_kernel<<<blocks, 256, 0, cu>>>(
                    topk_indices, topk_counts, segs, s, total_rows, topk_stride, host_stage->remap,
                    host_stage->topk_out, host_stage->max_ctx);
            } else {
                any_vram = true;
            }
        }
        if (any_vram) {
            dsa_stage_passthrough_vram_segs_kernel<<<blocks, 256, 0, cu>>>(
                topk_indices, topk_counts, segs, host_seg_mask, total_rows, topk_stride, host_stage->topk_out);
        }
        if (kv_fmt == KvFmt::Bf16) {
            dsa_stage_gather_segs_kv_kernel<true><<<256, 128, 0, cu>>>(
                segs, host_stage->kv, host_stage->keys, host_stage->key_seg, host_stage->meta, host_stage->cap);
        } else {
            dsa_stage_gather_segs_kv_kernel<false><<<256, 128, 0, cu>>>(
                segs, host_stage->kv, host_stage->keys, host_stage->key_seg, host_stage->meta, host_stage->cap);
        }
        check_cuda(cudaGetLastError(), "dsa_host_kv_stage_segs");
        attn_topk = host_stage->topk_out;
        stage_kv = host_stage->kv;
    }
    const float attn_scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    const int n_chunks = std::max(1, (topk_stride + kTcAttnChunk - 1) / kTcAttnChunk);
    const int slice = std::min(total_rows, kDsaSparseMqaSplitMaxT);
    float* partial_o = mqa_scratch;
    float* partial_ml = mqa_scratch + static_cast<size_t>(slice) * kTcAttnMaxHeads * n_chunks * kTcAttnHeadDim;
    const CacheRef empty_ref{};
    for (int r0 = 0; r0 < total_rows; r0 += slice) {
        const int n = std::min(slice, total_rows - r0);
        dim3 grid(static_cast<unsigned>(n_chunks), static_cast<unsigned>(n));
        if (kv_fmt == KvFmt::Bf16) {
            moengine::kernels::launch_pdl(dsa_sparse_mqa_256_mma_bf16_kernel<true, true>, grid, kTcAttnThreads, 0, cu,
                                          q, empty_ref, attn_topk, topk_counts, n_q_heads, topk_stride, n_chunks,
                                          attn_scale, partial_o, partial_ml, r0, segs, stage_kv);
        } else {
            moengine::kernels::launch_pdl(dsa_sparse_mqa_256_mma_bf16_kernel<false, true>, grid, kTcAttnThreads, 0, cu,
                                          q, empty_ref, attn_topk, topk_counts, n_q_heads, topk_stride, n_chunks,
                                          attn_scale, partial_o, partial_ml, r0, segs, stage_kv);
        }
        check_cuda(cudaGetLastError(), "dsa_sparse_mqa_256_mma_bf16_segs");
        moengine::kernels::launch_pdl(dsa_sparse_mqa_256_mma_bf16_merge_kernel,
                                      dim3(static_cast<unsigned>(n_q_heads), static_cast<unsigned>(n)),
                                      kTcAttnThreads, 0, cu, topk_counts, n_q_heads, n_chunks, partial_o, partial_ml,
                                      out, r0);
        check_cuda(cudaGetLastError(), "dsa_sparse_mqa_256_mma_bf16_merge_segs");
    }
}

}  // namespace moengine::models::nemochonk::kernels
