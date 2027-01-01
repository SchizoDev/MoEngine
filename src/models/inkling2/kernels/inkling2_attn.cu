// src/models/inkling2/kernels/inkling2_attn.cu - Blackwell attention kernels for Inkling 2 Mini:
//   - attn_prepare (static/dynamic K/V SConv, K L2 clip, V unweighted RMSNorm, Q/R L2 clip + full-layer tau, BF16/FP8 KV)
//   - compute_rel_bias (R @ rel_proj)
//   - attn_decode (width-invariant warp-per-head, per-row split-K, relative bias, fused gate + sink)
//   - attn_prefill_tc (Blackwell sm_120 BF16->FP32 Tensor Core FlashAttention with causal/SWA/relative bias/gate+sink)
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2 attention ops.
#include "moengine/models/inkling2/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "moengine/kernels/kv_fp4.cuh"

#include <cmath>
#include <cstdint>

namespace moengine::models::inkling2::kernels {
namespace {

constexpr int kMaxSplits = 64;
constexpr int kSplitChunk = 128;
constexpr int kSingleWarps = 8;

__device__ __forceinline__ float bf16_to_f32_d(uint16_t bits) {
    __nv_bfloat16 b;
    *reinterpret_cast<uint16_t*>(&b) = bits;
    return __bfloat162float(b);
}

__device__ __forceinline__ uint16_t f32_to_bf16_d(float x) {
    __nv_bfloat16 b = __float2bfloat16_rn(x);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float round_bf16_f32_d(float x) {
    return bf16_to_f32_d(f32_to_bf16_d(x));
}

__device__ __forceinline__ uint8_t f32_to_e4m3_d(float x) {
    __nv_fp8_e4m3 f = __nv_fp8_e4m3(x);
    return *reinterpret_cast<const uint8_t*>(&f);
}

__device__ __forceinline__ float e4m3_to_f32_d(uint8_t bits) {
    __nv_fp8_e4m3 f;
    *reinterpret_cast<uint8_t*>(&f) = bits;
    return static_cast<float>(f);
}

// ---- NVFP4 KV format: groups of 16 values stored as 8 code bytes (E2M1, low nibble first) + 1 E4M3 scale byte.
// A whole row of `kv_dim` values is `(kv_dim / 16) * 9` bytes. ----
__device__ __forceinline__ float nvfp4_code_value(uint32_t c) {
    static constexpr float kVal[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return kVal[c & 15u];
}

__device__ __forceinline__ int64_t nvfp4_group_base(int64_t value_idx) {
    return (value_idx >> 4) * 9;
}

__device__ __forceinline__ uint8_t nvfp4_group_nibble(float v, float s) {
    return static_cast<uint8_t>(moengine::kernels::kv4_e2m1_code(fminf(fmaxf(v / s, -6.0f), 6.0f)));
}

__device__ __forceinline__ uint32_t nvfp4_group_scale_code(float amax) {
    return moengine::kernels::kv4_e4m3_code(fmaxf(amax, 6.0f * 0.001953125f) / 6.0f);
}

__device__ __forceinline__ float nvfp4_scale_value(uint8_t code) {
    return moengine::kernels::kv4_e4m3_value(code);
}

__device__ __forceinline__ float sigmoid_d(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_all_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ int find_seg(const SegPointers& segs, int row) {
    for (int s = 0; s < segs.n_segs; ++s) {
        if (row >= segs.row0[s] && row < segs.row_end[s]) return s;
    }
    return 0;
}

// ---- Attention prologue: K/V SConv + clip/norm -> KV cache, Q/R clip + tau ----

__global__ void attn_kv_prepare_kernel(AttnPrepareArgs a, int T, bool update_ring_inline) {
    // 1 warp (32 threads) per (token t, kv_head h, is_v {0, 1}), D = 128 -> 4 dims/lane.
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int is_v = blockIdx.z;
    if (t >= T || h >= a.H_kv) return;

    const int lane = threadIdx.x;
    const int s = find_seg(a.segs, t);
    const int row0 = a.segs.row0[s];
    const int p = a.pos[t];
    if (p < 0) return;

    const int kv_dim = a.H_kv * a.D;
    const int ldx = is_v ? (a.ldv > 0 ? a.ldv : kv_dim) : (a.ldk > 0 ? a.ldk : kv_dim);
    const float* src_x = is_v ? a.yv : a.yk;
    const float* dyn = is_v ? a.v_dyn : a.k_dyn;
    const float* w_conv = is_v ? a.v_conv : a.k_conv;
    uint16_t* ring = is_v ? a.segs.v_ring[s] : a.segs.k_ring[s];
    const float conv_scale = a.is_local ? 0.44721359549995793f : 0.33333333333333333f;  // 1/sqrt(5) vs 1/sqrt(9)

    float dyn_w[kConvWidth];
    if (!a.is_local && dyn != nullptr) {
        const float* dp = dyn + (static_cast<int64_t>(t) * a.H_kv + h) * kConvWidth;
        #pragma unroll
        for (int l = 0; l < kConvWidth; ++l) dyn_w[l] = round_bf16_f32_d(dp[l]);
    }

    float y4[4];
    uint16_t cur_bf16[4];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i;
        const int c = h * a.D + d;
        const uint16_t cb = f32_to_bf16_d(src_x[static_cast<int64_t>(t) * ldx + c]);
        cur_bf16[i] = cb;
        const float cur = bf16_to_f32_d(cb);
        float acc = 0.0f;
        if (a.is_local) {
            // Static conv: w_conv [kv_dim, 4], oldest tap first (k=0 -> lag=3, k=3 -> lag=0).
            const float* wc = w_conv + static_cast<int64_t>(c) * kConvWidth;
            #pragma unroll
            for (int k = 0; k < kConvWidth; ++k) {
                const int lag = (kConvWidth - 1) - k;
                const int src_p = p - lag;
                float xt = 0.0f;
                if (src_p >= 0) {
                    if (lag == 0) {
                        xt = cur;
                    } else if (t - lag >= row0) {
                        xt = round_bf16_f32_d(src_x[static_cast<int64_t>(t - lag) * ldx + c]);
                    } else {
                        xt = bf16_to_f32_d(ring[static_cast<int64_t>(src_p % kConvRingCap) * kv_dim + c]);
                    }
                }
                acc += wc[k] * xt;
            }
        } else {
            // Dynamic conv: w_conv [4, kv_dim], newest tap first (l=0 -> lag=0, l=3 -> lag=3).
            #pragma unroll
            for (int l = 0; l < kConvWidth; ++l) {
                const int src_p = p - l;
                float xt = 0.0f;
                if (src_p >= 0) {
                    if (l == 0) {
                        xt = cur;
                    } else if (t - l >= row0) {
                        xt = round_bf16_f32_d(src_x[static_cast<int64_t>(t - l) * ldx + c]);
                    } else {
                        xt = bf16_to_f32_d(ring[static_cast<int64_t>(src_p % kConvRingCap) * kv_dim + c]);
                    }
                }
                const float w = w_conv[static_cast<int64_t>(l) * kv_dim + c] + dyn_w[l];
                acc += w * xt;
            }
        }
        const float y = round_bf16_f32_d((acc + cur) * conv_scale);
        y4[i] = y;
        sum_sq += y * y;
    }

    if (update_ring_inline) {
        // Safe when every segment has exactly 1 row: p%32 is strictly disjoint from (p-1..p-3)%32.
        uint16_t* rdst = ring + static_cast<int64_t>(p % kConvRingCap) * kv_dim + h * a.D + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) rdst[i] = cur_bf16[i];
    }

    const float tot_sq = warp_all_sum(sum_sq);
    float scale_v = 1.0f;
    if (is_v) {
        scale_v = rsqrtf(tot_sq / static_cast<float>(a.D) + a.rms_eps);
    } else {
        const float norm = (tot_sq > 0.0f) ? (tot_sq * rsqrtf(tot_sq)) : 0.0f;
        scale_v = fminf(a.qk_clip / (norm + 1e-6f), 1.0f);
    }

    const int64_t slot = a.is_local ? (static_cast<int64_t>(p) % a.kv_cap) : static_cast<int64_t>(p);
    if (slot < 0 || slot >= a.kv_cap) return;
    const int64_t cell_off = (slot * a.H_kv + h) * a.D + lane * 4;
    void* cache_base = is_v ? a.segs.v_cache[s] : a.segs.k_cache[s];
    if (a.kv_format == 2) {
        float v[4];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = isfinite(y4[i] * scale_v) ? y4[i] * scale_v : 0.0f;
            amax = fmaxf(amax, fabsf(v[i]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint8_t sc = static_cast<uint8_t>(nvfp4_group_scale_code(amax));
        const float sv = nvfp4_scale_value(sc);
        const uint8_t n0 = nvfp4_group_nibble(v[0], sv);
        const uint8_t n1 = nvfp4_group_nibble(v[1], sv);
        const uint8_t n2 = nvfp4_group_nibble(v[2], sv);
        const uint8_t n3 = nvfp4_group_nibble(v[3], sv);
        const int64_t group = cell_off >> 4;
        const int lane_in_group = lane & 3;
        uint8_t* dst = static_cast<uint8_t*>(cache_base) + group * 9 + lane_in_group * 2;
        dst[0] = static_cast<uint8_t>(n0 | (n1 << 4));
        dst[1] = static_cast<uint8_t>(n2 | (n3 << 4));
        if (lane_in_group == 0) static_cast<uint8_t*>(cache_base)[group * 9 + 8] = sc;
    } else if (a.kv_format == 1) {
        // Unit-scale E4M3 KV (ABI has no per-head scale tensor): guard NaN/Inf -> 0 and clamp to [-448, 448].
        // Exact E4M3 normal range: min normal = 2^-6 (0.015625), max normal = 448.0.
        uint8_t* dst = static_cast<uint8_t*>(cache_base) + cell_off;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v = y4[i] * scale_v;
            dst[i] = f32_to_e4m3_d(isfinite(v) ? fminf(fmaxf(v, -448.0f), 448.0f) : 0.0f);
        }
    } else {
        uint16_t* dst = static_cast<uint16_t*>(cache_base) + cell_off;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = f32_to_bf16_d(y4[i] * scale_v);
    }
}

__global__ void attn_kv_ring_update_kernel(AttnPrepareArgs a) {
    const int kv_dim = a.H_kv * a.D;
    const int ldk = a.ldk > 0 ? a.ldk : kv_dim;
    const int ldv = a.ldv > 0 ? a.ldv : kv_dim;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = blockIdx.y;
    if (c >= kv_dim || s >= a.segs.n_segs) return;
    const int row0 = a.segs.row0[s];
    const int row1 = a.segs.row_end[s];
    if (row1 <= row0) return;
    const int start = (row1 - row0 > kConvRingCap) ? (row1 - kConvRingCap) : row0;
    uint16_t* kr = a.segs.k_ring[s];
    uint16_t* vr = a.segs.v_ring[s];
    for (int t = start; t < row1; ++t) {
        const int p = a.pos[t];
        if (p >= 0) {
            const int64_t ring_idx = static_cast<int64_t>(p % kConvRingCap) * kv_dim + c;
            kr[ring_idx] = f32_to_bf16_d(a.yk[static_cast<int64_t>(t) * ldk + c]);
            vr[ring_idx] = f32_to_bf16_d(a.yv[static_cast<int64_t>(t) * ldv + c]);
        }
    }
}

__global__ void attn_qr_prepare_kernel(AttnPrepareArgs a, int T) {
    // 1 warp (32 threads) per (token t, q_head h).
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= T || h >= a.H) return;
    const int lane = threadIdx.x;
    const int p = a.pos[t];
    float tau = 1.0f;
    if (!a.is_local && a.log_n_floor > 0) {
        const float ratio = fmaxf(static_cast<float>(p + 1) / static_cast<float>(a.log_n_floor), 1.0f);
        tau = 1.0f + a.log_alpha * logf(ratio);
    }

    // Q: 128 dims -> 4 dims/lane
    const float* q_in = a.yq + static_cast<int64_t>(t) * a.ldq + h * a.D;
    const float* qs = a.q_scale + h * a.D;
    float q4[4];
    float q_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i;
        const float v = round_bf16_f32_d(q_in[d]) * qs[d];
        q4[i] = v;
        q_sq += v * v;
    }
    const float q_tot = warp_all_sum(q_sq);
    const float q_norm = (q_tot > 0.0f) ? (q_tot * rsqrtf(q_tot)) : 0.0f;
    const float q_clip_s = fminf(a.qk_clip / (q_norm + 1e-6f), 1.0f);

    const int64_t q_out_off = (static_cast<int64_t>(t) * a.H + h) * a.D + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float y = q4[i] * q_clip_s;
        if (!a.is_local) y = round_bf16_f32_d(y) * tau;
        const uint16_t yb = f32_to_bf16_d(y);
        if (a.q_out) a.q_out[q_out_off + i] = bf16_to_f32_d(yb);
        if (a.q_out_bf16) a.q_out_bf16[q_out_off + i] = yb;
    }

    // R: D_rel = 16 dims -> lanes 0..15 hold 1 dim each
    const float* r_in = a.yq + static_cast<int64_t>(t) * a.ldq + a.H * a.D + h * a.D_rel;
    const float* rs = a.r_scale + h * a.D_rel;
    float rv = 0.0f;
    if (lane < a.D_rel) {
        rv = round_bf16_f32_d(r_in[lane]) * rs[lane];
    }
    const float r_tot = warp_all_sum(rv * rv);
    const float r_norm = (r_tot > 0.0f) ? (r_tot * rsqrtf(r_tot)) : 0.0f;
    const float r_clip_s = fminf(a.rel_clip / (r_norm + 1e-6f), 1.0f);
    if (lane < a.D_rel) {
        float y = rv * r_clip_s;
        if (!a.is_local) y = round_bf16_f32_d(y) * tau;
        a.r_out[(static_cast<int64_t>(t) * a.H + h) * a.D_rel + lane] = round_bf16_f32_d(y);
    }
}

// ---- Relative bias projection ----

__global__ void compute_rel_bias_kernel(const float* __restrict__ r_f32,
                                        const float* __restrict__ rel_proj_t_f32,
                                        int TH, int D_rel, int rel_extent,
                                        float* __restrict__ out) {
    // 1 CTA of 128 threads handles 128 distances for one (t, h) row.
    const int th = blockIdx.y;
    const int d_pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (th >= TH || d_pos >= rel_extent) return;
    const float* r = r_f32 + static_cast<int64_t>(th) * D_rel;
    const float* col = rel_proj_t_f32 + static_cast<int64_t>(d_pos) * D_rel;
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < D_rel) acc += r[i] * col[i];
    }
    out[static_cast<int64_t>(th) * rel_extent + d_pos] = round_bf16_f32_d(acc);
}

// Load 8 consecutive values as packed BF16 pairs (uint4) for the Tensor-Core prefill tiles.
__device__ __forceinline__ uint4 load_kv8_bf16(const void* cache, int64_t value_idx, int kv_format) {
    if (kv_format == 0) {
        return *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(cache) + value_idx);
    }
    alignas(16) uint16_t vals[8];
    if (kv_format == 1) {
        const uint2 bytes = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(cache) + value_idx);
        const uint32_t words[2] = {bytes.x, bytes.y};
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t b = static_cast<uint8_t>((words[w] >> (8 * j)) & 0xFFu);
                vals[w * 4 + j] = f32_to_bf16_d(e4m3_to_f32_d(b));
            }
        }
    } else {
        const uint8_t* base = static_cast<const uint8_t*>(cache);
        const int64_t group = value_idx >> 4;
        const int within = static_cast<int>(value_idx & 15);   // 0 or 8
        const uint8_t* g = base + group * 9;
        const uint8_t* p = g + (within >> 1);
        const float s = nvfp4_scale_value(g[8]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t b = p[j];
            vals[2 * j] = f32_to_bf16_d(nvfp4_code_value(b & 15u) * s);
            vals[2 * j + 1] = f32_to_bf16_d(nvfp4_code_value(b >> 4) * s);
        }
    }
    return *reinterpret_cast<const uint4*>(vals);
}

// ---- Width-invariant decode attention (warp-per-head, per-row split-K) ----

__device__ __forceinline__ int decode_row_splits(int n_keys, int window_size) {
    if (n_keys <= 256) {
        if (n_keys <= 16) return 1;
        int s = (n_keys + 15) / 16;
        return (s > kSingleWarps) ? kSingleWarps : s;
    }
    int s = (n_keys + kSplitChunk - 1) / kSplitChunk;
    if (window_size > 0) {
        const int max_w = (window_size + kSplitChunk - 1) / kSplitChunk;
        return (s > max_w) ? max_w : s;
    }
    return (s > kMaxSplits) ? kMaxSplits : s;
}

__device__ __forceinline__ void load_kv4(const void* cache, int64_t off, int kv_format, float out[4]) {
    if (kv_format == 2) {
        const uint8_t* base = static_cast<const uint8_t*>(cache);
        const int64_t group = off >> 4;
        const int within = static_cast<int>(off & 15);       // multiple of 4
        const uint8_t* g = base + group * 9;
        const uint8_t b0 = g[within >> 1];
        const uint8_t b1 = g[(within >> 1) + 1];
        const float s = nvfp4_scale_value(g[8]);
        out[0] = nvfp4_code_value(b0 & 15u) * s;
        out[1] = nvfp4_code_value(b0 >> 4) * s;
        out[2] = nvfp4_code_value(b1 & 15u) * s;
        out[3] = nvfp4_code_value(b1 >> 4) * s;
    } else if (kv_format == 1) {
        const uint8_t* p = static_cast<const uint8_t*>(cache) + off;
        uint32_t packed = *reinterpret_cast<const uint32_t*>(p);
        out[0] = e4m3_to_f32_d(static_cast<uint8_t>(packed & 0xFFu));
        out[1] = e4m3_to_f32_d(static_cast<uint8_t>((packed >> 8) & 0xFFu));
        out[2] = e4m3_to_f32_d(static_cast<uint8_t>((packed >> 16) & 0xFFu));
        out[3] = e4m3_to_f32_d(static_cast<uint8_t>((packed >> 24) & 0xFFu));
    } else {
        const uint16_t* p = static_cast<const uint16_t*>(cache) + off;
        const uint2 packed = *reinterpret_cast<const uint2*>(p);
        out[0] = bf16_to_f32_d(static_cast<uint16_t>(packed.x & 0xFFFFu));
        out[1] = bf16_to_f32_d(static_cast<uint16_t>(packed.x >> 16));
        out[2] = bf16_to_f32_d(static_cast<uint16_t>(packed.y & 0xFFFFu));
        out[3] = bf16_to_f32_d(static_cast<uint16_t>(packed.y >> 16));
    }
}

__global__ void attn_decode_single_kernel(AttnRunArgs a, int T) {
    // Single-launch width-invariant decode attention for n_keys <= 256 (kSingleWarps=8 warps per CTA,
    // computing the exact same contiguous split chunks + merge order as attn_decode_split + merge).
    // Grid: (H, T), block: 256 threads (8 warps per (h, t)).
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= T || h >= a.H) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int p = a.pos[t];
    const int k_start = (a.window_size > 0 && p + 1 > a.window_size) ? (p + 1 - a.window_size) : 0;
    const int k_end = p + 1;
    const int n_keys = k_end - k_start;
    const int n_splits = decode_row_splits(n_keys, a.window_size);

    __shared__ float s_m[kSingleWarps];
    __shared__ float s_l[kSingleWarps];
    __shared__ float s_o[kSingleWarps][128];

    if (warp < n_splits) {
        const int per_split = (n_keys + n_splits - 1) / n_splits;
        const int beg = k_start + warp * per_split;
        const int end = min(k_end, beg + per_split);

        float m_run = -INFINITY;
        float l_run = 0.0f;
        float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (beg < end) {
            const int s = find_seg(a.segs, t);
            const void* k_cache = a.segs.k_cache[s];
            const void* v_cache = a.segs.v_cache[s];
            const int kv_h = h / (a.H / a.H_kv);

            const float4 qv = *reinterpret_cast<const float4*>(a.q_f32 + (static_cast<int64_t>(t) * a.H + h) * a.D + lane * 4);
            const float* rb = a.rel_bias + (static_cast<int64_t>(t) * a.H + h) * a.rel_extent;

            for (int j = beg; j < end; ++j) {
                const int64_t slot = (a.window_size > 0) ? (static_cast<int64_t>(j) % a.kv_cap) : static_cast<int64_t>(j);
                const int64_t kv_off = (slot * a.H_kv + kv_h) * a.D + lane * 4;
                float k4[4], v4[4];
                load_kv4(k_cache, kv_off, a.kv_format, k4);
                load_kv4(v_cache, kv_off, a.kv_format, v4);

                const float dot = qv.x * k4[0] + qv.y * k4[1] + qv.z * k4[2] + qv.w * k4[3];
                float score = warp_all_sum(dot) * a.scale;
                const int dist = p - j;
                if (dist >= 0 && dist < a.rel_extent) {
                    score += rb[dist];
                }

                const float m_new = fmaxf(m_run, score);
                const float alpha = (m_run == -INFINITY) ? 0.0f : expf(m_run - m_new);
                const float w = expf(score - m_new);
                l_run = l_run * alpha + w;
                o4[0] = o4[0] * alpha + w * v4[0];
                o4[1] = o4[1] * alpha + w * v4[1];
                o4[2] = o4[2] * alpha + w * v4[2];
                o4[3] = o4[3] * alpha + w * v4[3];
                m_run = m_new;
            }
        }
        float* so = &s_o[warp][lane * 4];
        so[0] = o4[0];
        so[1] = o4[1];
        so[2] = o4[2];
        so[3] = o4[3];
        if (lane == 0) {
            s_m[warp] = m_run;
            s_l[warp] = l_run;
        }
    }
    __syncthreads();

    if (warp != 0) return;

    float m_max = -INFINITY;
    for (int sp = 0; sp < n_splits; ++sp) {
        m_max = fmaxf(m_max, s_m[sp]);
    }
    float l_tot = 0.0f;
    float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (m_max != -INFINITY) {
        for (int sp = 0; sp < n_splits; ++sp) {
            const float pm = s_m[sp];
            const float pl = s_l[sp];
            if (pl <= 0.0f || pm == -INFINITY) continue;
            const float sc = expf(pm - m_max);
            l_tot += pl * sc;
            const float* so = &s_o[sp][lane * 4];
            o4[0] += so[0] * sc;
            o4[1] += so[1] * sc;
            o4[2] += so[2] * sc;
            o4[3] += so[3] * sc;
        }
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float lse = (l_tot > 0.0f) ? (m_max + logf(l_tot)) : -INFINITY;
    const float sink = round_bf16_f32_d(a.yq[static_cast<int64_t>(t) * a.ldq + a.sink_off + h]);
    const float sink_scale = (l_tot > 0.0f) ? sigmoid_d(lse - sink) : 0.0f;

    const float* gate_p = a.yq + static_cast<int64_t>(t) * a.ldq + a.gate_off + h * a.D + lane * 4;
    const int64_t out_off = (static_cast<int64_t>(t) * a.H + h) * a.D + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g = round_bf16_f32_d(gate_p[i]);
        const float v = (o4[i] * inv_l) * sigmoid_d(g) * sink_scale;
        const uint16_t vb = f32_to_bf16_d(v);
        if (a.out_f32) a.out_f32[out_off + i] = bf16_to_f32_d(vb);
        if (a.out_bf16) a.out_bf16[out_off + i] = vb;
    }
}

__global__ void attn_decode_split_kernel(AttnRunArgs a, int T,
                                         float* __restrict__ part_o,
                                         float* __restrict__ part_m,
                                         float* __restrict__ part_l) {
    // Grid: (kMaxSplits, H, T), block: 32 threads (1 warp per (split, h, t)).
    const int sp = blockIdx.x;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    if (t >= T || h >= a.H) return;

    const int p = a.pos[t];
    const int k_start = (a.window_size > 0 && p + 1 > a.window_size) ? (p + 1 - a.window_size) : 0;
    const int k_end = p + 1;
    const int n_keys = k_end - k_start;
    const int n_splits = decode_row_splits(n_keys, a.window_size);
    if (sp >= n_splits) return;

    const int per_split = (n_keys + n_splits - 1) / n_splits;
    const int beg = k_start + sp * per_split;
    const int end = min(k_end, beg + per_split);
    const int lane = threadIdx.x;

    const int64_t part_idx = (static_cast<int64_t>(t) * a.H + h) * kMaxSplits + sp;
    if (beg >= end) {
        if (lane == 0) {
            part_m[part_idx] = -INFINITY;
            part_l[part_idx] = 0.0f;
        }
        return;
    }

    const int s = find_seg(a.segs, t);
    const void* k_cache = a.segs.k_cache[s];
    const void* v_cache = a.segs.v_cache[s];
    const int kv_h = h / (a.H / a.H_kv);

    float q4[4];
    const float* qp = a.q_f32 + (static_cast<int64_t>(t) * a.H + h) * a.D + lane * 4;
    q4[0] = qp[0];
    q4[1] = qp[1];
    q4[2] = qp[2];
    q4[3] = qp[3];

    const float* rb = a.rel_bias + (static_cast<int64_t>(t) * a.H + h) * a.rel_extent;

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int j = beg; j < end; ++j) {
        const int64_t slot = (a.window_size > 0) ? (static_cast<int64_t>(j) % a.kv_cap) : static_cast<int64_t>(j);
        const int64_t kv_off = (slot * a.H_kv + kv_h) * a.D + lane * 4;
        float k4[4], v4[4];
        load_kv4(k_cache, kv_off, a.kv_format, k4);
        load_kv4(v_cache, kv_off, a.kv_format, v4);

        const float dot = q4[0] * k4[0] + q4[1] * k4[1] + q4[2] * k4[2] + q4[3] * k4[3];
        float score = warp_all_sum(dot) * a.scale;
        const int dist = p - j;
        if (dist >= 0 && dist < a.rel_extent) {
            score += rb[dist];
        }

        const float m_new = fmaxf(m_run, score);
        const float alpha = (m_run == -INFINITY) ? 0.0f : expf(m_run - m_new);
        const float w = expf(score - m_new);
        l_run = l_run * alpha + w;
        o4[0] = o4[0] * alpha + w * v4[0];
        o4[1] = o4[1] * alpha + w * v4[1];
        o4[2] = o4[2] * alpha + w * v4[2];
        o4[3] = o4[3] * alpha + w * v4[3];
        m_run = m_new;
    }

    float* po = part_o + part_idx * a.D + lane * 4;
    po[0] = o4[0];
    po[1] = o4[1];
    po[2] = o4[2];
    po[3] = o4[3];
    if (lane == 0) {
        part_m[part_idx] = m_run;
        part_l[part_idx] = l_run;
    }
}

__global__ void attn_decode_merge_kernel(AttnRunArgs a, int T,
                                         const float* __restrict__ part_o,
                                         const float* __restrict__ part_m,
                                         const float* __restrict__ part_l) {
    // Grid: (H, T), block: 32 threads (1 warp per (h, t)).
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= T || h >= a.H) return;

    const int lane = threadIdx.x;
    const int p = a.pos[t];
    const int k_start = (a.window_size > 0 && p + 1 > a.window_size) ? (p + 1 - a.window_size) : 0;
    const int n_keys = (p + 1) - k_start;
    const int n_splits = decode_row_splits(n_keys, a.window_size);
    const int64_t base_idx = (static_cast<int64_t>(t) * a.H + h) * kMaxSplits;

    float m_max = -INFINITY;
    for (int sp = 0; sp < n_splits; ++sp) {
        m_max = fmaxf(m_max, part_m[base_idx + sp]);
    }
    float l_tot = 0.0f;
    float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (m_max != -INFINITY) {
        for (int sp = 0; sp < n_splits; ++sp) {
            const float pm = part_m[base_idx + sp];
            const float pl = part_l[base_idx + sp];
            if (pl <= 0.0f || pm == -INFINITY) continue;
            const float s = expf(pm - m_max);
            l_tot += pl * s;
            const float* po = part_o + (base_idx + sp) * a.D + lane * 4;
            o4[0] += po[0] * s;
            o4[1] += po[1] * s;
            o4[2] += po[2] * s;
            o4[3] += po[3] * s;
        }
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float lse = (l_tot > 0.0f) ? (m_max + logf(l_tot)) : -INFINITY;
    const float sink = round_bf16_f32_d(a.yq[static_cast<int64_t>(t) * a.ldq + a.sink_off + h]);
    const float sink_scale = (l_tot > 0.0f) ? sigmoid_d(lse - sink) : 0.0f;

    const float* gate_p = a.yq + static_cast<int64_t>(t) * a.ldq + a.gate_off + h * a.D + lane * 4;
    const int64_t out_off = (static_cast<int64_t>(t) * a.H + h) * a.D + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g = round_bf16_f32_d(gate_p[i]);
        const float v = (o4[i] * inv_l) * sigmoid_d(g) * sink_scale;
        const uint16_t vb = f32_to_bf16_d(v);
        if (a.out_f32) a.out_f32[out_off + i] = bf16_to_f32_d(vb);
        if (a.out_bf16) a.out_bf16[out_off + i] = vb;
    }
}

// ---- Blackwell sm_120 BF16->FP32 Tensor Core FlashAttention prefill ----
// Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32:
//   4 warps (128 threads), BM = 64 queries (16 per warp), BN = 64 keys per K/V tile, D = 128.
//   Zero FP16 clamping: pure BF16 operands -> FP32 accumulators + FP32 online softmax + rel_bias + fused gate_sink.

__device__ __forceinline__ void mma_m16n8k16_bf16(float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ uint32_t pack_bf16x2(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__global__ void attn_prefill_tc_kernel(AttnRunArgs a, int T) {
    // 1 CTA = 4 warps = 128 threads; handles BM = 64 query rows for one head h.
    // Single-segment prefill (segs.n_segs == 1) — multi-segment small batches use attn_decode.
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr int kD = 128;
    constexpr int kLdS = kD + 8;     // 136 uint16 = 272 B (16-byte aligned rows, bank-conflict free)
    constexpr int kLdVt = kBN + 8;   // 72 uint16 = 144 B (transposed V [128, 72] -> bank-conflict-free B loads)

    const int q_tile = blockIdx.x;
    const int h = blockIdx.y;
    const int q_base = q_tile * kBM;
    if (q_base >= T || h >= a.H) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;         // 0..7
    const int t4 = lane & 3;         // 0..3

    const int kv_h = h / (a.H / a.H_kv);
    const void* k_cache = a.segs.k_cache[0];
    const void* v_cache = a.segs.v_cache[0];

    // Alias sK and sVt in the same shared buffer and keep P strictly in MMA A-fragment registers -> 35 KB smem (2x occupancy).
    extern __shared__ uint16_t smem[];
    uint16_t* sQ = smem;                                       // [64, 136] = 17,408 B
    uint16_t* sK = sQ + kBM * kLdS;                            // [64, 136] = 17,408 B
    uint16_t* sVt = sK;                                        // [128, 72] = 18,432 B (reuses sK after Q@K^T)

    // Vectorized uint4 (8 BF16) load of Q tile [64, 128] into shared memory.
    const int q_rows = min(kBM, T - q_base);
    for (int idx = threadIdx.x; idx < kBM * (kD / 8); idx += 128) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) * 8;
        uint4 v = {0, 0, 0, 0};
        if (r < q_rows) {
            const int64_t off = (static_cast<int64_t>(q_base + r) * a.H + h) * kD + c8;
            if (a.q_bf16) {
                v = *reinterpret_cast<const uint4*>(a.q_bf16 + off);
            } else {
                const float4 f0 = *reinterpret_cast<const float4*>(a.q_f32 + off);
                const float4 f1 = *reinterpret_cast<const float4*>(a.q_f32 + off + 4);
                v.x = pack_bf16x2(f32_to_bf16_d(f0.x), f32_to_bf16_d(f0.y));
                v.y = pack_bf16x2(f32_to_bf16_d(f0.z), f32_to_bf16_d(f0.w));
                v.z = pack_bf16x2(f32_to_bf16_d(f1.x), f32_to_bf16_d(f1.y));
                v.w = pack_bf16x2(f32_to_bf16_d(f1.z), f32_to_bf16_d(f1.w));
            }
        }
        *reinterpret_cast<uint4*>(&sQ[r * kLdS + c8]) = v;
    }
    __syncthreads();

    // Determine key range across all valid queries in this tile.
    const int pos_first = a.pos[q_base];
    const int pos_last = a.pos[q_base + q_rows - 1];
    const int k_min = (a.window_size > 0 && pos_first + 1 > a.window_size) ? (pos_first + 1 - a.window_size) : 0;
    const int k_max = pos_last + 1;

    // Each warp owns 16 query rows: q_row0 = warp*16 + g, q_row1 = warp*16 + g + 8.
    const int qr0 = warp * 16 + g;
    const int qr1 = qr0 + 8;
    const int p0 = (qr0 < q_rows) ? a.pos[q_base + qr0] : -1;
    const int p1 = (qr1 < q_rows) ? a.pos[q_base + qr1] : -1;
    const float* rb0 = (qr0 < q_rows) ? (a.rel_bias + (static_cast<int64_t>(q_base + qr0) * a.H + h) * a.rel_extent) : nullptr;
    const float* rb1 = (qr1 < q_rows) ? (a.rel_bias + (static_cast<int64_t>(q_base + qr1) * a.H + h) * a.rel_extent) : nullptr;

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    // Output accumulator: 16 n-tiles of 8 columns = 128 cols; each lane holds 4 floats per n-tile.
    float accO[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        accO[nt][0] = accO[nt][1] = accO[nt][2] = accO[nt][3] = 0.0f;
    }

    for (int kb = k_min; kb < k_max; kb += kBN) {
        const int kn = min(kBN, k_max - kb);
        // 1. Vectorized uint4 (8 BF16) load of K -> sK[64, 136].
        for (int idx = threadIdx.x; idx < kBN * (kD / 8); idx += 128) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) * 8;
            uint4 kv = {0, 0, 0, 0};
            if (r < kn) {
                const int j = kb + r;
                const int64_t slot = (a.window_size > 0) ? (static_cast<int64_t>(j) % a.kv_cap) : static_cast<int64_t>(j);
                const int64_t off = (slot * a.H_kv + kv_h) * kD + c8;
                kv = load_kv8_bf16(k_cache, off, a.kv_format);
            }
            *reinterpret_cast<uint4*>(&sK[r * kLdS + c8]) = kv;
        }
        __syncthreads();

        // 2. Compute S = Q @ K^T [16, 64] per warp: kk outer hoists ra loads 8x out of nt inner loop!
        float S[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            S[nt][0] = S[nt][1] = S[nt][2] = S[nt][3] = 0.0f;
        }
        for (int kk = 0; kk < kD; kk += 16) {
            uint32_t ra[4];
            ra[0] = *reinterpret_cast<const uint32_t*>(&sQ[qr0 * kLdS + kk + t4 * 2]);
            ra[1] = *reinterpret_cast<const uint32_t*>(&sQ[qr1 * kLdS + kk + t4 * 2]);
            ra[2] = *reinterpret_cast<const uint32_t*>(&sQ[qr0 * kLdS + kk + 8 + t4 * 2]);
            ra[3] = *reinterpret_cast<const uint32_t*>(&sQ[qr1 * kLdS + kk + 8 + t4 * 2]);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int n_col0 = nt * 8;
                uint32_t rb_reg[2];
                rb_reg[0] = *reinterpret_cast<const uint32_t*>(&sK[(n_col0 + g) * kLdS + kk + t4 * 2]);
                rb_reg[1] = *reinterpret_cast<const uint32_t*>(&sK[(n_col0 + g) * kLdS + kk + 8 + t4 * 2]);
                mma_m16n8k16_bf16(S[nt], ra, rb_reg, S[nt]);
            }
        }
        // Done reading sK; synchronize before overwriting shared buffer with transposed V.
        __syncthreads();

        // 3. Load transposed V -> sVt[128, 72] (reusing sK's shared buffer).
        for (int idx = threadIdx.x; idx < kBN * (kD / 8); idx += 128) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) * 8;
            uint4 vv = {0, 0, 0, 0};
            if (r < kn) {
                const int j = kb + r;
                const int64_t slot = (a.window_size > 0) ? (static_cast<int64_t>(j) % a.kv_cap) : static_cast<int64_t>(j);
                const int64_t off = (slot * a.H_kv + kv_h) * kD + c8;
                vv = load_kv8_bf16(v_cache, off, a.kv_format);
            }
            sVt[(c8 + 0) * kLdVt + r] = static_cast<uint16_t>(vv.x & 0xFFFFu);
            sVt[(c8 + 1) * kLdVt + r] = static_cast<uint16_t>(vv.x >> 16);
            sVt[(c8 + 2) * kLdVt + r] = static_cast<uint16_t>(vv.y & 0xFFFFu);
            sVt[(c8 + 3) * kLdVt + r] = static_cast<uint16_t>(vv.y >> 16);
            sVt[(c8 + 4) * kLdVt + r] = static_cast<uint16_t>(vv.z & 0xFFFFu);
            sVt[(c8 + 5) * kLdVt + r] = static_cast<uint16_t>(vv.z >> 16);
            sVt[(c8 + 6) * kLdVt + r] = static_cast<uint16_t>(vv.w & 0xFFFFu);
            sVt[(c8 + 7) * kLdVt + r] = static_cast<uint16_t>(vv.w >> 16);
        }

        // 4. Scale, add relative bias, apply causal + SWA mask, and online softmax directly into MMA A-fragment registers!
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int n_col0 = nt * 8;
            const int j0 = kb + n_col0 + t4 * 2;
            const int j1 = j0 + 1;
            const int d00 = p0 - j0, d01 = p0 - j1;
            const int d10 = p1 - j0, d11 = p1 - j1;
            const auto apply_mask = [&](float& val, int j, int pos_q, int dist, const float* rb) {
                if (pos_q < 0 || j >= kb + kn || dist < 0 || (a.window_size > 0 && dist >= a.window_size)) {
                    val = -INFINITY;
                } else {
                    val *= a.scale;
                    if (dist < a.rel_extent) val += round_bf16_f32_d(rb[dist]);
                }
            };
            apply_mask(S[nt][0], j0, p0, d00, rb0);
            apply_mask(S[nt][1], j1, p0, d01, rb0);
            apply_mask(S[nt][2], j0, p1, d10, rb1);
            apply_mask(S[nt][3], j1, p1, d11, rb1);
        }

        float m0_tile = -INFINITY, m1_tile = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            m0_tile = fmaxf(m0_tile, fmaxf(S[nt][0], S[nt][1]));
            m1_tile = fmaxf(m1_tile, fmaxf(S[nt][2], S[nt][3]));
        }
        m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xffffffffu, m0_tile, 1));
        m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xffffffffu, m0_tile, 2));
        m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xffffffffu, m1_tile, 1));
        m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xffffffffu, m1_tile, 2));

        const float m0_new = fmaxf(m0, m0_tile);
        const float m1_new = fmaxf(m1, m1_tile);
        const float a0 = (m0 == -INFINITY) ? 0.0f : expf(m0 - m0_new);
        const float a1 = (m1 == -INFINITY) ? 0.0f : expf(m1 - m1_new);
        l0 *= a0;
        l1 *= a1;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            accO[nt][0] *= a0;
            accO[nt][1] *= a0;
            accO[nt][2] *= a1;
            accO[nt][3] *= a1;
        }
        m0 = m0_new;
        m1 = m1_new;

        float l0_tile = 0.0f, l1_tile = 0.0f;
        uint32_t P_reg[4][4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int nt0 = 2 * k;
            const int nt1 = nt0 + 1;
            const float p00a = (m0 == -INFINITY || S[nt0][0] == -INFINITY) ? 0.0f : expf(S[nt0][0] - m0);
            const float p01a = (m0 == -INFINITY || S[nt0][1] == -INFINITY) ? 0.0f : expf(S[nt0][1] - m0);
            const float p10a = (m1 == -INFINITY || S[nt0][2] == -INFINITY) ? 0.0f : expf(S[nt0][2] - m1);
            const float p11a = (m1 == -INFINITY || S[nt0][3] == -INFINITY) ? 0.0f : expf(S[nt0][3] - m1);
            const float p00b = (m0 == -INFINITY || S[nt1][0] == -INFINITY) ? 0.0f : expf(S[nt1][0] - m0);
            const float p01b = (m0 == -INFINITY || S[nt1][1] == -INFINITY) ? 0.0f : expf(S[nt1][1] - m0);
            const float p10b = (m1 == -INFINITY || S[nt1][2] == -INFINITY) ? 0.0f : expf(S[nt1][2] - m1);
            const float p11b = (m1 == -INFINITY || S[nt1][3] == -INFINITY) ? 0.0f : expf(S[nt1][3] - m1);
            l0_tile += (p00a + p01a) + (p00b + p01b);
            l1_tile += (p10a + p11a) + (p10b + p11b);
            P_reg[k][0] = pack_bf16x2(f32_to_bf16_d(p00a), f32_to_bf16_d(p01a));
            P_reg[k][1] = pack_bf16x2(f32_to_bf16_d(p10a), f32_to_bf16_d(p11a));
            P_reg[k][2] = pack_bf16x2(f32_to_bf16_d(p00b), f32_to_bf16_d(p01b));
            P_reg[k][3] = pack_bf16x2(f32_to_bf16_d(p10b), f32_to_bf16_d(p11b));
        }
        l0_tile += __shfl_xor_sync(0xffffffffu, l0_tile, 1);
        l0_tile += __shfl_xor_sync(0xffffffffu, l0_tile, 2);
        l1_tile += __shfl_xor_sync(0xffffffffu, l1_tile, 1);
        l1_tile += __shfl_xor_sync(0xffffffffu, l1_tile, 2);
        l0 += l0_tile;
        l1 += l1_tile;
        __syncthreads();  // ensure sVt writes are visible before P @ V

        // 5. O += P @ V: P is directly in P_reg[k], V^T is [128, 72] BF16 in sVt -> zero sP shared memory!
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int kk = k * 16;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int col = nt * 8 + g;
                uint32_t rb_reg[2];
                rb_reg[0] = *reinterpret_cast<const uint32_t*>(&sVt[col * kLdVt + kk + t4 * 2]);
                rb_reg[1] = *reinterpret_cast<const uint32_t*>(&sVt[col * kLdVt + kk + 8 + t4 * 2]);
                mma_m16n8k16_bf16(accO[nt], P_reg[k], rb_reg, accO[nt]);
            }
        }
        __syncthreads();
    }

    // Normalize + fused gate + sink epilogue.
    const auto write_row = [&](int qr, float m_v, float l_v, int pair_idx) {
        if (qr >= q_rows) return;
        const int t = q_base + qr;
        const float inv_l = (l_v > 0.0f) ? (1.0f / l_v) : 0.0f;
        const float lse = (l_v > 0.0f) ? (m_v + logf(l_v)) : -INFINITY;
        const float sink = round_bf16_f32_d(a.yq[static_cast<int64_t>(t) * a.ldq + a.sink_off + h]);
        const float sink_scale = (l_v > 0.0f) ? sigmoid_d(lse - sink) : 0.0f;
        const float* gp = a.yq + static_cast<int64_t>(t) * a.ldq + a.gate_off + h * kD;
        const int64_t out_base = (static_cast<int64_t>(t) * a.H + h) * kD;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int c0 = nt * 8 + t4 * 2;
            const int c1 = c0 + 1;
            const float v0 = (accO[nt][pair_idx] * inv_l) * sigmoid_d(round_bf16_f32_d(gp[c0])) * sink_scale;
            const float v1 = (accO[nt][pair_idx + 1] * inv_l) * sigmoid_d(round_bf16_f32_d(gp[c1])) * sink_scale;
            const uint16_t b0 = f32_to_bf16_d(v0);
            const uint16_t b1 = f32_to_bf16_d(v1);
            if (a.out_f32) {
                a.out_f32[out_base + c0] = bf16_to_f32_d(b0);
                a.out_f32[out_base + c1] = bf16_to_f32_d(b1);
            }
            if (a.out_bf16) {
                a.out_bf16[out_base + c0] = b0;
                a.out_bf16[out_base + c1] = b1;
            }
        }
    };
    write_row(qr0, m0, l0, 0);
    write_row(qr1, m1, l1, 2);
}

__global__ void copy_swa_ring_kernel(const uint8_t* __restrict__ src, int64_t src_cap,
                                     uint8_t* __restrict__ dst, int64_t dst_cap,
                                     int64_t j_start, int count, size_t row_bytes) {
    const int i = blockIdx.x;
    if (i >= count) return;
    const int64_t j = j_start + i;
    const int64_t s_slot = j % src_cap;
    const int64_t d_slot = j % dst_cap;
    const uint4* sp = reinterpret_cast<const uint4*>(src + static_cast<size_t>(s_slot) * row_bytes);
    uint4* dp = reinterpret_cast<uint4*>(dst + static_cast<size_t>(d_slot) * row_bytes);
    const size_t n4 = row_bytes >> 4;
    for (size_t k = threadIdx.x; k < n4; k += blockDim.x) {
        dp[k] = sp[k];
    }
}

}  // namespace

void copy_swa_ring(const void* src, int64_t src_cap, void* dst, int64_t dst_cap,
                   int64_t j_start, int count, int kv_dim, int kv_format, void* stream) {
    if (count <= 0 || src_cap <= 0 || dst_cap <= 0) return;
    const size_t row_bytes = kv_format == 2 ? static_cast<size_t>(kv_dim / 16) * 9u
                             : kv_format == 1 ? static_cast<size_t>(kv_dim)
                                              : static_cast<size_t>(kv_dim) * 2u;
    copy_swa_ring_kernel<<<dim3(count), dim3(128), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(src), src_cap, static_cast<uint8_t*>(dst), dst_cap,
        j_start, count, row_bytes);
}

void attn_prepare(const AttnPrepareArgs& a, int T, void* stream) {
    if (T <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    bool one_per_seg = (a.segs.n_segs == T);
    for (int s = 0; s < a.segs.n_segs && one_per_seg; ++s) {
        if (a.segs.row_end[s] - a.segs.row0[s] != 1) one_per_seg = false;
    }
    attn_kv_prepare_kernel<<<dim3(T, a.H_kv, 2), dim3(32), 0, cu>>>(a, T, one_per_seg);
    if (!one_per_seg) {
        const int kv_dim = a.H_kv * a.D;
        const int bx = (kv_dim + 255) / 256;
        attn_kv_ring_update_kernel<<<dim3(bx, a.segs.n_segs), dim3(256), 0, cu>>>(a);
    }
    attn_qr_prepare_kernel<<<dim3(T, a.H), dim3(32), 0, cu>>>(a, T);
}

void compute_rel_bias(const float* r_f32, const float* rel_proj_t_f32, int T, int H, int D_rel, int rel_extent,
                      float* rel_bias_out, void* stream) {
    if (T <= 0 || H <= 0 || rel_extent <= 0) return;
    const int TH = T * H;
    const int bx = (rel_extent + 127) / 128;
    compute_rel_bias_kernel<<<dim3(bx, TH), dim3(128), 0, static_cast<cudaStream_t>(stream)>>>(
        r_f32, rel_proj_t_f32, TH, D_rel, rel_extent, rel_bias_out);
}

size_t attn_decode_scratch_bytes(int max_T, int H, int D) {
    const size_t parts = static_cast<size_t>(max_T) * static_cast<size_t>(H) * kMaxSplits;
    return parts * (static_cast<size_t>(D) + 2ull) * sizeof(float);
}

void attn_decode(const AttnRunArgs& a, int T, void* stream) {
    if (T <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    if (a.max_splits_launch == 1) {
        attn_decode_single_kernel<<<dim3(a.H, T), dim3(kSingleWarps * 32), 0, cu>>>(a, T);
        return;
    }
    int grid_splits = (a.max_splits_launch > 0 && a.max_splits_launch <= kMaxSplits) ? a.max_splits_launch : kMaxSplits;
    if (a.window_size > 0) {
        const int max_w = (a.window_size + kSplitChunk - 1) / kSplitChunk;
        if (grid_splits > max_w) grid_splits = max_w;
    }
    const size_t parts = static_cast<size_t>(T) * static_cast<size_t>(a.H) * kMaxSplits;
    float* part_o = static_cast<float*>(a.scratch);
    float* part_m = part_o + parts * static_cast<size_t>(a.D);
    float* part_l = part_m + parts;
    attn_decode_split_kernel<<<dim3(grid_splits, a.H, T), dim3(32), 0, cu>>>(a, T, part_o, part_m, part_l);
    attn_decode_merge_kernel<<<dim3(a.H, T), dim3(32), 0, cu>>>(a, T, part_o, part_m, part_l);
}

void attn_prefill_tc(const AttnRunArgs& a, int T, void* stream) {
    if (T <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr int kD = 128;
    constexpr int kLdS = kD + 8;
    constexpr int kLdVt = kBN + 8;
    constexpr size_t kKVUnion = (static_cast<size_t>(kBN) * kLdS > static_cast<size_t>(kD) * kLdVt)
                                    ? (static_cast<size_t>(kBN) * kLdS)
                                    : (static_cast<size_t>(kD) * kLdVt);
    constexpr size_t kSmemBytes = (static_cast<size_t>(kBM) * kLdS + kKVUnion) * sizeof(uint16_t);
    static bool opt_in_done = false;
    if (!opt_in_done) {
        cudaFuncSetAttribute(attn_prefill_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kSmemBytes));
        opt_in_done = true;
    }
    const int n_tiles = (T + kBM - 1) / kBM;
    attn_prefill_tc_kernel<<<dim3(n_tiles, a.H), dim3(128), kSmemBytes, cu>>>(a, T);
}

}  // namespace moengine::models::inkling2::kernels
