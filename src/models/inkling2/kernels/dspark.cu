// src/models/inkling2/kernels/dspark.cu - Blackwell CUDA kernels for Inkling 2 DSpark drafter.
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2DSparkModel / ops/dspark.py.
#include "moengine/models/inkling2/dspark_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace moengine::models::inkling2::kernels {
namespace {

__device__ __forceinline__ float bf16_to_f32_d(uint16_t u) {
    return __bfloat162float(__ushort_as_bfloat16(u));
}

__device__ __forceinline__ uint16_t f32_to_bf16_d(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float round_bf16_f32_d(float x) {
    return bf16_to_f32_d(f32_to_bf16_d(x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

template <int kThreads>
__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0) {
        out = (lane < (kThreads >> 5)) ? smem[lane] : 0.0f;
        out = warp_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

__global__ void dspark_mix_rmsnorm_kernel(const uint16_t* __restrict__ tap0,
                                          const uint16_t* __restrict__ tap1,
                                          const uint16_t* __restrict__ tap2,
                                          const uint16_t* __restrict__ tap3,
                                          const float* __restrict__ alpha,
                                          const uint16_t* __restrict__ w_bf16,
                                          int T, int H, float eps,
                                          uint16_t* __restrict__ out_bf16,
                                          float* __restrict__ out_f32) {
    constexpr int kThreads = 256;
    __shared__ float smem[kThreads / 32];
    const int t = blockIdx.x;
    if (t >= T) return;

    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2], a3 = alpha[3];
    const int64_t off = static_cast<int64_t>(t) * H;
    const uint16_t* p0 = tap0 + off;
    const uint16_t* p1 = tap1 + off;
    const uint16_t* p2 = tap2 + off;
    const uint16_t* p3 = tap3 + off;

    constexpr int kMaxRegs = 10;
    if (H <= kThreads * kMaxRegs) {
        float mix_r[kMaxRegs];
        float sq = 0.0f;
        int ri = 0;
        for (int d = threadIdx.x; d < H; d += kThreads, ++ri) {
            const float m = bf16_to_f32_d(p0[d]) * a0 + bf16_to_f32_d(p1[d]) * a1 +
                            bf16_to_f32_d(p2[d]) * a2 + bf16_to_f32_d(p3[d]) * a3;
            mix_r[ri] = m;
            sq += m * m;
        }
        const float rstd = rsqrtf(block_sum<kThreads>(sq, smem) / static_cast<float>(H) + eps);
        ri = 0;
        for (int d = threadIdx.x; d < H; d += kThreads, ++ri) {
            const uint16_t yb = f32_to_bf16_d(mix_r[ri] * rstd * bf16_to_f32_d(w_bf16[d]));
            if (out_bf16) out_bf16[off + d] = yb;
            if (out_f32) out_f32[off + d] = bf16_to_f32_d(yb);
        }
        return;
    }

    float sq = 0.0f;
    for (int d = threadIdx.x; d < H; d += kThreads) {
        const float m = bf16_to_f32_d(p0[d]) * a0 + bf16_to_f32_d(p1[d]) * a1 +
                        bf16_to_f32_d(p2[d]) * a2 + bf16_to_f32_d(p3[d]) * a3;
        sq += m * m;
    }
    const float rstd = rsqrtf(block_sum<kThreads>(sq, smem) / static_cast<float>(H) + eps);
    for (int d = threadIdx.x; d < H; d += kThreads) {
        const float m = bf16_to_f32_d(p0[d]) * a0 + bf16_to_f32_d(p1[d]) * a1 +
                        bf16_to_f32_d(p2[d]) * a2 + bf16_to_f32_d(p3[d]) * a3;
        const uint16_t yb = f32_to_bf16_d(m * rstd * bf16_to_f32_d(w_bf16[d]));
        if (out_bf16) out_bf16[off + d] = yb;
        if (out_f32) out_f32[off + d] = bf16_to_f32_d(yb);
    }
}

__global__ void dspark_embed_block_kernel(const uint16_t* __restrict__ table,
                                          const float* __restrict__ embed_norm,
                                          const uint16_t* __restrict__ mask_embed,
                                          const int32_t* __restrict__ anchor_dev, int W, int H, int V, float eps,
                                          uint16_t* __restrict__ out_bf16,
                                          float* __restrict__ out_f32) {
    constexpr int kThreads = 256;
    __shared__ float smem[kThreads / 32];
    const int row = blockIdx.x;
    if (row >= W) return;
    const int64_t off = static_cast<int64_t>(row) * H;
    if (row == 0) {
        const int32_t anchor_id = *anchor_dev;
        const int32_t tok = (anchor_id >= 0 && anchor_id < V) ? anchor_id : 0;
        const uint16_t* src = table + static_cast<int64_t>(tok) * H;
        float sq = 0.0f;
        for (int d = threadIdx.x; d < H; d += kThreads) {
            const float x = bf16_to_f32_d(src[d]);
            sq += x * x;
        }
        const float rstd = rsqrtf(block_sum<kThreads>(sq, smem) / static_cast<float>(H) + eps);
        for (int d = threadIdx.x; d < H; d += kThreads) {
            const uint16_t yb = f32_to_bf16_d(bf16_to_f32_d(src[d]) * rstd * embed_norm[d]);
            if (out_bf16) out_bf16[off + d] = yb;
            if (out_f32) out_f32[off + d] = bf16_to_f32_d(yb);
        }
    } else {
        for (int d = threadIdx.x; d < H; d += kThreads) {
            const uint16_t mb = mask_embed[d];
            if (out_bf16) out_bf16[off + d] = mb;
            if (out_f32) out_f32[off + d] = bf16_to_f32_d(mb);
        }
    }
}

__global__ void dspark_add_rmsnorm_kernel(const float* __restrict__ x_f32,
                                          uint16_t* __restrict__ res_bf16,
                                          const uint16_t* __restrict__ w_bf16,
                                          int W, int H, float eps,
                                          uint16_t* __restrict__ out_bf16,
                                          float* __restrict__ out_f32) {
    constexpr int kThreads = 256;
    __shared__ float smem[kThreads / 32];
    const int row = blockIdx.x;
    if (row >= W) return;
    const int64_t off = static_cast<int64_t>(row) * H;

    constexpr int kMaxRegs = 10;
    if (H <= kThreads * kMaxRegs) {
        float val_r[kMaxRegs];
        float sq = 0.0f;
        int ri = 0;
        for (int d = threadIdx.x; d < H; d += kThreads, ++ri) {
            const float xv = round_bf16_f32_d(x_f32[off + d]);
            float v = xv;
            if (res_bf16) {
                v = bf16_to_f32_d(res_bf16[off + d]) + xv;
                res_bf16[off + d] = f32_to_bf16_d(v);
            }
            val_r[ri] = v;
            sq += v * v;
        }
        const float rstd = rsqrtf(block_sum<kThreads>(sq, smem) / static_cast<float>(H) + eps);
        ri = 0;
        for (int d = threadIdx.x; d < H; d += kThreads, ++ri) {
            const uint16_t yb = f32_to_bf16_d(val_r[ri] * rstd * bf16_to_f32_d(w_bf16[d]));
            if (out_bf16) out_bf16[off + d] = yb;
            if (out_f32) out_f32[off + d] = bf16_to_f32_d(yb);
        }
        return;
    }

    float sq = 0.0f;
    for (int d = threadIdx.x; d < H; d += kThreads) {
        const float xv = round_bf16_f32_d(x_f32[off + d]);
        float v = xv;
        if (res_bf16) {
            v = bf16_to_f32_d(res_bf16[off + d]) + xv;
            res_bf16[off + d] = f32_to_bf16_d(v);
        }
        sq += v * v;
    }
    const float rstd = rsqrtf(block_sum<kThreads>(sq, smem) / static_cast<float>(H) + eps);
    for (int d = threadIdx.x; d < H; d += kThreads) {
        const float v = res_bf16 ? bf16_to_f32_d(res_bf16[off + d]) : round_bf16_f32_d(x_f32[off + d]);
        const uint16_t yb = f32_to_bf16_d(v * rstd * bf16_to_f32_d(w_bf16[d]));
        if (out_bf16) out_bf16[off + d] = yb;
        if (out_f32) out_f32[off + d] = bf16_to_f32_d(yb);
    }
}

__global__ void dspark_qk_norm_rope_kernel(const float* __restrict__ qkv, const int64_t* __restrict__ pos0_dev,
                                           const uint16_t* __restrict__ q_norm,
                                           const uint16_t* __restrict__ k_norm,
                                           int W, int H_q, int H_kv, int D, float eps, float theta,
                                           uint16_t* __restrict__ q_out,
                                           uint16_t* __restrict__ k_out,
                                           uint16_t* __restrict__ v_out) {
    // 1 block of 64 threads (= D/2) per (row t, head idx in 0..H_q + 2*H_kv - 1).
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int half = D >> 1;
    const int d = threadIdx.x;
    if (t >= W || d >= half) return;

    const int q_size = H_q * D;
    const int kv_size = H_kv * D;
    const int qkv_stride = q_size + 2 * kv_size;
    const float* row = qkv + static_cast<int64_t>(t) * qkv_stride;

    if (h >= H_q + H_kv) {
        // V copy (BF16)
        const int vh = h - (H_q + H_kv);
        const float* vp = row + q_size + kv_size + vh * D;
        uint16_t* vd = v_out + (static_cast<int64_t>(t) * H_kv + vh) * D;
        vd[d] = f32_to_bf16_d(vp[d]);
        vd[d + half] = f32_to_bf16_d(vp[d + half]);
        return;
    }

    const bool is_q = (h < H_q);
    const float* xp = is_q ? (row + h * D) : (row + q_size + (h - H_q) * D);
    const uint16_t* nw = is_q ? q_norm : k_norm;
    uint16_t* dst = is_q ? (q_out + (static_cast<int64_t>(t) * H_q + h) * D)
                         : (k_out + (static_cast<int64_t>(t) * H_kv + (h - H_q)) * D);

    const float v1 = round_bf16_f32_d(xp[d]);
    const float v2 = round_bf16_f32_d(xp[d + half]);
    __shared__ float smem[2];
    const float sq = v1 * v1 + v2 * v2;
    const float wsum = warp_sum(sq);
    if ((d & 31) == 0) smem[d >> 5] = wsum;
    __syncthreads();
    const float tot_sq = smem[0] + (half > 32 ? smem[1] : 0.0f);
    const float inv = rsqrtf(tot_sq / static_cast<float>(D) + eps);

    const float x1 = round_bf16_f32_d(v1 * inv * bf16_to_f32_d(nw[d]));
    const float x2 = round_bf16_f32_d(v2 * inv * bf16_to_f32_d(nw[d + half]));

    const float inv_freq = 1.0f / powf(theta, static_cast<float>(2 * d) / static_cast<float>(D));
    const float angle = static_cast<float>(*pos0_dev + t) * inv_freq;
    float s_v = 0.0f, c_v = 0.0f;
    sincosf(angle, &s_v, &c_v);

    dst[d] = f32_to_bf16_d(x1 * c_v - x2 * s_v);
    dst[d + half] = f32_to_bf16_d(x2 * c_v + x1 * s_v);
}

__global__ void dspark_ctx_kv_store_kernel(const float* __restrict__ kv_ctx,
                                           const int32_t* __restrict__ pos_dev,
                                           const uint16_t* __restrict__ k_norm_ctx,
                                           uint16_t* __restrict__ k_cache,
                                           uint16_t* __restrict__ v_cache,
                                           int64_t kv_cap, bool is_local,
                                           int T, int H_kv, int D, float eps, float theta) {
    // 1 block of 64 threads (= D/2) per (t, kv_head h).
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int half = D >> 1;
    const int d = threadIdx.x;
    if (t >= T || h >= H_kv || d >= half) return;

    const int p = pos_dev[t];
    if (p < 0) return;
    const int64_t slot = is_local ? (static_cast<int64_t>(p) % kv_cap) : static_cast<int64_t>(p);
    if (slot < 0 || slot >= kv_cap) return;

    const int kv_size = H_kv * D;
    const float* kp = kv_ctx + static_cast<int64_t>(t) * (2 * kv_size) + h * D;
    const float* vp = kp + kv_size;

    const float v1 = round_bf16_f32_d(kp[d]);
    const float v2 = round_bf16_f32_d(kp[d + half]);
    __shared__ float smem[2];
    const float wsum = warp_sum(v1 * v1 + v2 * v2);
    if ((d & 31) == 0) smem[d >> 5] = wsum;
    __syncthreads();
    const float tot_sq = smem[0] + (half > 32 ? smem[1] : 0.0f);
    const float inv = rsqrtf(tot_sq / static_cast<float>(D) + eps);

    const float x1 = round_bf16_f32_d(v1 * inv * bf16_to_f32_d(k_norm_ctx[d]));
    const float x2 = round_bf16_f32_d(v2 * inv * bf16_to_f32_d(k_norm_ctx[d + half]));

    const float inv_freq = 1.0f / powf(theta, static_cast<float>(2 * d) / static_cast<float>(D));
    const float angle = static_cast<float>(p) * inv_freq;
    float s_v = 0.0f, c_v = 0.0f;
    sincosf(angle, &s_v, &c_v);

    const int64_t cell = (slot * H_kv + h) * D;
    k_cache[cell + d] = f32_to_bf16_d(x1 * c_v - x2 * s_v);
    k_cache[cell + d + half] = f32_to_bf16_d(x2 * c_v + x1 * s_v);
    v_cache[cell + d] = f32_to_bf16_d(vp[d]);
    v_cache[cell + d + half] = f32_to_bf16_d(vp[d + half]);
}

__global__ void __launch_bounds__(256) dspark_block_attn_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_blk,
    const uint16_t* __restrict__ v_blk,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int64_t* __restrict__ ctx_len_dev, int64_t window, int64_t kv_cap, bool is_local,
    int W, int H_q, int H_kv, int D, float scale,
    float* __restrict__ out_f32) {
    // 8 warps (256 threads) per (q_head h, q_row t); D=128 -> 4 dims per lane.
    constexpr int kWarps = 8;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= H_q || t >= W) return;

    const int64_t ctx_len = *ctx_len_dev;
    const int64_t ctx_start = (is_local && window > 0 && ctx_len > window) ? (ctx_len - window) : 0;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kv_h = h / (H_q / H_kv);

    const uint16_t* qp = q_bf16 + (static_cast<int64_t>(t) * H_q + h) * D + lane * 4;
    const uint2 q_u2 = *reinterpret_cast<const uint2*>(qp);
    const float q0 = bf16_to_f32_d(static_cast<uint16_t>(q_u2.x));
    const float q1 = bf16_to_f32_d(static_cast<uint16_t>(q_u2.x >> 16));
    const float q2 = bf16_to_f32_d(static_cast<uint16_t>(q_u2.y));
    const float q3 = bf16_to_f32_d(static_cast<uint16_t>(q_u2.y >> 16));

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int64_t n_ctx = (ctx_len > ctx_start) ? (ctx_len - ctx_start) : 0;
    const int64_t total_keys = n_ctx + W;

    for (int64_t idx = warp; idx < total_keys; idx += kWarps) {
        const uint16_t* kp = nullptr;
        const uint16_t* vp = nullptr;
        if (idx < n_ctx) {
            const int64_t p = ctx_start + idx;
            const int64_t slot = is_local ? (p % kv_cap) : p;
            const int64_t off = (slot * H_kv + kv_h) * D + lane * 4;
            kp = k_cache + off;
            vp = v_cache + off;
        } else {
            const int64_t bi = idx - n_ctx;
            const int64_t off = (bi * H_kv + kv_h) * D + lane * 4;
            kp = k_blk + off;
            vp = v_blk + off;
        }
        const uint2 k_u2 = *reinterpret_cast<const uint2*>(kp);
        const uint2 v_u2 = *reinterpret_cast<const uint2*>(vp);
        const float k0 = bf16_to_f32_d(static_cast<uint16_t>(k_u2.x));
        const float k1 = bf16_to_f32_d(static_cast<uint16_t>(k_u2.x >> 16));
        const float k2 = bf16_to_f32_d(static_cast<uint16_t>(k_u2.y));
        const float k3 = bf16_to_f32_d(static_cast<uint16_t>(k_u2.y >> 16));
        const float dot = warp_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * scale;

        const float m_new = fmaxf(m_val, dot);
        const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
        const float p_w = expf(dot - m_new);
        const float v0 = bf16_to_f32_d(static_cast<uint16_t>(v_u2.x));
        const float v1 = bf16_to_f32_d(static_cast<uint16_t>(v_u2.x >> 16));
        const float v2 = bf16_to_f32_d(static_cast<uint16_t>(v_u2.y));
        const float v3 = bf16_to_f32_d(static_cast<uint16_t>(v_u2.y >> 16));

        o0 = o0 * alpha + p_w * v0;
        o1 = o1 * alpha + p_w * v1;
        o2 = o2 * alpha + p_w * v2;
        o3 = o3 * alpha + p_w * v3;
        l_val = l_val * alpha + p_w;
        m_val = m_new;
    }

    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_o[kWarps][128];
    if (lane == 0) {
        s_m[warp] = m_val;
        s_l[warp] = l_val;
    }
    s_o[warp][lane * 4 + 0] = o0;
    s_o[warp][lane * 4 + 1] = o1;
    s_o[warp][lane * 4 + 2] = o2;
    s_o[warp][lane * 4 + 3] = o3;
    __syncthreads();

    if (warp == 0) {
        float gm = -INFINITY;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) gm = fmaxf(gm, s_m[w]);
        float gl = 0.0f;
        float go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_m[w] != -INFINITY) {
                const float sc = expf(s_m[w] - gm);
                gl += s_l[w] * sc;
                go0 += s_o[w][lane * 4 + 0] * sc;
                go1 += s_o[w][lane * 4 + 1] * sc;
                go2 += s_o[w][lane * 4 + 2] * sc;
                go3 += s_o[w][lane * 4 + 3] * sc;
            }
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float* dst = out_f32 + (static_cast<int64_t>(t) * H_q + h) * D + lane * 4;
        dst[0] = round_bf16_f32_d(go0 * inv_l);
        dst[1] = round_bf16_f32_d(go1 * inv_l);
        dst[2] = round_bf16_f32_d(go2 * inv_l);
        dst[3] = round_bf16_f32_d(go3 * inv_l);
    }
}

__global__ void dspark_silu_mul_kernel(const float* __restrict__ gu, int W, int F, float* __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= F || t >= W) return;
    const float* row = gu + static_cast<int64_t>(t) * (2 * F);
    const float g = round_bf16_f32_d(row[c]);
    const float u = round_bf16_f32_d(row[F + c]);
    const float silu = __fdiv_rn(g, 1.0f + expf(-g));
    out[static_cast<int64_t>(t) * F + c] = round_bf16_f32_d(silu * u);
}

__global__ void dspark_rnn_ctx_concat_kernel(const float* __restrict__ hidden,
                                             const float* __restrict__ f_rnn,
                                             int n_spec, int H, float* __restrict__ out) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = blockIdx.y;
    if (d >= H || s >= n_spec) return;
    float* dst = out + static_cast<int64_t>(s) * (2 * H);
    dst[d] = hidden[static_cast<int64_t>(s) * H + d];
    dst[H + d] = f_rnn[d];
}

__global__ void dspark_add_bias_f32_kernel(float* __restrict__ data, const float* __restrict__ bias,
                                           int rows, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= cols || r >= rows) return;
    data[static_cast<int64_t>(r) * cols + c] += bias[c];
}

__global__ void __launch_bounds__(256) dspark_markov_step_proj_kernel(
    const uint16_t* __restrict__ state_in,
    const uint16_t* __restrict__ markov_w1,
    const int32_t* __restrict__ prev_tok_dev,
    const uint16_t* __restrict__ rnn_w_st,
    float* __restrict__ ctx_i,
    int R, int V) {
    // 8 warps = 8 output rows per CTA across all 3*R rows (96 CTAs for R=256).
    constexpr int kWarps = 8;
    extern __shared__ float s_in[];  // [2 * R]
    const int32_t tok_raw = *prev_tok_dev;
    const int32_t tok = (tok_raw >= 0 && tok_raw < V) ? tok_raw : 0;
    const uint16_t* w1_row = markov_w1 + static_cast<int64_t>(tok) * R;
    for (int i = threadIdx.x; i < R; i += 256) {
        s_in[i] = bf16_to_f32_d(state_in[i]);
        s_in[R + i] = bf16_to_f32_d(w1_row[i]);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (r >= 3 * R) return;

    const int in_dim = 2 * R;
    float acc = 0.0f;
    if ((in_dim & 7) == 0) {
        const auto* rv = reinterpret_cast<const uint4*>(rnn_w_st + static_cast<int64_t>(r) * in_dim);
        const int nv = in_dim >> 3;
        for (int i = lane; i < nv; i += 32) {
            const uint4 b = __ldg(rv + i);
            const int base = i * 8;
            acc = fmaf(s_in[base + 0], bf16_to_f32_d(static_cast<uint16_t>(b.x)), acc);
            acc = fmaf(s_in[base + 1], bf16_to_f32_d(static_cast<uint16_t>(b.x >> 16)), acc);
            acc = fmaf(s_in[base + 2], bf16_to_f32_d(static_cast<uint16_t>(b.y)), acc);
            acc = fmaf(s_in[base + 3], bf16_to_f32_d(static_cast<uint16_t>(b.y >> 16)), acc);
            acc = fmaf(s_in[base + 4], bf16_to_f32_d(static_cast<uint16_t>(b.z)), acc);
            acc = fmaf(s_in[base + 5], bf16_to_f32_d(static_cast<uint16_t>(b.z >> 16)), acc);
            acc = fmaf(s_in[base + 6], bf16_to_f32_d(static_cast<uint16_t>(b.w)), acc);
            acc = fmaf(s_in[base + 7], bf16_to_f32_d(static_cast<uint16_t>(b.w >> 16)), acc);
        }
    } else {
        const uint16_t* wrow = rnn_w_st + static_cast<int64_t>(r) * in_dim;
        for (int k = lane; k < in_dim; k += 32) {
            acc = fmaf(s_in[k], bf16_to_f32_d(wrow[k]), acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) ctx_i[r] += acc;
}

__global__ void dspark_markov_gate_only_kernel(const uint16_t* __restrict__ state_in,
                                               const float* __restrict__ raw_f32,
                                               int R,
                                               uint16_t* __restrict__ state_out,
                                               float* __restrict__ latent_out) {
    const int c = threadIdx.x;
    if (c >= R) return;
    const float st_v = bf16_to_f32_d(state_in[c]);
    const float raw_g = round_bf16_f32_d(raw_f32[c]);
    const float raw_c = round_bf16_f32_d(raw_f32[R + c]);
    const float raw_o = round_bf16_f32_d(raw_f32[2 * R + c]);

    // Exact BF16-rounded operations matching official vLLM ops/dspark.py::_markov_gate_kernel.
    const float gate = round_bf16_f32_d(__fdiv_rn(1.0f, 1.0f + expf(-raw_g)));
    const float cand = round_bf16_f32_d(tanhf(raw_c));
    const float keep = round_bf16_f32_d(gate * st_v);
    const float upd = round_bf16_f32_d(round_bf16_f32_d(1.0f - gate) * cand);
    state_out[c] = f32_to_bf16_d(keep + upd);
    latent_out[c] = round_bf16_f32_d(tanhf(raw_o));
}

__global__ void __launch_bounds__(256) dspark_markov_bias_softcap_argmax_stage1(
    const float* __restrict__ base_logits,
    const float* __restrict__ latent_f32,
    const uint16_t* __restrict__ fold_weight,
    const uint16_t* __restrict__ fold_bias,
    int V, int R, float softcap, float inv_softcap,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx, float* __restrict__ blk_sum) {
    // 8 warps = 8 vocab rows per block. For R=256, each lane does 1 uint4 (8 BF16) load!
    constexpr int kWarps = 8;
    __shared__ float s_lat[256];
    for (int i = threadIdx.x; i < R; i += 256) s_lat[i] = latent_f32[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v = static_cast<int>(blockIdx.x) * kWarps + warp;

    float logit = -INFINITY;
    if (v < V) {
        float acc = 0.0f;
        const auto* rv = reinterpret_cast<const uint4*>(fold_weight + static_cast<int64_t>(v) * R);
        const int nv = R >> 3;
        for (int i = lane; i < nv; i += 32) {
            const uint4 b = __ldg(rv + i);
            const int base = i * 8;
            acc = fmaf(s_lat[base + 0], bf16_to_f32_d(static_cast<uint16_t>(b.x)), acc);
            acc = fmaf(s_lat[base + 1], bf16_to_f32_d(static_cast<uint16_t>(b.x >> 16)), acc);
            acc = fmaf(s_lat[base + 2], bf16_to_f32_d(static_cast<uint16_t>(b.y)), acc);
            acc = fmaf(s_lat[base + 3], bf16_to_f32_d(static_cast<uint16_t>(b.y >> 16)), acc);
            acc = fmaf(s_lat[base + 4], bf16_to_f32_d(static_cast<uint16_t>(b.z)), acc);
            acc = fmaf(s_lat[base + 5], bf16_to_f32_d(static_cast<uint16_t>(b.z >> 16)), acc);
            acc = fmaf(s_lat[base + 6], bf16_to_f32_d(static_cast<uint16_t>(b.w)), acc);
            acc = fmaf(s_lat[base + 7], bf16_to_f32_d(static_cast<uint16_t>(b.w >> 16)), acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            const float bias_v = round_bf16_f32_d(acc + bf16_to_f32_d(fold_bias[v]));
            const float base_v = round_bf16_f32_d(base_logits[v]);
            const float sum_v = round_bf16_f32_d(base_v + bias_v);
            float out_v = sum_v;
            if (softcap > 0.0f) {
                out_v = round_bf16_f32_d(softcap * tanhf(sum_v * inv_softcap));
            }
            logit = isnan(out_v) ? -INFINITY : out_v;
        }
    }

    __shared__ float s_val[kWarps];
    __shared__ int32_t s_idx[kWarps];
    if (lane == 0) {
        s_val[warp] = logit;
        s_idx[warp] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float best_v = s_val[0];
        int32_t best_i = s_idx[0];
        #pragma unroll
        for (int w = 1; w < kWarps; ++w) {
            if (s_val[w] > best_v) {
                best_v = s_val[w];
                best_i = s_idx[w];
            }
        }
        float sum_e = 0.0f;
        if (best_v > -INFINITY) {
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                if (s_val[w] > -INFINITY) sum_e += expf(s_val[w] - best_v);
            }
        }
        blk_val[blockIdx.x] = best_v;
        blk_idx[blockIdx.x] = best_i;
        blk_sum[blockIdx.x] = sum_e;
    }
}

__global__ void dspark_argmax_stage2(const float* __restrict__ blk_val,
                                     const int32_t* __restrict__ blk_idx,
                                     const float* __restrict__ blk_sum,
                                     int n_blocks, int32_t* __restrict__ out_tok,
                                     float* __restrict__ out_conf) {
    constexpr int kThreads = 256;
    float best_v = -INFINITY;
    int32_t best_i = 0;
    float sum_e = 0.0f;
    for (int i = threadIdx.x; i < n_blocks; i += kThreads) {
        const float v = blk_val[i];
        const int32_t id = blk_idx[i];
        const float se = blk_sum[i];
        if (v == -INFINITY) continue;
        if (best_v == -INFINITY) {
            best_v = v;
            best_i = id;
            sum_e = se;
        } else if (v > best_v) {
            sum_e = sum_e * expf(best_v - v) + se;
            best_v = v;
            best_i = id;
        } else {
            sum_e += se * expf(v - best_v);
            if (v == best_v && id < best_i) best_i = id;
        }
    }
    __shared__ float sv[kThreads];
    __shared__ int32_t si[kThreads];
    __shared__ float ss[kThreads];
    sv[threadIdx.x] = best_v;
    si[threadIdx.x] = best_i;
    ss[threadIdx.x] = sum_e;
    __syncthreads();
    for (int stride = kThreads >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float mv = sv[threadIdx.x];
            const float ov = sv[threadIdx.x + stride];
            const int32_t oi = si[threadIdx.x + stride];
            const float os = ss[threadIdx.x + stride];
            if (ov != -INFINITY) {
                if (mv == -INFINITY) {
                    sv[threadIdx.x] = ov;
                    si[threadIdx.x] = oi;
                    ss[threadIdx.x] = os;
                } else if (ov > mv) {
                    ss[threadIdx.x] = ss[threadIdx.x] * expf(mv - ov) + os;
                    sv[threadIdx.x] = ov;
                    si[threadIdx.x] = oi;
                } else {
                    ss[threadIdx.x] += os * expf(ov - mv);
                    if (ov == mv && oi < si[threadIdx.x]) si[threadIdx.x] = oi;
                }
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *out_tok = si[0];
        if (out_conf) *out_conf = (ss[0] > 0.0f) ? fminf(1.0f, fmaxf(0.0f, 1.0f / ss[0])) : 0.0f;
    }
}

__global__ void dspark_f64_to_bf16_kernel(const double* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_d(static_cast<float>(src[i]));
}

__global__ void dspark_bf16_to_f64_kernel(const uint16_t* __restrict__ src, double* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = static_cast<double>(bf16_to_f32_d(src[i]));
}

}  // namespace

void dspark_mix_rmsnorm(const uint16_t* tap0, const uint16_t* tap1,
                        const uint16_t* tap2, const uint16_t* tap3,
                        const float* alpha_dev, const uint16_t* weight_bf16,
                        int T, int H, float eps,
                        uint16_t* out_bf16, float* out_f32, void* stream) {
    if (T <= 0) return;
    dspark_mix_rmsnorm_kernel<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        tap0, tap1, tap2, tap3, alpha_dev, weight_bf16, T, H, eps, out_bf16, out_f32);
}

void dspark_embed_block(const uint16_t* embed_table_bf16, const float* embed_norm_f32,
                        const uint16_t* mask_embed_bf16, const int32_t* anchor_dev,
                        int W, int H, int vocab_size, float eps,
                        uint16_t* out_bf16, float* out_f32, void* stream) {
    if (W <= 0) return;
    dspark_embed_block_kernel<<<W, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        embed_table_bf16, embed_norm_f32, mask_embed_bf16, anchor_dev, W, H, vocab_size, eps, out_bf16, out_f32);
}

void dspark_add_rmsnorm(const float* x_f32, uint16_t* residual_bf16, const uint16_t* weight_bf16,
                        int W, int H, float eps,
                        uint16_t* out_bf16, float* out_f32, void* stream) {
    if (W <= 0) return;
    dspark_add_rmsnorm_kernel<<<W, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_f32, residual_bf16, weight_bf16, W, H, eps, out_bf16, out_f32);
}

void dspark_qk_norm_rope(const float* qkv_f32, const int64_t* pos0_dev,
                         const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
                         int W, int H_q, int H_kv, int D, float eps, float rope_theta,
                         uint16_t* q_out_bf16, uint16_t* k_out_bf16, uint16_t* v_out_bf16,
                         void* stream) {
    if (W <= 0) return;
    const int half = D >> 1;
    dspark_qk_norm_rope_kernel<<<dim3(W, H_q + 2 * H_kv), half, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv_f32, pos0_dev, q_norm_bf16, k_norm_bf16, W, H_q, H_kv, D, eps, rope_theta, q_out_bf16, k_out_bf16, v_out_bf16);
}

void dspark_ctx_kv_store(const float* kv_ctx_f32, const int32_t* pos_dev,
                         const uint16_t* k_norm_ctx_bf16,
                         uint16_t* k_cache_bf16, uint16_t* v_cache_bf16,
                         int64_t kv_cap, bool is_local,
                         int T, int H_kv, int D, float eps, float rope_theta, void* stream) {
    if (T <= 0) return;
    const int half = D >> 1;
    dspark_ctx_kv_store_kernel<<<dim3(T, H_kv), half, 0, static_cast<cudaStream_t>(stream)>>>(
        kv_ctx_f32, pos_dev, k_norm_ctx_bf16, k_cache_bf16, v_cache_bf16,
        kv_cap, is_local, T, H_kv, D, eps, rope_theta);
}

void dspark_block_attn(const uint16_t* q_bf16, const uint16_t* k_blk_bf16, const uint16_t* v_blk_bf16,
                       const uint16_t* k_cache_bf16, const uint16_t* v_cache_bf16,
                       const int64_t* ctx_len_dev, int64_t window, int64_t kv_cap, bool is_local,
                       int W, int H_q, int H_kv, int D, float scale,
                       float* out_f32, void* stream) {
    if (W <= 0) return;
    dspark_block_attn_kernel<<<dim3(H_q, W), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        q_bf16, k_blk_bf16, v_blk_bf16, k_cache_bf16, v_cache_bf16,
        ctx_len_dev, window, kv_cap, is_local, W, H_q, H_kv, D, scale, out_f32);
}

void dspark_silu_mul(const float* gate_up_f32, int W, int F, float* out_f32, void* stream) {
    if (W <= 0) return;
    const int bx = (F + 255) / 256;
    dspark_silu_mul_kernel<<<dim3(bx, W), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gate_up_f32, W, F, out_f32);
}

void dspark_rnn_ctx_concat(const float* hidden_f32, const float* f_rnn_f32,
                           int n_spec, int H, float* out_f32, void* stream) {
    if (n_spec <= 0) return;
    const int bx = (H + 255) / 256;
    dspark_rnn_ctx_concat_kernel<<<dim3(bx, n_spec), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        hidden_f32, f_rnn_f32, n_spec, H, out_f32);
}

void dspark_add_bias_f32(float* data, const float* bias, int rows, int cols, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const int bx = (cols + 255) / 256;
    dspark_add_bias_f32_kernel<<<dim3(bx, rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        data, bias, rows, cols);
}

void dspark_markov_step_gate(const uint16_t* state_in_bf16, const uint16_t* markov_w1_bf16,
                             const int32_t* prev_tok_dev, const uint16_t* rnn_w_st_bf16,
                             float* ctx_i_f32, int R, int V,
                             uint16_t* state_out_bf16, float* latent_f32, void* stream) {
    if (R <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const size_t smem = static_cast<size_t>(2 * R) * sizeof(float);
    const int n_blocks = (3 * R + 7) / 8;
    dspark_markov_step_proj_kernel<<<n_blocks, 256, smem, cu>>>(
        state_in_bf16, markov_w1_bf16, prev_tok_dev, rnn_w_st_bf16, ctx_i_f32, R, V);
    dspark_markov_gate_only_kernel<<<1, R, 0, cu>>>(state_in_bf16, ctx_i_f32, R, state_out_bf16, latent_f32);
}

void dspark_markov_bias_softcap_argmax(const float* base_logits_f32, const float* latent_f32,
                                       const uint16_t* fold_weight_bf16, const uint16_t* fold_bias_bf16,
                                       int V, int R, float softcap,
                                       float* d_blk_val, int32_t* d_blk_idx, float* d_blk_sum,
                                       int32_t* out_tok_dev, float* out_conf_dev,
                                       void* stream) {
    if (V <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const int n_blocks = (V + 7) / 8;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    dspark_markov_bias_softcap_argmax_stage1<<<n_blocks, 256, 0, cu>>>(
        base_logits_f32, latent_f32, fold_weight_bf16, fold_bias_bf16,
        V, R, softcap, inv_cap, d_blk_val, d_blk_idx, d_blk_sum);
    dspark_argmax_stage2<<<1, 256, 0, cu>>>(d_blk_val, d_blk_idx, d_blk_sum, n_blocks, out_tok_dev, out_conf_dev);
}

void dspark_f64_to_bf16(const double* src, uint16_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    const int blocks = static_cast<int>((n + 255) / 256);
    dspark_f64_to_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src, dst, n);
}

void dspark_bf16_to_f64(const uint16_t* src, double* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    const int blocks = static_cast<int>((n + 255) / 256);
    dspark_bf16_to_f64_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src, dst, n);
}

}  // namespace moengine::models::inkling2::kernels
