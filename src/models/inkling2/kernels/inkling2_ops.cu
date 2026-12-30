// src/models/inkling2/kernels/inkling2_ops.cu - Blackwell CUDA ops for Inkling 2 Mini.
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2 ops.
#include "moengine/models/inkling2/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace moengine::models::inkling2::kernels {
namespace {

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

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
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
        out = (lane < (kThreads / 32)) ? smem[lane] : 0.0f;
        out = warp_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();  // racecheck-safe trailing barrier before smem reuse
    return res;
}

// ---- embed_norm_bf16 ----

__global__ void embed_norm_bf16_kernel(const uint16_t* __restrict__ table,
                                       const int32_t* __restrict__ tokens,
                                       const float* __restrict__ norm_w,
                                       int T, int D, int vocab_size, float eps,
                                       uint16_t* __restrict__ out_bf16,
                                       float* __restrict__ out_f32) {
    constexpr int kThreads = 256;
    __shared__ float smem[kThreads / 32];
    const int t = blockIdx.x;
    if (t >= T) return;
    int32_t tok = tokens[t];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const uint16_t* row = table + static_cast<int64_t>(tok) * D;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += kThreads) {
        const float x = bf16_to_f32_d(row[d]);
        sum_sq += x * x;
    }
    const float total_sq = block_sum<kThreads>(sum_sq, smem);
    const float rstd = rsqrtf(total_sq / static_cast<float>(D) + eps);

    uint16_t* dst_b = out_bf16 ? (out_bf16 + static_cast<int64_t>(t) * D) : nullptr;
    float* dst_f = out_f32 ? (out_f32 + static_cast<int64_t>(t) * D) : nullptr;
    for (int d = threadIdx.x; d < D; d += kThreads) {
        const float y = bf16_to_f32_d(row[d]) * rstd * norm_w[d];
        const uint16_t yb = f32_to_bf16_d(y);
        if (dst_b) dst_b[d] = yb;
        if (dst_f) dst_f[d] = bf16_to_f32_d(yb);
    }
}

// ---- rms_norm_bf16 ----

__global__ void rms_norm_bf16_kernel(const uint16_t* __restrict__ x_bf16,
                                     const float* __restrict__ w_f32,
                                     int T, int D, float eps,
                                     uint16_t* __restrict__ out_bf16,
                                     float* __restrict__ out_f32) {
    constexpr int kThreads = 256;
    __shared__ float smem[kThreads / 32];
    const int t = blockIdx.x;
    if (t >= T) return;
    const uint16_t* row = x_bf16 + static_cast<int64_t>(t) * D;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += kThreads) {
        const float x = bf16_to_f32_d(row[d]);
        sum_sq += x * x;
    }
    const float rstd = rsqrtf(block_sum<kThreads>(sum_sq, smem) / static_cast<float>(D) + eps);
    uint16_t* dst_b = out_bf16 ? (out_bf16 + static_cast<int64_t>(t) * D) : nullptr;
    float* dst_f = out_f32 ? (out_f32 + static_cast<int64_t>(t) * D) : nullptr;
    for (int d = threadIdx.x; d < D; d += kThreads) {
        const uint16_t yb = f32_to_bf16_d(bf16_to_f32_d(row[d]) * rstd * w_f32[d]);
        if (dst_b) dst_b[d] = yb;
        if (dst_f) dst_f[d] = bf16_to_f32_d(yb);
    }
}

// ---- attn_res_mix ----

struct StackPtrPack {
    const uint16_t* ptr[kMaxAttnResStack] = {};
};

__global__ void attn_res_mix_kernel(StackPtrPack st, int n_stack,
                                    const uint16_t* __restrict__ last_bf16,
                                    const uint16_t* __restrict__ addend_bf16,
                                    const float* __restrict__ queries,
                                    const float* __restrict__ norm_w,
                                    int T, int D, float eps, float norm_eps,
                                    uint16_t* __restrict__ out_bf16,
                                    float* __restrict__ out_f32) {
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / 32;
    __shared__ float smem[kWarps];
    __shared__ float s_logits[kMaxAttnResStack + 1];
    __shared__ float s_weights[kMaxAttnResStack + 1];

    const int q_idx = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= T) return;

    const int n_src = n_stack + 1;
    const int64_t row_off = static_cast<int64_t>(t) * D;
    const float* q_ptr = queries + static_cast<int64_t>(q_idx) * D;
    const int64_t out_off = (static_cast<int64_t>(q_idx) * T + t) * D;

    // Fast vectorized single-pass register-cached path for D % 4 == 0 && D <= 3072 (Inkling-2 D=2304 -> 3 quads/thread).
    // Cuts global reads from 2x scalar uint16 to 1x vectorized uint2/float4 and reduces barriers from ~36 to 2-4.
    constexpr int kMaxQuads = 3;  // 256 * 3 * 4 = 3072
    if ((D & 3) == 0 && D <= kThreads * kMaxQuads * 4 && n_src <= kMaxAttnResStack + 1) {
        const int D4 = D >> 2;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        __shared__ float s_sq[kMaxAttnResStack + 1][kWarps];
        __shared__ float s_dot[kMaxAttnResStack + 1][kWarps];

        float4 q_reg[kMaxQuads];
        const float4* q4_ptr = reinterpret_cast<const float4*>(q_ptr);
        int qi = 0;
        for (int q = threadIdx.x; q < D4; q += kThreads, ++qi) {
            q_reg[qi] = q4_ptr[q];
        }
        const int n_q_local = qi;

        uint2 x_stk[kMaxAttnResStack][kMaxQuads];
        float4 x_last[kMaxQuads];

        for (int s = 0; s < n_stack; ++s) {
            const uint2* src4 = reinterpret_cast<const uint2*>(st.ptr[s] + row_off);
            float sq = 0.0f, dt = 0.0f;
            for (int i = 0; i < n_q_local; ++i) {
                const int q = threadIdx.x + i * kThreads;
                const uint2 u = src4[q];
                x_stk[s][i] = u;
                const float x0 = bf16_to_f32_d(static_cast<uint16_t>(u.x & 0xFFFFu));
                const float x1 = bf16_to_f32_d(static_cast<uint16_t>(u.x >> 16));
                const float x2 = bf16_to_f32_d(static_cast<uint16_t>(u.y & 0xFFFFu));
                const float x3 = bf16_to_f32_d(static_cast<uint16_t>(u.y >> 16));
                sq += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
                dt += q_reg[i].x * x0 + q_reg[i].y * x1 + q_reg[i].z * x2 + q_reg[i].w * x3;
            }
            sq = warp_sum(sq);
            dt = warp_sum(dt);
            if (lane == 0) {
                s_sq[s][warp] = sq;
                s_dot[s][warp] = dt;
            }
        }
        {
            const uint2* src4 = reinterpret_cast<const uint2*>(last_bf16 + row_off);
            const uint2* add4 = addend_bf16 ? reinterpret_cast<const uint2*>(addend_bf16 + row_off) : nullptr;
            float sq = 0.0f, dt = 0.0f;
            for (int i = 0; i < n_q_local; ++i) {
                const int q = threadIdx.x + i * kThreads;
                const uint2 u = src4[q];
                float x0 = bf16_to_f32_d(static_cast<uint16_t>(u.x & 0xFFFFu));
                float x1 = bf16_to_f32_d(static_cast<uint16_t>(u.x >> 16));
                float x2 = bf16_to_f32_d(static_cast<uint16_t>(u.y & 0xFFFFu));
                float x3 = bf16_to_f32_d(static_cast<uint16_t>(u.y >> 16));
                if (add4) {
                    const uint2 a = add4[q];
                    x0 += bf16_to_f32_d(static_cast<uint16_t>(a.x & 0xFFFFu));
                    x1 += bf16_to_f32_d(static_cast<uint16_t>(a.x >> 16));
                    x2 += bf16_to_f32_d(static_cast<uint16_t>(a.y & 0xFFFFu));
                    x3 += bf16_to_f32_d(static_cast<uint16_t>(a.y >> 16));
                }
                x_last[i] = make_float4(x0, x1, x2, x3);
                sq += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
                dt += q_reg[i].x * x0 + q_reg[i].y * x1 + q_reg[i].z * x2 + q_reg[i].w * x3;
            }
            sq = warp_sum(sq);
            dt = warp_sum(dt);
            if (lane == 0) {
                s_sq[n_stack][warp] = sq;
                s_dot[n_stack][warp] = dt;
            }
        }
        __syncthreads();

        if (warp == 0) {
            for (int s = 0; s < n_src; ++s) {
                const float tot_sq = warp_sum(lane < kWarps ? s_sq[s][lane] : 0.0f);
                const float tot_dot = warp_sum(lane < kWarps ? s_dot[s][lane] : 0.0f);
                if (lane == 0) {
                    const float inv_rms = rsqrtf(tot_sq / static_cast<float>(D) + eps);
                    s_logits[s] = tot_dot * inv_rms;
                    s_weights[s] = inv_rms;
                }
            }
            if (lane == 0) {
                float mx = s_logits[0];
                for (int s = 1; s < n_src; ++s) mx = fmaxf(mx, s_logits[s]);
                float sum_e = 0.0f;
                float exps[kMaxAttnResStack + 1];
                for (int s = 0; s < n_src; ++s) {
                    exps[s] = expf(s_logits[s] - mx);
                    sum_e += exps[s];
                }
                const float inv_sum = 1.0f / sum_e;
                for (int s = 0; s < n_src; ++s) {
                    s_weights[s] = (exps[s] * inv_sum) * s_weights[s];
                }
            }
        }
        __syncthreads();

        float4 mix_reg[kMaxQuads];
        float mix_sq = 0.0f;
        const float w_last = s_weights[n_stack];
        for (int i = 0; i < n_q_local; ++i) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int s = 0; s < n_stack; ++s) {
                const float ws = s_weights[s];
                const uint2 u = x_stk[s][i];
                a0 += ws * bf16_to_f32_d(static_cast<uint16_t>(u.x & 0xFFFFu));
                a1 += ws * bf16_to_f32_d(static_cast<uint16_t>(u.x >> 16));
                a2 += ws * bf16_to_f32_d(static_cast<uint16_t>(u.y & 0xFFFFu));
                a3 += ws * bf16_to_f32_d(static_cast<uint16_t>(u.y >> 16));
            }
            a0 += w_last * x_last[i].x;
            a1 += w_last * x_last[i].y;
            a2 += w_last * x_last[i].z;
            a3 += w_last * x_last[i].w;
            mix_reg[i] = make_float4(a0, a1, a2, a3);
            mix_sq += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        }

        if (norm_w == nullptr) {
            float4* dst_f4 = reinterpret_cast<float4*>(out_f32 + out_off);
            for (int i = 0; i < n_q_local; ++i) {
                dst_f4[threadIdx.x + i * kThreads] = mix_reg[i];
            }
            return;
        }

        const float out_rstd = rsqrtf(block_sum<kThreads>(mix_sq, smem) / static_cast<float>(D) + norm_eps);
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w + static_cast<int64_t>(q_idx) * D);
        uint2* dst_b4 = out_bf16 ? reinterpret_cast<uint2*>(out_bf16 + out_off) : nullptr;
        float4* dst_f4 = out_f32 ? reinterpret_cast<float4*>(out_f32 + out_off) : nullptr;
        for (int i = 0; i < n_q_local; ++i) {
            const int q = threadIdx.x + i * kThreads;
            const float4 nw = nw4[q];
            const uint16_t b0 = f32_to_bf16_d(mix_reg[i].x * out_rstd * nw.x);
            const uint16_t b1 = f32_to_bf16_d(mix_reg[i].y * out_rstd * nw.y);
            const uint16_t b2 = f32_to_bf16_d(mix_reg[i].z * out_rstd * nw.z);
            const uint16_t b3 = f32_to_bf16_d(mix_reg[i].w * out_rstd * nw.w);
            if (dst_b4) {
                dst_b4[q] = make_uint2(static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
                                       static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));
            }
            if (dst_f4) {
                dst_f4[q] = make_float4(bf16_to_f32_d(b0), bf16_to_f32_d(b1), bf16_to_f32_d(b2), bf16_to_f32_d(b3));
            }
        }
        return;
    }

    for (int s = 0; s < n_src; ++s) {
        float sum_sq = 0.0f;
        float dot = 0.0f;
        if (s < n_stack) {
            const uint16_t* src = st.ptr[s] + row_off;
            for (int d = threadIdx.x; d < D; d += kThreads) {
                const float x = bf16_to_f32_d(src[d]);
                sum_sq += x * x;
                dot += q_ptr[d] * x;
            }
        } else {
            const uint16_t* src = last_bf16 + row_off;
            const uint16_t* add = addend_bf16 ? (addend_bf16 + row_off) : nullptr;
            for (int d = threadIdx.x; d < D; d += kThreads) {
                float x = bf16_to_f32_d(src[d]);
                if (add) x += bf16_to_f32_d(add[d]);
                sum_sq += x * x;
                dot += q_ptr[d] * x;
            }
        }
        const float tot_sq = block_sum<kThreads>(sum_sq, smem);
        const float tot_dot = block_sum<kThreads>(dot, smem);
        if (threadIdx.x == 0) {
            const float inv_rms = rsqrtf(tot_sq / static_cast<float>(D) + eps);
            s_logits[s] = tot_dot * inv_rms;
            s_weights[s] = inv_rms;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float mx = s_logits[0];
        for (int s = 1; s < n_src; ++s) mx = fmaxf(mx, s_logits[s]);
        float sum_e = 0.0f;
        float exps[kMaxAttnResStack + 1];
        for (int s = 0; s < n_src; ++s) {
            exps[s] = expf(s_logits[s] - mx);
            sum_e += exps[s];
        }
        const float inv_sum = 1.0f / sum_e;
        for (int s = 0; s < n_src; ++s) {
            s_weights[s] = (exps[s] * inv_sum) * s_weights[s];
        }
    }
    __syncthreads();

    if (norm_w == nullptr) {
        float* dst_f = out_f32 + out_off;
        for (int d = threadIdx.x; d < D; d += kThreads) {
            float acc = 0.0f;
            for (int s = 0; s < n_stack; ++s) {
                acc += s_weights[s] * bf16_to_f32_d(st.ptr[s][row_off + d]);
            }
            float xl = bf16_to_f32_d(last_bf16[row_off + d]);
            if (addend_bf16) xl += bf16_to_f32_d(addend_bf16[row_off + d]);
            acc += s_weights[n_stack] * xl;
            dst_f[d] = acc;
        }
        return;
    }

    // Apply RMSNorm and round once to BF16 (matching vLLM ops/attn_res.py).
    float mix_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += kThreads) {
        float acc = 0.0f;
        for (int s = 0; s < n_stack; ++s) {
            acc += s_weights[s] * bf16_to_f32_d(st.ptr[s][row_off + d]);
        }
        float xl = bf16_to_f32_d(last_bf16[row_off + d]);
        if (addend_bf16) xl += bf16_to_f32_d(addend_bf16[row_off + d]);
        acc += s_weights[n_stack] * xl;
        mix_sq += acc * acc;
    }
    const float out_rstd = rsqrtf(block_sum<kThreads>(mix_sq, smem) / static_cast<float>(D) + norm_eps);
    const float* nw = norm_w + static_cast<int64_t>(q_idx) * D;
    uint16_t* dst_b = out_bf16 ? (out_bf16 + out_off) : nullptr;
    float* dst_f = out_f32 ? (out_f32 + out_off) : nullptr;
    for (int d = threadIdx.x; d < D; d += kThreads) {
        float acc = 0.0f;
        for (int s = 0; s < n_stack; ++s) {
            acc += s_weights[s] * bf16_to_f32_d(st.ptr[s][row_off + d]);
        }
        float xl = bf16_to_f32_d(last_bf16[row_off + d]);
        if (addend_bf16) xl += bf16_to_f32_d(addend_bf16[row_off + d]);
        acc += s_weights[n_stack] * xl;
        const uint16_t yb = f32_to_bf16_d(acc * out_rstd * nw[d]);
        if (dst_b) dst_b[d] = yb;
        if (dst_f) dst_f[d] = bf16_to_f32_d(yb);
    }
}

// ---- Loop controllers ----

__global__ void ctrl_pair_rms_norm_kernel(const float* __restrict__ dest, bool broadcast_dest,
                                          const float* __restrict__ msg,
                                          int S, int T, int D, float eps,
                                          uint16_t* __restrict__ out_bf16,
                                          float* __restrict__ out_f32) {
    constexpr int kThreads = 256;
    __shared__ float smem[kThreads / 32];
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    if (s >= S || t >= T) return;

    const float* dp = dest + (static_cast<int64_t>(broadcast_dest ? 0 : s) * T + t) * D;
    const float* mp = msg + (static_cast<int64_t>(s) * T + t) * D;
    float dsq = 0.0f, msq = 0.0f;
    for (int d = threadIdx.x; d < D; d += kThreads) {
        const float dv = dp[d];
        const float mv = mp[d];
        dsq += dv * dv;
        msq += mv * mv;
    }
    const float d_rstd = rsqrtf(block_sum<kThreads>(dsq, smem) / static_cast<float>(D) + eps);
    const float m_rstd = rsqrtf(block_sum<kThreads>(msq, smem) / static_cast<float>(D) + eps);

    const int64_t out_off = (static_cast<int64_t>(s) * T + t) * (2 * D);
    uint16_t* ob = out_bf16 ? (out_bf16 + out_off) : nullptr;
    float* of = out_f32 ? (out_f32 + out_off) : nullptr;
    for (int d = threadIdx.x; d < D; d += kThreads) {
        const uint16_t db = f32_to_bf16_d(dp[d] * d_rstd);
        const uint16_t mb = f32_to_bf16_d(mp[d] * m_rstd);
        if (ob) {
            ob[d] = db;
            ob[D + d] = mb;
        }
        if (of) {
            of[d] = bf16_to_f32_d(db);
            of[D + d] = bf16_to_f32_d(mb);
        }
    }
}

__global__ void ctrl_blend_rms_norm_kernel(const float* __restrict__ dest, bool broadcast_dest,
                                           const float* __restrict__ msg,
                                           const float* __restrict__ gf,
                                           const float* __restrict__ norm_w, bool broadcast_norm,
                                           int S, int T, int D, float norm_eps,
                                           uint16_t* __restrict__ out_bf16,
                                           float* __restrict__ out_f32) {
    constexpr int kThreads = 256;
    __shared__ float smem[kThreads / 32];
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    if (s >= S || t >= T) return;

    const float* dp = dest + (static_cast<int64_t>(broadcast_dest ? 0 : s) * T + t) * D;
    const float* mp = msg + (static_cast<int64_t>(s) * T + t) * D;
    const float* gfp = gf + (static_cast<int64_t>(s) * T + t) * (2 * D);
    const float* nw = norm_w + static_cast<int64_t>(broadcast_norm ? 0 : s) * D;

    constexpr int kMaxRegs = 10;
    const int64_t out_off = (static_cast<int64_t>(s) * T + t) * D;
    uint16_t* ob = out_bf16 ? (out_bf16 + out_off) : nullptr;
    float* of = out_f32 ? (out_f32 + out_off) : nullptr;
    if (D <= kThreads * kMaxRegs) {
        float blend_reg[kMaxRegs];
        float sum_sq = 0.0f;
        int ri = 0;
        for (int d = threadIdx.x; d < D; d += kThreads, ++ri) {
            const float g = tanhf(gfp[d]);
            const float f = tanhf(gfp[D + d]);
            const float x = (1.0f - f) * dp[d] + g * mp[d];
            blend_reg[ri] = x;
            sum_sq += x * x;
        }
        const float rstd = rsqrtf(block_sum<kThreads>(sum_sq, smem) / static_cast<float>(D) + norm_eps);
        ri = 0;
        for (int d = threadIdx.x; d < D; d += kThreads, ++ri) {
            const uint16_t yb = f32_to_bf16_d(blend_reg[ri] * rstd * nw[d]);
            if (ob) ob[d] = yb;
            if (of) of[d] = bf16_to_f32_d(yb);
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += kThreads) {
        const float g = tanhf(gfp[d]);
        const float f = tanhf(gfp[D + d]);
        const float x = (1.0f - f) * dp[d] + g * mp[d];
        sum_sq += x * x;
    }
    const float rstd = rsqrtf(block_sum<kThreads>(sum_sq, smem) / static_cast<float>(D) + norm_eps);
    for (int d = threadIdx.x; d < D; d += kThreads) {
        const float g = tanhf(gfp[d]);
        const float f = tanhf(gfp[D + d]);
        const float x = (1.0f - f) * dp[d] + g * mp[d];
        const uint16_t yb = f32_to_bf16_d(x * rstd * nw[d]);
        if (ob) ob[d] = yb;
        if (of) of[d] = bf16_to_f32_d(yb);
    }
}

// ---- Post-sublayer static short conv + residual ----

__device__ __forceinline__ int find_seg(const SegPointers& segs, int row) {
    for (int s = 0; s < segs.n_segs; ++s) {
        if (row >= segs.row0[s] && row < segs.row_end[s]) return s;
    }
    return 0;
}

__global__ void post_sconv_compute_kernel(const float* __restrict__ x_f32,
                                          const float* __restrict__ w_f32,
                                          const int32_t* __restrict__ pos,
                                          SegPointers segs, bool use_mlp_ring,
                                          const uint16_t* __restrict__ addend_bf16,
                                          const uint16_t* __restrict__ residual_bf16,
                                          int T, int D, bool update_ring_inline,
                                          uint16_t* __restrict__ out_bf16) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= D || t >= T) return;

    const int s = find_seg(segs, t);
    const int row0 = segs.row0[s];
    uint16_t* ring = use_mlp_ring ? segs.m_ring[s] : segs.a_ring[s];
    const int p = pos[t];

    const uint16_t cur_b = f32_to_bf16_d(x_f32[static_cast<int64_t>(t) * D + c]);
    const float cur = bf16_to_f32_d(cur_b);
    const float* wc = w_f32 + static_cast<int64_t>(c) * kConvWidth;

    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < kConvWidth; ++k) {
        const int lag = (kConvWidth - 1) - k;
        const int src_p = p - lag;
        float xt = 0.0f;
        if (src_p >= 0) {
            if (lag == 0) {
                xt = cur;
            } else if (t - lag >= row0) {
                xt = round_bf16_f32_d(x_f32[static_cast<int64_t>(t - lag) * D + c]);
            } else {
                xt = bf16_to_f32_d(ring[static_cast<int64_t>(src_p % kConvRingCap) * D + c]);
            }
        }
        acc += wc[k] * xt;
    }
    if (update_ring_inline && p >= 0) {
        ring[static_cast<int64_t>(p % kConvRingCap) * D + c] = cur_b;
    }
    constexpr float kScale = 0.44721359549995793f;  // 1 / sqrt(5)
    const float conv_val = round_bf16_f32_d((acc + cur) * kScale);

    float out_v = conv_val;
    if (addend_bf16 != nullptr) {
        const int64_t idx = static_cast<int64_t>(t) * D + c;
        const float add_v = bf16_to_f32_d(addend_bf16[idx]);
        const float res_v = residual_bf16 ? bf16_to_f32_d(residual_bf16[idx]) : 0.0f;
        out_v = (res_v + add_v) + conv_val;
    }
    out_bf16[static_cast<int64_t>(t) * D + c] = f32_to_bf16_d(out_v);
}

__global__ void post_sconv_update_ring_kernel(const float* __restrict__ x_f32,
                                              const int32_t* __restrict__ pos,
                                              SegPointers segs, bool use_mlp_ring,
                                              int D) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = blockIdx.y;
    if (c >= D || s >= segs.n_segs) return;
    const int row0 = segs.row0[s];
    const int row1 = segs.row_end[s];
    if (row1 <= row0) return;
    uint16_t* ring = use_mlp_ring ? segs.m_ring[s] : segs.a_ring[s];
    // Only the last kConvRingCap rows of each segment can be read by future steps.
    const int start = (row1 - row0 > kConvRingCap) ? (row1 - kConvRingCap) : row0;
    for (int t = start; t < row1; ++t) {
        const int p = pos[t];
        if (p >= 0) {
            ring[static_cast<int64_t>(p % kConvRingCap) * D + c] =
                f32_to_bf16_d(x_f32[static_cast<int64_t>(t) * D + c]);
        }
    }
}

// ---- MoE combine & logit softcap ----

__global__ void moe_combine_f32_kernel(const float* __restrict__ expert_y,
                                       const float* __restrict__ weights,
                                       int T, int K, int D,
                                       float* __restrict__ out_f32) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= D || t >= T) return;
    float acc = 0.0f;
    const float* wt = weights + static_cast<int64_t>(t) * K;
    const int64_t base_p = static_cast<int64_t>(t) * K;
    for (int k = 0; k < K; ++k) {
        acc += wt[k] * expert_y[(base_p + k) * D + c];
    }
    out_f32[static_cast<int64_t>(t) * D + c] = acc;
}

__global__ void moe_scatter_combine_f32_kernel(const float* __restrict__ expert_y,
                                               const int32_t* __restrict__ dst_ids,
                                               const float* __restrict__ weights,
                                               int pairs, int K, int D,
                                               float* __restrict__ out_f32) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y;
    if (c >= D || i >= pairs) return;
    const int p = dst_ids[i];
    if (p < 0) return;
    const int t = p / K;
    const float w = weights[p];
    atomicAdd(&out_f32[static_cast<int64_t>(t) * D + c], w * expert_y[static_cast<int64_t>(i) * D + c]);
}

__global__ void logit_softcap_kernel(float* __restrict__ logits, int64_t count, float cap, float inv_cap) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        logits[idx] = cap * tanhf(logits[idx] * inv_cap);
    }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = f32_to_bf16_d(src[idx]);
}

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = bf16_to_f32_d(src[idx]);
}

__global__ void round_bf16_inplace_f32_kernel(float* __restrict__ data, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) data[idx] = round_bf16_f32_d(data[idx]);
}

__global__ void round_bf16_inplace_f32x4_kernel(float4* __restrict__ data, int64_t n4) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n4) {
        float4 v = data[idx];
        v.x = round_bf16_f32_d(v.x);
        v.y = round_bf16_f32_d(v.y);
        v.z = round_bf16_f32_d(v.z);
        v.w = round_bf16_f32_d(v.w);
        data[idx] = v;
    }
}

}  // namespace

void embed_norm_bf16(const uint16_t* table, const int32_t* tokens, const float* norm_w,
                     int T, int D, int vocab_size, float eps,
                     uint16_t* out_bf16, float* out_f32, void* stream) {
    if (T <= 0) return;
    embed_norm_bf16_kernel<<<dim3(T), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        table, tokens, norm_w, T, D, vocab_size, eps, out_bf16, out_f32);
}

void rms_norm_bf16(const uint16_t* x_bf16, const float* w_f32, int T, int D, float eps,
                   uint16_t* out_bf16, float* out_f32, void* stream) {
    if (T <= 0) return;
    rms_norm_bf16_kernel<<<dim3(T), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        x_bf16, w_f32, T, D, eps, out_bf16, out_f32);
}

void attn_res_mix(const uint16_t* const* stack_ptrs, int n_stack,
                  const uint16_t* last_bf16, const uint16_t* addend_bf16,
                  const float* queries_scaled, int n_q,
                  const float* norm_w, int T, int D, float eps, float norm_eps,
                  uint16_t* out_bf16, float* out_f32, void* stream) {
    if (T <= 0 || n_q <= 0 || n_stack < 0) return;
    const int safe_stack = (n_stack > kMaxAttnResStack) ? kMaxAttnResStack : n_stack;
    StackPtrPack pack;
    for (int i = 0; i < safe_stack; ++i) pack.ptr[i] = stack_ptrs[i];
    attn_res_mix_kernel<<<dim3(n_q, T), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        pack, safe_stack, last_bf16, addend_bf16, queries_scaled, norm_w, T, D, eps, norm_eps, out_bf16, out_f32);
}

void ctrl_pair_rms_norm(const float* dest, bool broadcast_dest, const float* msg,
                        int S, int T, int D, float eps,
                        uint16_t* out_bf16, float* out_f32, void* stream) {
    if (S <= 0 || T <= 0) return;
    ctrl_pair_rms_norm_kernel<<<dim3(S, T), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        dest, broadcast_dest, msg, S, T, D, eps, out_bf16, out_f32);
}

void ctrl_blend_rms_norm(const float* dest, bool broadcast_dest, const float* msg,
                         const float* gain_forget, const float* norm_w, bool broadcast_norm,
                         int S, int T, int D, float norm_eps,
                         uint16_t* out_bf16, float* out_f32, void* stream) {
    if (S <= 0 || T <= 0) return;
    ctrl_blend_rms_norm_kernel<<<dim3(S, T), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        dest, broadcast_dest, msg, gain_forget, norm_w, broadcast_norm, S, T, D, norm_eps, out_bf16, out_f32);
}

void post_sconv_residual(const float* x_f32, const float* w_f32, const int32_t* pos,
                         const SegPointers& segs, bool use_mlp_ring,
                         const uint16_t* addend_bf16, const uint16_t* residual_bf16,
                         int T, int D, uint16_t* out_bf16, void* stream) {
    if (T <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    bool one_per_seg = (segs.n_segs == T);
    for (int s = 0; s < segs.n_segs && one_per_seg; ++s) {
        if (segs.row_end[s] - segs.row0[s] != 1) one_per_seg = false;
    }
    const int bx = (D + 255) / 256;
    post_sconv_compute_kernel<<<dim3(bx, T), dim3(256), 0, cu>>>(
        x_f32, w_f32, pos, segs, use_mlp_ring, addend_bf16, residual_bf16, T, D, one_per_seg, out_bf16);
    if (!one_per_seg) {
        post_sconv_update_ring_kernel<<<dim3(bx, segs.n_segs), dim3(256), 0, cu>>>(
            x_f32, pos, segs, use_mlp_ring, D);
    }
}

void moe_combine_f32(const float* expert_y, const float* weights, int T, int K, int D,
                     float* out_f32, void* stream) {
    if (T <= 0) return;
    const int bx = (D + 255) / 256;
    moe_combine_f32_kernel<<<dim3(bx, T), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        expert_y, weights, T, K, D, out_f32);
}

void moe_scatter_combine_f32(const float* expert_y, const int32_t* dst_ids, const float* weights,
                             int T, int K, int D, float* out_f32, void* stream) {
    if (T <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    cudaMemsetAsync(out_f32, 0, static_cast<size_t>(T) * static_cast<size_t>(D) * sizeof(float), cu);
    const int pairs = T * K;
    const int bx = (D + 255) / 256;
    moe_scatter_combine_f32_kernel<<<dim3(bx, pairs), dim3(256), 0, cu>>>(
        expert_y, dst_ids, weights, pairs, K, D, out_f32);
}

void logit_softcap_f32(float* logits, int64_t count, float cap, void* stream) {
    if (count <= 0 || cap <= 0.0f) return;
    const int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    logit_softcap_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, count, cap, 1.0f / cap);
}

void f32_to_bf16(const float* src, uint16_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    f32_to_bf16_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(src, dst, n);
}

void bf16_to_f32(const uint16_t* src, float* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    bf16_to_f32_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(src, dst, n);
}

void round_bf16_inplace_f32(float* data, int64_t n, void* stream) {
    if (n <= 0) return;
    const int threads = 256;
    if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(data) & 15u) == 0) {
        const int64_t n4 = n >> 2;
        const int blocks = static_cast<int>((n4 + threads - 1) / threads);
        round_bf16_inplace_f32x4_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<float4*>(data), n4);
        return;
    }
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    round_bf16_inplace_f32_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(data, n);
}

// ---- Width-invariant 128-bit vectorized BF16 x FP32 GEMV (T = 1..16) ----

template <int kLanes, int TN>
__global__ void __launch_bounds__(256) bf16_f32_subwarp_batch_kernel(
    const float* __restrict__ x, const uint16_t* __restrict__ w,
    float* __restrict__ y, int nv, int n_out, int n_tok) {
    constexpr int kRowsPerBlock = 256 / kLanes;
    const int sub = threadIdx.x / kLanes;
    const int lane = threadIdx.x & (kLanes - 1);
    const int o = static_cast<int>(blockIdx.x) * kRowsPerBlock + sub;
    if (o >= n_out) return;

    const auto* rv = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(o) * (nv * 8));
    const auto* xv = reinterpret_cast<const float4*>(x);
    const int64_t x_stride4 = static_cast<int64_t>(nv) * 2;

    float acc[TN];
#pragma unroll
    for (int t = 0; t < TN; ++t) acc[t] = 0.0f;

    for (int i = lane; i < nv; i += kLanes) {
        const uint4 b = __ldg(rv + i);
        const float w0 = bf16_to_f32_d(static_cast<uint16_t>(b.x));
        const float w1 = bf16_to_f32_d(static_cast<uint16_t>(b.x >> 16));
        const float w2 = bf16_to_f32_d(static_cast<uint16_t>(b.y));
        const float w3 = bf16_to_f32_d(static_cast<uint16_t>(b.y >> 16));
        const float w4 = bf16_to_f32_d(static_cast<uint16_t>(b.z));
        const float w5 = bf16_to_f32_d(static_cast<uint16_t>(b.z >> 16));
        const float w6 = bf16_to_f32_d(static_cast<uint16_t>(b.w));
        const float w7 = bf16_to_f32_d(static_cast<uint16_t>(b.w >> 16));
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            const int ti = t < n_tok ? t : 0;
            const float4* xt = xv + static_cast<int64_t>(ti) * x_stride4 + static_cast<int64_t>(i) * 2;
            const float4 a0 = __ldg(xt);
            const float4 a1 = __ldg(xt + 1);
            acc[t] = fmaf(a0.x, w0, acc[t]);
            acc[t] = fmaf(a0.y, w1, acc[t]);
            acc[t] = fmaf(a0.z, w2, acc[t]);
            acc[t] = fmaf(a0.w, w3, acc[t]);
            acc[t] = fmaf(a1.x, w4, acc[t]);
            acc[t] = fmaf(a1.y, w5, acc[t]);
            acc[t] = fmaf(a1.z, w6, acc[t]);
            acc[t] = fmaf(a1.w, w7, acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < TN; ++t) {
#pragma unroll
        for (int off = kLanes >> 1; off > 0; off >>= 1) {
            acc[t] += __shfl_down_sync(0xFFFFFFFFu, acc[t], off, kLanes);
        }
        if (lane == 0 && t < n_tok) {
            y[static_cast<int64_t>(t) * n_out + o] = acc[t];
        }
    }
}

template <int TN>
__global__ void __launch_bounds__(128) bf16_f32_split4_batch_kernel(
    const float* __restrict__ x, const uint16_t* __restrict__ w,
    float* __restrict__ y, int nv, int n_out, int n_tok) {
    const int o = static_cast<int>(blockIdx.x);
    if (o >= n_out) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const auto* rv = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(o) * (nv * 8));
    const auto* xv = reinterpret_cast<const float4*>(x);
    const int64_t x_stride4 = static_cast<int64_t>(nv) * 2;

    float acc[TN];
#pragma unroll
    for (int t = 0; t < TN; ++t) acc[t] = 0.0f;

    for (int i = tid; i < nv; i += 128) {
        const uint4 b = __ldg(rv + i);
        const float w0 = bf16_to_f32_d(static_cast<uint16_t>(b.x));
        const float w1 = bf16_to_f32_d(static_cast<uint16_t>(b.x >> 16));
        const float w2 = bf16_to_f32_d(static_cast<uint16_t>(b.y));
        const float w3 = bf16_to_f32_d(static_cast<uint16_t>(b.y >> 16));
        const float w4 = bf16_to_f32_d(static_cast<uint16_t>(b.z));
        const float w5 = bf16_to_f32_d(static_cast<uint16_t>(b.z >> 16));
        const float w6 = bf16_to_f32_d(static_cast<uint16_t>(b.w));
        const float w7 = bf16_to_f32_d(static_cast<uint16_t>(b.w >> 16));
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            const int ti = t < n_tok ? t : 0;
            const float4* xt = xv + static_cast<int64_t>(ti) * x_stride4 + static_cast<int64_t>(i) * 2;
            const float4 a0 = __ldg(xt);
            const float4 a1 = __ldg(xt + 1);
            acc[t] = fmaf(a0.x, w0, acc[t]);
            acc[t] = fmaf(a0.y, w1, acc[t]);
            acc[t] = fmaf(a0.z, w2, acc[t]);
            acc[t] = fmaf(a0.w, w3, acc[t]);
            acc[t] = fmaf(a1.x, w4, acc[t]);
            acc[t] = fmaf(a1.y, w5, acc[t]);
            acc[t] = fmaf(a1.z, w6, acc[t]);
            acc[t] = fmaf(a1.w, w7, acc[t]);
        }
    }

    __shared__ float smem[4][TN];
#pragma unroll
    for (int t = 0; t < TN; ++t) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[t] += __shfl_down_sync(0xFFFFFFFFu, acc[t], off);
        }
        if (lane == 0) smem[warp][t] = acc[t];
    }
    __syncthreads();
    if (tid < n_tok) {
        y[static_cast<int64_t>(tid) * n_out + o] =
            (smem[0][tid] + smem[1][tid]) + (smem[2][tid] + smem[3][tid]);
    }
}

template <int TN>
void launch_bf16_f32_gemv_tn(const float* x, const uint16_t* w, float* y,
                             int nv, int n_out, int n_tok, cudaStream_t cu) {
    if (nv <= 16) {
        const int blocks = (n_out + 31) / 32;
        bf16_f32_subwarp_batch_kernel<8, TN><<<blocks, 256, 0, cu>>>(x, w, y, nv, n_out, n_tok);
    } else if (n_out <= 256) {
        bf16_f32_split4_batch_kernel<TN><<<n_out, 128, 0, cu>>>(x, w, y, nv, n_out, n_tok);
    } else {
        const int blocks = (n_out + 7) / 8;
        bf16_f32_subwarp_batch_kernel<32, TN><<<blocks, 256, 0, cu>>>(x, w, y, nv, n_out, n_tok);
    }
}

void bf16_f32_gemv_batch(const float* x, const uint16_t* w, float* y,
                         int n_in, int n_out, int T, void* stream) {
    if (T <= 0 || n_in <= 0 || n_out <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const int nv = n_in >> 3;
    for (int off = 0; off < T; off += 16) {
        const int nt = (T - off < 16) ? (T - off) : 16;
        const float* xt = x + static_cast<int64_t>(off) * n_in;
        float* yt = y + static_cast<int64_t>(off) * n_out;
        if (nt == 1) launch_bf16_f32_gemv_tn<1>(xt, w, yt, nv, n_out, nt, cu);
        else if (nt == 2) launch_bf16_f32_gemv_tn<2>(xt, w, yt, nv, n_out, nt, cu);
        else if (nt <= 4) launch_bf16_f32_gemv_tn<4>(xt, w, yt, nv, n_out, nt, cu);
        else if (nt <= 8) launch_bf16_f32_gemv_tn<8>(xt, w, yt, nv, n_out, nt, cu);
        else launch_bf16_f32_gemv_tn<16>(xt, w, yt, nv, n_out, nt, cu);
    }
}

}  // namespace moengine::models::inkling2::kernels
