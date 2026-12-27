// src/models/hy4flash/kernels/hy4_kernels.cu - Blackwell sm_120 CUDA kernels for Hy4.1-flash.
#include "models/hy4flash/kernels/hy4_kernels.hpp"
#include "moengine/kernels/doorbell.cuh"
#include "moengine/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace moengine::models::hy4flash::kernels {
namespace {

constexpr int kMlaSplits = 16;

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t b) {
    __nv_bfloat16 h;
    *reinterpret_cast<uint16_t*>(&h) = b;
    return __bfloat162float(h);
}

__device__ __forceinline__ uint16_t f32_to_bf16_dev(float f) {
    __nv_bfloat16 h = __float2bfloat16_rn(f);
    return *reinterpret_cast<uint16_t*>(&h);
}

__device__ __forceinline__ float bf16_round_f32(float f) {
    return bf16_to_f32_dev(f32_to_bf16_dev(f));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma16816_bf16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                              unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.0f;
    if (threadIdx.x < 8) r = smem[threadIdx.x];
    r = warp_sum(r);
    if (threadIdx.x == 0) smem[0] = r;
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ int mrope_plane_for_pair(int p, int sec1, int sec2) {
    const int mod3 = p % 3;
    if (mod3 == 1 && p < sec1 * 3) return 1;
    if (mod3 == 2 && p < sec2 * 3) return 2;
    return 0;
}

__device__ __forceinline__ void apply_interleaved_rope_pair(float x0, float x1, int p, int rope_dim,
                                                            int pos_t, int pos_h, int pos_w,
                                                            double rope_theta, int sec1, int sec2,
                                                            float& y0, float& y1) {
    const int plane = mrope_plane_for_pair(p, sec1, sec2);
    const int pos = (plane == 0) ? pos_t : (plane == 1 ? pos_h : pos_w);
    const double inv_freq = 1.0 / pow(rope_theta, static_cast<double>(2 * p) / static_cast<double>(rope_dim));
    const double angle = static_cast<double>(pos) * inv_freq;
    double sd, cd;
    sincos(angle, &sd, &cd);
    const float c = static_cast<float>(cd);
    const float s = static_cast<float>(sd);
    y0 = x0 * c - x1 * s;
    y1 = x1 * c + x0 * s;
}

// ---- Basic kernels ----

__global__ void rms_norm_bf16w_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                      float* __restrict__ out, int dim, float eps) {
    __shared__ float smem[8];
    const int t = blockIdx.x;
    const float* xr = x + static_cast<size_t>(t) * dim;
    float* orow = out + static_cast<size_t>(t) * dim;

    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        const uint2* w4 = reinterpret_cast<const uint2*>(w);
        float4* orow4 = reinterpret_cast<float4*>(orow);
        float ss = 0.0f;
        for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
            const float4 v = xr4[i];
            ss = fmaf(v.x, v.x, ss);
            ss = fmaf(v.y, v.y, ss);
            ss = fmaf(v.z, v.z, ss);
            ss = fmaf(v.w, v.w, ss);
        }
        const float inv = rsqrtf(block_sum_256(ss, smem) / static_cast<float>(dim) + eps);
        for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
            const float4 v = xr4[i];
            const uint2 wb = w4[i];
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
            float4 o;
            o.x = bf16_round_f32(bf16_round_f32(v.x * inv) * w01.x);
            o.y = bf16_round_f32(bf16_round_f32(v.y * inv) * w01.y);
            o.z = bf16_round_f32(bf16_round_f32(v.z * inv) * w23.x);
            o.w = bf16_round_f32(bf16_round_f32(v.w * inv) * w23.y);
            orow4[i] = o;
        }
        return;
    }

    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum_256(ss, smem) / static_cast<float>(dim) + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        // Exact HYV4FlashRMSNorm order: cast normalized activation to BF16 before multiplying weight.
        const float normed = bf16_round_f32(xr[i] * inv);
        orow[i] = bf16_round_f32(normed * bf16_to_f32_dev(w[i]));
    }
}

__global__ void rms_norm_f32w_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                     float* __restrict__ out, int dim, float eps) {
    __shared__ float smem[8];
    const int t = blockIdx.x;
    const float* xr = x + static_cast<size_t>(t) * dim;
    float* orow = out + static_cast<size_t>(t) * dim;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum_256(ss, smem) / static_cast<float>(dim) + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        orow[i] = xr[i] * inv * w[i];
    }
}

__global__ void embed_replicate_kernel(const uint16_t* __restrict__ table, const int32_t* __restrict__ tokens,
                                       float* __restrict__ streams, int T, int dim, int vocab) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= dim) return;
    const int32_t tok = tokens[t];
    const float v = (tok >= 0 && tok < vocab) ? bf16_to_f32_dev(table[static_cast<size_t>(tok) * dim + d]) : 0.0f;
    float* base = streams + static_cast<size_t>(t) * 4 * dim + d;
    base[0 * dim] = v;
    base[1 * dim] = v;
    base[2 * dim] = v;
    base[3 * dim] = v;
}

__global__ void embed_rows_replicate_kernel(const float* __restrict__ rows, float* __restrict__ streams,
                                            int T, int dim) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= dim) return;
    const float v = rows[static_cast<size_t>(t) * dim + d];
    float* base = streams + static_cast<size_t>(t) * 4 * dim + d;
    base[0 * dim] = v;
    base[1 * dim] = v;
    base[2 * dim] = v;
    base[3 * dim] = v;
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_dev(src[i]);
}

__global__ void add_bias_bf16_kernel(float* __restrict__ x, const uint16_t* __restrict__ bias, int T, int dim) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T && d < dim) x[static_cast<size_t>(t) * dim + d] += bf16_to_f32_dev(bias[d]);
}

__global__ void swiglu_unclamped_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                        float* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void add_f32_kernel(const float* __restrict__ a, const float* __restrict__ b,
                               float* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void moe_combine_f32_kernel(const float* __restrict__ experts_out, const float* __restrict__ weights,
                                       float* __restrict__ out, int T, int K, int dim) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= dim) return;
    float acc = 0.0f;
    const float* wt = weights + static_cast<size_t>(t) * K;
    const float* eb = experts_out + static_cast<size_t>(t) * K * dim + d;
    for (int k = 0; k < K; ++k) {
        acc = fmaf(wt[k], eb[static_cast<size_t>(k) * dim], acc);
    }
    out[static_cast<size_t>(t) * dim + d] = acc;
}

// ---- MLA prep, RoPE, KV cache write ----

__device__ __forceinline__ float ld_global_cv_f32(const float* p) {
    float v;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float4 ld_global_cv_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ld_global_cv_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__global__ void mla_prep_q_kernel(const float* __restrict__ q_b_out, float* __restrict__ q_nope_htd,
                                  float* __restrict__ q_rot_thr, const int32_t* __restrict__ d_mrope_pos,
                                  int T, int pos0, int n_heads, int nope_dim, int rope_dim,
                                  double rope_theta, int sec1, int sec2, int out_total_T, int out_row_off,
                                  const int32_t* __restrict__ d_rope_pos = nullptr) {
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int q_dim = nope_dim + rope_dim;
    const float* src = q_b_out + (static_cast<size_t>(t) * n_heads + h) * q_dim;
    if (idx < nope_dim) {
        // Store transposed [H, out_total_T, nope_dim] so strided-batched GEMM multiplies across all batched tokens once.
        q_nope_htd[(static_cast<size_t>(h) * out_total_T + (out_row_off + t)) * nope_dim + idx] = src[idx];
    } else if (idx < nope_dim + rope_dim / 2) {
        const int p = idx - nope_dim;
        const int rpos0 = d_rope_pos ? *d_rope_pos : pos0;
        const int pos_t = d_mrope_pos ? d_mrope_pos[t * 3 + 0] : (rpos0 + t);
        const int pos_h = d_mrope_pos ? d_mrope_pos[t * 3 + 1] : (rpos0 + t);
        const int pos_w = d_mrope_pos ? d_mrope_pos[t * 3 + 2] : (rpos0 + t);
        float y0, y1;
        apply_interleaved_rope_pair(src[nope_dim + 2 * p], src[nope_dim + 2 * p + 1], p, rope_dim,
                                    pos_t, pos_h, pos_w, rope_theta, sec1, sec2, y0, y1);
        float* dst = q_rot_thr + (static_cast<size_t>(out_row_off + t) * n_heads + h) * rope_dim;
        dst[2 * p] = y0;
        dst[2 * p + 1] = y1;
    }
}

__global__ void mla_prep_kv_write_kernel(const float* __restrict__ kv_a_out, const uint16_t* __restrict__ kv_norm_w,
                                         uint16_t* __restrict__ kv_cache, const int32_t* __restrict__ d_mrope_pos,
                                         int T, int pos0, int ring_size, int kv_lora_rank, int rope_dim,
                                         float rms_eps, double rope_theta, int sec1, int sec2,
                                         const int32_t* __restrict__ d_pos = nullptr,
                                         const int32_t* __restrict__ d_rope_pos = nullptr) {
    __shared__ float smem[8];
    const int t = blockIdx.x;
    if (t >= T) return;
    const int kv_pos0 = d_pos ? *d_pos : pos0;
    const int rpos0 = d_rope_pos ? *d_rope_pos : kv_pos0;
    const int kv_stride = kv_lora_rank + rope_dim;
    const float* src = kv_a_out + static_cast<size_t>(t) * kv_stride;
    const int slot = (ring_size > 0) ? ((kv_pos0 + t) % ring_size) : (kv_pos0 + t);
    uint16_t* dst = kv_cache + static_cast<size_t>(slot) * kv_stride;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < kv_lora_rank; i += blockDim.x) {
        const float v = src[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum_256(ss, smem) / static_cast<float>(kv_lora_rank) + rms_eps);
    for (int i = threadIdx.x; i < kv_lora_rank; i += blockDim.x) {
        const float normed = bf16_round_f32(src[i] * inv);
        dst[i] = f32_to_bf16_dev(normed * bf16_to_f32_dev(kv_norm_w[i]));
    }
    if (threadIdx.x < rope_dim / 2) {
        const int p = threadIdx.x;
        const int pos_t = d_mrope_pos ? d_mrope_pos[t * 3 + 0] : (rpos0 + t);
        const int pos_h = d_mrope_pos ? d_mrope_pos[t * 3 + 1] : (rpos0 + t);
        const int pos_w = d_mrope_pos ? d_mrope_pos[t * 3 + 2] : (rpos0 + t);
        float y0, y1;
        apply_interleaved_rope_pair(src[kv_lora_rank + 2 * p], src[kv_lora_rank + 2 * p + 1], p, rope_dim,
                                    pos_t, pos_h, pos_w, rope_theta, sec1, sec2, y0, y1);
        dst[kv_lora_rank + 2 * p] = f32_to_bf16_dev(y0);
        dst[kv_lora_rank + 2 * p + 1] = f32_to_bf16_dev(y1);
    }
}

__global__ void mla_pack_query_kernel(const float* __restrict__ q_abs_htc, const float* __restrict__ q_rot_thr,
                                      float* __restrict__ query_thk, int T, int n_heads, int kv_lora_rank, int rope_dim) {
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = kv_lora_rank + rope_dim;
    if (d >= total) return;
    float v = 0.0f;
    if (d < kv_lora_rank) {
        v = q_abs_htc[(static_cast<size_t>(h) * T + t) * kv_lora_rank + d];
    } else {
        v = q_rot_thr[(static_cast<size_t>(t) * n_heads + h) * rope_dim + (d - kv_lora_rank)];
    }
    query_thk[(static_cast<size_t>(t) * n_heads + h) * total + d] = v;
}

// ---- Compressed Indexer (IndexPool, 4-token gated pooling) ----

// Processes incoming tokens sequentially per group boundary. For chunk T <= 16384 this runs in microseconds:
// Step 1: normalize all incoming token keys into a contiguous temp buffer (or directly in shared memory for each group).
__global__ void indexpool_norm_tokens_kernel(const float* __restrict__ raw_proj,
                                             const uint16_t* __restrict__ norm_w,
                                             uint16_t* __restrict__ out_bf16,
                                             int T, int idx_dim, float eps) {
    __shared__ float smem[8];
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* src = raw_proj + static_cast<size_t>(t) * idx_dim;
    uint16_t* dst = out_bf16 + static_cast<size_t>(t) * idx_dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < idx_dim; i += blockDim.x) {
        const float v = src[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum_256(ss, smem) / static_cast<float>(idx_dim) + eps);
    for (int i = threadIdx.x; i < idx_dim; i += blockDim.x) {
        const float normed = bf16_round_f32(src[i] * inv);
        dst[i] = f32_to_bf16_dev(normed * bf16_to_f32_dev(norm_w[i]));
    }
}

// One block per completed group g in [first_group, end_group), 128 threads = 1 thread per output dim d in [0, 128).
__global__ void indexpool_pool_groups_kernel(const uint16_t* __restrict__ tail_raw_k,
                                             const int32_t* __restrict__ tail_pos3,
                                             const uint16_t* __restrict__ cur_norm_k,
                                             const int32_t* __restrict__ d_mrope_pos,
                                             const float* __restrict__ w_val,
                                             const float* __restrict__ w_gate,
                                             const float* __restrict__ intra_group_ape,
                                             const float* __restrict__ key_norm_w,
                                             uint16_t* __restrict__ pooled_cache,
                                             int pos0, int T, int first_group,
                                             float rms_eps, double rope_theta, int sec1, int sec2,
                                             const int32_t* __restrict__ d_pos = nullptr,
                                             const int32_t* __restrict__ d_rope_pos = nullptr) {
    constexpr int D = 128;
    __shared__ float x_grp[4][D];
    __shared__ float pooled_s[D];
    __shared__ float red[4];

    const int kv_pos0 = d_pos ? *d_pos : pos0;
    const int rpos0 = d_rope_pos ? *d_rope_pos : kv_pos0;
    const int fg = d_pos ? (kv_pos0 / 4) : first_group;
    const int eg = (kv_pos0 + T) / 4;
    const int g = fg + blockIdx.x;
    const int d = threadIdx.x;
    if (g >= eg || d >= D) return;

    // Gather 4 normalized token keys for positions 4g..4g+3 from either tail_raw_k (pos < kv_pos0) or cur_norm_k (pos >= kv_pos0).
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int p = g * 4 + m;
        const uint16_t h = (p < kv_pos0) ? tail_raw_k[static_cast<size_t>(p & 3) * D + d]
                                         : cur_norm_k[static_cast<size_t>(p - kv_pos0) * D + d];
        x_grp[m][d] = bf16_to_f32_dev(h);
    }
    __syncthreads();

    // Compute values[m, d] = w_val[d, :] . x_grp[m, :] and gates[m, d] = w_gate[d, :] . x_grp[m, :] + ape[m, d].
    const float* wv_row = w_val + static_cast<size_t>(d) * D;
    const float* wg_row = w_gate + static_cast<size_t>(d) * D;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    float gt[4] = {intra_group_ape[0 * D + d], intra_group_ape[1 * D + d],
                   intra_group_ape[2 * D + d], intra_group_ape[3 * D + d]};
    for (int k = 0; k < D; ++k) {
        const float wv = wv_row[k];
        const float wg = wg_row[k];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float xk = x_grp[m][k];
            v[m] = fmaf(wv, xk, v[m]);
            gt[m] = fmaf(wg, xk, gt[m]);
        }
    }
    // Softmax over m = 0..3 for this dimension d.
    const float mx = fmaxf(fmaxf(gt[0], gt[1]), fmaxf(gt[2], gt[3]));
    float e0 = expf(gt[0] - mx), e1 = expf(gt[1] - mx), e2 = expf(gt[2] - mx), e3 = expf(gt[3] - mx);
    const float inv_sum = 1.0f / (e0 + e1 + e2 + e3);
    const float pval = (v[0] * e0 + v[1] * e1 + v[2] * e2 + v[3] * e3) * inv_sum;
    pooled_s[d] = pval;
    __syncthreads();

    // RMSNorm over D=128 with FP32 key_norm_w.
    float ss = warp_sum(pval * pval);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float total_ss = red[0] + red[1] + red[2] + red[3];
    const float inv_rms = rsqrtf(total_ss / static_cast<float>(D) + rms_eps);
    pooled_s[d] = bf16_round_f32(pval * inv_rms * key_norm_w[d]);
    __syncthreads();

    // Write [0..64) unrotated and [64..128) interleaved MRoPE at group's first token position 4g.
    uint16_t* dst = pooled_cache + static_cast<size_t>(g) * D;
    if (d < 64) {
        dst[d] = f32_to_bf16_dev(pooled_s[d]);
    } else if (d < 96) {
        const int p_pair = d - 64;
        const int p0 = g * 4;
        int pt = p0, ph = p0, pw = p0;
        if (p0 < kv_pos0) {
            pt = tail_pos3[(p0 & 3) * 3 + 0];
            ph = tail_pos3[(p0 & 3) * 3 + 1];
            pw = tail_pos3[(p0 & 3) * 3 + 2];
        } else if (d_mrope_pos) {
            const int lt = p0 - kv_pos0;
            pt = d_mrope_pos[lt * 3 + 0];
            ph = d_mrope_pos[lt * 3 + 1];
            pw = d_mrope_pos[lt * 3 + 2];
        } else if (d_rope_pos) {
            const int lt = p0 - kv_pos0;
            pt = ph = pw = rpos0 + lt;
        }
        float y0, y1;
        apply_interleaved_rope_pair(pooled_s[64 + 2 * p_pair], pooled_s[64 + 2 * p_pair + 1],
                                    p_pair, 64, pt, ph, pw, rope_theta, sec1, sec2, y0, y1);
        dst[64 + 2 * p_pair] = f32_to_bf16_dev(y0);
        dst[64 + 2 * p_pair + 1] = f32_to_bf16_dev(y1);
    }
}

__global__ void indexpool_save_tail_kernel(const uint16_t* __restrict__ cur_norm_k,
                                           const int32_t* __restrict__ d_mrope_pos,
                                           uint16_t* __restrict__ tail_raw_k,
                                           int32_t* __restrict__ tail_pos3,
                                           int pos0, int T,
                                           const int32_t* __restrict__ d_pos = nullptr,
                                           const int32_t* __restrict__ d_rope_pos = nullptr) {
    const int kv_pos0 = d_pos ? *d_pos : pos0;
    const int rpos0 = d_rope_pos ? *d_rope_pos : kv_pos0;
    const int end_pos = kv_pos0 + T;
    const int rem_start = (end_pos / 4) * 4;
    const int d = threadIdx.x;
    for (int p = rem_start; p < end_pos; ++p) {
        if (p < kv_pos0) continue;  // already in tail_raw_k
        const int lt = p - kv_pos0;
        if (d < 128) tail_raw_k[static_cast<size_t>(p & 3) * 128 + d] = cur_norm_k[static_cast<size_t>(lt) * 128 + d];
        if (d == 0) {
            const int rp = rpos0 + lt;
            tail_pos3[(p & 3) * 3 + 0] = d_mrope_pos ? d_mrope_pos[lt * 3 + 0] : rp;
            tail_pos3[(p & 3) * 3 + 1] = d_mrope_pos ? d_mrope_pos[lt * 3 + 1] : rp;
            tail_pos3[(p & 3) * 3 + 2] = d_mrope_pos ? d_mrope_pos[lt * 3 + 2] : rp;
        }
    }
}

__global__ void indexpool_prep_query_kernel(float* __restrict__ idx_q, float* __restrict__ head_weights,
                                            const int32_t* __restrict__ d_mrope_pos,
                                            int T, int pos0, int n_idx_heads, int idx_dim, int rope_dim,
                                            double rope_theta, int sec1, int sec2, float hw_scale,
                                            const int32_t* __restrict__ d_rope_pos = nullptr) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int p = threadIdx.x;
    if (t >= T || h >= n_idx_heads) return;
    if (p == 0) {
        head_weights[static_cast<size_t>(t) * n_idx_heads + h] *= hw_scale;
    }
    if (p < rope_dim / 2) {
        const int nope = idx_dim - rope_dim;
        float* qh = idx_q + (static_cast<size_t>(t) * n_idx_heads + h) * idx_dim + nope;
        const int rpos0 = d_rope_pos ? *d_rope_pos : pos0;
        const int pos_t = d_mrope_pos ? d_mrope_pos[t * 3 + 0] : (rpos0 + t);
        const int pos_h = d_mrope_pos ? d_mrope_pos[t * 3 + 1] : (rpos0 + t);
        const int pos_w = d_mrope_pos ? d_mrope_pos[t * 3 + 2] : (rpos0 + t);
        float y0, y1;
        apply_interleaved_rope_pair(qh[2 * p], qh[2 * p + 1], p, rope_dim,
                                    pos_t, pos_h, pos_w, rope_theta, sec1, sec2, y0, y1);
        qh[2 * p] = y0;
        qh[2 * p + 1] = y1;
    }
}

__global__ void indexpool_dense_causal_kernel(int32_t* __restrict__ topk_indices, int32_t* __restrict__ topk_counts,
                                              int T, int pos0, int index_topk,
                                              const int32_t* __restrict__ d_pos = nullptr) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int kv_pos0 = d_pos ? *d_pos : pos0;
    const int cnt = kv_pos0 + t + 1;
    if (threadIdx.x == 0) topk_counts[t] = cnt;
    int32_t* row = topk_indices + static_cast<size_t>(t) * index_topk;
    for (int i = threadIdx.x; i < index_topk; i += blockDim.x) {
        row[i] = (i < cnt) ? i : -1;
    }
}

// One warp per (t, g) computes weighted ReLU dot across 16 heads x 128 dims.
__global__ void indexpool_score_groups_kernel(const float* __restrict__ idx_q, const float* __restrict__ head_weights,
                                              const uint16_t* __restrict__ pooled_k, float* __restrict__ scores,
                                              int T, int pos0, int max_groups, int n_idx_heads, int idx_dim,
                                              const int32_t* __restrict__ d_pos = nullptr) {
    const int t = blockIdx.y;
    const int g = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x & 31;
    if (t >= T || g >= max_groups) return;
    const int kv_pos0 = d_pos ? *d_pos : pos0;
    const int own_group = (kv_pos0 + t) / 4;
    if (g >= own_group) {
        if (lane == 0) scores[static_cast<size_t>(t) * max_groups + g] = -INFINITY;
        return;
    }
    const uint16_t* kp = pooled_k + static_cast<size_t>(g) * idx_dim;
    // Load key[0..128) in 4 floats per lane (32 * 4 = 128).
    float kv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) kv[j] = bf16_to_f32_dev(kp[lane * 4 + j]);

    float total = 0.0f;
    const float* qt = idx_q + static_cast<size_t>(t) * n_idx_heads * idx_dim;
    const float* wt = head_weights + static_cast<size_t>(t) * n_idx_heads;
    for (int h = 0; h < n_idx_heads; ++h) {
        const float* qh = qt + static_cast<size_t>(h) * idx_dim;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dot = fmaf(qh[lane * 4 + j], kv[j], dot);
        dot = warp_sum(dot);
        if (lane == 0 && dot > 0.0f) total = fmaf(wt[h], dot, total);
    }
    if (lane == 0) scores[static_cast<size_t>(t) * max_groups + g] = total;
}

// Deterministic top-K group selector (K <= 511) per query t: binary-search threshold on IEEE-754 float scores +
// lowest-index tie break, compacting chosen groups in ascending order and expanding to token indices.
__global__ void indexpool_select_topk_kernel(const float* __restrict__ scores, int32_t* __restrict__ topk_indices,
                                             int32_t* __restrict__ topk_counts,
                                             int T, int pos0, int max_groups, int group_topk, int index_topk,
                                             const int32_t* __restrict__ d_pos = nullptr) {
    __shared__ int32_t s_chosen[512];
    __shared__ int s_count;
    __shared__ uint32_t s_lo, s_hi;

    const int t = blockIdx.x;
    if (t >= T) return;
    const int kv_pos0 = d_pos ? *d_pos : pos0;
    const int pos = kv_pos0 + t;
    int32_t* out = topk_indices + static_cast<size_t>(t) * index_topk;

    if (pos < index_topk) {
        const int cnt = pos + 1;
        if (threadIdx.x == 0) topk_counts[t] = cnt;
        for (int i = threadIdx.x; i < index_topk; i += blockDim.x) out[i] = (i < cnt) ? i : -1;
        return;
    }

    const int own_group = pos / 4;
    const int recall = min(group_topk - 1, own_group);
    const float* sc = scores + static_cast<size_t>(t) * max_groups;

    // Map float to sortable uint32 preserving order (positive scores -> higher key).
    auto f2u = [](float v) -> uint32_t {
        uint32_t u = __float_as_uint(v);
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };

    if (threadIdx.x == 0) {
        s_lo = 0u;
        s_hi = 0xffffffffu;
    }
    __syncthreads();

    // 32-step binary search over ordered uint32 float space finds exact k-th largest score in O(32 * own_group / 256).
    for (int iter = 0; iter < 32; ++iter) {
        const uint32_t mid = s_lo + ((s_hi - s_lo) >> 1);
        int local_gt = 0;
        for (int g = threadIdx.x; g < own_group; g += blockDim.x) {
            if (f2u(sc[g]) > mid) ++local_gt;
        }
        // Warp + block sum
        for (int m = 16; m > 0; m >>= 1) local_gt += __shfl_xor_sync(0xffffffffu, local_gt, m);
        __shared__ int warp_cnt[8];
        if ((threadIdx.x & 31) == 0) warp_cnt[threadIdx.x >> 5] = local_gt;
        __syncthreads();
        if (threadIdx.x == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += warp_cnt[w];
            if (tot >= recall) s_lo = mid + 1u;
            else s_hi = mid;
        }
        __syncthreads();
    }
    const uint32_t kth_u = s_lo;

    // Count strictly above kth_u so we know how many ties == kth_u to admit (lowest g first).
    int local_above = 0;
    for (int g = threadIdx.x; g < own_group; g += blockDim.x) {
        if (f2u(sc[g]) > kth_u) ++local_above;
    }
    for (int m = 16; m > 0; m >>= 1) local_above += __shfl_xor_sync(0xffffffffu, local_above, m);
    __shared__ int warp_above[8];
    if ((threadIdx.x & 31) == 0) warp_above[threadIdx.x >> 5] = local_above;
    __syncthreads();

    if (threadIdx.x == 0) {
        int above = 0;
        for (int w = 0; w < 8; ++w) above += warp_above[w];
        int ties_left = recall - above;
        int out_n = 0;
        for (int g = 0; g < own_group && out_n < recall; ++g) {
            const uint32_t u = f2u(sc[g]);
            if (u > kth_u) {
                s_chosen[out_n++] = g;
            } else if (u == kth_u && ties_left > 0) {
                s_chosen[out_n++] = g;
                --ties_left;
            }
        }
        s_count = out_n;
    }
    __syncthreads();

    const int n_grp = s_count;
    const int own_start = own_group * 4;
    const int own_len = pos - own_start + 1;
    const int total_tok = n_grp * 4 + own_len;
    if (threadIdx.x == 0) topk_counts[t] = total_tok;

    for (int i = threadIdx.x; i < index_topk; i += blockDim.x) {
        if (i < n_grp * 4) {
            out[i] = s_chosen[i >> 2] * 4 + (i & 3);
        } else if (i < total_tok) {
            out[i] = own_start + (i - n_grp * 4);
        } else {
            out[i] = -1;
        }
    }
}

// ---- Absorbed MLA Attention with Learnable Sinks ----
// Blackwell sm_120 Tensor Core BF16->FP32 FlashAttention for prompt prefill (kv_lora_rank=512, rope_dim=64,
// n_heads % 32 == 0). Exploits MLA head-sharing: all 32 heads in a CTA share the exact same KV rows for token `t`,
// and absorbed MLA reuses K[:, 0:512] as V (zero separate V load or V shared memory). Uses exact FP32 online softmax
// seeded with learnable sinks and exact `expf` (no fast-math / no FP16 clamping).
struct MlaTcSmem {
    alignas(16) uint16_t q[32][584];   // 32 heads x 576 BF16 (+8 bank-conflict padding) = 37,376 B
    alignas(16) uint16_t kv[32][584];  // 32 keys  x 576 BF16 (first 512 cols = V)       = 37,376 B
    alignas(16) float s[32][33];       // 32 x 32 FP32 scores (+1 padding)               =  4,224 B
    alignas(16) uint16_t p[32][40];    // 32 x 32 BF16 softmax probs (+8 padding)        =  2,560 B
    alignas(16) float alpha[32];       // per-head online softmax rescale                =    128 B
    alignas(16) float inv_l[32];       // per-head 1 / l_sum                             =    128 B
};

__global__ void __launch_bounds__(256, 1)
    mla_attend_tc_kernel(const float* __restrict__ query_thk,
                         const uint16_t* __restrict__ kv_cache,
                         const float* __restrict__ sinks_f32,
                         const int32_t* __restrict__ topk_indices,
                         const int32_t* __restrict__ topk_counts,
                         float* __restrict__ out_htc,
                         int T, int pos0, int window_size, int ring_size, int n_heads,
                         int topk_stride, float scale, int out_total_T, int out_row_off) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    MlaTcSmem& sm = *reinterpret_cast<MlaTcSmem*>(smem_raw);

    const int t = static_cast<int>(blockIdx.x);
    const int head_base = static_cast<int>(blockIdx.y) * 32;
    if (t >= T || head_base >= n_heads) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int wy = warp >> 2;    // 0..1 (16 heads each)
    const int wx = warp & 3;     // 0..3 (8 keys in QK^T; 128 output dims in PV)
    const int g = lane >> 2;     // 0..7
    const int tq = lane & 3;     // 0..3

    constexpr int kTotalK = 576;
    constexpr int kLora = 512;
    const bool is_sparse = (topk_indices != nullptr);
    const int pos = pos0 + t;
    const int win_start = is_sparse ? 0 : max(0, pos - window_size + 1);
    const int n_keys = is_sparse ? topk_counts[t] : (pos - win_start + 1);
    const int32_t* idx_row = is_sparse ? (topk_indices + static_cast<size_t>(t) * topk_stride) : nullptr;

    // Load Q[32, 576] FP32 -> BF16 into shared memory once per block.
    for (int idx = tid; idx < 32 * (kTotalK / 4); idx += 256) {
        const int r = idx / (kTotalK / 4);
        const int c = (idx - r * (kTotalK / 4)) * 4;
        const float4 v = *reinterpret_cast<const float4*>(
            query_thk + (static_cast<size_t>(t) * n_heads + (head_base + r)) * kTotalK + c);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        *reinterpret_cast<__nv_bfloat162*>(&sm.q[r][c]) = b0;
        *reinterpret_cast<__nv_bfloat162*>(&sm.q[r][c + 2]) = b1;
    }

    // Per-warp online softmax state: 8 warps x 4 rows = 32 heads, seeded with learnable sinks.
    float m_row[4], l_row[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        m_row[r] = sinks_f32[head_base + warp * 4 + r];
        l_row[r] = 1.0f;
    }

    // Per-warp FP32 output accumulator: 16 heads x 128 dims (16 m16n8 tiles = 64 floats/thread).
    float o[16][4];
#pragma unroll
    for (int nn = 0; nn < 16; ++nn) {
        o[nn][0] = 0.0f;
        o[nn][1] = 0.0f;
        o[nn][2] = 0.0f;
        o[nn][3] = 0.0f;
    }

    const int n_tiles = (n_keys + 31) >> 5;
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int ki0 = ti << 5;

        // 1. Load KV tile [32, 576] BF16 (2,304 uint4 loads = 9 per thread).
        for (int idx = tid; idx < 32 * (kTotalK / 8); idx += 256) {
            const int r = idx / (kTotalK / 8);
            const int c8 = (idx - r * (kTotalK / 8)) * 8;
            const int ki = ki0 + r;
            uint4 w = make_uint4(0u, 0u, 0u, 0u);
            if (ki < n_keys) {
                int slot = -1;
                if (is_sparse) {
                    slot = idx_row[ki];
                } else {
                    slot = (win_start + ki) % ring_size;
                }
                if (slot >= 0) {
                    w = *reinterpret_cast<const uint4*>(kv_cache + static_cast<size_t>(slot) * kTotalK + c8);
                }
            }
            *reinterpret_cast<uint4*>(&sm.kv[r][c8]) = w;
        }
        __syncthreads();

        // 2. S = Q K^T: each (wy, wx) warp computes 16 heads x 8 keys over full K=576 (36 BF16->FP32 MMAs).
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int q_r = wy * 16 + (lane & 15);
        const int q_c_off = (lane >> 4) * 8;
        const int k_r = wx * 8 + (lane & 7);
        const int k_c_off = ((lane >> 3) & 1) * 8;
#pragma unroll
        for (int k = 0; k < kTotalK; k += 16) {
            unsigned a0, a1, a2, a3, b0, b1;
            ldsm_x4(a0, a1, a2, a3, &sm.q[q_r][k + q_c_off]);
            ldsm_x2(b0, b1, &sm.kv[k_r][k + k_c_off]);
            mma16816_bf16(s, a0, a1, a2, a3, b0, b1);
        }
        const int s_ra = wy * 16 + g;
        const int s_rb = s_ra + 8;
        const int s_col = wx * 8 + tq * 2;
        sm.s[s_ra][s_col] = s[0];
        sm.s[s_ra][s_col + 1] = s[1];
        sm.s[s_rb][s_col] = s[2];
        sm.s[s_rb][s_col + 1] = s[3];
        __syncthreads();

        // 3. Exact FP32 online softmax: each warp handles 4 rows x 32 keys (1 lane per key).
        const int ki_lane = ki0 + lane;
        const bool valid_lane = (ki_lane < n_keys) && (!is_sparse || idx_row[ki_lane] >= 0);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = warp * 4 + r;
            const float sc = valid_lane ? (sm.s[row][lane] * scale) : -INFINITY;
            const float tmax = warp_max(sc);
            const float m_new = fmaxf(m_row[r], tmax);
            const float alpha = expf(m_row[r] - m_new);
            const float pv = valid_lane ? expf(sc - m_new) : 0.0f;
            const float tsum = warp_sum(pv);
            l_row[r] = l_row[r] * alpha + tsum;
            m_row[r] = m_new;
            sm.p[row][lane] = f32_to_bf16_dev(pv);
            if (lane == 0) sm.alpha[row] = alpha;
        }
        __syncthreads();

        // 4. O = O * alpha + P V: rescale warp's 16x128 accumulator and run 2 x 16 BF16->FP32 MMAs.
        const float alpha_a = sm.alpha[s_ra];
        const float alpha_b = sm.alpha[s_rb];
#pragma unroll
        for (int nn = 0; nn < 16; ++nn) {
            o[nn][0] *= alpha_a;
            o[nn][1] *= alpha_a;
            o[nn][2] *= alpha_b;
            o[nn][3] *= alpha_b;
        }
        const int d_base = wx * 128;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            unsigned pa0, pa1, pa2, pa3;
            ldsm_x4(pa0, pa1, pa2, pa3, &sm.p[q_r][kk + q_c_off]);
#pragma unroll
            for (int nn = 0; nn < 16; nn += 2) {
                unsigned b0, b1, b2, b3;
                ldsm_x4_t(b0, b1, b2, b3, &sm.kv[kk + (lane & 15)][d_base + nn * 8 + q_c_off]);
                mma16816_bf16(o[nn], pa0, pa1, pa2, pa3, b0, b1);
                mma16816_bf16(o[nn + 1], pa0, pa1, pa2, pa3, b2, b3);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (lane == 0) sm.inv_l[warp * 4 + r] = 1.0f / l_row[r];
    }
    __syncthreads();

    const int ra = wy * 16 + g;
    const int rb = ra + 8;
    const float inv_a = sm.inv_l[ra];
    const float inv_b = sm.inv_l[rb];
    const int d_base = wx * 128;
    float* dst_a = out_htc + (static_cast<size_t>(head_base + ra) * out_total_T + (out_row_off + t)) * kLora;
    float* dst_b = out_htc + (static_cast<size_t>(head_base + rb) * out_total_T + (out_row_off + t)) * kLora;
#pragma unroll
    for (int nn = 0; nn < 16; ++nn) {
        const int col = d_base + nn * 8 + tq * 2;
        *reinterpret_cast<float2*>(dst_a + col) = make_float2(o[nn][0] * inv_a, o[nn][1] * inv_a);
        *reinterpret_cast<float2*>(dst_b + col) = make_float2(o[nn][2] * inv_b, o[nn][3] * inv_b);
    }
}

bool launch_mla_attend_tc(const float* query_thk, const uint16_t* kv_cache, const float* sinks_f32,
                          const int32_t* topk_indices, const int32_t* topk_counts, float* out_htc,
                          int T, int pos0, int window_size, int ring_size, int n_heads, int topk_stride,
                          float scale, int tot_T, int out_row_off, cudaStream_t cu) {
    static std::atomic<int> smem_state[64];  // 0 = untried, 1 = ok, -1 = unsupported
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    int st = smem_state[dev].load(std::memory_order_acquire);
    if (st == 0) {
        const cudaError_t err = cudaFuncSetAttribute(mla_attend_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                     static_cast<int>(sizeof(MlaTcSmem)));
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            moengine::log::warn("moengine hy4flash",
                                "mla_attend_tc_kernel shared-memory opt-in failed (%zu bytes); falling back to warp kernel",
                                sizeof(MlaTcSmem));
            smem_state[dev].store(-1, std::memory_order_release);
            return false;
        }
        smem_state[dev].store(1, std::memory_order_release);
    } else if (st < 0) {
        return false;
    }
    dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(n_heads / 32));
    mla_attend_tc_kernel<<<grid, 256, sizeof(MlaTcSmem), cu>>>(
        query_thk, kv_cache, sinks_f32, topk_indices, topk_counts, out_htc,
        T, pos0, window_size, ring_size, n_heads, topk_stride, scale, tot_T, out_row_off);
    return true;
}

// Prompt attention fallback (used when n_heads is not a multiple of 32): one warp per (t, head), grouped 8 heads of
// the same token per 256-thread block.
__global__ void mla_attend_warp_kernel(const float* __restrict__ query_thk,
                                       const uint16_t* __restrict__ kv_cache,
                                       const float* __restrict__ sinks_f32,
                                       const int32_t* __restrict__ topk_indices,
                                       const int32_t* __restrict__ topk_counts,
                                       float* __restrict__ out_htc,
                                       int T, int pos0, int window_size, int ring_size, int n_heads,
                                       int kv_lora_rank, int rope_dim, int topk_stride, float scale,
                                       int out_total_T, int out_row_off) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int t = warp / n_heads;
    const int h = warp - t * n_heads;
    if (t >= T || h >= n_heads) return;

    const int total_k = kv_lora_rank + rope_dim;  // 576
    const bool is_sparse = (topk_indices != nullptr);
    const int pos = pos0 + t;
    const int win_start = is_sparse ? 0 : max(0, pos - window_size + 1);
    const int n_keys = is_sparse ? topk_counts[t] : (pos - win_start + 1);
    const int32_t* idx_row = is_sparse ? (topk_indices + static_cast<size_t>(t) * topk_stride) : nullptr;

    const float* q_ptr = query_thk + (static_cast<size_t>(t) * n_heads + h) * total_k;
    float q0[8], q1[8], q2[2];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        q0[g] = q_ptr[g * 32 + lane];
        q1[g] = q_ptr[g * 32 + lane + 256];
    }
    q2[0] = q_ptr[512 + lane];
    q2[1] = q_ptr[512 + 32 + lane];

    float m_max = sinks_f32[h];
    float l_sum = 1.0f;
    float acc0[8], acc1[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        acc0[g] = 0.0f;
        acc1[g] = 0.0f;
    }

    int swa_slot = is_sparse ? 0 : (win_start % ring_size);
    for (int ki = 0; ki < n_keys; ++ki) {
        int slot;
        if (is_sparse) {
            const int key_pos = idx_row[ki];
            if (key_pos < 0) continue;
            slot = key_pos;
        } else {
            slot = swa_slot;
            if (++swa_slot == ring_size) swa_slot = 0;
        }
        const uint16_t* kptr = kv_cache + static_cast<size_t>(slot) * total_k;
        float k0v[8], k1v[8], k2v[2];
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            k0v[g] = bf16_to_f32_dev(kptr[g * 32 + lane]);
            k1v[g] = bf16_to_f32_dev(kptr[g * 32 + lane + 256]);
        }
        k2v[0] = bf16_to_f32_dev(kptr[512 + lane]);
        k2v[1] = bf16_to_f32_dev(kptr[512 + 32 + lane]);

        // First reduction: the 256-thread kernel's warp_sum XOR tree for each of its 8 warps.
        float warp_sums[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            float partial = k0v[g] * q0[g] + k1v[g] * q1[g];
            if (g < 2) partial = fmaf(k2v[g], q2[g], partial);
            float w = partial;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) w += __shfl_xor_sync(0xffffffffu, w, m);
            warp_sums[g] = w;
        }
        // Second reduction: old warp 0's warp_sum over the 8 warp sums (lanes 0..7, zeros elsewhere).
        float r = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) r += __shfl_xor_sync(0xffffffffu, r, m);
        const float score = r * scale;

        // Every old thread computed the same softmax scalars; compute them once on lane 0 (identical bits) and
        // broadcast alpha/p (and the final 1/l at the end) with a shuffle.
        float alpha = 0.0f, p = 0.0f;
        if (lane == 0) {
            const float m_new = fmaxf(m_max, score);
            alpha = expf(m_max - m_new);
            p = expf(score - m_new);
            l_sum = l_sum * alpha + p;
            m_max = m_new;
        }
        alpha = __shfl_sync(0xffffffffu, alpha, 0);
        p = __shfl_sync(0xffffffffu, p, 0);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            acc0[g] = fmaf(p, k0v[g], acc0[g] * alpha);
            acc1[g] = fmaf(p, k1v[g], acc1[g] * alpha);
        }
    }

    const float inv_l = __shfl_sync(0xffffffffu, 1.0f / l_sum, 0);
    float* dst = out_htc + (static_cast<size_t>(h) * out_total_T + (out_row_off + t)) * kv_lora_rank;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        dst[g * 32 + lane] = acc0[g] * inv_l;
        dst[g * 32 + lane + 256] = acc1[g] * inv_l;
    }
}

// Fast zero-barrier 32-thread warp-per-head decode attention for Hy4 MLA geometry (kv_lora_rank=512, rope_dim=64).
// Uses 3 coalesced vector loads per key (2x uint4 = 16 BF16 latent + 1x uint32 = 2 BF16 rope) and pure warp_sum.
__device__ __forceinline__ void unpack_u4_bf16(uint4 w, float (&out)[8]) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

__global__ void mla_attend_single_warp512_kernel(const float* __restrict__ query_thk,
                                                 const uint16_t* __restrict__ kv_cache,
                                                 const float* __restrict__ sinks_f32,
                                                 const int32_t* __restrict__ topk_indices,
                                                 const int32_t* __restrict__ topk_counts,
                                                 float* __restrict__ out_htc,
                                                 int T, int pos0, int window_size, int ring_size, int n_heads,
                                                 int topk_stride, float scale, int out_total_T, int out_row_off,
                                                 const int32_t* __restrict__ d_pos = nullptr) {
    constexpr int kLora = 512;
    constexpr int kTotalK = 576;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= T || h >= n_heads) return;

    const bool is_sparse = (topk_indices != nullptr);
    const int kv_pos0 = d_pos ? *d_pos : pos0;
    const int pos = kv_pos0 + t;
    const int win_start = is_sparse ? 0 : max(0, pos - window_size + 1);
    const int n_keys = is_sparse ? topk_counts[t] : (pos - win_start + 1);
    const int32_t* idx_row = is_sparse ? (topk_indices + static_cast<size_t>(t) * topk_stride) : nullptr;

    const float* q_ptr = query_thk + (static_cast<size_t>(t) * n_heads + h) * kTotalK;
    const float4 qa0 = *reinterpret_cast<const float4*>(q_ptr + lane * 8);
    const float4 qa1 = *reinterpret_cast<const float4*>(q_ptr + lane * 8 + 4);
    const float4 qb0 = *reinterpret_cast<const float4*>(q_ptr + 256 + lane * 8);
    const float4 qb1 = *reinterpret_cast<const float4*>(q_ptr + 256 + lane * 8 + 4);
    const float2 qr = *reinterpret_cast<const float2*>(q_ptr + 512 + lane * 2);
    const float q0[8] = {qa0.x, qa0.y, qa0.z, qa0.w, qa1.x, qa1.y, qa1.z, qa1.w};
    const float q1[8] = {qb0.x, qb0.y, qb0.z, qb0.w, qb1.x, qb1.y, qb1.z, qb1.w};

    float m_max = sinks_f32[h];
    float l_sum = 1.0f;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int swa_slot = is_sparse ? 0 : (win_start % ring_size);
    for (int ki = 0; ki < n_keys; ++ki) {
        int slot;
        if (is_sparse) {
            slot = idx_row[ki];
            if (slot < 0) continue;
        } else {
            slot = swa_slot;
            if (++swa_slot == ring_size) swa_slot = 0;
        }
        const uint16_t* kptr = kv_cache + static_cast<size_t>(slot) * kTotalK;
        float k0[8], k1[8];
        unpack_u4_bf16(*reinterpret_cast<const uint4*>(kptr + lane * 8), k0);
        unpack_u4_bf16(*reinterpret_cast<const uint4*>(kptr + 256 + lane * 8), k1);
        const float2 kr = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kptr + 512 + lane * 2));

        float dot = fmaf(kr.x, qr.x, kr.y * qr.y);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dot = fmaf(k0[j], q0[j], dot);
            dot = fmaf(k1[j], q1[j], dot);
        }
        const float score = warp_sum(dot) * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = expf(m_max - m_new);
        const float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc0[j] = fmaf(p, k0[j], acc0[j] * alpha);
            acc1[j] = fmaf(p, k1[j], acc1[j] * alpha);
        }
    }

    const float inv_l = 1.0f / l_sum;
    float* dst = out_htc + (static_cast<size_t>(h) * out_total_T + (out_row_off + t)) * kLora;
    *reinterpret_cast<float4*>(dst + lane * 8) =
        make_float4(acc0[0] * inv_l, acc0[1] * inv_l, acc0[2] * inv_l, acc0[3] * inv_l);
    *reinterpret_cast<float4*>(dst + lane * 8 + 4) =
        make_float4(acc0[4] * inv_l, acc0[5] * inv_l, acc0[6] * inv_l, acc0[7] * inv_l);
    *reinterpret_cast<float4*>(dst + 256 + lane * 8) =
        make_float4(acc1[0] * inv_l, acc1[1] * inv_l, acc1[2] * inv_l, acc1[3] * inv_l);
    *reinterpret_cast<float4*>(dst + 256 + lane * 8 + 4) =
        make_float4(acc1[4] * inv_l, acc1[5] * inv_l, acc1[6] * inv_l, acc1[7] * inv_l);
}

__global__ void mla_attend_splitk_warp512_kernel(const float* __restrict__ query_thk,
                                                 const uint16_t* __restrict__ kv_cache,
                                                 const int32_t* __restrict__ topk_indices,
                                                 const int32_t* __restrict__ topk_counts,
                                                 float* __restrict__ scratch,
                                                 int T, int pos0, int window_size, int ring_size, int n_heads,
                                                 int topk_stride, float scale,
                                                 const int32_t* __restrict__ d_pos = nullptr) {
    constexpr int kLora = 512;
    constexpr int kTotalK = 576;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    const int lane = threadIdx.x;
    if (t >= T || h >= n_heads) return;

    const bool is_sparse = (topk_indices != nullptr);
    const int kv_pos0 = d_pos ? *d_pos : pos0;
    const int pos = kv_pos0 + t;
    const int win_start = is_sparse ? 0 : max(0, pos - window_size + 1);
    const int n_keys = is_sparse ? topk_counts[t] : (pos - win_start + 1);
    const int32_t* idx_row = is_sparse ? (topk_indices + static_cast<size_t>(t) * topk_stride) : nullptr;

    const int chunk = (n_keys + kMlaSplits - 1) / kMlaSplits;
    const int k_beg = sp * chunk;
    const int k_end = min(n_keys, k_beg + chunk);

    const size_t entry_stride = static_cast<size_t>(kLora + 2);
    float* out_p = scratch + (static_cast<size_t>(t * n_heads + h) * kMlaSplits + sp) * entry_stride;

    if (k_beg >= k_end) {
        if (lane == 0) {
            out_p[0] = -INFINITY;
            out_p[1] = 0.0f;
        }
        return;
    }

    const float* q_ptr = query_thk + (static_cast<size_t>(t) * n_heads + h) * kTotalK;
    const float4 qa0 = *reinterpret_cast<const float4*>(q_ptr + lane * 8);
    const float4 qa1 = *reinterpret_cast<const float4*>(q_ptr + lane * 8 + 4);
    const float4 qb0 = *reinterpret_cast<const float4*>(q_ptr + 256 + lane * 8);
    const float4 qb1 = *reinterpret_cast<const float4*>(q_ptr + 256 + lane * 8 + 4);
    const float2 qr = *reinterpret_cast<const float2*>(q_ptr + 512 + lane * 2);
    const float q0[8] = {qa0.x, qa0.y, qa0.z, qa0.w, qa1.x, qa1.y, qa1.z, qa1.w};
    const float q1[8] = {qb0.x, qb0.y, qb0.z, qb0.w, qb1.x, qb1.y, qb1.z, qb1.w};

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int swa_slot = is_sparse ? 0 : ((win_start + k_beg) % ring_size);
    for (int ki = k_beg; ki < k_end; ++ki) {
        int slot;
        if (is_sparse) {
            slot = idx_row[ki];
            if (slot < 0) continue;
        } else {
            slot = swa_slot;
            if (++swa_slot == ring_size) swa_slot = 0;
        }
        const uint16_t* kptr = kv_cache + static_cast<size_t>(slot) * kTotalK;
        float k0[8], k1[8];
        unpack_u4_bf16(*reinterpret_cast<const uint4*>(kptr + lane * 8), k0);
        unpack_u4_bf16(*reinterpret_cast<const uint4*>(kptr + 256 + lane * 8), k1);
        const float2 kr = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kptr + 512 + lane * 2));

        float dot = fmaf(kr.x, qr.x, kr.y * qr.y);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dot = fmaf(k0[j], q0[j], dot);
            dot = fmaf(k1[j], q1[j], dot);
        }
        const float score = warp_sum(dot) * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc0[j] = fmaf(p, k0[j], acc0[j] * alpha);
            acc1[j] = fmaf(p, k1[j], acc1[j] * alpha);
        }
    }

    if (lane == 0) {
        out_p[0] = m_max;
        out_p[1] = l_sum;
    }
    float* acc_dst = out_p + 2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<float2*>(acc_dst + lane * 8 + j * 2) = make_float2(acc0[j * 2], acc0[j * 2 + 1]);
        *reinterpret_cast<float2*>(acc_dst + 256 + lane * 8 + j * 2) = make_float2(acc1[j * 2], acc1[j * 2 + 1]);
    }
}

// Single-block-per-(t, h) kernel for short sequences / decode (and Split-K kernel for long decode).
// 256 threads = 8 warps. Each thread owns 2 output dims (d0 = tid, d1 = tid + 256) for kv_lora_rank = 512.
__global__ void mla_attend_single_kernel(const float* __restrict__ query_thk,
                                         const uint16_t* __restrict__ kv_cache,
                                         const float* __restrict__ sinks_f32,
                                         const int32_t* __restrict__ topk_indices,
                                         const int32_t* __restrict__ topk_counts,
                                         float* __restrict__ out_htc,
                                         int T, int pos0, int window_size, int ring_size, int n_heads,
                                         int kv_lora_rank, int rope_dim, int topk_stride, float scale,
                                         int out_total_T, int out_row_off,
                                         const int32_t* __restrict__ d_pos = nullptr) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int total_k = kv_lora_rank + rope_dim;  // 576
    if (t >= T || h >= n_heads) return;

    const bool is_sparse = (topk_indices != nullptr);
    const int kv_pos0 = d_pos ? *d_pos : pos0;
    const int pos = kv_pos0 + t;
    const int win_start = is_sparse ? 0 : max(0, pos - window_size + 1);
    const int n_keys = is_sparse ? topk_counts[t] : (pos - win_start + 1);
    const int32_t* idx_row = is_sparse ? (topk_indices + static_cast<size_t>(t) * topk_stride) : nullptr;

    __shared__ float s_q[576];
    __shared__ float s_red[8];
    const float* q_ptr = query_thk + (static_cast<size_t>(t) * n_heads + h) * total_k;
    for (int i = tid; i < total_k; i += blockDim.x) s_q[i] = q_ptr[i];
    __syncthreads();

    // Online softmax seeded with learnable_sink_param[h] (contributes to denominator, 0 to value!).
    float m_max = sinks_f32[h];
    float l_sum = 1.0f;  // exp(sink - sink) = 1
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const int d0 = tid;
    const int d1 = tid + 256;
    const int d2 = tid + 512;  // threads 0..63 cover rope_dim = 64

    for (int ki = 0; ki < n_keys; ++ki) {
        const int key_pos = is_sparse ? idx_row[ki] : (win_start + ki);
        if (key_pos < 0) continue;
        const int slot = is_sparse ? key_pos : (key_pos % ring_size);
        const uint16_t* kptr = kv_cache + static_cast<size_t>(slot) * total_k;

        const float k0 = (d0 < kv_lora_rank) ? bf16_to_f32_dev(kptr[d0]) : 0.0f;
        const float k1 = (d1 < kv_lora_rank) ? bf16_to_f32_dev(kptr[d1]) : 0.0f;
        float partial = k0 * s_q[d0] + k1 * s_q[d1];
        if (d2 < total_k) partial = fmaf(bf16_to_f32_dev(kptr[d2]), s_q[d2], partial);

        const float score = block_sum_256(partial, s_red) * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = expf(m_max - m_new);
        const float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        acc0 = fmaf(p, k0, acc0 * alpha);
        acc1 = fmaf(p, k1, acc1 * alpha);
        m_max = m_new;
    }

    const float inv_l = 1.0f / l_sum;
    float* dst = out_htc + (static_cast<size_t>(h) * out_total_T + (out_row_off + t)) * kv_lora_rank;
    if (d0 < kv_lora_rank) dst[d0] = acc0 * inv_l;
    if (d1 < kv_lora_rank) dst[d1] = acc1 * inv_l;
}

// Split-K partial pass: grid = (n_heads, T, kMlaSplits), block = 256.
// Writes partial (m, l, acc[512]) into splitk_scratch[((t * n_heads + h) * kMlaSplits + sp) * (kv_lora_rank + 2)].
__global__ void mla_attend_splitk_kernel(const float* __restrict__ query_thk,
                                         const uint16_t* __restrict__ kv_cache,
                                         const int32_t* __restrict__ topk_indices,
                                         const int32_t* __restrict__ topk_counts,
                                         float* __restrict__ scratch,
                                         int T, int pos0, int window_size, int ring_size, int n_heads,
                                         int kv_lora_rank, int rope_dim, int topk_stride, float scale,
                                         const int32_t* __restrict__ d_pos = nullptr) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int total_k = kv_lora_rank + rope_dim;
    if (t >= T || h >= n_heads) return;

    const bool is_sparse = (topk_indices != nullptr);
    const int kv_pos0 = d_pos ? *d_pos : pos0;
    const int pos = kv_pos0 + t;
    const int win_start = is_sparse ? 0 : max(0, pos - window_size + 1);
    const int n_keys = is_sparse ? topk_counts[t] : (pos - win_start + 1);
    const int32_t* idx_row = is_sparse ? (topk_indices + static_cast<size_t>(t) * topk_stride) : nullptr;

    const int chunk = (n_keys + kMlaSplits - 1) / kMlaSplits;
    const int k_beg = sp * chunk;
    const int k_end = min(n_keys, k_beg + chunk);

    const size_t entry_stride = static_cast<size_t>(kv_lora_rank + 2);
    float* out_p = scratch + (static_cast<size_t>(t * n_heads + h) * kMlaSplits + sp) * entry_stride;

    if (k_beg >= k_end) {
        if (tid == 0) {
            out_p[0] = -INFINITY;
            out_p[1] = 0.0f;
        }
        return;
    }

    __shared__ float s_q[576];
    __shared__ float s_red[8];
    const float* q_ptr = query_thk + (static_cast<size_t>(t) * n_heads + h) * total_k;
    for (int i = tid; i < total_k; i += blockDim.x) s_q[i] = q_ptr[i];
    __syncthreads();

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int d0 = tid;
    const int d1 = tid + 256;
    const int d2 = tid + 512;

    for (int ki = k_beg; ki < k_end; ++ki) {
        const int key_pos = is_sparse ? idx_row[ki] : (win_start + ki);
        if (key_pos < 0) continue;
        const int slot = is_sparse ? key_pos : (key_pos % ring_size);
        const uint16_t* kptr = kv_cache + static_cast<size_t>(slot) * total_k;

        const float k0 = (d0 < kv_lora_rank) ? bf16_to_f32_dev(kptr[d0]) : 0.0f;
        const float k1 = (d1 < kv_lora_rank) ? bf16_to_f32_dev(kptr[d1]) : 0.0f;
        float partial = k0 * s_q[d0] + k1 * s_q[d1];
        if (d2 < total_k) partial = fmaf(bf16_to_f32_dev(kptr[d2]), s_q[d2], partial);

        const float score = block_sum_256(partial, s_red) * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        acc0 = fmaf(p, k0, acc0 * alpha);
        acc1 = fmaf(p, k1, acc1 * alpha);
        m_max = m_new;
    }

    if (tid == 0) {
        out_p[0] = m_max;
        out_p[1] = l_sum;
    }
    if (d0 < kv_lora_rank) out_p[2 + d0] = acc0;
    if (d1 < kv_lora_rank) out_p[2 + d1] = acc1;
}

__global__ void mla_attend_splitk_merge_kernel(const float* __restrict__ scratch, const float* __restrict__ sinks_f32,
                                               float* __restrict__ out_htc, int T, int n_heads, int kv_lora_rank,
                                               int out_total_T, int out_row_off) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    if (t >= T || h >= n_heads) return;

    const size_t entry_stride = static_cast<size_t>(kv_lora_rank + 2);
    const float* base = scratch + static_cast<size_t>(t * n_heads + h) * kMlaSplits * entry_stride;

    float m_max = sinks_f32[h];
    for (int sp = 0; sp < kMlaSplits; ++sp) {
        m_max = fmaxf(m_max, base[sp * entry_stride + 0]);
    }
    float l_sum = expf(sinks_f32[h] - m_max);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int d0 = tid;
    const int d1 = tid + 256;
    for (int sp = 0; sp < kMlaSplits; ++sp) {
        const float* p = base + sp * entry_stride;
        const float l_sp = p[1];
        if (l_sp <= 0.0f) continue;
        const float w = expf(p[0] - m_max);
        l_sum += l_sp * w;
        if (d0 < kv_lora_rank) acc0 = fmaf(w, p[2 + d0], acc0);
        if (d1 < kv_lora_rank) acc1 = fmaf(w, p[2 + d1], acc1);
    }
    const float inv_l = 1.0f / l_sum;
    float* dst = out_htc + (static_cast<size_t>(h) * out_total_T + (out_row_off + t)) * kv_lora_rank;
    if (d0 < kv_lora_rank) dst[d0] = acc0 * inv_l;
    if (d1 < kv_lora_rank) dst[d1] = acc1 * inv_l;
}

__global__ void mla_gate_mul_kernel(const float* __restrict__ v_htd, const float* __restrict__ gate_thd,
                                    float* __restrict__ out_thd, int T, int n_heads, int v_dim) {
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || h >= n_heads || d >= v_dim) return;
    const size_t thd_idx = (static_cast<size_t>(t) * n_heads + h) * v_dim + d;
    const float v = v_htd[(static_cast<size_t>(h) * T + t) * v_dim + d];
    const float g = gate_thd[thd_idx];
    out_thd[thd_idx] = v * (1.0f / (1.0f + expf(-g)));
}

// ---- Engram kernels ----

__global__ void engram_lookup_norm_kernel(const uint16_t* __restrict__ raw_bf16,
                                          const uint16_t* __restrict__ lookup_norms,
                                          const uint8_t* __restrict__ mask,
                                          float* __restrict__ out_f32,
                                          int T, int n_heads, int head_dim) {
    // 1 warp per (t, head), head_dim = 96 -> 3 elements per lane.
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int lane = threadIdx.x;
    if (t >= T || h >= n_heads || lane >= 32) return;

    float* dst = out_f32 + (static_cast<size_t>(t) * n_heads + h) * head_dim;
    if (mask && mask[t] == 0) {
        for (int i = lane; i < head_dim; i += 32) dst[i] = 0.0f;
        return;
    }
    const uint16_t* src = raw_bf16 + (static_cast<size_t>(t) * n_heads + h) * head_dim;
    const uint16_t* nw = lookup_norms + static_cast<size_t>(h) * head_dim;

    float ss = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        const float v = bf16_to_f32_dev(src[i]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(warp_sum(ss) / static_cast<float>(head_dim) + FLT_EPSILON);
    for (int i = lane; i < head_dim; i += 32) {
        dst[i] = bf16_round_f32(bf16_to_f32_dev(src[i]) * inv * bf16_to_f32_dev(nw[i]));
    }
}

__global__ void engram_combine_add_kernel(const float* __restrict__ kv_f32, float* __restrict__ streams,
                                          const uint16_t* __restrict__ norm_key,
                                          const uint16_t* __restrict__ norm_query,
                                          const uint16_t* __restrict__ unified_pre_gamma,
                                          const uint16_t* __restrict__ unified_per_hc_scales,
                                          const uint8_t* __restrict__ mask,
                                          int T, int hc_mult, int hidden) {
    __shared__ float smem[8];
    __shared__ float s_gate[4];
    constexpr float kBf16Eps = 0.0078125f;  // torch.finfo(torch.bfloat16).eps = 2^-7

    const int t = blockIdx.x;
    if (t >= T) return;
    if (mask && mask[t] == 0) return;

    const float* kv_row = kv_f32 + static_cast<size_t>(t) * (hc_mult + 1) * hidden;
    float* st_row = streams + static_cast<size_t>(t) * hc_mult * hidden;

    // 1. Compute gate[c] for c = 0..hc_mult-1.
    for (int c = 0; c < hc_mult; ++c) {
        const float* key = kv_row + static_cast<size_t>(c) * hidden;
        const float* qry = st_row + static_cast<size_t>(c) * hidden;
        const uint16_t* nkw = norm_key + static_cast<size_t>(c) * hidden;
        const uint16_t* nqw = norm_query + static_cast<size_t>(c) * hidden;

        float ss_k = 0.0f, ss_q = 0.0f;
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            const float kv = key[i];
            const float qv = qry[i];
            ss_k = fmaf(kv, kv, ss_k);
            ss_q = fmaf(qv, qv, ss_q);
        }
        const float inv_k = rsqrtf(block_sum_256(ss_k, smem) / static_cast<float>(hidden) + kBf16Eps);
        const float inv_q = rsqrtf(block_sum_256(ss_q, smem) / static_cast<float>(hidden) + kBf16Eps);

        float dot = 0.0f;
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            const float nk = key[i] * inv_k * bf16_to_f32_dev(nkw[i]);
            const float nq = qry[i] * inv_q * bf16_to_f32_dev(nqw[i]);
            dot = fmaf(nk, nq, dot);
        }
        const float logit = block_sum_256(dot, smem) * rsqrtf(static_cast<float>(hidden));
        if (threadIdx.x == 0) {
            const float sgn = (logit > 0.0f) ? 1.0f : (logit < 0.0f ? -1.0f : 0.0f);
            const float x = sqrtf(fmaxf(fabsf(logit), 1e-6f)) * sgn;
            s_gate[c] = 1.0f / (1.0f + expf(-x));
        }
        __syncthreads();
    }

    // 2. Compute value signal = unified_pre_gamma * rms_norm(value, FLT_EPSILON) and add to all 4 streams.
    const float* val = kv_row + static_cast<size_t>(hc_mult) * hidden;
    float ss_v = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float vv = val[i];
        ss_v = fmaf(vv, vv, ss_v);
    }
    const float inv_v = rsqrtf(block_sum_256(ss_v, smem) / static_cast<float>(hidden) + FLT_EPSILON);

    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float sig = bf16_to_f32_dev(unified_pre_gamma[i]) * val[i] * inv_v;
        for (int c = 0; c < hc_mult; ++c) {
            const float sc = bf16_to_f32_dev(unified_per_hc_scales[static_cast<size_t>(c) * hidden + i]);
            const float upd = bf16_round_f32((s_gate[c] + sc) * sig);
            st_row[static_cast<size_t>(c) * hidden + i] += upd;
        }
    }
}

}  // namespace

size_t hy4_mla_splitk_workspace_floats(int max_T, int max_heads, int kv_lora_rank) {
    return static_cast<size_t>(max_T) * static_cast<size_t>(max_heads) * static_cast<size_t>(kMlaSplits) *
           static_cast<size_t>(kv_lora_rank + 2);
}

void hy4_rms_norm_bf16w(const float* x, const uint16_t* w, float* out, int T, int dim, float eps, void* stream) {
    if (T <= 0) return;
    rms_norm_bf16w_kernel<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, w, out, dim, eps);
}

void hy4_rms_norm_f32w(const float* x, const float* w, float* out, int T, int dim, float eps, void* stream) {
    if (T <= 0) return;
    rms_norm_f32w_kernel<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, w, out, dim, eps);
}

void hy4_embed_replicate(const uint16_t* d_embed_table, const int32_t* d_tokens, float* d_streams,
                         int T, int dim, int vocab_size, void* stream) {
    if (T <= 0) return;
    dim3 grid((dim + 255) / 256, T);
    embed_replicate_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_embed_table, d_tokens, d_streams,
                                                                                T, dim, vocab_size);
}

void hy4_embed_rows_replicate(const float* d_rows, float* d_streams, int T, int dim, void* stream) {
    if (T <= 0) return;
    dim3 grid((dim + 255) / 256, T);
    embed_rows_replicate_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_rows, d_streams, T, dim);
}

void hy4_f32_to_bf16(const float* src, uint16_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t blocks = (n + 255) / 256;
    f32_to_bf16_kernel<<<static_cast<unsigned int>(blocks), 256, 0, static_cast<cudaStream_t>(stream)>>>(src, dst, n);
}

void hy4_add_bias_bf16(float* x, const uint16_t* bias, int T, int dim, void* stream) {
    if (T <= 0) return;
    dim3 grid((dim + 255) / 256, T);
    add_bias_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, bias, T, dim);
}

void hy4_swiglu_unclamped(const float* gate, const float* up, float* out, int T, int ff, void* stream) {
    const int64_t n = static_cast<int64_t>(T) * ff;
    if (n <= 0) return;
    swiglu_unclamped_kernel<<<static_cast<unsigned int>((n + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gate, up, out, n);
}

void hy4_add_f32(const float* a, const float* b, float* out, int64_t n, void* stream) {
    if (n <= 0) return;
    add_f32_kernel<<<static_cast<unsigned int>((n + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        a, b, out, n);
}

void hy4_moe_combine_f32(const float* experts_out, const float* weights, float* out, int T, int K, int dim, void* stream) {
    if (T <= 0) return;
    dim3 grid((dim + 255) / 256, T);
    moe_combine_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(experts_out, weights, out, T, K, dim);
}

void hy4_mla_prep_and_kv_write(const float* q_b_out, const float* kv_a_out, const uint16_t* kv_norm_w,
                               float* q_nope_out, float* q_rot_out, uint16_t* kv_cache,
                               const int32_t* d_mrope_pos, int T, int pos0, int ring_size,
                               int n_heads, int kv_lora_rank, int nope_dim, int rope_dim,
                               float rms_eps, float rope_theta,
                               int mrope_sec0, int mrope_sec1, int mrope_sec2, void* stream,
                               int out_total_T, int out_row_off) {
    (void) mrope_sec0;
    if (T <= 0) return;
    const int tot_T = (out_total_T > 0) ? out_total_T : T;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const int threads_q = nope_dim + rope_dim / 2;
    dim3 grid_q((threads_q + 255) / 256, n_heads, T);
    mla_prep_q_kernel<<<grid_q, 256, 0, cu>>>(q_b_out, q_nope_out, q_rot_out, d_mrope_pos, T, pos0,
                                              n_heads, nope_dim, rope_dim, static_cast<double>(rope_theta),
                                              mrope_sec1, mrope_sec2, tot_T, out_row_off);
    mla_prep_kv_write_kernel<<<T, 256, 0, cu>>>(kv_a_out, kv_norm_w, kv_cache, d_mrope_pos, T, pos0,
                                                ring_size, kv_lora_rank, rope_dim, rms_eps,
                                                static_cast<double>(rope_theta), mrope_sec1, mrope_sec2);
}

void hy4_mla_pack_query(const float* q_abs_htc, const float* q_rot_thr, float* query_thk,
                        int T, int n_heads, int kv_lora_rank, int rope_dim, void* stream) {
    if (T <= 0) return;
    const int total = kv_lora_rank + rope_dim;
    dim3 grid((total + 255) / 256, n_heads, T);
    mla_pack_query_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        q_abs_htc, q_rot_thr, query_thk, T, n_heads, kv_lora_rank, rope_dim);
}

void hy4_indexpool_update(const float* token_key_proj, const uint16_t* token_key_norm_w,
                          const float* w_key_val, const float* w_key_gate,
                          const float* intra_group_ape, const float* key_norm_w,
                          uint16_t* tail_raw_k, int32_t* tail_pos3,
                          uint16_t* pooled_idx_k_cache,
                          const int32_t* d_mrope_pos, int T, int pos0,
                          float rms_eps, float rope_theta,
                          int mrope_sec0, int mrope_sec1, int mrope_sec2, void* stream) {
    (void) mrope_sec0;
    if (T <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    // Reuse tail_raw_k[4..4+T) as contiguous scratch for cur_norm_k (caller sizes tail_raw_k to (4 + kSubChunk) * 128).
    uint16_t* cur_norm_k = tail_raw_k + 4 * 128;
    indexpool_norm_tokens_kernel<<<T, 256, 0, cu>>>(token_key_proj, token_key_norm_w, cur_norm_k, T, 128, rms_eps);

    const int first_group = pos0 / 4;
    const int end_group = (pos0 + T) / 4;
    const int n_groups = end_group - first_group;
    if (n_groups > 0) {
        indexpool_pool_groups_kernel<<<n_groups, 128, 0, cu>>>(
            tail_raw_k, tail_pos3, cur_norm_k, d_mrope_pos, w_key_val, w_key_gate,
            intra_group_ape, key_norm_w, pooled_idx_k_cache, pos0, T, first_group,
            rms_eps, static_cast<double>(rope_theta), mrope_sec1, mrope_sec2);
    }
    indexpool_save_tail_kernel<<<1, 128, 0, cu>>>(cur_norm_k, d_mrope_pos, tail_raw_k, tail_pos3, pos0, T);
}

void hy4_indexpool_prep_query(float* idx_q, float* head_weights, const int32_t* d_mrope_pos,
                              int T, int pos0, int n_idx_heads, int idx_dim, int rope_dim,
                              float rope_theta, int mrope_sec0, int mrope_sec1, int mrope_sec2, void* stream) {
    (void) mrope_sec0;
    if (T <= 0) return;
    const float hw_scale = 1.0f / sqrtf(static_cast<float>(n_idx_heads * idx_dim));
    dim3 grid(n_idx_heads, T);
    indexpool_prep_query_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        idx_q, head_weights, d_mrope_pos, T, pos0, n_idx_heads, idx_dim, rope_dim,
        static_cast<double>(rope_theta), mrope_sec1, mrope_sec2, hw_scale);
}

void hy4_indexpool_select(const float* idx_q, const float* head_weights, const uint16_t* pooled_idx_k_cache,
                          float* score_scratch, int32_t* topk_indices, int32_t* topk_counts,
                          int T, int pos0, int max_groups, int n_idx_heads, int idx_dim,
                          int group_topk, int index_topk, void* stream) {
    if (T <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    if (pos0 + T <= index_topk) {
        indexpool_dense_causal_kernel<<<T, 256, 0, cu>>>(topk_indices, topk_counts, T, pos0, index_topk);
        return;
    }
    const int active_groups = min(max_groups, (pos0 + T - 1) / 4);
    if (active_groups > 0) {
        constexpr int kWarpsPerBlock = 8;
        dim3 grid((active_groups + kWarpsPerBlock - 1) / kWarpsPerBlock, T);
        indexpool_score_groups_kernel<<<grid, kWarpsPerBlock * 32, 0, cu>>>(
            idx_q, head_weights, pooled_idx_k_cache, score_scratch,
            T, pos0, max_groups, n_idx_heads, idx_dim);
    }
    indexpool_select_topk_kernel<<<T, 256, 0, cu>>>(
        score_scratch, topk_indices, topk_counts, T, pos0, max_groups, group_topk, index_topk);
}

void hy4_mla_attend(const float* query_thk, const uint16_t* kv_cache, const float* sinks_f32,
                    const int32_t* topk_indices, const int32_t* topk_counts,
                    float* out_latent_htc, float* splitk_scratch,
                    int T, int pos0, int window_size, int ring_size, int n_heads, int kv_lora_rank, int rope_dim,
                    int topk_stride, float scale, void* stream,
                    int out_total_T, int out_row_off) {
    if (T <= 0) return;
    const int tot_T = (out_total_T > 0) ? out_total_T : T;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const int64_t row_q_stride = static_cast<int64_t>(n_heads) * (kv_lora_rank + rope_dim);
    // Prompt chunks (T >= 256, the same threshold as the GPU expert prompt path): use Blackwell sm_120 BF16->FP32
    // Tensor Core FlashAttention when geometry matches MLA (n_heads % 32 == 0, kv_lora_rank == 512, rope_dim == 64),
    // falling back to the warp-per-(t, head) kernel for arbitrary synthetic test head counts. Shorter prompts keep the
    // decode attention path so short-chat and verify-window rounding stay width-invariant.
    if (T >= 256) {
        if ((n_heads & 31) == 0 && kv_lora_rank == 512 && rope_dim == 64 &&
            launch_mla_attend_tc(query_thk, kv_cache, sinks_f32, topk_indices, topk_counts, out_latent_htc,
                                 T, pos0, window_size, ring_size, n_heads, topk_stride, scale,
                                 tot_T, out_row_off, cu)) {
            return;
        }
        const int total_warps = T * n_heads;
        const unsigned blocks = static_cast<unsigned>((total_warps + 7) / 8);
        mla_attend_warp_kernel<<<blocks, 256, 0, cu>>>(
            query_thk, kv_cache, sinks_f32, topk_indices, topk_counts, out_latent_htc,
            T, pos0, window_size, ring_size, n_heads, kv_lora_rank, rope_dim, topk_stride, scale,
            tot_T, out_row_off);
        return;
    }
    // A single-row decode at position p uses split-K iff p >= 31 (T=1, p+1 >= 32, >= 2 keys/split across 16 splits).
    // A window takes the same kernel per row, so a verify window's row computes the same bits as that row's own T=1
    // decode even across the boundary.
    const bool can_split = (splitk_scratch != nullptr && T <= 16);
    const int split_at = can_split ? std::max(0, std::min(T, 31 - pos0)) : T;
    const bool warp512 = (kv_lora_rank == 512 && rope_dim == 64);
    if (split_at > 0) {
        const int Ts = split_at;
        dim3 grid(n_heads, Ts);
        if (warp512) {
            mla_attend_single_warp512_kernel<<<grid, 32, 0, cu>>>(
                query_thk, kv_cache, sinks_f32, topk_indices, topk_counts, out_latent_htc,
                Ts, pos0, window_size, ring_size, n_heads, topk_stride, scale, tot_T, out_row_off);
        } else {
            mla_attend_single_kernel<<<grid, 256, 0, cu>>>(
                query_thk, kv_cache, sinks_f32, topk_indices, topk_counts, out_latent_htc,
                Ts, pos0, window_size, ring_size, n_heads, kv_lora_rank, rope_dim, topk_stride, scale, tot_T, out_row_off);
        }
    }
    if (split_at < T) {
        const int Tk = T - split_at;
        const float* q_k = query_thk + static_cast<int64_t>(split_at) * row_q_stride;
        const int32_t* idx_k = topk_indices ? (topk_indices + static_cast<size_t>(split_at) * topk_stride) : nullptr;
        const int32_t* cnt_k = topk_counts ? (topk_counts + split_at) : nullptr;
        dim3 grid(n_heads, Tk, kMlaSplits);
        if (warp512) {
            mla_attend_splitk_warp512_kernel<<<grid, 32, 0, cu>>>(
                q_k, kv_cache, idx_k, cnt_k, splitk_scratch,
                Tk, pos0 + split_at, window_size, ring_size, n_heads, topk_stride, scale);
        } else {
            mla_attend_splitk_kernel<<<grid, 256, 0, cu>>>(
                q_k, kv_cache, idx_k, cnt_k, splitk_scratch,
                Tk, pos0 + split_at, window_size, ring_size, n_heads, kv_lora_rank, rope_dim, topk_stride, scale);
        }
        dim3 mgrid(n_heads, Tk);
        mla_attend_splitk_merge_kernel<<<mgrid, 256, 0, cu>>>(
            splitk_scratch, sinks_f32, out_latent_htc, Tk, n_heads, kv_lora_rank, tot_T, out_row_off + split_at);
    }
}

void hy4_mla_gate_mul(const float* v_htd, const float* gate_thd, float* out_thd,
                      int T, int n_heads, int v_dim, void* stream) {
    if (T <= 0) return;
    dim3 grid((v_dim + 255) / 256, n_heads, T);
    mla_gate_mul_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(v_htd, gate_thd, out_thd, T, n_heads, v_dim);
}

void hy4_engram_lookup_norm(const uint16_t* raw_bf16, const uint16_t* lookup_norms_bf16,
                            const uint8_t* engram_mask, float* out_f32,
                            int T, int n_heads, int head_dim, void* stream) {
    if (T <= 0) return;
    dim3 grid(n_heads, T);
    engram_lookup_norm_kernel<<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        raw_bf16, lookup_norms_bf16, engram_mask, out_f32, T, n_heads, head_dim);
}

void hy4_engram_combine_add(const float* kv_f32, float* streams,
                            const uint16_t* norm_key_bf16, const uint16_t* norm_query_bf16,
                            const uint16_t* unified_pre_gamma_bf16, const uint16_t* unified_per_hc_scales_bf16,
                            const uint8_t* engram_mask, int T, int hc_mult, int hidden, void* stream) {
    if (T <= 0) return;
    engram_combine_add_kernel<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        kv_f32, streams, norm_key_bf16, norm_query_bf16, unified_pre_gamma_bf16,
        unified_per_hc_scales_bf16, engram_mask, T, hc_mult, hidden);
}


// ---- DFly2.1 Speculative Drafting ----

namespace {

__global__ void embed_gather_f32_kernel(const uint16_t* __restrict__ table, const int32_t* __restrict__ tokens,
                                        float* __restrict__ out, int T, int dim, int vocab) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= dim) return;
    const int32_t tok = tokens[t];
    out[static_cast<size_t>(t) * dim + d] =
        (tok >= 0 && tok < vocab) ? bf16_to_f32_dev(table[static_cast<size_t>(tok) * dim + d]) : 0.0f;
}

__global__ void dfly_fuse012_kernel(float* __restrict__ blocks, const float* __restrict__ fused,
                                    const uint16_t* __restrict__ g0, const uint16_t* __restrict__ g1,
                                    const uint16_t* __restrict__ g2, int W, int H) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    const float f = fused[d];
    blocks[d] = fmaf(bf16_to_f32_dev(g0[d]), f, blocks[d]);
    if (g1 && W > 1) blocks[static_cast<size_t>(H) + d] = fmaf(bf16_to_f32_dev(g1[d]), f, blocks[static_cast<size_t>(H) + d]);
    if (g2 && W > 2) blocks[static_cast<size_t>(2 * H) + d] = fmaf(bf16_to_f32_dev(g2[d]), f, blocks[static_cast<size_t>(2 * H) + d]);
}

__global__ void dfly_build_sparse_indices_kernel(const int32_t* __restrict__ anchor_topk,
                                                 const int32_t* __restrict__ anchor_cnt,
                                                 int32_t* __restrict__ out_topk, int32_t* __restrict__ out_cnt,
                                                 int W, int pos, int max_k) {
    const int s = blockIdx.x;
    if (s >= W) return;
    __shared__ int s_n;
    if (threadIdx.x == 0) {
        const int cnt = anchor_cnt ? *anchor_cnt : 0;
        s_n = max(0, min(cnt, max_k));
    }
    __syncthreads();
    const int n = s_n;
    int32_t* row = out_topk + static_cast<size_t>(s) * max_k;
    for (int i = threadIdx.x; i < n; i += blockDim.x) row[i] = anchor_topk[i];
    for (int i = threadIdx.x; i <= s; i += blockDim.x) {
        if (n + i < max_k) row[n + i] = pos + i;
    }
    if (threadIdx.x == 0) out_cnt[s] = min(max_k, n + s + 1);
}

__global__ void dfly_scale_f32_kernel(float* __restrict__ vec, const float* __restrict__ d_scale, int slot, int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) vec[i] *= d_scale[slot];
}

__global__ void dfly_confidence_kernel(const float* __restrict__ h, const float* __restrict__ low,
                                       const float* __restrict__ w, const float* __restrict__ bias,
                                       float* __restrict__ out_conf, int slot, int H, int R) {
    __shared__ float s_red[8];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) acc = fmaf(h[i], w[i], acc);
    if (low && R > 0)
        for (int i = threadIdx.x; i < R; i += blockDim.x) acc = fmaf(low[i], w[H + i], acc);
    acc = warp_sum(acc);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < static_cast<int>(blockDim.x / 32); ++i) s += s_red[i];
        s += bias[0];
        out_conf[slot] = 1.0f / (1.0f + expf(-s));
    }
}

__global__ void dfly_argmax_kernel(const float* __restrict__ logits, int V, int32_t* __restrict__ out) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int tid = threadIdx.x;
    float best = -INFINITY;
    int32_t bi = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        const float v = logits[i];
        if (v > best || (v == best && i < bi)) {
            best = v;
            bi = i;
        }
    }
    s_val[tid] = best;
    s_idx[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float ov = s_val[tid + s];
            const int32_t oi = s_idx[tid + s];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out[0] = s_idx[0];
}

__global__ void indexpool_restore_tail_kernel(const uint16_t* __restrict__ pre_tail,
                                              const int32_t* __restrict__ pre_pos3,
                                              const uint16_t* __restrict__ win_norm_k,
                                              const int32_t* __restrict__ win_pos3,
                                              uint16_t* __restrict__ tail_raw_k,
                                              int32_t* __restrict__ tail_pos3,
                                              int pos0, int keep) {
    const int d = threadIdx.x;
    if (d >= 128) return;
    const int end_pos = pos0 + keep;
    const int rem_start = (end_pos / 4) * 4;
    for (int p = rem_start; p < end_pos; ++p) {
        const int row = p & 3;
        if (p < pos0) {
            tail_raw_k[static_cast<size_t>(row) * 128 + d] = pre_tail[static_cast<size_t>(row) * 128 + d];
            if (d == 0) {
                for (int k = 0; k < 3; ++k) tail_pos3[row * 3 + k] = pre_pos3[row * 3 + k];
            }
        } else {
            tail_raw_k[static_cast<size_t>(row) * 128 + d] =
                win_norm_k[static_cast<size_t>(p - pos0) * 128 + d];
            if (d == 0) {
                if (win_pos3) {
                    const int32_t* wp = win_pos3 + static_cast<size_t>(p - pos0) * 3;
                    tail_pos3[row * 3 + 0] = wp[0];
                    tail_pos3[row * 3 + 1] = wp[1];
                    tail_pos3[row * 3 + 2] = wp[2];
                } else {
                    tail_pos3[row * 3 + 0] = p;
                    tail_pos3[row * 3 + 1] = p;
                    tail_pos3[row * 3 + 2] = p;
                }
            }
        }
    }
}

}  // namespace

void hy4_embed_gather_f32(const uint16_t* d_embed_table, const int32_t* d_tokens, float* out_f32,
                          int T, int dim, int vocab_size, void* stream) {
    if (T <= 0) return;
    dim3 grid((dim + 255) / 256, T);
    embed_gather_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_embed_table, d_tokens, out_f32, T, dim, vocab_size);
}

void hy4_dfly_fuse012(float* blocks, const float* fused, const uint16_t* gate, const uint16_t* gate1,
                      const uint16_t* gate2, int W, int H, void* stream) {
    if (W <= 0 || H <= 0) return;
    dfly_fuse012_kernel<<<(H + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        blocks, fused, gate, gate1, gate2, W, H);
}

void hy4_dfly_build_sparse_indices(const int32_t* anchor_topk, const int32_t* anchor_cnt,
                                   int32_t* out_topk, int32_t* out_cnt,
                                   int W, int pos, int max_k, void* stream) {
    if (W <= 0) return;
    dfly_build_sparse_indices_kernel<<<W, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        anchor_topk, anchor_cnt, out_topk, out_cnt, W, pos, max_k);
}

void hy4_dfly_scale_f32(float* vec, const float* d_scale, int slot, int dim, void* stream) {
    if (dim <= 0) return;
    dfly_scale_f32_kernel<<<(dim + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(vec, d_scale, slot, dim);
}

void hy4_dfly_confidence(const float* h, const float* low, const float* w, const float* bias,
                         float* out_conf, int slot, int H, int R, void* stream) {
    dfly_confidence_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(h, low, w, bias, out_conf, slot, H, R);
}

void hy4_dfly_argmax_f32(const float* logits, int V, int32_t* out, void* stream) {
    if (V <= 0) return;
    dfly_argmax_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(logits, V, out);
}

void hy4_indexpool_restore_tail(const uint16_t* pre_tail, const int32_t* pre_pos3,
                                const uint16_t* win_norm_k, const int32_t* win_pos3,
                                uint16_t* tail_raw_k, int32_t* tail_pos3,
                                int pos0, int keep, void* stream) {
    indexpool_restore_tail_kernel<<<1, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        pre_tail, pre_pos3, win_norm_k, win_pos3, tail_raw_k, tail_pos3, pos0, keep);
}


// ---- Fixed-width GEMM padding (verify-window / single-row numerical identity) ----

namespace {

__global__ void pad_f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst,
                                       int batch, int n_tok, int k_in, int npad) {
    const int64_t total = static_cast<int64_t>(batch) * npad * k_in;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int k = static_cast<int>(i % k_in);
    const int64_t bt = i / k_in;
    const int t = static_cast<int>(bt % npad);
    const int b = static_cast<int>(bt / npad);
    dst[i] = (t < n_tok) ? f32_to_bf16_dev(src[(static_cast<int64_t>(b) * n_tok + t) * k_in + k]) : 0;
}

__global__ void unpad_gemm_rows_kernel(const float* __restrict__ src_pad, float* __restrict__ dst,
                                       int batch, int n_tok, int m_out, int npad) {
    const int64_t total = static_cast<int64_t>(batch) * n_tok * m_out;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int m = static_cast<int>(i % m_out);
    const int64_t bt = i / m_out;
    const int t = static_cast<int>(bt % n_tok);
    const int b = static_cast<int>(bt / n_tok);
    dst[i] = src_pad[(static_cast<int64_t>(b) * npad + t) * m_out + m];
}

}  // namespace

void hy4_pad_f32_to_bf16(const float* src, uint16_t* dst, int batch, int n_tok, int k_in, int npad, void* stream) {
    if (batch <= 0 || n_tok <= 0 || k_in <= 0 || npad <= 0) return;
    const int64_t total = static_cast<int64_t>(batch) * npad * k_in;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    pad_f32_to_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src, dst, batch, n_tok, k_in, npad);
}

void hy4_unpad_gemm_rows(const float* src_pad, float* dst, int batch, int n_tok, int m_out, int npad, void* stream) {
    if (batch <= 0 || n_tok <= 0 || m_out <= 0 || npad <= 0) return;
    const int64_t total = static_cast<int64_t>(batch) * n_tok * m_out;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    unpad_gemm_rows_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(src_pad, dst, batch, n_tok, m_out, npad);
}

namespace {

__global__ void moe_scatter_rows_f32_kernel(const float* __restrict__ src_packed,
                                            const int32_t* __restrict__ dst_pair_idx,
                                            float* __restrict__ dst_experts_out,
                                            int n_rows, int dim) {
    const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (d >= dim) return;
    for (int r = static_cast<int>(blockIdx.y); r < n_rows; r += static_cast<int>(gridDim.y)) {
        const int dst_row = dst_pair_idx[r];
        if (dst_row < 0) continue;
        dst_experts_out[static_cast<int64_t>(dst_row) * dim + d] = src_packed[static_cast<int64_t>(r) * dim + d];
    }
}

}  // namespace

void hy4_moe_scatter_rows_f32(const float* src_packed, const int32_t* dst_pair_idx, float* d_experts_out,
                              int n_rows, int dim, void* stream) {
    if (!src_packed || !dst_pair_idx || !d_experts_out || n_rows <= 0 || dim <= 0) return;
    const unsigned grid_x = static_cast<unsigned>((static_cast<int64_t>(dim) + 255) / 256);
    const unsigned grid_y = static_cast<unsigned>(n_rows < 65535 ? n_rows : 65535);
    const dim3 grid(grid_x, grid_y);
    moe_scatter_rows_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_packed, dst_pair_idx, d_experts_out, n_rows, dim);
}

// ---- CUDA Graph-capturable device-position (_dpos) launchers ----

void hy4_mla_prep_and_kv_write_dpos(const float* q_b_out, const float* kv_a_out, const uint16_t* kv_norm_w,
                                    float* q_nope_out, float* q_rot_out, uint16_t* kv_cache,
                                    int T, const int32_t* d_pos, const int32_t* d_rope_pos, int ring_size,
                                    int n_heads, int kv_lora_rank, int nope_dim, int rope_dim,
                                    float rms_eps, float rope_theta,
                                    int mrope_sec0, int mrope_sec1, int mrope_sec2, void* stream) {
    (void) mrope_sec0;
    if (T <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const int threads_q = nope_dim + rope_dim / 2;
    dim3 grid_q((threads_q + 255) / 256, n_heads, T);
    mla_prep_q_kernel<<<grid_q, 256, 0, cu>>>(q_b_out, q_nope_out, q_rot_out, nullptr, T, 0,
                                              n_heads, nope_dim, rope_dim, static_cast<double>(rope_theta),
                                              mrope_sec1, mrope_sec2, T, 0, d_rope_pos);
    mla_prep_kv_write_kernel<<<T, 256, 0, cu>>>(kv_a_out, kv_norm_w, kv_cache, nullptr, T, 0,
                                                ring_size, kv_lora_rank, rope_dim, rms_eps,
                                                static_cast<double>(rope_theta), mrope_sec1, mrope_sec2,
                                                d_pos, d_rope_pos);
}

void hy4_indexpool_update_dpos(const float* token_key_proj, const uint16_t* token_key_norm_w,
                               const float* w_key_val, const float* w_key_gate,
                               const float* intra_group_ape, const float* key_norm_w,
                               uint16_t* tail_raw_k, int32_t* tail_pos3,
                               uint16_t* pooled_idx_k_cache,
                               int T, const int32_t* d_pos, const int32_t* d_rope_pos,
                               float rms_eps, float rope_theta,
                               int mrope_sec0, int mrope_sec1, int mrope_sec2, void* stream) {
    (void) mrope_sec0;
    if (T <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    uint16_t* cur_norm_k = tail_raw_k + 4 * 128;
    indexpool_norm_tokens_kernel<<<T, 256, 0, cu>>>(token_key_proj, token_key_norm_w, cur_norm_k, T, 128, rms_eps);
    const int max_groups_done = (T + 3) / 4;
    indexpool_pool_groups_kernel<<<max_groups_done, 128, 0, cu>>>(
        tail_raw_k, tail_pos3, cur_norm_k, nullptr, w_key_val, w_key_gate,
        intra_group_ape, key_norm_w, pooled_idx_k_cache, 0, T, 0,
        rms_eps, static_cast<double>(rope_theta), mrope_sec1, mrope_sec2, d_pos, d_rope_pos);
    indexpool_save_tail_kernel<<<1, 128, 0, cu>>>(cur_norm_k, nullptr, tail_raw_k, tail_pos3, 0, T, d_pos, d_rope_pos);
}

void hy4_indexpool_prep_query_dpos(float* idx_q, float* head_weights, int T, const int32_t* d_rope_pos,
                                   int n_idx_heads, int idx_dim, int rope_dim,
                                   float rope_theta, int mrope_sec0, int mrope_sec1, int mrope_sec2, void* stream) {
    (void) mrope_sec0;
    if (T <= 0) return;
    const float hw_scale = 1.0f / sqrtf(static_cast<float>(n_idx_heads * idx_dim));
    dim3 grid(n_idx_heads, T);
    indexpool_prep_query_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        idx_q, head_weights, nullptr, T, 0, n_idx_heads, idx_dim, rope_dim,
        static_cast<double>(rope_theta), mrope_sec1, mrope_sec2, hw_scale, d_rope_pos);
}

void hy4_indexpool_select_dpos(const float* idx_q, const float* head_weights, const uint16_t* pooled_idx_k_cache,
                               float* score_scratch, int32_t* topk_indices, int32_t* topk_counts,
                               int T, const int32_t* d_pos, int max_groups, int bucket_groups, bool dense_only,
                               int n_idx_heads, int idx_dim, int group_topk, int index_topk, void* stream) {
    if (T <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    if (dense_only) {
        indexpool_dense_causal_kernel<<<T, 256, 0, cu>>>(topk_indices, topk_counts, T, 0, index_topk, d_pos);
        return;
    }
    const int active_groups = std::min(max_groups, bucket_groups);
    if (active_groups > 0) {
        constexpr int kWarpsPerBlock = 8;
        dim3 grid((active_groups + kWarpsPerBlock - 1) / kWarpsPerBlock, T);
        indexpool_score_groups_kernel<<<grid, kWarpsPerBlock * 32, 0, cu>>>(
            idx_q, head_weights, pooled_idx_k_cache, score_scratch,
            T, 0, max_groups, n_idx_heads, idx_dim, d_pos);
    }
    indexpool_select_topk_kernel<<<T, 256, 0, cu>>>(
        score_scratch, topk_indices, topk_counts, T, 0, max_groups, group_topk, index_topk, d_pos);
}

void hy4_mla_attend_dpos(const float* query_thk, const uint16_t* kv_cache, const float* sinks_f32,
                         const int32_t* topk_indices, const int32_t* topk_counts,
                         float* out_latent_htc, float* splitk_scratch,
                         int T, const int32_t* d_pos, bool use_splitk, int window_size, int ring_size, int n_heads,
                         int kv_lora_rank, int rope_dim, int topk_stride, float scale, void* stream) {
    if (T <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const bool warp512 = (kv_lora_rank == 512 && rope_dim == 64);
    if (!use_splitk || splitk_scratch == nullptr) {
        dim3 grid(n_heads, T);
        if (warp512) {
            mla_attend_single_warp512_kernel<<<grid, 32, 0, cu>>>(
                query_thk, kv_cache, sinks_f32, topk_indices, topk_counts, out_latent_htc,
                T, 0, window_size, ring_size, n_heads, topk_stride, scale, T, 0, d_pos);
        } else {
            mla_attend_single_kernel<<<grid, 256, 0, cu>>>(
                query_thk, kv_cache, sinks_f32, topk_indices, topk_counts, out_latent_htc,
                T, 0, window_size, ring_size, n_heads, kv_lora_rank, rope_dim, topk_stride, scale, T, 0, d_pos);
        }
    } else {
        dim3 grid(n_heads, T, kMlaSplits);
        if (warp512) {
            mla_attend_splitk_warp512_kernel<<<grid, 32, 0, cu>>>(
                query_thk, kv_cache, topk_indices, topk_counts, splitk_scratch,
                T, 0, window_size, ring_size, n_heads, topk_stride, scale, d_pos);
        } else {
            mla_attend_splitk_kernel<<<grid, 256, 0, cu>>>(
                query_thk, kv_cache, topk_indices, topk_counts, splitk_scratch,
                T, 0, window_size, ring_size, n_heads, kv_lora_rank, rope_dim, topk_stride, scale, d_pos);
        }
        dim3 mgrid(n_heads, T);
        mla_attend_splitk_merge_kernel<<<mgrid, 256, 0, cu>>>(
            splitk_scratch, sinks_f32, out_latent_htc, T, n_heads, kv_lora_rank, T, 0);
    }
}

// ---- Mapped pinned-memory doorbell for zero-sync CUDA Graph decode ----

namespace {

__global__ void doorbell_plan_and_ring_kernel(const int32_t* __restrict__ router_ids,
                                              const float* __restrict__ router_w,
                                              const float* __restrict__ latent_in,
                                              const uint8_t* const* __restrict__ d_expert_table,
                                              int moe_idx, int n_experts, int T, int topk, int latent_dim,
                                              const uint32_t* __restrict__ d_win_id,
                                              unsigned long long* __restrict__ hit_blobs,
                                              int32_t* __restrict__ hit_bounds,
                                              int32_t* __restrict__ hit_ids,
                                              int32_t* __restrict__ hit_dst_ids,
                                              Hy4Doorbell* __restrict__ d_doorbell) {
    __shared__ int hit_eids[kHy4DoorbellMaxPairs];
    __shared__ int hit_cnt[kHy4DoorbellMaxPairs];
    __shared__ int hit_pos[kHy4DoorbellMaxPairs];
    __shared__ int miss_eids_local[kHy4DoorbellMaxPairs];
    __shared__ int miss_cnt[kHy4DoorbellMaxPairs];
    __shared__ int miss_pos[kHy4DoorbellMaxPairs];
    __shared__ int s_miss_ng;

    Hy4DoorbellLayer* lay = &d_doorbell->layers[moe_idx];

    if (threadIdx.x == 0) {
        const uint8_t* const* tbl =
            d_expert_table ? (d_expert_table + static_cast<size_t>(moe_idx) * static_cast<size_t>(n_experts)) : nullptr;
        int n_pairs = T * topk;
        if (n_pairs > kHy4DoorbellMaxPairs) n_pairs = kHy4DoorbellMaxPairs;
        int hit_ng = 0;
        int miss_ng = 0;

        for (int p = 0; p < n_pairs; ++p) {
            const int eid = router_ids[p];
            if (eid < 0 || eid >= n_experts) continue;
            if (tbl && tbl[eid] != nullptr) {
                int idx = -1;
                for (int g = 0; g < hit_ng; ++g) {
                    if (hit_eids[g] == eid) {
                        idx = g;
                        break;
                    }
                }
                if (idx < 0) {
                    hit_eids[hit_ng] = eid;
                    hit_cnt[hit_ng] = 1;
                    ++hit_ng;
                } else {
                    ++hit_cnt[idx];
                }
            } else {
                int idx = -1;
                for (int g = 0; g < miss_ng; ++g) {
                    if (miss_eids_local[g] == eid) {
                        idx = g;
                        break;
                    }
                }
                if (idx < 0) {
                    miss_eids_local[miss_ng] = eid;
                    miss_cnt[miss_ng] = 1;
                    ++miss_ng;
                } else {
                    ++miss_cnt[idx];
                }
            }
        }

        // Insertion-sort hits and misses by ascending expert ID for deterministic ordering identical to eager decode.
        for (int i = 1; i < hit_ng; ++i) {
            const int ke = hit_eids[i];
            const int kc = hit_cnt[i];
            int j = i - 1;
            while (j >= 0 && hit_eids[j] > ke) {
                hit_eids[j + 1] = hit_eids[j];
                hit_cnt[j + 1] = hit_cnt[j];
                --j;
            }
            hit_eids[j + 1] = ke;
            hit_cnt[j + 1] = kc;
        }
        for (int i = 1; i < miss_ng; ++i) {
            const int ke = miss_eids_local[i];
            const int kc = miss_cnt[i];
            int j = i - 1;
            while (j >= 0 && miss_eids_local[j] > ke) {
                miss_eids_local[j + 1] = miss_eids_local[j];
                miss_cnt[j + 1] = miss_cnt[j];
                --j;
            }
            miss_eids_local[j + 1] = ke;
            miss_cnt[j + 1] = kc;
        }

        int off = 0;
        hit_bounds[0] = 0;
        lay->hit_ng = static_cast<uint32_t>(hit_ng);
        for (int g = 0; g < hit_ng; ++g) {
            hit_blobs[g] = reinterpret_cast<unsigned long long>(tbl[hit_eids[g]]);
            lay->hit_eids[g] = hit_eids[g];
            lay->hit_counts[g] = hit_cnt[g];
            hit_pos[g] = off;
            off += hit_cnt[g];
            hit_bounds[g + 1] = off;
        }
        // Pad trailing empty segments up to max_slots = n_pairs so fixed-n FP4 GEMM capture skips them cleanly.
        for (int g = hit_ng; g < n_pairs; ++g) {
            hit_blobs[g] = 0ull;
            hit_bounds[g + 1] = off;
        }

        off = 0;
        lay->miss_offsets[0] = 0;
        for (int g = 0; g < miss_ng; ++g) {
            lay->miss_eids[g] = miss_eids_local[g];
            miss_pos[g] = off;
            off += miss_cnt[g];
            lay->miss_offsets[g + 1] = off;
        }

        for (int t = 0; t < T; ++t) lay->miss_mask[t] = 0u;
        for (int p = 0; p < n_pairs; ++p) {
            const int eid = router_ids[p];
            if (eid < 0 || eid >= n_experts) continue;
            const int tok = p / topk;
            const int k = p - tok * topk;
            if (tbl && tbl[eid] != nullptr) {
                for (int g = 0; g < hit_ng; ++g) {
                    if (hit_eids[g] == eid) {
                        const int dst = hit_pos[g]++;
                        hit_ids[dst] = tok;
                        hit_dst_ids[dst] = p;
                        break;
                    }
                }
            } else {
                lay->miss_mask[tok] |= (1u << k);
                for (int g = 0; g < miss_ng; ++g) {
                    if (miss_eids_local[g] == eid) {
                        const int dst = miss_pos[g]++;
                        lay->miss_tokens[dst] = tok;
                        lay->miss_slots[dst] = p;
                        lay->miss_weights[dst] = router_w[p];
                        break;
                    }
                }
            }
        }
        s_miss_ng = miss_ng;
    }
    __syncthreads();

    const int miss_ng = s_miss_ng;
    if (miss_ng > 0) {
        const int total = T * latent_dim;
        if ((total & 3) == 0) {
            const int total4 = total >> 2;
            const float4* src4 = reinterpret_cast<const float4*>(latent_in);
            float4* dst4 = reinterpret_cast<float4*>(lay->latent_in);
            for (int i = threadIdx.x; i < total4; i += blockDim.x) {
                dst4[i] = src4[i];
            }
        } else {
            for (int i = threadIdx.x; i < total; i += blockDim.x) {
                lay->latent_in[i] = latent_in[i];
            }
        }
        __threadfence_system();
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t win_id = *d_win_id;
        moengine::kernels::doorbell_store_release(&lay->seq, (win_id << 8) | static_cast<uint32_t>(miss_ng & 0xff));
    }
}

__global__ void doorbell_combine_hits_f32_kernel(const Hy4Doorbell* __restrict__ d_doorbell, int moe_idx,
                                                 const float* __restrict__ gpu_experts_out,
                                                 const float* __restrict__ weights,
                                                 float* __restrict__ out_latent,
                                                 int T, int K, int dim) {
    __shared__ uint32_t s_mm;
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    if (threadIdx.x == 0) {
        s_mm = ld_global_cv_u32(&d_doorbell->layers[moe_idx].miss_mask[t]);
    }
    __syncthreads();
    const uint32_t mm = s_mm;
    const float* wt = weights + static_cast<size_t>(t) * static_cast<size_t>(K);
    const size_t pair_base = static_cast<size_t>(t) * static_cast<size_t>(K);
    for (int d = static_cast<int>(threadIdx.x); d < dim; d += static_cast<int>(blockDim.x)) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            if (((mm >> k) & 1u) == 0u) {
                const size_t off = (pair_base + static_cast<size_t>(k)) * static_cast<size_t>(dim) + static_cast<size_t>(d);
                acc = fmaf(wt[k], gpu_experts_out[off], acc);
            }
        }
        out_latent[static_cast<size_t>(t) * static_cast<size_t>(dim) + static_cast<size_t>(d)] = acc;
    }
}

__global__ void doorbell_wait_add_f32_kernel(Hy4Doorbell* __restrict__ d_doorbell, int moe_idx,
                                             float* __restrict__ out_latent, int T, int dim,
                                             const uint32_t* __restrict__ d_win_id) {
    __shared__ int s_miss_ng;
    Hy4DoorbellLayer* lay = &d_doorbell->layers[moe_idx];
    if (threadIdx.x == 0) {
        const uint32_t seq_val = moengine::kernels::doorbell_load_relaxed(&lay->seq);
        const int miss_ng = static_cast<int>(seq_val & 0xffu);
        s_miss_ng = miss_ng;
        if (miss_ng > 0) {
            const uint32_t win_id = *d_win_id;
            moengine::kernels::doorbell_spin(&lay->done, win_id, &d_doorbell->abort_flag, 64);
        }
    }
    __syncthreads();
    if (s_miss_ng <= 0) return;

    const int total = T * dim;
    if ((total & 3) == 0) {
        const int total4 = total >> 2;
        float4* dst4 = reinterpret_cast<float4*>(out_latent);
        const float4* src4 = reinterpret_cast<const float4*>(lay->latent_cpu);
        for (int i = threadIdx.x; i < total4; i += blockDim.x) {
            const float4 c = ld_global_cv_f4(&src4[i]);
            float4 g = dst4[i];
            g.x += c.x;
            g.y += c.y;
            g.z += c.z;
            g.w += c.w;
            dst4[i] = g;
        }
    } else {
        for (int i = threadIdx.x; i < total; i += blockDim.x) {
            out_latent[i] += ld_global_cv_f32(&lay->latent_cpu[i]);
        }
    }
}

__global__ void l2_readahead_kernel(const uint32_t* __restrict__ base, size_t n_lines) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    uint32_t acc = 0u;
    for (size_t line = tid; line < n_lines; line += stride) {
        uint32_t v;
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(base + line * 32u));
        acc ^= v;
    }
    if (acc == 0xdeadbeefu && gridDim.x == 0u) {
        __trap();
    }
}

}  // namespace

void hy4_doorbell_plan_and_ring(const int32_t* router_ids, const float* router_w, const float* latent_in,
                                const uint8_t* const* d_expert_table, int moe_idx, int n_experts, int T, int topk,
                                int latent_dim, const uint32_t* d_win_id, unsigned long long* hit_blobs,
                                int32_t* hit_bounds, int32_t* hit_ids, int32_t* hit_dst_ids,
                                Hy4Doorbell* d_doorbell, void* stream) {
    if (T <= 0 || topk <= 0 || !d_doorbell) return;
    doorbell_plan_and_ring_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        router_ids, router_w, latent_in, d_expert_table, moe_idx, n_experts, T, topk, latent_dim, d_win_id,
        hit_blobs, hit_bounds, hit_ids, hit_dst_ids, d_doorbell);
}

void hy4_doorbell_combine_hits_f32(const Hy4Doorbell* d_doorbell, int moe_idx, const float* gpu_experts_out,
                                   const float* weights, float* out_latent, int T, int K, int dim, void* stream) {
    if (T <= 0 || K <= 0 || dim <= 0 || !d_doorbell) return;
    doorbell_combine_hits_f32_kernel<<<static_cast<unsigned>(T), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_doorbell, moe_idx, gpu_experts_out, weights, out_latent, T, K, dim);
}

void hy4_doorbell_wait_add_f32(Hy4Doorbell* d_doorbell, int moe_idx, float* out_latent, int T, int dim,
                               const uint32_t* d_win_id, void* stream) {
    if (T <= 0 || dim <= 0 || !d_doorbell) return;
    doorbell_wait_add_f32_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_doorbell, moe_idx, out_latent, T, dim, d_win_id);
}

void hy4_l2_readahead(const void* ptr, size_t bytes, void* stream) {
    if (!ptr || bytes == 0) return;
    constexpr size_t kMaxBytes = 32ull << 20;
    const size_t clamped = bytes < kMaxBytes ? bytes : kMaxBytes;
    const size_t n_lines = (clamped + 127u) / 128u;
    if (n_lines == 0) return;
    l2_readahead_kernel<<<16, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint32_t*>(ptr), n_lines);
}

}  // namespace moengine::models::hy4flash::kernels
