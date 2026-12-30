#include "models/nemochonk/kernels/nemochonk_kernels.hpp"

#include "moengine/kernels/mxfp4_scale.hpp"
#include "moengine/kernels/pdl.hpp"
#include "moengine/kernels/q8_1_finite.hpp"
#include "moengine/kernels/q8_1_fm.cuh"

#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace moengine::models::nemochonk::kernels {
using moengine::kernels::q8_1_finite;
namespace {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("nemochonk: ") + what + ": " + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ uint32_t ld_global_cv_u32(const volatile uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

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

__device__ __forceinline__ uint32_t doorbell_seq_load(const NemochonkDoorbellLayer* lay) {
    return cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(const_cast<uint32_t&>(lay->seq))
        .load(cuda::memory_order_acquire);
}

__device__ __forceinline__ void doorbell_seq_store(NemochonkDoorbellLayer* lay, uint32_t v) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(lay->seq).store(v, cuda::memory_order_release);
}

__device__ __forceinline__ uint32_t doorbell_done_load(const NemochonkDoorbellLayer* lay) {
    return cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(const_cast<uint32_t&>(lay->done))
        .load(cuda::memory_order_acquire);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

// Q8_1 block: 36 bytes per 32 elements (half2 ds + 32 int8 qs).
struct Q81 {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "Q81 size mismatch");

// Staged Q8_1 block in nibble order (x[0], x[16], x[1], x[17], ...) for dp4a against GGML block_mxfp4.
struct XBlock {
    int4 lo, hi;
    float d;
};

constexpr uint32_t kPos0 = 0x03020100u, kPos1 = 0x0c080604u;  //  0  1  2  3 |  4  6  8  12
constexpr uint32_t kNeg0 = 0xfdfeff00u, kNeg1 = 0xf4f8fafcu;  //  0 -1 -2 -3 | -4 -6 -8 -12

__device__ __forceinline__ int e2m1x4(uint32_t q) {
    const uint32_t pos = __byte_perm(kPos0, kPos1, q);
    const uint32_t neg = __byte_perm(kNeg0, kNeg1, q);
    return static_cast<int>(__byte_perm(pos, neg, 0x3210u | ((q & 0x8888u) >> 1)));
}

__device__ __forceinline__ XBlock load_xblock(const Q81& xb) {
    const int* q = reinterpret_cast<const int*>(xb.qs);
    int w[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int a = q[i], c = q[i + 4];
        w[2 * i] = static_cast<int>(__byte_perm(a, c, 0x5140));
        w[2 * i + 1] = static_cast<int>(__byte_perm(a, c, 0x7362));
    }
    XBlock out;
    out.lo = make_int4(w[0], w[1], w[2], w[3]);
    out.hi = make_int4(w[4], w[5], w[6], w[7]);
    out.d = __low2float(xb.ds);
    return out;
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
__device__ __forceinline__ float mxfp4_row_dot_dp4a(const uint32_t (&w)[ITERS][5], const Q81* __restrict__ x_row,
                                                    int nb, int lane) {
    float acc = 0.0f;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int b = lane + 32 * it;
        if (b >= nb) continue;
        const int sh = (b & 3) * 8;
        const float scale = mxfp4_scale(static_cast<uint8_t>((w[it][0] >> sh) & 0xffu));
        const XBlock xb = load_xblock(x_row[b]);
        const int xw[8] = {xb.lo.x, xb.lo.y, xb.lo.z, xb.lo.w, xb.hi.x, xb.hi.y, xb.hi.z, xb.hi.w};
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t n = __funnelshift_rc(w[it][k], w[it][k + 1], sh + 8);
            s = __dp4a(e2m1x4(n), xw[2 * k], s);
            s = __dp4a(e2m1x4(n >> 16), xw[2 * k + 1], s);
        }
        acc = fmaf(scale * xb.d, static_cast<float>(s), acc);
    }
    return warp_sum(acc);
}

// block_mxfp8 superblock: 4 UE8M0 scales + 128 E4M3 codes = 132 bytes per 128 elements.
struct BlockMxfp8 {
    uint8_t scales[4];
    uint8_t codes[128];
};
static_assert(sizeof(BlockMxfp8) == 132, "BlockMxfp8 size mismatch");

__device__ __forceinline__ float ue8m0_to_f32_mx(uint8_t sb) {
    return sb == 0u ? __uint_as_float(0x00400000u) : __uint_as_float(static_cast<uint32_t>(sb) << 23);
}

// Computes the 2 pair terms (w[i]*x[i] + w[i+16]*x[i+16]) for two adjacent indices in the same FMA order as
// mxfp4_mxfp8_rows_avx2 (so GPU and CPU produce bit-identical 32-element block sums).
__device__ __forceinline__ float2 pair_e2m1x4_e4m3x4(int w4_i8, uint32_t x4_e4m3) {
    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(x4_e4m3 & 0xFFFFu), __NV_E4M3);
    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(x4_e4m3 >> 16), __NV_E4M3);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float w0 = static_cast<float>(static_cast<int8_t>(w4_i8 & 0xFF));
    const float w1 = static_cast<float>(static_cast<int8_t>((w4_i8 >> 8) & 0xFF));
    const float w2 = static_cast<float>(static_cast<int8_t>((w4_i8 >> 16) & 0xFF));
    const float w3 = static_cast<float>(static_cast<int8_t>((w4_i8 >> 24) & 0xFF));
    return make_float2(fmaf(w1, f0.y, w0 * f0.x), fmaf(w3, f1.y, w2 * f1.x));
}

template <int ITERS>
__device__ __forceinline__ float mxfp4_row_dot_mxfp8(const uint32_t (&w)[ITERS][5],
                                                     const BlockMxfp8* __restrict__ x_row, int nb, int lane) {
    float acc = 0.0f;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int b = lane + 32 * it;
        if (b >= nb) continue;
        const int sh = (b & 3) * 8;
        const float sw = mxfp4_scale(static_cast<uint8_t>((w[it][0] >> sh) & 0xffu));
        const BlockMxfp8& sb = x_row[b >> 2];
        const int sub = b & 3;
        const float sx = ue8m0_to_f32_mx(sb.scales[sub]);
        const uint32_t* x32 = reinterpret_cast<const uint32_t*>(sb.codes + sub * 32);
        float t[16];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t n = __funnelshift_rc(w[it][k], w[it][k + 1], sh + 8);
            const uint32_t xa = x32[k];
            const uint32_t xc = x32[k + 4];
            const uint32_t xp0 = __byte_perm(xa, xc, 0x5140u);
            const uint32_t xp1 = __byte_perm(xa, xc, 0x7362u);
            const float2 p0 = pair_e2m1x4_e4m3x4(e2m1x4(n), xp0);
            const float2 p1 = pair_e2m1x4_e4m3x4(e2m1x4(n >> 16), xp1);
            t[4 * k + 0] = p0.x;
            t[4 * k + 1] = p0.y;
            t[4 * k + 2] = p1.x;
            t[4 * k + 3] = p1.y;
        }
        // Reduce 16 pair sums in the exact 4-level binary tree of AVX2 hsum256(p0 + p1).
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = t[i] + t[i + 8];
        const float q0 = v[0] + v[4];
        const float q1 = v[1] + v[5];
        const float q2 = v[2] + v[6];
        const float q3 = v[3] + v[7];
        const float s = (q0 + q2) + (q1 + q3);
        acc = fmaf(sw * sx, s, acc);
    }
    return warp_sum(acc);
}

__global__ void wide_residual_init_kernel(const uint16_t* __restrict__ emb_bf16, float* __restrict__ streams,
                                          int T, int dim, int n_streams) {
    moengine::kernels::pdl_wait();
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(T) * dim;
    if (idx >= total) return;
    int t = static_cast<int>(idx / dim);
    int c = static_cast<int>(idx - static_cast<int64_t>(t) * dim);
    float v = bf16_to_f32(emb_bf16[idx]);
    float* dst = streams + static_cast<int64_t>(t) * n_streams * dim + c;
    for (int s = 0; s < n_streams; ++s) {
        dst[static_cast<int64_t>(s) * dim] = v;
    }
}

__global__ void wide_residual_init_f32_kernel(const float* __restrict__ emb_f32, float* __restrict__ streams,
                                              int T, int dim, int n_streams) {
    moengine::kernels::pdl_wait();
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(T) * dim;
    if (idx >= total) return;
    int t = static_cast<int>(idx / dim);
    int c = static_cast<int>(idx - static_cast<int64_t>(t) * dim);
    float v = emb_f32[idx];
    float* dst = streams + static_cast<int64_t>(t) * n_streams * dim + c;
    for (int s = 0; s < n_streams; ++s) {
        dst[static_cast<int64_t>(s) * dim] = v;
    }
}

__global__ void wide_residual_init_gather_kernel(const uint16_t* __restrict__ emb_bf16,
                                                 const int32_t* __restrict__ tok_ids, float* __restrict__ streams,
                                                 int T, int dim, int vocab_size, int n_streams) {
    moengine::kernels::pdl_wait();
    constexpr int kVec = 8;
    int vecs_per_row = (dim + kVec - 1) / kVec;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(T) * vecs_per_row;
    if (idx >= total) return;
    int t = static_cast<int>(idx / vecs_per_row);
    int j = static_cast<int>(idx - static_cast<int64_t>(t) * vecs_per_row);
    int c0 = j * kVec;
    int n = dim - c0;
    if (n > kVec) n = kVec;
    int32_t tid = tok_ids[t];
    if (tid < 0) tid = 0;
    if (tid >= vocab_size) tid = vocab_size - 1;

    const uint16_t* src = emb_bf16 + static_cast<int64_t>(tid) * dim + c0;
    float v[kVec];
    if (n == kVec && (reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
        const uint4 raw = *reinterpret_cast<const uint4*>(src);
        v[0] = bf16_to_f32(static_cast<uint16_t>(raw.x & 0xffffu));
        v[1] = bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
        v[2] = bf16_to_f32(static_cast<uint16_t>(raw.y & 0xffffu));
        v[3] = bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        v[4] = bf16_to_f32(static_cast<uint16_t>(raw.z & 0xffffu));
        v[5] = bf16_to_f32(static_cast<uint16_t>(raw.z >> 16));
        v[6] = bf16_to_f32(static_cast<uint16_t>(raw.w & 0xffffu));
        v[7] = bf16_to_f32(static_cast<uint16_t>(raw.w >> 16));
    } else {
        for (int k = 0; k < n; ++k) v[k] = bf16_to_f32(src[k]);
    }

    float* dst = streams + static_cast<int64_t>(t) * n_streams * dim + c0;
    for (int s = 0; s < n_streams; ++s) {
        float* d = dst + static_cast<int64_t>(s) * dim;
        for (int k = 0; k < n; ++k) d[k] = v[k];
    }
}

__global__ void emb_gather_bf16_kernel(const uint16_t* __restrict__ emb_mapped,
                                       const int32_t* __restrict__ d_tok, uint16_t* __restrict__ out_bf16,
                                       int dim) {
    moengine::kernels::pdl_wait();
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= dim) return;
    int32_t tid = *d_tok;
    if (tid < 0) tid = 0;
    out_bf16[idx] = emb_mapped[static_cast<int64_t>(tid) * dim + idx];
}

__global__ void wide_residual_read_kernel(const float* __restrict__ streams,
                                          const float* __restrict__ read_logit, float* __restrict__ out, int dim,
                                          int n_streams, int residual_in_fp32) {
    moengine::kernels::pdl_wait();
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    const float* base = streams + static_cast<int64_t>(t) * n_streams * dim;
    float* dst = out + static_cast<int64_t>(t) * dim;

    float factors[8];
    for (int s = 0; s < n_streams; ++s) {
        const float f = sigmoidf(read_logit[s]);
        factors[s] = residual_in_fp32 ? f : bf16_round(f);
    }

    for (int c = tid; c < dim; c += bdim) {
        float mix = 0.0f;
        for (int s = 0; s < n_streams; ++s) {
            mix = fmaf(factors[s], base[static_cast<int64_t>(s) * dim + c], mix);
        }
        dst[c] = residual_in_fp32 ? mix : bf16_round(mix);
    }
}

__global__ void wide_residual_read_rmsnorm_kernel(const float* __restrict__ streams,
                                                  const float* __restrict__ read_logit,
                                                  const float* __restrict__ norm_w, float* __restrict__ out,
                                                  int dim, int n_streams, float eps, int residual_in_fp32) {
    moengine::kernels::pdl_wait();
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    const float* base = streams + static_cast<int64_t>(t) * n_streams * dim;
    float* dst = out + static_cast<int64_t>(t) * dim;

    float factors[8];
    for (int s = 0; s < n_streams; ++s) {
        const float f = sigmoidf(read_logit[s]);
        factors[s] = residual_in_fp32 ? f : bf16_round(f);
    }

    float sum_sq = 0.0f;
    for (int c = tid; c < dim; c += bdim) {
        float mix = 0.0f;
        for (int s = 0; s < n_streams; ++s) {
            mix = fmaf(factors[s], base[static_cast<int64_t>(s) * dim + c], mix);
        }
        float m = residual_in_fp32 ? mix : bf16_round(mix);
        dst[c] = m;
        sum_sq += m * m;
    }

    __shared__ float smem[32];
    int lane = tid & 31;
    int wid = tid >> 5;
    sum_sq = warp_sum(sum_sq);
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
    int n_warps = (bdim + 31) >> 5;
    float total_sq = (tid < n_warps) ? smem[tid] : 0.0f;
    if (wid == 0) {
        total_sq = warp_sum(total_sq);
        if (lane == 0) smem[0] = rsqrtf(total_sq / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int c = tid; c < dim; c += bdim) {
        dst[c] = bf16_round(dst[c] * inv_rms * norm_w[c]);
    }
}

// Column-parallel wide-residual write (#3053): a block per (row, column slice), a thread holding the same
// column's value across every stream (4 columns per thread).  The per-stream gates are computed once per thread
// instead of once per element, and the writes coalesce along the column slice.
constexpr int kWriteThreads = 128;
constexpr int kWritePer = 4;
__global__ void __launch_bounds__(kWriteThreads)
wide_residual_write_kernel(float* __restrict__ streams, const float* __restrict__ update,
                           const float* __restrict__ extra_update, const float* __restrict__ write_logit,
                           const float* __restrict__ retention_logit, float max_forget, int T, int dim,
                           int n_streams) {
    moengine::kernels::pdl_wait();
    const int t = blockIdx.y;
    if (t >= T) return;
    float w_s[8], ret_s[8];
    for (int s = 0; s < n_streams; ++s) {
        w_s[s] = 2.0f * sigmoidf(write_logit[s]);
        ret_s[s] = fmaf(sigmoidf(-retention_logit[s]), -max_forget, 1.0f);
    }
    const int64_t row = static_cast<int64_t>(t) * dim;
    const int c0 = static_cast<int>(blockIdx.x) * kWriteThreads * kWritePer + static_cast<int>(threadIdx.x);
    float* base = streams + static_cast<int64_t>(t) * n_streams * dim;
#pragma unroll
    for (int k = 0; k < kWritePer; ++k) {
        const int c = c0 + k * kWriteThreads;
        if (c >= dim) break;
        const float u = update[row + c] + (extra_update ? extra_update[row + c] : 0.0f);
        for (int s = 0; s < n_streams; ++s) {
            float* p = base + static_cast<int64_t>(s) * dim + c;
            const float x = *p;
            *p = bf16_round(fmaf(u, w_s[s], x * ret_s[s]));
        }
    }
}

// Register-fused latent combine + RMSNorm (#3066): out[r] = rms(base[r] + extra[r]) * norm.  Each block holds one
// row in registers; the sum of squares follows rms_norm_rows' warp-then-block order so the bits match the two calls.
constexpr int kCombineThreads = 256;
constexpr int kCombineMaxVec = 8;
__global__ void __launch_bounds__(kCombineThreads)
latent_combine_norm_kernel(const float* __restrict__ base, const float* __restrict__ extra,
                            const float* __restrict__ norm, float eps, int n, float* __restrict__ out) {
    moengine::kernels::pdl_wait();
    __shared__ float red[kCombineThreads / 32];
    const int t = blockIdx.x;
    const int n4 = n >> 2;
    const float4* br = reinterpret_cast<const float4*>(base + static_cast<size_t>(t) * n);
    const float4* er = extra ? reinterpret_cast<const float4*>(extra + static_cast<size_t>(t) * n) : nullptr;
    float4 v[kCombineMaxVec];
#pragma unroll
    for (int c = 0; c < kCombineMaxVec; ++c) {
        const int i = static_cast<int>(threadIdx.x) + c * kCombineThreads;
        if (i < n4) {
            float4 x = br[i];
            if (er) {
                const float4 y = er[i];
                x.x += y.x;
                x.y += y.y;
                x.z += y.z;
                x.w += y.w;
            }
            v[c] = x;
        }
    }
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < kCombineMaxVec; ++c) {
        const int i = static_cast<int>(threadIdx.x) + c * kCombineThreads;
        if (i < n4) {
            ss = fmaf(v[c].x, v[c].x, ss);
            ss = fmaf(v[c].y, v[c].y, ss);
            ss = fmaf(v[c].z, v[c].z, ss);
            ss = fmaf(v[c].w, v[c].w, ss);
        }
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < kCombineThreads / 32; ++i) tot += red[i];
    const float scale = rsqrtf(tot / static_cast<float>(n) + eps);
    float4* orow = reinterpret_cast<float4*>(out + static_cast<size_t>(t) * n);
#pragma unroll
    for (int c = 0; c < kCombineMaxVec; ++c) {
        const int i = static_cast<int>(threadIdx.x) + c * kCombineThreads;
        if (i < n4) {
            const float4 wv = make_float4(norm[4 * i], norm[4 * i + 1], norm[4 * i + 2], norm[4 * i + 3]);
            orow[i] = make_float4(v[c].x * scale * wv.x, v[c].y * scale * wv.y, v[c].z * scale * wv.z,
                                  v[c].w * scale * wv.w);
        }
    }
}

// Deterministic fixed-order routed-expert combine for the staged MXFP4 decode path: row t's slots are accumulated
// in fixed order 0..k-1 from `experts[(t * k + slot) * width + c]` (rows of experts handled off the card are zero),
// then optional per-token `extra` and RMSNorm are folded in. Each block holds one row in registers, with the same
// sum-of-squares reduction order as latent_combine_norm_kernel.
template <bool DOORBELL>
__global__ void __launch_bounds__(kCombineThreads)
latent_combine_slots_norm_kernel(const float* __restrict__ experts, const float* __restrict__ weights,
                                 const float* __restrict__ extra, const float* __restrict__ norm, int width, int k,
                                 float eps, float* __restrict__ out, NemochonkDoorbell* d_doorbell, int db_slot,
                                 const uint32_t* d_win_id) {
    __shared__ int s_miss_ng;
    __shared__ float red[kCombineThreads / 32];
    moengine::kernels::pdl_wait();
    if constexpr (!DOORBELL) {
        (void) s_miss_ng;
        (void) d_doorbell;
        (void) db_slot;
        (void) d_win_id;
    }
    const int t = blockIdx.x;
    const int n4 = width >> 2;
    const float* row_extra = extra ? extra + static_cast<size_t>(t) * width : nullptr;
    uint32_t miss_mask = 0u;
    const float4* cpu_xrows = nullptr;
    if constexpr (DOORBELL) {
        const NemochonkDoorbellLayer* lay = &d_doorbell->layers[db_slot];
        if (threadIdx.x == 0) {
            const uint32_t win_id = *d_win_id;
            const int miss_ng = static_cast<int>(doorbell_seq_load(lay) & 0xffu);
            s_miss_ng = miss_ng;
            if (miss_ng > 0) {
                while (doorbell_done_load(lay) != win_id && ld_global_cv_u32(&d_doorbell->abort_flag) == 0u) {
                }
            }
        }
        __syncthreads();
        if (s_miss_ng > 0) {
            miss_mask = ld_global_cv_u32(&lay->miss_mask[t]);
            cpu_xrows =
                reinterpret_cast<const float4*>(lay->latent_cpu_slots + static_cast<size_t>(t) * k * width);
        }
        row_extra = nullptr;
    }
    const float* wrow = weights + static_cast<size_t>(t) * k;
    const float4* xrows = reinterpret_cast<const float4*>(experts + static_cast<size_t>(t) * k * width);
    const float4* er = reinterpret_cast<const float4*>(row_extra);
    float4 v[kCombineMaxVec];
#pragma unroll
    for (int c = 0; c < kCombineMaxVec; ++c) {
        const int i = static_cast<int>(threadIdx.x) + c * kCombineThreads;
        if (i < n4) {
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int j = 0; j < k; ++j) {
                const float w = wrow[j];
                const float4 x = (cpu_xrows && ((miss_mask >> j) & 1u))
                                     ? ld_global_cv_f4(cpu_xrows + static_cast<size_t>(j) * n4 + i)
                                     : xrows[static_cast<size_t>(j) * n4 + i];
                acc.x = fmaf(w, x.x, acc.x);
                acc.y = fmaf(w, x.y, acc.y);
                acc.z = fmaf(w, x.z, acc.z);
                acc.w = fmaf(w, x.w, acc.w);
            }
            if (er) {
                const float4 y = er[i];
                acc.x += y.x;
                acc.y += y.y;
                acc.z += y.z;
                acc.w += y.w;
            }
            v[c] = acc;
        }
    }
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < kCombineMaxVec; ++c) {
        const int i = static_cast<int>(threadIdx.x) + c * kCombineThreads;
        if (i < n4) {
            ss = fmaf(v[c].x, v[c].x, ss);
            ss = fmaf(v[c].y, v[c].y, ss);
            ss = fmaf(v[c].z, v[c].z, ss);
            ss = fmaf(v[c].w, v[c].w, ss);
        }
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < kCombineThreads / 32; ++i) tot += red[i];
    const float scale = rsqrtf(tot / static_cast<float>(width) + eps);
    float4* orow = reinterpret_cast<float4*>(out + static_cast<size_t>(t) * width);
#pragma unroll
    for (int c = 0; c < kCombineMaxVec; ++c) {
        const int i = static_cast<int>(threadIdx.x) + c * kCombineThreads;
        if (i < n4) {
            const float4 wv = make_float4(norm[4 * i], norm[4 * i + 1], norm[4 * i + 2], norm[4 * i + 3]);
            orow[i] = make_float4(v[c].x * scale * wv.x, v[c].y * scale * wv.y, v[c].z * scale * wv.z,
                                  v[c].w * scale * wv.w);
        }
    }
}

constexpr int kSteerMaxRank = 16;
constexpr int kSteerThreads = 256;

__global__ void __launch_bounds__(kSteerThreads) steer_apply_rows_kernel(float* __restrict__ y,
                                                                         const float* __restrict__ basis, int dim,
                                                                         int rank, float alpha, bool additive) {
    moengine::kernels::pdl_wait();
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    float* row = y + static_cast<int64_t>(t) * dim;
    if (additive) {
        for (int c = tid; c < dim; c += kSteerThreads) {
            float delta = 0.0f;
            for (int k = 0; k < rank; ++k) delta += basis[static_cast<int64_t>(k) * dim + c];
            row[c] = fmaf(alpha, delta, row[c]);
        }
        return;
    }
    __shared__ float s_red[kSteerThreads / 32];
    __shared__ float s_dot[kSteerMaxRank];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int k = 0; k < rank; ++k) {
        const float* v = basis + static_cast<int64_t>(k) * dim;
        float acc = 0.0f;
        for (int c = tid; c < dim; c += kSteerThreads) acc = fmaf(row[c], v[c], acc);
        acc = warp_sum(acc);
        if (lane == 0) s_red[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            float total = (lane < kSteerThreads / 32) ? s_red[lane] : 0.0f;
            total = warp_sum(total);
            if (lane == 0) s_dot[k] = total;
        }
        __syncthreads();
    }
    for (int c = tid; c < dim; c += kSteerThreads) {
        float delta = 0.0f;
        for (int k = 0; k < rank; ++k) delta = fmaf(s_dot[k], basis[static_cast<int64_t>(k) * dim + c], delta);
        row[c] = fmaf(-alpha, delta, row[c]);
    }
}

__global__ void clamped_relu2_kernel(float* __restrict__ x, int64_t n, float clamp_scale, float inv_scale) {
    moengine::kernels::pdl_wait();
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float c = clamp_scale * tanhf(x[idx] * inv_scale);
    float r = fmaxf(0.0f, c);
    x[idx] = r * r;
}

__global__ void sigmoid_bias_topk_router_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                                int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights,
                                                int n_experts, int topk, float routed_scale) {
    moengine::kernels::pdl_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const float* row = logits + static_cast<int64_t>(t) * n_experts;
    int32_t* out_ids = topk_ids + static_cast<int64_t>(t) * topk;
    float* out_w = topk_weights + static_cast<int64_t>(t) * topk;

    // 32-lane warp-parallel Top-K fast path for n_experts <= 512 (NemoChonk: 512 experts, topk = 10).
    // Preserves exact NaN -> +INF handling, lowest-expert-id tie-breaking, and FP32 sum order (bit-exact).
    if (n_experts <= 512 && topk <= 32) {
        constexpr int kPerLane = 16;
        float keys[kPerLane];
        float scores[kPerLane];
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const int e = lane + i * 32;
            if (e < n_experts) {
                const float sc = sigmoidf(row[e]);
                float ky = sc + (bias ? bias[e] : 0.0f);
                if (isnan(ky)) ky = INFINITY;
                keys[i] = ky;
                scores[i] = sc;
            } else {
                keys[i] = -1e30f;
                scores[i] = 0.0f;
            }
        }

        __shared__ float s_best_scores[32];
        __shared__ int32_t s_best_ids[32];
        for (int k = 0; k < topk; ++k) {
            float bk = -1e30f;
            float bs = 0.0f;
            int32_t be = -1;
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) {
                const int e = lane + i * 32;
                const float ky = keys[i];
                if (ky > bk || (ky == bk && be >= 0 && e < be)) {
                    bk = ky;
                    bs = scores[i];
                    be = e;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ok = __shfl_xor_sync(0xffffffffu, bk, off);
                const float os = __shfl_xor_sync(0xffffffffu, bs, off);
                const int32_t oe = __shfl_xor_sync(0xffffffffu, be, off);
                if (ok > bk || (ok == bk && oe >= 0 && (be < 0 || oe < be))) {
                    bk = ok;
                    bs = os;
                    be = oe;
                }
            }
            if (lane == 0) {
                s_best_ids[k] = be;
                s_best_scores[k] = bs;
            }
            if (be >= 0 && (be & 31) == lane) {
                const int slot = be >> 5;
#pragma unroll
                for (int i = 0; i < kPerLane; ++i) {
                    if (i == slot) keys[i] = -1e30f;
                }
            }
        }
        __syncwarp();
        if (lane == 0) {
            float sum = 0.0f;
            for (int k = 0; k < topk; ++k) sum += s_best_scores[k];
            const float inv_sum = (sum > 0.0f) ? (routed_scale / sum) : 0.0f;
            for (int k = 0; k < topk; ++k) {
                out_ids[k] = s_best_ids[k];
                out_w[k] = s_best_scores[k] * inv_sum;
            }
        }
        return;
    }

    if (lane != 0) return;

    float best_keys[32];
    int32_t best_ids[32];
    float best_scores[32];
    for (int k = 0; k < topk; ++k) {
        best_keys[k] = -1e30f;
        best_ids[k] = -1;
        best_scores[k] = 0.0f;
    }

    for (int e = 0; e < n_experts; ++e) {
        float score = sigmoidf(row[e]);
        float key = score + (bias ? bias[e] : 0.0f);
        if (isnan(key)) key = INFINITY;
        if (key > best_keys[topk - 1]) {
            int pos = topk - 1;
            while (pos > 0 && key > best_keys[pos - 1]) {
                best_keys[pos] = best_keys[pos - 1];
                best_ids[pos] = best_ids[pos - 1];
                best_scores[pos] = best_scores[pos - 1];
                --pos;
            }
            best_keys[pos] = key;
            best_ids[pos] = e;
            best_scores[pos] = score;
        }
    }

    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) sum += best_scores[k];
    float inv_sum = (sum > 0.0f) ? (routed_scale / sum) : 0.0f;
    for (int k = 0; k < topk; ++k) {
        out_ids[k] = best_ids[k];
        out_w[k] = best_scores[k] * inv_sum;
    }
}

// One warp quantizes one 32-element block to Q8_1.
__global__ void quantize_f32_to_q8_1_kernel(const float* __restrict__ x, Q81* __restrict__ out, int total_blocks) {
    moengine::kernels::pdl_wait();
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= total_blocks) return;

    float v = x[static_cast<int64_t>(warp_id) * 32 + lane];
    float amax = warp_max(fabsf(v));
    float d = q8_1_finite(amax / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    q = max(-127, min(127, q));
    float sum = warp_sum(static_cast<float>(q)) * d;
    out[warp_id].qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        out[warp_id].ds = __halves2half2(__float2half(d), __float2half(q8_1_finite(sum)));
    }
}

// Grouped MXFP4 W1 (n_in = 768 -> nb = 24 <= 32, ITERS = 1) + clamped ReLU^2 + fused Q8_1 quantize:
// Each block has 8 warps (256 threads) covering 32 consecutive n_ff rows (4 rows per warp -> 1 Q8_1 block).
// Loads each expert's 4 W1 rows ONCE into registers, dots against every token in the group, and writes Q8_1 directly!
template <int ITERS>
__global__ void mxfp4_expert_w1_grouped_dp4a_kernel(const Q81* __restrict__ x_q8_1,
                                                    const void* const* __restrict__ group_blobs,
                                                    const int32_t* __restrict__ group_offsets,
                                                    const int32_t* __restrict__ group_tokens,
                                                    Q81* __restrict__ h_q8_1, int n_in, int n_ff,
                                                    float clamp_scale, float inv_scale,
                                                    const int32_t* __restrict__ d_n_groups) {
    moengine::kernels::pdl_wait();
    int g = blockIdx.y;
    if (d_n_groups && g >= *d_n_groups) return;
    int blk32 = blockIdx.x;  // 0 .. (n_ff / 32 - 1)
    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;  // 0..7
    int lane = tid & 31;
    int r_base = blk32 * 32 + warp_in_blk * 4;
    if (r_base >= n_ff) return;

    int p0 = group_offsets[g];
    int p1 = group_offsets[g + 1];
    if (p0 >= p1) return;

    int nb = n_in / 32;
    int nb_ff = n_ff / 32;
    const uint8_t* w1 = static_cast<const uint8_t*>(group_blobs[g]);
    const size_t row_bytes = static_cast<size_t>(nb) * 17;

    uint32_t w[4][ITERS][5];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        mxfp4_row_load<ITERS>(w1 + static_cast<size_t>(r_base + k) * row_bytes, nb, lane, w[k]);
    }

    __shared__ float s_h[32];

    for (int p = p0; p < p1; ++p) {
        int tok = group_tokens[p];
        const Q81* x_row = x_q8_1 + static_cast<int64_t>(tok) * nb;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float dot = mxfp4_row_dot_dp4a<ITERS>(w[k], x_row, nb, lane);
            if (lane == 0) {
                float val = 0.0f;
                if (dot > 0.0f) {
                    float c = static_cast<float>(static_cast<double>(clamp_scale) *
                                                 tanh(static_cast<double>(dot) * static_cast<double>(inv_scale)));
                    val = c * c;
                }
                s_h[warp_in_blk * 4 + k] = val;
            }
        }
        __syncthreads();
        if (warp_in_blk == 0) {
            float v = s_h[lane];
            float amax = warp_max(fabsf(v));
            float d = q8_1_finite(amax / 127.0f);
            float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * inv_d);
            q = max(-127, min(127, q));
            float sum = warp_sum(static_cast<float>(q)) * d;
            Q81& dst = h_q8_1[static_cast<int64_t>(p) * nb_ff + blk32];
            dst.qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                dst.ds = __halves2half2(__float2half(d), __float2half(q8_1_finite(sum)));
            }
        }
        __syncthreads();
    }
}

// Grouped MXFP4 W2 (n_ff = 4096 -> nb = 128, ITERS = 4) + weighted atomicAdd into out_latent[tok, r]:
// Loads each expert's W2 row ONCE into registers and dots against every pair in the group!
template <int ITERS>
__global__ void mxfp4_expert_w2_grouped_dp4a_kernel(const Q81* __restrict__ h_q8_1,
                                                    const void* const* __restrict__ group_blobs,
                                                    const int32_t* __restrict__ group_offsets,
                                                    const int32_t* __restrict__ group_tokens,
                                                    const float* __restrict__ group_weights,
                                                    float* __restrict__ out_latent, int n_in, int n_ff,
                                                    size_t w1_bytes, const int32_t* __restrict__ d_n_groups) {
    moengine::kernels::pdl_wait();
    int g = blockIdx.y;
    if (d_n_groups && g >= *d_n_groups) return;
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * (blockDim.x >> 5) + warp_in_blk;
    if (r >= n_in) return;

    int p0 = group_offsets[g];
    int p1 = group_offsets[g + 1];
    if (p0 >= p1) return;

    int nb = n_ff / 32;
    const uint8_t* w2 = static_cast<const uint8_t*>(group_blobs[g]) + w1_bytes;
    const uint8_t* row_ptr = w2 + static_cast<size_t>(r) * static_cast<size_t>(nb) * 17;

    uint32_t w[ITERS][5];
    mxfp4_row_load<ITERS>(row_ptr, nb, lane, w);

    for (int p = p0; p < p1; ++p) {
        int tok = group_tokens[p];
        float dot = mxfp4_row_dot_dp4a<ITERS>(w, h_q8_1 + static_cast<int64_t>(p) * nb, nb, lane);
        if (lane == 0) {
            atomicAdd(out_latent + static_cast<int64_t>(tok) * n_in + r, group_weights[p] * dot);
        }
    }
}

// Grouped MXFP4 W1 x MXFP8 activations + IEEE clamped ReLU^2 + fused block_mxfp8 quantization of H.
// Each block covers 32 consecutive n_ff rows (1 of 4 sub-blocks inside a 128-element BlockMxfp8 superblock).
template <int ITERS>
__global__ void mxfp4_expert_w1_grouped_mxfp8_kernel(const BlockMxfp8* __restrict__ x_mxfp8,
                                                     const void* const* __restrict__ group_blobs,
                                                     const int32_t* __restrict__ group_offsets,
                                                     const int32_t* __restrict__ group_tokens,
                                                     BlockMxfp8* __restrict__ h_mxfp8, int n_in, int n_ff,
                                                     float clamp_scale, float inv_scale,
                                                     const int32_t* __restrict__ d_n_groups) {
    moengine::kernels::pdl_wait();
    int g = blockIdx.y;
    if (d_n_groups && g >= *d_n_groups) return;
    int blk32 = blockIdx.x;  // 0 .. (n_ff / 32 - 1)
    int tid = threadIdx.x;
    int warp_in_blk = tid >> 5;  // 0..7
    int lane = tid & 31;
    int r_base = blk32 * 32 + warp_in_blk * 4;
    if (r_base >= n_ff) return;

    int p0 = group_offsets[g];
    int p1 = group_offsets[g + 1];
    if (p0 >= p1) return;

    int nb = n_in / 32;
    int nsb_in = n_in / 128;
    int nsb_ff = n_ff / 128;
    const uint8_t* w1 = static_cast<const uint8_t*>(group_blobs[g]);
    const size_t row_bytes = static_cast<size_t>(nb) * 17;

    uint32_t w[4][ITERS][5];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        mxfp4_row_load<ITERS>(w1 + static_cast<size_t>(r_base + k) * row_bytes, nb, lane, w[k]);
    }

    __shared__ float s_h[32];

    for (int p = p0; p < p1; ++p) {
        int tok = group_tokens[p];
        const BlockMxfp8* x_row = x_mxfp8 + static_cast<int64_t>(tok) * nsb_in;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float dot = mxfp4_row_dot_mxfp8<ITERS>(w[k], x_row, nb, lane);
            if (lane == 0) {
                float val = 0.0f;
                if (dot > 0.0f) {
                    float c = static_cast<float>(static_cast<double>(clamp_scale) *
                                                 tanh(static_cast<double>(dot) * static_cast<double>(inv_scale)));
                    val = c * c;
                }
                s_h[warp_in_blk * 4 + k] = val;
            }
        }
        __syncthreads();
        if (warp_in_blk == 0) {
            float v = s_h[lane];
            float amax = warp_max(fabsf(v));
            uint8_t sb = 0u;
            float inv = 0.0f;
            if (amax > 0.0f) {
                const float ratio = amax * (1.0f / 448.0f);
                const uint32_t bits = __float_as_uint(ratio);
                int e = static_cast<int>((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                if (e < -127) e = -127;
                if (e > 127) e = 127;
                sb = static_cast<uint8_t>(e + 127);
                inv = sb == 0u ? __uint_as_float(0x7F000000u)
                               : __uint_as_float(static_cast<uint32_t>(254 - sb) << 23);
            }
            const uint8_t code = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3));
            BlockMxfp8& dst = h_mxfp8[static_cast<int64_t>(p) * nsb_ff + (blk32 >> 2)];
            const int sub = blk32 & 3;
            dst.codes[sub * 32 + lane] = code;
            if (lane == 0) dst.scales[sub] = sb;
        }
        __syncthreads();
    }
}

template <int ITERS>
__global__ void mxfp4_expert_w2_grouped_mxfp8_kernel(const BlockMxfp8* __restrict__ h_mxfp8,
                                                     const void* const* __restrict__ group_blobs,
                                                     const int32_t* __restrict__ group_offsets,
                                                     const int32_t* __restrict__ group_tokens,
                                                     const float* __restrict__ group_weights,
                                                     float* __restrict__ out_latent, int n_in, int n_ff,
                                                     size_t w1_bytes, const int32_t* __restrict__ d_n_groups,
                                                     const int32_t* __restrict__ group_slots,
                                                     float* __restrict__ out_slots) {
    moengine::kernels::pdl_wait();
    int g = blockIdx.y;
    if (d_n_groups && g >= *d_n_groups) return;
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * (blockDim.x >> 5) + warp_in_blk;
    if (r >= n_in) return;

    int p0 = group_offsets[g];
    int p1 = group_offsets[g + 1];
    if (p0 >= p1) return;

    int nb = n_ff / 32;
    int nsb_ff = n_ff / 128;
    const uint8_t* w2 = static_cast<const uint8_t*>(group_blobs[g]) + w1_bytes;
    const uint8_t* row_ptr = w2 + static_cast<size_t>(r) * static_cast<size_t>(nb) * 17;

    uint32_t w[ITERS][5];
    mxfp4_row_load<ITERS>(row_ptr, nb, lane, w);

    for (int p = p0; p < p1; ++p) {
        int tok = group_tokens[p];
        float dot = mxfp4_row_dot_mxfp8<ITERS>(w, h_mxfp8 + static_cast<int64_t>(p) * nsb_ff, nb, lane);
        if (lane == 0) {
            if (out_slots != nullptr) {
                const int slot = group_slots != nullptr ? group_slots[p] : tok;
                out_slots[static_cast<int64_t>(slot) * n_in + r] = dot;
            } else {
                atomicAdd(out_latent + static_cast<int64_t>(tok) * n_in + r, group_weights[p] * dot);
            }
        }
    }
}

__global__ void scatter_rows_to_slots_kernel(const float* __restrict__ src_rows,
                                            const int32_t* __restrict__ dst_slots, float* __restrict__ out_slots,
                                            int n_pairs, int latent_dim) {
    moengine::kernels::pdl_wait();
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(n_pairs) * latent_dim;
    if (idx >= total) return;
    int p = static_cast<int>(idx / latent_dim);
    int c = static_cast<int>(idx % latent_dim);
    int slot = dst_slots[p];
    out_slots[static_cast<int64_t>(slot) * latent_dim + c] = src_rows[idx];
}

__global__ void doorbell_plan_and_ring_kernel(const int32_t* __restrict__ router_ids,
                                              const float* __restrict__ router_w,
                                              const float* __restrict__ latent_in,
                                              const void* const* __restrict__ d_expert_table, int moe_idx,
                                              int db_slot, int n_experts, int T, int topk, int latent_dim,
                                              const uint32_t* __restrict__ d_win_id, const void** __restrict__ hit_blobs,
                                              int32_t* __restrict__ hit_offsets, int32_t* __restrict__ hit_tokens,
                                              int32_t* __restrict__ hit_slots, float* __restrict__ hit_weights,
                                              int32_t* __restrict__ d_hit_ng, NemochonkDoorbell* d_doorbell) {
    moengine::kernels::pdl_wait();
    __shared__ int s_miss_ng;
    __shared__ int hit_eids[kDoorbellMaxPairs];
    __shared__ int hit_cnt[kDoorbellMaxPairs];
    __shared__ int hit_pos[kDoorbellMaxPairs];
    __shared__ int miss_eids_local[kDoorbellMaxPairs];
    __shared__ int miss_cnt[kDoorbellMaxPairs];
    __shared__ int miss_pos[kDoorbellMaxPairs];
    NemochonkDoorbellLayer* lay = &d_doorbell->layers[db_slot];

    if (threadIdx.x == 0) {
        const void* const* tbl = d_expert_table + static_cast<size_t>(moe_idx) * n_experts;
        int n_pairs = T * topk;
        int hit_ng = 0;
        int miss_ng = 0;

        // First pass: collect unique hit/miss experts and counts (n_pairs <= kDoorbellMaxPairs).
        for (int p = 0; p < n_pairs; ++p) {
            int eid = router_ids[p];
            if (tbl[eid] != nullptr) {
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

        // Prefix sums for hit & miss groups.
        int off = 0;
        hit_offsets[0] = 0;
        lay->hit_ng = static_cast<uint32_t>(hit_ng);
        for (int g = 0; g < hit_ng; ++g) {
            hit_blobs[g] = tbl[hit_eids[g]];
            lay->hit_eids[g] = hit_eids[g];
            hit_pos[g] = off;
            off += hit_cnt[g];
            hit_offsets[g + 1] = off;
        }
        *d_hit_ng = hit_ng;

        off = 0;
        lay->miss_offsets[0] = 0;
        for (int g = 0; g < miss_ng; ++g) {
            lay->miss_eids[g] = miss_eids_local[g];
            miss_pos[g] = off;
            off += miss_cnt[g];
            lay->miss_offsets[g + 1] = off;
        }

        // Second pass: scatter tokens & weights into grouped arrays and record per-token CPU miss bitmask.
        for (int t = 0; t < T; ++t) lay->miss_mask[t] = 0u;
        for (int p = 0; p < n_pairs; ++p) {
            int eid = router_ids[p];
            int tok = p / topk;
            float w = router_w[p];
            if (tbl[eid] != nullptr) {
                for (int g = 0; g < hit_ng; ++g) {
                    if (hit_eids[g] == eid) {
                        int dst = hit_pos[g]++;
                        hit_tokens[dst] = tok;
                        hit_slots[dst] = p;
                        hit_weights[dst] = w;
                        break;
                    }
                }
            } else {
                lay->miss_mask[tok] |= (1u << (p - tok * topk));
                for (int g = 0; g < miss_ng; ++g) {
                    if (miss_eids_local[g] == eid) {
                        int dst = miss_pos[g]++;
                        lay->miss_tokens[dst] = tok;
                        lay->miss_slots[dst] = p;
                        lay->miss_weights[dst] = w;
                        break;
                    }
                }
            }
        }
        s_miss_ng = miss_ng;
    }
    __syncthreads();

    int miss_ng = s_miss_ng;
    if (miss_ng > 0) {
        int total = T * latent_dim;
        for (int i = threadIdx.x; i < total; i += blockDim.x) {
            lay->latent_in[i] = latent_in[i];
        }
        // Publish every thread's mapped-host writes before thread 0 releases the doorbell seq.
        __threadfence_system();
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        __threadfence_system();
        uint32_t win_id = *d_win_id;
        doorbell_seq_store(lay, (win_id << 8) | static_cast<uint32_t>(miss_ng & 0xff));
    }
}

__global__ void doorbell_wait_and_add_kernel(NemochonkDoorbell* d_doorbell, int moe_idx, int T, int latent_dim,
                                             const uint32_t* __restrict__ d_win_id, float* __restrict__ out_latent) {
    moengine::kernels::pdl_wait();
    __shared__ int s_miss_ng;
    NemochonkDoorbellLayer* lay = &d_doorbell->layers[moe_idx];
    if (threadIdx.x == 0) {
        uint32_t win_id = *d_win_id;
        uint32_t seq_val = doorbell_seq_load(lay);
        int miss_ng = static_cast<int>(seq_val & 0xffu);
        s_miss_ng = miss_ng;
        if (miss_ng > 0) {
            while (doorbell_done_load(lay) != win_id && ld_global_cv_u32(&d_doorbell->abort_flag) == 0u) {
            }
        }
    }
    __syncthreads();
    if (s_miss_ng > 0) {
        int total = T * latent_dim;
        for (int i = threadIdx.x; i < total; i += blockDim.x) {
            out_latent[i] += ld_global_cv_f32(&lay->latent_cpu[i]);
        }
    }
}

}  // namespace

void wide_residual_init(const uint16_t* emb_bf16, float* streams, int T, int dim, int n_streams, void* stream) {
    if (T <= 0 || dim <= 0 || n_streams <= 0) return;
    int64_t total = static_cast<int64_t>(T) * dim;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    moengine::kernels::launch_pdl(wide_residual_init_kernel, blocks, threads, 0, static_cast<cudaStream_t>(stream), emb_bf16, streams, T, dim, n_streams);
    check_cuda(cudaGetLastError(), "wide_residual_init");
}

void wide_residual_init_f32(const float* emb_f32, float* streams, int T, int dim, int n_streams, void* stream) {
    if (T <= 0 || dim <= 0 || n_streams <= 0) return;
    int64_t total = static_cast<int64_t>(T) * dim;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    moengine::kernels::launch_pdl(wide_residual_init_f32_kernel, blocks, threads, 0, static_cast<cudaStream_t>(stream), emb_f32, streams, T, dim, n_streams);
    check_cuda(cudaGetLastError(), "wide_residual_init_f32");
}

void wide_residual_init_gather(const uint16_t* emb_bf16, const int32_t* tok_ids, float* streams, int T, int dim,
                               int vocab_size, int n_streams, void* stream) {
    if (T <= 0 || dim <= 0 || n_streams <= 0 || vocab_size <= 0) return;
    int vecs_per_row = (dim + 7) / 8;
    int64_t total = static_cast<int64_t>(T) * vecs_per_row;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    moengine::kernels::launch_pdl(wide_residual_init_gather_kernel, blocks, threads, 0, static_cast<cudaStream_t>(stream), emb_bf16, tok_ids, streams, T, dim, vocab_size, n_streams);
    check_cuda(cudaGetLastError(), "wide_residual_init_gather");
}

void emb_gather_bf16(const uint16_t* emb_mapped, const int32_t* d_tok, uint16_t* out_bf16, int dim, void* stream) {
    if (dim <= 0 || !emb_mapped || !d_tok || !out_bf16) return;
    int threads = 256;
    int blocks = (dim + threads - 1) / threads;
    moengine::kernels::launch_pdl(emb_gather_bf16_kernel, blocks, threads, 0, static_cast<cudaStream_t>(stream), emb_mapped, d_tok, out_bf16,
                                                                                     dim);
    check_cuda(cudaGetLastError(), "emb_gather_bf16");
}

void wide_residual_read(const float* streams, const float* read_logit, float* out, int T, int dim, int n_streams,
                        void* stream, bool residual_in_fp32) {
    if (T <= 0 || dim <= 0) return;
    int threads = 256;
    moengine::kernels::launch_pdl(wide_residual_read_kernel, T, threads, 0, static_cast<cudaStream_t>(stream), streams, read_logit, out, dim,
                                  n_streams, residual_in_fp32 ? 1 : 0);
    check_cuda(cudaGetLastError(), "wide_residual_read");
}

void wide_residual_read_rmsnorm(const float* streams, const float* read_logit, const float* norm_w, float* out,
                                int T, int dim, int n_streams, float eps, void* stream, bool residual_in_fp32) {
    if (T <= 0 || dim <= 0) return;
    int threads = 256;
    moengine::kernels::launch_pdl(wide_residual_read_rmsnorm_kernel, T, threads, 0, static_cast<cudaStream_t>(stream), streams, read_logit, norm_w, out, dim, n_streams, eps,
                                  residual_in_fp32 ? 1 : 0);
    check_cuda(cudaGetLastError(), "wide_residual_read_rmsnorm");
}

void wide_residual_write(float* streams, const float* update, const float* extra_update, const float* write_logit,
                         const float* retention_logit, float max_forget, int T, int dim, int n_streams, void* stream) {
    if (T <= 0 || dim <= 0) return;
    const int span = kWriteThreads * kWritePer;
    dim3 grid(static_cast<unsigned>((dim + span - 1) / span), static_cast<unsigned>(T));
    moengine::kernels::launch_pdl(wide_residual_write_kernel, grid, kWriteThreads, 0, static_cast<cudaStream_t>(stream), streams, update, extra_update, write_logit, retention_logit, max_forget, T, dim, n_streams);
    check_cuda(cudaGetLastError(), "wide_residual_write");
}

void latent_combine_norm(const float* base, const float* extra, const float* norm, int rows, int width, float eps,
                         float* out, void* stream) {
    if (rows <= 0 || width <= 0) return;
    moengine::kernels::launch_pdl(latent_combine_norm_kernel, static_cast<unsigned>(rows), kCombineThreads, 0, static_cast<cudaStream_t>(stream), base, extra, norm, eps, width, out);
    check_cuda(cudaGetLastError(), "latent_combine_norm");
}

void latent_combine_slots_norm(const float* experts, const float* weights, const float* extra, const float* norm,
                               int rows, int width, int k, float eps, float* out, void* stream) {
    if (rows <= 0 || width <= 0 || k <= 0) return;
    moengine::kernels::launch_pdl(latent_combine_slots_norm_kernel<false>, static_cast<unsigned>(rows), kCombineThreads,
                                0, static_cast<cudaStream_t>(stream), experts, weights, extra, norm, width, k, eps,
                                out, static_cast<NemochonkDoorbell*>(nullptr), 0,
                                static_cast<const uint32_t*>(nullptr));
    check_cuda(cudaGetLastError(), "latent_combine_slots_norm");
}

void doorbell_wait_combine_slots_norm(NemochonkDoorbell* d_doorbell, int db_slot, const float* experts,
                                      const float* weights, const float* norm, int rows, int width, int k,
                                      const uint32_t* d_win_id, float eps, float* out, void* stream) {
    if (rows <= 0 || width <= 0 || k <= 0) return;
    // Plain launch: this kernel follows a cross-stream join wait and must see d_experts_out_ before combining.
    latent_combine_slots_norm_kernel<true><<<static_cast<unsigned>(rows), kCombineThreads, 0,
                                             static_cast<cudaStream_t>(stream)>>>(
        experts, weights, nullptr, norm, width, k, eps, out, d_doorbell, db_slot, d_win_id);
    check_cuda(cudaGetLastError(), "doorbell_wait_combine_slots_norm");
}

void steer_apply_rows(float* y, const float* basis, int T, int dim, int rank, float alpha, bool additive, void* stream) {
    if (T <= 0 || dim <= 0 || rank <= 0 || alpha == 0.0f) return;
    if (y == nullptr || basis == nullptr) throw std::runtime_error("nemochonk: steer_apply_rows: null pointer");
    if (rank > kSteerMaxRank) throw std::runtime_error("nemochonk: steer_apply_rows: rank above 16");
    moengine::kernels::launch_pdl(steer_apply_rows_kernel, T, kSteerThreads, 0, static_cast<cudaStream_t>(stream), y, basis, dim, rank, alpha, additive);
    check_cuda(cudaGetLastError(), "steer_apply_rows");
}

void clamped_relu2_inplace(float* x, int64_t n, float clamp_scale, void* stream) {
    if (n <= 0) return;
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    moengine::kernels::launch_pdl(clamped_relu2_kernel, blocks, threads, 0, static_cast<cudaStream_t>(stream), x, n, clamp_scale, 1.0f / clamp_scale);
    check_cuda(cudaGetLastError(), "clamped_relu2_inplace");
}

// One warp per 32-element block: transform each lane's value exactly as clamped_relu2_kernel does, then write the
// block with native_quantize_q8_1's fast-math instructions (q8_1_fm.cuh). ReLU^2 keeps every value >= 0 and finite.
__global__ void clamped_relu2_to_q8_1_kernel(const float* __restrict__ x, moengine::kernels::Q81Fm* __restrict__ out,
                                             int64_t total_blocks, float clamp_scale, float inv_scale) {
    moengine::kernels::pdl_wait();
    const int64_t block = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (block >= total_blocks) return;
    const float v = x[block * 32 + lane];
    const float c = clamp_scale * tanhf(v * inv_scale);
    const float r = fmaxf(0.0f, c);
    moengine::kernels::q8_1_store_fm(r * r, out, static_cast<size_t>(block), lane);
}

void clamped_relu2_to_q8_1(const float* x, void* q8_1_out, int64_t n, float clamp_scale, void* stream) {
    if (n <= 0) return;
    const int64_t total_blocks = n / 32;
    if (total_blocks <= 0) return;
    constexpr int kWarpsPerBlock = 8;
    const int threads = kWarpsPerBlock * 32;
    const int blocks = static_cast<int>((total_blocks + kWarpsPerBlock - 1) / kWarpsPerBlock);
    moengine::kernels::launch_pdl(clamped_relu2_to_q8_1_kernel, blocks, threads, 0, static_cast<cudaStream_t>(stream), x, static_cast<moengine::kernels::Q81Fm*>(q8_1_out), total_blocks, clamp_scale, 1.0f / clamp_scale);
    check_cuda(cudaGetLastError(), "clamped_relu2_to_q8_1");
}

void sigmoid_bias_topk_router(const float* logits, const float* bias, int32_t* topk_ids, float* topk_weights,
                              int T, int n_experts, int topk, float routed_scale, void* stream) {
    if (T <= 0) return;
    moengine::kernels::launch_pdl(sigmoid_bias_topk_router_kernel, T, 32, 0, static_cast<cudaStream_t>(stream), logits, bias, topk_ids, topk_weights, n_experts, topk, routed_scale);
    check_cuda(cudaGetLastError(), "sigmoid_bias_topk_router");
}

void quantize_f32_to_q8_1(const float* x, void* q8_1_out, int rows, int cols, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    int total_blocks = rows * (cols / 32);
    constexpr int kWarpsPerBlock = 8;
    int threads = kWarpsPerBlock * 32;
    int blocks = (total_blocks + kWarpsPerBlock - 1) / kWarpsPerBlock;
    moengine::kernels::launch_pdl(quantize_f32_to_q8_1_kernel, blocks, threads, 0, static_cast<cudaStream_t>(stream), x, static_cast<Q81*>(q8_1_out), total_blocks);
    check_cuda(cudaGetLastError(), "quantize_f32_to_q8_1");
}

void mxfp4_expert_w1_grouped_dp4a(const void* x_q8_1, const void* const* group_blobs, const int32_t* group_offsets,
                                  const int32_t* group_tokens, void* h_q8_1, int n_groups, int n_in, int n_ff,
                                  float clamp_scale, void* stream, const int32_t* d_n_groups) {
    if (n_groups <= 0) return;
    constexpr int kWarpsPerBlock = 8;
    dim3 block(kWarpsPerBlock * 32);
    dim3 grid(n_ff / 32, n_groups);
    int nb = n_in / 32;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    if (nb <= 32) {
        moengine::kernels::launch_pdl(mxfp4_expert_w1_grouped_dp4a_kernel<1>, grid, block, 0, cu, static_cast<const Q81*>(x_q8_1), group_blobs, group_offsets, group_tokens, static_cast<Q81*>(h_q8_1), n_in,
            n_ff, clamp_scale, 1.0f / clamp_scale, d_n_groups);
    } else if (nb <= 64) {
        moengine::kernels::launch_pdl(mxfp4_expert_w1_grouped_dp4a_kernel<2>, grid, block, 0, cu, static_cast<const Q81*>(x_q8_1), group_blobs, group_offsets, group_tokens, static_cast<Q81*>(h_q8_1), n_in,
            n_ff, clamp_scale, 1.0f / clamp_scale, d_n_groups);
    } else {
        moengine::kernels::launch_pdl(mxfp4_expert_w1_grouped_dp4a_kernel<4>, grid, block, 0, cu, static_cast<const Q81*>(x_q8_1), group_blobs, group_offsets, group_tokens, static_cast<Q81*>(h_q8_1), n_in,
            n_ff, clamp_scale, 1.0f / clamp_scale, d_n_groups);
    }
    check_cuda(cudaGetLastError(), "mxfp4_expert_w1_grouped_dp4a");
}

void mxfp4_expert_w2_grouped_dp4a(const void* h_q8_1, const void* const* group_blobs, const int32_t* group_offsets,
                                  const int32_t* group_tokens, const float* group_weights, float* out_latent,
                                  int n_groups, int n_in, int n_ff, size_t w1_bytes, void* stream,
                                  const int32_t* d_n_groups) {
    if (n_groups <= 0) return;
    constexpr int kWarpsPerBlock = 8;
    dim3 block(kWarpsPerBlock * 32);
    dim3 grid((n_in + kWarpsPerBlock - 1) / kWarpsPerBlock, n_groups);
    int nb = n_ff / 32;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    if (nb <= 64) {
        moengine::kernels::launch_pdl(mxfp4_expert_w2_grouped_dp4a_kernel<2>, grid, block, 0, cu, static_cast<const Q81*>(h_q8_1), group_blobs, group_offsets, group_tokens, group_weights, out_latent, n_in,
            n_ff, w1_bytes, d_n_groups);
    } else if (nb <= 128) {
        moengine::kernels::launch_pdl(mxfp4_expert_w2_grouped_dp4a_kernel<4>, grid, block, 0, cu, static_cast<const Q81*>(h_q8_1), group_blobs, group_offsets, group_tokens, group_weights, out_latent, n_in,
            n_ff, w1_bytes, d_n_groups);
    } else {
        moengine::kernels::launch_pdl(mxfp4_expert_w2_grouped_dp4a_kernel<8>, grid, block, 0, cu, static_cast<const Q81*>(h_q8_1), group_blobs, group_offsets, group_tokens, group_weights, out_latent, n_in,
            n_ff, w1_bytes, d_n_groups);
    }
    check_cuda(cudaGetLastError(), "mxfp4_expert_w2_grouped_dp4a");
}

void mxfp4_expert_w1_grouped_mxfp8(const void* x_mxfp8, const void* const* group_blobs, const int32_t* group_offsets,
                                   const int32_t* group_tokens, void* h_mxfp8, int n_groups, int n_in, int n_ff,
                                   float clamp_scale, void* stream, const int32_t* d_n_groups) {
    if (n_groups <= 0) return;
    constexpr int kWarpsPerBlock = 8;
    dim3 block(kWarpsPerBlock * 32);
    dim3 grid(n_ff / 32, n_groups);
    int nb = n_in / 32;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    if (nb <= 32) {
        moengine::kernels::launch_pdl(mxfp4_expert_w1_grouped_mxfp8_kernel<1>, grid, block, 0, cu,
                                      static_cast<const BlockMxfp8*>(x_mxfp8), group_blobs, group_offsets,
                                      group_tokens, static_cast<BlockMxfp8*>(h_mxfp8), n_in, n_ff, clamp_scale,
                                      1.0f / clamp_scale, d_n_groups);
    } else if (nb <= 64) {
        moengine::kernels::launch_pdl(mxfp4_expert_w1_grouped_mxfp8_kernel<2>, grid, block, 0, cu,
                                      static_cast<const BlockMxfp8*>(x_mxfp8), group_blobs, group_offsets,
                                      group_tokens, static_cast<BlockMxfp8*>(h_mxfp8), n_in, n_ff, clamp_scale,
                                      1.0f / clamp_scale, d_n_groups);
    } else {
        moengine::kernels::launch_pdl(mxfp4_expert_w1_grouped_mxfp8_kernel<4>, grid, block, 0, cu,
                                      static_cast<const BlockMxfp8*>(x_mxfp8), group_blobs, group_offsets,
                                      group_tokens, static_cast<BlockMxfp8*>(h_mxfp8), n_in, n_ff, clamp_scale,
                                      1.0f / clamp_scale, d_n_groups);
    }
    check_cuda(cudaGetLastError(), "mxfp4_expert_w1_grouped_mxfp8");
}

void mxfp4_expert_w2_grouped_mxfp8(const void* h_mxfp8, const void* const* group_blobs, const int32_t* group_offsets,
                                   const int32_t* group_tokens, const float* group_weights, float* out_latent,
                                   int n_groups, int n_in, int n_ff, size_t w1_bytes, void* stream,
                                   const int32_t* d_n_groups, const int32_t* group_slots, float* out_slots) {
    if (n_groups <= 0) return;
    constexpr int kWarpsPerBlock = 8;
    dim3 block(kWarpsPerBlock * 32);
    dim3 grid((n_in + kWarpsPerBlock - 1) / kWarpsPerBlock, n_groups);
    int nb = n_ff / 32;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    if (nb <= 64) {
        moengine::kernels::launch_pdl(mxfp4_expert_w2_grouped_mxfp8_kernel<2>, grid, block, 0, cu,
                                      static_cast<const BlockMxfp8*>(h_mxfp8), group_blobs, group_offsets,
                                      group_tokens, group_weights, out_latent, n_in, n_ff, w1_bytes, d_n_groups,
                                      group_slots, out_slots);
    } else if (nb <= 128) {
        moengine::kernels::launch_pdl(mxfp4_expert_w2_grouped_mxfp8_kernel<4>, grid, block, 0, cu,
                                      static_cast<const BlockMxfp8*>(h_mxfp8), group_blobs, group_offsets,
                                      group_tokens, group_weights, out_latent, n_in, n_ff, w1_bytes, d_n_groups,
                                      group_slots, out_slots);
    } else {
        moengine::kernels::launch_pdl(mxfp4_expert_w2_grouped_mxfp8_kernel<8>, grid, block, 0, cu,
                                      static_cast<const BlockMxfp8*>(h_mxfp8), group_blobs, group_offsets,
                                      group_tokens, group_weights, out_latent, n_in, n_ff, w1_bytes, d_n_groups,
                                      group_slots, out_slots);
    }
    check_cuda(cudaGetLastError(), "mxfp4_expert_w2_grouped_mxfp8");
}

void scatter_rows_to_slots(const float* src_rows, const int32_t* dst_slots, float* out_slots, int n_pairs,
                           int latent_dim, void* stream) {
    if (n_pairs <= 0 || latent_dim <= 0) return;
    int64_t total = static_cast<int64_t>(n_pairs) * latent_dim;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    moengine::kernels::launch_pdl(scatter_rows_to_slots_kernel, blocks, threads, 0,
                                  static_cast<cudaStream_t>(stream), src_rows, dst_slots, out_slots, n_pairs,
                                  latent_dim);
    check_cuda(cudaGetLastError(), "scatter_rows_to_slots");
}

void doorbell_plan_and_ring(const int32_t* router_ids, const float* router_w, const float* latent_in,
                            const void* const* d_expert_table, int moe_idx, int n_experts, int T, int topk,
                            int latent_dim, const uint32_t* d_win_id, const void** hit_blobs, int32_t* hit_offsets,
                            int32_t* hit_tokens, int32_t* hit_slots, float* hit_weights, int32_t* d_hit_ng,
                            NemochonkDoorbell* d_doorbell, void* stream, int db_slot) {
    const int slot = (db_slot >= 0) ? db_slot : moe_idx;
    moengine::kernels::launch_pdl(doorbell_plan_and_ring_kernel, 1, 256, 0, static_cast<cudaStream_t>(stream), router_ids, router_w, latent_in, d_expert_table, moe_idx, slot, n_experts, T, topk, latent_dim, d_win_id,
        hit_blobs, hit_offsets, hit_tokens, hit_slots, hit_weights, d_hit_ng, d_doorbell);
    check_cuda(cudaGetLastError(), "doorbell_plan_and_ring");
}

void doorbell_wait_and_add(NemochonkDoorbell* d_doorbell, int db_slot, int T, int latent_dim, const uint32_t* d_win_id,
                           float* out_latent, void* stream) {
    // Plain launch: the wait kernel follows the routed-expert join and spins on the host-mapped doorbell.
    doorbell_wait_and_add_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_doorbell, db_slot, T, latent_dim, d_win_id, out_latent);
    check_cuda(cudaGetLastError(), "doorbell_wait_and_add");
}

}  // namespace moengine::models::nemochonk::kernels
