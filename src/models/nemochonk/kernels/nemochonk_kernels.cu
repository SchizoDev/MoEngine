#include "models/nemochonk/kernels/nemochonk_kernels.hpp"
#include "moengine/core/slot_modifiers.hpp"

#include "moengine/kernels/mxfp4_scale.hpp"
#include "moengine/kernels/pdl.hpp"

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

constexpr uint32_t kPos0 = 0x03020100u, kPos1 = 0x0c080604u;  //  0  1  2  3 |  4  6  8  12
constexpr uint32_t kNeg0 = 0xfdfeff00u, kNeg1 = 0xf4f8fafcu;  //  0 -1 -2 -3 | -4 -6 -8 -12

__device__ __forceinline__ int e2m1x4(uint32_t q) {
    const uint32_t pos = __byte_perm(kPos0, kPos1, q);
    const uint32_t neg = __byte_perm(kNeg0, kNeg1, q);
    return static_cast<int>(__byte_perm(pos, neg, 0x3210u | ((q & 0x8888u) >> 1)));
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
        const BlockMxfp8& sb = x_row[b >> 2];
        const int sub = b & 3;
        const uint8_t sc_x = sb.scales[sub];
        if (sc_x == 0u) continue;
        const int sh = (b & 3) * 8;
        const float sw = mxfp4_scale(static_cast<uint8_t>((w[it][0] >> sh) & 0xffu));
        const float sx = ue8m0_to_f32_mx(sc_x);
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

    __shared__ float smem[32];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = (bdim + 31) >> 5;

    // Fast register-cached float4 path (NemoChonk dim=3072, bdim=256 => 3 float4/thread): zero dst global roundtrip.
    constexpr int kMaxVecPerThread = 4;
    if ((dim & 3) == 0 && (dim >> 2) <= bdim * kMaxVecPerThread) {
        const int dim4 = dim >> 2;
        const float4* base4 = reinterpret_cast<const float4*>(base);
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        float4 reg[kMaxVecPerThread];
        float sum_sq = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxVecPerThread; ++k) {
            const int v = tid + k * bdim;
            if (v < dim4) {
                float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
                for (int s = 0; s < n_streams; ++s) {
                    const float fs = factors[s];
                    const float4 x = base4[static_cast<int64_t>(s) * dim4 + v];
                    m0 = fmaf(fs, x.x, m0);
                    m1 = fmaf(fs, x.y, m1);
                    m2 = fmaf(fs, x.z, m2);
                    m3 = fmaf(fs, x.w, m3);
                }
                if (!residual_in_fp32) {
                    m0 = bf16_round(m0);
                    m1 = bf16_round(m1);
                    m2 = bf16_round(m2);
                    m3 = bf16_round(m3);
                }
                reg[k] = make_float4(m0, m1, m2, m3);
                sum_sq = fmaf(m0, m0, sum_sq);
                sum_sq = fmaf(m1, m1, sum_sq);
                sum_sq = fmaf(m2, m2, sum_sq);
                sum_sq = fmaf(m3, m3, sum_sq);
            }
        }
        sum_sq = warp_sum(sum_sq);
        if (lane == 0) smem[wid] = sum_sq;
        __syncthreads();
        float total_sq = (tid < n_warps) ? smem[tid] : 0.0f;
        if (wid == 0) {
            total_sq = warp_sum(total_sq);
            if (lane == 0) smem[0] = rsqrtf(total_sq / static_cast<float>(dim) + eps);
        }
        __syncthreads();
        const float inv_rms = smem[0];
#pragma unroll
        for (int k = 0; k < kMaxVecPerThread; ++k) {
            const int v = tid + k * bdim;
            if (v < dim4) {
                const float4 w = nw4[v];
                const float4 m = reg[k];
                dst4[v] = make_float4(bf16_round(m.x * inv_rms * w.x), bf16_round(m.y * inv_rms * w.y),
                                      bf16_round(m.z * inv_rms * w.z), bf16_round(m.w * inv_rms * w.w));
            }
        }
        return;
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

    sum_sq = warp_sum(sum_sq);
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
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
    float* base = streams + static_cast<int64_t>(t) * n_streams * dim;
    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const int v = static_cast<int>(blockIdx.x) * kWriteThreads + static_cast<int>(threadIdx.x);
        if (v >= dim4) return;
        const float4* u4 = reinterpret_cast<const float4*>(update + row);
        const float4* e4 = extra_update ? reinterpret_cast<const float4*>(extra_update + row) : nullptr;
        float4 u = u4[v];
        if (e4) {
            const float4 e = e4[v];
            u.x += e.x;
            u.y += e.y;
            u.z += e.z;
            u.w += e.w;
        }
        float4* base4 = reinterpret_cast<float4*>(base);
        for (int s = 0; s < n_streams; ++s) {
            float4* p = base4 + static_cast<int64_t>(s) * dim4 + v;
            const float4 x = *p;
            const float ws = w_s[s];
            const float rs = ret_s[s];
            *p = make_float4(bf16_round(fmaf(u.x, ws, x.x * rs)), bf16_round(fmaf(u.y, ws, x.y * rs)),
                             bf16_round(fmaf(u.z, ws, x.z * rs)), bf16_round(fmaf(u.w, ws, x.w * rs)));
        }
        return;
    }
    const int c0 = static_cast<int>(blockIdx.x) * kWriteThreads * kWritePer + static_cast<int>(threadIdx.x);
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

__global__ void __launch_bounds__(kSteerThreads) steer_apply_rows_kernel(
    float* __restrict__ y, int dim, int layer, const int32_t* __restrict__ slot_of_row, int32_t uniform_slot,
    const moengine::core::SlotModifier* __restrict__ d_mods, int max_slots,
    const SteerBasisDev* __restrict__ d_bases, int max_sets) {
    moengine::kernels::pdl_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t slot = (slot_of_row != nullptr) ? slot_of_row[t] : uniform_slot;
    if (slot < 0 || slot >= max_slots || d_mods == nullptr || d_bases == nullptr) {
        moengine::kernels::pdl_launch_dependents();
        return;
    }
    const moengine::core::SlotModifier mod = d_mods[slot];
    if (mod.steer_id < 0 || mod.steer_id >= max_sets || mod.steer_alpha == 0.0f) {
        moengine::kernels::pdl_launch_dependents();
        return;
    }
    const SteerBasisDev bd = d_bases[mod.steer_id];
    if (bd.d_basis == nullptr || layer < 0 || layer >= bd.n_layers || bd.rank <= 0 || bd.rank > kSteerMaxRank ||
        bd.dim != dim) {
        moengine::kernels::pdl_launch_dependents();
        return;
    }
    const float* basis = bd.d_basis + (static_cast<int64_t>(layer) * bd.rank) * dim;
    const float alpha = mod.steer_alpha;
    const uint32_t mode_bits = mod.flags & (moengine::core::kSteerProjectOut | moengine::core::kSteerAdditive);
    const bool additive = (mode_bits != 0u) ? ((mode_bits & moengine::core::kSteerAdditive) != 0u)
                                            : ((bd.default_mode & moengine::core::kSteerAdditive) != 0u);

    float* row = y + static_cast<int64_t>(t) * dim;
    if (additive) {
        for (int c = tid; c < dim; c += kSteerThreads) {
            float delta = 0.0f;
            for (int k = 0; k < bd.rank; ++k) delta += basis[static_cast<int64_t>(k) * dim + c];
            row[c] = fmaf(alpha, delta, row[c]);
        }
        moengine::kernels::pdl_launch_dependents();
        return;
    }
    __shared__ float s_red[kSteerThreads / 32];
    __shared__ float s_dot[kSteerMaxRank];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int k = 0; k < bd.rank; ++k) {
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
        for (int k = 0; k < bd.rank; ++k) delta = fmaf(s_dot[k], basis[static_cast<int64_t>(k) * dim + c], delta);
        row[c] = fmaf(-alpha, delta, row[c]);
    }
    moengine::kernels::pdl_launch_dependents();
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
                    const float c = clamp_scale * tanhf(dot * inv_scale);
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

    // Fast single-token sparse path (95%+ of decode expert hits): check h_mxfp8 zero subblocks BEFORE loading w2 from VRAM.
    if (p1 - p0 == 1) {
        const BlockMxfp8* x_row = h_mxfp8 + static_cast<int64_t>(p0) * nsb_ff;
        float acc = 0.0f;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int b = lane + 32 * it;
            if (b >= nb) continue;
            const BlockMxfp8& sb = x_row[b >> 2];
            const int sub = b & 3;
            const uint8_t sc_x = sb.scales[sub];
            if (sc_x == 0u) continue;
            const uint32_t* p = reinterpret_cast<const uint32_t*>(row_ptr + ((static_cast<size_t>(b) * 17) & ~size_t(3)));
            uint32_t wb[5];
#pragma unroll
            for (int k = 0; k < 5; ++k) wb[k] = __ldg(p + k);
            const int sh = (b & 3) * 8;
            const float sw = mxfp4_scale(static_cast<uint8_t>((wb[0] >> sh) & 0xffu));
            const float sx = ue8m0_to_f32_mx(sc_x);
            const uint32_t* x32 = reinterpret_cast<const uint32_t*>(sb.codes + sub * 32);
            float t[16];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t n = __funnelshift_rc(wb[k], wb[k + 1], sh + 8);
                const uint32_t xa = x32[k];
                const uint32_t xc = x32[k + 4];
                const uint32_t xp0 = __byte_perm(xa, xc, 0x5140u);
                const uint32_t xp1 = __byte_perm(xa, xc, 0x7362u);
                const float2 pr0 = pair_e2m1x4_e4m3x4(e2m1x4(n), xp0);
                const float2 pr1 = pair_e2m1x4_e4m3x4(e2m1x4(n >> 16), xp1);
                t[4 * k + 0] = pr0.x;
                t[4 * k + 1] = pr0.y;
                t[4 * k + 2] = pr1.x;
                t[4 * k + 3] = pr1.y;
            }
            float v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = t[k] + t[k + 8];
            const float s = ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
            acc = fmaf(sw * sx, s, acc);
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
    constexpr int kMaxFastExperts = 512;
    __shared__ int s_hit_ng;
    __shared__ int s_miss_ng;
    __shared__ int s_hit_pairs;
    __shared__ int s_miss_pairs;
    __shared__ int16_t s_map[kMaxFastExperts];  // >=0: hit group idx; < -1: -(miss_idx + 2); -1: unseen
    __shared__ int32_t s_ecnt[kMaxFastExperts];
    __shared__ int32_t s_hit_eids[kDoorbellMaxPairs];
    __shared__ int32_t s_hit_cnt[kDoorbellMaxPairs];
    __shared__ int32_t s_hit_pos[kDoorbellMaxPairs];
    __shared__ int32_t s_hit_off[kDoorbellMaxPairs + 1];
    __shared__ int32_t s_hit_tok[kDoorbellMaxPairs];
    __shared__ int32_t s_hit_slt[kDoorbellMaxPairs];
    __shared__ float s_hit_w[kDoorbellMaxPairs];
    __shared__ int32_t s_miss_eids[kDoorbellMaxPairs];
    __shared__ int32_t s_miss_cnt[kDoorbellMaxPairs];
    __shared__ int32_t s_miss_pos[kDoorbellMaxPairs];
    __shared__ int32_t s_miss_off[kDoorbellMaxPairs + 1];
    __shared__ int32_t s_miss_tok[kDoorbellMaxPairs];
    __shared__ int32_t s_miss_slt[kDoorbellMaxPairs];
    __shared__ float s_miss_w[kDoorbellMaxPairs];
    __shared__ uint32_t s_miss_mask[kDoorbellMaxT];

    const int tid = static_cast<int>(threadIdx.x);
    const int n_pairs = T * topk;
    const void* const* tbl = d_expert_table + static_cast<size_t>(moe_idx) * n_experts;
    NemochonkDoorbellLayer* lay = &d_doorbell->layers[db_slot];

    if (n_experts <= kMaxFastExperts) {
        for (int i = tid; i < n_experts; i += static_cast<int>(blockDim.x)) {
            s_map[i] = -1;
            s_ecnt[i] = 0;
        }
    }
    if (tid == 0) {
        s_hit_ng = 0;
        s_miss_ng = 0;
    }
    if (tid < T) s_miss_mask[tid] = 0u;
    __syncthreads();

    if (n_experts <= kMaxFastExperts) {
        // Parallel O(1) histogram across all pairs, then parallel group assignment & scatter.
        for (int p = tid; p < n_pairs; p += static_cast<int>(blockDim.x)) {
            atomicAdd(&s_ecnt[router_ids[p]], 1);
        }
        __syncthreads();

        for (int e = tid; e < n_experts; e += static_cast<int>(blockDim.x)) {
            const int cnt = s_ecnt[e];
            if (cnt > 0) {
                if (tbl[e] != nullptr) {
                    const int g = atomicAdd(&s_hit_ng, 1);
                    s_map[e] = static_cast<int16_t>(g);
                    s_hit_eids[g] = e;
                    s_hit_cnt[g] = cnt;
                } else {
                    const int g = atomicAdd(&s_miss_ng, 1);
                    s_map[e] = static_cast<int16_t>(-(g + 2));
                    s_miss_eids[g] = e;
                    s_miss_cnt[g] = cnt;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int off = 0;
            s_hit_off[0] = 0;
            for (int g = 0; g < s_hit_ng; ++g) {
                s_hit_pos[g] = off;
                off += s_hit_cnt[g];
                s_hit_off[g + 1] = off;
            }
            s_hit_pairs = off;

            off = 0;
            s_miss_off[0] = 0;
            for (int g = 0; g < s_miss_ng; ++g) {
                s_miss_pos[g] = off;
                off += s_miss_cnt[g];
                s_miss_off[g + 1] = off;
            }
            s_miss_pairs = off;
        }
        __syncthreads();

        for (int p = tid; p < n_pairs; p += static_cast<int>(blockDim.x)) {
            const int eid = router_ids[p];
            const int tok = p / topk;
            const float w = router_w[p];
            const int16_t m = s_map[eid];
            if (m >= 0) {
                const int dst = atomicAdd(&s_hit_pos[m], 1);
                s_hit_tok[dst] = tok;
                s_hit_slt[dst] = p;
                s_hit_w[dst] = w;
            } else {
                const int grp = -(m + 2);
                atomicOr(&s_miss_mask[tok], (1u << (p - tok * topk)));
                const int dst = atomicAdd(&s_miss_pos[grp], 1);
                s_miss_tok[dst] = tok;
                s_miss_slt[dst] = p;
                s_miss_w[dst] = w;
            }
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            int hit_ng = 0;
            int miss_ng = 0;
            for (int p = 0; p < n_pairs; ++p) {
                const int eid = router_ids[p];
                if (tbl[eid] != nullptr) {
                    int idx = -1;
                    for (int g = 0; g < hit_ng; ++g) {
                        if (s_hit_eids[g] == eid) { idx = g; break; }
                    }
                    if (idx < 0) { s_hit_eids[hit_ng] = eid; s_hit_cnt[hit_ng] = 1; ++hit_ng; }
                    else { ++s_hit_cnt[idx]; }
                } else {
                    int idx = -1;
                    for (int g = 0; g < miss_ng; ++g) {
                        if (s_miss_eids[g] == eid) { idx = g; break; }
                    }
                    if (idx < 0) { s_miss_eids[miss_ng] = eid; s_miss_cnt[miss_ng] = 1; ++miss_ng; }
                    else { ++s_miss_cnt[idx]; }
                }
            }

            int off = 0;
            s_hit_off[0] = 0;
            for (int g = 0; g < hit_ng; ++g) {
                s_hit_pos[g] = off;
                off += s_hit_cnt[g];
                s_hit_off[g + 1] = off;
            }
            s_hit_pairs = off;

            off = 0;
            s_miss_off[0] = 0;
            for (int g = 0; g < miss_ng; ++g) {
                s_miss_pos[g] = off;
                off += s_miss_cnt[g];
                s_miss_off[g + 1] = off;
            }
            s_miss_pairs = off;

            for (int p = 0; p < n_pairs; ++p) {
                const int eid = router_ids[p];
                const int tok = p / topk;
                const float w = router_w[p];
                int grp = -1;
                bool is_hit = false;
                if (tbl[eid] != nullptr) {
                    is_hit = true;
                    for (int g = 0; g < hit_ng; ++g) if (s_hit_eids[g] == eid) { grp = g; break; }
                } else {
                    for (int g = 0; g < miss_ng; ++g) if (s_miss_eids[g] == eid) { grp = g; break; }
                }
                if (is_hit) {
                    const int dst = s_hit_pos[grp]++;
                    s_hit_tok[dst] = tok;
                    s_hit_slt[dst] = p;
                    s_hit_w[dst] = w;
                } else {
                    s_miss_mask[tok] |= (1u << (p - tok * topk));
                    const int dst = s_miss_pos[grp]++;
                    s_miss_tok[dst] = tok;
                    s_miss_slt[dst] = p;
                    s_miss_w[dst] = w;
                }
            }
            s_hit_ng = hit_ng;
            s_miss_ng = miss_ng;
        }
        __syncthreads();
    }

    // Parallel coalesced flush of device hit buffers and host-mapped doorbell metadata.
    const int hit_ng = s_hit_ng;
    const int miss_ng = s_miss_ng;
    const int hit_pairs = s_hit_pairs;
    const int miss_pairs = s_miss_pairs;

    if (tid == 0) {
        *d_hit_ng = hit_ng;
        lay->hit_ng = static_cast<uint32_t>(hit_ng);
    }
    if (tid < hit_ng) {
        const int eid = s_hit_eids[tid];
        hit_blobs[tid] = tbl[eid];
        lay->hit_eids[tid] = eid;
    }
    if (tid <= hit_ng) hit_offsets[tid] = s_hit_off[tid];
    if (tid < hit_pairs) {
        hit_tokens[tid] = s_hit_tok[tid];
        hit_slots[tid] = s_hit_slt[tid];
        hit_weights[tid] = s_hit_w[tid];
    }
    if (tid < T) lay->miss_mask[tid] = s_miss_mask[tid];

    if (miss_ng > 0) {
        if (tid < miss_ng) lay->miss_eids[tid] = s_miss_eids[tid];
        if (tid <= miss_ng) lay->miss_offsets[tid] = s_miss_off[tid];
        if (tid < miss_pairs) {
            lay->miss_tokens[tid] = s_miss_tok[tid];
            lay->miss_slots[tid] = s_miss_slt[tid];
            lay->miss_weights[tid] = s_miss_w[tid];
        }
        const int total = T * latent_dim;
        if ((total & 3) == 0 && (reinterpret_cast<uintptr_t>(latent_in) & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(lay->latent_in) & 15) == 0) {
            const float4* src4 = reinterpret_cast<const float4*>(latent_in);
            float4* dst4 = reinterpret_cast<float4*>(lay->latent_in);
            const int total4 = total >> 2;
            for (int i = tid; i < total4; i += static_cast<int>(blockDim.x)) dst4[i] = src4[i];
        } else {
            for (int i = tid; i < total; i += static_cast<int>(blockDim.x)) lay->latent_in[i] = latent_in[i];
        }
    } else if (tid == 0) {
        lay->miss_offsets[0] = 0;
    }

    // Publish every thread's mapped-host writes before thread 0 releases the doorbell seq.
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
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

void steer_apply_rows(float* y, int T, int dim, int layer, const int32_t* slot_of_row, int32_t uniform_slot,
                      const moengine::core::SlotModifier* d_mods, int max_slots, const SteerBasisDev* d_bases,
                      int max_sets, void* stream) {
    if (T <= 0 || dim <= 0 || d_mods == nullptr || d_bases == nullptr || max_slots <= 0 || max_sets <= 0) return;
    if (y == nullptr) throw std::runtime_error("nemochonk: steer_apply_rows: null y pointer");
    moengine::kernels::launch_pdl(steer_apply_rows_kernel, T, kSteerThreads, 0, static_cast<cudaStream_t>(stream), y,
                                  dim, layer, slot_of_row, uniform_slot, d_mods, max_slots, d_bases, max_sets);
    check_cuda(cudaGetLastError(), "steer_apply_rows");
}

void clamped_relu2_inplace(float* x, int64_t n, float clamp_scale, void* stream) {
    if (n <= 0) return;
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    moengine::kernels::launch_pdl(clamped_relu2_kernel, blocks, threads, 0, static_cast<cudaStream_t>(stream), x, n, clamp_scale, 1.0f / clamp_scale);
    check_cuda(cudaGetLastError(), "clamped_relu2_inplace");
}

void sigmoid_bias_topk_router(const float* logits, const float* bias, int32_t* topk_ids, float* topk_weights,
                              int T, int n_experts, int topk, float routed_scale, void* stream) {
    if (T <= 0) return;
    moengine::kernels::launch_pdl(sigmoid_bias_topk_router_kernel, T, 32, 0, static_cast<cudaStream_t>(stream), logits, bias, topk_ids, topk_weights, n_experts, topk, routed_scale);
    check_cuda(cudaGetLastError(), "sigmoid_bias_topk_router");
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
