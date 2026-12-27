#include "models/nemochonk/kernels/gdp_kernels.hpp"

#include "moengine/kernels/pdl.hpp"
#include "moengine/kernels/q8_1_fm.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace moengine::models::nemochonk::kernels {
namespace {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("nemochonk gdp: ") + what + ": " + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ float siluf(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float bf16_round_conv(float x) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return __uint_as_float(r);
}

__host__ __device__ __forceinline__ int gdp_prep_stride(int qk_dim, int num_householder) {
    return 2 + num_householder + (num_householder + 1) * qk_dim;
}

__device__ __forceinline__ int gdp_seg_row0(const GdpSegTable& t, int s) { return t.row0[s]; }
__device__ __forceinline__ int gdp_seg_row0(const GdpSegPtrTable& t, int s) { return t.row0[s]; }
__device__ __forceinline__ float* gdp_seg_conv_state(const GdpSegTable& t, int s) { return t.conv_state[s]; }
__device__ __forceinline__ float* gdp_seg_conv_state(const GdpSegPtrTable& t, int s) { return t.conv_state[s]; }
__device__ __forceinline__ float* gdp_seg_ssm_state(const GdpSegTable& t, int s) { return t.ssm_state[s]; }
__device__ __forceinline__ float* gdp_seg_ssm_state(const GdpSegPtrTable& t, int s) { return t.ssm_state[s]; }
__device__ __forceinline__ float* gdp_seg_ssm_out(const GdpSegTable& t, int s) { return t.ssm_out[s]; }
__device__ __forceinline__ float* gdp_seg_ssm_out(const GdpSegPtrTable&, int) { return nullptr; }
__device__ __forceinline__ float* gdp_seg_rec_in(const GdpSegTable& t, int s) { return t.rec_in[s]; }
__device__ __forceinline__ float* gdp_seg_rec_in(const GdpSegPtrTable& t, int s) { return t.rec_in[s]; }
__device__ __forceinline__ uint8_t gdp_seg_keep_ssm(const GdpSegTable& t, int s) { return t.keep_ssm[s]; }
__device__ __forceinline__ uint8_t gdp_seg_keep_ssm(const GdpSegPtrTable& t, int s) { return t.keep_ssm[s]; }

__global__ void gdp_conv1d_silu_kernel(float* __restrict__ conv_state, const float* __restrict__ qkv_in,
                                       const float* __restrict__ conv_w, float* __restrict__ qkv_out, int T,
                                       int channels, int kernel_size, float* __restrict__ conv_snap,
                                       size_t conv_snap_stride, int bf16_state) {
    moengine::kernels::pdl_wait();
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    int hist = kernel_size - 1;
    float* st = conv_state + static_cast<int64_t>(c) * hist;
    const float* w = conv_w + static_cast<int64_t>(c) * kernel_size;

    // Support kernel_size up to 8 cleanly in registers.
    float h[8];
    for (int i = 0; i < hist; ++i) h[i] = st[i];
    float wt[8];
    for (int i = 0; i < kernel_size; ++i) wt[i] = w[i];

    for (int t = 0; t < T; ++t) {
        float x = qkv_in[static_cast<int64_t>(t) * channels + c];
        float acc = wt[hist] * x;
        for (int i = 0; i < hist; ++i) {
            acc = fmaf(wt[i], h[i], acc);
        }
        for (int i = 0; i < hist - 1; ++i) h[i] = h[i + 1];
        if (hist > 0) h[hist - 1] = bf16_state ? bf16_round_conv(x) : x;
        qkv_out[static_cast<int64_t>(t) * channels + c] = siluf(acc);
        if (conv_snap && t + 1 < T) {
            float* sn = conv_snap + static_cast<size_t>(t) * conv_snap_stride + static_cast<size_t>(c) * hist;
            for (int i = 0; i < hist; ++i) sn[i] = h[i];
        }
    }

    for (int i = 0; i < hist; ++i) st[i] = h[i];
}

// Multi-segment decode conv1d: runs all segments in parallel (`blockIdx.y = seg`), bitwise identical per segment to
// `gdp_conv1d_silu_kernel` (when rec_in[s] == nullptr) or `gdp_conv1d_silu_record_kernel` (when rec_in[s] != nullptr).
// The segment table may be host-resident (`GdpSegTable`) or a device pointer table (`GdpSegPtrTable`).
template <typename SegTable>
__global__ void gdp_conv1d_silu_segs_kernel(SegTable segs, const float* __restrict__ qkv_in,
                                            const float* __restrict__ conv_w, float* __restrict__ qkv_out,
                                            int channels, int kernel_size, int bf16_state) {
    moengine::kernels::pdl_wait();
    const int s = static_cast<int>(blockIdx.y);
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= segs.n || c >= channels) return;

    const int r0 = gdp_seg_row0(segs, s);
    const int T = gdp_seg_row0(segs, s + 1) - r0;
    if (T <= 0) return;

    const int hist = kernel_size - 1;
    float* st = gdp_seg_conv_state(segs, s) + static_cast<int64_t>(c) * hist;
    float* rec = gdp_seg_rec_in(segs, s);
    const float* w = conv_w + static_cast<int64_t>(c) * kernel_size;

    float h[8];
    for (int i = 0; i < hist; ++i) h[i] = st[i];
    float wt[8];
    for (int i = 0; i < kernel_size; ++i) wt[i] = w[i];

    for (int t = 0; t < T; ++t) {
        const int64_t off = static_cast<int64_t>(r0 + t) * channels + c;
        const float x = qkv_in[off];
        if (rec) rec[static_cast<int64_t>(t) * channels + c] = x;
        float acc = wt[hist] * x;
        for (int i = 0; i < hist; ++i) acc = fmaf(wt[i], h[i], acc);
        for (int i = 0; i < hist - 1; ++i) h[i] = h[i + 1];
        if (hist > 0) h[hist - 1] = bf16_state ? bf16_round_conv(x) : x;
        qkv_out[off] = siluf(acc);
    }

    if (!rec) {
        for (int i = 0; i < hist; ++i) st[i] = h[i];
    }
}

// Decode-window conv1d: the persistent conv state is kept unmodified (the window's kept-row replay commits it later).
__global__ void gdp_conv1d_silu_record_kernel(const float* __restrict__ conv_state, const float* __restrict__ qkv_in,
                                              const float* __restrict__ conv_w, float* __restrict__ qkv_out,
                                              float* __restrict__ in_copy, int T, int channels, int kernel_size,
                                              int bf16_state) {
    moengine::kernels::pdl_wait();
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    int hist = kernel_size - 1;
    float h[8];
    const float* st = conv_state + static_cast<int64_t>(c) * hist;
    for (int i = 0; i < hist; ++i) h[i] = st[i];
    const float* w = conv_w + static_cast<int64_t>(c) * kernel_size;
    float wt[8];
    for (int i = 0; i < kernel_size; ++i) wt[i] = w[i];
    for (int t = 0; t < T; ++t) {
        const int64_t off = static_cast<int64_t>(t) * channels + c;
        const float x = qkv_in[off];
        if (in_copy) in_copy[off] = x;
        float acc = wt[hist] * x;
        for (int i = 0; i < hist; ++i) acc = fmaf(wt[i], h[i], acc);
        for (int i = 0; i < hist - 1; ++i) h[i] = h[i + 1];
        if (hist > 0) h[hist - 1] = bf16_state ? bf16_round_conv(x) : x;
        qkv_out[off] = siluf(acc);
    }
}

// Replay `rows` raw inputs from a saved record: updates the persistent conv state (in place) and optionally writes
// the convolution's SiLU outputs; the arithmetic is the sequential per-channel order of the record kernel.
__global__ void gdp_conv1d_silu_replay_kernel(float* __restrict__ conv_state, const float* __restrict__ in_copy,
                                              const float* __restrict__ conv_w, float* __restrict__ qkv_out,
                                              int rows, int channels, int kernel_size, int write_out, int bf16_state) {
    moengine::kernels::pdl_wait();
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    int hist = kernel_size - 1;
    float h[8];
    float* st = conv_state + static_cast<int64_t>(c) * hist;
    for (int i = 0; i < hist; ++i) h[i] = st[i];
    float wt[8];
    if (write_out) {
        const float* w = conv_w + static_cast<int64_t>(c) * kernel_size;
        for (int i = 0; i < kernel_size; ++i) wt[i] = w[i];
    }
    for (int t = 0; t < rows; ++t) {
        const int64_t off = static_cast<int64_t>(t) * channels + c;
        const float x = in_copy[off];
        if (write_out) {
            float acc = wt[hist] * x;
            for (int i = 0; i < hist; ++i) acc = fmaf(wt[i], h[i], acc);
            qkv_out[off] = siluf(acc);
        }
        for (int i = 0; i < hist - 1; ++i) h[i] = h[i + 1];
        if (hist > 0) h[hist - 1] = bf16_state ? bf16_round_conv(x) : x;
    }
    for (int i = 0; i < hist; ++i) st[i] = h[i];
}

// Prefill conv1d split across channels and 64-token chunks: each chunk carries its own hist raw-input overlap
// (chunk 0 reads conv_state), so every token's accumulation order matches the sequential loop bit for bit.
// conv_state is written by a separate follow-up kernel to avoid racing chunk 0's read.
__global__ void gdp_conv1d_silu_chunk_kernel(const float* __restrict__ conv_state, const float* __restrict__ qkv_in,
                                             const float* __restrict__ conv_w, float* __restrict__ qkv_out, int T,
                                             int channels, int kernel_size, float* __restrict__ conv_snap,
                                             size_t conv_snap_stride, int chunk_tokens, int bf16_state) {
    moengine::kernels::pdl_wait();
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    int t0 = blockIdx.y * chunk_tokens;
    if (t0 >= T) return;
    int t1 = t0 + chunk_tokens;
    if (t1 > T) t1 = T;

    int hist = kernel_size - 1;
    const float* w = conv_w + static_cast<int64_t>(c) * kernel_size;
    float wt[8];
    for (int i = 0; i < kernel_size; ++i) wt[i] = w[i];

    float h[8];
    if (t0 == 0) {
        const float* st = conv_state + static_cast<int64_t>(c) * hist;
        for (int i = 0; i < hist; ++i) h[i] = st[i];
    } else {
        for (int i = 0; i < hist; ++i) {
            const float raw = qkv_in[static_cast<int64_t>(t0 - hist + i) * channels + c];
            h[i] = bf16_state ? bf16_round_conv(raw) : raw;
        }
    }

    for (int t = t0; t < t1; ++t) {
        float x = qkv_in[static_cast<int64_t>(t) * channels + c];
        float acc = wt[hist] * x;
        for (int i = 0; i < hist; ++i) {
            acc = fmaf(wt[i], h[i], acc);
        }
        for (int i = 0; i < hist - 1; ++i) h[i] = h[i + 1];
        if (hist > 0) h[hist - 1] = bf16_state ? bf16_round_conv(x) : x;
        qkv_out[static_cast<int64_t>(t) * channels + c] = siluf(acc);
        if (conv_snap && t + 1 < T) {
            float* sn = conv_snap + static_cast<size_t>(t) * conv_snap_stride + static_cast<size_t>(c) * hist;
            for (int i = 0; i < hist; ++i) sn[i] = h[i];
        }
    }
}

// Final conv_state for the chunked path is exactly the last `hist` raw inputs (T >= 64 > hist).
__global__ void gdp_conv1d_state_kernel(float* __restrict__ conv_state, const float* __restrict__ qkv_in, int T,
                                        int channels, int hist, int bf16_state) {
    moengine::kernels::pdl_wait();
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(channels) * hist;
    if (idx >= total) return;
    int c = static_cast<int>(idx / hist);
    int i = static_cast<int>(idx - static_cast<int64_t>(c) * hist);
    const float raw = qkv_in[static_cast<int64_t>(T - hist + i) * channels + c];
    conv_state[idx] = bf16_state ? bf16_round_conv(raw) : raw;
}

// ---- fused prompt-chunk DeltaProduct path --------------------------------------------------------------------------
// Port/adaptation of upstream basalt mistral5's fast prompt scan: fused conv1d+SiLU+L2 norms (8 rows per block),
// per-row k_i.k_j/q inner products, and a shared-memory tiled scan with 8 lanes per state row / 4 value rows per warp.

constexpr int kGdpPromptK = 128;
constexpr int kGdpPromptV = 64;
constexpr int kGdpPromptRec = 16;
constexpr int kGdpConvRows = 8;
constexpr int kGdpScanWarps = 4;       // consumer warps per block (4 value rows each)
constexpr int kGdpScanRowsWarp = 4;
constexpr int kGdpScanBlkRows = kGdpScanWarps * kGdpScanRowsWarp;  // 16 value rows per block
constexpr int kGdpScanStages = 8;

__device__ __forceinline__ void gdp_conv_commit_device(const float* __restrict__ proj, float* __restrict__ state,
                                                        int rows, int cols, int hist, int c, int bf16_state) {
    float old[8];
    for (int i = 0; i < hist; ++i) old[i] = state[static_cast<int64_t>(c) * hist + i];
    for (int i = 0; i < hist; ++i) {
        const int t = rows - hist + i;
        const float val = t >= 0 ? proj[static_cast<int64_t>(t) * cols + c] : old[hist + t];
        state[static_cast<int64_t>(c) * hist + i] = (t >= 0 && bf16_state) ? bf16_round_conv(val) : val;
    }
}

__global__ void gdp_conv_commit_prompt_kernel(const float* __restrict__ proj, float* __restrict__ state, int rows,
                                              int cols, int hist, int bf16_state) {
    moengine::kernels::pdl_wait();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    gdp_conv_commit_device(proj, state, rows, cols, hist, c, bf16_state);
}

// Fused conv1d + SiLU + L2 norms + alpha/beta prep: a block a 128-column vector over kGdpConvRows consecutive rows.
// The convolution taps slide in registers; each (row, q/k vector) is L2-normalized by warp 0 in the same reduction
// order as the prefill scan. Column vectors map q|k|v as in the model's qkv projection.
template <int TAPS>
__global__ void __launch_bounds__(kGdpPromptK) gdp_conv_prep_rows_kernel(
    const float* __restrict__ proj, const float* __restrict__ w, const float* __restrict__ state,
    float* __restrict__ out, const float* __restrict__ decay_logits, const float* __restrict__ beta_logits,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ ab, int ab_stride,
    int T, int n_heads, int num_householder) {
    moengine::kernels::pdl_wait();
    constexpr int kK = kGdpPromptK;
    constexpr int kV = kGdpPromptV;
    const int N = num_householder;
    const int t = threadIdx.x;
    __shared__ __align__(16) float v[kK];
    __shared__ float inv_s;
    const int vec = blockIdx.x;
    const int cols = n_heads * (kK * (1 + N) + N * kV);
    const int nvec = cols / kK;
    const int r0 = blockIdx.y * kGdpConvRows;
    const int r1 = min(r0 + kGdpConvRows, T);
    if (r0 >= T) return;

    if (vec == nvec) {   // the decays and betas
        const int nrec = n_heads * (1 + N);
        for (int r = r0; r < r1; ++r) {
            float* abr = ab + static_cast<int64_t>(r) * ab_stride;
            for (int i = t; i < nrec; i += kK) {
                if (i < n_heads) {
                    const float x = decay_logits[static_cast<int64_t>(r) * n_heads + i] + dt_bias[i];
                    const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
                    abr[i] = expf(-expf(a_log[i]) * sp);
                } else {
                    const int j = i - n_heads;
                    const float x = beta_logits[static_cast<int64_t>(r) * n_heads * N + j];
                    abr[i] = 1.0f / (1.0f + expf(-x));
                }
            }
        }
        return;
    }

    const int c = vec * kK + t;
    float wt[TAPS];
#pragma unroll
    for (int j = 0; j < TAPS; ++j) wt[j] = w[static_cast<int64_t>(c) * TAPS + j];
    float xs[TAPS];
#pragma unroll
    for (int j = 0; j < TAPS - 1; ++j) {
        const int tt = r0 - (TAPS - 1) + j;
        xs[j] = tt >= 0 ? proj[static_cast<int64_t>(tt) * cols + c]
                        : state[static_cast<int64_t>(c) * (TAPS - 1) + (TAPS - 1 + tt)];
    }
    const bool norm = vec < n_heads * (1 + N);   // q of each head, then k of each (head, step)
    for (int r = r0; r < r1; ++r) {
        xs[TAPS - 1] = proj[static_cast<int64_t>(r) * cols + c];
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < TAPS; ++j) acc += wt[j] * xs[j];
#pragma unroll
        for (int j = 0; j < TAPS - 1; ++j) xs[j] = xs[j + 1];
        float y = acc / (1.0f + expf(-acc));
        if (norm) {
            v[t] = y;
            __syncthreads();
            if (t < 32) {
                float ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float q = v[t + 32 * i];
                    ss += q * q;
                }
                ss = warp_sum(ss);
                if (t == 0) inv_s = 1.0f / sqrtf(ss + 1e-6f);
            }
            __syncthreads();
            y *= inv_s;
        }
        out[static_cast<int64_t>(r) * cols + c] = y;
    }
}

// MV values summed over the warp together (MV a power of two at most 16), matching upstream basalt's reduction
// order for the inner products the prompt scan consumes.
template <int MV>
__device__ __forceinline__ void warp_sum_multi(float (&x)[MV], int lane) {
    constexpr int L = MV == 2 ? 1 : MV == 4 ? 2 : MV == 8 ? 3 : 4;
    int off = 16;
#pragma unroll
    for (int c = MV / 2; c >= 1; c >>= 1, off >>= 1) {
        const bool hi = (lane & off) != 0;
#pragma unroll
        for (int i = 0; i < c; ++i) {
            const float keep = hi ? x[i + c] : x[i];
            const float send = hi ? x[i] : x[i + c];
            x[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
        }
    }
#pragma unroll
    for (; off >= 1; off >>= 1) x[0] += __shfl_xor_sync(0xffffffffu, x[0], off);
    float r[MV];
#pragma unroll
    for (int j = 0; j < MV; ++j) {
        int src = 0;
#pragma unroll
        for (int t = 0; t < L; ++t) src |= ((j >> (L - 1 - t)) & 1) << (4 - t);
        r[j] = __shfl_sync(0xffffffffu, x[0], src);
    }
#pragma unroll
    for (int j = 0; j < MV; ++j) x[j] = r[j];
}

__host__ __device__ constexpr int gdp_constexpr_pow2(int n) {
    return n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : 16;
}

// One warp per (row, head): k_i . k_j (i < j) and k_j . q appended to the row's 16-float per-head record.
template <int N>
__global__ void __launch_bounds__(256) gdp_gram_kernel(const float* __restrict__ conv_out, float* __restrict__ ab,
                                                        int ab_stride, int n_heads) {
    moengine::kernels::pdl_wait();
    constexpr int G = N * (N - 1) / 2 + N;
    constexpr int MV = gdp_constexpr_pow2(G);
    constexpr int kK = kGdpPromptK;
    constexpr int kV = kGdpPromptV;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y;
    const int h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (h >= n_heads) return;
    const int qc = n_heads * kK;
    const int kc = n_heads * N * kK;
    const int cols = qc + kc + n_heads * N * kV;
    const float* cr = conv_out + static_cast<int64_t>(r) * cols;
    float q[4], k[N][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = cr[h * kK + lane + 32 * i];
#pragma unroll
    for (int j = 0; j < N; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) k[j][i] = cr[qc + (h * N + j) * kK + lane + 32 * i];
    float x[MV];
#pragma unroll
    for (int g = 0; g < MV; ++g) x[g] = 0.0f;
    int g = 0;
#pragma unroll
    for (int a = 0; a < N; ++a)
#pragma unroll
        for (int b = a + 1; b < N; ++b, ++g)
#pragma unroll
            for (int i = 0; i < 4; ++i) x[g] += k[a][i] * k[b][i];
#pragma unroll
    for (int j = 0; j < N; ++j, ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) x[g] += k[j][i] * q[i];
    warp_sum_multi<MV>(x, lane);
    if (lane < 16) {
        const float* abr = ab + static_cast<int64_t>(r) * ab_stride;
        float v = 0.0f;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const float c = t == 0 ? abr[h] : t <= N ? abr[n_heads + h * N + t - 1]
                                       : t <= N + G       ? x[t - 1 - N]
                                                          : 0.0f;
            v = lane == t ? c : v;
        }
        ab[static_cast<int64_t>(r) * ab_stride + n_heads * (1 + N) + static_cast<int64_t>(h) * kGdpPromptRec +
           lane] = v;
    }
}

// ---- shared-memory staging helpers (TMA bulk copy + mbarrier) -----------------------------------------------------

__device__ __forceinline__ uint32_t gdp_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void gdp_mbar_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(gdp_smem_u32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void gdp_mbar_expect(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(gdp_smem_u32(b)), "r"(bytes)
                 : "memory");
}
__device__ __forceinline__ void gdp_mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(gdp_smem_u32(b)) : "memory");
}
__device__ __forceinline__ void gdp_mbar_wait(uint64_t* b, uint32_t parity) {
    uint32_t done = 0;
    while (!done)
        asm volatile(
            "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
            : "=r"(done)
            : "r"(gdp_smem_u32(b)), "r"(parity)
            : "memory");
}
__device__ __forceinline__ void gdp_bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
            gdp_smem_u32(dst)),
        "l"(src), "r"(bytes), "r"(gdp_smem_u32(b))
        : "memory");
}

// Pipelined prompt scan: a state row is spread over 8 lanes (16 values each: 4 float4 chunks), a warp holds 4 value
// rows, a block 16 value rows of one head. A fifth warp stages each row's normalized q/k/v and records into an
// 8-stage shared-memory ring with bulk copies and mbarriers.
template <int N>
__global__ void __launch_bounds__((kGdpScanWarps + 1) * 32) gdp_scan_prompt_kernel(
    const float* __restrict__ conv_out, const float* __restrict__ ab, int ab_stride, float* __restrict__ state,
    float* __restrict__ out, int T, int n_heads) {
    moengine::kernels::pdl_wait();
    constexpr int kK = kGdpPromptK;
    constexpr int kV = kGdpPromptV;
    constexpr int RS = kK * (1 + N) + kGdpPromptRec + N * kGdpScanBlkRows;
    constexpr int REC = kK * (1 + N), VOFF = REC + kGdpPromptRec;
    static_assert(1 + N + N * (N - 1) / 2 + N <= kGdpPromptRec && RS % 4 == 0, "gdp prompt staging layout");
    extern __shared__ __align__(16) float stage[];
    uint64_t* full = reinterpret_cast<uint64_t*>(stage + static_cast<size_t>(kGdpScanStages) * RS);
    uint64_t* empty = full + kGdpScanStages;

    const int lane = threadIdx.x & 31;
    const int wl = threadIdx.x >> 5;
    const int part = lane & 7;
    const int rl = lane >> 3;
    const int h = blockIdx.x / (kV / kGdpScanBlkRows);
    const int v0 = (blockIdx.x % (kV / kGdpScanBlkRows)) * kGdpScanBlkRows;
    const int qc = n_heads * kK;
    const int kc = n_heads * N * kK;
    const int cols = qc + kc + n_heads * N * kV;

    if (threadIdx.x == 0) {
        for (int i = 0; i < kGdpScanStages; ++i) {
            gdp_mbar_init(full + i, 1);
            gdp_mbar_init(empty + i, kGdpScanWarps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (wl == kGdpScanWarps) {   // producer
        if (lane != 0) return;
        for (int r = 0; r < T; ++r) {
            const int sl = r % kGdpScanStages;
            if (r >= kGdpScanStages) gdp_mbar_wait(empty + sl, ((r / kGdpScanStages) - 1) & 1);
            float* dst = stage + static_cast<size_t>(sl) * RS;
            const float* cr = conv_out + static_cast<int64_t>(r) * cols;
            gdp_mbar_expect(full + sl, RS * 4);
            gdp_bulk_copy(dst, cr + h * kK, kK * 4, full + sl);
            gdp_bulk_copy(dst + kK, cr + qc + static_cast<int64_t>(h) * N * kK, N * kK * 4, full + sl);
            gdp_bulk_copy(dst + REC,
                          ab + static_cast<int64_t>(r) * ab_stride + n_heads * (1 + N) + h * kGdpPromptRec,
                          kGdpPromptRec * 4, full + sl);
            for (int j = 0; j < N; ++j)
                gdp_bulk_copy(dst + VOFF + j * kGdpScanBlkRows,
                              cr + qc + kc + (static_cast<int64_t>(h) * N + j) * kV + v0, kGdpScanBlkRows * 4,
                              full + sl);
        }
        return;
    }

    const int vl = wl * kGdpScanRowsWarp + rl;
    const int v = v0 + vl;
    const float* srow = state + (static_cast<int64_t>(h) * kV + v) * kK;
    float s[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 t4 = *reinterpret_cast<const float4*>(srow + (c * 8 + part) * 4);
        s[4 * c] = t4.x, s[4 * c + 1] = t4.y, s[4 * c + 2] = t4.z, s[4 * c + 3] = t4.w;
    }
    const float qscale = 1.0f / sqrtf(static_cast<float>(kK));
    for (int r = 0; r < T; ++r) {
        const int sl = r % kGdpScanStages;
        gdp_mbar_wait(full + sl, (r / kGdpScanStages) & 1);
        const float* row = stage + static_cast<size_t>(sl) * RS;
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {
            float acc = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 kk = *reinterpret_cast<const float4*>(
                    row + kK * (j == N ? 0 : 1 + j) + (c * 8 + part) * 4);
                acc += s[4 * c] * kk.x + s[4 * c + 1] * kk.y + s[4 * c + 2] * kk.z + s[4 * c + 3] * kk.w;
            }
            x[j] = acc;
        }
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], off);
        float sc[kGdpPromptRec];
#pragma unroll
        for (int i = 0; i < kGdpPromptRec / 4; ++i) {
            const float4 t4 = *reinterpret_cast<const float4*>(row + REC + i * 4);
            sc[4 * i] = t4.x, sc[4 * i + 1] = t4.y, sc[4 * i + 2] = t4.z, sc[4 * i + 3] = t4.w;
        }
        const float decay = sc[0];
        float d[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            d[j] = sc[1 + j] * (row[VOFF + j * kGdpScanBlkRows + vl] - sk);
        }
        float o = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
        if (part == 0 && out) out[(static_cast<int64_t>(r) * n_heads + h) * kV + v] = o * qscale;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 kk = *reinterpret_cast<const float4*>(row + kK * (1 + j) + (c * 8 + part) * 4);
                a[0] += d[j] * kk.x, a[1] += d[j] * kk.y, a[2] += d[j] * kk.z, a[3] += d[j] * kk.w;
            }
            s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
        }
        __syncwarp();
        if (lane == 0) gdp_mbar_arrive(empty + sl);
    }
    float* orow = state + (static_cast<int64_t>(h) * kV + v) * kK;
#pragma unroll
    for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(orow + (c * 8 + part) * 4) =
            make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

// One warp per (row, head): gated RMSNorm over kV values (2 per lane), matching upstream basalt's fused kernel.
__global__ void __launch_bounds__(256) gdp_gate_norm_warp_kernel(const float* __restrict__ y,
                                                                  const float* __restrict__ gate,
                                                                  const float* __restrict__ weight,
                                                                  float* __restrict__ out, int n_heads, float eps) {
    moengine::kernels::pdl_wait();
    constexpr int kV = kGdpPromptV;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y;
    const int h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (h >= n_heads) return;
    float wn[2];
    wn[0] = weight[h * kV + lane];
    wn[1] = weight[h * kV + lane + 32];
    const float* yr = y + (static_cast<int64_t>(r) * n_heads + h) * kV;
    const float* gr = gate + (static_cast<int64_t>(r) * n_heads + h) * kV;
    float t[2], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float g = gr[lane + 32 * i];
        t[i] = yr[lane + 32 * i] * (g / (1.0f + expf(-g)));
        ss += t[i] * t[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(ss) / static_cast<float>(kV) + eps);
    float* orow = out + (static_cast<int64_t>(r) * n_heads + h) * kV;
#pragma unroll
    for (int i = 0; i < 2; ++i) orow[lane + 32 * i] = t[i] * inv * wn[i];
}

// gdp_gate_norm_warp_kernel's norm, quantized straight into Q8_1 blocks: each (row, head) is 64 values = 2 blocks of
// 32, and lane l holds value l of block 0 and value l of block 1, so q8_1_store_fm writes native_quantize_q8_1's
// exact bits without an FP32 round-trip through memory.
__global__ void __launch_bounds__(256) gdp_gate_norm_q8_1_warp_kernel(const float* __restrict__ y,
                                                                     const float* __restrict__ gate,
                                                                     const float* __restrict__ weight,
                                                                     moengine::kernels::Q81Fm* __restrict__ out,
                                                                     int n_heads, float eps) {
    moengine::kernels::pdl_wait();
    constexpr int kV = kGdpPromptV;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y;
    const int h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (h >= n_heads) return;
    float wn[2];
    wn[0] = weight[h * kV + lane];
    wn[1] = weight[h * kV + lane + 32];
    const float* yr = y + (static_cast<int64_t>(r) * n_heads + h) * kV;
    const float* gr = gate + (static_cast<int64_t>(r) * n_heads + h) * kV;
    float t[2], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float g = gr[lane + 32 * i];
        t[i] = yr[lane + 32 * i] * (g / (1.0f + expf(-g)));
        ss += t[i] * t[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(ss) / static_cast<float>(kV) + eps);
    const size_t blk = static_cast<size_t>(r) * static_cast<size_t>(n_heads) * 2 + static_cast<size_t>(h) * 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        moengine::kernels::q8_1_store_fm(t[i] * inv * wn[i], out, blk + static_cast<size_t>(i), lane);
    }
}

constexpr int kGdpQkDim = 128;
constexpr int kMaxHouseholder = 4;

struct GdpTok128 {
    float alpha;
    float qinv;
    float dec;
    float beta[kMaxHouseholder];
    float q[4];
    float k[kMaxHouseholder][4];
};

__global__ void gdp_prep_kernel(const float* __restrict__ qkv, const float* __restrict__ decay_logits,
                                const float* __restrict__ beta_logits, const float* __restrict__ a_log,
                                const float* __restrict__ dt_bias, float* __restrict__ prep, int T, int n_heads,
                                int num_householder, int v_dim, int prep_stride) {
    moengine::kernels::pdl_wait();
    const int warp_global = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total = T * n_heads;
    if (warp_global >= total) return;
    const int t = warp_global / n_heads;
    const int h = warp_global - t * n_heads;

    const int q_dim = n_heads * kGdpQkDim;
    const int k_dim = n_heads * num_householder * kGdpQkDim;
    const int v_total = n_heads * num_householder * v_dim;
    const int channels = q_dim + k_dim + v_total;
    const float* row = qkv + static_cast<int64_t>(t) * channels;
    float* rec = prep + (static_cast<int64_t>(t) * n_heads + h) * prep_stride;

    if (lane == 0) {
        float dec_x = decay_logits[static_cast<int64_t>(t) * n_heads + h] + dt_bias[h];
        float sp = (dec_x <= 20.0f) ? log1pf(expf(dec_x)) : dec_x;
        rec[0] = expf(-expf(a_log[h]) * sp);
        for (int hh = 0; hh < num_householder; ++hh) {
            rec[2 + hh] = sigmoidf(beta_logits[static_cast<int64_t>(t) * n_heads * num_householder +
                                                 h * num_householder + hh]);
        }
    }

    const float q_scale = rsqrtf(static_cast<float>(kGdpQkDim));
    const float* q_src = row + h * kGdpQkDim;
    float q0 = q_src[lane];
    float q1 = q_src[lane + 32];
    float q2 = q_src[lane + 64];
    float q3 = q_src[lane + 96];
    float q_sq = warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
    float q_inv = rsqrtf(q_sq + 1e-6f) * q_scale;
    if (lane == 0) rec[1] = q_inv;

    float* q_dst = rec + 2 + num_householder;
    q_dst[lane] = q0;
    q_dst[lane + 32] = q1;
    q_dst[lane + 64] = q2;
    q_dst[lane + 96] = q3;

    for (int hh = 0; hh < num_householder; ++hh) {
        const float* k_src = row + q_dim + (h * num_householder + hh) * kGdpQkDim;
        float k0 = k_src[lane];
        float k1 = k_src[lane + 32];
        float k2 = k_src[lane + 64];
        float k3 = k_src[lane + 96];
        float k_sq = warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        float k_inv = rsqrtf(k_sq + 1e-6f);
        k0 *= k_inv;
        k1 *= k_inv;
        k2 *= k_inv;
        k3 *= k_inv;
        float* k_dst = q_dst + kGdpQkDim + hh * kGdpQkDim;
        k_dst[lane] = k0;
        k_dst[lane + 32] = k1;
        k_dst[lane + 64] = k2;
        k_dst[lane + 96] = k3;
    }
}

template <bool PREP>
__device__ __forceinline__ void gdp_load_tok_128(GdpTok128& tok, int t, int h, int lane, int n_heads,
                                                 int num_householder, int channels, int q_dim,
                                                 const float* __restrict__ qkv,
                                                 const float* __restrict__ decay_logits,
                                                 const float* __restrict__ beta_logits,
                                                 const float* __restrict__ prep, int prep_stride) {
    if constexpr (PREP) {
        const float* rec = prep + (static_cast<int64_t>(t) * n_heads + h) * prep_stride;
        tok.alpha = rec[0];
        tok.qinv = rec[1];
        #pragma unroll
        for (int hh = 0; hh < kMaxHouseholder; ++hh) {
            if (hh < num_householder) tok.beta[hh] = rec[2 + hh];
        }
        const float* qd = rec + 2 + num_householder;
        tok.q[0] = qd[lane];
        tok.q[1] = qd[lane + 32];
        tok.q[2] = qd[lane + 64];
        tok.q[3] = qd[lane + 96];
        #pragma unroll
        for (int hh = 0; hh < kMaxHouseholder; ++hh) {
            if (hh < num_householder) {
                const float* kd = qd + kGdpQkDim + hh * kGdpQkDim;
                tok.k[hh][0] = kd[lane];
                tok.k[hh][1] = kd[lane + 32];
                tok.k[hh][2] = kd[lane + 64];
                tok.k[hh][3] = kd[lane + 96];
            }
        }
    } else {
        const float* row = qkv + static_cast<int64_t>(t) * channels;
        tok.dec = decay_logits[static_cast<int64_t>(t) * n_heads + h];
        #pragma unroll
        for (int hh = 0; hh < kMaxHouseholder; ++hh) {
            if (hh < num_householder) {
                tok.beta[hh] = beta_logits[static_cast<int64_t>(t) * n_heads * num_householder +
                                            h * num_householder + hh];
            }
        }
        const float* q_src = row + h * kGdpQkDim;
        tok.q[0] = q_src[lane];
        tok.q[1] = q_src[lane + 32];
        tok.q[2] = q_src[lane + 64];
        tok.q[3] = q_src[lane + 96];
        #pragma unroll
        for (int hh = 0; hh < kMaxHouseholder; ++hh) {
            if (hh < num_householder) {
                const float* k_src = row + q_dim + (h * num_householder + hh) * kGdpQkDim;
                tok.k[hh][0] = k_src[lane];
                tok.k[hh][1] = k_src[lane + 32];
                tok.k[hh][2] = k_src[lane + 64];
                tok.k[hh][3] = k_src[lane + 96];
            }
        }
    }
}

template <bool PREP>
__device__ __forceinline__ void gdp_step_tok_128(const GdpTok128& tok, float& a0, float& a1, float& a2, float& a3,
                                                 float& b0, float& b1, float& b2, float& b3, bool has1,
                                                 const float* __restrict__ v_head_base, int v_dim, int vi0, int vi1,
                                                 int num_householder, float a_val, float dt_b, float q_scale,
                                                 float& y0_out, float& y1_out) {
    float alpha;
    float q_inv;
    if constexpr (PREP) {
        alpha = tok.alpha;
        q_inv = tok.qinv;
    } else {
        float dec_x = tok.dec + dt_b;
        float sp = (dec_x <= 20.0f) ? log1pf(expf(dec_x)) : dec_x;
        alpha = expf(-a_val * sp);
        float q0 = tok.q[0];
        float q1 = tok.q[1];
        float q2 = tok.q[2];
        float q3 = tok.q[3];
        float q_sq = warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        q_inv = rsqrtf(q_sq + 1e-6f) * q_scale;
    }

    #pragma unroll
    for (int hh = 0; hh < kMaxHouseholder; ++hh) {
        if (hh >= num_householder) continue;
        float k0;
        float k1;
        float k2;
        float k3;
        float beta;
        if constexpr (PREP) {
            k0 = tok.k[hh][0];
            k1 = tok.k[hh][1];
            k2 = tok.k[hh][2];
            k3 = tok.k[hh][3];
            beta = tok.beta[hh];
        } else {
            float r0 = tok.k[hh][0];
            float r1 = tok.k[hh][1];
            float r2 = tok.k[hh][2];
            float r3 = tok.k[hh][3];
            float k_sq = warp_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
            float k_inv = rsqrtf(k_sq + 1e-6f);
            k0 = r0 * k_inv;
            k1 = r1 * k_inv;
            k2 = r2 * k_inv;
            k3 = r3 * k_inv;
            beta = sigmoidf(tok.beta[hh]);
        }

        if (hh == 0) {
            a0 *= alpha;
            a1 *= alpha;
            a2 *= alpha;
            a3 *= alpha;
            if (has1) {
                b0 *= alpha;
                b1 *= alpha;
                b2 *= alpha;
                b3 *= alpha;
            }
        }

        const float* v_src = v_head_base + hh * v_dim;
        float pred0 = warp_sum(a0 * k0 + a1 * k1 + a2 * k2 + a3 * k3);
        float delta0 = beta * (v_src[vi0] - pred0);
        a0 = fmaf(delta0, k0, a0);
        a1 = fmaf(delta0, k1, a1);
        a2 = fmaf(delta0, k2, a2);
        a3 = fmaf(delta0, k3, a3);
        if (has1) {
            float pred1 = warp_sum(b0 * k0 + b1 * k1 + b2 * k2 + b3 * k3);
            float delta1 = beta * (v_src[vi1] - pred1);
            b0 = fmaf(delta1, k0, b0);
            b1 = fmaf(delta1, k1, b1);
            b2 = fmaf(delta1, k2, b2);
            b3 = fmaf(delta1, k3, b3);
        }
    }

    float q0 = tok.q[0];
    float q1 = tok.q[1];
    float q2 = tok.q[2];
    float q3 = tok.q[3];
    y0_out = warp_sum(a0 * q0 + a1 * q1 + a2 * q2 + a3 * q3) * q_inv;
    y1_out = has1 ? (warp_sum(b0 * q0 + b1 * q1 + b2 * q2 + b3 * q3) * q_inv) : 0.0f;
}

__device__ __forceinline__ void gdp_write_snap_128(float* __restrict__ ssm_snap, size_t ssm_snap_stride, int t, int h,
                                                   int v_dim, int vi, int lane, float x0, float x1, float x2,
                                                   float x3) {
    float* sn = ssm_snap + static_cast<size_t>(t) * ssm_snap_stride +
                (static_cast<size_t>(h) * v_dim + vi) * kGdpQkDim;
    sn[lane] = x0;
    sn[lane + 32] = x1;
    sn[lane + 64] = x2;
    sn[lane + 96] = x3;
}

// Register-resident GDP recurrence for qk_dim == 128: one warp per two (head, vi) rows, each lane holding
// 4 columns (lane, lane+32, lane+64, lane+96) in registers across the entire T loop. With the `prep` scratch
// the token loop only loads precomputed alpha/beta/q_inv/q/k_norm; the token pipeline loads t+1 before updating t.
template <bool PREP>
__global__ void gdp_recurrence_128_kernel(float* __restrict__ ssm_state, const float* __restrict__ qkv,
                                          const float* __restrict__ decay_logits, const float* __restrict__ beta_logits,
                                          const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                          const float* __restrict__ prep, int prep_stride, float* __restrict__ out,
                                          int T, int n_heads, int v_dim, int num_householder,
                                          float* __restrict__ ssm_snap, size_t ssm_snap_stride, float* __restrict__ ssm_out, bool keep_ssm) {
    moengine::kernels::pdl_wait();
    int h = blockIdx.x;
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warps_per_block = blockDim.x >> 5;
    int vi0 = (blockIdx.y * warps_per_block + warp_in_blk) * 2;
    if (vi0 >= v_dim) return;
    int vi1 = vi0 + 1;
    bool has1 = vi1 < v_dim;

    float* s_row0 = ssm_state + (static_cast<int64_t>(h) * v_dim + vi0) * kGdpQkDim;
    float a0 = s_row0[lane];
    float a1 = s_row0[lane + 32];
    float a2 = s_row0[lane + 64];
    float a3 = s_row0[lane + 96];
    float b0 = 0.0f;
    float b1 = 0.0f;
    float b2 = 0.0f;
    float b3 = 0.0f;
    float* s_row1 = nullptr;
    if (has1) {
        s_row1 = ssm_state + (static_cast<int64_t>(h) * v_dim + vi1) * kGdpQkDim;
        b0 = s_row1[lane];
        b1 = s_row1[lane + 32];
        b2 = s_row1[lane + 64];
        b3 = s_row1[lane + 96];
    }

    const int q_dim = n_heads * kGdpQkDim;
    const int k_dim = n_heads * num_householder * kGdpQkDim;
    const int v_total = n_heads * num_householder * v_dim;
    const int channels = q_dim + k_dim + v_total;
    const float q_scale = rsqrtf(static_cast<float>(kGdpQkDim));
    const float a_val = expf(a_log[h]);
    const float dt_b = dt_bias[h];

    GdpTok128 tokA;
    GdpTok128 tokB;
    if (T > 0) {
        gdp_load_tok_128<PREP>(tokA, 0, h, lane, n_heads, num_householder, channels, q_dim, qkv, decay_logits,
                               beta_logits, prep, prep_stride);
    }

    for (int t = 0; t < T; t += 2) {
        const int t1 = t + 1;
        if (t1 < T) {
            // Prefetch t+1 before updating t's state.
            gdp_load_tok_128<PREP>(tokB, t1, h, lane, n_heads, num_householder, channels, q_dim, qkv, decay_logits,
                                   beta_logits, prep, prep_stride);
        }
        {
            const float* v_head = qkv + static_cast<int64_t>(t) * channels + q_dim + k_dim +
                                  h * num_householder * v_dim;
            float y0;
            float y1;
            gdp_step_tok_128<PREP>(tokA, a0, a1, a2, a3, b0, b1, b2, b3, has1, v_head, v_dim, vi0, vi1,
                                   num_householder, a_val, dt_b, q_scale, y0, y1);
            if (lane == 0) {
                out[static_cast<int64_t>(t) * n_heads * v_dim + h * v_dim + vi0] = y0;
                if (has1) {
                    out[static_cast<int64_t>(t) * n_heads * v_dim + h * v_dim + vi1] = y1;
                }
            }
            if (ssm_snap && t + 1 < T) {
                gdp_write_snap_128(ssm_snap, ssm_snap_stride, t, h, v_dim, vi0, lane, a0, a1, a2, a3);
                if (has1) gdp_write_snap_128(ssm_snap, ssm_snap_stride, t, h, v_dim, vi1, lane, b0, b1, b2, b3);
            }
        }
        if (t1 >= T) break;
        const int t2 = t + 2;
        if (t2 < T) {
            // Prefetch t+2 before updating t+1's state.
            gdp_load_tok_128<PREP>(tokA, t2, h, lane, n_heads, num_householder, channels, q_dim, qkv, decay_logits,
                                   beta_logits, prep, prep_stride);
        }
        {
            const float* v_head = qkv + static_cast<int64_t>(t1) * channels + q_dim + k_dim +
                                  h * num_householder * v_dim;
            float y0;
            float y1;
            gdp_step_tok_128<PREP>(tokB, a0, a1, a2, a3, b0, b1, b2, b3, has1, v_head, v_dim, vi0, vi1,
                                   num_householder, a_val, dt_b, q_scale, y0, y1);
            if (lane == 0) {
                out[static_cast<int64_t>(t1) * n_heads * v_dim + h * v_dim + vi0] = y0;
                if (has1) {
                    out[static_cast<int64_t>(t1) * n_heads * v_dim + h * v_dim + vi1] = y1;
                }
            }
            if (ssm_snap && t1 + 1 < T) {
                gdp_write_snap_128(ssm_snap, ssm_snap_stride, t1, h, v_dim, vi0, lane, a0, a1, a2, a3);
                if (has1) gdp_write_snap_128(ssm_snap, ssm_snap_stride, t1, h, v_dim, vi1, lane, b0, b1, b2, b3);
            }
        }
    }

    float* o_base = ssm_out ? ssm_out : (keep_ssm ? nullptr : ssm_state);
    if (o_base != nullptr) {
        float* o_row0 = o_base + (static_cast<int64_t>(h) * v_dim + vi0) * kGdpQkDim;
        o_row0[lane] = a0;
        o_row0[lane + 32] = a1;
        o_row0[lane + 64] = a2;
        o_row0[lane + 96] = a3;
        if (has1) {
            float* o_row1 = o_base + (static_cast<int64_t>(h) * v_dim + vi1) * kGdpQkDim;
            o_row1[lane] = b0;
            o_row1[lane + 32] = b1;
            o_row1[lane + 64] = b2;
            o_row1[lane + 96] = b3;
        }
    }
}

// Multi-segment register-resident GDP recurrence for qk_dim == 128 (`blockIdx.z = seg`):
// Executes the exact same per-token load and update helpers as `gdp_recurrence_128_kernel`, so every segment's output
// and final state are bitwise identical to running each segment alone.
template <bool PREP, typename SegTable>
__global__ void gdp_recurrence_128_segs_kernel(SegTable segs, const float* __restrict__ qkv,
                                               const float* __restrict__ decay_logits,
                                               const float* __restrict__ beta_logits,
                                               const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                               const float* __restrict__ prep, int prep_stride,
                                               float* __restrict__ out, int n_heads, int v_dim, int num_householder) {
    moengine::kernels::pdl_wait();
    const int s = static_cast<int>(blockIdx.z);
    if (s >= segs.n) return;
    const int r0 = gdp_seg_row0(segs, s);
    const int T = gdp_seg_row0(segs, s + 1) - r0;
    if (T <= 0) return;

    const int h = blockIdx.x;
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int vi0 = (blockIdx.y * warps_per_block + warp_in_blk) * 2;
    if (vi0 >= v_dim) return;
    const int vi1 = vi0 + 1;
    const bool has1 = vi1 < v_dim;

    float* ssm_state = gdp_seg_ssm_state(segs, s);
    float* s_row0 = ssm_state + (static_cast<int64_t>(h) * v_dim + vi0) * kGdpQkDim;
    float a0 = s_row0[lane];
    float a1 = s_row0[lane + 32];
    float a2 = s_row0[lane + 64];
    float a3 = s_row0[lane + 96];
    float b0 = 0.0f;
    float b1 = 0.0f;
    float b2 = 0.0f;
    float b3 = 0.0f;
    if (has1) {
        float* s_row1 = ssm_state + (static_cast<int64_t>(h) * v_dim + vi1) * kGdpQkDim;
        b0 = s_row1[lane];
        b1 = s_row1[lane + 32];
        b2 = s_row1[lane + 64];
        b3 = s_row1[lane + 96];
    }

    const int q_dim = n_heads * kGdpQkDim;
    const int k_dim = n_heads * num_householder * kGdpQkDim;
    const int v_total = n_heads * num_householder * v_dim;
    const int channels = q_dim + k_dim + v_total;
    const float q_scale = rsqrtf(static_cast<float>(kGdpQkDim));
    const float a_val = expf(a_log[h]);
    const float dt_b = dt_bias[h];

    const float* seg_qkv = qkv + static_cast<int64_t>(r0) * channels;
    const float* seg_dec = decay_logits + static_cast<int64_t>(r0) * n_heads;
    const float* seg_beta = beta_logits + static_cast<int64_t>(r0) * n_heads * num_householder;
    const float* seg_prep = prep ? (prep + static_cast<int64_t>(r0) * n_heads * prep_stride) : nullptr;
    float* seg_out = out + static_cast<int64_t>(r0) * n_heads * v_dim;

    GdpTok128 tokA;
    GdpTok128 tokB;
    gdp_load_tok_128<PREP>(tokA, 0, h, lane, n_heads, num_householder, channels, q_dim, seg_qkv, seg_dec, seg_beta,
                           seg_prep, prep_stride);

    for (int t = 0; t < T; t += 2) {
        const int t1 = t + 1;
        if (t1 < T) {
            gdp_load_tok_128<PREP>(tokB, t1, h, lane, n_heads, num_householder, channels, q_dim, seg_qkv, seg_dec,
                                   seg_beta, seg_prep, prep_stride);
        }
        {
            const float* v_head = seg_qkv + static_cast<int64_t>(t) * channels + q_dim + k_dim +
                                  h * num_householder * v_dim;
            float y0;
            float y1;
            gdp_step_tok_128<PREP>(tokA, a0, a1, a2, a3, b0, b1, b2, b3, has1, v_head, v_dim, vi0, vi1,
                                   num_householder, a_val, dt_b, q_scale, y0, y1);
            if (lane == 0) {
                seg_out[static_cast<int64_t>(t) * n_heads * v_dim + h * v_dim + vi0] = y0;
                if (has1) {
                    seg_out[static_cast<int64_t>(t) * n_heads * v_dim + h * v_dim + vi1] = y1;
                }
            }
        }
        if (t1 >= T) break;
        const int t2 = t + 2;
        if (t2 < T) {
            gdp_load_tok_128<PREP>(tokA, t2, h, lane, n_heads, num_householder, channels, q_dim, seg_qkv, seg_dec,
                                   seg_beta, seg_prep, prep_stride);
        }
        {
            const float* v_head = seg_qkv + static_cast<int64_t>(t1) * channels + q_dim + k_dim +
                                  h * num_householder * v_dim;
            float y0;
            float y1;
            gdp_step_tok_128<PREP>(tokB, a0, a1, a2, a3, b0, b1, b2, b3, has1, v_head, v_dim, vi0, vi1,
                                   num_householder, a_val, dt_b, q_scale, y0, y1);
            if (lane == 0) {
                seg_out[static_cast<int64_t>(t1) * n_heads * v_dim + h * v_dim + vi0] = y0;
                if (has1) {
                    seg_out[static_cast<int64_t>(t1) * n_heads * v_dim + h * v_dim + vi1] = y1;
                }
            }
        }
    }

    float* ssm_out = gdp_seg_ssm_out(segs, s);
    float* o_base = ssm_out ? ssm_out : (gdp_seg_keep_ssm(segs, s) ? nullptr : ssm_state);
    if (o_base != nullptr) {
        float* o_row0 = o_base + (static_cast<int64_t>(h) * v_dim + vi0) * kGdpQkDim;
        o_row0[lane] = a0;
        o_row0[lane + 32] = a1;
        o_row0[lane + 64] = a2;
        o_row0[lane + 96] = a3;
        if (has1) {
            float* o_row1 = o_base + (static_cast<int64_t>(h) * v_dim + vi1) * kGdpQkDim;
            o_row1[lane] = b0;
            o_row1[lane + 32] = b1;
            o_row1[lane + 64] = b2;
            o_row1[lane + 96] = b3;
        }
    }
}

// Generic fallback for non-128 qk_dim (shared by the single-segment and device-table-segment entry points).
__device__ __forceinline__ void gdp_recurrence_generic_block(
    float* __restrict__ ssm_state, const float* __restrict__ qkv, const float* __restrict__ decay_logits,
    const float* __restrict__ beta_logits, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float* __restrict__ out, int T, int n_heads, int qk_dim, int v_dim, int num_householder,
    float* __restrict__ ssm_out, bool keep_ssm, int h, float* smem) {
    int tid = threadIdx.x;  // 0..127 (qk_dim == 128)
    float* S = smem;                                 // [v_dim, qk_dim]
    float* q_buf = S + v_dim * qk_dim;               // [qk_dim]
    float* k_buf = q_buf + qk_dim;                   // [qk_dim]
    float* red = k_buf + qk_dim;                     // [8]

    float* g_state = ssm_state + static_cast<int64_t>(h) * v_dim * qk_dim;
    for (int vi = 0; vi < v_dim; ++vi) {
        if (tid < qk_dim) {
            S[vi * qk_dim + tid] = g_state[vi * qk_dim + tid];
        }
    }
    __syncthreads();

    int q_dim = n_heads * qk_dim;
    int k_dim = n_heads * num_householder * qk_dim;
    int v_total = n_heads * num_householder * v_dim;
    int channels = q_dim + k_dim + v_total;
    float q_scale = rsqrtf(static_cast<float>(qk_dim));
    float a_val = expf(a_log[h]);
    float dt_b = dt_bias[h];

    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = (blockDim.x + 31) >> 5;

    for (int t = 0; t < T; ++t) {
        const float* row = qkv + static_cast<int64_t>(t) * channels;
        float dec_x = decay_logits[static_cast<int64_t>(t) * n_heads + h] + dt_b;
        float sp = (dec_x <= 20.0f) ? log1pf(expf(dec_x)) : dec_x;
        float alpha = expf(-a_val * sp);

        // Run num_householder sequential delta-rule updates (decay on hh == 0 only).
        for (int hh = 0; hh < num_householder; ++hh) {
            const float* k_src = row + q_dim + (h * num_householder + hh) * qk_dim;
            const float* v_src = row + q_dim + k_dim + (h * num_householder + hh) * v_dim;
            float beta = sigmoidf(beta_logits[static_cast<int64_t>(t) * n_heads * num_householder +
                                              h * num_householder + hh]);

            // L2-normalize k with eps = 1e-6.
            float kv = (tid < qk_dim) ? k_src[tid] : 0.0f;
            float ksq = warp_sum(kv * kv);
            if (lane == 0) red[wid] = ksq;
            __syncthreads();
            float k_tot = (tid < n_warps) ? red[tid] : 0.0f;
            if (wid == 0) {
                k_tot = warp_sum(k_tot);
                if (lane == 0) red[0] = rsqrtf(k_tot + 1e-6f);
            }
            __syncthreads();
            if (tid < qk_dim) k_buf[tid] = kv * red[0];
            __syncthreads();

            float decay_step = (hh == 0) ? alpha : 1.0f;
            for (int vi = 0; vi < v_dim; ++vi) {
                float s_ij = (tid < qk_dim) ? (S[vi * qk_dim + tid] * decay_step) : 0.0f;
                float prod = (tid < qk_dim) ? (s_ij * k_buf[tid]) : 0.0f;
                float psum = warp_sum(prod);
                if (lane == 0) red[wid] = psum;
                __syncthreads();
                float pred = (tid < n_warps) ? red[tid] : 0.0f;
                if (wid == 0) {
                    pred = warp_sum(pred);
                    if (lane == 0) red[0] = beta * (v_src[vi] - pred);
                }
                __syncthreads();
                if (tid < qk_dim) {
                    S[vi * qk_dim + tid] = fmaf(red[0], k_buf[tid], s_ij);
                }
            }
            __syncthreads();
        }

        // L2-normalize q with eps = 1e-6, scale by 1/sqrt(qk_dim), and read out y = S * q.
        const float* q_src = row + h * qk_dim;
        float qv = (tid < qk_dim) ? q_src[tid] : 0.0f;
        float qsq = warp_sum(qv * qv);
        if (lane == 0) red[wid] = qsq;
        __syncthreads();
        float q_tot = (tid < n_warps) ? red[tid] : 0.0f;
        if (wid == 0) {
            q_tot = warp_sum(q_tot);
            if (lane == 0) red[0] = rsqrtf(q_tot + 1e-6f) * q_scale;
        }
        __syncthreads();
        if (tid < qk_dim) q_buf[tid] = qv * red[0];
        __syncthreads();

        float* out_row = out + static_cast<int64_t>(t) * n_heads * v_dim + h * v_dim;
        for (int vi = 0; vi < v_dim; ++vi) {
            float prod = (tid < qk_dim) ? (S[vi * qk_dim + tid] * q_buf[tid]) : 0.0f;
            float psum = warp_sum(prod);
            if (lane == 0) red[wid] = psum;
            __syncthreads();
            float yv = (tid < n_warps) ? red[tid] : 0.0f;
            if (wid == 0) {
                yv = warp_sum(yv);
                if (lane == 0) out_row[vi] = yv;
            }
            __syncthreads();
        }
    }

    float* out_state = (keep_ssm && ssm_out == nullptr) ? nullptr :
                       (ssm_out ? ssm_out + static_cast<int64_t>(h) * v_dim * qk_dim : g_state);
    if (out_state != nullptr) {
        for (int vi = 0; vi < v_dim; ++vi) {
            if (tid < qk_dim) {
                out_state[vi * qk_dim + tid] = S[vi * qk_dim + tid];
            }
        }
    }
}

__global__ void gdp_recurrence_kernel(float* __restrict__ ssm_state, const float* __restrict__ qkv,
                                      const float* __restrict__ decay_logits, const float* __restrict__ beta_logits,
                                      const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                      float* __restrict__ out, int T, int n_heads, int qk_dim, int v_dim,
                                      int num_householder, float* __restrict__ ssm_out, bool keep_ssm) {
    moengine::kernels::pdl_wait();
    const int h = blockIdx.x;
    extern __shared__ float smem[];
    gdp_recurrence_generic_block(ssm_state, qkv, decay_logits, beta_logits, a_log, dt_bias, out, T, n_heads, qk_dim,
                                 v_dim, num_householder, ssm_out, keep_ssm, h, smem);
}

__global__ void gdp_recurrence_segs_generic_kernel(GdpSegPtrTable segs, const float* __restrict__ qkv,
                                                   const float* __restrict__ decay_logits,
                                                   const float* __restrict__ beta_logits,
                                                   const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                   float* __restrict__ out, int n_heads, int qk_dim, int v_dim,
                                                   int num_householder) {
    moengine::kernels::pdl_wait();
    const int s = static_cast<int>(blockIdx.y);
    if (s >= segs.n) return;
    const int r0 = gdp_seg_row0(segs, s);
    const int T = gdp_seg_row0(segs, s + 1) - r0;
    if (T <= 0) return;
    const int h = blockIdx.x;
    const int q_dim = n_heads * qk_dim;
    const int k_dim = n_heads * num_householder * qk_dim;
    const int v_total = n_heads * num_householder * v_dim;
    const int channels = q_dim + k_dim + v_total;
    float* ssm_state = gdp_seg_ssm_state(segs, s);
    const float* seg_qkv = qkv + static_cast<int64_t>(r0) * channels;
    const float* seg_dec = decay_logits + static_cast<int64_t>(r0) * n_heads;
    const float* seg_beta = beta_logits + static_cast<int64_t>(r0) * n_heads * num_householder;
    float* seg_out = out + static_cast<int64_t>(r0) * n_heads * v_dim;
    extern __shared__ float smem[];
    gdp_recurrence_generic_block(ssm_state, seg_qkv, seg_dec, seg_beta, a_log, dt_bias, seg_out, T, n_heads, qk_dim,
                                 v_dim, num_householder, nullptr, gdp_seg_keep_ssm(segs, s) != 0, h, smem);
}

__global__ void gdp_gated_rmsnorm_kernel(const float* __restrict__ y, const float* __restrict__ gate,
                                         const float* __restrict__ weight, float* __restrict__ out,
                                         int n_heads, int v_dim, float eps) {
    moengine::kernels::pdl_wait();
    int t = blockIdx.y;
    int h = blockIdx.x;
    int tid = threadIdx.x;  // 0..v_dim-1 (64)
    int base = h * v_dim;
    int64_t off = static_cast<int64_t>(t) * n_heads * v_dim + base + tid;

    float z = (tid < v_dim) ? (y[off] * siluf(gate[off])) : 0.0f;

    __shared__ float smem[8];
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = (blockDim.x + 31) >> 5;
    float s = warp_sum(z * z);
    if (lane == 0) smem[wid] = s;
    __syncthreads();
    float tot = (tid < n_warps) ? smem[tid] : 0.0f;
    if (wid == 0) {
        tot = warp_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(v_dim) + eps);
    }
    __syncthreads();
    if (tid < v_dim) {
        out[off] = z * smem[0] * weight[base + tid];
    }
}

__global__ void gdp_record_decay_beta_segs_kernel(const float* __restrict__ decay, const float* __restrict__ beta,
                                                 float** rec_decay_ptrs, float** rec_beta_ptrs,
                                                 const int32_t* __restrict__ row0, int n, int n_heads,
                                                 int num_householder) {
    moengine::kernels::pdl_wait();
    const int s = static_cast<int>(blockIdx.y);
    if (s >= n) return;
    const int r0 = row0[s];
    const int T = row0[s + 1] - r0;
    if (T <= 0) return;
    float* dst_dec = rec_decay_ptrs[s];
    float* dst_beta = rec_beta_ptrs[s];
    const int stride = gridDim.x * blockDim.x;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (dst_dec != nullptr) {
        const int dec_per_row = n_heads;
        const int nd = T * dec_per_row;
        for (int i = tid; i < nd; i += stride) {
            dst_dec[i] = decay[static_cast<size_t>(r0) * dec_per_row + i];
        }
    }
    if (dst_beta != nullptr) {
        const int beta_per_row = n_heads * num_householder;
        const int nb = T * beta_per_row;
        for (int i = tid; i < nb; i += stride) {
            dst_beta[i] = beta[static_cast<size_t>(r0) * beta_per_row + i];
        }
    }
}

}  // namespace

void gdp_conv1d_silu(float* conv_state, const float* qkv_in, const float* conv_w, float* qkv_out, int T,
                     int channels, int kernel_size, void* stream, float* conv_snap, size_t conv_snap_stride,
                     bool bf16_conv_state) {
    if (T <= 0 || channels <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    int threads = 256;
    const int bf16_flag = bf16_conv_state ? 1 : 0;
    if (T >= 64 && kernel_size >= 1 && kernel_size <= 8) {
        constexpr int kChunkTokens = 64;
        int chunks = (T + kChunkTokens - 1) / kChunkTokens;
        dim3 grid((channels + threads - 1) / threads, chunks);
        moengine::kernels::launch_pdl(gdp_conv1d_silu_chunk_kernel, grid, threads, 0, cu, conv_state, qkv_in, conv_w,
                                      qkv_out, T, channels, kernel_size, conv_snap, conv_snap_stride, kChunkTokens,
                                      bf16_flag);
        check_cuda(cudaGetLastError(), "gdp_conv1d_silu_chunk");
        int hist = kernel_size - 1;
        if (hist > 0) {
            int total = channels * hist;
            int state_threads = 256;
            int state_blocks = (total + state_threads - 1) / state_threads;
            moengine::kernels::launch_pdl(gdp_conv1d_state_kernel, state_blocks, state_threads, 0, cu, conv_state,
                                          qkv_in, T, channels, hist, bf16_flag);
            check_cuda(cudaGetLastError(), "gdp_conv1d_silu_state");
        }
        return;
    }
    int blocks = (channels + threads - 1) / threads;
    moengine::kernels::launch_pdl(gdp_conv1d_silu_kernel, blocks, threads, 0, cu, conv_state, qkv_in, conv_w, qkv_out,
                                  T, channels, kernel_size, conv_snap, conv_snap_stride, bf16_flag);
    check_cuda(cudaGetLastError(), "gdp_conv1d_silu");
}

void gdp_conv1d_silu_record(const float* conv_state, const float* qkv_in, const float* conv_w, float* qkv_out,
                            float* in_copy, int T, int channels, int kernel_size, void* stream,
                            bool bf16_conv_state) {
    if (T <= 0 || channels <= 0) return;
    int threads = 256;
    int blocks = (channels + threads - 1) / threads;
    moengine::kernels::launch_pdl(gdp_conv1d_silu_record_kernel, blocks, threads, 0, static_cast<cudaStream_t>(stream),
                                  conv_state, qkv_in, conv_w, qkv_out, in_copy, T, channels, kernel_size,
                                  bf16_conv_state ? 1 : 0);
    check_cuda(cudaGetLastError(), "gdp_conv1d_silu_record");
}

void gdp_conv1d_silu_replay(float* conv_state, const float* in_copy, const float* conv_w, float* qkv_out, int rows,
                            int channels, int kernel_size, bool write_out, void* stream, bool bf16_conv_state) {
    if (rows <= 0 || channels <= 0) return;
    int threads = 256;
    int blocks = (channels + threads - 1) / threads;
    moengine::kernels::launch_pdl(gdp_conv1d_silu_replay_kernel, blocks, threads, 0, static_cast<cudaStream_t>(stream),
                                  conv_state, in_copy, conv_w, qkv_out, rows, channels, kernel_size,
                                  write_out ? 1 : 0, bf16_conv_state ? 1 : 0);
    check_cuda(cudaGetLastError(), "gdp_conv1d_silu_replay");
}

void gdp_conv1d_state_from_inputs(float* conv_state, const float* in_copy, int rows, int channels, int kernel_size,
                                  void* stream, bool bf16_conv_state) {
    gdp_conv1d_silu_replay(conv_state, in_copy, nullptr, nullptr, rows, channels, kernel_size, false, stream,
                           bf16_conv_state);
}

size_t gdp_prep_scratch_floats(int T, int n_heads, int qk_dim, int num_householder) {
    if (T <= 0 || n_heads <= 0 || qk_dim <= 0 || num_householder <= 0) return 0;
    return static_cast<size_t>(T) * static_cast<size_t>(n_heads) *
           static_cast<size_t>(gdp_prep_stride(qk_dim, num_householder));
}

void gdp_prep(const float* qkv, const float* decay_logits, const float* beta_logits, const float* a_log,
              const float* dt_bias, float* prep, int T, int n_heads, int qk_dim, int v_dim, int num_householder,
              void* stream) {
    if (T <= 0 || n_heads <= 0 || !prep) return;
    if (qk_dim != kGdpQkDim) return;
    constexpr int kWarpsPerBlock = 4;
    int total_warps = T * n_heads;
    int blocks = (total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
    int stride = gdp_prep_stride(qk_dim, num_householder);
    moengine::kernels::launch_pdl(gdp_prep_kernel, blocks, kWarpsPerBlock * 32, 0, static_cast<cudaStream_t>(stream), qkv, decay_logits, beta_logits, a_log, dt_bias, prep, T, n_heads, num_householder, v_dim, stride);
    check_cuda(cudaGetLastError(), "gdp_prep");
}

void gdp_recurrence(float* ssm_state, const float* qkv, const float* decay_logits, const float* beta_logits,
                    const float* a_log, const float* dt_bias, float* out, int T, int n_heads, int qk_dim, int v_dim,
                    int num_householder, void* stream, float* ssm_snap, size_t ssm_snap_stride, const float* prep, float* ssm_out, bool keep_ssm) {
    if (T <= 0 || n_heads <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    if (qk_dim == kGdpQkDim && num_householder >= 1 && num_householder <= kMaxHouseholder) {
        constexpr int kWarpsPerBlock = 2;
        constexpr int kRowsPerWarp = 2;
        constexpr int kRowsPerBlock = kWarpsPerBlock * kRowsPerWarp;
        dim3 block(kWarpsPerBlock * 32);
        dim3 grid(n_heads, (v_dim + kRowsPerBlock - 1) / kRowsPerBlock);
        int stride = gdp_prep_stride(kGdpQkDim, num_householder);
        if (prep) {
            moengine::kernels::launch_pdl(gdp_recurrence_128_kernel<true>, grid, block, 0, cu, ssm_state, qkv, decay_logits, beta_logits, a_log, dt_bias, prep, stride, out, T, n_heads, v_dim,
                num_householder, ssm_snap, ssm_snap_stride, ssm_out, keep_ssm);
            check_cuda(cudaGetLastError(), "gdp_recurrence_128_prepped");
        } else {
            moengine::kernels::launch_pdl(gdp_recurrence_128_kernel<false>, grid, block, 0, cu, ssm_state, qkv, decay_logits, beta_logits, a_log, dt_bias, nullptr, stride, out, T, n_heads, v_dim,
                num_householder, ssm_snap, ssm_snap_stride, ssm_out, keep_ssm);
            check_cuda(cudaGetLastError(), "gdp_recurrence_128");
        }
        return;
    }
    int threads = 128;
    while (threads < qk_dim) threads <<= 1;
    size_t smem_bytes = static_cast<size_t>(v_dim * qk_dim + 2 * qk_dim + 8) * sizeof(float);
    moengine::kernels::launch_pdl(gdp_recurrence_kernel, n_heads, threads, smem_bytes, cu, ssm_state, qkv, decay_logits, beta_logits, a_log,
                                                                dt_bias, out, T, n_heads, qk_dim, v_dim,
                                                                num_householder, ssm_out, keep_ssm);
    check_cuda(cudaGetLastError(), "gdp_recurrence");
}

void gdp_gated_rmsnorm(const float* y, const float* gate, const float* weight, float* out, int T, int n_heads,
                       int v_dim, float eps, void* stream) {
    if (T <= 0 || n_heads <= 0) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    if (v_dim == kGdpPromptV) {
        dim3 grid((n_heads + 7) / 8, T);
        moengine::kernels::launch_pdl(gdp_gate_norm_warp_kernel, grid, 256, 0, cu, y, gate, weight, out, n_heads, eps);
        check_cuda(cudaGetLastError(), "gdp_gated_rmsnorm_warp");
        return;
    }
    int threads = 64;
    while (threads < v_dim) threads <<= 1;
    dim3 grid(n_heads, T);
    moengine::kernels::launch_pdl(gdp_gated_rmsnorm_kernel, grid, threads, 0, cu, y, gate, weight, out, n_heads, v_dim, eps);
    check_cuda(cudaGetLastError(), "gdp_gated_rmsnorm");
}

void gdp_gated_rmsnorm_to_q8_1(const float* y, const float* gate, const float* weight, void* q8_1_out, int T,
                               int n_heads, int v_dim, float eps, void* stream) {
    if (T <= 0 || n_heads <= 0) return;
    if (v_dim != kGdpPromptV) throw std::runtime_error("nemochonk gdp_gated_rmsnorm_to_q8_1: v_dim must be 64");
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    dim3 grid((n_heads + 7) / 8, T);
    moengine::kernels::launch_pdl(gdp_gate_norm_q8_1_warp_kernel, grid, 256, 0, cu, y, gate, weight,
                                                         static_cast<moengine::kernels::Q81Fm*>(q8_1_out), n_heads, eps);
    check_cuda(cudaGetLastError(), "gdp_gated_rmsnorm_to_q8_1");
}

int gdp_prompt_ab_stride(int n_heads, int num_householder) {
    if (n_heads <= 0 || num_householder < 1 || num_householder > 4) return 0;
    return (n_heads * (1 + num_householder + kGdpPromptRec) + 3) & ~3;
}

size_t gdp_prompt_ab_scratch_floats(int T, int n_heads, int num_householder) {
    const int stride = gdp_prompt_ab_stride(n_heads, num_householder);
    if (T <= 0 || stride <= 0) return 0;
    return static_cast<size_t>(T) * static_cast<size_t>(stride);
}

void gdp_conv_prep(const float* proj, const float* conv_w, float* conv_state, const float* decay_logits,
                   const float* beta_logits, const float* a_log, const float* dt_bias, float* conv_out, float* ab,
                   int ab_stride, int T, int n_heads, int qk_dim, int v_dim, int num_householder, int kernel_size,
                   void* stream, bool bf16_conv_state) {
    if (T <= 0 || n_heads <= 0) return;
    if (qk_dim != kGdpPromptK || v_dim != kGdpPromptV || num_householder < 1 || num_householder > 4 ||
        kernel_size < 2 || kernel_size > 9) {
        throw std::runtime_error("nemochonk gdp_conv_prep: unsupported geometry");
    }
    const int cols = n_heads * (kGdpPromptK * (1 + num_householder) + num_householder * kGdpPromptV);
    if ((cols % kGdpPromptK) != 0) throw std::runtime_error("nemochonk gdp_conv_prep: channel count not a multiple of 128");
    if (ab_stride < n_heads * (1 + num_householder)) {
        throw std::runtime_error("nemochonk gdp_conv_prep: ab stride too small");
    }
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(cols / kGdpPromptK + 1),
                    static_cast<unsigned>((T + kGdpConvRows - 1) / kGdpConvRows));
    switch (kernel_size) {
#define GDP_CONV_PREP_CASE(TAPS)                                                                         \
    case TAPS:                                                                                           \
        moengine::kernels::launch_pdl(gdp_conv_prep_rows_kernel<TAPS>, grid, kGdpPromptK, 0, cu,            \
            proj, conv_w, conv_state, conv_out, decay_logits, beta_logits, a_log, dt_bias, ab, ab_stride, T, \
            n_heads, num_householder);                                                                   \
        break;
        GDP_CONV_PREP_CASE(2)
        GDP_CONV_PREP_CASE(3)
        GDP_CONV_PREP_CASE(4)
        GDP_CONV_PREP_CASE(5)
        GDP_CONV_PREP_CASE(6)
        GDP_CONV_PREP_CASE(7)
        GDP_CONV_PREP_CASE(8)
        GDP_CONV_PREP_CASE(9)
#undef GDP_CONV_PREP_CASE
    }
    check_cuda(cudaGetLastError(), "gdp_conv_prep_rows");
    const int hist = kernel_size - 1;
    const int cthreads = 256;
    const int cblocks = (cols + cthreads - 1) / cthreads;
    moengine::kernels::launch_pdl(gdp_conv_commit_prompt_kernel, cblocks, cthreads, 0, cu, proj, conv_state, T, cols,
                                  hist, bf16_conv_state ? 1 : 0);
    check_cuda(cudaGetLastError(), "gdp_conv_commit_prompt");
}

void gdp_gram(const float* conv_out, float* ab, int ab_stride, int T, int n_heads, int v_dim, int num_householder,
              void* stream) {
    if (T <= 0 || n_heads <= 0) return;
    if (v_dim != kGdpPromptV || num_householder < 1 || num_householder > 4 || ab_stride <= 0) {
        throw std::runtime_error("nemochonk gdp_gram: unsupported geometry");
    }
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((n_heads + 7) / 8), static_cast<unsigned>(T));
    switch (num_householder) {
#define GDP_GRAM_CASE(N)                                                                                  \
    case N:                                                                                              \
        moengine::kernels::launch_pdl(gdp_gram_kernel<N>, grid, 256, 0, cu, conv_out, ab, ab_stride, n_heads); \
        break;
        GDP_GRAM_CASE(1)
        GDP_GRAM_CASE(2)
        GDP_GRAM_CASE(3)
        GDP_GRAM_CASE(4)
#undef GDP_GRAM_CASE
    }
    check_cuda(cudaGetLastError(), "gdp_gram");
}

void gdp_scan_prompt(const float* conv_out, const float* ab, int ab_stride, float* state, float* out, int T,
                     int n_heads, int v_dim, int num_householder, void* stream) {
    if (T <= 0 || n_heads <= 0) return;
    if (v_dim != kGdpPromptV || num_householder < 1 || num_householder > 4 || ab_stride <= 0) {
        throw std::runtime_error("nemochonk gdp_scan_prompt: unsupported geometry");
    }
    const int cols = n_heads * (kGdpPromptK * (1 + num_householder) + num_householder * kGdpPromptV);
    if ((n_heads * (1 + num_householder)) % 4 != 0 || (ab_stride % 4) != 0 || (cols % 4) != 0) {
        throw std::runtime_error("nemochonk gdp_scan_prompt: staging alignment");
    }
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const unsigned grid = static_cast<unsigned>(n_heads * (kGdpPromptV / kGdpScanBlkRows));
    const int threads = (kGdpScanWarps + 1) * 32;
    switch (num_householder) {
#define GDP_SCAN_CASE(N)                                                                                  \
    case N: {                                                                                            \
        constexpr int RS = kGdpPromptK * (1 + N) + kGdpPromptRec + N * kGdpScanBlkRows;                  \
        const size_t smem = static_cast<size_t>(kGdpScanStages) * RS * sizeof(float) +                       \
                            2 * static_cast<size_t>(kGdpScanStages) * sizeof(uint64_t);               \
        moengine::kernels::launch_pdl(gdp_scan_prompt_kernel<N>, grid, threads, smem, cu, conv_out, ab,      \
                                    ab_stride, state, out, T, n_heads);                                      \
        break;                                                                                           \
    }
        GDP_SCAN_CASE(1)
        GDP_SCAN_CASE(2)
        GDP_SCAN_CASE(3)
        GDP_SCAN_CASE(4)
#undef GDP_SCAN_CASE
    }
    check_cuda(cudaGetLastError(), "gdp_scan_prompt");
}

void gdp_conv1d_silu_segs(const GdpSegTable& segs, const float* qkv_in, const float* conv_w, float* qkv_out,
                          int channels, int kernel_size, void* stream, bool bf16_conv_state) {
    if (segs.n <= 0 || channels <= 0) return;
    if (segs.n > kGdpMaxSegs) throw std::runtime_error("nemochonk gdp_conv1d_silu_segs: too many segments");
    const int threads = 256;
    const dim3 grid(static_cast<unsigned>((channels + threads - 1) / threads), static_cast<unsigned>(segs.n));
    moengine::kernels::launch_pdl(gdp_conv1d_silu_segs_kernel<GdpSegTable>, grid, threads, 0,
                                  static_cast<cudaStream_t>(stream), segs, qkv_in, conv_w, qkv_out, channels,
                                  kernel_size, bf16_conv_state ? 1 : 0);
    check_cuda(cudaGetLastError(), "gdp_conv1d_silu_segs");
}

void gdp_conv1d_silu_segs_ptrs(const GdpSegPtrTable& segs, const float* qkv_in, const float* conv_w,
                               float* qkv_out, int channels, int kernel_size, void* stream, bool bf16_conv_state) {
    if (segs.n <= 0 || channels <= 0) return;
    if (segs.n > kGdpMaxSegs) throw std::runtime_error("nemochonk gdp_conv1d_silu_segs_ptrs: too many segments");
    const int threads = 256;
    const dim3 grid(static_cast<unsigned>((channels + threads - 1) / threads), static_cast<unsigned>(segs.n));
    moengine::kernels::launch_pdl(gdp_conv1d_silu_segs_kernel<GdpSegPtrTable>, grid, threads, 0,
                                  static_cast<cudaStream_t>(stream), segs, qkv_in, conv_w, qkv_out, channels,
                                  kernel_size, bf16_conv_state ? 1 : 0);
    check_cuda(cudaGetLastError(), "gdp_conv1d_silu_segs_ptrs");
}

void gdp_recurrence_segs(const GdpSegTable& segs, const float* qkv, const float* decay_logits, const float* beta_logits,
                         const float* a_log, const float* dt_bias, float* out, int n_heads, int qk_dim, int v_dim,
                         int num_householder, void* stream, const float* prep) {
    if (segs.n <= 0 || n_heads <= 0) return;
    if (segs.n > kGdpMaxSegs) throw std::runtime_error("nemochonk gdp_recurrence_segs: too many segments");
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    if (qk_dim == kGdpQkDim && num_householder <= kMaxHouseholder) {
        constexpr int kWarpsPerBlock = 4;
        const int blocks_y = (v_dim + 2 * kWarpsPerBlock - 1) / (2 * kWarpsPerBlock);
        const dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(blocks_y),
                        static_cast<unsigned>(segs.n));
        const int prep_stride = gdp_prep_stride(qk_dim, num_householder);
        if (prep != nullptr) {
            moengine::kernels::launch_pdl(gdp_recurrence_128_segs_kernel<true, GdpSegTable>, grid,
                                          kWarpsPerBlock * 32, 0, cu, segs, qkv, decay_logits, beta_logits, a_log,
                                          dt_bias, prep, prep_stride, out, n_heads, v_dim, num_householder);
        } else {
            moengine::kernels::launch_pdl(gdp_recurrence_128_segs_kernel<false, GdpSegTable>, grid,
                                          kWarpsPerBlock * 32, 0, cu, segs, qkv, decay_logits, beta_logits, a_log,
                                          dt_bias, nullptr, 0, out, n_heads, v_dim, num_householder);
        }
        check_cuda(cudaGetLastError(), "gdp_recurrence_128_segs");
        return;
    }
    const int q_dim = n_heads * qk_dim;
    const int k_dim = n_heads * num_householder * qk_dim;
    const int v_total = n_heads * num_householder * v_dim;
    const int channels = q_dim + k_dim + v_total;
    const int prep_stride = gdp_prep_stride(qk_dim, num_householder);
    for (int s = 0; s < segs.n; ++s) {
        const int r0 = segs.row0[s];
        const int T = segs.row0[s + 1] - r0;
        if (T <= 0) continue;
        gdp_recurrence(segs.ssm_state[s], qkv + static_cast<size_t>(r0) * channels,
                       decay_logits + static_cast<size_t>(r0) * n_heads,
                       beta_logits + static_cast<size_t>(r0) * n_heads * num_householder, a_log, dt_bias,
                       out + static_cast<size_t>(r0) * n_heads * v_dim, T, n_heads, qk_dim, v_dim, num_householder,
                       stream, nullptr, 0,
                       prep ? (prep + static_cast<size_t>(r0) * n_heads * prep_stride) : nullptr, segs.ssm_out[s], segs.keep_ssm[s] != 0);
    }
}

void gdp_recurrence_segs_ptrs(const GdpSegPtrTable& segs, const float* qkv, const float* decay_logits,
                              const float* beta_logits, const float* a_log, const float* dt_bias, float* out,
                              int n_heads, int qk_dim, int v_dim, int num_householder, void* stream,
                              const float* prep) {
    if (segs.n <= 0 || n_heads <= 0) return;
    if (segs.n > kGdpMaxSegs) throw std::runtime_error("nemochonk gdp_recurrence_segs_ptrs: too many segments");
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    if (qk_dim == kGdpQkDim && num_householder <= kMaxHouseholder) {
        constexpr int kWarpsPerBlock = 4;
        const int blocks_y = (v_dim + 2 * kWarpsPerBlock - 1) / (2 * kWarpsPerBlock);
        const dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(blocks_y),
                        static_cast<unsigned>(segs.n));
        const int prep_stride = gdp_prep_stride(qk_dim, num_householder);
        if (prep != nullptr) {
            moengine::kernels::launch_pdl(gdp_recurrence_128_segs_kernel<true, GdpSegPtrTable>, grid,
                                          kWarpsPerBlock * 32, 0, cu, segs, qkv, decay_logits, beta_logits, a_log,
                                          dt_bias, prep, prep_stride, out, n_heads, v_dim, num_householder);
        } else {
            moengine::kernels::launch_pdl(gdp_recurrence_128_segs_kernel<false, GdpSegPtrTable>, grid,
                                          kWarpsPerBlock * 32, 0, cu, segs, qkv, decay_logits, beta_logits, a_log,
                                          dt_bias, nullptr, 0, out, n_heads, v_dim, num_householder);
        }
        check_cuda(cudaGetLastError(), "gdp_recurrence_128_segs_ptrs");
        return;
    }
    int threads = 128;
    while (threads < qk_dim) threads <<= 1;
    const size_t smem_bytes = static_cast<size_t>(v_dim * qk_dim + 2 * qk_dim + 8) * sizeof(float);
    const dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(segs.n));
    moengine::kernels::launch_pdl(gdp_recurrence_segs_generic_kernel, grid, threads, smem_bytes, cu, segs, qkv,
                                  decay_logits, beta_logits, a_log, dt_bias, out, n_heads, qk_dim, v_dim,
                                  num_householder);
    check_cuda(cudaGetLastError(), "gdp_recurrence_segs_generic");
}

void gdp_record_decay_beta_segs(const float* decay, const float* beta, float** rec_decay_ptrs,
                                float** rec_beta_ptrs, const int32_t* row0, int n, int n_heads,
                                int num_householder, void* stream) {
    if (n <= 0 || n_heads <= 0) return;
    const dim3 grid(1, static_cast<unsigned>(n));
    moengine::kernels::launch_pdl(gdp_record_decay_beta_segs_kernel, grid, 256, 0,
                                  static_cast<cudaStream_t>(stream), decay, beta, rec_decay_ptrs, rec_beta_ptrs,
                                  row0, n, n_heads, num_householder);
    check_cuda(cudaGetLastError(), "gdp_record_decay_beta_segs");
}

}  // namespace moengine::models::nemochonk::kernels
