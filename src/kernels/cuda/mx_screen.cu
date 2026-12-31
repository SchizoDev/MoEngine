// src/kernels/cuda/mx_screen.cu - see include/moengine/kernels/mx_screen.hpp.
#include "moengine/kernels/mx_screen.hpp"
#include "moengine/kernels/bf16_bits.hpp"
#include "moengine/kernels/head_proxy.cuh"
#include "moengine/kernels/pdl.hpp"
#include "moengine/log.hpp"
#include "mx_mma.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace moengine::kernels {
namespace {

constexpr int kMxBlock = 132;   // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes

// One thread per 32-weight group: the group's MXFP8 values fitted into the copy.
template <int N_IN>
__global__ void mx_screen_pack_kernel(const uint8_t* __restrict__ head, int64_t n_rows, int64_t row0, int64_t n,
                                      uint4* __restrict__ wq, uint16_t* __restrict__ sc) {
    constexpr int NB = N_IN / 32;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * NB) return;
    const int64_t row = row0 + i / NB;
    const int g = (int) (i % NB);
    const uint8_t* blk = head + (size_t) row * (N_IN / 128) * kMxBlock + (size_t) (g / 4) * kMxBlock;
    const float d = mxmma::ue8m0_f32(blk[g % 4]);
    const uint8_t* q = blk + 4 + 32 * (g % 4);
    float w[32];
    for (int l = 0; l < 32; l += 2) {
        const uint32_t h2 = mxmma::e4m3x2_half2((uint32_t) q[l] | ((uint32_t) q[l + 1] << 8));
        const __half2 v = *reinterpret_cast<const __half2*>(&h2);
        w[l] = d * __low2float(v);
        w[l + 1] = d * __high2float(v);
    }
    px::pack_group<N_IN, true>(w, row, g, wq, sc);
}

// One thread per 32-weight group: the group's BF16 values fitted into the copy.
template <int N_IN>
__global__ void mx_screen_pack_bf16_kernel(const uint16_t* __restrict__ head, int64_t n_rows, int64_t row0, int64_t n,
                                           uint4* __restrict__ wq, uint16_t* __restrict__ sc) {
    constexpr int NB = N_IN / 32;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * NB) return;
    const int64_t row = row0 + i / NB;
    const int g = (int) (i % NB);
    const uint16_t* r = head + (size_t) row * (size_t) N_IN + (size_t) g * 32;
    float w[32];
    for (int l = 0; l < 32; ++l) w[l] = f32_from_bf16(r[l]);
    px::pack_group<N_IN, true>(w, row, g, wq, sc);
}

template <int N_IN>
struct ScoreSharedF32 {
    float4 x4[N_IN / 4];
    float xsum[N_IN / 32];
    float red[4][32];
};

// Native FP32 approximate scoring of a 32-row tile against the 2-bit proxy copy (zero q8_1 / zero dp4a).
template <int N_IN, bool MAPPED>
__global__ void __launch_bounds__(128) mx_screen_score_f32_kernel(const uint4* __restrict__ wq,
                                                                  const uint32_t* __restrict__ sc,
                                                                  const float* __restrict__ x_f32, int n_rows,
                                                                  const int32_t* __restrict__ map,
                                                                  float2* __restrict__ cand,
                                                                  float2* __restrict__ part) {
    __shared__ ScoreSharedF32<N_IN> sh;
    constexpr int kNw4 = px::nw4(N_IN);
    constexpr int NW = kNw4 / 4;
    constexpr int NB = N_IN / 32;
    const int tile = (int) blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
    uint4 w[NW];
    uint32_t s[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) {   // constant data: prefetch before pdl_wait
        w[j] = __ldcs(wq + base + (size_t) j * 32);
        s[j] = __ldcs(sc + base + (size_t) j * 32);
    }
    const int row = tile * 32 + lane;
    const int32_t id = (MAPPED && warp == 0 && row < n_rows) ? __ldg(map + row) : 0;
    pdl_wait();
    const float4* x4_in = reinterpret_cast<const float4*>(x_f32);
    for (int i = tid; i < N_IN / 4; i += 128) sh.x4[i] = x4_in[i];
    __syncthreads();
    if (tid < NB) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 v = sh.x4[tid * 8 + i];
            sum += (v.x + v.y) + (v.z + v.w);
        }
        sh.xsum[tid] = sum;
    }
    __syncthreads();
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int w4 = warp * NW + j;
        const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * w4 + h;
            float P = 0.0f;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t v = ww[2 * h + c];
                const int idx0 = g * 8 + c * 4;
#pragma unroll
                for (int ii = 0; ii < 4; ++ii) {
                    const uint32_t q = (v >> (2 * ii)) & 0x03030303u;
                    const float4 xf = sh.x4[idx0 + ii];
                    P = fmaf((float) (q & 3u), xf.x, P);
                    P = fmaf((float) ((q >> 8) & 3u), xf.y, P);
                    P = fmaf((float) ((q >> 16) & 3u), xf.z, P);
                    P = fmaf((float) (q >> 24), xf.w, P);
                }
            }
            const float sg = __half2float(__ushort_as_half((unsigned short) (h ? (s[j] >> 16) : (s[j] & 0xffff))));
            acc = fmaf(sg, P - 1.5f * sh.xsum[g], acc);
        }
    }
    sh.red[warp][lane] = acc;
    __syncthreads();
    if (warp != 0) return;
    float v = sh.red[0][lane] + sh.red[1][lane] + sh.red[2][lane] + sh.red[3][lane];
    if (row >= n_rows || id < 0) v = __int_as_float(0xff800000);
    float m = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float e = v > __int_as_float(0xff800000) ? expf(v - m) : 0.0f;
#pragma unroll
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if (lane == 0) part[tile] = make_float2(m, e);
    for (int k = 0; k < px::kPer; ++k) {
        float bv = v;
        int bi = lane;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) cand[tile * px::kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
        if (lane == bi) v = __int_as_float(0xff800000);
    }
}

// Batched 2-bit screen scoring for B in [2..4] rows: reads the 240 MiB 2-bit screen ONCE across all B rows,
// quantizes x_f32 to signed int8 per 32-value block in shared memory (12 KB for B=4, N_IN=3072), and uses hardware
// __dp4a so scoring is 100% memory-bandwidth bound (~280 us for all 4 rows, exact argmax via full rescore).
template <int N_IN, int B>
__global__ void __launch_bounds__(128) mx_screen_score_f32_batch_kernel(const uint4* __restrict__ wq,
                                                                        const uint32_t* __restrict__ sc,
                                                                        const float* __restrict__ x_f32, int n_rows,
                                                                        int cand_stride, int part_stride,
                                                                        float2* __restrict__ cand_all,
                                                                        float2* __restrict__ part_all) {
    constexpr int kNw4 = px::nw4(N_IN);
    constexpr int NW = kNw4 / 4;
    constexpr int NB = N_IN / 32;
    __shared__ int32_t s_xq[B][N_IN / 4];
    __shared__ float s_xd[B][NB];
    __shared__ float s_xsum[B][NB];
    __shared__ float s_red[B][4][32];
    const int tile = (int) blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
    uint4 w[NW];
    uint32_t s[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        w[j] = __ldcs(wq + base + (size_t) j * 32);
        s[j] = __ldcs(sc + base + (size_t) j * 32);
    }
    const int row = tile * 32 + lane;
    pdl_wait();
    // Quantize each 32-element block of x_f32[b] to int8 in shared memory (1 thread per block).
    if (tid < NB) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float4* x4 = reinterpret_cast<const float4*>(x_f32 + (size_t) b * N_IN);
            float4 vals[8];
            float amax = 0.0f;
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 v = __ldg(x4 + tid * 8 + i);
                vals[i] = v;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                sum += (v.x + v.y) + (v.z + v.w);
            }
            const float d = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            s_xd[b][tid] = d;
            s_xsum[b][tid] = sum;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int32_t q0 = __float2int_rn(vals[i].x * inv);
                const int32_t q1 = __float2int_rn(vals[i].y * inv);
                const int32_t q2 = __float2int_rn(vals[i].z * inv);
                const int32_t q3 = __float2int_rn(vals[i].w * inv);
                s_xq[b][tid * 8 + i] = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
            }
        }
    }
    __syncthreads();
    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int w4 = warp * NW + j;
        const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * w4 + h;
            const float sg = __half2float(__ushort_as_half((unsigned short) (h ? (s[j] >> 16) : (s[j] & 0xffff))));
            int32_t sumi[B];
#pragma unroll
            for (int b = 0; b < B; ++b) sumi[b] = 0;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t v = ww[2 * h + c];
                const int idx0 = g * 8 + c * 4;
#pragma unroll
                for (int ii = 0; ii < 4; ++ii) {
                    const int32_t q = static_cast<int32_t>((v >> (2 * ii)) & 0x03030303u);
#pragma unroll
                    for (int b = 0; b < B; ++b) {
                        sumi[b] = __dp4a(q, s_xq[b][idx0 + ii], sumi[b]);
                    }
                }
            }
#pragma unroll
            for (int b = 0; b < B; ++b) {
                acc[b] = fmaf(sg, fmaf((float) sumi[b], s_xd[b][g], -1.5f * s_xsum[b][g]), acc[b]);
            }
        }
    }
#pragma unroll
    for (int b = 0; b < B; ++b) s_red[b][warp][lane] = acc[b];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int b = 0; b < B; ++b) {
        float v = s_red[b][0][lane] + s_red[b][1][lane] + s_red[b][2][lane] + s_red[b][3][lane];
        if (row >= n_rows) v = __int_as_float(0xff800000);
        float m = v;
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float e = v > __int_as_float(0xff800000) ? expf(v - m) : 0.0f;
#pragma unroll
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (lane == 0) part_all[(size_t) b * part_stride + tile] = make_float2(m, e);
        float2* cand = cand_all + (size_t) b * cand_stride;
        for (int k = 0; k < px::kPer; ++k) {
            float bv = v;
            int bi = lane;
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) cand[tile * px::kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
            if (lane == bi) v = __int_as_float(0xff800000);
        }
    }
}

constexpr int kCap = px::kMaxCand;   // 64: a multiple of 16

struct Picked {   // the scratch past the tiles': the listed rows, their approximate and exact scores, their count
    int list[kCap];
    float lp[kCap], ex[kCap];
    int count;
    float prob;
};

// The rows near the best approximate score, padded with the first listed row to a multiple of 16.
template <bool MAPPED>
__global__ void __launch_bounds__(512) mx_screen_collect_kernel(int n_tiles, const float2* __restrict__ cand,
                                                                const int32_t* __restrict__ map, Picked* __restrict__ out,
                                                                int32_t* __restrict__ out_id) {
    __shared__ px::Final f;
    pdl_launch_dependents();
    pdl_wait();
    if (threadIdx.x == 0) f.cnt = 0;
    const int n = px::collect<MAPPED, true>(f, n_tiles, map, cand, out_id, &out->prob);
    const int tid = threadIdx.x;
    if (tid < kCap) {
        out->list[tid] = n == 0 ? 0 : f.list[tid < n ? tid : 0];
        out->lp[tid] = tid < n ? f.lp[tid] : 0.0f;
    }
    if (tid == 0) out->count = n;
}

// The candidate rows' exact logits against a verbatim BF16 head (one warp per candidate row, matching
// bf16_gemv_split's T=1 contract).
__global__ void __launch_bounds__(32) mx_screen_bf16_rows_kernel(const uint16_t* __restrict__ head,
                                                                 const float* __restrict__ x_f32, int n_in,
                                                                 const int* __restrict__ list,
                                                                 const int* __restrict__ count, int cap,
                                                                 float* __restrict__ ex) {
    pdl_launch_dependents();
    pdl_wait();
    const int c = (int) blockIdx.x;
    if (c >= cap) return;
    const int n = *count;
    if (c >= n) return;
    const int row = list[c];
    const uint16_t* w = head + (size_t) row * (size_t) n_in;
    const int lane = threadIdx.x & 31;
    const int nv = n_in >> 3;
    float acc = 0.0f;
    for (int i = lane; i < nv; i += 32) {
        const uint4 w8 = reinterpret_cast<const uint4*>(w)[i];
        const float4 x0 = reinterpret_cast<const float4*>(x_f32)[i * 2];
        const float4 x1 = reinterpret_cast<const float4*>(x_f32)[i * 2 + 1];
        const auto m2 = [](uint32_t wu, float a, float b) -> float {
            const float w0 = f32_from_bf16((uint16_t) (wu & 0xFFFFu));
            const float w1 = f32_from_bf16((uint16_t) (wu >> 16));
            const float a_bf = f32_from_bf16(bf16_from_f32(a));
            const float b_bf = f32_from_bf16(bf16_from_f32(b));
            return fmaf(w0, a_bf, w1 * b_bf);
        };
        acc += m2(w8.x, x0.x, x0.y) + m2(w8.y, x0.z, x0.w) + m2(w8.z, x1.x, x1.y) + m2(w8.w, x1.z, x1.w);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) ex[c] = acc;
}

// The candidate rows' exact logits against an MXFP8 head (block_mxfp8 rows) directly over FP32 x_f32 (zero q8_1).
__global__ void __launch_bounds__(32) mx_screen_mxfp8_rows_kernel(const uint8_t* __restrict__ head,
                                                                  const float* __restrict__ x_f32, int n_in,
                                                                  const int* __restrict__ list,
                                                                  const int* __restrict__ count, int cap,
                                                                  float* __restrict__ ex) {
    pdl_launch_dependents();
    pdl_wait();
    const int c = (int) blockIdx.x;
    if (c >= cap) return;
    const int n = *count;
    if (c >= n) return;
    const int row = list[c];
    const int n_sb = n_in >> 7;
    const uint8_t* w_row = head + static_cast<size_t>(row) * static_cast<size_t>(n_sb) * kMxBlock;
    const int lane = threadIdx.x & 31;
    const int sub = lane >> 3;         // 0..3 (which 32-element scale block in the 128-element superblock)
    const int sub_shift = sub << 3;
    const int code_off = 4 + (lane << 2);
    float acc = 0.0f;
    for (int g = 0; g < n_sb; ++g) {
        const uint8_t* w_sb = w_row + static_cast<size_t>(g) * kMxBlock;
        const uint32_t sc4 = __ldg(reinterpret_cast<const uint32_t*>(w_sb));
        const float sw = mxmma::ue8m0_f32((sc4 >> sub_shift) & 0xFFu);
        const uint32_t c4 = __ldg(reinterpret_cast<const uint32_t*>(w_sb + code_off));
        const uint32_t h0 = mxmma::e4m3x2_half2(c4 & 0xFFFFu);
        const uint32_t h1 = mxmma::e4m3x2_half2(c4 >> 16);
        const __half2 v0 = *reinterpret_cast<const __half2*>(&h0);
        const __half2 v1 = *reinterpret_cast<const __half2*>(&h1);
        const float4 xv = reinterpret_cast<const float4*>(x_f32)[(g << 5) + lane];
        const float d = fmaf(__low2float(v0), xv.x,
                             fmaf(__high2float(v0), xv.y,
                                  fmaf(__low2float(v1), xv.z, __high2float(v1) * xv.w)));
        acc = fmaf(sw, d, acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) ex[c] = acc;
}

// The best exact score among the rescored rows, and its softmax probability (log when asked).
template <bool MAPPED>
__global__ void __launch_bounds__(32) mx_screen_pick_kernel(int n_tiles, const float2* __restrict__ part,
                                                            const int32_t* __restrict__ map, const Picked* __restrict__ pk,
                                                            int32_t* __restrict__ out_id, float* __restrict__ out_prob,
                                                            float* __restrict__ out_logprob) {
    __shared__ px::Final f;
    pdl_wait();
    const int n = pk->count;
    const int lane = threadIdx.x & 31;
    if (n <= 0) {
        if (lane == 0) {
            if (out_prob) *out_prob = pk->prob;
            if (out_logprob) *out_logprob = logf(fmaxf(pk->prob, 1e-38f));
        }
        return;
    }
    for (int c = lane; c < n; c += 32) { f.list[c] = pk->list[c]; f.lp[c] = pk->lp[c]; f.ex[c] = pk->ex[c]; }
    __syncwarp();
    float p = 1.0f;
    px::pick<MAPPED, true>(f, n, n_tiles, map, part, out_id, &p);
    if (lane == 0) {
        if (out_prob) *out_prob = p;
        if (out_logprob) *out_logprob = logf(fmaxf(p, 1e-38f));
    }
}

void check_width(int n_in, const char* who) {
    if (!mx_screen_supported(n_in)) {
        throw std::invalid_argument(std::string(who) + ": unsupported width " + std::to_string(n_in));
    }
}
void check(const char* who) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(who) + ": " + cudaGetErrorString(e));
    }
}

size_t picked_at(int64_t n_rows) { return (px::scratch_bytes(n_rows) + 15) & ~size_t(15); }

}  // namespace

bool mx_screen_supported(int n_in) noexcept { return n_in == 3072 || n_in == 2048 || n_in == 4096; }

size_t mx_screen_bytes(int n_in, int64_t n_rows) { return px::bytes(n_rows, n_in); }

size_t mx_screen_scratch_bytes(int64_t n_rows) { return picked_at(n_rows) + sizeof(Picked); }

void mx_screen_pack_rows(const void* head_mxfp8, int n_in, int64_t n_rows, int64_t row0, int64_t n, void* screen,
                         void* stream) {
    check_width(n_in, "mx_screen_pack");
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n * (n_in / 32) + 127) / 128);
    const cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* h = (const uint8_t*) head_mxfp8;
    uint16_t* sc = px::scales(screen, n_rows, n_in);
    if (n_in == 2048) mx_screen_pack_kernel<2048><<<blocks, 128, 0, s>>>(h, n_rows, row0, n, (uint4*) screen, sc);
    else if (n_in == 3072) mx_screen_pack_kernel<3072><<<blocks, 128, 0, s>>>(h, n_rows, row0, n, (uint4*) screen, sc);
    else mx_screen_pack_kernel<4096><<<blocks, 128, 0, s>>>(h, n_rows, row0, n, (uint4*) screen, sc);
    check("mx_screen_pack");
}

void mx_screen_pack(const void* head_mxfp8, int n_in, int64_t n_rows, void* screen, void* stream) {
    mx_screen_pack_rows(head_mxfp8, n_in, n_rows, 0, n_rows, screen, stream);
}

void mx_screen_pack_bf16(const void* head_bf16, int n_in, int64_t n_rows, void* screen, void* stream) {
    check_width(n_in, "mx_screen_pack_bf16");
    if (n_rows <= 0) return;
    const unsigned blocks = (unsigned) ((n_rows * (n_in / 32) + 127) / 128);
    const cudaStream_t s = (cudaStream_t) stream;
    const uint16_t* h = (const uint16_t*) head_bf16;
    uint16_t* sc = px::scales(screen, n_rows, n_in);
    if (n_in == 2048) mx_screen_pack_bf16_kernel<2048><<<blocks, 128, 0, s>>>(h, n_rows, 0, n_rows, (uint4*) screen, sc);
    else if (n_in == 3072) mx_screen_pack_bf16_kernel<3072><<<blocks, 128, 0, s>>>(h, n_rows, 0, n_rows, (uint4*) screen, sc);
    else mx_screen_pack_bf16_kernel<4096><<<blocks, 128, 0, s>>>(h, n_rows, 0, n_rows, (uint4*) screen, sc);
    check("mx_screen_pack_bf16");
}

namespace {
template <int N_IN, bool MAPPED>
void launch_top1(const uint4* wq, const uint32_t* sc, const void* head, const float* x_f32, int n_in, int64_t n_rows,
                 const int32_t* map, float2* cand, float2* part, Picked* pk, int32_t* out_id, float* out_prob,
                 float* out_logprob, cudaStream_t s) {
    const int tiles = (int) px::tiles(n_rows);
    launch_pdl(mx_screen_score_f32_kernel<N_IN, MAPPED>, dim3((unsigned) tiles), dim3(128), 0, s, wq, sc, x_f32,
               (int) n_rows, map, cand, part);
    launch_pdl(mx_screen_collect_kernel<MAPPED>, dim3(1), dim3(512), 0, s, tiles, (const float2*) cand, map, pk, out_id);
    launch_pdl(mx_screen_mxfp8_rows_kernel, dim3((unsigned) kCap), dim3(32), 0, s, (const uint8_t*) head, x_f32,
               n_in, pk->list, &pk->count, kCap, pk->ex);
    launch_pdl(mx_screen_pick_kernel<MAPPED>, dim3(1), dim3(32), 0, s, tiles, (const float2*) part, map, pk, out_id, out_prob,
               out_logprob);
}

template <int N_IN, bool MAPPED>
void launch_top1_bf16(const uint4* wq, const uint32_t* sc, const void* head_bf16,
                      const float* x_f32, int n_in, int64_t n_rows, const int32_t* map, float2* cand, float2* part,
                      Picked* pk, int32_t* out_id, float* out_prob, float* out_logprob, cudaStream_t s) {
    const int tiles = (int) px::tiles(n_rows);
    launch_pdl(mx_screen_score_f32_kernel<N_IN, MAPPED>, dim3((unsigned) tiles), dim3(128), 0, s, wq, sc, x_f32,
               (int) n_rows, map, cand, part);
    launch_pdl(mx_screen_collect_kernel<MAPPED>, dim3(1), dim3(512), 0, s, tiles, (const float2*) cand, map, pk, out_id);
    launch_pdl(mx_screen_bf16_rows_kernel, dim3((unsigned) kCap), dim3(32), 0, s, (const uint16_t*) head_bf16, x_f32,
               n_in, pk->list, &pk->count, kCap, pk->ex);
    launch_pdl(mx_screen_pick_kernel<MAPPED>, dim3(1), dim3(32), 0, s, tiles, (const float2*) part, map, pk, out_id, out_prob,
               out_logprob);
}
}  // namespace

void mx_screen_top1(const void* screen, const void* head_mxfp8, const float* x_f32, int n_in, int64_t n_rows,
                    const int32_t* map, void* scratch, int32_t* out_id, float* out_prob, float* out_logprob, void* stream) {
    check_width(n_in, "mx_screen_top1");
    const cudaStream_t s = (cudaStream_t) stream;
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) px::tiles(n_rows) * px::kPer;
    Picked* pk = (Picked*) ((char*) scratch + picked_at(n_rows));
    const uint4* wq = (const uint4*) screen;
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, n_in);
#define MX_TOP1(N, M) launch_top1<N, M>(wq, sc, head_mxfp8, x_f32, n_in, n_rows, map, cand, part, pk, out_id, out_prob, out_logprob, s)
    if (map) {
        if (n_in == 2048) MX_TOP1(2048, true);
        else if (n_in == 3072) MX_TOP1(3072, true);
        else MX_TOP1(4096, true);
    } else {
        if (n_in == 2048) MX_TOP1(2048, false);
        else if (n_in == 3072) MX_TOP1(3072, false);
        else MX_TOP1(4096, false);
    }
#undef MX_TOP1
    check("mx_screen_top1");
}

void mx_screen_top1_bf16(const void* screen, const void* head_bf16, const float* x_f32, int n_in,
                         int64_t n_rows, const int32_t* map, void* scratch, int32_t* out_id, float* out_prob,
                         float* out_logprob, void* stream) {
    check_width(n_in, "mx_screen_top1_bf16");
    const cudaStream_t s = (cudaStream_t) stream;
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) px::tiles(n_rows) * px::kPer;
    Picked* pk = (Picked*) ((char*) scratch + picked_at(n_rows));
    const uint4* wq = (const uint4*) screen;
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, n_in);
#define MX_TOP1_BF16(N, M)                                                                                             \
    launch_top1_bf16<N, M>(wq, sc, head_bf16, x_f32, n_in, n_rows, map, cand, part, pk, out_id, out_prob,              \
                           out_logprob, s)
    if (map) {
        if (n_in == 2048) MX_TOP1_BF16(2048, true);
        else if (n_in == 3072) MX_TOP1_BF16(3072, true);
        else MX_TOP1_BF16(4096, true);
    } else {
        if (n_in == 2048) MX_TOP1_BF16(2048, false);
        else if (n_in == 3072) MX_TOP1_BF16(3072, false);
        else MX_TOP1_BF16(4096, false);
    }
#undef MX_TOP1_BF16
    check("mx_screen_top1_bf16");
}

namespace {
template <int N_IN, int B, bool IS_BF16>
void launch_top1_batch_impl(const uint4* wq, const uint32_t* sc, const void* head, const float* x_f32, int n_in,
                            int64_t n_rows, void* scratch, int32_t* out_ids, cudaStream_t s) {
    const int tiles = (int) px::tiles(n_rows);
    const int cand_stride = tiles * px::kPer;
    const int part_stride = tiles;
    float2* cand_all = (float2*) scratch;
    float2* part_all = cand_all + (size_t) B * cand_stride;
    Picked* pk_all = (Picked*) ((char*) scratch + (size_t) B * (size_t) (cand_stride + part_stride) * sizeof(float2));
    // Align pk_all to 16 bytes.
    uintptr_t pka = (reinterpret_cast<uintptr_t>(pk_all) + 15u) & ~uintptr_t(15u);
    pk_all = reinterpret_cast<Picked*>(pka);
    launch_pdl(mx_screen_score_f32_batch_kernel<N_IN, B>, dim3((unsigned) tiles), dim3(128), 0, s, wq, sc, x_f32,
               (int) n_rows, cand_stride, part_stride, cand_all, part_all);
    for (int b = 0; b < B; ++b) {
        float2* cand = cand_all + (size_t) b * cand_stride;
        float2* part = part_all + (size_t) b * part_stride;
        Picked* pk = pk_all + b;
        const float* xb = x_f32 + (size_t) b * n_in;
        launch_pdl(mx_screen_collect_kernel<false>, dim3(1), dim3(512), 0, s, tiles, (const float2*) cand, nullptr, pk,
                   out_ids + b);
        if constexpr (IS_BF16) {
            launch_pdl(mx_screen_bf16_rows_kernel, dim3((unsigned) kCap), dim3(32), 0, s, (const uint16_t*) head, xb,
                       n_in, pk->list, &pk->count, kCap, pk->ex);
        } else {
            launch_pdl(mx_screen_mxfp8_rows_kernel, dim3((unsigned) kCap), dim3(32), 0, s, (const uint8_t*) head, xb,
                       n_in, pk->list, &pk->count, kCap, pk->ex);
        }
        launch_pdl(mx_screen_pick_kernel<false>, dim3(1), dim3(32), 0, s, tiles, (const float2*) part, nullptr, pk,
                   out_ids + b, nullptr, nullptr);
    }
}
}  // namespace

void mx_screen_top1_batch(const void* screen, const void* head_mxfp8, const float* x_f32, int n_in, int64_t n_rows,
                          int T, void* scratch, int32_t* out_ids, void* stream) {
    if (T <= 0) return;
    if (T == 1) {
        mx_screen_top1(screen, head_mxfp8, x_f32, n_in, n_rows, nullptr, scratch, out_ids, nullptr, nullptr, stream);
        return;
    }
    check_width(n_in, "mx_screen_top1_batch");
    const cudaStream_t s = (cudaStream_t) stream;
    const uint4* wq = (const uint4*) screen;
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, n_in);
#define MX_BATCH(N, B) launch_top1_batch_impl<N, B, false>(wq, sc, head_mxfp8, x_f32, n_in, n_rows, scratch, out_ids, s)
    if (n_in == 3072) {
        if (T == 2) MX_BATCH(3072, 2);
        else if (T == 3) MX_BATCH(3072, 3);
        else if (T == 4) MX_BATCH(3072, 4);
        else {
            for (int t = 0; t < T; ++t)
                mx_screen_top1(screen, head_mxfp8, x_f32 + (size_t) t * n_in, n_in, n_rows, nullptr, scratch,
                               out_ids + t, nullptr, nullptr, stream);
        }
    } else {
        for (int t = 0; t < T; ++t)
            mx_screen_top1(screen, head_mxfp8, x_f32 + (size_t) t * n_in, n_in, n_rows, nullptr, scratch, out_ids + t,
                           nullptr, nullptr, stream);
    }
#undef MX_BATCH
    check("mx_screen_top1_batch");
}

void mx_screen_top1_bf16_batch(const void* screen, const void* head_bf16, const float* x_f32, int n_in,
                               int64_t n_rows, int T, void* scratch, int32_t* out_ids, void* stream) {
    if (T <= 0) return;
    if (T == 1) {
        mx_screen_top1_bf16(screen, head_bf16, x_f32, n_in, n_rows, nullptr, scratch, out_ids, nullptr, nullptr,
                            stream);
        return;
    }
    check_width(n_in, "mx_screen_top1_bf16_batch");
    const cudaStream_t s = (cudaStream_t) stream;
    const uint4* wq = (const uint4*) screen;
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, n_in);
#define MX_BATCH_BF16(N, B)                                                                                            \
    launch_top1_batch_impl<N, B, true>(wq, sc, head_bf16, x_f32, n_in, n_rows, scratch, out_ids, s)
    if (n_in == 3072) {
        if (T == 2) MX_BATCH_BF16(3072, 2);
        else if (T == 3) MX_BATCH_BF16(3072, 3);
        else if (T == 4) MX_BATCH_BF16(3072, 4);
        else {
            for (int t = 0; t < T; ++t)
                mx_screen_top1_bf16(screen, head_bf16, x_f32 + (size_t) t * n_in, n_in, n_rows, nullptr, scratch,
                                    out_ids + t, nullptr, nullptr, stream);
        }
    } else {
        for (int t = 0; t < T; ++t)
            mx_screen_top1_bf16(screen, head_bf16, x_f32 + (size_t) t * n_in, n_in, n_rows, nullptr, scratch,
                                out_ids + t, nullptr, nullptr, stream);
    }
#undef MX_BATCH_BF16
    check("mx_screen_top1_bf16_batch");
}

}  // namespace moengine::kernels
