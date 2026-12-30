// plugins/gguf/gguf_quant.cu - Blackwell sm_120 CUDA quantizers for Unsloth Dynamic 3.0/3.1 (Option A & Option B).
// Block layouts & imatrix-weighted scale optimization follow upstream llama.cpp (MIT, see THIRD_PARTY_LICENSES).
// Load-time / offline export kernels: 1 CUDA thread per superblock (256 or 32 elems) for massive SM parallelism.
#include "gguf_quant.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace moengine_gguf_quant {

namespace {

constexpr float kGroupMaxEps = 1e-15f;

__device__ __constant__ int8_t kIq4nlVals[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int nearest_int(float v) {
    if (!isfinite(v)) return 0;
    if (v > 2147483520.0f) return 2147483520;
    if (v < -2147483648.0f) return -2147483648;
    return static_cast<int>(rintf(v));
}

__device__ __forceinline__ float read_elem(const void* src, uint32_t src_dtype, size_t idx) {
    if (src_dtype == 30) {
        const uint16_t raw = static_cast<const uint16_t*>(src)[idx];
        return __uint_as_float(static_cast<uint32_t>(raw) << 16);
    }
    if (src_dtype == 1) {
        const uint16_t raw = static_cast<const uint16_t*>(src)[idx];
        return __half2float(__ushort_as_half(raw));
    }
    return static_cast<const float*>(src)[idx];
}

__device__ __forceinline__ void store_f16_le(uint8_t* p, float v) {
    const uint16_t h = __half_as_ushort(__float2half(v));
    p[0] = static_cast<uint8_t>(h & 0xFFu);
    p[1] = static_cast<uint8_t>(h >> 8);
}

__device__ __forceinline__ float load_f16_le(const uint8_t* p) {
    const uint16_t h = static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

__device__ __forceinline__ int best_index_iq4nl(float x) {
    int best = 0;
    float best_d = fabsf(x - static_cast<float>(kIq4nlVals[0]));
    #pragma unroll
    for (int k = 1; k < 16; ++k) {
        const float d = fabsf(x - static_cast<float>(kIq4nlVals[k]));
        if (d < best_d) {
            best_d = d;
            best = k;
        }
    }
    return best;
}

// Exact port of llama.cpp make_qkx3_quants for 32- or 16-element sub-blocks.
__device__ float make_qkx3_quants(int n, int nmax, const float* x, const float* weights, uint8_t* L, float* the_min,
                                  float rmin, float rdelta, int nstep) {
    float min_v = x[0];
    float max_v = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min_v) min_v = x[i];
        if (x[i] > max_v) max_v = x[i];
        const float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min_v > 0.0f) min_v = 0.0f;
    if (max_v <= min_v) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min_v;
        return 0.0f;
    }
    float iscale = static_cast<float>(nmax) / (max_v - min_v);
    float scale = 1.0f / iscale;
    float best_err = 0.0f;
    for (int i = 0; i < n; ++i) {
        const int l = max(0, min(nmax, nearest_int(iscale * (x[i] - min_v))));
        L[i] = static_cast<uint8_t>(l);
        const float diff = scale * static_cast<float>(l) + min_v - x[i];
        best_err += weights[i] * diff * diff;
    }
    uint8_t Laux[32];
    for (int is = 0; is <= nstep; ++is) {
        const float isc = (rmin + rdelta * static_cast<float>(is) + static_cast<float>(nmax)) / (max_v - min_v);
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float v = isc * (x[i] - min_v);
            const int l = v > 0.0f ? nearest_int(fminf(v, static_cast<float>(nmax))) : 0;
            Laux[i] = static_cast<uint8_t>(l);
            const float w = weights[i];
            sum_l += w * static_cast<float>(l);
            sum_l2 += w * static_cast<float>(l * l);
            sum_xl += w * static_cast<float>(l) * x[i];
        }
        const float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.0f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0.0f) {
                this_min = 0.0f;
                this_scale = sum_xl / sum_l2;
            }
            float err = 0.0f;
            for (int i = 0; i < n; ++i) {
                const float diff = this_scale * static_cast<float>(Laux[i]) + this_min - x[i];
                err += weights[i] * diff * diff;
            }
            if (err < best_err) {
                for (int i = 0; i < n; ++i) L[i] = Laux[i];
                best_err = err;
                scale = this_scale;
                min_v = this_min;
            }
        }
    }
    *the_min = -min_v;
    return scale;
}

// Exact port of llama.cpp make_qp_quants for 8 or 16 non-negative sub-block scales/mins.
__device__ float make_qp_quants(int n, int nmax, const float* x, uint8_t* L, const float* qw) {
    float max_v = 0.0f;
    for (int i = 0; i < n; ++i) max_v = fmaxf(max_v, x[i]);
    if (max_v < kGroupMaxEps) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.0f;
    }
    float iscale = static_cast<float>(nmax) / max_v;
    for (int i = 0; i < n; ++i) L[i] = static_cast<uint8_t>(min(nmax, max(0, nearest_int(iscale * x[i]))));
    const float scale0 = 1.0f / iscale;
    float best_mse = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float diff = x[i] - scale0 * static_cast<float>(L[i]);
        best_mse += qw[i] * diff * diff;
    }
    for (int is = -4; is <= 4; ++is) {
        if (is == 0) continue;
        const float isc = (0.1f * static_cast<float>(is) + static_cast<float>(nmax)) / max_v;
        const float sc = 1.0f / isc;
        float mse = 0.0f;
        for (int i = 0; i < n; ++i) {
            const int l = min(nmax, max(0, nearest_int(isc * x[i])));
            const float diff = x[i] - sc * static_cast<float>(l);
            mse += qw[i] * diff * diff;
        }
        if (mse < best_mse) {
            best_mse = mse;
            iscale = isc;
        }
    }
    float sumlx = 0.0f, suml2 = 0.0f;
    for (int i = 0; i < n; ++i) {
        const int l = min(nmax, max(0, nearest_int(iscale * x[i])));
        L[i] = static_cast<uint8_t>(l);
        sumlx += qw[i] * x[i] * static_cast<float>(l);
        suml2 += qw[i] * static_cast<float>(l * l);
    }
    for (int itry = 0; itry < 5; ++itry) {
        int n_changed = 0;
        for (int i = 0; i < n; ++i) {
            const float w = qw[i];
            float slx = sumlx - w * x[i] * static_cast<float>(L[i]);
            float sl2 = suml2 - w * static_cast<float>(L[i] * L[i]);
            if (slx > 0.0f && sl2 > 0.0f) {
                const int new_l = min(nmax, max(0, nearest_int(x[i] * sl2 / slx)));
                if (new_l != L[i]) {
                    slx += w * x[i] * static_cast<float>(new_l);
                    sl2 += w * static_cast<float>(new_l * new_l);
                    if (slx * slx * suml2 > sumlx * sumlx * sl2) {
                        L[i] = static_cast<uint8_t>(new_l);
                        sumlx = slx;
                        suml2 = sl2;
                        ++n_changed;
                    }
                }
            }
        }
        if (n_changed == 0) break;
    }
    return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
}

// Exact port of llama.cpp make_qx_quants for symmetric signed sub-blocks (Q6_K, Q3_K).
__device__ float make_qx_quants(int n, int nmax, const float* x, int8_t* L, const float* qw) {
    float max_v = 0.0f, amax = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; max_v = x[i]; }
    }
    if (amax < kGroupMaxEps) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.0f;
    }
    float iscale = -static_cast<float>(nmax) / max_v;
    float sumlx = 0.0f, suml2 = 0.0f;
    for (int i = 0; i < n; ++i) {
        const int l = max(-nmax, min(nmax - 1, nearest_int(iscale * x[i])));
        L[i] = static_cast<int8_t>(l + nmax);
        const float w = qw != nullptr ? qw[i] : x[i] * x[i];
        sumlx += w * x[i] * static_cast<float>(l);
        suml2 += w * static_cast<float>(l * l);
    }
    float scale = suml2 > 0.0f ? sumlx / suml2 : 0.0f;
    float best = scale * sumlx;
    for (int is = -9; is <= 9; ++is) {
        if (is == 0) continue;
        const float isc = -(static_cast<float>(nmax) + 0.1f * static_cast<float>(is)) / max_v;
        float slx = 0.0f, sl2 = 0.0f;
        for (int i = 0; i < n; ++i) {
            const int l = max(-nmax, min(nmax - 1, nearest_int(isc * x[i])));
            const float w = qw != nullptr ? qw[i] : x[i] * x[i];
            slx += w * x[i] * static_cast<float>(l);
            sl2 += w * static_cast<float>(l * l);
        }
        if (sl2 > 0.0f && slx * slx > best * sl2) {
            for (int i = 0; i < n; ++i) {
                L[i] = static_cast<int8_t>(max(-nmax, min(nmax - 1, nearest_int(isc * x[i]))) + nmax);
            }
            scale = slx / sl2;
            best = scale * slx;
        }
    }
    return scale;
}

// =========================================================================
// Option A: imatrix-weighted GPU quantizer kernels (1 thread / superblock)
// =========================================================================

__global__ void quant_q8_0_kernel(const void* src, uint32_t src_dtype, int64_t rows, int64_t cols, uint8_t* dst) {
    const int64_t nb_row = cols >> 5;
    const int64_t total_blk = rows * nb_row;
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bid >= total_blk) return;

    const int64_t base = bid << 5;
    float x[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        x[i] = read_elem(src, src_dtype, static_cast<size_t>(base + i));
        amax = fmaxf(amax, fabsf(x[i]));
    }
    const float d = amax / 127.0f;
    uint8_t* out = dst + static_cast<size_t>(bid) * 34u;
    store_f16_le(out, d);
    const float dq = load_f16_le(out);
    const float id = dq > 0.0f ? 1.0f / dq : 0.0f;
    int8_t* qs = reinterpret_cast<int8_t*>(out + 2);
    for (int i = 0; i < 32; ++i) {
        qs[i] = static_cast<int8_t>(max(-127, min(127, nearest_int(x[i] * id))));
    }
}

__global__ void quant_q6_k_kernel(const void* src, uint32_t src_dtype, int64_t rows, int64_t cols,
                                  const float* imatrix, uint8_t* dst) {
    const int64_t nb_row = cols >> 8;
    const int64_t total_blk = rows * nb_row;
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bid >= total_blk) return;

    const int64_t r = bid / nb_row;
    const int64_t b = bid % nb_row;
    const size_t base = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(b << 8);
    const float* im_blk = imatrix != nullptr ? (imatrix + (b << 8)) : nullptr;

    float x[256];
    for (int i = 0; i < 256; ++i) x[i] = read_elem(src, src_dtype, base + static_cast<size_t>(i));

    int8_t L[256];
    float scales[16];
    float max_scale = 0.0f, max_abs_scale = 0.0f;
    for (int ib = 0; ib < 16; ++ib) {
        const float* qw = im_blk != nullptr ? (im_blk + ib * 16) : nullptr;
        const float sc = make_qx_quants(16, 32, x + ib * 16, L + ib * 16, qw);
        scales[ib] = sc;
        const float asc = fabsf(sc);
        if (asc > max_abs_scale) { max_abs_scale = asc; max_scale = sc; }
    }

    uint8_t* out = dst + static_cast<size_t>(bid) * 210u;
    if (max_abs_scale < kGroupMaxEps) {
        for (int i = 0; i < 210; ++i) out[i] = 0;
        return;
    }

    const float iscale = -128.0f / max_scale;
    const float d_f32 = 1.0f / iscale;
    store_f16_le(out + 208, d_f32);
    const float d_q = load_f16_le(out + 208);
    int8_t* out_sc = reinterpret_cast<int8_t*>(out + 192);
    for (int ib = 0; ib < 16; ++ib) {
        out_sc[ib] = static_cast<int8_t>(max(-128, min(127, nearest_int(iscale * scales[ib]))));
    }
    for (int j = 0; j < 16; ++j) {
        const float dj = d_q * static_cast<float>(out_sc[j]);
        if (dj == 0.0f) {
            for (int ii = 0; ii < 16; ++ii) L[16 * j + ii] = 32;
            continue;
        }
        const float idj = 1.0f / dj;
        for (int ii = 0; ii < 16; ++ii) {
            L[16 * j + ii] = static_cast<int8_t>(max(-32, min(31, nearest_int(x[16 * j + ii] * idj))) + 32);
        }
    }
    uint8_t* ql = out;
    uint8_t* qh = out + 128;
    for (int half = 0; half < 2; ++half) {
        const int8_t* Lh = L + half * 128;
        uint8_t* qlh = ql + half * 64;
        uint8_t* qhh = qh + half * 32;
        for (int l = 0; l < 32; ++l) {
            const uint8_t q1 = static_cast<uint8_t>(Lh[l +  0]);
            const uint8_t q2 = static_cast<uint8_t>(Lh[l + 32]);
            const uint8_t q3 = static_cast<uint8_t>(Lh[l + 64]);
            const uint8_t q4 = static_cast<uint8_t>(Lh[l + 96]);
            qlh[l +  0] = static_cast<uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
            qlh[l + 32] = static_cast<uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
            qhh[l] = static_cast<uint8_t>(((q1 >> 4) & 3u) | (((q2 >> 4) & 3u) << 2) |
                                          (((q3 >> 4) & 3u) << 4) | (((q4 >> 4) & 3u) << 6));
        }
    }
}

template <bool IS_Q5K>
__global__ void quant_q45_k_kernel(const void* src, uint32_t src_dtype, int64_t rows, int64_t cols,
                                   const float* imatrix, uint8_t* dst) {
    const int64_t nb_row = cols >> 8;
    const int64_t total_blk = rows * nb_row;
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bid >= total_blk) return;

    const int64_t r = bid / nb_row;
    const int64_t b = bid % nb_row;
    const size_t base = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(b << 8);
    const float* im_blk = imatrix != nullptr ? (imatrix + (b << 8)) : nullptr;

    float x[256];
    float sum_x2 = 0.0f;
    for (int i = 0; i < 256; ++i) {
        x[i] = read_elem(src, src_dtype, base + static_cast<size_t>(i));
        sum_x2 += x[i] * x[i];
    }
    const float sigma2 = 2.0f * sum_x2 / 256.0f;
    const float av_x = sqrtf(sigma2);

    uint8_t L[256];
    float scales[8], mins[8], sw[8], weights[32];
    uint8_t Ls[8], Lm[8];
    constexpr int kNmax = IS_Q5K ? 31 : 15;

    for (int j = 0; j < 8; ++j) {
        float sumw = 0.0f;
        if (im_blk != nullptr) {
            for (int l = 0; l < 32; ++l) {
                const float w = im_blk[32 * j + l] * sqrtf(sigma2 + x[32 * j + l] * x[32 * j + l]);
                weights[l] = w;
                sumw += w;
            }
        } else {
            for (int l = 0; l < 32; ++l) {
                const float w = av_x + fabsf(x[32 * j + l]);
                weights[l] = w;
                sumw += w;
            }
        }
        sw[j] = sumw;
        scales[j] = make_qkx3_quants(32, kNmax, x + 32 * j, weights, L + 32 * j, &mins[j], -0.9f, 0.05f, 36);
    }

    const float d_block = make_qp_quants(8, 63, scales, Ls, sw);
    const float m_block = make_qp_quants(8, 63, mins, Lm, sw);

    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    uint8_t* out = dst + static_cast<size_t>(bid) * kBlkBytes;
    store_f16_le(out + 0, d_block);
    store_f16_le(out + 2, m_block);
    uint8_t* sc_out = out + 4;
    for (int i = 0; i < 12; ++i) sc_out[i] = 0;
    for (int j = 0; j < 8; ++j) {
        const uint8_t ls = Ls[j] < 63u ? Ls[j] : static_cast<uint8_t>(63u);
        const uint8_t lm = Lm[j] < 63u ? Lm[j] : static_cast<uint8_t>(63u);
        if (j < 4) {
            sc_out[j] = ls;
            sc_out[j + 4] = lm;
        } else {
            sc_out[j + 4] = static_cast<uint8_t>((ls & 0x0Fu) | ((lm & 0x0Fu) << 4));
            sc_out[j - 4] |= static_cast<uint8_t>((ls >> 4) << 6);
            sc_out[j] |= static_cast<uint8_t>((lm >> 4) << 6);
        }
    }
    const float dq_d = load_f16_le(out + 0);
    const float dq_m = load_f16_le(out + 2);
    for (int j = 0; j < 8; ++j) {
        uint8_t sc, m;
        get_scale_min_k4(j, sc_out, sc, m);
        const float d = dq_d * static_cast<float>(sc);
        const float mn = dq_m * static_cast<float>(m);
        if (d == 0.0f) {
            for (int ii = 0; ii < 32; ++ii) L[32 * j + ii] = 0;
            continue;
        }
        const float id = 1.0f / d;
        for (int ii = 0; ii < 32; ++ii) {
            L[32 * j + ii] = static_cast<uint8_t>(max(0, min(kNmax, nearest_int((x[32 * j + ii] + mn) * id))));
        }
    }
    if constexpr (IS_Q5K) {
        uint8_t* qh = out + 16;
        uint8_t* qs = out + 48;
        for (int l = 0; l < 32; ++l) qh[l] = 0;
        for (int j = 0; j < 4; ++j) {
            const uint8_t m0 = static_cast<uint8_t>(1u << (2 * j + 0));
            const uint8_t m1 = static_cast<uint8_t>(1u << (2 * j + 1));
            for (int l = 0; l < 32; ++l) {
                uint8_t l0 = L[j * 64 + l];
                uint8_t l1 = L[j * 64 + 32 + l];
                if (l0 > 15u) { l0 -= 16u; qh[l] |= m0; }
                if (l1 > 15u) { l1 -= 16u; qh[l] |= m1; }
                qs[j * 32 + l] = static_cast<uint8_t>((l0 & 0x0Fu) | ((l1 & 0x0Fu) << 4));
            }
        }
    } else {
        uint8_t* qs = out + 16;
        for (int j = 0; j < 4; ++j) {
            for (int l = 0; l < 32; ++l) {
                qs[j * 32 + l] = static_cast<uint8_t>((L[j * 64 + l] & 0x0Fu) | ((L[j * 64 + 32 + l] & 0x0Fu) << 4));
            }
        }
    }
}

__global__ void quant_q3_k_kernel(const void* src, uint32_t src_dtype, int64_t rows, int64_t cols,
                                  const float* imatrix, uint8_t* dst) {
    const int64_t nb_row = cols >> 8;
    const int64_t total_blk = rows * nb_row;
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bid >= total_blk) return;

    const int64_t r = bid / nb_row;
    const int64_t b = bid % nb_row;
    const size_t base = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(b << 8);
    const float* im_blk = imatrix != nullptr ? (imatrix + (b << 8)) : nullptr;

    float x[256];
    float sum_x2 = 0.0f;
    for (int i = 0; i < 256; ++i) {
        x[i] = read_elem(src, src_dtype, base + static_cast<size_t>(i));
        sum_x2 += x[i] * x[i];
    }
    const float sigma2 = 2.0f * sum_x2 / 256.0f;

    int8_t L[256];
    float scales[16], weights[16];
    float max_scale = 0.0f, max_abs = 0.0f;
    for (int j = 0; j < 16; ++j) {
        if (im_blk != nullptr) {
            for (int l = 0; l < 16; ++l) weights[l] = im_blk[16 * j + l] * sqrtf(sigma2 + x[16 * j + l] * x[16 * j + l]);
        } else {
            for (int l = 0; l < 16; ++l) weights[l] = x[16 * j + l] * x[16 * j + l];
        }
        scales[j] = make_qx_quants(16, 4, x + 16 * j, L + 16 * j, weights);
        const float asc = fabsf(scales[j]);
        if (asc > max_abs) { max_abs = asc; max_scale = scales[j]; }
    }

    uint8_t* out = dst + static_cast<size_t>(bid) * 110u;
    if (max_abs < kGroupMaxEps) {
        for (int i = 0; i < 110; ++i) out[i] = 0;
        return;
    }

    const float iscale = -32.0f / max_scale;
    store_f16_le(out + 108, 1.0f / iscale);
    const float d_q = load_f16_le(out + 108);
    int8_t sc_i8[16];
    uint8_t sc_bytes[12] = {};
    for (int j = 0; j < 16; ++j) {
        const int s = max(-32, min(31, nearest_int(iscale * scales[j])));
        sc_i8[j] = static_cast<int8_t>(s);
        const uint8_t u = static_cast<uint8_t>(s + 32);
        if (j < 8) {
            sc_bytes[j] = static_cast<uint8_t>(u & 0x0Fu);
        } else {
            sc_bytes[j - 8] |= static_cast<uint8_t>((u & 0x0Fu) << 4);
        }
        sc_bytes[8 + (j & 3)] |= static_cast<uint8_t>((u >> 4) << (2 * (j >> 2)));
    }
    for (int i = 0; i < 12; ++i) out[96 + i] = sc_bytes[i];

    for (int j = 0; j < 16; ++j) {
        const float dj = d_q * static_cast<float>(sc_i8[j]);
        if (dj == 0.0f) {
            for (int l = 0; l < 16; ++l) L[16 * j + l] = 4;
            continue;
        }
        const float idj = 1.0f / dj;
        for (int l = 0; l < 16; ++l) {
            L[16 * j + l] = static_cast<int8_t>(max(-4, min(3, nearest_int(x[16 * j + l] * idj))) + 4);
        }
    }
    uint8_t* hmask = out;
    uint8_t* qs = out + 32;
    for (int l = 0; l < 32; ++l) hmask[l] = 0;
    for (int half = 0; half < 2; ++half) {
        for (int l = 0; l < 32; ++l) {
            uint8_t qv = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t v = static_cast<uint8_t>(L[half * 128 + j * 32 + l]);
                if (v >= 4u) {
                    v -= 4u;
                    hmask[l] |= static_cast<uint8_t>(1u << (half * 4 + j));
                }
                qv |= static_cast<uint8_t>((v & 3u) << (2 * j));
            }
            qs[half * 32 + l] = qv;
        }
    }
}

__global__ void quant_q2_k_kernel(const void* src, uint32_t src_dtype, int64_t rows, int64_t cols,
                                  const float* imatrix, uint8_t* dst) {
    const int64_t nb_row = cols >> 8;
    const int64_t total_blk = rows * nb_row;
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bid >= total_blk) return;

    const int64_t r = bid / nb_row;
    const int64_t b = bid % nb_row;
    const size_t base = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(b << 8);
    const float* im_blk = imatrix != nullptr ? (imatrix + (b << 8)) : nullptr;

    float x[256];
    float sum_x2 = 0.0f;
    for (int i = 0; i < 256; ++i) {
        x[i] = read_elem(src, src_dtype, base + static_cast<size_t>(i));
        sum_x2 += x[i] * x[i];
    }
    const float sigma2 = 2.0f * sum_x2 / 256.0f;

    uint8_t L[256], Ls[16], Lm[16];
    float scales[16], mins[16], sw[16], weights[16];
    for (int j = 0; j < 16; ++j) {
        float sumw = 0.0f;
        for (int l = 0; l < 16; ++l) {
            const float w = im_blk != nullptr ? im_blk[16 * j + l] * sqrtf(sigma2 + x[16 * j + l] * x[16 * j + l])
                                              : x[16 * j + l] * x[16 * j + l];
            weights[l] = w;
            sumw += w;
        }
        sw[j] = sumw;
        scales[j] = make_qkx3_quants(16, 3, x + 16 * j, weights, L + 16 * j, &mins[j], -0.5f, 0.1f, 15);
    }

    const float d_block = make_qp_quants(16, 15, scales, Ls, sw);
    const float m_block = make_qp_quants(16, 15, mins, Lm, sw);
    uint8_t* out = dst + static_cast<size_t>(bid) * 84u;
    store_f16_le(out + 80, d_block);
    store_f16_le(out + 82, m_block);
    const float dq_d = load_f16_le(out + 80);
    const float dq_m = load_f16_le(out + 82);
    for (int j = 0; j < 16; ++j) {
        out[j] = static_cast<uint8_t>((Ls[j] & 0x0Fu) | ((Lm[j] & 0x0Fu) << 4));
        const float dj = dq_d * static_cast<float>(Ls[j] & 0x0Fu);
        const float mj = dq_m * static_cast<float>(Lm[j] & 0x0Fu);
        if (dj == 0.0f) {
            for (int l = 0; l < 16; ++l) L[16 * j + l] = 0;
        } else {
            const float idj = 1.0f / dj;
            for (int l = 0; l < 16; ++l) {
                L[16 * j + l] = static_cast<uint8_t>(max(0, min(3, nearest_int((x[16 * j + l] + mj) * idj))));
            }
        }
    }
    uint8_t* qs = out + 16;
    for (int half = 0; half < 2; ++half) {
        for (int l = 0; l < 32; ++l) {
            qs[half * 32 + l] = static_cast<uint8_t>(
                (L[half * 128 + l +  0] & 3u) | ((L[half * 128 + l + 32] & 3u) << 2) |
                ((L[half * 128 + l + 64] & 3u) << 4) | ((L[half * 128 + l + 96] & 3u) << 6));
        }
    }
}

__device__ float make_iq4nl_scale(const float* x, const float* w, uint8_t* L) {
    float amax = 0.0f, max_v = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float ax = fabsf(x[j]);
        if (ax > amax) { amax = ax; max_v = x[j]; }
    }
    if (amax < kGroupMaxEps) {
        for (int j = 0; j < 32; ++j) L[j] = 8;
        return 0.0f;
    }
    float best_d = -max_v / static_cast<float>(kIq4nlVals[0]);
    float best_err = 1e30f;
    for (int itry = -5; itry <= 5; ++itry) {
        const float id = (static_cast<float>(itry) + static_cast<float>(kIq4nlVals[0])) / max_v;
        float sqx = 0.0f, sq2 = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float q = static_cast<float>(kIq4nlVals[best_index_iq4nl(id * x[j])]);
            sqx += w[j] * q * x[j];
            sq2 += w[j] * q * q;
        }
        if (sq2 <= 0.0f) continue;
        const float d = sqx / sq2;
        float err = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float q = static_cast<float>(kIq4nlVals[best_index_iq4nl(id * x[j])]);
            const float diff = d * q - x[j];
            err += w[j] * diff * diff;
        }
        if (err < best_err) { best_err = err; best_d = d; }
    }
    const float id = best_d != 0.0f ? 1.0f / best_d : 0.0f;
    for (int j = 0; j < 32; ++j) L[j] = static_cast<uint8_t>(best_index_iq4nl(id * x[j]));
    return best_d;
}

__global__ void quant_iq4_xs_kernel(const void* src, uint32_t src_dtype, int64_t rows, int64_t cols,
                                    const float* imatrix, uint8_t* dst) {
    const int64_t nb_row = cols >> 8;
    const int64_t total_blk = rows * nb_row;
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bid >= total_blk) return;

    const int64_t r = bid / nb_row;
    const int64_t b = bid % nb_row;
    const size_t base = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(b << 8);
    const float* im_blk = imatrix != nullptr ? (imatrix + (b << 8)) : nullptr;

    float x[256];
    float sum_x2 = 0.0f;
    for (int i = 0; i < 256; ++i) {
        x[i] = read_elem(src, src_dtype, base + static_cast<size_t>(i));
        sum_x2 += x[i] * x[i];
    }
    const float sigma2 = 2.0f * sum_x2 / 256.0f;

    uint8_t L[256];
    float scales[8], w[32];
    float max_sc = 0.0f, amax_sc = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
        for (int j = 0; j < 32; ++j) {
            const float xv = x[ib * 32 + j];
            w[j] = im_blk != nullptr ? im_blk[ib * 32 + j] * sqrtf(sigma2 + xv * xv) : xv * xv;
        }
        scales[ib] = make_iq4nl_scale(x + ib * 32, w, L + ib * 32);
        const float asc = fabsf(scales[ib]);
        if (asc > amax_sc) { amax_sc = asc; max_sc = scales[ib]; }
    }
    uint8_t* out = dst + static_cast<size_t>(bid) * 136u;
    if (amax_sc < kGroupMaxEps) {
        for (int i = 0; i < 136; ++i) out[i] = 0;
        return;
    }
    const float d = max_sc / -32.0f;
    store_f16_le(out + 0, d);
    const float dq = load_f16_le(out + 0);
    const float id = dq != 0.0f ? 1.0f / dq : 0.0f;
    uint16_t scales_h = 0;
    uint8_t* scales_l = out + 4;
    for (int i = 0; i < 4; ++i) scales_l[i] = 0;
    uint8_t* qs = out + 8;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = max(0, min(63, nearest_int(scales[ib] * id) + 32));
        scales_l[ib >> 1] |= static_cast<uint8_t>((ls & 0x0Fu) << (4 * (ib & 1)));
        scales_h |= static_cast<uint16_t>(((ls >> 4) & 3u) << (2 * ib));
        const float dl = dq * static_cast<float>(ls - 32);
        const float idl = dl != 0.0f ? 1.0f / dl : 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q0 = static_cast<uint8_t>(best_index_iq4nl(x[ib * 32 + j] * idl));
            const uint8_t q1 = static_cast<uint8_t>(best_index_iq4nl(x[ib * 32 + j + 16] * idl));
            qs[ib * 16 + j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
        }
    }
    out[2] = static_cast<uint8_t>(scales_h & 0xFFu);
    out[3] = static_cast<uint8_t>(scales_h >> 8);
}

__global__ void quant_iq4_nl_kernel(const void* src, uint32_t src_dtype, int64_t rows, int64_t cols,
                                    const float* imatrix, uint8_t* dst) {
    const int64_t nb_row = cols >> 5;
    const int64_t total_blk = rows * nb_row;
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bid >= total_blk) return;

    const int64_t r = bid / nb_row;
    const int64_t b = bid % nb_row;
    const size_t base = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(b << 5);
    const float* im_blk = imatrix != nullptr ? (imatrix + (b << 5)) : nullptr;

    float x[32], w[32];
    float sum_x2 = 0.0f;
    for (int i = 0; i < 32; ++i) {
        x[i] = read_elem(src, src_dtype, base + static_cast<size_t>(i));
        sum_x2 += x[i] * x[i];
    }
    const float sigma2 = 2.0f * sum_x2 / 32.0f;
    for (int i = 0; i < 32; ++i) {
        w[i] = im_blk != nullptr ? im_blk[i] * sqrtf(sigma2 + x[i] * x[i]) : x[i] * x[i];
    }
    uint8_t L[32];
    const float d = make_iq4nl_scale(x, w, L);
    uint8_t* out = dst + static_cast<size_t>(bid) * 18u;
    store_f16_le(out + 0, d);
    const float dq = load_f16_le(out + 0);
    const float id = dq != 0.0f ? 1.0f / dq : 0.0f;
    for (int j = 0; j < 16; ++j) {
        const uint8_t q0 = static_cast<uint8_t>(best_index_iq4nl(x[j] * id));
        const uint8_t q1 = static_cast<uint8_t>(best_index_iq4nl(x[j + 16] * id));
        out[2 + j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
    }
}

__global__ void convert_dense_kernel(const void* src, uint32_t src_dtype, uint32_t dst_dtype, size_t n, void* dst) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = read_elem(src, src_dtype, i);
    if (dst_dtype == 0) {
        static_cast<float*>(dst)[i] = v;
    } else if (dst_dtype == 1) {
        static_cast<uint16_t*>(dst)[i] = __half_as_ushort(__float2half(v));
    } else if (dst_dtype == 30) {
        static_cast<__nv_bfloat16*>(dst)[i] = __float2bfloat16(v);
    }
}

// =========================================================================
// Option B: Fast GPU nearest-grid packing using verbatim .gguf_hdrs headers
// =========================================================================

__global__ void pack_hdr_q8_0_kernel(const void* src, uint32_t src_dtype, int64_t total_blk,
                                     const uint8_t* hdrs, uint8_t* dst) {
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bid >= total_blk) return;
    const uint8_t* h = hdrs + static_cast<size_t>(bid) * 2u;
    uint8_t* out = dst + static_cast<size_t>(bid) * 34u;
    out[0] = h[0]; out[1] = h[1];
    const float d = load_f16_le(h);
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const size_t base = static_cast<size_t>(bid) << 5;
    int8_t* qs = reinterpret_cast<int8_t*>(out + 2);
    for (int i = 0; i < 32; ++i) {
        const float v = read_elem(src, src_dtype, base + static_cast<size_t>(i));
        qs[i] = static_cast<int8_t>(max(-128, min(127, nearest_int(v * id))));
    }
}

__global__ void pack_hdr_q6_k_kernel(const void* src, uint32_t src_dtype, int64_t total_blk,
                                     const uint8_t* hdrs, uint8_t* dst) {
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bid >= total_blk) return;
    // Header layout for Q6_K: scales[16] + d[2] = 18 bytes
    const uint8_t* h = hdrs + static_cast<size_t>(bid) * 18u;
    uint8_t* out = dst + static_cast<size_t>(bid) * 210u;
    for (int i = 0; i < 16; ++i) out[192 + i] = h[i];
    out[208] = h[16]; out[209] = h[17];
    const float d = load_f16_le(h + 16);
    const int8_t* sc = reinterpret_cast<const int8_t*>(h);
    const size_t base = static_cast<size_t>(bid) << 8;

    uint8_t L[256];
    for (int j = 0; j < 16; ++j) {
        const float dj = d * static_cast<float>(sc[j]);
        const float idj = dj != 0.0f ? 1.0f / dj : 0.0f;
        for (int ii = 0; ii < 16; ++ii) {
            const float v = read_elem(src, src_dtype, base + static_cast<size_t>(j * 16 + ii));
            L[j * 16 + ii] = static_cast<uint8_t>(max(-32, min(31, nearest_int(v * idj))) + 32);
        }
    }
    uint8_t* ql = out;
    uint8_t* qh = out + 128;
    for (int half = 0; half < 2; ++half) {
        const uint8_t* Lh = L + half * 128;
        uint8_t* qlh = ql + half * 64;
        uint8_t* qhh = qh + half * 32;
        for (int l = 0; l < 32; ++l) {
            const uint8_t q1 = Lh[l + 0], q2 = Lh[l + 32], q3 = Lh[l + 64], q4 = Lh[l + 96];
            qlh[l +  0] = static_cast<uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
            qlh[l + 32] = static_cast<uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
            qhh[l] = static_cast<uint8_t>(((q1 >> 4) & 3u) | (((q2 >> 4) & 3u) << 2) |
                                          (((q3 >> 4) & 3u) << 4) | (((q4 >> 4) & 3u) << 6));
        }
    }
}

template <bool IS_Q5K>
__global__ void pack_hdr_q45_k_kernel(const void* src, uint32_t src_dtype, int64_t total_blk,
                                      const uint8_t* hdrs, uint8_t* dst) {
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bid >= total_blk) return;
    // Header layout for Q4_K/Q5_K: d[2] + dmin[2] + scales[12] = 16 bytes
    const uint8_t* h = hdrs + static_cast<size_t>(bid) * 16u;
    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    constexpr int kNmax = IS_Q5K ? 31 : 15;
    uint8_t* out = dst + static_cast<size_t>(bid) * kBlkBytes;
    for (int i = 0; i < 16; ++i) out[i] = h[i];
    const float dq_d = load_f16_le(h + 0);
    const float dq_m = load_f16_le(h + 2);
    const uint8_t* sc_in = h + 4;
    const size_t base = static_cast<size_t>(bid) << 8;

    uint8_t L[256];
    for (int j = 0; j < 8; ++j) {
        uint8_t sc, m;
        get_scale_min_k4(j, sc_in, sc, m);
        const float d = dq_d * static_cast<float>(sc);
        const float mn = dq_m * static_cast<float>(m);
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        for (int ii = 0; ii < 32; ++ii) {
            const float v = read_elem(src, src_dtype, base + static_cast<size_t>(j * 32 + ii));
            L[j * 32 + ii] = static_cast<uint8_t>(max(0, min(kNmax, nearest_int((v + mn) * id))));
        }
    }
    if constexpr (IS_Q5K) {
        uint8_t* qh = out + 16;
        uint8_t* qs = out + 48;
        for (int l = 0; l < 32; ++l) qh[l] = 0;
        for (int j = 0; j < 4; ++j) {
            const uint8_t m0 = static_cast<uint8_t>(1u << (2 * j + 0));
            const uint8_t m1 = static_cast<uint8_t>(1u << (2 * j + 1));
            for (int l = 0; l < 32; ++l) {
                uint8_t l0 = L[j * 64 + l], l1 = L[j * 64 + 32 + l];
                if (l0 > 15u) { l0 -= 16u; qh[l] |= m0; }
                if (l1 > 15u) { l1 -= 16u; qh[l] |= m1; }
                qs[j * 32 + l] = static_cast<uint8_t>((l0 & 0x0Fu) | ((l1 & 0x0Fu) << 4));
            }
        }
    } else {
        uint8_t* qs = out + 16;
        for (int j = 0; j < 4; ++j) {
            for (int l = 0; l < 32; ++l) {
                qs[j * 32 + l] = static_cast<uint8_t>((L[j * 64 + l] & 0x0Fu) | ((L[j * 64 + 32 + l] & 0x0Fu) << 4));
            }
        }
    }
}

__global__ void pack_hdr_q3_k_kernel(const void* src, uint32_t src_dtype, int64_t total_blk,
                                     const uint8_t* hdrs, uint8_t* dst) {
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bid >= total_blk) return;
    // Header layout for Q3_K: scales[12] + d[2] = 14 bytes
    const uint8_t* h = hdrs + static_cast<size_t>(bid) * 14u;
    uint8_t* out = dst + static_cast<size_t>(bid) * 110u;
    for (int i = 0; i < 14; ++i) out[96 + i] = h[i];
    const float d_q = load_f16_le(h + 12);
    const size_t base = static_cast<size_t>(bid) << 8;

    uint32_t aux0 = static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 8) |
                    (static_cast<uint32_t>(h[2]) << 16) | (static_cast<uint32_t>(h[3]) << 24);
    uint32_t aux1 = static_cast<uint32_t>(h[4]) | (static_cast<uint32_t>(h[5]) << 8) |
                    (static_cast<uint32_t>(h[6]) << 16) | (static_cast<uint32_t>(h[7]) << 24);
    uint32_t aux2 = static_cast<uint32_t>(h[8]) | (static_cast<uint32_t>(h[9]) << 8) |
                    (static_cast<uint32_t>(h[10]) << 16) | (static_cast<uint32_t>(h[11]) << 24);
    constexpr uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
    const uint32_t ws[4] = {
        (aux0 & km2) | (((aux2 >> 0) & km1) << 4),
        (aux1 & km2) | (((aux2 >> 2) & km1) << 4),
        ((aux0 >> 4) & km2) | (((aux2 >> 4) & km1) << 4),
        ((aux1 >> 4) & km2) | (((aux2 >> 6) & km1) << 4),
    };
    uint8_t L[256];
    for (int j = 0; j < 16; ++j) {
        const int s = static_cast<int>((ws[j >> 2] >> ((j & 3) * 8)) & 0xFFu) - 32;
        const float dj = d_q * static_cast<float>(s);
        const float idj = dj != 0.0f ? 1.0f / dj : 0.0f;
        for (int l = 0; l < 16; ++l) {
            const float v = read_elem(src, src_dtype, base + static_cast<size_t>(j * 16 + l));
            L[j * 16 + l] = static_cast<uint8_t>(max(-4, min(3, nearest_int(v * idj))) + 4);
        }
    }
    uint8_t* hmask = out;
    uint8_t* qs = out + 32;
    for (int l = 0; l < 32; ++l) hmask[l] = 0;
    for (int half = 0; half < 2; ++half) {
        for (int l = 0; l < 32; ++l) {
            uint8_t qv = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t v = L[half * 128 + j * 32 + l];
                if (v >= 4u) { v -= 4u; hmask[l] |= static_cast<uint8_t>(1u << (half * 4 + j)); }
                qv |= static_cast<uint8_t>((v & 3u) << (2 * j));
            }
            qs[half * 32 + l] = qv;
        }
    }
}

__global__ void pack_hdr_q2_k_kernel(const void* src, uint32_t src_dtype, int64_t total_blk,
                                     const uint8_t* hdrs, uint8_t* dst) {
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bid >= total_blk) return;
    // Header layout for Q2_K: scales[16] + d[2] + dmin[2] = 20 bytes
    const uint8_t* h = hdrs + static_cast<size_t>(bid) * 20u;
    uint8_t* out = dst + static_cast<size_t>(bid) * 84u;
    for (int i = 0; i < 16; ++i) out[i] = h[i];
    out[80] = h[16]; out[81] = h[17]; out[82] = h[18]; out[83] = h[19];
    const float dq_d = load_f16_le(h + 16);
    const float dq_m = load_f16_le(h + 18);
    const size_t base = static_cast<size_t>(bid) << 8;
    uint8_t L[256];
    for (int j = 0; j < 16; ++j) {
        const float dj = dq_d * static_cast<float>(h[j] & 0x0Fu);
        const float mj = dq_m * static_cast<float>(h[j] >> 4);
        const float idj = dj != 0.0f ? 1.0f / dj : 0.0f;
        for (int l = 0; l < 16; ++l) {
            const float v = read_elem(src, src_dtype, base + static_cast<size_t>(j * 16 + l));
            L[j * 16 + l] = static_cast<uint8_t>(max(0, min(3, nearest_int((v + mj) * idj))));
        }
    }
    uint8_t* qs = out + 16;
    for (int half = 0; half < 2; ++half) {
        for (int l = 0; l < 32; ++l) {
            qs[half * 32 + l] = static_cast<uint8_t>(
                (L[half * 128 + l +  0] & 3u) | ((L[half * 128 + l + 32] & 3u) << 2) |
                ((L[half * 128 + l + 64] & 3u) << 4) | ((L[half * 128 + l + 96] & 3u) << 6));
        }
    }
}

__global__ void pack_hdr_iq4_xs_kernel(const void* src, uint32_t src_dtype, int64_t total_blk,
                                       const uint8_t* hdrs, uint8_t* dst) {
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bid >= total_blk) return;
    // Header layout for IQ4_XS: d[2] + scales_h[2] + scales_l[4] = 8 bytes
    const uint8_t* h = hdrs + static_cast<size_t>(bid) * 8u;
    uint8_t* out = dst + static_cast<size_t>(bid) * 136u;
    for (int i = 0; i < 8; ++i) out[i] = h[i];
    const float dq = load_f16_le(h + 0);
    const uint16_t scales_h = static_cast<uint16_t>(h[2]) | (static_cast<uint16_t>(h[3]) << 8);
    const uint8_t* scales_l = h + 4;
    const size_t base = static_cast<size_t>(bid) << 8;
    uint8_t* qs = out + 8;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = static_cast<int>((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                       (static_cast<int>((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = dq * static_cast<float>(ls - 32);
        const float idl = dl != 0.0f ? 1.0f / dl : 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float v0 = read_elem(src, src_dtype, base + static_cast<size_t>(ib * 32 + j));
            const float v1 = read_elem(src, src_dtype, base + static_cast<size_t>(ib * 32 + j + 16));
            const uint8_t q0 = static_cast<uint8_t>(best_index_iq4nl(v0 * idl));
            const uint8_t q1 = static_cast<uint8_t>(best_index_iq4nl(v1 * idl));
            qs[ib * 16 + j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
        }
    }
}

__global__ void pack_hdr_iq4_nl_kernel(const void* src, uint32_t src_dtype, int64_t total_blk,
                                       const uint8_t* hdrs, uint8_t* dst) {
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bid >= total_blk) return;
    const uint8_t* h = hdrs + static_cast<size_t>(bid) * 2u;
    uint8_t* out = dst + static_cast<size_t>(bid) * 18u;
    out[0] = h[0]; out[1] = h[1];
    const float dq = load_f16_le(h);
    const float id = dq != 0.0f ? 1.0f / dq : 0.0f;
    const size_t base = static_cast<size_t>(bid) << 5;
    for (int j = 0; j < 16; ++j) {
        const float v0 = read_elem(src, src_dtype, base + static_cast<size_t>(j));
        const float v1 = read_elem(src, src_dtype, base + static_cast<size_t>(j + 16));
        out[2 + j] = static_cast<uint8_t>((best_index_iq4nl(v0 * id) & 0x0Fu) |
                                          ((best_index_iq4nl(v1 * id) & 0x0Fu) << 4));
    }
}

}  // namespace

size_t block_bytes(uint32_t t) {
    switch (t) {
    case 0: return 4;
    case 1: case 30: return 2;
    case 2: case 20: return 18;
    case 3: return 20;
    case 6: return 22;
    case 7: return 24;
    case 8: return 34;
    case 10: return 84;
    case 11: return 110;
    case 12: return 144;
    case 13: return 176;
    case 14: return 210;
    case 23: return 136;
    default: return 0;
    }
}

int64_t block_elems(uint32_t t) {
    switch (t) {
    case 0: case 1: case 30: return 1;
    case 2: case 3: case 6: case 7: case 8: case 20: return 32;
    case 10: case 11: case 12: case 13: case 14: case 23: return 256;
    default: return 0;
    }
}

size_t header_bytes_per_block(uint32_t t) {
    switch (t) {
    case 8: return 2;    // d[2]
    case 20: return 2;   // d[2]
    case 10: return 20;  // scales[16] + d[2] + dmin[2]
    case 11: return 14;  // scales[12] + d[2]
    case 12: return 16;  // d[2] + dmin[2] + scales[12]
    case 13: return 16;  // d[2] + dmin[2] + scales[12]
    case 14: return 18;  // scales[16] + d[2]
    case 23: return 8;   // d[2] + scales_h[2] + scales_l[4]
    default: return 0;
    }
}

size_t row_bytes(uint32_t t, int64_t cols) {
    const int64_t be = block_elems(t);
    const size_t bb = block_bytes(t);
    if (be == 0 || bb == 0 || cols <= 0 || (cols % be) != 0) return 0;
    return static_cast<size_t>(cols / be) * bb;
}

bool quant_type_supported(uint32_t t) {
    switch (t) {
    case 0: case 1: case 8: case 10: case 11: case 12: case 13: case 14: case 20: case 23: case 30:
        return true;
    default:
        return false;
    }
}

bool header_pack_supported(uint32_t t) {
    return header_bytes_per_block(t) != 0;
}

int quantize_matrix_gpu(uint32_t ggml_type, const void* src_dev, uint32_t src_dtype, int64_t rows, int64_t cols,
                        const float* imatrix_dev, void* dst_dev, cudaStream_t stream) {
    if (src_dev == nullptr || dst_dev == nullptr || rows <= 0 || cols <= 0) return 1;
    if (src_dtype != 0 && src_dtype != 1 && src_dtype != 30) return 2;
    const int64_t be = block_elems(ggml_type);
    if (be == 0 || (cols % be) != 0) return 3;

    auto* dst_u8 = static_cast<uint8_t*>(dst_dev);
    const int64_t total_blk = rows * (cols / be);
    constexpr unsigned kThreads = 256;
    const unsigned grid = static_cast<unsigned>((total_blk + kThreads - 1) / kThreads);

    switch (ggml_type) {
    case 0:
    case 1:
    case 30: {
        const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        convert_dense_kernel<<<static_cast<unsigned>((n + 255u) / 256u), 256, 0, stream>>>(
            src_dev, src_dtype, ggml_type, n, dst_dev);
        break;
    }
    case 8:
        quant_q8_0_kernel<<<grid, kThreads, 0, stream>>>(src_dev, src_dtype, rows, cols, dst_u8);
        break;
    case 14:
        quant_q6_k_kernel<<<grid, kThreads, 0, stream>>>(src_dev, src_dtype, rows, cols, imatrix_dev, dst_u8);
        break;
    case 13:
        quant_q45_k_kernel<true><<<grid, kThreads, 0, stream>>>(src_dev, src_dtype, rows, cols, imatrix_dev, dst_u8);
        break;
    case 12:
        quant_q45_k_kernel<false><<<grid, kThreads, 0, stream>>>(src_dev, src_dtype, rows, cols, imatrix_dev, dst_u8);
        break;
    case 11:
        quant_q3_k_kernel<<<grid, kThreads, 0, stream>>>(src_dev, src_dtype, rows, cols, imatrix_dev, dst_u8);
        break;
    case 10:
        quant_q2_k_kernel<<<grid, kThreads, 0, stream>>>(src_dev, src_dtype, rows, cols, imatrix_dev, dst_u8);
        break;
    case 23:
        quant_iq4_xs_kernel<<<grid, kThreads, 0, stream>>>(src_dev, src_dtype, rows, cols, imatrix_dev, dst_u8);
        break;
    case 20:
        quant_iq4_nl_kernel<<<grid, kThreads, 0, stream>>>(src_dev, src_dtype, rows, cols, imatrix_dev, dst_u8);
        break;
    default:
        return 4;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 5;
}

int pack_from_headers_gpu(uint32_t ggml_type, const void* src_dev, uint32_t src_dtype, int64_t rows, int64_t cols,
                          const void* hdrs_dev, void* dst_dev, cudaStream_t stream) {
    if (src_dev == nullptr || hdrs_dev == nullptr || dst_dev == nullptr || rows <= 0 || cols <= 0) return 1;
    if (src_dtype != 0 && src_dtype != 1 && src_dtype != 30) return 2;
    const int64_t be = block_elems(ggml_type);
    if (be == 0 || (cols % be) != 0 || !header_pack_supported(ggml_type)) return 3;

    const auto* hdr_u8 = static_cast<const uint8_t*>(hdrs_dev);
    auto* dst_u8 = static_cast<uint8_t*>(dst_dev);
    const int64_t total_blk = rows * (cols / be);
    constexpr unsigned kThreads = 256;
    const unsigned grid = static_cast<unsigned>((total_blk + kThreads - 1) / kThreads);

    switch (ggml_type) {
    case 8:  pack_hdr_q8_0_kernel<<<grid, kThreads, 0, stream>>>(src_dev, src_dtype, total_blk, hdr_u8, dst_u8); break;
    case 14: pack_hdr_q6_k_kernel<<<grid, kThreads, 0, stream>>>(src_dev, src_dtype, total_blk, hdr_u8, dst_u8); break;
    case 13: pack_hdr_q45_k_kernel<true><<<grid, kThreads, 0, stream>>>(src_dev, src_dtype, total_blk, hdr_u8, dst_u8); break;
    case 12: pack_hdr_q45_k_kernel<false><<<grid, kThreads, 0, stream>>>(src_dev, src_dtype, total_blk, hdr_u8, dst_u8); break;
    case 11: pack_hdr_q3_k_kernel<<<grid, kThreads, 0, stream>>>(src_dev, src_dtype, total_blk, hdr_u8, dst_u8); break;
    case 10: pack_hdr_q2_k_kernel<<<grid, kThreads, 0, stream>>>(src_dev, src_dtype, total_blk, hdr_u8, dst_u8); break;
    case 23: pack_hdr_iq4_xs_kernel<<<grid, kThreads, 0, stream>>>(src_dev, src_dtype, total_blk, hdr_u8, dst_u8); break;
    case 20: pack_hdr_iq4_nl_kernel<<<grid, kThreads, 0, stream>>>(src_dev, src_dtype, total_blk, hdr_u8, dst_u8); break;
    default: return 4;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 5;
}

bool extract_headers_cpu(uint32_t ggml_type, const uint8_t* src_blocks, size_t src_bytes, int64_t rows, int64_t cols,
                         uint8_t* dst_hdrs, size_t dst_bytes) {
    const int64_t be = block_elems(ggml_type);
    const size_t bb = block_bytes(ggml_type);
    const size_t hb = header_bytes_per_block(ggml_type);
    if (be == 0 || bb == 0 || hb == 0 || rows <= 0 || cols <= 0 || (cols % be) != 0) return false;
    const size_t n_blk = static_cast<size_t>(rows) * static_cast<size_t>(cols / be);
    if (src_bytes < n_blk * bb || dst_bytes < n_blk * hb) return false;

    for (size_t b = 0; b < n_blk; ++b) {
        const uint8_t* s = src_blocks + b * bb;
        uint8_t* d = dst_hdrs + b * hb;
        switch (ggml_type) {
        case 8:   // Q8_0: d[2] at +0
        case 20:  // IQ4_NL: d[2] at +0
            std::memcpy(d, s, 2);
            break;
        case 12:  // Q4_K: d[2]+dmin[2]+scales[12] at +0
        case 13:  // Q5_K: d[2]+dmin[2]+scales[12] at +0
            std::memcpy(d, s, 16);
            break;
        case 14:  // Q6_K: scales[16] at +192, d[2] at +208
            std::memcpy(d, s + 192, 18);
            break;
        case 11:  // Q3_K: scales[12] at +96, d[2] at +108
            std::memcpy(d, s + 96, 14);
            break;
        case 10:  // Q2_K: scales[16] at +0, d[2]+dmin[2] at +80
            std::memcpy(d, s, 16);
            std::memcpy(d + 16, s + 80, 4);
            break;
        case 23:  // IQ4_XS: d[2]+scales_h[2]+scales_l[4] at +0
            std::memcpy(d, s, 8);
            break;
        default:
            return false;
        }
    }
    return true;
}

namespace {

__global__ void merge_lora_kernel(const void* __restrict__ src, uint32_t src_dtype,
                                  const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
                                  int64_t rows, int64_t cols, int32_t rank, float scale, float* __restrict__ dst) {
    // 16x16 tiled shared-memory merge: each CTA computes a [16, 16] output tile of W_base + scale * (B @ A).
    constexpr int kTile = 16;
    __shared__ float sh_b[kTile][kTile];
    __shared__ float sh_a[kTile][kTile];

    const int64_t r = static_cast<int64_t>(blockIdx.y) * kTile + threadIdx.y;
    const int64_t c = static_cast<int64_t>(blockIdx.x) * kTile + threadIdx.x;

    float acc = 0.0f;
    for (int32_t k0 = 0; k0 < rank; k0 += kTile) {
        const int32_t kb = k0 + static_cast<int32_t>(threadIdx.x);
        const int32_t ka = k0 + static_cast<int32_t>(threadIdx.y);
        sh_b[threadIdx.y][threadIdx.x] =
            (r < rows && kb < rank) ? __bfloat162float(B[static_cast<size_t>(r) * rank + kb]) : 0.0f;
        sh_a[threadIdx.y][threadIdx.x] =
            (ka < rank && c < cols) ? __bfloat162float(A[static_cast<size_t>(ka) * cols + c]) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < kTile; ++k) acc = fmaf(sh_b[threadIdx.y][k], sh_a[k][threadIdx.x], acc);
        __syncthreads();
    }
    if (r < rows && c < cols) {
        const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c);
        dst[idx] = read_elem(src, src_dtype, idx) + scale * acc;
    }
}

}  // namespace

int merge_lora_gpu(const void* src_dev, uint32_t src_dtype, const void* a_bf16_dev, const void* b_bf16_dev,
                   int64_t rows, int64_t cols, int32_t rank, float scale, float* dst_f32_dev, cudaStream_t stream) {
    if (src_dev == nullptr || a_bf16_dev == nullptr || b_bf16_dev == nullptr || dst_f32_dev == nullptr ||
        rows <= 0 || cols <= 0 || rank <= 0) {
        return 1;
    }
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned>((cols + 15) / 16), static_cast<unsigned>((rows + 15) / 16));
    merge_lora_kernel<<<grid, block, 0, stream>>>(
        src_dev, src_dtype, static_cast<const __nv_bfloat16*>(a_bf16_dev),
        static_cast<const __nv_bfloat16*>(b_bf16_dev), rows, cols, rank, scale, dst_f32_dev);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

}  // namespace moengine_gguf_quant
