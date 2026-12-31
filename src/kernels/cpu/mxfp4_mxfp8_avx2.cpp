// src/kernels/cpu/mxfp4_mxfp8_avx2.cpp - AVX2+FMA MXFP4 (W) x MXFP8 (X) row dot-product kernels.
// Compiled in its own translation unit with -mavx2 -mfma -mf16c (runtime-dispatched by CPUID).
#include "moengine/kernels/cpu/mxfp4_mxfp8_avx2.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace moengine::kernels::cpu {

namespace {

inline float ue8m0_to_f32(uint8_t e) {
    const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Bit-exact E4M3FN byte -> float LUT (256 entries, 1 KiB — fits in L1d).
// Matches the GPU FP8 E4M3FN decode helper bit-for-bit.
struct E4m3Lut {
    float table[256];
    E4m3Lut() {
        for (int i = 0; i < 256; ++i) {
            const uint8_t b = static_cast<uint8_t>(i);
            const float sign = (b & 0x80u) ? -1.0f : 1.0f;
            const int exp = (b >> 3) & 0x0Fu;
            const int man = b & 0x07u;
            if (exp == 0) {
                table[i] = sign * (static_cast<float>(man) * (1.0f / 512.0f));
            } else if (exp == 15 && man == 7) {
                table[i] = 0.0f;
            } else {
                table[i] = sign * std::ldexp(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
            }
        }
    }
};

const E4m3Lut kE4m3Lut{};

// E2M1 4-bit nibble -> FP32 table, scaled by 0.5f so `float * 2` is omitted (matching GPU `kE2m1Lut`).
alignas(32) constexpr float kE2m1F32[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

}  // namespace

void mxfp4_mxfp8_deq_rows_avx2(const uint8_t* w_base, size_t w_row_bytes, int n_in,
                               const float* const* x_deq_ptrs, const float* const* x_scale_ptrs,
                               int nt, float* const* out_ptrs, int r0, int nr) {
    if (nr <= 0 || nt <= 0 || n_in <= 0) return;
    const int nb = n_in / 32;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    // Exact 2x E2M1 values fit in signed int8: 1-cycle PSHUFB decodes 16 nibbles at once (zero vpgatherdd!).
    // Multiplying the block's UE8M0 scale by 0.5f is an exact power-of-2 exponent shift -> 100% bit-exact with GPU.
    const __m128i lut_2x_i8 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128 vhalf = _mm_set1_ps(0.5f);

    auto decode16_e2m1_2x = [&](__m128i nibs16, __m256& out_lo, __m256& out_hi) {
        const __m128i v16 = _mm_shuffle_epi8(lut_2x_i8, nibs16);
        out_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16));
        out_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8)));
    };
    auto hsum256 = [](__m256 v) -> float {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    };
    // 4-row simultaneous horizontal sum with the exact same addition tree as hsum256 (bit-exact with GPU).
    auto hsum4x256_exact = [](__m256 v0, __m256 v1, __m256 v2, __m256 v3) -> __m128 {
        const __m128 a0 = _mm_add_ps(_mm256_castps256_ps128(v0), _mm256_extractf128_ps(v0, 1));
        const __m128 a1 = _mm_add_ps(_mm256_castps256_ps128(v1), _mm256_extractf128_ps(v1, 1));
        const __m128 a2 = _mm_add_ps(_mm256_castps256_ps128(v2), _mm256_extractf128_ps(v2, 1));
        const __m128 a3 = _mm_add_ps(_mm256_castps256_ps128(v3), _mm256_extractf128_ps(v3, 1));
        const __m128 t0 = _mm_unpacklo_ps(a0, a1);
        const __m128 t1 = _mm_unpackhi_ps(a0, a1);
        const __m128 t2 = _mm_unpacklo_ps(a2, a3);
        const __m128 t3 = _mm_unpackhi_ps(a2, a3);
        const __m128 c0 = _mm_movelh_ps(t0, t2);
        const __m128 c1 = _mm_movehl_ps(t2, t0);
        const __m128 c2 = _mm_movelh_ps(t1, t3);
        const __m128 c3 = _mm_movehl_ps(t3, t1);
        return _mm_add_ps(_mm_add_ps(c0, c2), _mm_add_ps(c1, c3));
    };
    auto reduce32 = [](float (&a)[32]) -> float {
        for (int off = 16; off > 0; off >>= 1) {
            for (int i = 0; i < off; ++i) a[i] += a[i + off];
        }
        return a[0];
    };
    // Exact 32-lane GPU warp reduction tree across 4 rows simultaneously in __m128 (bit-exact with GPU).
    auto reduce32_v = [](__m128 (&a)[32]) -> __m128 {
        for (int off = 16; off > 0; off >>= 1) {
            for (int i = 0; i < off; ++i) a[i] = _mm_add_ps(a[i], a[i + off]);
        }
        return a[0];
    };

    // 4-row vectorized exact-tree fast path: computes 4 rows simultaneously with a single 4x4 transposed hsum and
    // SIMD __m128 32-lane warp reduction tree (100% bit-exact with GPU mxfp4_expert_w2_grouped_mxfp8), while supporting
    // pre-scaled x_deq (x_scale_ptrs == nullptr) where exact power-of-2 UE8M0 sx is already folded into x_deq.
    int r = 0;
    if (nt == 1) {
        const float* xd0 = x_deq_ptrs[0];
        const float* xs0 = x_scale_ptrs ? x_scale_ptrs[0] : nullptr;
        float* out0 = out_ptrs[0];
        for (; r + 4 <= nr; r += 4) {
            const uint8_t* wr0 = w_base + static_cast<size_t>(r0 + r + 0) * w_row_bytes;
            const uint8_t* wr1 = wr0 + w_row_bytes;
            const uint8_t* wr2 = wr1 + w_row_bytes;
            const uint8_t* wr3 = wr2 + w_row_bytes;
            __m128 acc[32];
            if (nb > 32) {
                for (int i = 0; i < 32; ++i) acc[i] = _mm_setzero_ps();
            } else {
                for (int i = nb; i < 32; ++i) acc[i] = _mm_setzero_ps();
            }
            for (int b = 0; b < nb; ++b) {
                if (xs0 && xs0[b] == 0.0f) {
                    if (nb <= 32) acc[b] = _mm_setzero_ps();
                    continue;
                }
                const size_t boff = static_cast<size_t>(b) * 17;
                if (b + 4 < nb) {
                    const size_t poff = static_cast<size_t>(b + 4) * 17;
                    _mm_prefetch(reinterpret_cast<const char*>(wr0 + poff), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wr1 + poff), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wr2 + poff), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wr3 + poff), _MM_HINT_T0);
                }
                const float* xd = xd0 + static_cast<size_t>(b) * 32;
                const __m256 x0 = _mm256_loadu_ps(xd);
                const __m256 x1 = _mm256_loadu_ps(xd + 8);
                const __m256 x2 = _mm256_loadu_ps(xd + 16);
                const __m256 x3 = _mm256_loadu_ps(xd + 24);
                auto dot_row = [&](const uint8_t* wb) -> __m256 {
                    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + 1));
                    const __m128i lo_nibs = _mm_and_si128(bytes, mask0f);
                    const __m128i hi_nibs = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);
                    __m256 w0, w1, w2, w3;
                    decode16_e2m1_2x(lo_nibs, w0, w1);
                    decode16_e2m1_2x(hi_nibs, w2, w3);
                    __m256 p0 = _mm256_mul_ps(w0, x0);
                    __m256 p1 = _mm256_mul_ps(w1, x1);
                    p0 = _mm256_fmadd_ps(w2, x2, p0);
                    p1 = _mm256_fmadd_ps(w3, x3, p1);
                    return _mm256_add_ps(p0, p1);
                };
                const uint8_t* wb0 = wr0 + boff;
                const uint8_t* wb1 = wr1 + boff;
                const uint8_t* wb2 = wr2 + boff;
                const uint8_t* wb3 = wr3 + boff;
                const __m128 dots = hsum4x256_exact(dot_row(wb0), dot_row(wb1), dot_row(wb2), dot_row(wb3));
                __m128 sw = _mm_mul_ps(
                    _mm_set_ps(ue8m0_to_f32(wb3[0]), ue8m0_to_f32(wb2[0]),
                               ue8m0_to_f32(wb1[0]), ue8m0_to_f32(wb0[0])),
                    vhalf);
                if (xs0) sw = _mm_mul_ps(sw, _mm_set1_ps(xs0[b]));
                if (nb <= 32) {
                    acc[b] = _mm_mul_ps(sw, dots);
                } else {
                    const int lane = b & 31;
                    acc[lane] = _mm_fmadd_ps(sw, dots, acc[lane]);
                }
            }
            _mm_storeu_ps(out0 + r, reduce32_v(acc));
        }
    } else {
        for (; r + 4 <= nr; r += 4) {
            const uint8_t* wr0 = w_base + static_cast<size_t>(r0 + r + 0) * w_row_bytes;
            const uint8_t* wr1 = wr0 + w_row_bytes;
            const uint8_t* wr2 = wr1 + w_row_bytes;
            const uint8_t* wr3 = wr2 + w_row_bytes;
            for (int j0 = 0; j0 < nt; j0 += 4) {
                const int jn = std::min(4, nt - j0);
                __m128 acc[4][32];
                for (int t = 0; t < jn; ++t) {
                    const int i0 = (nb <= 32) ? nb : 0;
                    for (int i = i0; i < 32; ++i) acc[t][i] = _mm_setzero_ps();
                }
                for (int b = 0; b < nb; ++b) {
                    if (x_scale_ptrs) {
                        bool any_nz = false;
                        for (int t = 0; t < jn; ++t) {
                            if (x_scale_ptrs[j0 + t][b] != 0.0f) {
                                any_nz = true;
                                break;
                            }
                        }
                        if (!any_nz) {
                            if (nb <= 32) {
                                for (int t = 0; t < jn; ++t) acc[t][b] = _mm_setzero_ps();
                            }
                            continue;
                        }
                    }
                    const size_t boff = static_cast<size_t>(b) * 17;
                    if (b + 4 < nb) {
                        const size_t poff = static_cast<size_t>(b + 4) * 17;
                        _mm_prefetch(reinterpret_cast<const char*>(wr0 + poff), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(wr1 + poff), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(wr2 + poff), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(wr3 + poff), _MM_HINT_T0);
                    }
                    const uint8_t* wbs[4] = {wr0 + boff, wr1 + boff, wr2 + boff, wr3 + boff};
                    // Decode each row's 32 E2M1 weights ONCE with 1-cycle PSHUFB and reuse across all `jn` tokens!
                    __m256 w0[4], w1[4], w2[4], w3[4];
                    for (int rr = 0; rr < 4; ++rr) {
                        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wbs[rr] + 1));
                        const __m128i lo_nibs = _mm_and_si128(bytes, mask0f);
                        const __m128i hi_nibs = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);
                        decode16_e2m1_2x(lo_nibs, w0[rr], w1[rr]);
                        decode16_e2m1_2x(hi_nibs, w2[rr], w3[rr]);
                    }
                    const __m128 sw_base = _mm_mul_ps(
                        _mm_set_ps(ue8m0_to_f32(wbs[3][0]), ue8m0_to_f32(wbs[2][0]),
                                   ue8m0_to_f32(wbs[1][0]), ue8m0_to_f32(wbs[0][0])),
                        vhalf);
                    const int lane = b & 31;
                    for (int t = 0; t < jn; ++t) {
                        if (x_scale_ptrs && x_scale_ptrs[j0 + t][b] == 0.0f) {
                            if (nb <= 32) acc[t][b] = _mm_setzero_ps();
                            continue;
                        }
                        const float* xd = x_deq_ptrs[j0 + t] + static_cast<size_t>(b) * 32;
                        const __m256 x0 = _mm256_loadu_ps(xd);
                        const __m256 x1 = _mm256_loadu_ps(xd + 8);
                        const __m256 x2 = _mm256_loadu_ps(xd + 16);
                        const __m256 x3 = _mm256_loadu_ps(xd + 24);
                        __m256 s[4];
                        for (int rr = 0; rr < 4; ++rr) {
                            __m256 p0 = _mm256_mul_ps(w0[rr], x0);
                            __m256 p1 = _mm256_mul_ps(w1[rr], x1);
                            p0 = _mm256_fmadd_ps(w2[rr], x2, p0);
                            p1 = _mm256_fmadd_ps(w3[rr], x3, p1);
                            s[rr] = _mm256_add_ps(p0, p1);
                        }
                        const __m128 dots = hsum4x256_exact(s[0], s[1], s[2], s[3]);
                        const __m128 sw = x_scale_ptrs
                                              ? _mm_mul_ps(sw_base, _mm_set1_ps(x_scale_ptrs[j0 + t][b]))
                                              : sw_base;
                        if (nb <= 32) {
                            acc[t][b] = _mm_mul_ps(sw, dots);
                        } else {
                            acc[t][lane] = _mm_fmadd_ps(sw, dots, acc[t][lane]);
                        }
                    }
                }
                for (int t = 0; t < jn; ++t) {
                    _mm_storeu_ps(out_ptrs[j0 + t] + r, reduce32_v(acc[t]));
                }
            }
        }
    }

    // Remainder rows (0..3)
    for (; r < nr; ++r) {
        const uint8_t* w_row = w_base + static_cast<size_t>(r0 + r) * w_row_bytes;
        for (int j0 = 0; j0 < nt; j0 += 8) {
            const int jn = std::min(8, nt - j0);
            float acc[8][32] = {};
            for (int b = 0; b < nb; ++b) {
                const uint8_t* wb = w_row + static_cast<size_t>(b) * 17;
                const float sw = ue8m0_to_f32(wb[0]) * 0.5f;
                const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + 1));
                const __m128i lo_nibs = _mm_and_si128(bytes, mask0f);
                const __m128i hi_nibs = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);
                __m256 w0, w1, w2, w3;
                decode16_e2m1_2x(lo_nibs, w0, w1);
                decode16_e2m1_2x(hi_nibs, w2, w3);
                const int lane = b & 31;
                for (int t = 0; t < jn; ++t) {
                    const float* xd = x_deq_ptrs[j0 + t] + static_cast<size_t>(b) * 32;
                    __m256 p0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xd));
                    __m256 p1 = _mm256_mul_ps(w1, _mm256_loadu_ps(xd + 8));
                    p0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xd + 16), p0);
                    p1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xd + 24), p1);
                    const float scale = x_scale_ptrs ? (sw * x_scale_ptrs[j0 + t][b]) : sw;
                    acc[t][lane] = std::fmaf(scale, hsum256(_mm256_add_ps(p0, p1)), acc[t][lane]);
                }
            }
            for (int t = 0; t < jn; ++t) out_ptrs[j0 + t][r] = reduce32(acc[t]);
        }
    }
}

void mxfp4_mxfp8_rows_avx2(const uint8_t* w_base, size_t w_row_bytes, int n_in,
                           const void* const* x_ptrs, int nt, float* const* out_ptrs, int r0, int nr) {
    if (nr <= 0 || nt <= 0 || n_in <= 0) return;
    const int nb = n_in / 32;
    static thread_local std::vector<float> x_deq;
    static thread_local std::vector<float> x_scales;
    static thread_local std::vector<const float*> x_deq_ptrs;
    static thread_local std::vector<const float*> x_scale_ptrs;
    x_deq.resize(static_cast<size_t>(nt) * static_cast<size_t>(n_in));
    x_scales.resize(static_cast<size_t>(nt) * static_cast<size_t>(nb));
    x_deq_ptrs.resize(static_cast<size_t>(nt));
    x_scale_ptrs.resize(static_cast<size_t>(nt));
    for (int j = 0; j < nt; ++j) {
        const uint8_t* x_row = static_cast<const uint8_t*>(x_ptrs[j]);
        float* dst = x_deq.data() + static_cast<size_t>(j) * static_cast<size_t>(n_in);
        float* sc = x_scales.data() + static_cast<size_t>(j) * static_cast<size_t>(nb);
        x_deq_ptrs[static_cast<size_t>(j)] = dst;
        x_scale_ptrs[static_cast<size_t>(j)] = sc;
        for (int g = 0; g < n_in / 128; ++g) {
            const uint8_t* sb = x_row + static_cast<size_t>(g) * 132;
            sc[g * 4 + 0] = ue8m0_to_f32(sb[0]);
            sc[g * 4 + 1] = ue8m0_to_f32(sb[1]);
            sc[g * 4 + 2] = ue8m0_to_f32(sb[2]);
            sc[g * 4 + 3] = ue8m0_to_f32(sb[3]);
            const uint8_t* codes = sb + 4;
            for (int k = 0; k < 16; ++k) {
                const __m128i c8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + k * 8));
                const __m256 v = _mm256_i32gather_ps(kE4m3Lut.table, _mm256_cvtepu8_epi32(c8), 4);
                _mm256_storeu_ps(dst + static_cast<size_t>(g) * 128 + k * 8, v);
            }
        }
    }
    mxfp4_mxfp8_deq_rows_avx2(w_base, w_row_bytes, n_in, x_deq_ptrs.data(), x_scale_ptrs.data(), nt, out_ptrs, r0, nr);
}

}  // namespace moengine::kernels::cpu
