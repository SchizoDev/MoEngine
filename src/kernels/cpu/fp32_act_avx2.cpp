// src/kernels/cpu/fp32_act_avx2.cpp - AVX2+FMA direct FP32-activation expert kernels for NVFP4 (40) & FP8_B128 (47).
#include "moengine/kernels/cpu/fp32_act_cpu.hpp"
#include "fp32_act_common.hpp"

#include <cstring>

#if !defined(__aarch64__)
#include <immintrin.h>
#endif

namespace moengine::kernels::cpu {
namespace {

#if !defined(__aarch64__)
alignas(32) constexpr float kFp4LutLo[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f};
alignas(32) constexpr float kFp4LutHi[8] = {0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};

inline float hsum256(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// Decode eight packed nibble bytes to low- and high-nibble FP32 weight vectors
// scaled by d. Two 8-entry permutes plus a sign-select blend keep +0 for nibble 8.
inline void fp4_quant16_avx2(const uint8_t* q8, float d, __m256& wlo, __m256& whi) noexcept {
    const __m128i qb = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q8));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(qb, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(qb, 4), mask);
    const __m256i ilo = _mm256_cvtepu8_epi32(lo);
    const __m256i ihi = _mm256_cvtepu8_epi32(hi);
    const __m256 lut0 = _mm256_load_ps(kFp4LutLo);
    const __m256 lut1 = _mm256_load_ps(kFp4LutHi);
    const __m256i seven = _mm256_set1_epi32(7);
    const __m256 vd = _mm256_set1_ps(d);
    auto sel = [&](const __m256i idx) -> __m256 {
        const __m256 a = _mm256_permutevar8x32_ps(lut0, idx);
        const __m256 b = _mm256_permutevar8x32_ps(lut1, idx);
        const __m256 m = _mm256_castsi256_ps(_mm256_cmpgt_epi32(idx, seven));
        return _mm256_mul_ps(_mm256_blendv_ps(a, b, m), vd);
    };
    wlo = sel(ilo);
    whi = sel(ihi);
}

// Decode E4M3FN bytes to FP32: normal = sign | ((e + 120) << 23) | (m << 20),
// subnormal = sign | (m * 2^-9), NaN (e=15,m=7) = signed zero (0x7F -> +0, 0xFF -> -0);
// matches the scalar E4M3 LUT.
inline __m256 e4m3x8_to_ps_avx2(const uint8_t* q) noexcept {
    const __m128i qb = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q));
    const __m256i b = _mm256_cvtepu8_epi32(qb);
    const __m256i sign = _mm256_slli_epi32(_mm256_and_si256(b, _mm256_set1_epi32(0x80)), 24);
    const __m256i e = _mm256_srli_epi32(_mm256_and_si256(b, _mm256_set1_epi32(0x78)), 3);
    const __m256i m = _mm256_and_si256(b, _mm256_set1_epi32(7));
    const __m256i norm = _mm256_or_si256(sign,
        _mm256_or_si256(_mm256_slli_epi32(_mm256_add_epi32(e, _mm256_set1_epi32(120)), 23),
                        _mm256_slli_epi32(m, 20)));
    const __m256 mf = _mm256_cvtepi32_ps(m);
    const __m256i sub = _mm256_or_si256(
        _mm256_castps_si256(_mm256_mul_ps(mf, _mm256_set1_ps(1.0f / 512.0f))), sign);
    const __m256i is_sub = _mm256_cmpeq_epi32(e, _mm256_setzero_si256());
    __m256i bits = _mm256_blendv_epi8(norm, sub, is_sub);
    const __m256i mag = _mm256_and_si256(b, _mm256_set1_epi32(0x7f));
    const __m256i nan = _mm256_cmpeq_epi32(mag, _mm256_set1_epi32(0x7f));
    bits = _mm256_blendv_epi8(bits, sign, nan);
    return _mm256_castsi256_ps(bits);
}

inline void nvfp4_row_dots_avx2(const uint8_t* row, int n, const float* const* act, int m, float* out) noexcept {
    constexpr int kMaxT = 8;
    const int nb = n / 64;
    __m256 acc[kMaxT];
    for (int t = 0; t < m; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * 36;
        const uint8_t* qs = blk + 4;
        for (int sb = 0; sb < 4; ++sb) {
            __m256 vw0, vw1;
            fp4_quant16_avx2(qs + sb * 8, fp32_act_detail::nvfp4_scale_host(blk[sb]), vw0, vw1);
            const int off = b * 64 + sb * 16;
            for (int t = 0; t < m; ++t) {
                const float* xp = act[t] + off;
                acc[t] = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(xp), acc[t]);
                acc[t] = _mm256_fmadd_ps(vw1, _mm256_loadu_ps(xp + 8), acc[t]);
            }
        }
    }
    for (int t = 0; t < m; ++t) out[t] = hsum256(acc[t]);
}

// Gate and up share the same activation; accumulate both in one pass so the activation
// loads are reused while keeping each row's exact FMA order.
inline void nvfp4_gu_row_dots_avx2(const uint8_t* grow, const uint8_t* urow, int n,
                                   const float* const* act, int m, float* gov, float* uov) noexcept {
    constexpr int kMaxT = 8;
    const int nb = n / 64;
    __m256 ga[kMaxT], ua[kMaxT];
    for (int t = 0; t < m; ++t) { ga[t] = _mm256_setzero_ps(); ua[t] = _mm256_setzero_ps(); }
    for (int b = 0; b < nb; ++b) {
        const uint8_t* gb = grow + (size_t) b * 36;
        const uint8_t* ub = urow + (size_t) b * 36;
        const uint8_t* gq = gb + 4;
        const uint8_t* uq = ub + 4;
        for (int sb = 0; sb < 4; ++sb) {
            __m256 wg0, wg1, wu0, wu1;
            fp4_quant16_avx2(gq + sb * 8, fp32_act_detail::nvfp4_scale_host(gb[sb]), wg0, wg1);
            fp4_quant16_avx2(uq + sb * 8, fp32_act_detail::nvfp4_scale_host(ub[sb]), wu0, wu1);
            const int off = b * 64 + sb * 16;
            for (int t = 0; t < m; ++t) {
                const float* xp = act[t] + off;
                const __m256 xl = _mm256_loadu_ps(xp);
                const __m256 xh = _mm256_loadu_ps(xp + 8);
                ga[t] = _mm256_fmadd_ps(wg0, xl, ga[t]);
                ga[t] = _mm256_fmadd_ps(wg1, xh, ga[t]);
                ua[t] = _mm256_fmadd_ps(wu0, xl, ua[t]);
                ua[t] = _mm256_fmadd_ps(wu1, xh, ua[t]);
            }
        }
    }
    for (int t = 0; t < m; ++t) { gov[t] = hsum256(ga[t]); uov[t] = hsum256(ua[t]); }
}

inline void fp8_b128_row_dots_avx2(const uint8_t* row, int n, const float* const* act, int m, float* out) noexcept {
    constexpr int kMaxT = 8;
    const int nb = n / 128;
    __m256 acc[kMaxT];
    for (int t = 0; t < m; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * 132;
        float d = 0.0f;
        std::memcpy(&d, blk, 4);
        const __m256 vd = _mm256_set1_ps(d);
        const uint8_t* qs = blk + 4;
        for (int g = 0; g < 16; ++g) {
            const __m256 vw = _mm256_mul_ps(e4m3x8_to_ps_avx2(qs + g * 8), vd);
            const int off = b * 128 + g * 8;
            for (int t = 0; t < m; ++t) acc[t] = _mm256_fmadd_ps(vw, _mm256_loadu_ps(act[t] + off), acc[t]);
        }
    }
    for (int t = 0; t < m; ++t) out[t] = hsum256(acc[t]);
}

inline void fp8_b128_gu_row_dots_avx2(const uint8_t* grow, const uint8_t* urow, int n,
                                      const float* const* act, int m, float* gov, float* uov) noexcept {
    constexpr int kMaxT = 8;
    const int nb = n / 128;
    __m256 ga[kMaxT], ua[kMaxT];
    for (int t = 0; t < m; ++t) { ga[t] = _mm256_setzero_ps(); ua[t] = _mm256_setzero_ps(); }
    for (int b = 0; b < nb; ++b) {
        const uint8_t* gb = grow + (size_t) b * 132;
        const uint8_t* ub = urow + (size_t) b * 132;
        float gd = 0.0f, ud = 0.0f;
        std::memcpy(&gd, gb, 4);
        std::memcpy(&ud, ub, 4);
        const __m256 vgd = _mm256_set1_ps(gd), vud = _mm256_set1_ps(ud);
        for (int g = 0; g < 16; ++g) {
            const __m256 wg = _mm256_mul_ps(e4m3x8_to_ps_avx2(gb + 4 + g * 8), vgd);
            const __m256 wu = _mm256_mul_ps(e4m3x8_to_ps_avx2(ub + 4 + g * 8), vud);
            const int off = b * 128 + g * 8;
            for (int t = 0; t < m; ++t) {
                const __m256 x = _mm256_loadu_ps(act[t] + off);
                ga[t] = _mm256_fmadd_ps(wg, x, ga[t]);
                ua[t] = _mm256_fmadd_ps(wu, x, ua[t]);
            }
        }
    }
    for (int t = 0; t < m; ++t) { gov[t] = hsum256(ga[t]); uov[t] = hsum256(ua[t]); }
}

inline __m256 bf16x8_to_ps_avx2(const uint8_t* p) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
}

inline void bf16_row_dots_avx2(const uint8_t* row, int n, const float* const* act, int m, float* out) noexcept {
    constexpr int kMaxT = 8;
    __m256 acc[kMaxT];
    for (int t = 0; t < m; ++t) acc[t] = _mm256_setzero_ps();
    for (int j = 0; j < n; j += 8) {
        const __m256 vw = bf16x8_to_ps_avx2(row + (size_t) j * 2u);
        for (int t = 0; t < m; ++t) acc[t] = _mm256_fmadd_ps(vw, _mm256_loadu_ps(act[t] + j), acc[t]);
    }
    for (int t = 0; t < m; ++t) out[t] = hsum256(acc[t]);
}

inline void bf16_gu_row_dots_avx2(const uint8_t* grow, const uint8_t* urow, int n,
                                  const float* const* act, int m, float* gov, float* uov) noexcept {
    constexpr int kMaxT = 8;
    __m256 ga[kMaxT], ua[kMaxT];
    for (int t = 0; t < m; ++t) { ga[t] = _mm256_setzero_ps(); ua[t] = _mm256_setzero_ps(); }
    for (int j = 0; j < n; j += 8) {
        const __m256 wg = bf16x8_to_ps_avx2(grow + (size_t) j * 2u);
        const __m256 wu = bf16x8_to_ps_avx2(urow + (size_t) j * 2u);
        for (int t = 0; t < m; ++t) {
            const __m256 x = _mm256_loadu_ps(act[t] + j);
            ga[t] = _mm256_fmadd_ps(wg, x, ga[t]);
            ua[t] = _mm256_fmadd_ps(wu, x, ua[t]);
        }
    }
    for (int t = 0; t < m; ++t) { gov[t] = hsum256(ga[t]); uov[t] = hsum256(ua[t]); }
}
#endif

}  // namespace

void fp32_nvfp4_gu_rows_avx2(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                             const SwiGlu& glu, const float* const* act, int nt, float* const* ff, int r0, int r1) {
#if !defined(__aarch64__)
    constexpr int kTok = 8;
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        float gv[kTok], uv[kTok];
        for (int r = r0; r < r1; ++r) {
            nvfp4_gu_row_dots_avx2(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row,
                                   n, act + t0, m, gv, uv);
            for (int t = 0; t < m; ++t) ff[t0 + t][r] = swiglu(glu, gv[t] * sg, uv[t] * su);
        }
    }
#else
    (void) blob; (void) gu_row; (void) up_off; (void) n; (void) sg; (void) su;
    (void) glu; (void) act; (void) nt; (void) ff; (void) r0; (void) r1;
#endif
}

void fp32_nvfp4_down_rows_avx2(const uint8_t* w, size_t row_bytes, int n, float sd, const float* const* act, int nt,
                               float* const* out, int r0, int r1) {
#if !defined(__aarch64__)
    constexpr int kTok = 8;
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        float dv[kTok];
        for (int r = r0; r < r1; ++r) {
            nvfp4_row_dots_avx2(w + (size_t) r * row_bytes, n, act + t0, m, dv);
            for (int t = 0; t < m; ++t) out[t0 + t][r] = dv[t] * sd;
        }
    }
#else
    (void) w; (void) row_bytes; (void) n; (void) sd; (void) act; (void) nt; (void) out; (void) r0; (void) r1;
#endif
}

void fp32_fp8_b128_gu_rows_avx2(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                const float* const* act, int nt, float* const* ff, int r0, int r1) {
#if !defined(__aarch64__)
    constexpr int kTok = 8;
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        float gv[kTok], uv[kTok];
        for (int r = r0; r < r1; ++r) {
            fp8_b128_gu_row_dots_avx2(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row,
                                      n, act + t0, m, gv, uv);
            for (int t = 0; t < m; ++t) ff[t0 + t][r] = swiglu(glu, gv[t], uv[t]);
        }
    }
#else
    (void) blob; (void) gu_row; (void) up_off; (void) n; (void) glu; (void) act; (void) nt; (void) ff; (void) r0; (void) r1;
#endif
}

void fp32_fp8_b128_down_rows_avx2(const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt,
                                  float* const* out, int r0, int r1) {
#if !defined(__aarch64__)
    constexpr int kTok = 8;
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        float dv[kTok];
        for (int r = r0; r < r1; ++r) {
            fp8_b128_row_dots_avx2(w + (size_t) r * row_bytes, n, act + t0, m, dv);
            for (int t = 0; t < m; ++t) out[t0 + t][r] = dv[t];
        }
    }
#else
    (void) w; (void) row_bytes; (void) n; (void) act; (void) nt; (void) out; (void) r0; (void) r1;
#endif
}

void fp32_bf16_gu_rows_avx2(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                            const float* const* act, int nt, float* const* ff, int r0, int r1) {
#if !defined(__aarch64__)
    constexpr int kTok = 8;
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        float gv[kTok], uv[kTok];
        for (int r = r0; r < r1; ++r) {
            bf16_gu_row_dots_avx2(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row,
                                  n, act + t0, m, gv, uv);
            for (int t = 0; t < m; ++t) ff[t0 + t][r] = swiglu(glu, gv[t], uv[t]);
        }
    }
#else
    (void) blob; (void) gu_row; (void) up_off; (void) n; (void) glu; (void) act; (void) nt; (void) ff; (void) r0; (void) r1;
#endif
}

inline float ue8m0_to_f32_avx2(uint8_t e) noexcept {
    if (e == 0xFFu) return 0.0f;
    if (e == 0u) return std::ldexp(1.0f, -127);
    const uint32_t bits = (uint32_t) e << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline void mxfp8_row_dots_avx2(const uint8_t* row, int n, const float* const* act, int m, float* out) noexcept {
    constexpr int kMaxT = 8;
    const int nb = n / 128;
    __m256 acc[kMaxT];
    for (int t = 0; t < m; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * 132;
        const uint8_t* qs = blk + 4;
        for (int sb = 0; sb < 4; ++sb) {
            const __m256 vd = _mm256_set1_ps(ue8m0_to_f32_avx2(blk[sb]));
            for (int j = 0; j < 4; ++j) {
                const int g = sb * 4 + j;
                const __m256 vw = _mm256_mul_ps(e4m3x8_to_ps_avx2(qs + g * 8), vd);
                const int off = b * 128 + g * 8;
                for (int t = 0; t < m; ++t) acc[t] = _mm256_fmadd_ps(vw, _mm256_loadu_ps(act[t] + off), acc[t]);
            }
        }
    }
    for (int t = 0; t < m; ++t) out[t] = hsum256(acc[t]);
}

inline void mxfp8_gu_row_dots_avx2(const uint8_t* grow, const uint8_t* urow, int n,
                                   const float* const* act, int m, float* gov, float* uov) noexcept {
    constexpr int kMaxT = 8;
    const int nb = n / 128;
    __m256 ga[kMaxT], ua[kMaxT];
    for (int t = 0; t < m; ++t) { ga[t] = _mm256_setzero_ps(); ua[t] = _mm256_setzero_ps(); }
    for (int b = 0; b < nb; ++b) {
        const uint8_t* gb = grow + (size_t) b * 132;
        const uint8_t* ub = urow + (size_t) b * 132;
        for (int sb = 0; sb < 4; ++sb) {
            const __m256 vgd = _mm256_set1_ps(ue8m0_to_f32_avx2(gb[sb]));
            const __m256 vud = _mm256_set1_ps(ue8m0_to_f32_avx2(ub[sb]));
            for (int j = 0; j < 4; ++j) {
                const int g = sb * 4 + j;
                const __m256 wg = _mm256_mul_ps(e4m3x8_to_ps_avx2(gb + 4 + g * 8), vgd);
                const __m256 wu = _mm256_mul_ps(e4m3x8_to_ps_avx2(ub + 4 + g * 8), vud);
                const int off = b * 128 + g * 8;
                for (int t = 0; t < m; ++t) {
                    const __m256 x = _mm256_loadu_ps(act[t] + off);
                    ga[t] = _mm256_fmadd_ps(wg, x, ga[t]);
                    ua[t] = _mm256_fmadd_ps(wu, x, ua[t]);
                }
            }
        }
    }
    for (int t = 0; t < m; ++t) { gov[t] = hsum256(ga[t]); uov[t] = hsum256(ua[t]); }
}

void fp32_mxfp8_gu_rows_avx2(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                             const float* const* act, int nt, float* const* ff, int r0, int r1) {
#if !defined(__aarch64__)
    constexpr int kTok = 8;
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        float gv[kTok], uv[kTok];
        for (int r = r0; r < r1; ++r) {
            mxfp8_gu_row_dots_avx2(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row,
                                   n, act + t0, m, gv, uv);
            for (int t = 0; t < m; ++t) ff[t0 + t][r] = swiglu(glu, gv[t], uv[t]);
        }
    }
#else
    (void) blob; (void) gu_row; (void) up_off; (void) n; (void) glu; (void) act; (void) nt; (void) ff; (void) r0; (void) r1;
#endif
}

void fp32_mxfp8_down_rows_avx2(const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt,
                               float* const* out, int r0, int r1) {
#if !defined(__aarch64__)
    constexpr int kTok = 8;
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        float dv[kTok];
        for (int r = r0; r < r1; ++r) {
            mxfp8_row_dots_avx2(w + (size_t) r * row_bytes, n, act + t0, m, dv);
            for (int t = 0; t < m; ++t) out[t0 + t][r] = dv[t];
        }
    }
#else
    (void) w; (void) row_bytes; (void) n; (void) act; (void) nt; (void) out; (void) r0; (void) r1;
#endif
}

void fp32_bf16_down_rows_avx2(const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt,
                              float* const* out, int r0, int r1) {
#if !defined(__aarch64__)
    constexpr int kTok = 8;
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        float dv[kTok];
        for (int r = r0; r < r1; ++r) {
            bf16_row_dots_avx2(w + (size_t) r * row_bytes, n, act + t0, m, dv);
            for (int t = 0; t < m; ++t) out[t0 + t][r] = dv[t];
        }
    }
#else
    (void) w; (void) row_bytes; (void) n; (void) act; (void) nt; (void) out; (void) r0; (void) r1;
#endif
}

}  // namespace moengine::kernels::cpu
