// src/kernels/cpu/fp32_act_avx512.cpp - AVX-512F direct FP32-activation expert kernels for NVFP4 (40) & FP8_B128 (47).
#include "moengine/kernels/cpu/fp32_act_cpu.hpp"
#include "fp32_act_common.hpp"

#include <cstring>

#if !defined(__aarch64__)
#include <immintrin.h>
#endif

namespace moengine::kernels::cpu {
namespace {

#if !defined(__aarch64__)
alignas(64) constexpr float kFp4Lut[16] = {
    0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
};

// Decode eight packed nibble bytes into sixteen FP32 weights scaled by d:
// low nibbles go to lanes 0..7 and high nibbles to lanes 8..15, matching
// the row dot's lane order and FMA accumulation.
inline __m512 fp4_quant16_avx512(const uint8_t* q8, float d) noexcept {
    const __m512 lut = _mm512_load_ps(kFp4Lut);
    const __m128i qb = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q8));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(qb, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(qb, 4), mask);
    const __m128i nib = _mm_or_si128(lo, _mm_slli_si128(hi, 8));
    const __m512i idx = _mm512_cvtepu8_epi32(nib);
    const __m512 w = _mm512_permutexvar_ps(idx, lut);
    return _mm512_mul_ps(w, _mm512_set1_ps(d));
}
#endif

inline const float* e4m3_lut() noexcept {
    static const struct Table {
        float v[256];
        Table() {
            for (int i = 0; i < 256; ++i) {
                const int s = (i >> 7) & 1;
                const int e = (i >> 3) & 15;
                const int m = i & 7;
                float val = 0.0f;
                if (e == 15 && m == 7) val = 0.0f;
                else if (e == 0) val = (float) m * (1.0f / 512.0f);
                else {
                    const uint32_t bits = ((uint32_t) (e + 120) << 23) | ((uint32_t) m << 20);
                    std::memcpy(&val, &bits, 4);
                }
                v[i] = s ? -val : val;
            }
        }
    } kTab;
    return kTab.v;
}

#if !defined(__aarch64__)
inline void nvfp4_row_dots_avx512(const uint8_t* row, int n, const float* const* act, int m, float* out) noexcept {
    constexpr int kMaxT = 8;
    const int nb = n / 64;
    __m512 acc[kMaxT];
    for (int t = 0; t < m; ++t) acc[t] = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * 36;
        const uint8_t* qs = blk + 4;
        for (int sb = 0; sb < 4; ++sb) {
            const __m512 vw = fp4_quant16_avx512(qs + sb * 8, fp32_act_detail::nvfp4_scale_host(blk[sb]));
            const int off = b * 64 + sb * 16;
            for (int t = 0; t < m; ++t) acc[t] = _mm512_fmadd_ps(vw, _mm512_loadu_ps(act[t] + off), acc[t]);
        }
    }
    for (int t = 0; t < m; ++t) out[t] = _mm512_reduce_add_ps(acc[t]);
}

// Gate and up share the same activation; accumulate both in one pass over the
// activation blocks so the activation load is reused instead of loaded twice.
inline void nvfp4_gu_row_dots_avx512(const uint8_t* grow, const uint8_t* urow, int n,
                                     const float* const* act, int m, float* gov, float* uov) noexcept {
    constexpr int kMaxT = 8;
    const int nb = n / 64;
    __m512 ga[kMaxT], ua[kMaxT];
    for (int t = 0; t < m; ++t) { ga[t] = _mm512_setzero_ps(); ua[t] = _mm512_setzero_ps(); }
    for (int b = 0; b < nb; ++b) {
        const uint8_t* gb = grow + (size_t) b * 36;
        const uint8_t* ub = urow + (size_t) b * 36;
        const uint8_t* gq = gb + 4;
        const uint8_t* uq = ub + 4;
        for (int sb = 0; sb < 4; ++sb) {
            const __m512 vg = fp4_quant16_avx512(gq + sb * 8, fp32_act_detail::nvfp4_scale_host(gb[sb]));
            const __m512 vu = fp4_quant16_avx512(uq + sb * 8, fp32_act_detail::nvfp4_scale_host(ub[sb]));
            const int off = b * 64 + sb * 16;
            for (int t = 0; t < m; ++t) {
                const __m512 x = _mm512_loadu_ps(act[t] + off);
                ga[t] = _mm512_fmadd_ps(vg, x, ga[t]);
                ua[t] = _mm512_fmadd_ps(vu, x, ua[t]);
            }
        }
    }
    for (int t = 0; t < m; ++t) { gov[t] = _mm512_reduce_add_ps(ga[t]); uov[t] = _mm512_reduce_add_ps(ua[t]); }
}

inline void fp8_b128_row_dots_avx512(const uint8_t* row, int n, const float* const* act, int m, float* out) noexcept {
    constexpr int kMaxT = 8;
    const float* lut = e4m3_lut();
    const int nb = n / 128;
    __m512 acc[kMaxT];
    for (int t = 0; t < m; ++t) acc[t] = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * 132;
        float d = 0.0f;
        std::memcpy(&d, blk, 4);
        const __m512 vd = _mm512_set1_ps(d);
        const uint8_t* qs = blk + 4;
        for (int g = 0; g < 8; ++g) {
            const uint8_t* q = qs + g * 16;
            alignas(64) float w[16];
            for (int j = 0; j < 16; ++j) w[j] = lut[q[j]];
            const __m512 vw = _mm512_mul_ps(_mm512_load_ps(w), vd);
            const int off = b * 128 + g * 16;
            for (int t = 0; t < m; ++t) acc[t] = _mm512_fmadd_ps(vw, _mm512_loadu_ps(act[t] + off), acc[t]);
        }
    }
    for (int t = 0; t < m; ++t) out[t] = _mm512_reduce_add_ps(acc[t]);
}
#endif

}  // namespace

void fp32_nvfp4_gu_rows_avx512(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                               const SwiGlu& glu, const float* const* act, int nt, float* const* ff, int r0, int r1) {
#if !defined(__aarch64__)
    constexpr int kTok = 8;
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        float gv[kTok], uv[kTok];
        for (int r = r0; r < r1; ++r) {
            nvfp4_gu_row_dots_avx512(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row,
                                     n, act + t0, m, gv, uv);
            for (int t = 0; t < m; ++t) ff[t0 + t][r] = swiglu(glu, gv[t] * sg, uv[t] * su);
        }
    }
#else
    (void) blob; (void) gu_row; (void) up_off; (void) n; (void) sg; (void) su;
    (void) glu; (void) act; (void) nt; (void) ff; (void) r0; (void) r1;
#endif
}

void fp32_nvfp4_down_rows_avx512(const uint8_t* w, size_t row_bytes, int n, float sd, const float* const* act, int nt,
                                 float* const* out, int r0, int r1) {
#if !defined(__aarch64__)
    constexpr int kTok = 8;
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        float dv[kTok];
        for (int r = r0; r < r1; ++r) {
            nvfp4_row_dots_avx512(w + (size_t) r * row_bytes, n, act + t0, m, dv);
            for (int t = 0; t < m; ++t) out[t0 + t][r] = dv[t] * sd;
        }
    }
#else
    (void) w; (void) row_bytes; (void) n; (void) sd; (void) act; (void) nt; (void) out; (void) r0; (void) r1;
#endif
}

void fp32_fp8_b128_gu_rows_avx512(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                  const float* const* act, int nt, float* const* ff, int r0, int r1) {
#if !defined(__aarch64__)
    constexpr int kTok = 8;
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        float gv[kTok], uv[kTok];
        for (int r = r0; r < r1; ++r) {
            fp8_b128_row_dots_avx512(blob + (size_t) r * gu_row, n, act + t0, m, gv);
            fp8_b128_row_dots_avx512(blob + up_off + (size_t) r * gu_row, n, act + t0, m, uv);
            for (int t = 0; t < m; ++t) ff[t0 + t][r] = swiglu(glu, gv[t], uv[t]);
        }
    }
#else
    (void) blob; (void) gu_row; (void) up_off; (void) n; (void) glu; (void) act; (void) nt; (void) ff; (void) r0; (void) r1;
#endif
}

void fp32_fp8_b128_down_rows_avx512(const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt,
                                    float* const* out, int r0, int r1) {
#if !defined(__aarch64__)
    constexpr int kTok = 8;
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        float dv[kTok];
        for (int r = r0; r < r1; ++r) {
            fp8_b128_row_dots_avx512(w + (size_t) r * row_bytes, n, act + t0, m, dv);
            for (int t = 0; t < m; ++t) out[t0 + t][r] = dv[t];
        }
    }
#else
    (void) w; (void) row_bytes; (void) n; (void) act; (void) nt; (void) out; (void) r0; (void) r1;
#endif
}

}  // namespace moengine::kernels::cpu
