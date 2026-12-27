// src/kernels/cpu/fp32_act_avx2.cpp - AVX2+FMA direct FP32-activation expert kernels for NVFP4 (40) & FP8_B128 (47).
#include "moengine/kernels/cpu/fp32_act_cpu.hpp"

#include <cstring>

#if !defined(__aarch64__)
#include <immintrin.h>
#endif

namespace moengine::kernels::cpu {
namespace {

constexpr float kFp4Lut[16] = {
    0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
};

inline float nvfp4_scale_host(uint8_t x) noexcept {
    const uint32_t v = x & 0x7Fu;
    if (v == 0x7Fu) return 0.0f;
    const uint32_t e = v >> 3, m = v & 7u;
    if (e == 0u) return (float) m * (1.0f / 1024.0f);
    const uint32_t bits = ((e + 119u) << 23) | (m << 20);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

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
inline float hsum256(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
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
            const float d = nvfp4_scale_host(blk[sb]);
            const uint8_t* q = qs + sb * 8;
            alignas(32) float wlo[8], whi[8];
            for (int j = 0; j < 8; ++j) {
                wlo[j] = kFp4Lut[q[j] & 0xFu] * d;
                whi[j] = kFp4Lut[q[j] >> 4] * d;
            }
            const __m256 vw0 = _mm256_load_ps(wlo);
            const __m256 vw1 = _mm256_load_ps(whi);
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

inline void fp8_b128_row_dots_avx2(const uint8_t* row, int n, const float* const* act, int m, float* out) noexcept {
    constexpr int kMaxT = 8;
    const float* lut = e4m3_lut();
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
            const uint8_t* q = qs + g * 8;
            const __m256 vw = _mm256_mul_ps(
                _mm256_setr_ps(lut[q[0]], lut[q[1]], lut[q[2]], lut[q[3]], lut[q[4]], lut[q[5]], lut[q[6]], lut[q[7]]),
                vd);
            const int off = b * 128 + g * 8;
            for (int t = 0; t < m; ++t) acc[t] = _mm256_fmadd_ps(vw, _mm256_loadu_ps(act[t] + off), acc[t]);
        }
    }
    for (int t = 0; t < m; ++t) out[t] = hsum256(acc[t]);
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
            nvfp4_row_dots_avx2(blob + (size_t) r * gu_row, n, act + t0, m, gv);
            nvfp4_row_dots_avx2(blob + up_off + (size_t) r * gu_row, n, act + t0, m, uv);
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
            fp8_b128_row_dots_avx2(blob + (size_t) r * gu_row, n, act + t0, m, gv);
            fp8_b128_row_dots_avx2(blob + up_off + (size_t) r * gu_row, n, act + t0, m, uv);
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

}  // namespace moengine::kernels::cpu
