// src/kernels/cpu/fp32_act_avx512.cpp - AVX-512 direct FP32-activation expert kernels for NVFP4 (40),
// MXFP8 (46), FP8_B128 (47), and BF16 (30).  Compiled for the AVX-512 F/BW/VL/DQ/VNNI/VBMI ISA the engine
// gates on; AVX2 and NEON backends remain in fp32_act_avx2.cpp / fp32_act_neon.cpp.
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

// Two adjacent 16-value NVFP4 sub-blocks (16 packed code bytes) decoded into two 16-lane FP32 weight
// vectors.  One 16-byte load and one nibble split replaces two 8-byte decodes; lane order and scale multiply
// match fp4_quant16_avx512 exactly.
inline void fp4_quant32_avx512(const uint8_t* q16, float d0, float d1, __m512& w0, __m512& w1) noexcept {
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q16));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(q, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
    const __m128i n0 = _mm_unpacklo_epi64(lo, hi);
    const __m128i n1 = _mm_unpackhi_epi64(lo, hi);
    const __m512 lut = _mm512_load_ps(kFp4Lut);
    w0 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(n0), lut), _mm512_set1_ps(d0));
    w1 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(n1), lut), _mm512_set1_ps(d1));
}

// Decode E4M3FN bytes to FP32: normal = sign | ((e + 120) << 23) | (m << 20),
// subnormal = sign | (m * 2^-9), NaN (e=15,m=7) = signed zero (0x7F -> +0, 0xFF -> -0);
// matches the scalar E4M3 LUT.
inline __m512 e4m3x16_to_ps_avx512(const __m128i qb) noexcept {
    const __m512i b = _mm512_cvtepu8_epi32(qb);
    const __m512i sign = _mm512_slli_epi32(_mm512_and_si512(b, _mm512_set1_epi32(0x80)), 24);
    const __m512i e = _mm512_srli_epi32(_mm512_and_si512(b, _mm512_set1_epi32(0x78)), 3);
    const __m512i m = _mm512_and_si512(b, _mm512_set1_epi32(7));
    const __m512i norm = _mm512_or_si512(sign,
        _mm512_or_si512(_mm512_slli_epi32(_mm512_add_epi32(e, _mm512_set1_epi32(120)), 23),
                        _mm512_slli_epi32(m, 20)));
    const __m512 mf = _mm512_cvtepi32_ps(m);
    const __m512i sub = _mm512_or_si512(
        _mm512_castps_si512(_mm512_mul_ps(mf, _mm512_set1_ps(1.0f / 512.0f))), sign);
    __m512i bits = _mm512_mask_mov_epi32(norm, _mm512_cmpeq_epi32_mask(e, _mm512_setzero_si512()), sub);
    const __mmask16 nan = _mm512_cmpeq_epi32_mask(_mm512_and_si512(b, _mm512_set1_epi32(0x7f)),
                                                 _mm512_set1_epi32(0x7f));
    bits = _mm512_mask_mov_epi32(bits, nan, sign);
    return _mm512_castsi512_ps(bits);
}

inline float ue8m0_to_f32_avx512(uint8_t e) noexcept {
    if (e == 0xFFu) return 0.0f;
    if (e == 0u) return std::ldexp(1.0f, -127);
    const uint32_t bits = (uint32_t) e << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// E4M3 bytes -> exact FP32 weights, 32 values at once through the compact BF16 layout:
//   normal: sign | ((exp + 120) << 7) | (mant << 4) in BF16, then << 16 to FP32
//   subnormal (exp == 0): m * 2^-9 from an 8-entry table
//   NaN (0x7F): signed zero, as the E4M3 table defines.
// Both the output FP32 bits and the subsequent multiply by `vd` are identical to e4m3x16_to_ps_avx512.
inline void e4m3x32_to_ps_avx512(const uint8_t* p, const __m512 vd, __m512& lo, __m512& hi) noexcept {
    // Magnitude 0..127 -> FP16 bits, split into low/high byte tables for two VPERMI2B lookups.
    alignas(64) static constexpr uint8_t kLo[128] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80,
        0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80,
        0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80,
        0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80,
        0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80,
        0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80,
        0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80,
        0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x00};
    alignas(64) static constexpr uint8_t kHi[128] = {
        0x00, 0x18, 0x1c, 0x1e, 0x20, 0x21, 0x22, 0x23, 0x24, 0x24, 0x25, 0x25, 0x26, 0x26, 0x27, 0x27,
        0x28, 0x28, 0x29, 0x29, 0x2a, 0x2a, 0x2b, 0x2b, 0x2c, 0x2c, 0x2d, 0x2d, 0x2e, 0x2e, 0x2f, 0x2f,
        0x30, 0x30, 0x31, 0x31, 0x32, 0x32, 0x33, 0x33, 0x34, 0x34, 0x35, 0x35, 0x36, 0x36, 0x37, 0x37,
        0x38, 0x38, 0x39, 0x39, 0x3a, 0x3a, 0x3b, 0x3b, 0x3c, 0x3c, 0x3d, 0x3d, 0x3e, 0x3e, 0x3f, 0x3f,
        0x40, 0x40, 0x41, 0x41, 0x42, 0x42, 0x43, 0x43, 0x44, 0x44, 0x45, 0x45, 0x46, 0x46, 0x47, 0x47,
        0x48, 0x48, 0x49, 0x49, 0x4a, 0x4a, 0x4b, 0x4b, 0x4c, 0x4c, 0x4d, 0x4d, 0x4e, 0x4e, 0x4f, 0x4f,
        0x50, 0x50, 0x51, 0x51, 0x52, 0x52, 0x53, 0x53, 0x54, 0x54, 0x55, 0x55, 0x56, 0x56, 0x57, 0x57,
        0x58, 0x58, 0x59, 0x59, 0x5a, 0x5a, 0x5b, 0x5b, 0x5c, 0x5c, 0x5d, 0x5d, 0x5e, 0x5e, 0x5f, 0x00};
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m512i b = _mm512_cvtepu8_epi16(q);
    const __m512i idx = _mm512_mullo_epi16(b, _mm512_set1_epi16(257));
    const __m512i t0 = _mm512_load_si512(kLo);
    const __m512i t1 = _mm512_load_si512(kLo + 64);
    const __m512i t2 = _mm512_load_si512(kHi);
    const __m512i t3 = _mm512_load_si512(kHi + 64);
    const __m512i pl = _mm512_permutex2var_epi8(t0, idx, t1);
    const __m512i ph = _mm512_permutex2var_epi8(t2, idx, t3);
    __m512i h = _mm512_mask_mov_epi8(pl, (__mmask64) 0xAAAAAAAAAAAAAAAAull, ph);
    const __m512i sign = _mm512_slli_epi16(_mm512_and_si512(b, _mm512_set1_epi16(0x80)), 8);
    h = _mm512_or_si512(h, sign);
    lo = _mm512_mul_ps(_mm512_cvtph_ps(_mm512_castsi512_si256(h)), vd);
    hi = _mm512_mul_ps(_mm512_cvtph_ps(_mm512_extracti64x4_epi64(h, 1)), vd);
}


template<int M>
inline void fp8_b128_gu_row_dots_avx512(const uint8_t* grow, const uint8_t* urow, int n,
                                        const float* const* act, float* gov, float* uov) noexcept {
    const int nb = n / 128;
    __m512 ga[M], ua[M];
    for (int t = 0; t < M; ++t) { ga[t] = _mm512_setzero_ps(); ua[t] = _mm512_setzero_ps(); }
    for (int b = 0; b < nb; ++b) {
        const uint8_t* gb = grow + (size_t) b * 132;
        const uint8_t* ub = urow + (size_t) b * 132;
        float gd = 0.0f, ud = 0.0f;
        std::memcpy(&gd, gb, 4);
        std::memcpy(&ud, ub, 4);
        const __m512 vgd = _mm512_set1_ps(gd), vud = _mm512_set1_ps(ud);
        for (int sb = 0; sb < 4; ++sb) {
            __m512 gwl, gwh, uwl, uwh;
            e4m3x32_to_ps_avx512(gb + 4 + sb * 32, vgd, gwl, gwh);
            e4m3x32_to_ps_avx512(ub + 4 + sb * 32, vud, uwl, uwh);
            const int off = b * 128 + sb * 32;
            for (int t = 0; t < M; ++t) {
                const __m512 xl = _mm512_loadu_ps(act[t] + off);
                ga[t] = _mm512_fmadd_ps(gwl, xl, ga[t]);
                ua[t] = _mm512_fmadd_ps(uwl, xl, ua[t]);
                const __m512 xh = _mm512_loadu_ps(act[t] + off + 16);
                ga[t] = _mm512_fmadd_ps(gwh, xh, ga[t]);
                ua[t] = _mm512_fmadd_ps(uwh, xh, ua[t]);
            }
        }
    }
    for (int t = 0; t < M; ++t) { gov[t] = _mm512_reduce_add_ps(ga[t]); uov[t] = _mm512_reduce_add_ps(ua[t]); }
}

template<int M>
inline void nvfp4_row_dots_avx512(const uint8_t* row, int n, const float* const* act, float* out) noexcept {
    const int nb = n / 64;
    __m512 acc[M];
    for (int t = 0; t < M; ++t) acc[t] = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * 36;
        const uint8_t* qs = blk + 4;
        for (int sb = 0; sb < 4; sb += 2) {
            __m512 w0, w1;
            fp4_quant32_avx512(qs + sb * 8,
                               fp32_act_detail::nvfp4_scale_host(blk[sb]),
                               fp32_act_detail::nvfp4_scale_host(blk[sb + 1]), w0, w1);
            const int off = b * 64 + sb * 16;
            for (int t = 0; t < M; ++t) {
                acc[t] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(act[t] + off), acc[t]);
                acc[t] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(act[t] + off + 16), acc[t]);
            }
        }
    }
    for (int t = 0; t < M; ++t) out[t] = _mm512_reduce_add_ps(acc[t]);
}

// Gate and up share the same activation; accumulate both in one pass over the
// activation blocks so the activation load is reused instead of loaded twice.
template<int M>
inline void nvfp4_gu_row_dots_avx512(const uint8_t* grow, const uint8_t* urow, int n,
                                     const float* const* act, float* gov, float* uov) noexcept {
    const int nb = n / 64;
    __m512 ga[M], ua[M];
    for (int t = 0; t < M; ++t) { ga[t] = _mm512_setzero_ps(); ua[t] = _mm512_setzero_ps(); }
    for (int b = 0; b < nb; ++b) {
        const uint8_t* gb = grow + (size_t) b * 36;
        const uint8_t* ub = urow + (size_t) b * 36;
        const uint8_t* gq = gb + 4;
        const uint8_t* uq = ub + 4;
        for (int sb = 0; sb < 4; sb += 2) {
            __m512 g0, g1, u0, u1;
            fp4_quant32_avx512(gq + sb * 8, fp32_act_detail::nvfp4_scale_host(gb[sb]),
                               fp32_act_detail::nvfp4_scale_host(gb[sb + 1]), g0, g1);
            fp4_quant32_avx512(uq + sb * 8, fp32_act_detail::nvfp4_scale_host(ub[sb]),
                               fp32_act_detail::nvfp4_scale_host(ub[sb + 1]), u0, u1);
            const int off = b * 64 + sb * 16;
            for (int t = 0; t < M; ++t) {
                const __m512 x0 = _mm512_loadu_ps(act[t] + off);
                ga[t] = _mm512_fmadd_ps(g0, x0, ga[t]);
                ua[t] = _mm512_fmadd_ps(u0, x0, ua[t]);
                const __m512 x1 = _mm512_loadu_ps(act[t] + off + 16);
                ga[t] = _mm512_fmadd_ps(g1, x1, ga[t]);
                ua[t] = _mm512_fmadd_ps(u1, x1, ua[t]);
            }
        }
    }
    for (int t = 0; t < M; ++t) { gov[t] = _mm512_reduce_add_ps(ga[t]); uov[t] = _mm512_reduce_add_ps(ua[t]); }
}

template<int M>
inline void fp8_b128_row_dots_avx512(const uint8_t* row, int n, const float* const* act, float* out) noexcept {
    const int nb = n / 128;
    __m512 acc[M];
    for (int t = 0; t < M; ++t) acc[t] = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * 132;
        float d = 0.0f;
        std::memcpy(&d, blk, 4);
        const __m512 vd = _mm512_set1_ps(d);
        for (int sb = 0; sb < 4; ++sb) {
            __m512 wlo, whi;
            e4m3x32_to_ps_avx512(blk + 4 + sb * 32, vd, wlo, whi);
            const int off = b * 128 + sb * 32;
            for (int t = 0; t < M; ++t) {
                acc[t] = _mm512_fmadd_ps(wlo, _mm512_loadu_ps(act[t] + off), acc[t]);
                acc[t] = _mm512_fmadd_ps(whi, _mm512_loadu_ps(act[t] + off + 16), acc[t]);
            }
        }
    }
    for (int t = 0; t < M; ++t) out[t] = _mm512_reduce_add_ps(acc[t]);
}

inline __m512 bf16x16_to_ps_avx512(const uint8_t* p) noexcept {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
}

template<int M>
inline void bf16_row_dots_avx512(const uint8_t* row, int n, const float* const* act, float* out) noexcept {
    __m512 acc[M];
    for (int t = 0; t < M; ++t) acc[t] = _mm512_setzero_ps();
    for (int j = 0; j < n; j += 16) {
        const __m512 vw = bf16x16_to_ps_avx512(row + (size_t) j * 2u);
        for (int t = 0; t < M; ++t) acc[t] = _mm512_fmadd_ps(vw, _mm512_loadu_ps(act[t] + j), acc[t]);
    }
    for (int t = 0; t < M; ++t) out[t] = _mm512_reduce_add_ps(acc[t]);
}

template<int M>
inline void bf16_gu_row_dots_avx512(const uint8_t* grow, const uint8_t* urow, int n,
                                    const float* const* act, float* gov, float* uov) noexcept {
    __m512 ga[M], ua[M];
    for (int t = 0; t < M; ++t) { ga[t] = _mm512_setzero_ps(); ua[t] = _mm512_setzero_ps(); }
    for (int j = 0; j < n; j += 16) {
        const __m512 wg = bf16x16_to_ps_avx512(grow + (size_t) j * 2u);
        const __m512 wu = bf16x16_to_ps_avx512(urow + (size_t) j * 2u);
        for (int t = 0; t < M; ++t) {
            const __m512 x = _mm512_loadu_ps(act[t] + j);
            ga[t] = _mm512_fmadd_ps(wg, x, ga[t]);
            ua[t] = _mm512_fmadd_ps(wu, x, ua[t]);
        }
    }
    for (int t = 0; t < M; ++t) { gov[t] = _mm512_reduce_add_ps(ga[t]); uov[t] = _mm512_reduce_add_ps(ua[t]); }
}

#endif

}  // namespace

template<int M> inline void mxfp8_row_dots_avx512(const uint8_t* row, int n, const float* const* act, float* out) noexcept;
template<int M> inline void mxfp8_gu_row_dots_avx512(const uint8_t* grow, const uint8_t* urow, int n,
                                                     const float* const* act, float* gov, float* uov) noexcept;

template<int M>
inline void nvfp4_gu_rows_chunk(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                                const SwiGlu& glu, const float* const* act, float* const* ff, int r0, int r1) {
    float gv[M], uv[M];
    for (int r = r0; r < r1; ++r) {
        nvfp4_gu_row_dots_avx512<M>(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row, n, act, gv, uv);
        for (int t = 0; t < M; ++t) ff[t][r] = swiglu(glu, gv[t] * sg, uv[t] * su);
    }
}
template<int M>
inline void nvfp4_down_rows_chunk(const uint8_t* w, size_t row_bytes, int n, float sd, const float* const* act,
                                  float* const* out, int r0, int r1) {
    float dv[M];
    for (int r = r0; r < r1; ++r) {
        nvfp4_row_dots_avx512<M>(w + (size_t) r * row_bytes, n, act, dv);
        for (int t = 0; t < M; ++t) out[t][r] = dv[t] * sd;
    }
}

template<int M>
inline void fp8_b128_gu_rows_chunk(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                   const float* const* act, float* const* ff, int r0, int r1) {
    float gv[M], uv[M];
    for (int r = r0; r < r1; ++r) {
        fp8_b128_gu_row_dots_avx512<M>(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row, n, act, gv, uv);
        for (int t = 0; t < M; ++t) ff[t][r] = swiglu(glu, gv[t], uv[t]);
    }
}
template<int M>
inline void fp8_b128_down_rows_chunk(const uint8_t* w, size_t row_bytes, int n, const float* const* act,
                                     float* const* out, int r0, int r1) {
    float dv[M];
    for (int r = r0; r < r1; ++r) {
        fp8_b128_row_dots_avx512<M>(w + (size_t) r * row_bytes, n, act, dv);
        for (int t = 0; t < M; ++t) out[t][r] = dv[t];
    }
}
template<int M>
inline void bf16_gu_rows_chunk(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                               const float* const* act, float* const* ff, int r0, int r1) {
    float gv[M], uv[M];
    for (int r = r0; r < r1; ++r) {
        bf16_gu_row_dots_avx512<M>(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row, n, act, gv, uv);
        for (int t = 0; t < M; ++t) ff[t][r] = swiglu(glu, gv[t], uv[t]);
    }
}
template<int M>
inline void bf16_down_rows_chunk(const uint8_t* w, size_t row_bytes, int n, const float* const* act,
                                 float* const* out, int r0, int r1) {
    float dv[M];
    for (int r = r0; r < r1; ++r) {
        bf16_row_dots_avx512<M>(w + (size_t) r * row_bytes, n, act, dv);
        for (int t = 0; t < M; ++t) out[t][r] = dv[t];
    }
}
template<int M>
inline void mxfp8_gu_rows_chunk(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                const float* const* act, float* const* ff, int r0, int r1) {
    float gv[M], uv[M];
    for (int r = r0; r < r1; ++r) {
        mxfp8_gu_row_dots_avx512<M>(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row, n, act, gv, uv);
        for (int t = 0; t < M; ++t) ff[t][r] = swiglu(glu, gv[t], uv[t]);
    }
}
template<int M>
inline void mxfp8_down_rows_chunk(const uint8_t* w, size_t row_bytes, int n, const float* const* act,
                                  float* const* out, int r0, int r1) {
    float dv[M];
    for (int r = r0; r < r1; ++r) {
        mxfp8_row_dots_avx512<M>(w + (size_t) r * row_bytes, n, act, dv);
        for (int t = 0; t < M; ++t) out[t][r] = dv[t];
    }
}

void fp32_nvfp4_gu_rows_avx512(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                               const SwiGlu& glu, const float* const* act, int nt, float* const* ff, int r0, int r1) {
#if !defined(__aarch64__)
    if (nt == 1) {
        nvfp4_gu_rows_chunk<1>(blob, gu_row, up_off, n, sg, su, glu, act, ff, r0, r1);
        return;
    }
    for (int t0 = 0; t0 < nt;) {
        const int rem = nt - t0;
        const int k = rem >= 8 ? 8 : rem >= 4 ? 4 : rem >= 2 ? 2 : 1;
        switch (k) {
            case 1: nvfp4_gu_rows_chunk<1>(blob, gu_row, up_off, n, sg, su, glu, act + t0, ff + t0, r0, r1); break;
            case 2: nvfp4_gu_rows_chunk<2>(blob, gu_row, up_off, n, sg, su, glu, act + t0, ff + t0, r0, r1); break;
            case 4: nvfp4_gu_rows_chunk<4>(blob, gu_row, up_off, n, sg, su, glu, act + t0, ff + t0, r0, r1); break;
            default: nvfp4_gu_rows_chunk<8>(blob, gu_row, up_off, n, sg, su, glu, act + t0, ff + t0, r0, r1); break;
        }
        t0 += k;
    }
#else
    (void) blob; (void) gu_row; (void) up_off; (void) n; (void) sg; (void) su;
    (void) glu; (void) act; (void) nt; (void) ff; (void) r0; (void) r1;
#endif
}

void fp32_nvfp4_down_rows_avx512(const uint8_t* w, size_t row_bytes, int n, float sd, const float* const* act, int nt,
                                 float* const* out, int r0, int r1) {
#if !defined(__aarch64__)
    if (nt == 1) {
        nvfp4_down_rows_chunk<1>(w, row_bytes, n, sd, act, out, r0, r1);
        return;
    }
    for (int t0 = 0; t0 < nt;) {
        const int rem = nt - t0;
        const int k = rem >= 8 ? 8 : rem >= 4 ? 4 : rem >= 2 ? 2 : 1;
        switch (k) {
            case 1: nvfp4_down_rows_chunk<1>(w, row_bytes, n, sd, act + t0, out + t0, r0, r1); break;
            case 2: nvfp4_down_rows_chunk<2>(w, row_bytes, n, sd, act + t0, out + t0, r0, r1); break;
            case 4: nvfp4_down_rows_chunk<4>(w, row_bytes, n, sd, act + t0, out + t0, r0, r1); break;
            default: nvfp4_down_rows_chunk<8>(w, row_bytes, n, sd, act + t0, out + t0, r0, r1); break;
        }
        t0 += k;
    }
#else
    (void) w; (void) row_bytes; (void) n; (void) sd; (void) act; (void) nt; (void) out; (void) r0; (void) r1;
#endif
}

void fp32_fp8_b128_gu_rows_avx512(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                  const float* const* act, int nt, float* const* ff, int r0, int r1) {
#if !defined(__aarch64__)
    if (nt == 1) {
        fp8_b128_gu_rows_chunk<1>(blob, gu_row, up_off, n, glu, act, ff, r0, r1);
        return;
    }
    for (int t0 = 0; t0 < nt;) {
        const int rem = nt - t0;
        const int k = rem >= 8 ? 8 : rem >= 4 ? 4 : rem >= 2 ? 2 : 1;
        switch (k) {
            case 1: fp8_b128_gu_rows_chunk<1>(blob, gu_row, up_off, n, glu, act + t0, ff + t0, r0, r1); break;
            case 2: fp8_b128_gu_rows_chunk<2>(blob, gu_row, up_off, n, glu, act + t0, ff + t0, r0, r1); break;
            case 4: fp8_b128_gu_rows_chunk<4>(blob, gu_row, up_off, n, glu, act + t0, ff + t0, r0, r1); break;
            default: fp8_b128_gu_rows_chunk<8>(blob, gu_row, up_off, n, glu, act + t0, ff + t0, r0, r1); break;
        }
        t0 += k;
    }
#else
    (void) blob; (void) gu_row; (void) up_off; (void) n; (void) glu; (void) act; (void) nt; (void) ff; (void) r0; (void) r1;
#endif
}

void fp32_fp8_b128_down_rows_avx512(const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt,
                                    float* const* out, int r0, int r1) {
#if !defined(__aarch64__)
    if (nt == 1) {
        fp8_b128_down_rows_chunk<1>(w, row_bytes, n, act, out, r0, r1);
        return;
    }
    for (int t0 = 0; t0 < nt;) {
        const int rem = nt - t0;
        const int k = rem >= 8 ? 8 : rem >= 4 ? 4 : rem >= 2 ? 2 : 1;
        switch (k) {
            case 1: fp8_b128_down_rows_chunk<1>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 2: fp8_b128_down_rows_chunk<2>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 4: fp8_b128_down_rows_chunk<4>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            default: fp8_b128_down_rows_chunk<8>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
        }
        t0 += k;
    }
#else
    (void) w; (void) row_bytes; (void) n; (void) act; (void) nt; (void) out; (void) r0; (void) r1;
#endif
}

void fp32_bf16_gu_rows_avx512(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                              const float* const* act, int nt, float* const* ff, int r0, int r1) {
#if !defined(__aarch64__)
    if (nt == 1) {
        bf16_gu_rows_chunk<1>(blob, gu_row, up_off, n, glu, act, ff, r0, r1);
        return;
    }
    for (int t0 = 0; t0 < nt;) {
        const int rem = nt - t0;
        const int k = rem >= 8 ? 8 : rem >= 4 ? 4 : rem >= 2 ? 2 : 1;
        switch (k) {
            case 1: bf16_gu_rows_chunk<1>(blob, gu_row, up_off, n, glu, act + t0, ff + t0, r0, r1); break;
            case 2: bf16_gu_rows_chunk<2>(blob, gu_row, up_off, n, glu, act + t0, ff + t0, r0, r1); break;
            case 4: bf16_gu_rows_chunk<4>(blob, gu_row, up_off, n, glu, act + t0, ff + t0, r0, r1); break;
            default: bf16_gu_rows_chunk<8>(blob, gu_row, up_off, n, glu, act + t0, ff + t0, r0, r1); break;
        }
        t0 += k;
    }
#else
    (void) blob; (void) gu_row; (void) up_off; (void) n; (void) glu; (void) act; (void) nt; (void) ff; (void) r0; (void) r1;
#endif
}

template<int M>
inline void mxfp8_row_dots_avx512(const uint8_t* row, int n, const float* const* act, float* out) noexcept {
    const int nb = n / 128;
    __m512 acc[M];
    for (int t = 0; t < M; ++t) acc[t] = _mm512_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * 132;
        const uint8_t* qs = blk + 4;
        for (int sb = 0; sb < 4; ++sb) {
            const __m512 vd = _mm512_set1_ps(ue8m0_to_f32_avx512(blk[sb]));
            __m512 wlo, whi;
            e4m3x32_to_ps_avx512(qs + sb * 32, vd, wlo, whi);
            const int off = b * 128 + sb * 32;
            for (int t = 0; t < M; ++t) {
                acc[t] = _mm512_fmadd_ps(wlo, _mm512_loadu_ps(act[t] + off), acc[t]);
                acc[t] = _mm512_fmadd_ps(whi, _mm512_loadu_ps(act[t] + off + 16), acc[t]);
            }
        }
    }
    for (int t = 0; t < M; ++t) out[t] = _mm512_reduce_add_ps(acc[t]);
}

template<int M>
inline void mxfp8_gu_row_dots_avx512(const uint8_t* grow, const uint8_t* urow, int n,
                                     const float* const* act, float* gov, float* uov) noexcept {
    const int nb = n / 128;
    __m512 ga[M], ua[M];
    for (int t = 0; t < M; ++t) { ga[t] = _mm512_setzero_ps(); ua[t] = _mm512_setzero_ps(); }
    for (int b = 0; b < nb; ++b) {
        const uint8_t* gb = grow + (size_t) b * 132;
        const uint8_t* ub = urow + (size_t) b * 132;
        for (int sb = 0; sb < 4; ++sb) {
            const __m512 vgd = _mm512_set1_ps(ue8m0_to_f32_avx512(gb[sb]));
            const __m512 vud = _mm512_set1_ps(ue8m0_to_f32_avx512(ub[sb]));
            __m512 gwl, gwh, uwl, uwh;
            e4m3x32_to_ps_avx512(gb + 4 + sb * 32, vgd, gwl, gwh);
            e4m3x32_to_ps_avx512(ub + 4 + sb * 32, vud, uwl, uwh);
            const int off = b * 128 + sb * 32;
            for (int t = 0; t < M; ++t) {
                const __m512 xl = _mm512_loadu_ps(act[t] + off);
                ga[t] = _mm512_fmadd_ps(gwl, xl, ga[t]);
                ua[t] = _mm512_fmadd_ps(uwl, xl, ua[t]);
                const __m512 xh = _mm512_loadu_ps(act[t] + off + 16);
                ga[t] = _mm512_fmadd_ps(gwh, xh, ga[t]);
                ua[t] = _mm512_fmadd_ps(uwh, xh, ua[t]);
            }
        }
    }
    for (int t = 0; t < M; ++t) { gov[t] = _mm512_reduce_add_ps(ga[t]); uov[t] = _mm512_reduce_add_ps(ua[t]); }
}

void fp32_mxfp8_gu_rows_avx512(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                               const float* const* act, int nt, float* const* ff, int r0, int r1) {
#if !defined(__aarch64__)
    if (nt == 1) {
        mxfp8_gu_rows_chunk<1>(blob, gu_row, up_off, n, glu, act, ff, r0, r1);
        return;
    }
    for (int t0 = 0; t0 < nt;) {
        const int rem = nt - t0;
        const int k = rem >= 8 ? 8 : rem >= 4 ? 4 : rem >= 2 ? 2 : 1;
        switch (k) {
            case 1: mxfp8_gu_rows_chunk<1>(blob, gu_row, up_off, n, glu, act + t0, ff + t0, r0, r1); break;
            case 2: mxfp8_gu_rows_chunk<2>(blob, gu_row, up_off, n, glu, act + t0, ff + t0, r0, r1); break;
            case 4: mxfp8_gu_rows_chunk<4>(blob, gu_row, up_off, n, glu, act + t0, ff + t0, r0, r1); break;
            default: mxfp8_gu_rows_chunk<8>(blob, gu_row, up_off, n, glu, act + t0, ff + t0, r0, r1); break;
        }
        t0 += k;
    }
#else
    (void) blob; (void) gu_row; (void) up_off; (void) n; (void) glu; (void) act; (void) nt; (void) ff; (void) r0; (void) r1;
#endif
}

void fp32_mxfp8_down_rows_avx512(const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt,
                                 float* const* out, int r0, int r1) {
#if !defined(__aarch64__)
    if (nt == 1) {
        mxfp8_down_rows_chunk<1>(w, row_bytes, n, act, out, r0, r1);
        return;
    }
    for (int t0 = 0; t0 < nt;) {
        const int rem = nt - t0;
        const int k = rem >= 8 ? 8 : rem >= 4 ? 4 : rem >= 2 ? 2 : 1;
        switch (k) {
            case 1: mxfp8_down_rows_chunk<1>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 2: mxfp8_down_rows_chunk<2>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 4: mxfp8_down_rows_chunk<4>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            default: mxfp8_down_rows_chunk<8>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
        }
        t0 += k;
    }
#else
    (void) w; (void) row_bytes; (void) n; (void) act; (void) nt; (void) out; (void) r0; (void) r1;
#endif
}

void fp32_bf16_down_rows_avx512(const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt,
                                float* const* out, int r0, int r1) {
#if !defined(__aarch64__)
    if (nt == 1) {
        bf16_down_rows_chunk<1>(w, row_bytes, n, act, out, r0, r1);
        return;
    }
    for (int t0 = 0; t0 < nt;) {
        const int rem = nt - t0;
        const int k = rem >= 8 ? 8 : rem >= 4 ? 4 : rem >= 2 ? 2 : 1;
        switch (k) {
            case 1: bf16_down_rows_chunk<1>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 2: bf16_down_rows_chunk<2>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 4: bf16_down_rows_chunk<4>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            default: bf16_down_rows_chunk<8>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
        }
        t0 += k;
    }
#else
    (void) w; (void) row_bytes; (void) n; (void) act; (void) nt; (void) out; (void) r0; (void) r1;
#endif
}

}  // namespace moengine::kernels::cpu
