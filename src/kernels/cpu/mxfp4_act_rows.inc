// src/kernels/cpu/mxfp4_act_rows.inc - High-throughput AVX2 / AVX-VNNI MXFP4 x Mxfp4ActBlock32 row dot-product.
// Included by mxfp4_act_avx2.cpp (MOENGINE_MXFP4_ACT_VNNI 0) and mxfp4_act_vnni.cpp (MOENGINE_MXFP4_ACT_VNNI 1).
// Uses register-only __m256 accumulators (zero stack spills, single hsum8 at end of row) and constexpr E8M0 LUT.

namespace moengine::kernels::cpu {
namespace {

struct E8m0HalfLut {
    float v[256];
    constexpr E8m0HalfLut() : v{} {
        for (uint32_t x = 0; x < 256; ++x) {
            const uint32_t bits = (x < 2u) ? (0x00200000u << x) : ((x - 1u) << 23);
            v[x] = __builtin_bit_cast(float, bits);
        }
    }
};
constexpr E8m0HalfLut kE8m0Half{};

inline float hsum8_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline __m128 hsum4x8_ps(__m256 v0, __m256 v1, __m256 v2, __m256 v3) {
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
}

}  // namespace

void MOENGINE_MXFP4_ACT_EXPORT(mxfp4_act_rows)(const uint8_t* w_base, size_t w_row_bytes, int n_in,
                                               const Mxfp4ActBlock32* const* x_ptrs, int nt, float* const* out_ptrs,
                                               int r0, int nr) {
    if (nr <= 0 || nt <= 0 || n_in <= 0) return;
    const int nb = n_in / 32;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i lut_w = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i lut_abs = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12);
#if MOENGINE_MXFP4_ACT_VNNI
    const __m256i zero256 = _mm256_setzero_si256();
#else
    const __m256i ones = _mm256_set1_epi16(1);
#endif

    auto decode_w_pair = [&](const uint8_t* wb, __m256i& w_sgn, __m256i& w_abs) {
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + 1));
        const __m128i lo_n = _mm_and_si128(bytes, mask0f);
        const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);
        w_sgn = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_shuffle_epi8(lut_w, lo_n)),
                                        _mm_shuffle_epi8(lut_w, hi_n), 1);
        w_abs = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_shuffle_epi8(lut_abs, lo_n)),
                                        _mm_shuffle_epi8(lut_abs, hi_n), 1);
    };

    auto dot_block_i32 = [&](const uint8_t* wb, __m256i xv) -> __m256i {
        __m256i w_sgn, w_abs;
        decode_w_pair(wb, w_sgn, w_abs);
        const __m256i xs = _mm256_sign_epi8(xv, w_sgn);
#if MOENGINE_MXFP4_ACT_VNNI
        return _mm256_dpbusd_avx_epi32(zero256, w_abs, xs);
#else
        return _mm256_madd_epi16(_mm256_maddubs_epi16(w_abs, xs), ones);
#endif
    };

    int r = 0;
    if (nt == 1) {
        const Mxfp4ActBlock32* x0 = x_ptrs[0];
        float* out0 = out_ptrs[0];
        for (; r + 4 <= nr; r += 4) {
            const uint8_t* wr0 = w_base + static_cast<size_t>(r0 + r + 0) * w_row_bytes;
            const uint8_t* wr1 = wr0 + w_row_bytes;
            const uint8_t* wr2 = wr1 + w_row_bytes;
            const uint8_t* wr3 = wr2 + w_row_bytes;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const float sx = x0[b].scale;
                if (sx == 0.0f) continue;
                const size_t boff = static_cast<size_t>(b) * 17;
                if (b + 4 < nb) {
                    const size_t poff = static_cast<size_t>(b + 4) * 17;
                    _mm_prefetch(reinterpret_cast<const char*>(wr0 + poff), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wr1 + poff), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wr2 + poff), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wr3 + poff), _MM_HINT_T0);
                }
                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[b].qs));
                const uint8_t* wb0 = wr0 + boff;
                const uint8_t* wb1 = wr1 + boff;
                const uint8_t* wb2 = wr2 + boff;
                const uint8_t* wb3 = wr3 + boff;
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(kE8m0Half.v[wb0[0]] * sx),
                                       _mm256_cvtepi32_ps(dot_block_i32(wb0, xv)), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(kE8m0Half.v[wb1[0]] * sx),
                                       _mm256_cvtepi32_ps(dot_block_i32(wb1, xv)), acc1);
                acc2 = _mm256_fmadd_ps(_mm256_set1_ps(kE8m0Half.v[wb2[0]] * sx),
                                       _mm256_cvtepi32_ps(dot_block_i32(wb2, xv)), acc2);
                acc3 = _mm256_fmadd_ps(_mm256_set1_ps(kE8m0Half.v[wb3[0]] * sx),
                                       _mm256_cvtepi32_ps(dot_block_i32(wb3, xv)), acc3);
            }
            _mm_storeu_ps(out0 + r, hsum4x8_ps(acc0, acc1, acc2, acc3));
        }
    } else {
        // 2 rows x up to 4 tokens: fits cleanly in 16 YMM registers (zero stack spills) and reuses W1 across 4 tokens.
        for (; r + 2 <= nr; r += 2) {
            const uint8_t* wr0 = w_base + static_cast<size_t>(r0 + r + 0) * w_row_bytes;
            const uint8_t* wr1 = wr0 + w_row_bytes;
            for (int j0 = 0; j0 < nt; j0 += 4) {
                const int jn = (nt - j0 < 4) ? (nt - j0) : 4;
                __m256 acc0[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
                __m256 acc1[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
                for (int b = 0; b < nb; ++b) {
                    const size_t boff = static_cast<size_t>(b) * 17;
                    if (b + 4 < nb) {
                        const size_t poff = static_cast<size_t>(b + 4) * 17;
                        _mm_prefetch(reinterpret_cast<const char*>(wr0 + poff), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(wr1 + poff), _MM_HINT_T0);
                    }
                    const uint8_t* wb0 = wr0 + boff;
                    const uint8_t* wb1 = wr1 + boff;
                    __m256i ws0, wa0, ws1, wa1;
                    decode_w_pair(wb0, ws0, wa0);
                    decode_w_pair(wb1, ws1, wa1);
                    const float sw0 = kE8m0Half.v[wb0[0]];
                    const float sw1 = kE8m0Half.v[wb1[0]];
                    for (int t = 0; t < jn; ++t) {
                        const float sx = x_ptrs[j0 + t][b].scale;
                        if (sx == 0.0f) continue;
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[j0 + t][b].qs));
                        const __m256i xs0 = _mm256_sign_epi8(xv, ws0);
                        const __m256i xs1 = _mm256_sign_epi8(xv, ws1);
#if MOENGINE_MXFP4_ACT_VNNI
                        const __m256i p0 = _mm256_dpbusd_avx_epi32(zero256, wa0, xs0);
                        const __m256i p1 = _mm256_dpbusd_avx_epi32(zero256, wa1, xs1);
#else
                        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wa0, xs0), ones);
                        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wa1, xs1), ones);
#endif
                        acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(sw0 * sx), _mm256_cvtepi32_ps(p0), acc0[t]);
                        acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(sw1 * sx), _mm256_cvtepi32_ps(p1), acc1[t]);
                    }
                }
                for (int t = 0; t < jn; ++t) {
                    out_ptrs[j0 + t][r + 0] = hsum8_ps(acc0[t]);
                    out_ptrs[j0 + t][r + 1] = hsum8_ps(acc1[t]);
                }
            }
        }
    }

    for (; r < nr; ++r) {
        const uint8_t* wrow = w_base + static_cast<size_t>(r0 + r) * w_row_bytes;
        for (int t = 0; t < nt; ++t) {
            const Mxfp4ActBlock32* xt = x_ptrs[t];
            __m256 acc = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const float sx = xt[b].scale;
                if (sx == 0.0f) continue;
                const uint8_t* wb = wrow + static_cast<size_t>(b) * 17;
                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt[b].qs));
                acc = _mm256_fmadd_ps(_mm256_set1_ps(kE8m0Half.v[wb[0]] * sx),
                                      _mm256_cvtepi32_ps(dot_block_i32(wb, xv)), acc);
            }
            out_ptrs[t][r] = hsum8_ps(acc);
        }
    }
}

}  // namespace moengine::kernels::cpu
