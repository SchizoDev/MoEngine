// src/kernels/cpu/mxfp4_act_avx2.cpp - AVX2 MXFP4 x Mxfp4ActBlock32 row dot-product & quantizer.
#include "moengine/kernels/cpu/mxfp4_act_vnni.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace moengine::kernels::cpu {

void mxfp4_act_quantize_row_avx2(const float* x, Mxfp4ActBlock32* out, int cols) {
    const int nb = cols / 32;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 v_min = _mm256_set1_ps(-127.0f);
    const __m256 v_max = _mm256_set1_ps(127.0f);
    for (int b = 0; b < nb; ++b) {
        const float* p = x + static_cast<size_t>(b) * 32;
        const __m256 v0 = _mm256_loadu_ps(p);
        const __m256 v1 = _mm256_loadu_ps(p + 8);
        const __m256 v2 = _mm256_loadu_ps(p + 16);
        const __m256 v3 = _mm256_loadu_ps(p + 24);
        __m256 m = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
        m = _mm256_max_ps(m, _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3)));
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        const float amax = _mm_cvtss_f32(m128);
        out[b].scale = amax * (1.0f / 127.0f);
        if (amax == 0.0f) {
            std::memset(out[b].qs, 0, 32);
            continue;
        }
        const __m256 inv = _mm256_set1_ps(127.0f / amax);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_max_ps(v_min, _mm256_min_ps(v_max, _mm256_mul_ps(v0, inv))));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_max_ps(v_min, _mm256_min_ps(v_max, _mm256_mul_ps(v1, inv))));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_max_ps(v_min, _mm256_min_ps(v_max, _mm256_mul_ps(v2, inv))));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_max_ps(v_min, _mm256_min_ps(v_max, _mm256_mul_ps(v3, inv))));
        const __m128i s01 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        const __m128i s23 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        const __m128i s45 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
        const __m128i s67 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs), _mm_packs_epi16(s01, s23));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 16), _mm_packs_epi16(s45, s67));
    }
}

void mxfp4_w2_colmajor_sparse_avx2(const uint8_t* w2_base, int n_in, int tile0, int n_tiles,
                                   const float* const* h_ptrs, int nt, float* const* out_ptrs) {
    if (n_tiles <= 0 || nt <= 0 || n_in <= 0) return;
    struct HalfLut {
        float v[256];
        constexpr HalfLut() : v{} {
            for (uint32_t x = 0; x < 256; ++x) {
                const uint32_t bits = (x < 2u) ? (0x00200000u << x) : ((x - 1u) << 23);
                v[x] = __builtin_bit_cast(float, bits);
            }
        }
    };
    static constexpr HalfLut kHalf{};
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i lut_w = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const size_t col_bytes = static_cast<size_t>(n_in >> 1);
    const size_t tile_bytes = static_cast<size_t>(n_in) * 17;

    int nz_cols[32];
    for (int t = 0; t < nt; ++t) {
        const float* ht = h_ptrs[t];
        float* ot = out_ptrs[t];
        for (int ti = 0; ti < n_tiles; ++ti) {
            const float* h32 = ht + static_cast<size_t>(ti) * 32;
            int n_nz = 0;
            for (int c = 0; c < 32; ++c) {
                if (h32[c] > 0.0f) nz_cols[n_nz++] = c;
            }
            if (n_nz == 0) continue;
            const uint8_t* tile = w2_base + static_cast<size_t>(tile0 + ti) * tile_bytes;
            const uint8_t* tile_cols = tile + n_in;
            for (int r = 0; r < n_in; r += 32) {
                const __m256 s0 = _mm256_set_ps(kHalf.v[tile[r + 7]], kHalf.v[tile[r + 6]], kHalf.v[tile[r + 5]],
                                                kHalf.v[tile[r + 4]], kHalf.v[tile[r + 3]], kHalf.v[tile[r + 2]],
                                                kHalf.v[tile[r + 1]], kHalf.v[tile[r + 0]]);
                const __m256 s1 = _mm256_set_ps(kHalf.v[tile[r + 15]], kHalf.v[tile[r + 14]], kHalf.v[tile[r + 13]],
                                                kHalf.v[tile[r + 12]], kHalf.v[tile[r + 11]], kHalf.v[tile[r + 10]],
                                                kHalf.v[tile[r + 9]], kHalf.v[tile[r + 8]]);
                const __m256 s2 = _mm256_set_ps(kHalf.v[tile[r + 23]], kHalf.v[tile[r + 22]], kHalf.v[tile[r + 21]],
                                                kHalf.v[tile[r + 20]], kHalf.v[tile[r + 19]], kHalf.v[tile[r + 18]],
                                                kHalf.v[tile[r + 17]], kHalf.v[tile[r + 16]]);
                const __m256 s3 = _mm256_set_ps(kHalf.v[tile[r + 31]], kHalf.v[tile[r + 30]], kHalf.v[tile[r + 29]],
                                                kHalf.v[tile[r + 28]], kHalf.v[tile[r + 27]], kHalf.v[tile[r + 26]],
                                                kHalf.v[tile[r + 25]], kHalf.v[tile[r + 24]]);
                __m256 t0 = _mm256_setzero_ps();
                __m256 t1 = _mm256_setzero_ps();
                __m256 t2 = _mm256_setzero_ps();
                __m256 t3 = _mm256_setzero_ps();
                const size_t r_off = static_cast<size_t>(r >> 1);
                for (int k = 0; k < n_nz; ++k) {
                    const int c = nz_cols[k];
                    const __m256 vh = _mm256_set1_ps(h32[c]);
                    const __m128i bytes =
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile_cols + static_cast<size_t>(c) * col_bytes + r_off));
                    const __m128i lo_v = _mm_shuffle_epi8(lut_w, _mm_and_si128(bytes, mask0f));
                    const __m128i hi_v = _mm_shuffle_epi8(lut_w, _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f));
                    t0 = _mm256_fmadd_ps(vh, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_v)), t0);
                    t1 = _mm256_fmadd_ps(vh, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_v, 8))), t1);
                    t2 = _mm256_fmadd_ps(vh, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_v)), t2);
                    t3 = _mm256_fmadd_ps(vh, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_v, 8))), t3);
                }
                _mm256_storeu_ps(ot + r + 0, _mm256_fmadd_ps(s0, t0, _mm256_loadu_ps(ot + r + 0)));
                _mm256_storeu_ps(ot + r + 8, _mm256_fmadd_ps(s1, t1, _mm256_loadu_ps(ot + r + 8)));
                _mm256_storeu_ps(ot + r + 16, _mm256_fmadd_ps(s2, t2, _mm256_loadu_ps(ot + r + 16)));
                _mm256_storeu_ps(ot + r + 24, _mm256_fmadd_ps(s3, t3, _mm256_loadu_ps(ot + r + 24)));
            }
        }
    }
}

}  // namespace moengine::kernels::cpu

#define MOENGINE_MXFP4_ACT_VNNI 0
#define MOENGINE_MXFP4_ACT_EXPORT(name) name##_avx2
#include "mxfp4_act_rows.inc"
