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
    const __m256i lut_w256 = _mm256_broadcastsi128_si256(lut_w);
    const __m256i mask0f_256 = _mm256_set1_epi8(0x0F);
    const __m256i i_one = _mm256_set1_epi32(1);
    const __m256i i_two = _mm256_set1_epi32(2);
    const __m256i i_sub0 = _mm256_set1_epi32(0x00200000);
    const __m256i i_sub1 = _mm256_set1_epi32(0x00400000);
    const size_t col_bytes = static_cast<size_t>(n_in >> 1);
    const size_t tile_bytes = static_cast<size_t>(n_in) * 17;

    // Exact bit-identical vectorized E8M0 * 0.5f decode for 8 bytes at once (replaces 8 scalar LUT loads + set_ps).
    auto decode_e8m0_half8 = [&](const uint8_t* p) -> __m256 {
        const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
        const __m256i norm = _mm256_slli_epi32(_mm256_sub_epi32(e, i_one), 23);
        const __m256i is_sub = _mm256_cmpgt_epi32(i_two, e);
        const __m256i is_one = _mm256_cmpeq_epi32(e, i_one);
        const __m256i sub = _mm256_blendv_epi8(i_sub0, i_sub1, is_one);
        return _mm256_castsi256_ps(_mm256_blendv_epi8(norm, sub, is_sub));
    };

    // Fast path: keep 32-row FP32 accumulators strictly in YMM registers across all active columns (zero L1
    // store-forwarding stalls, zero memset, 1x 256-bit vpshufb per 32 weights, 100% bit-exact FP32 order).
    int nz_cols[32];
    for (int t_base = 0; t_base < nt; t_base += 4) {
        const int cur_nt = (nt - t_base < 4) ? (nt - t_base) : 4;
        for (int ti = 0; ti < n_tiles; ++ti) {
            const float* h32[4];
            for (int u = 0; u < cur_nt; ++u) {
                h32[u] = h_ptrs[t_base + u] + static_cast<size_t>(ti) * 32;
            }
            int n_nz = 0;
            for (int c = 0; c < 32; ++c) {
                bool any = false;
                for (int u = 0; u < cur_nt; ++u) {
                    if (h32[u][c] > 0.0f) { any = true; break; }
                }
                if (any) nz_cols[n_nz++] = c;
            }
            if (n_nz == 0) continue;

            const uint8_t* tile = w2_base + static_cast<size_t>(tile0 + ti) * tile_bytes;
            const uint8_t* tile_cols = tile + n_in;

            // Precompute column pointers + active h values once per tile.
            const uint8_t* col_ptrs[32];
            for (int k = 0; k < n_nz; ++k) {
                col_ptrs[k] = tile_cols + static_cast<size_t>(nz_cols[k]) * col_bytes;
            }

            if (cur_nt == 1) {
                float* ot = out_ptrs[t_base];
                const float* h0 = h32[0];
                for (int r = 0; r < n_in; r += 32) {
                    const size_t r_off = static_cast<size_t>(r >> 1);
                    const __m256 vh0 = _mm256_set1_ps(h0[nz_cols[0]]);
                    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col_ptrs[0] + r_off));
                    const __m256i n0 = _mm256_and_si256(
                        _mm256_inserti128_si256(_mm256_castsi128_si256(b0), _mm_srli_epi16(b0, 4), 1), mask0f_256);
                    const __m256i w0 = _mm256_shuffle_epi8(lut_w256, n0);
                    const __m128i lo0 = _mm256_castsi256_si128(w0);
                    const __m128i hi0 = _mm256_extracti128_si256(w0, 1);
                    __m256 a0 = _mm256_mul_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)));
                    __m256 a1 = _mm256_mul_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))));
                    __m256 a2 = _mm256_mul_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)));
                    __m256 a3 = _mm256_mul_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))));
                    for (int k = 1; k < n_nz; ++k) {
                        const __m256 vh = _mm256_set1_ps(h0[nz_cols[k]]);
                        const __m128i bk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col_ptrs[k] + r_off));
                        const __m256i nk = _mm256_and_si256(
                            _mm256_inserti128_si256(_mm256_castsi128_si256(bk), _mm_srli_epi16(bk, 4), 1), mask0f_256);
                        const __m256i wk = _mm256_shuffle_epi8(lut_w256, nk);
                        const __m128i lok = _mm256_castsi256_si128(wk);
                        const __m128i hik = _mm256_extracti128_si256(wk, 1);
                        a0 = _mm256_fmadd_ps(vh, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lok)), a0);
                        a1 = _mm256_fmadd_ps(vh, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lok, 8))), a1);
                        a2 = _mm256_fmadd_ps(vh, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hik)), a2);
                        a3 = _mm256_fmadd_ps(vh, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hik, 8))), a3);
                    }
                    const __m256 s0 = decode_e8m0_half8(tile + r + 0);
                    const __m256 s1 = decode_e8m0_half8(tile + r + 8);
                    const __m256 s2 = decode_e8m0_half8(tile + r + 16);
                    const __m256 s3 = decode_e8m0_half8(tile + r + 24);
                    _mm256_storeu_ps(ot + r + 0, _mm256_fmadd_ps(s0, a0, _mm256_loadu_ps(ot + r + 0)));
                    _mm256_storeu_ps(ot + r + 8, _mm256_fmadd_ps(s1, a1, _mm256_loadu_ps(ot + r + 8)));
                    _mm256_storeu_ps(ot + r + 16, _mm256_fmadd_ps(s2, a2, _mm256_loadu_ps(ot + r + 16)));
                    _mm256_storeu_ps(ot + r + 24, _mm256_fmadd_ps(s3, a3, _mm256_loadu_ps(ot + r + 24)));
                }
            } else {
                // Multi-token path: 2 tokens x 32 rows (8 YMM accumulators, zero spills) or 1 token tail.
                for (int u0 = 0; u0 < cur_nt; u0 += 2) {
                    const bool pair = (u0 + 1 < cur_nt);
                    float* ot0 = out_ptrs[t_base + u0];
                    float* ot1 = pair ? out_ptrs[t_base + u0 + 1] : nullptr;
                    const float* h0 = h32[u0];
                    const float* h1 = pair ? h32[u0 + 1] : nullptr;
                    for (int r = 0; r < n_in; r += 32) {
                        const size_t r_off = static_cast<size_t>(r >> 1);
                        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                        __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
                        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                        __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
                        for (int k = 0; k < n_nz; ++k) {
                            const int c = nz_cols[k];
                            const float hv0 = h0[c];
                            const float hv1 = pair ? h1[c] : 0.0f;
                            if (hv0 <= 0.0f && hv1 <= 0.0f) continue;
                            const __m128i bk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col_ptrs[k] + r_off));
                            const __m256i nk = _mm256_and_si256(
                                _mm256_inserti128_si256(_mm256_castsi128_si256(bk), _mm_srli_epi16(bk, 4), 1), mask0f_256);
                            const __m256i wk = _mm256_shuffle_epi8(lut_w256, nk);
                            const __m128i lok = _mm256_castsi256_si128(wk);
                            const __m128i hik = _mm256_extracti128_si256(wk, 1);
                            const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lok));
                            const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lok, 8)));
                            const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hik));
                            const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hik, 8)));
                            if (hv0 > 0.0f) {
                                const __m256 vh = _mm256_set1_ps(hv0);
                                a00 = _mm256_fmadd_ps(vh, w0, a00);
                                a01 = _mm256_fmadd_ps(vh, w1, a01);
                                a02 = _mm256_fmadd_ps(vh, w2, a02);
                                a03 = _mm256_fmadd_ps(vh, w3, a03);
                            }
                            if (hv1 > 0.0f) {
                                const __m256 vh = _mm256_set1_ps(hv1);
                                a10 = _mm256_fmadd_ps(vh, w0, a10);
                                a11 = _mm256_fmadd_ps(vh, w1, a11);
                                a12 = _mm256_fmadd_ps(vh, w2, a12);
                                a13 = _mm256_fmadd_ps(vh, w3, a13);
                            }
                        }
                        const __m256 s0 = decode_e8m0_half8(tile + r + 0);
                        const __m256 s1 = decode_e8m0_half8(tile + r + 8);
                        const __m256 s2 = decode_e8m0_half8(tile + r + 16);
                        const __m256 s3 = decode_e8m0_half8(tile + r + 24);
                        _mm256_storeu_ps(ot0 + r + 0, _mm256_fmadd_ps(s0, a00, _mm256_loadu_ps(ot0 + r + 0)));
                        _mm256_storeu_ps(ot0 + r + 8, _mm256_fmadd_ps(s1, a01, _mm256_loadu_ps(ot0 + r + 8)));
                        _mm256_storeu_ps(ot0 + r + 16, _mm256_fmadd_ps(s2, a02, _mm256_loadu_ps(ot0 + r + 16)));
                        _mm256_storeu_ps(ot0 + r + 24, _mm256_fmadd_ps(s3, a03, _mm256_loadu_ps(ot0 + r + 24)));
                        if (pair) {
                            _mm256_storeu_ps(ot1 + r + 0, _mm256_fmadd_ps(s0, a10, _mm256_loadu_ps(ot1 + r + 0)));
                            _mm256_storeu_ps(ot1 + r + 8, _mm256_fmadd_ps(s1, a11, _mm256_loadu_ps(ot1 + r + 8)));
                            _mm256_storeu_ps(ot1 + r + 16, _mm256_fmadd_ps(s2, a12, _mm256_loadu_ps(ot1 + r + 16)));
                            _mm256_storeu_ps(ot1 + r + 24, _mm256_fmadd_ps(s3, a13, _mm256_loadu_ps(ot1 + r + 24)));
                        }
                    }
                }
            }
        }
    }
    (void) kHalf;
    (void) mask0f;
}

}  // namespace moengine::kernels::cpu

#define MOENGINE_MXFP4_ACT_VNNI 0
#define MOENGINE_MXFP4_ACT_EXPORT(name) name##_avx2
#include "mxfp4_act_rows.inc"
