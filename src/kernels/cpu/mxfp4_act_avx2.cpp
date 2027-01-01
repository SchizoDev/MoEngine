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

    // L1-resident tile accumulators for up to 4 tokens at a time (4 * 768 * 4 = 12 KiB).
    constexpr int kMaxAccIn = 1024;
    alignas(32) float tile_acc[4][kMaxAccIn];
    const bool use_l1 = (n_in <= kMaxAccIn);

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

            if (use_l1) {
                if (cur_nt == 1) {
                    float* acc = tile_acc[0];
                    int k = 0;
                    // First column initializes acc directly (eliminates memset + first L1 read!).
                    if (k + 1 < n_nz) {
                        const uint8_t* col0 = tile_cols + static_cast<size_t>(nz_cols[0]) * col_bytes;
                        const uint8_t* col1 = tile_cols + static_cast<size_t>(nz_cols[1]) * col_bytes;
                        const __m256 vh0 = _mm256_set1_ps(h32[0][nz_cols[0]]);
                        const __m256 vh1 = _mm256_set1_ps(h32[0][nz_cols[1]]);
                        for (int r = 0; r < n_in; r += 32) {
                            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col0 + (r >> 1)));
                            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col1 + (r >> 1)));
                            const __m128i lo0 = _mm_shuffle_epi8(lut_w, _mm_and_si128(b0, mask0f));
                            const __m128i hi0 = _mm_shuffle_epi8(lut_w, _mm_and_si128(_mm_srli_epi16(b0, 4), mask0f));
                            const __m128i lo1 = _mm_shuffle_epi8(lut_w, _mm_and_si128(b1, mask0f));
                            const __m128i hi1 = _mm_shuffle_epi8(lut_w, _mm_and_si128(_mm_srli_epi16(b1, 4), mask0f));
                            _mm256_store_ps(acc + r + 0, _mm256_fmadd_ps(vh1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)), _mm256_mul_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)))));
                            _mm256_store_ps(acc + r + 8, _mm256_fmadd_ps(vh1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8))), _mm256_mul_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))))));
                            _mm256_store_ps(acc + r + 16, _mm256_fmadd_ps(vh1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)), _mm256_mul_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)))));
                            _mm256_store_ps(acc + r + 24, _mm256_fmadd_ps(vh1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8))), _mm256_mul_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))))));
                        }
                        k = 2;
                    } else {
                        const uint8_t* col0 = tile_cols + static_cast<size_t>(nz_cols[0]) * col_bytes;
                        const __m256 vh0 = _mm256_set1_ps(h32[0][nz_cols[0]]);
                        for (int r = 0; r < n_in; r += 32) {
                            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col0 + (r >> 1)));
                            const __m128i lo0 = _mm_shuffle_epi8(lut_w, _mm_and_si128(b0, mask0f));
                            const __m128i hi0 = _mm_shuffle_epi8(lut_w, _mm_and_si128(_mm_srli_epi16(b0, 4), mask0f));
                            _mm256_store_ps(acc + r + 0, _mm256_mul_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0))));
                            _mm256_store_ps(acc + r + 8, _mm256_mul_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8)))));
                            _mm256_store_ps(acc + r + 16, _mm256_mul_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0))));
                            _mm256_store_ps(acc + r + 24, _mm256_mul_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8)))));
                        }
                        k = 1;
                    }
                    // 2-column unrolled accumulation halves L1 load/store traffic on acc!
                    for (; k + 1 < n_nz; k += 2) {
                        const uint8_t* col0 = tile_cols + static_cast<size_t>(nz_cols[k]) * col_bytes;
                        const uint8_t* col1 = tile_cols + static_cast<size_t>(nz_cols[k + 1]) * col_bytes;
                        const __m256 vh0 = _mm256_set1_ps(h32[0][nz_cols[k]]);
                        const __m256 vh1 = _mm256_set1_ps(h32[0][nz_cols[k + 1]]);
                        for (int r = 0; r < n_in; r += 32) {
                            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col0 + (r >> 1)));
                            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col1 + (r >> 1)));
                            const __m128i lo0 = _mm_shuffle_epi8(lut_w, _mm_and_si128(b0, mask0f));
                            const __m128i hi0 = _mm_shuffle_epi8(lut_w, _mm_and_si128(_mm_srli_epi16(b0, 4), mask0f));
                            const __m128i lo1 = _mm_shuffle_epi8(lut_w, _mm_and_si128(b1, mask0f));
                            const __m128i hi1 = _mm_shuffle_epi8(lut_w, _mm_and_si128(_mm_srli_epi16(b1, 4), mask0f));
                            _mm256_store_ps(acc + r + 0, _mm256_fmadd_ps(vh1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)), _mm256_fmadd_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)), _mm256_load_ps(acc + r + 0))));
                            _mm256_store_ps(acc + r + 8, _mm256_fmadd_ps(vh1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8))), _mm256_fmadd_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))), _mm256_load_ps(acc + r + 8))));
                            _mm256_store_ps(acc + r + 16, _mm256_fmadd_ps(vh1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)), _mm256_fmadd_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)), _mm256_load_ps(acc + r + 16))));
                            _mm256_store_ps(acc + r + 24, _mm256_fmadd_ps(vh1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8))), _mm256_fmadd_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))), _mm256_load_ps(acc + r + 24))));
                        }
                    }
                    if (k < n_nz) {
                        const uint8_t* col0 = tile_cols + static_cast<size_t>(nz_cols[k]) * col_bytes;
                        const __m256 vh0 = _mm256_set1_ps(h32[0][nz_cols[k]]);
                        for (int r = 0; r < n_in; r += 32) {
                            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col0 + (r >> 1)));
                            const __m128i lo0 = _mm_shuffle_epi8(lut_w, _mm_and_si128(b0, mask0f));
                            const __m128i hi0 = _mm_shuffle_epi8(lut_w, _mm_and_si128(_mm_srli_epi16(b0, 4), mask0f));
                            _mm256_store_ps(acc + r + 0, _mm256_fmadd_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)), _mm256_load_ps(acc + r + 0)));
                            _mm256_store_ps(acc + r + 8, _mm256_fmadd_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))), _mm256_load_ps(acc + r + 8)));
                            _mm256_store_ps(acc + r + 16, _mm256_fmadd_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)), _mm256_load_ps(acc + r + 16)));
                            _mm256_store_ps(acc + r + 24, _mm256_fmadd_ps(vh0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))), _mm256_load_ps(acc + r + 24)));
                        }
                    }
                } else {
                    for (int u = 0; u < cur_nt; ++u) {
                        std::memset(tile_acc[u], 0, static_cast<size_t>(n_in) * sizeof(float));
                    }
                    for (int k = 0; k < n_nz; ++k) {
                        const int c = nz_cols[k];
                        const uint8_t* col_ptr = tile_cols + static_cast<size_t>(c) * col_bytes;
                        int active_u[4];
                        __m256 vh[4];
                        int n_act = 0;
                        for (int u = 0; u < cur_nt; ++u) {
                            const float hv = h32[u][c];
                            if (hv > 0.0f) {
                                active_u[n_act] = u;
                                vh[n_act] = _mm256_set1_ps(hv);
                                ++n_act;
                            }
                        }
                        for (int r = 0; r < n_in; r += 32) {
                            const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col_ptr + (r >> 1)));
                            const __m128i lo_v = _mm_shuffle_epi8(lut_w, _mm_and_si128(bytes, mask0f));
                            const __m128i hi_v = _mm_shuffle_epi8(lut_w, _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f));
                            const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_v));
                            const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_v, 8)));
                            const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_v));
                            const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_v, 8)));
                            for (int a = 0; a < n_act; ++a) {
                                float* acc = tile_acc[active_u[a]];
                                const __m256 h = vh[a];
                                _mm256_store_ps(acc + r + 0, _mm256_fmadd_ps(h, w0, _mm256_load_ps(acc + r + 0)));
                                _mm256_store_ps(acc + r + 8, _mm256_fmadd_ps(h, w1, _mm256_load_ps(acc + r + 8)));
                                _mm256_store_ps(acc + r + 16, _mm256_fmadd_ps(h, w2, _mm256_load_ps(acc + r + 16)));
                                _mm256_store_ps(acc + r + 24, _mm256_fmadd_ps(h, w3, _mm256_load_ps(acc + r + 24)));
                            }
                        }
                    }
                }
                // Apply tile scales ONCE across all cur_nt tokens using vectorized E8M0 decode.
                for (int r = 0; r < n_in; r += 32) {
                    const __m256 s0 = decode_e8m0_half8(tile + r + 0);
                    const __m256 s1 = decode_e8m0_half8(tile + r + 8);
                    const __m256 s2 = decode_e8m0_half8(tile + r + 16);
                    const __m256 s3 = decode_e8m0_half8(tile + r + 24);
                    for (int u = 0; u < cur_nt; ++u) {
                        float* ot = out_ptrs[t_base + u];
                        const float* acc = tile_acc[u];
                        _mm256_storeu_ps(ot + r + 0, _mm256_fmadd_ps(s0, _mm256_load_ps(acc + r + 0), _mm256_loadu_ps(ot + r + 0)));
                        _mm256_storeu_ps(ot + r + 8, _mm256_fmadd_ps(s1, _mm256_load_ps(acc + r + 8), _mm256_loadu_ps(ot + r + 8)));
                        _mm256_storeu_ps(ot + r + 16, _mm256_fmadd_ps(s2, _mm256_load_ps(acc + r + 16), _mm256_loadu_ps(ot + r + 16)));
                        _mm256_storeu_ps(ot + r + 24, _mm256_fmadd_ps(s3, _mm256_load_ps(acc + r + 24), _mm256_loadu_ps(ot + r + 24)));
                    }
                }
            } else {
                for (int u = 0; u < cur_nt; ++u) {
                    float* ot = out_ptrs[t_base + u];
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
                        __m256 t0 = _mm256_setzero_ps(), t1 = _mm256_setzero_ps(), t2 = _mm256_setzero_ps(), t3 = _mm256_setzero_ps();
                        const size_t r_off = static_cast<size_t>(r >> 1);
                        for (int k = 0; k < n_nz; ++k) {
                            const int c = nz_cols[k];
                            const float hv = h32[u][c];
                            if (hv <= 0.0f) continue;
                            const __m256 vh = _mm256_set1_ps(hv);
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
    }
}

}  // namespace moengine::kernels::cpu

#define MOENGINE_MXFP4_ACT_VNNI 0
#define MOENGINE_MXFP4_ACT_EXPORT(name) name##_avx2
#include "mxfp4_act_rows.inc"
