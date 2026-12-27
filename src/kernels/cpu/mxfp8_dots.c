// SPDX-License-Identifier: MIT
// src/kernels/cpu/mxfp8_dots.c - MXFP8 (E4M3 codes, UE8M0 sub-block scales) row . Q8_0 row: the scalar table lookup,
// the AVX2 and AVX-512 rows and the Arm64 NEON rows.  Self-contained: the two block layouts below match
// include/moengine/ggml/ggml_common.h byte for byte, so these kernels need neither ggml_common.h nor ggml_cpu_dots.c.
//
// Built once per instruction set with a suffix on every symbol (CMakeLists.txt / cmake/arm64.cmake); the trait tables
// in ggml_cpu_dots.c / ggml_cpu_dots_neon.c point at the matching ggml_vec_dot_mxfp8_q8_0_<isa>.
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

#ifndef __cplusplus
#ifndef static_assert
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201100L
#define static_assert(cond, msg) _Static_assert(cond, msg)
#else
#define static_assert(cond, msg) struct mxfp8_static_assert_noop
#endif
#endif
#endif

#define GGML_RESTRICT __restrict
#define UNUSED(x) (void)(x)

// Same layouts as ggml_common.h (QK_MXFP8 128, QK_MXFP8_SUB 32, QK8_0 32).
#define QK_MXFP8 128
#define QK_MXFP8_SUB 32
typedef struct {
    uint8_t d[QK_MXFP8 / QK_MXFP8_SUB];   // UE8M0 sub-block scales (4 bytes)
    uint8_t qs[QK_MXFP8];                 // E4M3 codes (128 bytes)
} block_mxfp8;
static_assert(sizeof(block_mxfp8) == 132, "wrong mxfp8 block size/padding");  // 4 UE8M0 scales + 128 E4M3 codes

typedef struct {
    uint16_t d;        // fp16 delta
    int8_t qs[32];     // quants
} block_q8_0;
static_assert(sizeof(block_q8_0) == 34, "wrong q8_0 block size/padding");  // fp16 delta + 32 int8 quants

#if defined(__aarch64__)
static inline float mxfp8_fp16_to_fp32(uint16_t h) {
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0);
}
#else
#if !defined(__AVX2__) || !defined(__F16C__)
#error "mxfp8_dots.c needs AVX2 and F16C on x86"
#endif
static inline float mxfp8_fp16_to_fp32(uint16_t x) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) x)));
}
#endif
#define GGML_CPU_FP16_TO_FP32(x) mxfp8_fp16_to_fp32(x)

#define MXFP8_PREP_BLOCK 144
#define MXFP8_MAX_TOK 8

static const float k_mxfp8_e4m3[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, -0.0f
};

static inline float mxfp8_ue8m0_to_fp32(uint8_t u) {
    if (u == 0xFFu) return 0.0f;
    const uint32_t bits = u == 0u ? 0x00400000u : ((uint32_t) u << 23);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// The scalar row, the table-lookup reference of the vector rows below.  Each sub-block's four lane sums run over
// j = lane, lane + 4, ... in turn (the products are exact in fp32, so a fused and a separate multiply-add agree),
// they combine as (l0 + l1) + (l2 + l3), and (fp16 scale * UE8M0 scale) * sum is added to the row sum, sub-block
// by sub-block.  The build gives it its own name (CMakeLists.txt) so the unit test can call it beside the vector row.
void ggml_vec_dot_mxfp8_q8_0_scalar(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy);
void ggml_vec_dot_mxfp8_q8_0_scalar(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    assert(n % QK_MXFP8 == 0);
    const block_mxfp8 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;
    const int nb = n / QK_MXFP8;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        for (int sb = 0; sb < QK_MXFP8 / QK_MXFP8_SUB; ++sb) {
            const block_q8_0 * yb = y + 4 * ib + sb;
            const uint8_t * q = x[ib].qs + sb * QK_MXFP8_SUB;
            const int8_t * a = yb->qs;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int j = 0; j < QK_MXFP8_SUB; j += 4) {
                d0 += k_mxfp8_e4m3[q[j + 0]] * (float) a[j + 0];
                d1 += k_mxfp8_e4m3[q[j + 1]] * (float) a[j + 1];
                d2 += k_mxfp8_e4m3[q[j + 2]] * (float) a[j + 2];
                d3 += k_mxfp8_e4m3[q[j + 3]] * (float) a[j + 3];
            }
            sumf += GGML_CPU_FP16_TO_FP32(yb->d) * mxfp8_ue8m0_to_fp32(x[ib].d[sb]) * ((d0 + d1) + (d2 + d3));
        }
    }
    *s = sumf;
}

#if defined(__aarch64__)

// The activation of a row set is converted once ("prepped"): per 128 values, the four Q8_0 blocks' values as 128 floats
// in order, then the four fp16 scales as floats, padded to MXFP8_PREP_BLOCK floats.
static inline void mxfp8_prep_block(const block_q8_0 * yb, float * o) {
    for (int sb = 0; sb < 4; ++sb) {
        for (int h = 0; h < 2; ++h) {
            const int8x16_t q = vld1q_s8(yb[sb].qs + 16 * h);
            const int16x8_t lo = vmovl_s8(vget_low_s8(q)), hi = vmovl_s8(vget_high_s8(q));
            float * f = o + 32 * sb + 16 * h;
            vst1q_f32(f + 0,  vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))));
            vst1q_f32(f + 4,  vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))));
            vst1q_f32(f + 8,  vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))));
            vst1q_f32(f + 12, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))));
        }
        o[128 + sb] = GGML_CPU_FP16_TO_FP32(yb[sb].d);
    }
    for (int i = 132; i < MXFP8_PREP_BLOCK; ++i) o[i] = 0.0f;
}

// Eight E4M3 codes as floats: [0] the first four, [1] the next four.
static inline void mxfp8_decode8(const uint8_t * q, float32x4_t * w) {
    const uint8x8_t c = vld1_u8(q);
    const uint8x8_t nan = vceq_u8(vand_u8(c, vdup_n_u8(0x7F)), vdup_n_u8(0x7F));
    const uint16x8_t u = vmovl_u8(vbsl_u8(nan, vand_u8(c, vdup_n_u8(0x80)), c));
    const uint16x8_t h = vorrq_u16(vshlq_n_u16(vandq_u16(u, vdupq_n_u16(0x7F)), 7), vshlq_n_u16(vandq_u16(u, vdupq_n_u16(0x80)), 8));
    w[0] = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h))), 256.0f);
    w[1] = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h))), 256.0f);
}

// A sub-block's sum: the lane sums of its 32 weights against 32 prepped activation floats, combined as the scalar row does.
static inline float mxfp8_sub_sum(const float32x4_t * w, const float * a) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int k = 0; k < 8; ++k) acc = vfmaq_f32(acc, w[k], vld1q_f32(a + 4 * k));
    return (vgetq_lane_f32(acc, 0) + vgetq_lane_f32(acc, 1)) + (vgetq_lane_f32(acc, 2) + vgetq_lane_f32(acc, 3));
}

// The prepped activation of one Q8_0 row (n a multiple of 128): n / 128 * MXFP8_PREP_BLOCK floats.
void ggml_mxfp8_q8_0_prep(int n, const void * GGML_RESTRICT vy, float * GGML_RESTRICT out);
void ggml_mxfp8_q8_0_prep(int n, const void * GGML_RESTRICT vy, float * GGML_RESTRICT out) {
    assert(n % QK_MXFP8 == 0);
    const block_q8_0 * y = vy;
    for (int ib = 0; ib < n / QK_MXFP8; ++ib) mxfp8_prep_block(y + 4 * ib, out + (size_t) ib * MXFP8_PREP_BLOCK);
}

// out[t][r] for rows r in [r0, r1) of the weight rows `stride` bytes apart, `nt` <= MXFP8_MAX_TOK prepped activations.
// A weight sub-block is decoded once and meets every token's prepped values: a token's result is the single-token
// dot's bits whatever the number of tokens.
void ggml_mxfp8_q8_0_rows(int n, const void * GGML_RESTRICT vw, size_t stride, const float * const * prep, int nt, float * const * out, int r0, int r1);
void ggml_mxfp8_q8_0_rows(int n, const void * GGML_RESTRICT vw, size_t stride, const float * const * prep, int nt, float * const * out, int r0, int r1) {
    assert(n % QK_MXFP8 == 0 && nt <= MXFP8_MAX_TOK);
    const int nb = n / QK_MXFP8;
    for (int r = r0; r < r1; ++r) {
        const block_mxfp8 * x = (const block_mxfp8 *) ((const uint8_t *) vw + (size_t) r * stride);
        float sumf[MXFP8_MAX_TOK] = {0};
        for (int ib = 0; ib < nb; ++ib) {
            for (int sb = 0; sb < 4; ++sb) {
                float32x4_t w[8];
                for (int k = 0; k < 4; ++k) mxfp8_decode8(x[ib].qs + 32 * sb + 8 * k, w + 2 * k);
                const float ue = mxfp8_ue8m0_to_fp32(x[ib].d[sb]);
                for (int t = 0; t < nt; ++t) {
                    const float * p = prep[t] + (size_t) ib * MXFP8_PREP_BLOCK;
                    sumf[t] += p[128 + sb] * ue * mxfp8_sub_sum(w, p + 32 * sb);
                }
            }
        }
        for (int t = 0; t < nt; ++t) out[t][r] = sumf[t];
    }
}

void ggml_vec_dot_mxfp8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_MXFP8 == 0);
    const block_mxfp8 * x = vx;
    const block_q8_0 * y = vy;
    const int nb = n / QK_MXFP8;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        float p[MXFP8_PREP_BLOCK];
        mxfp8_prep_block(y + 4 * ib, p);
        for (int sb = 0; sb < 4; ++sb) {
            float32x4_t w[8];
            for (int k = 0; k < 4; ++k) mxfp8_decode8(x[ib].qs + 32 * sb + 8 * k, w + 2 * k);
            sumf += p[128 + sb] * mxfp8_ue8m0_to_fp32(x[ib].d[sb]) * mxfp8_sub_sum(w, p + 32 * sb);
        }
    }
    *s = sumf;
}
#else
// The vector rows give the scalar row's bits.  An E4M3 code is its fp16 bit pattern shifted,
// ((c & 0x7F) << 7) | ((c & 0x80) << 8), which is the fp16 of value / 256 (subnormals included), so F16C decodes a
// vector of weights in one instruction; the 2^8 is exact in the lane sums and is multiplied back in before the scales.  The code 0x7F / 0xFF (E4M3's NaN) is 0 in the table, so its seven low bits are cleared first.
//
// The activation of a row set is converted once ("prepped"): per 128 values, 128 floats re-ordered by 32-bit group
// (four values, one step of the lane sums) so that step t of several sub-blocks is one vector and every sub-block's
// lane sums add in the scalar order, then the four fp16 scales as floats, padded to MXFP8_PREP_BLOCK floats.  A
// weight block is decoded once and meets every token's prepped block (up to MXFP8_MAX_TOK): a token's result is
// the single-token dot's bits whatever the number of tokens.
#define MXFP8_MAX_ROWS 4

#if defined(__AVX512BW__) && defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512VBMI__)

// words holding a code in the high byte: shifted right by one with the sign repeated, the code's seven low bits land
// in bits 7 to 13 and its sign in bit 15; clearing bit 14 (the sign's copy) leaves the pattern above
static inline __m512i mxfp8_fp16_bits(__m512i w) {
    return _mm512_and_si512(_mm512_srai_epi16(w, 1), _mm512_set1_epi16((short) 0xBFFF));
}

// two steps of 16 weights each (a step is 16 bytes = 4 sub-blocks x 4 elements) from a block's 128 codes: one byte
// permute puts step 2s and 2s + 1 in 32 words (the code in the high byte), the shift makes them fp16 bits
static inline void mxfp8_decode2(__m512i c0, __m512i c1, const uint8_t * idx, __m512 * w) {
    const __m512i k = _mm512_maskz_permutex2var_epi8((__mmask64) 0xAAAAAAAAAAAAAAAAull, c0, _mm512_loadu_si512((const void *) idx), c1);
    const __m512i h = mxfp8_fp16_bits(k);
    w[0] = _mm512_cvtph_ps(_mm512_castsi512_si256(h));
    w[1] = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(h, 1));
}

// byte (sub-block sb, step t, element i) is at sb * 32 + 4 * t + i of a block's codes; the word w of the permute for
// steps 2s and 2s + 1 holds step 2s + w / 16, sub-block (w % 16) / 4, element w % 4 (the even bytes are zeroed)
#define MXFP8_E(s, u, sb, i) 0, (sb) * 32 + 4 * (2 * (s) + (u)) + (i)
#define MXFP8_SB(s, u, sb) MXFP8_E(s, u, sb, 0), MXFP8_E(s, u, sb, 1), MXFP8_E(s, u, sb, 2), MXFP8_E(s, u, sb, 3)
#define MXFP8_HALF(s, u) MXFP8_SB(s, u, 0), MXFP8_SB(s, u, 1), MXFP8_SB(s, u, 2), MXFP8_SB(s, u, 3)
#define MXFP8_ROW(s) { MXFP8_HALF(s, 0), MXFP8_HALF(s, 1) }
static _Alignas(64) const uint8_t k_mxfp8_steps[4][64] = {MXFP8_ROW(0), MXFP8_ROW(1), MXFP8_ROW(2), MXFP8_ROW(3)};

// dword (sub-block sb, step t) is at sb * 8 + t of the 32 dwords of a block's four sub-blocks; a vector takes four steps
static inline __m512i mxfp8_steps_a(void) { return _mm512_setr_epi32(0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27); }
static inline __m512i mxfp8_steps_b(void) { return _mm512_setr_epi32(4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31); }

static inline void mxfp8_prep_block(const block_q8_0 * yb, float * o) {
    const __m512i q0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) yb[0].qs)),
                                          _mm256_loadu_si256((const __m256i *) yb[1].qs), 1);
    const __m512i q1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) yb[2].qs)),
                                          _mm256_loadu_si256((const __m256i *) yb[3].qs), 1);
    const __m512i qa = _mm512_permutex2var_epi32(q0, mxfp8_steps_a(), q1);
    const __m512i qb = _mm512_permutex2var_epi32(q0, mxfp8_steps_b(), q1);
    _mm512_storeu_ps(o + 0,  _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(qa))));
    _mm512_storeu_ps(o + 16, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qa, 1))));
    _mm512_storeu_ps(o + 32, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qa, 2))));
    _mm512_storeu_ps(o + 48, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qa, 3))));
    _mm512_storeu_ps(o + 64, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(qb))));
    _mm512_storeu_ps(o + 80, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qb, 1))));
    _mm512_storeu_ps(o + 96, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qb, 2))));
    _mm512_storeu_ps(o + 112, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(qb, 3))));
    for (int i = 0; i < 4; ++i) o[128 + i] = GGML_CPU_FP16_TO_FP32(yb[i].d);
}

// A block's lane sums `acc` of one row and token, reduced and scaled, added to that row's sum in order.
static inline float mxfp8_block_sum(__m512 acc, const float * q, __m128 ue, float s) {
    // (l0 + l1) + (l2 + l3) in each group of four lanes, then the 2^8
    acc = _mm512_add_ps(acc, _mm512_shuffle_ps(acc, acc, 0xB1));
    acc = _mm512_mul_ps(_mm512_add_ps(acc, _mm512_shuffle_ps(acc, acc, 0x4E)), _mm512_set1_ps(256.0f));
    // (fp16 scale * UE8M0 scale) * sum of the four sub-blocks as one vector product, then added to the row sum in order
    const __m128 dv = _mm512_castps512_ps128(_mm512_permutexvar_ps(_mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), acc));
    float term[4];
    _mm_storeu_ps(term, _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(q + 128), ue), dv));
    for (int sb = 0; sb < 4; ++sb) s += term[sb];
    return s;
}

// `nt` tokens' sums over `nb` blocks of `nr` weight rows (at most MXFP8_MAX_ROWS), added to sumf[r][t].  A token's
// lane sums are one chain of eight dependent multiply-adds per row and block; with a full set of rows the rows'
// chains are interleaved step by step, so they fill each other's latency (each chain's operations and order are
// those of the single row's).
static inline void mxfp8_blocks(const block_mxfp8 * const * xr, int nr, int nb, const float * const * p, int nt, float (*sumf)[MXFP8_MAX_TOK]) {
    const __m512i k80 = _mm512_set1_epi8((char) 0x80);
    for (int ib = 0; ib < nb; ++ib) {
        __m512 w[MXFP8_MAX_ROWS][8];
        __m128 ue[MXFP8_MAX_ROWS];
        for (int r = 0; r < nr; ++r) {
            const block_mxfp8 * x = xr[r] + ib;
            __m512i c0 = _mm512_loadu_si512((const void *) x->qs);
            __m512i c1 = _mm512_loadu_si512((const void *) (x->qs + 64));
            const __mmask64 nan0 = _mm512_cmpeq_epi8_mask(_mm512_or_si512(c0, k80), _mm512_set1_epi8((char) 0xFF));
            const __mmask64 nan1 = _mm512_cmpeq_epi8_mask(_mm512_or_si512(c1, k80), _mm512_set1_epi8((char) 0xFF));
            if ((nan0 | nan1) != 0) {   // E4M3's NaN code: the table's 0, sign kept
                c0 = _mm512_mask_mov_epi8(c0, nan0, _mm512_and_si512(c0, k80));
                c1 = _mm512_mask_mov_epi8(c1, nan1, _mm512_and_si512(c1, k80));
            }
            for (int s = 0; s < 4; ++s) mxfp8_decode2(c0, c1, k_mxfp8_steps[s], w[r] + 2 * s);
            ue[r] = _mm_setr_ps(mxfp8_ue8m0_to_fp32(x->d[0]), mxfp8_ue8m0_to_fp32(x->d[1]),
                                mxfp8_ue8m0_to_fp32(x->d[2]), mxfp8_ue8m0_to_fp32(x->d[3]));
        }
        for (int t = 0; t < nt; ++t) {
            const float * q = p[t] + (size_t) ib * MXFP8_PREP_BLOCK;
            if (nr == MXFP8_MAX_ROWS) {
                __m512 q0 = _mm512_loadu_ps(q);
                __m512 a0 = _mm512_fmadd_ps(w[0][0], q0, _mm512_setzero_ps());
                __m512 a1 = _mm512_fmadd_ps(w[1][0], q0, _mm512_setzero_ps());
                __m512 a2 = _mm512_fmadd_ps(w[2][0], q0, _mm512_setzero_ps());
                __m512 a3 = _mm512_fmadd_ps(w[3][0], q0, _mm512_setzero_ps());
                for (int k = 1; k < 8; ++k) {
                    const __m512 qk = _mm512_loadu_ps(q + 16 * k);
                    a0 = _mm512_fmadd_ps(w[0][k], qk, a0);
                    a1 = _mm512_fmadd_ps(w[1][k], qk, a1);
                    a2 = _mm512_fmadd_ps(w[2][k], qk, a2);
                    a3 = _mm512_fmadd_ps(w[3][k], qk, a3);
                }
                sumf[0][t] = mxfp8_block_sum(a0, q, ue[0], sumf[0][t]);
                sumf[1][t] = mxfp8_block_sum(a1, q, ue[1], sumf[1][t]);
                sumf[2][t] = mxfp8_block_sum(a2, q, ue[2], sumf[2][t]);
                sumf[3][t] = mxfp8_block_sum(a3, q, ue[3], sumf[3][t]);
                continue;
            }
            for (int r = 0; r < nr; ++r) {
                __m512 acc = _mm512_fmadd_ps(w[r][0], _mm512_loadu_ps(q), _mm512_setzero_ps());
                for (int k = 1; k < 8; ++k) acc = _mm512_fmadd_ps(w[r][k], _mm512_loadu_ps(q + 16 * k), acc);
                sumf[r][t] = mxfp8_block_sum(acc, q, ue[r], sumf[r][t]);
            }
        }
    }
}

#else

// 16 codes -> their fp16 bits: the sign-extended code shifted left by 7 has the sign in bit 15, a copy of it in bit 14
// and the seven low bits in bits 7 to 13; clearing bit 14 leaves the pattern above
static inline __m256i mxfp8_fp16_bits(__m128i wc) {
    return _mm256_and_si256(_mm256_slli_epi16(_mm256_cvtepi8_epi16(wc), 7), _mm256_set1_epi16((short) 0xBF80));
}

static inline __m256 mxfp8_act8(__m128i q) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)); }

static inline void mxfp8_prep_block(const block_q8_0 * yb, float * o) {
    for (int p = 0; p < 2; ++p) {      // sub-blocks 2p and 2p + 1 share the vectors
        const __m256i qa = _mm256_loadu_si256((const __m256i *) yb[2 * p].qs);
        const __m256i qb = _mm256_loadu_si256((const __m256i *) yb[2 * p + 1].qs);
        // 32-bit groups interleaved: the low halves of ql / qh are steps 0 to 3, the high halves 4 to 7
        const __m256i ql = _mm256_unpacklo_epi32(qa, qb), qh = _mm256_unpackhi_epi32(qa, qb);
        float * f = o + 64 * p;
        _mm256_storeu_ps(f + 0,  mxfp8_act8(_mm256_castsi256_si128(ql)));
        _mm256_storeu_ps(f + 8,  mxfp8_act8(_mm_srli_si128(_mm256_castsi256_si128(ql), 8)));
        _mm256_storeu_ps(f + 16, mxfp8_act8(_mm256_castsi256_si128(qh)));
        _mm256_storeu_ps(f + 24, mxfp8_act8(_mm_srli_si128(_mm256_castsi256_si128(qh), 8)));
        _mm256_storeu_ps(f + 32, mxfp8_act8(_mm256_extracti128_si256(ql, 1)));
        _mm256_storeu_ps(f + 40, mxfp8_act8(_mm_srli_si128(_mm256_extracti128_si256(ql, 1), 8)));
        _mm256_storeu_ps(f + 48, mxfp8_act8(_mm256_extracti128_si256(qh, 1)));
        _mm256_storeu_ps(f + 56, mxfp8_act8(_mm_srli_si128(_mm256_extracti128_si256(qh, 1), 8)));
    }
    for (int i = 0; i < 4; ++i) o[128 + i] = GGML_CPU_FP16_TO_FP32(yb[i].d);
}

static inline __m256i mxfp8_clear_nan(__m256i c) {
    const __m256i low7 = _mm256_set1_epi8(0x7F);
    return _mm256_andnot_si256(_mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(c, low7), low7), low7), c);
}

// one chain's lane sums (sub-blocks 2pr and 2pr + 1 of block q) -> their two terms: (l0 + l1) + (l2 + l3) in each group
// of four lanes, the 2^8, then (fp16 scale * UE8M0 scale) * sum as one vector product
static inline void mxfp8_terms(__m256 acc, const float * q, int pr, __m128 ue2, float * term) {
    acc = _mm256_add_ps(acc, _mm256_shuffle_ps(acc, acc, 0xB1));
    acc = _mm256_mul_ps(_mm256_add_ps(acc, _mm256_shuffle_ps(acc, acc, 0x4E)), _mm256_set1_ps(256.0f));
    const __m128 dv = _mm_unpacklo_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    _mm_storeu_ps(term, _mm_mul_ps(_mm_mul_ps(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i *) (q + 128 + 2 * pr))), ue2), dv));
}

// Four tokens' lane sums reduced together via hadd, matching mxfp8_terms bit-for-bit:
// (l0 + l1) + (l2 + l3) per sub-block, times 256, then (fp16 scale * UE8M0 scale) * sum, added to sum in sub-block order.
// Both sub-blocks are multiplied in one 256-bit vector before 128-bit adds so FP contraction cannot fuse mul+add into FMA.
static inline __m128 mxfp8_add_terms4(__m128 sum, __m256 a0, __m256 a1, __m256 a2, __m256 a3,
                                      __m128 dy0, __m128 dy1, __m128 ue0, __m128 ue1) {
    const __m256 dv = _mm256_mul_ps(_mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3)), _mm256_set1_ps(256.0f));
    const __m256 dy = _mm256_insertf128_ps(_mm256_castps128_ps256(dy0), dy1, 1);
    const __m256 ue = _mm256_insertf128_ps(_mm256_castps128_ps256(ue0), ue1, 1);
    const __m256 t = _mm256_mul_ps(_mm256_mul_ps(dy, ue), dv);
    return _mm_add_ps(_mm_add_ps(sum, _mm256_castps256_ps128(t)), _mm256_extractf128_ps(t, 1));
}

static inline __m128 mxfp8_load_dy4(const float * const * pt, int base, size_t off) {
    return _mm_setr_ps(pt[base + 0][off], pt[base + 1][off], pt[base + 2][off], pt[base + 3][off]);
}

// 2-4 tokens: interleave both half-blocks (pr = 0, 1) across tokens so 4, 6, or 8 independent FMA chains hide FMA latency.
#define DEFINE_MXFP8_ROW_DUAL(NT) \
static void mxfp8_row_mt_##NT(const block_mxfp8 * xr, int nb, const float * const * p, float * out_sum) { \
    const float * pt[4]; \
    for (int t = 0; t < 4; ++t) pt[t] = p[t < NT ? t : 0]; \
    __m128 sum = _mm_setzero_ps(); \
    for (int ib = 0; ib < nb; ++ib) { \
        const block_mxfp8 * x = xr + ib; \
        const size_t qoff = (size_t) ib * MXFP8_PREP_BLOCK; \
        const __m256i wa0 = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (x->qs + 0))); \
        const __m256i wb0 = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (x->qs + 32))); \
        const __m256i wl0 = _mm256_unpacklo_epi32(wa0, wb0), wh0 = _mm256_unpackhi_epi32(wa0, wb0); \
        const __m256i wa1 = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (x->qs + 64))); \
        const __m256i wb1 = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (x->qs + 96))); \
        const __m256i wl1 = _mm256_unpacklo_epi32(wa1, wb1), wh1 = _mm256_unpackhi_epi32(wa1, wb1); \
        __m256 a0[NT], a1[NT]; \
        for (int t = 0; t < NT; ++t) { a0[t] = _mm256_setzero_ps(); a1[t] = _mm256_setzero_ps(); } \
        for (int j = 0; j < 4; ++j) { \
            const __m256i s0 = (j & 1) ? wh0 : wl0; \
            const __m256i h0 = mxfp8_fp16_bits(j < 2 ? _mm256_castsi256_si128(s0) : _mm256_extracti128_si256(s0, 1)); \
            const size_t o0 = qoff + 16 * j; \
            const __m256 w00 = _mm256_cvtph_ps(_mm256_castsi256_si128(h0)); \
            for (int t = 0; t < NT; ++t) a0[t] = _mm256_fmadd_ps(w00, _mm256_loadu_ps(pt[t] + o0), a0[t]); \
            const __m256 w01 = _mm256_cvtph_ps(_mm256_extracti128_si256(h0, 1)); \
            const __m256i s1 = (j & 1) ? wh1 : wl1; \
            const __m256i h1 = mxfp8_fp16_bits(j < 2 ? _mm256_castsi256_si128(s1) : _mm256_extracti128_si256(s1, 1)); \
            const size_t o1 = qoff + 64 + 16 * j; \
            const __m256 w10 = _mm256_cvtph_ps(_mm256_castsi256_si128(h1)); \
            for (int t = 0; t < NT; ++t) a1[t] = _mm256_fmadd_ps(w10, _mm256_loadu_ps(pt[t] + o1), a1[t]); \
            for (int t = 0; t < NT; ++t) a0[t] = _mm256_fmadd_ps(w01, _mm256_loadu_ps(pt[t] + o0 + 8), a0[t]); \
            const __m256 w11 = _mm256_cvtph_ps(_mm256_extracti128_si256(h1, 1)); \
            for (int t = 0; t < NT; ++t) a1[t] = _mm256_fmadd_ps(w11, _mm256_loadu_ps(pt[t] + o1 + 8), a1[t]); \
        } \
        sum = mxfp8_add_terms4(sum, a0[0], a0[1], a0[2 < NT ? 2 : 0], a0[3 < NT ? 3 : 0], \
                               mxfp8_load_dy4(pt, 0, qoff + 128), mxfp8_load_dy4(pt, 0, qoff + 129), \
                               _mm_set1_ps(mxfp8_ue8m0_to_fp32(x->d[0])), _mm_set1_ps(mxfp8_ue8m0_to_fp32(x->d[1]))); \
        sum = mxfp8_add_terms4(sum, a1[0], a1[1], a1[2 < NT ? 2 : 0], a1[3 < NT ? 3 : 0], \
                               mxfp8_load_dy4(pt, 0, qoff + 130), mxfp8_load_dy4(pt, 0, qoff + 131), \
                               _mm_set1_ps(mxfp8_ue8m0_to_fp32(x->d[2])), _mm_set1_ps(mxfp8_ue8m0_to_fp32(x->d[3]))); \
    } \
    float tmp[4]; \
    _mm_storeu_ps(tmp, sum); \
    for (int t = 0; t < NT; ++t) out_sum[t] = tmp[t]; \
}

// 5-6 tokens: NT independent FMA chains per half-block with running sums held in two __m128 registers.
#define DEFINE_MXFP8_ROW_HI(NT) \
static void mxfp8_row_mt_##NT(const block_mxfp8 * xr, int nb, const float * const * p, float * out_sum) { \
    const float * pt[8]; \
    for (int t = 0; t < 8; ++t) pt[t] = p[t < NT ? t : 0]; \
    __m128 sum0 = _mm_setzero_ps(), sum1 = _mm_setzero_ps(); \
    for (int ib = 0; ib < nb; ++ib) { \
        const block_mxfp8 * x = xr + ib; \
        const size_t qoff = (size_t) ib * MXFP8_PREP_BLOCK; \
        for (int pr = 0; pr < 2; ++pr) { \
            const __m256i wa = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (x->qs + 64 * pr))); \
            const __m256i wb = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (x->qs + 64 * pr + 32))); \
            const __m256i wl = _mm256_unpacklo_epi32(wa, wb), wh = _mm256_unpackhi_epi32(wa, wb); \
            __m256 acc[NT]; \
            for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps(); \
            for (int j = 0; j < 4; ++j) { \
                const __m256i src = (j & 1) ? wh : wl; \
                const __m256i h = mxfp8_fp16_bits(j < 2 ? _mm256_castsi256_si128(src) : _mm256_extracti128_si256(src, 1)); \
                const size_t o = qoff + 64 * pr + 16 * j; \
                const __m256 w0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h)); \
                for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(pt[t] + o), acc[t]); \
                const __m256 w1 = _mm256_cvtph_ps(_mm256_extracti128_si256(h, 1)); \
                for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(pt[t] + o + 8), acc[t]); \
            } \
            const __m128 ue0 = _mm_set1_ps(mxfp8_ue8m0_to_fp32(x->d[2 * pr])); \
            const __m128 ue1 = _mm_set1_ps(mxfp8_ue8m0_to_fp32(x->d[2 * pr + 1])); \
            const size_t doff = qoff + 128 + 2 * pr; \
            sum0 = mxfp8_add_terms4(sum0, acc[0], acc[1], acc[2], acc[3], \
                                    mxfp8_load_dy4(pt, 0, doff), mxfp8_load_dy4(pt, 0, doff + 1), ue0, ue1); \
            sum1 = mxfp8_add_terms4(sum1, acc[4], acc[5 < NT ? 5 : 0], acc[0], acc[0], \
                                    mxfp8_load_dy4(pt, 4, doff), mxfp8_load_dy4(pt, 4, doff + 1), ue0, ue1); \
        } \
    } \
    float tmp[8]; \
    _mm_storeu_ps(tmp, sum0); \
    _mm_storeu_ps(tmp + 4, sum1); \
    for (int t = 0; t < NT; ++t) out_sum[t] = tmp[t]; \
}

DEFINE_MXFP8_ROW_DUAL(2)
DEFINE_MXFP8_ROW_DUAL(3)
DEFINE_MXFP8_ROW_DUAL(4)
DEFINE_MXFP8_ROW_HI(5)
DEFINE_MXFP8_ROW_HI(6)

#undef DEFINE_MXFP8_ROW_DUAL
#undef DEFINE_MXFP8_ROW_HI

// One token's sums over `nb` blocks of `nr` (1 or 2) rows, added to sumf[r]: each row's two half-blocks are separate
// chains, so 2 * nr chains run side by side and each weight vector is decoded right before its FMA.  A chain is
// the scalar row's chain (the same operations in the same order), and the terms add to the row sum in sub-block order.
#define MXFP8_ROWS_ONE 2
static inline void mxfp8_blocks_one(const block_mxfp8 * const * xr, int nr, int nb, const float * p, float * sumf) {
    const int nc = 2 * nr;
    for (int ib = 0; ib < nb; ++ib) {
        const float * q = p + (size_t) ib * MXFP8_PREP_BLOCK;
        __m256i wl[2 * MXFP8_ROWS_ONE], wh[2 * MXFP8_ROWS_ONE];
        __m256 acc[2 * MXFP8_ROWS_ONE];
        for (int c = 0; c < nc; ++c) {
            const uint8_t * qs = xr[c >> 1][ib].qs + 64 * (c & 1);
            const __m256i wa = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) qs));
            const __m256i wb = mxfp8_clear_nan(_mm256_loadu_si256((const __m256i *) (qs + 32)));
            wl[c] = _mm256_unpacklo_epi32(wa, wb);
            wh[c] = _mm256_unpackhi_epi32(wa, wb);
        }
        // the low and high lanes of the unpacked codes hold steps 0-1, 2-3 (wl, wh) and 4-5, 6-7 (wl, wh)
        for (int j = 0; j < 4; ++j) {
            for (int c = 0; c < nc; ++c) {
                const __m256i src = (j & 1) ? wh[c] : wl[c];
                const __m256i h = mxfp8_fp16_bits(j < 2 ? _mm256_castsi256_si128(src) : _mm256_extracti128_si256(src, 1));
                const float * qc = q + 64 * (c & 1) + 16 * j;
                const __m256 w0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h)), w1 = _mm256_cvtph_ps(_mm256_extracti128_si256(h, 1));
                acc[c] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(qc), j == 0 ? _mm256_setzero_ps() : acc[c]);
                acc[c] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(qc + 8), acc[c]);
            }
        }
        for (int r = 0; r < nr; ++r) {
            const block_mxfp8 * x = xr[r] + ib;
            float t0[4], t1[4];
            mxfp8_terms(acc[2 * r], q, 0, _mm_setr_ps(mxfp8_ue8m0_to_fp32(x->d[0]), mxfp8_ue8m0_to_fp32(x->d[1]), 0.0f, 0.0f), t0);
            mxfp8_terms(acc[2 * r + 1], q, 1, _mm_setr_ps(mxfp8_ue8m0_to_fp32(x->d[2]), mxfp8_ue8m0_to_fp32(x->d[3]), 0.0f, 0.0f), t1);
            float s = sumf[r];
            s = (s + t0[0]) + t0[1];
            s = (s + t1[0]) + t1[1];
            sumf[r] = s;
        }
    }
}

#endif

// The prepped activation of one Q8_0 row (n a multiple of 128): n / 128 * MXFP8_PREP_BLOCK floats.
void ggml_mxfp8_q8_0_prep(int n, const void * GGML_RESTRICT vy, float * GGML_RESTRICT out);
void ggml_mxfp8_q8_0_prep(int n, const void * GGML_RESTRICT vy, float * GGML_RESTRICT out) {
    assert(n % QK_MXFP8 == 0);
    const block_q8_0 * y = vy;
    for (int ib = 0; ib < n / QK_MXFP8; ++ib) mxfp8_prep_block(y + 4 * ib, out + (size_t) ib * MXFP8_PREP_BLOCK);
}

// out[t][r] for rows r in [r0, r1) of the weight rows `stride` bytes apart, `nt` <= MXFP8_MAX_TOK prepped activations
void ggml_mxfp8_q8_0_rows(int n, const void * GGML_RESTRICT vw, size_t stride, const float * const * prep, int nt, float * const * out, int r0, int r1);
void ggml_mxfp8_q8_0_rows(int n, const void * GGML_RESTRICT vw, size_t stride, const float * const * prep, int nt, float * const * out, int r0, int r1) {
    assert(n % QK_MXFP8 == 0 && nt <= MXFP8_MAX_TOK);
    if (nt <= 0 || r0 >= r1) return;
#ifdef MXFP8_ROWS_ONE
    const int nb = n / QK_MXFP8;
    if (nt == 1) {   // one token: rows two at a time through the side-by-side chains
        for (int r = r0; r < r1; r += MXFP8_ROWS_ONE) {
            const block_mxfp8 * xr[MXFP8_ROWS_ONE];
            float sumf[MXFP8_ROWS_ONE] = {0};
            xr[0] = (const block_mxfp8 *) ((const uint8_t *) vw + (size_t) r * stride);
            if (r + 1 < r1) {
                xr[1] = (const block_mxfp8 *) ((const uint8_t *) vw + (size_t) (r + 1) * stride);
                mxfp8_blocks_one(xr, 2, nb, prep[0], sumf);
                out[0][r + 1] = sumf[1];
            } else {
                mxfp8_blocks_one(xr, 1, nb, prep[0], sumf);
            }
            out[0][r] = sumf[0];
        }
        return;
    }
    for (int r = r0; r < r1; ++r) {
        const block_mxfp8 * xr = (const block_mxfp8 *) ((const uint8_t *) vw + (size_t) r * stride);
        float sumf[MXFP8_MAX_TOK];
        switch (nt) {
            case 2: mxfp8_row_mt_2(xr, nb, prep, sumf); break;
            case 3: mxfp8_row_mt_3(xr, nb, prep, sumf); break;
            case 4: mxfp8_row_mt_4(xr, nb, prep, sumf); break;
            case 5: mxfp8_row_mt_5(xr, nb, prep, sumf); break;
            case 6: mxfp8_row_mt_6(xr, nb, prep, sumf); break;
            case 7:
                mxfp8_row_mt_4(xr, nb, prep, sumf);
                mxfp8_row_mt_3(xr, nb, prep + 4, sumf + 4);
                break;
            case 8:
                mxfp8_row_mt_4(xr, nb, prep, sumf);
                mxfp8_row_mt_4(xr, nb, prep + 4, sumf + 4);
                break;
        }
        for (int t = 0; t < nt; ++t) out[t][r] = sumf[t];
    }
#else
    for (int r = r0; r < r1; r += MXFP8_MAX_ROWS) {
        const int nr = r1 - r < MXFP8_MAX_ROWS ? r1 - r : MXFP8_MAX_ROWS;
        const block_mxfp8 * xr[MXFP8_MAX_ROWS];
        float sumf[MXFP8_MAX_ROWS][MXFP8_MAX_TOK] = {{0}};
        for (int k = 0; k < nr; ++k) xr[k] = (const block_mxfp8 *) ((const uint8_t *) vw + (size_t) (r + k) * stride);
        mxfp8_blocks(xr, nr, n / QK_MXFP8, prep, nt, sumf);
        for (int k = 0; k < nr; ++k)
            for (int t = 0; t < nt; ++t) out[t][r + k] = sumf[k][t];
    }
#endif
}

void ggml_vec_dot_mxfp8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_MXFP8 == 0);
    const block_mxfp8 * x = vx;
    const block_q8_0 * y = vy;
    const int nb = n / QK_MXFP8;
    enum { kChunk = 32 };      // blocks prepped at a time, a stack buffer of 18 KB
    _Alignas(64) float prep[kChunk * MXFP8_PREP_BLOCK];
#ifdef MXFP8_ROWS_ONE
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib += kChunk) {
        const int m = nb - ib < kChunk ? nb - ib : kChunk;
        for (int j = 0; j < m; ++j) mxfp8_prep_block(y + 4 * (ib + j), prep + (size_t) j * MXFP8_PREP_BLOCK);
        const block_mxfp8 * xr = x + ib;
        mxfp8_blocks_one(&xr, 1, m, prep, &sumf);
    }
    *s = sumf;
#else
    float sumf[1][MXFP8_MAX_TOK] = {{0}};
    for (int ib = 0; ib < nb; ib += kChunk) {
        const int m = nb - ib < kChunk ? nb - ib : kChunk;
        for (int j = 0; j < m; ++j) mxfp8_prep_block(y + 4 * (ib + j), prep + (size_t) j * MXFP8_PREP_BLOCK);
        const float * p = prep;
        const block_mxfp8 * xr = x + ib;
        mxfp8_blocks(&xr, 1, m, &p, 1, sumf);
    }
    *s = sumf[0][0];
#endif
}
#endif
