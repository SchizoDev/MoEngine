// include/moengine/core/fp8_bits.hpp - zero-ggml bit conversions for the FP8/MXFP8/FP4 block formats.
//
// These are the pure scalar decoders the artifact dequantizers, the safetensors encoders and the kernels share.
// They depend on the C++ standard library only: no ggml headers, no GGUF reader.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace moengine {

// ---- NVFP4: 64 elements from a 36-byte block: `d[4]` UE4M3 sub-block scales, then `qs[32]` E2M1 codes.
// Transcribed from dequantize_row_nvfp4 (ggml-quants.c). Sub-block s (16 values) reads qs[8 s + j]: the low
// nibble is value j, the high nibble value j + 8, unlike IQ4_NL's split at 16. kvalues_fp4 holds the E2M1 values
// doubled, so the scale decode returns half of the UE4M3 value; 0x7F (NaN) decodes as 0 as in ggml. Bit 7 of a
// scale byte is ignored (0xFF is NaN too). The tensor's FP32 scale is applied by the caller.
inline constexpr int8_t kvalues_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

inline float ue4m3_to_fp32_half(uint8_t x) {
    x &= 0x7F;
    if (x == 0 || x == 0x7F) return 0.0f;
    const int e = (x >> 3) & 0xF, m = x & 0x7;
    const float raw = e == 0 ? std::ldexp((float)m, -9) : std::ldexp(1.0f + (float)m / 8.0f, e - 7);
    return raw * 0.5f;
}

inline void dequantize_nvfp4(const uint8_t* block, float* out) {
    const uint8_t* d = block;
    const uint8_t* qs = block + 4;
    for (int s = 0; s < 4; ++s) {
        const float sc = ue4m3_to_fp32_half(d[s]);
        for (int j = 0; j < 8; ++j) {
            out[16 * s + j] = (float)kvalues_fp4[qs[8 * s + j] & 0x0F] * sc;
            out[16 * s + j + 8] = (float)kvalues_fp4[qs[8 * s + j] >> 4] * sc;
        }
    }
}

// ---- MXFP4: 32 elements from a 17-byte block { uint8 e (E8M0); uint8 qs[16] }, transcribed from
// dequantize_row_mxfp4 and ggml_e8m0_to_fp32_half (ggml): d = 2^(e - 128) (half the scale, the e2m1 values being
// doubled), low nibble element j, high nibble j + 16.
inline float e8m0_to_fp32_half(uint8_t x) {
    const uint32_t bits = x < 2 ? 0x00200000u << x : (uint32_t)(x - 1) << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float ue8m0_to_fp32(uint8_t x) {
    if (x == 0xFFu) return 0.0f;
    const uint32_t bits = x == 0u ? 0x00400000u : ((uint32_t) x << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float e4m3_to_fp32(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 0x7;
    if (e == 15 && m == 7) return 0.0f;
    const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m * 0.125f, e - 7);
    return (b & 0x80) ? -v : v;
}

/// Nearest E4M3 code of a finite non-negative value, ties to even, saturating at 448 (`e4m3_to_fp32`'s inverse).
inline uint8_t e4m3_encode_magnitude(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u &= 0x7fffffffu;
    if (u >= 0x43e00000u) return 0x7Eu;   // >= 448
    if (u < 0x3a800000u) return 0u;       // < 2^-10 (half the smallest subnormal): rounds to 0
    const uint32_t exp_bits = u >> 23;
    if (exp_bits == 0u) return 0u;        // an f32 subnormal is far below E4M3's range
    const int e = (int) exp_bits - 127;
    const uint32_t mant = u & 0x7fffffu;
    if (e >= -6) {
        uint32_t m3 = (mant + (1u << 19) - 1u + ((mant >> 20) & 1u)) >> 20;
        int ec = e + 7;
        if (m3 == 8u) {
            m3 = 0u;
            ++ec;
        }
        return (uint8_t) ((ec << 3) | (int) m3);
    }
    if (e < -10) return 0u;
    const int shift = 14 - e;   // 21..24
    const uint32_t sig = 0x800000u | mant;
    const uint32_t q = (sig + (1u << (shift - 1)) - 1u + ((sig >> shift) & 1u)) >> shift;
    return (uint8_t) q;
}

/// Nearest E4M3 code of a finite value, ties to even, saturating at 448; -0 becomes +0.
inline uint8_t e4m3_encode(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const bool neg = (u >> 31) != 0;
    uint8_t mag = e4m3_encode_magnitude(x);
    if (mag == 0u) return 0u;
    return (uint8_t) (mag | (neg ? 0x80u : 0u));
}

inline void dequantize_mxfp8(const uint8_t* block, float* out) {
    const uint8_t* d = block;
    const uint8_t* qs = block + 4;
    for (int s = 0; s < 4; ++s) {
        const float sc = ue8m0_to_fp32(d[s]);
        for (int j = 0; j < 32; ++j) out[32 * s + j] = e4m3_to_fp32(qs[32 * s + j]) * sc;
    }
}

inline void dequantize_mxfp4(const uint8_t* block, float* out) {
    const float d = e8m0_to_fp32_half(block[0]);
    const uint8_t* qs = block + 1;
    for (int j = 0; j < 16; ++j) {
        out[j] = (float)kvalues_fp4[qs[j] & 0x0F] * d;
        out[j + 16] = (float)kvalues_fp4[qs[j] >> 4] * d;
    }
}

}  // namespace moengine
