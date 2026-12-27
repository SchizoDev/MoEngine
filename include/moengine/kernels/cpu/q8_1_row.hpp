// include/moengine/kernels/cpu/q8_1_row.hpp - CPU q8_1 row quantizer matching the GPU kernels bit for bit.
//
// Block layout (36 bytes per 32 values): { fp16 d; fp16 s; int8 qs[32] }, the same as Q81 in the GPU kernels.
// The scale and sum are held to the finite fp16 range (moengine/kernels/q8_1_finite.hpp's rule), and quantization uses
// the same reciprocal multiply and round-to-nearest-even as the GPU warp quantizer.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace moengine::kernels::cpu {

inline float q8_1_finite_host(float v) {
    return std::fabs(v) > 65504.0f ? std::copysign(65504.0f, v) : v;
}

// IEEE-754 float32 -> float16 round-to-nearest-even.
inline uint16_t f32_to_f16_rne(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int exp = static_cast<int>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t out = (mant + round_bit - 1 + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | out);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    uint32_t round = (mant + 0x00000fffu + ((mant >> 13) & 1u)) >> 13;
    if (round == 0x400u) {
        round = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | round);
}

/// Quantize one FP32 row of `cols` (a multiple of 32) into Q8_1 blocks (36 bytes per 32 values).
inline void quantize_f32_q8_1_row(const float* src, int cols, uint8_t* dst) {
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[i]));
        const float d = q8_1_finite_host(amax / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint8_t* blk = dst + static_cast<size_t>(b) * 36;
        const uint16_t dh = f32_to_f16_rne(d);
        std::memcpy(blk, &dh, 2);
        int8_t* qs = reinterpret_cast<int8_t*>(blk + 4);
        int sum = 0;
        for (int i = 0; i < 32; ++i) {
            int q = static_cast<int>(std::lrintf(x[i] * inv_d));
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            qs[i] = static_cast<int8_t>(q);
            sum += q;
        }
        const float s = q8_1_finite_host(static_cast<float>(sum) * d);
        const uint16_t sh = f32_to_f16_rne(s);
        std::memcpy(blk + 2, &sh, 2);
    }
}

}  // namespace moengine::kernels::cpu
