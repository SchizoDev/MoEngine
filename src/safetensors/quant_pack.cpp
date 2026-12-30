// src/safetensors/quant_pack.cpp - the checkpoint loaders' value conversions and block encoders.  See the header.
#include "moengine/safetensors/quant_pack.hpp"

#include "moengine/core/fp8_bits.hpp"
#include "moengine/kernels/f16_bits.hpp"
#include "moengine/kernels/nvfp4_planes.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace moengine::safetensors {
namespace {

constexpr int kE4M3Last = 0x7E;   // the largest finite E4M3 code (0x7F is NaN)

/// The E4M3 code values a scale rounds to, by code (all finite positive codes, ascending).
const std::vector<float>& e4m3_pos() {
    static const std::vector<float> t = [] {
        std::vector<float> v;
        for (int code = 0; code <= kE4M3Last; ++code) v.push_back(moengine::e4m3_to_fp32((uint8_t) code));
        return v;
    }();
    return t;
}

/// The E2M1 code values, by code (`dequant`'s kvalues_fp4 halved: the table holds them doubled for the block decoder).
constexpr float kE2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                             -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
/// The decision points between neighbouring E2M1 magnitudes.
constexpr float kE2M1Mid[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};

/// Non-negative values -> UE4M3 codes to nearest, an exact tie to the even code, saturating at 448.
int ue4m3_code(float x) {
    const std::vector<float>& pos = e4m3_pos();
    if (!std::isfinite(x) || x <= 0.0f) return 0;
    const float v = std::min(x, pos[kE4M3Last]);
    // the first code whose value is at least v, kept inside the table's ends
    int i = (int) (std::lower_bound(pos.begin(), pos.end(), v) - pos.begin());
    i = std::clamp(i, 1, kE4M3Last);
    const float lo = pos[i - 1], hi = pos[i];
    const bool up = (v - lo > hi - v) || (v - lo == hi - v && (i & 1) == 0);
    return up ? i : i - 1;
}

/// Values -> E2M1 codes to nearest, an exact tie to the even code, saturating (as `checkpoint.e2m1_round`).
int e2m1_code(float x) {
    const float a = std::fabs(x);
    int c = 0;
    while (c < 7 && a > kE2M1Mid[c]) ++c;
    if (c < 7 && a == kE2M1Mid[c] && (c & 1)) ++c;
    return c | (x < 0.0f && c > 0 ? 8 : 0);
}

uint8_t nib(const uint8_t* codes, int64_t v) { return (uint8_t) ((codes[v / 2] >> ((v & 1) * 4)) & 0xF); }

}  // namespace

// ---- values -----------------------------------------------------------------------------------------------------------------
uint16_t f32_to_bf16(float v) {
    uint32_t b;
    std::memcpy(&b, &v, 4);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((b >> 16) | 0x0040u);
    const uint32_t lsb = (b >> 16) & 1u;
    return (uint16_t) ((b + 0x7FFFu + lsb) >> 16);
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---- Q8_0 -------------------------------------------------------------------------------------------------------------------
uint64_t q8_0_bytes(int64_t n) { return n > 0 && n % kQ8Block == 0 ? (uint64_t) n / kQ8Block * kQ8Bytes : 0; }

void q8_0_encode(const float* x, int64_t n, uint8_t* out) {
    for (int64_t b = 0; b < n / kQ8Block; ++b) {
        const float* src = x + b * kQ8Block;
        float amax = 0.0f;
        for (int i = 0; i < kQ8Block; ++i)
            if (std::fabs(src[i]) > amax) amax = std::fabs(src[i]);
        const uint16_t dh = kernels::f16_from_f32(amax / 127.0f);
        const float back = kernels::f32_from_f16(dh);
        uint8_t* o = out + (uint64_t) b * kQ8Bytes;
        std::memcpy(o, &dh, 2);
        int8_t* q = (int8_t*) (o + 2);
        for (int i = 0; i < kQ8Block; ++i) {
            const double v = back != 0.0f ? std::nearbyint((double) src[i] / (double) back) : 0.0;
            q[i] = (int8_t) (v < -127.0 ? -127.0 : v > 127.0 ? 127.0 : v);
        }
    }
}

// ---- NVFP4 blocks (type 40) -------------------------------------------------------------------------------------------------
uint64_t nvfp4_row_bytes(int64_t cols) {
    return cols > 0 && cols % kNvfp4Block == 0 ? (uint64_t) cols / kNvfp4Block * kNvfp4Bytes : 0;
}

void nvfp4_repack_row(const uint8_t* codes, const uint8_t* scales, int64_t cols, uint8_t* out) {
    for (int64_t b = 0; b < cols / kNvfp4Block; ++b) {
        uint8_t* blk = out + b * kNvfp4Bytes;
        std::memcpy(blk, scales + b * 4, 4);
        for (int64_t s = 0; s < 4; ++s)
            for (int64_t j = 0; j < 8; ++j) {
                const int64_t v = b * kNvfp4Block + s * kNvfp4Sub + j;
                blk[4 + s * 8 + j] = (uint8_t) (nib(codes, v) | (uint8_t) (nib(codes, v + 8) << 4));
            }
    }
}

float nvfp4_quantize(const float* w, int64_t rows, int64_t cols, std::vector<uint8_t>& codes,
                     std::vector<uint8_t>& scales) {
    const int64_t n = rows * cols;
    float amax = 0.0f;
    for (int64_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(w[i]));
    const float s2 = amax > 0.0f ? amax / (6.0f * 448.0f) : 1.0f;
    const int64_t groups = cols / kNvfp4Sub;
    codes.assign((size_t) (n / 2), 0);
    scales.assign((size_t) (rows * groups), 0);
    std::vector<uint8_t> code_row((size_t) cols);
    for (int64_t r = 0; r < rows; ++r) {
        const float* row = w + r * cols;
        for (int64_t g = 0; g < groups; ++g) {
            const float* blk = row + g * kNvfp4Sub;
            float bmax = 0.0f;
            for (int64_t j = 0; j < kNvfp4Sub; ++j) bmax = std::max(bmax, std::fabs(blk[j]));
            const float sc = std::max(bmax / 6.0f / s2, std::exp2(-9.0f));
            const uint8_t sc8 = e4m3_code(sc);
            scales[(size_t) (r * groups + g)] = sc8;
            const float div = moengine::e4m3_to_fp32(sc8) * s2;
            for (int64_t j = 0; j < kNvfp4Sub; ++j) {
                const float q = div != 0.0f ? blk[j] / div : 0.0f;
                int mag = 0;
                const float a = std::fabs(q);
                while (mag < 7 && a > kE2M1Mid[mag]) ++mag;
                code_row[(size_t) (g * kNvfp4Sub + j)] = (uint8_t) (mag | (q < 0.0f ? 8 : 0));
            }
        }
        for (int64_t i = 0; i < cols; i += 2)
            codes[(size_t) (r * cols / 2 + i / 2)] = (uint8_t) (code_row[(size_t) i] | (code_row[(size_t) (i + 1)] << 4));
    }
    return s2;
}

uint8_t e4m3_code(float x) { return moengine::e4m3_encode_magnitude(x); }

// ---- F8_E4M3 (type 44) ------------------------------------------------------------------------------------------------------
float f8_e4m3_scale(float amax) { return amax > 0.0f ? amax / 448.0f : 1.0f; }

void f8_e4m3_encode(const float* values, int64_t n, float scale, uint8_t* out) {
    for (int64_t i = 0; i < n; ++i) {
        const float q = scale != 0.0f ? values[i] / scale : 0.0f;
        const uint8_t mag = e4m3_code(std::fabs(q));
        out[i] = (uint8_t) (mag | (q < 0.0f && mag > 0 ? 0x80 : 0));
    }
}

// ---- NVFP4_PLANES (type 45) -------------------------------------------------------------------------------------------------
uint64_t nvfp4_planes_bytes(int64_t rows, int64_t K) {
    return kernels::nvfp4p::fits(rows, K) && K % kNvfp4PlanesWidth == 0 ? (uint64_t) kernels::nvfp4p::bytes(rows, K) : 0;
}

float nvfp4_planes_encode(const float* w, int64_t rows, int64_t K, uint8_t* out) {
    if (rows <= 0 || K <= 0 || K % kNvfp4PlanesWidth != 0 ||
        rows > std::numeric_limits<int64_t>::max() / K) return 1.0f;
    float amax = 0.0f;
    const int64_t total = rows * K;
    for (int64_t i = 0; i < total; ++i) {
        if (std::isfinite(w[i])) amax = std::max(amax, std::fabs(w[i]));
    }
    const float gs = amax > 0.0f ? amax / (6.0f * 448.0f) : 1.0f;
    const std::vector<float>& pos = e4m3_pos();
    const uint64_t scale_at = kernels::nvfp4p::scale_offset(rows, K);
    const int64_t groups = K / kNvfp4Sub;
    // the codes take the first half of the buffer: value 2i in the low nibble of byte i, 2i + 1 in the high one
    for (int64_t r = 0; r < rows; ++r) {
        const float* row = w + r * K;
        uint8_t* dst = out + (uint64_t) r * (uint64_t) (K / 2);
        for (int64_t g = 0; g < groups; ++g) {
            const float* blk = row + g * kNvfp4Sub;
            float bmax = 0.0f;
            for (int64_t j = 0; j < kNvfp4Sub; ++j) bmax = std::max(bmax, std::fabs(blk[j]));
            // the scale of least squared error among the UE4M3 codes near amax / 6, the first one when tied
            const int base = ue4m3_code(bmax / (6.0f * gs));
            int best = base;
            float best_err = std::numeric_limits<float>::infinity();
            for (int step = 0; step <= 16; ++step) {
                // |offset| ascending, and the negative one first: 0, -1, +1, -2, +2, ...
                for (int sign = -1; sign <= 1; sign += 2) {
                    if (step == 0 && sign > 0) continue;
                    const int offset = sign * step;
                    if (offset < -8 || offset > 16) continue;
                    const int code = std::clamp(base + offset, 0, kE4M3Last);
                    const float sd = pos[code] * gs;
                    const float inv = sd > 0.0f ? 1.0f / sd : 0.0f;
                    float err = 0.0f;
                    for (int64_t j = 0; j < kNvfp4Sub; ++j) {
                        const float d = kE2M1[e2m1_code(blk[j] * inv)] * sd - blk[j];
                        err += d * d;
                    }
                    if (err < best_err) {
                        best_err = err;
                        best = code;
                    }
                }
            }
            const float sd = pos[best] * gs;
            const float inv = sd > 0.0f ? 1.0f / sd : 0.0f;
            for (int64_t b = 0; b < kNvfp4Sub; b += 2) {
                const uint8_t lo = (uint8_t) e2m1_code(blk[b] * inv);
                const uint8_t hi = (uint8_t) e2m1_code(blk[b + 1] * inv);
                dst[g * kNvfp4Sub / 2 + b / 2] = (uint8_t) (lo | (hi << 4));
            }
            out[scale_at + (uint64_t) kernels::nvfp4p::scale_index(r, g, K)] = (uint8_t) best;
        }
    }
    return gs;
}

// ---- MXFP8 (type 46) --------------------------------------------------------------------------------------------------------
uint64_t mxfp8_row_bytes(int64_t cols) {
    return cols > 0 && cols % kMxfp8Block == 0 ? (uint64_t) cols / kMxfp8Block * kMxfp8Bytes : 0;
}

void mxfp8_repack_row(const uint8_t* codes, const uint8_t* scales, int64_t cols, uint8_t* out) {
    for (int64_t b = 0; b < cols / kMxfp8Block; ++b) {
        uint8_t* blk = out + b * kMxfp8Bytes;
        std::memcpy(blk, scales + b * 4, 4);
        std::memcpy(blk + 4, codes + b * kMxfp8Block, (size_t) kMxfp8Block);
    }
}

}  // namespace moengine::safetensors
