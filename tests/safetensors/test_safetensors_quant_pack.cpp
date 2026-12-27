// tests/safetensors/test_safetensors_quant_pack.cpp - the encoders a checkpoint loader packs weights with, each checked
// against an independent decoder of the published layout: Q8_0 (ggml 8), NVFP4 (40), F8_E4M3 (44), NVFP4_PLANES (45) and
// MXFP8 (46).
#include "moengine/kernels/f16_bits.hpp"
#include "moengine/kernels/nvfp4_planes.hpp"
#include "moengine/safetensors/quant_pack.hpp"

#include "moengine/safetensors/dequant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace moengine::safetensors;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            ++g_fail;                                                                \
        }                                                                            \
    } while (0)

constexpr float kE2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                             -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

void test_bf16() {
    // a value BF16 holds exactly round-trips; a value it cannot is rounded to nearest even
    CHECK(bf16_to_f32(f32_to_bf16(1.0f)) == 1.0f);
    CHECK(bf16_to_f32(f32_to_bf16(-2.5f)) == -2.5f);
    CHECK(bf16_to_f32(f32_to_bf16(0.0f)) == 0.0f);
    const float exact = 1.0f + 1.0f / 128.0f;                 // one BF16 mantissa step
    CHECK(f32_to_bf16(exact) == 0x3F81);
    // a quarter of a step above 1.0 is the tie between 1.0 and 1 + 1/128: to even (1.0)
    CHECK(f32_to_bf16(1.0f + 1.0f / 512.0f) == 0x3F80);
    for (int i = -1000; i <= 1000; ++i) {
        const float v = (float) i * 0.017f;
        CHECK(std::fabs(bf16_to_f32(f32_to_bf16(v)) - v) <= std::fabs(v) / 128.0f + 1e-30f);
    }
}

void test_q8_0() {
    CHECK(q8_0_bytes(64) == 68);
    CHECK(q8_0_bytes(0) == 0);
    CHECK(q8_0_bytes(48) == 0);                               // not whole blocks: the kernels cannot read it

    std::vector<float> w(64);
    for (int i = 0; i < 64; ++i) w[(size_t) i] = (float) (i - 32) * 0.25f;
    std::vector<uint8_t> q8(68);
    q8_0_encode(w.data(), 64, q8.data());
    double worst = 0.0;
    for (int b = 0; b < 2; ++b) {
        // the block's own layout, read back independently: fp16 d, then 32 signed codes
        uint16_t dh;
        std::memcpy(&dh, q8.data() + (size_t) b * 34, 2);
        const float d = moengine::kernels::f32_from_f16(dh);
        CHECK(d > 0.0f);
        for (int i = 0; i < 32; ++i) {
            const int8_t c = (int8_t) q8[(size_t) b * 34 + 2 + (size_t) i];
            worst = std::max(worst, std::fabs((double) d * (double) c - (double) w[(size_t) (b * 32 + i)]));
        }
    }
    CHECK(worst <= 2.0 * 0.0625);                             // within one step of the block's own scale
}

void test_nvfp4() {
    CHECK(nvfp4_row_bytes(64) == 36);
    CHECK(nvfp4_row_bytes(128) == 72);
    CHECK(nvfp4_row_bytes(48) == 0);

    // ModelOpt's codes and UE4M3 scales of a 2 x 64 matrix, repacked into the engine's blocks
    const int64_t rows = 2, cols = 64;
    std::vector<uint8_t> codes((size_t) (rows * cols / 2)), scales((size_t) (rows * cols / 16));
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = (uint8_t) (i * 7 + 3);
    for (size_t i = 0; i < scales.size(); ++i) scales[i] = (uint8_t) (i * 13 + 1);
    std::vector<uint8_t> blocks((size_t) (rows * nvfp4_row_bytes(cols)));
    for (int64_t r = 0; r < rows; ++r)
        nvfp4_repack_row(codes.data() + (size_t) (r * cols / 2), scales.data() + (size_t) (r * cols / 16), cols,
                         blocks.data() + (size_t) (r * nvfp4_row_bytes(cols)));

    // the oracle: code (r, v) x scale (r, v / 16), both read from the checkpoint's own arrays
    double worst = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* row = blocks.data() + (size_t) (r * nvfp4_row_bytes(cols));
        for (int64_t b = 0; b < cols / kNvfp4Block; ++b) {
            const uint8_t* blk = row + b * kNvfp4Bytes;
            float out[64];
            moengine::dequantize_nvfp4(blk, out);
            for (int64_t s = 0; s < 4; ++s) {
                const int64_t sub = b * 4 + s;
                const float want_scale = moengine::e4m3_to_fp32((uint8_t) (scales[(size_t) (r * cols / 16 + sub)] & 0x7F));
                for (int64_t j = 0; j < 16; ++j) {
                    const int64_t v = b * kNvfp4Block + s * kNvfp4Sub + j;
                    const uint8_t code = (uint8_t) ((codes[(size_t) (r * cols / 2 + v / 2)] >> ((v & 1) * 4)) & 0xF);
                    const double want = (double) kE2M1[code] * (double) want_scale;
                    const double got = (double) out[s * kNvfp4Sub + j];
                    worst = std::max(worst, std::fabs(got - want));
                }
            }
        }
    }
    CHECK(worst == 0.0);                                     // a bit-preserving repack

    // a matrix quantized here: the block scales and the codes decode back within one E2M1 step
    std::vector<float> w((size_t) (rows * cols));
    for (int64_t i = 0; i < rows * cols; ++i) w[(size_t) i] = (float) (((i * 37) % 101) - 50) * 0.031f;
    std::vector<uint8_t> qcodes, qscales;
    const float tail = nvfp4_quantize(w.data(), rows, cols, qcodes, qscales);
    float amax = 0.0f;
    for (float v : w) amax = std::max(amax, std::fabs(v));
    CHECK(std::fabs(tail - amax / (6.0f * 448.0f)) <= 1e-9f);
    double worst_q = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        std::vector<uint8_t> packed((size_t) nvfp4_row_bytes(cols));
        nvfp4_repack_row(qcodes.data() + (size_t) (r * cols / 2), qscales.data() + (size_t) (r * cols / 16), cols,
                         packed.data());
        for (int64_t b = 0; b < cols / kNvfp4Block; ++b) {
            float out[64];
            moengine::dequantize_nvfp4(packed.data() + (size_t) (b * kNvfp4Bytes), out);
            for (int64_t j = 0; j < kNvfp4Block; ++j) {
                const double value = (double) out[j] * (double) tail;
                worst_q = std::max(worst_q, std::fabs(value - (double) w[(size_t) (r * cols + b * kNvfp4Block + j)]));
            }
        }
    }
    CHECK(worst_q <= 0.3);                                  // one E2M1 step of the matrix's own scale

    // the E4M3 scale encoder: nearest, saturating, an exact tie to the even code
    CHECK(e4m3_code(0.0f) == 0);
    CHECK(e4m3_code(448.0f) == 0x7E);
    CHECK(e4m3_code(1000.0f) == 0x7E);                       // saturated
    CHECK(e4m3_code(0.0625f) == 0x18);                       // 1.0 x 2^-4, an exact E4M3 value
    CHECK(e4m3_code(0.5f * (moengine::e4m3_to_fp32(0x38) + moengine::e4m3_to_fp32(0x39))) == 0x38);   // tie -> even
}

void test_f8() {
    // one FP32 scale a matrix: the largest magnitude maps to 448
    std::vector<float> w(16);
    for (int i = 0; i < 16; ++i) w[(size_t) i] = (float) (i - 8) * 7.5f;
    const float scale = f8_e4m3_scale(448.0f);
    CHECK(scale == 1.0f);
    CHECK(f8_e4m3_scale(0.0f) == 1.0f);                      // a matrix of zeros keeps a usable scale
    std::vector<uint8_t> codes(16);
    f8_e4m3_encode(w.data(), 16, 7.5f, codes.data());
    for (int i = 0; i < 16; ++i) {
        const float got = moengine::e4m3_to_fp32(codes[(size_t) i]) * 7.5f;
        CHECK(std::fabs(got - w[(size_t) i]) <= 7.5f * 0.0625f + 1e-6f);
    }
    CHECK(codes[8] == 0x00);                                 // a zero keeps a positive zero
    CHECK((codes[7] & 0x80) != 0 && (codes[9] & 0x80) == 0);
    // saturating: a value past 448 x scale takes the largest finite code
    const float big = 1000.0f;
    f8_e4m3_encode(&big, 1, 1.0f, codes.data());
    CHECK(codes[0] == 0x7E);
    // per-row scales: each row's own largest magnitude
    std::vector<float> rows = {1.0f, -2.0f, 4.0f, 4.0f, 8.0f, 16.0f};
    std::vector<float> row_scales = {f8_e4m3_scale(4.0f), f8_e4m3_scale(16.0f)};
    CHECK(row_scales[0] == 4.0f / 448.0f && row_scales[1] == 16.0f / 448.0f);
    std::vector<uint8_t> row_codes(6);
    f8_e4m3_encode(rows.data(), 3, row_scales[0], row_codes.data());
    f8_e4m3_encode(rows.data() + 3, 3, row_scales[1], row_codes.data() + 3);
    for (int r = 0; r < 2; ++r) {
        const float sc = row_scales[r];
        for (int j = 0; j < 3; ++j) {
            const float got = moengine::e4m3_to_fp32(row_codes[(size_t) (r * 3 + j)]) * sc;
            CHECK(std::fabs(got - rows[(size_t) (r * 3 + j)]) <= sc * 0.0625f + 1e-6f);
        }
        // a row's largest magnitude is 448 in its own scale, i.e. the largest finite code
        CHECK(row_codes[(size_t) (r * 3 + 2)] == 0x7E);
    }
}

void test_nvfp4_planes() {
    const int64_t rows = 128, K = 256;
    CHECK(nvfp4_planes_bytes(rows, K) == (uint64_t) rows * K / 64 * 36);
    CHECK(nvfp4_planes_bytes(64, K) == 0);                   // rows not in 128s
    CHECK(nvfp4_planes_bytes(rows, 192) == 0);               // K not in 256s

    std::vector<float> w((size_t) (rows * K));
    for (int64_t i = 0; i < rows * K; ++i) w[(size_t) i] = (float) (((i * 29) % 251) - 125) * 0.002f;
    std::vector<uint8_t> planes((size_t) nvfp4_planes_bytes(rows, K));
    const float scale = nvfp4_planes_encode(w.data(), rows, K, planes.data());
    float amax = 0.0f;
    for (float v : w) amax = std::max(amax, std::fabs(v));
    CHECK(std::fabs(scale - amax / (6.0f * 448.0f)) <= 1e-9f);

    // the oracle reads the planes the documented way: value 2i in the low nibble of byte i, the scale of value v at
    // kernels::nvfp4p::scale_index(row, v / 16)
    const uint64_t scale_at = moengine::kernels::nvfp4p::scale_offset(rows, K);
    double worst = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* code_row = planes.data() + (uint64_t) r * (uint64_t) (K / 2);
        for (int64_t v = 0; v < K; ++v) {
            const uint8_t byte = code_row[v / 2];
            const uint8_t code = (uint8_t) ((byte >> ((v & 1) * 4)) & 0xF);
            const uint8_t sc = planes[scale_at + (uint64_t) moengine::kernels::nvfp4p::scale_index(r, v / 16, K)];
            const double got = (double) kE2M1[code] * moengine::e4m3_to_fp32((uint8_t) (sc & 0x7F)) * (double) scale;
            worst = std::max(worst, std::fabs(got - (double) w[(size_t) (r * K + v)]));
        }
    }
    // a 4-bit code with a shared 16-value scale: within a sixteenth of the block's own scale
    CHECK(worst <= (double) amax / 4.0);

    // every scale tile byte is a finite UE4M3 code (0x7F, the NaN, never appears)
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t g = 0; g < K / 16; ++g) {
            const uint8_t sc = planes[scale_at + (uint64_t) moengine::kernels::nvfp4p::scale_index(r, g, K)];
            CHECK((sc & 0x7F) != 0x7F);
        }
}

void test_mxfp8() {
    CHECK(mxfp8_row_bytes(128) == 132);
    CHECK(mxfp8_row_bytes(256) == 264);
    CHECK(mxfp8_row_bytes(196) == 0);

    const int64_t rows = 2, cols = 256;
    std::vector<uint8_t> codes((size_t) (rows * cols)), scales((size_t) (rows * cols / 32));
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = (uint8_t) (i % 0x7E);
    for (size_t i = 0; i < scales.size(); ++i) scales[i] = (uint8_t) (120 + i % 8);
    std::vector<uint8_t> blocks((size_t) (rows * mxfp8_row_bytes(cols)));
    for (int64_t r = 0; r < rows; ++r)
        mxfp8_repack_row(codes.data() + (size_t) (r * cols), scales.data() + (size_t) (r * cols / 32), cols,
                         blocks.data() + (size_t) (r * mxfp8_row_bytes(cols)));

    double worst = 0.0;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t b = 0; b < cols / kMxfp8Block; ++b) {
            const uint8_t* blk = blocks.data() + (size_t) (r * mxfp8_row_bytes(cols) + b * kMxfp8Bytes);
            float out[128];
            moengine::dequantize_mxfp8(blk, out);
            // the block is the four UE8M0 scales of its 32-value sub-blocks, then its 128 codes
            for (int64_t s = 0; s < 4; ++s) {
                CHECK(blk[s] == scales[(size_t) (r * cols / 32 + b * 4 + s)]);
                const double sc = moengine::ue8m0_to_fp32(blk[s]);
                for (int64_t j = 0; j < 32; ++j) {
                    const uint8_t code = blk[4 + s * 32 + j];
                    CHECK(code == codes[(size_t) (r * cols + b * kMxfp8Block + s * 32 + j)]);
                    const double want = (double) moengine::e4m3_to_fp32(code) * sc;
                    worst = std::max(worst, std::fabs((double) out[s * 32 + j] - want));
                }
            }
        }
    CHECK(worst == 0.0);                                     // a bit-preserving repack
}

}  // namespace

int main() {
    test_bf16();
    test_q8_0();
    test_nvfp4();
    test_f8();
    test_nvfp4_planes();
    test_mxfp8();
    if (g_fail == 0) std::printf("safetensors quant pack: OK\n");
    return g_fail == 0 ? 0 : 1;
}
