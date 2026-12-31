// include/moengine/core/quant_types.hpp - format-neutral tensor type helpers: GGUF/ggml type names and block
// geometry (values and bytes per block), Q8_1 activation sizing and the EXL3 type classification, with no
// dependency on the ggml headers or any model loader.
#pragma once

#include <cstddef>
#include <cstdint>

namespace moengine::core {

struct QuantTypeGeometry {
    int64_t block_elems = 0;
    size_t block_bytes = 0;
};

/// Display name of a tensor type id.
inline constexpr const char* quant_type_name(uint32_t t) noexcept {
    switch (t) {
    case 0:   return "F32";
    case 1:   return "F16";
    case 2:   return "Q4_0";
    case 3:   return "Q4_1";
    case 6:   return "Q5_0";
    case 7:   return "Q5_1";
    case 8:   return "Q8_0";
    case 9:   return "Q8_1";
    case 10:  return "Q2_K";
    case 11:  return "Q3_K";
    case 12:  return "Q4_K";
    case 13:  return "Q5_K";
    case 14:  return "Q6_K";
    case 15:  return "Q8_K";
    case 16:  return "IQ2_XXS";
    case 17:  return "IQ2_XS";
    case 18:  return "IQ3_XXS";
    case 19:  return "IQ1_S";
    case 20:  return "IQ4_NL";
    case 21:  return "IQ3_S";
    case 22:  return "IQ2_S";
    case 23:  return "IQ4_XS";
    case 24:  return "I8";
    case 29:  return "IQ1_M";
    case 30:  return "BF16";
    case 34:  return "TQ1_0";
    case 35:  return "TQ2_0";
    case 39:  return "MXFP4";
    case 40:  return "NVFP4";
    case 41:  return "Q1_0";
    case 42:  return "Q2_0";
    case 44:  return "F8_E4M3";
    case 45:  return "NVFP4_PLANES";
    case 46:  return "MXFP8";
    case 47:  return "FP8_B128";
    // EXL3 mul1 experts: 160 + 2 K
    case 162: return "EXL3_1";
    case 163: return "EXL3_1_5";
    case 164: return "EXL3_2";
    case 165: return "EXL3_2_5";
    case 166: return "EXL3_3";
    case 167: return "EXL3_3_5";
    case 168: return "EXL3_4";
    case 170: return "EXL3_5";
    case 172: return "EXL3_6";
    case 174: return "EXL3_7";
    case 176: return "EXL3_8";
    // EXL3 n-gram rows: 180 + K
    case 181: return "EXL3R_1";
    case 182: return "EXL3R_2";
    case 183: return "EXL3R_3";
    case 184: return "EXL3R_4";
    case 185: return "EXL3R_5";
    case 186: return "EXL3R_6";
    case 187: return "EXL3R_7";
    case 188: return "EXL3R_8";
    default:  return "?";
    }
}

/// Legacy alias for quant_type_name().
inline constexpr const char* ggml_type_name(uint32_t t) noexcept { return quant_type_name(t); }

/// Block geometry of a GGUF tensor type id (the same numbers as gguf_reader's block_geometry and ggml's type table).
/// An unknown id gives {0, 0}.
inline constexpr QuantTypeGeometry quant_type_geometry(uint32_t type) noexcept {
    switch (type) {
    case 0:   return {1, 4};     // F32
    case 1:   return {1, 2};     // F16
    case 2:   return {32, 18};   // Q4_0
    case 3:   return {32, 20};   // Q4_1
    case 6:   return {32, 22};   // Q5_0
    case 7:   return {32, 24};   // Q5_1
    case 8:   return {32, 34};   // Q8_0
    case 9:   return {32, 36};   // Q8_1
    case 10:  return {256, 84};  // Q2_K
    case 11:  return {256, 110}; // Q3_K
    case 12:  return {256, 144}; // Q4_K
    case 13:  return {256, 176}; // Q5_K
    case 14:  return {256, 210}; // Q6_K
    case 15:  return {256, 292}; // Q8_K
    case 16:  return {256, 66};  // IQ2_XXS
    case 17:  return {256, 74};  // IQ2_XS
    case 18:  return {256, 98};  // IQ3_XXS
    case 19:  return {256, 50};  // IQ1_S
    case 20:  return {32, 18};   // IQ4_NL
    case 21:  return {256, 110}; // IQ3_S
    case 22:  return {256, 82};  // IQ2_S
    case 23:  return {256, 136}; // IQ4_XS
    case 24:  return {1, 1};     // I8
    case 29:  return {256, 56};  // IQ1_M
    case 30:  return {1, 2};     // BF16
    case 39:  return {32, 17};   // MXFP4
    case 40:  return {64, 36};   // NVFP4
    case 42:  return {64, 18};   // Q2_0
    case 44:  return {1, 1};     // F8_E4M3
    case 45:  return {64, 36};   // NVFP4_PLANES
    case 46:  return {128, 132}; // MXFP8
    case 47:  return {128, 132}; // FP8_B128
    default:  return {0, 0};
    }
}

/// Bytes per block of a GGUF tensor type id (0 for an unknown id).
inline constexpr size_t quant_type_bytes(uint32_t type) noexcept { return quant_type_geometry(type).block_bytes; }

// ---- EXL3 mul1 types (ExLlamaV3's trellis format; the CPU and GPU kernels are keyed by these ids)
inline constexpr int kExl3TypeBase = 160;

/// Types kExl3TypeBase + 2 K for K = 1 .. 8 and 1.5 / 2.5 / 3.5.
inline bool exl3_supported(int type) noexcept {
    if (type < kExl3TypeBase + 2 || type > kExl3TypeBase + 16) return false;   // before the subtraction: no overflow
    const int k2 = type - kExl3TypeBase;
    return k2 % 2 == 0 || k2 <= 7;
}
/// The bitrate in half-bit units (2 K); 0 for any other type.
inline int exl3_k2(int type) noexcept { return exl3_supported(type) ? type - kExl3TypeBase : 0; }
/// Bytes of a matrix's trellis.
inline size_t exl3_matrix_bytes(int type, int64_t n_in, int64_t n_out) noexcept {
    return (size_t) (n_in * n_out * exl3_k2(type) / 16);
}
/// Bytes of an expert blob's six fp16 vectors.
inline size_t exl3_vec_bytes(int64_t n_embd, int64_t n_ff) noexcept { return (size_t) (6 * (n_embd + n_ff)); }

// ---- Q8_1 activation blocks for the MMQ tensor-core products: 128 int8 codes + 16 bytes of scales and partial
// sums per block (144 bytes), columns padded to 512 values (4 blocks), plus a 128-block tile slack.
inline constexpr size_t kQ8_1BlockBytes = 144;
inline constexpr int64_t kQ8_1BlockElems = 128;
inline constexpr int64_t q8_1_blocks(int64_t cols) noexcept { return (cols + 511) / 512 * 4; }
inline constexpr size_t q8_1_bytes(int64_t rows, int64_t cols) noexcept {
    return ((size_t) rows * (size_t) q8_1_blocks(cols) + 128) * kQ8_1BlockBytes;
}

}  // namespace moengine::core
