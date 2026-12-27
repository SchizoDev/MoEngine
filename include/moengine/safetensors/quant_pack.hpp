// moengine/safetensors/quant_pack.hpp - the value conversions and block encoders a checkpoint loader packs weights with.
//
// A checkpoint stores values its own way and a pack stores them in the engine's forms, so a loader needs both the plain
// conversions (BF16 <-> F32, F16) and one encoder per storage MoEngine carries.  Each layout here is the one
// the checkpoint loader writes and the kernels read:
//
//   Q8_0          (ggml type 8)   32 values a block: fp16 d = amax / 127, then 32 signed codes          34 bytes
//   NVFP4         (type 40)       64 values a block: four UE4M3 sub-block scales, then 32 code bytes     36 bytes
//   F8_E4M3       (type 44)       one E4M3 code a value, the matrix's or the row's FP32 scale beside it
//   NVFP4_PLANES  (type 45)       E2M1 codes, then 512-byte tiles of UE4M3 scales (kernels/nvfp4_planes.hpp)
//   MXFP8         (type 46)       128 values a block: four UE8M0 sub-block scales, then 128 E4M3 codes 132 bytes
//
// The E2M1 / E4M3 / UE4M3 code values come from moengine/core/fp8_bits.hpp, so an encoder and the kernels decode with
// one table.
#pragma once

#include <cstdint>
#include <vector>

namespace moengine::safetensors {

// ---- values -----------------------------------------------------------------------------------------------------------------
/// Round-to-nearest-even F32 -> BF16 bits, exact ties to the even mantissa.
uint16_t f32_to_bf16(float v);
/// BF16 bits -> the F32 they stand for (never NaN/Inf handling: a weight is finite).
float bf16_to_f32(uint16_t h);

// ---- Q8_0 ------------------------------------------------------------------------------------------------------------------
inline constexpr int64_t kQ8Block = 32;    ///< values one block holds
inline constexpr int64_t kQ8Bytes = 34;    ///< fp16 d, then 32 int8 codes
/// The bytes of `values` as Q8_0 rows, or 0 when they are not whole blocks (the kernels read Q8_0 only for those).
uint64_t q8_0_bytes(int64_t values);
/// ggml's reference rounding over blocks of 32: d = amax / 127 stored as fp16, then the codes rounded against that
/// stored scale. The kernel reads it back as d * q.
void q8_0_encode(const float* values, int64_t n, uint8_t* out);

// ---- NVFP4 blocks (MoEngine type 40) -----------------------------------------------------------------------------------------
inline constexpr int64_t kNvfp4Block = 64;   ///< values one block holds
inline constexpr int64_t kNvfp4Bytes = 36;   ///< four UE4M3 scales, then 32 code bytes
inline constexpr int64_t kNvfp4Sub = 16;     ///< values one UE4M3 sub-block scale covers
/// The bytes of one NVFP4 row of `cols` values, or 0 when they are not whole blocks.
uint64_t nvfp4_row_bytes(int64_t cols);
/// ModelOpt's NVFP4 as the engine's blocks, byte for byte: `codes` [cols / 2] hold value 2i in the low nibble of byte i
/// and 2i + 1 in the high one, `scales` [cols / 16] are UE4M3; a block's sub-block s keeps value j in the low nibble of
/// byte 8s + j and value j + 8 in its high nibble (`checkpoint.nvfp4_rows`).
void nvfp4_repack_row(const uint8_t* codes, const uint8_t* scales, int64_t cols, uint8_t* out);
/// Values -> ModelOpt's NVFP4: per matrix the scale amax / (6 * 448), per 16 values the UE4M3 scale of the largest
/// magnitude over 6 scales, then E2M1 codes to nearest.  Returns the matrix's FP32 scale (the pack's blob tail).
float nvfp4_quantize(const float* values, int64_t rows, int64_t cols, std::vector<uint8_t>& codes,
                     std::vector<uint8_t>& scales);
/// The nearest E4M3 code of a non-negative value (a block scale), saturating at 448, an exact tie to the even code.
uint8_t e4m3_code(float v);

// ---- F8_E4M3 (MoEngine type 44) ----------------------------------------------------------------------------------------------
/// The FP32 scale a matrix's or a row's codes are divided by: its largest |value| / 448 (1 for a matrix of zeros).
float f8_e4m3_scale(float amax);
/// `n` values as E4M3 codes of `values / scale`, nearest with ties to even, saturating at 448 (no negative zero).
void f8_e4m3_encode(const float* values, int64_t n, float scale, uint8_t* out);

// ---- NVFP4_PLANES (MoEngine type 45) -----------------------------------------------------------------------------------------
inline constexpr int64_t kNvfp4PlanesRows = 128;    ///< the rows a scale tile block covers
inline constexpr int64_t kNvfp4PlanesWidth = 256;   ///< the inner width the FP4 products read
/// The bytes of a planes matrix, or 0 when its geometry is not the one the products read (rows in 128s, K in 256s).
uint64_t nvfp4_planes_bytes(int64_t rows, int64_t K);
/// Values [rows][K] -> the planes matrix: the code plane, then the UE4M3 scales in their tiles.  Returns the matrix's
/// FP32 scale (amax / (6 * 448)), which a pack keeps beside the tensor.  Each 16-value group takes the scale of least
/// squared error among the UE4M3 codes around amax / (6 * scale), as `checkpoint.fp4q_rows` rounds.
float nvfp4_planes_encode(const float* values, int64_t rows, int64_t K, uint8_t* out);

// ---- MXFP8 (MoEngine type 46) ------------------------------------------------------------------------------------------------
inline constexpr int64_t kMxfp8Block = 128;   ///< values one block holds
inline constexpr int64_t kMxfp8Bytes = 132;   ///< four UE8M0 sub-block scales, then 128 E4M3 codes
inline constexpr int64_t kMxfp8Sub = 32;      ///< values one UE8M0 sub-block scale covers
/// The bytes of one MXFP8 row of `cols` values, or 0 when they are not whole blocks.
uint64_t mxfp8_row_bytes(int64_t cols);
/// A checkpoint's MXFP8 as the engine's blocks, byte for byte: a block is the four UE8M0 scales of its 32-value
/// sub-blocks, then the 128 E4M3 codes (`checkpoint.mxfp8_rows`).
void mxfp8_repack_row(const uint8_t* codes, const uint8_t* scales, int64_t cols, uint8_t* out);

}  // namespace moengine::safetensors
