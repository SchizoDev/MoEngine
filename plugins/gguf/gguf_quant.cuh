// plugins/gguf/gguf_quant.cuh - Blackwell sm_120 CUDA quantizers (Option A imatrix + Option B header sidecar)
// for Unsloth Dynamic 3.0/3.1 load-time derivation and offline GGUF export.
// Strictly plugin-local: includes only STL and CUDA headers.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace moengine_gguf_quant {

/// Bytes per quantized block for a supported ggml_type (0 if unsupported).
size_t block_bytes(uint32_t ggml_type);

/// Elements per quantized block for a supported ggml_type (0 if unsupported).
int64_t block_elems(uint32_t ggml_type);

/// Bytes of superblock scale/min header stored per block in Option B (.gguf_hdrs) sidecar.
/// For unquantized types (F32/F16/BF16), returns 0 (the full tensor is stored verbatim).
size_t header_bytes_per_block(uint32_t ggml_type);

/// Total quantized row bytes for `cols` columns (0 if unsupported or unaligned).
size_t row_bytes(uint32_t ggml_type, int64_t cols);

/// Returns true if `ggml_type` is supported for Option A GPU quantization.
bool quant_type_supported(uint32_t ggml_type);

/// Returns true if `ggml_type` is supported for Option B header extraction & packing.
bool header_pack_supported(uint32_t ggml_type);

/// Option A: GPU-quantize a row-major [rows, cols] BF16 or FP32 matrix on device into GGUF blocks.
/// - `src_dev`: device pointer to BF16 (`src_dtype == 30`), F16 (`1`), or F32 (`0`).
/// - `imatrix_dev`: optional device float[cols] importance weights (`in_sum2 / counts`), or nullptr.
/// - `dst_dev`: device buffer of `rows * row_bytes(ggml_type, cols)` bytes.
/// Returns 0 on success.
int quantize_matrix_gpu(uint32_t ggml_type, const void* src_dev, uint32_t src_dtype, int64_t rows, int64_t cols,
                        const float* imatrix_dev, void* dst_dev, cudaStream_t stream);

/// Option B: GPU-pack a row-major [rows, cols] BF16/F16/F32 matrix on device using verbatim superblock
/// headers `(d, dmin, scales)` from a `.gguf_hdrs` sidecar.
/// - `hdrs_dev`: device buffer of `(rows * cols / block_elems) * header_bytes_per_block` bytes.
/// - `dst_dev`: device buffer of `rows * row_bytes(ggml_type, cols)` bytes.
/// Returns 0 on success.
int pack_from_headers_gpu(uint32_t ggml_type, const void* src_dev, uint32_t src_dtype, int64_t rows, int64_t cols,
                          const void* hdrs_dev, void* dst_dev, cudaStream_t stream);

/// CPU helper for `moengine-gguf-pack extract-headers`: strips verbatim superblock headers from a quantized tensor.
bool extract_headers_cpu(uint32_t ggml_type, const uint8_t* src_blocks, size_t src_bytes, int64_t rows, int64_t cols,
                         uint8_t* dst_hdrs, size_t dst_bytes);

/// Mode 1 (Merge-Before-Quant): computes `dst_f32[r, c] = W_base[r, c] + scale * dot(B[r, :], A[:, c])` on GPU.
/// - `src_dev`: device W_base [rows, cols] in F32 (`0`), F16 (`1`), or BF16 (`30`).
/// - `a_bf16_dev`: device LoRA A [rank, cols] in BF16.
/// - `b_bf16_dev`: device LoRA B [rows, rank] in BF16.
/// - `dst_f32_dev`: device FP32 output [rows, cols].
int merge_lora_gpu(const void* src_dev, uint32_t src_dtype, const void* a_bf16_dev, const void* b_bf16_dev,
                   int64_t rows, int64_t cols, int32_t rank, float scale, float* dst_f32_dev, cudaStream_t stream);

}  // namespace moengine_gguf_quant
