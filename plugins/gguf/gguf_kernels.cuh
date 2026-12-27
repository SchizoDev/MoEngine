// plugins/gguf/gguf_kernels.cuh - Self-contained Blackwell CUDA K/IQ-quant GEMV/GEMM kernels for plugins/gguf.
// Strictly plugin-local: includes only STL and CUDA/cuBLAS headers (no internal moengine/* headers).
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace moengine_gguf_gpu {

struct Context;

Context* create_context();
void destroy_context(Context* ctx);

/// Pre-allocated device workspace bytes required by `linear_f32` for up to `max_tokens` rows and `max_cols` columns.
size_t workspace_bytes(int32_t max_tokens, int64_t max_cols);

/// Initializes cuBLAS handle on `stream` before CUDA graph capture.
int warmup(Context* ctx, cudaStream_t stream);

/// Returns non-zero if `ggml_type` has a Blackwell GPU kernel here.
bool type_supported(uint32_t ggml_type);

/// Computes Y[T, rows] = X[T, cols] @ W[rows, cols]^T (FP32 in, FP32 out).
/// - Decode (1 <= T <= 8): warp-per-row fused dequant + FP32 dot GEMV (width-invariant, zero shared mem).
/// - Prefill (T > 8): tiled GPU dequant-to-BF16 + Blackwell BF16 Tensor Core cublasGemmEx into pre-allocated workspace.
int linear_f32(Context* ctx, uint32_t ggml_type, const void* w_dev, int64_t rows, int64_t cols,
               const float* x_dev, float* y_dev, int32_t n_tokens, void* workspace, size_t workspace_sz,
               cudaStream_t stream);

/// Deterministic FP64-accumulated CPU reference dequantization of one matrix (`rows x cols`) to FP32 for unit tests.
bool dequant_matrix_cpu(uint32_t ggml_type, const uint8_t* src, size_t src_bytes, int64_t rows, int64_t cols,
                        float* dst);

}  // namespace moengine_gguf_gpu
