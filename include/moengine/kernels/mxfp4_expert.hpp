#pragma once
// include/moengine/kernels/mxfp4_expert.hpp - Grouped MXFP4 expert W1/W2 CUDA kernels with block-32 int8 activations.
// Shared activation block layout (`Mxfp4ActBlock32`) matches the CPU AVX2/AVX-VNNI expert path bit-for-bit.

#include <cstddef>
#include <cstdint>

namespace moengine::kernels {

struct alignas(4) Mxfp4ActBlock32 {
    float scale;     // amax / 127.0f (0.0f iff all 32 values are zero)
    int8_t qs[32];   // round-to-nearest-even int8 in [-127, 127] (never -128)
};
static_assert(sizeof(Mxfp4ActBlock32) == 36, "Mxfp4ActBlock32 size mismatch");

inline constexpr size_t mxfp4_act_row_bytes(int cols) {
    return static_cast<size_t>(cols / 32) * sizeof(Mxfp4ActBlock32);
}

/// Quantize `n_rows` FP32 rows of length `cols` (multiple of 32) into `Mxfp4ActBlock32` blocks.
void mxfp4_act_quantize(const float* x, Mxfp4ActBlock32* out, int n_rows, int cols, void* stream);

/// Grouped MXFP4 W1 x `Mxfp4ActBlock32` + clamped ReLU^2 (`clamp_scale * tanh(dot / clamp_scale)` squared)
/// with fused `Mxfp4ActBlock32` quantization of the hidden activations `h_act`.
void mxfp4_expert_w1_grouped(const Mxfp4ActBlock32* x_act, const void* const* group_blobs,
                             const int32_t* group_offsets, const int32_t* group_tokens, Mxfp4ActBlock32* h_act,
                             int n_in, int n_ff, float clamp_scale, int n_groups, const int32_t* d_n_groups,
                             void* stream);

/// Grouped MXFP4 W2 x `Mxfp4ActBlock32` -> FP32 output (either deterministic per-slot `out_slots` or
/// weighted atomicAdd into `out_latent`).
void mxfp4_expert_w2_grouped(const Mxfp4ActBlock32* h_act, const void* const* group_blobs,
                             const int32_t* group_offsets, const int32_t* group_tokens, const float* group_weights,
                             float* out_latent, int n_in, int n_ff, int n_groups, const int32_t* d_n_groups,
                             const int32_t* group_slots, float* out_slots, void* stream);

/// Grouped MXFP4 W1 x `Mxfp4ActBlock32` + clamped ReLU^2 -> FP32 hidden `h_fp32[n_pairs][n_ff]` (for sparse col-major W2).
/// If `nz_mask` is non-null, writes one `uint32_t` active-column bitmask per `(pair, tile32)` so W2 skips empty tiles.
void mxfp4_expert_w1_grouped_fp32(const Mxfp4ActBlock32* x_act, const void* const* group_blobs,
                                  const int32_t* group_offsets, const int32_t* group_tokens, float* h_fp32, int n_in,
                                  int n_ff, float clamp_scale, int n_groups, const int32_t* d_n_groups, void* stream,
                                  uint32_t* nz_mask = nullptr);

/// Grouped bit-exact col-major tiled MXFP4 W2 x sparse FP32 `h_fp32` -> FP32 output.
/// Skips all zero columns of `h_fp32` at bit granularity via `nz_mask` (when provided) or `__ballot_sync` + `__ffs`.
void mxfp4_expert_w2_colmajor_sparse(const float* h_fp32, const void* const* group_blobs, const int32_t* group_offsets,
                                     const int32_t* group_tokens, const float* group_weights, float* out_latent,
                                     int n_in, int n_ff, int n_groups, const int32_t* d_n_groups,
                                     const int32_t* group_slots, float* out_slots, void* stream,
                                     const uint32_t* nz_mask = nullptr);

}  // namespace moengine::kernels
