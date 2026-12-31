#pragma once
// include/moengine/kernels/cpu/mxfp4_act_vnni.hpp - CPU AVX2 / AVX-VNNI MXFP4 (W) x Mxfp4ActBlock32 (X) row kernels.
// Bit-exact with GPU `mxfp4_expert_w1_grouped` / `mxfp4_expert_w2_grouped` (exact int32 dot product + 32-lane tree).

#include "moengine/kernels/mxfp4_expert.hpp"

#include <cstddef>
#include <cstdint>

namespace moengine::kernels::cpu {

/// Quantize one FP32 row of length `cols` (multiple of 32) into `Mxfp4ActBlock32` blocks (matches GPU `store_act_block32`).
void mxfp4_act_quantize_row_avx2(const float* x, Mxfp4ActBlock32* out, int cols);

/// Compute `out_ptrs[t][r - r0] = dot(W[r], x_ptrs[t])` for `r in [r0, r0 + nr)` and `t in [0, nt)` using AVX2.
void mxfp4_act_rows_avx2(const uint8_t* w_base, size_t w_row_bytes, int n_in,
                         const Mxfp4ActBlock32* const* x_ptrs, int nt, float* const* out_ptrs, int r0, int nr);

/// Same as `mxfp4_act_rows_avx2`, accelerated with AVX-VNNI (`vpdpbusd`). Call only when `cpu_avxvnni_ok()`.
void mxfp4_act_rows_vnni(const uint8_t* w_base, size_t w_row_bytes, int n_in,
                         const Mxfp4ActBlock32* const* x_ptrs, int nt, float* const* out_ptrs, int r0, int nr);

/// Sparse col-major tiled MXFP4 W2 accumulate for tiles `[tile0, tile0 + n_tiles)` into `out_acc[0..n_in-1]`.
/// Skips all zero elements of `h` (80-85% sparse after ReLU^2), reading only active 512-byte columns.
void mxfp4_w2_colmajor_sparse_avx2(const uint8_t* w2_base, int n_in, int tile0, int n_tiles,
                                   const float* const* h_ptrs, int nt, float* const* out_ptrs);

}  // namespace moengine::kernels::cpu
