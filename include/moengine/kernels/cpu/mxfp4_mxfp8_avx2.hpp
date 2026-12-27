// include/moengine/kernels/cpu/mxfp4_mxfp8_avx2.hpp - AVX2 + FMA CPU expert rows: MXFP4 weights against block_mxfp8
// activations, several tokens at once.  Compiled for AVX2 and reached only behind cpu_avx2_ok().
#pragma once

#include <cstddef>
#include <cstdint>

namespace moengine::kernels::cpu {

#if defined(__x86_64__)

/// out_ptrs[j][r] = w_row(r0 + r) . act_ptrs[j] for r < nr, j < nt.  MXFP4 rows are 17 B per 32 values (1 UE8M0 +
/// 16 B nibbles); activations are block_mxfp8 (132 B per 128 values: 4 UE8M0 scales + 128 E4M3 codes).
void mxfp4_mxfp8_rows_avx2(const uint8_t* w_base, size_t w_row_bytes, int n_in, const void* const* act_ptrs, int nt,
                           float* const* out_ptrs, int r0, int nr);

/// Same exact 32-lane reduction as `mxfp4_mxfp8_rows_avx2`, taking pre-decoded FP32 E4M3 values
/// (`x_deq_ptrs[j][0..n_in-1]`) and UE8M0 FP32 scales (`x_scale_ptrs[j][0..n_in/32-1]`) so repeated expert/slice
/// calls pay zero E4M3 gather overhead.
void mxfp4_mxfp8_deq_rows_avx2(const uint8_t* w_base, size_t w_row_bytes, int n_in, const float* const* x_deq_ptrs,
                               const float* const* x_scale_ptrs, int nt, float* const* out_ptrs, int r0, int nr);

#else

inline void mxfp4_mxfp8_rows_avx2(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
inline void mxfp4_mxfp8_deq_rows_avx2(const uint8_t*, size_t, int, const float* const*, const float* const*, int,
                                      float* const*, int, int) {}

#endif

}  // namespace moengine::kernels::cpu
