// include/moengine/kernels/cpu/fp32_act_cpu.hpp - direct FP32-activation multi-token CPU expert row dots for
// NVFP4 (GGML_TYPE_NVFP4 = 40) and FP8_B128 (GGML_TYPE_FP8_B128 = 47).
//
// Eliminates INT8 q8_0 activation quantization on the CPU expert tier (Issue #264): weights are decoded directly to
// FP32 once per block across up to 8 tokens and multiplied against raw FP32 activations with identical per-token
// reduction order (width-invariant: nt == 1 matches nt > 1 bitwise).
#pragma once

#include "moengine/kernels/cpu/swiglu.hpp"

#include <cstddef>
#include <cstdint>

namespace moengine::kernels::cpu {

void fp32_nvfp4_gu_rows_avx2(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                             const SwiGlu& glu, const float* const* act, int nt, float* const* ff, int r0, int r1);
void fp32_nvfp4_down_rows_avx2(const uint8_t* w, size_t row_bytes, int n, float sd, const float* const* act, int nt,
                               float* const* out, int r0, int r1);
void fp32_fp8_b128_gu_rows_avx2(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                const float* const* act, int nt, float* const* ff, int r0, int r1);
void fp32_fp8_b128_down_rows_avx2(const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt,
                                  float* const* out, int r0, int r1);
void fp32_bf16_gu_rows_avx2(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                            const float* const* act, int nt, float* const* ff, int r0, int r1);
void fp32_bf16_down_rows_avx2(const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt,
                              float* const* out, int r0, int r1);
void fp32_mxfp8_gu_rows_avx2(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                             const float* const* act, int nt, float* const* ff, int r0, int r1);
void fp32_mxfp8_down_rows_avx2(const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt,
                               float* const* out, int r0, int r1);

void fp32_nvfp4_gu_rows_avx512(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                               const SwiGlu& glu, const float* const* act, int nt, float* const* ff, int r0, int r1);
void fp32_nvfp4_down_rows_avx512(const uint8_t* w, size_t row_bytes, int n, float sd, const float* const* act, int nt,
                                 float* const* out, int r0, int r1);
void fp32_fp8_b128_gu_rows_avx512(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                  const float* const* act, int nt, float* const* ff, int r0, int r1);
void fp32_fp8_b128_down_rows_avx512(const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt,
                                    float* const* out, int r0, int r1);
void fp32_bf16_gu_rows_avx512(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                              const float* const* act, int nt, float* const* ff, int r0, int r1);
void fp32_bf16_down_rows_avx512(const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt,
                                float* const* out, int r0, int r1);
void fp32_mxfp8_gu_rows_avx512(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                               const float* const* act, int nt, float* const* ff, int r0, int r1);
void fp32_mxfp8_down_rows_avx512(const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt,
                                 float* const* out, int r0, int r1);

}  // namespace moengine::kernels::cpu
