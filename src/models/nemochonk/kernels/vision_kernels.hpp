#pragma once

#include <cstdint>

namespace moengine::models::nemochonk {

// Image encoder glue between its cuBLAS products (kernels/vision.cu). A block per row where a row reduces.
void v_patches(const float* planar, int gx, int gy, int patch, float* out, void* stream);
void v_rms_bf16(const float* x, const float* w, int rows, int n, float eps, uint16_t* out, void* stream);
void v_qkv_rope(const float* qkv, int rows, int gx, int heads, int hd, float theta, uint16_t* q, uint16_t* k,
                uint16_t* v, void* stream);
void v_softmax_bf16(const float* s, int64_t rows, int n, uint16_t* p, void* stream);
void v_swiglu(const float* gu, int rows, int f, uint16_t* out, void* stream);
void v_unfold2(const uint16_t* x, int gx, int gy, int w, uint16_t* out, void* stream);
void v_gelu_bf16(const float* x, int64_t count, uint16_t* out, void* stream);

}  // namespace moengine::models::nemochonk
