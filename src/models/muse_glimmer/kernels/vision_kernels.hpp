#pragma once

#include <cstdint>

namespace moengine::models::muse_glimmer {

// Device glue for the Muse Glimmer vision tower (kernels/vision.cu). Matrix products run on cuBLAS BF16; these
// kernels handle fused patch+position+LayerNorm, BF16 LayerNorm, q/k/v bias + axial RoPE, softmax, MXFP8 / NVFP4
// dequantisation to BF16, BF16 residual/bias updates, GELU and window-ordered pixel shuffle.

/// Fused patch_pos = bf16(patch) + sum_t w_t * bf16(pos_table[idx_t]) followed by affine LayerNorm (ln_pre) to BF16.
void v_patch_pos_ln_bf16(const uint16_t* patch, const uint16_t* pos_table, const int* indices, const float* weights,
                         const uint16_t* ln_w, const uint16_t* ln_b, int rows, int cols, float eps, uint16_t* out,
                         void* stream);

/// Affine LayerNorm over BF16 rows with BF16 weight/bias; out may alias x.
void v_layernorm_bf16(const uint16_t* x, const uint16_t* w, const uint16_t* b, int rows, int cols, float eps,
                      uint16_t* out, void* stream);

/// Weightless RMSNorm over rows of float `x`, eps inside the sqrt (Muse perception_emb_norm).
void v_rmsnorm_noscale(const float* x, int rows, int cols, float eps, float* out, void* stream);

/// Add BF16 biases and apply Muse axial RoPE (theta = 10000) to q/k in place; v gets its bias.
/// rope_pos holds per-token (col + 1, row + 1) pairs.
void v_qkv_bias_rope(const uint16_t* q_in, const uint16_t* k_in, const uint16_t* v_in, const uint16_t* q_bias,
                     const uint16_t* k_bias, const uint16_t* v_bias, const int* rope_pos, int rows, int heads,
                     int head_dim, float theta, uint16_t* q_out, uint16_t* k_out, uint16_t* v_out, void* stream);

/// Row-wise softmax of fp32 scores -> BF16 probabilities.
void v_softmax_bf16(const float* scores, int64_t rows, int n, uint16_t* probs, void* stream);

/// Dequantise an MXFP8 matrix (F8_E4M3 codes [rows][cols], UE8M0 scales [rows][cols/32]) to BF16.
void v_dequant_mxfp8(const uint8_t* codes, const uint8_t* scales, int rows, int cols, uint16_t* out, void* stream);

/// Dequantise a ModelOpt NVFP4 matrix (packed codes [rows][cols/2], E4M3 scales [rows][cols/16]) to BF16.
void v_dequant_nvfp4(const uint8_t* codes, const uint8_t* scales, float global_scale, int rows, int cols,
                     uint16_t* out, void* stream);

/// res[r][c] = bf16(bf16(res) + bf16(y) + (bias ? bf16(bias) : 0)).
void v_add_bias_residual_bf16(const uint16_t* y, const uint16_t* bias, uint16_t* res, int rows, int cols,
                              void* stream);

/// out = gelu_erf(bf16(x) + bf16(bias)) in BF16 (bias may be null; out may alias x).
void v_bias_gelu_bf16(const uint16_t* x, const uint16_t* bias, int rows, int cols, uint16_t* out, void* stream);

/// Pixel shuffle merge x merge spatial patches into [rows/merge^2][dim*merge^2] BF16 with permute(0,2,1),
/// reading the window-ordered BF16 hidden states through `reverse` (raster row -> window row).
void v_pixel_shuffle_bf16(const uint16_t* x, int grid_h, int grid_w, int dim, int merge, const int* reverse,
                          uint16_t* out, void* stream);

}  // namespace moengine::models::muse_glimmer
