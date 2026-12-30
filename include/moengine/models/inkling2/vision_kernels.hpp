// include/moengine/models/inkling2/vision_kernels.hpp - Blackwell CUDA kernels for Inkling 2 vision tower (inkling2v).
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2VisionEncoder / ops/vision.py.
#pragma once

#include <cstdint>

namespace moengine::models::inkling2::kernels {

/// Gather native [patch_size x patch_size x 3] patches from raw [n_cells, side, side, 3] BF16 pixels
/// (-1 = padding), applying exact CLIP BF16 round-trip -> PE [-1, 1] normalization.
/// Output: [n_native, patch_size * patch_size * 3] BF16.
void vision_gather_patches(const uint16_t* pixels_bf16, int rows, int cols,
                           int patch_size, int merge_size,
                           const float mean[3], const float proc_clip_std[3], const float clip_std[3],
                           uint16_t* out_bf16, void* stream);

/// Build ViT input sequence of T_vit = 1 + n_native rows:
///   row 0: class_embedding + cls_position_embedding
///   row 1+i: patch_embeds[i] + bf16(bilinear_align_corners_false(pos_grid, y, x, grid_h, grid_w))
/// Then applies ln_pre -> hidden_bf16, and layer-0 ln_1 -> normed_bf16.
void vision_embed_tokens(const uint16_t* patch_embeds_bf16, const uint16_t* pos_grid_bf16,
                         const uint16_t* class_emb_bf16, const uint16_t* cls_pos_bf16,
                         const uint16_t* ln_pre_w, const uint16_t* ln_pre_b,
                         const uint16_t* ln0_w, const uint16_t* ln0_b,
                         int grid_h, int grid_w, int src_grid, int dim, float eps,
                         uint16_t* hidden_bf16, uint16_t* normed_bf16, void* stream);

/// Add BF16 bias [cols] to each row of [rows, cols] BF16 in-place.
void vision_add_bias_bf16(uint16_t* data_bf16, const uint16_t* bias_bf16,
                          int rows, int cols, void* stream);

/// Add optional BF16 bias [cols] and apply exact erf-GELU in-place on [rows, cols] BF16.
void vision_bias_gelu_erf_bf16(uint16_t* data_bf16, const uint16_t* bias_bf16,
                               int rows, int cols, void* stream);

/// In-place 2D interleaved RoPE on the Q and K thirds of fused QKV [T_vit, 3 * num_heads * head_dim] BF16.
/// Pairs 0..head_dim/4-1 rotate by (x + 1), pairs head_dim/4..head_dim/2-1 rotate by (y + 1), CLS row 0 uses 0.
void vision_rotary_qk_2d(uint16_t* qkv_bf16, int grid_h, int grid_w,
                         int num_heads, int head_dim, float theta, void* stream);

/// Non-causal bidirectional full multi-head attention over fused QKV [T_vit, 3 * num_heads * head_dim] BF16.
/// Writes BF16 output [T_vit, num_heads * head_dim].
void vision_full_attn(const uint16_t* qkv_bf16, int T_vit, int num_heads, int head_dim,
                      float scale, uint16_t* out_bf16, void* stream);

/// LayerScale residual update + optional LayerNorm:
///   hidden = bf16(hidden + bf16(update * gamma))
///   if ln_w != nullptr: normed = bf16(layer_norm(hidden, ln_w, ln_b, eps)).
void vision_scaled_res_norm(uint16_t* hidden_bf16, const uint16_t* update_bf16,
                            const uint16_t* gamma_bf16,
                            const uint16_t* ln_w, const uint16_t* ln_b,
                            int T_vit, int dim, float eps,
                            uint16_t* normed_bf16, void* stream);

/// Drop CLS row 0 and gather 2x2 merge patches in [rows, cols, merge, merge] order into [rows*cols, merge*merge*dim] BF16.
void vision_merge_2x2(const uint16_t* hidden_bf16, int rows, int cols,
                      int merge_size, int dim, uint16_t* out_bf16, void* stream);

/// Convert BF16 [n] -> FP32 [n].
void vision_bf16_to_f32(const uint16_t* src_bf16, float* dst_f32, int64_t n, void* stream);

}  // namespace moengine::models::inkling2::kernels
