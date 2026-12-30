// include/moengine/models/inkling2/dspark_kernels.hpp - Blackwell CUDA kernels for Inkling 2 DSpark drafter.
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2DSparkModel / ops/dspark.py.
#pragma once

#include <cstdint>

namespace moengine::models::inkling2::kernels {

/// RMSNorm of alpha-weighted sum of 4 BF16 target tap tensors (exact vLLM ops/dspark.py::mix_rmsnorm).
void dspark_mix_rmsnorm(const uint16_t* tap0, const uint16_t* tap1,
                        const uint16_t* tap2, const uint16_t* tap3,
                        const float* alpha_dev, const uint16_t* weight_bf16,
                        int T, int H, float eps,
                        uint16_t* out_bf16, float* out_f32, void* stream);

/// Build draft block embeddings: row 0 = rms_norm(embed[*anchor_dev], embed_norm), rows 1..W-1 = mask_embed.
void dspark_embed_block(const uint16_t* embed_table_bf16, const float* embed_norm_f32,
                        const uint16_t* mask_embed_bf16, const int32_t* anchor_dev,
                        int W, int H, int vocab_size, float eps,
                        uint16_t* out_bf16, float* out_f32, void* stream);

/// Fused residual add + RMSNorm (exact flashinfer fused_add_rmsnorm contract):
///   if residual_bf16 == nullptr: out = bf16(rms_norm(x_f32, weight_bf16, eps))
///   else: r = residual_bf16 + x_f32 (fp32); residual_bf16 = bf16(r); out = bf16(rms_norm(r, weight_bf16, eps)).
void dspark_add_rmsnorm(const float* x_f32, uint16_t* residual_bf16, const uint16_t* weight_bf16,
                        int W, int H, float eps,
                        uint16_t* out_bf16, float* out_f32, void* stream);

/// In-place / split per-head Q/K RMSNorm (BF16-rounded) + NeoX RoPE on fused QKV [W, (H_q + 2*H_kv)*D].
void dspark_qk_norm_rope(const float* qkv_f32, const int64_t* pos0_dev,
                         const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
                         int W, int H_q, int H_kv, int D, float eps, float rope_theta,
                         uint16_t* q_out_bf16, uint16_t* k_out_bf16, uint16_t* v_out_bf16,
                         void* stream);

/// Context K/V commit: K per-head RMSNorm (k_norm_ctx) + NeoX RoPE, store BF16 (K, V) into draft KV cache.
void dspark_ctx_kv_store(const float* kv_ctx_f32, const int32_t* pos_dev,
                         const uint16_t* k_norm_ctx_bf16,
                         uint16_t* k_cache_bf16, uint16_t* v_cache_bf16,
                         int64_t kv_cap, bool is_local,
                         int T, int H_kv, int D, float eps, float rope_theta, void* stream);

/// Bidirectional block attention over draft context KV [ctx_start .. *ctx_len_dev-1] + block KV [0 .. W-1].
void dspark_block_attn(const uint16_t* q_bf16, const uint16_t* k_blk_bf16, const uint16_t* v_blk_bf16,
                       const uint16_t* k_cache_bf16, const uint16_t* v_cache_bf16,
                       const int64_t* ctx_len_dev, int64_t window, int64_t kv_cap, bool is_local,
                       int W, int H_q, int H_kv, int D, float scale,
                       float* out_f32, void* stream);

/// Exact FP32 SiLU(gate) * up rounded once to BF16 (ops/dspark.py::silu_and_mul) on fused [W, 2*F].
void dspark_silu_mul(const float* gate_up_f32, int W, int F, float* out_f32, void* stream);

/// Concatenate [hidden[i], f_rnn] into [n_spec, 2*H] for Markov RNN context projection.
void dspark_rnn_ctx_concat(const float* hidden_f32, const float* f_rnn_f32,
                           int n_spec, int H, float* out_f32, void* stream);

/// Add FP32 bias [cols] to each row of data [rows, cols] in-place.
void dspark_add_bias_f32(float* data, const float* bias, int rows, int cols, void* stream);

/// One Markov RNN step: raw = ctx_i + [state, markov_w1[prev_tok]] @ rnn_w_st.T -> exact BF16 markov_gate.
/// Updates `ctx_i_f32` [3*R] in-place with `raw`.
void dspark_markov_step_gate(const uint16_t* state_in_bf16, const uint16_t* markov_w1_bf16,
                             const int32_t* prev_tok_dev, const uint16_t* rnn_w_st_bf16,
                             float* ctx_i_f32, int R, int V,
                             uint16_t* state_out_bf16, float* latent_f32, void* stream);

/// Fused Markov bias projection + add_softcap + greedy argmax + exact softmax confidence (zero [V] temps).
void dspark_markov_bias_softcap_argmax(const float* base_logits_f32, const float* latent_f32,
                                       const uint16_t* fold_weight_bf16, const uint16_t* fold_bias_bf16,
                                       int V, int R, float softcap,
                                       float* d_blk_val, int32_t* d_blk_idx, float* d_blk_sum,
                                       int32_t* out_tok_dev, float* out_conf_dev,
                                       void* stream);

/// Convert FP64 matrix [rows, cols] -> BF16 [rows, cols] (used once at load time for FP64 fold_weight).
void dspark_f64_to_bf16(const double* src, uint16_t* dst, int64_t n, void* stream);

/// Convert BF16 matrix [rows, cols] -> FP64 [rows, cols] (used once at load time for FP64 fold_weight).
void dspark_bf16_to_f64(const uint16_t* src, double* dst, int64_t n, void* stream);

}  // namespace moengine::models::inkling2::kernels
