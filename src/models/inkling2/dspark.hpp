// src/models/inkling2/dspark.hpp - Direct .safetensors Inkling 2 DSpark drafter weights (mtp.safetensors).
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2DSparkModel.
#pragma once

#include "moengine/models/inkling2/meta.hpp"
#include "models/inkling2/model.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace moengine::models::inkling2 {

struct DsparkLayerWeights {
    bool is_local = true;
    Bf16Matrix qkv_proj;       ///< stacked [q_size + 2*kv_size, H]
    Bf16Matrix kv_proj_ctx;    ///< stacked [2*kv_size, H]
    Bf16Matrix o_proj;         ///< [H, q_size]
    Bf16Matrix gate_up_proj;   ///< stacked [2*F, H]
    Bf16Matrix down_proj;      ///< [H, F]
    const uint16_t* input_norm = nullptr;      ///< [H] BF16
    const uint16_t* post_attn_norm = nullptr;  ///< [H] BF16
    const uint16_t* dflare_norm = nullptr;     ///< [H] BF16
    const uint16_t* q_norm = nullptr;          ///< [D] BF16
    const uint16_t* k_norm = nullptr;          ///< [D] BF16
    const uint16_t* k_norm_ctx = nullptr;      ///< [D] BF16
};

struct DsparkWeights {
    bool loaded = false;
    int num_layers = 0;
    int block_size = 8;
    int num_drafts = 7;
    int markov_rank = 256;
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 128;
    int sliding_window = 1024;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    int n_local_layers = 0;
    int n_full_layers = 0;
    std::vector<int> target_layer_ids;  ///< e.g. [5, 23, 41, 48]

    std::vector<DsparkLayerWeights> layers;
    const uint16_t* mask_embed = nullptr;       ///< [H] BF16
    const uint16_t* final_norm = nullptr;       ///< [H] BF16
    const float* fuse_alpha = nullptr;          ///< [num_layers + 1, 4] FP32 (softmaxed)

    // Markov RNN head
    const uint16_t* markov_dflare_norm = nullptr;  ///< [H] BF16
    const uint16_t* rnn_w_st = nullptr;            ///< [3*R, 2*R] BF16 (first 2*R cols of rnn_proj)
    Bf16Matrix rnn_w_ctx;                          ///< [3*R, 2*H] BF16 (last 2*H cols of rnn_proj)
    const float* rnn_bias = nullptr;               ///< [3*R] FP32
    const uint16_t* fold_weight = nullptr;         ///< [unpadded_vocab_size, R] BF16 (FP64 folded with lm_head)
    const uint16_t* fold_bias = nullptr;           ///< [unpadded_vocab_size] BF16 (FP64 folded with lm_head)
    const uint16_t* markov_w1_dev = nullptr;       ///< [unpadded_vocab_size, R] BF16 (mapped pinned host RAM)

    void* dev_arena = nullptr;
    uint64_t dev_bytes = 0;
    void* w1_host = nullptr;
    uint64_t w1_bytes = 0;

    ~DsparkWeights() { release(); }
    void release();

    /// Load `checkpoint_dir/mtp.safetensors` directly and fold `hidden_out` with target `lm_head` in FP64.
    bool load(const std::string& checkpoint_dir, const Inkling2Meta& meta,
              const Bf16Matrix& lm_head, std::string& err);
};

}  // namespace moengine::models::inkling2
