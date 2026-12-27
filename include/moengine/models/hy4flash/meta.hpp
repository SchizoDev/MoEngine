// include/moengine/models/hy4flash/meta.hpp - Hy4.1-flash / Hy4-flash direct checkpoint configuration metadata.
#pragma once

#include "moengine/safetensors/quant_schema.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace moengine::models::hy4flash {

inline constexpr const char* kArch = "hy4flash";
inline constexpr int kHcMult = 4;
inline constexpr int kEngramMaxOrder = 3;      // bigrams (order 2) + trigrams (order 3)
inline constexpr int kEngramHeadsPerOrder = 8; // 8 heads x 2 orders = 16 hash heads per Engram layer
inline constexpr int kEngramTotalHeads = 16;
inline constexpr int kIndexHeadDim = 128;
inline constexpr int kIndexCompressRatio = 4;

struct Hy4EngramLayerConfig {
    int layer_id_1based = 0;                     // config.json engram_layer_ids (e.g. 2, 12, 22, 32)
    int layer_idx_0based = 0;                    // 0-based backbone layer index (e.g. 1, 11, 21, 31)
    std::vector<int64_t> head_vocab_sizes;       // flattened [order2(8), order3(8)] prime sizes
    std::vector<int64_t> head_offsets;           // prefix sums of head_vocab_sizes
    int64_t total_rows = 0;
};

struct Hy4DflyConfig {
    bool present = false;
    int block_size = 8;                          // 8 for Hy4.1-flash (V=8, Q=7), 6 for Hy4-flash
    int num_hidden_layers = 5;
    int intermediate_size = 9216;
    int mask_token_id = 120009;
    float rms_norm_eps = 1e-5f;
    bool attn_causal = true;
    bool attn_post_proj_norm = true;
    bool sample_from_anchor = true;
    bool enable_hidden_correction = false;
    bool enable_logit_correction = false;
    int logit_correction_intermediate_size = 3072;
    int logit_correction_num_slots = 7;
    int logit_correction_rank = 128;
    bool enable_confidence_head = false;
    bool confidence_head_with_lc = false;
    bool has_own_lm_head = false;                // drafts share the target embed_tokens + lm_head
    bool enable_lm_head_fp32 = false;            // dfly_enable_lm_head_fp32 (draft proposal lm_head precision)
    int context_local_window = 0;                // dfly_context_local_window (0 = none; windowed unsupported)
    int draft_index_topk = 2176;                 // align128(target_index_topk + context_local_window + block_size)
    std::string mtp_fusion = "fuse012";
    bool use_mtp_fuse012 = true;
    int target_index_topk = 2048;
    std::vector<int> target_kv_layers;           // e.g. [25, 29, 33, 37, 41]
    std::vector<int> target_index_layers;        // e.g. [25, 29, 33, 37, 41]
};

struct Hy4VisionConfig {
    bool present = false;
    int hidden_size = 1152;
    int intermediate_size = 4304;
    int num_hidden_layers = 27;
    int num_attention_heads = 16;
    int patch_size = 16;
    int spatial_merge_size = 2;
    int out_hidden_size = 3072;
    int max_image_size = 2048;
    int min_image_size = 512;
    int img_max_token_num = 4096;
    float rms_norm_eps = 1e-5f;
    float rope_2d_theta = 10000.0f;
    bool perceive_pre_norm = true;
    bool perceive_post_norm = false;
    int image_start_token_id = 120118;
    int image_end_token_id = 120119;
    int image_token_id = 120120;
    int image_newline_token_id = 120121;
    int video_start_token_id = 120122;
    int video_end_token_id = 120123;
    int video_token_id = 120124;
};

struct Hy4Meta {
    std::string model_type;
    std::vector<std::string> architectures;

    int vocab_size = 0;
    int hidden_size = 0;
    int num_hidden_layers = 0;
    int max_position_embeddings = 1048576;
    int bos_token_id = 120000;
    int eos_token_id = 120025;
    int pad_token_id = 120002;
    bool tie_word_embeddings = false;

    // Backbone norms & hyper-connections
    bool enable_ihc = true;
    int hc_mult = kHcMult;
    float hc_eps = 1e-6f;
    float hc_magnitude = 2.0f;
    float rms_norm_eps = 1e-5f;
    bool sandwich_norm = true;
    bool dsa_skip_attn_post_norm = false;
    bool enable_lm_head_fp32 = true;

    // Per-layer schedules
    std::vector<uint8_t> is_swa;                 // 1 = sliding_attention, 0 = deepseek_sparse_attention
    std::vector<uint8_t> is_moe;                 // 1 = sparse LatentMoE, 0 = dense MLP
    std::vector<int> layer_to_sparse_idx;        // [num_hidden_layers] -> 0..n_sparse-1 or -1
    std::vector<int> layer_to_swa_idx;           // [num_hidden_layers] -> 0..n_swa-1 or -1
    std::vector<int> layer_to_moe_idx;           // [num_hidden_layers] -> 0..n_moe-1 or -1
    std::vector<int> layer_to_engram_idx;        // [num_hidden_layers] -> 0..n_engram-1 or -1
    int n_sparse_layers = 0;
    int n_swa_layers = 0;
    int n_moe_layers = 0;

    // MLA + SWA + Compressed Indexer
    int num_attention_heads = 32;                // Sparse MLA heads
    int swa_num_attention_heads = 64;            // SWA MLA heads
    int q_lora_rank = 1024;
    int kv_lora_rank = 512;
    int qk_nope_head_dim = 192;
    int qk_rope_head_dim = 64;
    int v_head_dim = 256;
    int sliding_window = 512;
    bool gated_mla = true;
    bool learnable_sink = true;
    bool qk_norm = true;

    bool mrope_interleaved = true;
    std::array<int, 3> mrope_section = {12, 10, 10};
    double rope_theta_sparse = 10000000.0;
    double rope_theta_swa = 10000.0;

    bool use_compressed_indexer = true;
    int index_n_heads = 16;
    int index_head_dim = kIndexHeadDim;
    int index_topk = 2048;
    int compressed_indexer_compress_ratio = kIndexCompressRatio;
    int compressed_indexer_group_topk = 512;

    // MLP / LatentMoE
    int intermediate_size = 13824;               // Dense layer 0 FFN width
    int n_routed_experts = 512;
    int n_shared_experts = 1;
    int num_experts_per_tok = 16;
    int routed_expert_hidden_size = 1536;
    int moe_intermediate_size = 1536;
    float routed_scaling_factor = 3.998f;
    float swiglu_limit = 10.0f;
    bool moe_router_use_sigmoid = true;
    bool moe_router_enable_expert_bias = true;
    bool norm_topk_prob = true;

    // Engram
    int engram_max_ngram_size = kEngramMaxOrder;
    int engram_n_head_per_ngram = kEngramHeadsPerOrder;
    int engram_n_embed_per_ngram = 768;
    int engram_head_dim = 96;
    int engram_pad_id = 120002;
    int64_t engram_seed = 0;
    bool engram_fp8_embedding = false;
    std::vector<Hy4EngramLayerConfig> engram_layers;

    // Quantization policy (parsed via quant_schema)
    safetensors::ModelConfig quant;

    Hy4DflyConfig dfly;
    Hy4VisionConfig vision;

    /// Loads config.json + optional hf_quant_config.json from `dir`.
    bool load(const std::string& dir, std::string& err);
    /// Parses config.json text (for unit tests); `quant_cfg` optional.
    bool from_json(const std::string& config_json, std::string& err,
                   const safetensors::ModelConfig* quant_cfg = nullptr);
    /// Empty string if valid, else human-readable reason.
    std::string validate() const;

    /// Convenience geometry accessors.
    int heads_for(int layer) const { return is_swa[(size_t) layer] ? swa_num_attention_heads : num_attention_heads; }
    double rope_theta_for(int layer) const { return is_swa[(size_t) layer] ? rope_theta_swa : rope_theta_sparse; }
    int kv_latent_dim() const { return kv_lora_rank + qk_rope_head_dim; }  // 576
    int qk_head_dim() const { return qk_nope_head_dim + qk_rope_head_dim; } // 256
    int engram_embed_dim() const { return (engram_max_ngram_size - 1) * engram_n_embed_per_ngram; } // 1536
};

/// Exact bit-for-bit match to NumPy's:
///   half_bound = max(1, INT64_MAX // compressed_vocab_size // 2)
///   np.random.default_rng(seed + 10007 * layer_id_1based).integers(0, half_bound, size=max_ngram_size, dtype=np.int64) * 2 + 1
std::vector<int64_t> draw_engram_multipliers(int64_t seed, int layer_id_1based, int max_ngram_size,
                                             int64_t compressed_vocab_size);

}  // namespace moengine::models::hy4flash
