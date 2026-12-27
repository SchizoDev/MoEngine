#pragma once

#include "moengine/core/gguf_meta.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace moengine::models::nemochonk::load {

enum class MixerKind { Gdp, Dsa };
enum class FfnKind { None, Dense, Moe };

struct BlockSpec {
    int block_idx = 0;
    int mixer_sublayer = -1;
    int ffn_sublayer = -1;
    MixerKind mixer = MixerKind::Gdp;
    FfnKind ffn = FfnKind::None;
    bool has_indexer = false;
    int gdp_idx = -1;
    int dsa_idx = -1;
    int moe_idx = -1;
    int dense_idx = -1;
};

struct VisionMeta {
    bool present = false;
    int image_token_id = 10;
    int image_break_token_id = 12;
    int image_end_token_id = 13;
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_hidden_layers = 0;
    int num_attention_heads = 0;
    int patch_size = 0;
    int max_image_size = 0;
    int spatial_merge_size = 2;
    int num_channels = 3;
    float rope_theta = 1e4f;
};

struct DirectMeta {
    int dim = 0;
    int n_sublayers = 0;
    int head_dim = 0;
    int hidden_dim = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int vocab_size = 0;
    int max_position_embeddings = 0;
    float norm_eps = 1e-5f;
    float squared_relu_clamp = 16.0f;

    // GDP linear attention
    int gdp_n_qk_heads = 0;
    int gdp_n_v_heads = 0;
    int gdp_qk_head_dim = 0;
    int gdp_v_head_dim = 0;
    int gdp_conv_kernel = 4;
    int gdp_num_householder = 3;

    // DSA sparse MQA
    int dsa_topk = 2048;
    int dsa_n_heads = 4;
    int dsa_head_dim = 128;
    float dsa_norm_eps = 1e-6f;
    bool dsa_fp8_kv_cache = true;          ///< params.json dsa.fp8_kv_cache (default true: fp8_ds_mla)
    bool dsa_fp8_indexer = true;           ///< params.json dsa.fp8_indexer (default true: scaled E4M3 K/Q)
    float dsa_fp8_kv_scale_floor = 0.0f;   ///< params.json dsa.fp8_kv_cache_scale_floor
    float dsa_idx_q_amax_floor = 0.0f;     ///< params.json dsa.indexer_q_amax_floor / fp8_indexer_q_amax_floor
    float dsa_idx_k_amax_floor = 0.0f;     ///< params.json dsa.indexer_k_amax_floor / fp8_indexer_k_amax_floor

    // Shortcut Latent MoE
    int num_experts = 0;
    int num_experts_per_tok = 0;
    int expert_hidden_dim = 0;
    int num_shared_experts = 1;
    int expert_latent_dim = 0;
    float routed_scale = 1.0f;
    bool shortcut_moe = true;

    // Wide residual
    int num_residuals = 3;
    float wide_max_forget = 0.1f;
    bool residual_in_fp32 = false;   ///< params.json residual.wide_residual.residual_in_fp32 / residual_in_fp32

    // MTP speculative drafter
    bool has_mtp = false;
    int mtp_n_layers = 0;
    int mtp_depth = 0;
    bool mtp_is_moe = false;
    bool mtp_shortcut_moe = false;
    bool mtp_fp8_kv_cache = false;         ///< params.json mtp.dsa.fp8_kv_cache
    bool mtp_fp8_kv_cache_given = false;   ///< true when mtp.dsa.fp8_kv_cache was explicitly present
    bool mtp_fp8_indexer = true;           ///< params.json mtp.dsa.fp8_indexer (defaults to dsa_fp8_indexer)

    // Pixtral vision encoder (params.json `vision_encoder`; present=false on a text-only checkpoint)
    VisionMeta vision;

    std::string hybrid_layer_pattern;
    std::vector<BlockSpec> blocks;
    int n_gdp = 0;
    int n_dsa = 0;
    int n_moe = 0;
    int n_dense_ffn = 0;

    int total_moe_layers() const { return n_moe + (has_mtp && mtp_is_moe ? 1 : 0); }

    bool load(const std::string& dir, std::string& err);
    bool from_json(const std::string& params_json, std::string& err);
    std::string validate() const;
    void gguf_kv(std::map<std::string, MetaValue>& out) const;

    uint64_t expert_w1_bytes() const;
    uint64_t expert_w2_bytes() const;
    uint64_t expert_blob_bytes() const;
};

}  // namespace moengine::models::nemochonk::load
