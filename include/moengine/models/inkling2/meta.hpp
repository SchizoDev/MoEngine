// include/moengine/models/inkling2/meta.hpp - Inkling 2 Mini direct .safetensors checkpoint configuration metadata.
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2ModelConfig / Inkling2LoopModel.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace moengine::models::inkling2 {

inline constexpr const char* kArch = "inkling2";

/// One logical visit of a decoder layer in the looped execution schedule.
struct LoopVisit {
    int visit_idx = 0;  ///< 0..num_visits-1 in walk order
    int layer = 0;      ///< physical layer 0..num_hidden_layers-1
    int pass = 0;       ///< loop pass (0 for prelude/coda and pass 0 of core; 1..num_passes-1 for later core passes)
    int slot = 0;       ///< unique KV/conv cache slot (0..num_visits-1)
    bool is_local = false;
    int full_slot = -1; ///< index in full-attention visits (0..n_full_visits-1), or -1 for local SWA
    int swa_slot = -1;  ///< index in SWA visits (0..n_swa_visits-1), or -1 for full attention
};

/// One step of the 48-visit AttnRes + loop message-bank schedule (matches vLLM Inkling2LoopModel).
struct WalkStep {
    int visit_idx = 0;
    int layer = 0;
    int pass = 0;
    int slot = 0;
    bool is_local = false;
    bool is_core = false;
    bool is_block_start = false;  ///< layer % n_layers_per_attn_res_block == 0
    bool save_prelude = false;    ///< layer == core_start && pass == 0
    bool restart_loop = false;    ///< layer == core_start && pass > 0
    bool has_messages = false;    ///< pass > 0 (core passes 1..num_passes-1)
    int num_blocks_before = 0;    ///< completed blocks in stack[:num_blocks_before] before this visit
    int num_blocks_after = 0;     ///< completed blocks in stack[:num_blocks_after] after this visit
};

struct Inkling2MtpConfig {
    bool present = false;
    int hidden_size = 2304;
    int num_hidden_layers = 3;
    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int intermediate_size = 9216;
    int max_position_embeddings = 1048576;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    int sliding_window_size = 1024;
    int block_size = 8;
    int markov_rank = 256;
    std::string markov_head_type = "rnn_hidden";
    std::vector<uint8_t> is_local;      ///< [num_hidden_layers]
    std::vector<int> target_layer_ids;  ///< visit indices (e.g. [5, 23, 41, 48])
};

struct Inkling2VisionConfig {
    bool present = false;
    int text_hidden_size = 2304;
    int temporal_patch_size = 2;
    int native_patch_size = 20;
    int adapter_merge_size = 2;
    int projection_hidden_dim = 4096;
    bool projector_bias = false;
    int hidden_size = 1024;
    int num_hidden_layers = 23;
    int num_attention_heads = 16;
    float mlp_ratio = 4.0f;
    int posemb_grid_size = 32;
    float layer_norm_eps = 1e-5f;
    int image_token_id = 200054;
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3] = {0.5f, 0.5f, 0.5f};
};

struct Inkling2Meta {
    std::string model_type;
    std::string text_model_type;
    std::vector<std::string> architectures;

    int hidden_size = 2304;
    int num_hidden_layers = 24;
    int vocab_size = 201024;
    int unpadded_vocab_size = 200058;
    int max_position_embeddings = 1048576;
    int eos_token_id = 200006;
    int pad_token_id = 199999;

    // Attention
    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int d_rel = 16;
    int rel_extent = 1024;
    int sliding_window_size = 1024;
    int sconv_kernel_size = 4;
    bool q_bias = false;
    bool o_bias = false;
    bool use_value_norm_no_gamma = true;
    int log_scaling_n_floor = 8192;
    float log_scaling_alpha = 0.1f;
    float rms_norm_eps = 1e-6f;
    float qk_l2_clip_threshold = 22.627416997969522f;
    float rel_l2_clip_threshold = 8.0f;
    float final_logit_softcapping = 30.0f;

    // Block attention residuals
    int n_layers_per_attn_res_block = 6;
    bool attn_res_normalize_values = true;

    // MoE
    int n_routed_experts = 128;
    int num_experts_per_tok = 8;
    int n_shared_experts = 0;
    int intermediate_size = 1152;
    float mlp_gate_softcap = 4.0f;
    float mlp_up_softcap = 25.0f;
    float route_scale = 8.0f;
    bool use_gate_bias = true;

    // Loop config
    bool has_loop = false;
    int core_start = 6;
    int core_end = 18;
    int num_passes = 3;
    int gate_rank = 64;
    bool is_varloop = false;

    // Per-layer & per-visit derived tables
    std::vector<uint8_t> is_local;        ///< [num_hidden_layers]: 1 = SWA, 0 = full global
    std::vector<uint8_t> is_mxfp8_layer;  ///< [num_hidden_layers]: 1 = MXFP8 (type 46), 0 = NVFP4 (type 40)
    std::vector<int> layer_to_nvfp4_idx;  ///< [num_hidden_layers] -> 0..n_nvfp4_layers-1 or -1
    std::vector<int> layer_to_mxfp8_idx;  ///< [num_hidden_layers] -> 0..n_mxfp8_layers-1 or -1
    int n_nvfp4_layers = 0;
    int n_mxfp8_layers = 0;

    std::vector<LoopVisit> visits;
    std::vector<WalkStep> walk;
    int n_full_visits = 0;
    int n_swa_visits = 0;
    int max_attn_res_blocks = 0;  ///< max completed blocks stored in stack (excluding active partial)

    // Sampling defaults from generation_config.json
    bool has_default_temp = false;
    float default_temp = 1.0f;

    Inkling2MtpConfig mtp;
    Inkling2VisionConfig vision;

    bool is_core_layer(int l) const { return has_loop && l >= core_start && l < core_end; }
    int num_visits() const { return static_cast<int>(visits.size()); }

    bool load(const std::string& checkpoint_dir, std::string& err);
    std::string validate() const;
};

}  // namespace moengine::models::inkling2
