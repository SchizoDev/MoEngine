#include "moengine/models/nemochonk/load/direct_meta.hpp"

#include "moengine/core/model_file.hpp"
#include "moengine/safetensors/virtual_pack.hpp"

#include <filesystem>

namespace moengine::models::nemochonk::load {
namespace {

namespace fs = std::filesystem;
namespace st = moengine::safetensors;

int get_int(const core::Json* obj, const char* key, int def = 0) {
    if (!obj || !obj->is_object()) return def;
    const core::Json* v = obj->get(key);
    return (v && v->is_number()) ? static_cast<int>(v->i64()) : def;
}

float get_float(const core::Json* obj, const char* key, float def = 0.0f) {
    if (!obj || !obj->is_object()) return def;
    const core::Json* v = obj->get(key);
    return (v && v->is_number()) ? static_cast<float>(v->num()) : def;
}

bool get_bool(const core::Json* obj, const char* key, bool def = false) {
    if (!obj || !obj->is_object()) return def;
    const core::Json* v = obj->get(key);
    return (v && v->type == core::Json::Type::Bool) ? v->b : def;
}

std::string get_str(const core::Json* obj, const char* key, const std::string& def = {}) {
    if (!obj || !obj->is_object()) return def;
    const core::Json* v = obj->get(key);
    return (v && v->is_string()) ? v->s : def;
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t comma = s.find(',', pos);
        if (comma == std::string::npos) {
            out.push_back(s.substr(pos));
            break;
        }
        out.push_back(s.substr(pos, comma - pos));
        pos = comma + 1;
    }
    return out;
}

}  // namespace

bool DirectMeta::load(const std::string& dir, std::string& err) {
    std::string path = (fs::path(dir) / "params.json").string();
    std::vector<uint8_t> raw;
    if (!core::read_range(core::FileRange(path), raw, err)) {
        err = "nemochonk: cannot read params.json: " + err;
        return false;
    }
    return from_json(std::string(raw.begin(), raw.end()), err);
}

bool DirectMeta::from_json(const std::string& params_json, std::string& err) {
    core::Json root;
    if (!core::parse_json(params_json.data(), params_json.size(), root, err)) {
        err = "nemochonk: params.json parse error: " + err;
        return false;
    }
    if (!root.is_object()) {
        err = "nemochonk: params.json root is not an object";
        return false;
    }

    dim = get_int(&root, "dim");
    n_sublayers = get_int(&root, "n_layers");
    head_dim = get_int(&root, "head_dim");
    hidden_dim = get_int(&root, "hidden_dim");
    n_heads = get_int(&root, "n_heads");
    n_kv_heads = get_int(&root, "n_kv_heads", 1);
    vocab_size = get_int(&root, "vocab_size");
    max_position_embeddings = get_int(&root, "max_position_embeddings", 1048576);
    norm_eps = get_float(&root, "norm_eps", 1e-5f);
    squared_relu_clamp = get_float(&root, "squared_relu_tanh_clamp_scale", 16.0f);
    hybrid_layer_pattern = get_str(&root, "hybrid_layer_pattern");

    if (const core::Json* gdp = root.get("gdp")) {
        gdp_n_qk_heads = get_int(gdp, "n_qk_heads");
        gdp_n_v_heads = get_int(gdp, "n_v_heads");
        gdp_qk_head_dim = get_int(gdp, "qk_head_dim");
        gdp_v_head_dim = get_int(gdp, "v_head_dim");
        gdp_conv_kernel = get_int(gdp, "conv_kernel_size", 4);
        gdp_num_householder = get_int(gdp, "num_householder", 3);
    }

    std::vector<std::string> dsa_sharing;
    if (const core::Json* dsa = root.get("dsa")) {
        dsa_topk = get_int(dsa, "topk", 2048);
        dsa_n_heads = get_int(dsa, "n_heads", 4);
        dsa_head_dim = get_int(dsa, "head_dim", 128);
        dsa_norm_eps = get_float(dsa, "norm_eps", 1e-6f);
        dsa_fp8_kv_cache = get_bool(dsa, "fp8_kv_cache", true);
        dsa_fp8_indexer = get_bool(dsa, "fp8_indexer", true);
        dsa_fp8_kv_scale_floor = get_float(dsa, "fp8_kv_cache_scale_floor", 0.0f);
        dsa_idx_q_amax_floor = get_float(dsa, "indexer_q_amax_floor",
                                         get_float(dsa, "fp8_indexer_q_amax_floor", 0.0f));
        dsa_idx_k_amax_floor = get_float(dsa, "indexer_k_amax_floor",
                                         get_float(dsa, "fp8_indexer_k_amax_floor", 0.0f));
        std::string sh = get_str(dsa, "sharing");
        if (!sh.empty()) dsa_sharing = split_csv(sh);
    }

    if (const core::Json* moe = root.get("moe")) {
        num_experts = get_int(moe, "num_experts");
        num_experts_per_tok = get_int(moe, "num_experts_per_tok");
        expert_hidden_dim = get_int(moe, "expert_hidden_dim");
        num_shared_experts = get_int(moe, "num_shared_experts", 1);
        expert_latent_dim = get_int(moe, "expert_latent_dim");
        routed_scale = get_float(moe, "routed_scale", 1.0f);
        shortcut_moe = get_bool(moe, "shortcut_moe_pos1", true);
    }

    residual_in_fp32 = get_bool(&root, "residual_in_fp32", false);
    if (const core::Json* res = root.get("residual")) {
        if (res->get("residual_in_fp32")) {
            residual_in_fp32 = get_bool(res, "residual_in_fp32", residual_in_fp32);
        }
        if (const core::Json* wr = res->get("wide_residual")) {
            num_residuals = get_int(wr, "num_residuals", 3);
            if (wr->get("residual_in_fp32")) {
                residual_in_fp32 = get_bool(wr, "residual_in_fp32", residual_in_fp32);
            }
            if (const core::Json* ret = wr->get("retention")) {
                wide_max_forget = get_float(ret, "max_forget", 0.1f);
            }
        }
    }

    vision = VisionMeta{};
    if (const core::Json* ve = root.get("vision_encoder")) {
        if (ve->is_object()) {
            vision.present = true;
            vision.image_token_id = get_int(ve, "image_token_id", 10);
            vision.image_break_token_id = get_int(ve, "image_break_token_id", 12);
            vision.image_end_token_id = get_int(ve, "image_end_token_id", 13);
            vision.hidden_size = get_int(ve, "hidden_size");
            vision.intermediate_size = get_int(ve, "intermediate_size");
            vision.num_hidden_layers = get_int(ve, "num_hidden_layers");
            vision.num_attention_heads = get_int(ve, "num_attention_heads");
            vision.patch_size = get_int(ve, "patch_size");
            vision.max_image_size = get_int(ve, "max_image_size");
            if (vision.max_image_size <= 0) vision.max_image_size = get_int(ve, "image_size");
            vision.spatial_merge_size = get_int(ve, "spatial_merge_size", 2);
            vision.num_channels = get_int(ve, "num_channels", 3);
            vision.rope_theta = get_float(ve, "rope_theta", 1e4f);
        }
    }

    mtp_fp8_indexer = dsa_fp8_indexer;
    mtp_fp8_kv_cache_given = false;
    if (const core::Json* mtp = root.get("mtp")) {
        mtp_n_layers = get_int(mtp, "n_layers", 0);
        mtp_depth = get_int(mtp, "depth", 0);
        mtp_is_moe = get_bool(mtp, "is_moe", false);
        mtp_shortcut_moe = get_bool(mtp, "shortcut_moe", false);
        if (const core::Json* dsa = mtp->get("dsa")) {
            if (dsa->get("fp8_kv_cache") != nullptr) {
                mtp_fp8_kv_cache = get_bool(dsa, "fp8_kv_cache", false);
                mtp_fp8_kv_cache_given = true;
            }
            mtp_fp8_indexer = get_bool(dsa, "fp8_indexer", dsa_fp8_indexer);
        }
        has_mtp = (mtp_n_layers == 1 && mtp_depth > 0);
    }

    blocks.clear();
    n_gdp = n_dsa = n_moe = n_dense_ffn = 0;
    for (int sub = 0; sub < static_cast<int>(hybrid_layer_pattern.size()); ++sub) {
        char ch = hybrid_layer_pattern[sub];
        if (ch == 'M' || ch == '*') {
            BlockSpec b;
            b.block_idx = static_cast<int>(blocks.size());
            b.mixer_sublayer = sub;
            b.mixer = (ch == 'M') ? MixerKind::Gdp : MixerKind::Dsa;
            if (b.mixer == MixerKind::Gdp) {
                b.gdp_idx = n_gdp++;
            } else {
                b.dsa_idx = n_dsa++;
                if (sub < static_cast<int>(dsa_sharing.size())) {
                    b.has_indexer = (dsa_sharing[sub] == "full");
                } else {
                    b.has_indexer = true;
                }
            }
            blocks.push_back(b);
        } else if ((ch == '-' || ch == 'E') && !blocks.empty() && blocks.back().ffn == FfnKind::None) {
            BlockSpec& b = blocks.back();
            if (ch == 'E') {
                b.ffn = FfnKind::Moe;
                b.moe_idx = n_moe++;
                // Megatron fuses Shortcut MoE weights under the preceding mixer's sublayer index.
                b.ffn_sublayer = shortcut_moe ? b.mixer_sublayer : sub;
            } else {
                b.ffn = FfnKind::Dense;
                b.dense_idx = n_dense_ffn++;
                b.ffn_sublayer = sub;
            }
        } else {
            err = "nemochonk: unexpected symbol in hybrid_layer_pattern at " + std::to_string(sub);
            return false;
        }
    }

    return true;
}

std::string DirectMeta::validate() const {
    if (dim <= 0 || vocab_size <= 0 || n_sublayers <= 0) return "missing dim, vocab_size, or n_layers";
    if (dim % 128 != 0) return "dim must be a multiple of 128 for MXFP8 projections";
    if (static_cast<int>(hybrid_layer_pattern.size()) != n_sublayers)
        return "hybrid_layer_pattern length does not match n_layers";
    if (blocks.empty()) return "no decoder blocks parsed from hybrid_layer_pattern";
    if (n_gdp > 0 && (gdp_n_qk_heads <= 0 || gdp_n_v_heads <= 0 || gdp_qk_head_dim <= 0 || gdp_v_head_dim <= 0))
        return "invalid gdp geometry";
    if (n_dsa > 0 && (n_heads <= 0 || n_kv_heads != 1 || head_dim <= 0 || dsa_head_dim <= 0))
        return "invalid dsa geometry (expected MQA with n_kv_heads=1)";
    if (n_moe > 0) {
        if (num_experts <= 0 || num_experts_per_tok <= 0 || expert_hidden_dim <= 0 || expert_latent_dim <= 0)
            return "invalid moe geometry";
        if (expert_latent_dim % 32 != 0 || expert_hidden_dim % 32 != 0)
            return "moe dimensions must be multiples of 32 for MXFP4";
    }
    if (num_residuals <= 0 || num_residuals > 8) return "unsupported num_residuals";
    if (vision.present) {
        if (vision.hidden_size <= 0 || vision.intermediate_size <= 0 || vision.num_hidden_layers <= 0 ||
            vision.num_attention_heads <= 0 || vision.patch_size <= 0 || vision.max_image_size <= 0 ||
            vision.spatial_merge_size <= 0 || vision.hidden_size % vision.num_attention_heads != 0)
            return "invalid vision_encoder geometry";
        if (vision.num_channels != 3)
            return "unsupported vision_encoder num_channels (expected 3)";
        if (vision.patch_size * vision.spatial_merge_size != 28)
            return "vision_encoder patch_size * spatial_merge_size must be 28";
    }
    return {};
}

void DirectMeta::gguf_kv(std::map<std::string, MetaValue>& out) const {
    out["general.architecture"] = st::meta_string("nemochonk");
    out["nemochonk.block_count"] = st::meta_i64(static_cast<int64_t>(blocks.size()));
    out["nemochonk.sublayer_count"] = st::meta_i64(n_sublayers);
    out["nemochonk.embedding_length"] = st::meta_i64(dim);
    out["nemochonk.attention.head_count"] = st::meta_i64(n_heads);
    out["nemochonk.attention.head_count_kv"] = st::meta_i64(n_kv_heads);
    out["nemochonk.attention.key_length"] = st::meta_i64(head_dim);
    out["nemochonk.feed_forward_length"] = st::meta_i64(hidden_dim);
    out["nemochonk.context_length"] = st::meta_i64(max_position_embeddings);
    out["nemochonk.expert_count"] = st::meta_i64(num_experts);
    out["nemochonk.expert_used_count"] = st::meta_i64(num_experts_per_tok);
    out["nemochonk.expert_feed_forward_length"] = st::meta_i64(expert_hidden_dim);
    out["nemochonk.expert_latent_length"] = st::meta_i64(expert_latent_dim);
    out["nemochonk.expert_shared_count"] = st::meta_i64(num_shared_experts);
    out["nemochonk.wide_residual_streams"] = st::meta_i64(num_residuals);
    out["nemochonk.hybrid_layer_pattern"] = st::meta_string(hybrid_layer_pattern);
    if (vision.present) {
        out["nemochonk.vision.block_count"] = st::meta_i64(vision.num_hidden_layers);
        out["nemochonk.vision.embedding_length"] = st::meta_i64(vision.hidden_size);
        out["nemochonk.vision.feed_forward_length"] = st::meta_i64(vision.intermediate_size);
        out["nemochonk.vision.head_count"] = st::meta_i64(vision.num_attention_heads);
        out["nemochonk.vision.patch_size"] = st::meta_i64(vision.patch_size);
        out["nemochonk.vision.image_size"] = st::meta_i64(vision.max_image_size);
        out["nemochonk.vision.spatial_merge_size"] = st::meta_i64(vision.spatial_merge_size);
        out["nemochonk.vision.image_token_id"] = st::meta_i64(vision.image_token_id);
        out["nemochonk.vision.image_break_token_id"] = st::meta_i64(vision.image_break_token_id);
        out["nemochonk.vision.image_end_token_id"] = st::meta_i64(vision.image_end_token_id);
    }
}

uint64_t DirectMeta::expert_w1_bytes() const {
    return static_cast<uint64_t>(expert_hidden_dim) * static_cast<uint64_t>(expert_latent_dim / 32) * 17ull;
}

uint64_t DirectMeta::expert_w2_bytes() const {
    return static_cast<uint64_t>(expert_latent_dim) * static_cast<uint64_t>(expert_hidden_dim / 32) * 17ull;
}

uint64_t DirectMeta::expert_blob_bytes() const {
    // +256B tail padding so 4-byte aligned vectorized MXFP4 row loads on the last block of w2 stay in-bounds.
    return expert_w1_bytes() + expert_w2_bytes() + 256ull;
}

}  // namespace moengine::models::nemochonk::load
