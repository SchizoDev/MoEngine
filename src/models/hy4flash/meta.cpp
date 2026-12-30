// src/models/hy4flash/meta.cpp - Hy4.1-flash config.json parser and exact NumPy PCG64 Engram multiplier generator.
#include "moengine/models/hy4flash/meta.hpp"

#include "moengine/core/model_file.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>

namespace moengine::models::hy4flash {
namespace {

namespace fs = std::filesystem;

int get_int(const core::Json* obj, const char* key, int def = 0) {
    if (!obj || !obj->is_object()) return def;
    const core::Json* v = obj->get(key);
    return (v && v->is_number()) ? static_cast<int>(v->i64()) : def;
}

int64_t get_i64(const core::Json* obj, const char* key, int64_t def = 0) {
    if (!obj || !obj->is_object()) return def;
    const core::Json* v = obj->get(key);
    return (v && v->is_number()) ? v->i64() : def;
}

double get_dbl(const core::Json* obj, const char* key, double def = 0.0) {
    if (!obj || !obj->is_object()) return def;
    const core::Json* v = obj->get(key);
    return (v && v->is_number()) ? v->num() : def;
}

float get_flt(const core::Json* obj, const char* key, float def = 0.0f) {
    return static_cast<float>(get_dbl(obj, key, static_cast<double>(def)));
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

// ---- Exact NumPy SeedSequence + PCG64 (XSL-RR-128/64) + Lemire bounded int64 ----
// Matches numpy.random.default_rng(entropy).integers(0, bound, size=n, dtype=np.int64).

void seed_sequence_generate_u64(uint64_t entropy, uint64_t out[4]) {
    constexpr uint32_t kInitA = 0x43b0d7e5u;
    constexpr uint32_t kMultA = 0x931e8875u;
    constexpr uint32_t kInitB = 0x8b51f9ddu;
    constexpr uint32_t kMultB = 0x58f38dedu;
    constexpr uint32_t kMixL  = 0xca01f9ddu;
    constexpr uint32_t kMixR  = 0x4973f715u;
    constexpr uint32_t kShift = 16u;

    uint32_t words[2] = {static_cast<uint32_t>(entropy & 0xffffffffull),
                         static_cast<uint32_t>(entropy >> 32)};
    const size_t n_words = (words[1] != 0) ? 2 : 1;

    uint32_t hash_const = kInitA;
    auto hashmix = [&](uint32_t v) -> uint32_t {
        v ^= hash_const;
        hash_const *= kMultA;
        v *= hash_const;
        v ^= v >> kShift;
        return v;
    };
    auto mix = [&](uint32_t x, uint32_t y) -> uint32_t {
        uint32_t r = kMixL * x - kMixR * y;
        r ^= r >> kShift;
        return r;
    };

    uint32_t pool[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < 4; ++i) {
        pool[i] = hashmix(i < n_words ? words[i] : 0u);
    }
    for (size_t i_src = 0; i_src < 4; ++i_src) {
        for (size_t i_dst = 0; i_dst < 4; ++i_dst) {
            if (i_src != i_dst) pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src]));
        }
    }

    uint32_t gen_const = kInitB;
    uint32_t out32[8] = {};
    for (size_t k = 0; k < 8; ++k) {
        uint32_t v = pool[k % 4] ^ gen_const;
        gen_const *= kMultB;
        v *= gen_const;
        v ^= v >> kShift;
        out32[k] = v;
    }
    for (size_t i = 0; i < 4; ++i) {
        out[i] = static_cast<uint64_t>(out32[2 * i]) | (static_cast<uint64_t>(out32[2 * i + 1]) << 32);
    }
}

struct Pcg64 {
    using u128 = unsigned __int128;
    u128 state = 0;
    u128 inc = 0;

    static constexpr u128 kMult =
        (static_cast<u128>(0x2360ed051fc65da4ull) << 64) | static_cast<u128>(0x4385df649fccf645ull);

    void seed(uint64_t entropy) {
        uint64_t s[4] = {};
        seed_sequence_generate_u64(entropy, s);
        const u128 init_state = (static_cast<u128>(s[0]) << 64) | static_cast<u128>(s[1]);
        const u128 init_seq = (static_cast<u128>(s[2]) << 64) | static_cast<u128>(s[3]);
        state = 0;
        inc = (init_seq << 1) | 1u;
        step();
        state += init_state;
        step();
    }

    void step() { state = state * kMult + inc; }

    uint64_t next_u64() {
        step();
        const uint64_t x = static_cast<uint64_t>(state >> 64) ^ static_cast<uint64_t>(state);
        const unsigned rot = static_cast<unsigned>(state >> 122);
        return rot ? ((x >> rot) | (x << (64u - rot))) : x;
    }

    // NumPy random_bounded_uint64_lemire(rng, off=0, rng_max=bound-1):
    uint64_t bounded_u64(uint64_t rng_max) {
        const uint64_t rng_plus1 = rng_max + 1ull;  // bound < 2^63, so no overflow
        u128 m = static_cast<u128>(next_u64()) * static_cast<u128>(rng_plus1);
        uint64_t leftover = static_cast<uint64_t>(m);
        if (leftover < rng_plus1) {
            const uint64_t threshold = (0ull - rng_plus1) % rng_plus1;
            while (leftover < threshold) {
                m = static_cast<u128>(next_u64()) * static_cast<u128>(rng_plus1);
                leftover = static_cast<uint64_t>(m);
            }
        }
        return static_cast<uint64_t>(m >> 64);
    }
};

}  // namespace

std::vector<int64_t> draw_engram_multipliers(int64_t seed, int layer_id_1based, int max_ngram_size,
                                             int64_t compressed_vocab_size) {
    std::vector<int64_t> out;
    if (max_ngram_size <= 0 || compressed_vocab_size <= 0) return out;
    const int64_t half_bound =
        std::max<int64_t>(1, (std::numeric_limits<int64_t>::max() / compressed_vocab_size) / 2);
    Pcg64 rng;
    rng.seed(static_cast<uint64_t>(seed + 10007ll * static_cast<int64_t>(layer_id_1based)));
    out.resize(static_cast<size_t>(max_ngram_size));
    for (int i = 0; i < max_ngram_size; ++i) {
        const uint64_t drawn = (half_bound > 1) ? rng.bounded_u64(static_cast<uint64_t>(half_bound - 1)) : 0ull;
        out[static_cast<size_t>(i)] = static_cast<int64_t>(drawn) * 2 + 1;
    }
    return out;
}

bool Hy4Meta::load(const std::string& dir, std::string& err) {
    const fs::path cfg_path = fs::path(dir) / "config.json";
    std::vector<uint8_t> raw;
    if (!core::read_range(core::FileRange(cfg_path.string()), raw, err)) {
        err = "hy4flash: cannot read config.json: " + err;
        return false;
    }
    safetensors::ModelConfig qcfg;
    if (!safetensors::load_model_config(dir, qcfg, err)) {
        err = "hy4flash: quant_schema load failed: " + err;
        return false;
    }
    return from_json(std::string(raw.begin(), raw.end()), err, &qcfg);
}

bool Hy4Meta::from_json(const std::string& config_json, std::string& err,
                        const safetensors::ModelConfig* quant_cfg) {
    *this = Hy4Meta{};
    if (quant_cfg) quant = *quant_cfg;

    core::Json root;
    if (!core::parse_json(config_json.data(), config_json.size(), root, err)) {
        err = "hy4flash: config.json parse error: " + err;
        return false;
    }
    if (!root.is_object()) {
        err = "hy4flash: config.json root is not an object";
        return false;
    }

    const core::Json* tc = root.get("text_config");
    const core::Json& cfg = (tc && tc->is_object()) ? *tc : root;

    model_type = get_str(&cfg, "model_type", get_str(&root, "model_type"));
    if (const core::Json* ar = root.get("architectures"); ar && ar->is_array()) {
        for (const auto& x : ar->items) {
            if (x.is_string()) architectures.push_back(x.s);
        }
    }
    if (architectures.empty()) {
        if (const core::Json* ar = cfg.get("architectures"); ar && ar->is_array()) {
            for (const auto& x : ar->items) {
                if (x.is_string()) architectures.push_back(x.s);
            }
        }
    }

    vocab_size = get_int(&cfg, "vocab_size", get_int(&root, "vocab_size"));
    hidden_size = get_int(&cfg, "hidden_size", get_int(&root, "hidden_size"));
    num_hidden_layers = get_int(&cfg, "num_hidden_layers", get_int(&root, "num_hidden_layers"));
    max_position_embeddings = get_int(&cfg, "max_position_embeddings", 1048576);
    bos_token_id = get_int(&cfg, "bos_token_id", 120000);
    eos_token_id = get_int(&cfg, "eos_token_id", 120025);
    pad_token_id = get_int(&cfg, "pad_token_id", 120002);
    tie_word_embeddings = get_bool(&cfg, "tie_word_embeddings", false);

    enable_ihc = get_bool(&cfg, "enable_ihc", true);
    hc_mult = get_int(&cfg, "hc_mult", kHcMult);
    hc_eps = get_flt(&cfg, "hc_eps", 1e-6f);
    hc_magnitude = get_flt(&cfg, "hc_magnitude", 2.0f);
    rms_norm_eps = get_flt(&cfg, "rms_norm_eps", 1e-5f);
    sandwich_norm = get_bool(&cfg, "sandwich_norm", true);
    dsa_skip_attn_post_norm = get_bool(&cfg, "dsa_skip_attn_post_norm", false);
    enable_lm_head_fp32 = get_bool(&cfg, "enable_lm_head_fp32", true);

    num_attention_heads = get_int(&cfg, "num_attention_heads", 32);
    swa_num_attention_heads = get_int(&cfg, "swa_num_attention_heads", 64);
    q_lora_rank = get_int(&cfg, "q_lora_rank", 1024);
    kv_lora_rank = get_int(&cfg, "kv_lora_rank", 512);
    qk_nope_head_dim = get_int(&cfg, "qk_nope_head_dim", 192);
    qk_rope_head_dim = get_int(&cfg, "qk_rope_head_dim", 64);
    v_head_dim = get_int(&cfg, "v_head_dim", 256);
    sliding_window = get_int(&cfg, "sliding_window", 512);
    gated_mla = get_bool(&cfg, "gated_mla", true);
    learnable_sink = get_bool(&cfg, "learnable_sink", true);
    qk_norm = get_bool(&cfg, "qk_norm", true);

    if (const core::Json* rp = cfg.get("rope_parameters"); rp && rp->is_object()) {
        if (const core::Json* dsa_rp = rp->get("deepseek_sparse_attention"); dsa_rp && dsa_rp->is_object()) {
            rope_theta_sparse = get_dbl(dsa_rp, "rope_theta", 10000000.0);
            mrope_interleaved = get_bool(dsa_rp, "mrope_interleaved", true);
            if (const core::Json* ms = dsa_rp->get("mrope_section"); ms && ms->is_array() && ms->items.size() == 3) {
                for (size_t i = 0; i < 3; ++i) mrope_section[i] = static_cast<int>(ms->items[i].i64());
            }
        }
        if (const core::Json* swa_rp = rp->get("sliding_attention"); swa_rp && swa_rp->is_object()) {
            rope_theta_swa = get_dbl(swa_rp, "rope_theta", 10000.0);
        }
    }

    use_compressed_indexer = get_bool(&cfg, "use_compressed_indexer", true);
    index_n_heads = get_int(&cfg, "compressed_indexer_num_attention_heads", get_int(&cfg, "index_n_heads", 16));
    index_head_dim = get_int(&cfg, "compressed_indexer_head_dim", get_int(&cfg, "index_head_dim", kIndexHeadDim));
    index_topk = get_int(&cfg, "index_topk", 2048);
    compressed_indexer_compress_ratio = get_int(&cfg, "compressed_indexer_compress_ratio", kIndexCompressRatio);
    compressed_indexer_group_topk = get_int(&cfg, "compressed_indexer_group_topk", index_topk / kIndexCompressRatio);

    intermediate_size = get_int(&cfg, "intermediate_size", 13824);
    n_routed_experts = get_int(&cfg, "n_routed_experts", 512);
    n_shared_experts = get_int(&cfg, "n_shared_experts", 1);
    num_experts_per_tok = get_int(&cfg, "num_experts_per_tok", 16);
    routed_expert_hidden_size = get_int(&cfg, "routed_expert_hidden_size", 1536);
    moe_intermediate_size = get_int(&cfg, "moe_intermediate_size", 1536);
    routed_scaling_factor = get_flt(&cfg, "routed_scaling_factor", 3.998f);
    swiglu_limit = get_flt(&cfg, "swiglu_limit", 10.0f);
    moe_router_use_sigmoid = get_bool(&cfg, "moe_router_use_sigmoid", true);
    moe_router_enable_expert_bias = get_bool(&cfg, "moe_router_enable_expert_bias", true);
    norm_topk_prob = get_bool(&cfg, "norm_topk_prob", true);

    // Layer attention & MLP schedules
    is_swa.assign(static_cast<size_t>(std::max(0, num_hidden_layers)), 0);
    is_moe.assign(static_cast<size_t>(std::max(0, num_hidden_layers)), 0);
    if (const core::Json* lt = cfg.get("layer_types"); lt && lt->is_array() &&
        static_cast<int>(lt->items.size()) == num_hidden_layers) {
        for (int i = 0; i < num_hidden_layers; ++i) {
            is_swa[static_cast<size_t>(i)] = (lt->items[static_cast<size_t>(i)].s == "sliding_attention") ? 1 : 0;
        }
    } else if (const core::Json* sp = cfg.get("swa_pattern"); sp && sp->is_array() &&
               static_cast<int>(sp->items.size()) == num_hidden_layers) {
        for (int i = 0; i < num_hidden_layers; ++i) {
            is_swa[static_cast<size_t>(i)] = (sp->items[static_cast<size_t>(i)].i64() != 0) ? 1 : 0;
        }
    }
    if (const core::Json* ml = cfg.get("mlp_layer_types"); ml && ml->is_array() &&
        static_cast<int>(ml->items.size()) == num_hidden_layers) {
        for (int i = 0; i < num_hidden_layers; ++i) {
            is_moe[static_cast<size_t>(i)] = (ml->items[static_cast<size_t>(i)].s == "sparse") ? 1 : 0;
        }
    } else {
        const int first_dense = get_int(&cfg, "first_k_dense_replace", 1);
        for (int i = 0; i < num_hidden_layers; ++i) {
            is_moe[static_cast<size_t>(i)] = (i >= first_dense) ? 1 : 0;
        }
    }

    layer_to_sparse_idx.assign(static_cast<size_t>(std::max(0, num_hidden_layers)), -1);
    layer_to_swa_idx.assign(static_cast<size_t>(std::max(0, num_hidden_layers)), -1);
    layer_to_moe_idx.assign(static_cast<size_t>(std::max(0, num_hidden_layers)), -1);
    layer_to_engram_idx.assign(static_cast<size_t>(std::max(0, num_hidden_layers)), -1);
    n_sparse_layers = n_swa_layers = n_moe_layers = 0;
    for (int i = 0; i < num_hidden_layers; ++i) {
        if (is_swa[static_cast<size_t>(i)]) layer_to_swa_idx[static_cast<size_t>(i)] = n_swa_layers++;
        else layer_to_sparse_idx[static_cast<size_t>(i)] = n_sparse_layers++;
        if (is_moe[static_cast<size_t>(i)]) layer_to_moe_idx[static_cast<size_t>(i)] = n_moe_layers++;
    }

    // Engram config
    engram_max_ngram_size = get_int(&cfg, "engram_max_ngram_size", kEngramMaxOrder);
    engram_n_head_per_ngram = get_int(&cfg, "engram_n_head_per_ngram", kEngramHeadsPerOrder);
    engram_n_embed_per_ngram = get_int(&cfg, "engram_n_embed_per_ngram", 768);
    engram_head_dim = engram_n_head_per_ngram > 0 ? engram_n_embed_per_ngram / engram_n_head_per_ngram : 96;
    engram_pad_id = get_int(&cfg, "engram_pad_id", pad_token_id);
    engram_seed = get_i64(&cfg, "engram_seed", 0);
    engram_fp8_embedding = get_bool(&cfg, "engram_fp8_embedding", false);
    if (const core::Json* el = cfg.get("engram_layer_ids"); el && el->is_array()) {
        const core::Json* vs_map = cfg.get("engram_layer_head_vocab_sizes");
        for (const auto& item : el->items) {
            Hy4EngramLayerConfig ec;
            ec.layer_id_1based = static_cast<int>(item.i64());
            ec.layer_idx_0based = ec.layer_id_1based - 1;
            if (vs_map && vs_map->is_object()) {
                if (const core::Json* orders = vs_map->get(std::to_string(ec.layer_id_1based));
                    orders && orders->is_array()) {
                    for (const auto& ord : orders->items) {
                        if (!ord.is_array()) continue;
                        for (const auto& p : ord.items) {
                            ec.head_offsets.push_back(ec.total_rows);
                            const int64_t sz = p.i64();
                            ec.head_vocab_sizes.push_back(sz);
                            ec.total_rows += sz;
                        }
                    }
                }
            }
            if (ec.layer_idx_0based >= 0 && ec.layer_idx_0based < num_hidden_layers) {
                layer_to_engram_idx[static_cast<size_t>(ec.layer_idx_0based)] = static_cast<int>(engram_layers.size());
            }
            engram_layers.push_back(std::move(ec));
        }
    }

    // DFly2.1 config (top-level keys in config.json)
    if (root.get("dfly_num_hidden_layers") != nullptr || root.get("dfly_block_size") != nullptr) {
        dfly.present = true;
        dfly.block_size = get_int(&root, "dfly_block_size", 8);
        dfly.num_hidden_layers = get_int(&root, "dfly_num_hidden_layers", 5);
        dfly.intermediate_size = get_int(&root, "dfly_intermediate_size", 9216);
        dfly.mask_token_id = get_int(&root, "dfly_mask_token_id", 120009);
        dfly.rms_norm_eps = get_flt(&root, "dfly_rms_norm_eps", 1e-5f);
        dfly.attn_causal = get_bool(&root, "dfly_attn_causal", true);
        dfly.attn_post_proj_norm = get_bool(&root, "dfly_attn_post_proj_norm", true);
        dfly.sample_from_anchor = get_bool(&root, "dfly_sample_from_anchor", true);
        dfly.enable_hidden_correction = get_bool(&root, "dfly_enable_hidden_correction", false);
        dfly.enable_logit_correction = get_bool(&root, "dfly_enable_logit_correction", false);
        dfly.logit_correction_intermediate_size = get_int(&root, "dfly_logit_correction_intermediate_size", 3072);
        dfly.logit_correction_num_slots = get_int(&root, "dfly_logit_correction_num_slots", 7);
        dfly.logit_correction_rank = get_int(&root, "dfly_logit_correction_rank", 128);
        dfly.enable_confidence_head = get_bool(&root, "dfly_enable_confidence_head", false);
        dfly.confidence_head_with_lc = get_bool(&root, "dfly_confidence_head_with_lc", false);
        dfly.mtp_fusion = get_str(&root, "dfly_mtp_fusion", "fuse012");
        dfly.use_mtp_fuse012 = get_bool(&root, "dfly_use_mtp_fuse012", dfly.mtp_fusion == "fuse012");
        dfly.has_own_lm_head = get_bool(&root, "dfly_has_own_lm_head", false);
        dfly.enable_lm_head_fp32 = get_bool(&root, "dfly_enable_lm_head_fp32", false);
        if (const core::Json* clw = root.get("dfly_context_local_window"); clw && clw->is_number())
            dfly.context_local_window = static_cast<int>(clw->i64());
        dfly.target_index_topk = get_int(&root, "dfly_target_index_topk", index_topk);
        dfly.draft_index_topk = ((dfly.target_index_topk + dfly.context_local_window + dfly.block_size + 127) / 128) * 128;
        if (const core::Json* kv_l = root.get("dfly_target_kv_layers"); kv_l && kv_l->is_array()) {
            for (const auto& x : kv_l->items) dfly.target_kv_layers.push_back(static_cast<int>(x.i64()));
        }
        if (const core::Json* idx_l = root.get("dfly_target_index_layer"); idx_l && idx_l->is_array()) {
            for (const auto& x : idx_l->items) dfly.target_index_layers.push_back(static_cast<int>(x.i64()));
        }
    }

    // Vision config
    if (const core::Json* vc = root.get("vision_config"); vc && vc->is_object()) {
        vision.present = true;
        vision.hidden_size = get_int(vc, "hidden_size", 1152);
        vision.intermediate_size = get_int(vc, "intermediate_size", 4304);
        vision.num_hidden_layers = get_int(vc, "num_hidden_layers", 27);
        vision.num_attention_heads = get_int(vc, "num_attention_heads", 16);
        vision.patch_size = get_int(vc, "patch_size", 16);
        vision.spatial_merge_size = get_int(vc, "spatial_merge_size", get_int(&root, "spatial_merge_size", 2));
        vision.out_hidden_size = get_int(vc, "out_hidden_size", hidden_size);
        vision.max_image_size = get_int(vc, "max_image_size", 2048);
        vision.min_image_size = get_int(vc, "min_image_size", 512);
        vision.img_max_token_num = get_int(vc, "img_max_token_num", 4096);
        vision.rms_norm_eps = get_flt(vc, "rms_norm_eps", 1e-5f);
        vision.rope_2d_theta = get_flt(vc, "rope_2d_theta", 10000.0f);
        vision.perceive_pre_norm = get_bool(vc, "perceive_pre_norm", true);
        vision.perceive_post_norm = get_bool(vc, "perceive_post_norm", false);
        vision.image_start_token_id = get_int(&root, "image_start_token_id", 120118);
        vision.image_end_token_id = get_int(&root, "image_end_token_id", 120119);
        vision.image_token_id = get_int(&root, "image_token_id", 120120);
        vision.image_newline_token_id = get_int(&root, "image_newline_token_id", 120121);
        vision.video_start_token_id = get_int(&root, "video_start_token_id", 120122);
        vision.video_end_token_id = get_int(&root, "video_end_token_id", 120123);
        vision.video_token_id = get_int(&root, "video_token_id", 120124);
    }

    return true;
}

std::string Hy4Meta::validate() const {
    if (model_type != "hy_v4_flash") return "model_type must be 'hy_v4_flash', got '" + model_type + "'";
    if (hidden_size <= 0 || hidden_size % 128 != 0) return "invalid hidden_size";
    if (vocab_size <= 0) return "invalid vocab_size";
    if (num_hidden_layers <= 0) return "invalid num_hidden_layers";
    if (hc_mult != kHcMult) return "unsupported hc_mult (expected 4)";
    if (!enable_ihc) return "expected enable_ihc=true";
    if (q_lora_rank <= 0 || kv_lora_rank <= 0 || qk_nope_head_dim <= 0 || qk_rope_head_dim != 64 || v_head_dim <= 0)
        return "invalid MLA geometry";
    if (mrope_section[0] + mrope_section[1] + mrope_section[2] != qk_rope_head_dim / 2)
        return "mrope_section must sum to qk_rope_head_dim / 2";
    if (use_compressed_indexer && (index_head_dim != kIndexHeadDim || compressed_indexer_compress_ratio != kIndexCompressRatio))
        return "unsupported compressed_indexer geometry";
    if (n_moe_layers > 0) {
        if (n_routed_experts <= 0 || n_routed_experts > 512 || (n_routed_experts % 32) != 0)
            return "invalid n_routed_experts";
        if (num_experts_per_tok <= 0 || num_experts_per_tok > 16)
            return "invalid num_experts_per_tok";
        if (routed_expert_hidden_size <= 0 || (routed_expert_hidden_size % 64) != 0 ||
            moe_intermediate_size <= 0 || (moe_intermediate_size % 64) != 0)
            return "invalid LatentMoE dimensions (must be multiples of 64)";
    }
    if (engram_fp8_embedding) return "engram_fp8_embedding=true is not supported (expected native BF16)";
    if (!engram_layers.empty() && (engram_max_ngram_size < 2 || engram_max_ngram_size > 3))
        return "engram_max_ngram_size out of supported range (2..3)";
    for (const auto& ec : engram_layers) {
        if (ec.layer_idx_0based < 0 || ec.layer_idx_0based >= num_hidden_layers)
            return "engram_layer_ids entry out of range";
        const int expected_heads = (engram_max_ngram_size - 1) * engram_n_head_per_ngram;
        if (static_cast<int>(ec.head_vocab_sizes.size()) != expected_heads || ec.total_rows <= 0)
            return "invalid engram_layer_head_vocab_sizes";
    }
    if (quant.quant_schema == safetensors::QuantSchema::Unsupported)
        return "unsupported quantization schema: " + quant.quant_method_raw;
    if (quant.four_over_six) return "NVFP4 four_over_six=true is not supported";
    if (dfly.present) {
        if (dfly.block_size < 2 || dfly.block_size > 17) return "dfly_block_size out of range (2..17)";
        if (dfly.num_hidden_layers <= 0 || dfly.num_hidden_layers > 16) return "unsupported dfly_num_hidden_layers";
        if (static_cast<int>(dfly.target_kv_layers.size()) != dfly.num_hidden_layers ||
            static_cast<int>(dfly.target_index_layers.size()) != dfly.num_hidden_layers)
            return "dfly target layer lists must match dfly_num_hidden_layers";
        for (int t : dfly.target_kv_layers) {
            if (t < 0 || t >= num_hidden_layers) return "dfly_target_kv_layers entry out of range";
            if (is_swa[static_cast<size_t>(t)] != 0) return "dfly_target_kv_layers must name Sparse MLA layers";
            if (!use_compressed_indexer) return "dfly draft needs the compressed indexer";
        }
        for (int t : dfly.target_index_layers) {
            if (t < 0 || t >= num_hidden_layers) return "dfly_target_index_layer entry out of range";
            if (is_swa[static_cast<size_t>(t)] != 0) return "dfly_target_index_layer must name Sparse MLA layers";
        }
        if (dfly.context_local_window != 0) return "dfly_context_local_window != 0 is not supported";
        if (!dfly.sample_from_anchor) return "dfly_sample_from_anchor=false is not supported";
        if (!dfly.use_mtp_fuse012 || dfly.mtp_fusion != "fuse012") return "dfly mtp_fusion must be fuse012";
        if (dfly.enable_hidden_correction) return "dfly hidden correction is not supported";
        if (!dfly.enable_logit_correction) return "dfly logit correction is required";
        if (dfly.has_own_lm_head) return "dfly with its own lm_head is not supported";
        if (dfly.target_index_topk != index_topk) return "dfly_target_index_topk must equal index_topk";
        if (dfly.logit_correction_rank <= 0 || dfly.logit_correction_intermediate_size <= 0 ||
            dfly.logit_correction_num_slots < dfly.block_size - 1)
            return "unsupported dfly logit correction geometry";
        if (dfly.enable_confidence_head && dfly.confidence_head_with_lc && dfly.logit_correction_rank <= 0)
            return "unsupported dfly confidence head geometry";
        if (dfly.intermediate_size <= 0 || (dfly.intermediate_size % 64) != 0)
            return "invalid dfly_intermediate_size";
        if (dfly.mask_token_id < 0 || dfly.mask_token_id >= vocab_size) return "dfly_mask_token_id outside vocab";
    }
    return {};
}

}  // namespace moengine::models::hy4flash
