// src/models/inkling2/meta.cpp - Inkling 2 Mini config.json / hf_quant_config.json parser and walk schedule builder.
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2ModelConfig / Inkling2LoopModel.
#include "moengine/models/inkling2/meta.hpp"

#include "moengine/core/model_file.hpp"
#include "moengine/json.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>

namespace moengine::models::inkling2 {
namespace {

namespace fs = std::filesystem;

bool read_json_file(const fs::path& path, core::Json& out, std::string& err) {
    std::vector<uint8_t> raw;
    if (!core::read_range(core::FileRange(path.string()), raw, err)) {
        err = path.string() + ": " + err;
        return false;
    }
    const std::string text(raw.begin(), raw.end());
    if (!core::parse_json(text.data(), text.size(), out, err)) {
        err = path.string() + ": " + err;
        return false;
    }
    if (!out.is_object()) {
        err = path.string() + ": root is not a JSON object";
        return false;
    }
    return true;
}

int get_int(const core::Json& obj, const char* key, int def) {
    const core::Json* v = obj.get(key);
    if (!v || !v->is_number()) return def;
    return static_cast<int>(std::llround(v->as_double()));
}

float get_float(const core::Json& obj, const char* key, float def) {
    const core::Json* v = obj.get(key);
    if (!v || !v->is_number()) return def;
    return static_cast<float>(v->as_double());
}

bool get_bool(const core::Json& obj, const char* key, bool def) {
    const core::Json* v = obj.get(key);
    if (!v || v->type != core::Json::Type::Bool) return def;
    return v->b;
}

std::string get_str(const core::Json& obj, const char* key, const std::string& def = {}) {
    const core::Json* v = obj.get(key);
    if (!v || !v->is_string()) return def;
    return v->s;
}

void build_schedule(Inkling2Meta& m) {
    m.visits.clear();
    m.walk.clear();
    m.n_full_visits = 0;
    m.n_swa_visits = 0;

    auto push_visit = [&](int layer, int pass, int slot) {
        LoopVisit v;
        v.visit_idx = static_cast<int>(m.visits.size());
        v.layer = layer;
        v.pass = pass;
        v.slot = slot;
        v.is_local = (layer >= 0 && layer < static_cast<int>(m.is_local.size())) && (m.is_local[layer] != 0);
        if (v.is_local) v.swa_slot = m.n_swa_visits++;
        else v.full_slot = m.n_full_visits++;
        m.visits.push_back(v);
    };

    if (m.has_loop) {
        const int n_core = m.core_end - m.core_start;
        for (int l = 0; l < m.core_start; ++l) push_visit(l, 0, l);
        for (int p = 0; p < m.num_passes; ++p) {
            for (int l = m.core_start; l < m.core_end; ++l) {
                const int slot = (p == 0) ? l : (m.num_hidden_layers + (p - 1) * n_core + (l - m.core_start));
                push_visit(l, p, slot);
            }
        }
        for (int l = m.core_end; l < m.num_hidden_layers; ++l) push_visit(l, 0, l);
    } else {
        for (int l = 0; l < m.num_hidden_layers; ++l) push_visit(l, 0, l);
    }

    // Build exact AttnRes block-count walk matching vLLM Inkling2LoopModel.forward():
    //   - stack[0] starts as embed_norm(embed(ids)), num_blocks = 0.
    //   - Layer i with i % block_size == 0 finishes partial block after attention (num_blocks += 1).
    //   - At layer == core_start, pass == 0: save prelude_blocks = num_blocks and prelude_partial = stack[num_blocks].
    //   - At layer == core_start, pass > 0: bank = stack[prelude_blocks + 1 .. num_blocks], reset num_blocks = prelude_blocks.
    int num_blocks = 0;
    int prelude_blocks = 0;
    int max_blocks = 0;
    m.walk.reserve(m.visits.size());
    for (const LoopVisit& v : m.visits) {
        WalkStep s;
        s.visit_idx = v.visit_idx;
        s.layer = v.layer;
        s.pass = v.pass;
        s.slot = v.slot;
        s.is_local = v.is_local;
        s.is_core = m.is_core_layer(v.layer);
        s.is_block_start = (m.n_layers_per_attn_res_block > 0) && (v.layer % m.n_layers_per_attn_res_block == 0);
        if (m.has_loop && v.layer == m.core_start) {
            if (v.pass == 0) {
                s.save_prelude = true;
                prelude_blocks = num_blocks;
            } else {
                s.restart_loop = true;
                num_blocks = prelude_blocks;
            }
        }
        s.has_messages = (v.pass > 0);
        s.num_blocks_before = num_blocks;
        if (s.is_block_start) num_blocks += 1;
        s.num_blocks_after = num_blocks;
        max_blocks = std::max(max_blocks, num_blocks);
        m.walk.push_back(s);
    }
    m.max_attn_res_blocks = max_blocks;
}

}  // namespace

bool Inkling2Meta::load(const std::string& checkpoint_dir, std::string& err) {
    *this = Inkling2Meta{};
    const fs::path dir(checkpoint_dir);
    core::Json root;
    if (!read_json_file(dir / "config.json", root, err)) return false;

    model_type = get_str(root, "model_type");
    if (const core::Json* archs = root.get("architectures"); archs && archs->is_array()) {
        for (const core::Json& item : archs->items) {
            if (item.is_string()) architectures.push_back(item.s);
        }
    }
    eos_token_id = get_int(root, "eos_token_id", 200006);

    const core::Json* tc = root.get("text_config");
    const core::Json& cfg = (tc && tc->is_object()) ? *tc : root;
    text_model_type = get_str(cfg, "model_type", model_type);

    hidden_size = get_int(cfg, "hidden_size", 2304);
    num_hidden_layers = get_int(cfg, "num_hidden_layers", 24);
    vocab_size = get_int(cfg, "vocab_size", 201024);
    unpadded_vocab_size = get_int(cfg, "unpadded_vocab_size", vocab_size);
    max_position_embeddings = get_int(cfg, "model_max_length", get_int(cfg, "max_position_embeddings", 1048576));

    num_attention_heads = get_int(cfg, "num_attention_heads", 24);
    num_key_value_heads = get_int(cfg, "num_key_value_heads", 8);
    head_dim = get_int(cfg, "head_dim", 128);
    const int swa_heads = get_int(cfg, "swa_num_attention_heads", num_attention_heads);
    const int swa_kv_heads = get_int(cfg, "swa_num_key_value_heads", num_key_value_heads);
    const int swa_head_dim = get_int(cfg, "swa_head_dim", head_dim);
    if (swa_heads != num_attention_heads || swa_kv_heads != num_key_value_heads || swa_head_dim != head_dim) {
        err = "inkling2: swa head geometry differs from full attention geometry";
        return false;
    }

    d_rel = get_int(cfg, "d_rel", 16);
    rel_extent = get_int(cfg, "rel_extent", 1024);
    sliding_window_size = get_int(cfg, "sliding_window_size", 1024);
    sconv_kernel_size = get_int(cfg, "sconv_kernel_size", 4);
    q_bias = get_bool(cfg, "q_bias", false);
    o_bias = get_bool(cfg, "o_bias", false);
    use_value_norm_no_gamma = get_bool(cfg, "use_value_norm_no_gamma", true);
    log_scaling_n_floor = get_int(cfg, "log_scaling_n_floor", 8192);
    log_scaling_alpha = get_float(cfg, "log_scaling_alpha", 0.1f);
    rms_norm_eps = get_float(cfg, "rms_norm_eps", 1e-6f);
    qk_l2_clip_threshold = get_float(cfg, "qk_l2_clip_threshold", 22.627416997969522f);
    rel_l2_clip_threshold = get_float(cfg, "rel_l2_clip_threshold", 8.0f);
    final_logit_softcapping = get_float(cfg, "final_logit_softcapping", 30.0f);

    n_layers_per_attn_res_block = get_int(cfg, "n_layers_per_attn_res_block", 6);
    attn_res_normalize_values = get_bool(cfg, "attn_res_normalize_values", true);

    n_routed_experts = get_int(cfg, "n_routed_experts", 128);
    num_experts_per_tok = get_int(cfg, "num_experts_per_tok", 8);
    n_shared_experts = get_int(cfg, "n_shared_experts", 0);
    intermediate_size = get_int(cfg, "intermediate_size", 1152);
    mlp_gate_softcap = get_float(cfg, "mlp_gate_softcap", 4.0f);
    mlp_up_softcap = get_float(cfg, "mlp_up_softcap", 25.0f);
    route_scale = get_float(cfg, "route_scale", 8.0f);
    use_gate_bias = get_bool(cfg, "use_gate_bias", true);

    is_local.assign(static_cast<size_t>(std::max(0, num_hidden_layers)), 0);
    if (const core::Json* locals = cfg.get("local_layer_ids"); locals && locals->is_array()) {
        for (const core::Json& it : locals->items) {
            if (it.is_number()) {
                const int id = static_cast<int>(std::llround(it.as_double()));
                if (id >= 0 && id < num_hidden_layers) is_local[static_cast<size_t>(id)] = 1;
            }
        }
    }

    if (const core::Json* lc = cfg.get("loop_config"); lc && lc->is_object()) {
        has_loop = true;
        core_start = get_int(*lc, "core_start", 6);
        core_end = get_int(*lc, "core_end", 18);
        num_passes = get_int(*lc, "num_passes", 3);
        gate_rank = get_int(*lc, "gate_rank", 64);
        is_varloop = get_bool(*lc, "is_varloop", false);
    }

    // Parse hf_quant_config.json (authoritative per-layer NVFP4 vs MXFP8 assignment in official vLLM Inkling2QuantConfig).
    is_mxfp8_layer.assign(static_cast<size_t>(std::max(0, num_hidden_layers)), 0);
    if (fs::is_regular_file(dir / "hf_quant_config.json")) {
        core::Json qroot;
        if (!read_json_file(dir / "hf_quant_config.json", qroot, err)) return false;
        const core::Json* mobj = qroot.get("model");
        const core::Json* groups = (mobj && mobj->is_object()) ? mobj->get("parameter_groups") : nullptr;
        if (groups && groups->is_array()) {
            std::set<std::string> mxfp8_tensors;
            for (const core::Json& g : groups->items) {
                if (!g.is_object()) continue;
                const std::string compute = get_str(g, "compute_dtype");
                if (!compute.empty() && compute != "float32" && compute != "bfloat16" &&
                    compute != "nvfp4" && compute != "mxfp8") {
                    err = "inkling2: unsupported compute_dtype '" + compute + "' in hf_quant_config.json";
                    return false;
                }
                const core::Json* ts = g.get("tensors");
                if (!ts || !ts->is_array()) continue;
                const std::string transform = get_str(g, "weight_transform");
                if (compute == "nvfp4" && !transform.empty() && transform != "nvfp4_nearest") {
                    err = "inkling2: unsupported NVFP4 weight_transform '" + transform + "'";
                    return false;
                }
                if (compute == "mxfp8") {
                    if (!transform.empty() && transform != "mxfp8_nearest") {
                        err = "inkling2: unsupported MXFP8 weight_transform '" + transform + "'";
                        return false;
                    }
                    for (const core::Json& t : ts->items) {
                        if (t.is_string()) mxfp8_tensors.insert(t.s);
                    }
                }
            }
            for (int l = 0; l < num_hidden_layers; ++l) {
                const std::string w13 = "model.llm.layers." + std::to_string(l) + ".mlp.experts.w13_weight";
                const std::string w2 = "model.llm.layers." + std::to_string(l) + ".mlp.experts.w2_weight";
                const bool m13 = mxfp8_tensors.count(w13) > 0;
                const bool m2 = mxfp8_tensors.count(w2) > 0;
                if (m13 != m2) {
                    err = "inkling2: layer " + std::to_string(l) + " mixes NVFP4 and MXFP8 between w13 and w2";
                    return false;
                }
                if (m13) is_mxfp8_layer[static_cast<size_t>(l)] = 1;
            }
        }
    }

    layer_to_nvfp4_idx.assign(static_cast<size_t>(std::max(0, num_hidden_layers)), -1);
    layer_to_mxfp8_idx.assign(static_cast<size_t>(std::max(0, num_hidden_layers)), -1);
    n_nvfp4_layers = 0;
    n_mxfp8_layers = 0;
    for (int l = 0; l < num_hidden_layers; ++l) {
        if (is_mxfp8_layer[static_cast<size_t>(l)]) layer_to_mxfp8_idx[static_cast<size_t>(l)] = n_mxfp8_layers++;
        else layer_to_nvfp4_idx[static_cast<size_t>(l)] = n_nvfp4_layers++;
    }

    // Optional generation_config.json
    if (fs::is_regular_file(dir / "generation_config.json")) {
        core::Json gen;
        std::string gerr;
        if (read_json_file(dir / "generation_config.json", gen, gerr)) {
            if (const core::Json* t = gen.get("temperature"); t && t->is_number()) {
                has_default_temp = true;
                default_temp = static_cast<float>(t->as_double());
            }
            if (const core::Json* p = gen.get("pad_token_id"); p && p->is_number()) {
                pad_token_id = static_cast<int>(std::llround(p->as_double()));
            }
            if (const core::Json* e = gen.get("eos_token_id"); e && e->is_number()) {
                eos_token_id = static_cast<int>(std::llround(e->as_double()));
            }
        }
    }

    // Optional mtp_config (DSpark drafter)
    if (const core::Json* mc = root.get("mtp_config"); mc && mc->is_object()) {
        mtp.present = true;
        mtp.hidden_size = get_int(*mc, "hidden_size", hidden_size);
        mtp.num_hidden_layers = get_int(*mc, "num_hidden_layers", 3);
        mtp.num_attention_heads = get_int(*mc, "num_attention_heads", 24);
        mtp.num_key_value_heads = get_int(*mc, "num_key_value_heads", 8);
        mtp.head_dim = get_int(*mc, "head_dim", 128);
        mtp.intermediate_size = get_int(*mc, "intermediate_size", 9216);
        mtp.max_position_embeddings = get_int(*mc, "max_position_embeddings", max_position_embeddings);
        mtp.rms_norm_eps = get_float(*mc, "rms_norm_eps", 1e-6f);
        mtp.rope_theta = get_float(*mc, "rope_theta", 1000000.0f);
        mtp.sliding_window_size = get_int(*mc, "sliding_window_size", 1024);
        mtp.block_size = get_int(*mc, "block_size", 8);
        mtp.markov_rank = get_int(*mc, "markov_rank", 256);
        mtp.markov_head_type = get_str(*mc, "markov_head_type", "rnn_hidden");
        mtp.is_local.assign(static_cast<size_t>(std::max(0, mtp.num_hidden_layers)), 0);
        if (const core::Json* locals = mc->get("local_layer_ids"); locals && locals->is_array()) {
            for (const core::Json& it : locals->items) {
                if (it.is_number()) {
                    const int id = static_cast<int>(std::llround(it.as_double()));
                    if (id >= 0 && id < mtp.num_hidden_layers) mtp.is_local[static_cast<size_t>(id)] = 1;
                }
            }
        }
        if (const core::Json* tids = mc->get("target_layer_ids"); tids && tids->is_array()) {
            for (const core::Json& it : tids->items) {
                if (it.is_number()) mtp.target_layer_ids.push_back(static_cast<int>(std::llround(it.as_double())));
            }
        }
    }

    // Optional vision_config + processor_config.json
    if (const core::Json* vc = root.get("vision_config"); vc && vc->is_object()) {
        vision.present = true;
        vision.text_hidden_size = get_int(*vc, "text_hidden_size", hidden_size);
        vision.temporal_patch_size = get_int(*vc, "temporal_patch_size", 2);
        vision.native_patch_size = get_int(*vc, "native_patch_size", 20);
        vision.adapter_merge_size = get_int(*vc, "adapter_merge_size", 2);
        vision.projection_hidden_dim = get_int(*vc, "projection_hidden_dim", 4096);
        vision.projector_bias = get_bool(*vc, "projector_bias", false);
        vision.hidden_size = get_int(*vc, "hidden_size", 1024);
        vision.num_hidden_layers = get_int(*vc, "num_hidden_layers", 23);
        vision.num_attention_heads = get_int(*vc, "num_attention_heads", 16);
        vision.mlp_ratio = get_float(*vc, "mlp_ratio", 4.0f);
        vision.posemb_grid_size = get_int(*vc, "posemb_grid_size", 32);
        vision.layer_norm_eps = get_float(*vc, "layer_norm_eps", 1e-5f);
        if (fs::is_regular_file(dir / "processor_config.json")) {
            core::Json pr;
            std::string perr;
            if (read_json_file(dir / "processor_config.json", pr, perr)) {
                if (const core::Json* ip = pr.get("image_processor"); ip && ip->is_object()) {
                    if (const core::Json* m = ip->get("image_mean"); m && m->is_array() && m->items.size() == 3) {
                        for (int c = 0; c < 3; ++c) vision.image_mean[c] = static_cast<float>(m->items[c].as_double());
                    }
                    if (const core::Json* s = ip->get("image_std"); s && s->is_array() && s->items.size() == 3) {
                        for (int c = 0; c < 3; ++c) vision.image_std[c] = static_cast<float>(s->items[c].as_double());
                    }
                }
            }
        }
    }

    build_schedule(*this);
    return true;
}

std::string Inkling2Meta::validate() const {
    if (model_type != "inkling2_loop" && model_type != "inkling2") {
        return "unsupported model_type '" + model_type + "' (expected 'inkling2_loop' or 'inkling2')";
    }
    if (text_model_type != "inkling2_loop_text" && text_model_type != "inkling2_text" &&
        text_model_type != model_type) {
        return "unsupported text_config.model_type '" + text_model_type + "'";
    }
    if (hidden_size <= 0 || (hidden_size % 128) != 0) return "hidden_size must be a positive multiple of 128";
    if (num_hidden_layers <= 0) return "num_hidden_layers must be > 0";
    if (unpadded_vocab_size <= 0 || unpadded_vocab_size > vocab_size) return "invalid unpadded_vocab_size / vocab_size";
    if (num_attention_heads <= 0 || num_key_value_heads <= 0 || (num_attention_heads % num_key_value_heads) != 0) {
        return "invalid attention head geometry";
    }
    if (head_dim != 128) return "head_dim must be 128";
    if (d_rel <= 0 || (d_rel % 16) != 0) return "d_rel must be a positive multiple of 16";
    if (sconv_kernel_size != 4) return "sconv_kernel_size must be 4";
    if (sliding_window_size <= 0 || rel_extent != sliding_window_size) {
        return "rel_extent must equal sliding_window_size and be > 0";
    }
    if (q_bias || o_bias) return "q_bias / o_bias are not supported";
    if (!use_value_norm_no_gamma) return "use_value_norm_no_gamma must be true";
    if (!attn_res_normalize_values) return "attn_res_normalize_values must be true";
    if (n_layers_per_attn_res_block <= 0) return "n_layers_per_attn_res_block must be > 0";
    if (n_routed_experts <= 0 || n_routed_experts > 512) return "n_routed_experts must be in [1, 512]";
    if (num_experts_per_tok <= 0 || num_experts_per_tok > 16 || num_experts_per_tok > n_routed_experts) {
        return "invalid num_experts_per_tok";
    }
    if (n_shared_experts != 0) return "n_shared_experts must be 0";
    if (intermediate_size <= 0 || (intermediate_size % 128) != 0) {
        return "intermediate_size must be a positive multiple of 128";
    }
    if (!use_gate_bias) return "use_gate_bias must be true";
    if (has_loop) {
        if (is_varloop) return "is_varloop=true is not supported";
        if (core_start <= 0 || core_end <= core_start || core_end >= num_hidden_layers) {
            return "invalid loop_config core_start / core_end";
        }
        if (num_passes < 1) return "loop_config.num_passes must be >= 1";
        if (gate_rank <= 0 || (gate_rank % 16) != 0) return "loop_config.gate_rank must be a positive multiple of 16";
        if ((core_start % n_layers_per_attn_res_block) != 0 ||
            ((core_end - core_start) % n_layers_per_attn_res_block) != 0) {
            return "loop core boundaries must align to n_layers_per_attn_res_block";
        }
    }
    if (visits.empty() || walk.size() != visits.size()) return "empty or malformed walk schedule";
    if (max_attn_res_blocks + 1 > 8) return "max AttnRes stack depth exceeds kernel limit (8)";
    return {};
}

}  // namespace moengine::models::inkling2
