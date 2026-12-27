// src/spec/direct_dflash2.cpp - synthesize meta.dflash2 from a drafter directory (shared across models).
#include "moengine/spec/direct_dflash2.hpp"

#include "moengine/safetensors/reader.hpp"
#include "moengine/safetensors/virtual_pack.hpp"
#include "moengine/spec/dflash2_checks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace moengine::spec {
namespace {

namespace fs = std::filesystem;
namespace st = moengine::safetensors;

bool read_json_file(const fs::path& path, core::Json& out, std::string& err) {
    std::vector<uint8_t> raw;
    if (!core::read_range(core::FileRange(path.string()), raw, err)) return false;
    const std::string text(raw.begin(), raw.end());
    if (!core::parse_json(text.data(), text.size(), out, err)) {
        err = path.string() + ": " + err;
        return false;
    }
    if (!out.is_object()) {
        err = path.string() + ": not a JSON object";
        return false;
    }
    return true;
}

bool is_null(const core::Json* j) { return j == nullptr || j->type == core::Json::Type::Null; }

bool truthy(const core::Json* j) {
    if (j == nullptr) return false;
    switch (j->type) {
        case core::Json::Type::Null: return false;
        case core::Json::Type::Bool: return j->b;
        case core::Json::Type::Int: return j->u != 0;
        case core::Json::Type::Float: return j->f != 0.0;
        case core::Json::Type::String: return !j->s.empty();
        case core::Json::Type::Array: return j->count != 0;
        case core::Json::Type::Object: return !j->members.empty();
    }
    return false;
}

bool as_int(const core::Json* j, int64_t& out) {
    if (j == nullptr) return false;
    if (j->type == core::Json::Type::Int) {
        if (!j->neg && j->u > (uint64_t) std::numeric_limits<int64_t>::max()) return false;
        out = j->neg ? -(int64_t) j->u : (int64_t) j->u;
        return true;
    }
    if (j->type == core::Json::Type::Float && std::isfinite(j->f) && std::floor(j->f) == j->f &&
        j->f >= (double) std::numeric_limits<int64_t>::min() && j->f <= (double) std::numeric_limits<int64_t>::max()) {
        out = (int64_t) j->f;
        return true;
    }
    return false;
}

bool as_num(const core::Json* j, double& out) {
    if (j == nullptr || !j->is_number()) return false;
    out = j->num();
    return std::isfinite(out);
}

bool as_bool(const core::Json* j, bool& out) {
    if (j == nullptr) return false;
    if (j->type == core::Json::Type::Bool) { out = j->b; return true; }
    if (j->is_number()) { out = j->num() != 0.0; return true; }
    return false;
}

bool get_int(const core::Json* obj, const char* key, int64_t& out, bool& present, std::string& err,
             const fs::path& where) {
    const core::Json* j = obj != nullptr ? obj->get(key) : nullptr;
    present = j != nullptr && !is_null(j);
    if (!present) return true;
    if (!as_int(j, out)) {
        err = where.string() + ": " + key + " is not an integer";
        return false;
    }
    return true;
}

bool get_num(const core::Json* obj, const char* key, double& out, bool& present, std::string& err,
             const fs::path& where) {
    const core::Json* j = obj != nullptr ? obj->get(key) : nullptr;
    present = j != nullptr && !is_null(j);
    if (!present) return true;
    if (!as_num(j, out)) {
        err = where.string() + ": " + key + " is not a finite number";
        return false;
    }
    return true;
}

bool put_double(std::string& out, double v) {
    if (!std::isfinite(v)) return false;
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    out += buf;
    return true;
}

void put_shape(std::string& out, const std::vector<int64_t>& shape) {
    out += '[';
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) out += ',';
        out += std::to_string(shape[i]);
    }
    out += ']';
}

}  // namespace

bool build_direct_dflash2_shared(const std::string& dir, int64_t target_hidden, int64_t target_vocab,
                                 int64_t target_layers, DirectDflash2& out, std::string& err,
                                 bool allow_last_target) {
    out = DirectDflash2{};
    const fs::path root(dir);
    const fs::path cfg_path = root / "config.json";
    const fs::path st_path = root / "model.safetensors";
    std::error_code ec;
    if (!fs::is_regular_file(cfg_path, ec)) {
        err = dir + ": no config.json (--dflash2-dir names a DFlash 2 drafter directory)";
        return false;
    }
    if (!fs::is_regular_file(st_path, ec)) {
        err = dir + ": no model.safetensors";
        return false;
    }

    core::Json cfg;
    if (!read_json_file(cfg_path, cfg, err)) return false;

    const core::Json* archs = cfg.get("architectures");
    if (archs == nullptr || !archs->is_array() || archs->count != 1 || archs->items.size() != 1 ||
        !archs->items[0].is_string() || archs->items[0].s != "DFlash2DraftModel") {
        err = cfg_path.string() + ": architectures is not [\"DFlash2DraftModel\"]";
        return false;
    }
    const core::Json* dcfg = cfg.get("dflash_config");
    if (dcfg != nullptr && !is_null(dcfg) && !dcfg->is_object()) {
        err = cfg_path.string() + ": dflash_config is not an object";
        return false;
    }
    const core::Json* dc = dcfg != nullptr && dcfg->is_object() ? dcfg : nullptr;

    bool present = false;
    int64_t layers = 0, hidden = 0, vocab = 0;
    if (!get_int(&cfg, "num_hidden_layers", layers, present, err, cfg_path)) return false;
    if (!present) { err = cfg_path.string() + ": no num_hidden_layers"; return false; }
    if (!get_int(&cfg, "hidden_size", hidden, present, err, cfg_path)) return false;
    if (!present) { err = cfg_path.string() + ": no hidden_size"; return false; }
    if (!get_int(&cfg, "vocab_size", vocab, present, err, cfg_path)) return false;
    if (!present) vocab = 0;
    if (hidden != target_hidden) {
        err = "the drafter is " + std::to_string(hidden) + " wide, the target " + std::to_string(target_hidden);
        return false;
    }
    if (vocab != target_vocab) {
        err = "the drafter's vocabulary is " + std::to_string(vocab) + " tokens, the target's " + std::to_string(target_vocab);
        return false;
    }
    if (layers <= 0) { err = "the drafter has no layers"; return false; }

    // dflash_config settings the engine runs
    const auto dc_get = [&](const char* key) -> const core::Json* { return dc != nullptr ? dc->get(key) : nullptr; };
    for (const char* k : {"final_logit_softcapping", "projector_type", "attention_value_scale"}) {
        const core::Json* v = dc_get(k);
        if (!is_null(v)) { err = std::string("dflash_config.") + k + " is set; the engine runs without it"; return false; }
    }
    if (truthy(dc_get("attention_sink_bias")) || truthy(cfg.get("attention_sink_bias")) || truthy(cfg.get("attention_bias"))) {
        err = "the engine runs the drafter's attention without biases or sinks";
        return false;
    }
    {
        const core::Json* am = dc_get("attention_mode");
        if (am != nullptr && !is_null(am) && (!am->is_string() || am->s != "gqa")) {
            err = "dflash_config.attention_mode is set; the engine runs GQA attention";
            return false;
        }
        const core::Json* ha = cfg.get("hidden_act");
        if (ha != nullptr && !is_null(ha) && (!ha->is_string() || ha->s != "silu")) {
            err = "the engine runs a SiLU MLP";
            return false;
        }
    }
    int64_t conv_kernel = 2;
    {
        if (!get_int(dc, "conv_kernel_size", conv_kernel, present, err, cfg_path)) return false;
        if (!present || conv_kernel < 1 || conv_kernel > kDflash2MaxConvKernel) {
            err = "dflash_config.conv_kernel_size must be in [1, " + std::to_string(kDflash2MaxConvKernel) + "]";
            return false;
        }
    }
    std::vector<std::string> layer_types;
    bool has_sliding = false;
    {
        const core::Json* lt = cfg.get("layer_types");
        if (lt == nullptr || !lt->is_array() || lt->count != (uint64_t) layers || lt->items.size() != lt->count) {
            err = cfg_path.string() + ": layer_types does not name one type per drafter layer";
            return false;
        }
        for (const core::Json& x : lt->items) {
            if (!x.is_string() || (x.s != "sliding_attention" && x.s != "full_attention")) {
                err = "unsupported layer_types entry (expected sliding_attention or full_attention)";
                return false;
            }
            if (x.s == "sliding_attention") has_sliding = true;
            layer_types.push_back(x.s);
        }
    }
    std::vector<int64_t> no_rope_layers;
    {
        const core::Json* nr = cfg.get("no_rope_layers");
        if (nr != nullptr && !is_null(nr)) {
            if (!nr->is_array() || nr->count != nr->items.size()) {
                err = cfg_path.string() + ": no_rope_layers is not an array";
                return false;
            }
            for (const core::Json& x : nr->items) {
                int64_t l = -1;
                if (!as_int(&x, l) || l < 0 || l >= layers) {
                    err = cfg_path.string() + ": no_rope_layers entry out of range";
                    return false;
                }
                no_rope_layers.push_back(l);
            }
        }
    }
    std::string tap_mode;
    {
        const core::Json* tm = dc_get("tap_mode");
        if (tm != nullptr && !is_null(tm)) {
            if (!tm->is_string()) {
                err = cfg_path.string() + ": dflash_config.tap_mode is not a string";
                return false;
            }
            tap_mode = tm->s;
        }
    }
    {
        double partial = 1.0;
        if (!get_num(&cfg, "partial_rotary_factor", partial, present, err, cfg_path)) return false;
        if (present && partial != 1.0) { err = "the engine runs plain RoPE over the whole head"; return false; }
        for (const char* rkey : {"rope_scaling", "rope_parameters"}) {
            const core::Json* rs = cfg.get(rkey);
            if (rs != nullptr && !is_null(rs)) {
                if (!rs->is_object()) { err = cfg_path.string() + ": " + rkey + " is not an object"; return false; }
                const core::Json* rt = rs->get("rope_type");
                if (rt != nullptr && !is_null(rt) && (!rt->is_string() || rt->s != "default")) {
                    err = "the engine runs plain RoPE over the whole head";
                    return false;
                }
            }
        }
    }
    // targets: zero-based target layer ids
    std::vector<int64_t> targets;
    {
        const core::Json* tl = dc_get("target_layer_ids");
        if (tl == nullptr || !tl->is_array() || tl->count == 0 || tl->items.size() != tl->count) {
            err = "dflash_config.target_layer_ids is missing or empty";
            return false;
        }
        const int64_t max_target = allow_last_target ? target_layers - 1 : target_layers - 2;
        if (max_target < 0) {
            err = "target has too few layers for taps";
            return false;
        }
        for (const core::Json& x : tl->items) {
            int64_t t = -1;
            if (!as_int(&x, t) || t < 0 || t > max_target) {
                err = "target layers do not fit the target's " + std::to_string(target_layers) + " layers";
                return false;
            }
            targets.push_back(t);
        }
    }

    // the remaining required drafter settings (and their range checks)
    int64_t block = 0, mask = 0, window = 0, heads = 0, kv_heads = 0, head_dim = 0, ff = 0, conv_group = 0, rank = 0,
            top_k = 0;
    double theta = 0.0, eps = 1e-6;
    bool causal = false;
    if (!get_int(&cfg, "sliding_window", window, present, err, cfg_path)) return false;
    if (!present) {
        if (has_sliding) { err = cfg_path.string() + ": no sliding_window"; return false; }
        window = 4096;
    }
    if (!get_int(&cfg, "num_attention_heads", heads, present, err, cfg_path) || !present) {
        if (err.empty()) err = cfg_path.string() + ": no num_attention_heads";
        return false;
    }
    if (!get_int(&cfg, "num_key_value_heads", kv_heads, present, err, cfg_path) || !present) {
        if (err.empty()) err = cfg_path.string() + ": no num_key_value_heads";
        return false;
    }
    if (!get_int(&cfg, "head_dim", head_dim, present, err, cfg_path) || !present) {
        if (err.empty()) err = cfg_path.string() + ": no head_dim";
        return false;
    }
    if (!get_int(&cfg, "intermediate_size", ff, present, err, cfg_path) || !present) {
        if (err.empty()) err = cfg_path.string() + ": no intermediate_size";
        return false;
    }
    if (!get_num(&cfg, "rope_theta", theta, present, err, cfg_path)) return false;
    if (!present) {
        const core::Json* rp = cfg.get("rope_parameters");
        if (!get_num(rp, "rope_theta", theta, present, err, cfg_path) || !present) {
            if (err.empty()) err = cfg_path.string() + ": no rope_theta";
            return false;
        }
    }
    if (!get_num(&cfg, "rms_norm_eps", eps, present, err, cfg_path)) return false;
    if (!present) eps = 1e-6;
    {
        const core::Json* b = dc_get("block_size");
        const core::Json* fallback = cfg.get("block_size");
        const core::Json* use = truthy(b) ? b : fallback;
        if (!as_int(use, block)) { err = cfg_path.string() + ": no block_size"; return false; }
        if (!get_int(dc, "mask_token_id", mask, present, err, cfg_path) || !present) {
            if (err.empty()) err = cfg_path.string() + ": no dflash_config.mask_token_id";
            return false;
        }
        if (!get_int(dc, "conv_group_size", conv_group, present, err, cfg_path) || !present) {
            if (err.empty()) err = cfg_path.string() + ": no dflash_config.conv_group_size";
            return false;
        }
        if (!get_int(dc, "selector_rank", rank, present, err, cfg_path) || !present) {
            if (err.empty()) err = cfg_path.string() + ": no dflash_config.selector_rank";
            return false;
        }
        if (!get_int(dc, "selector_top_k", top_k, present, err, cfg_path) || !present) {
            if (err.empty()) err = cfg_path.string() + ": no dflash_config.selector_top_k";
            return false;
        }
    }
    {
        const core::Json* c = cfg.get("is_causal");
        if (c != nullptr && !is_null(c)) {
            if (!as_bool(c, causal)) { err = cfg_path.string() + ": is_causal is not a boolean"; return false; }
        } else {
            causal = false;
        }
    }
    {
        const core::Json* om = dc_get("output_multiplier");
        if (om != nullptr && !is_null(om)) {
            double v = 0.0;
            if (!as_num(om, v) || v != 1.0) {
                err = "dflash_config.output_multiplier is set; the engine runs 1.0";
                return false;
            }
        }
    }
    if (block < 2 || block > 16 || heads < 1 || kv_heads < 1 || heads % kv_heads != 0 || head_dim != 128 ||
        ff < 1 || conv_group < 1 || target_hidden % conv_group != 0 || top_k < 1 || rank < 1 || window < 1 ||
        targets.empty()) {
        err = "a drafter shape the engine does not run";
        return false;
    }

    // the safetensors header: every tensor BF16, every range inside the file
    st::ShardHeader hdr;
    if (!st::parse_shard_header(st_path.string(), hdr, err)) return false;
    for (const auto& [name, t] : hdr.tensors) {
        if (t.dtype != st::Dtype::BF16) {
            err = st_path.string() + ": " + name + " is " + st::dtype_name(t.dtype) +
                  "; the engine reads the drafter's BF16 tensors";
            return false;
        }
        uint64_t numel = 1;
        for (int64_t d : t.shape) {
            if (d < 0 || (d != 0 && numel > UINT64_MAX / (uint64_t) d)) {
                err = st_path.string() + ": " + name + " has an invalid shape";
                return false;
            }
            numel *= (uint64_t) d;
        }
        if (numel > UINT64_MAX / 2 || t.nbytes() != numel * 2) {
            err = st_path.string() + ": " + name + " has " + std::to_string(t.nbytes()) + " bytes, expected " +
                  std::to_string(numel * 2) + " for BF16";
            return false;
        }
    }
    std::vector<std::string> want = {
        "fc.weight", "hidden_norm.weight", "norm.weight",
        "candidate_selector.hidden_projection.weight", "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    };
    for (int64_t i = 0; i < layers; ++i) {
        for (const char* s : {"input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_proj.weight",
                              "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                              "self_attn.q_norm.weight", "self_attn.k_norm.weight", "mlp.gate_proj.weight",
                              "mlp.up_proj.weight", "mlp.down_proj.weight", "attention_conv.base_kernel",
                              "attention_conv.kernel_projection.weight", "mlp_conv.base_kernel",
                              "mlp_conv.kernel_projection.weight"}) {
            want.push_back("layers." + std::to_string(i) + "." + s);
        }
    }
    for (const std::string& name : want)
        if (hdr.find(name) == nullptr) {
            err = st_path.string() + " lacks drafter tensor " + name;
            return false;
        }
    {
        const st::TensorEntry* fc = hdr.find("fc.weight");
        if (fc == nullptr || fc->shape.size() != 2 || fc->shape[0] != target_hidden ||
            (uint64_t) fc->shape[1] != (uint64_t) target_hidden * (uint64_t) targets.size()) {
            err = st_path.string() + ": fc.weight does not have shape [" + std::to_string(target_hidden) + ", " +
                  std::to_string((int64_t) targets.size() * target_hidden) + "]";
            return false;
        }
    }

    // ---- the meta.dflash2 JSON object
    std::string j = "{\"section\":\"dflash2\",\"format\":\"safetensors\",\"bytes\":" +
                    std::to_string(hdr.file_size) + ",\"layers\":" + std::to_string(layers) +
                    ",\"block\":" + std::to_string(block) + ",\"mask_token_id\":" + std::to_string(mask) +
                    ",\"target_layers\":[";
    for (size_t i = 0; i < targets.size(); ++i) {
        if (i > 0) j += ',';
        j += std::to_string(targets[i]);
    }
    j += "],\"window\":" + std::to_string(window) + ",\"causal\":";
    j += causal ? "true" : "false";
    j += ",\"heads\":" + std::to_string(heads) + ",\"kv_heads\":" + std::to_string(kv_heads) +
         ",\"head_dim\":" + std::to_string(head_dim) + ",\"ff\":" + std::to_string(ff) + ",\"rope_theta\":";
    if (!put_double(j, theta)) { err = "invalid rope_theta"; return false; }
    j += ",\"eps\":";
    if (!put_double(j, eps)) { err = "invalid rms_norm_eps"; return false; }
    j += ",\"conv_kernel\":" + std::to_string(conv_kernel) + ",\"conv_group\":" + std::to_string(conv_group) +
         ",\"rank\":" + std::to_string(rank) + ",\"top_k\":" + std::to_string(top_k);
    j += ",\"layer_types\":[";
    for (size_t i = 0; i < layer_types.size(); ++i) {
        if (i > 0) j += ',';
        moengine::safetensors::put_json_string(j, layer_types[i]);
    }
    j += "]";
    if (!no_rope_layers.empty()) {
        j += ",\"no_rope_layers\":[";
        for (size_t i = 0; i < no_rope_layers.size(); ++i) {
            if (i > 0) j += ',';
            j += std::to_string(no_rope_layers[i]);
        }
        j += "]";
    }
    if (!tap_mode.empty()) {
        j += ",\"tap_mode\":";
        moengine::safetensors::put_json_string(j, tap_mode);
    }
    j += ",\"tensors\":{";
    std::sort(want.begin(), want.end());
    for (size_t i = 0; i < want.size(); ++i) {
        const st::TensorEntry* t = hdr.find(want[i]);
        if (i > 0) j += ',';
        moengine::safetensors::put_json_string(j, want[i]);
        j += ":{\"shape\":";
        put_shape(j, t->shape);
        j += ",\"offset\":" + std::to_string(t->file_offset) + ",\"bytes\":" + std::to_string(t->nbytes()) + "}";
    }
    j += "}}";
    out.meta_json = std::move(j);
    out.section = core::FileRange(st_path.string(), 0, hdr.file_size);
    out.layers = layers;
    out.bytes = hdr.file_size;
    out.tensors = want.size();
    return true;
}

}  // namespace moengine::spec
