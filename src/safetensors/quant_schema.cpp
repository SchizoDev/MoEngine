// src/safetensors/quant_schema.cpp - Dual-schema HF config & quantization resolver
// (ModelOpt NVFP4 + vLLM compressed-tensors NVFP4 with 1/x global scale inversion + FP8/BF16).
#include "moengine/safetensors/quant_schema.hpp"

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>

namespace moengine::safetensors {
namespace {

struct JVal {
    enum class Type { Null, Bool, Int, Double, String, Array, Object } type = Type::Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    const JVal* get(const std::string& k) const {
        if (type != Type::Object) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    int64_t as_i64(int64_t def = 0) const {
        if (type == Type::Int) return i;
        if (type == Type::Double) return static_cast<int64_t>(d);
        return def;
    }
    double as_double(double def = 0.0) const {
        if (type == Type::Double) return d;
        if (type == Type::Int) return static_cast<double>(i);
        return def;
    }
};

class JsonParser {
public:
    JsonParser(const char* data, size_t len) : p_(data), end_(data + len) {}
    bool parse(JVal& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, err, 0)) return false;
        skip_ws();
        if (p_ != end_) { err = "trailing characters after JSON root"; return false; }
        return true;
    }

private:
    const char* p_;
    const char* end_;
    void skip_ws() { while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_; }

    bool parse_value(JVal& out, std::string& err, int depth) {
        if (depth > 64) { err = "JSON nesting too deep"; return false; }
        skip_ws();
        if (p_ >= end_) { err = "unexpected EOF"; return false; }
        const char c = *p_;
        if (c == '{') return parse_object(out, err, depth + 1);
        if (c == '[') return parse_array(out, err, depth + 1);
        if (c == '"') { out.type = JVal::Type::String; return parse_string(out.s, err); }
        if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) { p_ += 4; out.type = JVal::Type::Bool; out.b = true; return true; }
        if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) { p_ += 5; out.type = JVal::Type::Bool; out.b = false; return true; }
        if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) { p_ += 4; out.type = JVal::Type::Null; return true; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number(out, err);
        err = "unexpected JSON token";
        return false;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (p_ >= end_ || *p_ != '"') { err = "expected '\"'"; return false; }
        ++p_;
        out.clear();
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= end_) { err = "unterminated escape"; return false; }
                const char e = *p_++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated string";
        return false;
    }

    bool parse_number(JVal& out, std::string& err) {
        const char* start = p_;
        if (*p_ == '-') ++p_;
        bool is_float = false;
        while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        if (p_ < end_ && *p_ == '.') {
            is_float = true; ++p_;
            while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true; ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        }
        if (!is_float) {
            int64_t v = 0;
            const auto res = std::from_chars(start, p_, v);
            if (res.ec == std::errc{} && res.ptr == p_) {
                out.type = JVal::Type::Int; out.i = v; out.d = static_cast<double>(v); return true;
            }
        }
        std::string tmp(start, p_);
        char* ep = nullptr;
        out.d = std::strtod(tmp.c_str(), &ep);
        if (ep != tmp.c_str() + tmp.size()) { err = "invalid number"; return false; }
        out.type = JVal::Type::Double;
        return true;
    }

    bool parse_array(JVal& out, std::string& err, int depth) {
        ++p_; out.type = JVal::Type::Array; skip_ws();
        if (p_ < end_ && *p_ == ']') { ++p_; return true; }
        for (;;) {
            JVal item;
            if (!parse_value(item, err, depth)) return false;
            out.arr.push_back(std::move(item));
            skip_ws();
            if (p_ >= end_) { err = "unterminated array"; return false; }
            if (*p_ == ']') { ++p_; return true; }
            if (*p_ != ',') { err = "expected ','"; return false; }
            ++p_;
        }
    }

    bool parse_object(JVal& out, std::string& err, int depth) {
        ++p_; out.type = JVal::Type::Object; skip_ws();
        if (p_ < end_ && *p_ == '}') { ++p_; return true; }
        for (;;) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (p_ >= end_ || *p_ != ':') { err = "expected ':'"; return false; }
            ++p_;
            JVal val;
            if (!parse_value(val, err, depth)) return false;
            out.obj.emplace(std::move(key), std::move(val));
            skip_ws();
            if (p_ >= end_) { err = "unterminated object"; return false; }
            if (*p_ == '}') { ++p_; return true; }
            if (*p_ != ',') { err = "expected ','"; return false; }
            ++p_;
        }
    }
};

bool read_json_file(const std::filesystem::path& path, JVal& out, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "cannot open " + path.string(); return false; }
    std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    JsonParser p(body.data(), body.size());
    return p.parse(out, err);
}

bool glob_match(const std::string& text, const std::string& pat) {
    size_t ti = 0, pi = 0, star = std::string::npos, match = 0;
    while (ti < text.size()) {
        if (pi < pat.size() && (pat[pi] == '?' || pat[pi] == text[ti])) {
            ++ti; ++pi;
        } else if (pi < pat.size() && pat[pi] == '*') {
            star = pi++;
            match = ti;
        } else if (star != std::string::npos) {
            pi = star + 1;
            ti = ++match;
        } else {
            return false;
        }
    }
    while (pi < pat.size() && pat[pi] == '*') ++pi;
    return pi == pat.size();
}

void parse_quant_object(const JVal& qc, ModelConfig& out) {
    if (qc.type != JVal::Type::Object) return;
    auto parse_policy_fields = [&](const JVal& obj) {
        if (obj.type != JVal::Type::Object) return;
        if (const JVal* f46 = obj.get("four_over_six"); f46 && f46->type == JVal::Type::Bool && f46->b) {
            out.four_over_six = true;
        }
        if (const JVal* kvp = obj.get("kv_scale_policy"); kvp && kvp->type == JVal::Type::String) {
            out.kv_scale_policy = kvp->s;
        }
        if (const JVal* inp = obj.get("input_scale_policy"); inp && inp->type == JVal::Type::String) {
            out.input_scale_policy = inp->s;
        }
        if (const JVal* kva = obj.get("kv_cache_quant_algo"); kva && kva->type == JVal::Type::String) {
            out.kv_cache_quant_algo = kva->s;
        }
        if (const JVal* cg = obj.get("config_groups"); cg && cg->type == JVal::Type::Object) {
            for (const auto& [gk, gv] : cg->obj) {
                (void) gk;
                if (const JVal* w = gv.get("weights"); w && w->type == JVal::Type::Object) {
                    if (const JVal* wf46 = w->get("four_over_six"); wf46 && wf46->type == JVal::Type::Bool && wf46->b) {
                        out.four_over_six = true;
                    }
                }
            }
        }
    };
    parse_policy_fields(qc);
    if (const JVal* qsub = qc.get("quantization"); qsub && qsub->type == JVal::Type::Object) {
        parse_policy_fields(*qsub);
    }

    if (const JVal* m = qc.get("quant_method"); m && m->type == JVal::Type::String) {
        out.quant_method_raw = m->s;
    }
    if (const JVal* ig = qc.get("ignore"); ig && ig->type == JVal::Type::Array) {
        for (const JVal& x : ig->arr) {
            if (x.type == JVal::Type::String) out.ignore_patterns.push_back(x.s);
        }
    }
    if (const JVal* ex = qc.get("exclude_modules"); ex && ex->type == JVal::Type::Array) {
        for (const JVal& x : ex->arr) {
            if (x.type == JVal::Type::String) out.ignore_patterns.push_back(x.s);
        }
    }
    if (const JVal* qsub = qc.get("quantization"); qsub && qsub->type == JVal::Type::Object) {
        if (const JVal* qa = qsub->get("quant_algo"); qa && qa->type == JVal::Type::String) {
            if (qa->s == "NVFP4") {
                out.quant_schema = QuantSchema::ModelOptNvfp4;
                out.group_size = static_cast<int>(qsub->get("group_size") ? qsub->get("group_size")->as_i64(16) : 16);
            } else if (qa->s == "MXFP8") {
                out.quant_schema = QuantSchema::Mxfp8;
                out.group_size = 32;   // the MX block: one E8M0 exponent per 32 values, not configurable
            } else if (qa->s == "FP8") {
                out.quant_schema = QuantSchema::Fp8PerTensor;
            } else if (qa->s == "MIXED_PRECISION") {
                bool all_supported = false;
                bool has_nvfp4 = false;
                if (const JVal* ql = qsub->get("quantized_layers"); ql && ql->type == JVal::Type::Object && !ql->obj.empty()) {
                    all_supported = true;
                    for (const auto& [k, v] : ql->obj) {
                        (void) k;
                        const JVal* la = v.get("quant_algo");
                        const std::string algo = (la && la->type == JVal::Type::String) ? la->s : "";
                        if (algo == "NVFP4") {
                            has_nvfp4 = true;
                            const int gs = v.get("group_size") ? static_cast<int>(v.get("group_size")->as_i64(16)) : 16;
                            if (gs != 16) all_supported = false;
                        } else if (algo == "FP8" || algo == "BF16") {
                            // supported mixed-precision companion layer
                        } else {
                            all_supported = false;
                        }
                    }
                }
                if (all_supported && has_nvfp4) {
                    out.quant_schema = QuantSchema::ModelOptNvfp4;
                    out.group_size = 16;
                    out.allow_mixed_fp8 = true;
                } else if (all_supported) {
                    out.quant_schema = QuantSchema::Fp8PerTensor;
                    out.allow_mixed_fp8 = true;
                } else {
                    out.quant_schema = QuantSchema::Unsupported;
                    if (out.quant_method_raw.empty()) out.quant_method_raw = qa->s;
                }
            } else {
                // a quant_algo this resolver does not know must not be read as the one it does: the module
                // resolution would then accept the wrong storage (a silent re-quantization at load time)
                out.quant_schema = QuantSchema::Unsupported;
                if (out.quant_method_raw.empty()) out.quant_method_raw = qa->s;   // named in the refusal
            }
        }
        if (const JVal* ex = qsub->get("exclude_modules"); ex && ex->type == JVal::Type::Array) {
            for (const JVal& x : ex->arr) {
                if (x.type == JVal::Type::String) out.ignore_patterns.push_back(x.s);
            }
        }
    }

    if (out.quant_method_raw == "modelopt") {
        if (out.quant_schema == QuantSchema::None) {
            // Check config_groups or quant_algo at top level
            const JVal* qa = qc.get("quant_algo");
            if (qa && qa->type == JVal::Type::String && qa->s == "FP8") {
                out.quant_schema = QuantSchema::Fp8PerTensor;
            } else if (qa && qa->type == JVal::Type::String && qa->s == "MXFP8") {
                out.quant_schema = QuantSchema::Mxfp8;
                out.group_size = 32;
            } else if (qa && qa->type == JVal::Type::String && qa->s == "MIXED_PRECISION") {
                // ModelOpt MIXED_PRECISION combines NVFP4 (group 16) and FP8/BF16 layers; verify every declared group
                // is one of those formats so unknown algos (INT4/AWQ/etc.) are still refused.
                bool all_supported = false;
                bool has_nvfp4 = false;
                if (const JVal* cg = qc.get("config_groups"); cg && cg->type == JVal::Type::Object && !cg->obj.empty()) {
                    all_supported = true;
                    for (const auto& [k, g] : cg->obj) {
                        (void) k;
                        const JVal* w = g.get("weights");
                        const int bits = w && w->get("num_bits") ? static_cast<int>(w->get("num_bits")->as_i64(0)) : 0;
                        const std::string ty = w && w->get("type") && w->get("type")->type == JVal::Type::String
                                                   ? w->get("type")->s
                                                   : "";
                        if (ty == "float" && bits == 4) {
                            has_nvfp4 = true;
                            const int gs = w->get("group_size") ? static_cast<int>(w->get("group_size")->as_i64(16)) : 16;
                            if (gs != 16) all_supported = false;
                        } else if (ty == "float" && (bits == 8 || bits == 16)) {
                            // FP8 or BF16/F16 group
                        } else {
                            all_supported = false;
                        }
                    }
                }
                if (all_supported && has_nvfp4) {
                    out.quant_schema = QuantSchema::ModelOptNvfp4;
                    out.group_size = 16;
                    out.allow_mixed_fp8 = true;
                } else if (all_supported) {
                    out.quant_schema = QuantSchema::Fp8PerTensor;
                    out.allow_mixed_fp8 = true;
                } else {
                    out.quant_schema = QuantSchema::Unsupported;
                    out.quant_method_raw += " (" + qa->s + ")";
                }
            } else if (qa && qa->type == JVal::Type::String && qa->s != "NVFP4") {
                out.quant_schema = QuantSchema::Unsupported;
                out.quant_method_raw += " (" + qa->s + ")";   // named in the refusal
            } else {
                out.quant_schema = QuantSchema::ModelOptNvfp4;
                out.group_size = static_cast<int>(qc.get("group_size") ? qc.get("group_size")->as_i64(16) : 16);
            }
        }
    } else if (out.quant_method_raw == "compressed-tensors") {
        // Inspect config_groups for nvfp4 vs mxfp8 vs fp8
        bool is_nvfp4 = false;
        bool is_mxfp8 = false;
        bool is_fp8 = false;
        if (const JVal* cg = qc.get("config_groups"); cg && cg->type == JVal::Type::Object) {
            for (const auto& [gname, gval] : cg->obj) {
                (void) gname;
                const JVal* w = gval.get("weights");
                if (!w || w->type != JVal::Type::Object) continue;
                const int64_t bits = w->get("num_bits") ? w->get("num_bits")->as_i64(0) : 0;
                const JVal* wt = w->get("type");
                if (bits == 4 && wt && wt->s == "float") {
                    is_nvfp4 = true;
                    out.group_size = static_cast<int>(w->get("group_size") ? w->get("group_size")->as_i64(16) : 16);
                } else if (bits == 8 && wt && wt->s == "float") {
                    // MXFP8 declares its block scale as an E8M0 exponent ("scale_type", "strategy" or
                    // "format" depending on the compressed-tensors version); a per-tensor FP8 does not
                    bool mx = false;
                    for (const auto& [k, v] : w->obj) {
                        (void) k;
                        if (v.type == JVal::Type::String &&
                            (v.s == "mxfp8" || v.s == "MXFP8" || v.s == "e8m0" || v.s == "E8M0"))
                            mx = true;
                    }
                    if (mx) is_mxfp8 = true;
                    else is_fp8 = true;
                }
            }
        }
        if (is_nvfp4) out.quant_schema = QuantSchema::CompressedTensorsNvfp4;
        else if (is_mxfp8) {
            out.quant_schema = QuantSchema::Mxfp8;
            out.group_size = 32;
        } else if (is_fp8) out.quant_schema = QuantSchema::Fp8PerTensor;
        else out.quant_schema = QuantSchema::Unsupported;
    } else if (out.quant_method_raw == "fp8") {
        if (const JVal* wb = qc.get("weight_block_size"); wb && wb->type == JVal::Type::Array && wb->arr.size() == 2) {
            out.fp8_block_m = static_cast<int>(wb->arr[0].as_i64(0));
            out.fp8_block_n = static_cast<int>(wb->arr[1].as_i64(0));
            out.group_size = out.fp8_block_m;
            out.quant_schema = (out.fp8_block_m == 128 && out.fp8_block_n == 128)
                                   ? QuantSchema::Fp8Block128
                                   : QuantSchema::Unsupported;
        } else {
            out.quant_schema = QuantSchema::Fp8PerTensor;
        }
    } else if (!out.quant_method_raw.empty()) {
        out.quant_schema = QuantSchema::Unsupported;
    }
}

}  // namespace

const char* quant_schema_name(QuantSchema s) {
    switch (s) {
        case QuantSchema::None: return "none";
        case QuantSchema::ModelOptNvfp4: return "modelopt_nvfp4";
        case QuantSchema::CompressedTensorsNvfp4: return "compressed_tensors_nvfp4";
        case QuantSchema::Mxfp8: return "mxfp8";
        case QuantSchema::Fp8PerTensor: return "fp8_per_tensor";
        case QuantSchema::Fp8Block128: return "fp8_block_128x128";
        default: return "unsupported";
    }
}

const char* module_weight_kind_name(ModuleWeightKind k) {
    switch (k) {
        case ModuleWeightKind::DenseBF16: return "BF16";
        case ModuleWeightKind::DenseF16: return "F16";
        case ModuleWeightKind::DenseF32: return "F32";
        case ModuleWeightKind::Nvfp4: return "NVFP4";
        case ModuleWeightKind::Mxfp8: return "MXFP8";
        case ModuleWeightKind::Fp8PerTensor: return "FP8_PER_TENSOR";
        case ModuleWeightKind::Fp8Block128: return "FP8_BLOCK_128x128";
        default: return "INVALID";
    }
}

bool canonicalize_global_scale(float raw_scale, bool is_inverted, float& out_scale, std::string& err) {
    if (!std::isfinite(raw_scale)) {
        err = "quant_schema: non-finite global scale";
        return false;
    }
    if (!is_inverted) {
        out_scale = raw_scale;
        return true;
    }
    if (raw_scale <= 0.0f) {
        err = "quant_schema: inverted weight_global_scale must be > 0";
        return false;
    }
    const float inv = 1.0f / raw_scale;
    if (!std::isfinite(inv)) {
        err = "quant_schema: inverted weight_global_scale overflows to non-finite";
        return false;
    }
    out_scale = inv;
    return true;
}

bool load_model_config(const std::string& checkpoint_dir, ModelConfig& out, std::string& err) {
    out = ModelConfig{};
    namespace fs = std::filesystem;
    const fs::path dir(checkpoint_dir);
    JVal root;
    if (!read_json_file(dir / "config.json", root, err)) return false;

    // Support both flat text configs and VLM checkpoints nesting text parameters under text_config.
    const JVal* text = root.get("text_config");
    const JVal& cfg = (text && text->type == JVal::Type::Object) ? *text : root;

    if (const JVal* mt = cfg.get("model_type"); mt && mt->type == JVal::Type::String) out.model_type = mt->s;
    else if (const JVal* rmt = root.get("model_type"); rmt && rmt->type == JVal::Type::String) out.model_type = rmt->s;

    if (const JVal* ar = root.get("architectures"); ar && ar->type == JVal::Type::Array) {
        for (const JVal& x : ar->arr) if (x.type == JVal::Type::String) out.architectures.push_back(x.s);
    }

    auto i64 = [&](const char* k, int64_t def = 0) -> int64_t {
        if (const JVal* v = cfg.get(k)) return v->as_i64(def);
        if (const JVal* v = root.get(k)) return v->as_i64(def);
        return def;
    };
    auto dbl = [&](const char* k, double def = 0.0) -> double {
        if (const JVal* v = cfg.get(k)) return v->as_double(def);
        if (const JVal* v = root.get(k)) return v->as_double(def);
        return def;
    };

    out.hidden_size = i64("hidden_size");
    out.intermediate_size = i64("intermediate_size");
    out.moe_intermediate_size = i64("moe_intermediate_size", out.intermediate_size);
    out.num_hidden_layers = i64("num_hidden_layers");
    out.num_attention_heads = i64("num_attention_heads");
    out.num_key_value_heads = i64("num_key_value_heads", out.num_attention_heads);
    out.vocab_size = i64("vocab_size");
    out.num_experts = i64("num_experts", i64("num_local_experts", i64("n_routed_experts", 0)));
    out.num_experts_per_tok = i64("num_experts_per_tok", 0);
    out.max_position_embeddings = i64("max_position_embeddings");
    out.head_dim = i64("head_dim", out.num_attention_heads > 0 ? out.hidden_size / out.num_attention_heads : 0);
    out.rms_norm_eps = dbl("rms_norm_eps", 1e-6);
    out.rope_theta = dbl("rope_theta", 10000.0);
    if (const JVal* tie = cfg.get("tie_word_embeddings"); tie && tie->type == JVal::Type::Bool) {
        out.tie_word_embeddings = tie->b;
    }

    if (const JVal* qc = root.get("quantization_config")) parse_quant_object(*qc, out);
    else if (const JVal* tqc = cfg.get("quantization_config")) parse_quant_object(*tqc, out);

    // Optional NVIDIA ModelOpt sidecar hf_quant_config.json overrides / supplements config.json
    const fs::path hf_qc = dir / "hf_quant_config.json";
    if (fs::is_regular_file(hf_qc)) {
        JVal qroot;
        std::string qerr;
        if (!read_json_file(hf_qc, qroot, qerr)) {
            err = "quant_schema: failed parsing hf_quant_config.json: " + qerr;
            return false;
        }
        parse_quant_object(qroot, out);
    }

    return true;
}

bool matches_ignore_list(const std::string& module_prefix, const std::vector<std::string>& ignore_patterns,
                         std::string* err) {
    for (const std::string& pat : ignore_patterns) {
        if (pat.empty()) continue;
        if (pat.rfind("re:", 0) == 0) {
            try {
                const std::regex rx(pat.substr(3));
                if (std::regex_search(module_prefix, rx)) return true;
            } catch (const std::regex_error& e) {
                if (err != nullptr) {
                    *err = "safetensors: invalid ignore regex '" + pat + "': " + e.what();
                }
                return false;
            }
        } else if (pat.find('*') != std::string::npos || pat.find('?') != std::string::npos) {
            if (glob_match(module_prefix, pat)) return true;
        } else {
            if (module_prefix == pat) return true;
            // Suffix match on dot boundary (e.g. "lm_head" or "mlp.gate")
            if (module_prefix.size() > pat.size() &&
                module_prefix.compare(module_prefix.size() - pat.size(), pat.size(), pat) == 0 &&
                module_prefix[module_prefix.size() - pat.size() - 1] == '.') {
                return true;
            }
        }
    }
    return false;
}

bool resolve_module_quant(const ModelConfig& cfg, const ShardIndex& index,
                          const std::string& module_prefix, ResolvedModule& out, std::string& err) {
    out = ResolvedModule{};
    out.prefix = module_prefix;

    const std::string w_plain = module_prefix + ".weight";
    const std::string w_packed = module_prefix + ".weight_packed";
    const std::string w_scale = module_prefix + ".weight_scale";
    const std::string w_scale_2 = module_prefix + ".weight_scale_2";
    const std::string w_global_scale = module_prefix + ".weight_global_scale";
    const std::string w_scale_inv = module_prefix + ".weight_scale_inv";
    const std::string w_shape = module_prefix + ".weight_shape";
    const std::string in_scale = module_prefix + ".input_scale";
    const std::string in_global_scale = module_prefix + ".input_global_scale";

    const TensorEntry* e_plain = index.find(w_plain);
    const TensorEntry* e_packed = index.find(w_packed);

    auto resolve_dense = [&]() -> bool {
        if (!e_plain) {
            err = "quant_schema: missing dense weight tensor '" + w_plain + "'";
            return false;
        }
        out.weight_tensor = w_plain;
        if (e_plain->dtype == Dtype::BF16) out.kind = ModuleWeightKind::DenseBF16;
        else if (e_plain->dtype == Dtype::F16) out.kind = ModuleWeightKind::DenseF16;
        else if (e_plain->dtype == Dtype::F32) out.kind = ModuleWeightKind::DenseF32;
        else {
            err = "quant_schema: ignored/dense module '" + module_prefix + "' has unexpected dtype " +
                  dtype_name(e_plain->dtype);
            return false;
        }
        return true;
    };

    if (cfg.quant_schema == QuantSchema::Unsupported) {
        err = "quant_schema: unsupported quantization method '" + cfg.quant_method_raw + "'";
        return false;
    }

    std::string regex_err;
    const bool ignored = matches_ignore_list(module_prefix, cfg.ignore_patterns, &regex_err);
    if (!regex_err.empty()) {
        err = regex_err;
        return false;
    }
    if (cfg.quant_schema == QuantSchema::None || ignored) {
        return resolve_dense();
    }

    // Also allow mixed-layer checkpoints where a module is stored natively in BF16/F16/F32 even if not listed in ignore.
    if (e_plain && (e_plain->dtype == Dtype::BF16 || e_plain->dtype == Dtype::F16 || e_plain->dtype == Dtype::F32) &&
        !index.contains(w_scale) && !index.contains(w_scale_inv) && !e_packed) {
        return resolve_dense();
    }

    // Sharded tables (e.g. ngram_embedding.shard_0.weight) share a single parent scale (ngram_embedding.weight_scale).
    auto find_fp8_scale = [&]() -> const TensorEntry* {
        if (const TensorEntry* es = index.find(w_scale)) return es;
        if (const TensorEntry* esi = index.find(w_scale_inv)) return esi;
        const size_t pos = module_prefix.rfind(".shard_");
        if (pos != std::string::npos) {
            const std::string parent = module_prefix.substr(0, pos);
            if (const TensorEntry* ps = index.find(parent + ".weight_scale")) return ps;
            if (const TensorEntry* psi = index.find(parent + ".weight_scale_inv")) return psi;
        }
        return nullptr;
    };
    auto is_float_scale = [](Dtype d) { return d == Dtype::F32 || d == Dtype::BF16 || d == Dtype::F16; };

    // A parent sharded module (e.g. ngram_embedding) may carry only its shared .weight_scale while weights live in .shard_0.weight.
    if (!e_plain && !e_packed) {
        if (const TensorEntry* es = index.find(w_scale); es && is_float_scale(es->dtype)) {
            if (const TensorEntry* s0 = index.find(module_prefix + ".shard_0.weight");
                s0 && s0->dtype == Dtype::F8_E4M3) {
                out.kind = ModuleWeightKind::Fp8PerTensor;
                out.weight_tensor = s0->name;
                out.weight_scale_tensor = es->name;
                return true;
            }
        }
    }

    if (cfg.quant_schema == QuantSchema::ModelOptNvfp4) {
        // Mixed-precision ModelOpt checkpoints store some modules (e.g. ngram_embedding shards) in FP8 alongside NVFP4 experts.
        if (cfg.allow_mixed_fp8 && e_plain && e_plain->dtype == Dtype::F8_E4M3) {
            const TensorEntry* esi = index.find(w_scale_inv);
            if (esi && is_float_scale(esi->dtype)) {
                out.kind = ModuleWeightKind::Fp8Block128;
                out.weight_tensor = w_plain;
                out.weight_scale_tensor = esi->name;
                out.group_size = 128;
                return true;
            }
            const TensorEntry* es = find_fp8_scale();
            if (!es || !is_float_scale(es->dtype)) {
                err = "quant_schema(modelopt/fp8): missing F32/BF16/F16 scale for '" + w_plain + "'";
                return false;
            }
            out.kind = ModuleWeightKind::Fp8PerTensor;
            out.weight_tensor = w_plain;
            out.weight_scale_tensor = es->name;
            return true;
        }
        if (cfg.four_over_six) {
            err = "quant_schema(nvfp4): four_over_six=true is not supported";
            return false;
        }
        // the FP4 block is 16 values with an E4M3 scale each: a checkpoint that says otherwise is another format,
        // and reading its 32-value blocks as 16 would re-quantize every weight at load time
        if (cfg.group_size != 0 && cfg.group_size != 16) {
            err = "quant_schema(nvfp4): group_size " + std::to_string(cfg.group_size) +
                  ", the NVFP4 block is 16 values";
            return false;
        }
        if (!e_plain || e_plain->dtype != Dtype::U8) {
            err = "quant_schema(modelopt): expected U8 '" + w_plain + "'";
            return false;
        }
        const TensorEntry* es = index.find(w_scale);
        const TensorEntry* es2 = index.find(w_scale_2);
        if (!es || es->dtype != Dtype::F8_E4M3) {
            err = "quant_schema(modelopt): missing F8_E4M3 '" + w_scale + "'";
            return false;
        }
        if (!es2 || es2->dtype != Dtype::F32) {
            err = "quant_schema(modelopt): missing F32 '" + w_scale_2 + "'";
            return false;
        }
        out.kind = ModuleWeightKind::Nvfp4;
        out.weight_tensor = w_plain;
        out.weight_scale_tensor = w_scale;
        out.global_scale_tensor = w_scale_2;
        out.group_size = cfg.group_size > 0 ? cfg.group_size : 16;
        out.global_scale_is_inverted = false;
        if (index.contains(in_scale)) {
            out.input_scale_tensor = in_scale;
            out.input_scale_is_inverted = false;
        }
        return true;
    }

    if (cfg.quant_schema == QuantSchema::CompressedTensorsNvfp4) {
        if (cfg.four_over_six) {
            err = "quant_schema(nvfp4): four_over_six=true is not supported";
            return false;
        }
        if (cfg.group_size != 0 && cfg.group_size != 16) {
            err = "quant_schema(nvfp4): group_size " + std::to_string(cfg.group_size) +
                  ", the NVFP4 block is 16 values";
            return false;
        }
        const TensorEntry* ew = e_packed ? e_packed : e_plain;
        if (!ew || (ew->dtype != Dtype::U8 && ew->dtype != Dtype::I32)) {
            err = "quant_schema(compressed-tensors): expected U8/I32 '" + w_packed + "'";
            return false;
        }
        const TensorEntry* es = index.find(w_scale);
        const TensorEntry* egs = index.find(w_global_scale);
        if (!es || es->dtype != Dtype::F8_E4M3) {
            err = "quant_schema(compressed-tensors): missing F8_E4M3 '" + w_scale + "'";
            return false;
        }
        if (!egs || egs->dtype != Dtype::F32) {
            err = "quant_schema(compressed-tensors): missing F32 '" + w_global_scale + "'";
            return false;
        }
        out.kind = ModuleWeightKind::Nvfp4;
        out.weight_tensor = ew->name;
        out.weight_scale_tensor = w_scale;
        out.global_scale_tensor = w_global_scale;
        out.group_size = cfg.group_size > 0 ? cfg.group_size : 16;
        // CRITICAL: compressed-tensors stores weight_global_scale as 1 / weight_scale_2.
        out.global_scale_is_inverted = true;
        if (index.contains(w_shape)) out.weight_shape_tensor = w_shape;
        if (index.contains(in_global_scale)) {
            out.input_scale_tensor = in_global_scale;
            out.input_scale_is_inverted = true;
        }
        return true;
    }

    if (cfg.quant_schema == QuantSchema::Mxfp8) {
        // OCP MXFP8: E4M3 codes with one E8M0 exponent per 32 values. The block is the format's, so a checkpoint
        // that declares another grouping is refused rather than read with the wrong block (re-quantized on load).
        if (cfg.group_size != 0 && cfg.group_size != 32) {
            err = "quant_schema(mxfp8): group_size " + std::to_string(cfg.group_size) +
                  ", the MX block is 32 values";
            return false;
        }
        if (!e_plain || e_plain->dtype != Dtype::F8_E4M3) {
            err = "quant_schema(mxfp8): expected F8_E4M3 '" + w_plain + "'";
            return false;
        }
        const TensorEntry* es = index.find(w_scale);
        if (!es || es->dtype != Dtype::F8_E8M0) {
            err = "quant_schema(mxfp8): '" + w_scale + "' is not an F8_E8M0 block exponent";
            return false;
        }
        out.kind = ModuleWeightKind::Mxfp8;
        out.weight_tensor = w_plain;
        out.weight_scale_tensor = w_scale;
        out.group_size = 32;
        return true;
    }

    if (cfg.quant_schema == QuantSchema::Fp8Block128) {
        if (cfg.group_size != 0 && cfg.group_size != 128) {
            err = "quant_schema(fp8_block): unsupported group_size " + std::to_string(cfg.group_size) +
                  ", expected 128";
            return false;
        }
        if (!e_plain || e_plain->dtype != Dtype::F8_E4M3) {
            err = "quant_schema(fp8_block): expected F8_E4M3 '" + w_plain + "'";
            return false;
        }
        const TensorEntry* esi = index.find(w_scale_inv);
        if (esi && (esi->dtype == Dtype::F32 || esi->dtype == Dtype::BF16 || esi->dtype == Dtype::F16)) {
            out.kind = ModuleWeightKind::Fp8Block128;
            out.weight_tensor = w_plain;
            out.weight_scale_tensor = w_scale_inv;
            out.group_size = 128;
            return true;
        }
        // Sharded tables (e.g. ngram_embedding.shard_*) inside a block-FP8 release use a per-tensor FP8 weight_scale.
        if (const TensorEntry* es = find_fp8_scale(); es && is_float_scale(es->dtype)) {
            out.kind = ModuleWeightKind::Fp8PerTensor;
            out.weight_tensor = w_plain;
            out.weight_scale_tensor = es->name;
            return true;
        }
        err = "quant_schema(fp8_block): missing F32 or BF16 '" + w_scale_inv + "'";
        return false;
    }

    if (cfg.quant_schema == QuantSchema::Fp8PerTensor) {
        if (!e_plain || e_plain->dtype != Dtype::F8_E4M3) {
            err = "quant_schema(fp8): expected F8_E4M3 '" + w_plain + "'";
            return false;
        }
        const TensorEntry* es = find_fp8_scale();
        if (!es || !is_float_scale(es->dtype)) {
            err = "quant_schema(fp8): missing F32/BF16/F16 '" + w_scale + "'";
            return false;
        }
        out.kind = ModuleWeightKind::Fp8PerTensor;
        out.weight_tensor = w_plain;
        out.weight_scale_tensor = es->name;
        return true;
    }

    err = "quant_schema: unhandled schema for '" + module_prefix + "'";
    return false;
}

}  // namespace moengine::safetensors
