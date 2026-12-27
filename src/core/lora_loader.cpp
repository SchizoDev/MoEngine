// src/core/lora_loader.cpp - Hugging Face PEFT directory loader + legacy `MOENGLOR` container file loader.
//
// A PEFT adapter is an `adapter_config.json` (rank `r`, `lora_alpha`, `target_modules`, `peft_type: LORA`) beside an
// `adapter_model.safetensors` holding `<module>.lora_A.weight` [r, in_dim] and `<module>.lora_B.weight` [out_dim, r].
// Module names are normalized to the engine's canonical `model.layers.<L>.<proj>` spelling and checked by the v1 target
// guard, so the same adapter file works on every model the guard accepts and routed experts / N-gram tables stay frozen.
#include "moengine/core/slot_modifiers.hpp"

#include "moengine/core/model_file.hpp"
#include "moengine/platform/file.hpp"
#include "moengine/safetensors/reader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace moengine::core {
namespace {

std::string num(long long v) { return std::to_string(v); }

bool read_text_file(const std::string& path, uint64_t limit, std::string& out, std::string& err) {
    uint64_t size = 0;
    if (!platform::file_size(path, size)) {
        err = path + ": cannot be read";
        return false;
    }
    if (size > limit) {
        err = path + ": " + num((long long) size) + " bytes is larger than expected";
        return false;
    }
    const int fd = platform::open_fd_utf8(path);
    if (fd < 0) {
        err = path + ": cannot be opened";
        return false;
    }
    out.assign((size_t) size, '\0');
    const bool ok = out.empty() || platform::pread_all(fd, out.data(), out.size(), 0);
    platform::close_fd(fd);
    if (!ok) err = path + ": cannot be read";
    return ok;
}

float bf16_to_f32(uint16_t h) {
    const uint32_t bits = (uint32_t) h << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t bits = sign;
    if (e == 0) {
        if (m == 0) return sign != 0 ? -0.0f : 0.0f;
        uint32_t shift = 0;
        while ((m & 0x400u) == 0) {
            m <<= 1;
            ++shift;
        }
        bits |= (127u - 15u + 1u - shift) << 23 | (m & 0x3ffu) << 13;
    } else if (e == 31u) {
        bits |= 0x7f800000u | m << 13;
    } else {
        bits |= (e - 15u + 127u) << 23 | m << 13;
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

bool read_tensor_f32(const std::string& shard, const safetensors::TensorEntry& e, size_t n, std::vector<float>& out,
                     std::string& err) {
    out.assign(n, 0.0f);
    if (n == 0) return true;
    if (e.dtype != safetensors::Dtype::F32 && e.dtype != safetensors::Dtype::BF16 &&
        e.dtype != safetensors::Dtype::F16) {
        err = "LoRA tensor '" + e.name + "' is " + safetensors::dtype_name(e.dtype) +
              ", expected float32, bfloat16 or float16";
        return false;
    }
    const size_t elem = e.dtype == safetensors::Dtype::F32 ? 4 : 2;
    if (e.nbytes() != n * elem) {
        err = "LoRA tensor '" + e.name + "' holds " + num((long long) e.nbytes()) + " bytes, expected " +
              num((long long) (n * elem));
        return false;
    }
    if (e.dtype == safetensors::Dtype::F32)
        return safetensors::stream_tensor_dontneed(shard, e.file_offset, n * 4, out.data(), err);
    std::vector<uint16_t> raw(n, 0);
    if (!safetensors::stream_tensor_dontneed(shard, e.file_offset, n * 2, raw.data(), err)) return false;
    for (size_t i = 0; i < n; ++i)
        out[i] = e.dtype == safetensors::Dtype::BF16 ? bf16_to_f32(raw[i]) : f16_to_f32(raw[i]);
    return true;
}

bool starts_with(const std::string& s, const char* p) {
    const size_t n = std::strlen(p);
    return s.size() >= n && s.compare(0, n, p) == 0;
}

std::string strip_peft_prefix(std::string s) {
    for (;;) {
        if (starts_with(s, "base_model.model.")) {
            s.erase(0, std::strlen("base_model.model."));
            continue;
        }
        if (starts_with(s, "base_model.")) {
            s.erase(0, std::strlen("base_model."));
            continue;
        }
        break;
    }
    return s;
}

/// Finds `layers.<digits>.` or `blk.<digits>.` and returns the layer and the remainder after it.
bool split_layer(const std::string& s, int32_t& layer, std::string& rest) {
    const char* keys[] = {"layers.", "blk."};
    for (const char* key : keys) {
        const size_t klen = std::strlen(key);
        size_t pos = 0;
        for (;;) {
            pos = s.find(key, pos);
            if (pos == std::string::npos) break;
            const bool boundary = pos == 0 || s[pos - 1] == '.';
            if (!boundary) {
                pos += klen;
                continue;
            }
            size_t i = pos + klen;
            const size_t d0 = i;
            while (i < s.size() && std::isdigit((unsigned char) s[i])) ++i;
            if (i > d0 && i < s.size() && s[i] == '.') {
                int64_t v = 0;
                for (size_t k = d0; k < i; ++k) {
                    v = v * 10 + (s[k] - '0');
                    if (v > 1000000) break;
                }
                layer = (int32_t) v;
                rest = s.substr(i + 1);
                return true;
            }
            pos += klen;
        }
    }
    return false;
}

bool map_leaf(const std::string& leaf, std::string& mapped) {
    if (leaf == "q_proj" || leaf == "k_proj" || leaf == "v_proj" || leaf == "o_proj" ||
        leaf == "q_a_proj" || leaf == "q_b_proj" || leaf == "kv_a_proj" || leaf == "kv_b_proj" ||
        leaf == "kv_a_proj_with_mqa") {
        mapped = leaf == "kv_a_proj_with_mqa" ? "kv_a_proj" : leaf;
        return true;
    }
    if (leaf == "in_proj_qkv" || leaf == "in_proj_z" || leaf == "out_proj") {
        mapped = leaf;
        return true;
    }
    return false;
}

bool raw_scope_rejects(const std::string& raw, std::string& err) {
    const std::string lower = raw;
    if (lower.find("per_layer_token_embd") != std::string::npos ||
        lower.find("ngram_table") != std::string::npos || lower.find("engram_table") != std::string::npos) {
        err = "raw N-gram/PLE lookup table must remain frozen and shared across slots";
        return true;
    }
    if (lower.find("expert") != std::string::npos && lower.find("shared_expert") == std::string::npos) {
        err = "routed MoE expert LoRAs are out of scope for v1 (use attention/shared/PLE projections)";
        return true;
    }
    return false;
}

bool target_config_rejects(const std::string& raw, std::string& err) {
    std::string why;
    if (raw_scope_rejects(raw, why)) {
        err = "adapter_config.json: target_modules '" + raw + "': " + why;
        return true;
    }
    std::string canonical;
    if (raw.find('.') != std::string::npos) (void) normalize_lora_module_name(raw, canonical, why);
    if (!canonical.empty() && is_v1_supported_lora_target(canonical)) return false;
    if (is_v1_supported_lora_target(raw)) return false;
    // A leaf name spells the projection alone; map the known aliases before judging it.
    std::string leaf;
    if (map_leaf(raw, leaf) && is_v1_supported_lora_target(leaf)) return false;
    if (raw.rfind("attn.", 0) == 0) {
        const std::string l = raw.substr(5);
        if (l == "wq_du" || l == "wk_dv" || l == "wv_dv" || l == "wo_ud") return false;
    }
    err = "adapter_config.json: target_modules '" + raw + "': " + why;
    return true;
}

}  // namespace

bool normalize_lora_module_name(const std::string& raw, std::string& canonical, std::string& err) {
    std::string s = strip_peft_prefix(raw);
    while (!s.empty() && (s.front() == '.' || s.front() == '/')) s.erase(s.begin());
    int32_t layer = -1;
    std::string rest;
    if (!split_layer(s, layer, rest)) {
        canonical = s;
        if (canonical.empty()) {
            err = "empty module name";
            return false;
        }
        return true;
    }
    if (starts_with(rest, "attn.")) {
        const std::string leaf = rest.substr(std::strlen("attn."));
        std::string mapped;
        if (leaf == "wq_du") rest = "self_attn.q_proj";
        else if (leaf == "wk_dv") rest = "self_attn.k_proj";
        else if (leaf == "wv_dv") rest = "self_attn.v_proj";
        else if (leaf == "wo_ud") rest = "self_attn.o_proj";
        else if (map_leaf(leaf, mapped)) rest = "self_attn." + mapped;
    } else if (starts_with(rest, "self_attn.")) {
        const std::string leaf = rest.substr(std::strlen("self_attn."));
        std::string mapped;
        if (map_leaf(leaf, mapped)) rest = "self_attn." + mapped;
    } else if (rest == "in_proj_qkv" || rest == "in_proj_z" || rest == "out_proj") {
        rest = "linear_attn." + rest;
    } else if (starts_with(rest, "attn_")) {
        std::string mapped;
        const std::string leaf = rest.substr(std::strlen("attn_"));
        if (map_leaf(leaf, mapped)) rest = "self_attn." + mapped;
        else if (rest == "attn_qkv") rest = "linear_attn.in_proj_qkv";
        else if (rest == "attn_output") rest = "self_attn.o_proj";
    }
    canonical = "model.layers." + std::to_string((long long) layer) + "." + rest;
    return true;
}

bool lora_pool_load_peft(const std::string& dir, const std::string& name_in, LoraPool& pool, std::string& err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path root(dir);
    if (!fs::is_directory(root, ec)) {
        err = dir + ": not a PEFT adapter directory";
        return false;
    }
    const std::string config_path = (root / "adapter_config.json").string();
    std::string text;
    if (!read_text_file(config_path, 16ull << 20, text, err)) return false;
    Json cfg;
    if (!parse_json(text.data(), text.size(), cfg, err) || !cfg.is_object()) {
        err = config_path + ": " + (err.empty() ? "expected a JSON object" : err);
        return false;
    }
    const Json* peft_type = cfg.get("peft_type");
    if (peft_type == nullptr || !peft_type->is_string() || peft_type->s != "LORA") {
        err = config_path + ": peft_type must be \"LORA\"";
        return false;
    }
    if (const Json* dora = cfg.get("use_dora"); dora != nullptr && (dora->b || (dora->is_number() && dora->num() != 0.0))) {
        err = config_path + ": DoRA adapters are not supported (use plain LoRA)";
        return false;
    }
    int32_t rank = 0;
    if (const Json* r = cfg.get("r"); r != nullptr && r->is_number()) rank = (int32_t) r->i64();
    else if (const Json* r = cfg.get("rank"); r != nullptr && r->is_number()) rank = (int32_t) r->i64();
    if (rank <= 0 || rank > 1024) {
        err = config_path + ": r (rank) must be a positive integer";
        return false;
    }
    const Json* alpha_j = cfg.get("lora_alpha");
    if (alpha_j == nullptr || !alpha_j->is_number() || !std::isfinite(alpha_j->num())) {
        err = config_path + ": lora_alpha must be a finite number";
        return false;
    }
    const float alpha = (float) alpha_j->num();
    if (alpha < 0.0f) {
        err = config_path + ": lora_alpha must be >= 0";
        return false;
    }
    std::vector<std::string> config_targets;
    if (const Json* tm = cfg.get("target_modules"); tm != nullptr) {
        if (tm->is_string()) config_targets.push_back(tm->s);
        else if (tm->is_array()) {
            for (const Json& item : tm->items)
                if (item.is_string()) config_targets.push_back(item.s);
        } else {
            err = config_path + ": target_modules must be a string or a list of strings";
            return false;
        }
    }
    for (const std::string& t : config_targets) {
        if (target_config_rejects(t, err)) return false;
    }

    std::string name = name_in;
    if (name.empty()) {
        if (const Json* an = cfg.get("adapter_name"); an != nullptr && an->is_string()) name = an->s;
    }
    if (name.empty()) {
        const fs::path p(root);
        name = p.filename().string();
    }
    if (name.empty()) {
        err = "LoRA adapter needs a name";
        return false;
    }

    const std::string model_path = (root / "adapter_model.safetensors").string();
    safetensors::ShardHeader header;
    if (!safetensors::parse_shard_header(model_path, header, err)) return false;

    struct Pair {
        const safetensors::TensorEntry* a = nullptr;
        const safetensors::TensorEntry* b = nullptr;
        std::string raw;
    };
    std::map<std::string, Pair> mods;
    auto strip_suffix = [](const std::string& s, const char* suffix, std::string& module) -> bool {
        const size_t n = std::strlen(suffix);
        if (s.size() <= n || s.compare(s.size() - n, n, suffix) != 0) return false;
        module = s.substr(0, s.size() - n);
        return true;
    };
    for (const auto& [tname, e] : header.tensors) {
        std::string module;
        bool is_a = strip_suffix(tname, ".lora_A.weight", module) ||
                    strip_suffix(tname, ".lora_A.default.weight", module) ||
                    strip_suffix(tname, ".lora_A", module);
        bool is_b = !is_a && (strip_suffix(tname, ".lora_B.weight", module) ||
                              strip_suffix(tname, ".lora_B.default.weight", module) ||
                              strip_suffix(tname, ".lora_B", module));
        if (!is_a && !is_b) continue;
        Pair& p = mods[module];
        p.raw = module;
        if (is_a) {
            if (p.a != nullptr) {
                err = model_path + ": duplicate LoRA A for module '" + module + "'";
                return false;
            }
            p.a = &e;
        } else {
            if (p.b != nullptr) {
                err = model_path + ": duplicate LoRA B for module '" + module + "'";
                return false;
            }
            p.b = &e;
        }
    }
    if (mods.empty()) {
        err = model_path + ": no .lora_A.weight / .lora_B.weight tensors";
        return false;
    }
    std::vector<LoraTensor> tensors;
    std::vector<std::string> targets;
    std::set<std::string> seen;
    for (const auto& [key, p] : mods) {
        (void) key;
        if (p.a == nullptr || p.b == nullptr) {
            err = model_path + ": module '" + p.raw + "' is missing its lora_A or lora_B tensor";
            return false;
        }
        std::string canonical;
        std::string why;
        if (!normalize_lora_module_name(p.raw, canonical, why)) {
            err = model_path + ": module '" + p.raw + "': " + why;
            return false;
        }
        if (raw_scope_rejects(p.raw, why)) {
            err = "LoRA module '" + p.raw + "' is out of scope for v1: " + why;
            return false;
        }
        if (!is_v1_supported_lora_target(canonical, &why)) {
            err = "LoRA module '" + canonical + "' is out of scope for v1: " + why;
            return false;
        }
        if (!seen.insert(canonical).second) {
            err = model_path + ": two modules normalize to '" + canonical + "'";
            return false;
        }
        const safetensors::TensorEntry& a = *p.a;
        const safetensors::TensorEntry& b = *p.b;
        if (a.shape.size() != 2 || b.shape.size() != 2) {
            err = model_path + ": " + p.raw + " lora_A/lora_B must be 2-D";
            return false;
        }
        if (a.shape[0] != rank || b.shape[1] != rank) {
            err = model_path + ": " + p.raw + " rank does not match adapter_config r=" + num(rank);
            return false;
        }
        if (a.shape[1] <= 0 || b.shape[0] <= 0 || a.shape[1] > (1LL << 30) || b.shape[0] > (1LL << 30)) {
            err = model_path + ": " + p.raw + " has invalid extents";
            return false;
        }
        LoraTensor t;
        t.module = canonical;
        t.rank = rank;
        t.in_dim = (int32_t) a.shape[1];
        t.out_dim = (int32_t) b.shape[0];
        if (!read_tensor_f32(model_path, a, (size_t) rank * (size_t) t.in_dim, t.a, err)) return false;
        if (!read_tensor_f32(model_path, b, (size_t) t.out_dim * (size_t) rank, t.b, err)) return false;
        targets.push_back(canonical);
        tensors.push_back(std::move(t));
    }
    std::string verr;
    if (!validate_lora_factors(rank, tensors, verr)) {
        err = verr;
        return false;
    }
    const uint64_t bytes = lora_tensor_vram_bytes(tensors);
    if (pool.find_id(name) >= 0) {
        err = "LoraPool: duplicate adapter '" + name + "'";
        return false;
    }
    if (bytes == 0 || bytes > pool.vram_budget_bytes()) {
        err = "LoraPool: adapter '" + name + "' exceeds VRAM budget";
        return false;
    }
    LoraAdapterMeta meta;
    meta.name = name;
    meta.rank = rank;
    meta.alpha = alpha;
    meta.vram_bytes = bytes;
    meta.target_modules = std::move(targets);
    const int32_t id = pool.register_adapter(meta, err);
    if (id < 0) return false;
    if (!pool.attach_tensors(id, std::move(tensors), err)) return false;
    return true;
}

bool lora_pool_load_file(const std::string& path, const std::string& name, LoraPool& pool, std::string& err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (path.empty()) {
        err = "LoRA adapter '" + name + "' names no file or directory";
        return false;
    }
    if (fs::is_directory(fs::path(path), ec)) return lora_pool_load_peft(path, name, pool, err);
    uint64_t size = 0;
    if (!platform::file_size(path, size)) {
        err = path + ": cannot be read";
        return false;
    }
    constexpr uint64_t kMaxContainerBytes = 4ull << 30;
    if (size < 24 || size > kMaxContainerBytes) {
        err = path + ": not a LoRA adapter container (" + num((long long) size) + " bytes)";
        return false;
    }
    const int fd = platform::open_fd_utf8(path);
    if (fd < 0) {
        err = path + ": cannot be opened";
        return false;
    }
    std::vector<uint8_t> data((size_t) size);
    const bool ok = platform::pread_all(fd, data.data(), data.size(), 0);
    platform::close_fd(fd);
    if (!ok) {
        err = path + ": cannot be read";
        return false;
    }
    return lora_pool_load_named(data.data(), data.size(), pool, name, err);
}

bool parse_lora_adapter_specs(const std::string& text, std::vector<LoraAdapterSpec>& out, std::string& err) {
    std::vector<std::string> pieces;
    bool split = text.find(',') != std::string::npos;
    if (split) {   // split only when every piece names an adapter: a path with a comma stays one entry
        size_t at = 0;
        while (at <= text.size()) {
            const size_t comma = text.find(',', at);
            const std::string piece = text.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            if (piece.find('=') == std::string::npos) {
                split = false;
                break;
            }
            pieces.push_back(piece);
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
    }
    if (!split) pieces.assign(1, text);
    for (const std::string& piece : pieces) {
        const size_t eq = piece.find('=');
        if (eq == std::string::npos) {
            err = "--lora-adapter '" + piece + "': expected NAME=DIR or NAME=FILE.moenglor";
            return false;
        }
        LoraAdapterSpec spec;
        spec.name = piece.substr(0, eq);
        spec.path = piece.substr(eq + 1);
        if (spec.name.empty()) {
            err = "--lora-adapter '" + piece + "': the adapter needs a name";
            return false;
        }
        if (spec.path.empty()) {
            err = "--lora-adapter '" + piece + "': the adapter needs a path";
            return false;
        }
        out.push_back(std::move(spec));
    }
    return true;
}

}  // namespace moengine::core
