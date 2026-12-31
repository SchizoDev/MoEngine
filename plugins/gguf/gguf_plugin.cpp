// plugins/gguf/gguf_plugin.cpp - self-contained GGUF v2/v3 quarantine plugin.
//
// The reader uses only the public plugin ABI and standard C++: no moengine/artifact, moengine/core or ggml headers.
// Native GGUF tensor types map to Core's EngineQuantFmt (ingestion role); legacy IQ/K-quants describe as
// ENGINE_FMT_OPAQUE and execute through the plugin's deterministic CPU reference hooks.
#include "moengine/plugins/format_plugin.hpp"
#include "gguf_derive.hpp"
#ifdef MOENGINE_GGUF_HAS_CUDA
#include "gguf_kernels.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kGgufMagic = 0x46554747u;   // "GGUF"
constexpr uint32_t kDefaultAlign = 32;
constexpr uint32_t kSlabAlign = 256;
constexpr uint32_t kSlabGuard = 4096;

void set_err(char* err, size_t err_len, const std::string& msg) {
    if (err == nullptr || err_len == 0) return;
    const size_t n = std::min(msg.size(), err_len - 1);
    if (n != 0) std::memcpy(err, msg.data(), n);
    err[n] = '\0';
}

// ---------------------------------------------------------------- little-endian stream reader

class StreamReader {
public:
    explicit StreamReader(const std::string& path) : in_(path, std::ios::binary) {
        if (in_) {
            in_.seekg(0, std::ios::end);
            const std::streamoff end = in_.tellg();
            if (end > 0) size_ = static_cast<uint64_t>(end);
            in_.seekg(0, std::ios::beg);
        }
    }

    bool ok() const { return in_.is_open() && in_.good(); }
    uint64_t size() const { return size_; }
    uint64_t pos() const { return pos_; }
    uint64_t remaining() const { return pos_ <= size_ ? size_ - pos_ : 0; }

    bool read_bytes(void* dst, size_t n) {
        if (n > remaining()) return false;
        if (n != 0) {
            in_.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
            if (!in_ || in_.gcount() != static_cast<std::streamsize>(n)) return false;
        }
        pos_ += n;
        return true;
    }

    bool skip(uint64_t n) {
        if (n > remaining()) return false;
        if (n != 0) {
            in_.seekg(static_cast<std::streamoff>(n), std::ios::cur);
            if (!in_) return false;
        }
        pos_ += n;
        return true;
    }

    bool read_u32(uint32_t& v) {
        uint8_t b[4];
        if (!read_bytes(b, sizeof b)) return false;
        v = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
            (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
        return true;
    }

    bool read_u64(uint64_t& v) {
        uint32_t lo = 0, hi = 0;
        if (!read_u32(lo) || !read_u32(hi)) return false;
        v = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
        return true;
    }

    bool read_f32(float& v) {
        uint32_t u = 0;
        if (!read_u32(u)) return false;
        std::memcpy(&v, &u, sizeof v);
        return true;
    }

    bool read_f64(double& v) {
        uint64_t u = 0;
        if (!read_u64(u)) return false;
        std::memcpy(&v, &u, sizeof v);
        return true;
    }

    bool read_string(std::string& out, uint64_t max_store) {
        uint64_t n = 0;
        if (!read_u64(n)) return false;
        if (n > remaining()) return false;
        if (n > max_store) {
            out.clear();
            return skip(n);
        }
        out.resize(static_cast<size_t>(n));
        if (n != 0 && !read_bytes(out.data(), static_cast<size_t>(n))) return false;
        return true;
    }

private:
    std::ifstream in_;
    uint64_t size_ = 0;
    uint64_t pos_ = 0;
};

struct MetaValue {
    uint32_t type = 0;
    uint64_t u = 0;
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    std::vector<std::string> arr_str;
    std::vector<int32_t> arr_i32;
    std::vector<uint8_t> arr_bool;
    bool is_int() const {
        return type == 0 || type == 1 || type == 2 || type == 3 || type == 4 || type == 5 || type == 7 || type == 10 ||
               type == 11;
    }
    uint64_t as_u64() const {
        if (type == 1 || type == 3 || type == 5 || type == 11) return i >= 0 ? static_cast<uint64_t>(i) : 0;
        return u;
    }
    double as_f64() const {
        if (is_int()) return static_cast<double>(as_u64());
        if (type == 6 || type == 12) return f;
        return 0.0;
    }
};

bool read_value(StreamReader& r, uint32_t type, MetaValue& v, int depth, const std::string& key = {}) {
    if (depth > 8) return false;
    if (r.remaining() == 0 && type != 9) return false;
    v = MetaValue{};
    v.type = type;
    switch (type) {
    case 0: {   // UINT8
        uint8_t x = 0;
        if (!r.read_bytes(&x, 1)) return false;
        v.u = x;
        v.i = x;
        return true;
    }
    case 1: {   // INT8
        int8_t x = 0;
        if (!r.read_bytes(&x, 1)) return false;
        v.i = x;
        v.u = static_cast<uint64_t>(x);
        return true;
    }
    case 2: {   // UINT16
        uint8_t b[2];
        if (!r.read_bytes(b, 2)) return false;
        v.u = static_cast<uint64_t>(b[0]) | (static_cast<uint64_t>(b[1]) << 8);
        v.i = static_cast<int64_t>(v.u);
        return true;
    }
    case 3: {   // INT16
        uint8_t b[2];
        if (!r.read_bytes(b, 2)) return false;
        const uint16_t raw = static_cast<uint16_t>(b[0]) | (static_cast<uint16_t>(b[1]) << 8);
        int16_t x = 0;
        std::memcpy(&x, &raw, sizeof x);
        v.i = x;
        v.u = static_cast<uint64_t>(x);
        return true;
    }
    case 4: {   // UINT32
        uint32_t x = 0;
        if (!r.read_u32(x)) return false;
        v.u = x;
        v.i = x;
        return true;
    }
    case 5: {   // INT32
        uint32_t raw = 0;
        if (!r.read_u32(raw)) return false;
        int32_t x = 0;
        std::memcpy(&x, &raw, sizeof x);
        v.i = x;
        v.u = static_cast<uint64_t>(x);
        return true;
    }
    case 6: {   // FLOAT32
        float x = 0.0f;
        if (!r.read_f32(x)) return false;
        v.f = static_cast<double>(x);
        return true;
    }
    case 7: {   // BOOL
        uint8_t x = 0;
        if (!r.read_bytes(&x, 1)) return false;
        v.u = x ? 1 : 0;
        v.i = x ? 1 : 0;
        return true;
    }
    case 8: {   // STRING
        return r.read_string(v.s, 1u << 20);
    }
    case 9: {   // ARRAY
        uint32_t elem = 0;
        uint64_t count = 0;
        if (!r.read_u32(elem) || !r.read_u64(count)) return false;
        v.u = count;
        const bool keep_str = (elem == 8) && (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges");
        const bool keep_i32 = (elem == 5 || elem == 4) && (key == "tokenizer.ggml.token_type");
        const bool keep_bool = (elem == 7) && (key.find("sliding_window_pattern") != std::string::npos);
        if (keep_bool && count <= 4096) {
            v.arr_bool.resize(static_cast<size_t>(count));
            if (count > 0 && !r.read_bytes(v.arr_bool.data(), static_cast<size_t>(count))) return false;
            return true;
        }
        if (keep_i32 && count <= (1u << 22)) {
            v.arr_i32.resize(static_cast<size_t>(count));
            for (uint64_t k = 0; k < count; ++k) {
                uint32_t raw = 0;
                if (!r.read_u32(raw)) return false;
                int32_t x = 0;
                std::memcpy(&x, &raw, 4);
                v.arr_i32[static_cast<size_t>(k)] = x;
            }
            return true;
        }
        if (keep_str && count <= (1u << 22)) {
            v.arr_str.resize(static_cast<size_t>(count));
            for (uint64_t k = 0; k < count; ++k) {
                if (!r.read_string(v.arr_str[static_cast<size_t>(k)], 1u << 16)) return false;
            }
            return true;
        }
        uint64_t fixed = 0;
        switch (elem) {
        case 0: case 1: case 7: fixed = 1; break;
        case 2: case 3: fixed = 2; break;
        case 4: case 5: case 6: fixed = 4; break;
        case 10: case 11: case 12: fixed = 8; break;
        default: fixed = 0; break;
        }
        if (fixed != 0) {
            if (count > r.remaining() / fixed) return false;
            return r.skip(count * fixed);
        }
        if (elem == 9) return false;   // nested arrays are not used by GGUF metadata
        if (count > r.remaining()) return false;
        for (uint64_t k = 0; k < count; ++k) {
            MetaValue ignored;
            if (!read_value(r, elem, ignored, depth + 1)) return false;
        }
        return true;
    }
    case 10: {   // UINT64
        if (!r.read_u64(v.u)) return false;
        v.i = static_cast<int64_t>(v.u);
        return true;
    }
    case 11: {   // INT64
        uint64_t raw = 0;
        if (!r.read_u64(raw)) return false;
        int64_t x = 0;
        std::memcpy(&x, &raw, sizeof x);
        v.i = x;
        v.u = raw;
        return true;
    }
    case 12: {   // FLOAT64
        return r.read_f64(v.f);
    }
    default:
        return false;
    }
}

// ---------------------------------------------------------------- GGUF tensor geometry and format mapping

struct BlockGeom {
    uint64_t elems = 0;
    uint64_t bytes = 0;
};

bool block_geometry(uint32_t type, BlockGeom& g) {
    switch (type) {
    case 0: g = {1, 4}; return true;        // F32
    case 1: g = {1, 2}; return true;        // F16
    case 2: g = {32, 18}; return true;      // Q4_0
    case 3: g = {32, 20}; return true;      // Q4_1
    case 6: g = {32, 22}; return true;      // Q5_0
    case 7: g = {32, 24}; return true;      // Q5_1
    case 8: g = {32, 34}; return true;      // Q8_0
    case 9: g = {32, 36}; return true;      // Q8_1
    case 10: g = {256, 84}; return true;    // Q2_K
    case 11: g = {256, 110}; return true;   // Q3_K
    case 12: g = {256, 144}; return true;   // Q4_K
    case 13: g = {256, 176}; return true;   // Q5_K
    case 14: g = {256, 210}; return true;   // Q6_K
    case 15: g = {256, 292}; return true;   // Q8_K
    case 16: g = {256, 66}; return true;    // IQ2_XXS
    case 17: g = {256, 74}; return true;    // IQ2_XS
    case 18: g = {256, 98}; return true;    // IQ3_XXS
    case 19: g = {256, 50}; return true;    // IQ1_S
    case 20: g = {32, 18}; return true;     // IQ4_NL
    case 21: g = {256, 110}; return true;   // IQ3_S
    case 22: g = {256, 82}; return true;    // IQ2_S
    case 23: g = {256, 136}; return true;   // IQ4_XS
    case 24: g = {1, 1}; return true;       // I8
    case 29: g = {256, 56}; return true;    // IQ1_M
    case 30: g = {1, 2}; return true;       // BF16
    case 39: g = {32, 17}; return true;     // MXFP4
    case 40: g = {64, 36}; return true;     // NVFP4
    case 42: g = {64, 18}; return true;     // Q2_0
    case 44: g = {1, 1}; return true;       // F8_E4M3
    case 45: g = {64, 36}; return true;     // NVFP4_PLANES
    case 46: g = {128, 132}; return true;   // MXFP8
    default:
        if (type >= 181 && type <= 188) {
            g.elems = 160;
            g.bytes = 2 + 20 * static_cast<uint64_t>(type - 180);
            return true;
        }
        return false;
    }
}

uint32_t engine_fmt_of_type(uint32_t type) {
    switch (type) {
    case 0: return ENGINE_FMT_F32;
    case 30: return ENGINE_FMT_BF16;
    case 8: return ENGINE_FMT_Q8_0;
    case 40: return ENGINE_FMT_NVFP4_BLK;
    case 45: return ENGINE_FMT_NVFP4_PLANES;
    case 44: return ENGINE_FMT_F8_E4M3;
    case 46: return ENGINE_FMT_MXFP8;
    default: return ENGINE_FMT_OPAQUE;
    }
}

bool tensor_payload_bytes(const std::vector<uint64_t>& shape, uint32_t type, uint64_t& out) {
    BlockGeom g;
    if (shape.empty() || !block_geometry(type, g)) return false;
    if (shape[0] == 0 || shape[0] % g.elems != 0) return false;
    uint64_t elems = 1;
    for (uint64_t d : shape) {
        if (d == 0 || elems > std::numeric_limits<uint64_t>::max() / d) return false;
        elems *= d;
    }
    const uint64_t blocks = elems / g.elems;
    if (blocks > std::numeric_limits<uint64_t>::max() / g.bytes) return false;
    out = blocks * g.bytes;
    return true;
}

// ---------------------------------------------------------------- repository model

struct TensorRec {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type = 0;
    uint64_t abs_offset = 0;
    uint64_t payload_bytes = 0;
};

struct RoleSlice {
    std::string role;
    uint32_t type = 0;
    std::vector<uint64_t> shape;
    uint64_t abs_offset = 0;
    uint64_t slice_bytes = 0;
    uint64_t blob_offset = 0;
};

struct LayerExperts {
    int n_experts = 0;
    int n_embd = 0;
    int n_ff = 0;
    uint64_t total_bytes = 0;
    uint32_t engine_fmt = ENGINE_FMT_OPAQUE;
    std::vector<RoleSlice> roles;
};

struct BoundTensor {
    uint32_t ggml_type = 0;
    int64_t rows = 0;
    int64_t cols = 0;
};

struct Repo {
    std::string path;
    uint32_t version = 0;
    uint32_t alignment = kDefaultAlign;
    uint64_t data_start = 0;
    uint64_t file_size = 0;
    int n_embd = 0;
    int n_ff = 0;
    int64_t max_cols = 0;
    bool is_muse_glimmer = false;
    int muse_n_head = 0;
    int muse_n_kv = 0;
    int muse_head_dim = 0;
    std::vector<TensorRec> tensors;
    std::map<std::string, size_t> index;
    std::map<int, LayerExperts> layers;
    std::map<std::string, std::string> exported_meta;
    std::unordered_map<const void*, BoundTensor> bound;
    bool derived = false;
    moengine_gguf_derive::DerivedPlan derive_plan;
    moengine_gguf_derive::DeriveRunner derive_runner;
#ifdef MOENGINE_GGUF_HAS_CUDA
    moengine_gguf_gpu::Context* gpu_ctx = nullptr;
#endif
    std::atomic<uint64_t> epoch{1};

    ~Repo() {
#ifdef MOENGINE_GGUF_HAS_CUDA
        if (gpu_ctx != nullptr) {
            moengine_gguf_gpu::destroy_context(gpu_ctx);
            gpu_ctx = nullptr;
        }
#endif
    }

    const TensorRec* find(const std::string& name) const {
        const auto it = index.find(name);
        return it == index.end() ? nullptr : &tensors[it->second];
    }
};

void append_json_escaped(std::string& out, const std::string& s) {
    out += '"';
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20u) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                out += buf;
            } else {
                out += static_cast<char>(c);
            }
            break;
        }
    }
    out += '"';
}

void populate_exported_metadata(Repo& repo, const std::map<std::string, MetaValue>& meta) {
    std::string arch;
    if (auto it = meta.find("general.architecture"); it != meta.end()) arch = it->second.s;
    if (!arch.empty()) {
        std::string norm_arch = arch;
        if (norm_arch == "muse-glimmer") norm_arch = "muse_glimmer";
        repo.exported_meta["general.architecture"] = norm_arch;
    }
    repo.exported_meta["moengine.norms_centered"] = "0";
    repo.exported_meta["moengine.effect_summary"] =
        "gguf plugin: Lossy / approximate GGUF mixed-precision K/IQ weights";

    auto get_f64 = [&](const std::string& k, double def) -> double {
        auto it = meta.find(k);
        return it != meta.end() ? it->second.as_f64() : def;
    };
    auto get_u64 = [&](const std::string& k, uint64_t def) -> uint64_t {
        auto it = meta.find(k);
        return it != meta.end() && it->second.is_int() ? it->second.as_u64() : def;
    };

    // Export tokenizer sections when tokenizer.ggml.tokens is present in GGUF KV metadata.
    if (auto it = meta.find("tokenizer.ggml.tokens"); it != meta.end() && !it->second.arr_str.empty()) {
        const auto& toks = it->second.arr_str;
        std::string vj;
        vj.reserve(toks.size() * 14u);
        vj += '{';
        for (size_t i = 0; i < toks.size(); ++i) {
            if (i > 0) vj += ',';
            append_json_escaped(vj, toks[i]);
            vj += ':';
            vj += std::to_string(i);
        }
        vj += '}';
        repo.exported_meta["moengine.tokenizer.vocab_json"] = std::move(vj);

        std::string merges_txt;
        size_t n_merges = 0;
        if (auto mit = meta.find("tokenizer.ggml.merges"); mit != meta.end() && !mit->second.arr_str.empty()) {
            n_merges = mit->second.arr_str.size();
            for (size_t i = 0; i < n_merges; ++i) {
                if (i > 0) merges_txt += '\n';
                merges_txt += mit->second.arr_str[i];
            }
        }
        repo.exported_meta["moengine.tokenizer.merges_txt"] = std::move(merges_txt);

        std::vector<int32_t> ttypes;
        if (auto tit = meta.find("tokenizer.ggml.token_type"); tit != meta.end() && !tit->second.arr_i32.empty()) {
            ttypes = tit->second.arr_i32;
        } else {
            ttypes.assign(toks.size(), 1);
        }
        std::string ttj = "[";
        std::string specials = "[";
        bool first_sp = true;
        for (size_t i = 0; i < ttypes.size(); ++i) {
            if (i > 0) ttj += ',';
            ttj += std::to_string(ttypes[i]);
            if (ttypes[i] == 3 || ttypes[i] == 4) {
                if (!first_sp) specials += ", ";
                first_sp = false;
                specials += std::to_string(i);
            }
        }
        ttj += ']';
        specials += ']';
        repo.exported_meta["moengine.tokenizer.token_type_json"] = std::move(ttj);

        const bool add_bos = get_u64("tokenizer.ggml.add_bos_token", 0) != 0;
        const std::string pre = (arch == "muse-glimmer" || arch == "muse_glimmer") ? "muse" : "default";
        repo.exported_meta["moengine.tokenizer.tokenizer_json"] =
            "{\"model\": \"gpt2\", \"pre\": \"" + pre + "\", \"vocab_size\": " + std::to_string(toks.size()) +
            ", \"n_merges\": " + std::to_string(n_merges) + ", \"special_ids\": " + specials +
            ", \"add_bos_token\": " + (add_bos ? "true" : "false") + "}";

        if (auto cit = meta.find("tokenizer.chat_template"); cit != meta.end() && !cit->second.s.empty())
            repo.exported_meta["moengine.tokenizer.chat_template"] = cit->second.s;
        if (auto bit = meta.find("tokenizer.ggml.bos_token_id"); bit != meta.end() && bit->second.is_int())
            repo.exported_meta["tokenizer.ggml.bos_token_id"] = std::to_string(bit->second.as_u64());
        if (auto eit = meta.find("tokenizer.ggml.eos_token_id"); eit != meta.end() && eit->second.is_int())
            repo.exported_meta["tokenizer.ggml.eos_token_id"] = std::to_string(eit->second.as_u64());
    }

    if (arch == "muse-glimmer" || arch == "muse_glimmer") {
        repo.is_muse_glimmer = true;
        const uint64_t layers = get_u64(arch + ".block_count", 0);
        const uint64_t hidden = get_u64(arch + ".embedding_length", 0);
        const uint64_t inter = get_u64(arch + ".feed_forward_length", 0);
        const uint64_t n_head = get_u64(arch + ".attention.head_count", 0);
        const uint64_t n_kv = get_u64(arch + ".attention.head_count_kv", 0);
        const uint64_t head_dim = get_u64(arch + ".attention.key_length", 128);
        const uint64_t max_pos = get_u64(arch + ".context_length", 1048576);
        const uint64_t swin = get_u64(arch + ".attention.sliding_window", 2048);
        const double rms_eps = get_f64(arch + ".attention.layer_norm_rms_epsilon", 1e-5);
        const double post_eps = get_f64(arch + ".attention.post_norm_eps", 1e-8);
        const double rope_theta = get_f64(arch + ".rope.freq_base", 500000.0);
        const double logit_scale = get_f64(arch + ".logit_scale", 1.0);
        const double logit_softcap = get_f64(arch + ".final_logit_softcapping", 0.0);
        uint64_t vocab = 0;
        if (auto it = meta.find("tokenizer.ggml.tokens"); it != meta.end()) vocab = it->second.u;
        if (vocab == 0) {
            if (const TensorRec* te = repo.find("token_embd.weight"); te != nullptr && te->shape.size() >= 2)
                vocab = te->shape[1];
        }
        // Read exact qk_scale_factor from blk.0.attn_q_norm.weight[0] when present (llama.cpp absorbs it there).
        double qk_scale = 3.87;
        if (const TensorRec* qn = repo.find("blk.0.attn_q_norm.weight"); qn != nullptr && qn->type == 0 && qn->payload_bytes >= 4) {
            std::ifstream in(repo.path, std::ios::binary);
            if (in) {
                in.seekg(static_cast<std::streamoff>(qn->abs_offset), std::ios::beg);
                float v0 = 0.0f;
                in.read(reinterpret_cast<char*>(&v0), 4);
                if (in && std::isfinite(v0) && v0 > 0.0f) qk_scale = static_cast<double>(v0);
            }
        }
        repo.muse_n_head = static_cast<int>(n_head);
        repo.muse_n_kv = static_cast<int>(n_kv);
        repo.muse_head_dim = static_cast<int>(head_dim);

        std::vector<uint8_t> sw_pat;
        if (auto sit = meta.find(arch + ".attention.sliding_window_pattern"); sit != meta.end() && !sit->second.arr_bool.empty()) {
            sw_pat = sit->second.arr_bool;
        }
        std::ostringstream js;
        js << "{\"model_type\":\"muse_glimmer\","
           << "\"num_hidden_layers\":" << layers << ","
           << "\"hidden_size\":" << hidden << ","
           << "\"intermediate_size\":" << inter << ","
           << "\"vocab_size\":" << vocab << ","
           << "\"max_position_embeddings\":" << max_pos << ","
           << "\"num_attention_heads\":" << n_head << ","
           << "\"num_key_value_heads\":" << n_kv << ","
           << "\"head_dim\":" << head_dim << ","
           << "\"sliding_window\":" << swin << ","
           << "\"rms_norm_eps\":" << rms_eps << ","
           << "\"post_norm_eps\":" << post_eps << ","
           << "\"qk_scale_factor\":" << qk_scale << ","
           << "\"output_multiplier\":" << logit_scale << ","
           << "\"final_logit_softcapping\":" << logit_softcap << ","
           << "\"rope_parameters\":{\"rope_theta\":" << rope_theta << "},"
           << "\"layer_types\":[";
        for (uint64_t i = 0; i < layers; ++i) {
            if (i > 0) js << ',';
            const bool sliding = i < sw_pat.size() ? (sw_pat[static_cast<size_t>(i)] != 0) : (((i + 1) % 4) != 0);
            js << (sliding ? "\"sliding_attention\"" : "\"full_attention\"");
        }
        js << "],\"layer_rope_theta\":[";
        for (uint64_t i = 0; i < layers; ++i) {
            if (i > 0) js << ',';
            const bool sliding = i < sw_pat.size() ? (sw_pat[static_cast<size_t>(i)] != 0) : (((i + 1) % 4) != 0);
            js << (sliding ? rope_theta : 0.0);
        }
        js << "]}";
        repo.exported_meta["moengine.config_json"] = js.str();
    }
}

std::string lower_ascii(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return s;
}

std::vector<std::string> split_dots(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == '.') {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        } else {
            cur += c;
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

int parse_layer_index(const std::vector<std::string>& tok) {
    for (size_t i = 0; i + 1 < tok.size(); ++i) {
        if (tok[i] == "blk" || tok[i] == "layers" || tok[i] == "layer" || tok[i] == "block") {
            const std::string& s = tok[i + 1];
            if (s.empty()) continue;
            bool digits = true;
            for (char c : s) digits = digits && c >= '0' && c <= '9';
            if (!digits) continue;
            try {
                return std::stoi(s);
            } catch (...) {
                return -1;
            }
        }
    }
    return -1;
}

std::string role_of_name(const std::string& lname) {
    if (lname.find("gate_up") != std::string::npos || lname.find("gateup") != std::string::npos ||
        lname.find("gate-up") != std::string::npos) return "gate_up";
    if (lname.find("gate") != std::string::npos) return "gate";
    if (lname.find("down") != std::string::npos) return "down";
    if (lname.find("up") != std::string::npos) return "up";
    return "other";
}

int role_order(const std::string& role) {
    if (role == "gate") return 0;
    if (role == "gate_up") return 1;
    if (role == "up") return 2;
    if (role == "down") return 3;
    return 4;
}

uint64_t meta_u64(const std::map<std::string, MetaValue>& meta, const std::string& key, uint64_t fallback = 0) {
    const auto it = meta.find(key);
    if (it == meta.end() || !it->second.is_int()) return fallback;
    return it->second.as_u64();
}

bool build_layers(Repo& repo, const std::map<std::string, MetaValue>& meta) {
    (void) meta;
    // Group standard GGUF MoE stacked expert tensors: blk.<L>.ffn_(gate|up|down)_exps.weight with shape
    // [ne0, ne1, n_expert]. The expert dimension is outermost, so each expert's slice is contiguous.
    struct PendingRole {
        RoleSlice slice;
        std::string name;
    };
    std::map<int, std::vector<PendingRole>> pending;
    for (const TensorRec& t : repo.tensors) {
        const std::string lname = lower_ascii(t.name);
        const bool has_exps = lname.find("_exps") != std::string::npos || lname.find(".exps.") != std::string::npos ||
                              lname.find(".experts.") != std::string::npos ||
                              lname.find("_experts") != std::string::npos;
        if (!has_exps) continue;
        const std::vector<std::string> tok = split_dots(t.name);
        const int layer = parse_layer_index(tok);
        if (layer < 0) continue;
        if (t.shape.size() < 3) continue;
        const uint64_t n_exp = t.shape.back();
        if (n_exp == 0 || n_exp > (1u << 20)) return false;
        if (t.payload_bytes % n_exp != 0) return false;
        PendingRole pr;
        pr.name = t.name;
        pr.slice.role = role_of_name(lname);
        pr.slice.type = t.type;
        pr.slice.shape = t.shape;
        pr.slice.abs_offset = t.abs_offset;
        pr.slice.slice_bytes = t.payload_bytes / n_exp;
        pending[layer].push_back(std::move(pr));
    }
    for (auto& [layer, roles] : pending) {
        std::stable_sort(roles.begin(), roles.end(), [](const PendingRole& a, const PendingRole& b) {
            const int oa = role_order(a.slice.role), ob = role_order(b.slice.role);
            if (oa != ob) return oa < ob;
            return a.name < b.name;
        });
        if (roles.empty()) continue;
        LayerExperts le;
        int n_exp = -1;
        for (const PendingRole& pr : roles) {
            const int e = static_cast<int>(pr.slice.shape.back());
            if (n_exp < 0) n_exp = e;
            else if (n_exp != e) return false;
        }
        le.n_experts = n_exp;
        uint64_t off = 0;
        bool any_fmt = false;
        bool all_native_same = true;
        uint32_t native_fmt = ENGINE_FMT_OPAQUE;
        for (PendingRole& pr : roles) {
            pr.slice.blob_offset = off;
            off += pr.slice.slice_bytes;
            const uint32_t fmt = engine_fmt_of_type(pr.slice.type);
            if (fmt == ENGINE_FMT_OPAQUE) {
                all_native_same = false;
            } else {
                if (!any_fmt) {
                    native_fmt = fmt;
                    any_fmt = true;
                } else if (native_fmt != fmt) {
                    all_native_same = false;
                }
            }
            // Matrix geometry: GGUF shape [in, out, n_expert].
            if (pr.slice.role == "gate" || pr.slice.role == "up") {
                if (pr.slice.shape.size() >= 2) {
                    if (le.n_embd == 0) le.n_embd = static_cast<int>(pr.slice.shape[0]);
                    if (le.n_ff == 0) le.n_ff = static_cast<int>(pr.slice.shape[1]);
                }
            } else if (pr.slice.role == "down") {
                if (pr.slice.shape.size() >= 2) {
                    if (le.n_embd == 0) le.n_embd = static_cast<int>(pr.slice.shape[1]);
                    if (le.n_ff == 0) le.n_ff = static_cast<int>(pr.slice.shape[0]);
                }
            }
            le.roles.push_back(std::move(pr.slice));
        }
        le.total_bytes = off;
        le.engine_fmt = (all_native_same && any_fmt) ? native_fmt : ENGINE_FMT_OPAQUE;
        repo.layers[layer] = std::move(le);
    }
    // Global geometry fallbacks.
    const std::string arch = [&] {
        const auto it = meta.find("general.architecture");
        return it != meta.end() ? it->second.s : std::string();
    }();
    auto from_meta = [&](const char* suffix) -> int {
        if (!arch.empty()) {
            const uint64_t v = meta_u64(meta, arch + suffix, 0);
            if (v != 0 && v <= static_cast<uint64_t>(std::numeric_limits<int>::max())) return static_cast<int>(v);
        }
        return 0;
    };
    repo.n_embd = from_meta(".embedding_length");
    repo.n_ff = from_meta(".feed_forward_length");
    if (repo.n_ff == 0) repo.n_ff = from_meta(".expert_feed_forward_length");
    if (repo.n_embd == 0 || repo.n_ff == 0) {
        if (!repo.layers.empty()) {
            if (repo.n_embd == 0) repo.n_embd = repo.layers.begin()->second.n_embd;
            if (repo.n_ff == 0) repo.n_ff = repo.layers.begin()->second.n_ff;
        }
    }
    if (repo.n_embd == 0) {
        if (const TensorRec* te = repo.find("token_embd.weight"); te != nullptr && !te->shape.empty())
            repo.n_embd = static_cast<int>(te->shape[0]);
    }
    if (repo.n_embd == 0 && !repo.tensors.empty() && !repo.tensors.front().shape.empty())
        repo.n_embd = static_cast<int>(repo.tensors.front().shape[0]);
    return true;
}

bool open_repo(const std::string& path, Repo& repo, std::string& err) {
    StreamReader r(path);
    if (!r.ok()) {
        err = "cannot open " + path;
        return false;
    }
    repo.path = path;
    repo.file_size = r.size();
    uint32_t magic = 0;
    if (!r.read_u32(magic)) {
        err = path + ": too short for a GGUF header";
        return false;
    }
    if (magic != kGgufMagic) {
        err = path + ": not a GGUF file (bad magic)";
        return false;
    }
    if (!r.read_u32(repo.version)) {
        err = path + ": truncated GGUF header";
        return false;
    }
    if (repo.version != 2 && repo.version != 3) {
        err = path + ": unsupported GGUF version " + std::to_string(repo.version);
        return false;
    }
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.read_u64(n_tensors) || !r.read_u64(n_kv)) {
        err = path + ": truncated GGUF header";
        return false;
    }
    if (n_kv > r.remaining() / 9) {
        err = path + ": implausible GGUF metadata count";
        return false;
    }
    std::map<std::string, MetaValue> meta;
    for (uint64_t k = 0; k < n_kv; ++k) {
        std::string key;
        if (!r.read_string(key, 1u << 16) || key.empty()) {
            err = path + ": malformed GGUF metadata key";
            return false;
        }
        uint32_t type = 0;
        if (!r.read_u32(type)) {
            err = path + ": truncated GGUF metadata type";
            return false;
        }
        MetaValue v;
        if (!read_value(r, type, v, 0, key)) {
            err = path + ": malformed GGUF metadata value for '" + key + "'";
            return false;
        }
        meta[key] = std::move(v);
    }
    const uint64_t align_raw = meta_u64(meta, "general.alignment", kDefaultAlign);
    if (align_raw == 0 || align_raw > (1u << 20)) {
        err = path + ": invalid general.alignment";
        return false;
    }
    repo.alignment = static_cast<uint32_t>(align_raw);
    if (n_tensors > r.remaining() / 24 + 1) {
        err = path + ": implausible GGUF tensor count";
        return false;
    }
    std::vector<TensorRec> pending;
    pending.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t ti = 0; ti < n_tensors; ++ti) {
        TensorRec t;
        if (!r.read_string(t.name, 1u << 16) || t.name.empty()) {
            err = path + ": malformed GGUF tensor name";
            return false;
        }
        uint32_t nd = 0;
        if (!r.read_u32(nd) || nd == 0 || nd > 8) {
            err = path + ": bad n_dims for tensor '" + t.name + "'";
            return false;
        }
        t.shape.resize(nd);
        for (uint32_t d = 0; d < nd; ++d)
            if (!r.read_u64(t.shape[d]) || t.shape[d] == 0) {
                err = path + ": bad dimension for tensor '" + t.name + "'";
                return false;
            }
        if (!r.read_u32(t.type)) {
            err = path + ": truncated GGUF tensor type";
            return false;
        }
        uint64_t rel_off = 0;
        if (!r.read_u64(rel_off)) {
            err = path + ": truncated GGUF tensor offset";
            return false;
        }
        if (!tensor_payload_bytes(t.shape, t.type, t.payload_bytes)) {
            err = path + ": tensor '" + t.name + "' has unknown type or non-whole-block shape";
            return false;
        }
        t.abs_offset = rel_off;   // data_start is added below once it is known
        pending.push_back(std::move(t));
    }
    const uint64_t pos = r.pos();
    const uint64_t rem = pos % repo.alignment;
    if (rem != 0 && repo.alignment - rem > r.remaining()) {
        err = path + ": GGUF data section starts past end of file";
        return false;
    }
    repo.data_start = rem == 0 ? pos : pos + (repo.alignment - rem);
    if (repo.data_start > repo.file_size) {
        err = path + ": GGUF data section starts past end of file";
        return false;
    }
    for (TensorRec& t : pending) {
        const uint64_t rel = t.abs_offset;
        if (rel > repo.file_size - repo.data_start ||
            t.payload_bytes > repo.file_size - repo.data_start - rel) {
            err = path + ": tensor '" + t.name + "' lies past end of file";
            return false;
        }
        t.abs_offset = repo.data_start + rel;
        if (repo.index.find(t.name) != repo.index.end()) {
            err = path + ": duplicate tensor name '" + t.name + "'";
            return false;
        }
        if (!t.shape.empty() && static_cast<int64_t>(t.shape[0]) > repo.max_cols)
            repo.max_cols = static_cast<int64_t>(t.shape[0]);
        repo.index[t.name] = repo.tensors.size();
        repo.tensors.push_back(std::move(t));
    }
    {
        std::vector<std::pair<uint64_t, uint64_t>> tranges;
        tranges.reserve(repo.tensors.size());
        for (const TensorRec& t : repo.tensors) {
            if (t.payload_bytes > 0) {
                if (t.abs_offset > std::numeric_limits<uint64_t>::max() - t.payload_bytes) {
                    err = path + ": GGUF tensor offset overflow for '" + t.name + "'";
                    return false;
                }
                tranges.emplace_back(t.abs_offset, t.abs_offset + t.payload_bytes);
            }
        }
        std::sort(tranges.begin(), tranges.end());
        for (size_t i = 1; i < tranges.size(); ++i) {
            if (tranges[i - 1].second > tranges[i].first) {
                err = path + ": overlapping GGUF tensor payloads";
                return false;
            }
        }
    }
    if (!build_layers(repo, meta)) {
        err = path + ": malformed routed-expert tensor layout";
        return false;
    }
    populate_exported_metadata(repo, meta);
    return true;
}

// ---------------------------------------------------------------- CPU reference decode

float half_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3ffu;
            const uint32_t fe = static_cast<uint32_t>(e + 127);
            bits = sign | (fe << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

uint16_t le16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

bool decode_matrix(const uint8_t* src, uint64_t src_bytes, uint32_t type, uint64_t in_dim, uint64_t out_dim,
                   std::vector<float>& out, std::string& err) {
    if (in_dim == 0 || out_dim == 0) {
        err = "bad matrix geometry";
        return false;
    }
    const uint64_t n = in_dim * out_dim;
    out.assign(static_cast<size_t>(n), 0.0f);
    switch (type) {
    case 0: {   // F32
        if (src_bytes != n * 4) {
            err = "F32 matrix byte size mismatch";
            return false;
        }
        for (uint64_t i = 0; i < n; ++i) {
            const uint8_t* p = src + i * 4;
            const uint32_t u = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof f);
            out[static_cast<size_t>(i)] = f;
        }
        return true;
    }
    case 1: {   // F16
        if (src_bytes != n * 2) {
            err = "F16 matrix byte size mismatch";
            return false;
        }
        for (uint64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = half_to_float(le16(src + i * 2));
        return true;
    }
    case 30: {   // BF16
        if (src_bytes != n * 2) {
            err = "BF16 matrix byte size mismatch";
            return false;
        }
        for (uint64_t i = 0; i < n; ++i) {
            const uint32_t bits = static_cast<uint32_t>(le16(src + i * 2)) << 16;
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof f);
            out[static_cast<size_t>(i)] = f;
        }
        return true;
    }
    case 8: {   // Q8_0: 32 values per 34-byte block (fp16 scale + 32 int8 codes)
        if (in_dim % 32 != 0) {
            err = "Q8_0 row is not whole 32-value blocks";
            return false;
        }
        const uint64_t row_blocks = in_dim / 32;
        if (src_bytes != out_dim * row_blocks * 34) {
            err = "Q8_0 matrix byte size mismatch";
            return false;
        }
        for (uint64_t r = 0; r < out_dim; ++r) {
            for (uint64_t b = 0; b < row_blocks; ++b) {
                const uint8_t* p = src + (r * row_blocks + b) * 34;
                const float d = half_to_float(le16(p));
                const int8_t* q = reinterpret_cast<const int8_t*>(p + 2);
                for (int j = 0; j < 32; ++j)
                    out[static_cast<size_t>(r * in_dim + b * 32 + static_cast<uint64_t>(j))] =
                        d * static_cast<float>(q[j]);
            }
        }
        return true;
    }
    case 2: {   // Q4_0: 32 values per 18-byte block (fp16 scale + 16 packed nibbles)
        if (in_dim % 32 != 0) {
            err = "Q4_0 row is not whole 32-value blocks";
            return false;
        }
        const uint64_t row_blocks = in_dim / 32;
        if (src_bytes != out_dim * row_blocks * 18) {
            err = "Q4_0 matrix byte size mismatch";
            return false;
        }
        for (uint64_t r = 0; r < out_dim; ++r) {
            for (uint64_t b = 0; b < row_blocks; ++b) {
                const uint8_t* p = src + (r * row_blocks + b) * 18;
                const float d = half_to_float(le16(p));
                const uint8_t* q = p + 2;
                uint64_t base = r * in_dim + b * 32;
                for (int j = 0; j < 16; ++j) {
                    out[static_cast<size_t>(base + static_cast<uint64_t>(j))] =
                        d * static_cast<float>(static_cast<int>(q[j] & 0x0fu) - 8);
                    out[static_cast<size_t>(base + static_cast<uint64_t>(j + 16))] =
                        d * static_cast<float>(static_cast<int>(q[j] >> 4) - 8);
                }
            }
        }
        return true;
    }
    case 3: {   // Q4_1: 32 values per 20-byte block (fp16 d, fp16 m, 16 packed nibbles)
        if (in_dim % 32 != 0) {
            err = "Q4_1 row is not whole 32-value blocks";
            return false;
        }
        const uint64_t row_blocks = in_dim / 32;
        if (src_bytes != out_dim * row_blocks * 20) {
            err = "Q4_1 matrix byte size mismatch";
            return false;
        }
        for (uint64_t r = 0; r < out_dim; ++r) {
            for (uint64_t b = 0; b < row_blocks; ++b) {
                const uint8_t* p = src + (r * row_blocks + b) * 20;
                const float d = half_to_float(le16(p));
                const float m = half_to_float(le16(p + 2));
                const uint8_t* q = p + 4;
                uint64_t base = r * in_dim + b * 32;
                for (int j = 0; j < 16; ++j) {
                    out[static_cast<size_t>(base + static_cast<uint64_t>(j))] =
                        d * static_cast<float>(q[j] & 0x0fu) + m;
                    out[static_cast<size_t>(base + static_cast<uint64_t>(j + 16))] =
                        d * static_cast<float>(q[j] >> 4) + m;
                }
            }
        }
        return true;
    }
    default: {
        err = "unsupported GGUF quantization type for CPU decode: " + std::to_string(type);
        return false;
    }
    }
}

void matvec(const std::vector<float>& w, uint64_t in_dim, uint64_t out_dim, const float* x, float* y) {
    for (uint64_t o = 0; o < out_dim; ++o) {
        double s = 0.0;
        const float* row = w.data() + static_cast<size_t>(o * in_dim);
        for (uint64_t i = 0; i < in_dim; ++i) s += static_cast<double>(row[i]) * static_cast<double>(x[i]);
        y[o] = static_cast<float>(s);
    }
}

float silu_f(float x) { return x / (1.0f + std::exp(-x)); }

// ---------------------------------------------------------------- vtable hooks

int plugin_probe(const char* path) {
    if (path == nullptr || path[0] == '\0') return 0;
    if (moengine_gguf_derive::probe_derived_file(path)) return 1;
    std::ifstream in(path, std::ios::binary);
    if (!in) return 0;
    uint8_t b[8] = {};
    in.read(reinterpret_cast<char*>(b), sizeof b);
    if (!in || in.gcount() != 8) return 0;
    const uint32_t magic = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
                           (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
    if (magic != kGgufMagic) return 0;
    const uint32_t version = static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 8) |
                             (static_cast<uint32_t>(b[6]) << 16) | (static_cast<uint32_t>(b[7]) << 24);
    return version == 2 || version == 3 ? 1 : 0;
}

bool open_derived_repo(const std::string& path, Repo& repo, std::string& err) {
    if (!moengine_gguf_derive::load_derived_plan(path, /*include_export_synth=*/false, repo.derive_plan, err)) {
        return false;
    }
    repo.path = path;
    repo.derived = true;
    repo.version = 3;
    std::string norm_arch = repo.derive_plan.architecture;
    if (norm_arch == "muse-glimmer") norm_arch = "muse_glimmer";
    repo.is_muse_glimmer = (norm_arch == "muse_glimmer");
    repo.muse_n_head = repo.derive_plan.n_heads;
    repo.muse_n_kv = repo.derive_plan.n_kv_heads;
    repo.muse_head_dim = repo.derive_plan.head_dim;

    repo.exported_meta["general.architecture"] = norm_arch;
    repo.exported_meta["moengine.config_json"] = repo.derive_plan.st.config_json;
    repo.exported_meta["moengine.base_dir"] = repo.derive_plan.base_dir;
    // HF .safetensors norms are centered (unshifted), matching native MoEngine muse_glimmer.
    repo.exported_meta["moengine.norms_centered"] = "1";

    repo.tensors.clear();
    repo.index.clear();
    for (size_t i = 0; i < repo.derive_plan.tensors.size(); ++i) {
        const auto& sp = repo.derive_plan.tensors[i];
        TensorRec rec;
        rec.name = sp.gguf_name;
        rec.type = sp.ggml_type;
        rec.shape.reserve(sp.gguf_dims.size());
        for (int64_t d : sp.gguf_dims) rec.shape.push_back(static_cast<uint64_t>(d));
        rec.payload_bytes = sp.quant_bytes;
        rec.abs_offset = static_cast<uint64_t>(i);  // index into repo.derive_plan.tensors
        if (sp.cols > repo.max_cols) repo.max_cols = sp.cols;
        if (rec.name == "output_norm.weight") repo.n_embd = static_cast<int>(sp.cols);
        if (rec.name == "blk.0.ffn_down.weight") repo.n_ff = static_cast<int>(sp.cols);
        repo.index.emplace(rec.name, repo.tensors.size());
        repo.tensors.push_back(std::move(rec));
    }
    return !repo.tensors.empty();
}

int plugin_open(const char* path, const char* swizzle_cache_dir, PluginRepoHandle* out_repo, char* err,
                size_t err_len) {
    (void) swizzle_cache_dir;
    if (err != nullptr && err_len != 0) err[0] = '\0';
    if (path == nullptr || out_repo == nullptr) {
        set_err(err, err_len, "gguf plugin: null path or output repo");
        return 1;
    }
    *out_repo = nullptr;
    std::unique_ptr<Repo> repo(new Repo());
    std::string msg;
    const bool ok = moengine_gguf_derive::probe_derived_file(path) ? open_derived_repo(path, *repo, msg)
                                                                   : open_repo(path, *repo, msg);
    if (!ok) {
        set_err(err, err_len, msg);
        return 1;
    }
    *out_repo = reinterpret_cast<PluginRepoHandle>(repo.release());
    return 0;
}

void plugin_close(PluginRepoHandle handle) {
    delete reinterpret_cast<Repo*>(handle);
}

size_t plugin_workspace_bytes(PluginRepoHandle handle, int32_t max_tokens) {
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    if (repo == nullptr || max_tokens <= 0) return 0;
#ifdef MOENGINE_GGUF_HAS_CUDA
    const int64_t max_cols = std::max<int64_t>(repo->max_cols, std::max<int64_t>(repo->n_embd, repo->n_ff));
    return moengine_gguf_gpu::workspace_bytes(max_tokens, max_cols);
#else
    int n_embd = repo->n_embd;
    if (!repo->layers.empty() && repo->layers.begin()->second.n_embd > 0)
        n_embd = repo->layers.begin()->second.n_embd;
    if (n_embd <= 0) n_embd = 64;
    const size_t stride = ((static_cast<size_t>(n_embd) * 4u + 63u) / 64u) * 64u;
    return static_cast<size_t>(max_tokens) * (stride + 256u);
#endif
}

int plugin_warmup(PluginRepoHandle handle, cudaStream_t stream) {
    Repo* repo = reinterpret_cast<Repo*>(handle);
    if (repo == nullptr) return 1;
    // Free load-time derivation staging buffers before serving / KV allocation / CUDA graph capture.
    if (repo->derived) repo->derive_runner.release_gpu();
#ifdef MOENGINE_GGUF_HAS_CUDA
    if (repo->gpu_ctx == nullptr) repo->gpu_ctx = moengine_gguf_gpu::create_context();
    return moengine_gguf_gpu::warmup(repo->gpu_ctx, stream);
#else
    (void) stream;
    return 0;
#endif
}

uint64_t plugin_state_epoch(PluginRepoHandle handle) {
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    return repo != nullptr ? repo->epoch.load() : 0;
}

inline uint16_t float_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline bool is_muse_glimmer_q8_0_embd(const Repo* repo, const char* name, const TensorRec* t) {
    return repo != nullptr && repo->is_muse_glimmer && !repo->derived && name != nullptr && t != nullptr &&
           t->type == 8 && std::string(name) == "token_embd.weight" && t->payload_bytes > 0 &&
           (t->payload_bytes % 34u) == 0;
}

int plugin_describe_tensor(PluginRepoHandle handle, const char* name, WeightSlabDesc* out_desc) {
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    if (repo == nullptr || name == nullptr || out_desc == nullptr) return 1;
    const TensorRec* t = repo->find(name);
    if (t == nullptr) return 1;
    *out_desc = WeightSlabDesc{};
    out_desc->alignment = kSlabAlign;
    out_desc->guard_bytes = kSlabGuard;
    // Dequantize legacy Q8_0 Muse Glimmer embeddings to BF16 inside the GGUF plugin so Core never handles Q8_0.
    if (is_muse_glimmer_q8_0_embd(repo, name, t)) {
        const uint64_t n_blocks = t->payload_bytes / 34u;
        out_desc->byte_size = n_blocks * 32u * 2u;
        out_desc->engine_fmt = ENGINE_FMT_BF16;
        out_desc->n_planes = 1;
        out_desc->plane_off[0] = 0;
        return 0;
    }
    out_desc->byte_size = t->payload_bytes;
    out_desc->engine_fmt = engine_fmt_of_type(t->type);
    // Keep non-128-row-aligned Q8_0 matrices (and Muse Glimmer 2D Q8_0 projections other than token_embd)
    // on the plugin GPU path so T=1 decode uses our specialized single-row warp GEMV instead of an 8-row MMQ tile.
    const bool is_2d = t->shape.size() >= 2 && t->shape[1] > 1;
    if (out_desc->engine_fmt == ENGINE_FMT_Q8_0 && is_2d && std::string(name) != "token_embd.weight" &&
        (repo->is_muse_glimmer || (t->shape[1] % 128u) != 0)) {
        out_desc->engine_fmt = ENGINE_FMT_OPAQUE;
    }
    out_desc->n_planes = 1;
    out_desc->plane_off[0] = 0;
    return 0;
}

int plugin_describe_expert(PluginRepoHandle handle, int32_t layer, WeightSlabDesc* out_desc) {
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    if (repo == nullptr || out_desc == nullptr) return 1;
    const auto it = repo->layers.find(layer);
    if (it == repo->layers.end()) return 1;
    const LayerExperts& le = it->second;
    if (le.total_bytes == 0 || le.n_experts <= 0) return 1;
    *out_desc = WeightSlabDesc{};
    out_desc->byte_size = le.total_bytes;
    out_desc->alignment = kSlabAlign;
    out_desc->guard_bytes = kSlabGuard;
    out_desc->engine_fmt = le.engine_fmt;
    out_desc->n_planes = 1;
    out_desc->plane_off[0] = 0;
    return 0;
}

int plugin_read_tensor(PluginRepoHandle handle, const char* name, void* dst_host, size_t bytes, char* err,
                       size_t err_len) {
    if (err != nullptr && err_len != 0) err[0] = '\0';
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    if (repo == nullptr || name == nullptr) {
        set_err(err, err_len, "gguf plugin: invalid read_tensor arguments");
        return 1;
    }
    const TensorRec* t = repo->find(name);
    if (t == nullptr) {
        set_err(err, err_len, std::string("gguf plugin: no tensor named '") + name + "'");
        return 1;
    }
    if (is_muse_glimmer_q8_0_embd(repo, name, t)) {
        const uint64_t total_blocks = t->payload_bytes / 34u;
        const uint64_t bf16_bytes = total_blocks * 32u * 2u;
        if (bytes > bf16_bytes || (bytes % 64u) != 0) {
            set_err(err, err_len, "gguf plugin: invalid Q8_0->BF16 embedding read size");
            return 1;
        }
        if (bytes == 0) return 0;
        if (dst_host == nullptr) {
            set_err(err, err_len, "gguf plugin: null destination buffer");
            return 1;
        }
        std::ifstream in(repo->path, std::ios::binary);
        if (!in) {
            set_err(err, err_len, "gguf plugin: cannot open " + repo->path);
            return 1;
        }
        in.seekg(static_cast<std::streamoff>(t->abs_offset), std::ios::beg);
        uint16_t* dst_bf16 = static_cast<uint16_t*>(dst_host);
        const uint64_t want_blocks = bytes / 64u;
        constexpr uint64_t kChunkBlocks = 65536u;
        std::vector<uint8_t> raw(static_cast<size_t>(std::min(want_blocks, kChunkBlocks) * 34u));
        uint64_t done = 0;
        while (done < want_blocks) {
            const uint64_t take = std::min(kChunkBlocks, want_blocks - done);
            const size_t raw_bytes = static_cast<size_t>(take * 34u);
            in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw_bytes));
            if (!in || in.gcount() != static_cast<std::streamsize>(raw_bytes)) {
                set_err(err, err_len, "gguf plugin: short read from " + repo->path);
                return 1;
            }
            for (uint64_t b = 0; b < take; ++b) {
                const uint8_t* p = raw.data() + static_cast<size_t>(b * 34u);
                const float d = half_to_float(le16(p));
                const int8_t* q = reinterpret_cast<const int8_t*>(p + 2);
                uint16_t* out_blk = dst_bf16 + static_cast<size_t>((done + b) * 32u);
                for (int j = 0; j < 32; ++j) out_blk[j] = float_to_bf16_rn(d * static_cast<float>(q[j]));
            }
            done += take;
        }
        return 0;
    }
    if (bytes > t->payload_bytes) {
        set_err(err, err_len, "gguf plugin: read_tensor request larger than tensor payload");
        return 1;
    }
    if (bytes == 0) return 0;
    if (dst_host == nullptr) {
        set_err(err, err_len, "gguf plugin: null destination buffer");
        return 1;
    }
    if (repo->derived) {
        auto* mut_repo = const_cast<Repo*>(repo);
        const auto& sp = mut_repo->derive_plan.tensors[static_cast<size_t>(t->abs_offset)];
        std::string derr;
        if (!mut_repo->derive_runner.materialize_tensor(mut_repo->derive_plan, sp, dst_host, bytes,
                                                        /*for_gguf_export=*/false, derr)) {
            set_err(err, err_len, "gguf plugin derive: " + derr);
            return 1;
        }
        // Release large staging allocations (>256 MiB, e.g. token_embd/lm_head) immediately to bound peak VRAM.
        if (bytes > (256ull << 20)) mut_repo->derive_runner.release_gpu();
        return 0;
    }
    std::ifstream in(repo->path, std::ios::binary);
    if (!in) {
        set_err(err, err_len, "gguf plugin: cannot open " + repo->path);
        return 1;
    }
    in.seekg(static_cast<std::streamoff>(t->abs_offset), std::ios::beg);
    in.read(static_cast<char*>(dst_host), static_cast<std::streamsize>(bytes));
    if (!in || in.gcount() != static_cast<std::streamsize>(bytes)) {
        set_err(err, err_len, "gguf plugin: short read from " + repo->path);
        return 1;
    }
    // Bit-exact repack: llama.cpp's convert_hf_to_gguf.py unpermutes Muse Glimmer Q/K rows from NeoX
    // (rotate_half) into interleaved (NORM) order. Permute intact quantized rows back to NeoX order
    // so MoEngine's attn_qk_prepare matches llama.cpp with 0.0 rounding error.
    if (repo->is_muse_glimmer && repo->muse_head_dim > 0 && bytes == t->payload_bytes && t->shape.size() >= 2) {
        const std::string tname(name);
        const bool is_q = tname.size() > 14 && tname.compare(tname.size() - 14, 14, ".attn_q.weight") == 0;
        const bool is_k = tname.size() > 14 && tname.compare(tname.size() - 14, 14, ".attn_k.weight") == 0;
        if (is_q || is_k) {
            const uint64_t rows = t->shape[1];
            const uint64_t hd = static_cast<uint64_t>(repo->muse_head_dim);
            const uint64_t expected_heads = static_cast<uint64_t>(is_q ? repo->muse_n_head : repo->muse_n_kv);
            if (rows == expected_heads * hd && (hd % 2u) == 0 && (t->payload_bytes % rows) == 0) {
                const size_t row_bytes = static_cast<size_t>(t->payload_bytes / rows);
                std::vector<uint8_t> tmp(static_cast<size_t>(bytes));
                std::memcpy(tmp.data(), dst_host, bytes);
                uint8_t* dst_u8 = static_cast<uint8_t*>(dst_host);
                const uint64_t half = hd / 2u;
                for (uint64_t h = 0; h < expected_heads; ++h) {
                    const uint64_t base = h * hd;
                    for (uint64_t i = 0; i < half; ++i) {
                        std::memcpy(dst_u8 + (base + i) * row_bytes, tmp.data() + (base + 2u * i) * row_bytes, row_bytes);
                        std::memcpy(dst_u8 + (base + i + half) * row_bytes,
                                    tmp.data() + (base + 2u * i + 1u) * row_bytes, row_bytes);
                    }
                }
            }
        }
    }
    return 0;
}

int plugin_read_expert(PluginRepoHandle handle, int32_t layer, int32_t expert, void* dst_host, size_t bytes,
                       char* err, size_t err_len) {
    if (err != nullptr && err_len != 0) err[0] = '\0';
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    if (repo == nullptr) {
        set_err(err, err_len, "gguf plugin: invalid repo");
        return 1;
    }
    const auto it = repo->layers.find(layer);
    if (it == repo->layers.end()) {
        set_err(err, err_len, "gguf plugin: no routed experts for layer " + std::to_string(layer));
        return 1;
    }
    const LayerExperts& le = it->second;
    if (expert < 0 || expert >= le.n_experts) {
        set_err(err, err_len, "gguf plugin: expert index out of range");
        return 1;
    }
    if (bytes > le.total_bytes) {
        set_err(err, err_len, "gguf plugin: read_expert request larger than expert blob");
        return 1;
    }
    if (bytes == 0) return 0;
    if (dst_host == nullptr) {
        set_err(err, err_len, "gguf plugin: null destination buffer");
        return 1;
    }
    std::ifstream in(repo->path, std::ios::binary);
    if (!in) {
        set_err(err, err_len, "gguf plugin: cannot open " + repo->path);
        return 1;
    }
    uint8_t* dst = static_cast<uint8_t*>(dst_host);
    size_t done = 0;
    for (const RoleSlice& role : le.roles) {
        if (done >= bytes) break;
        const size_t take = static_cast<size_t>(
            std::min<uint64_t>(role.slice_bytes, static_cast<uint64_t>(bytes - done)));
        const uint64_t off = role.abs_offset + static_cast<uint64_t>(expert) * role.slice_bytes;
        in.seekg(static_cast<std::streamoff>(off), std::ios::beg);
        in.read(reinterpret_cast<char*>(dst + done), static_cast<std::streamsize>(take));
        if (!in || in.gcount() != static_cast<std::streamsize>(take)) {
            set_err(err, err_len, "gguf plugin: short read from " + repo->path);
            return 1;
        }
        done += take;
    }
    return 0;
}

const RoleSlice* find_role(const LayerExperts& le, const char* role) {
    for (const RoleSlice& r : le.roles)
        if (r.role == role) return &r;
    return nullptr;
}

size_t plugin_cpu_act_stride(PluginRepoHandle handle, int32_t layer) {
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    if (repo == nullptr) return 0;
    int n_embd = repo->n_embd;
    const auto it = repo->layers.find(layer);
    if (it != repo->layers.end() && it->second.n_embd > 0) n_embd = it->second.n_embd;
    if (n_embd <= 0) return 0;
    return ((static_cast<size_t>(n_embd) * sizeof(float) + 63u) / 64u) * 64u;
}

void plugin_cpu_quant_act(PluginRepoHandle handle, int32_t layer, const float* in_f32, void* act_scratch) {
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    if (repo == nullptr || in_f32 == nullptr || act_scratch == nullptr) return;
    int n_embd = repo->n_embd;
    const auto it = repo->layers.find(layer);
    if (it != repo->layers.end() && it->second.n_embd > 0) n_embd = it->second.n_embd;
    if (n_embd <= 0) return;
    float* dst = static_cast<float*>(act_scratch);
    std::memcpy(dst, in_f32, static_cast<size_t>(n_embd) * sizeof(float));
}

void plugin_moe_cpu(PluginRepoHandle handle, int32_t layer, const void* act_scratch,
                    const uint8_t* const* host_blobs, const float* weights, int32_t n_experts, float* out_f32) {
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    if (repo == nullptr || act_scratch == nullptr || host_blobs == nullptr || out_f32 == nullptr || n_experts <= 0)
        return;
    const auto it = repo->layers.find(layer);
    if (it == repo->layers.end()) return;
    const LayerExperts& le = it->second;
    const int n_embd = le.n_embd;
    if (n_embd <= 0) return;
    const float* x = static_cast<const float*>(act_scratch);
    const RoleSlice* gate = find_role(le, "gate");
    const RoleSlice* up = find_role(le, "up");
    const RoleSlice* down = find_role(le, "down");

    std::vector<float> wg, wu, wd, g, u, h, y;
    for (int32_t e = 0; e < n_experts; ++e) {
        const float weight = weights != nullptr ? weights[e] : 1.0f;
        if (weight == 0.0f) continue;
        const uint8_t* blob = host_blobs[e];
        if (blob == nullptr) continue;
        if (gate != nullptr && up != nullptr && down != nullptr) {
            const uint64_t in0 = gate->shape.size() >= 2 ? gate->shape[0] : 0;
            const uint64_t nf = gate->shape.size() >= 2 ? gate->shape[1] : 0;
            const uint64_t in_d = down->shape.size() >= 2 ? down->shape[0] : 0;
            const uint64_t out_d = down->shape.size() >= 2 ? down->shape[1] : 0;
            if (in0 != static_cast<uint64_t>(n_embd) || nf == 0 || in_d != nf ||
                out_d != static_cast<uint64_t>(n_embd)) {
                continue;
            }
            std::string local_err;
            if (!decode_matrix(blob + gate->blob_offset, gate->slice_bytes, gate->type, in0, nf, wg, local_err) ||
                !decode_matrix(blob + up->blob_offset, up->slice_bytes, up->type, in0, nf, wu, local_err) ||
                !decode_matrix(blob + down->blob_offset, down->slice_bytes, down->type, in_d, out_d, wd,
                               local_err)) {
                continue;
            }
            g.resize(static_cast<size_t>(nf));
            u.resize(static_cast<size_t>(nf));
            h.resize(static_cast<size_t>(nf));
            y.resize(static_cast<size_t>(n_embd));
            matvec(wg, in0, nf, x, g.data());
            matvec(wu, in0, nf, x, u.data());
            for (uint64_t o = 0; o < nf; ++o)
                h[static_cast<size_t>(o)] = silu_f(g[static_cast<size_t>(o)]) * u[static_cast<size_t>(o)];
            matvec(wd, in_d, out_d, h.data(), y.data());
            for (int r = 0; r < n_embd; ++r) out_f32[r] += weight * y[static_cast<size_t>(r)];
        } else if (const RoleSlice* r = !le.roles.empty() ? &le.roles.front() : nullptr; r != nullptr) {
            if (r->shape.size() >= 2) {
                const uint64_t in0 = r->shape[0], out0 = r->shape[1];
                if (in0 == static_cast<uint64_t>(n_embd) && out0 == static_cast<uint64_t>(n_embd)) {
                    std::vector<float> w;
                    std::string local_err;
                    if (decode_matrix(blob + r->blob_offset, r->slice_bytes, r->type, in0, out0, w, local_err)) {
                        y.resize(static_cast<size_t>(n_embd));
                        matvec(w, in0, out0, x, y.data());
                        for (int i = 0; i < n_embd; ++i) out_f32[i] += weight * y[static_cast<size_t>(i)];
                    }
                }
            }
        }
    }
}

int plugin_bind_tensor(PluginRepoHandle handle, const char* name, const void* dev_ptr, int64_t rows, int64_t cols,
                       char* err, size_t err_len) {
    if (err != nullptr && err_len != 0) err[0] = '\0';
    Repo* repo = reinterpret_cast<Repo*>(handle);
    if (repo == nullptr || name == nullptr || dev_ptr == nullptr || rows <= 0 || cols <= 0) {
        set_err(err, err_len, "gguf plugin: invalid bind_tensor arguments");
        return 1;
    }
    const TensorRec* t = repo->find(name);
    if (t == nullptr) {
        set_err(err, err_len, std::string("gguf plugin: bind_tensor unknown tensor '") + name + "'");
        return 1;
    }
#ifdef MOENGINE_GGUF_HAS_CUDA
    if (!moengine_gguf_gpu::type_supported(t->type)) {
        set_err(err, err_len,
                "gguf plugin: unsupported GPU quant type " + std::to_string(t->type) + " for '" + name + "'");
        return 1;
    }
#endif
    if (t->shape.size() >= 2 &&
        (static_cast<uint64_t>(cols) != t->shape[0] || static_cast<uint64_t>(rows) != t->shape[1])) {
        set_err(err, err_len, std::string("gguf plugin: bind_tensor shape mismatch for '") + name + "'");
        return 1;
    }
    repo->bound[dev_ptr] = BoundTensor{t->type, rows, cols};
    ++repo->epoch;
    return 0;
}

int plugin_read_metadata(PluginRepoHandle handle, const char* key, void* dst, size_t* in_out_bytes, char* err,
                         size_t err_len) {
    if (err != nullptr && err_len != 0) err[0] = '\0';
    const Repo* repo = reinterpret_cast<const Repo*>(handle);
    if (repo == nullptr || key == nullptr || in_out_bytes == nullptr) {
        set_err(err, err_len, "gguf plugin: invalid read_metadata arguments");
        return 1;
    }
    const auto it = repo->exported_meta.find(key);
    if (it == repo->exported_meta.end()) {
        set_err(err, err_len, std::string("gguf plugin: metadata key not found: ") + key);
        return 1;
    }
    const std::string& val = it->second;
    if (dst == nullptr) {
        *in_out_bytes = val.size();
        return 0;
    }
    const size_t n = std::min(*in_out_bytes, val.size());
    if (n > 0) std::memcpy(dst, val.data(), n);
    *in_out_bytes = n;
    return 0;
}

int plugin_linear_group(PluginRepoHandle handle, const void* const* weight_ptrs, int32_t n_mats,
                        const ActView* in_act, ActView* out_act, int32_t n_tokens, uint32_t epilogue,
                        void* workspace, size_t workspace_sz, uint32_t pdl_flags, cudaStream_t stream) {
    (void) epilogue;
    (void) pdl_flags;
#ifdef MOENGINE_GGUF_HAS_CUDA
    Repo* repo = reinterpret_cast<Repo*>(handle);
    if (repo == nullptr || weight_ptrs == nullptr || n_mats != 1 || in_act == nullptr || out_act == nullptr ||
        in_act->dtype != ACT_F32 || out_act->dtype != ACT_F32) {
        return 1;
    }
    const auto it = repo->bound.find(weight_ptrs[0]);
    if (it == repo->bound.end()) return 2;
    if (repo->gpu_ctx == nullptr) return 4;
    const BoundTensor& bt = it->second;
    if (bt.cols != in_act->ld || bt.rows != out_act->ld) return 3;
    return moengine_gguf_gpu::linear_f32(repo->gpu_ctx, bt.ggml_type, weight_ptrs[0], bt.rows, bt.cols,
                                         static_cast<const float*>(in_act->ptr), static_cast<float*>(out_act->ptr),
                                         n_tokens, workspace, workspace_sz, stream);
#else
    (void) handle; (void) weight_ptrs; (void) n_mats; (void) in_act; (void) out_act;
    (void) n_tokens; (void) workspace; (void) workspace_sz; (void) stream;
    return 1;
#endif
}

const FormatPluginVTable kGgufPlugin = {
    "gguf",
    MOENGINE_FORMAT_PLUGIN_ABI_VERSION,
    plugin_probe,
    plugin_open,
    plugin_close,
    plugin_workspace_bytes,
    plugin_warmup,
    plugin_state_epoch,
    plugin_describe_tensor,
    plugin_describe_expert,
    plugin_read_tensor,
    plugin_read_expert,
    plugin_linear_group,
    nullptr,   // moe_gpu
    plugin_cpu_act_stride,
    plugin_cpu_quant_act,
    plugin_moe_cpu,
    nullptr,   // describe_container: gguf has no named-section table
    plugin_bind_tensor,
    plugin_read_metadata,
};

}  // namespace

extern "C" const FormatPluginVTable* moengine_format_plugin_gguf(void) { return &kGgufPlugin; }
